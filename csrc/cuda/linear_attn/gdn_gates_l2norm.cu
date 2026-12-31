#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#if !defined(USE_ROCM)
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#endif
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>

// ---------------------------------------------------------------------------
// Gated DeltaNet gates and Q/K L2 norm (RFC #954 row 19).
//
// Arithmetic pinned here (the executable specification of this row; every multiply,
// add, divide and square root is an explicit IEEE round-to-nearest intrinsic, so the
// compiler cannot contract or reassociate anything):
//
//   L2 norm of a length-K row (K a multiple of 32), per q row and per k row:
//     lane j in 0..31 folds x[j]^2, x[j+32]^2, x[j+64]^2, ... in increasing order,
//       starting from the first square (no zero start, no FMA);
//     the 32 partial sums are combined by the butterfly  v += v[lane ^ 16], v[lane ^ 8],
//       v[lane ^ 4], v[lane ^ 2], v[lane ^ 1]  (all lanes end with the same value);
//     y = x / sqrt(sum + 1e-6)   (division and square root rounded to nearest),
//     q additionally y * scale (FP32 scale), k is not scaled. Outputs are FP32, never
//     rounded back to the input dtype.
//
//   gates, per token and value head (inputs widened exactly to FP32):
//     softplus20(x) = x if x > 20 else log1pf(expf(x))        (the form of docs/contracts/gdn.md)
//     g    = (-expf(A_log)) * softplus20(a + dt_bias)
//     beta = 1 / (1 + expf(-b))
//
// One warp handles one row, so a row's result does not depend on the number of rows or
// on its position.
// ---------------------------------------------------------------------------

namespace {

constexpr float kL2Eps = 1e-6f;
constexpr float kSoftplusThreshold = 20.0f;
constexpr unsigned kFullMask = 0xffffffffu;

template <typename T>
__device__ __forceinline__ float g_to_float(T v) {
    return static_cast<float>(v);
}
template <>
__device__ __forceinline__ float g_to_float<at::Half>(at::Half v) {
    return __half2float(*reinterpret_cast<const __half*>(&v));
}
template <>
__device__ __forceinline__ float g_to_float<at::BFloat16>(at::BFloat16 v) {
    return __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&v));
}

// One warp per (token, q/k head) row; blockDim.x = 32 * rows_per_block.
template <typename x_t>
__global__ void gdn_l2norm_kernel(
    const x_t* __restrict__ qkv,
    float* __restrict__ q_out,
    float* __restrict__ k_out,
    int64_t tokens,
    int heads,
    int head_dim,
    int64_t row_stride,
    float scale,
    bool normalize
) {
    const int lane = threadIdx.x & 31;
    const int64_t warp = static_cast<int64_t>(blockIdx.x) * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int64_t rows = tokens * heads * 2;
    if (warp >= rows) {
        return;
    }
    // row order: token, then q heads, then k heads.
    const int64_t t = warp / (2 * heads);
    const int r = static_cast<int>(warp % (2 * heads));
    const bool is_k = r >= heads;
    const int h = is_k ? r - heads : r;
    const x_t* x = qkv + t * row_stride + (is_k ? heads * head_dim : 0) + h * head_dim;
    float* y = (is_k ? k_out : q_out) + (t * heads + h) * head_dim;

    if (!normalize) {
        for (int i = lane; i < head_dim; i += 32) {
            float v = g_to_float<x_t>(x[i]);
            y[i] = is_k ? v : __fmul_rn(v, scale);
        }
        return;
    }

    float partial = 0.0f;
    bool first = true;
    for (int i = lane; i < head_dim; i += 32) {
        float v = g_to_float<x_t>(x[i]);
        float sq = __fmul_rn(v, v);
        partial = first ? sq : __fadd_rn(partial, sq);
        first = false;
    }
    for (int offset = 16; offset > 0; offset >>= 1) {
        partial = __fadd_rn(partial, __shfl_xor_sync(kFullMask, partial, offset));
    }
    const float denom = __fsqrt_rn(__fadd_rn(partial, kL2Eps));
    for (int i = lane; i < head_dim; i += 32) {
        float v = __fdiv_rn(g_to_float<x_t>(x[i]), denom);
        y[i] = is_k ? v : __fmul_rn(v, scale);
    }
}

template <typename x_t, typename p_t>
__global__ void gdn_gates_kernel(
    const x_t* __restrict__ a,
    const x_t* __restrict__ b,
    const p_t* __restrict__ A_log,
    const p_t* __restrict__ dt_bias,
    float* __restrict__ g_out,
    float* __restrict__ beta_out,
    int64_t n,
    int heads
) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    const int h = static_cast<int>(i % heads);
    const float x = __fadd_rn(g_to_float<x_t>(a[i]), g_to_float<p_t>(dt_bias[h]));
    const float sp = (x > kSoftplusThreshold) ? x : log1pf(expf(x));
    const float neg_decay = -expf(g_to_float<p_t>(A_log[h]));
    g_out[i] = __fmul_rn(neg_decay, sp);
    beta_out[i] = __fdiv_rn(1.0f, __fadd_rn(1.0f, expf(-g_to_float<x_t>(b[i]))));
}

}  // namespace

void gdn_gates_l2norm_cuda(
    torch::Tensor mixed_qkv,
    torch::Tensor a,
    torch::Tensor b,
    torch::Tensor A_log,
    torch::Tensor dt_bias,
    torch::Tensor q_out,
    torch::Tensor k_out,
    torch::Tensor g_out,
    torch::Tensor beta_out,
    int64_t heads,
    int64_t head_dim,
    double scale,
    bool normalize
) {
    const int64_t tokens = mixed_qkv.size(0);
    if (tokens == 0) {
        return;
    }
#if !defined(USE_ROCM)
    const c10::cuda::CUDAGuard device_guard(mixed_qkv.device());
#endif
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    const int warps_per_block = 8;
    const int64_t rows = tokens * heads * 2;
    const unsigned grid = static_cast<unsigned>((rows + warps_per_block - 1) / warps_per_block);
    AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, mixed_qkv.scalar_type(), "gdn_gates_l2norm", [&] {
        using x_t = scalar_t;
        gdn_l2norm_kernel<x_t><<<grid, 32 * warps_per_block, 0, stream>>>(
            mixed_qkv.data_ptr<x_t>(),
            q_out.data_ptr<float>(),
            k_out.data_ptr<float>(),
            tokens,
            static_cast<int>(heads),
            static_cast<int>(head_dim),
            mixed_qkv.size(1),
            static_cast<float>(scale),
            normalize
        );
#if !defined(USE_ROCM)
        C10_CUDA_KERNEL_LAUNCH_CHECK();
#endif
        const int64_t n = a.numel();
        const unsigned gate_grid = static_cast<unsigned>((n + 255) / 256);
        AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, A_log.scalar_type(), "gdn_gates_params", [&] {
            using p_t = scalar_t;
            gdn_gates_kernel<x_t, p_t><<<gate_grid, 256, 0, stream>>>(
                a.data_ptr<x_t>(),
                b.data_ptr<x_t>(),
                A_log.data_ptr<p_t>(),
                dt_bias.data_ptr<p_t>(),
                g_out.data_ptr<float>(),
                beta_out.data_ptr<float>(),
                n,
                static_cast<int>(a.size(1))
            );
#if !defined(USE_ROCM)
            C10_CUDA_KERNEL_LAUNCH_CHECK();
#endif
        });
    });
}
