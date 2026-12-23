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
// Packed causal depthwise conv1d with a boundary-state bank (RFC #954 row 18).
//
// Semantics are those of reference/linear_attn/causal_conv1d.py applied token by
// token: the incoming token is rounded to the cache dtype; a window is the W - 1
// cached values followed by the token; each product is rounded to the promoted
// cache/weight dtype; the FP32 accumulation starts at 0 + bias and adds the taps
// in order; silu(a) = a / (1 + exp(-a)); the output is cast to the input dtype.
//
// For one sequence the virtual stream is v = [state(0..W-2), x(0..L-1)], the output
// at position p reads v[p .. p + W - 1] and the new state is v[L .. L + W - 2]. The
// outputs therefore do not depend on any other token of the call, so the result is
// invariant to where a sequence is split and to how sequences are packed. Every
// multiply and add is an explicit IEEE intrinsic: the compiler cannot contract
// product + accumulate into an FMA, which would skip the separate product rounding.
// ---------------------------------------------------------------------------

namespace {

constexpr int kMaxWidth = 8;
constexpr int kThreads = 256;

enum ProductRound : int { kProductFp32 = 0, kProductBf16 = 1, kProductFp16 = 2 };

template <typename T>
__device__ __forceinline__ float cc_to_float(T v) {
    return static_cast<float>(v);
}
template <>
__device__ __forceinline__ float cc_to_float<at::Half>(at::Half v) {
    return __half2float(*reinterpret_cast<const __half*>(&v));
}
template <>
__device__ __forceinline__ float cc_to_float<at::BFloat16>(at::BFloat16 v) {
    return __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&v));
}

template <typename T>
__device__ __forceinline__ T cc_from_float(float v) {
    return static_cast<T>(v);
}
template <>
__device__ __forceinline__ at::Half cc_from_float<at::Half>(float v) {
    __half h = __float2half_rn(v);
    return *reinterpret_cast<at::Half*>(&h);
}
template <>
__device__ __forceinline__ at::BFloat16 cc_from_float<at::BFloat16>(float v) {
    __nv_bfloat16 b = __float2bfloat16_rn(v);
    return *reinterpret_cast<at::BFloat16*>(&b);
}

// Round an FP32 value to the cache dtype and widen it again.
template <typename T>
__device__ __forceinline__ float cc_round(float v) {
    return cc_to_float<T>(cc_from_float<T>(v));
}

template <int MODE>
__device__ __forceinline__ float cc_product(float a, float w) {
    float p = __fmul_rn(a, w);
    if (MODE == kProductBf16) {
        p = __bfloat162float(__float2bfloat16_rn(p));
    } else if (MODE == kProductFp16) {
        p = __half2float(__float2half_rn(p));
    }
    return p;
}

// Index of the sequence that owns token t: the last i with cu[i] <= t < cu[i + 1].
__device__ __forceinline__ int cc_find_seq(const int* cu, int n_seq, int t) {
    int lo = 0;
    int hi = n_seq;  // cu[hi] > t is guaranteed by the caller
    while (hi - lo > 1) {
        int mid = (lo + hi) >> 1;
        if (cu[mid] <= t) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    return lo;
}

template <typename x_t, typename s_t, typename w_t, int MODE>
__global__ void causal_conv1d_packed_fwd_kernel(
    const x_t* __restrict__ x,
    const w_t* __restrict__ weight,
    const w_t* __restrict__ bias,
    const s_t* __restrict__ state,
    const int* __restrict__ cu,
    const int64_t* __restrict__ slots,
    x_t* __restrict__ out,
    int n_seq,
    int64_t dim,
    int width,
    bool has_bias,
    bool silu
) {
    const int64_t t = blockIdx.x;
    const int64_t c = static_cast<int64_t>(blockIdx.y) * blockDim.x + threadIdx.x;
    if (c >= dim) {
        return;
    }
    const int seq = cc_find_seq(cu, n_seq, static_cast<int>(t));
    const int start = cu[seq];
    const int pos = static_cast<int>(t) - start;
    const int64_t slot = slots[seq];
    const int tail = width - 1;

    // Window entry k is v[pos + k]: cached for pos + k < tail, else a rounded input.
    float win[kMaxWidth];
    for (int k = 0; k < width; ++k) {
        const int v = pos + k;
        if (v < tail) {
            win[k] = cc_to_float<s_t>(state[(slot * dim + c) * tail + v]);
        } else {
            win[k] = cc_round<s_t>(cc_to_float<x_t>(x[(static_cast<int64_t>(start) + v - tail) * dim + c]));
        }
    }

    float acc = __fadd_rn(0.0f, has_bias ? cc_to_float<w_t>(bias[c]) : 0.0f);
    for (int k = 0; k < width; ++k) {
        const float wk = cc_to_float<w_t>(weight[c * width + k]);
        acc = __fadd_rn(acc, cc_product<MODE>(win[k], wk));
    }
    if (silu) {
        acc = __fdiv_rn(acc, __fadd_rn(1.0f, expf(-acc)));
    }
    out[t * dim + c] = cc_from_float<x_t>(acc);
}

template <typename x_t, typename s_t>
__global__ void causal_conv1d_packed_state_kernel(
    const x_t* __restrict__ x,
    const s_t* __restrict__ state,
    const int* __restrict__ cu,
    const int64_t* __restrict__ slots,
    s_t* __restrict__ new_state,
    int64_t dim,
    int width
) {
    const int seq = blockIdx.x;
    const int64_t c = static_cast<int64_t>(blockIdx.y) * blockDim.x + threadIdx.x;
    if (c >= dim) {
        return;
    }
    const int start = cu[seq];
    const int len = cu[seq + 1] - start;
    const int64_t slot = slots[seq];
    const int tail = width - 1;
    // New state entry j is v[len + j].
    for (int j = 0; j < tail; ++j) {
        const int v = len + j;
        s_t value;
        if (v < tail) {
            value = state[(slot * dim + c) * tail + v];
        } else {
            value = cc_from_float<s_t>(cc_to_float<x_t>(x[(static_cast<int64_t>(start) + v - tail) * dim + c]));
        }
        new_state[(slot * dim + c) * tail + j] = value;
    }
}

template <typename x_t, typename s_t, typename w_t, int MODE>
void launch_fwd(
    const torch::Tensor& x,
    const torch::Tensor& weight,
    const c10::optional<torch::Tensor>& bias,
    const torch::Tensor& state,
    const torch::Tensor& cu,
    const torch::Tensor& slots,
    torch::Tensor& out,
    bool silu
) {
    const int64_t dim = x.size(1);
    const int64_t tokens = x.size(0);
    const int n_seq = static_cast<int>(slots.size(0));
    const int width = static_cast<int>(weight.size(1));
    dim3 block(kThreads);
    dim3 grid(static_cast<unsigned>(tokens), static_cast<unsigned>((dim + kThreads - 1) / kThreads));
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    const bool has_bias = bias.has_value();
    causal_conv1d_packed_fwd_kernel<x_t, s_t, w_t, MODE><<<grid, block, 0, stream>>>(
        x.data_ptr<x_t>(),
        weight.data_ptr<w_t>(),
        has_bias ? bias->data_ptr<w_t>() : nullptr,
        state.data_ptr<s_t>(),
        cu.data_ptr<int>(),
        slots.data_ptr<int64_t>(),
        out.data_ptr<x_t>(),
        n_seq,
        dim,
        width,
        has_bias,
        silu
    );
#if !defined(USE_ROCM)
    C10_CUDA_KERNEL_LAUNCH_CHECK();
#endif
}

}  // namespace

void causal_conv1d_packed_forward_cuda(
    torch::Tensor x,
    torch::Tensor weight,
    c10::optional<torch::Tensor> bias,
    torch::Tensor state,
    torch::Tensor cu_seqlens,
    torch::Tensor slots,
    torch::Tensor out,
    torch::Tensor new_state,
    bool silu,
    int64_t product_round
) {
    TORCH_CHECK(weight.size(1) <= kMaxWidth, "conv width must be <= ", kMaxWidth);
#if !defined(USE_ROCM)
    const c10::cuda::CUDAGuard device_guard(x.device());
#endif
    const int64_t dim = x.size(1);
    const int n_seq = static_cast<int>(slots.size(0));
    if (x.size(0) > 0) {
        AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, x.scalar_type(), "causal_conv1d_x", [&] {
            using x_t = scalar_t;
            AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, state.scalar_type(), "causal_conv1d_s", [&] {
                using s_t = scalar_t;
                AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, weight.scalar_type(), "causal_conv1d_w", [&] {
                    using w_t = scalar_t;
                    if (product_round == kProductBf16) {
                        launch_fwd<x_t, s_t, w_t, kProductBf16>(x, weight, bias, state, cu_seqlens, slots, out, silu);
                    } else if (product_round == kProductFp16) {
                        launch_fwd<x_t, s_t, w_t, kProductFp16>(x, weight, bias, state, cu_seqlens, slots, out, silu);
                    } else {
                        launch_fwd<x_t, s_t, w_t, kProductFp32>(x, weight, bias, state, cu_seqlens, slots, out, silu);
                    }
                });
            });
        });
    }
    if (n_seq > 0) {
        cudaStream_t stream = at::cuda::getCurrentCUDAStream();
        dim3 block(kThreads);
        dim3 grid(static_cast<unsigned>(n_seq), static_cast<unsigned>((dim + kThreads - 1) / kThreads));
        AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, x.scalar_type(), "causal_conv1d_state_x", [&] {
            using x_t = scalar_t;
            AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, state.scalar_type(), "causal_conv1d_state_s", [&] {
                using s_t = scalar_t;
                causal_conv1d_packed_state_kernel<x_t, s_t><<<grid, block, 0, stream>>>(
                    x.data_ptr<x_t>(),
                    state.data_ptr<s_t>(),
                    cu_seqlens.data_ptr<int>(),
                    slots.data_ptr<int64_t>(),
                    new_state.data_ptr<s_t>(),
                    dim,
                    static_cast<int>(weight.size(1))
                );
#if !defined(USE_ROCM)
                C10_CUDA_KERNEL_LAUNCH_CHECK();
#endif
            });
        });
    }
}
