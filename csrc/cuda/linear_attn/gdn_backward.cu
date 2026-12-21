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
// Deterministic backward of the Gated DeltaNet conv, gates and Q/K L2 norm
// (RFC #954 row 21, part 1). No atomics: every reduction has one fixed order.
//
// Conv (see causal_conv1d.cu for the forward): the gradient of the dtype roundings (token to the
// cache dtype, product to the promoted dtype) is the identity, the gradient of the activation is
// s * (1 + a * (1 - s)) with s = 1 / (1 + expf(-a)), recomputed from the forward window.
//   dacc[t, c]  = dout[t, c] * silu'(acc[t, c])
//   dx[t, c]    = sum over j = 0..W-1 (ascending) of dacc[t + j, c] * w[c, W - 1 - j]  (same sequence)
//                 + the gradient of the new state entry that holds this token
//   dstate      = the same sum over the cached window entries, plus the new-state pass-through
//   dw[c, k]    = left fold over ascending token t of dacc[t, c] * win_k(t, c);  dbias = fold dacc
// Gates / L2 (see gdn_gates_l2norm.cu): the L2 backward reuses the lane-strided fold plus xor
// butterfly of the forward for sum(x^2) and sum(dy * x):
//   dx = dy / n - x * (sum(dy * x) / (n * n * n)),  n = sqrt(sum(x^2) + 1e-6)
//   dxs = dg * (-exp(A_log)) * (x > 20 ? 1 : sigmoid(x)),  x = a + dt_bias;  da = dxs
//   dA_log = fold_t dg * (-exp(A_log) * softplus20(x));  ddt_bias = fold_t dxs
//   db = dbeta * beta * (1 - beta)
// Folds over tokens use the existing ascending-row FP32 left fold.
// ---------------------------------------------------------------------------

namespace {

constexpr int kThreads = 256;
constexpr int kMaxWidth = 8;
constexpr unsigned kFullMask = 0xffffffffu;
constexpr float kL2Eps = 1e-6f;
constexpr float kSoftplusThreshold = 20.0f;

template <typename T>
__device__ __forceinline__ float b_to_float(T v) {
    return static_cast<float>(v);
}
template <>
__device__ __forceinline__ float b_to_float<at::Half>(at::Half v) {
    return __half2float(*reinterpret_cast<const __half*>(&v));
}
template <>
__device__ __forceinline__ float b_to_float<at::BFloat16>(at::BFloat16 v) {
    return __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&v));
}
template <typename T>
__device__ __forceinline__ T b_from_float(float v) {
    return static_cast<T>(v);
}
template <>
__device__ __forceinline__ at::Half b_from_float<at::Half>(float v) {
    __half h = __float2half_rn(v);
    return *reinterpret_cast<at::Half*>(&h);
}
template <>
__device__ __forceinline__ at::BFloat16 b_from_float<at::BFloat16>(float v) {
    __nv_bfloat16 b = __float2bfloat16_rn(v);
    return *reinterpret_cast<at::BFloat16*>(&b);
}
template <typename T>
__device__ __forceinline__ float b_round(float v) {
    return b_to_float<T>(b_from_float<T>(v));
}

enum ProductRound : int { kProductFp32 = 0, kProductBf16 = 1, kProductFp16 = 2 };

template <int MODE>
__device__ __forceinline__ float b_product(float a, float w) {
    float p = __fmul_rn(a, w);
    if (MODE == kProductBf16) {
        p = __bfloat162float(__float2bfloat16_rn(p));
    } else if (MODE == kProductFp16) {
        p = __half2float(__float2half_rn(p));
    }
    return p;
}

__device__ __forceinline__ int b_find_seq(const int* cu, int n_seq, int t) {
    int lo = 0;
    int hi = n_seq;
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

// ---- conv ------------------------------------------------------------------

// window entry k of token (start + pos): cached state for pos + k < tail, else a rounded input.
template <typename x_t, typename s_t>
__device__ __forceinline__ float conv_window(
    const x_t* x, const s_t* state, int64_t slot, int64_t dim, int64_t c, int start, int pos, int k, int tail
) {
    const int v = pos + k;
    if (v < tail) {
        return b_to_float<s_t>(state[(slot * dim + c) * tail + v]);
    }
    return b_round<s_t>(b_to_float<x_t>(x[(static_cast<int64_t>(start) + v - tail) * dim + c]));
}

template <typename x_t, typename s_t, typename w_t, int MODE>
__global__ void conv_dacc_kernel(
    const x_t* __restrict__ x, const w_t* __restrict__ weight, const w_t* __restrict__ bias,
    const s_t* __restrict__ state, const int* __restrict__ cu, const int64_t* __restrict__ slots,
    const x_t* __restrict__ dout, float* __restrict__ dacc,
    int n_seq, int64_t dim, int width, bool has_bias, bool silu
) {
    const int64_t t = blockIdx.x;
    const int64_t c = static_cast<int64_t>(blockIdx.y) * blockDim.x + threadIdx.x;
    if (c >= dim) {
        return;
    }
    const int seq = b_find_seq(cu, n_seq, static_cast<int>(t));
    const int start = cu[seq];
    const int pos = static_cast<int>(t) - start;
    const int64_t slot = slots[seq];
    const int tail = width - 1;
    float acc = __fadd_rn(0.0f, has_bias ? b_to_float<w_t>(bias[c]) : 0.0f);
    for (int k = 0; k < width; ++k) {
        const float win = conv_window<x_t, s_t>(x, state, slot, dim, c, start, pos, k, tail);
        acc = __fadd_rn(acc, b_product<MODE>(win, b_to_float<w_t>(weight[c * width + k])));
    }
    float d = b_to_float<x_t>(dout[t * dim + c]);
    if (silu) {
        const float s = __fdiv_rn(1.0f, __fadd_rn(1.0f, expf(-acc)));
        d = __fmul_rn(d, __fmul_rn(s, __fadd_rn(1.0f, __fmul_rn(acc, __fsub_rn(1.0f, s)))));
    }
    dacc[t * dim + c] = d;
}

// dx[t, c] for every token, and the gradient of the new state entries that hold this token.
template <typename x_t, typename w_t>
__global__ void conv_dx_kernel(
    const w_t* __restrict__ weight, const int* __restrict__ cu, const x_t* __restrict__ /*unused*/,
    const float* __restrict__ dacc, const int64_t* __restrict__ slots,
    const float* __restrict__ dnew_f32, x_t* __restrict__ dx,
    int n_seq, int64_t dim, int width, int64_t n_slots
) {
    const int64_t t = blockIdx.x;
    const int64_t c = static_cast<int64_t>(blockIdx.y) * blockDim.x + threadIdx.x;
    if (c >= dim) {
        return;
    }
    const int seq = b_find_seq(cu, n_seq, static_cast<int>(t));
    const int start = cu[seq];
    const int len = cu[seq + 1] - start;
    const int pos = static_cast<int>(t) - start;
    const int tail = width - 1;
    // this token is window entry W - 1 of output pos, entry W - 2 of output pos + 1, ...
    float acc = 0.0f;
    bool first = true;
    for (int j = 0; j < width; ++j) {
        if (pos + j < len) {
            const float term = __fmul_rn(dacc[(t + j) * dim + c], b_to_float<w_t>(weight[c * width + (width - 1 - j)]));
            acc = first ? term : __fadd_rn(acc, term);
            first = false;
        }
    }
    // new state entry j is v[len + j]; this token is v[tail + pos]
    const int j_state = tail + pos - len;
    if (j_state >= 0 && j_state < tail) {
        const float pass = dnew_f32[(slots[seq] * dim + c) * tail + j_state];
        acc = first ? pass : __fadd_rn(acc, pass);
        first = false;
    }
    dx[t * dim + c] = b_from_float<x_t>(first ? 0.0f : acc);
}

// Gradient of the cached state entries of each touched slot.
template <typename s_t, typename w_t>
__global__ void conv_dstate_kernel(
    const w_t* __restrict__ weight, const int* __restrict__ cu, const int64_t* __restrict__ slots,
    const float* __restrict__ dacc, const float* __restrict__ dnew_f32, s_t* __restrict__ dstate,
    int64_t dim, int width
) {
    const int seq = blockIdx.x;
    const int64_t c = static_cast<int64_t>(blockIdx.y) * blockDim.x + threadIdx.x;
    if (c >= dim) {
        return;
    }
    const int start = cu[seq];
    const int len = cu[seq + 1] - start;
    if (len <= 0) {
        return;  // an empty sequence leaves its slot untouched: the pass-through copy stands
    }
    const int64_t slot = slots[seq];
    const int tail = width - 1;
    for (int v = 0; v < tail; ++v) {
        // cached entry v is window entry k of output p whenever p + k == v
        float acc = 0.0f;
        bool first = true;
        for (int k = 0; k < width; ++k) {
            const int p = v - k;
            if (p >= 0 && p < len) {
                const float term = __fmul_rn(dacc[(static_cast<int64_t>(start) + p) * dim + c],
                                             b_to_float<w_t>(weight[c * width + k]));
                acc = first ? term : __fadd_rn(acc, term);
                first = false;
            }
        }
        // the new state entry j = v - len is the cached entry v itself when v >= len
        const int j = v - len;
        if (j >= 0 && j < tail) {
            const float pass = dnew_f32[(slot * dim + c) * tail + j];
            acc = first ? pass : __fadd_rn(acc, pass);
            first = false;
        }
        dstate[(slot * dim + c) * tail + v] = b_from_float<s_t>(first ? 0.0f : acc);
    }
}

// dweight[c, k], dbias[c]: ascending-token left fold, one thread per channel.
template <typename x_t, typename s_t, typename w_t>
__global__ void conv_dweight_kernel(
    const x_t* __restrict__ x, const s_t* __restrict__ state, const int* __restrict__ cu,
    const int64_t* __restrict__ slots, const float* __restrict__ dacc,
    float* __restrict__ dweight, float* __restrict__ dbias,
    int n_seq, int64_t tokens, int64_t dim, int width
) {
    const int64_t c = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (c >= dim) {
        return;
    }
    const int tail = width - 1;
    float dw[kMaxWidth];
    for (int k = 0; k < width; ++k) {
        dw[k] = 0.0f;
    }
    float db = 0.0f;
    bool first = true;
    for (int seq = 0; seq < n_seq; ++seq) {
        const int start = cu[seq];
        const int len = cu[seq + 1] - start;
        const int64_t slot = slots[seq];
        for (int pos = 0; pos < len; ++pos) {
            const float d = dacc[(static_cast<int64_t>(start) + pos) * dim + c];
            for (int k = 0; k < width; ++k) {
                const float win = conv_window<x_t, s_t>(x, state, slot, dim, c, start, pos, k, tail);
                const float term = __fmul_rn(d, win);
                dw[k] = first ? term : __fadd_rn(dw[k], term);
            }
            db = first ? d : __fadd_rn(db, d);
            first = false;
        }
    }
    for (int k = 0; k < width; ++k) {
        dweight[c * width + k] = dw[k];
    }
    dbias[c] = db;
}

// ---- gates and L2 norm -------------------------------------------------------

template <typename x_t>
__global__ void l2_backward_kernel(
    const x_t* __restrict__ qkv, const float* __restrict__ dq, const float* __restrict__ dk,
    x_t* __restrict__ dqkv, int64_t tokens, int heads, int head_dim, int64_t row_stride,
    float scale, bool normalize
) {
    const int lane = threadIdx.x & 31;
    const int64_t warp = static_cast<int64_t>(blockIdx.x) * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (warp >= tokens * heads * 2) {
        return;
    }
    const int64_t t = warp / (2 * heads);
    const int r = static_cast<int>(warp % (2 * heads));
    const bool is_k = r >= heads;
    const int h = is_k ? r - heads : r;
    const int64_t off = t * row_stride + (is_k ? heads * head_dim : 0) + h * head_dim;
    const x_t* x = qkv + off;
    const float* dy = (is_k ? dk : dq) + (t * heads + h) * head_dim;
    x_t* out = dqkv + off;

    if (!normalize) {
        for (int i = lane; i < head_dim; i += 32) {
            const float d = is_k ? dy[i] : __fmul_rn(dy[i], scale);
            out[i] = b_from_float<x_t>(d);
        }
        return;
    }
    float sq = 0.0f;
    float dot = 0.0f;
    bool first = true;
    for (int i = lane; i < head_dim; i += 32) {
        const float v = b_to_float<x_t>(x[i]);
        const float d = is_k ? dy[i] : __fmul_rn(dy[i], scale);
        const float s2 = __fmul_rn(v, v);
        const float p = __fmul_rn(d, v);
        sq = first ? s2 : __fadd_rn(sq, s2);
        dot = first ? p : __fadd_rn(dot, p);
        first = false;
    }
    for (int offset = 16; offset > 0; offset >>= 1) {
        sq = __fadd_rn(sq, __shfl_xor_sync(kFullMask, sq, offset));
        dot = __fadd_rn(dot, __shfl_xor_sync(kFullMask, dot, offset));
    }
    const float n = __fsqrt_rn(__fadd_rn(sq, kL2Eps));
    const float n3 = __fmul_rn(__fmul_rn(n, n), n);
    const float coeff = __fdiv_rn(dot, n3);
    for (int i = lane; i < head_dim; i += 32) {
        const float v = b_to_float<x_t>(x[i]);
        const float d = is_k ? dy[i] : __fmul_rn(dy[i], scale);
        out[i] = b_from_float<x_t>(__fsub_rn(__fdiv_rn(d, n), __fmul_rn(v, coeff)));
    }
}

template <typename x_t, typename p_t>
__global__ void gates_backward_kernel(
    const x_t* __restrict__ a, const x_t* __restrict__ b, const p_t* __restrict__ A_log,
    const p_t* __restrict__ dt_bias, const float* __restrict__ dg, const float* __restrict__ dbeta,
    x_t* __restrict__ da, x_t* __restrict__ db, float* __restrict__ dA_rows,
    float* __restrict__ ddt_rows, int64_t n, int heads
) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    const int h = static_cast<int>(i % heads);
    const float x = __fadd_rn(b_to_float<x_t>(a[i]), b_to_float<p_t>(dt_bias[h]));
    const bool big = x > kSoftplusThreshold;
    const float sp = big ? x : log1pf(expf(x));
    const float sig = __fdiv_rn(1.0f, __fadd_rn(1.0f, expf(-x)));
    const float neg_decay = -expf(b_to_float<p_t>(A_log[h]));
    const float dxs = __fmul_rn(__fmul_rn(dg[i], neg_decay), big ? 1.0f : sig);
    da[i] = b_from_float<x_t>(dxs);
    ddt_rows[i] = dxs;
    dA_rows[i] = __fmul_rn(dg[i], __fmul_rn(neg_decay, sp));
    const float beta = __fdiv_rn(1.0f, __fadd_rn(1.0f, expf(-b_to_float<x_t>(b[i]))));
    db[i] = b_from_float<x_t>(__fmul_rn(dbeta[i], __fmul_rn(beta, __fsub_rn(1.0f, beta))));
}

}  // namespace

void gdn_conv_backward_cuda(
    torch::Tensor x, torch::Tensor weight, c10::optional<torch::Tensor> bias, torch::Tensor state,
    torch::Tensor cu_seqlens, torch::Tensor slots, torch::Tensor dout, torch::Tensor dnew_state_f32,
    torch::Tensor dacc, torch::Tensor dx, torch::Tensor dstate, torch::Tensor dweight_f32,
    torch::Tensor dbias_f32, bool silu, int64_t product_round
) {
    const int64_t tokens = x.size(0);
    const int64_t dim = x.size(1);
    const int n_seq = static_cast<int>(slots.size(0));
    const int width = static_cast<int>(weight.size(1));
    TORCH_CHECK(width <= kMaxWidth, "conv width must be <= ", kMaxWidth);
    if (tokens == 0) {
        return;
    }
#if !defined(USE_ROCM)
    const c10::cuda::CUDAGuard device_guard(x.device());
#endif
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    dim3 block(kThreads);
    dim3 grid(static_cast<unsigned>(tokens), static_cast<unsigned>((dim + kThreads - 1) / kThreads));
    dim3 grid_seq(static_cast<unsigned>(n_seq), static_cast<unsigned>((dim + kThreads - 1) / kThreads));
    const bool has_bias = bias.has_value();
    AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, x.scalar_type(), "gdn_conv_bwd_x", [&] {
        using x_t = scalar_t;
        AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, state.scalar_type(), "gdn_conv_bwd_s", [&] {
            using s_t = scalar_t;
            AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, weight.scalar_type(), "gdn_conv_bwd_w", [&] {
                using w_t = scalar_t;
                auto run_dacc = [&](auto mode) {
                    conv_dacc_kernel<x_t, s_t, w_t, decltype(mode)::value><<<grid, block, 0, stream>>>(
                        x.data_ptr<x_t>(), weight.data_ptr<w_t>(), has_bias ? bias->data_ptr<w_t>() : nullptr,
                        state.data_ptr<s_t>(), cu_seqlens.data_ptr<int>(), slots.data_ptr<int64_t>(),
                        dout.data_ptr<x_t>(), dacc.data_ptr<float>(), n_seq, dim, width, has_bias, silu);
#if !defined(USE_ROCM)
                    C10_CUDA_KERNEL_LAUNCH_CHECK();
#endif
                };
                if (product_round == kProductBf16) {
                    run_dacc(std::integral_constant<int, kProductBf16>{});
                } else if (product_round == kProductFp16) {
                    run_dacc(std::integral_constant<int, kProductFp16>{});
                } else {
                    run_dacc(std::integral_constant<int, kProductFp32>{});
                }
                conv_dx_kernel<x_t, w_t><<<grid, block, 0, stream>>>(
                    weight.data_ptr<w_t>(), cu_seqlens.data_ptr<int>(), nullptr, dacc.data_ptr<float>(),
                    slots.data_ptr<int64_t>(), dnew_state_f32.data_ptr<float>(), dx.data_ptr<x_t>(),
                    n_seq, dim, width, state.size(0));
#if !defined(USE_ROCM)
                C10_CUDA_KERNEL_LAUNCH_CHECK();
#endif
                conv_dstate_kernel<s_t, w_t><<<grid_seq, block, 0, stream>>>(
                    weight.data_ptr<w_t>(), cu_seqlens.data_ptr<int>(), slots.data_ptr<int64_t>(),
                    dacc.data_ptr<float>(), dnew_state_f32.data_ptr<float>(), dstate.data_ptr<s_t>(),
                    dim, width);
#if !defined(USE_ROCM)
                C10_CUDA_KERNEL_LAUNCH_CHECK();
#endif
                conv_dweight_kernel<x_t, s_t, w_t><<<static_cast<unsigned>((dim + kThreads - 1) / kThreads), block, 0, stream>>>(
                    x.data_ptr<x_t>(), state.data_ptr<s_t>(), cu_seqlens.data_ptr<int>(),
                    slots.data_ptr<int64_t>(), dacc.data_ptr<float>(), dweight_f32.data_ptr<float>(),
                    dbias_f32.data_ptr<float>(), n_seq, tokens, dim, width);
#if !defined(USE_ROCM)
                C10_CUDA_KERNEL_LAUNCH_CHECK();
#endif
            });
        });
    });
}

void gdn_gates_l2norm_backward_cuda(
    torch::Tensor mixed_qkv, torch::Tensor a, torch::Tensor b, torch::Tensor A_log,
    torch::Tensor dt_bias, torch::Tensor dq, torch::Tensor dk, torch::Tensor dg, torch::Tensor dbeta,
    torch::Tensor dqkv, torch::Tensor da, torch::Tensor db, torch::Tensor dA_rows,
    torch::Tensor ddt_rows, int64_t heads, int64_t head_dim, double scale, bool normalize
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
    AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, mixed_qkv.scalar_type(), "gdn_gates_bwd", [&] {
        using x_t = scalar_t;
        l2_backward_kernel<x_t><<<grid, 32 * warps_per_block, 0, stream>>>(
            mixed_qkv.data_ptr<x_t>(), dq.data_ptr<float>(), dk.data_ptr<float>(), dqkv.data_ptr<x_t>(),
            tokens, static_cast<int>(heads), static_cast<int>(head_dim), mixed_qkv.size(1),
            static_cast<float>(scale), normalize);
#if !defined(USE_ROCM)
        C10_CUDA_KERNEL_LAUNCH_CHECK();
#endif
        const int64_t n = a.numel();
        AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, A_log.scalar_type(), "gdn_gates_bwd_p", [&] {
            using p_t = scalar_t;
            gates_backward_kernel<x_t, p_t><<<static_cast<unsigned>((n + 255) / 256), 256, 0, stream>>>(
                a.data_ptr<x_t>(), b.data_ptr<x_t>(), A_log.data_ptr<p_t>(), dt_bias.data_ptr<p_t>(),
                dg.data_ptr<float>(), dbeta.data_ptr<float>(), da.data_ptr<x_t>(), db.data_ptr<x_t>(),
                dA_rows.data_ptr<float>(), ddt_rows.data_ptr<float>(), n, static_cast<int>(a.size(1)));
#if !defined(USE_ROCM)
            C10_CUDA_KERNEL_LAUNCH_CHECK();
#endif
        });
    });
}
