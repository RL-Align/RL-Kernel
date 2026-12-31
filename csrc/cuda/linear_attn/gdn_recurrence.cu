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
// Gated DeltaNet FP32 token-serial canonical recurrence (RFC #954 row 20).
//
// One arithmetic for prefill, decode, cached continuation and the training forward. For each
// token of a sequence, per value head hv (q/k head hv / (HV / H)), per value row r, with the
// V-major state row S[r, 0..K-1]:
//
//   D        = S * exp(g)
//   dot_k    = R(D * k)                       delta = (v[r] - dot_k) * beta
//   U        = D + delta * k
//   out[r]   = R(U * q)  (cast to the output dtype after the sum)
//   S        = U cast to the state dtype      (rounded after EVERY token)
//
// R is the pinned reduction of row 19: lane j of a warp left-folds the products of elements
// j, j + 32, j + 64, ... in increasing order, the 32 partial sums combine by the xor
// butterfly 16, 8, 4, 2, 1. All multiplies, adds and subtracts are explicit IEEE
// round-to-nearest intrinsics (no FMA contraction). One warp owns one (sequence, value head,
// value row) for the whole sequence and keeps the state row in registers, so the result of a
// token depends only on the earlier tokens of its sequence: the output and the state are
// invariant to chunk boundaries, to how sequences are packed, to batch composition and to the
// state slot. The state bank is written out of place.
// ---------------------------------------------------------------------------

namespace {

constexpr unsigned kFullMask = 0xffffffffu;
constexpr int kWarpsPerBlock = 4;

template <typename T>
__device__ __forceinline__ float r_to_float(T v) {
    return static_cast<float>(v);
}
template <>
__device__ __forceinline__ float r_to_float<at::Half>(at::Half v) {
    return __half2float(*reinterpret_cast<const __half*>(&v));
}
template <>
__device__ __forceinline__ float r_to_float<at::BFloat16>(at::BFloat16 v) {
    return __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&v));
}
template <typename T>
__device__ __forceinline__ T r_from_float(float v) {
    return static_cast<T>(v);
}
template <>
__device__ __forceinline__ at::Half r_from_float<at::Half>(float v) {
    __half h = __float2half_rn(v);
    return *reinterpret_cast<at::Half*>(&h);
}
template <>
__device__ __forceinline__ at::BFloat16 r_from_float<at::BFloat16>(float v) {
    __nv_bfloat16 b = __float2bfloat16_rn(v);
    return *reinterpret_cast<at::BFloat16*>(&b);
}

__device__ __forceinline__ float warp_butterfly(float v) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        v = __fadd_rn(v, __shfl_xor_sync(kFullMask, v, offset));
    }
    return v;
}

template <int KPL, typename v_t, typename s_t, typename o_t>
__global__ void gdn_recurrence_kernel(
    const float* __restrict__ q,       // [T, H, K]
    const float* __restrict__ k,       // [T, H, K]
    const v_t* __restrict__ v,         // [T, HV, V]
    const float* __restrict__ g,       // [T, HV]
    const float* __restrict__ beta,    // [T, HV]
    const s_t* __restrict__ state,     // [slots, HV, V, K]
    const int* __restrict__ cu,        // [N + 1]
    const int64_t* __restrict__ slots, // [N]
    o_t* __restrict__ out,             // [T, HV, V]
    s_t* __restrict__ new_state,
    s_t* __restrict__ ckpt,            // [N, nchunks, HV, V, K] state before token j * interval, or null
    int ckpt_interval,
    int nchunks,
    int heads,
    int hv_heads,
    int v_dim
) {
    constexpr int K = KPL * 32;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int row = blockIdx.x * kWarpsPerBlock + warp;
    const int hv = blockIdx.y;
    const int seq = blockIdx.z;
    if (row >= v_dim) {
        return;
    }
    const int start = cu[seq];
    const int end = cu[seq + 1];
    if (end <= start) {
        return;
    }
    const int64_t slot = slots[seq];
    const int64_t base = ((slot * hv_heads + hv) * v_dim + row) * K;
    const int head = hv / (hv_heads / heads);

    float S[KPL];
#pragma unroll
    for (int i = 0; i < KPL; ++i) {
        S[i] = r_to_float<s_t>(state[base + lane + 32 * i]);
    }

    for (int t = start; t < end; ++t) {
        if (ckpt != nullptr && ((t - start) % ckpt_interval) == 0) {
            const int64_t cbase =
                ((((static_cast<int64_t>(seq) * nchunks + (t - start) / ckpt_interval) * hv_heads + hv) * v_dim + row) * K);
#pragma unroll
            for (int i = 0; i < KPL; ++i) {
                ckpt[cbase + lane + 32 * i] = r_from_float<s_t>(S[i]);
            }
        }
        const float decay = expf(g[static_cast<int64_t>(t) * hv_heads + hv]);
        const float b = beta[static_cast<int64_t>(t) * hv_heads + hv];
        const float vv = r_to_float<v_t>(v[(static_cast<int64_t>(t) * hv_heads + hv) * v_dim + row]);
        const float* kp = k + (static_cast<int64_t>(t) * heads + head) * K;
        const float* qp = q + (static_cast<int64_t>(t) * heads + head) * K;

        float D[KPL];
        float kv[KPL];
        float qv[KPL];
        float partial = 0.0f;
#pragma unroll
        for (int i = 0; i < KPL; ++i) {
            D[i] = __fmul_rn(S[i], decay);
            kv[i] = kp[lane + 32 * i];
            qv[i] = qp[lane + 32 * i];
            const float p = __fmul_rn(D[i], kv[i]);
            partial = (i == 0) ? p : __fadd_rn(partial, p);
        }
        const float dot_k = warp_butterfly(partial);
        const float delta = __fmul_rn(__fsub_rn(vv, dot_k), b);

        float opart = 0.0f;
#pragma unroll
        for (int i = 0; i < KPL; ++i) {
            const float u = __fadd_rn(D[i], __fmul_rn(delta, kv[i]));
            const float p = __fmul_rn(u, qv[i]);
            opart = (i == 0) ? p : __fadd_rn(opart, p);
            // the state store rounds, and the rounded value is what the next token reads
            S[i] = r_to_float<s_t>(r_from_float<s_t>(u));
        }
        const float o = warp_butterfly(opart);
        if (lane == 0) {
            out[(static_cast<int64_t>(t) * hv_heads + hv) * v_dim + row] = r_from_float<o_t>(o);
        }
    }
#pragma unroll
    for (int i = 0; i < KPL; ++i) {
        new_state[base + lane + 32 * i] = r_from_float<s_t>(S[i]);
    }
}

template <int KPL, typename v_t, typename s_t, typename o_t>
void launch(
    const torch::Tensor& q, const torch::Tensor& k, const torch::Tensor& v,
    const torch::Tensor& g, const torch::Tensor& beta, const torch::Tensor& state,
    const torch::Tensor& cu, const torch::Tensor& slots, torch::Tensor& out,
    torch::Tensor& new_state, torch::Tensor& ckpt, int interval, int nchunks
) {
    const int heads = static_cast<int>(q.size(1));
    const int hv_heads = static_cast<int>(v.size(1));
    const int v_dim = static_cast<int>(v.size(2));
    dim3 grid(static_cast<unsigned>((v_dim + kWarpsPerBlock - 1) / kWarpsPerBlock),
              static_cast<unsigned>(hv_heads), static_cast<unsigned>(slots.size(0)));
    gdn_recurrence_kernel<KPL, v_t, s_t, o_t><<<grid, 32 * kWarpsPerBlock, 0, at::cuda::getCurrentCUDAStream()>>>(
        q.data_ptr<float>(), k.data_ptr<float>(), v.data_ptr<v_t>(), g.data_ptr<float>(),
        beta.data_ptr<float>(), state.data_ptr<s_t>(), cu.data_ptr<int>(),
        slots.data_ptr<int64_t>(), out.data_ptr<o_t>(), new_state.data_ptr<s_t>(),
        ckpt.numel() ? ckpt.data_ptr<s_t>() : nullptr, interval, nchunks,
        heads, hv_heads, v_dim);
#if !defined(USE_ROCM)
    C10_CUDA_KERNEL_LAUNCH_CHECK();
#endif
}

template <typename v_t, typename s_t, typename o_t>
void dispatch_k(
    const torch::Tensor& q, const torch::Tensor& k, const torch::Tensor& v,
    const torch::Tensor& g, const torch::Tensor& beta, const torch::Tensor& state,
    const torch::Tensor& cu, const torch::Tensor& slots, torch::Tensor& out,
    torch::Tensor& new_state, torch::Tensor& ckpt, int interval, int nchunks
) {
    switch (q.size(2)) {
        case 64: launch<2, v_t, s_t, o_t>(q, k, v, g, beta, state, cu, slots, out, new_state, ckpt, interval, nchunks); break;
        case 128: launch<4, v_t, s_t, o_t>(q, k, v, g, beta, state, cu, slots, out, new_state, ckpt, interval, nchunks); break;
        case 256: launch<8, v_t, s_t, o_t>(q, k, v, g, beta, state, cu, slots, out, new_state, ckpt, interval, nchunks); break;
        default: TORCH_CHECK(false, "head_dim must be 64, 128 or 256");
    }
}

template <typename v_t, typename s_t>
void dispatch_out(
    const torch::Tensor& q, const torch::Tensor& k, const torch::Tensor& v,
    const torch::Tensor& g, const torch::Tensor& beta, const torch::Tensor& state,
    const torch::Tensor& cu, const torch::Tensor& slots, torch::Tensor& out,
    torch::Tensor& new_state, torch::Tensor& ckpt, int interval, int nchunks
) {
    if (out.scalar_type() == torch::kFloat32) {
        dispatch_k<v_t, s_t, float>(q, k, v, g, beta, state, cu, slots, out, new_state, ckpt, interval, nchunks);
    } else {
        // output is cast to the dtype of v (BF16 / FP16)
        dispatch_k<v_t, s_t, v_t>(q, k, v, g, beta, state, cu, slots, out, new_state, ckpt, interval, nchunks);
    }
}

}  // namespace

void gdn_recurrence_token_serial_cuda(
    torch::Tensor q, torch::Tensor k, torch::Tensor v, torch::Tensor g, torch::Tensor beta,
    torch::Tensor state, torch::Tensor cu_seqlens, torch::Tensor slots, torch::Tensor out,
    torch::Tensor new_state, torch::Tensor ckpt, int64_t interval, int64_t nchunks
) {
    if (slots.size(0) == 0 || v.size(0) == 0) {
        return;
    }
#if !defined(USE_ROCM)
    const c10::cuda::CUDAGuard device_guard(q.device());
#endif
    AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, v.scalar_type(), "gdn_recurrence_v", [&] {
        using v_t = scalar_t;
        AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, state.scalar_type(), "gdn_recurrence_s", [&] {
            using s_t = scalar_t;
            dispatch_out<v_t, s_t>(q, k, v, g, beta, state, cu_seqlens, slots, out, new_state, ckpt,
                                   static_cast<int>(interval), static_cast<int>(nchunks));
        });
    });
}
