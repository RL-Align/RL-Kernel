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
// Deterministic backward of the Gated DeltaNet token-serial recurrence (RFC #954 row 21, part 2).
//
// One block per (sequence, value head), 128 threads. The forward saves the state before every
// `interval`-th token (ckpt). The backward walks the chunks from the last to the first:
//   1. replay: warp w re-runs the forward arithmetic of gdn_recurrence.cu (the same lane-strided
//      fold, xor butterfly, explicit IEEE intrinsics and per-token state rounding) for rows
//      w, w + 4, ... from the checkpoint and stores the state before every token of the chunk and
//      a_r = R(D * k) in global scratch. The replayed states are bit-identical to the forward
//      states, so the gradients do not depend on `interval`.
//   2. reverse: thread r owns value row r (128 state-gradient values in registers) and walks the
//      tokens of the chunk backwards. With D = S * decay, delta = (v - a) * beta, U = D + delta * k:
//        dU[r, k]  = dS[r, k] + dO[r] * q[k]
//        ddelta[r] = fold_k dU[r, k] * k[k]            (ascending k)
//        dv[r]     = ddelta * beta;   da = -dv[r];   dbeta[r] = ddelta * (v - a)
//        dD[r, k]  = dU[r, k] + da * k[k];   dS_prev[r, k] = dD[r, k] * decay
//        ddecay[r] = fold_k dD[r, k] * S[r, k];  dg = decay * fold_r ddecay[r]
//        dq[k]     = fold_r dO[r] * U[r, k];     dk[k] = fold_r (dU[r, k] * delta[r] + da[r] * D[r, k])
//      Every fold is ascending (k per thread, r per column in shared memory), no atomics. The
//      gradient of the per-token state rounding is the identity. dq / dk are per value head; the
//      caller adds the value heads of a q/k head in ascending order.
// ---------------------------------------------------------------------------

namespace {

constexpr unsigned kFullMask = 0xffffffffu;
constexpr int kRows = 128;   // value rows = threads per block
constexpr int kCols = 128;   // key dim
constexpr int kPad = kCols + 1;

template <typename T>
__device__ __forceinline__ float rb_to_float(T v) {
    return static_cast<float>(v);
}
template <>
__device__ __forceinline__ float rb_to_float<at::Half>(at::Half v) {
    return __half2float(*reinterpret_cast<const __half*>(&v));
}
template <>
__device__ __forceinline__ float rb_to_float<at::BFloat16>(at::BFloat16 v) {
    return __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&v));
}
template <typename T>
__device__ __forceinline__ T rb_from_float(float v) {
    return static_cast<T>(v);
}
template <>
__device__ __forceinline__ at::Half rb_from_float<at::Half>(float v) {
    __half h = __float2half_rn(v);
    return *reinterpret_cast<at::Half*>(&h);
}
template <>
__device__ __forceinline__ at::BFloat16 rb_from_float<at::BFloat16>(float v) {
    __nv_bfloat16 b = __float2bfloat16_rn(v);
    return *reinterpret_cast<at::BFloat16*>(&b);
}

__device__ __forceinline__ float rb_butterfly(float v) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        v = __fadd_rn(v, __shfl_xor_sync(kFullMask, v, offset));
    }
    return v;
}

template <typename s_t>
__global__ void gdn_recurrence_bwd_kernel(
    const float* __restrict__ q,        // [T, H, K]
    const float* __restrict__ k,        // [T, H, K]
    const float* __restrict__ v,        // [T, HV, V] widened to FP32 by the caller
    const float* __restrict__ g,        // [T, HV]
    const float* __restrict__ beta,     // [T, HV]
    const float* __restrict__ dout,     // [T, HV, V]
    const s_t* __restrict__ ckpt,       // [N, nchunks, HV, V, K]
    const float* __restrict__ dnew,     // [slots, HV, V, K] or null
    const int* __restrict__ cu,
    const int64_t* __restrict__ slots,
    float* __restrict__ scratch_s,      // [N * HV, interval, V, K]
    float* __restrict__ scratch_a,      // [N * HV, interval, V]
    float* __restrict__ dq_hv,          // [T, HV, K]
    float* __restrict__ dk_hv,          // [T, HV, K]
    float* __restrict__ dv,             // [T, HV, V]
    float* __restrict__ dg,             // [T, HV]
    float* __restrict__ dbeta,          // [T, HV]
    float* __restrict__ dstate,         // [slots, HV, V, K]
    int heads, int hv_heads, int interval, int nchunks
) {
    extern __shared__ float smem[];
    float* red_q = smem;                       // [kRows][kPad]
    float* red_k = smem + kRows * kPad;        // [kRows][kPad]
    float* red_s = smem + 2 * kRows * kPad;    // [2][kRows]

    const int seq = blockIdx.x;
    const int hv = blockIdx.y;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int start = cu[seq];
    const int len = cu[seq + 1] - start;
    if (len <= 0) {
        return;
    }
    const int64_t slot = slots[seq];
    const int head = hv / (hv_heads / heads);
    const int64_t row_base = ((slot * hv_heads + hv) * kRows + tid) * kCols;

    float dS[kCols];
#pragma unroll
    for (int x = 0; x < kCols; ++x) {
        dS[x] = (dnew != nullptr) ? dnew[row_base + x] : 0.0f;
    }

    const int64_t blk = static_cast<int64_t>(seq) * hv_heads + hv;
    float* sS = scratch_s + blk * interval * kRows * kCols;
    float* sA = scratch_a + blk * interval * kRows;
    const int nch = (len + interval - 1) / interval;

    for (int c = nch - 1; c >= 0; --c) {
        const int c0 = c * interval;
        const int n = min(len - c0, interval);

        // ---- 1. replay the forward arithmetic of this chunk -------------------------------
        for (int m = 0; m < kRows / 4; ++m) {
            const int r = warp + 4 * m;
            float S[4];
            const int64_t cb = ((((static_cast<int64_t>(seq) * nchunks + c) * hv_heads + hv) * kRows + r) * kCols);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                S[i] = rb_to_float<s_t>(ckpt[cb + lane + 32 * i]);
            }
            for (int ti = 0; ti < n; ++ti) {
                const int t = start + c0 + ti;
                const float decay = expf(g[static_cast<int64_t>(t) * hv_heads + hv]);
                const float b = beta[static_cast<int64_t>(t) * hv_heads + hv];
                const float vv = v[(static_cast<int64_t>(t) * hv_heads + hv) * kRows + r];
                const float* kp = k + (static_cast<int64_t>(t) * heads + head) * kCols;
                float D[4];
                float kv[4];
                float partial = 0.0f;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    sS[(static_cast<int64_t>(ti) * kRows + r) * kCols + lane + 32 * i] = S[i];
                    D[i] = __fmul_rn(S[i], decay);
                    kv[i] = kp[lane + 32 * i];
                    const float p = __fmul_rn(D[i], kv[i]);
                    partial = (i == 0) ? p : __fadd_rn(partial, p);
                }
                const float dot_k = rb_butterfly(partial);
                if (lane == 0) {
                    sA[static_cast<int64_t>(ti) * kRows + r] = dot_k;
                }
                const float delta = __fmul_rn(__fsub_rn(vv, dot_k), b);
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float u = __fadd_rn(D[i], __fmul_rn(delta, kv[i]));
                    S[i] = rb_to_float<s_t>(rb_from_float<s_t>(u));
                }
            }
        }
        __syncthreads();

        // ---- 2. reverse over the tokens of the chunk --------------------------------------
        for (int ti = n - 1; ti >= 0; --ti) {
            const int t = start + c0 + ti;
            const int64_t tg = static_cast<int64_t>(t) * hv_heads + hv;
            const float decay = expf(g[tg]);
            const float b = beta[tg];
            const float vv = v[tg * kRows + tid];
            const float dO = dout[tg * kRows + tid];
            const float a = sA[static_cast<int64_t>(ti) * kRows + tid];
            const float delta = __fmul_rn(__fsub_rn(vv, a), b);
            const float* kp = k + (static_cast<int64_t>(t) * heads + head) * kCols;
            const float* qp = q + (static_cast<int64_t>(t) * heads + head) * kCols;
            const float* srow = sS + (static_cast<int64_t>(ti) * kRows + tid) * kCols;

            float ddelta = 0.0f;
#pragma unroll
            for (int x = 0; x < kCols; ++x) {
                const float du = __fadd_rn(dS[x], __fmul_rn(dO, qp[x]));
                const float term = __fmul_rn(du, kp[x]);
                ddelta = (x == 0) ? term : __fadd_rn(ddelta, term);
            }
            const float dv_r = __fmul_rn(ddelta, b);
            const float da = -dv_r;
            const float dbeta_r = __fmul_rn(ddelta, __fsub_rn(vv, a));

            float ddecay = 0.0f;
#pragma unroll
            for (int x = 0; x < kCols; ++x) {
                const float sp = srow[x];
                const float d = __fmul_rn(sp, decay);
                const float u = __fadd_rn(d, __fmul_rn(delta, kp[x]));
                const float du = __fadd_rn(dS[x], __fmul_rn(dO, qp[x]));
                const float dd = __fadd_rn(du, __fmul_rn(da, kp[x]));
                const float term = __fmul_rn(dd, sp);
                ddecay = (x == 0) ? term : __fadd_rn(ddecay, term);
                red_q[tid * kPad + x] = __fmul_rn(dO, u);
                red_k[tid * kPad + x] = __fadd_rn(__fmul_rn(du, delta), __fmul_rn(da, d));
                dS[x] = __fmul_rn(dd, decay);
            }
            red_s[tid] = ddecay;
            red_s[kRows + tid] = dbeta_r;
            dv[tg * kRows + tid] = dv_r;
            __syncthreads();

            float aq = 0.0f;
            float ak = 0.0f;
            for (int r = 0; r < kRows; ++r) {
                const float xq = red_q[r * kPad + tid];
                const float xk = red_k[r * kPad + tid];
                aq = (r == 0) ? xq : __fadd_rn(aq, xq);
                ak = (r == 0) ? xk : __fadd_rn(ak, xk);
            }
            dq_hv[tg * kCols + tid] = aq;
            dk_hv[tg * kCols + tid] = ak;
            if (tid < 2) {
                float total = 0.0f;
                for (int r = 0; r < kRows; ++r) {
                    const float x = red_s[tid * kRows + r];
                    total = (r == 0) ? x : __fadd_rn(total, x);
                }
                if (tid == 0) {
                    dg[tg] = __fmul_rn(total, decay);
                } else {
                    dbeta[tg] = total;
                }
            }
            __syncthreads();
        }
    }
#pragma unroll
    for (int x = 0; x < kCols; ++x) {
        dstate[row_base + x] = dS[x];
    }
}

}  // namespace

void gdn_recurrence_backward_cuda(
    torch::Tensor q, torch::Tensor k, torch::Tensor v, torch::Tensor g, torch::Tensor beta,
    torch::Tensor dout, torch::Tensor ckpt, c10::optional<torch::Tensor> dnew, torch::Tensor cu_seqlens,
    torch::Tensor slots, torch::Tensor scratch_s, torch::Tensor scratch_a, torch::Tensor dq_hv,
    torch::Tensor dk_hv, torch::Tensor dv, torch::Tensor dg, torch::Tensor dbeta, torch::Tensor dstate,
    int64_t interval, int64_t nchunks
) {
    if (slots.size(0) == 0 || q.size(0) == 0) {
        return;
    }
#if !defined(USE_ROCM)
    const c10::cuda::CUDAGuard device_guard(q.device());
#endif
    const size_t smem = (2 * kRows * kPad + 2 * kRows) * sizeof(float);
    dim3 grid(static_cast<unsigned>(slots.size(0)), static_cast<unsigned>(v.size(1)));
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, ckpt.scalar_type(), "gdn_recurrence_bwd", [&] {
        using s_t = scalar_t;
        // about 130 KB per block: fails closed on a GPU without that much opt-in shared memory
#if !defined(USE_ROCM)
        C10_CUDA_CHECK(cudaFuncSetAttribute(
            gdn_recurrence_bwd_kernel<s_t>, cudaFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<int>(smem)));
#else
        cudaFuncSetAttribute(gdn_recurrence_bwd_kernel<s_t>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                             static_cast<int>(smem));
#endif
        gdn_recurrence_bwd_kernel<s_t><<<grid, kRows, smem, stream>>>(
            q.data_ptr<float>(), k.data_ptr<float>(), v.data_ptr<float>(), g.data_ptr<float>(),
            beta.data_ptr<float>(), dout.data_ptr<float>(), ckpt.data_ptr<s_t>(),
            dnew.has_value() ? dnew->data_ptr<float>() : nullptr, cu_seqlens.data_ptr<int>(),
            slots.data_ptr<int64_t>(), scratch_s.data_ptr<float>(), scratch_a.data_ptr<float>(),
            dq_hv.data_ptr<float>(), dk_hv.data_ptr<float>(), dv.data_ptr<float>(), dg.data_ptr<float>(),
            dbeta.data_ptr<float>(), dstate.data_ptr<float>(), static_cast<int>(q.size(1)),
            static_cast<int>(v.size(1)), static_cast<int>(interval), static_cast<int>(nchunks));
#if !defined(USE_ROCM)
        C10_CUDA_KERNEL_LAUNCH_CHECK();
#endif
    });
}
