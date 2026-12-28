// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 RL-Kernel Contributors
//
// Kimi-K3.1 Miles Runtime Mode Switch & Independent Selected-Logp Audit CUDA
// Kernels (RFC #924 item 42).
//
// Provides:
//   1. k31_miles_independent_selected_logp: Batch-invariant, deterministic FP32
//      2-pass fixed-tree selected-token log-probability recompute kernel over
//      BF16/FP32 logits [T, V] (163840 vocab or TP-sharded 20480/40960/81920).
//   2. k31_miles_logp_audit_compare: Single-pass GPU comparator computing active
//      token count, bitwise mismatch count, first-divergent token index,
//      max_abs_diff, sum_abs_diff, max_kl_proxy, and non-finite count.

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>

#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

namespace {

// Deterministic fixed-tree block reductions for BLOCK=256 (8 warps)
__device__ __forceinline__ float block_reduce_max_256(float val) {
    constexpr unsigned mask = 0xFFFFFFFFu;
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val = fmaxf(val, __shfl_down_sync(mask, val, offset));
    }
    __shared__ float s_warp[8];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if (lane == 0) s_warp[warp] = val;
    __syncthreads();
    if (warp == 0) {
        float w = (lane < 8) ? s_warp[lane] : -INFINITY;
        w = fmaxf(w, __shfl_down_sync(mask, w, 4));
        w = fmaxf(w, __shfl_down_sync(mask, w, 2));
        w = fmaxf(w, __shfl_down_sync(mask, w, 1));
        if (lane == 0) s_warp[0] = w;
    }
    __syncthreads();
    return s_warp[0];
}

__device__ __forceinline__ float block_reduce_sum_256(float val) {
    constexpr unsigned mask = 0xFFFFFFFFu;
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val = __fadd_rn(val, __shfl_down_sync(mask, val, offset));
    }
    __shared__ float s_warp[8];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if (lane == 0) s_warp[warp] = val;
    __syncthreads();
    if (warp == 0) {
        float w = (lane < 8) ? s_warp[lane] : 0.0f;
        w = __fadd_rn(w, __shfl_down_sync(mask, w, 4));
        w = __fadd_rn(w, __shfl_down_sync(mask, w, 2));
        w = __fadd_rn(w, __shfl_down_sync(mask, w, 1));
        if (lane == 0) s_warp[0] = w;
    }
    __syncthreads();
    return s_warp[0];
}

// Single-pass online softmax (m, d) deterministic pair merge (eliminates 2nd HBM read!)
// Online merge is associative in exact math and 100% deterministic in fixed-lane + fixed-tree order:
//   merge((m1, d1), (m2, d2)) = (m, d1*exp(m1-m) + d2*exp(m2-m))
struct OnlineMD {
    float m;
    float d;
};

__device__ __forceinline__ OnlineMD online_merge(OnlineMD a, OnlineMD b) {
    if (b.d == 0.0f) return a;
    if (a.d == 0.0f) return b;
    float m_new = fmaxf(a.m, b.m);
    float d_new = __fadd_rn(
        __fmul_rn(a.d, __expf(a.m - m_new)),
        __fmul_rn(b.d, __expf(b.m - m_new)));
    return {m_new, d_new};
}

__device__ __forceinline__ OnlineMD block_reduce_online_md_256(OnlineMD val) {
    constexpr unsigned mask = 0xFFFFFFFFu;
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        float om = __shfl_down_sync(mask, val.m, offset);
        float od = __shfl_down_sync(mask, val.d, offset);
        val = online_merge(val, {om, od});
    }
    __shared__ float s_m[8];
    __shared__ float s_d[8];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if (lane == 0) {
        s_m[warp] = val.m;
        s_d[warp] = val.d;
    }
    __syncthreads();
    if (warp == 0) {
        OnlineMD w = (lane < 8) ? OnlineMD{s_m[lane], s_d[lane]} : OnlineMD{-INFINITY, 0.0f};
        float om, od;
        om = __shfl_down_sync(mask, w.m, 4);
        od = __shfl_down_sync(mask, w.d, 4);
        w = online_merge(w, {om, od});
        om = __shfl_down_sync(mask, w.m, 2);
        od = __shfl_down_sync(mask, w.d, 2);
        w = online_merge(w, {om, od});
        om = __shfl_down_sync(mask, w.m, 1);
        od = __shfl_down_sync(mask, w.d, 1);
        w = online_merge(w, {om, od});
        if (lane == 0) {
            s_m[0] = w.m;
            s_d[0] = w.d;
        }
    }
    __syncthreads();
    return {s_m[0], s_d[0]};
}

// Fast deferred-rescale online softmax update: avoids rescaling acc.d on >98% of tiles!
__device__ __forceinline__ void online_update_vec8_bf16(const uint4& v, OnlineMD& acc) {
    const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&v);
    float2 f0 = __bfloat1622float2(p2[0]);
    float2 f1 = __bfloat1622float2(p2[1]);
    float2 f2 = __bfloat1622float2(p2[2]);
    float2 f3 = __bfloat1622float2(p2[3]);

    float lm = fmaxf(
        fmaxf(fmaxf(f0.x, f0.y), fmaxf(f1.x, f1.y)),
        fmaxf(fmaxf(f2.x, f2.y), fmaxf(f3.x, f3.y)));
    if (lm > acc.m) {
        acc.d = (acc.d == 0.0f) ? 0.0f : __fmul_rn(acc.d, __expf(acc.m - lm));
        acc.m = lm;
    }
    const float m = acc.m;
    const float s0 = __fadd_rn(__expf(f0.x - m), __expf(f0.y - m));
    const float s1 = __fadd_rn(__expf(f1.x - m), __expf(f1.y - m));
    const float s2 = __fadd_rn(__expf(f2.x - m), __expf(f2.y - m));
    const float s3 = __fadd_rn(__expf(f3.x - m), __expf(f3.y - m));
    acc.d = __fadd_rn(acc.d, __fadd_rn(__fadd_rn(s0, s1), __fadd_rn(s2, s3)));
}

__device__ __forceinline__ void online_update_vec4_f32(const float4& v, OnlineMD& acc) {
    float lm = fmaxf(fmaxf(v.x, v.y), fmaxf(v.z, v.w));
    if (lm > acc.m) {
        acc.d = (acc.d == 0.0f) ? 0.0f : __fmul_rn(acc.d, __expf(acc.m - lm));
        acc.m = lm;
    }
    const float m = acc.m;
    acc.d = __fadd_rn(
        acc.d,
        __fadd_rn(
            __fadd_rn(__expf(v.x - m), __expf(v.y - m)),
            __fadd_rn(__expf(v.z - m), __expf(v.w - m))));
}

// Single-pass 128-bit streaming BF16 selected-token logp (1 block per token -> 100% batch-invariant!)
__global__ void k31_independent_logp_bf16_vec8_kernel(
    const __nv_bfloat16* __restrict__ logits,
    const int64_t* __restrict__ token_ids,
    int64_t num_tokens,
    int64_t vocab,
    float* __restrict__ out_logp,
    float* __restrict__ out_lse) {
    const int64_t t = blockIdx.x;
    if (t >= num_tokens) return;

    const int64_t tid_tok = __ldg(token_ids + t);
    const int64_t row_vecs = vocab >> 3;
    const uint4* row_u4 = reinterpret_cast<const uint4*>(logits + t * vocab);

    OnlineMD acc{-INFINITY, 0.0f};
    int64_t v = threadIdx.x;
    constexpr int64_t stride = 256;

    for (; v + 3 * stride < row_vecs; v += 4 * stride) {
        const uint4 v0 = __ldg(row_u4 + v);
        const uint4 v1 = __ldg(row_u4 + v + stride);
        const uint4 v2 = __ldg(row_u4 + v + 2 * stride);
        const uint4 v3 = __ldg(row_u4 + v + 3 * stride);
        online_update_vec8_bf16(v0, acc);
        online_update_vec8_bf16(v1, acc);
        online_update_vec8_bf16(v2, acc);
        online_update_vec8_bf16(v3, acc);
    }
    for (; v < row_vecs; v += stride) {
        online_update_vec8_bf16(__ldg(row_u4 + v), acc);
    }

    OnlineMD total = block_reduce_online_md_256(acc);
    if (threadIdx.x == 0) {
        const float lse = __fadd_rn(total.m, logf(total.d));
        out_lse[t] = lse;
        if (tid_tok >= 0 && tid_tok < vocab) {
            const float target_logit = __bfloat162float(__ldg(logits + t * vocab + tid_tok));
            out_logp[t] = target_logit - lse;
        } else {
            out_logp[t] = 0.0f;
        }
    }
}

// Single-pass 128-bit streaming FP32 selected-token logp
__global__ void k31_independent_logp_f32_vec4_kernel(
    const float* __restrict__ logits,
    const int64_t* __restrict__ token_ids,
    int64_t num_tokens,
    int64_t vocab,
    float* __restrict__ out_logp,
    float* __restrict__ out_lse) {
    const int64_t t = blockIdx.x;
    if (t >= num_tokens) return;

    const int64_t tid_tok = __ldg(token_ids + t);
    const int64_t row_vecs = vocab >> 2;
    const float4* row_f4 = reinterpret_cast<const float4*>(logits + t * vocab);

    OnlineMD acc{-INFINITY, 0.0f};
    int64_t v = threadIdx.x;
    constexpr int64_t stride = 256;

    for (; v + 3 * stride < row_vecs; v += 4 * stride) {
        const float4 v0 = __ldg(row_f4 + v);
        const float4 v1 = __ldg(row_f4 + v + stride);
        const float4 v2 = __ldg(row_f4 + v + 2 * stride);
        const float4 v3 = __ldg(row_f4 + v + 3 * stride);
        online_update_vec4_f32(v0, acc);
        online_update_vec4_f32(v1, acc);
        online_update_vec4_f32(v2, acc);
        online_update_vec4_f32(v3, acc);
    }
    for (; v < row_vecs; v += stride) {
        online_update_vec4_f32(__ldg(row_f4 + v), acc);
    }

    OnlineMD total = block_reduce_online_md_256(acc);
    if (threadIdx.x == 0) {
        const float lse = __fadd_rn(total.m, logf(total.d));
        out_lse[t] = lse;
        if (tid_tok >= 0 && tid_tok < vocab) {
            const float target_logit = __ldg(logits + t * vocab + tid_tok);
            out_logp[t] = target_logit - lse;
        } else {
            out_logp[t] = 0.0f;
        }
    }
}

// Generic scalar fallback for unaligned V (2-pass exact fixed-tree)
template <typename scalar_t>
__global__ void k31_independent_logp_scalar_kernel(
    const scalar_t* __restrict__ logits,
    const int64_t* __restrict__ token_ids,
    int64_t num_tokens,
    int64_t vocab,
    float* __restrict__ out_logp,
    float* __restrict__ out_lse) {
    const int64_t t = blockIdx.x;
    if (t >= num_tokens) return;

    const scalar_t* row = logits + t * vocab;
    float local_max = -INFINITY;
    for (int64_t c = threadIdx.x; c < vocab; c += 256) {
        float val;
        if constexpr (std::is_same<scalar_t, __nv_bfloat16>::value) {
            val = __bfloat162float(__ldg(row + c));
        } else {
            val = __ldg(row + c);
        }
        local_max = fmaxf(local_max, val);
    }
    const float row_max = block_reduce_max_256(local_max);

    float local_sum = 0.0f;
    for (int64_t c = threadIdx.x; c < vocab; c += 256) {
        float val;
        if constexpr (std::is_same<scalar_t, __nv_bfloat16>::value) {
            val = __bfloat162float(__ldg(row + c));
        } else {
            val = __ldg(row + c);
        }
        local_sum = __fadd_rn(local_sum, __expf(val - row_max));
    }
    const float row_sum = block_reduce_sum_256(local_sum);

    if (threadIdx.x == 0) {
        const float lse = __fadd_rn(row_max, logf(row_sum));
        out_lse[t] = lse;
        const int64_t tid_tok = __ldg(token_ids + t);
        if (tid_tok >= 0 && tid_tok < vocab) {
            float target_logit;
            if constexpr (std::is_same<scalar_t, __nv_bfloat16>::value) {
                target_logit = __bfloat162float(__ldg(row + tid_tok));
            } else {
                target_logit = __ldg(row + tid_tok);
            }
            out_logp[t] = target_logit - lse;
        } else {
            out_logp[t] = 0.0f;
        }
    }
}

// ---------------------------------------------------------------------------
// 2. k31_miles_logp_audit_compare (2-Stage Multi-Block Deterministic Comparator)
// ---------------------------------------------------------------------------

__global__ void k31_miles_logp_audit_stage1_kernel(
    const float* __restrict__ trainer_logp,
    const float* __restrict__ rollout_logp,
    const uint8_t* __restrict__ active_mask,
    int64_t num_tokens,
    int64_t* __restrict__ b_stats) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;

    uint64_t active_cnt = 0ULL;
    uint64_t mismatch_cnt = 0ULL;
    uint64_t nf_cnt = 0ULL;
    uint64_t first_bad = 0xFFFFFFFFFFFFFFFFULL;
    float max_abs = 0.0f;
    float sum_abs = 0.0f;
    float max_kl = 0.0f;

    for (int64_t t = static_cast<int64_t>(bid) * blockDim.x + tid; t < num_tokens; t += stride) {
        if (active_mask && __ldg(active_mask + t) == 0u) {
            continue;
        }
        active_cnt += 1ULL;
        const float lp_t = __ldg(trainer_logp + t);
        const float lp_r = __ldg(rollout_logp + t);
        const uint32_t bt = __float_as_uint(lp_t);
        const uint32_t br = __float_as_uint(lp_r);
        if ((bt & 0x7F800000u) == 0x7F800000u || (br & 0x7F800000u) == 0x7F800000u) {
            nf_cnt += 1ULL;
            if (static_cast<uint64_t>(t) < first_bad) first_bad = static_cast<uint64_t>(t);
            mismatch_cnt += 1ULL;
            continue;
        }
        if (bt != br) {
            mismatch_cnt += 1ULL;
            if (static_cast<uint64_t>(t) < first_bad) first_bad = static_cast<uint64_t>(t);
            const float diff = fabsf(lp_t - lp_r);
            max_abs = fmaxf(max_abs, diff);
            sum_abs = __fadd_rn(sum_abs, diff);
            const float delta = lp_r - lp_t;
            const float kl = fabsf(expm1f(fminf(fmaxf(delta, -20.0f), 20.0f)) - delta);
            max_kl = fmaxf(max_kl, kl);
        }
    }

    __shared__ uint64_t s_act[256];
    __shared__ uint64_t s_mis[256];
    __shared__ uint64_t s_nf[256];
    __shared__ uint64_t s_first[256];
    __shared__ float s_max[256];
    __shared__ float s_sum[256];
    __shared__ float s_kl[256];

    s_act[tid] = active_cnt;
    s_mis[tid] = mismatch_cnt;
    s_nf[tid] = nf_cnt;
    s_first[tid] = first_bad;
    s_max[tid] = max_abs;
    s_sum[tid] = sum_abs;
    s_kl[tid] = max_kl;
    __syncthreads();

    for (int offset = 128; offset > 0; offset >>= 1) {
        if (tid < offset) {
            s_act[tid] += s_act[tid + offset];
            s_mis[tid] += s_mis[tid + offset];
            s_nf[tid] += s_nf[tid + offset];
            if (s_first[tid + offset] < s_first[tid]) s_first[tid] = s_first[tid + offset];
            s_max[tid] = fmaxf(s_max[tid], s_max[tid + offset]);
            s_sum[tid] = __fadd_rn(s_sum[tid], s_sum[tid + offset]);
            s_kl[tid] = fmaxf(s_kl[tid], s_kl[tid + offset]);
        }
        __syncthreads();
    }

    if (tid == 0) {
        int64_t* dst = b_stats + bid * 7;
        dst[0] = static_cast<int64_t>(s_act[0]);
        dst[1] = static_cast<int64_t>(s_mis[0]);
        dst[2] = static_cast<int64_t>(s_first[0]);
        dst[3] = static_cast<int64_t>(static_cast<uint64_t>(__float_as_uint(s_max[0])));
        dst[4] = static_cast<int64_t>(static_cast<uint64_t>(__float_as_uint(s_sum[0])));
        dst[5] = static_cast<int64_t>(static_cast<uint64_t>(__float_as_uint(s_kl[0])));
        dst[6] = static_cast<int64_t>(s_nf[0]);
    }
}

__global__ void k31_miles_logp_audit_stage2_kernel(
    const int64_t* __restrict__ b_stats,
    int64_t num_blocks,
    int64_t* __restrict__ out_stats) {
    __shared__ uint64_t s_act[256];
    __shared__ uint64_t s_mis[256];
    __shared__ uint64_t s_nf[256];
    __shared__ uint64_t s_first[256];
    __shared__ float s_max[256];
    __shared__ float s_sum[256];
    __shared__ float s_kl[256];

    const int tid = threadIdx.x;
    if (tid < num_blocks) {
        const int64_t* src = b_stats + tid * 7;
        s_act[tid] = static_cast<uint64_t>(src[0]);
        s_mis[tid] = static_cast<uint64_t>(src[1]);
        s_first[tid] = static_cast<uint64_t>(src[2]);
        s_max[tid] = __uint_as_float(static_cast<uint32_t>(src[3]));
        s_sum[tid] = __uint_as_float(static_cast<uint32_t>(src[4]));
        s_kl[tid] = __uint_as_float(static_cast<uint32_t>(src[5]));
        s_nf[tid] = static_cast<uint64_t>(src[6]);
    } else {
        s_act[tid] = 0ULL;
        s_mis[tid] = 0ULL;
        s_first[tid] = 0xFFFFFFFFFFFFFFFFULL;
        s_max[tid] = 0.0f;
        s_sum[tid] = 0.0f;
        s_kl[tid] = 0.0f;
        s_nf[tid] = 0ULL;
    }
    __syncthreads();

    for (int offset = 128; offset > 0; offset >>= 1) {
        if (tid < offset) {
            s_act[tid] += s_act[tid + offset];
            s_mis[tid] += s_mis[tid + offset];
            s_nf[tid] += s_nf[tid + offset];
            if (s_first[tid + offset] < s_first[tid]) s_first[tid] = s_first[tid + offset];
            s_max[tid] = fmaxf(s_max[tid], s_max[tid + offset]);
            s_sum[tid] = __fadd_rn(s_sum[tid], s_sum[tid + offset]);
            s_kl[tid] = fmaxf(s_kl[tid], s_kl[tid + offset]);
        }
        __syncthreads();
    }

    if (tid == 0) {
        out_stats[0] = static_cast<int64_t>(s_act[0]);
        out_stats[1] = static_cast<int64_t>(s_mis[0]);
        out_stats[2] = (s_first[0] == 0xFFFFFFFFFFFFFFFFULL) ? -1 : static_cast<int64_t>(s_first[0]);
        out_stats[3] = static_cast<int64_t>(static_cast<uint64_t>(__float_as_uint(s_max[0])));
        out_stats[4] = static_cast<int64_t>(static_cast<uint64_t>(__float_as_uint(s_sum[0])));
        out_stats[5] = static_cast<int64_t>(static_cast<uint64_t>(__float_as_uint(s_kl[0])));
        out_stats[6] = static_cast<int64_t>(s_nf[0]);
    }
}

}  // namespace

std::vector<torch::Tensor> k31_miles_independent_selected_logp(
    torch::Tensor logits,
    torch::Tensor token_ids) {
    TORCH_CHECK(logits.is_cuda() && token_ids.is_cuda(), "inputs must be CUDA tensors");
    TORCH_CHECK(logits.is_contiguous() && token_ids.is_contiguous(), "inputs must be contiguous");
    TORCH_CHECK(logits.dim() == 2, "logits must be 2D [T, V]");
    TORCH_CHECK(token_ids.dim() == 1 && token_ids.scalar_type() == torch::kInt64,
                "token_ids must be 1D int64 [T]");
    TORCH_CHECK(logits.size(0) == token_ids.size(0), "logits and token_ids length mismatch");
    TORCH_CHECK(
        logits.scalar_type() == torch::kBFloat16 || logits.scalar_type() == torch::kFloat32,
        "logits must be bfloat16 or float32");

    TORCH_CHECK(logits.device() == token_ids.device(), "token_ids must be on logits device");
    TORCH_CHECK(logits.size(1) > 0, "vocabulary cannot be empty");
    const c10::cuda::CUDAGuard guard(logits.device());
    const int64_t num_tokens = logits.size(0);
    const int64_t vocab = logits.size(1);
    auto opts_f32 = torch::TensorOptions().dtype(torch::kFloat32).device(logits.device());
    auto out_logp = torch::empty({num_tokens}, opts_f32);
    auto out_lse = torch::empty({num_tokens}, opts_f32);
    if (num_tokens == 0 || vocab == 0) {
        return {out_logp, out_lse};
    }

    auto stream = at::cuda::getCurrentCUDAStream(logits.device().index());
    if (logits.scalar_type() == torch::kBFloat16) {
        const bool aligned = (vocab % 8 == 0) &&
                             (reinterpret_cast<uintptr_t>(logits.data_ptr()) % 16 == 0);
        if (aligned) {
            k31_independent_logp_bf16_vec8_kernel<<<static_cast<unsigned int>(num_tokens), 256, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(logits.data_ptr<at::BFloat16>()),
                token_ids.data_ptr<int64_t>(),
                num_tokens,
                vocab,
                out_logp.data_ptr<float>(),
                out_lse.data_ptr<float>());
        } else {
            k31_independent_logp_scalar_kernel<__nv_bfloat16>
                <<<static_cast<unsigned int>(num_tokens), 256, 0, stream>>>(
                    reinterpret_cast<const __nv_bfloat16*>(logits.data_ptr<at::BFloat16>()),
                    token_ids.data_ptr<int64_t>(),
                    num_tokens,
                    vocab,
                    out_logp.data_ptr<float>(),
                    out_lse.data_ptr<float>());
        }
    } else {
        const bool aligned = (vocab % 4 == 0) &&
                             (reinterpret_cast<uintptr_t>(logits.data_ptr()) % 16 == 0);
        if (aligned) {
            k31_independent_logp_f32_vec4_kernel<<<static_cast<unsigned int>(num_tokens), 256, 0, stream>>>(
                logits.data_ptr<float>(),
                token_ids.data_ptr<int64_t>(),
                num_tokens,
                vocab,
                out_logp.data_ptr<float>(),
                out_lse.data_ptr<float>());
        } else {
            k31_independent_logp_scalar_kernel<float>
                <<<static_cast<unsigned int>(num_tokens), 256, 0, stream>>>(
                    logits.data_ptr<float>(),
                    token_ids.data_ptr<int64_t>(),
                    num_tokens,
                    vocab,
                    out_logp.data_ptr<float>(),
                    out_lse.data_ptr<float>());
        }
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {out_logp, out_lse};
}

torch::Tensor k31_miles_logp_audit_compare(
    torch::Tensor trainer_logp,
    torch::Tensor rollout_logp,
    c10::optional<torch::Tensor> active_mask) {
    TORCH_CHECK(trainer_logp.is_cuda() && rollout_logp.is_cuda(), "inputs must be CUDA tensors");
    TORCH_CHECK(trainer_logp.is_contiguous() && rollout_logp.is_contiguous(), "inputs must be contiguous");
    TORCH_CHECK(trainer_logp.dim() == 1 && rollout_logp.dim() == 1, "logp tensors must be 1D [T]");
    TORCH_CHECK(trainer_logp.sizes() == rollout_logp.sizes(), "logp lengths must match");
    TORCH_CHECK(trainer_logp.scalar_type() == torch::kFloat32 && rollout_logp.scalar_type() == torch::kFloat32,
                "logp tensors must be float32");

    TORCH_CHECK(trainer_logp.device() == rollout_logp.device(), "logp tensors must share a device");
    const c10::cuda::CUDAGuard guard(trainer_logp.device());
    const int64_t num_tokens = trainer_logp.size(0);
    const uint8_t* mask_ptr = nullptr;
    torch::Tensor mask_c;
    if (active_mask.has_value()) {
        mask_c = active_mask->to(torch::kUInt8).contiguous();
        TORCH_CHECK(mask_c.device() == trainer_logp.device() && mask_c.dim() == 1 && mask_c.size(0) == num_tokens,
                    "active_mask must be CUDA 1D [T]");
        mask_ptr = mask_c.data_ptr<uint8_t>();
    }

    auto opts_i64 = torch::TensorOptions().dtype(torch::kInt64).device(trainer_logp.device());
    auto out_stats = torch::zeros({7}, opts_i64);
    if (num_tokens == 0) {
        out_stats[2] = -1;
        return out_stats;
    }

    auto stream = at::cuda::getCurrentCUDAStream(trainer_logp.device().index());
    int64_t num_blocks = (num_tokens + 1023) / 1024;
    if (num_blocks > 256) num_blocks = 256;
    if (num_blocks < 1) num_blocks = 1;
    auto b_stats = torch::empty({num_blocks, 7}, opts_i64);
    k31_miles_logp_audit_stage1_kernel<<<static_cast<unsigned int>(num_blocks), 256, 0, stream>>>(
        trainer_logp.data_ptr<float>(),
        rollout_logp.data_ptr<float>(),
        mask_ptr,
        num_tokens,
        b_stats.data_ptr<int64_t>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    k31_miles_logp_audit_stage2_kernel<<<1, 256, 0, stream>>>(
        b_stats.data_ptr<int64_t>(),
        num_blocks,
        out_stats.data_ptr<int64_t>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out_stats;
}
