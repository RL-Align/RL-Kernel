// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 RL-Kernel Contributors
//
// Kimi-K3.1-Pro zero-atomic deterministic Gated DSA sparse attention forward
// recompute and backward CUDA kernels (RFC #924 item 18: dsa_sparse_attention_bwd).
//
// Performance & Consistency Architecture (SM90-tuned, 0-bit diff):
// 1. Compile-time template specialization on (N_QK, N_V) with #pragma unroll
//    keeps q_reg, o_reg, dq_reg, do_reg, dk_reg, dv_reg 100% in hardware
//    registers (ZERO local-memory register spills!).
// 2. SM90 extended dynamic shared memory (up to 128 KB) allows high multi-CTA
//    occupancy even at K=2048 in single-pass score-cached forward recompute.
// 3. Stage B writes P and dS in [T, K, H] head-contiguous layout so Stage C
//    streams consecutive heads h_start..h_end with unit-stride cache lines.
// 4. CUB RadixSort uses tight bit bounds (0 .. 32 + bits(S_kv + 1)) for fewer
//    radix passes while guaranteeing exact ascending (key_id, query_id, slot).
// 5. Strict IEEE-754 __fmul_rn / __fadd_rn / __fdiv_rn (no fast-math), zero
//    FP32 atomics anywhere in backward -> 0-bit diff vs deterministic golden.

#if defined(__USE_FAST_MATH__)
#error "k31_dsa_sparse_bwd.cu must not be compiled with -use_fast_math"
#endif

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cub/cub.cuh>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <torch/extension.h>

#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

namespace {

constexpr int kMaxDPerLane = 18;  // Supports D <= 32 * 18 = 576 (MLA absorbed 512+64)
constexpr int kMaxHeadDim = kMaxDPerLane * 32;

__device__ __forceinline__ float bf16_to_f32(uint16_t bits) {
    __nv_bfloat16 b = *reinterpret_cast<const __nv_bfloat16*>(&bits);
    return __bfloat162float(b);
}

__device__ __forceinline__ uint16_t f32_to_bf16_bits(float v) {
    __nv_bfloat16 b = __float2bfloat16_rn(v);
    return *reinterpret_cast<const uint16_t*>(&b);
}

__device__ __forceinline__ float warp_tree_sum_rn(float val) {
    #pragma unroll
    for (int offset = 16; offset >= 1; offset >>= 1) {
        float other = __shfl_xor_sync(0xffffffffu, val, offset);
        val = __fadd_rn(val, other);
    }
    return val;
}

__device__ __forceinline__ float deterministic_sigmoid_rn(float x) {
    return __fdiv_rn(1.0f, __fadd_rn(1.0f, expf(-x)));
}

// Templated single-pass shared-memory score-cached forward recompute.
// Zero local-memory spills via compile-time N_QK, N_V unrolling.
template <int N_QK, int N_V, bool USE_SMEM_SCORES>
__global__ void k31_dsa_sparse_fwd_recompute_tpl(
    const uint16_t* __restrict__ q,
    const uint16_t* __restrict__ k,
    const uint16_t* __restrict__ v,
    const int32_t* __restrict__ topk_idx,
    const uint16_t* __restrict__ gate,
    uint16_t* __restrict__ out_y,
    float* __restrict__ out_pre_gate,
    float* __restrict__ out_lse,
    int64_t T,
    int64_t H,
    int64_t H_kv,
    int64_t S_kv,
    int64_t K,
    int64_t D_qk,
    int64_t D_v,
    float scale,
    bool has_gate
) {
    extern __shared__ float smem_scores[];
    constexpr int WARPS_PER_BLOCK = 4;
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;

    int64_t t = static_cast<int64_t>(blockIdx.y);
    int64_t h = static_cast<int64_t>(blockIdx.x) * WARPS_PER_BLOCK + warp_id;
    if (t >= T || h >= H) {
        return;
    }

    float* my_scores = USE_SMEM_SCORES ? (smem_scores + warp_id * K) : nullptr;
    int64_t heads_per_kv = H / H_kv;
    int64_t h_kv = h / heads_per_kv;

    const uint16_t* q_ptr = q + (t * H + h) * D_qk;
    const int32_t* idx_ptr = topk_idx + t * K;

    float q_reg[N_QK];
    #pragma unroll
    for (int it = 0; it < N_QK; ++it) {
        int d = lane + (it << 5);
        q_reg[it] = (d < D_qk) ? bf16_to_f32(__ldg(q_ptr + d)) : 0.0f;
    }

    float max_score = -INFINITY;
    int valid_count = 0;
    for (int64_t s = 0; s < K; ++s) {
        int32_t k_id = __ldg(idx_ptr + s);
        if (k_id < 0 || k_id >= S_kv) {
            if (USE_SMEM_SCORES && lane == 0) {
                my_scores[s] = -INFINITY;
            }
            continue;
        }
        ++valid_count;
        const uint16_t* k_ptr = k + (static_cast<int64_t>(k_id) * H_kv + h_kv) * D_qk;
        float dot = 0.0f;
        #pragma unroll
        for (int it = 0; it < N_QK; ++it) {
            int d = lane + (it << 5);
            if (d < D_qk) {
                dot = __fadd_rn(dot, __fmul_rn(q_reg[it], bf16_to_f32(__ldg(k_ptr + d))));
            }
        }
        float score = __fmul_rn(warp_tree_sum_rn(dot), scale);
        if (USE_SMEM_SCORES && lane == 0) {
            my_scores[s] = score;
        }
        if (score > max_score) {
            max_score = score;
        }
    }
    if (USE_SMEM_SCORES) {
        __syncwarp();
    }

    float lse = -INFINITY;
    if (valid_count > 0) {
        float sum_exp = 0.0f;
        if (USE_SMEM_SCORES) {
            for (int64_t s = 0; s < K; ++s) {
                float sc = my_scores[s];
                if (sc > -INFINITY) {
                    sum_exp = __fadd_rn(sum_exp, expf(__fadd_rn(sc, -max_score)));
                }
            }
        } else {
            for (int64_t s = 0; s < K; ++s) {
                int32_t k_id = __ldg(idx_ptr + s);
                if (k_id < 0 || k_id >= S_kv) {
                    continue;
                }
                const uint16_t* k_ptr = k + (static_cast<int64_t>(k_id) * H_kv + h_kv) * D_qk;
                float dot = 0.0f;
                #pragma unroll
                for (int it = 0; it < N_QK; ++it) {
                    int d = lane + (it << 5);
                    if (d < D_qk) {
                        dot = __fadd_rn(dot, __fmul_rn(q_reg[it], bf16_to_f32(__ldg(k_ptr + d))));
                    }
                }
                float score = __fmul_rn(warp_tree_sum_rn(dot), scale);
                sum_exp = __fadd_rn(sum_exp, expf(__fadd_rn(score, -max_score)));
            }
        }
        lse = __fadd_rn(max_score, logf(sum_exp));
    }

    if (lane == 0) {
        out_lse[t * H + h] = lse;
    }

    float o_reg[N_V];
    #pragma unroll
    for (int it = 0; it < N_V; ++it) {
        o_reg[it] = 0.0f;
    }

    if (valid_count > 0) {
        for (int64_t s = 0; s < K; ++s) {
            int32_t k_id = __ldg(idx_ptr + s);
            if (k_id < 0 || k_id >= S_kv) {
                continue;
            }
            float score;
            if (USE_SMEM_SCORES) {
                score = my_scores[s];
            } else {
                const uint16_t* k_ptr = k + (static_cast<int64_t>(k_id) * H_kv + h_kv) * D_qk;
                float dot = 0.0f;
                #pragma unroll
                for (int it = 0; it < N_QK; ++it) {
                    int d = lane + (it << 5);
                    if (d < D_qk) {
                        dot = __fadd_rn(dot, __fmul_rn(q_reg[it], bf16_to_f32(__ldg(k_ptr + d))));
                    }
                }
                score = __fmul_rn(warp_tree_sum_rn(dot), scale);
            }
            float p = expf(__fadd_rn(score, -lse));
            const uint16_t* v_ptr = v + (static_cast<int64_t>(k_id) * H_kv + h_kv) * D_v;
            #pragma unroll
            for (int it = 0; it < N_V; ++it) {
                int d = lane + (it << 5);
                if (d < D_v) {
                    o_reg[it] = __fadd_rn(o_reg[it], __fmul_rn(p, bf16_to_f32(__ldg(v_ptr + d))));
                }
            }
        }
    }

    float* pre_ptr = out_pre_gate + (t * H + h) * D_v;
    uint16_t* y_ptr = out_y + (t * H + h) * D_v;
    const uint16_t* g_ptr = has_gate ? (gate + (t * H + h) * D_v) : nullptr;

    #pragma unroll
    for (int it = 0; it < N_V; ++it) {
        int d = lane + (it << 5);
        if (d < D_v) {
            float o_val = o_reg[it];
            pre_ptr[d] = o_val;
            float y_val = o_val;
            if (has_gate) {
                float sig = deterministic_sigmoid_rn(bf16_to_f32(__ldg(g_ptr + d)));
                y_val = __fmul_rn(o_val, sig);
            }
            y_ptr[d] = f32_to_bf16_bits(y_val);
        }
    }
}

// Stage A: count incident queries per key & pack (k_id << 32) | (t << 12) | s.
// Invalid slots get sentinel key_id = S_kv so CUB RadixSort needs tight bit range!
__global__ void k31_dsa_pack_edges_kernel(
    const int32_t* __restrict__ topk_idx,
    int32_t* __restrict__ key_counts,
    uint64_t* __restrict__ packed_edges,
    int64_t T,
    int64_t K,
    int64_t S_kv
) {
    int64_t total = T * K;
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    uint64_t sentinel = static_cast<uint64_t>(S_kv) << 32;

    for (int64_t i = idx; i < total; i += stride) {
        int32_t k_id = __ldg(topk_idx + i);
        if (k_id >= 0 && k_id < S_kv) {
            int64_t t = i / K;
            int64_t s = i - t * K;
            atomicAdd(&key_counts[k_id], 1);
            packed_edges[i] = (static_cast<uint64_t>(k_id) << 32)
                | (static_cast<uint64_t>(t) << 12)
                | static_cast<uint64_t>(s);
        } else {
            packed_edges[i] = sentinel;
        }
    }
}

// Stage B: Zero-spill templated dQ, d_gate, dO, and [T, K, H]-layout P/dS kernel.
// Writing P and dS as [T, K, H] gives contiguous head access in Stage C!
template <int N_QK, int N_V>
__global__ void k31_dsa_bwd_dq_ds_tpl(
    const uint16_t* __restrict__ q,
    const uint16_t* __restrict__ k,
    const uint16_t* __restrict__ v,
    const int32_t* __restrict__ topk_idx,
    const uint16_t* __restrict__ gate,
    const float* __restrict__ pre_gate_o,
    const float* __restrict__ lse,
    const uint16_t* __restrict__ dy,
    uint16_t* __restrict__ out_dq,
    uint16_t* __restrict__ out_dgate,
    float* __restrict__ out_do,
    float* __restrict__ out_p_buf,   // [T, K, H] FP32
    float* __restrict__ out_ds_buf,  // [T, K, H] FP32
    int64_t T,
    int64_t H,
    int64_t H_kv,
    int64_t S_kv,
    int64_t K,
    int64_t D_qk,
    int64_t D_v,
    float scale,
    bool has_gate
) {
    constexpr int WARPS_PER_BLOCK = 4;
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;

    int64_t t = static_cast<int64_t>(blockIdx.y);
    int64_t h = static_cast<int64_t>(blockIdx.x) * WARPS_PER_BLOCK + warp_id;
    if (t >= T || h >= H) {
        return;
    }

    int64_t heads_per_kv = H / H_kv;
    int64_t h_kv = h / heads_per_kv;

    const uint16_t* q_ptr = q + (t * H + h) * D_qk;
    const uint16_t* dy_ptr = dy + (t * H + h) * D_v;
    const float* o_ptr = pre_gate_o + (t * H + h) * D_v;
    const uint16_t* g_ptr = has_gate ? (gate + (t * H + h) * D_v) : nullptr;
    uint16_t* dg_ptr = has_gate ? (out_dgate + (t * H + h) * D_v) : nullptr;
    float* do_ptr = out_do + (t * H + h) * D_v;

    float q_reg[N_QK];
    float dq_reg[N_QK];
    #pragma unroll
    for (int it = 0; it < N_QK; ++it) {
        int d = lane + (it << 5);
        q_reg[it] = (d < D_qk) ? bf16_to_f32(__ldg(q_ptr + d)) : 0.0f;
        dq_reg[it] = 0.0f;
    }

    float do_reg[N_V];
    float delta_part = 0.0f;
    #pragma unroll
    for (int it = 0; it < N_V; ++it) {
        int d = lane + (it << 5);
        if (d < D_v) {
            float dy_val = bf16_to_f32(__ldg(dy_ptr + d));
            float o_val = __ldg(o_ptr + d);
            float do_val = dy_val;
            if (has_gate) {
                float sig = deterministic_sigmoid_rn(bf16_to_f32(__ldg(g_ptr + d)));
                do_val = __fmul_rn(dy_val, sig);
                float one_minus_sig = __fadd_rn(1.0f, -sig);
                float dg_val = __fmul_rn(__fmul_rn(do_val, o_val), one_minus_sig);
                dg_ptr[d] = f32_to_bf16_bits(dg_val);
            }
            do_reg[it] = do_val;
            do_ptr[d] = do_val;
            delta_part = __fadd_rn(delta_part, __fmul_rn(o_val, do_val));
        } else {
            do_reg[it] = 0.0f;
        }
    }
    float delta = warp_tree_sum_rn(delta_part);

    float lse_val = __ldg(lse + t * H + h);
    const int32_t* idx_ptr = topk_idx + t * K;
    int64_t t_base = t * K * H + h;

    for (int64_t s = 0; s < K; ++s) {
        int64_t p_off = t_base + s * H;
        int32_t k_id = __ldg(idx_ptr + s);
        if (k_id < 0 || k_id >= S_kv || !isfinite(lse_val)) {
            if (lane == 0) {
                out_p_buf[p_off] = 0.0f;
                out_ds_buf[p_off] = 0.0f;
            }
            continue;
        }
        const uint16_t* k_ptr = k + (static_cast<int64_t>(k_id) * H_kv + h_kv) * D_qk;
        const uint16_t* v_ptr = v + (static_cast<int64_t>(k_id) * H_kv + h_kv) * D_v;

        float k_reg[N_QK];
        float qk_dot = 0.0f;
        #pragma unroll
        for (int it = 0; it < N_QK; ++it) {
            int d = lane + (it << 5);
            if (d < D_qk) {
                float kv = bf16_to_f32(__ldg(k_ptr + d));
                k_reg[it] = kv;
                qk_dot = __fadd_rn(qk_dot, __fmul_rn(q_reg[it], kv));
            }
        }
        float score = __fmul_rn(warp_tree_sum_rn(qk_dot), scale);
        float p = expf(__fadd_rn(score, -lse_val));

        float dp_part = 0.0f;
        #pragma unroll
        for (int it = 0; it < N_V; ++it) {
            int d = lane + (it << 5);
            if (d < D_v) {
                dp_part = __fadd_rn(dp_part, __fmul_rn(do_reg[it], bf16_to_f32(__ldg(v_ptr + d))));
            }
        }
        float dp = warp_tree_sum_rn(dp_part);
        float ds = __fmul_rn(__fmul_rn(p, __fadd_rn(dp, -delta)), scale);

        if (lane == 0) {
            out_p_buf[p_off] = p;
            out_ds_buf[p_off] = ds;
        }

        #pragma unroll
        for (int it = 0; it < N_QK; ++it) {
            int d = lane + (it << 5);
            if (d < D_qk) {
                dq_reg[it] = __fadd_rn(dq_reg[it], __fmul_rn(ds, k_reg[it]));
            }
        }
    }

    uint16_t* dq_ptr = out_dq + (t * H + h) * D_qk;
    #pragma unroll
    for (int it = 0; it < N_QK; ++it) {
        int d = lane + (it << 5);
        if (d < D_qk) {
            dq_ptr[d] = f32_to_bf16_bits(dq_reg[it]);
        }
    }
}

// Stage C: Zero-atomic, zero-spill key-centric dK/dV reduction with contiguous
// [T, K, H] P/dS reads across heads in canonical ascending (t, slot, h) order.
template <int N_QK, int N_V>
__global__ void k31_dsa_bwd_dkv_csr_tpl(
    const uint16_t* __restrict__ q,
    const float* __restrict__ do_buf,
    const float* __restrict__ p_buf,   // [T, K, H] FP32
    const float* __restrict__ ds_buf,  // [T, K, H] FP32
    const int32_t* __restrict__ key_offsets,
    const uint64_t* __restrict__ sorted_edges,
    uint16_t* __restrict__ out_dk,
    uint16_t* __restrict__ out_dv,
    int64_t H,
    int64_t H_kv,
    int64_t S_kv,
    int64_t K,
    int64_t D_qk,
    int64_t D_v
) {
    constexpr int WARPS_PER_BLOCK = 4;
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;

    int64_t flat = static_cast<int64_t>(blockIdx.x) * WARPS_PER_BLOCK + warp_id;
    int64_t total_kv_warps = S_kv * H_kv;
    if (flat >= total_kv_warps) {
        return;
    }
    int64_t k_id = flat / H_kv;
    int64_t h_kv = flat - k_id * H_kv;

    int64_t heads_per_kv = H / H_kv;
    int64_t h_start = h_kv * heads_per_kv;
    int64_t h_end = h_start + heads_per_kv;

    int32_t e_start = __ldg(key_offsets + k_id);
    int32_t e_end = __ldg(key_offsets + k_id + 1);

    float dk_reg[N_QK];
    float dv_reg[N_V];
    #pragma unroll
    for (int it = 0; it < N_QK; ++it) {
        dk_reg[it] = 0.0f;
    }
    #pragma unroll
    for (int it = 0; it < N_V; ++it) {
        dv_reg[it] = 0.0f;
    }

    for (int32_t e = e_start; e < e_end; ++e) {
        uint64_t code = __ldg(sorted_edges + e);
        int64_t t = static_cast<int64_t>((code >> 12) & 0xFFFFFull);
        int64_t s = static_cast<int64_t>(code & 0xFFFull);
        const float* p_row = p_buf + (t * K + s) * H;
        const float* ds_row = ds_buf + (t * K + s) * H;

        for (int64_t h = h_start; h < h_end; ++h) {
            float ds = __ldg(ds_row + h);
            float p = __ldg(p_row + h);

            const uint16_t* q_ptr = q + (t * H + h) * D_qk;
            #pragma unroll
            for (int it = 0; it < N_QK; ++it) {
                int d = lane + (it << 5);
                if (d < D_qk) {
                    dk_reg[it] = __fadd_rn(dk_reg[it], __fmul_rn(ds, bf16_to_f32(__ldg(q_ptr + d))));
                }
            }

            const float* do_ptr = do_buf + (t * H + h) * D_v;
            #pragma unroll
            for (int it = 0; it < N_V; ++it) {
                int d = lane + (it << 5);
                if (d < D_v) {
                    dv_reg[it] = __fadd_rn(dv_reg[it], __fmul_rn(p, __ldg(do_ptr + d)));
                }
            }
        }
    }

    uint16_t* dk_ptr = out_dk + (k_id * H_kv + h_kv) * D_qk;
    #pragma unroll
    for (int it = 0; it < N_QK; ++it) {
        int d = lane + (it << 5);
        if (d < D_qk) {
            dk_ptr[d] = f32_to_bf16_bits(dk_reg[it]);
        }
    }

    uint16_t* dv_ptr = out_dv + (k_id * H_kv + h_kv) * D_v;
    #pragma unroll
    for (int it = 0; it < N_V; ++it) {
        int d = lane + (it << 5);
        if (d < D_v) {
            dv_ptr[d] = f32_to_bf16_bits(dv_reg[it]);
        }
    }
}

void check_common_inputs(
    const torch::Tensor& q,
    const torch::Tensor& k,
    const torch::Tensor& v,
    const torch::Tensor& topk_idx
) {
    TORCH_CHECK(q.is_cuda() && k.is_cuda() && v.is_cuda() && topk_idx.is_cuda(),
                "q, k, v, topk_idx must be CUDA tensors");
    TORCH_CHECK(q.scalar_type() == torch::kBFloat16 && k.scalar_type() == torch::kBFloat16
                && v.scalar_type() == torch::kBFloat16,
                "q, k, v must be bfloat16");
    TORCH_CHECK(topk_idx.scalar_type() == torch::kInt32, "topk_idx must be int32");
    TORCH_CHECK(q.dim() == 3 && k.dim() == 3 && v.dim() == 3 && topk_idx.dim() == 2,
                "expected q [T,H,D_qk], k [S_kv,H_kv,D_qk], v [S_kv,H_kv,D_v], topk_idx [T,K]");
    TORCH_CHECK(q.size(0) == topk_idx.size(0), "q and topk_idx token dim mismatch");
    TORCH_CHECK(k.size(0) == v.size(0) && k.size(1) == v.size(1), "k and v shape mismatch");
    TORCH_CHECK(q.size(2) == k.size(2), "q and k head_dim mismatch");
    TORCH_CHECK(q.size(1) % k.size(1) == 0, "H must be divisible by H_kv");
    TORCH_CHECK(q.size(2) <= kMaxHeadDim && v.size(2) <= kMaxHeadDim,
                "head_dim exceeds supported max (576)");
    TORCH_CHECK(q.size(0) <= (1LL << 20), "T exceeds 1,048,576 packed-CSR limit");
    TORCH_CHECK(topk_idx.size(1) <= 4096, "K exceeds 4096 packed-CSR limit");
}

template <int N_QK, int N_V>
void launch_fwd_tpl(
    const uint16_t* q,
    const uint16_t* k,
    const uint16_t* v,
    const int32_t* idx,
    const uint16_t* gate,
    uint16_t* out_y,
    float* out_pre,
    float* out_lse,
    int64_t T,
    int64_t H,
    int64_t H_kv,
    int64_t S_kv,
    int64_t K,
    int64_t D_qk,
    int64_t D_v,
    float scale,
    bool has_gate,
    cudaStream_t stream
) {
    constexpr int WARPS_PER_BLOCK = 4;
    constexpr int BLOCK = WARPS_PER_BLOCK * 32;
    dim3 grid(static_cast<unsigned int>((H + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK),
              static_cast<unsigned int>(T));
    size_t smem_bytes = static_cast<size_t>(WARPS_PER_BLOCK * K) * sizeof(float);
    if (K <= 2048 && smem_bytes <= 64 * 1024) {
        if (smem_bytes > 48 * 1024) {
            cudaFuncSetAttribute(
                k31_dsa_sparse_fwd_recompute_tpl<N_QK, N_V, true>,
                cudaFuncAttributeMaxDynamicSharedMemorySize,
                static_cast<int>(smem_bytes)
            );
        }
        k31_dsa_sparse_fwd_recompute_tpl<N_QK, N_V, true><<<grid, BLOCK, smem_bytes, stream>>>(
            q, k, v, idx, gate, out_y, out_pre, out_lse, T, H, H_kv, S_kv, K, D_qk, D_v, scale,
            has_gate
        );
    } else {
        k31_dsa_sparse_fwd_recompute_tpl<N_QK, N_V, false><<<grid, BLOCK, 0, stream>>>(
            q, k, v, idx, gate, out_y, out_pre, out_lse, T, H, H_kv, S_kv, K, D_qk, D_v, scale,
            has_gate
        );
    }
}

template <int N_QK, int N_V>
void launch_bwd_stages_tpl(
    const uint16_t* q,
    const uint16_t* k,
    const uint16_t* v,
    const int32_t* idx,
    const uint16_t* gate,
    const float* pre_o,
    const float* lse,
    const uint16_t* dy,
    uint16_t* dq,
    uint16_t* dgate,
    float* do_buf,
    float* p_buf,
    float* ds_buf,
    const int32_t* key_offsets,
    const uint64_t* sorted_edges,
    uint16_t* dk,
    uint16_t* dv,
    int64_t T,
    int64_t H,
    int64_t H_kv,
    int64_t S_kv,
    int64_t K,
    int64_t D_qk,
    int64_t D_v,
    float scale,
    bool has_gate,
    cudaStream_t stream
) {
    constexpr int WARPS_PER_BLOCK = 4;
    constexpr int BLOCK = WARPS_PER_BLOCK * 32;
    dim3 grid_b(static_cast<unsigned int>((H + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK),
                static_cast<unsigned int>(T));
    k31_dsa_bwd_dq_ds_tpl<N_QK, N_V><<<grid_b, BLOCK, 0, stream>>>(
        q, k, v, idx, gate, pre_o, lse, dy, dq, dgate, do_buf, p_buf, ds_buf, T, H, H_kv, S_kv, K,
        D_qk, D_v, scale, has_gate
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    int64_t total_kv_warps = S_kv * H_kv;
    int grid_c = static_cast<int>((total_kv_warps + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK);
    k31_dsa_bwd_dkv_csr_tpl<N_QK, N_V><<<grid_c, BLOCK, 0, stream>>>(
        q, do_buf, p_buf, ds_buf, key_offsets, sorted_edges, dk, dv, H, H_kv, S_kv, K, D_qk, D_v
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

int tight_sort_end_bit(int64_t S_kv) {
    uint64_t max_key = static_cast<uint64_t>(S_kv);
    int key_bits = 1;
    while ((1ull << key_bits) <= max_key && key_bits < 32) {
        ++key_bits;
    }
    return 32 + key_bits;
}

}  // namespace

std::vector<torch::Tensor> k31_dsa_sparse_fwd_recompute(
    torch::Tensor q,
    torch::Tensor k,
    torch::Tensor v,
    torch::Tensor topk_idx,
    double scale,
    c10::optional<torch::Tensor> gate_opt
) {
    check_common_inputs(q, k, v, topk_idx);
    auto qc = q.contiguous();
    auto kc = k.contiguous();
    auto vc = v.contiguous();
    auto idxc = topk_idx.contiguous();

    bool has_gate = gate_opt.has_value() && gate_opt->defined();
    torch::Tensor gatec;
    if (has_gate) {
        gatec = gate_opt->contiguous();
        TORCH_CHECK(gatec.is_cuda() && gatec.scalar_type() == torch::kBFloat16,
                    "gate must be CUDA bfloat16");
        TORCH_CHECK(gatec.sizes() == torch::IntArrayRef({qc.size(0), qc.size(1), vc.size(2)}),
                    "gate shape must match [T, H, D_v]");
    }

    int64_t T = qc.size(0);
    int64_t H = qc.size(1);
    int64_t D_qk = qc.size(2);
    int64_t S_kv = kc.size(0);
    int64_t H_kv = kc.size(1);
    int64_t D_v = vc.size(2);
    int64_t K = idxc.size(1);

    auto bf16_opts = qc.options();
    auto f32_opts = qc.options().dtype(torch::kFloat32);
    torch::Tensor out_y = torch::empty({T, H, D_v}, bf16_opts);
    torch::Tensor out_pre = torch::empty({T, H, D_v}, f32_opts);
    torch::Tensor out_lse = torch::empty({T, H}, f32_opts);

    if (T == 0 || H == 0) {
        return {out_y, out_pre, out_lse};
    }

    const c10::cuda::CUDAGuard device_guard(qc.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    const uint16_t* qp = reinterpret_cast<const uint16_t*>(qc.data_ptr());
    const uint16_t* kp = reinterpret_cast<const uint16_t*>(kc.data_ptr());
    const uint16_t* vp = reinterpret_cast<const uint16_t*>(vc.data_ptr());
    const int32_t* ip = idxc.data_ptr<int32_t>();
    const uint16_t* gp = has_gate ? reinterpret_cast<const uint16_t*>(gatec.data_ptr()) : nullptr;
    uint16_t* yp = reinterpret_cast<uint16_t*>(out_y.data_ptr());
    float* pp = out_pre.data_ptr<float>();
    float* lp = out_lse.data_ptr<float>();
    float sc = static_cast<float>(scale);

    if (D_qk <= 128 && D_v <= 128) {
        launch_fwd_tpl<4, 4>(
            qp, kp, vp, ip, gp, yp, pp, lp, T, H, H_kv, S_kv, K, D_qk, D_v, sc, has_gate, stream
        );
    } else if (D_qk <= 192 && D_v <= 128) {
        launch_fwd_tpl<6, 4>(
            qp, kp, vp, ip, gp, yp, pp, lp, T, H, H_kv, S_kv, K, D_qk, D_v, sc, has_gate, stream
        );
    } else if (D_qk <= 576 && D_v <= 512) {
        launch_fwd_tpl<18, 16>(
            qp, kp, vp, ip, gp, yp, pp, lp, T, H, H_kv, S_kv, K, D_qk, D_v, sc, has_gate, stream
        );
    } else {
        launch_fwd_tpl<18, 18>(
            qp, kp, vp, ip, gp, yp, pp, lp, T, H, H_kv, S_kv, K, D_qk, D_v, sc, has_gate, stream
        );
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {out_y, out_pre, out_lse};
}

std::vector<torch::Tensor> k31_dsa_sparse_bwd(
    torch::Tensor q,
    torch::Tensor k,
    torch::Tensor v,
    torch::Tensor topk_idx,
    torch::Tensor pre_gate_o,
    torch::Tensor lse,
    torch::Tensor dy,
    double scale,
    c10::optional<torch::Tensor> gate_opt
) {
    check_common_inputs(q, k, v, topk_idx);
    auto qc = q.contiguous();
    auto kc = k.contiguous();
    auto vc = v.contiguous();
    auto idxc = topk_idx.contiguous();
    auto oc = pre_gate_o.contiguous();
    auto lsec = lse.contiguous();
    auto dyc = dy.contiguous();

    int64_t T = qc.size(0);
    int64_t H = qc.size(1);
    int64_t D_qk = qc.size(2);
    int64_t S_kv = kc.size(0);
    int64_t H_kv = kc.size(1);
    int64_t D_v = vc.size(2);
    int64_t K = idxc.size(1);

    TORCH_CHECK(oc.is_cuda() && oc.scalar_type() == torch::kFloat32
                && oc.sizes() == torch::IntArrayRef({T, H, D_v}),
                "pre_gate_o must be CUDA float32 [T, H, D_v]");
    TORCH_CHECK(lsec.is_cuda() && lsec.scalar_type() == torch::kFloat32
                && lsec.sizes() == torch::IntArrayRef({T, H}),
                "lse must be CUDA float32 [T, H]");
    TORCH_CHECK(dyc.is_cuda() && dyc.scalar_type() == torch::kBFloat16
                && dyc.sizes() == torch::IntArrayRef({T, H, D_v}),
                "dy must be CUDA bfloat16 [T, H, D_v]");

    bool has_gate = gate_opt.has_value() && gate_opt->defined();
    torch::Tensor gatec;
    if (has_gate) {
        gatec = gate_opt->contiguous();
        TORCH_CHECK(gatec.is_cuda() && gatec.scalar_type() == torch::kBFloat16
                    && gatec.sizes() == torch::IntArrayRef({T, H, D_v}),
                    "gate must be CUDA bfloat16 [T, H, D_v]");
    }

    auto bf16_opts = qc.options();
    auto f32_opts = qc.options().dtype(torch::kFloat32);
    auto i32_opts = qc.options().dtype(torch::kInt32);
    auto u64_opts = qc.options().dtype(torch::kInt64);

    torch::Tensor dq = torch::zeros({T, H, D_qk}, bf16_opts);
    torch::Tensor dk = torch::zeros({S_kv, H_kv, D_qk}, bf16_opts);
    torch::Tensor dv = torch::zeros({S_kv, H_kv, D_v}, bf16_opts);
    torch::Tensor dgate = has_gate ? torch::zeros({T, H, D_v}, bf16_opts)
                                   : torch::empty({0}, bf16_opts);

    if (T == 0 || H == 0 || K == 0 || S_kv == 0) {
        return {dq, dk, dv, dgate};
    }

    const c10::cuda::CUDAGuard device_guard(qc.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    // Workspace buffers: [T, K, H] head-contiguous layout for P and dS!
    torch::Tensor do_buf = torch::empty({T, H, D_v}, f32_opts);
    torch::Tensor p_buf = torch::empty({T, K, H}, f32_opts);
    torch::Tensor ds_buf = torch::empty({T, K, H}, f32_opts);

    int64_t total_edges = T * K;
    torch::Tensor key_counts = torch::zeros({S_kv + 1}, i32_opts);
    torch::Tensor key_offsets = torch::empty({S_kv + 1}, i32_opts);
    torch::Tensor packed_in = torch::empty({total_edges}, u64_opts);
    torch::Tensor packed_sorted = torch::empty({total_edges}, u64_opts);

    {
        constexpr int BLOCK = 256;
        int grid = static_cast<int>(std::min<int64_t>((total_edges + BLOCK - 1) / BLOCK, 65535));
        k31_dsa_pack_edges_kernel<<<grid, BLOCK, 0, stream>>>(
            idxc.data_ptr<int32_t>(),
            key_counts.data_ptr<int32_t>(),
            reinterpret_cast<uint64_t*>(packed_in.data_ptr()),
            T,
            K,
            S_kv
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }

    {
        size_t scan_bytes = 0;
        cub::DeviceScan::ExclusiveSum(
            nullptr,
            scan_bytes,
            key_counts.data_ptr<int32_t>(),
            key_offsets.data_ptr<int32_t>(),
            static_cast<int>(S_kv + 1),
            stream
        );
        torch::Tensor scan_tmp = torch::empty(
            {static_cast<int64_t>(scan_bytes)},
            qc.options().dtype(torch::kUInt8)
        );
        cub::DeviceScan::ExclusiveSum(
            scan_tmp.data_ptr(),
            scan_bytes,
            key_counts.data_ptr<int32_t>(),
            key_offsets.data_ptr<int32_t>(),
            static_cast<int>(S_kv + 1),
            stream
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }

    {
        int end_bit = tight_sort_end_bit(S_kv);
        size_t sort_bytes = 0;
        cub::DeviceRadixSort::SortKeys(
            nullptr,
            sort_bytes,
            reinterpret_cast<const uint64_t*>(packed_in.data_ptr()),
            reinterpret_cast<uint64_t*>(packed_sorted.data_ptr()),
            static_cast<int>(total_edges),
            0,
            end_bit,
            stream
        );
        torch::Tensor sort_tmp = torch::empty(
            {static_cast<int64_t>(sort_bytes)},
            qc.options().dtype(torch::kUInt8)
        );
        cub::DeviceRadixSort::SortKeys(
            sort_tmp.data_ptr(),
            sort_bytes,
            reinterpret_cast<const uint64_t*>(packed_in.data_ptr()),
            reinterpret_cast<uint64_t*>(packed_sorted.data_ptr()),
            static_cast<int>(total_edges),
            0,
            end_bit,
            stream
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }

    const uint16_t* qp = reinterpret_cast<const uint16_t*>(qc.data_ptr());
    const uint16_t* kp = reinterpret_cast<const uint16_t*>(kc.data_ptr());
    const uint16_t* vp = reinterpret_cast<const uint16_t*>(vc.data_ptr());
    const int32_t* ip = idxc.data_ptr<int32_t>();
    const uint16_t* gp = has_gate ? reinterpret_cast<const uint16_t*>(gatec.data_ptr()) : nullptr;
    const float* op = oc.data_ptr<float>();
    const float* lp = lsec.data_ptr<float>();
    const uint16_t* dyp = reinterpret_cast<const uint16_t*>(dyc.data_ptr());
    uint16_t* dqp = reinterpret_cast<uint16_t*>(dq.data_ptr());
    uint16_t* dgp = has_gate ? reinterpret_cast<uint16_t*>(dgate.data_ptr()) : nullptr;
    float* dop = do_buf.data_ptr<float>();
    float* pbp = p_buf.data_ptr<float>();
    float* dsbp = ds_buf.data_ptr<float>();
    const int32_t* kop = key_offsets.data_ptr<int32_t>();
    const uint64_t* sep = reinterpret_cast<const uint64_t*>(packed_sorted.data_ptr());
    uint16_t* dkp = reinterpret_cast<uint16_t*>(dk.data_ptr());
    uint16_t* dvp = reinterpret_cast<uint16_t*>(dv.data_ptr());
    float sc = static_cast<float>(scale);

    if (D_qk <= 128 && D_v <= 128) {
        launch_bwd_stages_tpl<4, 4>(
            qp, kp, vp, ip, gp, op, lp, dyp, dqp, dgp, dop, pbp, dsbp, kop, sep, dkp, dvp, T, H,
            H_kv, S_kv, K, D_qk, D_v, sc, has_gate, stream
        );
    } else if (D_qk <= 192 && D_v <= 128) {
        launch_bwd_stages_tpl<6, 4>(
            qp, kp, vp, ip, gp, op, lp, dyp, dqp, dgp, dop, pbp, dsbp, kop, sep, dkp, dvp, T, H,
            H_kv, S_kv, K, D_qk, D_v, sc, has_gate, stream
        );
    } else if (D_qk <= 576 && D_v <= 512) {
        launch_bwd_stages_tpl<18, 16>(
            qp, kp, vp, ip, gp, op, lp, dyp, dqp, dgp, dop, pbp, dsbp, kop, sep, dkp, dvp, T, H,
            H_kv, S_kv, K, D_qk, D_v, sc, has_gate, stream
        );
    } else {
        launch_bwd_stages_tpl<18, 18>(
            qp, kp, vp, ip, gp, op, lp, dyp, dqp, dgp, dop, pbp, dsbp, kop, sep, dkp, dvp, T, H,
            H_kv, S_kv, K, D_qk, D_v, sc, has_gate, stream
        );
    }

    return {dq, dk, dv, dgate};
}
