// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 RL-Kernel Contributors
//
// Kimi-K3.1 Miles Adapter-Only Weight Sync Audit CUDA Kernels (RFC #924 item 41).
//
// Provides peak-bandwidth, deterministic GPU auditing kernels:
//   1. k31_miles_adapter_shard_audit: Single-pass fused 4x-unrolled uint4
//      order-sensitive checksum + SWAR non-finite (NaN/Inf) guard + bitwise
//      delta count + max_abs_delta + L2-squared delta vs previous policy version.
//   2. k31_miles_base_weight_freeze_guard: Single-stream 4x-unrolled uint4
//      order-sensitive 64-bit digest + SWAR non-finite guard for frozen MXFP4
//      (uint8 codes/scales) and BF16 base weights.

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>

#include <cmath>
#include <cstdint>
#include <vector>

namespace {

constexpr int kAuditMaxBlocks = 512;

__device__ __forceinline__ uint64_t splitmix64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

__device__ __forceinline__ uint64_t combine_hash(uint64_t h, uint64_t v) {
    return splitmix64(h ^ splitmix64(v));
}

__device__ __forceinline__ uint64_t rotl64(uint64_t x, int r) {
    return (x << r) | (x >> (64 - r));
}

__device__ __forceinline__ uint32_t count_nf_bf16_u32(uint32_t p) {
    return static_cast<uint32_t>((p & 0x7F80u) == 0x7F80u) +
           static_cast<uint32_t>(((p >> 16) & 0x7F80u) == 0x7F80u);
}

__device__ __forceinline__ uint32_t count_nf_f32_u32(uint32_t w) {
    return static_cast<uint32_t>((w & 0x7F800000u) == 0x7F800000u);
}

// DTYPE_TAG: 0=raw/u8, 1=bf16, 2=fp32
template <int DTYPE_TAG>
__device__ __forceinline__ uint32_t swar_nonfinite_u4(const uint4& v) {
    if constexpr (DTYPE_TAG == 0) {
        return 0u;
    } else if constexpr (DTYPE_TAG == 1) {
        const uint32_t m =
            (((v.x & 0x7F807F80u) + 0x00800080u) | ((v.y & 0x7F807F80u) + 0x00800080u) |
             ((v.z & 0x7F807F80u) + 0x00800080u) | ((v.w & 0x7F807F80u) + 0x00800080u)) &
            0x80008000u;
        if (m == 0u) return 0u;
        return count_nf_bf16_u32(v.x) + count_nf_bf16_u32(v.y) +
               count_nf_bf16_u32(v.z) + count_nf_bf16_u32(v.w);
    } else {
        const uint32_t m =
            (((v.x & 0x7F800000u) + 0x00800000u) | ((v.y & 0x7F800000u) + 0x00800000u) |
             ((v.z & 0x7F800000u) + 0x00800000u) | ((v.w & 0x7F800000u) + 0x00800000u)) &
            0x80000000u;
        if (m == 0u) return 0u;
        return count_nf_f32_u32(v.x) + count_nf_f32_u32(v.y) +
               count_nf_f32_u32(v.z) + count_nf_f32_u32(v.w);
    }
}

template <int DTYPE_TAG>
__device__ __forceinline__ void mix_cur_u4(
    const uint4& vc,
    uint64_t& a_lo,
    uint64_t& a_hi,
    uint64_t& nf_cnt) {
    const uint64_t w0 = (static_cast<uint64_t>(vc.y) << 32) | static_cast<uint64_t>(vc.x);
    const uint64_t w1 = (static_cast<uint64_t>(vc.w) << 32) | static_cast<uint64_t>(vc.z);
    a_lo = rotl64(a_lo ^ w0, 17) + w1 + 0x9E3779B97F4A7C15ULL;
    a_hi = rotl64(a_hi + w1, 29) ^ w0;
    if constexpr (DTYPE_TAG != 0) {
        nf_cnt += static_cast<uint64_t>(swar_nonfinite_u4<DTYPE_TAG>(vc));
    }
}

template <int DTYPE_TAG>
__device__ __forceinline__ void diff_u4_lane(
    const uint4& vc,
    const uint4& vp,
    uint64_t& chg_cnt,
    float& max_abs,
    float& sum_sq) {
    const uint32_t x = (vc.x ^ vp.x) | (vc.y ^ vp.y) | (vc.z ^ vp.z) | (vc.w ^ vp.w);
    if (x == 0u) {
        return;
    }
    if constexpr (DTYPE_TAG == 1) {
        const __nv_bfloat162* c2 = reinterpret_cast<const __nv_bfloat162*>(&vc);
        const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&vp);
        const uint32_t* cu = reinterpret_cast<const uint32_t*>(&vc);
        const uint32_t* pu = reinterpret_cast<const uint32_t*>(&vp);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t dx = cu[k] ^ pu[k];
            if (dx != 0u) {
                chg_cnt += static_cast<uint64_t>((dx & 0xFFFFu) != 0u) +
                           static_cast<uint64_t>((dx >> 16) != 0u);
                float2 fc = __bfloat1622float2(c2[k]);
                float2 fp = __bfloat1622float2(p2[k]);
                float d0 = fabsf(fc.x - fp.x);
                float d1 = fabsf(fc.y - fp.y);
                max_abs = fmaxf(max_abs, fmaxf(d0, d1));
                sum_sq += d0 * d0 + d1 * d1;
            }
        }
    } else if constexpr (DTYPE_TAG == 2) {
        const uint32_t* cu = reinterpret_cast<const uint32_t*>(&vc);
        const uint32_t* pu = reinterpret_cast<const uint32_t*>(&vp);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            if (cu[k] != pu[k]) {
                chg_cnt += 1ULL;
                float d = fabsf(__uint_as_float(cu[k]) - __uint_as_float(pu[k]));
                max_abs = fmaxf(max_abs, d);
                sum_sq += d * d;
            }
        }
    } else {
        const uint8_t* cb = reinterpret_cast<const uint8_t*>(&vc);
        const uint8_t* pb = reinterpret_cast<const uint8_t*>(&vp);
#pragma unroll
        for (int k = 0; k < 16; ++k) {
            if (cb[k] != pb[k]) {
                chg_cnt += 1ULL;
                float d = fabsf(static_cast<float>(cb[k]) - static_cast<float>(pb[k]));
                max_abs = fmaxf(max_abs, d);
                sum_sq += d * d;
            }
        }
    }
}

template <int DTYPE_TAG, bool HAS_PREV>
__global__ void k31_miles_audit_stage1_kernel(
    const uint4* __restrict__ cur_u4,
    const uint8_t* __restrict__ cur_u8,
    const uint4* __restrict__ prev_u4,
    const uint8_t* __restrict__ prev_u8,
    int64_t n_vec,
    int64_t total_bytes,
    uint64_t salt,
    uint64_t* __restrict__ b_hash,
    uint64_t* __restrict__ b_nf,
    uint64_t* __restrict__ b_chg,
    float* __restrict__ b_max_abs,
    float* __restrict__ b_sum_sq) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    int64_t idx = static_cast<int64_t>(bid) * blockDim.x + tid;

    uint64_t a0 = splitmix64(salt ^ (static_cast<uint64_t>(bid) * 0xBF58476D1CE4E5B9ULL) ^ tid);
    uint64_t a1 = splitmix64(~salt ^ (static_cast<uint64_t>(tid) * 0x94D049BB133111EBULL) ^ bid);
    uint64_t b0 = splitmix64(a0 ^ 0x517CC1B727220A95ULL);
    uint64_t b1 = splitmix64(a1 ^ 0x2545F4914F6CDD1DULL);

    uint64_t nf_cnt = 0ULL;
    uint64_t chg_cnt = 0ULL;
    float max_abs = 0.0f;
    float sum_sq = 0.0f;

    // 4x unrolled 128-bit streaming loop
    for (; idx + 3 * stride < n_vec; idx += 4 * stride) {
        const uint4 c0 = __ldg(cur_u4 + idx);
        const uint4 c1 = __ldg(cur_u4 + idx + stride);
        const uint4 c2 = __ldg(cur_u4 + idx + 2 * stride);
        const uint4 c3 = __ldg(cur_u4 + idx + 3 * stride);
        mix_cur_u4<DTYPE_TAG>(c0, a0, a1, nf_cnt);
        mix_cur_u4<DTYPE_TAG>(c1, b0, b1, nf_cnt);
        mix_cur_u4<DTYPE_TAG>(c2, a0, a1, nf_cnt);
        mix_cur_u4<DTYPE_TAG>(c3, b0, b1, nf_cnt);
        if constexpr (HAS_PREV) {
            const uint4 p0 = __ldg(prev_u4 + idx);
            const uint4 p1 = __ldg(prev_u4 + idx + stride);
            const uint4 p2 = __ldg(prev_u4 + idx + 2 * stride);
            const uint4 p3 = __ldg(prev_u4 + idx + 3 * stride);
            diff_u4_lane<DTYPE_TAG>(c0, p0, chg_cnt, max_abs, sum_sq);
            diff_u4_lane<DTYPE_TAG>(c1, p1, chg_cnt, max_abs, sum_sq);
            diff_u4_lane<DTYPE_TAG>(c2, p2, chg_cnt, max_abs, sum_sq);
            diff_u4_lane<DTYPE_TAG>(c3, p3, chg_cnt, max_abs, sum_sq);
        }
    }

    for (; idx < n_vec; idx += stride) {
        const uint4 c = __ldg(cur_u4 + idx);
        mix_cur_u4<DTYPE_TAG>(c, a0, a1, nf_cnt);
        if constexpr (HAS_PREV) {
            const uint4 p = __ldg(prev_u4 + idx);
            diff_u4_lane<DTYPE_TAG>(c, p, chg_cnt, max_abs, sum_sq);
        }
    }

    uint64_t acc_lo = combine_hash(a0, b0);
    uint64_t acc_hi = combine_hash(a1, b1);

    // Deterministic tail handling on block 0 thread 0
    if (bid == 0 && tid == 0) {
        const int64_t tail_start = n_vec * 16;
        if (tail_start < total_bytes) {
            uint64_t t_lo = 0ULL;
            uint64_t t_hi = 0ULL;
            for (int64_t b = tail_start; b < total_bytes; ++b) {
                const int sh = static_cast<int>((b - tail_start) & 7) * 8;
                const uint64_t bv = static_cast<uint64_t>(cur_u8[b]) << sh;
                if (b - tail_start < 8) t_lo |= bv;
                else t_hi |= bv;
            }
            acc_lo = combine_hash(acc_lo, t_lo ^ static_cast<uint64_t>(total_bytes));
            acc_hi = combine_hash(acc_hi, t_hi);

            if constexpr (DTYPE_TAG == 1) {
                for (int64_t b = tail_start; b + 1 < total_bytes; b += 2) {
                    uint16_t cr = static_cast<uint16_t>(cur_u8[b]) |
                                  (static_cast<uint16_t>(cur_u8[b + 1]) << 8);
                    if ((cr & 0x7F80u) == 0x7F80u) nf_cnt += 1ULL;
                    if constexpr (HAS_PREV) {
                        uint16_t pr = static_cast<uint16_t>(prev_u8[b]) |
                                      (static_cast<uint16_t>(prev_u8[b + 1]) << 8);
                        if (cr != pr) {
                            chg_cnt += 1ULL;
                            float d = fabsf(
                                __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&cr)) -
                                __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&pr)));
                            max_abs = fmaxf(max_abs, d);
                            sum_sq += d * d;
                        }
                    }
                }
            } else if constexpr (DTYPE_TAG == 2) {
                for (int64_t b = tail_start; b + 3 < total_bytes; b += 4) {
                    uint32_t cr = static_cast<uint32_t>(cur_u8[b]) |
                                  (static_cast<uint32_t>(cur_u8[b + 1]) << 8) |
                                  (static_cast<uint32_t>(cur_u8[b + 2]) << 16) |
                                  (static_cast<uint32_t>(cur_u8[b + 3]) << 24);
                    if ((cr & 0x7F800000u) == 0x7F800000u) nf_cnt += 1ULL;
                    if constexpr (HAS_PREV) {
                        uint32_t pr = static_cast<uint32_t>(prev_u8[b]) |
                                      (static_cast<uint32_t>(prev_u8[b + 1]) << 8) |
                                      (static_cast<uint32_t>(prev_u8[b + 2]) << 16) |
                                      (static_cast<uint32_t>(prev_u8[b + 3]) << 24);
                        if (cr != pr) {
                            chg_cnt += 1ULL;
                            float d = fabsf(__uint_as_float(cr) - __uint_as_float(pr));
                            max_abs = fmaxf(max_abs, d);
                            sum_sq += d * d;
                        }
                    }
                }
            } else if constexpr (HAS_PREV) {
                for (int64_t b = tail_start; b < total_bytes; ++b) {
                    if (cur_u8[b] != prev_u8[b]) {
                        chg_cnt += 1ULL;
                        float d = fabsf(static_cast<float>(cur_u8[b]) - static_cast<float>(prev_u8[b]));
                        max_abs = fmaxf(max_abs, d);
                        sum_sq += d * d;
                    }
                }
            }
        }
    }

    __shared__ uint64_t s_h[256];
    __shared__ uint64_t s_nf[256];
    __shared__ uint64_t s_chg[256];
    __shared__ float s_max[256];
    __shared__ float s_sq[256];

    s_h[tid] = combine_hash(acc_lo, acc_hi);
    s_nf[tid] = nf_cnt;
    s_chg[tid] = chg_cnt;
    s_max[tid] = max_abs;
    s_sq[tid] = sum_sq;
    __syncthreads();

    for (int offset = 128; offset > 0; offset >>= 1) {
        if (tid < offset) {
            s_h[tid] = combine_hash(s_h[tid], s_h[tid + offset]);
            s_nf[tid] += s_nf[tid + offset];
            s_chg[tid] += s_chg[tid + offset];
            s_max[tid] = fmaxf(s_max[tid], s_max[tid + offset]);
            s_sq[tid] = __fadd_rn(s_sq[tid], s_sq[tid + offset]);
        }
        __syncthreads();
    }

    if (tid == 0) {
        b_hash[bid] = s_h[0];
        b_nf[bid] = s_nf[0];
        b_chg[bid] = s_chg[0];
        b_max_abs[bid] = s_max[0];
        b_sum_sq[bid] = s_sq[0];
    }
}

// Stage 2: Parallel deterministic binary-tree reduction over <= 512 blocks
__global__ void k31_miles_audit_stage2_kernel(
    const uint64_t* __restrict__ b_hash,
    const uint64_t* __restrict__ b_nf,
    const uint64_t* __restrict__ b_chg,
    const float* __restrict__ b_max_abs,
    const float* __restrict__ b_sum_sq,
    int64_t num_blocks,
    int64_t total_bytes,
    uint64_t salt,
    int64_t* __restrict__ out_stats) {
    __shared__ uint64_t s_h[256];
    __shared__ uint64_t s_nf[256];
    __shared__ uint64_t s_chg[256];
    __shared__ float s_max[256];
    __shared__ float s_sq[256];

    const int tid = threadIdx.x;
    uint64_t h = splitmix64(salt ^ static_cast<uint64_t>(tid) * 0x9E3779B97F4A7C15ULL);
    uint64_t nf = 0ULL;
    uint64_t chg = 0ULL;
    float ma = 0.0f;
    float sq = 0.0f;

    if (tid < num_blocks) {
        h = combine_hash(h, b_hash[tid]);
        nf += b_nf[tid];
        chg += b_chg[tid];
        ma = fmaxf(ma, b_max_abs[tid]);
        sq = __fadd_rn(sq, b_sum_sq[tid]);
    }
    if (tid + 256 < num_blocks) {
        h = combine_hash(h, b_hash[tid + 256]);
        nf += b_nf[tid + 256];
        chg += b_chg[tid + 256];
        ma = fmaxf(ma, b_max_abs[tid + 256]);
        sq = __fadd_rn(sq, b_sum_sq[tid + 256]);
    }
    s_h[tid] = h;
    s_nf[tid] = nf;
    s_chg[tid] = chg;
    s_max[tid] = ma;
    s_sq[tid] = sq;
    __syncthreads();

    for (int offset = 128; offset > 0; offset >>= 1) {
        if (tid < offset) {
            s_h[tid] = combine_hash(s_h[tid], s_h[tid + offset]);
            s_nf[tid] += s_nf[tid + offset];
            s_chg[tid] += s_chg[tid + offset];
            s_max[tid] = fmaxf(s_max[tid], s_max[tid + offset]);
            s_sq[tid] = __fadd_rn(s_sq[tid], s_sq[tid + offset]);
        }
        __syncthreads();
    }

    if (tid == 0) {
        // out_stats: [0]=digest_u64, [1]=non_finite, [2]=changed_elems,
        //            [3]=max_abs_f32_bits, [4]=sum_sq_f32_bits
        out_stats[0] = static_cast<int64_t>(
            combine_hash(s_h[0], salt ^ static_cast<uint64_t>(total_bytes)));
        out_stats[1] = static_cast<int64_t>(s_nf[0]);
        out_stats[2] = static_cast<int64_t>(s_chg[0]);
        out_stats[3] = static_cast<int64_t>(static_cast<uint64_t>(__float_as_uint(s_max[0])));
        out_stats[4] = static_cast<int64_t>(static_cast<uint64_t>(__float_as_uint(s_sq[0])));
    }
}

torch::Tensor launch_miles_audit_impl(
    torch::Tensor cur_shard,
    c10::optional<torch::Tensor> prev_shard,
    int64_t salt) {
    TORCH_CHECK(cur_shard.is_cuda() && cur_shard.is_contiguous(), "cur_shard must be contiguous CUDA");

    const c10::cuda::CUDAGuard guard(cur_shard.device());
    const bool has_prev = prev_shard.has_value();
    torch::Tensor prev_c;
    if (has_prev) {
        prev_c = prev_shard->contiguous();
        TORCH_CHECK(prev_c.device() == cur_shard.device(), "shards must share a device");
        TORCH_CHECK(prev_c.sizes() == cur_shard.sizes(), "cur_shard and prev_shard shapes must match");
        TORCH_CHECK(prev_c.scalar_type() == cur_shard.scalar_type(), "cur_shard and prev_shard dtypes must match");
    }

    auto dev = cur_shard.device();
    auto opts_i64 = torch::TensorOptions().dtype(torch::kInt64).device(dev);
    auto out_stats = torch::zeros({5}, opts_i64);

    const int64_t total_bytes = cur_shard.numel() * cur_shard.element_size();
    const uint64_t u_salt = static_cast<uint64_t>(salt);
    if (total_bytes == 0) {
        uint64_t x = u_salt + 0x9E3779B97F4A7C15ULL;
        x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
        x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
        x = x ^ (x >> 31);
        out_stats[0] = static_cast<int64_t>(x);
        return out_stats;
    }

    const bool cur_aligned = (reinterpret_cast<uintptr_t>(cur_shard.data_ptr()) % 16 == 0);
    const bool prev_aligned = !has_prev || (reinterpret_cast<uintptr_t>(prev_c.data_ptr()) % 16 == 0);
    if (!cur_aligned) cur_shard = cur_shard.clone();
    if (!prev_aligned) prev_c = prev_c.clone();
    const int64_t n_vec = total_bytes / 16;

    constexpr int kThreads = 256;
    int64_t num_blocks = 1;
    if (n_vec > 0) {
        num_blocks = (n_vec + kThreads * 4 - 1) / (kThreads * 4);
        if (num_blocks > kAuditMaxBlocks) num_blocks = kAuditMaxBlocks;
        if (num_blocks < 1) num_blocks = 1;
    }

    // Single compact scratch allocation for all 5 stage-1 block arrays
    auto scratch_i64 = torch::empty({5, num_blocks}, opts_i64);
    uint64_t* b_hash = reinterpret_cast<uint64_t*>(scratch_i64.data_ptr<int64_t>());
    uint64_t* b_nf = b_hash + num_blocks;
    uint64_t* b_chg = b_nf + num_blocks;
    float* b_max = reinterpret_cast<float*>(b_chg + num_blocks);
    float* b_sq = reinterpret_cast<float*>(b_chg + 2 * num_blocks);

    auto stream = at::cuda::getCurrentCUDAStream(dev.index());
    const uint4* cur_u4 = reinterpret_cast<const uint4*>(cur_shard.data_ptr());
    const uint8_t* cur_u8 = reinterpret_cast<const uint8_t*>(cur_shard.data_ptr());
    const uint4* prev_u4 = has_prev ? reinterpret_cast<const uint4*>(prev_c.data_ptr()) : nullptr;
    const uint8_t* prev_u8 = has_prev ? reinterpret_cast<const uint8_t*>(prev_c.data_ptr()) : nullptr;

    auto launch_typed = [&](auto tag_val) {
        constexpr int TAG = decltype(tag_val)::value;
        if (has_prev) {
            k31_miles_audit_stage1_kernel<TAG, true>
                <<<static_cast<unsigned int>(num_blocks), kThreads, 0, stream>>>(
                    cur_u4, cur_u8, prev_u4, prev_u8, n_vec, total_bytes, u_salt,
                    b_hash, b_nf, b_chg, b_max, b_sq);
        } else {
            k31_miles_audit_stage1_kernel<TAG, false>
                <<<static_cast<unsigned int>(num_blocks), kThreads, 0, stream>>>(
                    cur_u4, cur_u8, nullptr, nullptr, n_vec, total_bytes, u_salt,
                    b_hash, b_nf, b_chg, b_max, b_sq);
        }
    };

    if (cur_shard.scalar_type() == torch::kBFloat16) {
        launch_typed(std::integral_constant<int, 1>{});
    } else if (cur_shard.scalar_type() == torch::kFloat32) {
        launch_typed(std::integral_constant<int, 2>{});
    } else {
        launch_typed(std::integral_constant<int, 0>{});
    }

    C10_CUDA_KERNEL_LAUNCH_CHECK();
    k31_miles_audit_stage2_kernel<<<1, 256, 0, stream>>>(
        b_hash, b_nf, b_chg, b_max, b_sq, num_blocks, total_bytes, u_salt,
        out_stats.data_ptr<int64_t>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out_stats;
}

}  // namespace

torch::Tensor k31_miles_adapter_shard_audit(
    torch::Tensor cur_shard,
    c10::optional<torch::Tensor> prev_shard,
    int64_t salt) {
    return launch_miles_audit_impl(cur_shard, prev_shard, salt);
}

torch::Tensor k31_miles_base_weight_freeze_guard(
    torch::Tensor base_weight,
    int64_t salt) {
    return launch_miles_audit_impl(base_weight, c10::nullopt, salt);
}
