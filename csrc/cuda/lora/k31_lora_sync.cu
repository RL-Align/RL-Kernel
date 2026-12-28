// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 RL-Kernel Contributors
//
// Kimi-K3.1-Pro streamed 896-expert LoRA adapter sync & sync-ablation CUDA
// kernels (RFC #924 item 50: ablation_lora_sync).
//
// Kernels:
// 1. k31_lora_pack_expert_slice: Fused 128-bit vectorized pack of selected
//    expert (lora_a, lora_b) slices into a flat transport buffer + per-expert
//    deterministic 64-bit integrity digest (zero atomics, 5-step warp tree fold).
// 2. k31_lora_unpack_verify_expert_slice: Fused 128-bit vectorized digest
//    verification + scatter into rollout (dst_a, dst_b) expert pools, returning
//    per-expert mismatch flags so corrupted/truncated slices fail closed.
// 3. k31_lora_delta_diff_stats: Vectorized per-row bitwise mismatch count,
//    max_abs_diff, and sum_abs_diff separating sync lag from kernel mismatch.

#if defined(__USE_FAST_MATH__)
#error "k31_lora_sync.cu must not be compiled with -use_fast_math"
#endif

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <torch/extension.h>

#include <cmath>
#include <cstdint>
#include <vector>

namespace {

__device__ __forceinline__ uint32_t mix_u32(uint32_t acc, uint32_t word, uint32_t mult) {
    acc ^= word;
    acc *= mult;
    acc ^= acc >> 16;
    return acc;
}

__device__ __forceinline__ uint64_t combine_u64(uint64_t a, uint64_t b) {
    uint64_t x = a ^ (b + 0x9e3779b97f4a7c15ull + (a << 6) + (a >> 2));
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdull;
    x ^= x >> 33;
    return x;
}

// Compute canonical 64-bit digest over a contiguous row of bytes using 256 threads
// (8 warps) in a CTA with 128-bit uint4 4x-unrolled loads + 2-level balanced tree.
__device__ __forceinline__ uint64_t block_digest_u64(
    const uint8_t* __restrict__ ptr,
    int64_t n_bytes,
    uint32_t seed_lo,
    uint32_t seed_hi,
    uint64_t* __restrict__ smem_warp
) {
    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;

    uint32_t a0 = 0x243f6a88u ^ seed_lo ^ (static_cast<uint32_t>(tid) * 0x9e3779b1u);
    uint32_t a1 = 0x85a308d3u ^ seed_hi ^ (static_cast<uint32_t>(tid) * 0x85ebca6bu);
    uint32_t a2 = 0x13198a2eu ^ seed_lo ^ (static_cast<uint32_t>(tid) * 0xc2b2ae35u);
    uint32_t a3 = 0x03707344u ^ seed_hi ^ (static_cast<uint32_t>(tid) * 0x27d4eb2du);

    int64_t n_vec = n_bytes >> 4;
    bool aligned16 = (reinterpret_cast<uintptr_t>(ptr) & 15u) == 0u;
    if (aligned16 && n_vec > 0) {
        const uint4* vptr = reinterpret_cast<const uint4*>(ptr);
        int64_t i = tid;
        int64_t limit4 = n_vec - 768;
        for (; i < limit4; i += 1024) {
            uint4 v0 = __ldg(vptr + i);
            uint4 v1 = __ldg(vptr + i + 256);
            uint4 v2 = __ldg(vptr + i + 512);
            uint4 v3 = __ldg(vptr + i + 768);
            a0 = mix_u32(a0, v0.x, 0x85ebca6bu);
            a1 = mix_u32(a1, v0.y, 0xc2b2ae35u);
            a2 = mix_u32(a2, v0.z, 0x27d4eb2du);
            a3 = mix_u32(a3, v0.w, 0x165667b1u);
            a0 = mix_u32(a0, v1.x, 0x85ebca6bu);
            a1 = mix_u32(a1, v1.y, 0xc2b2ae35u);
            a2 = mix_u32(a2, v1.z, 0x27d4eb2du);
            a3 = mix_u32(a3, v1.w, 0x165667b1u);
            a0 = mix_u32(a0, v2.x, 0x85ebca6bu);
            a1 = mix_u32(a1, v2.y, 0xc2b2ae35u);
            a2 = mix_u32(a2, v2.z, 0x27d4eb2du);
            a3 = mix_u32(a3, v2.w, 0x165667b1u);
            a0 = mix_u32(a0, v3.x, 0x85ebca6bu);
            a1 = mix_u32(a1, v3.y, 0xc2b2ae35u);
            a2 = mix_u32(a2, v3.z, 0x27d4eb2du);
            a3 = mix_u32(a3, v3.w, 0x165667b1u);
        }
        for (; i < n_vec; i += 256) {
            uint4 v = __ldg(vptr + i);
            a0 = mix_u32(a0, v.x, 0x85ebca6bu);
            a1 = mix_u32(a1, v.y, 0xc2b2ae35u);
            a2 = mix_u32(a2, v.z, 0x27d4eb2du);
            a3 = mix_u32(a3, v.w, 0x165667b1u);
        }
    } else if (n_vec > 0) {
        for (int64_t i = tid; i < n_vec; i += 256) {
            const uint8_t* p = ptr + (i << 4);
            uint32_t w0 = static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8)
                | (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
            uint32_t w1 = static_cast<uint32_t>(p[4]) | (static_cast<uint32_t>(p[5]) << 8)
                | (static_cast<uint32_t>(p[6]) << 16) | (static_cast<uint32_t>(p[7]) << 24);
            uint32_t w2 = static_cast<uint32_t>(p[8]) | (static_cast<uint32_t>(p[9]) << 8)
                | (static_cast<uint32_t>(p[10]) << 16) | (static_cast<uint32_t>(p[11]) << 24);
            uint32_t w3 = static_cast<uint32_t>(p[12]) | (static_cast<uint32_t>(p[13]) << 8)
                | (static_cast<uint32_t>(p[14]) << 16) | (static_cast<uint32_t>(p[15]) << 24);
            a0 = mix_u32(a0, w0, 0x85ebca6bu);
            a1 = mix_u32(a1, w1, 0xc2b2ae35u);
            a2 = mix_u32(a2, w2, 0x27d4eb2du);
            a3 = mix_u32(a3, w3, 0x165667b1u);
        }
    }

    int64_t tail_start = n_vec << 4;
    if (tid == 0 && tail_start < n_bytes) {
        uint32_t t0 = 0u, t1 = 0u, t2 = 0u, t3 = 0u;
        int64_t rem = n_bytes - tail_start;
        for (int64_t k = 0; k < rem; ++k) {
            uint32_t b = static_cast<uint32_t>(ptr[tail_start + k]);
            int sh = static_cast<int>((k & 3) * 8);
            if (k < 4) {
                t0 |= b << sh;
            } else if (k < 8) {
                t1 |= b << sh;
            } else if (k < 12) {
                t2 |= b << sh;
            } else {
                t3 |= b << sh;
            }
        }
        a0 = mix_u32(a0, t0 ^ static_cast<uint32_t>(rem), 0x85ebca6bu);
        a1 = mix_u32(a1, t1, 0xc2b2ae35u);
        a2 = mix_u32(a2, t2, 0x27d4eb2du);
        a3 = mix_u32(a3, t3, 0x165667b1u);
    }

    uint64_t h = (static_cast<uint64_t>(a0 ^ a2) << 32) | static_cast<uint64_t>(a1 ^ a3);
    h = combine_u64(h, static_cast<uint64_t>(n_bytes));

    #pragma unroll
    for (int offset = 16; offset >= 1; offset >>= 1) {
        uint32_t lo = static_cast<uint32_t>(h);
        uint32_t hi = static_cast<uint32_t>(h >> 32);
        uint32_t olo = __shfl_down_sync(0xffffffffu, lo, offset);
        uint32_t ohi = __shfl_down_sync(0xffffffffu, hi, offset);
        h = combine_u64(h, (static_cast<uint64_t>(ohi) << 32) | static_cast<uint64_t>(olo));
    }
    if (lane == 0) {
        smem_warp[warp_id] = h;
    }
    __syncthreads();

    uint64_t final_h = 0ull;
    if (tid == 0) {
        uint64_t w0 = combine_u64(smem_warp[0], smem_warp[4]);
        uint64_t w1 = combine_u64(smem_warp[1], smem_warp[5]);
        uint64_t w2 = combine_u64(smem_warp[2], smem_warp[6]);
        uint64_t w3 = combine_u64(smem_warp[3], smem_warp[7]);
        uint64_t p0 = combine_u64(w0, w2);
        uint64_t p1 = combine_u64(w1, w3);
        final_h = combine_u64(p0, p1);
    }
    return final_h;
}

// One CTA (256 threads) per selected expert slice m in [0, M).
// Fused vectorized copy (A, B) -> packed[m, :] + deterministic 64-bit digest.
__global__ void k31_lora_pack_expert_slice_kernel(
    const uint16_t* __restrict__ lora_a,    // [E, a_elems] BF16
    const uint16_t* __restrict__ lora_b,    // [E, b_elems] BF16
    const int32_t* __restrict__ expert_ids, // [M] int32
    uint16_t* __restrict__ packed_out,      // [M, a_elems + b_elems] BF16
    int64_t* __restrict__ digests_out,      // [M] int64
    int64_t num_experts,
    int64_t a_elems,
    int64_t b_elems,
    uint32_t seed_lo,
    uint32_t seed_hi
) {
    __shared__ uint64_t smem_warp[8];
    int64_t m = static_cast<int64_t>(blockIdx.x);
    int tid = threadIdx.x;

    int32_t eid = expert_ids[m];
    int64_t row_elems = a_elems + b_elems;
    uint16_t* dst = packed_out + m * row_elems;
    const uint16_t* src_a = lora_a + static_cast<int64_t>(eid) * a_elems;
    const uint16_t* src_b = lora_b + static_cast<int64_t>(eid) * b_elems;

    int64_t n_vec_a = a_elems >> 3;
    int64_t n_vec_b = b_elems >> 3;
    bool fast_vec16 = ((a_elems & 7) == 0) && ((b_elems & 7) == 0)
        && ((reinterpret_cast<uintptr_t>(src_a) & 15u) == 0u)
        && ((reinterpret_cast<uintptr_t>(src_b) & 15u) == 0u)
        && ((reinterpret_cast<uintptr_t>(dst) & 15u) == 0u);

    uint64_t h = 0ull;
    if (fast_vec16) {
        // Single-pass fused copy + register digest (zero reread of packed_out).
        const uint4* sa = reinterpret_cast<const uint4*>(src_a);
        const uint4* sb = reinterpret_cast<const uint4*>(src_b);
        uint4* d_all = reinterpret_cast<uint4*>(dst);
        int64_t n_vec_total = n_vec_a + n_vec_b;
        uint32_t eff_lo = seed_lo ^ static_cast<uint32_t>(eid);

        uint32_t a0 = 0x243f6a88u ^ eff_lo ^ (static_cast<uint32_t>(tid) * 0x9e3779b1u);
        uint32_t a1 = 0x85a308d3u ^ seed_hi ^ (static_cast<uint32_t>(tid) * 0x85ebca6bu);
        uint32_t a2 = 0x13198a2eu ^ eff_lo ^ (static_cast<uint32_t>(tid) * 0xc2b2ae35u);
        uint32_t a3 = 0x03707344u ^ seed_hi ^ (static_cast<uint32_t>(tid) * 0x27d4eb2du);

        int64_t i = tid;
        int64_t limit4 = n_vec_total - 768;
        for (; i < limit4; i += 1024) {
            uint4 v0 = (i < n_vec_a) ? __ldg(sa + i) : __ldg(sb + (i - n_vec_a));
            uint4 v1 = ((i + 256) < n_vec_a) ? __ldg(sa + (i + 256))
                                             : __ldg(sb + (i + 256 - n_vec_a));
            uint4 v2 = ((i + 512) < n_vec_a) ? __ldg(sa + (i + 512))
                                             : __ldg(sb + (i + 512 - n_vec_a));
            uint4 v3 = ((i + 768) < n_vec_a) ? __ldg(sa + (i + 768))
                                             : __ldg(sb + (i + 768 - n_vec_a));

            __stcs(d_all + i, v0);
            __stcs(d_all + i + 256, v1);
            __stcs(d_all + i + 512, v2);
            __stcs(d_all + i + 768, v3);

            a0 = mix_u32(a0, v0.x, 0x85ebca6bu);
            a1 = mix_u32(a1, v0.y, 0xc2b2ae35u);
            a2 = mix_u32(a2, v0.z, 0x27d4eb2du);
            a3 = mix_u32(a3, v0.w, 0x165667b1u);

            a0 = mix_u32(a0, v1.x, 0x85ebca6bu);
            a1 = mix_u32(a1, v1.y, 0xc2b2ae35u);
            a2 = mix_u32(a2, v1.z, 0x27d4eb2du);
            a3 = mix_u32(a3, v1.w, 0x165667b1u);

            a0 = mix_u32(a0, v2.x, 0x85ebca6bu);
            a1 = mix_u32(a1, v2.y, 0xc2b2ae35u);
            a2 = mix_u32(a2, v2.z, 0x27d4eb2du);
            a3 = mix_u32(a3, v2.w, 0x165667b1u);

            a0 = mix_u32(a0, v3.x, 0x85ebca6bu);
            a1 = mix_u32(a1, v3.y, 0xc2b2ae35u);
            a2 = mix_u32(a2, v3.z, 0x27d4eb2du);
            a3 = mix_u32(a3, v3.w, 0x165667b1u);
        }
        for (; i < n_vec_total; i += 256) {
            uint4 v = (i < n_vec_a) ? __ldg(sa + i) : __ldg(sb + (i - n_vec_a));
            __stcs(d_all + i, v);
            a0 = mix_u32(a0, v.x, 0x85ebca6bu);
            a1 = mix_u32(a1, v.y, 0xc2b2ae35u);
            a2 = mix_u32(a2, v.z, 0x27d4eb2du);
            a3 = mix_u32(a3, v.w, 0x165667b1u);
        }

        int warp_id = tid >> 5;
        int lane = tid & 31;
        uint64_t lh = (static_cast<uint64_t>(a0 ^ a2) << 32) | static_cast<uint64_t>(a1 ^ a3);
        lh = combine_u64(lh, static_cast<uint64_t>(row_elems * 2));
        #pragma unroll
        for (int offset = 16; offset >= 1; offset >>= 1) {
            uint32_t lo = static_cast<uint32_t>(lh);
            uint32_t hi = static_cast<uint32_t>(lh >> 32);
            uint32_t olo = __shfl_down_sync(0xffffffffu, lo, offset);
            uint32_t ohi = __shfl_down_sync(0xffffffffu, hi, offset);
            lh = combine_u64(lh, (static_cast<uint64_t>(ohi) << 32) | static_cast<uint64_t>(olo));
        }
        if (lane == 0) {
            smem_warp[warp_id] = lh;
        }
        __syncthreads();
        if (tid == 0) {
            uint64_t w0 = combine_u64(smem_warp[0], smem_warp[4]);
            uint64_t w1 = combine_u64(smem_warp[1], smem_warp[5]);
            uint64_t w2 = combine_u64(smem_warp[2], smem_warp[6]);
            uint64_t w3 = combine_u64(smem_warp[3], smem_warp[7]);
            h = combine_u64(combine_u64(w0, w2), combine_u64(w1, w3));
        }
    } else {
        for (int64_t i = tid; i < a_elems; i += 256) {
            dst[i] = src_a[i];
        }
        uint16_t* dst_b = dst + a_elems;
        for (int64_t i = tid; i < b_elems; i += 256) {
            dst_b[i] = src_b[i];
        }
        __syncthreads();
        h = block_digest_u64(
            reinterpret_cast<const uint8_t*>(dst),
            row_elems * 2,
            seed_lo ^ static_cast<uint32_t>(eid),
            seed_hi,
            smem_warp
        );
    }
    if (tid == 0) {
        digests_out[m] = static_cast<int64_t>(h);
    }
}

// One CTA (256 threads) per received expert slice m in [0, M).
// Verifies digest BEFORE writing into rollout pools; fails closed per slice on mismatch.
__global__ void k31_lora_unpack_verify_expert_slice_kernel(
    const uint16_t* __restrict__ packed_in,        // [M, a_elems + b_elems] BF16
    const int64_t* __restrict__ expected_digests,  // [M] int64
    const int32_t* __restrict__ expert_ids,        // [M] int32
    uint16_t* __restrict__ dst_a,                  // [E, a_elems] BF16
    uint16_t* __restrict__ dst_b,                  // [E, b_elems] BF16
    int32_t* __restrict__ mismatch_mask,           // [M] int32 (0=ok, 1=corrupt)
    int64_t* __restrict__ actual_digests,          // [M] int64
    int64_t a_elems,
    int64_t b_elems,
    uint32_t seed_lo,
    uint32_t seed_hi
) {
    __shared__ uint64_t smem_warp[8];
    __shared__ int32_t smem_ok;

    int64_t m = static_cast<int64_t>(blockIdx.x);
    int tid = threadIdx.x;
    int32_t eid = expert_ids[m];
    int64_t row_elems = a_elems + b_elems;
    const uint16_t* src = packed_in + m * row_elems;

    uint64_t h = block_digest_u64(
        reinterpret_cast<const uint8_t*>(src),
        row_elems * 2,
        seed_lo ^ static_cast<uint32_t>(eid),
        seed_hi,
        smem_warp
    );

    if (tid == 0) {
        int64_t actual = static_cast<int64_t>(h);
        actual_digests[m] = actual;
        int32_t ok = (actual == expected_digests[m]) ? 1 : 0;
        smem_ok = ok;
        mismatch_mask[m] = ok ? 0 : 1;
    }
    __syncthreads();

    // Fail-closed: do NOT overwrite rollout weights if integrity digest failed!
    if (smem_ok == 0) {
        return;
    }

    uint16_t* out_a = dst_a + static_cast<int64_t>(eid) * a_elems;
    uint16_t* out_b = dst_b + static_cast<int64_t>(eid) * b_elems;

    if ((a_elems & 7) == 0 && (reinterpret_cast<uintptr_t>(src) & 15u) == 0u
        && (reinterpret_cast<uintptr_t>(out_a) & 15u) == 0u) {
        const uint4* sa = reinterpret_cast<const uint4*>(src);
        uint4* da = reinterpret_cast<uint4*>(out_a);
        int64_t n_vec = a_elems >> 3;
        int64_t i = tid;
        int64_t limit4 = n_vec - 768;
        for (; i < limit4; i += 1024) {
            uint4 v0 = __ldg(sa + i);
            uint4 v1 = __ldg(sa + i + 256);
            uint4 v2 = __ldg(sa + i + 512);
            uint4 v3 = __ldg(sa + i + 768);
            __stcs(da + i, v0);
            __stcs(da + i + 256, v1);
            __stcs(da + i + 512, v2);
            __stcs(da + i + 768, v3);
        }
        for (; i < n_vec; i += 256) {
            __stcs(da + i, __ldg(sa + i));
        }
    } else {
        for (int64_t i = tid; i < a_elems; i += 256) {
            out_a[i] = src[i];
        }
    }

    const uint16_t* src_b = src + a_elems;
    if ((b_elems & 7) == 0 && (reinterpret_cast<uintptr_t>(src_b) & 15u) == 0u
        && (reinterpret_cast<uintptr_t>(out_b) & 15u) == 0u) {
        const uint4* sb = reinterpret_cast<const uint4*>(src_b);
        uint4* db = reinterpret_cast<uint4*>(out_b);
        int64_t n_vec = b_elems >> 3;
        int64_t i = tid;
        int64_t limit4 = n_vec - 768;
        for (; i < limit4; i += 1024) {
            uint4 v0 = __ldg(sb + i);
            uint4 v1 = __ldg(sb + i + 256);
            uint4 v2 = __ldg(sb + i + 512);
            uint4 v3 = __ldg(sb + i + 768);
            __stcs(db + i, v0);
            __stcs(db + i + 256, v1);
            __stcs(db + i + 512, v2);
            __stcs(db + i + 768, v3);
        }
        for (; i < n_vec; i += 256) {
            __stcs(db + i, __ldg(sb + i));
        }
    } else {
        for (int64_t i = tid; i < b_elems; i += 256) {
            out_b[i] = src_b[i];
        }
    }
}

// Fast 128-bit vectorized per-row bitwise diff + max_abs_diff + sum_abs_diff
// for BF16 trainer vs rollout activation/logit comparison.
__global__ void k31_lora_delta_diff_bf16_kernel(
    const uint16_t* __restrict__ a,       // [R, C] BF16
    const uint16_t* __restrict__ b,       // [R, C] BF16
    int32_t* __restrict__ bit_mismatches, // [R] int32
    float* __restrict__ max_abs_diff,     // [R] float32
    float* __restrict__ sum_abs_diff,     // [R] float32
    int64_t R,
    int64_t C
) {
    constexpr int WARPS_PER_BLOCK = 8;
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int64_t row = static_cast<int64_t>(blockIdx.x) * WARPS_PER_BLOCK + warp_id;
    if (row >= R) {
        return;
    }

    const uint16_t* pa = a + row * C;
    const uint16_t* pb = b + row * C;

    int32_t m_cnt = 0;
    float max_d = 0.0f;
    float sum_d = 0.0f;

    auto accum_pair = [&](uint16_t ua, uint16_t ub) {
        if (ua != ub) {
            ++m_cnt;
            __nv_bfloat16 ba = *reinterpret_cast<const __nv_bfloat16*>(&ua);
            __nv_bfloat16 bb = *reinterpret_cast<const __nv_bfloat16*>(&ub);
            float d = fabsf(__bfloat162float(ba) - __bfloat162float(bb));
            if (d > max_d) {
                max_d = d;
            }
            sum_d = __fadd_rn(sum_d, d);
        }
    };

    int64_t n_vec = C >> 3;
    bool aligned = (reinterpret_cast<uintptr_t>(pa) & 15u) == 0u
        && (reinterpret_cast<uintptr_t>(pb) & 15u) == 0u;
    if (aligned && n_vec > 0) {
        const uint4* va = reinterpret_cast<const uint4*>(pa);
        const uint4* vb = reinterpret_cast<const uint4*>(pb);
        auto proc_vec4 = [&](uint4 x, uint4 y) {
            if (((x.x ^ y.x) | (x.y ^ y.y) | (x.z ^ y.z) | (x.w ^ y.w)) == 0u) {
                return;
            }
            uint32_t ax[4] = {x.x, x.y, x.z, x.w};
            uint32_t ay[4] = {y.x, y.y, y.z, y.w};
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                if (ax[k] != ay[k]) {
                    accum_pair(static_cast<uint16_t>(ax[k] & 0xFFFFu),
                               static_cast<uint16_t>(ay[k] & 0xFFFFu));
                    accum_pair(static_cast<uint16_t>(ax[k] >> 16),
                               static_cast<uint16_t>(ay[k] >> 16));
                }
            }
        };
        int64_t i = lane;
        int64_t limit4 = n_vec - 96;
        for (; i < limit4; i += 128) {
            uint4 x0 = __ldg(va + i);
            uint4 y0 = __ldg(vb + i);
            uint4 x1 = __ldg(va + i + 32);
            uint4 y1 = __ldg(vb + i + 32);
            uint4 x2 = __ldg(va + i + 64);
            uint4 y2 = __ldg(vb + i + 64);
            uint4 x3 = __ldg(va + i + 96);
            uint4 y3 = __ldg(vb + i + 96);
            proc_vec4(x0, y0);
            proc_vec4(x1, y1);
            proc_vec4(x2, y2);
            proc_vec4(x3, y3);
        }
        for (; i < n_vec; i += 32) {
            proc_vec4(__ldg(va + i), __ldg(vb + i));
        }
        for (int64_t c = (n_vec << 3) + lane; c < C; c += 32) {
            accum_pair(pa[c], pb[c]);
        }
    } else {
        for (int64_t c = lane; c < C; c += 32) {
            accum_pair(pa[c], pb[c]);
        }
    }

    // 5-step balanced warp reduction
    #pragma unroll
    for (int offset = 16; offset >= 1; offset >>= 1) {
        m_cnt += __shfl_down_sync(0xffffffffu, m_cnt, offset);
        float om = __shfl_down_sync(0xffffffffu, max_d, offset);
        if (om > max_d) {
            max_d = om;
        }
        sum_d = __fadd_rn(sum_d, __shfl_down_sync(0xffffffffu, sum_d, offset));
    }

    if (lane == 0) {
        bit_mismatches[row] = m_cnt;
        max_abs_diff[row] = max_d;
        sum_abs_diff[row] = sum_d;
    }
}

}  // namespace

static void check_expert_slice(const torch::Tensor& a, const torch::Tensor& b,
                               const torch::Tensor& ids) {
    TORCH_CHECK(a.device() == b.device() && a.device() == ids.device(),
                "adapter tensors and expert_ids must share a device");
    TORCH_CHECK(a.dim() == 3 && b.dim() == 3 && a.size(0) == b.size(0) &&
                    a.size(1) == b.size(2), "expected compatible [E,R,K] and [E,N,R] adapters");
    TORCH_CHECK(ids.dim() == 1, "expert_ids must be one-dimensional");
    if (ids.numel() > 0) {
        TORCH_CHECK(at::logical_and(ids.ge(0), ids.lt(a.size(0))).all().item<bool>(),
                    "expert_ids out of range");
    }
}

std::vector<torch::Tensor> k31_lora_pack_expert_slice(
    torch::Tensor lora_a,
    torch::Tensor lora_b,
    torch::Tensor expert_ids,
    int64_t seed
) {
    TORCH_CHECK(lora_a.is_cuda() && lora_b.is_cuda() && expert_ids.is_cuda(),
                "lora_a, lora_b, expert_ids must be CUDA tensors");
    TORCH_CHECK(lora_a.scalar_type() == torch::kBFloat16
                && lora_b.scalar_type() == torch::kBFloat16,
                "lora_a and lora_b must be bfloat16");
    TORCH_CHECK(expert_ids.scalar_type() == torch::kInt32 && expert_ids.dim() == 1,
                "expert_ids must be 1D int32");
    check_expert_slice(lora_a, lora_b, expert_ids);

    auto ac = lora_a.contiguous();
    auto bc = lora_b.contiguous();
    auto ec = expert_ids.contiguous();

    int64_t E = ac.size(0);
    int64_t a_elems = ac.size(1) * ac.size(2);
    int64_t b_elems = bc.size(1) * bc.size(2);
    int64_t M = ec.size(0);

    auto packed = torch::empty({M, a_elems + b_elems}, ac.options());
    auto digests = torch::empty({M}, ac.options().dtype(torch::kInt64));
    if (M == 0) {
        return {packed, digests};
    }

    const c10::cuda::CUDAGuard device_guard(ac.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    uint64_t u_seed = static_cast<uint64_t>(seed);
    uint32_t seed_lo = static_cast<uint32_t>(u_seed & 0xffffffffull);
    uint32_t seed_hi = static_cast<uint32_t>(u_seed >> 32);

    k31_lora_pack_expert_slice_kernel<<<static_cast<int>(M), 256, 0, stream>>>(
        reinterpret_cast<const uint16_t*>(ac.data_ptr()),
        reinterpret_cast<const uint16_t*>(bc.data_ptr()),
        ec.data_ptr<int32_t>(),
        reinterpret_cast<uint16_t*>(packed.data_ptr()),
        digests.data_ptr<int64_t>(),
        E,
        a_elems,
        b_elems,
        seed_lo,
        seed_hi
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {packed, digests};
}

std::vector<torch::Tensor> k31_lora_unpack_verify_expert_slice(
    torch::Tensor packed_in,
    torch::Tensor expected_digests,
    torch::Tensor expert_ids,
    torch::Tensor dst_a,
    torch::Tensor dst_b,
    int64_t seed
) {
    TORCH_CHECK(packed_in.is_cuda() && expected_digests.is_cuda() && expert_ids.is_cuda()
                && dst_a.is_cuda() && dst_b.is_cuda(),
                "all tensors must be CUDA");
    TORCH_CHECK(packed_in.scalar_type() == torch::kBFloat16
                && dst_a.scalar_type() == torch::kBFloat16
                && dst_b.scalar_type() == torch::kBFloat16,
                "packed_in, dst_a, dst_b must be bfloat16");
    TORCH_CHECK(expected_digests.scalar_type() == torch::kInt64
                && expert_ids.scalar_type() == torch::kInt32,
                "expected_digests must be int64 and expert_ids must be int32");
    TORCH_CHECK(dst_a.is_contiguous() && dst_b.is_contiguous(),
                "dst_a and dst_b must be contiguous for in-place verified scatter");

    check_expert_slice(dst_a, dst_b, expert_ids);
    TORCH_CHECK(packed_in.device() == dst_a.device() && expected_digests.device() == dst_a.device(),
                "packed_in and expected_digests must be on the destination device");
    auto pc = packed_in.contiguous();
    auto dc = expected_digests.contiguous();
    auto ec = expert_ids.contiguous();

    int64_t a_elems = dst_a.size(1) * dst_a.size(2);
    int64_t b_elems = dst_b.size(1) * dst_b.size(2);
    int64_t M = ec.size(0);
    TORCH_CHECK(pc.dim() == 2 && pc.size(0) == M && pc.size(1) == a_elems + b_elems,
                "packed_in shape mismatch");
    TORCH_CHECK(dc.dim() == 1 && dc.size(0) == M, "expected_digests shape mismatch");

    auto mismatch = torch::zeros({M}, pc.options().dtype(torch::kInt32));
    auto actual = torch::empty({M}, pc.options().dtype(torch::kInt64));
    if (M == 0) {
        return {mismatch, actual};
    }

    const c10::cuda::CUDAGuard device_guard(pc.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    uint64_t u_seed = static_cast<uint64_t>(seed);
    uint32_t seed_lo = static_cast<uint32_t>(u_seed & 0xffffffffull);
    uint32_t seed_hi = static_cast<uint32_t>(u_seed >> 32);

    k31_lora_unpack_verify_expert_slice_kernel<<<static_cast<int>(M), 256, 0, stream>>>(
        reinterpret_cast<const uint16_t*>(pc.data_ptr()),
        dc.data_ptr<int64_t>(),
        ec.data_ptr<int32_t>(),
        reinterpret_cast<uint16_t*>(dst_a.data_ptr()),
        reinterpret_cast<uint16_t*>(dst_b.data_ptr()),
        mismatch.data_ptr<int32_t>(),
        actual.data_ptr<int64_t>(),
        a_elems,
        b_elems,
        seed_lo,
        seed_hi
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {mismatch, actual};
}

std::vector<torch::Tensor> k31_lora_delta_diff_stats(
    torch::Tensor train_out,
    torch::Tensor rollout_out
) {
    TORCH_CHECK(train_out.is_cuda() && rollout_out.is_cuda(), "inputs must be CUDA tensors");
    TORCH_CHECK(train_out.device() == rollout_out.device(), "inputs must share a device");
    TORCH_CHECK(train_out.scalar_type() == torch::kBFloat16
                && rollout_out.scalar_type() == torch::kBFloat16,
                "train_out and rollout_out must be bfloat16");
    TORCH_CHECK(train_out.sizes() == rollout_out.sizes(), "shape mismatch");
    TORCH_CHECK(train_out.dim() >= 1, "expected at least 1D tensor");

    auto ac = train_out.contiguous();
    auto bc = rollout_out.contiguous();
    int64_t R = ac.size(0);
    int64_t C = ac.numel() / std::max<int64_t>(R, 1);

    auto bit_m = torch::empty({R}, ac.options().dtype(torch::kInt32));
    auto max_d = torch::empty({R}, ac.options().dtype(torch::kFloat32));
    auto sum_d = torch::empty({R}, ac.options().dtype(torch::kFloat32));
    if (R == 0) {
        return {bit_m, max_d, sum_d};
    }

    const c10::cuda::CUDAGuard device_guard(ac.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    constexpr int WARPS_PER_BLOCK = 8;
    constexpr int BLOCK = WARPS_PER_BLOCK * 32;
    int grid = static_cast<int>((R + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK);
    k31_lora_delta_diff_bf16_kernel<<<grid, BLOCK, 0, stream>>>(
        reinterpret_cast<const uint16_t*>(ac.data_ptr()),
        reinterpret_cast<const uint16_t*>(bc.data_ptr()),
        bit_m.data_ptr<int32_t>(),
        max_d.data_ptr<float>(),
        sum_d.data_ptr<float>(),
        R,
        C
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {bit_m, max_d, sum_d};
}
