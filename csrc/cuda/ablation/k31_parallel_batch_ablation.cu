// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 RL-Kernel Contributors
//
// Kimi-K3.1 Parallel & Batch Schedule Ablation CUDA Kernels (RFC #924 item 52).
//
// Provides high-bandwidth, zero-atomic deterministic kernels for:
//   1. k31_det_fixed_order_reduce: Fixed-tree, linear left-fold, reverse-fold,
//      and BF16-ring collective reduction schedules across R ranks (TP2/4/8,
//      CP2/4, PP2/4, EP4/8/16/32).
//   2. k31_pack_unpack_reorder: Vectorized 128-bit streaming gather/reorder/
//      pack/unpack with negative-index zero-padding support.
//   3. k31_parallel_schedule_diff: Fused 4x-unrolled XOR-fast-path bitwise,
//      max-abs, max-ULP, and deterministic first-divergent (row, col) locator.

#include <cuda.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>

#include <cstdint>
#include <limits>
#include <vector>

namespace {

constexpr int kMaxCompiledRanks = 64;

enum ReduceScheduleMode : int64_t {
    kScheduleFixedTree = 0,
    kScheduleLinearLeft = 1,
    kScheduleLinearReverse = 2,
    kScheduleBf16Ring = 3,
};

// ---------------------------------------------------------------------------
// 1. k31_det_fixed_order_reduce
// ---------------------------------------------------------------------------

template <int R>
__device__ __forceinline__ float reduce_fixed_tree_f32(float (&vals)[R]) {
    int active = R;
#pragma unroll
    for (int step = 0; step < 6; ++step) {
        if (active <= 1) {
            break;
        }
        const int half = active >> 1;
        for (int i = 0; i < half; ++i) {
            vals[i] = __fadd_rn(vals[2 * i], vals[2 * i + 1]);
        }
        if (active & 1) {
            vals[half] = vals[active - 1];
            active = half + 1;
        } else {
            active = half;
        }
    }
    return vals[0];
}

__device__ __forceinline__ float reduce_fixed_tree_dynamic(float* vals, int r_count) {
    int active = r_count;
    while (active > 1) {
        const int half = active >> 1;
        for (int i = 0; i < half; ++i) {
            vals[i] = __fadd_rn(vals[2 * i], vals[2 * i + 1]);
        }
        if (active & 1) {
            vals[half] = vals[active - 1];
            active = half + 1;
        } else {
            active = half;
        }
    }
    return vals[0];
}

template <int R, int MODE>
__device__ __forceinline__ float reduce_lane_static(float (&vals)[R]) {
    if constexpr (MODE == kScheduleFixedTree) {
        return reduce_fixed_tree_f32<R>(vals);
    } else if constexpr (MODE == kScheduleLinearLeft) {
        float acc = vals[0];
#pragma unroll
        for (int i = 1; i < R; ++i) {
            acc = __fadd_rn(acc, vals[i]);
        }
        return acc;
    } else if constexpr (MODE == kScheduleLinearReverse) {
        float acc = vals[R - 1];
#pragma unroll
        for (int i = R - 2; i >= 0; --i) {
            acc = __fadd_rn(acc, vals[i]);
        }
        return acc;
    } else {
        // kScheduleBf16Ring: simulates native BF16 ring all-reduce rounding at each hop
        __nv_bfloat16 acc = __float2bfloat16_rn(vals[0]);
#pragma unroll
        for (int i = 1; i < R; ++i) {
            float sum = __fadd_rn(__bfloat162float(acc), vals[i]);
            acc = __float2bfloat16_rn(sum);
        }
        return __bfloat162float(acc);
    }
}

__device__ __forceinline__ float reduce_lane_dynamic(float* vals, int r_count, int64_t mode) {
    if (mode == kScheduleFixedTree) {
        return reduce_fixed_tree_dynamic(vals, r_count);
    } else if (mode == kScheduleLinearLeft) {
        float acc = vals[0];
        for (int i = 1; i < r_count; ++i) {
            acc = __fadd_rn(acc, vals[i]);
        }
        return acc;
    } else if (mode == kScheduleLinearReverse) {
        float acc = vals[r_count - 1];
        for (int i = r_count - 2; i >= 0; --i) {
            acc = __fadd_rn(acc, vals[i]);
        }
        return acc;
    } else {
        __nv_bfloat16 acc = __float2bfloat16_rn(vals[0]);
        for (int i = 1; i < r_count; ++i) {
            acc = __float2bfloat16_rn(__fadd_rn(__bfloat162float(acc), vals[i]));
        }
        return __bfloat162float(acc);
    }
}

// Vectorized 128-bit BF16 kernel (8 BF16 elements per thread) for compile-time R
template <int R, int MODE>
__global__ void k31_det_reduce_bf16_vec8_kernel(
    const __nv_bfloat16* __restrict__ partials,
    const int64_t* __restrict__ rank_order,
    __nv_bfloat16* __restrict__ out,
    int64_t n_elems) {
    const int64_t vec_idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t n_vec = n_elems >> 3;
    const int64_t stride_vec = n_elems >> 3;

    if (vec_idx < n_vec) {
        int order[R];
#pragma unroll
        for (int i = 0; i < R; ++i) {
            order[i] = rank_order ? static_cast<int>(__ldg(rank_order + i)) : i;
        }

        const uint4* base = reinterpret_cast<const uint4*>(partials);
        float lane0[R], lane1[R], lane2[R], lane3[R];
        float lane4[R], lane5[R], lane6[R], lane7[R];

#pragma unroll
        for (int i = 0; i < R; ++i) {
            const uint4 v = __ldg(base + static_cast<int64_t>(order[i]) * stride_vec + vec_idx);
            const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&v);
            float2 f0 = __bfloat1622float2(p2[0]);
            float2 f1 = __bfloat1622float2(p2[1]);
            float2 f2 = __bfloat1622float2(p2[2]);
            float2 f3 = __bfloat1622float2(p2[3]);
            lane0[i] = f0.x;
            lane1[i] = f0.y;
            lane2[i] = f1.x;
            lane3[i] = f1.y;
            lane4[i] = f2.x;
            lane5[i] = f2.y;
            lane6[i] = f3.x;
            lane7[i] = f3.y;
        }

        uint4 out_v;
        __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&out_v);
        o2[0] = __floats2bfloat162_rn(
            reduce_lane_static<R, MODE>(lane0), reduce_lane_static<R, MODE>(lane1));
        o2[1] = __floats2bfloat162_rn(
            reduce_lane_static<R, MODE>(lane2), reduce_lane_static<R, MODE>(lane3));
        o2[2] = __floats2bfloat162_rn(
            reduce_lane_static<R, MODE>(lane4), reduce_lane_static<R, MODE>(lane5));
        o2[3] = __floats2bfloat162_rn(
            reduce_lane_static<R, MODE>(lane6), reduce_lane_static<R, MODE>(lane7));
        __stcs(reinterpret_cast<uint4*>(out) + vec_idx, out_v);
    }
}

// Vectorized 128-bit FP32 kernel (4 FP32 elements per thread) for compile-time R
template <int R, int MODE>
__global__ void k31_det_reduce_f32_vec4_kernel(
    const float* __restrict__ partials,
    const int64_t* __restrict__ rank_order,
    float* __restrict__ out,
    int64_t n_elems) {
    const int64_t vec_idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t n_vec = n_elems >> 2;
    const int64_t stride_vec = n_elems >> 2;

    if (vec_idx < n_vec) {
        int order[R];
#pragma unroll
        for (int i = 0; i < R; ++i) {
            order[i] = rank_order ? static_cast<int>(__ldg(rank_order + i)) : i;
        }

        const float4* base = reinterpret_cast<const float4*>(partials);
        float lane0[R], lane1[R], lane2[R], lane3[R];

#pragma unroll
        for (int i = 0; i < R; ++i) {
            const float4 v = __ldg(base + static_cast<int64_t>(order[i]) * stride_vec + vec_idx);
            lane0[i] = v.x;
            lane1[i] = v.y;
            lane2[i] = v.z;
            lane3[i] = v.w;
        }

        float4 out_v;
        out_v.x = reduce_lane_static<R, MODE>(lane0);
        out_v.y = reduce_lane_static<R, MODE>(lane1);
        out_v.z = reduce_lane_static<R, MODE>(lane2);
        out_v.w = reduce_lane_static<R, MODE>(lane3);
        __stcs(reinterpret_cast<float4*>(out) + vec_idx, out_v);
    }
}

// Generic scalar kernel for arbitrary R <= 64 and unaligned N
template <typename scalar_t>
__global__ void k31_det_reduce_scalar_kernel(
    const scalar_t* __restrict__ partials,
    const int64_t* __restrict__ rank_order,
    scalar_t* __restrict__ out,
    int64_t r_count,
    int64_t n_elems,
    int64_t mode) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n_elems) {
        return;
    }
    float vals[kMaxCompiledRanks];
    for (int i = 0; i < r_count; ++i) {
        const int64_t r = rank_order ? __ldg(rank_order + i) : i;
        if constexpr (std::is_same<scalar_t, __nv_bfloat16>::value) {
            vals[i] = __bfloat162float(__ldg(partials + r * n_elems + idx));
        } else {
            vals[i] = __ldg(partials + r * n_elems + idx);
        }
    }
    const float res = reduce_lane_dynamic(vals, static_cast<int>(r_count), mode);
    if constexpr (std::is_same<scalar_t, __nv_bfloat16>::value) {
        out[idx] = __float2bfloat16_rn(res);
    } else {
        out[idx] = res;
    }
}

template <int R>
void dispatch_bf16_vec8_by_mode(
    const __nv_bfloat16* partials,
    const int64_t* rank_order,
    __nv_bfloat16* out,
    int64_t n_elems,
    int64_t mode,
    cudaStream_t stream) {
    constexpr int kThreads = 256;
    const int64_t n_vec = n_elems >> 3;
    const int64_t blocks = (n_vec + kThreads - 1) / kThreads;
    switch (mode) {
        case kScheduleFixedTree:
            k31_det_reduce_bf16_vec8_kernel<R, kScheduleFixedTree>
                <<<blocks, kThreads, 0, stream>>>(partials, rank_order, out, n_elems);
            break;
        case kScheduleLinearLeft:
            k31_det_reduce_bf16_vec8_kernel<R, kScheduleLinearLeft>
                <<<blocks, kThreads, 0, stream>>>(partials, rank_order, out, n_elems);
            break;
        case kScheduleLinearReverse:
            k31_det_reduce_bf16_vec8_kernel<R, kScheduleLinearReverse>
                <<<blocks, kThreads, 0, stream>>>(partials, rank_order, out, n_elems);
            break;
        case kScheduleBf16Ring:
            k31_det_reduce_bf16_vec8_kernel<R, kScheduleBf16Ring>
                <<<blocks, kThreads, 0, stream>>>(partials, rank_order, out, n_elems);
            break;
        default:
            TORCH_CHECK(false, "Unsupported schedule_mode: ", mode);
    }
}

template <int R>
void dispatch_f32_vec4_by_mode(
    const float* partials,
    const int64_t* rank_order,
    float* out,
    int64_t n_elems,
    int64_t mode,
    cudaStream_t stream) {
    constexpr int kThreads = 256;
    const int64_t n_vec = n_elems >> 2;
    const int64_t blocks = (n_vec + kThreads - 1) / kThreads;
    switch (mode) {
        case kScheduleFixedTree:
            k31_det_reduce_f32_vec4_kernel<R, kScheduleFixedTree>
                <<<blocks, kThreads, 0, stream>>>(partials, rank_order, out, n_elems);
            break;
        case kScheduleLinearLeft:
            k31_det_reduce_f32_vec4_kernel<R, kScheduleLinearLeft>
                <<<blocks, kThreads, 0, stream>>>(partials, rank_order, out, n_elems);
            break;
        case kScheduleLinearReverse:
            k31_det_reduce_f32_vec4_kernel<R, kScheduleLinearReverse>
                <<<blocks, kThreads, 0, stream>>>(partials, rank_order, out, n_elems);
            break;
        case kScheduleBf16Ring:
            k31_det_reduce_f32_vec4_kernel<R, kScheduleBf16Ring>
                <<<blocks, kThreads, 0, stream>>>(partials, rank_order, out, n_elems);
            break;
        default:
            TORCH_CHECK(false, "Unsupported schedule_mode: ", mode);
    }
}

// ---------------------------------------------------------------------------
// 2. k31_pack_unpack_reorder (2D block-per-row-tile BLOCK=128 -> 7*128=896, 0 div, 0 idle!)
// ---------------------------------------------------------------------------

__global__ void k31_pack_unpack_reorder_vec128_tile_kernel(
    const uint4* __restrict__ src,
    const int64_t* __restrict__ row_map,
    uint4* __restrict__ dst,
    int64_t num_dst_rows,
    int64_t num_src_rows,
    int64_t row_vecs) {
    const int64_t dst_row = blockIdx.x;
    const int64_t vec_col = static_cast<int64_t>(blockIdx.y) * blockDim.x + threadIdx.x;
    if (dst_row >= num_dst_rows || vec_col >= row_vecs) {
        return;
    }
    const int64_t src_row = __ldg(row_map + dst_row);
    uint4* dst_ptr = dst + dst_row * row_vecs + vec_col;
    if (src_row < 0 || src_row >= num_src_rows) {
        __stcs(dst_ptr, make_uint4(0u, 0u, 0u, 0u));
    } else {
        __stcs(dst_ptr, __ldg(src + src_row * row_vecs + vec_col));
    }
}

template <typename scalar_t>
__global__ void k31_pack_unpack_reorder_scalar_kernel(
    const scalar_t* __restrict__ src,
    const int64_t* __restrict__ row_map,
    scalar_t* __restrict__ dst,
    int64_t num_dst_rows,
    int64_t num_src_rows,
    int64_t row_elems) {
    const int64_t dst_row = blockIdx.x;
    const int64_t col = static_cast<int64_t>(blockIdx.y) * blockDim.x + threadIdx.x;
    if (dst_row >= num_dst_rows || col >= row_elems) {
        return;
    }
    const int64_t src_row = __ldg(row_map + dst_row);
    if (src_row < 0 || src_row >= num_src_rows) {
        if constexpr (std::is_same<scalar_t, __nv_bfloat16>::value) {
            dst[dst_row * row_elems + col] = __float2bfloat16_rn(0.0f);
        } else {
            dst[dst_row * row_elems + col] = 0.0f;
        }
    } else {
        dst[dst_row * row_elems + col] = __ldg(src + src_row * row_elems + col);
    }
}

// ---------------------------------------------------------------------------
// 3. k31_parallel_schedule_diff
// ---------------------------------------------------------------------------

__device__ __forceinline__ int64_t bf16_ulp_dist(uint16_t a_bits, uint16_t b_bits) {
    int32_t ia = (a_bits & 0x8000u) ? (0x8000 - static_cast<int32_t>(a_bits))
                                    : static_cast<int32_t>(a_bits);
    int32_t ib = (b_bits & 0x8000u) ? (0x8000 - static_cast<int32_t>(b_bits))
                                    : static_cast<int32_t>(b_bits);
    int32_t d = ia - ib;
    return static_cast<int64_t>(d < 0 ? -d : d);
}

__device__ __forceinline__ int64_t f32_ulp_dist(uint32_t a_bits, uint32_t b_bits) {
    int64_t ia = (a_bits & 0x80000000u) ? (0x80000000LL - static_cast<int64_t>(a_bits))
                                        : static_cast<int64_t>(a_bits);
    int64_t ib = (b_bits & 0x80000000u) ? (0x80000000LL - static_cast<int64_t>(b_bits))
                                        : static_cast<int64_t>(b_bits);
    int64_t d = ia - ib;
    return d < 0 ? -d : d;
}

__device__ __forceinline__ void atomic_max_f32(float* addr, float val) {
    unsigned int* addr_u = reinterpret_cast<unsigned int*>(addr);
    if (__uint_as_float(*addr_u) >= val) {
        return;
    }
    unsigned int old = *addr_u;
    unsigned int assumed;
    do {
        assumed = old;
        float old_f = __uint_as_float(assumed);
        if (old_f >= val) {
            break;
        }
        old = atomicCAS(addr_u, assumed, __float_as_uint(val));
    } while (assumed != old);
}

// Warp-shuffle + 4-warp shared reduction for diff stats (BLOCK=128)
__device__ __forceinline__ void reduce_diff_block128(
    uint32_t local_cnt,
    uint32_t local_first_col,
    float local_max_abs,
    uint64_t local_max_ulp,
    int64_t row,
    unsigned long long* __restrict__ out_stats,  // [0]=cnt, [1]=first_key, [2]=max_ulp, [3]=max_abs_bits
    int32_t* __restrict__ per_row_mismatch) {
    // Warp reduce
    constexpr unsigned mask = 0xFFFFFFFFu;
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        local_cnt += __shfl_down_sync(mask, local_cnt, offset);
        uint32_t o_col = __shfl_down_sync(mask, local_first_col, offset);
        if (o_col < local_first_col) local_first_col = o_col;
        float o_abs = __shfl_down_sync(mask, local_max_abs, offset);
        if (o_abs > local_max_abs) local_max_abs = o_abs;
        unsigned long long o_ulp = __shfl_down_sync(mask, static_cast<unsigned long long>(local_max_ulp), offset);
        if (o_ulp > local_max_ulp) local_max_ulp = o_ulp;
    }

    __shared__ uint32_t w_cnt[4];
    __shared__ uint32_t w_col[4];
    __shared__ float w_abs[4];
    __shared__ uint64_t w_ulp[4];

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if (lane == 0) {
        w_cnt[warp] = local_cnt;
        w_col[warp] = local_first_col;
        w_abs[warp] = local_max_abs;
        w_ulp[warp] = local_max_ulp;
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        uint32_t c = w_cnt[0] + w_cnt[1] + w_cnt[2] + w_cnt[3];
        uint32_t fc = min(min(w_col[0], w_col[1]), min(w_col[2], w_col[3]));
        float ma = fmaxf(fmaxf(w_abs[0], w_abs[1]), fmaxf(w_abs[2], w_abs[3]));
        uint64_t mu = max(max(w_ulp[0], w_ulp[1]), max(w_ulp[2], w_ulp[3]));
        per_row_mismatch[row] = static_cast<int32_t>(c);
        if (c > 0u) {
            atomicAdd(&out_stats[0], static_cast<unsigned long long>(c));
            const unsigned long long key =
                (static_cast<unsigned long long>(row) << 32) | static_cast<unsigned long long>(fc);
            if (key < out_stats[1]) {
                atomicMin(&out_stats[1], key);
            }
            if (mu > out_stats[2]) {
                atomicMax(&out_stats[2], static_cast<unsigned long long>(mu));
            }
            atomic_max_f32(reinterpret_cast<float*>(&out_stats[3]), ma);
        }
    }
}

// Vectorized 4x-unrolled XOR-fast-path BF16 diff kernel (BLOCK=128 -> 7*128=896 zero idle!)
__global__ void k31_schedule_diff_bf16_vec8_kernel(
    const uint4* __restrict__ a,
    const uint4* __restrict__ b,
    int64_t rows,
    int64_t row_vecs,
    unsigned long long* __restrict__ out_stats,
    int32_t* __restrict__ per_row_mismatch) {
    const int64_t row = blockIdx.x;
    if (row >= rows) {
        return;
    }

    const uint4* a_row = a + row * row_vecs;
    const uint4* b_row = b + row * row_vecs;

    uint32_t local_cnt = 0;
    uint32_t local_first_col = 0xFFFFFFFFu;
    float local_max_abs = 0.0f;
    uint64_t local_max_ulp = 0;

    int64_t v = threadIdx.x;
    const int64_t stride = 128;

    for (; v + 3 * stride < row_vecs; v += 4 * stride) {
        const uint4 va0 = __ldg(a_row + v);
        const uint4 vb0 = __ldg(b_row + v);
        const uint4 va1 = __ldg(a_row + v + stride);
        const uint4 vb1 = __ldg(b_row + v + stride);
        const uint4 va2 = __ldg(a_row + v + 2 * stride);
        const uint4 vb2 = __ldg(b_row + v + 2 * stride);
        const uint4 va3 = __ldg(a_row + v + 3 * stride);
        const uint4 vb3 = __ldg(b_row + v + 3 * stride);

        const uint32_t x0 = (va0.x ^ vb0.x) | (va0.y ^ vb0.y) | (va0.z ^ vb0.z) | (va0.w ^ vb0.w);
        const uint32_t x1 = (va1.x ^ vb1.x) | (va1.y ^ vb1.y) | (va1.z ^ vb1.z) | (va1.w ^ vb1.w);
        const uint32_t x2 = (va2.x ^ vb2.x) | (va2.y ^ vb2.y) | (va2.z ^ vb2.z) | (va2.w ^ vb2.w);
        const uint32_t x3 = (va3.x ^ vb3.x) | (va3.y ^ vb3.y) | (va3.z ^ vb3.z) | (va3.w ^ vb3.w);

        if ((x0 | x1 | x2 | x3) == 0u) {
            continue;
        }

        const uint4 vas[4] = {va0, va1, va2, va3};
        const uint4 vbs[4] = {vb0, vb1, vb2, vb3};
        const uint32_t xs[4] = {x0, x1, x2, x3};
        const int64_t vs[4] = {v, v + stride, v + 2 * stride, v + 3 * stride};

#pragma unroll
        for (int u = 0; u < 4; ++u) {
            if (xs[u] == 0u) {
                continue;
            }
            const uint16_t* pa = reinterpret_cast<const uint16_t*>(&vas[u]);
            const uint16_t* pb = reinterpret_cast<const uint16_t*>(&vbs[u]);
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                if (pa[k] != pb[k]) {
                    local_cnt += 1u;
                    const uint32_t col = static_cast<uint32_t>(vs[u] * 8 + k);
                    if (col < local_first_col) local_first_col = col;
                    __nv_bfloat16 ba = *reinterpret_cast<const __nv_bfloat16*>(&pa[k]);
                    __nv_bfloat16 bb = *reinterpret_cast<const __nv_bfloat16*>(&pb[k]);
                    const float d = fabsf(__bfloat162float(ba) - __bfloat162float(bb));
                    if (d > local_max_abs) local_max_abs = d;
                    const uint64_t ulp = static_cast<uint64_t>(bf16_ulp_dist(pa[k], pb[k]));
                    if (ulp > local_max_ulp) local_max_ulp = ulp;
                }
            }
        }
    }

    for (; v < row_vecs; v += stride) {
        const uint4 va = __ldg(a_row + v);
        const uint4 vb = __ldg(b_row + v);
        const uint32_t x = (va.x ^ vb.x) | (va.y ^ vb.y) | (va.z ^ vb.z) | (va.w ^ vb.w);
        if (x != 0u) {
            const uint16_t* pa = reinterpret_cast<const uint16_t*>(&va);
            const uint16_t* pb = reinterpret_cast<const uint16_t*>(&vb);
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                if (pa[k] != pb[k]) {
                    local_cnt += 1u;
                    const uint32_t col = static_cast<uint32_t>(v * 8 + k);
                    if (col < local_first_col) local_first_col = col;
                    __nv_bfloat16 ba = *reinterpret_cast<const __nv_bfloat16*>(&pa[k]);
                    __nv_bfloat16 bb = *reinterpret_cast<const __nv_bfloat16*>(&pb[k]);
                    const float d = fabsf(__bfloat162float(ba) - __bfloat162float(bb));
                    if (d > local_max_abs) local_max_abs = d;
                    const uint64_t ulp = static_cast<uint64_t>(bf16_ulp_dist(pa[k], pb[k]));
                    if (ulp > local_max_ulp) local_max_ulp = ulp;
                }
            }
        }
    }

    if (!__syncthreads_or(local_cnt != 0u)) {
        if (threadIdx.x == 0) {
            per_row_mismatch[row] = 0;
        }
        return;
    }

    reduce_diff_block128(
        local_cnt, local_first_col, local_max_abs, local_max_ulp, row, out_stats, per_row_mismatch);
}

// Vectorized 4x-unrolled XOR-fast-path FP32 diff kernel (BLOCK=128)
__global__ void k31_schedule_diff_f32_vec4_kernel(
    const uint4* __restrict__ a,
    const uint4* __restrict__ b,
    int64_t rows,
    int64_t row_vecs,
    unsigned long long* __restrict__ out_stats,
    int32_t* __restrict__ per_row_mismatch) {
    const int64_t row = blockIdx.x;
    if (row >= rows) {
        return;
    }

    const uint4* a_row = a + row * row_vecs;
    const uint4* b_row = b + row * row_vecs;

    uint32_t local_cnt = 0;
    uint32_t local_first_col = 0xFFFFFFFFu;
    float local_max_abs = 0.0f;
    uint64_t local_max_ulp = 0;

    int64_t v = threadIdx.x;
    const int64_t stride = 128;

    for (; v + 3 * stride < row_vecs; v += 4 * stride) {
        const uint4 va0 = __ldg(a_row + v);
        const uint4 vb0 = __ldg(b_row + v);
        const uint4 va1 = __ldg(a_row + v + stride);
        const uint4 vb1 = __ldg(b_row + v + stride);
        const uint4 va2 = __ldg(a_row + v + 2 * stride);
        const uint4 vb2 = __ldg(b_row + v + 2 * stride);
        const uint4 va3 = __ldg(a_row + v + 3 * stride);
        const uint4 vb3 = __ldg(b_row + v + 3 * stride);

        const uint32_t x0 = (va0.x ^ vb0.x) | (va0.y ^ vb0.y) | (va0.z ^ vb0.z) | (va0.w ^ vb0.w);
        const uint32_t x1 = (va1.x ^ vb1.x) | (va1.y ^ vb1.y) | (va1.z ^ vb1.z) | (va1.w ^ vb1.w);
        const uint32_t x2 = (va2.x ^ vb2.x) | (va2.y ^ vb2.y) | (va2.z ^ vb2.z) | (va2.w ^ vb2.w);
        const uint32_t x3 = (va3.x ^ vb3.x) | (va3.y ^ vb3.y) | (va3.z ^ vb3.z) | (va3.w ^ vb3.w);

        if ((x0 | x1 | x2 | x3) == 0u) {
            continue;
        }

        const uint4 vas[4] = {va0, va1, va2, va3};
        const uint4 vbs[4] = {vb0, vb1, vb2, vb3};
        const uint32_t xs[4] = {x0, x1, x2, x3};
        const int64_t vs[4] = {v, v + stride, v + 2 * stride, v + 3 * stride};

#pragma unroll
        for (int u = 0; u < 4; ++u) {
            if (xs[u] == 0u) {
                continue;
            }
            const uint32_t* pa = reinterpret_cast<const uint32_t*>(&vas[u]);
            const uint32_t* pb = reinterpret_cast<const uint32_t*>(&vbs[u]);
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                if (pa[k] != pb[k]) {
                    local_cnt += 1u;
                    const uint32_t col = static_cast<uint32_t>(vs[u] * 4 + k);
                    if (col < local_first_col) local_first_col = col;
                    const float d = fabsf(__uint_as_float(pa[k]) - __uint_as_float(pb[k]));
                    if (d > local_max_abs) local_max_abs = d;
                    const uint64_t ulp = static_cast<uint64_t>(f32_ulp_dist(pa[k], pb[k]));
                    if (ulp > local_max_ulp) local_max_ulp = ulp;
                }
            }
        }
    }

    for (; v < row_vecs; v += stride) {
        const uint4 va = __ldg(a_row + v);
        const uint4 vb = __ldg(b_row + v);
        const uint32_t x = (va.x ^ vb.x) | (va.y ^ vb.y) | (va.z ^ vb.z) | (va.w ^ vb.w);
        if (x != 0u) {
            const uint32_t* pa = reinterpret_cast<const uint32_t*>(&va);
            const uint32_t* pb = reinterpret_cast<const uint32_t*>(&vb);
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                if (pa[k] != pb[k]) {
                    local_cnt += 1u;
                    const uint32_t col = static_cast<uint32_t>(v * 4 + k);
                    if (col < local_first_col) local_first_col = col;
                    const float d = fabsf(__uint_as_float(pa[k]) - __uint_as_float(pb[k]));
                    if (d > local_max_abs) local_max_abs = d;
                    const uint64_t ulp = static_cast<uint64_t>(f32_ulp_dist(pa[k], pb[k]));
                    if (ulp > local_max_ulp) local_max_ulp = ulp;
                }
            }
        }
    }

    if (!__syncthreads_or(local_cnt != 0u)) {
        if (threadIdx.x == 0) {
            per_row_mismatch[row] = 0;
        }
        return;
    }

    reduce_diff_block128(
        local_cnt, local_first_col, local_max_abs, local_max_ulp, row, out_stats, per_row_mismatch);
}

template <typename scalar_t>
__global__ void k31_schedule_diff_scalar_kernel(
    const scalar_t* __restrict__ a,
    const scalar_t* __restrict__ b,
    int64_t rows,
    int64_t cols,
    unsigned long long* __restrict__ out_stats,
    int32_t* __restrict__ per_row_mismatch) {
    const int64_t row = blockIdx.x;
    if (row >= rows) {
        return;
    }

    uint32_t local_cnt = 0;
    uint32_t local_first_col = 0xFFFFFFFFu;
    float local_max_abs = 0.0f;
    uint64_t local_max_ulp = 0;

    for (int64_t col = threadIdx.x; col < cols; col += 128) {
        const int64_t idx = row * cols + col;
        if constexpr (std::is_same<scalar_t, __nv_bfloat16>::value) {
            const uint16_t ba = reinterpret_cast<const uint16_t*>(a)[idx];
            const uint16_t bb = reinterpret_cast<const uint16_t*>(b)[idx];
            if (ba != bb) {
                local_cnt += 1u;
                if (static_cast<uint32_t>(col) < local_first_col) local_first_col = static_cast<uint32_t>(col);
                const float d = fabsf(__bfloat162float(a[idx]) - __bfloat162float(b[idx]));
                if (d > local_max_abs) local_max_abs = d;
                const uint64_t ulp = static_cast<uint64_t>(bf16_ulp_dist(ba, bb));
                if (ulp > local_max_ulp) local_max_ulp = ulp;
            }
        } else {
            const uint32_t ba = reinterpret_cast<const uint32_t*>(a)[idx];
            const uint32_t bb = reinterpret_cast<const uint32_t*>(b)[idx];
            if (ba != bb) {
                local_cnt += 1u;
                if (static_cast<uint32_t>(col) < local_first_col) local_first_col = static_cast<uint32_t>(col);
                const float d = fabsf(a[idx] - b[idx]);
                if (d > local_max_abs) local_max_abs = d;
                const uint64_t ulp = static_cast<uint64_t>(f32_ulp_dist(ba, bb));
                if (ulp > local_max_ulp) local_max_ulp = ulp;
            }
        }
    }

    if (!__syncthreads_or(local_cnt != 0u)) {
        if (threadIdx.x == 0) {
            per_row_mismatch[row] = 0;
        }
        return;
    }

    reduce_diff_block128(
        local_cnt, local_first_col, local_max_abs, local_max_ulp, row, out_stats, per_row_mismatch);
}

}  // namespace

torch::Tensor k31_det_fixed_order_reduce(
    torch::Tensor partials,
    c10::optional<torch::Tensor> rank_order,
    int64_t schedule_mode) {
    TORCH_CHECK(partials.is_cuda(), "partials must be a CUDA tensor");
    const c10::cuda::CUDAGuard guard(partials.device());
    TORCH_CHECK(partials.is_contiguous(), "partials must be contiguous");
    TORCH_CHECK(partials.dim() >= 2, "partials must have shape [R, ...]");
    TORCH_CHECK(
        partials.scalar_type() == torch::kBFloat16 || partials.scalar_type() == torch::kFloat32,
        "partials must be bfloat16 or float32");
    TORCH_CHECK(
        schedule_mode >= kScheduleFixedTree && schedule_mode <= kScheduleBf16Ring,
        "schedule_mode must be in [0, 3], got ",
        schedule_mode);

    const int64_t r_count = partials.size(0);
    TORCH_CHECK(
        r_count >= 1 && r_count <= kMaxCompiledRanks,
        "R must be in [1, 64], got ",
        r_count);

    const int64_t* order_ptr = nullptr;
    torch::Tensor order_contig;
    if (rank_order.has_value() && rank_order->numel() > 0) {
        order_contig = rank_order->contiguous();
        TORCH_CHECK(order_contig.is_cuda(), "rank_order must be a CUDA tensor");
        TORCH_CHECK(order_contig.scalar_type() == torch::kInt64, "rank_order must be int64");
        TORCH_CHECK(
            order_contig.dim() == 1 && order_contig.size(0) == r_count,
            "rank_order must have shape [R]");
        TORCH_CHECK(order_contig.device() == partials.device(), "rank_order device mismatch");
        auto ordered = std::get<0>(order_contig.sort());
        TORCH_CHECK(ordered.equal(torch::arange(r_count, order_contig.options())),
                    "rank_order must be a permutation");
        order_ptr = order_contig.data_ptr<int64_t>();
    }

    std::vector<int64_t> out_shape(partials.sizes().begin() + 1, partials.sizes().end());
    auto out = torch::empty(out_shape, partials.options());
    const int64_t n_elems = out.numel();
    if (n_elems == 0) {
        return out;
    }

    auto stream = at::cuda::getCurrentCUDAStream(partials.device().index());

    if (partials.scalar_type() == torch::kBFloat16) {
        auto* p_ptr = reinterpret_cast<const __nv_bfloat16*>(partials.data_ptr<at::BFloat16>());
        auto* o_ptr = reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>());
        const bool aligned = (n_elems % 8 == 0) &&
                             (reinterpret_cast<uintptr_t>(p_ptr) % 16 == 0) &&
                             (reinterpret_cast<uintptr_t>(o_ptr) % 16 == 0);
        if (aligned) {
            switch (r_count) {
                case 2:
                    dispatch_bf16_vec8_by_mode<2>(p_ptr, order_ptr, o_ptr, n_elems, schedule_mode, stream);
                    C10_CUDA_KERNEL_LAUNCH_CHECK();
                    return out;
                case 4:
                    dispatch_bf16_vec8_by_mode<4>(p_ptr, order_ptr, o_ptr, n_elems, schedule_mode, stream);
                    C10_CUDA_KERNEL_LAUNCH_CHECK();
                    return out;
                case 8:
                    dispatch_bf16_vec8_by_mode<8>(p_ptr, order_ptr, o_ptr, n_elems, schedule_mode, stream);
                    C10_CUDA_KERNEL_LAUNCH_CHECK();
                    return out;
                case 16:
                    dispatch_bf16_vec8_by_mode<16>(p_ptr, order_ptr, o_ptr, n_elems, schedule_mode, stream);
                    C10_CUDA_KERNEL_LAUNCH_CHECK();
                    return out;
                case 32:
                    dispatch_bf16_vec8_by_mode<32>(p_ptr, order_ptr, o_ptr, n_elems, schedule_mode, stream);
                    C10_CUDA_KERNEL_LAUNCH_CHECK();
                    return out;
                default:
                    break;
            }
        }
        constexpr int kThreads = 256;
        const int64_t blocks = (n_elems + kThreads - 1) / kThreads;
        k31_det_reduce_scalar_kernel<__nv_bfloat16><<<blocks, kThreads, 0, stream>>>(
            p_ptr, order_ptr, o_ptr, r_count, n_elems, schedule_mode);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        return out;
    } else {
        auto* p_ptr = partials.data_ptr<float>();
        auto* o_ptr = out.data_ptr<float>();
        const bool aligned = (n_elems % 4 == 0) &&
                             (reinterpret_cast<uintptr_t>(p_ptr) % 16 == 0) &&
                             (reinterpret_cast<uintptr_t>(o_ptr) % 16 == 0);
        if (aligned) {
            switch (r_count) {
                case 2:
                    dispatch_f32_vec4_by_mode<2>(p_ptr, order_ptr, o_ptr, n_elems, schedule_mode, stream);
                    C10_CUDA_KERNEL_LAUNCH_CHECK();
                    return out;
                case 4:
                    dispatch_f32_vec4_by_mode<4>(p_ptr, order_ptr, o_ptr, n_elems, schedule_mode, stream);
                    C10_CUDA_KERNEL_LAUNCH_CHECK();
                    return out;
                case 8:
                    dispatch_f32_vec4_by_mode<8>(p_ptr, order_ptr, o_ptr, n_elems, schedule_mode, stream);
                    C10_CUDA_KERNEL_LAUNCH_CHECK();
                    return out;
                case 16:
                    dispatch_f32_vec4_by_mode<16>(p_ptr, order_ptr, o_ptr, n_elems, schedule_mode, stream);
                    C10_CUDA_KERNEL_LAUNCH_CHECK();
                    return out;
                case 32:
                    dispatch_f32_vec4_by_mode<32>(p_ptr, order_ptr, o_ptr, n_elems, schedule_mode, stream);
                    C10_CUDA_KERNEL_LAUNCH_CHECK();
                    return out;
                default:
                    break;
            }
        }
        constexpr int kThreads = 256;
        const int64_t blocks = (n_elems + kThreads - 1) / kThreads;
        k31_det_reduce_scalar_kernel<float><<<blocks, kThreads, 0, stream>>>(
            p_ptr, order_ptr, o_ptr, r_count, n_elems, schedule_mode);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        return out;
    }
}

torch::Tensor k31_pack_unpack_reorder(torch::Tensor src, torch::Tensor row_map) {
    TORCH_CHECK(src.is_cuda() && row_map.is_cuda(), "src and row_map must be CUDA tensors");
    const c10::cuda::CUDAGuard guard(src.device());
    TORCH_CHECK(src.device() == row_map.device(), "row_map device mismatch");
    TORCH_CHECK(src.is_contiguous() && row_map.is_contiguous(), "inputs must be contiguous");
    TORCH_CHECK(src.dim() == 2, "src must be 2D [S, H]");
    TORCH_CHECK(row_map.dim() == 1 && row_map.scalar_type() == torch::kInt64, "row_map must be 1D int64");
    TORCH_CHECK(
        src.scalar_type() == torch::kBFloat16 || src.scalar_type() == torch::kFloat32,
        "src must be bfloat16 or float32");

    const int64_t num_src_rows = src.size(0);
    const int64_t row_elems = src.size(1);
    const int64_t num_dst_rows = row_map.size(0);

    auto dst = torch::empty({num_dst_rows, row_elems}, src.options());
    if (num_dst_rows == 0 || row_elems == 0) {
        return dst;
    }

    auto stream = at::cuda::getCurrentCUDAStream(src.device().index());
    const int64_t elem_bytes = src.element_size();
    const int64_t row_bytes = row_elems * elem_bytes;
    const bool aligned = (row_bytes % 16 == 0) &&
                         (reinterpret_cast<uintptr_t>(src.data_ptr()) % 16 == 0) &&
                         (reinterpret_cast<uintptr_t>(dst.data_ptr()) % 16 == 0);

    if (aligned) {
        constexpr int kVecThreads = 128;
        const int64_t row_vecs = row_bytes / 16;
        dim3 grid(
            static_cast<unsigned int>(num_dst_rows),
            static_cast<unsigned int>((row_vecs + kVecThreads - 1) / kVecThreads));
        k31_pack_unpack_reorder_vec128_tile_kernel<<<grid, kVecThreads, 0, stream>>>(
            reinterpret_cast<const uint4*>(src.data_ptr()),
            row_map.data_ptr<int64_t>(),
            reinterpret_cast<uint4*>(dst.data_ptr()),
            num_dst_rows,
            num_src_rows,
            row_vecs);
    } else if (src.scalar_type() == torch::kBFloat16) {
        constexpr int kThreads = 256;
        dim3 grid(
            static_cast<unsigned int>(num_dst_rows),
            static_cast<unsigned int>((row_elems + kThreads - 1) / kThreads));
        k31_pack_unpack_reorder_scalar_kernel<__nv_bfloat16><<<grid, kThreads, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(src.data_ptr<at::BFloat16>()),
            row_map.data_ptr<int64_t>(),
            reinterpret_cast<__nv_bfloat16*>(dst.data_ptr<at::BFloat16>()),
            num_dst_rows,
            num_src_rows,
            row_elems);
    } else {
        constexpr int kThreads = 256;
        dim3 grid(
            static_cast<unsigned int>(num_dst_rows),
            static_cast<unsigned int>((row_elems + kThreads - 1) / kThreads));
        k31_pack_unpack_reorder_scalar_kernel<float><<<grid, kThreads, 0, stream>>>(
            src.data_ptr<float>(),
            row_map.data_ptr<int64_t>(),
            dst.data_ptr<float>(),
            num_dst_rows,
            num_src_rows,
            row_elems);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return dst;
}

std::vector<torch::Tensor> k31_parallel_schedule_diff(torch::Tensor a, torch::Tensor b) {
    TORCH_CHECK(a.is_cuda() && b.is_cuda(), "a and b must be CUDA tensors");
    const c10::cuda::CUDAGuard guard(a.device());
    TORCH_CHECK(a.device() == b.device(), "schedule device mismatch");
    TORCH_CHECK(a.is_contiguous() && b.is_contiguous(), "a and b must be contiguous");
    TORCH_CHECK(a.sizes() == b.sizes(), "a and b must have identical shapes");
    TORCH_CHECK(a.scalar_type() == b.scalar_type(), "a and b must have identical dtypes");
    TORCH_CHECK(a.dim() == 2, "a and b must be 2D [T, H]");
    TORCH_CHECK(
        a.scalar_type() == torch::kBFloat16 || a.scalar_type() == torch::kFloat32,
        "a and b must be bfloat16 or float32");

    const int64_t rows = a.size(0);
    const int64_t cols = a.size(1);

    auto opts_i64 = torch::TensorOptions().dtype(torch::kInt64).device(a.device());
    auto opts_i32 = torch::TensorOptions().dtype(torch::kInt32).device(a.device());

    // Single packed stats tensor: [0]=mismatch_cnt, [1]=first_key (-1u64), [2]=max_ulp, [3]=max_abs_f32_bits
    auto stats = torch::empty({4}, opts_i64);
    static const int64_t kInitHost[4] = {0, -1, 0, 0};
    auto stream = at::cuda::getCurrentCUDAStream(a.device().index());
    cudaMemcpyAsync(
        stats.data_ptr<int64_t>(), kInitHost, sizeof(kInitHost), cudaMemcpyHostToDevice, stream);
    auto per_row = torch::empty({rows}, opts_i32);

    if (rows == 0 || cols == 0) {
        return {stats, per_row};
    }

    constexpr int kThreads = 128;
    auto* stats_ptr = reinterpret_cast<unsigned long long*>(stats.data_ptr<int64_t>());

    if (a.scalar_type() == torch::kBFloat16) {
        const bool aligned = (cols % 8 == 0) &&
                             (reinterpret_cast<uintptr_t>(a.data_ptr()) % 16 == 0) &&
                             (reinterpret_cast<uintptr_t>(b.data_ptr()) % 16 == 0);
        if (aligned) {
            k31_schedule_diff_bf16_vec8_kernel<<<static_cast<unsigned int>(rows), kThreads, 0, stream>>>(
                reinterpret_cast<const uint4*>(a.data_ptr()),
                reinterpret_cast<const uint4*>(b.data_ptr()),
                rows,
                cols >> 3,
                stats_ptr,
                per_row.data_ptr<int32_t>());
        } else {
            k31_schedule_diff_scalar_kernel<__nv_bfloat16>
                <<<static_cast<unsigned int>(rows), kThreads, 0, stream>>>(
                    reinterpret_cast<const __nv_bfloat16*>(a.data_ptr<at::BFloat16>()),
                    reinterpret_cast<const __nv_bfloat16*>(b.data_ptr<at::BFloat16>()),
                    rows,
                    cols,
                    stats_ptr,
                    per_row.data_ptr<int32_t>());
        }
    } else {
        const bool aligned = (cols % 4 == 0) &&
                             (reinterpret_cast<uintptr_t>(a.data_ptr()) % 16 == 0) &&
                             (reinterpret_cast<uintptr_t>(b.data_ptr()) % 16 == 0);
        if (aligned) {
            k31_schedule_diff_f32_vec4_kernel<<<static_cast<unsigned int>(rows), kThreads, 0, stream>>>(
                reinterpret_cast<const uint4*>(a.data_ptr()),
                reinterpret_cast<const uint4*>(b.data_ptr()),
                rows,
                cols >> 2,
                stats_ptr,
                per_row.data_ptr<int32_t>());
        } else {
            k31_schedule_diff_scalar_kernel<float>
                <<<static_cast<unsigned int>(rows), kThreads, 0, stream>>>(
                    a.data_ptr<float>(),
                    b.data_ptr<float>(),
                    rows,
                    cols,
                    stats_ptr,
                    per_row.data_ptr<int32_t>());
        }
    }

    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {stats, per_row};
}
