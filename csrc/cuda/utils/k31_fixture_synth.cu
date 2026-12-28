// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 RL-Kernel Contributors
//
// Kimi-K3.1-Pro deterministic on-device fixture synthesis & shard-checksum CUDA
// kernels (RFC #924 item 07: capacity_and_fixture).
//
// Consistency guarantees:
// 1. Counter-based pure element/block synthesis: every element (global_row, col)
//    is a pure function of (seed, global_row, col). Synthesizing a full tensor
//    vs synthesizing arbitrary row/column/expert shards produces 0-bit diff.
// 2. IEEE-754 round-to-nearest-even BF16 conversion (__fmul_rn + __floats2bfloat162_rn)
//    with zero fast-math, matching the PyTorch FP32->BF16 golden bit-for-bit.
// 3. Deterministic 64-bit per-row checksum using 128-bit uint4 4x-unrolled
//    4-lane bijective IMAD + 5-step balanced binary-tree warp fold (zero atomics).

#if defined(__USE_FAST_MATH__)
#error "k31_fixture_synth.cu must not be compiled with -use_fast_math"
#endif

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <torch/extension.h>

#include <cstdint>

namespace {

__device__ __forceinline__ uint32_t fmix32(uint32_t x) {
    x ^= x >> 16;
    x *= 0x85ebca6bu;
    x ^= x >> 13;
    x *= 0xc2b2ae35u;
    x ^= x >> 16;
    return x;
}

__device__ __forceinline__ float synth_f32_from_mix(
    uint32_t row_mix,
    uint32_t col_mix,
    float inv_scale
) {
    uint32_t h = fmix32(row_mix ^ col_mix);
    int32_t signed_q = static_cast<int32_t>(h >> 16) - 32768;
    return __fmul_rn(static_cast<float>(signed_q), inv_scale);
}

__device__ __forceinline__ uint32_t synth_bf16x2_from_mix(
    uint32_t row_mix,
    uint32_t cm_even,
    uint32_t cm_odd,
    float inv_scale
) {
    float v0 = synth_f32_from_mix(row_mix, cm_even, inv_scale);
    float v1 = synth_f32_from_mix(row_mix, cm_odd, inv_scale);
    __nv_bfloat162 b2 = __floats2bfloat162_rn(v0, v1);
    return *reinterpret_cast<const uint32_t*>(&b2);
}

// High-throughput vectorized 128-bit (8 BF16 elements/thread) 2D-grid kernel.
// Uses BLOCK=128 (zero idle threads for K3.1 hidden=7168 -> 896 vecs = 7x128),
// precomputes col_mix in registers, converts pairs via __floats2bfloat162_rn,
// and emits cache-streaming 128-bit stores (__stcs) to saturate H20 HBM writes.
__global__ void k31_fixture_synth_bf16_vec8_kernel(
    uint4* __restrict__ out,
    uint32_t seed_lo,
    uint32_t seed_hi,
    int64_t row_offset,
    int64_t col_offset,
    int64_t num_rows,
    int64_t vec_cols,
    float inv_scale
) {
    int64_t vc = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (vc >= vec_cols) {
        return;
    }
    uint32_t base_col = static_cast<uint32_t>(col_offset + (vc << 3));
    uint32_t cm0 = fmix32(seed_hi ^ ((base_col + 0u) * 0x7f4a7c15u));
    uint32_t cm1 = fmix32(seed_hi ^ ((base_col + 1u) * 0x7f4a7c15u));
    uint32_t cm2 = fmix32(seed_hi ^ ((base_col + 2u) * 0x7f4a7c15u));
    uint32_t cm3 = fmix32(seed_hi ^ ((base_col + 3u) * 0x7f4a7c15u));
    uint32_t cm4 = fmix32(seed_hi ^ ((base_col + 4u) * 0x7f4a7c15u));
    uint32_t cm5 = fmix32(seed_hi ^ ((base_col + 5u) * 0x7f4a7c15u));
    uint32_t cm6 = fmix32(seed_hi ^ ((base_col + 6u) * 0x7f4a7c15u));
    uint32_t cm7 = fmix32(seed_hi ^ ((base_col + 7u) * 0x7f4a7c15u));

    int64_t stride_y = static_cast<int64_t>(gridDim.y);
    for (int64_t r = static_cast<int64_t>(blockIdx.y); r < num_rows; r += stride_y) {
        uint32_t g_row = static_cast<uint32_t>(row_offset + r);
        uint32_t row_mix = seed_lo ^ (g_row * 0x9e3779b1u);

        uint4 packed;
        packed.x = synth_bf16x2_from_mix(row_mix, cm0, cm1, inv_scale);
        packed.y = synth_bf16x2_from_mix(row_mix, cm2, cm3, inv_scale);
        packed.z = synth_bf16x2_from_mix(row_mix, cm4, cm5, inv_scale);
        packed.w = synth_bf16x2_from_mix(row_mix, cm6, cm7, inv_scale);
        __stcs(out + r * vec_cols + vc, packed);
    }
}

// Generic scalar fallback for arbitrary unaligned widths (cols % 8 != 0).
__global__ void k31_fixture_synth_bf16_scalar_kernel(
    uint16_t* __restrict__ out,
    uint32_t seed_lo,
    uint32_t seed_hi,
    int64_t row_offset,
    int64_t col_offset,
    int64_t num_rows,
    int64_t cols,
    float inv_scale
) {
    int64_t c = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (c >= cols) {
        return;
    }
    uint32_t g_col = static_cast<uint32_t>(col_offset + c);
    uint32_t col_mix = fmix32(seed_hi ^ (g_col * 0x7f4a7c15u));
    for (int64_t r = static_cast<int64_t>(blockIdx.y); r < num_rows; r += gridDim.y) {
        uint32_t g_row = static_cast<uint32_t>(row_offset + r);
        uint32_t row_mix = seed_lo ^ (g_row * 0x9e3779b1u);
        __nv_bfloat16 b = __float2bfloat16_rn(synth_f32_from_mix(row_mix, col_mix, inv_scale));
        out[r * cols + c] = *reinterpret_cast<const uint16_t*>(&b);
    }
}

// 2D-tiled MXFP4 synthesizer: block(16, 16) = 256 threads with zero idle threads
// for K3.1 routed_hidden=3584 (num_groups=112 = 7*16) and moe_inter=3072 (96 = 6*16).
// Emits cache-streaming 128-bit stores (__stcs) for codes and scales.
__global__ void k31_fixture_synth_mxfp4_kernel(
    uint4* __restrict__ codes_vec,
    uint8_t* __restrict__ scales,
    uint32_t seed_lo,
    uint32_t seed_hi,
    int64_t row_offset,
    int64_t grp_offset,
    int64_t num_rows,
    int64_t num_groups
) {
    int64_t lg = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (lg >= num_groups) {
        return;
    }
    uint32_t g_grp = static_cast<uint32_t>(grp_offset + lg);
    uint32_t grp_salt = g_grp * 0x7f4a7c15u;
    uint32_t hi_grp = seed_hi ^ grp_salt;
    uint32_t lo_grp = seed_lo ^ grp_salt ^ 0x517cc1b7u;

    int64_t r0 = static_cast<int64_t>(blockIdx.y) * blockDim.y + threadIdx.y;
    int64_t r_stride = static_cast<int64_t>(gridDim.y) * blockDim.y;
    for (int64_t r = r0; r < num_rows; r += r_stride) {
        uint32_t g_row = static_cast<uint32_t>(row_offset + r);
        uint32_t row_salt = g_row * 0x9e3779b1u;
        uint32_t base = hi_grp ^ row_salt;

        uint4 packed;
        packed.x = fmix32(base ^ 0x11111111u);
        packed.y = fmix32(base ^ 0x22222222u);
        packed.z = fmix32(base ^ 0x33333333u);
        packed.w = fmix32(base ^ 0x44444444u);
        int64_t idx = r * num_groups + lg;
        __stcs(codes_vec + idx, packed);

        uint32_t sh = fmix32(lo_grp ^ row_salt);
        __stcs(scales + idx, static_cast<uint8_t>(120u + (sh & 0x7u)));
    }
}

// Fast 128-bit 4x-unrolled per-row 64-bit deterministic checksum (zero atomics).
__device__ __forceinline__ uint32_t mix_word_u32(uint32_t acc, uint32_t word, uint32_t mult) {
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

__global__ void k31_fixture_checksum_u64_kernel(
    const uint8_t* __restrict__ data,
    int64_t* __restrict__ out_digests,
    int64_t num_rows,
    int64_t row_bytes,
    uint32_t seed_lo,
    uint32_t seed_hi
) {
    constexpr int WARPS_PER_BLOCK = 8;
    int warp_in_block = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int64_t row = static_cast<int64_t>(blockIdx.x) * WARPS_PER_BLOCK + warp_in_block;
    if (row >= num_rows) {
        return;
    }

    const uint8_t* row_ptr = data + row * row_bytes;
    uint32_t a0 = 0x243f6a88u ^ seed_lo ^ (static_cast<uint32_t>(lane) * 0x9e3779b1u);
    uint32_t a1 = 0x85a308d3u ^ seed_hi ^ (static_cast<uint32_t>(lane) * 0x85ebca6bu);
    uint32_t a2 = 0x13198a2eu ^ seed_lo ^ (static_cast<uint32_t>(lane) * 0xc2b2ae35u);
    uint32_t a3 = 0x03707344u ^ seed_hi ^ (static_cast<uint32_t>(lane) * 0x27d4eb2du);

    int64_t n_vec16 = row_bytes >> 4;
    bool aligned16 = (reinterpret_cast<uintptr_t>(row_ptr) & 15u) == 0u;

    if (aligned16 && n_vec16 > 0) {
        const uint4* vptr = reinterpret_cast<const uint4*>(row_ptr);
        int64_t i = lane;
        int64_t limit4 = n_vec16 - 96;
        for (; i < limit4; i += 128) {
            uint4 v0 = __ldg(vptr + i);
            uint4 v1 = __ldg(vptr + i + 32);
            uint4 v2 = __ldg(vptr + i + 64);
            uint4 v3 = __ldg(vptr + i + 96);

            a0 = mix_word_u32(a0, v0.x, 0x85ebca6bu);
            a1 = mix_word_u32(a1, v0.y, 0xc2b2ae35u);
            a2 = mix_word_u32(a2, v0.z, 0x27d4eb2du);
            a3 = mix_word_u32(a3, v0.w, 0x165667b1u);

            a0 = mix_word_u32(a0, v1.x, 0x85ebca6bu);
            a1 = mix_word_u32(a1, v1.y, 0xc2b2ae35u);
            a2 = mix_word_u32(a2, v1.z, 0x27d4eb2du);
            a3 = mix_word_u32(a3, v1.w, 0x165667b1u);

            a0 = mix_word_u32(a0, v2.x, 0x85ebca6bu);
            a1 = mix_word_u32(a1, v2.y, 0xc2b2ae35u);
            a2 = mix_word_u32(a2, v2.z, 0x27d4eb2du);
            a3 = mix_word_u32(a3, v2.w, 0x165667b1u);

            a0 = mix_word_u32(a0, v3.x, 0x85ebca6bu);
            a1 = mix_word_u32(a1, v3.y, 0xc2b2ae35u);
            a2 = mix_word_u32(a2, v3.z, 0x27d4eb2du);
            a3 = mix_word_u32(a3, v3.w, 0x165667b1u);
        }
        for (; i < n_vec16; i += 32) {
            uint4 v = __ldg(vptr + i);
            a0 = mix_word_u32(a0, v.x, 0x85ebca6bu);
            a1 = mix_word_u32(a1, v.y, 0xc2b2ae35u);
            a2 = mix_word_u32(a2, v.z, 0x27d4eb2du);
            a3 = mix_word_u32(a3, v.w, 0x165667b1u);
        }
    } else if (n_vec16 > 0) {
        for (int64_t i = lane; i < n_vec16; i += 32) {
            const uint8_t* p = row_ptr + (i << 4);
            uint32_t w0 = static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8)
                | (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
            uint32_t w1 = static_cast<uint32_t>(p[4]) | (static_cast<uint32_t>(p[5]) << 8)
                | (static_cast<uint32_t>(p[6]) << 16) | (static_cast<uint32_t>(p[7]) << 24);
            uint32_t w2 = static_cast<uint32_t>(p[8]) | (static_cast<uint32_t>(p[9]) << 8)
                | (static_cast<uint32_t>(p[10]) << 16) | (static_cast<uint32_t>(p[11]) << 24);
            uint32_t w3 = static_cast<uint32_t>(p[12]) | (static_cast<uint32_t>(p[13]) << 8)
                | (static_cast<uint32_t>(p[14]) << 16) | (static_cast<uint32_t>(p[15]) << 24);
            a0 = mix_word_u32(a0, w0, 0x85ebca6bu);
            a1 = mix_word_u32(a1, w1, 0xc2b2ae35u);
            a2 = mix_word_u32(a2, w2, 0x27d4eb2du);
            a3 = mix_word_u32(a3, w3, 0x165667b1u);
        }
    }

    int64_t tail_start = n_vec16 << 4;
    if (lane == 0 && tail_start < row_bytes) {
        uint32_t t0 = 0u, t1 = 0u, t2 = 0u, t3 = 0u;
        int64_t rem = row_bytes - tail_start;
        for (int64_t k = 0; k < rem; ++k) {
            uint32_t byte_val = static_cast<uint32_t>(row_ptr[tail_start + k]);
            int shift = static_cast<int>((k & 3) * 8);
            if (k < 4) {
                t0 |= byte_val << shift;
            } else if (k < 8) {
                t1 |= byte_val << shift;
            } else if (k < 12) {
                t2 |= byte_val << shift;
            } else {
                t3 |= byte_val << shift;
            }
        }
        a0 = mix_word_u32(a0, t0 ^ static_cast<uint32_t>(rem), 0x85ebca6bu);
        a1 = mix_word_u32(a1, t1, 0xc2b2ae35u);
        a2 = mix_word_u32(a2, t2, 0x27d4eb2du);
        a3 = mix_word_u32(a3, t3, 0x165667b1u);
    }

    uint64_t lane_h = (static_cast<uint64_t>(a0 ^ a2) << 32) | static_cast<uint64_t>(a1 ^ a3);
    lane_h = combine_u64(lane_h, static_cast<uint64_t>(row_bytes));

    #pragma unroll
    for (int offset = 16; offset >= 1; offset >>= 1) {
        uint32_t lo = static_cast<uint32_t>(lane_h);
        uint32_t hi = static_cast<uint32_t>(lane_h >> 32);
        uint32_t other_lo = __shfl_down_sync(0xffffffffu, lo, offset);
        uint32_t other_hi = __shfl_down_sync(0xffffffffu, hi, offset);
        uint64_t other = (static_cast<uint64_t>(other_hi) << 32) | static_cast<uint64_t>(other_lo);
        lane_h = combine_u64(lane_h, other);
    }

    if (lane == 0) {
        out_digests[row] = static_cast<int64_t>(lane_h);
    }
}

}  // namespace

torch::Tensor k31_fixture_synth_bf16(
    int64_t num_rows,
    int64_t cols,
    int64_t seed,
    int64_t row_offset,
    int64_t col_offset,
    double scale
) {
    TORCH_CHECK(num_rows >= 0 && cols >= 0, "num_rows and cols must be non-negative");
    TORCH_CHECK(row_offset >= 0 && col_offset >= 0, "offsets must be non-negative");
    TORCH_CHECK(std::isfinite(scale) && scale >= 0.0, "scale must be finite and non-negative");

    auto opts = torch::TensorOptions().dtype(torch::kBFloat16).device(torch::kCUDA);
    torch::Tensor out = torch::empty({num_rows, cols}, opts);
    if (num_rows == 0 || cols == 0) {
        return out;
    }

    const c10::cuda::CUDAGuard device_guard(out.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    uint64_t u_seed = static_cast<uint64_t>(seed);
    uint32_t seed_lo = static_cast<uint32_t>(u_seed & 0xffffffffull);
    uint32_t seed_hi = static_cast<uint32_t>(u_seed >> 32);
    float inv_scale = static_cast<float>(scale) * (1.0f / 32768.0f);

    if ((cols & 7) == 0) {
        constexpr int BLOCK = 128;
        int64_t vec_cols = cols >> 3;
        int grid_x = static_cast<int>((vec_cols + BLOCK - 1) / BLOCK);
        int grid_y = static_cast<int>(std::min<int64_t>(num_rows, 2048));
        dim3 grid(grid_x, grid_y);
        k31_fixture_synth_bf16_vec8_kernel<<<grid, BLOCK, 0, stream>>>(
            reinterpret_cast<uint4*>(out.data_ptr()),
            seed_lo,
            seed_hi,
            row_offset,
            col_offset,
            num_rows,
            vec_cols,
            inv_scale
        );
    } else {
        constexpr int BLOCK = 128;
        int grid_x = static_cast<int>((cols + BLOCK - 1) / BLOCK);
        int grid_y = static_cast<int>(std::min<int64_t>(num_rows, 2048));
        dim3 grid(grid_x, grid_y);
        k31_fixture_synth_bf16_scalar_kernel<<<grid, BLOCK, 0, stream>>>(
            reinterpret_cast<uint16_t*>(out.data_ptr()),
            seed_lo,
            seed_hi,
            row_offset,
            col_offset,
            num_rows,
            cols,
            inv_scale
        );
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

std::vector<torch::Tensor> k31_fixture_synth_mxfp4(
    int64_t num_rows,
    int64_t cols,
    int64_t seed,
    int64_t row_offset,
    int64_t col_offset
) {
    TORCH_CHECK(num_rows >= 0 && cols >= 0, "num_rows and cols must be non-negative");
    TORCH_CHECK((cols % 32) == 0, "MXFP4 cols must be a multiple of 32 (group_size=32)");
    TORCH_CHECK((col_offset % 32) == 0, "MXFP4 col_offset must be a multiple of 32");
    TORCH_CHECK(row_offset >= 0 && col_offset >= 0, "offsets must be non-negative");

    int64_t num_groups = cols / 32;
    auto u8_opts = torch::TensorOptions().dtype(torch::kUInt8).device(torch::kCUDA);
    torch::Tensor codes = torch::empty({num_rows, cols / 2}, u8_opts);
    torch::Tensor scales = torch::empty({num_rows, num_groups}, u8_opts);
    if (num_rows == 0 || cols == 0) {
        return {codes, scales};
    }

    const c10::cuda::CUDAGuard device_guard(codes.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    uint64_t u_seed = static_cast<uint64_t>(seed);
    uint32_t seed_lo = static_cast<uint32_t>(u_seed & 0xffffffffull);
    uint32_t seed_hi = static_cast<uint32_t>(u_seed >> 32);

    dim3 block(16, 16);
    int grid_x = static_cast<int>((num_groups + 15) / 16);
    int grid_y = static_cast<int>(std::min<int64_t>((num_rows + 15) / 16, 2048));
    dim3 grid(grid_x, grid_y);
    k31_fixture_synth_mxfp4_kernel<<<grid, block, 0, stream>>>(
        reinterpret_cast<uint4*>(codes.data_ptr()),
        scales.data_ptr<uint8_t>(),
        seed_lo,
        seed_hi,
        row_offset,
        col_offset / 32,
        num_rows,
        num_groups
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {codes, scales};
}

torch::Tensor k31_fixture_checksum_u64(torch::Tensor input, int64_t seed) {
    TORCH_CHECK(input.is_cuda(), "input must be a CUDA tensor");
    TORCH_CHECK(input.dim() >= 1, "input must have at least 1 dimension");
    torch::Tensor contig = input.contiguous();
    int64_t num_rows = contig.size(0);
    int64_t row_elems = contig.numel() / std::max<int64_t>(num_rows, 1);
    int64_t row_bytes = row_elems * contig.element_size();

    auto out = torch::empty(
        {num_rows},
        torch::TensorOptions().dtype(torch::kInt64).device(contig.device())
    );
    if (num_rows == 0) {
        return out;
    }

    const c10::cuda::CUDAGuard device_guard(contig.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    uint64_t u_seed = static_cast<uint64_t>(seed);
    uint32_t seed_lo = static_cast<uint32_t>(u_seed & 0xffffffffull);
    uint32_t seed_hi = static_cast<uint32_t>(u_seed >> 32);

    constexpr int WARPS_PER_BLOCK = 8;
    constexpr int BLOCK = WARPS_PER_BLOCK * 32;
    int64_t grid = (num_rows + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK;
    k31_fixture_checksum_u64_kernel<<<static_cast<int>(grid), BLOCK, 0, stream>>>(
        reinterpret_cast<const uint8_t*>(contig.data_ptr()),
        out.data_ptr<int64_t>(),
        num_rows,
        row_bytes,
        seed_lo,
        seed_hi
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}
