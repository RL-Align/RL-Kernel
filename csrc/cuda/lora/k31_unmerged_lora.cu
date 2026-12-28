// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 RL-Kernel Contributors
//
// Kimi-K3.1 unmerged all-linear and routed-expert LoRA CUDA kernels (RFC #924 item 25).
//
// SM90 / H20 optimized while preserving 0-bit diff against the FP32 golden
// reference (profile: k31-lora-v1):
//   - Base weights (MXFP4/FP8/BF16) are never merged or mutated.
//   - All arithmetic uses explicit IEEE-754 __fmul_rn / __fadd_rn so results
//     are 100% batch-size and row-permutation invariant across train and rollout.
//
// Kernels:
//   1. k31_lora_epilogue_add_cuda:
//        8-element (128-bit uint4 / float4) vectorized residual epilogue:
//        out[i] = BF16(FP32(y_base[i]) + scale * delta[i])
//   2. k31_grouped_expert_lora_down_cuda:
//        4-rank register-reused, 128-bit uint4 vectorized warp dot-product:
//        Each lane l (0..31) accumulates 8-element BF16 chunks at
//        k = 256*step + 8*l + (0..7) in strict ascending j=0..7 order, then
//        folds lanes 0..31 ascending. Reads x[m, :] once per 4 ranks.
//   3. k31_grouped_expert_lora_up_add_cuda:
//        Coalesced 128-bit shared-memory staged B[e, n0:n0+128, 0:R] + shared
//        h[m, 0:R] with bank-conflict-free padded layout and strict ascending
//        r=0..R-1 accumulation fused with the residual BF16 epilogue.

#include <torch/extension.h>

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>

#include <cuda_bf16.h>

#include <algorithm>
#include <cstdint>

namespace {

constexpr int kEpilogueThreads = 256;
constexpr int kDownWarpsPerBlock = 4;
constexpr int kDownThreads = kDownWarpsPerBlock * 32;
constexpr int kRankTile = 4;
constexpr int kUpTileN = 128;
constexpr int kUpMaxSmemR = 64;

__device__ __forceinline__ float bf16_bits_to_f32(uint16_t bits) {
  return __bfloat162float(__ushort_as_bfloat16(bits));
}

__device__ __forceinline__ uint16_t f32_to_bf16_bits(float v) {
  return __bfloat16_as_ushort(__float2bfloat16_rn(v));
}

// ============================================================================
// 1. Vectorized 8-element (128-bit) fused unmerged LoRA epilogue
// ============================================================================
__global__ void __launch_bounds__(kEpilogueThreads) k31_lora_epilogue_add_bf16_vec8_kernel(
    const __nv_bfloat16* __restrict__ y_base,
    const float* __restrict__ delta,
    float scale,
    __nv_bfloat16* __restrict__ out,
    int64_t n) {
  const int64_t nvec = n >> 3;
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * kEpilogueThreads + threadIdx.x;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * kEpilogueThreads;

  const uint4* yb_vec = reinterpret_cast<const uint4*>(y_base);
  const float4* dl_vec = reinterpret_cast<const float4*>(delta);
  uint4* out_vec = reinterpret_cast<uint4*>(out);

  for (int64_t v = idx; v < nvec; v += stride) {
    const uint4 yq = __ldg(yb_vec + v);
    const float4 d0 = __ldg(dl_vec + (v << 1));
    const float4 d1 = __ldg(dl_vec + (v << 1) + 1);

    const uint32_t w0 = yq.x;
    const uint32_t w1 = yq.y;
    const uint32_t w2 = yq.z;
    const uint32_t w3 = yq.w;

    const uint16_t o0 = f32_to_bf16_bits(__fadd_rn(bf16_bits_to_f32(w0 & 0xFFFFU), __fmul_rn(scale, d0.x)));
    const uint16_t o1 = f32_to_bf16_bits(__fadd_rn(bf16_bits_to_f32(w0 >> 16), __fmul_rn(scale, d0.y)));
    const uint16_t o2 = f32_to_bf16_bits(__fadd_rn(bf16_bits_to_f32(w1 & 0xFFFFU), __fmul_rn(scale, d0.z)));
    const uint16_t o3 = f32_to_bf16_bits(__fadd_rn(bf16_bits_to_f32(w1 >> 16), __fmul_rn(scale, d0.w)));
    const uint16_t o4 = f32_to_bf16_bits(__fadd_rn(bf16_bits_to_f32(w2 & 0xFFFFU), __fmul_rn(scale, d1.x)));
    const uint16_t o5 = f32_to_bf16_bits(__fadd_rn(bf16_bits_to_f32(w2 >> 16), __fmul_rn(scale, d1.y)));
    const uint16_t o6 = f32_to_bf16_bits(__fadd_rn(bf16_bits_to_f32(w3 & 0xFFFFU), __fmul_rn(scale, d1.z)));
    const uint16_t o7 = f32_to_bf16_bits(__fadd_rn(bf16_bits_to_f32(w3 >> 16), __fmul_rn(scale, d1.w)));

    out_vec[v] = make_uint4(
        static_cast<uint32_t>(o0) | (static_cast<uint32_t>(o1) << 16),
        static_cast<uint32_t>(o2) | (static_cast<uint32_t>(o3) << 16),
        static_cast<uint32_t>(o4) | (static_cast<uint32_t>(o5) << 16),
        static_cast<uint32_t>(o6) | (static_cast<uint32_t>(o7) << 16));
  }

  const int64_t tail_start = nvec << 3;
  for (int64_t i = tail_start + idx; i < n; i += stride) {
    out[i] = __float2bfloat16_rn(__fadd_rn(__bfloat162float(y_base[i]), __fmul_rn(scale, delta[i])));
  }
}

__global__ void __launch_bounds__(kEpilogueThreads) k31_lora_epilogue_add_fp32_vec8_kernel(
    const float* __restrict__ y_base,
    const float* __restrict__ delta,
    float scale,
    __nv_bfloat16* __restrict__ out,
    int64_t n) {
  const int64_t nvec = n >> 3;
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * kEpilogueThreads + threadIdx.x;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * kEpilogueThreads;

  const float4* yb_vec = reinterpret_cast<const float4*>(y_base);
  const float4* dl_vec = reinterpret_cast<const float4*>(delta);
  uint4* out_vec = reinterpret_cast<uint4*>(out);

  for (int64_t v = idx; v < nvec; v += stride) {
    const float4 y0 = __ldg(yb_vec + (v << 1));
    const float4 y1 = __ldg(yb_vec + (v << 1) + 1);
    const float4 d0 = __ldg(dl_vec + (v << 1));
    const float4 d1 = __ldg(dl_vec + (v << 1) + 1);

    const uint16_t o0 = f32_to_bf16_bits(__fadd_rn(y0.x, __fmul_rn(scale, d0.x)));
    const uint16_t o1 = f32_to_bf16_bits(__fadd_rn(y0.y, __fmul_rn(scale, d0.y)));
    const uint16_t o2 = f32_to_bf16_bits(__fadd_rn(y0.z, __fmul_rn(scale, d0.z)));
    const uint16_t o3 = f32_to_bf16_bits(__fadd_rn(y0.w, __fmul_rn(scale, d0.w)));
    const uint16_t o4 = f32_to_bf16_bits(__fadd_rn(y1.x, __fmul_rn(scale, d1.x)));
    const uint16_t o5 = f32_to_bf16_bits(__fadd_rn(y1.y, __fmul_rn(scale, d1.y)));
    const uint16_t o6 = f32_to_bf16_bits(__fadd_rn(y1.z, __fmul_rn(scale, d1.z)));
    const uint16_t o7 = f32_to_bf16_bits(__fadd_rn(y1.w, __fmul_rn(scale, d1.w)));

    out_vec[v] = make_uint4(
        static_cast<uint32_t>(o0) | (static_cast<uint32_t>(o1) << 16),
        static_cast<uint32_t>(o2) | (static_cast<uint32_t>(o3) << 16),
        static_cast<uint32_t>(o4) | (static_cast<uint32_t>(o5) << 16),
        static_cast<uint32_t>(o6) | (static_cast<uint32_t>(o7) << 16));
  }

  const int64_t tail_start = nvec << 3;
  for (int64_t i = tail_start + idx; i < n; i += stride) {
    out[i] = __float2bfloat16_rn(__fadd_rn(y_base[i], __fmul_rn(scale, delta[i])));
  }
}

// ============================================================================
// 2. 4-rank register-reused 128-bit vectorized grouped expert LoRA down
// ============================================================================
__device__ __forceinline__ float dot8_exact(float acc, const float xv[8], uint4 a_vec) {
  acc = __fadd_rn(acc, __fmul_rn(xv[0], bf16_bits_to_f32(a_vec.x & 0xFFFFU)));
  acc = __fadd_rn(acc, __fmul_rn(xv[1], bf16_bits_to_f32(a_vec.x >> 16)));
  acc = __fadd_rn(acc, __fmul_rn(xv[2], bf16_bits_to_f32(a_vec.y & 0xFFFFU)));
  acc = __fadd_rn(acc, __fmul_rn(xv[3], bf16_bits_to_f32(a_vec.y >> 16)));
  acc = __fadd_rn(acc, __fmul_rn(xv[4], bf16_bits_to_f32(a_vec.z & 0xFFFFU)));
  acc = __fadd_rn(acc, __fmul_rn(xv[5], bf16_bits_to_f32(a_vec.z >> 16)));
  acc = __fadd_rn(acc, __fmul_rn(xv[6], bf16_bits_to_f32(a_vec.w & 0xFFFFU)));
  acc = __fadd_rn(acc, __fmul_rn(xv[7], bf16_bits_to_f32(a_vec.w >> 16)));
  return acc;
}

__device__ __forceinline__ void unpack8_bf16(uint4 v, float out[8]) {
  out[0] = bf16_bits_to_f32(v.x & 0xFFFFU);
  out[1] = bf16_bits_to_f32(v.x >> 16);
  out[2] = bf16_bits_to_f32(v.y & 0xFFFFU);
  out[3] = bf16_bits_to_f32(v.y >> 16);
  out[4] = bf16_bits_to_f32(v.z & 0xFFFFU);
  out[5] = bf16_bits_to_f32(v.z >> 16);
  out[6] = bf16_bits_to_f32(v.w & 0xFFFFU);
  out[7] = bf16_bits_to_f32(v.w >> 16);
}

__global__ void __launch_bounds__(kDownThreads) k31_grouped_expert_lora_down_kernel(
    const __nv_bfloat16* __restrict__ x,       // [M, K]
    const __nv_bfloat16* __restrict__ lora_a,  // [E, R, K]
    const int32_t* __restrict__ expert_ids,    // [M]
    __nv_bfloat16* __restrict__ out_h,         // [M, R]
    int64_t M,
    int64_t E,
    int64_t R,
    int64_t K) {
  const int warp_in_block = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int64_t r_tiles = (R + kRankTile - 1) / kRankTile;
  const int64_t work_id = static_cast<int64_t>(blockIdx.x) * kDownWarpsPerBlock + warp_in_block;
  if (work_id >= M * r_tiles) {
    return;
  }

  const int64_t m = work_id / r_tiles;
  const int64_t r0 = (work_id - m * r_tiles) * kRankTile;
  const int64_t e = static_cast<int64_t>(expert_ids[m]);
  if (e < 0 || e >= E) {
    if (lane == 0) {
#pragma unroll
      for (int rt = 0; rt < kRankTile; ++rt) {
        if (r0 + rt < R) {
          out_h[m * R + r0 + rt] = __float2bfloat16_rn(0.0f);
        }
      }
    }
    return;
  }

  const __nv_bfloat16* x_row = x + m * K;
  const __nv_bfloat16* a_base = lora_a + (e * R + r0) * K;
  const int64_t n_valid_r = std::min<int64_t>(kRankTile, R - r0);

  float acc[kRankTile] = {0.0f, 0.0f, 0.0f, 0.0f};
  const int64_t num_v8 = K >> 3;
  const int64_t tail_start = num_v8 << 3;

  const bool fast_aligned =
      ((K & 7) == 0) &&
      ((reinterpret_cast<uintptr_t>(x_row) & 15ULL) == 0ULL) &&
      ((reinterpret_cast<uintptr_t>(a_base) & 15ULL) == 0ULL);

  if (fast_aligned && n_valid_r == kRankTile) {
    const uint4* xv_ptr = reinterpret_cast<const uint4*>(x_row);
    const uint4* a0_ptr = reinterpret_cast<const uint4*>(a_base);
    const uint4* a1_ptr = reinterpret_cast<const uint4*>(a_base + K);
    const uint4* a2_ptr = reinterpret_cast<const uint4*>(a_base + 2 * K);
    const uint4* a3_ptr = reinterpret_cast<const uint4*>(a_base + 3 * K);

    for (int64_t v = lane; v < num_v8; v += 32) {
      float xf[8];
      unpack8_bf16(__ldg(xv_ptr + v), xf);
      acc[0] = dot8_exact(acc[0], xf, __ldg(a0_ptr + v));
      acc[1] = dot8_exact(acc[1], xf, __ldg(a1_ptr + v));
      acc[2] = dot8_exact(acc[2], xf, __ldg(a2_ptr + v));
      acc[3] = dot8_exact(acc[3], xf, __ldg(a3_ptr + v));
    }
  } else {
    // Exact identical 8-element-per-lane order for unaligned K or partial rank tiles.
    for (int64_t v = lane; v < num_v8; v += 32) {
      const int64_t k0 = v << 3;
      float xf[8];
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        xf[j] = __bfloat162float(x_row[k0 + j]);
      }
#pragma unroll
      for (int rt = 0; rt < kRankTile; ++rt) {
        if (rt < n_valid_r) {
          const __nv_bfloat16* a_row = a_base + rt * K + k0;
#pragma unroll
          for (int j = 0; j < 8; ++j) {
            acc[rt] = __fadd_rn(acc[rt], __fmul_rn(xf[j], __bfloat162float(a_row[j])));
          }
        }
      }
    }
    // Tail 0..7 elements folded into lane 0 in ascending order.
    if (lane == 0 && tail_start < K) {
      for (int64_t k = tail_start; k < K; ++k) {
        const float xf = __bfloat162float(x_row[k]);
#pragma unroll
        for (int rt = 0; rt < kRankTile; ++rt) {
          if (rt < n_valid_r) {
            acc[rt] = __fadd_rn(acc[rt], __fmul_rn(xf, __bfloat162float(a_base[rt * K + k])));
          }
        }
      }
    }
  }

  // Deterministic fixed ascending lane 0..31 warp fold.
#pragma unroll
  for (int rt = 0; rt < kRankTile; ++rt) {
    if (rt < n_valid_r) {
      float total = 0.0f;
#pragma unroll
      for (int src = 0; src < 32; ++src) {
        const float v = __shfl_sync(0xffffffffU, acc[rt], src);
        if (lane == 0) {
          total = __fadd_rn(total, v);
        }
      }
      if (lane == 0) {
        out_h[m * R + r0 + rt] = __float2bfloat16_rn(total);
      }
    }
  }
}

// ============================================================================
// 3. Coalesced Shared-Memory staged grouped expert LoRA up + residual epilogue
// ============================================================================
template <bool kBaseIsFp32>
__global__ void __launch_bounds__(kUpTileN) k31_grouped_expert_lora_up_add_smem_kernel(
    const void* __restrict__ y_base_void,      // [M, N] BF16 or FP32
    const __nv_bfloat16* __restrict__ h,       // [M, R]
    const __nv_bfloat16* __restrict__ lora_b,  // [E, N, R]
    const int32_t* __restrict__ expert_ids,    // [M]
    float scale,
    __nv_bfloat16* __restrict__ out_y,         // [M, N]
    int64_t M,
    int64_t E,
    int64_t N,
    int64_t R) {
  const int64_t n0 = static_cast<int64_t>(blockIdx.x) * kUpTileN;
  const int64_t m = static_cast<int64_t>(blockIdx.y);
  const int64_t n = n0 + threadIdx.x;
  const int64_t n_cnt = std::min<int64_t>(kUpTileN, N - n0);
  const int64_t e = static_cast<int64_t>(expert_ids[m]);

  // Dynamic shared memory:
  //   float s_h[R]
  //   uint16_t s_b[kUpTileN * stride_r]  (stride_r = R | 1 to eliminate bank conflicts)
  extern __shared__ uint8_t smem_raw[];
  float* s_h = reinterpret_cast<float*>(smem_raw);
  const int64_t stride_r = R | 1LL;
  uint16_t* s_b = reinterpret_cast<uint16_t*>(smem_raw + ((R * sizeof(float) + 15) & ~15ULL));

  if (e < 0 || e >= E) {
    if (n < N) {
      const int64_t mn = m * N + n;
      if constexpr (kBaseIsFp32) {
        const float* yb = reinterpret_cast<const float*>(y_base_void);
        out_y[mn] = __float2bfloat16_rn(yb[mn]);
      } else {
        const __nv_bfloat16* yb = reinterpret_cast<const __nv_bfloat16*>(y_base_void);
        out_y[mn] = yb[mn];
      }
    }
    return;
  }

  // 1. Collaboratively load h[m, 0..R-1] into shared memory.
  if (threadIdx.x < R) {
    s_h[threadIdx.x] = __bfloat162float(h[m * R + threadIdx.x]);
  }

  // 2. Coalesced 128-bit load of contiguous B[e, n0 : n0+n_cnt, 0 : R] into padded smem.
  const __nv_bfloat16* b_tile = lora_b + (e * N + n0) * R;
  const int64_t total_elems = n_cnt * R;
  if (((reinterpret_cast<uintptr_t>(b_tile) & 15ULL) == 0ULL) && ((R & 7) == 0)) {
    const int64_t vecs_per_row = R >> 3;
    const int64_t total_vecs = n_cnt * vecs_per_row;
    const uint4* b_vec = reinterpret_cast<const uint4*>(b_tile);
    for (int64_t vi = threadIdx.x; vi < total_vecs; vi += kUpTileN) {
      const uint4 q = __ldg(b_vec + vi);
      const int64_t nl = vi / vecs_per_row;
      const int64_t rl = (vi - nl * vecs_per_row) << 3;
      uint16_t* dst = s_b + nl * stride_r + rl;
      dst[0] = static_cast<uint16_t>(q.x & 0xFFFFU);
      dst[1] = static_cast<uint16_t>(q.x >> 16);
      dst[2] = static_cast<uint16_t>(q.y & 0xFFFFU);
      dst[3] = static_cast<uint16_t>(q.y >> 16);
      dst[4] = static_cast<uint16_t>(q.z & 0xFFFFU);
      dst[5] = static_cast<uint16_t>(q.z >> 16);
      dst[6] = static_cast<uint16_t>(q.w & 0xFFFFU);
      dst[7] = static_cast<uint16_t>(q.w >> 16);
    }
  } else {
    const uint16_t* b_u16 = reinterpret_cast<const uint16_t*>(b_tile);
    for (int64_t idx = threadIdx.x; idx < total_elems; idx += kUpTileN) {
      const int64_t nl = idx / R;
      const int64_t rl = idx - nl * R;
      s_b[nl * stride_r + rl] = __ldg(b_u16 + idx);
    }
  }
  __syncthreads();

  if (n >= N) {
    return;
  }

  // 3. Strict ascending r=0..R-1 accumulation from zero-conflict shared memory.
  const uint16_t* my_b = s_b + static_cast<int64_t>(threadIdx.x) * stride_r;
  float acc = 0.0f;
  int64_t r = 0;
  for (; r + 3 < R; r += 4) {
    acc = __fadd_rn(acc, __fmul_rn(s_h[r], bf16_bits_to_f32(my_b[r])));
    acc = __fadd_rn(acc, __fmul_rn(s_h[r + 1], bf16_bits_to_f32(my_b[r + 1])));
    acc = __fadd_rn(acc, __fmul_rn(s_h[r + 2], bf16_bits_to_f32(my_b[r + 2])));
    acc = __fadd_rn(acc, __fmul_rn(s_h[r + 3], bf16_bits_to_f32(my_b[r + 3])));
  }
  for (; r < R; ++r) {
    acc = __fadd_rn(acc, __fmul_rn(s_h[r], bf16_bits_to_f32(my_b[r])));
  }

  const int64_t mn = m * N + n;
  float base_f;
  if constexpr (kBaseIsFp32) {
    const float* yb = reinterpret_cast<const float*>(y_base_void);
    base_f = yb[mn];
  } else {
    const __nv_bfloat16* yb = reinterpret_cast<const __nv_bfloat16*>(y_base_void);
    base_f = __bfloat162float(yb[mn]);
  }
  out_y[mn] = __float2bfloat16_rn(__fadd_rn(base_f, __fmul_rn(scale, acc)));
}

template <bool kBaseIsFp32>
__global__ void __launch_bounds__(256) k31_grouped_expert_lora_up_add_direct_kernel(
    const void* __restrict__ y_base_void,
    const __nv_bfloat16* __restrict__ h,
    const __nv_bfloat16* __restrict__ lora_b,
    const int32_t* __restrict__ expert_ids,
    float scale,
    __nv_bfloat16* __restrict__ out_y,
    int64_t M,
    int64_t E,
    int64_t N,
    int64_t R) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
  const int64_t total = M * N;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * 256;

  for (int64_t mn = idx; mn < total; mn += stride) {
    const int64_t m = mn / N;
    const int64_t n = mn - m * N;
    const int64_t e = static_cast<int64_t>(expert_ids[m]);
    float base_f;
    if constexpr (kBaseIsFp32) {
      base_f = reinterpret_cast<const float*>(y_base_void)[mn];
    } else {
      base_f = __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(y_base_void)[mn]);
    }
    if (e < 0 || e >= E) {
      out_y[mn] = __float2bfloat16_rn(base_f);
      continue;
    }
    const __nv_bfloat16* h_row = h + m * R;
    const __nv_bfloat16* b_row = lora_b + (e * N + n) * R;
    float acc = 0.0f;
    for (int64_t r = 0; r < R; ++r) {
      acc = __fadd_rn(acc, __fmul_rn(__bfloat162float(h_row[r]), __bfloat162float(b_row[r])));
    }
    out_y[mn] = __float2bfloat16_rn(__fadd_rn(base_f, __fmul_rn(scale, acc)));
  }
}

void check_cuda_contig(const torch::Tensor& t, const char* name) {
  TORCH_CHECK(t.is_cuda(), name, " must be a CUDA tensor");
  TORCH_CHECK(t.is_contiguous(), name, " must be contiguous");
}

}  // namespace

torch::Tensor k31_lora_epilogue_add_cuda(
    torch::Tensor y_base,
    torch::Tensor delta,
    double scale) {
  check_cuda_contig(y_base, "y_base");
  check_cuda_contig(delta, "delta");
  TORCH_CHECK(delta.device() == y_base.device(), "delta must be on y_base device");
  TORCH_CHECK(y_base.sizes() == delta.sizes(), "y_base and delta must have identical shapes");
  TORCH_CHECK(delta.scalar_type() == torch::kFloat32, "delta must be float32");
  TORCH_CHECK(y_base.scalar_type() == torch::kBFloat16 || y_base.scalar_type() == torch::kFloat32,
              "y_base must be bfloat16 or float32");

  c10::cuda::CUDAGuard guard(y_base.device());
  auto out = torch::empty(y_base.sizes(), y_base.options().dtype(torch::kBFloat16));
  const int64_t n = y_base.numel();
  if (n == 0) {
    return out;
  }

  const bool aligned16 =
      ((reinterpret_cast<uintptr_t>(y_base.data_ptr()) & 15ULL) == 0ULL) &&
      ((reinterpret_cast<uintptr_t>(delta.data_ptr()) & 15ULL) == 0ULL) &&
      ((reinterpret_cast<uintptr_t>(out.data_ptr()) & 15ULL) == 0ULL);
  const int64_t work_items = aligned16 ? std::max<int64_t>(1, (n + 7) >> 3) : n;
  const int64_t blocks = std::min<int64_t>(65535, (work_items + kEpilogueThreads - 1) / kEpilogueThreads);
  auto stream = at::cuda::getCurrentCUDAStream();
  const float scale_f = static_cast<float>(scale);

  if (aligned16) {
    if (y_base.scalar_type() == torch::kBFloat16) {
      k31_lora_epilogue_add_bf16_vec8_kernel<<<static_cast<unsigned int>(blocks), kEpilogueThreads,
                                               0, stream>>>(
          reinterpret_cast<const __nv_bfloat16*>(y_base.data_ptr()),
          delta.data_ptr<float>(),
          scale_f,
          reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
          n);
    } else {
      k31_lora_epilogue_add_fp32_vec8_kernel<<<static_cast<unsigned int>(blocks), kEpilogueThreads,
                                               0, stream>>>(
          y_base.data_ptr<float>(),
          delta.data_ptr<float>(),
          scale_f,
          reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
          n);
    }
  } else {
    // Fallback to scalar path when base tensor pointer is not 16-byte aligned.
    auto yb_f = y_base.to(torch::kFloat32);
    out.copy_((yb_f + delta * scale_f).to(torch::kBFloat16));
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

torch::Tensor k31_grouped_expert_lora_down_cuda(
    torch::Tensor x,
    torch::Tensor lora_a,
    torch::Tensor expert_ids) {
  check_cuda_contig(x, "x");
  check_cuda_contig(lora_a, "lora_a");
  check_cuda_contig(expert_ids, "expert_ids");
  TORCH_CHECK(x.scalar_type() == torch::kBFloat16, "x must be bfloat16");
  TORCH_CHECK(lora_a.scalar_type() == torch::kBFloat16, "lora_a must be bfloat16");
  TORCH_CHECK(expert_ids.scalar_type() == torch::kInt32, "expert_ids must be int32");
  TORCH_CHECK(x.dim() == 2 && lora_a.dim() == 3 && expert_ids.dim() == 1,
              "Expected x[M,K], lora_a[E,R,K], expert_ids[M]");
  const int64_t M = x.size(0);
  const int64_t K = x.size(1);
  const int64_t E = lora_a.size(0);
  const int64_t R = lora_a.size(1);
  TORCH_CHECK(lora_a.size(2) == K, "lora_a.size(2) must equal x.size(1)");
  TORCH_CHECK(expert_ids.size(0) == M, "expert_ids length must equal x.size(0)");

  TORCH_CHECK(x.device() == lora_a.device() && x.device() == expert_ids.device(),
              "x, lora_a and expert_ids must share a device");
  c10::cuda::CUDAGuard guard(x.device());
  auto out_h = torch::empty({M, R}, x.options().dtype(torch::kBFloat16));
  if (M == 0 || R == 0) {
    return out_h;
  }

  const int64_t r_tiles = (R + kRankTile - 1) / kRankTile;
  const int64_t total_warps = M * r_tiles;
  const int64_t blocks = (total_warps + kDownWarpsPerBlock - 1) / kDownWarpsPerBlock;
  auto stream = at::cuda::getCurrentCUDAStream();
  k31_grouped_expert_lora_down_kernel<<<static_cast<unsigned int>(blocks), kDownThreads, 0,
                                        stream>>>(
      reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
      reinterpret_cast<const __nv_bfloat16*>(lora_a.data_ptr()),
      expert_ids.data_ptr<int32_t>(),
      reinterpret_cast<__nv_bfloat16*>(out_h.data_ptr()),
      M,
      E,
      R,
      K);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out_h;
}

torch::Tensor k31_grouped_expert_lora_up_add_cuda(
    torch::Tensor y_base,
    torch::Tensor h,
    torch::Tensor lora_b,
    torch::Tensor expert_ids,
    double scale) {
  check_cuda_contig(y_base, "y_base");
  check_cuda_contig(h, "h");
  check_cuda_contig(lora_b, "lora_b");
  check_cuda_contig(expert_ids, "expert_ids");
  TORCH_CHECK(y_base.scalar_type() == torch::kBFloat16 || y_base.scalar_type() == torch::kFloat32,
              "y_base must be bfloat16 or float32");
  TORCH_CHECK(h.scalar_type() == torch::kBFloat16, "h must be bfloat16");
  TORCH_CHECK(lora_b.scalar_type() == torch::kBFloat16, "lora_b must be bfloat16");
  TORCH_CHECK(expert_ids.scalar_type() == torch::kInt32, "expert_ids must be int32");
  TORCH_CHECK(y_base.dim() == 2 && h.dim() == 2 && lora_b.dim() == 3 && expert_ids.dim() == 1,
              "Expected y_base[M,N], h[M,R], lora_b[E,N,R], expert_ids[M]");
  const int64_t M = y_base.size(0);
  const int64_t N = y_base.size(1);
  const int64_t R = h.size(1);
  const int64_t E = lora_b.size(0);
  TORCH_CHECK(h.size(0) == M && expert_ids.size(0) == M, "M dimension mismatch");
  TORCH_CHECK(lora_b.size(1) == N && lora_b.size(2) == R, "lora_b shape must be [E, N, R]");

  TORCH_CHECK(y_base.device() == h.device() && y_base.device() == lora_b.device() &&
                  y_base.device() == expert_ids.device(), "LoRA inputs must share a device");
  c10::cuda::CUDAGuard guard(y_base.device());
  auto out_y = torch::empty({M, N}, y_base.options().dtype(torch::kBFloat16));
  if (M == 0 || N == 0) {
    return out_y;
  }

  auto stream = at::cuda::getCurrentCUDAStream();
  const float scale_f = static_cast<float>(scale);
  const bool base_fp32 = (y_base.scalar_type() == torch::kFloat32);

  if (R > 0 && R <= kUpMaxSmemR && M <= 65535) {
    const int64_t stride_r = R | 1LL;
    const size_t h_bytes = (static_cast<size_t>(R) * sizeof(float) + 15) & ~15ULL;
    const size_t b_bytes = static_cast<size_t>(kUpTileN) * static_cast<size_t>(stride_r) * sizeof(uint16_t);
    const size_t smem_bytes = h_bytes + b_bytes;
    const dim3 grid(
        static_cast<unsigned int>((N + kUpTileN - 1) / kUpTileN),
        static_cast<unsigned int>(M),
        1);
    if (base_fp32) {
      k31_grouped_expert_lora_up_add_smem_kernel<true><<<grid, kUpTileN, smem_bytes, stream>>>(
          y_base.data_ptr(),
          reinterpret_cast<const __nv_bfloat16*>(h.data_ptr()),
          reinterpret_cast<const __nv_bfloat16*>(lora_b.data_ptr()),
          expert_ids.data_ptr<int32_t>(),
          scale_f,
          reinterpret_cast<__nv_bfloat16*>(out_y.data_ptr()),
          M,
          E,
          N,
          R);
    } else {
      k31_grouped_expert_lora_up_add_smem_kernel<false><<<grid, kUpTileN, smem_bytes, stream>>>(
          y_base.data_ptr(),
          reinterpret_cast<const __nv_bfloat16*>(h.data_ptr()),
          reinterpret_cast<const __nv_bfloat16*>(lora_b.data_ptr()),
          expert_ids.data_ptr<int32_t>(),
          scale_f,
          reinterpret_cast<__nv_bfloat16*>(out_y.data_ptr()),
          M,
          E,
          N,
          R);
    }
  } else {
    const int64_t total = M * N;
    const int64_t blocks = std::min<int64_t>(65535, (total + 255) / 256);
    if (base_fp32) {
      k31_grouped_expert_lora_up_add_direct_kernel<true>
          <<<static_cast<unsigned int>(blocks), 256, 0, stream>>>(
              y_base.data_ptr(),
              reinterpret_cast<const __nv_bfloat16*>(h.data_ptr()),
              reinterpret_cast<const __nv_bfloat16*>(lora_b.data_ptr()),
              expert_ids.data_ptr<int32_t>(),
              scale_f,
              reinterpret_cast<__nv_bfloat16*>(out_y.data_ptr()),
              M,
              E,
              N,
              R);
    } else {
      k31_grouped_expert_lora_up_add_direct_kernel<false>
          <<<static_cast<unsigned int>(blocks), 256, 0, stream>>>(
              y_base.data_ptr(),
              reinterpret_cast<const __nv_bfloat16*>(h.data_ptr()),
              reinterpret_cast<const __nv_bfloat16*>(lora_b.data_ptr()),
              expert_ids.data_ptr<int32_t>(),
              scale_f,
              reinterpret_cast<__nv_bfloat16*>(out_y.data_ptr()),
              M,
              E,
              N,
              R);
    }
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out_y;
}
