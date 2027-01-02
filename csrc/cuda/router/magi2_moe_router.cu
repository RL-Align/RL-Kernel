// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 RL-Kernel Contributors
//
// MAGI-2 Preview per-head sigmoid MoE router (RFC #1114 row 14).
// Byte-equal golden: rl_engine.kernels.ops.pytorch.router.magi2_moe_router.
//
//   topk:      one warp per (head, token) row. The fast path sorts eight 32-bit
//              candidates (top 24 ordered-key bits + expert id) per lane and
//              merges the 32 sorted lists with six warp max reductions; prefix
//              ties at selected/cutoff positions fall back to the 64-bit exact
//              path. Selected unbiased sigmoid scores are summed in slot order
//              (0..5) with __fadd_rn, divided by max(sum, eps) with __fdiv_rn,
//              then scaled with __fmul_rn (matching F.normalize then *4.9).
//   backward:  one warp per row computes dL/dscores from dL/dweights with the
//              L1-normalization coupling, multiplies by sigmoid'(z) = s * (1 - s),
//              and writes only the six selected logit positions (d_logits is
//              zero-initialized first).

#include <torch/extension.h>

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>

#include <cub/device/device_radix_sort.cuh>

#include <climits>
#include <cmath>
#include <cstdint>

namespace {

constexpr int kTopK = 6;
constexpr int kWarpsPerBlock = 4;

__device__ __forceinline__ float magi2_sigmoid(float x) {
  // PyTorch CUDA sigmoid uses 1 / (1 + exp(-x)) for all x.
  const float e = expf(-x);
  return __fdiv_rn(1.f, __fadd_rn(1.f, e));
}

__device__ __forceinline__ float normalize_key(float score, float b) {
  return __fadd_rn(score, b);
}

__device__ __forceinline__ uint32_t ordered_key_bits(float k) {
  const uint32_t u = __float_as_uint(k);
  return u ^ ((u & 0x80000000u) ? 0xffffffffu : 0x80000000u);
}

#define SORT_NETWORK(OP)                                   \
  OP(0, 1);                                                \
  OP(2, 3);                                                \
  OP(4, 5);                                                \
  OP(6, 7);                                                \
  OP(0, 2);                                                \
  OP(1, 3);                                                \
  OP(4, 6);                                                \
  OP(5, 7);                                                \
  OP(1, 2);                                                \
  OP(5, 6);                                                \
  OP(0, 4);                                                \
  OP(1, 5);                                                \
  OP(2, 6);                                                \
  OP(3, 7);                                                \
  OP(2, 4);                                                \
  OP(3, 5);                                                \
  OP(1, 2);                                                \
  OP(3, 4);                                                \
  OP(5, 6)

__device__ __forceinline__ void cmp_swap_packed(uint32_t& a, uint32_t& b) {
  const uint32_t hi = max(a, b);
  const uint32_t lo = min(a, b);
  a = hi;
  b = lo;
}

__device__ __forceinline__ void sort_packed_8(uint32_t (&a)[8]) {
#define CS(i, j) cmp_swap_packed(a[i], a[j])
  SORT_NETWORK(CS);
#undef CS
}

__device__ __forceinline__ uint32_t warp_max_u32(uint32_t v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  return __reduce_max_sync(0xffffffffu, v);
#else
#pragma unroll
  for (int m = 16; m > 0; m >>= 1) {
    v = max(v, __shfl_xor_sync(0xffffffffu, v, m));
  }
  return v;
#endif
}

__device__ __forceinline__ int warp_min_s32(int v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  return __reduce_min_sync(0xffffffffu, v);
#else
#pragma unroll
  for (int m = 16; m > 0; m >>= 1) {
    v = min(v, __shfl_xor_sync(0xffffffffu, v, m));
  }
  return v;
#endif
}

__device__ __forceinline__ void write_route_outputs(int lane, int my_id, float s,
                                                    float route_scale, float norm_eps,
                                                    bool route_norm,
                                                    float* __restrict__ weights,
                                                    int32_t* __restrict__ ids, int64_t row) {
  const float s0 = __shfl_sync(0xffffffffu, s, 0);
  const float s1 = __shfl_sync(0xffffffffu, s, 1);
  const float s2 = __shfl_sync(0xffffffffu, s, 2);
  const float s3 = __shfl_sync(0xffffffffu, s, 3);
  const float s4 = __shfl_sync(0xffffffffu, s, 4);
  const float s5 = __shfl_sync(0xffffffffu, s, 5);
  const float total =
      __fadd_rn(__fadd_rn(__fadd_rn(s0, s4), s2),
                __fadd_rn(__fadd_rn(s1, s5), s3));
  const float denom = route_norm ? (total >= norm_eps ? total : norm_eps) : 1.f;
  if (lane < kTopK) {
    const float p = route_norm ? __fdiv_rn(s, denom) : s;
    weights[row * kTopK + lane] = __fmul_rn(p, route_scale);
    ids[row * kTopK + lane] = my_id;
  }
}

template <int kPerLane, bool kVector>
__device__ __noinline__ void magi2_router_exact_fallback(
    const float* __restrict__ x, const float* __restrict__ b, int experts, int lane,
    int64_t row, float route_scale, float norm_eps, bool route_norm,
    float* __restrict__ weights, int32_t* __restrict__ ids) {
  uint64_t cand[8];
  if constexpr (kPerLane < 8) {
#pragma unroll
    for (int j = kPerLane; j < 8; ++j) cand[j] = 0u;
  }
  if constexpr (kVector) {
#pragma unroll
    for (int v = 0; v < kPerLane / 4; ++v) {
      const int e = v * 128 + lane * 4;
      const float4 xv = *reinterpret_cast<const float4*>(x + e);
      const float4 bv = *reinterpret_cast<const float4*>(b + e);
      cand[4 * v + 0] =
          (static_cast<uint64_t>(ordered_key_bits(normalize_key(magi2_sigmoid(xv.x), bv.x)))
           << 32) |
          (0xffffffffu - static_cast<uint32_t>(e + 0));
      cand[4 * v + 1] =
          (static_cast<uint64_t>(ordered_key_bits(normalize_key(magi2_sigmoid(xv.y), bv.y)))
           << 32) |
          (0xffffffffu - static_cast<uint32_t>(e + 1));
      cand[4 * v + 2] =
          (static_cast<uint64_t>(ordered_key_bits(normalize_key(magi2_sigmoid(xv.z), bv.z)))
           << 32) |
          (0xffffffffu - static_cast<uint32_t>(e + 2));
      cand[4 * v + 3] =
          (static_cast<uint64_t>(ordered_key_bits(normalize_key(magi2_sigmoid(xv.w), bv.w)))
           << 32) |
          (0xffffffffu - static_cast<uint32_t>(e + 3));
    }
  } else {
#pragma unroll
    for (int j = 0; j < kPerLane; ++j) {
      const int e = lane + 32 * j;
      if (e < experts) {
        cand[j] =
            (static_cast<uint64_t>(
                 ordered_key_bits(normalize_key(magi2_sigmoid(x[e]), b[e])))
             << 32) |
            (0xffffffffu - static_cast<uint32_t>(e));
      } else {
        cand[j] = 0u;
      }
    }
  }

  unsigned removed = 0;
  int my_id = 0;
#pragma unroll
  for (int r = 0; r < kTopK; ++r) {
    uint64_t best = 0u;
#pragma unroll
    for (int j = 0; j < kPerLane; ++j) {
      if (!((removed >> j) & 1u)) best = best > cand[j] ? best : cand[j];
    }
    const uint32_t best_key = static_cast<uint32_t>(best >> 32);
    const uint32_t max_bits = warp_max_u32(best_key);
    const int candidate =
        (best != 0u && best_key == max_bits)
            ? static_cast<int>(0xffffffffu - static_cast<uint32_t>(best))
            : INT_MAX;
    const int selected = warp_min_s32(candidate);
    if (selected < experts) {
      if constexpr (kVector) {
        const int q = (selected & 127) - lane * 4;
        if (q >= 0 && q < 4) removed |= 1u << (((selected >> 7) << 2) + q);
      } else {
        if ((selected & 31) == lane) removed |= 1u << (selected >> 5);
      }
    }
    if (lane == r) my_id = selected;
  }
  const int id = lane < kTopK ? my_id : 0;
  const float s = lane < kTopK ? magi2_sigmoid(x[id]) : 0.f;
  write_route_outputs(lane, my_id, s, route_scale, norm_eps, route_norm, weights, ids, row);
}

template <int kPerLane, bool kVector>
__global__ void __launch_bounds__(kWarpsPerBlock * 32) router_topk_kernel(
    const float* __restrict__ logits, const float* __restrict__ bias, int64_t seq_len,
    int experts, float route_scale, float norm_eps, bool route_norm,
    float* __restrict__ weights, int32_t* __restrict__ ids) {
  const int64_t token = static_cast<int64_t>(blockIdx.x) * kWarpsPerBlock + threadIdx.x / 32;
  if (token >= seq_len) return;
  const int lane = threadIdx.x & 31;
  const int64_t head = blockIdx.y;
  const int64_t row = head * seq_len + token;
  const float* x = logits + row * experts;
  const float* b = bias + head * experts;
  const int warp = threadIdx.x >> 5;
  extern __shared__ __align__(16) unsigned char shared_raw[];

  if constexpr (kPerLane <= 8) {
    // Fast path: sort 32-bit candidates carrying the top 24 ordered-key bits and
    // the 8-bit expert id. When no selected/cutoff key shares a 24-bit prefix,
    // this is exact; ties and near-prefix ties fall back to the 64-bit exact path.
    uint32_t* fast_heads = reinterpret_cast<uint32_t*>(shared_raw);
    uint32_t packed[8];
    if constexpr (kPerLane < 8) {
#pragma unroll
      for (int j = kPerLane; j < 8; ++j) packed[j] = 0u;
    }
    if constexpr (kVector) {
#pragma unroll
      for (int v = 0; v < kPerLane / 4; ++v) {
        const int e = v * 128 + lane * 4;
        const float4 xv = *reinterpret_cast<const float4*>(x + e);
        const float4 bv = *reinterpret_cast<const float4*>(b + e);
        const float s0 = magi2_sigmoid(xv.x);
        const float s1 = magi2_sigmoid(xv.y);
        const float s2 = magi2_sigmoid(xv.z);
        const float s3 = magi2_sigmoid(xv.w);
        packed[4 * v + 0] =
            (ordered_key_bits(normalize_key(s0, bv.x)) & 0xffffff00u) | uint32_t(e + 0);
        packed[4 * v + 1] =
            (ordered_key_bits(normalize_key(s1, bv.y)) & 0xffffff00u) | uint32_t(e + 1);
        packed[4 * v + 2] =
            (ordered_key_bits(normalize_key(s2, bv.z)) & 0xffffff00u) | uint32_t(e + 2);
        packed[4 * v + 3] =
            (ordered_key_bits(normalize_key(s3, bv.w)) & 0xffffff00u) | uint32_t(e + 3);
      }
    } else {
#pragma unroll
      for (int j = 0; j < kPerLane; ++j) {
        const int e = lane + 32 * j;
        if (e < experts) {
          const float s = magi2_sigmoid(x[e]);
          packed[j] = (ordered_key_bits(normalize_key(s, b[e])) & 0xffffff00u) |
                      uint32_t(e);
        } else {
          packed[j] = 0u;
        }
      }
    }
    sort_packed_8(packed);
    bool ambiguous = false;
    constexpr int kStride = kTopK + 1;
    uint32_t* lane_head = fast_heads + (warp * 32 + lane) * kStride;
#pragma unroll
    for (int j = 0; j < kTopK; ++j) lane_head[j] = packed[j];
    lane_head[kTopK] = packed[kTopK];
    int pos = 0;
    uint32_t my_packed = 0u;
    uint32_t prev_hi = 0u;
    bool sel_tie = false;
#pragma unroll
    for (int r = 0; r < kTopK; ++r) {
      const uint32_t v = lane_head[pos];
      const uint32_t best = warp_max_u32(v);
      if (v == best) ++pos;
      const uint32_t hi = best & 0xffffff00u;
      if (r == 0) {
        prev_hi = hi;
      } else {
        if (hi == prev_hi) sel_tie = true;
        prev_hi = hi;
      }
      if (lane == r) my_packed = best;
    }
    const uint32_t cutoff_hi = prev_hi;
    const uint32_t next_packed = lane_head[pos];
    const bool boundary_tie =
        (cutoff_hi != 0u && (next_packed & 0xffffff00u) == cutoff_hi);
    ambiguous = (__ballot_sync(0xffffffffu, boundary_tie) != 0u);
    if (sel_tie || ambiguous) {
      magi2_router_exact_fallback<kPerLane, kVector>(
          x, b, experts, lane, row, route_scale, norm_eps, route_norm, weights, ids);
      return;
    }
    const int my_id = lane < kTopK ? static_cast<int>(my_packed & 0xffu) : 0;
    const int id = lane < kTopK ? my_id : 0;
    const float s = lane < kTopK ? magi2_sigmoid(x[id]) : 0.f;
    write_route_outputs(lane, my_id, s, route_scale, norm_eps, route_norm, weights, ids, row);
    return;
  } else {
  constexpr int kCand = kPerLane > 8 ? kPerLane : 8;
  uint32_t key[kCand];
  uint32_t inv[kCand];
  if constexpr (kPerLane < 8) {
#pragma unroll
    for (int j = kPerLane; j < 8; ++j) {
      key[j] = 0u;
      inv[j] = 0u;
    }
  }
  if constexpr (kVector) {
    // kVector requires experts == 128 * (kPerLane / 4): each float4 load is
    // fully coalesced across the warp, and each lane owns four contiguous experts
    // per 128-expert segment.
#pragma unroll
    for (int v = 0; v < kPerLane / 4; ++v) {
      const int e = v * 128 + lane * 4;
      const float4 xv = *reinterpret_cast<const float4*>(x + e);
      const float4 bv = *reinterpret_cast<const float4*>(b + e);
      const float s0 = magi2_sigmoid(xv.x);
      const float s1 = magi2_sigmoid(xv.y);
      const float s2 = magi2_sigmoid(xv.z);
      const float s3 = magi2_sigmoid(xv.w);
      key[4 * v + 0] = ordered_key_bits(normalize_key(s0, bv.x));
      key[4 * v + 1] = ordered_key_bits(normalize_key(s1, bv.y));
      key[4 * v + 2] = ordered_key_bits(normalize_key(s2, bv.z));
      key[4 * v + 3] = ordered_key_bits(normalize_key(s3, bv.w));
      inv[4 * v + 0] = 0xffffffffu - static_cast<uint32_t>(e + 0);
      inv[4 * v + 1] = 0xffffffffu - static_cast<uint32_t>(e + 1);
      inv[4 * v + 2] = 0xffffffffu - static_cast<uint32_t>(e + 2);
      inv[4 * v + 3] = 0xffffffffu - static_cast<uint32_t>(e + 3);
    }
  } else {
#pragma unroll
    for (int j = 0; j < kPerLane; ++j) {
      const int e = lane + 32 * j;
      if (e < experts) {
        const float s = magi2_sigmoid(x[e]);
        key[j] = ordered_key_bits(normalize_key(s, b[e]));
        inv[j] = 0xffffffffu - static_cast<uint32_t>(e);
      } else {
        key[j] = 0u;
        inv[j] = 0u;
      }
    }
  }

  unsigned removed = 0;
  int my_id = 0;
#pragma unroll
  for (int r = 0; r < kTopK; ++r) {
    uint64_t best = 0;
#pragma unroll
    for (int j = 0; j < kPerLane; ++j) {
      const uint64_t c = (static_cast<uint64_t>(key[j]) << 32) | inv[j];
      if (!((removed >> j) & 1u)) best = best > c ? best : c;
    }
    const uint32_t best_key = static_cast<uint32_t>(best >> 32);
    const uint32_t max_bits = warp_max_u32(best_key);
    const int candidate =
        (best != 0 && best_key == max_bits)
            ? static_cast<int>(0xffffffffu - static_cast<uint32_t>(best))
            : INT_MAX;
    const int selected = warp_min_s32(candidate);
    if (selected < experts) {
      if constexpr (kVector) {
        const int q = (selected & 127) - lane * 4;
        if (q >= 0 && q < 4) removed |= 1u << (((selected >> 7) << 2) + q);
      } else {
        if ((selected & 31) == lane) removed |= 1u << (selected >> 5);
      }
    }
    if (lane == r) my_id = selected;
  }

  const int id = lane < kTopK ? my_id : 0;
  const float s = lane < kTopK ? magi2_sigmoid(x[id]) : 0.f;
  write_route_outputs(lane, my_id, s, route_scale, norm_eps, route_norm, weights, ids, row);
  }
}

__global__ void __launch_bounds__(kWarpsPerBlock * 32) router_backward_kernel(
    const float* __restrict__ logits, const int32_t* __restrict__ ids,
    const float* __restrict__ d_weights, int64_t seq_len, int experts, float route_scale,
    float norm_eps, bool route_norm, float* __restrict__ d_logits) {
  const int64_t token = static_cast<int64_t>(blockIdx.x) * kWarpsPerBlock + threadIdx.x / 32;
  if (token >= seq_len) return;
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int64_t row = static_cast<int64_t>(blockIdx.y) * seq_len + token;
  const int64_t base = row * kTopK;
  const float* x = logits + row * experts;
  float* out = d_logits + row * experts;

  int id = 0;
  float xv = 0.f;
  float d = 0.f;
  if (lane < kTopK) {
    id = ids[base + lane];
    xv = x[id];
    d = d_weights[base + lane];
  }

  // Stage the row in shared memory so d_logits is written once, contiguously,
  // instead of zeroing the global row and then scattering six selected values.
  extern __shared__ __align__(16) unsigned char shared_raw[];
  float* srow = reinterpret_cast<float*>(shared_raw) + warp * experts;
  const bool vec =
      (experts & 3) == 0 && reinterpret_cast<uintptr_t>(out) % 16 == 0;
  if (vec) {
    const float4 zero4 = make_float4(0.f, 0.f, 0.f, 0.f);
    float4* srow4 = reinterpret_cast<float4*>(srow);
    const int n4 = experts >> 2;
    for (int i = lane; i < n4; i += 32) srow4[i] = zero4;
  } else {
    for (int e = lane; e < experts; e += 32) srow[e] = 0.f;
  }

  float s = lane < kTopK ? magi2_sigmoid(xv) : 0.f;
  const float s0 = __shfl_sync(0xffffffffu, s, 0);
  const float s1 = __shfl_sync(0xffffffffu, s, 1);
  const float s2 = __shfl_sync(0xffffffffu, s, 2);
  const float s3 = __shfl_sync(0xffffffffu, s, 3);
  const float s4 = __shfl_sync(0xffffffffu, s, 4);
  const float s5 = __shfl_sync(0xffffffffu, s, 5);
  const float total =
      __fadd_rn(__fadd_rn(__fadd_rn(s0, s4), s2),
                __fadd_rn(__fadd_rn(s1, s5), s3));
  const float denom = route_norm ? (total >= norm_eps ? total : norm_eps) : 1.f;
  const float d_out = __fmul_rn(d, route_scale);
  const float p = route_norm ? __fdiv_rn(s, denom) : s;
  const float prod = __fmul_rn(d_out, p);
  const float p0 = __shfl_sync(0xffffffffu, prod, 0);
  const float p1 = __shfl_sync(0xffffffffu, prod, 1);
  const float p2 = __shfl_sync(0xffffffffu, prod, 2);
  const float p3 = __shfl_sync(0xffffffffu, prod, 3);
  const float p4 = __shfl_sync(0xffffffffu, prod, 4);
  const float p5 = __shfl_sync(0xffffffffu, prod, 5);
  const float dot =
      __fadd_rn(__fadd_rn(__fadd_rn(p0, p4), p2),
                __fadd_rn(__fadd_rn(p1, p5), p3));
  float dv;
  if (route_norm) {
    dv = total >= norm_eps ? __fdiv_rn(__fsub_rn(d_out, dot), denom)
                           : __fdiv_rn(d_out, denom);
  } else {
    dv = d_out;
  }
  const float ds = __fmul_rn(s, __fsub_rn(1.f, s));
  const float dz = __fmul_rn(dv, ds);

  __syncwarp();
  if (lane < kTopK) srow[id] = dz;
  __syncwarp();
  if (vec) {
    const float4* srow4 = reinterpret_cast<const float4*>(srow);
    float4* out4 = reinterpret_cast<float4*>(out);
    const int n4 = experts >> 2;
    for (int i = lane; i < n4; i += 32) out4[i] = srow4[i];
  } else {
    for (int e = lane; e < experts; e += 32) out[e] = srow[e];
  }
}

template <int kPerLane, bool kVector>
void launch_topk(const torch::Tensor& logits, const torch::Tensor& bias, int64_t rows,
                 int64_t seq_len, int experts, float route_scale, float norm_eps,
                 bool route_norm, torch::Tensor& weights, torch::Tensor& ids,
                 cudaStream_t stream) {
  const int64_t heads = rows / seq_len;
  const dim3 grid(static_cast<unsigned>((seq_len + kWarpsPerBlock - 1) / kWarpsPerBlock),
                  static_cast<unsigned>(heads));
  constexpr size_t kSharedBytes =
      (kPerLane <= 8) ? sizeof(uint32_t) * kWarpsPerBlock * 32 * (kTopK + 1) : 0;
  router_topk_kernel<kPerLane, kVector><<<grid, kWarpsPerBlock * 32, kSharedBytes, stream>>>(
      logits.data_ptr<float>(), bias.data_ptr<float>(), seq_len, experts, route_scale, norm_eps,
      route_norm, weights.data_ptr<float>(), ids.data_ptr<int32_t>());
}

template <int kPerLane>
void launch_topk_dispatch(const torch::Tensor& logits, const torch::Tensor& bias, int64_t rows,
                          int64_t seq_len, int experts, float route_scale, float norm_eps,
                          bool route_norm, torch::Tensor& weights, torch::Tensor& ids,
                          cudaStream_t stream) {
  if constexpr ((kPerLane % 4) == 0) {
    const bool aligned16 =
        (reinterpret_cast<uintptr_t>(logits.data_ptr<float>()) % 16 == 0) &&
        (reinterpret_cast<uintptr_t>(bias.data_ptr<float>()) % 16 == 0);
    if (aligned16 && experts == 32 * kPerLane && experts % 128 == 0) {
      launch_topk<kPerLane, true>(logits, bias, rows, seq_len, experts, route_scale, norm_eps,
                                  route_norm, weights, ids, stream);
      return;
    }
  }
  launch_topk<kPerLane, false>(logits, bias, rows, seq_len, experts, route_scale, norm_eps,
                               route_norm, weights, ids, stream);
}

void launch_topk_by_experts(const torch::Tensor& logits, const torch::Tensor& bias, int64_t rows,
                            int64_t seq_len, int experts, float route_scale, float norm_eps,
                            bool route_norm, torch::Tensor& weights, torch::Tensor& ids,
                            cudaStream_t stream) {
  const int per_lane = (experts + 31) / 32;
  switch (per_lane) {
    case 1:
      launch_topk_dispatch<1>(logits, bias, rows, seq_len, experts, route_scale, norm_eps,
                              route_norm, weights, ids, stream);
      break;
    case 2:
      launch_topk_dispatch<2>(logits, bias, rows, seq_len, experts, route_scale, norm_eps,
                              route_norm, weights, ids, stream);
      break;
    case 3:
      launch_topk_dispatch<3>(logits, bias, rows, seq_len, experts, route_scale, norm_eps,
                              route_norm, weights, ids, stream);
      break;
    case 4:
      launch_topk_dispatch<4>(logits, bias, rows, seq_len, experts, route_scale, norm_eps,
                              route_norm, weights, ids, stream);
      break;
    case 5:
      launch_topk_dispatch<5>(logits, bias, rows, seq_len, experts, route_scale, norm_eps,
                              route_norm, weights, ids, stream);
      break;
    case 6:
      launch_topk_dispatch<6>(logits, bias, rows, seq_len, experts, route_scale, norm_eps,
                              route_norm, weights, ids, stream);
      break;
    case 7:
      launch_topk_dispatch<7>(logits, bias, rows, seq_len, experts, route_scale, norm_eps,
                              route_norm, weights, ids, stream);
      break;
    case 8:
      launch_topk_dispatch<8>(logits, bias, rows, seq_len, experts, route_scale, norm_eps,
                              route_norm, weights, ids, stream);
      break;
    case 9:
      launch_topk_dispatch<9>(logits, bias, rows, seq_len, experts, route_scale, norm_eps,
                              route_norm, weights, ids, stream);
      break;
    case 10:
      launch_topk_dispatch<10>(logits, bias, rows, seq_len, experts, route_scale, norm_eps,
                               route_norm, weights, ids, stream);
      break;
    case 11:
      launch_topk_dispatch<11>(logits, bias, rows, seq_len, experts, route_scale, norm_eps,
                               route_norm, weights, ids, stream);
      break;
    case 12:
      launch_topk_dispatch<12>(logits, bias, rows, seq_len, experts, route_scale, norm_eps,
                               route_norm, weights, ids, stream);
      break;
    default:
      TORCH_CHECK(false, "magi2_moe_router: num_experts must be <= 384, got ", experts);
  }
}

// ---------------------------------------------------------------------------
// Global stable route plan (matches official flash_mh_moe_global_sort)
// ---------------------------------------------------------------------------

constexpr int kSortThreads = 256;

__global__ void build_global_keys_kernel(const int32_t* __restrict__ ids, int pairs_per_head,
                                         int experts, int32_t* __restrict__ keys,
                                         int32_t* __restrict__ values) {
  const int local = blockIdx.x * blockDim.x + threadIdx.x;
  if (local >= pairs_per_head) return;
  const int head = blockIdx.y;
  const int i = head * pairs_per_head + local;
  keys[i] = static_cast<int32_t>(head * experts + ids[i]);
  values[i] = i;
}

// The global keys are sorted integers in [0, total_experts); one lower_bound
// per expert yields the CSR offsets without an atomic histogram or prefix scan.
__global__ void offsets_from_sorted_keys_kernel(const int32_t* __restrict__ sorted_keys,
                                                int pairs, int total_experts,
                                                int64_t* __restrict__ offsets) {
  const int e = blockIdx.x * blockDim.x + threadIdx.x;
  if (e > total_experts) return;
  if (e == total_experts) {
    offsets[e] = pairs;
    return;
  }
  int lo = 0;
  int hi = pairs;
  while (lo < hi) {
    const int mid = lo + ((hi - lo) >> 1);
    if (sorted_keys[mid] < e) {
      lo = mid + 1;
    } else {
      hi = mid;
    }
  }
  offsets[e] = static_cast<int64_t>(lo);
}

__global__ void gather_global_plan_kernel(const int32_t* __restrict__ sorted_pairs,
                                          const float* __restrict__ weights, int pairs,
                                          int seq_len, int32_t* __restrict__ gather_ids,
                                          float* __restrict__ probs_sorted,
                                          int64_t* __restrict__ perm,
                                          int64_t* __restrict__ inv) {
  for (int pos = blockIdx.x * blockDim.x + threadIdx.x; pos < pairs;
       pos += gridDim.x * blockDim.x) {
    const int pair = sorted_pairs[pos];
    gather_ids[pos] = (pair / kTopK) % seq_len;
    probs_sorted[pos] = weights[pair];
    perm[pos] = pair;
    inv[pair] = pos;
  }
}

}  // namespace

std::vector<torch::Tensor> magi2_moe_router_global_sort(torch::Tensor ids, torch::Tensor weights,
                                                        int64_t num_experts) {
  TORCH_CHECK(ids.is_cuda() && ids.scalar_type() == torch::kInt32 && ids.is_contiguous() &&
                  ids.dim() == 3 && ids.size(2) == kTopK,
              "magi2_moe_router_global_sort: ids must be contiguous CUDA int32 [H, S, 6]");
  const int64_t heads = ids.size(0);
  const int64_t seq_len = ids.size(1);
  TORCH_CHECK(weights.is_cuda() && weights.scalar_type() == torch::kFloat32 &&
                  weights.is_contiguous() && weights.dim() == 3 && weights.size(0) == heads &&
                  weights.size(1) == seq_len && weights.size(2) == kTopK,
              "magi2_moe_router_global_sort: weights must be contiguous CUDA FP32 [H, S, 6]");
  TORCH_CHECK(weights.device() == ids.device(),
              "magi2_moe_router_global_sort: ids and weights must share a device");
  TORCH_CHECK(num_experts > 0 && num_experts * heads <= INT_MAX,
              "magi2_moe_router_global_sort: invalid num_experts");
  const int64_t pairs = heads * seq_len * kTopK;
  TORCH_CHECK(pairs < (int64_t{1} << 31), "magi2_moe_router_global_sort: too many pairs");
  const int experts = static_cast<int>(num_experts);
  const int total_experts = static_cast<int>(num_experts * heads);

  const auto device = ids.device();
  auto i64 = ids.options().dtype(torch::kInt64);
  auto gather_ids = torch::empty({pairs}, ids.options());
  auto probs_sorted = torch::empty({pairs}, weights.options());
  auto offsets = torch::empty({total_experts + 1}, i64);
  auto perm = torch::empty({pairs}, i64);
  auto inv = torch::empty({pairs}, i64);
  if (pairs == 0) {
    offsets.zero_();
    return {gather_ids, probs_sorted, offsets, perm, inv};
  }

  const c10::cuda::CUDAGuard guard(device);
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  auto i32 = ids.options();
  auto keys = torch::empty({pairs}, i32);
  auto values = torch::empty({pairs}, i32);
  auto sorted_keys = torch::empty({pairs}, i32);
  auto sorted_values = torch::empty({pairs}, i32);

  const int pairs32 = static_cast<int>(pairs);
  const int seq_len32 = static_cast<int>(seq_len);
  const int pairs_per_head = seq_len32 * kTopK;
  const int key_blocks = (pairs_per_head + kSortThreads - 1) / kSortThreads;
  const dim3 key_grid(key_blocks, static_cast<unsigned>(heads));
  build_global_keys_kernel<<<key_grid, kSortThreads, 0, stream>>>(
      ids.data_ptr<int32_t>(), pairs_per_head, experts, keys.data_ptr<int32_t>(),
      values.data_ptr<int32_t>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();

  int end_bit = 1;
  while ((int64_t{1} << end_bit) < total_experts) ++end_bit;
  size_t temp_bytes = 0;
  C10_CUDA_CHECK(cub::DeviceRadixSort::SortPairs(
      nullptr, temp_bytes, keys.data_ptr<int32_t>(), sorted_keys.data_ptr<int32_t>(),
      values.data_ptr<int32_t>(), sorted_values.data_ptr<int32_t>(), static_cast<int>(pairs), 0,
      end_bit, stream));
  auto temp = torch::empty({static_cast<int64_t>(temp_bytes)},
                           ids.options().dtype(torch::kUInt8));
  C10_CUDA_CHECK(cub::DeviceRadixSort::SortPairs(
      temp.data_ptr(), temp_bytes, keys.data_ptr<int32_t>(), sorted_keys.data_ptr<int32_t>(),
      values.data_ptr<int32_t>(), sorted_values.data_ptr<int32_t>(), static_cast<int>(pairs), 0,
      end_bit, stream));
  C10_CUDA_KERNEL_LAUNCH_CHECK();

  const int offset_blocks = (total_experts + 1 + kSortThreads - 1) / kSortThreads;
  offsets_from_sorted_keys_kernel<<<offset_blocks, kSortThreads, 0, stream>>>(
      sorted_keys.data_ptr<int32_t>(), pairs32, total_experts, offsets.data_ptr<int64_t>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();

  const int gather_blocks = (pairs32 + kSortThreads - 1) / kSortThreads;
  gather_global_plan_kernel<<<gather_blocks, kSortThreads, 0, stream>>>(
      sorted_values.data_ptr<int32_t>(), weights.data_ptr<float>(), pairs32, seq_len32,
      gather_ids.data_ptr<int32_t>(), probs_sorted.data_ptr<float>(), perm.data_ptr<int64_t>(),
      inv.data_ptr<int64_t>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {gather_ids, probs_sorted, offsets, perm, inv};
}

void magi2_moe_router_topk(torch::Tensor logits, torch::Tensor bias, double route_scale,
                           double norm_eps, bool route_norm, torch::Tensor weights,
                           torch::Tensor ids) {
  TORCH_CHECK(logits.is_cuda() && logits.scalar_type() == torch::kFloat32 && logits.dim() == 3 &&
                  logits.is_contiguous(),
              "magi2_moe_router_topk: logits must be contiguous CUDA FP32 [H, S, E]");
  const int64_t heads = logits.size(0);
  const int64_t seq_len = logits.size(1);
  const int64_t experts = logits.size(2);
  TORCH_CHECK(experts >= kTopK && experts <= 384,
              "magi2_moe_router_topk: num_experts must be in [6, 384], got ", experts);
  TORCH_CHECK(bias.is_cuda() && bias.scalar_type() == torch::kFloat32 &&
                  bias.is_contiguous() && bias.dim() == 2 && bias.size(0) == heads &&
                  bias.size(1) == experts,
              "magi2_moe_router_topk: bias must be contiguous CUDA FP32 [H, E]");
  TORCH_CHECK(weights.is_cuda() && weights.scalar_type() == torch::kFloat32 &&
                  weights.is_contiguous() && weights.dim() == 3 &&
                  weights.size(0) == heads && weights.size(1) == seq_len &&
                  weights.size(2) == kTopK,
              "magi2_moe_router_topk: weights must be contiguous CUDA FP32 [H, S, 6]");
  TORCH_CHECK(ids.is_cuda() && ids.scalar_type() == torch::kInt32 && ids.is_contiguous() &&
                  ids.dim() == 3 && ids.size(0) == heads && ids.size(1) == seq_len &&
                  ids.size(2) == kTopK,
              "magi2_moe_router_topk: ids must be contiguous CUDA int32 [H, S, 6]");
  TORCH_CHECK(bias.device() == logits.device() && weights.device() == logits.device() &&
                  ids.device() == logits.device(),
              "magi2_moe_router_topk: logits, bias, weights and ids must share a device");
  const int64_t rows = heads * seq_len;
  if (rows == 0) return;
  const c10::cuda::CUDAGuard guard(logits.device());
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  launch_topk_by_experts(logits, bias, rows, seq_len, static_cast<int>(experts),
                         static_cast<float>(route_scale), static_cast<float>(norm_eps),
                         route_norm, weights, ids, stream);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void magi2_moe_router_backward_logits(torch::Tensor logits, torch::Tensor ids,
                                      torch::Tensor d_weights, double route_scale,
                                      double norm_eps, bool route_norm, torch::Tensor d_logits) {
  TORCH_CHECK(logits.is_cuda() && logits.scalar_type() == torch::kFloat32 && logits.dim() == 3 &&
                  logits.is_contiguous(),
              "magi2_moe_router_backward_logits: logits must be contiguous CUDA FP32 [H, S, E]");
  const int64_t heads = logits.size(0);
  const int64_t seq_len = logits.size(1);
  const int64_t experts = logits.size(2);
  TORCH_CHECK(experts >= kTopK && experts <= 384,
              "magi2_moe_router_backward_logits: num_experts must be in [6, 384], got ",
              experts);
  TORCH_CHECK(ids.is_cuda() && ids.scalar_type() == torch::kInt32 && ids.is_contiguous() &&
                  ids.dim() == 3 && ids.size(0) == heads && ids.size(1) == seq_len &&
                  ids.size(2) == kTopK,
              "magi2_moe_router_backward_logits: ids must be contiguous CUDA int32 [H, S, 6]");
  TORCH_CHECK(d_weights.is_cuda() && d_weights.scalar_type() == torch::kFloat32 &&
                  d_weights.is_contiguous() && d_weights.dim() == 3 &&
                  d_weights.size(0) == heads && d_weights.size(1) == seq_len &&
                  d_weights.size(2) == kTopK,
              "magi2_moe_router_backward_logits: d_weights must be contiguous CUDA FP32 "
              "[H, S, 6]");
  TORCH_CHECK(d_logits.is_cuda() && d_logits.scalar_type() == torch::kFloat32 &&
                  d_logits.is_contiguous() && d_logits.dim() == 3 &&
                  d_logits.size(0) == heads && d_logits.size(1) == seq_len &&
                  d_logits.size(2) == experts,
              "magi2_moe_router_backward_logits: d_logits must be contiguous CUDA FP32 "
              "[H, S, E]");
  TORCH_CHECK(ids.device() == logits.device() && d_weights.device() == logits.device() &&
                  d_logits.device() == logits.device(),
              "magi2_moe_router_backward_logits: all tensors must share a device");
  const int64_t rows = heads * seq_len;
  if (rows == 0) return;
  const c10::cuda::CUDAGuard guard(logits.device());
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  const dim3 grid(static_cast<unsigned>((seq_len + kWarpsPerBlock - 1) / kWarpsPerBlock),
                  static_cast<unsigned>(heads));
  const size_t shared_bytes =
      static_cast<size_t>(kWarpsPerBlock) * static_cast<size_t>(experts) * sizeof(float);
  router_backward_kernel<<<grid, kWarpsPerBlock * 32, shared_bytes, stream>>>(
      logits.data_ptr<float>(), ids.data_ptr<int32_t>(), d_weights.data_ptr<float>(), seq_len,
      static_cast<int>(experts), static_cast<float>(route_scale), static_cast<float>(norm_eps),
      route_norm, d_logits.data_ptr<float>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
