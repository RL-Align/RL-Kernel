// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 RL-Kernel Contributors
//
// Kimi-K3.1 strict DSA indexer scores, numeric profile ``k31-indexer-fp8-payload-tree-fp32-v1``: the
// bits of ``indexer_logits_reference`` in
// rl_engine/integrations/common/kimi_k31_strict_math.py for the model's 32 heads of 128.
//
//   q8  [T, 32, 128]  fp8 e4m3   w  [T, 32]  fp32
//   k8  [S, 128] or [T, S, 128] (a key table per query row)  fp8 e4m3, k_scale [S] or [T, S] fp32
//   out [T, S] fp32, -inf outside the row's keys [starts[t], ends[t])
//
//   dot[h] = tree_128(q8[t, h, d] * k8[s, d]) * k_scale[s]
//   out    = tree_32(relu(dot[h]) * w[t, h])
//
// Both trees add x[i] + x[i + m / 2] per level. A product of two e4m3 values has 8 significant
// bits, so it is exact in FP32 and fma(a, b, c * d) is the rounded sum of the two products: the
// first level of the dot tree needs no separate multiply. relu(dot) * w does round, so the head
// tree multiplies and adds separately. A score depends on its query row and key row only.

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <torch/extension.h>

#include <cmath>
#include <cstdint>

#if defined(__USE_FAST_MATH__)
#error "k31_indexer_scores.cu needs IEEE FP32 math; do not build with --use_fast_math"
#endif

namespace {

constexpr int kThreads = 128;
constexpr int kHeads = 32;
constexpr int kDim = 128;
constexpr int kTile = 32;      // keys staged in shared memory at once
constexpr int kSegment = 256;  // keys per CTA
constexpr int kCols = 32;      // dims per thread: d = r + 4 c
static_assert(kDim == kThreads, "a thread stages one dim of every key");

struct Params {
  int64_t S;
  int64_t q_t, q_h, w_t;     // strides in elements
  int64_t k_t, k_s;          // k_t = 0: one key table for all rows
  int64_t scale_t, scale_s;
  int segments;
};

__device__ __forceinline__ float fp8_to_f32(uint8_t b) {
  const unsigned int u = b & 0x7Fu;
  if (u == 0x7Fu) return NAN;
  // e4m3 exponent and mantissa in FP32 position; 2^120 moves the bias (and the subnormals)
  const float mag = __fmul_rn(__uint_as_float(u << 20), 0x1p120f);
  return __uint_as_float(__float_as_uint(mag) | (static_cast<unsigned int>(b & 0x80u) << 24));
}

// torch.relu: NaN stays, -0 becomes +0
__device__ __forceinline__ float relu(float x) { return x <= 0.0f ? 0.0f : x; }

// The residue class r of the 128-wide tree, folded over c in registers.
__device__ __forceinline__ float dot_class(const float (&q)[kCols], const float (&k)[kCols]) {
  float a[kCols / 2];
#pragma unroll
  for (int c = 0; c < kCols / 2; ++c) {
    a[c] = __fmaf_rn(q[c], k[c], __fmul_rn(q[c + kCols / 2], k[c + kCols / 2]));
  }
#pragma unroll
  for (int m = kCols / 4; m >= 1; m >>= 1) {
#pragma unroll
    for (int c = 0; c < m; ++c) a[c] = __fadd_rn(a[c], a[c + m]);
  }
  return a[0];
}

__device__ __forceinline__ float fold_lanes(float x, int bit) {
  return __fadd_rn(x, __shfl_xor_sync(0xffffffffu, x, bit));
}

// Thread = (warp bit 1: key parity, warp bit 0: head bit 0, lane bits 4..2: head bits 3..1, lane
// bits 1..0: dim class r); it owns the heads h and h + 16. Two warps score a key: the levels 16,
// 8, 4, 2 of the head tree stay in a warp, the last one joins the two.
__global__ void __launch_bounds__(kThreads)
k31_indexer_scores_kernel(const uint8_t* __restrict__ q8, const float* __restrict__ w,
                          const uint8_t* __restrict__ k8, const float* __restrict__ k_scale,
                          const int32_t* __restrict__ starts, const int32_t* __restrict__ ends,
                          float* __restrict__ out, Params P) {
  __shared__ float keys[kTile][kDim];
  __shared__ float red[kTile][2];
  const int64_t t = blockIdx.x / P.segments;
  const int64_t seg_lo = static_cast<int64_t>(blockIdx.x % P.segments) * kSegment;
  const int64_t seg_hi = min(seg_lo + kSegment, P.S);
  const int64_t start = starts[t], end = ends[t];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  float* orow = out + t * P.S;
  for (int64_t s = seg_lo + tid; s < seg_hi; s += kThreads) {
    if (s < start || s >= end) orow[s] = -INFINITY;
  }
  const int64_t lo = max(seg_lo, start), hi = min(seg_hi, end);
  if (lo >= hi) return;

  const int r = lane & 3, h = (lane >> 2) * 2 + (warp & 1);
  float qa[kCols], qb[kCols];
  const uint8_t* qrow = q8 + t * P.q_t + h * P.q_h + r;
#pragma unroll
  for (int c = 0; c < kCols; ++c) {
    qa[c] = fp8_to_f32(qrow[4 * c]);
    qb[c] = fp8_to_f32(qrow[4 * c + (kHeads / 2) * P.q_h]);
  }
  const float wa = w[t * P.w_t + h], wb = w[t * P.w_t + h + kHeads / 2];
  const uint8_t* ktab = k8 + t * P.k_t;
  const float* stab = k_scale + t * P.scale_t;

  for (int64_t a = lo; a < hi; a += kTile) {
    const int n = static_cast<int>(min(static_cast<int64_t>(kTile), hi - a));
    for (int j = 0; j < n; ++j) keys[j][tid] = fp8_to_f32(ktab[(a + j) * P.k_s + tid]);
    __syncthreads();
    for (int j = warp >> 1; j < n; j += 2) {
      float k[kCols];
#pragma unroll
      for (int c = 0; c < kCols; ++c) k[c] = keys[j][r + 4 * c];
      const float da = fold_lanes(fold_lanes(dot_class(qa, k), 2), 1);
      const float db = fold_lanes(fold_lanes(dot_class(qb, k), 2), 1);
      const float sc = stab[(a + j) * P.scale_s];
      float x = __fadd_rn(__fmul_rn(relu(__fmul_rn(da, sc)), wa),
                          __fmul_rn(relu(__fmul_rn(db, sc)), wb));
      x = fold_lanes(fold_lanes(fold_lanes(x, 16), 8), 4);
      if (lane == 0) red[j][warp & 1] = x;
    }
    __syncthreads();
    if (tid < n) orow[a + tid] = __fadd_rn(red[tid][0], red[tid][1]);
    __syncthreads();
  }
}

}  // namespace

torch::Tensor k31_indexer_scores_cuda(torch::Tensor q8, torch::Tensor w, torch::Tensor k8,
                                      torch::Tensor k_scale, torch::Tensor starts,
                                      torch::Tensor ends) {
  const auto dev = q8.device();
  const auto on = [&](const torch::Tensor& x, torch::ScalarType type) {
    return x.is_cuda() && x.device() == dev && x.scalar_type() == type;
  };
  TORCH_CHECK(on(q8, torch::kFloat8_e4m3fn) && q8.dim() == 3 && q8.size(1) == kHeads &&
                  q8.size(2) == kDim,
              "k31_indexer_scores: q8 must be CUDA FP8 e4m3 [T, 32, 128]");
  const int64_t rows = q8.size(0);
  TORCH_CHECK(on(w, torch::kFloat32) && w.dim() == 2 && w.size(0) == rows && w.size(1) == kHeads,
              "k31_indexer_scores: w must be FP32 [T, 32] on the device of q8");
  const bool per_row = k8.dim() == 3;
  TORCH_CHECK(on(k8, torch::kFloat8_e4m3fn) && (per_row || k8.dim() == 2) &&
                  k8.size(-1) == kDim && (!per_row || k8.size(0) == rows),
              "k31_indexer_scores: k8 must be FP8 e4m3 [S, 128] or [T, S, 128]");
  const int64_t keys = k8.size(-2);
  TORCH_CHECK(on(k_scale, torch::kFloat32) && k_scale.dim() == k8.dim() - 1 &&
                  k_scale.size(-1) == keys && (!per_row || k_scale.size(0) == rows),
              "k31_indexer_scores: k_scale must be FP32 with the leading dims of k8");
  for (const auto& x : {starts, ends}) {
    TORCH_CHECK(x.is_cuda() && x.device() == dev && x.dim() == 1 && x.size(0) == rows &&
                    (x.scalar_type() == torch::kInt32 || x.scalar_type() == torch::kInt64),
                "k31_indexer_scores: starts and ends must be integer [T] on the device of q8");
  }
  TORCH_CHECK(keys <= INT32_MAX, "k31_indexer_scores: too many keys");
  auto out = torch::empty({rows, keys}, w.options());
  if (out.numel() == 0) return out;
  if (q8.stride(2) != 1) q8 = q8.contiguous();
  if (k8.stride(-1) != 1) k8 = k8.contiguous();
  if (w.stride(1) != 1) w = w.contiguous();
  starts = starts.to(torch::kInt32).contiguous();
  ends = ends.to(torch::kInt32).contiguous();

  Params P;
  P.S = keys;
  P.q_t = q8.stride(0), P.q_h = q8.stride(1), P.w_t = w.stride(0);
  P.k_t = per_row ? k8.stride(0) : 0, P.k_s = k8.stride(-2);
  P.scale_t = per_row ? k_scale.stride(0) : 0, P.scale_s = k_scale.stride(-1);
  P.segments = static_cast<int>((keys + kSegment - 1) / kSegment);
  const int64_t ctas = rows * P.segments;
  TORCH_CHECK(ctas <= INT32_MAX, "k31_indexer_scores: launch grid is too large");
  k31_indexer_scores_kernel<<<static_cast<unsigned int>(ctas), kThreads, 0,
                              at::cuda::getCurrentCUDAStream()>>>(
      static_cast<const uint8_t*>(q8.data_ptr()), w.data_ptr<float>(),
      static_cast<const uint8_t*>(k8.data_ptr()), k_scale.data_ptr<float>(),
      starts.data_ptr<int32_t>(), ends.data_ptr<int32_t>(), out.data_ptr<float>(), P);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}
