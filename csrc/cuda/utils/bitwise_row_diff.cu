// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 RL-Kernel Contributors
//
// bitwise_row_diff (profile bitwise-row-diff-v1): per-row bitwise comparison of two tensors that
// the caller views as [R, N] words of 16/32/64 bits.
//
// Per row r it reports
//   first_col[r]  smallest column whose raw bits differ, -1 if the row is identical;
//   count[r]      number of columns whose raw bits differ;
//   max_ulp[r]    largest ULP distance over the differing columns (0 for an identical row);
// and the summary [first_row, total_count, global_max_ulp] (first_row = -1 when identical).
//
// Equality is on raw bits: +0/-0 differ (ULP 1), NaNs with equal payload are equal, NaNs with
// different payload differ. ULP distance (float mode) is |key(a) - key(b)| where key maps the
// IEEE bits to an order-preserving unsigned integer (negative: ~bits, else bits | sign). A
// differing pair in which either side is NaN reports the sentinel kUlpNaN (INT64_MAX). Integer
// mode: key = bits ^ sign (two's complement order), distance |a - b| saturated at INT64_MAX - 1.
//
// Every reduction is integer min/max/add, so the result is independent of block scheduling and
// atomic order: the kernel is deterministic. One pass over both inputs, 16-byte loads when the
// rows are 16-byte aligned (scalar loads otherwise).
//   * rows of at most kWarpRowMax elements (or kWarpRowMaxMany when there are at least
//     kWarpRowsMin rows): one warp per row, no per-row atomics;
//   * longer rows: kTileVec 16-byte vectors per block and tile, per-row results merged with
//     integer atomics (init: first_col = -1 = max unsigned, count = 0, max_ulp = 0).
// Block partials are merged into the summary with one set of atomics per block.

#include <torch/extension.h>

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>

#include <cstdint>
#include <limits>
#include <type_traits>

namespace {

using u64 = unsigned long long;

constexpr int kThreads = 256;
constexpr int kWarpsPerBlock = kThreads / 32;
constexpr int64_t kWarpRowMax = 4096;      // elements; always one warp per row up to this length
constexpr int64_t kWarpRowMaxMany = 65536; // ... and up to this length when rows are plentiful
constexpr int64_t kWarpRowsMin = 2048;
constexpr int kTileVec = 2048;          // 16-byte vectors per tile (32 KiB per input)
constexpr int64_t kUlpNaN = std::numeric_limits<int64_t>::max();
constexpr u64 kNoCol = ~0ULL;

template <typename U>
struct Acc {
  u64 first;
  u64 count;
  u64 ulp;
};

template <typename U>
__device__ __forceinline__ void accumulate(Acc<U>& acc, U a, U b, int64_t col, bool is_float,
                                           U inf_abs) {
  if (a == b) return;
  constexpr int bits = sizeof(U) * 8;
  constexpr U sign = U(1) << (bits - 1);
  u64 ulp;
  if (is_float) {
    const U mag = U(sign - U(1));
    const bool nan = U(a & mag) > inf_abs || U(b & mag) > inf_abs;
    const U ka = (a & sign) ? U(~a) : U(a | sign);
    const U kb = (b & sign) ? U(~b) : U(b | sign);
    ulp = ka > kb ? (u64)(ka - kb) : (u64)(kb - ka);
    if (ulp >= (u64)kUlpNaN) ulp = (u64)kUlpNaN - 1;  // only reachable for FP64
    if (nan) ulp = (u64)kUlpNaN;
  } else {
    const U ka = a ^ sign;
    const U kb = b ^ sign;
    ulp = ka > kb ? (u64)(ka - kb) : (u64)(kb - ka);
    if (ulp >= (u64)kUlpNaN) ulp = (u64)kUlpNaN - 1;
  }
  const u64 c = (u64)col;
  acc.first = c < acc.first ? c : acc.first;
  acc.count += 1;
  acc.ulp = ulp > acc.ulp ? ulp : acc.ulp;
}

template <typename U>
__device__ __forceinline__ void merge_acc(Acc<U>& acc, const Acc<U>& o) {
  acc.first = o.first < acc.first ? o.first : acc.first;
  acc.count += o.count;
  acc.ulp = o.ulp > acc.ulp ? o.ulp : acc.ulp;
}

template <typename U>
__device__ __forceinline__ Acc<U> warp_reduce(Acc<U> acc) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    Acc<U> o;
    o.first = __shfl_xor_sync(0xffffffffu, acc.first, off);
    o.count = __shfl_xor_sync(0xffffffffu, acc.count, off);
    o.ulp = __shfl_xor_sync(0xffffffffu, acc.ulp, off);
    merge_acc(acc, o);
  }
  return acc;
}

// Merge the per-warp results of this block into the summary: [first_row, total, max_ulp].
struct BlockSummary {
  u64 count[kWarpsPerBlock];
  u64 ulp[kWarpsPerBlock];
  u64 row[kWarpsPerBlock];
};

__device__ __forceinline__ void publish_summary(BlockSummary& s, int warp, int lane, u64 count,
                                                u64 ulp, u64 row, u64* summary) {
  if (lane == 0) {
    s.count[warp] = count;
    s.ulp[warp] = ulp;
    s.row[warp] = row;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    u64 c = 0, m = 0, r = kNoCol;
#pragma unroll
    for (int w = 0; w < kWarpsPerBlock; ++w) {
      c += s.count[w];
      m = s.ulp[w] > m ? s.ulp[w] : m;
      r = s.row[w] < r ? s.row[w] : r;
    }
    if (c) {
      atomicMin(summary + 0, r);
      atomicAdd(summary + 1, c);
      atomicMax(summary + 2, m);
    }
  }
}

// VEC elements of U per 16-byte vector; VEC == 1 is the scalar path (cols not 16-byte aligned).
template <typename U, int VEC>
struct Scan {
  using Raw = std::conditional_t<VEC == 1, U, uint4>;
  static constexpr int kUnroll = 4;

  static __device__ __forceinline__ Raw ld(const U* p, int64_t idx) {
    if constexpr (VEC == 1) {
      return __ldg(p + idx);
    } else {
      return __ldg(reinterpret_cast<const uint4*>(p) + idx);
    }
  }

  // Accumulate one vector; all-equal words (the common case) cost four XORs.
  static __device__ __forceinline__ void proc(Acc<U>& acc, const Raw& ra, const Raw& rb,
                                              int64_t v, bool is_float, U inf_abs) {
    if constexpr (VEC == 1) {
      accumulate(acc, ra, rb, v, is_float, inf_abs);
    } else {
      if (((ra.x ^ rb.x) | (ra.y ^ rb.y) | (ra.z ^ rb.z) | (ra.w ^ rb.w)) == 0) return;
      const U* wa = reinterpret_cast<const U*>(&ra);
      const U* wb = reinterpret_cast<const U*>(&rb);
#pragma unroll
      for (int i = 0; i < VEC; ++i) accumulate(acc, wa[i], wb[i], v * VEC + i, is_float, inf_abs);
    }
  }

  // Vectors v = begin, begin + stride, ... < end. Loads are issued kUnroll at a time so that
  // the data-dependent early-out never serialises the memory pipeline.
  static __device__ __forceinline__ void run(Acc<U>& acc, const U* pa, const U* pb, int64_t begin,
                                             int64_t end, int stride, bool is_float, U inf_abs) {
    int64_t v = begin;
    for (; v + (kUnroll - 1) * (int64_t)stride < end; v += kUnroll * (int64_t)stride) {
      Raw ra[kUnroll], rb[kUnroll];
#pragma unroll
      for (int u = 0; u < kUnroll; ++u) {
        ra[u] = ld(pa, v + u * (int64_t)stride);
        rb[u] = ld(pb, v + u * (int64_t)stride);
      }
#pragma unroll
      for (int u = 0; u < kUnroll; ++u) proc(acc, ra[u], rb[u], v + u * (int64_t)stride, is_float, inf_abs);
    }
    for (; v < end; v += stride) proc(acc, ld(pa, v), ld(pb, v), v, is_float, inf_abs);
  }
};


template <typename U, int VEC>
__global__ void __launch_bounds__(kThreads)
    row_diff_warp_kernel(const U* __restrict__ a, const U* __restrict__ b, int64_t rows,
                         int64_t cols, bool is_float, U inf_abs, int64_t* __restrict__ first_col,
                         int64_t* __restrict__ count, int64_t* __restrict__ max_ulp,
                         u64* __restrict__ summary) {
  __shared__ BlockSummary shared;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int64_t row = (int64_t)blockIdx.x * kWarpsPerBlock + warp;
  Acc<U> acc{kNoCol, 0, 0};
  if (row < rows) {
    const int64_t nvec = cols / VEC;  // VEC == 1 or cols % VEC == 0 (checked on the host)
    const U* pa = a + row * cols;
    const U* pb = b + row * cols;
    Scan<U, VEC>::run(acc, pa, pb, lane, nvec, 32, is_float, inf_abs);
    acc = warp_reduce(acc);
    if (lane == 0) {
      first_col[row] = (int64_t)acc.first;
      count[row] = (int64_t)acc.count;
      max_ulp[row] = (int64_t)acc.ulp;
    }
  }
  publish_summary(shared, warp, lane, acc.count, acc.ulp, acc.count ? (u64)row : kNoCol, summary);
}

template <typename U, int VEC>
__global__ void __launch_bounds__(kThreads)
    row_diff_tile_kernel(const U* __restrict__ a, const U* __restrict__ b, int64_t cols,
                         int64_t tiles_per_row, bool is_float, U inf_abs,
                         int64_t* __restrict__ first_col, int64_t* __restrict__ count,
                         int64_t* __restrict__ max_ulp, u64* __restrict__ summary) {
  __shared__ Acc<U> warp_acc[kWarpsPerBlock];
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int64_t row = (int64_t)blockIdx.x / tiles_per_row;
  const int64_t tile = (int64_t)blockIdx.x % tiles_per_row;
  const int64_t nvec = cols / VEC;
  const U* pa = a + row * cols;
  const U* pb = b + row * cols;
  const int64_t v0 = tile * kTileVec;
  const int64_t v1 = v0 + kTileVec < nvec ? v0 + kTileVec : nvec;
  Acc<U> acc{kNoCol, 0, 0};
  Scan<U, VEC>::run(acc, pa, pb, v0 + threadIdx.x, v1, kThreads, is_float, inf_abs);
  acc = warp_reduce(acc);
  if (lane == 0) warp_acc[warp] = acc;
  __syncthreads();
  Acc<U> blk{kNoCol, 0, 0};
  if (threadIdx.x == 0) {
#pragma unroll
    for (int w = 0; w < kWarpsPerBlock; ++w) merge_acc(blk, warp_acc[w]);
    if (blk.count) {
      atomicMin((u64*)first_col + row, blk.first);
      atomicAdd((u64*)count + row, blk.count);
      atomicMax((u64*)max_ulp + row, blk.ulp);
      atomicMin(summary + 0, (u64)row);
      atomicAdd(summary + 1, blk.count);
      atomicMax(summary + 2, blk.ulp);
    }
  }
}

template <typename U>
void launch(const torch::Tensor& a, const torch::Tensor& b, int64_t rows, int64_t cols,
            bool is_float, U inf_abs, torch::Tensor& first_col, torch::Tensor& count,
            torch::Tensor& max_ulp, torch::Tensor& summary) {
  auto stream = at::cuda::getCurrentCUDAStream();
  const U* pa = reinterpret_cast<const U*>(a.data_ptr());
  const U* pb = reinterpret_cast<const U*>(b.data_ptr());
  constexpr int kVec = 16 / sizeof(U);
  const bool aligned = (reinterpret_cast<uintptr_t>(pa) % 16 == 0) &&
                       (reinterpret_cast<uintptr_t>(pb) % 16 == 0) &&
                       ((cols * (int64_t)sizeof(U)) % 16 == 0);
  auto* fc = first_col.data_ptr<int64_t>();
  auto* ct = count.data_ptr<int64_t>();
  auto* mu = max_ulp.data_ptr<int64_t>();
  auto* sm = reinterpret_cast<u64*>(summary.data_ptr<int64_t>());
  auto go = [&](auto vec_tag) {
    constexpr int V = decltype(vec_tag)::value;
    if (cols <= kWarpRowMax || (rows >= kWarpRowsMin && cols <= kWarpRowMaxMany)) {
      const int64_t blocks = (rows + kWarpsPerBlock - 1) / kWarpsPerBlock;
      row_diff_warp_kernel<U, V><<<blocks, kThreads, 0, stream>>>(
          pa, pb, rows, cols, is_float, inf_abs, fc, ct, mu, sm);
    } else {
      const int64_t nvec = cols / V;
      const int64_t tiles = (nvec + kTileVec - 1) / kTileVec;
      row_diff_tile_kernel<U, V><<<rows * tiles, kThreads, 0, stream>>>(
          pa, pb, cols, tiles, is_float, inf_abs, fc, ct, mu, sm);
    }
  };
  if (aligned) {
    go(std::integral_constant<int, kVec>{});
  } else {
    go(std::integral_constant<int, 1>{});
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace

// a, b: contiguous 2-D int16/int32/int64 tensors of equal shape [R, N] (the Python wrapper views
// floating-point tensors as same-width integers). float_inf_abs > 0 selects float mode and is the
// absolute bit pattern of +inf of the original format; 0 selects integer mode.
std::vector<torch::Tensor> bitwise_row_diff(torch::Tensor a, torch::Tensor b,
                                            int64_t float_inf_abs) {
  TORCH_CHECK(a.is_cuda() && b.is_cuda() && a.device() == b.device(),
              "bitwise_row_diff needs two CUDA tensors on one device");
  TORCH_CHECK(a.scalar_type() == b.scalar_type(), "bitwise_row_diff needs equal dtypes");
  TORCH_CHECK(a.dim() == 2 && a.sizes() == b.sizes(), "bitwise_row_diff needs equal [R, N] shapes");
  TORCH_CHECK(a.is_contiguous() && b.is_contiguous(), "bitwise_row_diff needs contiguous inputs");
  TORCH_CHECK(float_inf_abs >= 0, "float_inf_abs must be non-negative");
  c10::cuda::CUDAGuard guard(a.device());
  const int64_t rows = a.size(0);
  const int64_t cols = a.size(1);
  auto i64 = a.options().dtype(torch::kInt64);
  auto first_col = torch::full({rows}, -1, i64);
  auto count = torch::zeros({rows}, i64);
  auto max_ulp = torch::zeros({rows}, i64);
  auto summary = torch::zeros({3}, i64);
  summary[0].fill_(-1);
  if (rows == 0 || cols == 0) return {first_col, count, max_ulp, summary};
  const bool is_float = float_inf_abs > 0;
  switch (a.scalar_type()) {
    case at::kShort:
      launch<uint16_t>(a, b, rows, cols, is_float, (uint16_t)float_inf_abs, first_col, count,
                       max_ulp, summary);
      break;
    case at::kInt:
      launch<uint32_t>(a, b, rows, cols, is_float, (uint32_t)float_inf_abs, first_col, count,
                       max_ulp, summary);
      break;
    case at::kLong:
      launch<uint64_t>(a, b, rows, cols, is_float, (uint64_t)float_inf_abs, first_col, count,
                       max_ulp, summary);
      break;
    default:
      TORCH_CHECK(false, "bitwise_row_diff takes int16/int32/int64 word views");
  }
  return {first_col, count, max_ulp, summary};
}
