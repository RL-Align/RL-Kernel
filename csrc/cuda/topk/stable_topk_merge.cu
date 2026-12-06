// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 RL-Kernel Contributors
//
// Streaming / chunked strict top-k merge (SM90) for very long rows (RFC #924 item 61).
//
// A long row is split into key chunks; each chunk's top-k is produced by the existing
// stable_topk kernel (csrc/cuda/topk/stable_topk.cu, not rewritten here). This kernel merges the
// per-chunk candidate lists into the row's final top-k with EXACTLY the stable_topk order:
//
//   E = (ordered_bits(score) << 32) | index,   descending,
//
// i.e. score desc, equal score bits -> larger index first. ordered_bits is stable_topk's total
// order on FP32 bit patterns (-0.0 just below +0.0, NaNs by sign bit, -inf an ordinary value), so
// NaN / -inf / ReLU-zero plateaus behave exactly as in the one-shot kernel. The result is
// byte-identical to one-shot stable_topk over the whole row because the global top-k is always a
// subset of the union of the per-chunk top-k lists and E is a unique key.
//
// Inputs: cand_scores [R, N, L] fp32 and cand_idx [R, N, L] int32 (index >= 0 in the row's own
// coordinates, -1 padding), each list sorted by E descending with padding last (the order
// stable_topk writes). Output: out [R, top_k] int32 in E order, -1 padded (L == top_k).
//
// One block owns one row. The accumulator is a bitonic-sorted run of S = nextpow2(top_k) keys in
// shared memory; each list is folded in with the standard bitonic top-S merge
// (acc[i] = max(acc[i], list[S-1-i]) yields a bitonic sequence holding the S largest; log2(S)
// compare-exchange stages sort it). A list whose largest key is below the accumulator's top_k-th
// key cannot change the output and is skipped (uniform per block). Keys are packed with index + 1
// in the low word so the padding key 0 is below every real key; the order is a pure function of
// the keys, hence deterministic and independent of the grid, block shape and row position.

#include <torch/extension.h>

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>

#include <cstdint>

namespace {

constexpr int kMaxTopK = 2048;

__device__ __forceinline__ uint32_t ordered_bits(float value) {
  const uint32_t bits = __float_as_uint(value);
  return (bits & 0x80000000U) ? ~bits : (bits ^ 0x80000000U);
}

__device__ __forceinline__ uint64_t pack(float score, int index) {
  return index < 0 ? uint64_t{0}
                   : (static_cast<uint64_t>(ordered_bits(score)) << 32) |
                         static_cast<uint32_t>(index + 1);
}

// kS keys, kS / 2 threads: thread t owns accumulator slots t and t + kS / 2.
template <int kS>
__global__ void __launch_bounds__(kS / 2) stable_topk_merge_kernel(
    const float* __restrict__ cand_scores, const int* __restrict__ cand_idx,
    int* __restrict__ out, int64_t out_stride, int lists, int length, int top_k) {
  constexpr int kT = kS / 2;
  __shared__ uint64_t acc[kS];
  const int row = blockIdx.x;
  const int t = threadIdx.x;
  const int64_t row_base = static_cast<int64_t>(row) * lists * length;
  const float* sc = cand_scores + row_base;
  const int* ix = cand_idx + row_base;

  // List 0 seeds the accumulator (zero padded to kS).
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const int i = t + h * kT;
    acc[i] = i < length ? pack(sc[i], ix[i]) : uint64_t{0};
  }
  __syncthreads();

  uint64_t next[2] = {0, 0};
  if (lists > 1) {
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int j = kS - 1 - (t + h * kT);  // reversed position in list 1
      next[h] = j < length ? pack(sc[length + j], ix[length + j]) : uint64_t{0};
    }
  }
  for (int n = 1; n < lists; ++n) {
    // Largest key of list n is its slot 0 (reversed position kS - 1 - i == 0 -> i == kS - 1).
    const uint64_t head = pack(sc[static_cast<int64_t>(n) * length],
                               ix[static_cast<int64_t>(n) * length]);
    const uint64_t floor_key = acc[top_k - 1];
    const bool useful = head != 0 && head > floor_key;
    __syncthreads();  // every thread has read the floor before any thread rewrites acc
    // Prefetch the following list while this one is merged.
    uint64_t cur[2] = {next[0], next[1]};
    if (n + 1 < lists) {
      const int64_t off = static_cast<int64_t>(n + 1) * length;
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int j = kS - 1 - (t + h * kT);
        next[h] = j < length ? pack(sc[off + j], ix[off + j]) : uint64_t{0};
      }
    }
    if (!useful) continue;  // uniform across the block; acc is only read here
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int i = t + h * kT;
      const uint64_t a = acc[i];
      acc[i] = a > cur[h] ? a : cur[h];
    }
    __syncthreads();
#pragma unroll
    for (int stride = kS / 2; stride >= 1; stride >>= 1) {
      const int lo = ((t & ~(stride - 1)) << 1) | (t & (stride - 1));
      const uint64_t a = acc[lo], b = acc[lo + stride];
      if (a < b) acc[lo] = b, acc[lo + stride] = a;
      __syncthreads();
    }
  }
  // After a skipped iteration the barrier of the previous merge (or the seed) still orders acc.
  int* row_out = out + static_cast<int64_t>(row) * out_stride;
  for (int c = t; c < top_k; c += kT) {
    const uint64_t e = acc[c];
    row_out[c] = e == 0 ? -1 : static_cast<int>(static_cast<uint32_t>(e) - 1U);
  }
}


// Sorts the bitonic accumulator descending: log2(kS) compare-exchange stages, thread t owns the
// pair (lo, lo + stride) of every stage.
template <int kS>
__device__ __forceinline__ void bitonic_sort_stages(uint64_t* acc, int t) {
#pragma unroll
  for (int stride = kS / 2; stride >= 1; stride >>= 1) {
    const int lo = ((t & ~(stride - 1)) << 1) | (t & (stride - 1));
    const uint64_t a = acc[lo], b = acc[lo + stride];
    if (a < b) acc[lo] = b, acc[lo + stride] = a;
    __syncthreads();
  }
}

// Streaming step: folds ONE chunk into a persistent per-row accumulator of the best top_k keys.
// The chunk's stable_topk output (`local`, chunk-relative to `lo[row]`, -1 padded) is read back
// against the score tile, so no candidate score buffer exists: memory is O(rows * top_k).
// Row ranges use the same convention as stable_topk on the tile: columns [lo, hi) of the tile,
// index shift[row] + local = column - row_start in the row's own coordinates.
template <int kS>
__global__ void __launch_bounds__(kS / 2) stable_topk_merge_step_kernel(
    const float* __restrict__ tile, int64_t stride0, int64_t stride1,
    const int* __restrict__ local, const int* __restrict__ lo, const int* __restrict__ shift,
    int64_t* __restrict__ acc_global, int* __restrict__ out, int64_t out_stride, int top_k,
    bool first, bool finalize) {
  constexpr int kT = kS / 2;
  __shared__ uint64_t acc[kS];
  const int row = blockIdx.x;
  const int t = threadIdx.x;
  const int* row_local = local + static_cast<int64_t>(row) * top_k;
  const float* row_tile = tile + static_cast<int64_t>(row) * stride0;
  const int row_lo = lo[row], row_shift = shift[row];
  int64_t* row_acc = acc_global + static_cast<int64_t>(row) * top_k;

  auto key_of = [&](int j) -> uint64_t {
    if (j >= top_k) return uint64_t{0};
    const int l = row_local[j];
    if (l < 0) return uint64_t{0};
    return pack(__ldg(row_tile + static_cast<int64_t>(row_lo + l) * stride1), row_shift + l);
  };

  uint64_t cur[2];
#pragma unroll
  for (int h = 0; h < 2; ++h) cur[h] = key_of(kS - 1 - (t + h * kT));
  if (first) {
    // The chunk's own list (sorted descending) is the accumulator; cur is its reversal.
#pragma unroll
    for (int h = 0; h < 2; ++h) acc[t + h * kT] = key_of(t + h * kT);
    __syncthreads();
  } else {
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int i = t + h * kT;
      acc[i] = i < top_k ? static_cast<uint64_t>(row_acc[i]) : uint64_t{0};
    }
    __syncthreads();
    const uint64_t head = key_of(0);
    if (head != 0 && head > acc[top_k - 1]) {
      __syncthreads();  // every thread has read the floor before any thread rewrites acc
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int i = t + h * kT;
        const uint64_t a = acc[i];
        acc[i] = a > cur[h] ? a : cur[h];
      }
      __syncthreads();
      bitonic_sort_stages<kS>(acc, t);
    }
  }
  if (finalize) {
    int* row_out = out + static_cast<int64_t>(row) * out_stride;
    for (int c = t; c < top_k; c += kT) {
      const uint64_t e = acc[c];
      row_out[c] = e == 0 ? -1 : static_cast<int>(static_cast<uint32_t>(e) - 1U);
    }
  } else {
    for (int c = t; c < top_k; c += kT) row_acc[c] = static_cast<int64_t>(acc[c]);
  }
}
template <int kS>
void launch(const torch::Tensor& scores, const torch::Tensor& idx, torch::Tensor& out,
            int64_t top_k, cudaStream_t stream) {
  stable_topk_merge_kernel<kS><<<static_cast<unsigned>(scores.size(0)), kS / 2, 0, stream>>>(
      scores.data_ptr<float>(), idx.data_ptr<int>(), out.data_ptr<int>(), out.stride(0),
      static_cast<int>(scores.size(1)), static_cast<int>(scores.size(2)),
      static_cast<int>(top_k));
}

}  // namespace

void stable_topk_merge_out(torch::Tensor cand_scores, torch::Tensor cand_idx, torch::Tensor out,
                           int64_t top_k) {
  TORCH_CHECK(cand_scores.is_cuda() && cand_scores.scalar_type() == torch::kFloat32 &&
                  cand_scores.dim() == 3 && cand_scores.is_contiguous(),
              "stable_topk_merge: cand_scores must be a contiguous 3-D FP32 CUDA tensor");
  TORCH_CHECK(cand_idx.is_cuda() && cand_idx.device() == cand_scores.device() &&
                  cand_idx.scalar_type() == torch::kInt32 && cand_idx.sizes() == cand_scores.sizes() &&
                  cand_idx.is_contiguous(),
              "stable_topk_merge: cand_idx must be contiguous int32 with cand_scores' shape");
  const int64_t rows = cand_scores.size(0), lists = cand_scores.size(1);
  TORCH_CHECK(top_k > 0 && top_k <= kMaxTopK, "stable_topk_merge: top_k must be in (0, ",
              kMaxTopK, "], got ", top_k);
  TORCH_CHECK(cand_scores.size(2) == top_k,
              "stable_topk_merge: candidate list length must equal top_k");
  TORCH_CHECK(lists >= 1, "stable_topk_merge: need at least one candidate list");
  TORCH_CHECK(out.is_cuda() && out.device() == cand_scores.device() &&
                  out.scalar_type() == torch::kInt32 && out.dim() == 2 && out.size(0) == rows &&
                  out.size(1) == top_k && (out.stride(1) == 1 || top_k == 1),
              "stable_topk_merge: out must be int32 [rows, top_k] with unit column stride");
  // Indices are packed as index + 1 in 32 bits.
  TORCH_CHECK(lists * top_k < (int64_t{1} << 31), "stable_topk_merge: too many candidates");
  if (rows == 0) return;

  const c10::cuda::CUDAGuard guard(cand_scores.device());
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  int s = 64;
  while (s < top_k) s <<= 1;
  switch (s) {
    case 64: launch<64>(cand_scores, cand_idx, out, top_k, stream); break;
    case 128: launch<128>(cand_scores, cand_idx, out, top_k, stream); break;
    case 256: launch<256>(cand_scores, cand_idx, out, top_k, stream); break;
    case 512: launch<512>(cand_scores, cand_idx, out, top_k, stream); break;
    case 1024: launch<1024>(cand_scores, cand_idx, out, top_k, stream); break;
    default: launch<2048>(cand_scores, cand_idx, out, top_k, stream); break;
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

namespace {

template <int kS>
void launch_step(const torch::Tensor& tile, const torch::Tensor& local, const torch::Tensor& lo,
                 const torch::Tensor& shift, torch::Tensor& acc, const torch::Tensor& out,
                 int64_t top_k, bool first, bool finalize, cudaStream_t stream) {
  stable_topk_merge_step_kernel<kS><<<static_cast<unsigned>(tile.size(0)), kS / 2, 0, stream>>>(
      tile.data_ptr<float>(), tile.stride(0), tile.stride(1), local.data_ptr<int>(),
      lo.data_ptr<int>(), shift.data_ptr<int>(), acc.data_ptr<int64_t>(),
      finalize ? out.data_ptr<int>() : nullptr, finalize ? out.stride(0) : 0,
      static_cast<int>(top_k), first, finalize);
}

}  // namespace

void stable_topk_merge_step_out(torch::Tensor tile, torch::Tensor local, torch::Tensor lo,
                                torch::Tensor shift, torch::Tensor acc, torch::Tensor out,
                                int64_t top_k, bool first, bool finalize) {
  TORCH_CHECK(tile.is_cuda() && tile.scalar_type() == torch::kFloat32 && tile.dim() == 2,
              "stable_topk_merge_step: tile must be a 2-D FP32 CUDA tensor");
  const int64_t rows = tile.size(0);
  TORCH_CHECK(top_k > 0 && top_k <= kMaxTopK, "stable_topk_merge_step: top_k must be in (0, ",
              kMaxTopK, "], got ", top_k);
  TORCH_CHECK(local.is_cuda() && local.device() == tile.device() &&
                  local.scalar_type() == torch::kInt32 && local.dim() == 2 &&
                  local.size(0) == rows && local.size(1) == top_k && local.is_contiguous(),
              "stable_topk_merge_step: local must be contiguous int32 [rows, top_k]");
  for (const auto* t : {&lo, &shift}) {
    TORCH_CHECK(t->is_cuda() && t->device() == tile.device() &&
                    t->scalar_type() == torch::kInt32 && t->dim() == 1 && t->size(0) == rows &&
                    t->is_contiguous(),
                "stable_topk_merge_step: lo/shift must be contiguous int32 [rows]");
  }
  TORCH_CHECK(acc.is_cuda() && acc.device() == tile.device() &&
                  acc.scalar_type() == torch::kInt64 && acc.dim() == 2 && acc.size(0) == rows &&
                  acc.size(1) == top_k && acc.is_contiguous(),
              "stable_topk_merge_step: acc must be contiguous int64 [rows, top_k]");
  if (finalize) {
    TORCH_CHECK(out.is_cuda() && out.device() == tile.device() &&
                    out.scalar_type() == torch::kInt32 && out.dim() == 2 &&
                    out.size(0) == rows && out.size(1) == top_k &&
                    (out.stride(1) == 1 || top_k == 1),
                "stable_topk_merge_step: out must be int32 [rows, top_k] with unit column stride");
  }
  TORCH_CHECK(tile.size(1) < (int64_t{1} << 30), "stable_topk_merge_step: tile too wide");
  if (rows == 0) return;

  const c10::cuda::CUDAGuard guard(tile.device());
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  int s = 64;
  while (s < top_k) s <<= 1;
  switch (s) {
    case 64: launch_step<64>(tile, local, lo, shift, acc, out, top_k, first, finalize, stream); break;
    case 128: launch_step<128>(tile, local, lo, shift, acc, out, top_k, first, finalize, stream); break;
    case 256: launch_step<256>(tile, local, lo, shift, acc, out, top_k, first, finalize, stream); break;
    case 512: launch_step<512>(tile, local, lo, shift, acc, out, top_k, first, finalize, stream); break;
    case 1024: launch_step<1024>(tile, local, lo, shift, acc, out, top_k, first, finalize, stream); break;
    default: launch_step<2048>(tile, local, lo, shift, acc, out, top_k, first, finalize, stream); break;
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
