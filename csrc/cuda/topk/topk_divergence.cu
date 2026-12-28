// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 RL-Kernel Contributors
//
// First-divergence locator for two top-k index tensors a, b of shape [R, K]
// (int32, K <= 2048, negative values are padding, normalised to -1).
//
// One block per row. Per row it writes
//   first_rank[r] : first rank where a and b differ, -1 if the rows are equal;
//   a_only[r]     : number of valid entries of a[r] that b[r] does not contain;
//   b_only[r]     : number of valid entries of b[r] that a[r] does not contain;
// and over all rows, in summary[4] (INT_MAX = none; the caller maps it to -1):
//   [0] first row with any difference (order or set),
//   [1] first row whose SET differs (a_only + b_only > 0),
//   [2] number of rows that differ, [3] number of rows whose set differs.
//
// Deterministic: everything is integer math. Set membership is a binary search in the
// block-radix-sorted other row, so the counts do not depend on thread scheduling, and the
// cross-row results are atomicMin / atomicAdd on integers, which are order independent.
// Rows that are equal skip the sorts. key_bits (default 32) bounds the radix sort: every valid
// index must be < 2^key_bits - 1 (the value 2^key_bits - 1 is the padding sentinel); fewer bits
// mean fewer radix passes, and up to 18 bits the sorts are replaced by a shared-memory bitmap
// (a key outside the promised range then counts as absent from the other row).

#include <torch/extension.h>

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>

#include <cub/block/block_radix_sort.cuh>
#include <cub/block/block_reduce.cuh>

#include <climits>
#include <algorithm>
#include <cstdint>

namespace {

constexpr int kThreads = 256;
constexpr int kItems = 8;
constexpr int kMaxK = kThreads * kItems;  // 2048

using Sort = cub::BlockRadixSort<uint32_t, kThreads, kItems>;
using Reduce = cub::BlockReduce<int, kThreads>;

// CUDA 13's CCCL no longer exposes cub::Min as a public functor.
struct MinOp {
  __device__ __forceinline__ int operator()(int lhs, int rhs) const {
    return lhs < rhs ? lhs : rhs;
  }
};

__device__ __forceinline__ int norm(int v) { return v < 0 ? -1 : v; }

// Number of items in `mine` (valid ones) absent from the ascending `sorted` array.
__device__ __forceinline__ int count_missing(const int (&mine)[kItems], const uint32_t* sorted) {
  int missing = 0;
#pragma unroll
  for (int i = 0; i < kItems; ++i) {
    if (mine[i] < 0) continue;
    uint32_t key = static_cast<uint32_t>(mine[i]);
    int lo = 0, hi = kMaxK;  // first position with sorted[pos] >= key
    while (lo < hi) {
      int mid = (lo + hi) >> 1;
      if (sorted[mid] < key) lo = mid + 1; else hi = mid;
    }
    missing += (lo < kMaxK && sorted[lo] == key) ? 0 : 1;
  }
  return missing;
}

__device__ __forceinline__ void sort_to_smem(const int (&vals)[kItems], uint32_t sentinel, int key_bits,
                                             uint32_t* smem_sorted,
                                             typename Sort::TempStorage& tmp) {
  uint32_t keys[kItems];
#pragma unroll
  for (int i = 0; i < kItems; ++i) keys[i] = vals[i] < 0 ? sentinel : static_cast<uint32_t>(vals[i]);
  Sort(tmp).Sort(keys, 0, key_bits);  // blocked output: thread t holds ranks t*kItems .. t*kItems+kItems-1
#pragma unroll
  for (int i = 0; i < kItems; ++i) smem_sorted[threadIdx.x * kItems + i] = keys[i];
}

__global__ void __launch_bounds__(kThreads)
    topk_divergence_kernel(const int* __restrict__ a, const int* __restrict__ b, int rows, int k,
                           int key_bits,
                           int* __restrict__ first_rank, int* __restrict__ a_only,
                           int* __restrict__ b_only, int* __restrict__ summary) {
  __shared__ union {
    typename Sort::TempStorage sort;
    typename Reduce::TempStorage reduce;
  } tmp;
  __shared__ uint32_t sorted[kMaxK];
  __shared__ int broadcast;

  const int row = blockIdx.x;
  const uint32_t sentinel = key_bits >= 32 ? 0xFFFFFFFFu : ((1u << key_bits) - 1u);
  const int* ar = a + static_cast<int64_t>(row) * k;
  const int* br = b + static_cast<int64_t>(row) * k;

  int va[kItems], vb[kItems];
  int first = INT_MAX;
#pragma unroll
  for (int i = 0; i < kItems; ++i) {
    int pos = i * kThreads + threadIdx.x;  // striped: coalesced loads
    va[i] = pos < k ? norm(ar[pos]) : -1;
    vb[i] = pos < k ? norm(br[pos]) : -1;
    if (va[i] != vb[i] && pos < first) first = pos;
  }
  first = Reduce(tmp.reduce).Reduce(first, MinOp{});
  if (threadIdx.x == 0) broadcast = first;
  __syncthreads();
  first = broadcast;
  __syncthreads();

  if (first == INT_MAX) {
    if (threadIdx.x == 0) {
      first_rank[row] = -1;
      a_only[row] = 0;
      b_only[row] = 0;
    }
    return;
  }

  sort_to_smem(vb, sentinel, key_bits, sorted, tmp.sort);
  __syncthreads();
  int miss_a = count_missing(va, sorted);
  __syncthreads();
  sort_to_smem(va, sentinel, key_bits, sorted, tmp.sort);
  __syncthreads();
  int miss_b = count_missing(vb, sorted);
  __syncthreads();
  miss_a = Reduce(tmp.reduce).Sum(miss_a);
  __syncthreads();
  miss_b = Reduce(tmp.reduce).Sum(miss_b);
  if (threadIdx.x == 0) {
    first_rank[row] = first;
    a_only[row] = miss_a;
    b_only[row] = miss_b;
    atomicMin(&summary[0], row);
    atomicAdd(&summary[2], 1);
    if (miss_a + miss_b > 0) {
      atomicMin(&summary[1], row);
      atomicAdd(&summary[3], 1);
    }
  }
}

// Small key spaces (key_bits <= kMaxBitmapBits): membership through a shared-memory bitmap
// instead of sorts. atomicOr of bits commutes, so the result is the same as the sorted search.
constexpr int kMaxBitmapBits = 18;  // 32 KB of bitmap

__device__ __forceinline__ void clear_bitmap(uint32_t* bitmap, int words) {
  for (int i = threadIdx.x; i < words; i += kThreads) bitmap[i] = 0u;
}

__device__ __forceinline__ void set_bits(const int (&vals)[kItems], uint32_t limit, uint32_t* bitmap) {
#pragma unroll
  for (int i = 0; i < kItems; ++i) {
    if (vals[i] >= 0 && static_cast<uint32_t>(vals[i]) < limit) {
      atomicOr(&bitmap[vals[i] >> 5], 1u << (vals[i] & 31));
    }
  }
}

__device__ __forceinline__ int count_absent(const int (&mine)[kItems], uint32_t limit,
                                            const uint32_t* bitmap) {
  int missing = 0;
#pragma unroll
  for (int i = 0; i < kItems; ++i) {
    if (mine[i] < 0) continue;
    bool in = static_cast<uint32_t>(mine[i]) < limit &&
              ((bitmap[mine[i] >> 5] >> (mine[i] & 31)) & 1u);
    missing += in ? 0 : 1;  // a key outside the promised range counts as absent (fails closed)
  }
  return missing;
}

__global__ void __launch_bounds__(kThreads)
    topk_divergence_bitmap_kernel(const int* __restrict__ a, const int* __restrict__ b, int rows,
                                  int k, int key_bits, int* __restrict__ first_rank,
                                  int* __restrict__ a_only, int* __restrict__ b_only,
                                  int* __restrict__ summary) {
  extern __shared__ uint32_t bitmap[];
  __shared__ typename Reduce::TempStorage reduce_tmp;
  __shared__ int broadcast;

  const int row = blockIdx.x;
  const uint32_t limit = 1u << key_bits;
  const int words = max(1, static_cast<int>(limit >> 5));
  const int* ar = a + static_cast<int64_t>(row) * k;
  const int* br = b + static_cast<int64_t>(row) * k;

  int va[kItems], vb[kItems];
  int first = INT_MAX;
#pragma unroll
  for (int i = 0; i < kItems; ++i) {
    int pos = i * kThreads + threadIdx.x;
    va[i] = pos < k ? norm(ar[pos]) : -1;
    vb[i] = pos < k ? norm(br[pos]) : -1;
    if (va[i] != vb[i] && pos < first) first = pos;
  }
  first = Reduce(reduce_tmp).Reduce(first, MinOp{});
  if (threadIdx.x == 0) broadcast = first;
  __syncthreads();
  first = broadcast;
  __syncthreads();

  if (first == INT_MAX) {
    if (threadIdx.x == 0) {
      first_rank[row] = -1;
      a_only[row] = 0;
      b_only[row] = 0;
    }
    return;
  }

  clear_bitmap(bitmap, words);
  __syncthreads();
  set_bits(vb, limit, bitmap);
  __syncthreads();
  int miss_a = count_absent(va, limit, bitmap);
  __syncthreads();
  clear_bitmap(bitmap, words);
  __syncthreads();
  set_bits(va, limit, bitmap);
  __syncthreads();
  int miss_b = count_absent(vb, limit, bitmap);
  miss_a = Reduce(reduce_tmp).Sum(miss_a);
  __syncthreads();
  miss_b = Reduce(reduce_tmp).Sum(miss_b);
  if (threadIdx.x == 0) {
    first_rank[row] = first;
    a_only[row] = miss_a;
    b_only[row] = miss_b;
    atomicMin(&summary[0], row);
    atomicAdd(&summary[2], 1);
    if (miss_a + miss_b > 0) {
      atomicMin(&summary[1], row);
      atomicAdd(&summary[3], 1);
    }
  }
}

}  // namespace

void topk_divergence_out(torch::Tensor a, torch::Tensor b, torch::Tensor first_rank,
                         torch::Tensor a_only, torch::Tensor b_only, torch::Tensor summary,
                         int64_t key_bits) {
  TORCH_CHECK(key_bits >= 1 && key_bits <= 32, "topk_divergence: key_bits must be in [1, 32]");
  TORCH_CHECK(a.is_cuda() && b.is_cuda() && first_rank.is_cuda() && a_only.is_cuda() &&
                  b_only.is_cuda() && summary.is_cuda(),
              "topk_divergence: all tensors must be CUDA tensors");
  TORCH_CHECK(a.scalar_type() == torch::kInt32 && b.scalar_type() == torch::kInt32 &&
                  first_rank.scalar_type() == torch::kInt32 &&
                  a_only.scalar_type() == torch::kInt32 && b_only.scalar_type() == torch::kInt32 &&
                  summary.scalar_type() == torch::kInt32,
              "topk_divergence: all tensors must be int32");
  TORCH_CHECK(a.dim() == 2 && a.sizes() == b.sizes(), "topk_divergence: a, b must be [R, K]");
  TORCH_CHECK(a.is_contiguous() && b.is_contiguous(), "topk_divergence: a, b must be contiguous");
  const int64_t rows = a.size(0), k = a.size(1);
  TORCH_CHECK(k >= 1 && k <= kMaxK, "topk_divergence: K must be in [1, ", kMaxK, "]");
  TORCH_CHECK(rows <= INT_MAX, "topk_divergence: too many rows");
  for (const torch::Tensor* t : {&first_rank, &a_only, &b_only}) {
    TORCH_CHECK(t->is_contiguous() && t->numel() == rows, "topk_divergence: outputs must be [R]");
  }
  TORCH_CHECK(summary.is_contiguous() && summary.numel() == 4, "topk_divergence: summary [4]");
  TORCH_CHECK(a.device() == b.device() && a.device() == summary.device() &&
                  a.device() == first_rank.device() && a.device() == a_only.device() &&
                  a.device() == b_only.device(),
              "topk_divergence: tensors must share a device");
  if (rows == 0) return;
  c10::cuda::CUDAGuard guard(a.device());
  auto stream = at::cuda::getCurrentCUDAStream();
  if (key_bits <= kMaxBitmapBits) {
    const size_t smem = sizeof(uint32_t) * std::max<int64_t>(1, (int64_t{1} << key_bits) >> 5);
    topk_divergence_bitmap_kernel<<<static_cast<unsigned>(rows), kThreads, smem, stream>>>(
        a.data_ptr<int>(), b.data_ptr<int>(), static_cast<int>(rows), static_cast<int>(k),
        static_cast<int>(key_bits), first_rank.data_ptr<int>(), a_only.data_ptr<int>(),
        b_only.data_ptr<int>(), summary.data_ptr<int>());
  } else {
    topk_divergence_kernel<<<static_cast<unsigned>(rows), kThreads, 0, stream>>>(
        a.data_ptr<int>(), b.data_ptr<int>(), static_cast<int>(rows), static_cast<int>(k),
        static_cast<int>(key_bits), first_rank.data_ptr<int>(), a_only.data_ptr<int>(),
        b_only.data_ptr<int>(), summary.data_ptr<int>());
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
