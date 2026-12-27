// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 RL-Kernel Contributors
//
// Kimi-K3.1 DSA sparse attention forward CUDA helpers (RFC #924 item 17).
//
// Three exact, allocation-free, sync-free, CUDA-graph-capturable kernels:
//   1. kimi_k31_dsa_canonicalize_indices:
//        Per-row ascending sort of <= 2048 valid int32 logical key indices
//        (CUB BlockRadixSort in shared memory, -1 padded to a multiple of 128),
//        exact valid count (topk_length), optional strict validation bitmask
//        (negative < -1, duplicate keys, OOB indices, bad block_table entries),
//        and post-sort mapping to either packed global indices or zero-copy
//        flat paged physical slots. Because sorting always runs on logical key
//        positions BEFORE physical block lookup, physical block shuffling never
//        changes the reduction order seen by FlashMLA.
//   2. kimi_k31_dsa_gather_kv:
//        Exact bit-copy BF16 latent KV gather from arbitrary-stride paged cache
//        into a contiguous compact workspace [T_q * K_pad, 1, D_qk], plus
//        compact_indices [T_q, 1, K_pad]. Zero arithmetic, zero rounding.
//   3. kimi_k31_dsa_pad_q:
//        Exact bit-copy BF16 query head padding [T_q, H, D_qk] ->
//        [T_q, H_pad, D_qk] with zero-filled dummy heads [H, H_pad).

#if defined(__USE_FAST_MATH__)
#error "kimi_k31_dsa_fwd.cu must not be compiled with --use_fast_math"
#endif

#include <torch/extension.h>

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>

#include <cuda_bf16.h>
#include <cub/block/block_radix_sort.cuh>
#include <cub/block/block_reduce.cuh>

#include <cstdint>
#include <limits>
#include <optional>
#include <type_traits>

namespace {

constexpr int kMaxTopK = 2048;
constexpr int kCanonThreads = 256;
constexpr int kCanonItems = kMaxTopK / kCanonThreads;  // 8 items/thread -> 2048 keys/block
constexpr int kCopyWarps = 8;
constexpr int kCopyThreads = kCopyWarps * 32;
constexpr uint32_t kInvalidKey = 0xFFFFFFFFU;

// Strict validation error bitmask written to error_flag[0] when check_strict is true.
constexpr int32_t kErrNegIndex = 1 << 0;      // index < -1
constexpr int32_t kErrOobIndex = 1 << 1;      // index >= bound (s_kv or seq_len)
constexpr int32_t kErrDuplicate = 1 << 2;     // duplicate valid index in a row
constexpr int32_t kErrBlockOob = 1 << 3;      // logical block >= block_table.size(1)
constexpr int32_t kErrNegBlock = 1 << 4;      // physical block_table entry < 0
constexpr int32_t kErrSlotOob = 1 << 5;       // physical slot < 0 or >= total_slots or > INT32_MAX
constexpr int32_t kErrBadReq = 1 << 6;        // token_req[row] < 0 or >= num_reqs
constexpr int32_t kErrBadSeqStart = 1 << 7;   // seq_starts[row] < 0

template <bool kCheckStrict, int kMode>
__global__ void __launch_bounds__(kCanonThreads) kimi_k31_dsa_canonicalize_indices_kernel(
    const int32_t* __restrict__ indices,
    int64_t idx_stride0,
    int32_t k_width,
    int32_t k_pad,
    const int32_t* __restrict__ seq_starts,
    int64_t max_kv_len,
    const int32_t* __restrict__ block_table,
    int64_t bt_stride0,
    int32_t num_reqs,
    int32_t max_blocks,
    int32_t block_size,
    int64_t total_slots,
    const int32_t* __restrict__ token_req,
    const int32_t* __restrict__ seq_lens,
    int32_t* __restrict__ out_indices,
    int32_t* __restrict__ out_lengths,
    int32_t* __restrict__ error_flag) {
  using ReduceSumT = cub::BlockReduce<int32_t, kCanonThreads>;
  using ReduceMaxT = cub::BlockReduce<uint32_t, kCanonThreads>;
  using SortT = cub::BlockRadixSort<uint32_t, kCanonThreads, kCanonItems>;

  __shared__ struct {
    int32_t n_valid;
    uint32_t max_val;
    union {
      typename ReduceSumT::TempStorage reduce_sum;
      typename ReduceMaxT::TempStorage reduce_max;
      typename SortT::TempStorage sort;
      uint32_t sorted[kMaxTopK];
    } u;
  } smem;

  const int64_t row = static_cast<int64_t>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int32_t* row_in = indices + row * idx_stride0;

  int32_t local_err = 0;
  int32_t local_valid = 0;
  uint32_t local_max = 0U;
  uint32_t keys[kCanonItems];

#pragma unroll
  for (int i = 0; i < kCanonItems; ++i) {
    const int col = tid + i * kCanonThreads;
    if (col < k_width) {
      const int32_t v = __ldg(row_in + col);
      if (v >= 0) {
        const uint32_t uv = static_cast<uint32_t>(v);
        keys[i] = uv;
        if (uv > local_max) local_max = uv;
        ++local_valid;
      } else {
        keys[i] = kInvalidKey;
        if constexpr (kCheckStrict) {
          if (v < -1) local_err |= kErrNegIndex;
        }
      }
    } else {
      keys[i] = kInvalidKey;
    }
  }

  const int32_t reduced_valid = ReduceSumT(smem.u.reduce_sum).Sum(local_valid);
  if (tid == 0) {
    smem.n_valid = reduced_valid;
    out_lengths[row] = reduced_valid;
  }
  __syncthreads();

  const int32_t n_valid = smem.n_valid;

  if (n_valid > 0) {
    struct MaxU32 {
      __device__ __forceinline__ uint32_t operator()(uint32_t a, uint32_t b) const {
        return a > b ? a : b;
      }
    };
    const uint32_t reduced_max = ReduceMaxT(smem.u.reduce_max).Reduce(local_max, MaxU32{});
    if (tid == 0) {
      smem.max_val = reduced_max;
    }
    __syncthreads();

    const uint32_t max_val = smem.max_val;
    if (n_valid == 1) {
      if (tid == 0) {
        smem.u.sorted[0] = max_val;
      }
      __syncthreads();
    } else {
      // Exact dynamic bit-width: every valid key is <= max_val <= INT32_MAX, so
      // sentinel = max_val + 1 fits in uint32_t and is strictly > every valid key.
      // All bits >= end_bit are 0 for every key and sentinel, so Sort(keys, 0, end_bit)
      // produces the exact same sorted order as 32-bit sort while skipping upper passes.
      const uint32_t sentinel = max_val + 1U;
      const int end_bit = 32 - __clz(sentinel);
#pragma unroll
      for (int i = 0; i < kCanonItems; ++i) {
        if (keys[i] == kInvalidKey) {
          keys[i] = sentinel;
        }
      }
      SortT(smem.u.sort).Sort(keys, 0, end_bit);
      __syncthreads();

#pragma unroll
      for (int i = 0; i < kCanonItems; ++i) {
        smem.u.sorted[tid * kCanonItems + i] = keys[i];
      }
      __syncthreads();
    }
  }

  int64_t seq_start = 0;
  if constexpr (kMode == 0) {
    if (seq_starts != nullptr) {
      seq_start = static_cast<int64_t>(__ldg(seq_starts + row));
      if constexpr (kCheckStrict) {
        if (seq_start < 0) local_err |= kErrBadSeqStart;
      }
    }
  }

  int64_t req = 0;
  bool req_valid = true;
  [[maybe_unused]] int64_t paged_row_bound = 0;
  if constexpr (kMode == 1) {
    req = static_cast<int64_t>(__ldg(token_req + row));
    req_valid = (req >= 0 && req < static_cast<int64_t>(num_reqs));
    if constexpr (kCheckStrict) {
      if (!req_valid) local_err |= kErrBadReq;
      if (req_valid) {
        paged_row_bound = (seq_lens != nullptr)
                              ? static_cast<int64_t>(__ldg(seq_lens + req))
                              : static_cast<int64_t>(max_blocks) * block_size;
      }
    }
  }

  int32_t* row_out = out_indices + row * static_cast<int64_t>(k_pad);
  constexpr int64_t kInt32Max64 = static_cast<int64_t>(std::numeric_limits<int32_t>::max());

#pragma unroll
  for (int i = 0; i < kCanonItems; ++i) {
    const int pos = tid + i * kCanonThreads;
    if (pos >= k_pad) continue;

    if (pos >= n_valid) {
      row_out[pos] = -1;
      continue;
    }

    const uint32_t u = smem.u.sorted[pos];
    const int32_t p = static_cast<int32_t>(u);
    if constexpr (kCheckStrict) {
      if (pos > 0 && smem.u.sorted[pos - 1] == u) {
        local_err |= kErrDuplicate;
      }
    }

    if constexpr (kMode == 0) {
      const int64_t g = static_cast<int64_t>(p) + seq_start;
      if constexpr (kCheckStrict) {
        if (max_kv_len >= 0 && g >= max_kv_len) local_err |= kErrOobIndex;
        if (g < 0 || g > kInt32Max64) local_err |= kErrSlotOob;
      }
      row_out[pos] = (g >= 0 && g <= kInt32Max64) ? static_cast<int32_t>(g) : -1;
    } else {
      int32_t out_slot = -1;
      if constexpr (kCheckStrict) {
        if (req_valid && static_cast<int64_t>(p) >= paged_row_bound) {
          local_err |= kErrOobIndex;
        }
      }
      if (req_valid) {
        const int32_t blk_idx = p / block_size;
        const int32_t blk_off = p % block_size;
        if (blk_idx < max_blocks) {
          const int32_t phys_blk = __ldg(block_table + req * bt_stride0 + blk_idx);
          if (phys_blk >= 0) {
            const int64_t slot64 = static_cast<int64_t>(phys_blk) * block_size + blk_off;
            if (slot64 >= 0 && slot64 < total_slots && slot64 <= kInt32Max64) {
              out_slot = static_cast<int32_t>(slot64);
            } else if constexpr (kCheckStrict) {
              local_err |= kErrSlotOob;
            }
          } else if constexpr (kCheckStrict) {
            local_err |= kErrNegBlock;
          }
        } else if constexpr (kCheckStrict) {
          local_err |= kErrBlockOob;
        }
      }
      row_out[pos] = out_slot;
    }
  }

  if constexpr (kCheckStrict) {
    if (local_err != 0 && error_flag != nullptr) {
      atomicOr(error_flag, local_err);
    }
  }
}

template <bool kVec16, bool kCheckStrict>
__global__ void __launch_bounds__(kCopyThreads) kimi_k31_dsa_gather_kv_kernel(
    const uint16_t* __restrict__ kv_cache,
    int64_t num_blocks,
    int32_t block_size,
    int64_t block_stride,
    int64_t row_stride,
    int32_t d_qk,
    const int32_t* __restrict__ block_table,
    int64_t bt_stride0,
    int32_t num_reqs,
    int32_t max_blocks,
    const int32_t* __restrict__ token_req,
    const int32_t* __restrict__ canonical_logical_ids,
    int32_t k_pad,
    int64_t total_rows,
    uint16_t* __restrict__ workspace,
    int32_t* __restrict__ compact_indices,
    int32_t* __restrict__ error_flag) {
  const int64_t out_row = static_cast<int64_t>(blockIdx.x) * kCopyWarps + (threadIdx.x >> 5);
  if (out_row >= total_rows) return;
  const int lane = static_cast<int>(threadIdx.x & 31);

  const int32_t p = __ldg(canonical_logical_ids + out_row);
  uint16_t* dst_row = workspace + out_row * static_cast<int64_t>(d_qk);

  if (p < 0) {
    if (lane == 0) compact_indices[out_row] = -1;
    if constexpr (kVec16) {
      uint4* dst4 = reinterpret_cast<uint4*>(dst_row);
      const int chunks = d_qk >> 3;
      const uint4 z = make_uint4(0U, 0U, 0U, 0U);
      for (int c = lane; c < chunks; c += 32) {
        dst4[c] = z;
      }
    } else {
      for (int d = lane; d < d_qk; d += 32) {
        dst_row[d] = 0U;
      }
    }
    return;
  }

  const int64_t q_idx = out_row / static_cast<int64_t>(k_pad);
  const int64_t req = static_cast<int64_t>(__ldg(token_req + q_idx));
  const int32_t blk_idx = p / block_size;
  const int32_t blk_off = p % block_size;

  bool ok = (req >= 0 && req < static_cast<int64_t>(num_reqs) && blk_idx >= 0 &&
             blk_idx < max_blocks);
  int64_t phys_blk = -1;
  if (ok) {
    phys_blk = static_cast<int64_t>(__ldg(block_table + req * bt_stride0 + blk_idx));
    ok = (phys_blk >= 0 && phys_blk < num_blocks);
  }

  if (!ok) {
    if (lane == 0) {
      compact_indices[out_row] = -1;
      if constexpr (kCheckStrict) {
        if (error_flag != nullptr) {
          int32_t err = 0;
          if (req < 0 || req >= static_cast<int64_t>(num_reqs)) {
            err |= kErrBadReq;
          } else if (blk_idx < 0 || blk_idx >= max_blocks) {
            err |= kErrBlockOob;
          } else if (phys_blk < 0) {
            err |= kErrNegBlock;
          } else {
            err |= kErrSlotOob;
          }
          atomicOr(error_flag, err);
        }
      }
    }
    if constexpr (kVec16) {
      uint4* dst4 = reinterpret_cast<uint4*>(dst_row);
      const int chunks = d_qk >> 3;
      const uint4 z = make_uint4(0U, 0U, 0U, 0U);
      for (int c = lane; c < chunks; c += 32) {
        dst4[c] = z;
      }
    } else {
      for (int d = lane; d < d_qk; d += 32) {
        dst_row[d] = 0U;
      }
    }
    return;
  }

  if (lane == 0) {
    compact_indices[out_row] = static_cast<int32_t>(out_row);
  }

  const uint16_t* src_row = kv_cache + phys_blk * block_stride +
                            static_cast<int64_t>(blk_off) * row_stride;
  if constexpr (kVec16) {
    const uint4* src4 = reinterpret_cast<const uint4*>(src_row);
    uint4* dst4 = reinterpret_cast<uint4*>(dst_row);
    const int chunks = d_qk >> 3;
    for (int c = lane; c < chunks; c += 32) {
      dst4[c] = __ldg(src4 + c);
    }
  } else {
    for (int d = lane; d < d_qk; d += 32) {
      dst_row[d] = __ldg(src_row + d);
    }
  }
}

template <bool kVec16, bool kZeroTail>
__global__ void __launch_bounds__(kCopyThreads) kimi_k31_dsa_pad_q_kernel(
    const uint16_t* __restrict__ q,
    int64_t q_stride0,
    int64_t q_stride1,
    int32_t num_heads,
    int32_t padded_heads,
    int32_t d_qk,
    int64_t total_work_rows,
    uint16_t* __restrict__ q_pad) {
  const int64_t work_row = static_cast<int64_t>(blockIdx.x) * kCopyWarps + (threadIdx.x >> 5);
  if (work_row >= total_work_rows) return;
  const int lane = static_cast<int>(threadIdx.x & 31);

  const int32_t row_heads = kZeroTail ? padded_heads : num_heads;
  const int64_t t = work_row / static_cast<int64_t>(row_heads);
  const int32_t h = static_cast<int32_t>(work_row - t * static_cast<int64_t>(row_heads));
  uint16_t* dst = q_pad + (t * static_cast<int64_t>(padded_heads) + h) * static_cast<int64_t>(d_qk);

  if (!kZeroTail || h < num_heads) {
    const uint16_t* src = q + t * q_stride0 + static_cast<int64_t>(h) * q_stride1;
    if constexpr (kVec16) {
      const uint4* src4 = reinterpret_cast<const uint4*>(src);
      uint4* dst4 = reinterpret_cast<uint4*>(dst);
      const int chunks = d_qk >> 3;
#pragma unroll 4
      for (int c = lane; c < chunks; c += 32) {
        dst4[c] = __ldg(src4 + c);
      }
    } else {
      for (int d = lane; d < d_qk; d += 32) {
        dst[d] = __ldg(src + d);
      }
    }
  } else {
    if constexpr (kVec16) {
      uint4* dst4 = reinterpret_cast<uint4*>(dst);
      const int chunks = d_qk >> 3;
      const uint4 z = make_uint4(0U, 0U, 0U, 0U);
#pragma unroll 4
      for (int c = lane; c < chunks; c += 32) {
        dst4[c] = z;
      }
    } else {
      for (int d = lane; d < d_qk; d += 32) {
        dst[d] = 0U;
      }
    }
  }
}

}  // namespace

void kimi_k31_dsa_canonicalize_indices(
    torch::Tensor indices,
    std::optional<torch::Tensor> seq_starts,
    int64_t max_kv_len,
    std::optional<torch::Tensor> block_table,
    std::optional<torch::Tensor> token_req,
    std::optional<torch::Tensor> seq_lens,
    int64_t block_size,
    int64_t total_slots,
    torch::Tensor out_indices,
    torch::Tensor out_lengths,
    std::optional<torch::Tensor> error_flag) {
  TORCH_CHECK(indices.is_cuda() && indices.scalar_type() == torch::kInt32 && indices.dim() == 2 &&
                  indices.stride(1) == 1,
              "kimi_k31_dsa_canonicalize_indices: indices must be CUDA int32 [T_q, K] with unit "
              "last stride");
  const int64_t t_q = indices.size(0);
  const int64_t k_width = indices.size(1);
  TORCH_CHECK(k_width > 0 && k_width <= kMaxTopK,
              "kimi_k31_dsa_canonicalize_indices: K must be in (0, 2048], got ", k_width);

  TORCH_CHECK(out_indices.is_cuda() && out_indices.scalar_type() == torch::kInt32 &&
                  out_indices.dim() == 3 && out_indices.size(0) == t_q &&
                  out_indices.size(1) == 1 && out_indices.is_contiguous(),
              "kimi_k31_dsa_canonicalize_indices: out_indices must be contiguous CUDA int32 "
              "[T_q, 1, K_pad]");
  const int64_t k_pad = out_indices.size(2);
  TORCH_CHECK(k_pad >= k_width && k_pad <= kMaxTopK && (k_pad % 128 == 0),
              "kimi_k31_dsa_canonicalize_indices: K_pad must be a multiple of 128 in [K, 2048]");
  TORCH_CHECK(out_lengths.is_cuda() && out_lengths.scalar_type() == torch::kInt32 &&
                  out_lengths.dim() == 1 && out_lengths.size(0) == t_q &&
                  out_lengths.is_contiguous(),
              "kimi_k31_dsa_canonicalize_indices: out_lengths must be contiguous CUDA int32 [T_q]");

  const bool paged = block_table.has_value();
  if (paged) {
    TORCH_CHECK(!seq_starts.has_value(),
                "kimi_k31_dsa_canonicalize_indices: seq_starts cannot be combined with paged mode");
    TORCH_CHECK(token_req.has_value(),
                "kimi_k31_dsa_canonicalize_indices: paged mode requires token_req");
    TORCH_CHECK(block_table->is_cuda() && block_table->scalar_type() == torch::kInt32 &&
                    block_table->dim() == 2 && block_table->stride(1) == 1,
                "kimi_k31_dsa_canonicalize_indices: block_table must be CUDA int32 [R, max_blocks]");
    TORCH_CHECK(token_req->is_cuda() && token_req->scalar_type() == torch::kInt32 &&
                    token_req->dim() == 1 && token_req->size(0) == t_q &&
                    token_req->is_contiguous(),
                "kimi_k31_dsa_canonicalize_indices: token_req must be contiguous CUDA int32 [T_q]");
    TORCH_CHECK(block_size > 0 && block_size <= std::numeric_limits<int32_t>::max() &&
                    total_slots > 0,
                "kimi_k31_dsa_canonicalize_indices: block_size (int32) and total_slots must be "
                "positive");
    TORCH_CHECK(block_table->size(0) <= std::numeric_limits<int32_t>::max() &&
                    block_table->size(1) <= std::numeric_limits<int32_t>::max(),
                "kimi_k31_dsa_canonicalize_indices: block_table dimensions exceed int32 max");
    if (seq_lens.has_value()) {
      TORCH_CHECK(seq_lens->is_cuda() && seq_lens->scalar_type() == torch::kInt32 &&
                      seq_lens->dim() == 1 && seq_lens->size(0) == block_table->size(0) &&
                      seq_lens->is_contiguous(),
                  "kimi_k31_dsa_canonicalize_indices: seq_lens must be contiguous CUDA int32 [R]");
    }
  } else if (seq_starts.has_value()) {
    TORCH_CHECK(seq_starts->is_cuda() && seq_starts->scalar_type() == torch::kInt32 &&
                    seq_starts->dim() == 1 && seq_starts->size(0) == t_q &&
                    seq_starts->is_contiguous(),
                "kimi_k31_dsa_canonicalize_indices: seq_starts must be contiguous CUDA int32 [T_q]");
  }

  int32_t* err_ptr = nullptr;
  if (error_flag.has_value()) {
    TORCH_CHECK(error_flag->is_cuda() && error_flag->scalar_type() == torch::kInt32 &&
                    error_flag->numel() == 1 && error_flag->is_contiguous(),
                "kimi_k31_dsa_canonicalize_indices: error_flag must be CUDA int32 [1]");
    err_ptr = error_flag->data_ptr<int32_t>();
  }

  if (t_q == 0) return;

  const c10::cuda::CUDAGuard guard(indices.device());
  auto stream = at::cuda::getCurrentCUDAStream();
  const auto grid = dim3(static_cast<unsigned int>(t_q));
  const auto block = dim3(kCanonThreads);

  const int32_t* seq_starts_ptr = seq_starts.has_value() ? seq_starts->data_ptr<int32_t>() : nullptr;
  const int32_t* bt_ptr = paged ? block_table->data_ptr<int32_t>() : nullptr;
  const int64_t bt_stride0 = paged ? block_table->stride(0) : 0;
  const int32_t num_reqs = paged ? static_cast<int32_t>(block_table->size(0)) : 0;
  const int32_t max_blocks = paged ? static_cast<int32_t>(block_table->size(1)) : 0;
  const int32_t* req_ptr = paged ? token_req->data_ptr<int32_t>() : nullptr;
  const int32_t* lens_ptr =
      (paged && seq_lens.has_value()) ? seq_lens->data_ptr<int32_t>() : nullptr;

  auto launch = [&](auto check_tag, auto mode_tag) {
    constexpr bool kStrict = decltype(check_tag)::value;
    constexpr int kM = decltype(mode_tag)::value;
    kimi_k31_dsa_canonicalize_indices_kernel<kStrict, kM><<<grid, block, 0, stream>>>(
        indices.data_ptr<int32_t>(),
        indices.stride(0),
        static_cast<int32_t>(k_width),
        static_cast<int32_t>(k_pad),
        seq_starts_ptr,
        max_kv_len,
        bt_ptr,
        bt_stride0,
        num_reqs,
        max_blocks,
        static_cast<int32_t>(block_size),
        total_slots,
        req_ptr,
        lens_ptr,
        out_indices.data_ptr<int32_t>(),
        out_lengths.data_ptr<int32_t>(),
        err_ptr);
  };

  if (err_ptr != nullptr) {
    if (paged) {
      launch(std::true_type{}, std::integral_constant<int, 1>{});
    } else {
      launch(std::true_type{}, std::integral_constant<int, 0>{});
    }
  } else {
    if (paged) {
      launch(std::false_type{}, std::integral_constant<int, 1>{});
    } else {
      launch(std::false_type{}, std::integral_constant<int, 0>{});
    }
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void kimi_k31_dsa_gather_kv(
    torch::Tensor kv_cache,
    torch::Tensor block_table,
    torch::Tensor token_req,
    torch::Tensor canonical_logical_ids,
    torch::Tensor workspace,
    torch::Tensor compact_indices,
    std::optional<torch::Tensor> error_flag) {
  TORCH_CHECK(kv_cache.is_cuda() && kv_cache.scalar_type() == torch::kBFloat16 &&
                  kv_cache.dim() == 4 && kv_cache.size(2) == 1 && kv_cache.stride(3) == 1,
              "kimi_k31_dsa_gather_kv: kv_cache must be CUDA BF16 [num_blocks, block_size, 1, D]");
  const int64_t num_blocks = kv_cache.size(0);
  const int64_t block_size = kv_cache.size(1);
  const int64_t d_qk = kv_cache.size(3);
  TORCH_CHECK(num_blocks > 0 && block_size > 0 &&
                  block_size <= std::numeric_limits<int32_t>::max() && d_qk > 0 &&
                  d_qk <= std::numeric_limits<int32_t>::max(),
              "kimi_k31_dsa_gather_kv: kv_cache dimensions must be positive int32");
  TORCH_CHECK(kv_cache.stride(0) >= 0 && kv_cache.stride(1) >= 0,
              "kimi_k31_dsa_gather_kv: kv_cache strides must be non-negative");

  TORCH_CHECK(block_table.is_cuda() && block_table.scalar_type() == torch::kInt32 &&
                  block_table.dim() == 2 && block_table.stride(1) == 1,
              "kimi_k31_dsa_gather_kv: block_table must be CUDA int32 [R, max_blocks]");
  TORCH_CHECK(canonical_logical_ids.is_cuda() &&
                  canonical_logical_ids.scalar_type() == torch::kInt32 &&
                  canonical_logical_ids.dim() == 3 && canonical_logical_ids.size(1) == 1 &&
                  canonical_logical_ids.is_contiguous(),
              "kimi_k31_dsa_gather_kv: canonical_logical_ids must be contiguous CUDA int32 "
              "[T_q, 1, K_pad]");
  const int64_t t_q = canonical_logical_ids.size(0);
  const int64_t k_pad = canonical_logical_ids.size(2);
  TORCH_CHECK(token_req.is_cuda() && token_req.scalar_type() == torch::kInt32 &&
                  token_req.dim() == 1 && token_req.size(0) == t_q && token_req.is_contiguous(),
              "kimi_k31_dsa_gather_kv: token_req must be contiguous CUDA int32 [T_q]");

  const int64_t total_rows = t_q * k_pad;
  TORCH_CHECK(total_rows <= static_cast<int64_t>(std::numeric_limits<int32_t>::max()),
              "kimi_k31_dsa_gather_kv: workspace rows exceed int32 max");
  TORCH_CHECK(workspace.is_cuda() && workspace.scalar_type() == torch::kBFloat16 &&
                  workspace.dim() == 3 && workspace.size(0) == total_rows &&
                  workspace.size(1) == 1 && workspace.size(2) == d_qk &&
                  workspace.is_contiguous(),
              "kimi_k31_dsa_gather_kv: workspace must be contiguous CUDA BF16 [T_q*K_pad, 1, D]");
  TORCH_CHECK(compact_indices.is_cuda() && compact_indices.scalar_type() == torch::kInt32 &&
                  compact_indices.dim() == 3 && compact_indices.size(0) == t_q &&
                  compact_indices.size(1) == 1 && compact_indices.size(2) == k_pad &&
                  compact_indices.is_contiguous(),
              "kimi_k31_dsa_gather_kv: compact_indices must be contiguous CUDA int32 "
              "[T_q, 1, K_pad]");

  int32_t* err_ptr = nullptr;
  if (error_flag.has_value()) {
    TORCH_CHECK(error_flag->is_cuda() && error_flag->scalar_type() == torch::kInt32 &&
                    error_flag->numel() == 1 && error_flag->is_contiguous(),
                "kimi_k31_dsa_gather_kv: error_flag must be CUDA int32 [1]");
    err_ptr = error_flag->data_ptr<int32_t>();
  }

  if (total_rows == 0) return;

  const c10::cuda::CUDAGuard guard(kv_cache.device());
  auto stream = at::cuda::getCurrentCUDAStream();
  const int64_t block_stride = kv_cache.stride(0);
  const int64_t row_stride = kv_cache.stride(1);
  const bool vec16 = (d_qk % 8 == 0) && (num_blocks == 1 || block_stride % 8 == 0) &&
                     (block_size == 1 || row_stride % 8 == 0) &&
                     (reinterpret_cast<uintptr_t>(kv_cache.data_ptr()) % 16 == 0) &&
                     (reinterpret_cast<uintptr_t>(workspace.data_ptr()) % 16 == 0);

  const auto grid = dim3(static_cast<unsigned int>((total_rows + kCopyWarps - 1) / kCopyWarps));
  const auto block = dim3(kCopyThreads);

  auto launch = [&](auto vec_tag, auto strict_tag) {
    constexpr bool kV = decltype(vec_tag)::value;
    constexpr bool kS = decltype(strict_tag)::value;
    kimi_k31_dsa_gather_kv_kernel<kV, kS><<<grid, block, 0, stream>>>(
        reinterpret_cast<const uint16_t*>(kv_cache.data_ptr()),
        num_blocks,
        static_cast<int32_t>(block_size),
        block_stride,
        row_stride,
        static_cast<int32_t>(d_qk),
        block_table.data_ptr<int32_t>(),
        block_table.stride(0),
        static_cast<int32_t>(block_table.size(0)),
        static_cast<int32_t>(block_table.size(1)),
        token_req.data_ptr<int32_t>(),
        canonical_logical_ids.data_ptr<int32_t>(),
        static_cast<int32_t>(k_pad),
        total_rows,
        reinterpret_cast<uint16_t*>(workspace.data_ptr()),
        compact_indices.data_ptr<int32_t>(),
        err_ptr);
  };

  if (vec16) {
    if (err_ptr != nullptr) {
      launch(std::true_type{}, std::true_type{});
    } else {
      launch(std::true_type{}, std::false_type{});
    }
  } else {
    if (err_ptr != nullptr) {
      launch(std::false_type{}, std::true_type{});
    } else {
      launch(std::false_type{}, std::false_type{});
    }
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void kimi_k31_dsa_pad_q(torch::Tensor q, torch::Tensor q_pad, bool zero_tail) {
  TORCH_CHECK(q.is_cuda() && q.scalar_type() == torch::kBFloat16 && q.dim() == 3 &&
                  q.stride(0) >= 0 && q.stride(1) >= 0 && q.stride(2) == 1,
              "kimi_k31_dsa_pad_q: q must be CUDA BF16 [T_q, H, D] with non-negative strides and "
              "unit last stride");
  TORCH_CHECK(q_pad.is_cuda() && q_pad.scalar_type() == torch::kBFloat16 && q_pad.dim() == 3 &&
                  q_pad.is_contiguous(),
              "kimi_k31_dsa_pad_q: q_pad must be contiguous CUDA BF16 [T_q, H_pad, D]");
  const int64_t t_q = q.size(0);
  const int64_t num_heads = q.size(1);
  const int64_t d_qk = q.size(2);
  const int64_t padded_heads = q_pad.size(1);
  TORCH_CHECK(q_pad.size(0) == t_q && q_pad.size(2) == d_qk && padded_heads >= num_heads,
              "kimi_k31_dsa_pad_q: shape mismatch between q and q_pad");

  const int64_t total_rows = t_q * (zero_tail ? padded_heads : num_heads);
  if (total_rows == 0) return;

  const c10::cuda::CUDAGuard guard(q.device());
  auto stream = at::cuda::getCurrentCUDAStream();
  const bool vec16 = (d_qk % 8 == 0) && (t_q == 1 || q.stride(0) % 8 == 0) &&
                     (num_heads == 1 || q.stride(1) % 8 == 0) &&
                     (reinterpret_cast<uintptr_t>(q.data_ptr()) % 16 == 0) &&
                     (reinterpret_cast<uintptr_t>(q_pad.data_ptr()) % 16 == 0);
  const auto grid = dim3(static_cast<unsigned int>((total_rows + kCopyWarps - 1) / kCopyWarps));
  const auto block = dim3(kCopyThreads);

  auto launch = [&](auto vec_tag, auto zero_tag) {
    constexpr bool kV = decltype(vec_tag)::value;
    constexpr bool kZ = decltype(zero_tag)::value;
    kimi_k31_dsa_pad_q_kernel<kV, kZ><<<grid, block, 0, stream>>>(
        reinterpret_cast<const uint16_t*>(q.data_ptr()),
        q.stride(0),
        q.stride(1),
        static_cast<int32_t>(num_heads),
        static_cast<int32_t>(padded_heads),
        static_cast<int32_t>(d_qk),
        total_rows,
        reinterpret_cast<uint16_t*>(q_pad.data_ptr()));
  };

  if (vec16) {
    if (zero_tail) {
      launch(std::true_type{}, std::true_type{});
    } else {
      launch(std::true_type{}, std::false_type{});
    }
  } else {
    if (zero_tail) {
      launch(std::false_type{}, std::true_type{});
    } else {
      launch(std::false_type{}, std::false_type{});
    }
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
