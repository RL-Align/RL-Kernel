// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 RL-Kernel Contributors
//
// Kimi-K3.1 hybrid state cache CUDA kernels (RFC #924 item 19).
//
// SM90 / H20 bandwidth-optimized bit-exact scatter and gather kernels:
//   - 69 KDA layers: fused single-launch 2D-grid kernel saturates all SMs
//     even at B=1 (2 MB recurrent state + conv state split across 128-bit
//     vectorized uint4 chunks with 4x software-pipelined unrolling).
//   - 24 Gated DSA layers: 128-bit vectorized coalesced paged scatter/gather
//     for latent KV [P, B, D_kv] + FP8 index keys [P, B, H_idx, D_idx] +
//     scales [P, B, H_idx], with 2D-grid SM saturation for small token counts.
//
// Pure byte movement with zero floating-point arithmetic: 100% bit-identical
// across prefill, chunked prefill, decode handoff, and prefix cache hit/miss.

#include <torch/extension.h>

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>

#include <algorithm>
#include <cstdint>

namespace {

constexpr int kKdaThreads = 256;
constexpr int kDsaThreads = 128;

__device__ __forceinline__ void copy_slice_bytes(
    const uint8_t* __restrict__ src,
    uint8_t* __restrict__ dst,
    int64_t nbytes,
    int64_t tid_global,
    int64_t total_threads) {
  const bool aligned16 =
      ((reinterpret_cast<uintptr_t>(src) & 15ULL) == 0ULL) &&
      ((reinterpret_cast<uintptr_t>(dst) & 15ULL) == 0ULL);
  if (aligned16) {
    const int64_t nvec = nbytes >> 4;
    const uint4* s16 = reinterpret_cast<const uint4*>(src);
    uint4* d16 = reinterpret_cast<uint4*>(dst);
    int64_t i = tid_global;
    const int64_t step4 = total_threads * 4;
    for (; i + total_threads * 3 < nvec; i += step4) {
      const uint4 v0 = __ldg(s16 + i);
      const uint4 v1 = __ldg(s16 + i + total_threads);
      const uint4 v2 = __ldg(s16 + i + total_threads * 2);
      const uint4 v3 = __ldg(s16 + i + total_threads * 3);
      d16[i] = v0;
      d16[i + total_threads] = v1;
      d16[i + total_threads * 2] = v2;
      d16[i + total_threads * 3] = v3;
    }
    for (; i < nvec; i += total_threads) {
      d16[i] = __ldg(s16 + i);
    }
    const int64_t tail_off = nvec << 4;
    for (int64_t b = tail_off + tid_global; b < nbytes; b += total_threads) {
      dst[b] = src[b];
    }
  } else {
    for (int64_t b = tid_global; b < nbytes; b += total_threads) {
      dst[b] = src[b];
    }
  }
}

__device__ __forceinline__ void zero_slice_bytes(
    uint8_t* __restrict__ dst,
    int64_t nbytes,
    int64_t tid_global,
    int64_t total_threads) {
  if ((reinterpret_cast<uintptr_t>(dst) & 15ULL) == 0ULL) {
    const int64_t nvec = nbytes >> 4;
    uint4* d16 = reinterpret_cast<uint4*>(dst);
    const uint4 z = make_uint4(0U, 0U, 0U, 0U);
    for (int64_t i = tid_global; i < nvec; i += total_threads) {
      d16[i] = z;
    }
    const int64_t tail_off = nvec << 4;
    for (int64_t b = tail_off + tid_global; b < nbytes; b += total_threads) {
      dst[b] = 0;
    }
  } else {
    for (int64_t b = tid_global; b < nbytes; b += total_threads) {
      dst[b] = 0;
    }
  }
}

// Fused KDA scatter: grid = (blocks_per_item, B)
__global__ void __launch_bounds__(kKdaThreads) k31_kda_fused_scatter_kernel(
    const uint8_t* __restrict__ src_rec,
    const uint8_t* __restrict__ src_conv,
    uint8_t* __restrict__ pool_rec,
    uint8_t* __restrict__ pool_conv,
    const int64_t* __restrict__ slots,
    int64_t max_slots,
    int64_t rec_bytes,
    int64_t conv_bytes) {
  const int64_t item = static_cast<int64_t>(blockIdx.x);
  const int64_t slot = slots[item];
  if (slot < 0 || slot >= max_slots) {
    return;
  }
  const int64_t tid = static_cast<int64_t>(blockIdx.y) * kKdaThreads + threadIdx.x;
  const int64_t stride = static_cast<int64_t>(gridDim.y) * kKdaThreads;

  copy_slice_bytes(
      src_rec + item * rec_bytes,
      pool_rec + slot * rec_bytes,
      rec_bytes,
      tid,
      stride);
  copy_slice_bytes(
      src_conv + item * conv_bytes,
      pool_conv + slot * conv_bytes,
      conv_bytes,
      tid,
      stride);
}

// Fused KDA gather: grid = (blocks_per_item, B)
__global__ void __launch_bounds__(kKdaThreads) k31_kda_fused_gather_kernel(
    const uint8_t* __restrict__ pool_rec,
    const uint8_t* __restrict__ pool_conv,
    uint8_t* __restrict__ dst_rec,
    uint8_t* __restrict__ dst_conv,
    const int64_t* __restrict__ slots,
    int64_t max_slots,
    int64_t rec_bytes,
    int64_t conv_bytes) {
  const int64_t item = static_cast<int64_t>(blockIdx.x);
  const int64_t slot = slots[item];
  const int64_t tid = static_cast<int64_t>(blockIdx.y) * kKdaThreads + threadIdx.x;
  const int64_t stride = static_cast<int64_t>(gridDim.y) * kKdaThreads;

  uint8_t* out_rec = dst_rec + item * rec_bytes;
  uint8_t* out_conv = dst_conv + item * conv_bytes;
  if (slot < 0 || slot >= max_slots) {
    zero_slice_bytes(out_rec, rec_bytes, tid, stride);
    zero_slice_bytes(out_conv, conv_bytes, tid, stride);
    return;
  }
  copy_slice_bytes(pool_rec + slot * rec_bytes, out_rec, rec_bytes, tid, stride);
  copy_slice_bytes(pool_conv + slot * conv_bytes, out_conv, conv_bytes, tid, stride);
}

// DSA paged scatter: unified 128-bit vector stream across (kv, idx_k, idx_s) so 100% of threads stay active.
__global__ void __launch_bounds__(kDsaThreads) k31_dsa_paged_scatter_kernel(
    const uint8_t* __restrict__ src_kv,
    const uint8_t* __restrict__ src_idx_k,
    const uint8_t* __restrict__ src_idx_s,
    uint8_t* __restrict__ paged_kv,
    uint8_t* __restrict__ paged_idx_k,
    uint8_t* __restrict__ paged_idx_s,
    const int64_t* __restrict__ slots,
    int64_t max_slots,
    int64_t kv_row_bytes,
    int64_t idx_k_row_bytes,
    int64_t idx_s_row_bytes) {
  const int64_t tok = static_cast<int64_t>(blockIdx.x);
  const int64_t slot = slots[tok];
  if (slot < 0 || slot >= max_slots) {
    return;
  }
  const int64_t tid = static_cast<int64_t>(blockIdx.y) * kDsaThreads + threadIdx.x;
  const int64_t stride = static_cast<int64_t>(gridDim.y) * kDsaThreads;

  const uint8_t* skv = src_kv + tok * kv_row_bytes;
  uint8_t* dkv = paged_kv + slot * kv_row_bytes;
  const uint8_t* sik = src_idx_k + tok * idx_k_row_bytes;
  uint8_t* dik = paged_idx_k + slot * idx_k_row_bytes;
  const uint8_t* sis = src_idx_s + tok * idx_s_row_bytes;
  uint8_t* dis = paged_idx_s + slot * idx_s_row_bytes;

  const bool all_aligned16 =
      ((kv_row_bytes & 15) == 0) && ((idx_k_row_bytes & 15) == 0) &&
      ((idx_s_row_bytes & 15) == 0) &&
      ((reinterpret_cast<uintptr_t>(skv) & 15ULL) == 0ULL) &&
      ((reinterpret_cast<uintptr_t>(dkv) & 15ULL) == 0ULL) &&
      ((reinterpret_cast<uintptr_t>(sik) & 15ULL) == 0ULL) &&
      ((reinterpret_cast<uintptr_t>(dik) & 15ULL) == 0ULL) &&
      ((reinterpret_cast<uintptr_t>(sis) & 15ULL) == 0ULL) &&
      ((reinterpret_cast<uintptr_t>(dis) & 15ULL) == 0ULL);

  if (all_aligned16) {
    const int64_t n_kv = kv_row_bytes >> 4;
    const int64_t n_ik = idx_k_row_bytes >> 4;
    const int64_t n_is = idx_s_row_bytes >> 4;
    const int64_t total_v = n_kv + n_ik + n_is;
    const uint4* skv16 = reinterpret_cast<const uint4*>(skv);
    uint4* dkv16 = reinterpret_cast<uint4*>(dkv);
    const uint4* sik16 = reinterpret_cast<const uint4*>(sik);
    uint4* dik16 = reinterpret_cast<uint4*>(dik);
    const uint4* sis16 = reinterpret_cast<const uint4*>(sis);
    uint4* dis16 = reinterpret_cast<uint4*>(dis);
    for (int64_t v = tid; v < total_v; v += stride) {
      if (v < n_kv) {
        dkv16[v] = __ldg(skv16 + v);
      } else if (v < n_kv + n_ik) {
        const int64_t j = v - n_kv;
        dik16[j] = __ldg(sik16 + j);
      } else {
        const int64_t j = v - n_kv - n_ik;
        dis16[j] = __ldg(sis16 + j);
      }
    }
  } else {
    copy_slice_bytes(skv, dkv, kv_row_bytes, tid, stride);
    copy_slice_bytes(sik, dik, idx_k_row_bytes, tid, stride);
    copy_slice_bytes(sis, dis, idx_s_row_bytes, tid, stride);
  }
}

// DSA paged gather: unified 128-bit vector stream across (kv, idx_k, idx_s).
__global__ void __launch_bounds__(kDsaThreads) k31_dsa_paged_gather_kernel(
    const uint8_t* __restrict__ paged_kv,
    const uint8_t* __restrict__ paged_idx_k,
    const uint8_t* __restrict__ paged_idx_s,
    uint8_t* __restrict__ dst_kv,
    uint8_t* __restrict__ dst_idx_k,
    uint8_t* __restrict__ dst_idx_s,
    const int64_t* __restrict__ slots,
    int64_t max_slots,
    int64_t kv_row_bytes,
    int64_t idx_k_row_bytes,
    int64_t idx_s_row_bytes) {
  const int64_t tok = static_cast<int64_t>(blockIdx.x);
  const int64_t slot = slots[tok];
  const int64_t tid = static_cast<int64_t>(blockIdx.y) * kDsaThreads + threadIdx.x;
  const int64_t stride = static_cast<int64_t>(gridDim.y) * kDsaThreads;

  uint8_t* o_kv = dst_kv + tok * kv_row_bytes;
  uint8_t* o_ik = dst_idx_k + tok * idx_k_row_bytes;
  uint8_t* o_is = dst_idx_s + tok * idx_s_row_bytes;
  if (slot < 0 || slot >= max_slots) {
    zero_slice_bytes(o_kv, kv_row_bytes, tid, stride);
    zero_slice_bytes(o_ik, idx_k_row_bytes, tid, stride);
    zero_slice_bytes(o_is, idx_s_row_bytes, tid, stride);
    return;
  }

  const uint8_t* pkv = paged_kv + slot * kv_row_bytes;
  const uint8_t* pik = paged_idx_k + slot * idx_k_row_bytes;
  const uint8_t* pis = paged_idx_s + slot * idx_s_row_bytes;

  const bool all_aligned16 =
      ((kv_row_bytes & 15) == 0) && ((idx_k_row_bytes & 15) == 0) &&
      ((idx_s_row_bytes & 15) == 0) &&
      ((reinterpret_cast<uintptr_t>(pkv) & 15ULL) == 0ULL) &&
      ((reinterpret_cast<uintptr_t>(o_kv) & 15ULL) == 0ULL) &&
      ((reinterpret_cast<uintptr_t>(pik) & 15ULL) == 0ULL) &&
      ((reinterpret_cast<uintptr_t>(o_ik) & 15ULL) == 0ULL) &&
      ((reinterpret_cast<uintptr_t>(pis) & 15ULL) == 0ULL) &&
      ((reinterpret_cast<uintptr_t>(o_is) & 15ULL) == 0ULL);

  if (all_aligned16) {
    const int64_t n_kv = kv_row_bytes >> 4;
    const int64_t n_ik = idx_k_row_bytes >> 4;
    const int64_t n_is = idx_s_row_bytes >> 4;
    const int64_t total_v = n_kv + n_ik + n_is;
    const uint4* pkv16 = reinterpret_cast<const uint4*>(pkv);
    uint4* okv16 = reinterpret_cast<uint4*>(o_kv);
    const uint4* pik16 = reinterpret_cast<const uint4*>(pik);
    uint4* oik16 = reinterpret_cast<uint4*>(o_ik);
    const uint4* pis16 = reinterpret_cast<const uint4*>(pis);
    uint4* ois16 = reinterpret_cast<uint4*>(o_is);
    for (int64_t v = tid; v < total_v; v += stride) {
      if (v < n_kv) {
        okv16[v] = __ldg(pkv16 + v);
      } else if (v < n_kv + n_ik) {
        const int64_t j = v - n_kv;
        oik16[j] = __ldg(pik16 + j);
      } else {
        const int64_t j = v - n_kv - n_ik;
        ois16[j] = __ldg(pis16 + j);
      }
    }
  } else {
    copy_slice_bytes(pkv, o_kv, kv_row_bytes, tid, stride);
    copy_slice_bytes(pik, o_ik, idx_k_row_bytes, tid, stride);
    copy_slice_bytes(pis, o_is, idx_s_row_bytes, tid, stride);
  }
}

inline unsigned int choose_blocks_per_item(int64_t num_items, int64_t max_bytes, int threads) {
  // Aim for >= 312 active blocks (4 blocks/SM on 78-SM H20) without exceeding work per item.
  const int64_t max_useful = std::max<int64_t>(1, (max_bytes + threads * 16 - 1) / (threads * 16));
  const int64_t target_per_item = std::max<int64_t>(1, (512 + num_items - 1) / num_items);
  return static_cast<unsigned int>(std::min<int64_t>(max_useful, std::min<int64_t>(target_per_item, 128)));
}

void check_cuda_contiguous(const torch::Tensor& t, const char* name) {
  TORCH_CHECK(t.is_cuda(), name, " must be a CUDA tensor");
  TORCH_CHECK(t.is_contiguous(), name, " must be contiguous");
}

}  // namespace

void k31_kda_state_scatter_cuda(
    torch::Tensor src_recurrent,
    torch::Tensor src_conv,
    torch::Tensor pool_recurrent,
    torch::Tensor pool_conv,
    torch::Tensor slots) {
  check_cuda_contiguous(src_recurrent, "src_recurrent");
  check_cuda_contiguous(src_conv, "src_conv");
  check_cuda_contiguous(pool_recurrent, "pool_recurrent");
  check_cuda_contiguous(pool_conv, "pool_conv");
  check_cuda_contiguous(slots, "slots");
  TORCH_CHECK(src_conv.device() == src_recurrent.device() &&
              pool_recurrent.device() == src_recurrent.device() &&
              pool_conv.device() == src_recurrent.device() &&
              slots.device() == src_recurrent.device(),
              "cache tensors must share a device");
  TORCH_CHECK(slots.dim() == 1 && slots.scalar_type() == torch::kInt64,
              "slots must be 1D int64");
  TORCH_CHECK(src_recurrent.scalar_type() == pool_recurrent.scalar_type(),
              "recurrent dtype mismatch");
  TORCH_CHECK(src_conv.scalar_type() == pool_conv.scalar_type(), "conv dtype mismatch");

  const int64_t b = slots.size(0);
  TORCH_CHECK(src_recurrent.size(0) == b && src_conv.size(0) == b,
              "batch size must match slots length");
  const int64_t max_slots = pool_recurrent.size(0);
  TORCH_CHECK(max_slots > 0, "cache capacity must be positive");
  TORCH_CHECK(pool_conv.size(0) == max_slots, "pool slot capacities must match");
  if (b == 0) {
    return;
  }

  const int64_t rec_item_bytes =
      (src_recurrent.numel() / b) * static_cast<int64_t>(src_recurrent.element_size());
  const int64_t conv_item_bytes =
      (src_conv.numel() / b) * static_cast<int64_t>(src_conv.element_size());
  TORCH_CHECK(rec_item_bytes ==
                  (pool_recurrent.numel() / max_slots) *
                      static_cast<int64_t>(pool_recurrent.element_size()),
              "recurrent state item shape mismatch");
  TORCH_CHECK(conv_item_bytes ==
                  (pool_conv.numel() / max_slots) *
                      static_cast<int64_t>(pool_conv.element_size()),
              "conv state item shape mismatch");

  c10::cuda::CUDAGuard guard(pool_recurrent.device());
  auto stream = at::cuda::getCurrentCUDAStream();
  const unsigned int bx =
      choose_blocks_per_item(b, std::max(rec_item_bytes, conv_item_bytes), kKdaThreads);
  const dim3 grid(static_cast<unsigned int>(b), bx, 1);
  k31_kda_fused_scatter_kernel<<<grid, kKdaThreads, 0, stream>>>(
      reinterpret_cast<const uint8_t*>(src_recurrent.data_ptr()),
      reinterpret_cast<const uint8_t*>(src_conv.data_ptr()),
      reinterpret_cast<uint8_t*>(pool_recurrent.data_ptr()),
      reinterpret_cast<uint8_t*>(pool_conv.data_ptr()),
      slots.data_ptr<int64_t>(),
      max_slots,
      rec_item_bytes,
      conv_item_bytes);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void k31_kda_state_gather_cuda(
    torch::Tensor pool_recurrent,
    torch::Tensor pool_conv,
    torch::Tensor slots,
    torch::Tensor out_recurrent,
    torch::Tensor out_conv) {
  check_cuda_contiguous(pool_recurrent, "pool_recurrent");
  check_cuda_contiguous(pool_conv, "pool_conv");
  check_cuda_contiguous(slots, "slots");
  check_cuda_contiguous(out_recurrent, "out_recurrent");
  check_cuda_contiguous(out_conv, "out_conv");
  TORCH_CHECK(pool_conv.device() == pool_recurrent.device() &&
              slots.device() == pool_recurrent.device() &&
              out_recurrent.device() == pool_recurrent.device() &&
              out_conv.device() == pool_recurrent.device(),
              "cache tensors must share a device");
  TORCH_CHECK(slots.dim() == 1 && slots.scalar_type() == torch::kInt64,
              "slots must be 1D int64");
  TORCH_CHECK(out_recurrent.scalar_type() == pool_recurrent.scalar_type(),
              "recurrent dtype mismatch");
  TORCH_CHECK(out_conv.scalar_type() == pool_conv.scalar_type(), "conv dtype mismatch");

  const int64_t b = slots.size(0);
  TORCH_CHECK(out_recurrent.size(0) == b && out_conv.size(0) == b,
              "output batch size must match slots length");
  const int64_t max_slots = pool_recurrent.size(0);
  TORCH_CHECK(max_slots > 0, "cache capacity must be positive");
  TORCH_CHECK(pool_conv.size(0) == max_slots, "pool slot capacities must match");
  if (b == 0) {
    return;
  }

  const int64_t rec_item_bytes =
      (out_recurrent.numel() / b) * static_cast<int64_t>(out_recurrent.element_size());
  const int64_t conv_item_bytes =
      (out_conv.numel() / b) * static_cast<int64_t>(out_conv.element_size());
  TORCH_CHECK(rec_item_bytes ==
                  (pool_recurrent.numel() / max_slots) *
                      static_cast<int64_t>(pool_recurrent.element_size()),
              "recurrent state item shape mismatch");
  TORCH_CHECK(conv_item_bytes ==
                  (pool_conv.numel() / max_slots) *
                      static_cast<int64_t>(pool_conv.element_size()),
              "conv state item shape mismatch");

  c10::cuda::CUDAGuard guard(pool_recurrent.device());
  auto stream = at::cuda::getCurrentCUDAStream();
  const unsigned int bx =
      choose_blocks_per_item(b, std::max(rec_item_bytes, conv_item_bytes), kKdaThreads);
  const dim3 grid(static_cast<unsigned int>(b), bx, 1);
  k31_kda_fused_gather_kernel<<<grid, kKdaThreads, 0, stream>>>(
      reinterpret_cast<const uint8_t*>(pool_recurrent.data_ptr()),
      reinterpret_cast<const uint8_t*>(pool_conv.data_ptr()),
      reinterpret_cast<uint8_t*>(out_recurrent.data_ptr()),
      reinterpret_cast<uint8_t*>(out_conv.data_ptr()),
      slots.data_ptr<int64_t>(),
      max_slots,
      rec_item_bytes,
      conv_item_bytes);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void k31_dsa_cache_scatter_cuda(
    torch::Tensor src_kv,
    torch::Tensor src_idx_k,
    torch::Tensor src_idx_s,
    torch::Tensor paged_kv,
    torch::Tensor paged_idx_k,
    torch::Tensor paged_idx_s,
    torch::Tensor slots) {
  check_cuda_contiguous(src_kv, "src_kv");
  check_cuda_contiguous(src_idx_k, "src_idx_k");
  check_cuda_contiguous(src_idx_s, "src_idx_s");
  check_cuda_contiguous(paged_kv, "paged_kv");
  check_cuda_contiguous(paged_idx_k, "paged_idx_k");
  check_cuda_contiguous(paged_idx_s, "paged_idx_s");
  check_cuda_contiguous(slots, "slots");
  TORCH_CHECK(src_idx_k.device() == src_kv.device() &&
              src_idx_s.device() == src_kv.device() &&
              paged_kv.device() == src_kv.device() &&
              paged_idx_k.device() == src_kv.device() &&
              paged_idx_s.device() == src_kv.device() &&
              slots.device() == src_kv.device(),
              "cache tensors must share a device");
  TORCH_CHECK(slots.dim() == 1 && slots.scalar_type() == torch::kInt64,
              "slots must be 1D int64");
  TORCH_CHECK(paged_kv.dim() == 3 && paged_idx_k.dim() == 4 && paged_idx_s.dim() == 3,
              "paged caches must be [P, B, D_kv], [P, B, H_idx, D_idx], [P, B, H_idx]");
  const int64_t num_pages = paged_kv.size(0);
  const int64_t block_size = paged_kv.size(1);
  const int64_t max_slots = num_pages * block_size;
  TORCH_CHECK(max_slots > 0, "cache capacity must be positive");
  TORCH_CHECK(paged_idx_k.size(0) == num_pages && paged_idx_k.size(1) == block_size &&
                  paged_idx_s.size(0) == num_pages && paged_idx_s.size(1) == block_size,
              "paged cache page/block geometry mismatch");
  const int64_t num_tokens = slots.size(0);
  TORCH_CHECK(src_kv.size(0) == num_tokens && src_idx_k.size(0) == num_tokens &&
                  src_idx_s.size(0) == num_tokens,
              "source token counts must match slots length");
  TORCH_CHECK(src_kv.scalar_type() == paged_kv.scalar_type() &&
                  src_idx_k.scalar_type() == paged_idx_k.scalar_type() &&
                  src_idx_s.scalar_type() == paged_idx_s.scalar_type(),
              "source/cache dtype mismatch");
  if (num_tokens == 0) {
    return;
  }

  const int64_t kv_row_bytes =
      (src_kv.numel() / num_tokens) * static_cast<int64_t>(src_kv.element_size());
  const int64_t ik_row_bytes =
      (src_idx_k.numel() / num_tokens) * static_cast<int64_t>(src_idx_k.element_size());
  const int64_t is_row_bytes =
      (src_idx_s.numel() / num_tokens) * static_cast<int64_t>(src_idx_s.element_size());

  TORCH_CHECK(kv_row_bytes ==
                  (paged_kv.numel() / max_slots) * static_cast<int64_t>(paged_kv.element_size()),
              "kv row bytes mismatch");
  TORCH_CHECK(ik_row_bytes ==
                  (paged_idx_k.numel() / max_slots) *
                      static_cast<int64_t>(paged_idx_k.element_size()),
              "idx_k row bytes mismatch");
  TORCH_CHECK(is_row_bytes ==
                  (paged_idx_s.numel() / max_slots) *
                      static_cast<int64_t>(paged_idx_s.element_size()),
              "idx_s row bytes mismatch");

  c10::cuda::CUDAGuard guard(paged_kv.device());
  auto stream = at::cuda::getCurrentCUDAStream();
  const int64_t max_row = std::max(kv_row_bytes, std::max(ik_row_bytes, is_row_bytes));
  const unsigned int bx = choose_blocks_per_item(num_tokens, max_row, kDsaThreads);
  const dim3 grid(static_cast<unsigned int>(num_tokens), bx, 1);
  k31_dsa_paged_scatter_kernel<<<grid, kDsaThreads, 0, stream>>>(
      reinterpret_cast<const uint8_t*>(src_kv.data_ptr()),
      reinterpret_cast<const uint8_t*>(src_idx_k.data_ptr()),
      reinterpret_cast<const uint8_t*>(src_idx_s.data_ptr()),
      reinterpret_cast<uint8_t*>(paged_kv.data_ptr()),
      reinterpret_cast<uint8_t*>(paged_idx_k.data_ptr()),
      reinterpret_cast<uint8_t*>(paged_idx_s.data_ptr()),
      slots.data_ptr<int64_t>(),
      max_slots,
      kv_row_bytes,
      ik_row_bytes,
      is_row_bytes);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void k31_dsa_cache_gather_cuda(
    torch::Tensor paged_kv,
    torch::Tensor paged_idx_k,
    torch::Tensor paged_idx_s,
    torch::Tensor slots,
    torch::Tensor out_kv,
    torch::Tensor out_idx_k,
    torch::Tensor out_idx_s) {
  check_cuda_contiguous(paged_kv, "paged_kv");
  check_cuda_contiguous(paged_idx_k, "paged_idx_k");
  check_cuda_contiguous(paged_idx_s, "paged_idx_s");
  check_cuda_contiguous(slots, "slots");
  check_cuda_contiguous(out_kv, "out_kv");
  check_cuda_contiguous(out_idx_k, "out_idx_k");
  check_cuda_contiguous(out_idx_s, "out_idx_s");
  TORCH_CHECK(paged_idx_k.device() == paged_kv.device() &&
              paged_idx_s.device() == paged_kv.device() &&
              slots.device() == paged_kv.device() &&
              out_kv.device() == paged_kv.device() &&
              out_idx_k.device() == paged_kv.device() &&
              out_idx_s.device() == paged_kv.device(),
              "cache tensors must share a device");
  TORCH_CHECK(slots.dim() == 1 && slots.scalar_type() == torch::kInt64,
              "slots must be 1D int64");
  TORCH_CHECK(paged_kv.dim() == 3 && paged_idx_k.dim() == 4 && paged_idx_s.dim() == 3,
              "paged caches must be [P, B, D_kv], [P, B, H_idx, D_idx], [P, B, H_idx]");
  const int64_t num_pages = paged_kv.size(0);
  const int64_t block_size = paged_kv.size(1);
  const int64_t max_slots = num_pages * block_size;
  TORCH_CHECK(max_slots > 0, "cache capacity must be positive");
  TORCH_CHECK(paged_idx_k.size(0) == num_pages && paged_idx_k.size(1) == block_size &&
                  paged_idx_s.size(0) == num_pages && paged_idx_s.size(1) == block_size,
              "paged cache page/block geometry mismatch");
  const int64_t num_tokens = slots.size(0);
  TORCH_CHECK(out_kv.size(0) == num_tokens && out_idx_k.size(0) == num_tokens &&
                  out_idx_s.size(0) == num_tokens,
              "output token counts must match slots length");
  TORCH_CHECK(out_kv.scalar_type() == paged_kv.scalar_type() &&
                  out_idx_k.scalar_type() == paged_idx_k.scalar_type() &&
                  out_idx_s.scalar_type() == paged_idx_s.scalar_type(),
              "output/cache dtype mismatch");
  if (num_tokens == 0) {
    return;
  }

  const int64_t kv_row_bytes =
      (out_kv.numel() / num_tokens) * static_cast<int64_t>(out_kv.element_size());
  const int64_t ik_row_bytes =
      (out_idx_k.numel() / num_tokens) * static_cast<int64_t>(out_idx_k.element_size());
  const int64_t is_row_bytes =
      (out_idx_s.numel() / num_tokens) * static_cast<int64_t>(out_idx_s.element_size());

  TORCH_CHECK(kv_row_bytes ==
                  (paged_kv.numel() / max_slots) * static_cast<int64_t>(paged_kv.element_size()),
              "kv row bytes mismatch");
  TORCH_CHECK(ik_row_bytes ==
                  (paged_idx_k.numel() / max_slots) *
                      static_cast<int64_t>(paged_idx_k.element_size()),
              "idx_k row bytes mismatch");
  TORCH_CHECK(is_row_bytes ==
                  (paged_idx_s.numel() / max_slots) *
                      static_cast<int64_t>(paged_idx_s.element_size()),
              "idx_s row bytes mismatch");

  c10::cuda::CUDAGuard guard(paged_kv.device());
  auto stream = at::cuda::getCurrentCUDAStream();
  const int64_t max_row = std::max(kv_row_bytes, std::max(ik_row_bytes, is_row_bytes));
  const unsigned int bx = choose_blocks_per_item(num_tokens, max_row, kDsaThreads);
  const dim3 grid(static_cast<unsigned int>(num_tokens), bx, 1);
  k31_dsa_paged_gather_kernel<<<grid, kDsaThreads, 0, stream>>>(
      reinterpret_cast<const uint8_t*>(paged_kv.data_ptr()),
      reinterpret_cast<const uint8_t*>(paged_idx_k.data_ptr()),
      reinterpret_cast<const uint8_t*>(paged_idx_s.data_ptr()),
      reinterpret_cast<uint8_t*>(out_kv.data_ptr()),
      reinterpret_cast<uint8_t*>(out_idx_k.data_ptr()),
      reinterpret_cast<uint8_t*>(out_idx_s.data_ptr()),
      slots.data_ptr<int64_t>(),
      max_slots,
      kv_row_bytes,
      ik_row_bytes,
      is_row_bytes);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
