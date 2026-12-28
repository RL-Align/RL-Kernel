// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 RL-Kernel Contributors
//
// Kimi-K3.1 AttnRes block-history commit, numeric profile ``k31-attn-res-history-v1``
// (RFC #924 item 28, the commit/gather glue around the item-24 mix kernel).
//
// At a block boundary the decoder layer appends the prefix sum it receives as the next block
// summary (modeling_kimi_linear.py:995-998, ``torch.cat([block_residual, prefix])``); every later
// layer reads the whole stacked history ``[T, k, H]`` in commit order. This kernel is the commit:
//     out[t, j, :] = hist[t, j, :]      (j < k, slot order preserved)
//     out[t, k, :] = prefix[t, :]       (the new summary goes into the next slot)
// It is a pure byte move (no arithmetic: no rounding, no fast-math concern), each token's output
// depends only on its own rows, and the result is directly the contiguous ``[T, k + 1, H]`` block
// the mix kernel consumes, so the chain commits once per block instead of stacking the history
// again before each of the two mixes of every layer.

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/extension.h>

#include <cstdint>
#include <optional>

namespace rl_attnres_hist {

constexpr int kThreads = 256;
constexpr int kUnroll = 4;  // 16-byte loads in flight per thread

// One block per (tile of 16-byte units of the output row, token). ``row_units`` = (k + 1) * H *
// sizeof / 16 units per token; units < hist_units come from ``hist``, the rest from ``prefix``.
__global__ void __launch_bounds__(kThreads)
    commit_kernel(const uint4* __restrict__ hist, const uint4* __restrict__ prefix,
                  uint4* __restrict__ out, int64_t hist_units, int64_t prefix_units) {
  const int64_t tok = blockIdx.x;
  const int64_t row_units = hist_units + prefix_units;
  const int64_t base = static_cast<int64_t>(blockIdx.y) * (kThreads * kUnroll) + threadIdx.x;
  const uint4* h = hist_units ? hist + tok * hist_units : nullptr;
  const uint4* p = prefix + tok * prefix_units;
  uint4* o = out + tok * row_units;
  uint4 v[kUnroll];
#pragma unroll
  for (int i = 0; i < kUnroll; ++i) {
    const int64_t u = base + static_cast<int64_t>(i) * kThreads;
    if (u < row_units) v[i] = u < hist_units ? __ldg(h + u) : __ldg(p + (u - hist_units));
  }
#pragma unroll
  for (int i = 0; i < kUnroll; ++i) {
    const int64_t u = base + static_cast<int64_t>(i) * kThreads;
    if (u < row_units) o[u] = v[i];
  }
}

}  // namespace rl_attnres_hist

void k31_attn_res_history_commit_cuda(std::optional<torch::Tensor> hist, torch::Tensor prefix,
                                      torch::Tensor out) {
  using namespace rl_attnres_hist;
  TORCH_CHECK(prefix.is_cuda() && prefix.is_contiguous() && prefix.dim() == 2,
              "k31_attn_res_history: prefix must be a contiguous CUDA [T, H] tensor");
  const int64_t T = prefix.size(0), H = prefix.size(1);
  const int64_t esz = prefix.element_size();
  TORCH_CHECK((H * esz) % 16 == 0, "k31_attn_res_history: H * elem_size must be a multiple of 16");
  int64_t k = 0;
  const uint4* hp = nullptr;
  if (hist.has_value()) {
    const torch::Tensor& hs = *hist;
    TORCH_CHECK(hs.device() == prefix.device() && hs.is_contiguous() && hs.dim() == 3 && hs.size(0) == T &&
                    hs.size(2) == H && hs.scalar_type() == prefix.scalar_type(),
                "k31_attn_res_history: hist must be contiguous [T, k, H] of the prefix dtype");
    k = hs.size(1);
    hp = reinterpret_cast<const uint4*>(hs.data_ptr());
  }
  TORCH_CHECK(out.device() == prefix.device() && out.is_contiguous() && out.dim() == 3 && out.size(0) == T &&
                  out.size(1) == k + 1 && out.size(2) == H &&
                  out.scalar_type() == prefix.scalar_type(),
              "k31_attn_res_history: out must be contiguous [T, k + 1, H] of the prefix dtype");
  if (T == 0 || H == 0) return;
  const int64_t prefix_units = H * esz / 16;
  const int64_t hist_units = k * prefix_units;
  const int64_t row_units = hist_units + prefix_units;
  const c10::cuda::CUDAGuard guard(prefix.device());
  constexpr int64_t per_block = static_cast<int64_t>(kThreads) * kUnroll;
  const int64_t tiles = (row_units + per_block - 1) / per_block;
  TORCH_CHECK(T <= 2147483647 && tiles <= 65535, "k31_attn_res_history: grid too large");
  const dim3 grid(static_cast<unsigned>(T), static_cast<unsigned>(tiles));
  commit_kernel<<<grid, kThreads, 0, at::cuda::getCurrentCUDAStream()>>>(
      hp, reinterpret_cast<const uint4*>(prefix.data_ptr()),
      reinterpret_cast<uint4*>(out.data_ptr()), hist_units, prefix_units);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
