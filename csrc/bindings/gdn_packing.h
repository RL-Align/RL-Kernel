// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 RL-Kernel Contributors

#pragma once

#include <torch/extension.h>

#include <algorithm>
#include <vector>

// The packed GDN kernels index raw pointers with these two vectors, so a binding must check their
// values before the launch: cu_seqlens int32 [N + 1] spanning [0, tokens], slots int64 [N] unique
// and inside a bank of `bank` slots. Returns the longest sequence.
inline int64_t gdn_check_packing(const torch::Tensor& cu_seqlens, const torch::Tensor& slots,
                                 int64_t tokens, int64_t bank) {
  TORCH_CHECK(cu_seqlens.scalar_type() == torch::kInt32 && cu_seqlens.dim() == 1 &&
              slots.scalar_type() == torch::kInt64 && slots.dim() == 1 &&
              slots.size(0) + 1 == cu_seqlens.size(0), "cu_seqlens int32 [N + 1], slots int64 [N]");
  const int64_t sequences = slots.size(0);
  const auto bounds_cpu = cu_seqlens.cpu();
  const auto slots_cpu = slots.cpu();
  const int32_t* b = bounds_cpu.data_ptr<int32_t>();
  const int64_t* s = slots_cpu.data_ptr<int64_t>();
  TORCH_CHECK(b[0] == 0 && b[sequences] == tokens, "cu_seqlens must span [0, T]");
  int64_t max_len = 0;
  std::vector<bool> used(bank, false);
  for (int64_t i = 0; i < sequences; ++i) {
    TORCH_CHECK(b[i + 1] >= b[i], "cu_seqlens must be nondecreasing");
    max_len = std::max<int64_t>(max_len, static_cast<int64_t>(b[i + 1]) - b[i]);
    TORCH_CHECK(s[i] >= 0 && s[i] < bank, "slots must be inside the state bank");
    // two sequences on one slot would race on its new state
    TORCH_CHECK(!used[s[i]], "slots must be unique");
    used[s[i]] = true;
  }
  return max_len;
}
