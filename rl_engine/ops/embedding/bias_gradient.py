# SPDX-License-Identifier: Apache-2.0
"""Fixed-order LM-head bias reduction."""

import torch


def lm_head_bias_gradient(rows: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """Sum adjacent pairs in FP32 on device, carrying an odd row to the next level."""
    if not rows.numel():
        return rows.new_zeros(rows.shape[1], dtype=dtype)
    level = rows.float()
    while level.size(0) > 1:
        end = level.size(0) // 2 * 2
        pairs = level[:end:2] + level[1:end:2]
        level = torch.cat((pairs, level[end:])) if end < level.size(0) else pairs
    return level[0].to(dtype)
