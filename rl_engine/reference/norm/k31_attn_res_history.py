# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Torch golden of the Kimi-K3.1 AttnRes block-history commit (``k31-attn-res-history-v1``).

``modeling_kimi_linear.py:995-998`` appends the prefix sum entering the first layer of a block to
the block history: ``block_residual = torch.cat([block_residual, prefix_sum.unsqueeze(1)], 1)``.
The CUDA kernel moves the same bytes into one contiguous ``[T, k + 1, H]`` block.
"""

from __future__ import annotations

from typing import Optional

import torch

__all__ = ["attn_res_history_commit_reference", "attn_res_history_gather_reference"]


def attn_res_history_commit_reference(
    hist: Optional[torch.Tensor], prefix: torch.Tensor
) -> torch.Tensor:
    """``hist [T, k, H]`` (or ``None``) and ``prefix [T, H]`` -> ``[T, k + 1, H]``."""
    new = prefix.unsqueeze(1)
    if hist is None:
        return new.contiguous()
    return torch.cat([hist, new], dim=1)


def attn_res_history_gather_reference(blocks: list[torch.Tensor]) -> torch.Tensor:
    """The pre-kernel chain glue: stack a list of block summaries into ``[T, k, H]``.

    Every layer used to do this twice (attention-side and MLP-side mix); the strict chain now
    keeps the stacked history and appends to it with the commit kernel.
    """
    return torch.stack(blocks, dim=1).contiguous()
