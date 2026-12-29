# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""TP=1 reference port of vLLM ``Qwen3_VisionPatchMerger`` (QW4-58).

Pinned against vLLM ``main`` @ ``VLLM_MERGER_PINNED_SHA``
(``vllm.model_executor.models.qwen3_vl.Qwen3_VisionPatchMerger``).

Day-0 vLLM uses ``ColumnParallelLinear`` / ``RowParallelLinear``. With
tensor-parallel size 1 and ``disable_tp`` (ViT data-parallel path), those
reduce to a dense ``nn.Linear`` matmul of the same shapes. This module keeps
that TP=1 arithmetic so QW4-58 can gate **identical pre-merger features →
merger output** without importing live vLLM.

Live same-pixel full-tower parity remains blocked by axial vs half-RoPE
packaging (QW4-57 / QW4-59); that gap is out of scope for this merger-only
contract.
"""

from __future__ import annotations

import torch.nn as nn
from torch import Tensor

# vLLM tip inspected when wiring the QW4-58 merger harness.
VLLM_MERGER_PINNED_SHA = "ec3d17cbb9d71e03a1ecf284392c59d97d1011e5"
VLLM_MERGER_CLASS = "Qwen3_VisionPatchMerger"


class Qwen3VllmVisionPatchMergerTP1(nn.Module):
    """Plain-Linear TP=1 stand-in for vLLM ``Qwen3_VisionPatchMerger``."""

    def __init__(
        self,
        *,
        d_model: int = 2048,
        context_dim: int = 1152,
        spatial_merge_size: int = 2,
        use_postshuffle_norm: bool = False,
    ) -> None:
        super().__init__()
        if use_postshuffle_norm:
            raise ValueError(
                "QW4-58 released path uses use_postshuffle_norm=False; "
                "post-shuffle LN is deepstack-only in vLLM/HF"
            )
        self.hidden_size = context_dim * (spatial_merge_size**2)
        self.use_postshuffle_norm = False
        self.norm = nn.LayerNorm(context_dim, eps=1e-6)
        self.linear_fc1 = nn.Linear(self.hidden_size, self.hidden_size, bias=True)
        self.act_fn = nn.GELU()
        self.linear_fc2 = nn.Linear(self.hidden_size, d_model, bias=True)

    def forward(self, x: Tensor) -> Tensor:
        # Matches vLLM ``Qwen3_VisionPatchMerger.forward`` for the non-postshuffle path.
        x = self.norm(x).view(-1, self.hidden_size)
        x = self.act_fn(self.linear_fc1(x))
        return self.linear_fc2(x)
