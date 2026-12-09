# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""HF-faithful Qwen4 vision PatchMerger golden (QW4-58).

Independent of ``rl_engine.models.qwen4.vision_merger`` so parity tests have a
second arithmetic path that mirrors ``transformers.Qwen4MoeVisionPatchMerger``
with ``use_postshuffle_norm=False`` (released Qwen4-35B-A3B).
"""

from __future__ import annotations

import torch.nn as nn
from torch import Tensor

from rl_engine.models.qwen4.spec import VISION_PROFILE, Qwen4VisionSpec


class Qwen4HfVisionPatchMerger(nn.Module):
    """Byte-faithful HF merger: LN(H) → view 4H → Linear → GELU → Linear."""

    def __init__(self, spec: Qwen4VisionSpec | None = None) -> None:
        super().__init__()
        self.spec = spec if spec is not None else Qwen4VisionSpec.from_profile(VISION_PROFILE)
        merge_hidden = self.spec.hidden_size * self.spec.spatial_merge_unit
        self.hidden_size = merge_hidden
        self.use_postshuffle_norm = False
        self.norm = nn.LayerNorm(self.spec.hidden_size, eps=1e-6)
        self.linear_fc1 = nn.Linear(merge_hidden, merge_hidden, bias=True)
        self.act_fn = nn.GELU()
        self.linear_fc2 = nn.Linear(merge_hidden, self.spec.out_hidden_size, bias=True)

    def forward(self, x: Tensor) -> Tensor:
        x = self.norm(x).view(-1, self.hidden_size)
        return self.linear_fc2(self.act_fn(self.linear_fc1(x)))
