# SPDX-License-Identifier: Apache-2.0
"""Reduced CPU profile and exact BF16 checks for vision reference tests."""

from pathlib import Path
from typing import NamedTuple

import torch

from rl_engine.models.qwen4.spec import VISION_PROFILE, Qwen4VisionSpec
from rl_engine.models.qwen4.vision_weights import (
    load_visual_state_dict,
    tower_state_dict_from_visual,
    vit_state_dict_from_visual,
)
from rl_engine.reference.vision.qwen4_hf_merger import Qwen4HfVisionPatchMerger
from rl_engine.reference.vision.qwen4_hf_vision import Qwen4HfVisionViT

# Keep the real patch layout, head dimension, and interpolation table size.
PROFILE = dict(
    VISION_PROFILE,
    depth=1,
    hidden_size=72,
    num_heads=1,
    intermediate_size=144,
    out_hidden_size=64,
)
SPEC = Qwen4VisionSpec.from_profile(PROFILE)


def assert_bits(a: torch.Tensor, b: torch.Tensor) -> None:
    assert a.shape == b.shape and a.dtype == b.dtype == torch.bfloat16
    assert torch.isfinite(a).all() and torch.isfinite(b).all()
    assert torch.equal(a.contiguous().view(torch.int16), b.contiguous().view(torch.int16))


class ReferenceOutput(NamedTuple):
    last_hidden_state: torch.Tensor
    pooler_output: torch.Tensor


class ReferenceTower(torch.nn.Module):
    """Compose the existing goldens for tests using the tower checkpoint names."""

    def __init__(self, spec: Qwen4VisionSpec | None = None, *, depth: int | None = None):
        super().__init__()
        self.vit = Qwen4HfVisionViT(spec, depth=depth)
        self.merger = Qwen4HfVisionPatchMerger(self.vit.spec)

    def forward(self, pixels: torch.Tensor, grid: torch.Tensor) -> ReferenceOutput:
        hidden = self.vit(pixels, grid)
        return ReferenceOutput(hidden, self.merger(hidden))


def load_reference_vit(checkpoint: Path, dtype: torch.dtype = torch.float32) -> Qwen4HfVisionViT:
    vit = Qwen4HfVisionViT().to(dtype=dtype)
    vit.load_state_dict(vit_state_dict_from_visual(load_visual_state_dict(checkpoint)))
    return vit.eval().requires_grad_(False)


def load_reference_tower(checkpoint: Path) -> ReferenceTower:
    tower = ReferenceTower()
    state = load_visual_state_dict(checkpoint, include_merger=True)
    tower.load_state_dict(tower_state_dict_from_visual(state))
    return tower.eval().requires_grad_(False)
