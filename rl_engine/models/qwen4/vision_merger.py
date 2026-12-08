# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Qwen4-35B-A3B vision 2×2 merge + projector (QW4-58).

Matches Hugging Face ``Qwen4MoeVisionPatchMerger`` with
``use_postshuffle_norm=False`` (released Qwen4 path):

  LayerNorm(H) over each pre-merger token → view as (N/4, 4H) →
  Linear(4H→4H) → GELU (exact) → Linear(4H→out_hidden).

Pre-merger tokens must already be in spatial-merge block order
(``vision_position_ids`` / ViT packing); the merger does not re-permute.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
from torch import Tensor

from rl_engine.models.qwen4.spec import VISION_PROFILE, Qwen4VisionSpec
from rl_engine.models.qwen4.vision_vit import (
    LinearBackend,
    Qwen4VisionLinear,
    Qwen4VisionViT,
    Qwen4VisionVitOutput,
)


class Qwen4VisionPatchMerger(nn.Module):
    """2×2 spatial merge projector: H → out_hidden (default 1152 → 2048)."""

    def __init__(
        self,
        spec: Qwen4VisionSpec | None = None,
        *,
        frozen: bool = True,
        linear_backend: LinearBackend = "pytorch",
        use_postshuffle_norm: bool = False,
    ) -> None:
        super().__init__()
        self.spec = spec if spec is not None else Qwen4VisionSpec.from_profile(VISION_PROFILE)
        if use_postshuffle_norm:
            # Released Qwen4 has empty deepstack and use_postshuffle_norm=False.
            raise ValueError(
                "QW4-58 pins use_postshuffle_norm=False (released Qwen4-35B-A3B); "
                "post-shuffle LN is a deepstack-only path"
            )
        self.use_postshuffle_norm = False
        self.linear_backend: LinearBackend = linear_backend
        merge_hidden = self.spec.hidden_size * self.spec.spatial_merge_unit
        self.merge_hidden_size = merge_hidden
        # HF: LayerNorm on pre-merge hidden (1152), not on 4H.
        self.norm = nn.LayerNorm(self.spec.hidden_size, eps=1e-6)
        self.linear_fc1 = Qwen4VisionLinear(
            merge_hidden, merge_hidden, bias=True, backend=linear_backend
        )
        # Merger activation is plain GELU — not the ViT MLP's gelu_pytorch_tanh.
        self.act_fn = nn.GELU()
        self.linear_fc2 = Qwen4VisionLinear(
            merge_hidden, self.spec.out_hidden_size, bias=True, backend=linear_backend
        )
        self.frozen_policy = bool(frozen)
        self.apply_freeze_policy(self.frozen_policy)

    def apply_freeze_policy(self, frozen: bool) -> None:
        """Explicit frozen / trainable contract for QW4-58 validation."""
        self.frozen_policy = bool(frozen)
        self.train(not self.frozen_policy)
        for parameter in self.parameters():
            parameter.requires_grad = not self.frozen_policy

    def forward(self, hidden_states: Tensor) -> Tensor:
        """Project packed pre-merger tokens ``[N, H]`` → ``[N/4, out_hidden]``."""
        unit = self.spec.spatial_merge_unit
        if hidden_states.ndim != 2:
            raise ValueError(
                f"expected packed [N, H] features, got shape {tuple(hidden_states.shape)}"
            )
        n_tokens, hidden = hidden_states.shape
        if hidden != self.spec.hidden_size:
            raise ValueError(
                f"expected hidden {self.spec.hidden_size}, got {hidden}"
            )
        if n_tokens % unit != 0:
            raise ValueError(
                f"token count {n_tokens} not divisible by spatial_merge_unit={unit}"
            )
        # Norm per token at H, then pack 2×2 neighbors into 4H (HF order).
        x = self.norm(hidden_states).view(-1, self.merge_hidden_size)
        return self.linear_fc2(self.act_fn(self.linear_fc1(x)))


def _per_frame_pre_merger_seqlens(
    grid_thw: Tensor, spatial_merge_size: int = 2
) -> Tensor:
    """Per temporal-frame H×W lengths; each must be divisible by ``merge²``.

    Matches ``vision_cu_seqlens`` frame splitting so post-merger counts never
    silently merge tokens across a frame boundary (global ``T·H·W`` totals can
    be divisible by the merge unit even when a single frame is not).
    """
    merge = int(spatial_merge_size)
    unit = merge * merge
    seqlens = torch.repeat_interleave(grid_thw[:, 1] * grid_thw[:, 2], grid_thw[:, 0])
    if torch.any(seqlens % unit != 0):
        raise ValueError(f"frame seqlens {seqlens.tolist()} not divisible by {unit}")
    return seqlens


def merged_token_count(grid_thw: Tensor, spatial_merge_size: int = 2) -> int:
    """Number of post-merger tokens for a packed ``grid_thw`` batch.

    Derived from the same per-frame lengths as :func:`merged_cu_seqlens`.
    """
    merge = int(spatial_merge_size)
    unit = merge * merge
    seqlens = _per_frame_pre_merger_seqlens(grid_thw, spatial_merge_size=merge)
    return int((seqlens // unit).sum().item())


def merged_cu_seqlens(grid_thw: Tensor, spatial_merge_size: int = 2) -> Tensor:
    """Cumulative post-merger lengths (per temporal frame, like pre-merger cu_seqlens)."""
    merge = int(spatial_merge_size)
    unit = merge * merge
    dtype = grid_thw.dtype if torch.jit.is_tracing() else torch.int32
    seqlens = _per_frame_pre_merger_seqlens(grid_thw, spatial_merge_size=merge)
    merged = (seqlens // unit).to(dtype=dtype)
    return torch.nn.functional.pad(merged.cumsum(dim=0), (1, 0), value=0)


@dataclass
class Qwen4VisionTowerOutput:
    """Full vision tower output (QW4-58 boundary)."""

    last_hidden_state: Tensor
    """Pre-merger ViT features ``[N, H]`` (HF ``last_hidden_state``)."""

    pooler_output: Tensor
    """Post-merger projected tokens ``[N/4, out_hidden]`` (HF ``pooler_output``)."""

    cu_seqlens: Tensor
    merged_cu_seqlens: Tensor
    grid_thw: Tensor


class Qwen4VisionTower(nn.Module):
    """ViT-27 + PatchMerger (QW4-57 + QW4-58)."""

    def __init__(
        self,
        spec: Qwen4VisionSpec | None = None,
        *,
        frozen: bool = True,
        linear_backend: LinearBackend = "pytorch",
        depth: int | None = None,
        vit: Qwen4VisionViT | None = None,
        merger: Qwen4VisionPatchMerger | None = None,
    ) -> None:
        super().__init__()
        base = spec if spec is not None else Qwen4VisionSpec.from_profile(VISION_PROFILE)
        self.vit = vit if vit is not None else Qwen4VisionViT(
            base, frozen=frozen, linear_backend=linear_backend, depth=depth
        )
        self.spec = self.vit.spec
        self.merger = merger if merger is not None else Qwen4VisionPatchMerger(
            self.spec, frozen=frozen, linear_backend=linear_backend
        )
        self.linear_backend: LinearBackend = linear_backend
        self.frozen_policy = bool(frozen)
        self.apply_freeze_policy(self.frozen_policy)

    def apply_freeze_policy(
        self,
        frozen: bool | None = None,
        *,
        vit_frozen: bool | None = None,
        merger_frozen: bool | None = None,
    ) -> None:
        """Freeze policy for the tower.

        - ``apply_freeze_policy(True/False)`` freezes/unfreezes ViT and merger together.
        - ``apply_freeze_policy(vit_frozen=..., merger_frozen=...)`` sets components
          independently (QW4-58 freeze-policy evidence for mixed trainability).
        """
        if frozen is not None:
            if vit_frozen is None:
                vit_frozen = frozen
            if merger_frozen is None:
                merger_frozen = frozen
        if vit_frozen is None or merger_frozen is None:
            raise ValueError(
                "pass frozen=... or both vit_frozen= and merger_frozen="
            )
        self.vit.apply_freeze_policy(bool(vit_frozen))
        self.merger.apply_freeze_policy(bool(merger_frozen))
        # Do not call self.train(...): nn.Module.train recurses into children and
        # would undo the per-component freeze above. Set the tower flag only.
        jointly_frozen = bool(vit_frozen) and bool(merger_frozen)
        self.training = not jointly_frozen
        self.frozen_policy = jointly_frozen

    def forward(self, pixel_values: Tensor, grid_thw: Tensor) -> Qwen4VisionTowerOutput:
        vit_out: Qwen4VisionVitOutput = self.vit(pixel_values, grid_thw)
        pooled = self.merger(vit_out.last_hidden_state)
        return Qwen4VisionTowerOutput(
            last_hidden_state=vit_out.last_hidden_state,
            pooler_output=pooled,
            cu_seqlens=vit_out.cu_seqlens,
            merged_cu_seqlens=merged_cu_seqlens(
                grid_thw, self.spec.spatial_merge_size
            ),
            grid_thw=grid_thw,
        )
