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
    HFReference,
    LinearBackend,
    Qwen4VisionLinear,
    Qwen4VisionViT,
    Qwen4VisionVitOutput,
    validate_hf_reference,
)


class Qwen4VisionPatchMerger(nn.Module):
    """2×2 spatial merge projector: H → out_hidden (default 1152 → 2048).

    Strict default is ``linear_backend="det_gemm"``. Pass ``"pytorch"`` only for
    the HF-eager gold path. When ``grid_thw`` is provided, each temporal frame is
    projected alone so packed == per-image bitwise (LLM-consumed pooler tokens
    must not depend on how many images share a ViT batch).
    """

    def __init__(
        self,
        spec: Qwen4VisionSpec | None = None,
        *,
        frozen: bool = True,
        linear_backend: LinearBackend = "det_gemm",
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
        if linear_backend not in ("pytorch", "det_gemm"):
            raise ValueError(f"unsupported linear backend {linear_backend!r}")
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

    def _project_contiguous(self, hidden_states: Tensor) -> Tensor:
        unit = self.spec.spatial_merge_unit
        n_tokens = int(hidden_states.shape[0])
        if n_tokens % unit != 0:
            raise ValueError(f"token count {n_tokens} not divisible by spatial_merge_unit={unit}")
        # Norm per token at H, then pack 2×2 neighbors into 4H (HF order).
        x = self.norm(hidden_states).view(-1, self.merge_hidden_size)
        return self.linear_fc2(self.act_fn(self.linear_fc1(x)))

    def forward(
        self,
        hidden_states: Tensor,
        grid_thw: Tensor | None = None,
    ) -> Tensor:
        """Project packed pre-merger tokens ``[N, H]`` → ``[N/4, out_hidden]``.

        Pass ``grid_thw`` for packed multi-image / multi-frame inputs so each
        frame is projected alone (packed == per-image bitwise).
        """
        if hidden_states.ndim != 2:
            raise ValueError(
                f"expected packed [N, H] features, got shape {tuple(hidden_states.shape)}"
            )
        n_tokens, hidden = hidden_states.shape
        if hidden != self.spec.hidden_size:
            raise ValueError(f"expected hidden {self.spec.hidden_size}, got {hidden}")
        if grid_thw is None:
            return self._project_contiguous(hidden_states)

        seqlens = _per_frame_pre_merger_seqlens(
            grid_thw, spatial_merge_size=self.spec.spatial_merge_size
        )
        lengths = [int(x) for x in seqlens.tolist()]
        if sum(lengths) != n_tokens:
            raise ValueError(
                f"grid_thw frame lengths {lengths} sum to {sum(lengths)} but "
                f"hidden_states has {n_tokens} tokens"
            )
        pieces = [
            self._project_contiguous(chunk) for chunk in torch.split(hidden_states, lengths, dim=0)
        ]
        return torch.cat(pieces, dim=0)


def _per_frame_pre_merger_seqlens(grid_thw: Tensor, spatial_merge_size: int = 2) -> Tensor:
    """Per temporal-frame H×W lengths for 2×2 spatial merge packing.

    Fail-closed checks (same contract as ``vision_position_ids``):

    * each image's ``H`` and ``W`` must be **independently** divisible by
      ``spatial_merge_size`` (a grid like ``[[1, 1, 4]]`` has ``H×W`` divisible
      by ``merge²`` but cannot form 2×2 blocks);
    * each frame's ``H×W`` must also be divisible by ``merge²`` so post-merger
      counts never silently merge across a frame boundary (global ``T·H·W``
      can pass the unit check even when a single frame cannot).
    """
    if spatial_merge_size < 1:
        raise ValueError(f"spatial_merge_size must be >= 1, got {spatial_merge_size}")
    merge = int(spatial_merge_size)
    unit = merge * merge
    if grid_thw.ndim != 2 or grid_thw.shape[-1] != 3:
        raise ValueError(f"expected grid_thw [N,3], got {tuple(grid_thw.shape)}")
    for row in grid_thw.tolist():
        t, h, w = (int(row[0]), int(row[1]), int(row[2]))
        if t < 1 or h < 1 or w < 1:
            raise ValueError(f"grid_thw entries must be positive, got {(t, h, w)}")
        if h % merge != 0 or w % merge != 0:
            raise ValueError(f"grid H/W must be divisible by merge={merge}, got {(h, w)}")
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
        linear_backend: LinearBackend = "det_gemm",
        depth: int | None = None,
        vit: Qwen4VisionViT | None = None,
        merger: Qwen4VisionPatchMerger | None = None,
    ) -> None:
        super().__init__()
        base = spec if spec is not None else Qwen4VisionSpec.from_profile(VISION_PROFILE)
        self.vit = (
            vit
            if vit is not None
            else Qwen4VisionViT(base, frozen=frozen, linear_backend=linear_backend, depth=depth)
        )
        self.spec = self.vit.spec
        self.merger = (
            merger
            if merger is not None
            else Qwen4VisionPatchMerger(self.spec, frozen=frozen, linear_backend=linear_backend)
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
            raise ValueError("pass frozen=... or both vit_frozen= and merger_frozen=")
        self.vit.apply_freeze_policy(bool(vit_frozen))
        self.merger.apply_freeze_policy(bool(merger_frozen))
        # Do not call self.train(...): nn.Module.train recurses into children and
        # would undo the per-component freeze above. Set the tower flag only.
        jointly_frozen = bool(vit_frozen) and bool(merger_frozen)
        self.training = not jointly_frozen
        self.frozen_policy = jointly_frozen

    def forward(
        self, pixel_values: Tensor, grid_thw: Tensor, *, hf_reference: HFReference = False
    ) -> Qwen4VisionTowerOutput:
        """Select reference arithmetic for this call on the PyTorch backend.

        True retains segmented projections. "packed" follows one packed
        Transformers eager call, including shared gradient reductions.
        Its results can depend on which other images share the call.
        """
        validate_hf_reference(hf_reference, self.linear_backend)
        if hf_reference:
            validate_hf_reference(hf_reference, self.merger.linear_backend)
            vit_out: Qwen4VisionVitOutput = self.vit(
                pixel_values, grid_thw, hf_reference=hf_reference
            )
        else:
            vit_out = self.vit(pixel_values, grid_thw)
        # The ViT validates each frame's merge geometry before joint projection.
        pooled = self.merger(
            vit_out.last_hidden_state, grid_thw=None if hf_reference == "packed" else grid_thw
        )
        return Qwen4VisionTowerOutput(
            last_hidden_state=vit_out.last_hidden_state,
            pooler_output=pooled,
            cu_seqlens=vit_out.cu_seqlens,
            merged_cu_seqlens=merged_cu_seqlens(grid_thw, self.spec.spatial_merge_size),
            grid_thw=grid_thw,
        )
