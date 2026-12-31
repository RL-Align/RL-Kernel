# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""SigLIP2 vision alignment and Engram ``ple_mask`` zeroing for Hy4.1-flash (RFC #1408 row 42).

Covers:
- **42a**: 27-layer SigLIP2 ViT config (``hidden_size=1152``, ``num_heads=16``,
  ``head_dim=72``, ``patch_size=16``, ``merge_size=2``), deterministic FP32
  2D RoPE (fwd + bwd), and 2x2 spatial patch merge + ``rmsnorm_mlp_adapter``
  projecting ``4608 -> 3072``.
- **42b**: ``image_*`` span alignment, 3D MRoPE ``[3, S]`` position IDs, and
  strict Engram ``ple_mask`` zeroing guaranteeing exact ``+0.0`` on all visual
  placeholder positions.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from rl_engine.backends.shared.triton.hy41_flash.siglip2_vision import (
    _TRITON_AVAILABLE,
    hy41_engram_ple_mask_zero_triton,
    hy41_siglip2_2d_rope_triton,
    hy41_siglip2_merge_2x2_rmsnorm_triton,
)

CONTRACT = "hy41-vision-siglip2-align-v1"
HY41_SIGLIP2_NUM_LAYERS = 27
HY41_SIGLIP2_HIDDEN_SIZE = 1152
HY41_SIGLIP2_NUM_HEADS = 16
HY41_SIGLIP2_HEAD_DIM = 72
HY41_SIGLIP2_PATCH_SIZE = 16
HY41_SIGLIP2_MERGE_SIZE = 2
HY41_TEXT_HIDDEN_SIZE = 3072
HY41_RMS_NORM_EPS = 1e-5


@dataclass(frozen=True)
class HY41SigLIP2Config:
    """Configuration for the Hy4.1-flash SigLIP2 vision tower and merger."""

    num_layers: int = HY41_SIGLIP2_NUM_LAYERS
    hidden_size: int = HY41_SIGLIP2_HIDDEN_SIZE
    num_heads: int = HY41_SIGLIP2_NUM_HEADS
    patch_size: int = HY41_SIGLIP2_PATCH_SIZE
    merge_size: int = HY41_SIGLIP2_MERGE_SIZE
    text_hidden_size: int = HY41_TEXT_HIDDEN_SIZE
    rope_theta: float = 10000.0
    rms_norm_eps: float = HY41_RMS_NORM_EPS

    @property
    def head_dim(self) -> int:
        if self.hidden_size % self.num_heads != 0:
            raise ValueError("hidden_size must be divisible by num_heads.")
        return self.hidden_size // self.num_heads

    @property
    def merged_hidden_size(self) -> int:
        return self.hidden_size * (self.merge_size * self.merge_size)


def build_2d_rope_tables(
    grid_h: int,
    grid_w: int,
    *,
    head_dim: int = HY41_SIGLIP2_HEAD_DIM,
    rope_theta: float = 10000.0,
    device: torch.device | str = "cpu",
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Build FP32 2D RoPE ``(cos_h, sin_h, cos_w, sin_w)`` tables for ``[grid_h * grid_w]``."""
    if head_dim % 4 != 0:
        raise ValueError(f"2D RoPE head_dim={head_dim} must be divisible by 4.")
    half_axis = head_dim // 4
    inv_freq = 1.0 / (
        float(rope_theta)
        ** (torch.arange(0, half_axis, device=device, dtype=torch.float32) / float(half_axis))
    )
    rows = (
        torch.arange(grid_h, device=device, dtype=torch.float32)
        .unsqueeze(1)
        .expand(grid_h, grid_w)
        .reshape(-1)
    )
    cols = (
        torch.arange(grid_w, device=device, dtype=torch.float32)
        .unsqueeze(0)
        .expand(grid_h, grid_w)
        .reshape(-1)
    )
    angles_h = rows.unsqueeze(1) * inv_freq.unsqueeze(0)
    angles_w = cols.unsqueeze(1) * inv_freq.unsqueeze(0)
    return torch.cos(angles_h), torch.sin(angles_h), torch.cos(angles_w), torch.sin(angles_w)


def _apply_2d_rope_ref(
    x: Tensor, cos_h: Tensor, sin_h: Tensor, cos_w: Tensor, sin_w: Tensor, *, inverse: bool = False
) -> Tensor:
    axis_dim = x.shape[-1] // 2
    half = axis_dim // 2
    xf = x.to(torch.float32)
    ch = cos_h.to(torch.float32).unsqueeze(1)
    sh = (-sin_h if inverse else sin_h).to(torch.float32).unsqueeze(1)
    cw = cos_w.to(torch.float32).unsqueeze(1)
    sw = (-sin_w if inverse else sin_w).to(torch.float32).unsqueeze(1)

    xh0, xh1 = xf[..., :half], xf[..., half:axis_dim]
    xw0, xw1 = xf[..., axis_dim : axis_dim + half], xf[..., axis_dim + half :]
    out = torch.empty_like(xf)
    out[..., :half] = xh0 * ch - xh1 * sh
    out[..., half:axis_dim] = xh0 * sh + xh1 * ch
    out[..., axis_dim : axis_dim + half] = xw0 * cw - xw1 * sw
    out[..., axis_dim + half :] = xw0 * sw + xw1 * cw
    return out.to(x.dtype)


class _Hy41SigLIP2RoPEFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: Tensor, cos_h: Tensor, sin_h: Tensor, cos_w: Tensor, sin_w: Tensor):
        ctx.save_for_backward(cos_h, sin_h, cos_w, sin_w)
        if x.is_cuda and _TRITON_AVAILABLE:
            return hy41_siglip2_2d_rope_triton(x, cos_h, sin_h, cos_w, sin_w, inverse=False)
        return _apply_2d_rope_ref(x, cos_h, sin_h, cos_w, sin_w, inverse=False)

    @staticmethod
    def backward(ctx, grad_out: Tensor):
        cos_h, sin_h, cos_w, sin_w = ctx.saved_tensors
        if grad_out.is_cuda and _TRITON_AVAILABLE:
            gx = hy41_siglip2_2d_rope_triton(grad_out, cos_h, sin_h, cos_w, sin_w, inverse=True)
        else:
            gx = _apply_2d_rope_ref(grad_out, cos_h, sin_h, cos_w, sin_w, inverse=True)
        return gx, None, None, None, None


def hy41_siglip2_2d_rope(
    x: Tensor, cos_h: Tensor, sin_h: Tensor, cos_w: Tensor, sin_w: Tensor
) -> Tensor:
    """Apply deterministic FP32 2D RoPE (fwd + bwd) to ``[T, num_heads, head_dim]``."""
    return _Hy41SigLIP2RoPEFn.apply(x, cos_h, sin_h, cos_w, sin_w)


class HY41SigLIP2PatchMergerAdapter(nn.Module):
    """2x2 spatial patch merge + RMSNorm + 2-layer MLP adapter (``4608 -> 3072``)."""

    def __init__(self, config: HY41SigLIP2Config) -> None:
        super().__init__()
        self.config = config
        in_dim = config.merged_hidden_size
        self.norm_weight = nn.Parameter(torch.ones(in_dim, dtype=torch.float32))
        self.fc1 = nn.Linear(in_dim, config.text_hidden_size, bias=True)
        self.fc2 = nn.Linear(config.text_hidden_size, config.text_hidden_size, bias=True)

    def merge_and_norm(self, patches: Tensor, grid_h: int, grid_w: int) -> Tensor:
        ms = self.config.merge_size
        if grid_h <= 0 or grid_w <= 0 or grid_h % ms != 0 or grid_w % ms != 0:
            raise ValueError(
                f"[invalid_patch_grid] grid=({grid_h}, {grid_w}) must be positive and divisible "
                f"by merge_size={ms}."
            )
        if patches.shape != (grid_h * grid_w, self.config.hidden_size):
            raise ValueError(
                f"Expected patches shape {(grid_h * grid_w, self.config.hidden_size)}, "
                f"got {tuple(patches.shape)}."
            )
        if patches.is_cuda and _TRITON_AVAILABLE and ms == 2:
            return hy41_siglip2_merge_2x2_rmsnorm_triton(
                patches, self.norm_weight, grid_h, grid_w, eps=self.config.rms_norm_eps
            )
        C = self.config.hidden_size
        merged = (
            patches.view(grid_h // 2, 2, grid_w // 2, 2, C)
            .permute(0, 2, 1, 3, 4)
            .reshape((grid_h // 2) * (grid_w // 2), 4 * C)
        )
        mf = merged.to(torch.float32)
        rstd = torch.rsqrt((mf * mf).mean(dim=-1, keepdim=True) + self.config.rms_norm_eps)
        return (mf * rstd * self.norm_weight.to(torch.float32)).to(patches.dtype)

    def forward(self, patches: Tensor, grid_h: int, grid_w: int) -> Tensor:
        normed = self.merge_and_norm(patches, grid_h, grid_w)
        return self.fc2(F.gelu(self.fc1(normed)))


@dataclass(frozen=True)
class ImageSpan:
    """Validated token span and grid geometry for one image inside a multimodal sequence."""

    start_idx: int  # index of image_start token
    end_idx: int  # exclusive index right after image_end token
    grid_t: int
    grid_h: int
    grid_w: int
    num_merged_tokens: int


@dataclass(frozen=True)
class ImageAlignmentPlan:
    """Output of ``42b`` image span, 3D MRoPE position, and Engram ``ple_mask`` alignment."""

    image_spans: tuple[ImageSpan, ...]
    mrope_position_ids_3d: Tensor  # [3, S] int64: (temporal, height, width)
    ple_mask: Tensor  # [S] bool: False on visual tokens, True on text tokens


def build_hy41_image_spans_and_mrope(
    input_ids: Tensor,
    image_grid_thw: Sequence[tuple[int, int, int]],
    *,
    image_start_id: int,
    image_pad_id: int,
    image_end_id: int,
    merge_size: int = HY41_SIGLIP2_MERGE_SIZE,
) -> ImageAlignmentPlan:
    """Align ``image_*`` spans, 3D MRoPE positions, and strict Engram ``ple_mask``."""
    if input_ids.ndim != 1:
        raise ValueError(f"input_ids must be 1D [S], got {tuple(input_ids.shape)}.")
    tokens = input_ids.detach().to(device="cpu", dtype=torch.int64).tolist()
    seq_len = len(tokens)
    pos_3d = torch.zeros((3, seq_len), dtype=torch.int64, device=input_ids.device)
    ple_mask = torch.ones((seq_len,), dtype=torch.bool, device=input_ids.device)

    spans: list[ImageSpan] = []
    img_idx = 0
    cursor = 0
    logical_pos = 0

    while cursor < seq_len:
        tok = tokens[cursor]
        if tok == image_start_id:
            if img_idx >= len(image_grid_thw):
                raise ValueError("[placeholder_count_mismatch] More image spans than grid specs.")
            gt, gh, gw = image_grid_thw[img_idx]
            if gh % merge_size != 0 or gw % merge_size != 0 or gt <= 0:
                raise ValueError(
                    f"[invalid_patch_grid] Image {img_idx} grid {(gt, gh, gw)} indivisible by "
                    f"merge_size={merge_size}."
                )
            mh = gh // merge_size
            mw = gw // merge_size
            expected_pads = gt * mh * mw

            end_cursor = cursor + 1
            while end_cursor < seq_len and tokens[end_cursor] == image_pad_id:
                end_cursor += 1
            actual_pads = end_cursor - (cursor + 1)
            if end_cursor >= seq_len or tokens[end_cursor] != image_end_id:
                raise ValueError(
                    f"[misaligned_image_span] Image {img_idx} starting at {cursor} missing "
                    "closing image_end_id."
                )
            if actual_pads != expected_pads:
                raise ValueError(
                    f"[placeholder_count_mismatch] Image {img_idx} has {actual_pads} image_pad "
                    f"tokens, expected {expected_pads} for grid {(gt, gh, gw)}."
                )

            # Mask image_start, all image_pad, and image_end from Engram injection.
            ple_mask[cursor : end_cursor + 1] = False

            # Assign 3D MRoPE positions: (t, h, w).
            pos_3d[:, cursor] = logical_pos
            logical_pos += 1
            p_i = cursor + 1
            for t in range(gt):
                for h in range(mh):
                    for w in range(mw):
                        pos_3d[0, p_i] = logical_pos + t
                        pos_3d[1, p_i] = logical_pos + h
                        pos_3d[2, p_i] = logical_pos + w
                        p_i += 1
            max_extent = max(gt, mh, mw)
            pos_3d[:, end_cursor] = logical_pos + max_extent
            logical_pos += max_extent + 1

            spans.append(
                ImageSpan(
                    start_idx=cursor,
                    end_idx=end_cursor + 1,
                    grid_t=gt,
                    grid_h=gh,
                    grid_w=gw,
                    num_merged_tokens=expected_pads,
                )
            )
            cursor = end_cursor + 1
            img_idx += 1
        elif tok == image_pad_id or tok == image_end_id:
            raise ValueError(
                f"[misaligned_image_span] Unexpected visual token {tok} at position {cursor}."
            )
        else:
            pos_3d[:, cursor] = logical_pos
            logical_pos += 1
            cursor += 1

    if img_idx != len(image_grid_thw):
        raise ValueError(
            f"[placeholder_count_mismatch] Found {img_idx} image spans, expected "
            f"{len(image_grid_thw)}."
        )

    return ImageAlignmentPlan(
        image_spans=tuple(spans),
        mrope_position_ids_3d=pos_3d,
        ple_mask=ple_mask,
    )


def apply_hy41_engram_ple_mask(engram_features: Tensor, ple_mask: Tensor) -> Tensor:
    """Apply strict Engram ``ple_mask`` zeroing (exact ``+0.0`` on visual tokens)."""
    if ple_mask.ndim != 1 or engram_features.shape[0] != ple_mask.shape[0]:
        raise ValueError(
            f"Shape mismatch: engram_features {tuple(engram_features.shape)} vs "
            f"ple_mask {tuple(ple_mask.shape)}."
        )
    if engram_features.is_cuda and _TRITON_AVAILABLE:
        return hy41_engram_ple_mask_zero_triton(engram_features, ple_mask)
    shape = (ple_mask.shape[0],) + (1,) * (engram_features.ndim - 1)
    return torch.where(
        ple_mask.bool().view(shape), engram_features, torch.zeros_like(engram_features)
    )


def assert_visual_engram_zeroed(engram_features: Tensor, ple_mask: Tensor) -> None:
    """Fail-closed check ensuring every masked visual token has exact zero Engram values."""
    inv = ~ple_mask.bool()
    if inv.any():
        masked_slice = engram_features[inv]
        if (masked_slice != 0).any():
            raise ValueError(
                "[nonzero_masked_engram] Found nonzero Engram injection on visual tokens."
            )


__all__ = [
    "CONTRACT",
    "HY41_RMS_NORM_EPS",
    "HY41_SIGLIP2_HEAD_DIM",
    "HY41_SIGLIP2_HIDDEN_SIZE",
    "HY41_SIGLIP2_MERGE_SIZE",
    "HY41_SIGLIP2_NUM_HEADS",
    "HY41_SIGLIP2_NUM_LAYERS",
    "HY41_SIGLIP2_PATCH_SIZE",
    "HY41_TEXT_HIDDEN_SIZE",
    "HY41SigLIP2Config",
    "HY41SigLIP2PatchMergerAdapter",
    "ImageAlignmentPlan",
    "ImageSpan",
    "apply_hy41_engram_ple_mask",
    "assert_visual_engram_zeroed",
    "build_2d_rope_tables",
    "build_hy41_image_spans_and_mrope",
    "hy41_siglip2_2d_rope",
]
