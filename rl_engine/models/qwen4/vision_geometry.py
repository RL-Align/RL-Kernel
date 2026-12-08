# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Vision grid helpers for Qwen4 ViT (QW4-57).

Arithmetic follows Hugging Face ``transformers.vision_utils`` helpers used by
``Qwen4MoeVisionModel`` (interpolation, 2-axis rotary positions, packed
``cu_seqlens``). Kept local so RL-Kernel does not depend on transformers>=5.26.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor


def vision_cu_seqlens(grid_thw: Tensor, *, merge_temporal: bool = False) -> Tensor:
    """Cumulative token lengths for packed vision attention.

    ``grid_thw`` is ``[N, 3]`` = (T, H, W) patch grids. Default matches Qwen4:
    each temporal frame is its own attention segment
    (``seqlens = repeat_interleave(H*W, T)``).
    """
    if grid_thw.ndim != 2 or grid_thw.shape[-1] != 3:
        raise ValueError(f"grid_thw must be [N, 3], got {tuple(grid_thw.shape)}")
    dtype = grid_thw.dtype if torch.jit.is_tracing() else torch.int32
    if merge_temporal:
        seqlens = grid_thw[:, 0] * grid_thw[:, 1] * grid_thw[:, 2]
    else:
        seqlens = torch.repeat_interleave(grid_thw[:, 1] * grid_thw[:, 2], grid_thw[:, 0])
    return F.pad(seqlens.cumsum(dim=0, dtype=dtype), (1, 0), value=0)


def vision_position_ids(grid_thw: Tensor, spatial_merge_size: int) -> Tensor:
    """2-axis (h, w) rotary positions in spatial-merge block order.

    Returns ``[total_tokens, 2]`` int64. Temporal frames repeat the same h/w
    pattern ``T`` times (Qwen4 / Qwen3-VL style).
    """
    if spatial_merge_size < 1:
        raise ValueError(f"spatial_merge_size must be >= 1, got {spatial_merge_size}")
    device = grid_thw.device
    merge = int(spatial_merge_size)
    chunks: list[Tensor] = []
    for t, h, w in grid_thw.tolist():
        t, h, w = int(t), int(h), int(w)
        if h % merge != 0 or w % merge != 0:
            raise ValueError(f"grid H/W must be divisible by merge={merge}, got {(h, w)}")
        hpos_ids, wpos_ids = torch.meshgrid(
            torch.arange(h, device=device),
            torch.arange(w, device=device),
            indexing="ij",
        )
        block_shape = (h // merge, merge, w // merge, merge)
        hpos_ids = hpos_ids.reshape(block_shape).transpose(1, 2).flatten()
        wpos_ids = wpos_ids.reshape(block_shape).transpose(1, 2).flatten()
        chunks.append(torch.stack([hpos_ids, wpos_ids], dim=-1).repeat(t, 1))
    return torch.cat(chunks, dim=0)


def _axis_taps_weights(
    index: Tensor,
    size: Tensor,
    side: int,
    *,
    mode: str,
    align_corners: bool,
) -> tuple[Tensor, Tensor]:
    index = index.to(torch.float32)
    if align_corners:
        src = index * (side - 1) / torch.clamp(size - 1, min=1)
    else:
        src = (index + 0.5) * side / size - 0.5
    floor = torch.floor(src)
    if mode == "bilinear":
        offsets = torch.arange(0, 2, device=index.device)
    elif mode == "bicubic":
        offsets = torch.arange(-1, 3, device=index.device)
    else:
        raise ValueError(f"unsupported interpolation mode {mode!r}")
    raw_taps = floor.long()[:, None] + offsets
    taps = raw_taps.clamp(0, side - 1)
    distance = (src[:, None] - floor[:, None] - offsets).abs()
    if mode == "bilinear":
        weights = (1 - distance).clamp(min=0)
    else:
        a = -0.75
        near = ((a + 2) * distance - (a + 3)) * distance * distance + 1
        far = ((a * distance - 5 * a) * distance + 8 * a) * distance - 4 * a
        weights = torch.where(distance <= 1, near, far)
    return taps, weights


def vision_interpolation_indices_and_weights(
    grid_thw: Tensor,
    num_grid_per_side: int,
    *,
    mode: str = "bilinear",
    align_corners: bool = True,
    spatial_merge_size: int = 2,
) -> tuple[Tensor, Tensor]:
    """Resample a square ``num_grid_per_side²`` pos-embed table onto each grid.

    Returns ``(indices, weights)`` with shape ``[total_patches, n_taps]``
    (``n_taps=4`` for bilinear). Matches HF
    ``get_vision_interpolation_indices_and_weights``.
    """
    side = int(num_grid_per_side)
    merge = int(spatial_merge_size)
    device = grid_thw.device

    counts = grid_thw[:, 0] * grid_thw[:, 1] * grid_thw[:, 2]
    heights = torch.repeat_interleave(grid_thw[:, 1], counts)
    widths = torch.repeat_interleave(grid_thw[:, 2], counts)
    starts = torch.repeat_interleave(F.pad(counts.cumsum(0)[:-1], (1, 0)), counts)
    within = (torch.arange(int(counts.sum().item()), device=device) - starts) % (heights * widths)

    blocks_w = widths // merge
    in_col = within % merge
    in_row = (within // merge) % merge
    block_col = (within // (merge * merge)) % blocks_w
    block_row = within // (merge * merge * blocks_w)
    row = block_row * merge + in_row
    col = block_col * merge + in_col

    h_taps, h_weights = _axis_taps_weights(
        row, heights, side, mode=mode, align_corners=align_corners
    )
    w_taps, w_weights = _axis_taps_weights(
        col, widths, side, mode=mode, align_corners=align_corners
    )
    n = h_taps.shape[1]
    indices = (h_taps[:, :, None] * side + w_taps[:, None, :]).reshape(-1, n * n)
    weights = (h_weights[:, :, None] * w_weights[:, None, :]).reshape(-1, n * n)
    return indices, weights
