# SPDX-License-Identifier: Apache-2.0
"""Wan 2.1/2.2 split 3D RoPE tables (RFC #1352 row 05).

The tables follow Diffusers' ``WanRotaryPosEmbed`` at ``DIFFUSERS_REVISION`` and feed the
shared interleaved FP32 rotation in ``multi_axis_rope``. They are fixed FP32 inputs built
on the CPU, so module dtype casts, FSDP wrapping and the rollout engine see the same values.
The rotation's ``trace()`` describes the rotation only; callers record ``DIFFUSERS_REVISION``
as the table source.
"""

from __future__ import annotations

import torch

DIFFUSERS_REVISION = "423ab90580b2847998591669b8326f47b6d14d8b"
# Diffusers splits a 128-wide head as h = w = 2 * (128 // 6) = 42; the frame axis takes 44.
AXES_DIMS = (44, 42, 42)
THETA = 10000.0
MAX_SEQ_LEN = 1024


def wan_rope_positions(
    frames: int, height: int, width: int, *, start_frame: int = 0
) -> torch.Tensor:
    """CPU int64 (frame, height, width) positions of a patch grid, frame-major.

    Sizes count patches after the (1, 2, 2) patch embedding. Height and width start at zero. A
    chunk of a stream starts at ``start_frame`` and gets its rows of the whole clip's table.
    """
    for name, value in (("frames", frames), ("height", height), ("width", width)):
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(f"{name} must be an integer")
        if not 1 <= value <= MAX_SEQ_LEN:
            raise ValueError(f"{name} must be in [1, {MAX_SEQ_LEN}]")
    f = torch.arange(start_frame, start_frame + frames, device="cpu")
    h = torch.arange(height, device="cpu")
    w = torch.arange(width, device="cpu")
    ff, hh, ww = torch.meshgrid(f, h, w, indexing="ij")
    return torch.stack((ff, hh, ww), dim=-1).reshape(-1, 3)


def _axis_table(dim: int) -> tuple[torch.Tensor, torch.Tensor]:
    # Same tensors, shapes and op order as Diffusers' get_1d_rotary_pos_embed with FP64
    # frequencies: the whole [MAX_SEQ_LEN, dim / 2] table, rounded once to FP32.
    freqs = 1.0 / (THETA ** (torch.arange(0, dim, 2, dtype=torch.float64, device="cpu") / dim))
    phase = torch.outer(torch.arange(MAX_SEQ_LEN, device="cpu"), freqs)
    return phase.cos().float(), phase.sin().float()


def build_wan_rope_cos_sin(
    positions: torch.Tensor, *, device=None
) -> tuple[torch.Tensor, torch.Tensor]:
    """FP32 cos/sin tables [S, 64] for int (frame, height, width) positions [S, 3].

    Diffusers builds FP32 frequencies instead when MPS is available; these tables always
    follow its FP64 path.
    """
    if positions.dtype not in (torch.int32, torch.int64):
        raise TypeError("positions must be int32 or int64")
    if positions.ndim != 2 or positions.shape[-1] != 3:
        raise ValueError("positions must be [S, 3]")
    cpu = positions.detach().to(device="cpu", dtype=torch.int64)
    if torch.any((cpu < 0) | (cpu >= MAX_SEQ_LEN)):
        raise ValueError(f"positions must be in [0, {MAX_SEQ_LEN})")
    cos_parts, sin_parts = [], []
    for axis, dim in enumerate(AXES_DIMS):
        cos, sin = _axis_table(dim)
        cos_parts.append(cos[cpu[:, axis]])
        sin_parts.append(sin[cpu[:, axis]])
    target = positions.device if device is None else device
    return torch.cat(cos_parts, dim=-1).to(target), torch.cat(sin_parts, dim=-1).to(target)
