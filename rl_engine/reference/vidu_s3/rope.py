# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Golden Vidu S3 RoPE phase tables and split-half rotations (RFC #1015 rows 09/10).

The released code builds fp32 cos/sin tables in a Triton kernel with
``enable_fp_fusion=False``. This module repeats the same fp32 operation order
with eager PyTorch so that, on CUDA, every table entry is expected to match bit
for bit (the cross-check harness verifies that claim against the released
kernel). On CPU the transcendental functions differ in the last ulp, so CPU
results are a structural reference only.

Known exception (B200 cross-check, upstream 8bbc0e7f): in ``pow`` mode with a
non-dyadic inverse width (the 48-wide video axes) ``torch.pow`` on CUDA and
``libdevice.pow`` differ by up to 1 ulp in the frequency, so ``pow`` video
tables are not bitwise here (exp2/exp, and pow with widths 32/128, are). The
strict row-10 kernel owns bit equality for that case; this golden stays within
2e-6 of it.

Table layout (video, head_dim D): ``[tokens, D/2]``. Columns are pairs:
``[0, w0/2)`` time, ``[w0/2, (w0+w1)/2)`` row, rest column, with widths
``(D/4, 3D/8, 3D/8)``. Each axis block is rotated split-half: channel ``c`` in
the first half of its axis pairs with ``c + w/2``.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import NamedTuple

import torch
from torch import Tensor

LOG_BASE_256 = math.log(256)


class RotaryPhases(NamedTuple):
    cos: Tensor
    sin: Tensor
    widths: tuple[int, ...]


def _f32(value: float, device: torch.device) -> Tensor:
    return torch.tensor(value, dtype=torch.float32, device=device)


def _frequency(index: Tensor, inverse_width: Tensor, mode: str) -> Tensor:
    """fp32 frequency ``256^(-2i/w)`` in the released op order for ``mode``."""
    if mode == "exp2":
        return torch.exp2((index * -16.0) * inverse_width)
    if mode == "pow":
        exponent = (index * 2.0) * inverse_width
        # div_rn(1, pow(256, e)): an IEEE division, not a reciprocal instruction.
        return _f32(1.0, index.device) / torch.pow(_f32(256.0, index.device), exponent)
    if mode == "exp":
        exponent = (index * -2.0) * inverse_width
        return torch.exp(exponent * _f32(LOG_BASE_256, index.device))
    raise ValueError(f"unknown RoPE mode {mode!r}")


def video_positions(
    grids: Sequence[tuple[int, int, int]], start: int, *, pinned: bool, device: torch.device
) -> tuple[Tensor, Tensor, Tensor]:
    """Raster T/H/W positions; each grid's frames continue after the previous grid."""
    times, ys, xs = [], [], []
    frame_start = start
    for frames, height, width in grids:
        t = torch.arange(frames, device=device).repeat_interleave(height * width)
        y = torch.arange(height, device=device).repeat_interleave(width).repeat(frames)
        x = torch.arange(width, device=device).repeat(frames * height)
        times.append(torch.zeros_like(t) if pinned else t + frame_start)
        ys.append(y)
        xs.append(x)
        frame_start += frames
    if not times:
        empty = torch.zeros(0, dtype=torch.long, device=device)
        return empty, empty, empty
    return torch.cat(times), torch.cat(ys), torch.cat(xs)


def video_rotary(
    grids: Sequence[tuple[int, int, int]],
    start: int,
    head_dim: int,
    device: torch.device | str,
    *,
    mode: str,
    pinned: bool = False,
) -> RotaryPhases:
    device = torch.device(device)
    if head_dim <= 0 or head_dim % 16:
        raise ValueError("video RoPE needs head_dim divisible by 16")
    widths = (head_dim // 4, 3 * head_dim // 8, 3 * head_dim // 8)
    half = head_dim // 2
    pair = torch.arange(half, device=device)
    b0, b1 = widths[0] // 2, (widths[0] + widths[1]) // 2
    first, second = pair < b0, pair < b1
    local_pair = torch.where(first, pair, torch.where(second, pair - b0, pair - b1))
    inverse_width = torch.where(
        first,
        _f32(1.0 / widths[0], device),
        torch.where(second, _f32(1.0 / widths[1], device), _f32(1.0 / widths[2], device)),
    )
    freq = _frequency(local_pair.to(torch.float32), inverse_width, mode)  # [half]
    t, y, x = video_positions(grids, start, pinned=pinned, device=device)
    position = torch.where(
        first[None, :], t[:, None], torch.where(second[None, :], y[:, None], x[:, None])
    )
    angle = position.to(torch.float32) * freq[None, :]
    return RotaryPhases(torch.cos(angle), torch.sin(angle), widths)


def temporal_rotary(
    start: int,
    length: int,
    dim: int,
    device: torch.device | str,
    *,
    mode: str,
    interpolation: float = 1.0,
    dtype: torch.dtype = torch.float32,
) -> RotaryPhases:
    """1-axis table: audio interval (``dim = D/4``) or one-row full-head segment table."""
    device = torch.device(device)
    if dim <= 0 or dim % 2:
        raise ValueError("temporal RoPE needs a positive even width")
    pair = torch.arange(dim // 2, device=device).to(torch.float32)
    freq = _frequency(pair, _f32(1.0 / dim, device), mode)
    token = torch.arange(length, device=device) + start
    position = token.to(torch.float32) * _f32(1.0 / interpolation, device)
    angle = position[:, None] * freq[None, :]
    return RotaryPhases(torch.cos(angle).to(dtype), torch.sin(angle).to(dtype), (dim,))


def _fma_f32(a: Tensor, b: Tensor, c: Tensor) -> Tensor:
    """fp32 fused multiply-add via float64 (product exact; one rounding of the sum, then fp32)."""
    return (a.double() * b.double() + c.double()).to(torch.float32)


def apply_rotary(
    x: Tensor,
    phases: RotaryPhases,
    *,
    fused: bool = False,
    low_precision: bool = False,
    output_dtype: torch.dtype | None = None,
) -> Tensor:
    """Rotate ``[T, H, D]`` (token major) or ``[B, H, T, D]``; tail channels pass through."""
    if x.ndim not in (3, 4):
        raise ValueError("RoPE expects [T,H,D] or [B,H,T,D]")
    cos, sin, widths = phases
    rot = sum(widths)
    tokens = x.shape[0] if x.ndim == 3 else x.shape[2]
    if cos.shape[0] not in (1, tokens) or cos.shape[1] != rot // 2 or rot > x.shape[-1]:
        raise ValueError("RoPE table does not match tokens/head_dim")
    own = x.to(torch.float32)
    # Partner channel and table column per channel.
    starts, ws, cols = [], [], []
    axis_start = 0
    for w in widths:
        local = torch.arange(w, device=x.device)
        starts.append(torch.full((w,), axis_start, device=x.device))
        ws.append(torch.full((w,), w, device=x.device))
        cols.append(axis_start // 2 + local % (w // 2))
        axis_start += w
    start_c, width_c, col_c = torch.cat(starts), torch.cat(ws), torch.cat(cols)
    channel = torch.arange(rot, device=x.device)
    local_c = channel - start_c
    first_half = local_c < width_c // 2
    partner = torch.where(first_half, channel + width_c // 2, channel - width_c // 2)

    head = own[..., :rot]
    other = head[..., partner]
    signed_other = torch.where(first_half, -other, other)
    c = cos.to(torch.float32)[:, col_c]
    s = sin.to(torch.float32)[:, col_c]
    if x.ndim == 3:  # [T, H, D] -> broadcast over heads
        c, s = c[:, None, :], s[:, None, :]
    if low_precision:
        cos_term, sin_term = head * c, signed_other * s
        if x.dtype != torch.float32:
            cos_term = cos_term.to(x.dtype).to(torch.float32)
            sin_term = sin_term.to(x.dtype).to(torch.float32)
        value = cos_term + sin_term
        if x.dtype != torch.float32:
            value = value.to(x.dtype).to(torch.float32)
    elif fused:
        value = _fma_f32(head, c, signed_other * s)
    else:
        value = head * c + signed_other * s
    out = torch.cat((value, own[..., rot:]), dim=-1)
    return out.to(output_dtype or x.dtype)
