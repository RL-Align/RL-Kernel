# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Golden Vidu S3 RoPE phase tables and split-half rotations (RFC #1015 rows 09/10).

The released code builds fp32 cos/sin tables in a Triton kernel with
``enable_fp_fusion=False``. This module repeats the same fp32 operation order
with eager PyTorch so that, on CUDA, every table entry is expected to match bit
for bit (the cross-check harness verifies that claim against the released
kernel). On CPU the transcendental functions differ in the last ulp, so CPU
results are a structural reference only.

``pow`` mode needs care. The released kernel calls ``libdevice.pow`` with
``enable_fp_fusion=False``, so the multiplies and adds inside libdevice stay
separate roundings. ``torch.pow`` runs the same library code built by nvcc with
FMA contraction, which differs by 1 ulp in about a third of the exponents (B200
probe, 2026-12-08; this golden used ``torch.pow`` until then and missed 26 of
the 48-wide frequencies). :func:`pow256_f32` therefore spells the uncontracted
evaluation out for base 256, where the logarithm is the constant ``8 ln 2``.

Table layout (video, head_dim D): ``[tokens, D/2]``. Columns are pairs:
``[0, w0/2)`` time, ``[w0/2, (w0+w1)/2)`` row, rest column, with widths
``(D/4, 3D/8, 3D/8)``. Each axis block is rotated split-half: channel ``c`` in
the first half of its axis pairs with ``c + w/2``.
"""

from __future__ import annotations

import math
import struct
from collections.abc import Sequence
from typing import NamedTuple

import torch
from torch import Tensor

from rl_engine.kernels.ops.pytorch.indexer.indexer_q import _fma_f32 as fma_f32

LOG_BASE_256 = math.log(256)


def _bits_f32(bits: int) -> float:
    return struct.unpack("<f", struct.pack("<I", bits))[0]


# Cody-Waite split of ln 2 for the logarithm (ln2_hi has 16 significant bits, so
# 8 * ln2_hi and 8 * ln2_lo are exact) and for the exp reduction.
_LOG_LN2_HI = _bits_f32(0x3F317200)
_LOG_LN2_LO = _bits_f32(0x35BFBE8E)
_EXP_LOG2E = _bits_f32(0x3FB8AA3B)
_EXP_LN2_HI = _bits_f32(0x3F317218)
_EXP_LN2_LO = _bits_f32(0xB102E308)


class RotaryPhases(NamedTuple):
    cos: Tensor
    sin: Tensor
    widths: tuple[int, ...]


def _f32(value: float, device: torch.device) -> Tensor:
    return torch.tensor(value, dtype=torch.float32, device=device)


def pow256_f32(exponent: Tensor) -> Tensor:
    """``256 ** e`` for fp32 ``e`` in ``[0, 1)`` as uncontracted fp32 ``powf`` computes it.

    Every line below is one fp32 rounding (eager ops never fuse); ``fma_f32`` is a
    correctly rounded fp32 fma and ``torch.exp2`` is the ``ex2.approx`` instruction
    on CUDA. ``log(256)`` is carried as the double-float ``(hi, lo)``; ``e * log``
    is a double-float product; ``exp`` reduces by ``j = trunc(p * log2 e)`` with a
    two-step Cody-Waite ``ln 2``, scales ``ex2`` by ``2**j`` and adds ``exp * lo``
    with one fma. The phase-table exponents ``2i/w`` stay inside ``[0, 1)``.
    """
    e = exponent.to(torch.float32)
    dev = e.device
    log_hi_part, log_lo_part = _f32(8 * _LOG_LN2_HI, dev), _f32(8 * _LOG_LN2_LO, dev)
    log_hi = log_hi_part + log_lo_part
    log_lo = (log_hi_part - log_hi) + log_lo_part
    zero = torch.zeros_like(e)
    product_hi = e * log_hi
    product_err = fma_f32(e, log_hi.expand_as(e), -product_hi)
    product_err = fma_f32(e, log_lo.expand_as(e), product_err)
    product_err = fma_f32(zero, log_hi.expand_as(e), product_err)
    hi = product_hi + product_err
    lo = (product_hi - hi) + product_err
    log2e = _f32(_EXP_LOG2E, dev)
    j = torch.trunc(hi * log2e)
    reduced = fma_f32(j, _f32(-_EXP_LN2_HI, dev).expand_as(e), hi)
    reduced = fma_f32(j, _f32(-_EXP_LN2_LO, dev).expand_as(e), reduced)
    scale = ((j.to(torch.int32) + 127) << 23).view(torch.float32)
    power = torch.exp2(reduced * log2e) * scale
    return torch.where(torch.isinf(power), power, fma_f32(power, lo, power))


def _frequency(index: Tensor, inverse_width: Tensor, mode: str) -> Tensor:
    """fp32 frequency ``256^(-2i/w)`` in the released op order for ``mode``."""
    if mode == "exp2":
        return torch.exp2((index * -16.0) * inverse_width)
    if mode == "pow":
        exponent = (index * 2.0) * inverse_width
        # div_rn(1, pow(256, e)): an IEEE division, not a reciprocal instruction.
        return _f32(1.0, index.device) / pow256_f32(exponent)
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


def _fma_with_grad(a: Tensor, b: Tensor, c: Tensor) -> Tensor:
    """``fma_f32`` with the gradient of ``a * b + c``.

    ``fma_f32`` corrects its rounding with ``torch.nextafter``, which has no backward in
    PyTorch 2.10, so the correction is added as a constant.
    """
    value = (a.double() * b.double() + c.double()).float()
    with torch.no_grad():
        exact = fma_f32(a, b, c)
        step = exact - value  # exact: zero or one FP32 ulp
    return torch.where(exact != value, value + step, value)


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
        value = _fma_with_grad(head, c, signed_other * s)
    else:
        value = head * c + signed_other * s
    out = torch.cat((value, own[..., rot:]), dim=-1)
    return out.to(output_dtype or x.dtype)
