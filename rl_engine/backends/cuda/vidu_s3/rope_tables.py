# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Strict Vidu S3 RoPE phase tables and split-half rotation (RFC #1015 row 10).

Tables are built in one Triton launch per table with ``enable_fp_fusion=False``,
so every product and sum is its own fp32 rounding, the way the released
``build_phases`` evaluates them. ``libdevice`` supplies ``exp2``/``exp``/``pow``,
``cos`` and ``sin``, so the bits are those of the released tables.

* Frequency ``256^(-2i/w)`` per pair, in the variant's op order:
  ``exp2((i * -16) * (1/w))`` (Mini Avatar), ``div_rn(1, pow(256, (i * 2) * (1/w)))``
  (Editing), ``exp(((i * -2) * (1/w)) * fp32(ln 256))`` (Pro Avatar). ``1/w`` is
  the fp32 rounding of the double ``1/w``.
* Video tables (3 axes, widths ``D/4, 3D/8, 3D/8``): raster T/H/W positions over
  one or more grids. Each grid's frames continue after the previous grid's,
  unless ``pinned`` (reference images), which holds every time position at 0.
  Grid shapes are runtime arguments, so a new chunk length does not recompile.
* Temporal tables (1 axis): position ``(start + token) * fp32(1/interpolation)``.
  The audio table is ``D/4`` wide; the segment table is one full-head row in bf16.

The rotation (``apply_rotary``) is the row-09 kernel with normalization and the
identity add switched off; see :mod:`rl_engine.backends.cuda.vidu_s3.qk_norm_rope`.

Positions are compacted by the caller: history at ``0..F-1`` and the current
chunk at ``F..``, as :func:`avatar_phase_tables` does.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from rl_engine.reference.vidu_s3.rope import RotaryPhases

_MODES = {"exp2": 0, "pow": 1, "exp": 2}
_BLOCK_TOKENS = 32
_LOG_256 = math.log(256)


@triton.jit
def _axis_frequency(local, inverse_width, MODE: tl.constexpr, LOG_BASE: tl.constexpr):
    index = local.to(tl.float32)
    if MODE == 0:
        frequency = libdevice.exp2((index * -16.0) * inverse_width)
    elif MODE == 1:
        frequency = tl.div_rn(1.0, libdevice.pow(256.0, (index * 2.0) * inverse_width))
    else:
        frequency = libdevice.exp(((index * -2.0) * inverse_width) * LOG_BASE)
    return frequency


@triton.jit
def _vs3_phase_table(
    cos_ptr,
    sin_ptr,
    start,
    n_tokens,
    grids,
    position_scale,
    HALF: tl.constexpr,
    W0: tl.constexpr,
    W1: tl.constexpr,
    W2: tl.constexpr,
    VIDEO: tl.constexpr,
    PINNED: tl.constexpr,
    MODE: tl.constexpr,
    LOG_BASE: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_P: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64) * BLOCK_T + tl.arange(0, BLOCK_T)
    pair = tl.arange(0, BLOCK_P)
    if VIDEO:
        in_time = pair < W0 // 2
        in_row = pair < (W0 + W1) // 2
        local = tl.where(in_time, pair, tl.where(in_row, pair - W0 // 2, pair - (W0 + W1) // 2))
        inverse_width = tl.where(in_time, 1.0 / W0, tl.where(in_row, 1.0 / W1, 1.0 / W2))
        frequency = _axis_frequency(local, inverse_width, MODE, LOG_BASE)
        t_pos = tl.zeros((BLOCK_T,), tl.int64)
        y_pos = tl.zeros((BLOCK_T,), tl.int64)
        x_pos = tl.zeros((BLOCK_T,), tl.int64)
        first_token = tl.zeros((), tl.int64)
        first_frame = tl.cast(start, tl.int64)
        for g in tl.static_range(len(grids)):
            frames = tl.cast(grids[g][0], tl.int64)
            height = tl.cast(grids[g][1], tl.int64)
            width = tl.cast(grids[g][2], tl.int64)
            area = height * width
            inside_token = token - first_token
            inside = (inside_token >= 0) & (inside_token < frames * area)
            if not PINNED:
                t_pos = tl.where(inside, inside_token // tl.maximum(area, 1) + first_frame, t_pos)
            y_pos = tl.where(
                inside, (inside_token // tl.maximum(width, 1)) % tl.maximum(height, 1), y_pos
            )
            x_pos = tl.where(inside, inside_token % tl.maximum(width, 1), x_pos)
            first_token += frames * area
            first_frame += frames
        position = tl.where(
            in_time[None, :],
            t_pos[:, None],
            tl.where(in_row[None, :], y_pos[:, None], x_pos[:, None]),
        ).to(tl.float32)
    else:
        frequency = _axis_frequency(pair, 1.0 / W0, MODE, LOG_BASE)
        position = ((token + start).to(tl.float32) * position_scale)[:, None]
    angle = position * frequency[None, :]
    offset = token[:, None] * HALF + pair[None, :]
    mask = (token[:, None] < n_tokens) & (pair[None, :] < HALF)
    tl.store(cos_ptr + offset, libdevice.cos(angle).to(cos_ptr.dtype.element_ty), mask)
    tl.store(sin_ptr + offset, libdevice.sin(angle).to(sin_ptr.dtype.element_ty), mask)


def _check_device(device: torch.device | str) -> torch.device:
    device = torch.device(device)
    if device.type != "cuda":
        raise ValueError("strict Vidu S3 RoPE tables need a CUDA device")
    return device


def _mode(mode: str) -> int:
    if mode not in _MODES:
        raise ValueError(f"unknown RoPE mode {mode!r}; expected one of {sorted(_MODES)}")
    return _MODES[mode]


def _launch(
    cos: torch.Tensor,
    sin: torch.Tensor,
    *,
    start: int,
    grids: tuple[tuple[int, int, int], ...],
    position_scale: float,
    widths: tuple[int, int, int],
    video: bool,
    pinned: bool,
    mode: str,
) -> None:
    tokens, half = cos.shape
    if tokens == 0:
        return
    with torch.cuda.device(cos.device):
        _vs3_phase_table[(triton.cdiv(tokens, _BLOCK_TOKENS),)](
            cos,
            sin,
            start,
            tokens,
            grids,
            position_scale,
            HALF=half,
            W0=widths[0],
            W1=widths[1],
            W2=widths[2],
            VIDEO=video,
            PINNED=pinned,
            MODE=_mode(mode),
            LOG_BASE=_LOG_256,
            BLOCK_T=_BLOCK_TOKENS,
            BLOCK_P=triton.next_power_of_2(half),
            num_warps=4,
            enable_fp_fusion=False,
        )


def video_rotary(
    grids: Sequence[tuple[int, int, int]],
    start: int,
    head_dim: int,
    device: torch.device | str,
    *,
    mode: str,
    pinned: bool = False,
) -> RotaryPhases:
    """fp32 ``[tokens, D/2]`` T/H/W tables for the grids in raster order."""
    device = _check_device(device)
    if head_dim <= 0 or head_dim % 16:
        raise ValueError("video RoPE needs a positive head_dim divisible by 16")
    _mode(mode)
    grid_tuple = tuple((int(f), int(h), int(w)) for f, h, w in grids)
    if any(min(g) < 0 for g in grid_tuple):
        raise ValueError("video grids need non-negative frames, height and width")
    if start < 0:
        raise ValueError("video RoPE start frame must be non-negative")
    tokens = sum(math.prod(g) for g in grid_tuple)
    widths = (head_dim // 4, 3 * head_dim // 8, 3 * head_dim // 8)
    cos = torch.empty((tokens, head_dim // 2), device=device, dtype=torch.float32)
    sin = torch.empty_like(cos)
    _launch(
        cos,
        sin,
        start=start,
        grids=grid_tuple,
        position_scale=1.0,
        widths=widths,
        video=True,
        pinned=pinned,
        mode=mode,
    )
    return RotaryPhases(cos, sin, widths)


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
    """``[length, dim/2]`` 1-axis table: audio interval, or one-row segment table."""
    device = _check_device(device)
    if dim <= 0 or dim % 2:
        raise ValueError("temporal RoPE needs a positive even width")
    if length < 0 or start < 0:
        raise ValueError("temporal RoPE needs non-negative start and length")
    if dtype not in (torch.float32, torch.bfloat16, torch.float16):
        raise ValueError(f"unsupported RoPE table dtype {dtype}")
    _mode(mode)
    cos = torch.empty((length, dim // 2), device=device, dtype=dtype)
    sin = torch.empty_like(cos)
    _launch(
        cos,
        sin,
        start=start,
        grids=((1, 1, 1),),
        position_scale=1.0 / interpolation,
        widths=(dim, dim, dim),
        video=False,
        pinned=False,
        mode=mode,
    )
    return RotaryPhases(cos, sin, (dim,))


def avatar_phase_tables(
    cfg,
    *,
    frames: int,
    grid: tuple[int, int],
    past_frames: int,
    past_audio: int,
    audio_tokens: int,
    reference_grids: Sequence[tuple[int, int, int]] = (),
    device: torch.device | str = "cuda",
):
    """Strict twin of :func:`rl_engine.reference.vidu_s3.block.avatar_positions`.

    Compacted positions: history video at frames ``0..past_frames-1`` and history
    audio at ``0..past_audio-1``; the current chunk continues right after them.
    Reference grids are pinned at time 0 and carry identity rows ``1..``.
    """
    from rl_engine.reference.vidu_s3.block import AvatarPositions

    mode, d = cfg.numerics.rope_mode, cfg.head_dim
    h, w = grid
    interp = cfg.rope_interpolate_factor
    refs = (
        video_rotary(reference_grids, 0, d, device, mode=mode, pinned=True)
        if reference_grids
        else None
    )
    ids = torch.tensor(
        [i for i, shape in enumerate(reference_grids, 1) for _ in range(math.prod(shape))],
        dtype=torch.long,
        device=device,
    )
    return AvatarPositions(
        video_rotary(((frames, h, w),), past_frames, d, device, mode=mode),
        temporal_rotary(
            past_audio, audio_tokens, cfg.audio_rope_width, device, mode=mode, interpolation=interp
        ),
        video_rotary(((past_frames, h, w),), 0, d, device, mode=mode),
        temporal_rotary(
            0, past_audio, cfg.audio_rope_width, device, mode=mode, interpolation=interp
        ),
        refs,
        ids,
        tuple(math.prod(s) for s in reference_grids),
    )


def apply_rotary(
    x: torch.Tensor,
    phases: RotaryPhases,
    *,
    fused: bool = False,
    low_precision: bool = False,
    output_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Strict split-half rotation of ``[T, H, D]`` or ``[B, H, T, D]``; tail channels pass."""
    from rl_engine.backends.cuda.vidu_s3.qk_norm_rope import rotate

    return rotate(x, phases, fused=fused, low_precision=low_precision, output_dtype=output_dtype)
