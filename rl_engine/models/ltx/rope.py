# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""LTX-2.5 split RoPE: positions to angles, to a table, to rotated Q and K (RFC #1208 rows 12, 13).

Reference: Lightricks/LTX-2 at c3a7efb18256cba2d76cc32f5b47811d7c9ad642 (Apache-2.0 code):
``generate_freq_grid_np``, ``generate_freqs``, ``split_freqs_cis`` and ``apply_split_rotary_emb``
in ``ltx_core/model/transformer/rope.py``. The tensor operations keep the reference's order and
dtypes, because both change bits.

Only the FP64 base grid is implemented, which the reference uses if the checkpoint header says
``frequencies_precision = "float64"``. Row 01 records that value and row 20 compares it.

The rotation is *elementwise* (``docs/contracts/ws1-numerical-precision-standard.md``). In BF16 it
rounds twice, as in the reference: ``x * cos``, and the end of ``addcmul``. Its gradient can miss
that tier behind attention, whose Q and K gradients have a few very large values. No class of such
inputs is known to be safe.

Only types, shapes, dtypes and devices are checked, and the numbers of a ``RotaryLayout``. NaN and
Inf propagate.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
import torch
import torch.nn.functional as F

from rl_engine.models.ltx.attention import HeadLayout


class RotaryInputError(ValueError):
    """Raised when positions, angles, a table or a projection do not fit together."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise RotaryInputError(message)


def _found(x: object) -> str:
    return f"{x.dtype} {tuple(x.shape)}" if isinstance(x, torch.Tensor) else type(x).__name__


def _require_fp32(x: object, name: str, axes: str, fits: bool) -> None:
    """Reject other dtypes instead of casting them, because BF16 positions give wrong angles."""
    _require(
        isinstance(x, torch.Tensor) and x.dtype == torch.float32 and x.numel() > 0 and fits,
        f"{name} must be a nonempty torch.float32 {axes} tensor, got {_found(x)}",
    )


def _half_head(heads: HeadLayout) -> int:
    _require(heads.dim_head % 2 == 0, f"dim_head must be even, got {heads}")
    return heads.dim_head // 2


@dataclass(frozen=True)
class RotaryLayout:
    """The position axes of one site and the end of its frequency grid, from the checkpoint header.

    ``max_pos`` has one value per axis, in the unit and order of the positions.
    """

    max_pos: tuple[int, ...]
    theta: float

    def __post_init__(self) -> None:
        _require(
            isinstance(self.max_pos, tuple)
            and len(self.max_pos) > 0
            and all(type(size) is int and size > 0 for size in self.max_pos),
            f"max_pos must be a tuple of positive integers, got {self.max_pos!r}",
        )
        _require(
            type(self.theta) in (int, float) and 1 < self.theta < math.inf,
            f"theta must be a finite number above 1, got {self.theta!r}",
        )


VIDEO_ROTARY = RotaryLayout((20, 2048, 2048), 10000.0)  # seconds, pixel rows, pixel columns
# Seconds, for the audio stream and for both streams of audio-video attention. As for video, these
# are the defaults of the pinned ``model_configurator.py``. Row 20 compares them with the header.
TIME_ROTARY = RotaryLayout((20,), 10000.0)


class RotaryTable(NamedTuple):
    """``cos`` and ``sin``, each ``[B, heads, T, dim_head / 2]``."""

    cos: torch.Tensor
    sin: torch.Tensor


def middle_positions(positions: torch.Tensor) -> torch.Tensor:
    """Return the ``[B, axes, T]`` middle of ``[B, axes, T, 2]`` start and end positions.

    Not checked: the order of the axes and the units, which only the values show, and whether the
    positions were cast to BF16 and back. Row 29 must keep them in FP32.
    """
    fits = isinstance(positions, torch.Tensor) and positions.ndim == 4 and positions.shape[-1] == 2
    _require_fp32(positions, "positions", "[B, axes, T, 2]", fits)
    return (positions[..., 0] + positions[..., 1]) / 2.0


def rotary_angles(middle: torch.Tensor, heads: HeadLayout, layout: RotaryLayout) -> torch.Tensor:
    """Return the FP32 ``[B, T, width / 2]`` angles of ``[B, axes, T]`` positions.

    The frequencies rise over all heads together: f0 of each axis, then f1 of each axis. Channels
    that remain get angle 0, at the front of the first head.

    Call this on the device where the positions were made and the table is used. CUDA and CPU time
    angles can differ in the last bits, and a table that was moved later is not detected.
    """
    axes = len(layout.max_pos)
    fits = isinstance(middle, torch.Tensor) and middle.ndim == 3 and middle.shape[1] == axes
    _require_fp32(middle, "middle", f"[B, {axes}, T]", fits)
    slots = heads.heads * _half_head(heads)
    count = slots // axes
    _require(count > 0, f"{heads} has no room for {axes} axes")
    exponents = np.linspace(0.0, 1.0, count, dtype=np.float64)
    grid = torch.as_tensor(np.power(layout.theta, exponents) * math.pi / 2, dtype=torch.float32)
    fractions = torch.stack([middle[:, i] / size for i, size in enumerate(layout.max_pos)], dim=-1)
    scaled = fractions.unsqueeze(-1) * 2 - 1
    angles = (grid.to(middle.device) * scaled).transpose(-1, -2).flatten(2)
    return F.pad(angles, (slots - angles.shape[-1], 0))


def rotary_table(angles: torch.Tensor, heads: HeadLayout, dtype: torch.dtype) -> RotaryTable:
    """Take cos and sin in FP32, then round once to ``dtype``, the dtype of Q and K.

    Not checked: whether the angles were cast to BF16 and back.
    """
    split = (heads.heads, _half_head(heads))
    slots = heads.width // 2
    fits = isinstance(angles, torch.Tensor) and angles.ndim == 3 and angles.shape[-1] == slots
    _require_fp32(angles, "angles", f"[B, T, {slots}]", fits)
    _require(
        isinstance(dtype, torch.dtype) and dtype.is_floating_point,
        f"dtype must be a floating-point dtype, got {dtype}",
    )
    cos, sin = (x.unflatten(-1, split).transpose(1, 2) for x in (angles.cos(), angles.sin()))
    return RotaryTable(cos.to(dtype), sin.to(dtype))


def apply_rotary(projected: torch.Tensor, table: RotaryTable, heads: HeadLayout) -> torch.Tensor:
    """Rotate normalized ``[B, T, width]`` Q or K. Channel i of a head pairs with i + dim_head / 2.

    A table with batch 1 serves all samples.

    Not checked: whether the table belongs to these tokens. For video heads, a time-only table has
    the shape of the 3D one. Rows 12 to 16 compare their tables with the pinned code.
    """
    _require(
        isinstance(projected, torch.Tensor)
        and projected.ndim == 3
        and projected.shape[-1] == heads.width
        and projected.numel() > 0
        and projected.is_floating_point(),
        f"projected must be a floating-point [B, T, {heads.width}] tensor with all heads together, "
        f"got {_found(projected)}",
    )
    _require(isinstance(table, RotaryTable), f"table must be a RotaryTable, got {_found(table)}")
    batch, tokens, _ = projected.shape
    half = _half_head(heads)
    shape = (heads.heads, tokens, half)
    for name, x in zip(table._fields, table):
        _require(
            isinstance(x, torch.Tensor)
            and x.shape in ((1, *shape), (batch, *shape))
            and x.shape == table.cos.shape
            and x.dtype == projected.dtype
            and x.device == projected.device,
            f"{name} must be {projected.dtype} [{batch} or 1, {heads.heads}, {tokens}, {half}] on "
            f"{projected.device}, with one shape for cos and sin, got {_found(x)}"
            + (f" on {x.device}" if isinstance(x, torch.Tensor) else ""),
        )
    split = projected.unflatten(-1, (heads.heads, 2, half)).transpose(1, 2)
    cos, sin = table.cos.unsqueeze(-2), table.sin.unsqueeze(-2)
    first, second = split[..., :1, :], split[..., 1:, :]
    scaled = split * cos
    rotated_first = scaled[..., :1, :].addcmul(-sin, second)
    rotated_second = scaled[..., 1:, :].addcmul(sin, first)
    return torch.cat([rotated_first, rotated_second], dim=-2).transpose(1, 2).flatten(-3)
