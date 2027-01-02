# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Strict RoPE on interleaved input pairs. The rotation runs in FP32 and rounds once."""

from __future__ import annotations

import torch
from torch import Tensor


def interleaved_rope(
    rows: Tensor, positions: Tensor, *, width: int, theta: float, halves: bool
) -> Tensor:
    """Rotate the last ``width`` channels of ``rows`` [T, heads, D] by ``positions`` [T].

    Pair i is channels 2i and 2i + 1. With ``halves`` the output holds all first members and then
    all second members, as ``_rotate`` of LLaDA3.0-Live writes it, else the pairs stay in place.
    Every angle comes from its own FP32 position and frequency, so a token has the same bits in any
    batch and at any offset.
    """
    exponents = torch.arange(0, width, 2, device=rows.device, dtype=torch.float32)
    frequencies = theta ** (-exponents / width)
    angles = positions[:, None, None].float() * frequencies
    cos, sin = angles.cos(), angles.sin()
    kept, turned = rows.split((rows.shape[-1] - width, width), -1)
    first, second = turned.float().unflatten(-1, (-1, 2)).unbind(-1)
    pairs = (first * cos - second * sin, second * cos + first * sin)
    rotated = torch.cat(pairs, -1) if halves else torch.stack(pairs, -1).flatten(-2)
    return torch.cat((kept, rotated.to(rows.dtype)), -1)
