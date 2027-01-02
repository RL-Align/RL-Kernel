# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Strict RoPE on interleaved input pairs. The rotation runs in FP32 and rounds once."""

from __future__ import annotations

import torch
from torch import Tensor


def _rotate_pairs(rows: Tensor, cos: Tensor, sin: Tensor, halves: bool) -> Tensor:
    first, second = rows.float().unflatten(-1, (-1, 2)).unbind(-1)
    rotated = (first * cos - second * sin, second * cos + first * sin)
    joined = torch.cat(rotated, -1) if halves else torch.stack(rotated, -1).flatten(-2)
    return joined.to(rows.dtype)


def _unrotate_pairs(grad: Tensor, cos: Tensor, sin: Tensor, halves: bool) -> Tensor:
    wide = grad.float()
    first, second = wide.chunk(2, -1) if halves else wide.unflatten(-1, (-1, 2)).unbind(-1)
    pairs = (first * cos + second * sin, second * cos - first * sin)
    return torch.stack(pairs, -1).flatten(-2).to(grad.dtype)


class _InterleavedRoPE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, rows: Tensor, cos: Tensor, sin: Tensor, halves: bool) -> Tensor:
        ctx.save_for_backward(cos, sin)
        ctx.halves = halves
        kept = rows.shape[-1] - 2 * cos.shape[-1]
        return torch.cat((rows[..., :kept], _rotate_pairs(rows[..., kept:], cos, sin, halves)), -1)

    @staticmethod
    def backward(ctx, grad: Tensor) -> tuple[Tensor, None, None, None]:
        cos, sin = ctx.saved_tensors
        kept = grad.shape[-1] - 2 * cos.shape[-1]
        rotated = _unrotate_pairs(grad[..., kept:], cos, sin, ctx.halves)
        return torch.cat((grad[..., :kept], rotated), -1), None, None, None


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
    return _InterleavedRoPE.apply(rows, angles.cos(), angles.sin(), halves)
