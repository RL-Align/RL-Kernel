# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Strict interleaved (GPT-J pair) RoPE. The rotation runs in FP32 and rounds once."""

from __future__ import annotations

import torch
from torch import Tensor


def _rotate_pairs_fp32(x: Tensor, cos: Tensor, sin: Tensor, *, inverse: bool) -> Tensor:
    """Rotate GPT-J pairs on the last dimension in FP32 (no rounding here)."""
    half = x.shape[-1] // 2
    pairs = x.unflatten(-1, (half, 2))
    x0 = pairs[..., 0]
    x1 = pairs[..., 1]
    if inverse:
        out0 = x0 * cos + x1 * sin
        out1 = x1 * cos - x0 * sin
    else:
        out0 = x0 * cos - x1 * sin
        out1 = x1 * cos + x0 * sin
    return torch.stack((out0, out1), dim=-1).flatten(-2)


class _InterleavedRoPEFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
        rope_dim = 2 * cos.shape[-1]
        rotated = _rotate_pairs_fp32(x[..., -rope_dim:].float(), cos, sin, inverse=False)
        ctx.save_for_backward(cos, sin)
        return torch.cat((x[..., :-rope_dim], rotated.to(x.dtype)), dim=-1)

    @staticmethod
    def backward(ctx, grad_out: Tensor):
        cos, sin = ctx.saved_tensors
        rope_dim = 2 * cos.shape[-1]
        grad = _rotate_pairs_fp32(grad_out[..., -rope_dim:].float(), cos, sin, inverse=True)
        return torch.cat((grad_out[..., :-rope_dim], grad.to(grad_out.dtype)), dim=-1), None, None
