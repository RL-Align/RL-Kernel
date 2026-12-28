# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""RMSNorm with a stored offset from one, and its adaptive form (RFC #1538 row 11).

Formula and rounding points of ``RMSNorm`` in RLinf 926e01da (Apache-2.0). PyTorch adds in an order
that depends on the shape and layout of the call, also in the backward of a broadcast. Here both
add in pairs, which also keeps the error of a long FP32 sum small.
"""

import torch
import torch.nn.functional as F
from torch import Tensor

from rl_engine.reference.reduction import ordered


def _pair_sum(x: Tensor, dim: int) -> Tensor:
    """Sum over ``dim``, which stays with size one."""
    size = x.shape[dim]
    padding = (1 << (size - 1).bit_length()) - size  # to a power of two for the ordered sum
    return ordered.sum(F.pad(x.movedim(dim, -1), (0, padding)), axis=-1).unsqueeze(dim)


class _Broadcast(torch.autograd.Function):
    """Copies along the dimension ``dim`` of size one. The backward is ``_pair_sum``."""

    @staticmethod
    def forward(ctx, x, dim, size):
        ctx.dim = dim
        return x.repeat_interleave(size, dim)

    @staticmethod
    def backward(ctx, gradient):
        return _pair_sum(gradient, ctx.dim), None, None


def rms_norm(x: Tensor, scale: Tensor, shift: Tensor | float = 0.0, eps: float = 1e-6) -> Tensor:
    """``x / sqrt(mean(x**2) + eps) * (1 + scale) + shift`` over the last dimension.

    It runs in FP32 and rounds once to the dtype of ``x``. ``scale`` and ``shift`` are FP32. If they
    are a broadcast, PyTorch adds their gradients.
    """
    x_float = x.float()
    variance = _pair_sum(x_float.square(), -1) / x.shape[-1]
    rstd = _Broadcast.apply(torch.rsqrt(variance + eps), -1, x.shape[-1])
    return (x_float * rstd * (1.0 + scale) + shift).to(x.dtype)


def adarms(x: Tensor, modulation: Tensor, eps: float = 1e-6) -> tuple[Tensor, Tensor]:
    """The norm of the tokens ``[B, T, N]`` and the gate ``[B, 1, N]``, both in the dtype of ``x``.

    The FP32 ``modulation`` ``[B, 3 * N]`` holds scale, shift and gate.
    """
    width = x.shape[-1]
    scale_shift, gate = modulation[:, None].split((2 * width, width), dim=-1)
    scale, shift = _Broadcast.apply(scale_shift, 1, x.shape[1]).chunk(2, dim=-1)
    return rms_norm(x, scale, shift, eps), gate.to(x.dtype)
