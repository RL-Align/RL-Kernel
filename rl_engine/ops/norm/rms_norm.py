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

from rl_engine.backends.shared.triton.norm.rmsnorm import RMSNormTritonOp
from rl_engine.reference.reduction import ordered


def _pair_sum(x: Tensor) -> Tensor:
    """Sum over the last dimension, which stays with size one."""
    size = x.shape[-1]
    padding = (1 << (size - 1).bit_length()) - size  # to a power of two for the ordered sum
    total = ordered.sum(F.pad(x, (0, padding)), axis=-1)[..., None]
    return total + 0.0  # -0.0 becomes 0.0, as with more zeros in the sum


class _Broadcast(torch.autograd.Function):
    """``size`` copies along the last dimension of size one. The backward is ``_pair_sum``."""

    @staticmethod
    def forward(ctx, x, size):
        return x.expand(*x.shape[:-1], size)

    @staticmethod
    def backward(ctx, gradient):
        return _pair_sum(gradient), None


def rms_norm(x: Tensor, scale: Tensor, shift: Tensor | float = 0.0, eps: float = 1e-6) -> Tensor:
    """``x / sqrt(mean(x**2) + eps) * (1 + scale) + shift`` over the last dimension.

    It runs in FP32 and rounds once to the dtype of ``x``. ``scale`` and ``shift`` are FP32. If they
    are a broadcast, PyTorch adds their gradients.
    """
    x_float = x.float()
    variance = _pair_sum(x_float.square()) / x.shape[-1]
    rstd = _Broadcast.apply(torch.rsqrt(variance + eps), x.shape[-1])
    return (x_float * rstd * (1.0 + scale) + shift).to(x.dtype)


def adarms(x: Tensor, modulation: Tensor, eps: float = 1e-6) -> tuple[Tensor, Tensor]:
    """The norm of the tokens ``[B, T, N]`` and the gate ``[B, 1, N]``, both in the dtype of ``x``.

    The FP32 ``modulation`` ``[B, 3 * N]`` holds scale, shift and gate.
    """
    _, tokens, width = x.shape
    scale_shift, gate = modulation.split((2 * width, width), dim=-1)
    scale, shift = _Broadcast.apply(scale_shift[..., None], tokens).mT.chunk(2, dim=-1)
    return rms_norm(x, scale, shift, eps), gate[:, None].to(x.dtype)


def weighted_adarms(
    x: Tensor, weight: Tensor, scale: Tensor, shift: Tensor, eps: float = 1e-6
) -> Tensor:
    """``(1 + scale) * (weight * x / sqrt(mean(x**2) + eps)) + shift`` for the tokens ``[B, T, N]``.

    ``AdaRMSNorm`` of LingBot-VLA 2.0 (RFC #1539 row 11). ``weight`` is ``[N]``, ``scale`` and
    ``shift`` are ``[B, N]``. It runs in FP32 and rounds once to the dtype of ``x``. The weight
    gradient adds the tokens of each sample first, then the samples.
    """
    samples, tokens, width = x.shape
    normed = RMSNormTritonOp()(x.float(), x.new_ones(width, dtype=torch.float32), eps=eps)
    weights = _Broadcast.apply(weight.float()[:, None], samples).mT
    factors = torch.cat([weights, scale.float(), shift.float()], dim=-1)
    weight, scale, shift = _Broadcast.apply(factors[..., None], tokens).mT.chunk(3, dim=-1)
    return ((1.0 + scale) * (weight * normed) + shift).to(x.dtype)
