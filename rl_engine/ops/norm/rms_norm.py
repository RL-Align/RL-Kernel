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


def rms_norm(
    x: Tensor,
    scale: Tensor,
    shift: Tensor | float = 0.0,
    eps: float = 1e-6,
    weight: Tensor | float = 1.0,
) -> Tensor:
    """``x / sqrt(mean(x**2) + eps) * weight * (1 + scale) + shift`` over the last dimension.

    It runs in FP32 and rounds once to the dtype of ``x``. ``scale``, ``shift`` and ``weight`` are
    FP32. The gradient of a stored ``scale`` ``[N]`` adds the tokens of each sample, then the
    samples. PyTorch adds that of any other broadcast.
    """
    scale = 1.0 + scale
    if scale.ndim == 1:
        for size in x.shape[:-1]:
            scale = _Broadcast.apply(scale[..., None], size).mT
    x_float = x.float()
    variance = _pair_sum(x_float.square()) / x.shape[-1]
    rstd = _Broadcast.apply(torch.rsqrt(variance + eps), x.shape[-1])
    return (x_float * rstd * weight * scale + shift).to(x.dtype)


def adarms(
    x: Tensor, modulation: Tensor, eps: float = 1e-6, weight: Tensor | None = None
) -> tuple[Tensor, Tensor]:
    """The norm of the tokens ``[B, T, N]`` and the gate ``[B, 1, N]``, both in the dtype of ``x``.

    ``modulation`` ``[B, 3 * N]`` holds scale, shift and gate. With ``[B, 2 * N]`` the gate is
    empty. The gradient of ``weight`` ``[N]`` adds the tokens of each sample, then the samples.
    """
    samples, tokens, width = x.shape
    factors, gate = modulation.tensor_split([2 * width], dim=-1)
    factors = factors.float()
    if weight is not None:
        weights = _Broadcast.apply(weight.float()[:, None], samples).mT
        factors = torch.cat([factors, weights], dim=-1)
    scale, shift, *rest = _Broadcast.apply(factors[..., None], tokens).mT.split(width, dim=-1)
    return rms_norm(x, scale, shift, eps, *rest), gate[:, None].to(x.dtype)
