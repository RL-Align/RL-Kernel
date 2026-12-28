# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""RMSNorm with a stored offset from one, and its adaptive form (RFC #1538 row 11).

Formula and rounding points of ``RMSNorm`` in RLinf 926e01da (Apache-2.0). PyTorch adds in an order
that depends on the shape and layout of the call, also in the backward of a broadcast. A product of
``fp32_linear`` with ones takes the place of both.
"""

import torch
from torch import Tensor

from rl_engine.backends.cuda.gemm.fp32_linear import fp32_linear


def rms_norm(x: Tensor, scale: Tensor, shift: Tensor | float = 0.0, eps: float = 1e-6) -> Tensor:
    """``x / rms(x) * (1 + scale) + shift`` over the last dimension, in FP32 and rounded once to the
    dtype of ``x``. ``scale`` and ``shift`` are FP32. If they are a broadcast, PyTorch adds their
    gradients."""
    x_float = x.float()
    ones = x_float.new_ones(1, x.shape[-1])
    variance = fp32_linear(x_float.square(), ones) / x.shape[-1]
    inverse_rms = fp32_linear(torch.rsqrt(variance + eps), ones.mT)
    return (x_float * inverse_rms * (1.0 + scale) + shift).to(x.dtype)


def adarms(x: Tensor, modulation: Tensor, eps: float = 1e-6) -> tuple[Tensor, Tensor]:
    """The norm of the tokens ``[B, T, N]`` and the gate ``[B, 1, N]``, both in the dtype of ``x``.

    The FP32 ``modulation`` ``[B, 3 * N]`` holds scale, shift and gate.
    """
    _, tokens, width = x.shape
    scale_shift, gate = modulation.split((2 * width, width), dim=-1)
    copies = fp32_linear(scale_shift[..., None], modulation.new_ones(tokens, 1)).mT
    scale, shift = copies.chunk(2, dim=-1)
    return rms_norm(x, scale, shift, eps), gate[:, None].to(x.dtype)
