# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""The two RMSNorm forms of pi0.5 in FP32 with one rounding (RFC #1538 row 11).

Formula and rounding points of ``RMSNorm`` in RLinf 926e01da (Apache-2.0).
"""

from torch import Tensor

from rl_engine.backends.cuda.gemm.fp32_linear import fp32_linear
from rl_engine.backends.shared.triton.norm.rmsnorm import rmsnorm_triton


def rms_norm(x: Tensor, scale: Tensor) -> Tensor:
    """Norm of the BF16 tokens ``[..., N]``. The FP32 ``scale`` ``[N]`` is stored minus one."""
    # Given BF16 tokens, the kernel rounds a few outputs in a million the other way.
    normed = rmsnorm_triton(x.reshape(-1, x.shape[-1]).float(), 1.0 + scale)
    return normed.view_as(x).to(x.dtype)


def adaptive_rms_norm(x: Tensor, modulation: Tensor) -> tuple[Tensor, Tensor]:
    """Norm of the BF16 tokens ``[B, T, N]`` and the BF16 gate ``[B, 1, N]``.

    The FP32 ``modulation`` ``[B, 3 * N]`` holds scale, shift and gate.
    """
    _, tokens, width = x.shape
    normed = rmsnorm_triton(x.reshape(-1, width).float(), modulation.new_ones(width)).view_as(x)
    scale_shift, gate = modulation.split((2 * width, width), dim=-1)
    # A product with ones instead of a broadcast: its backward adds the tokens in a fixed order.
    copies = fp32_linear(scale_shift[..., None], modulation.new_ones(tokens, 1)).mT
    scale, shift = copies.chunk(2, dim=-1)
    return (normed * (1.0 + scale) + shift).to(x.dtype), gate[:, None].to(x.dtype)
