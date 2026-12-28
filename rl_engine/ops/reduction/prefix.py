# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Mean over the valid tokens of a prefix with the rounding points of ``value_from_prefix`` in RLinf
926e01da (Apache-2.0)."""

import torch
import torch.nn.functional as F
from torch import Tensor


def prefix_mean(prefix_out: Tensor, prefix_mask: Tensor) -> Tensor:
    """BF16 mean ``[B, N]`` of the BF16 tokens ``[B, T, N]`` where the bool mask ``[B, T]`` is set.

    The sum, the token count and the quotient each round to BF16. An FP32 sum can round to the other
    side of a midpoint, so the sum runs in FP64, over the same pairs of tokens for every batch size.
    """
    total = prefix_out.masked_fill(~prefix_mask[..., None], 0).double()
    while total.shape[1] > 1:
        total = F.pad(total, (0, 0, 0, total.shape[1] % 2))
        total = total[:, ::2] + total[:, 1::2]
    # A cast from FP64 to BF16 rounds twice, to FP32 first.
    significand, exponent = torch.frexp(total[:, 0])
    total = torch.ldexp((significand * 256).round(), exponent - 8).bfloat16()
    return total / prefix_mask.sum(1, keepdim=True)
