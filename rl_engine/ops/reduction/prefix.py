# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Mean over the valid tokens of a prefix with the rounding points of ``value_from_prefix`` in RLinf
926e01da (Apache-2.0)."""

import torch
import torch.nn.functional as F
from torch import Tensor

from rl_engine.reference.reduction import ordered


def prefix_mean(prefix_out: Tensor, prefix_mask: Tensor) -> Tensor:
    """BF16 mean ``[B, N]`` of the BF16 tokens ``[B, T, N]`` where the bool mask ``[B, T]`` is set.

    The sum, the token count and the quotient each round to BF16. An FP32 sum can round to the other
    side of a midpoint, so the sum runs in FP64. It adds the valid tokens in pairs, in their order,
    so batch size and padding change no bit.
    """
    tokens = prefix_out.shape[1]
    padding = (1 << (tokens - 1).bit_length()) - tokens  # to a power of two for the ordered sum
    invalid, order = (~prefix_mask).sort(dim=1, stable=True)
    # Adding -0.0 changes no bit, while 0.0 would turn a sum of -0.0 into 0.0.
    terms = prefix_out.take_along_dim(order[..., None], 1).masked_fill(invalid[..., None], -0.0)
    total = ordered.sum(F.pad(terms, (0, 0, 0, padding), value=-0.0).double(), axis=1)
    # A cast from FP64 to BF16 rounds twice, to FP32 first.
    significand, exponent = torch.frexp(total)
    total = torch.ldexp((significand * 256).round(), exponent - 8).bfloat16()
    # A single sample on the CPU would divide by the exact count.
    return total / prefix_mask.sum(1, keepdim=True).bfloat16()
