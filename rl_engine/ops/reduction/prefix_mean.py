# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Mean over the valid tokens of a prefix with the rounding points of ``value_from_prefix`` in RLinf
926e01da (Apache-2.0)."""

from torch import Tensor

from rl_engine.backends.cuda.gemm.fp32_linear import fp32_linear


def prefix_mean(prefix_out: Tensor, prefix_mask: Tensor) -> Tensor:
    """BF16 mean ``[B, N]`` of the BF16 tokens ``[B, T, N]`` where the bool mask ``[B, T]`` is set.

    The sum runs in FP32 in the order of the tokens, so padding adds zeros and changes no bit.
    The sum, the token count and the quotient each round to BF16.
    """
    tokens = prefix_out.masked_fill(~prefix_mask[..., None], 0).float()
    total = fp32_linear(tokens.mT, tokens.new_ones(1, tokens.shape[1]))[..., 0]
    return total.bfloat16() / prefix_mask.sum(1, keepdim=True)
