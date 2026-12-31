# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""The gated FFN of Cosmos3-Nano (RFC #1476 row 26)."""

from torch import Tensor

from rl_engine.backends.cuda.activation.swiglu_two_roundings import swiglu_two_roundings
from rl_engine.backends.cuda.gemm.token_linear import token_linear


def swiglu_ffn(x: Tensor, gate_weight: Tensor, up_weight: Tensor, down_weight: Tensor) -> Tensor:
    """``down(SiLU(gate(x)) * up(x))`` in BF16, rounded after SiLU and after the product.

    For one matrix with the gate first, as in SGLang, pass its halves ``*gate_up.chunk(2)``.
    One product with the whole matrix would round the input gradient once instead of per half.
    """
    product = swiglu_two_roundings(token_linear(x, gate_weight), token_linear(x, up_weight))
    return token_linear(product, down_weight)
