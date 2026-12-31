# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Bias-free Qwen-Image 2.1 FFN (RFC #1475, row 10)."""

import torch
from torch import Tensor

from rl_engine.backends.cuda.activation.swiglu_two_roundings import swiglu_two_roundings
from rl_engine.backends.cuda.gemm.token_linear import token_linear

HIDDEN = 4096
INTERMEDIATE = 12288


def swiglu_ffn(
    x: Tensor,
    gate_weight: Tensor,
    proj_weight: Tensor,
    out_weight: Tensor,
    *,
    backend: str = "triton",
) -> Tensor:
    """Compute out(SiLU(gate(x)) * proj(x)) with separate row-09 projections."""
    if x.ndim < 2 or x.size(-1) != HIDDEN or not x.numel():
        raise ValueError(f"swiglu_ffn requires nonempty x[..., {HIDDEN}]")
    if x.dtype != torch.bfloat16:
        raise TypeError("swiglu_ffn requires bfloat16 x")
    for name, weight, shape in (
        ("gate", gate_weight, (INTERMEDIATE, HIDDEN)),
        ("proj", proj_weight, (INTERMEDIATE, HIDDEN)),
        ("out", out_weight, (HIDDEN, INTERMEDIATE)),
    ):
        if weight.shape != shape or weight.device != x.device:
            raise ValueError(f"swiglu_ffn requires {name} weight of shape {shape} on {x.device}")
        if weight.dtype != torch.bfloat16:
            raise TypeError(f"swiglu_ffn requires bfloat16 {name} weight")

    # Let inference release both projections before allocating the output.
    hidden = swiglu_two_roundings(
        token_linear(x, gate_weight, backend=backend),
        token_linear(x, proj_weight, backend=backend),
        width=INTERMEDIATE,
    )
    return token_linear(hidden, out_weight, backend=backend)
