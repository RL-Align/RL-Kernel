# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Linear layer with unmerged LoRA factors, for the rollout and the trainer."""

from collections.abc import Sequence

import torch
from torch import Tensor

from rl_engine.backends.cuda.gemm.fp32_linear import fp32_linear
from rl_engine.backends.cuda.gemm.token_linear import token_linear


def lora_linear(
    x: Tensor,
    weight: Tensor,
    adapters: Sequence[tuple[Tensor, Tensor]],
    scale: float,
    bias: Tensor | None = None,
    *,
    lora_dtype: torch.dtype,
    out_dtype: torch.dtype = torch.bfloat16,
) -> Tensor:
    """``x @ weight.T + bias + (x @ A.T @ B.T) * scale`` with the rounding points of PEFT.

    The base output rounds to BF16 before LoRA is added. ``lora_dtype`` is the precision of the
    factors, and factors of another dtype raise. FP32 keeps LoRA in FP32 up to the rounding of the
    sum. With BF16 every product, the scaled output and the sum round to BF16. A weight that stacks
    several projections, such as Q, K and V, takes one pair ``(A, B)`` for each of them, in the
    same order.
    """
    project = token_linear if lora_dtype == torch.bfloat16 else fp32_linear
    hidden = x.to(lora_dtype)
    delta = torch.cat([project(project(hidden, a), b) for a, b in adapters], dim=-1)
    return (token_linear(x, weight, bias) + delta * scale).to(out_dtype)
