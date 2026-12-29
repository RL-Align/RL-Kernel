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
    out_dtype: torch.dtype = torch.bfloat16,
) -> Tensor:
    """``x @ weight.T + bias + scale * (x @ A.T) @ B.T`` with the rounding points of PEFT.

    The base output rounds to BF16 before LoRA is added. FP32 factors keep LoRA in FP32 up to the
    rounding of the sum. With BF16 factors every product, the scaled output and the sum round to
    BF16. A weight that stacks several projections, such as Q, K and V, takes one pair ``(A, B)``
    for each of them, in the same order.
    """
    dtype = adapters[0][0].dtype
    project = token_linear if dtype == torch.bfloat16 else fp32_linear
    hidden = x.to(dtype)
    delta = torch.cat([project(project(hidden, a), b) for a, b in adapters], dim=-1)
    return (token_linear(x, weight, bias) + delta * scale).to(out_dtype)
