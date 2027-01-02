# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Strict FP32 sigmoid router that keeps the best expert groups before its top-k.

The result of a token depends on that token only. Shared by LLaDA3.0-Live and Ling-3.3-flash.
"""

from __future__ import annotations

import torch
from torch import Tensor

from rl_engine.backends.shared.triton.gemm.det_gemm import _triton_chunked_gemm_fp32
from rl_engine.kernels.ops.pytorch.router.dsv4_router import _sum_slots


class _GateLogits(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden: Tensor, weight: Tensor) -> Tensor:
        needs_hidden, needs_weight = ctx.needs_input_grad
        ctx.save_for_backward(hidden if needs_weight else None, weight if needs_hidden else None)
        return _triton_chunked_gemm_fp32(hidden, weight.t())

    @staticmethod
    def backward(ctx, grad: Tensor) -> tuple[Tensor | None, Tensor | None]:
        hidden, weight = ctx.saved_tensors
        # PyTorch rounds each gradient to the dtype of its input.
        return (
            None if weight is None else _triton_chunked_gemm_fp32(grad, weight),
            None if hidden is None else _triton_chunked_gemm_fp32(grad.t(), hidden),
        )


def gate_logits(hidden: Tensor, weight: Tensor) -> Tensor:
    """FP32 logits [T, experts] of ``hidden`` [T, H] and ``weight`` [experts, H], each BF16 or FP32.

    Every logit is a sum over H in chunks of 128, in the same order for any number of tokens.
    """
    return _GateLogits.apply(hidden, weight)


def select_experts(
    logits: Tensor, bias: Tensor, *, groups: int, kept_groups: int, top_k: int
) -> Tensor:
    """The experts [T, top_k] of each token, best score plus bias first.

    Only the ``kept_groups`` groups with the largest sum of their two best scores take part. A tie
    goes to the lowest group, then to the lowest expert.
    """
    scores = (logits.sigmoid() + bias).unflatten(1, (groups, -1))
    ranking = scores.topk(2).values.sum(-1).argsort(descending=True, stable=True)
    dropped = torch.ones_like(ranking, dtype=torch.bool).scatter_(
        1, ranking[:, :kept_groups], False
    )
    scores = scores.masked_fill(dropped[..., None], -torch.inf).flatten(1)
    order = scores.argsort(descending=True, stable=True)
    return order[:, :top_k].clone()  # a view would keep all experts until the backward pass


def route_weights(
    logits: Tensor, experts: Tensor, *, scale: float, epsilon: float, floor: bool
) -> Tensor:
    """FP32 weights [T, top_k] from the scores without the bias, normalized and scaled.

    ``epsilon`` is the smallest divisor with ``floor``, else it is added to the sum.
    """
    scores = logits.gather(1, experts).sigmoid()
    total = _sum_slots(scores)[:, None]
    weights = scores / (total.clamp_min(epsilon) if floor else total + epsilon) * scale
    # The division sums its gradient in the order of the layout, so the gradient gets a fixed one.
    return weights.flatten().view_as(weights)
