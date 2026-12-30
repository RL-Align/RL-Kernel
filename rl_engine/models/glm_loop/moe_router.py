# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""FP32 sigmoid router of the GLM-5.4 MoE layers (RFC #1388 row 24).

A core layer routes each token twice, with the same gate and the hidden states of each visit.
"""

import torch

from rl_engine.backends.shared.triton.gemm.det_gemm import _triton_gemm_fp32
from rl_engine.kernels.ops.pytorch.router.dsv4_router import _sum_slots

TOP_K = 8
SCALE = 2.5  # routed_scaling_factor


class _GateLogits(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden, weight):
        ctx.save_for_backward(weight)
        return _triton_gemm_fp32(hidden, weight.t())

    @staticmethod
    def backward(ctx, grad):
        (weight,) = ctx.saved_tensors
        return _triton_gemm_fp32(grad, weight), None  # LoRA training freezes the gate


def gate_logits(hidden: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """FP32 logits of all experts for BF16 ``hidden``, summed in an order that no batch changes."""
    return _GateLogits.apply(hidden, weight)


def expert_ids(logits: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
    """The experts of each token, best score plus bias first. A tie goes to the lower ID."""
    ranking = (torch.sigmoid(logits) + bias).argsort(descending=True, stable=True)
    return ranking[:, :TOP_K].clone()  # a view would keep all 256 IDs until the backward pass


def route_weights(logits: torch.Tensor, experts: torch.Tensor) -> torch.Tensor:
    """The weight of each expert, from the scores without the bias."""
    scores = torch.sigmoid(logits.gather(1, experts))
    weights = scores / (_sum_slots(scores)[:, None] + 1e-20) * SCALE
    # The division sums its gradient in the order of the layout, so the gradient gets a fixed one.
    return weights.flatten().view_as(weights)
