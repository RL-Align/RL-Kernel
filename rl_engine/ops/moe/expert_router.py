# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Stable top-4 sigmoid routing for LingBot-VLA 2.0 (RFC #1539, row 13)."""

from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass(frozen=True)
class ExpertRoutePlan:
    """Rows sorted by (expert, token, slot), including empty expert ranges."""

    perm: Tensor  # [4*T] dispatched row -> token * 4 + slot
    inv: Tensor  # [T, 4] (token, slot) -> dispatched row
    expert_offsets: Tensor  # int32 [33], exclusive end at offsets[e + 1]

    @property
    def token(self) -> Tensor:
        return self.perm // 4


@dataclass(frozen=True)
class ExpertRouterResult:
    logits: Tensor
    indices: Tensor
    weights: Tensor
    weights_fp32: Tensor
    plan: ExpertRoutePlan


def _plan(indices: Tensor) -> ExpertRoutePlan:
    # The DSv4 RoutePlan fixes both row count and token decoding to six slots.
    experts, perm = indices.flatten().sort(stable=True)
    bounds = torch.arange(33, device=indices.device)
    offsets = torch.searchsorted(experts, bounds, out_int32=True)
    inv = torch.empty_like(perm)
    inv.scatter_(0, perm, torch.arange(perm.numel(), device=indices.device))
    return ExpertRoutePlan(perm, inv.view_as(indices), offsets)


def expert_router(hidden: Tensor, weight: Tensor, bias: Tensor) -> ExpertRouterResult:
    """Route BF16 tokens to four experts. Only hidden receives gradients.

    Return FP32 logits, slot-ordered int64 indices, BF16 route weights, their
    FP32 values before rounding and a stable dispatch plan on the same GPU.
    """
    if hidden.ndim != 2 or hidden.shape[1] != 768 or not hidden.shape[0]:
        raise ValueError("expert_router expects nonempty hidden [T, 768]")
    if weight.shape != (32, 768) or bias.shape != (32,):
        raise ValueError("expert_router expects weight [32, 768] and bias [32]")
    if any(t.dtype != torch.bfloat16 for t in (hidden, weight, bias)):
        raise TypeError("expert_router requires BF16 hidden, weight and bias")
    if weight.requires_grad or bias.requires_grad:
        raise ValueError("expert_router requires frozen weight and bias")
    if (
        not hidden.is_cuda
        or torch.version.hip
        or weight.device != hidden.device
        or bias.device != hidden.device
    ):
        raise RuntimeError("expert_router requires one NVIDIA CUDA device")
    try:
        from rl_engine.backends.cuda.moe.expert_router import route
    except ImportError as exc:
        raise RuntimeError("expert_router requires CUDA Triton kernels") from exc

    logits, indices, weights = route(hidden, weight, bias)
    return ExpertRouterResult(logits, indices, weights.bfloat16(), weights, _plan(indices))


class ExpertRouterOp:
    """Single-device entry for the semantic catalog."""

    __call__ = staticmethod(expert_router)
