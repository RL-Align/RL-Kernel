# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Softmax top-k golden with a shared weight path for native selection and replay."""

from __future__ import annotations

import torch
from torch import Tensor
from torch.autograd.function import once_differentiable

from rl_engine.contracts.operators.moe_routing import MoERoutingContract
from rl_engine.kernels.ops.pytorch.topk.stable_topk import ordered_bits

_LOW32 = 0xFFFFFFFF


def _pairwise_sum(v: Tensor) -> Tensor:
    """Reduce adjacent pairs, carrying an unpaired final column unchanged."""
    while v.shape[1] > 1:
        width = v.shape[1]
        even = width - width % 2
        level = v[:, 0:even:2] + v[:, 1:even:2]
        v = torch.cat((level, v[:, even:]), dim=1) if width % 2 else level
    return v[:, 0]


def _serial_sum(v: Tensor) -> Tensor:
    total = v[:, 0]
    for k in range(1, v.shape[1]):
        total = total + v[:, k]
    return total


@torch.no_grad()
def router_probs(logits: Tensor, contract: MoERoutingContract) -> Tensor:
    """Full FP32 softmax, using the reference pairwise reduction tree."""
    contract.validate_logits(logits)
    e = torch.exp(logits - logits.amax(dim=1, keepdim=True))
    return e / _pairwise_sum(e)[:, None]


def select_topk(probs: Tensor, contract: MoERoutingContract) -> Tensor:
    """Select IDs by descending score bits, breaking ties by lower expert ID."""
    if probs.ndim != 2 or probs.shape[1] != contract.num_experts:
        raise ValueError(f"probs must have shape [T, {contract.num_experts}]")
    if probs.dtype != torch.float32:
        raise ValueError("probs must be FP32")
    experts = torch.arange(contract.num_experts, device=probs.device, dtype=torch.int64)
    # Subtracting 2**31 from the high word makes the key sortable as signed int64.
    key = (ordered_bits(probs.detach()) - 0x80000000) * (1 << 32) + (_LOW32 - experts)
    best = key.sort(dim=1, descending=True).values[:, : contract.top_k]
    return (_LOW32 - (best & _LOW32)).to(torch.int32)


class _RouteWeights(torch.autograd.Function):
    """Attach the selected-softmax first-order VJP to the rounded forward weights."""

    @staticmethod
    def forward(ctx, logits: Tensor, ids: Tensor, probs: Tensor) -> Tensor:
        idx = ids.long()
        ascending = idx.argsort(dim=1)
        picked = probs.gather(1, idx)
        mass = _serial_sum(picked.gather(1, ascending))
        if bool((mass == 0).any()):
            raise ValueError("selected expert probabilities sum to zero in FP32")
        weights = picked / mass[:, None]
        ctx.save_for_backward(weights, idx, ascending)
        ctx.num_experts = logits.shape[1]
        return weights

    @staticmethod
    @once_differentiable
    def backward(ctx, d_weights: Tensor):
        weights, idx, ascending = ctx.saved_tensors
        g = _serial_sum((d_weights * weights).gather(1, ascending))
        d_selected = weights * (d_weights - g[:, None])
        d_logits = weights.new_zeros((weights.shape[0], ctx.num_experts))
        return d_logits.scatter_(1, idx, d_selected), None, None


def route_weights(logits: Tensor, ids: Tensor, contract: MoERoutingContract) -> Tensor:
    """Compute trainer weights for supplied IDs, in their original slot order."""
    probs = router_probs(logits, contract)
    contract.validate_ids(ids, tokens=logits.shape[0])
    if ids.device != logits.device:
        raise ValueError("ids must be on the logits device")
    return _RouteWeights.apply(logits, ids, probs)


def route_softmax_topk(logits: Tensor, contract: MoERoutingContract) -> tuple[Tensor, Tensor]:
    """Return ``(FP32 weights, int32 ids)`` using one full softmax."""
    probs = router_probs(logits, contract)
    ids = select_topk(probs, contract)
    return _RouteWeights.apply(logits, ids, probs), ids
