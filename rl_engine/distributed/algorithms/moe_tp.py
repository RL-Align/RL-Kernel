# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""TP-invariant Nemotron-3-Nano MoE layer (RFC #434 ``tp_invariance``, MoE slice).

Sharding, with ``I`` the expert intermediate width:

* Router: replicated. Every rank sees the same hidden states (the previous row-parallel
  layer already all-reduced them), computes the same scores, and takes the same top-k.
* Routed experts: up projection column-parallel (``I / tp`` columns), ReLU^2 on the local
  shard, down projection row-parallel (K = ``I / tp``). The down output of each expert is
  all-reduced with the fixed-tree collective *per expert*, before the router weight is
  applied, so each expert output is bitwise the TP1 value.
* Combine: fixed order over the ``top_k`` slots (ascending expert id), in FP32.
* Shared expert: the same column-then-row chain, added after the routed sum.

Only the reduction over the TP axis changes with ``tp``; the dispatch, gather, combine
and routing run on replicated data and are identical on every rank.

Routing, dispatch and combine here are plain torch references (the router GEMM is cuBLAS).
They are TP-invariant but not batch-invariant. The ``moe_router_dispatch`` and
``moe_experts_combine`` rows of #434 own the strict kernels; swap them in when they land.

Performance is not addressed: every active expert issues one all-reduce in forward and one
in backward, plus a host sync in ``nonzero``.
"""

from __future__ import annotations

from typing import Any, Sequence

import torch

from rl_engine.distributed.algorithms.tp_linear import (
    GemmFn,
    column_parallel_linear,
    row_parallel_linear,
)
from rl_engine.reference.moe.nemotron_router import route_scores


def _relu_squared(h: torch.Tensor) -> torch.Tensor:
    r = torch.relu(h)
    return r * r


def _mlp_tp(
    x: torch.Tensor,
    up_shard: torch.Tensor,
    down_shard: torch.Tensor,
    gemm: GemmFn,
    collective: Any,
) -> torch.Tensor:
    h = column_parallel_linear(x, up_shard, gemm, collective)
    return row_parallel_linear(_relu_squared(h), down_shard, gemm, collective)


def route_tokens(
    x: torch.Tensor,
    router_weight: torch.Tensor,
    correction_bias: torch.Tensor,
    top_k: int,
    scaling: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """FP32 sigmoid router; returns ``ids [T,k]`` (ascending) and ``weights [T,k]``.

    Autocast is disabled here: under BF16 autocast the matmul would run in BF16, change the
    routing, and hand BF16 scores to ``route_scores`` next to the FP32 bias.
    """

    with torch.autocast(device_type=x.device.type, enabled=False):
        logits = x.float() @ router_weight.float().T
        return route_scores(logits.sigmoid(), correction_bias.float(), top_k, scaling)


def _routed_experts_fp32(
    x: torch.Tensor,
    ids: torch.Tensor,
    weights: torch.Tensor,
    up_shards: Sequence[torch.Tensor],
    down_shards: Sequence[torch.Tensor],
    gemm: GemmFn,
    collective: Any,
) -> torch.Tensor:
    tokens, top_k = ids.shape
    if tokens == 0:
        return x.float()
    flat = ids.reshape(-1)
    packed_outputs: list[torch.Tensor] = []
    packed_slots: list[torch.Tensor] = []
    for expert in range(len(up_shards)):
        slots = (flat == expert).nonzero(as_tuple=True)[0]
        if slots.numel() == 0:
            continue
        # Same experts on every rank, in the same order: the collectives line up.
        out = _mlp_tp(
            x.index_select(0, slots // top_k),
            up_shards[expert],
            down_shards[expert],
            gemm,
            collective,
        )
        packed_outputs.append(out)
        packed_slots.append(slots)
    if sum(slots.numel() for slots in packed_slots) != flat.numel():
        raise ValueError(f"ids must lie in [0, {len(up_shards)})")
    packed = torch.cat(packed_outputs, 0)
    order = torch.cat(packed_slots, 0)
    # ``order`` is a permutation of the T*k route slots, so the inverse gather is exact.
    inverse = torch.empty_like(order)
    inverse[order] = torch.arange(order.numel(), device=order.device)
    per_slot = packed.index_select(0, inverse).view(tokens, top_k, -1)
    combined = weights[:, 0:1] * per_slot[:, 0].float()
    for slot in range(1, top_k):
        combined = combined + weights[:, slot : slot + 1] * per_slot[:, slot].float()
    return combined


def routed_experts_tp(
    x: torch.Tensor,
    ids: torch.Tensor,
    weights: torch.Tensor,
    up_shards: Sequence[torch.Tensor],
    down_shards: Sequence[torch.Tensor],
    gemm: GemmFn,
    collective: Any,
) -> torch.Tensor:
    """Routed expert mixture for hidden states ``x[T,H]``; returns ``[T,H]`` in ``x.dtype``."""

    return _routed_experts_fp32(x, ids, weights, up_shards, down_shards, gemm, collective).to(
        x.dtype
    )


def moe_layer_tp(
    x: torch.Tensor,
    router_weight: torch.Tensor,
    correction_bias: torch.Tensor,
    up_shards: Sequence[torch.Tensor],
    down_shards: Sequence[torch.Tensor],
    shared_up_shard: torch.Tensor,
    shared_down_shard: torch.Tensor,
    gemm: GemmFn,
    collective: Any,
    *,
    top_k: int = 6,
    scaling: float = 2.5,
) -> torch.Tensor:
    """Routed experts plus the shared expert, added in FP32 and rounded once at the end."""

    if x.shape[0] == 0:
        # T is replicated, so every rank skips the GEMMs and collectives together.
        return x.clone()
    ids, weights = route_tokens(x, router_weight, correction_bias, top_k, scaling)
    routed = _routed_experts_fp32(x, ids, weights, up_shards, down_shards, gemm, collective)
    shared = _mlp_tp(x, shared_up_shard, shared_down_shard, gemm, collective)
    return (routed + shared.float()).to(x.dtype)
