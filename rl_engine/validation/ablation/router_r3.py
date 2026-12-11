# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""QW4-46 route-only diagnostic: vary one router input or policy per case."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace

import torch
from torch import Tensor

from rl_engine.contracts.operators.moe_routing import MoERoutingContract
from rl_engine.ops.moe.route_replay import RouteRecord, route, route_hash
from rl_engine.reference.moe import router_probs, select_topk


@dataclass(frozen=True)
class RouterLayerInput:
    """One layer's trainer logits, independent trainer layout, and rollout record."""

    logits: Tensor
    seq_ids: Tensor
    cu_seqlens: Tensor
    token_positions: Tensor
    rollout: RouteRecord


@dataclass(frozen=True)
class LayerRouteDrift:
    layer: int
    tokens: int
    expert_set_mismatches_vs_native: int
    expert_set_mismatch_rate_vs_native: float | None
    ordered_id_mismatches_vs_native: int
    expert_set_mismatches_vs_rollout: int
    expert_set_mismatch_rate_vs_rollout: float | None
    route_hash: str
    rollout_hash: str


@dataclass(frozen=True)
class RouterAblationCase:
    name: str
    first_expert_set_mismatch_layer_vs_native: int | None
    first_expert_set_mismatch_layer_vs_rollout: int | None
    layers: tuple[LayerRouteDrift, ...]


def _set_mismatches(a: Tensor, b: Tensor) -> int:
    return int((a.sort(dim=1).values != b.sort(dim=1).values).any(dim=1).sum())


def _drift(
    ids: Tensor,
    native_ids: Tensor,
    rollout: RouteRecord,
    rollout_hash: str,
    contract: MoERoutingContract,
) -> LayerRouteDrift:
    tokens = ids.shape[0]
    changed = _set_mismatches(ids, native_ids)
    rollout_changed = _set_mismatches(ids, rollout.ids)
    return LayerRouteDrift(
        layer=rollout.layer,
        tokens=tokens,
        expert_set_mismatches_vs_native=changed,
        expert_set_mismatch_rate_vs_native=changed / tokens if tokens else None,
        ordered_id_mismatches_vs_native=int((ids != native_ids).any(dim=1).sum()),
        expert_set_mismatches_vs_rollout=rollout_changed,
        expert_set_mismatch_rate_vs_rollout=rollout_changed / tokens if tokens else None,
        route_hash=route_hash(replace(rollout, ids=ids), contract),
        rollout_hash=rollout_hash,
    )


@torch.no_grad()
def run_router_r3_ablation(
    inputs: Sequence[RouterLayerInput], contract: MoERoutingContract
) -> tuple[RouterAblationCase, ...]:
    """Compare R3, BF16 input rounding, and the opposite tie rule to native FP32.

    Dtype and tie-rule probes keep R3 off so replay cannot mask their effect.
    BF16 input rounding changes the logits storage precision, not the FP32
    softmax arithmetic. This diagnostic does not run experts or compute logprobs.
    """
    ordered = sorted(inputs, key=lambda x: x.rollout.layer)
    if not ordered or len({x.rollout.layer for x in ordered}) != len(ordered):
        raise ValueError("ablation requires at least one layer and unique layer IDs")
    cases: dict[str, list[LayerRouteDrift]] = {
        "native_fp32": [],
        "r3_on": [],
        "bf16_logits_roundtrip": [],
        "higher_expert_id_on_ties": [],
    }
    for entry in ordered:
        # Validate independent trainer layout before borrowing record metadata for hashes.
        _, replayed = route(
            entry.logits,
            contract,
            entry.rollout,
            seq_ids=entry.seq_ids,
            cu_seqlens=entry.cu_seqlens,
            token_positions=entry.token_positions,
        )
        probs = router_probs(entry.logits, contract)
        native = select_topk(probs, contract)
        rounded = select_topk(router_probs(entry.logits.bfloat16().float(), contract), contract)
        # Lower IDs in the reversed expert axis are higher IDs in the original axis.
        higher_on_ties = contract.num_experts - 1 - select_topk(probs.flip(1), contract)
        digest = route_hash(entry.rollout, contract)
        for name, ids in zip(cases, (native, replayed, rounded, higher_on_ties), strict=True):
            cases[name].append(_drift(ids, native, entry.rollout, digest, contract))

    return tuple(
        RouterAblationCase(
            name,
            next((x.layer for x in layers if x.expert_set_mismatches_vs_native), None),
            next((x.layer for x in layers if x.expert_set_mismatches_vs_rollout), None),
            tuple(layers),
        )
        for name, layers in cases.items()
    )
