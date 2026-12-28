# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Train-vs-rollout trace comparator and first-divergence locator (RFC #924 item 06)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import torch

from rl_engine.ops.validation.k31_row_fingerprint import k31_row_fingerprint_diff
from rl_engine.runtime.k31_trace.recorder import K31OperatorTracer
from rl_engine.runtime.k31_trace.schema import K31TraceEnvelope, OperatorTraceEvent


@dataclass(frozen=True)
class TraceDivergence:
    """Single divergent boundary between train and rollout traces."""

    seq_idx: int
    layer_idx: int
    layer_kind: str
    op_group: str
    op_name: str
    category: str
    detail: str
    first_divergent_token: int = -1
    mismatched_tokens: int = 0  # -1 when row-level attribution is unavailable
    total_tokens: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class GroupAuditSummary:
    """Per-#872-operator-group parity summary."""

    op_group: str
    total_events: int
    matched_events: int
    divergent_events: int

    @property
    def all_matched(self) -> bool:
        return self.divergent_events == 0


@dataclass
class TraceComparisonReport:
    """Full audit report comparing a training trace against a rollout trace."""

    identical: bool
    policy_version_match: bool
    schedule_match: bool
    total_events_compared: int
    matched_events: int
    divergences: list[TraceDivergence] = field(default_factory=list)
    first_divergence: TraceDivergence | None = None
    group_summaries: dict[str, GroupAuditSummary] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "identical": self.identical,
            "policy_version_match": self.policy_version_match,
            "schedule_match": self.schedule_match,
            "total_events_compared": self.total_events_compared,
            "matched_events": self.matched_events,
            "first_divergence": (
                None if self.first_divergence is None else self.first_divergence.to_dict()
            ),
            "divergences": [d.to_dict() for d in self.divergences],
            "group_summaries": {k: asdict(v) for k, v in self.group_summaries.items()},
        }


def _diff_row_hashes(
    ev_a: OperatorTraceEvent,
    ev_b: OperatorTraceEvent,
    dev_a: torch.Tensor | None,
    dev_b: torch.Tensor | None,
) -> tuple[int, int, int]:
    if (
        dev_a is not None and dev_b is not None
        and dev_a.shape == dev_b.shape and dev_a.device == dev_b.device
    ):
        strict = any(ev.fallback is None or ev.fallback.strict_mode for ev in (ev_a, ev_b))
        cnt, first = k31_row_fingerprint_diff(dev_a, dev_b, allow_fallback=not strict)
        return cnt, first, int(dev_a.numel())
    ha = ev_a.row_fingerprints
    hb = ev_b.row_fingerprints
    if ha and hb and len(ha) == len(hb):
        first = -1
        cnt = 0
        for i, (va, vb) in enumerate(zip(ha, hb, strict=True)):
            if va != vb:
                if first == -1:
                    first = i
                cnt += 1
        return cnt, first, len(ha)
    return -1, -1, ev_a.shape[0] if ev_a.shape else 1


def _diff_routing_hashes(
    ev_a: OperatorTraceEvent, ev_b: OperatorTraceEvent
) -> tuple[int, int, int]:
    ha = ev_a.routing.per_token_indices_hash
    hb = ev_b.routing.per_token_indices_hash
    if ha and hb and len(ha) == len(hb):
        first = -1
        cnt = 0
        for i, (va, vb) in enumerate(zip(ha, hb, strict=True)):
            if va != vb:
                if first == -1:
                    first = i
                cnt += 1
        return cnt, first, len(ha)
    return -1, -1, ev_a.shape[0] if ev_a.shape else 1


def _classify_event_divergence(
    ev_a: OperatorTraceEvent,
    ev_b: OperatorTraceEvent,
    dev_a: torch.Tensor | None,
    dev_b: torch.Tensor | None,
) -> TraceDivergence | None:
    if (
        ev_a.layer_idx != ev_b.layer_idx
        or ev_a.op_group != ev_b.op_group
        or ev_a.op_name != ev_b.op_name
    ):
        return TraceDivergence(
            seq_idx=ev_a.seq_idx,
            layer_idx=ev_a.layer_idx,
            layer_kind=ev_a.layer_kind,
            op_group=ev_a.op_group,
            op_name=ev_a.op_name,
            category="boundary_alignment_mismatch",
            detail=(
                f"train=({ev_a.layer_idx}, {ev_a.op_group}, {ev_a.op_name}) vs "
                f"rollout=({ev_b.layer_idx}, {ev_b.op_group}, {ev_b.op_name})"
            ),
        )

    if (ev_a.fallback and ev_a.fallback.fallback_occurred) or (
        ev_b.fallback and ev_b.fallback.fallback_occurred
    ):
        return TraceDivergence(
            seq_idx=ev_a.seq_idx,
            layer_idx=ev_a.layer_idx,
            layer_kind=ev_a.layer_kind,
            op_group=ev_a.op_group,
            op_name=ev_a.op_name,
            category="fallback_violation",
            detail=(
                f"train_fb={ev_a.fallback.fallback_occurred if ev_a.fallback else False}, "
                f"rollout_fb={ev_b.fallback.fallback_occurred if ev_b.fallback else False}"
            ),
        )

    if ev_a.impl_id != ev_b.impl_id or ev_a.numeric_profile != ev_b.numeric_profile:
        return TraceDivergence(
            seq_idx=ev_a.seq_idx,
            layer_idx=ev_a.layer_idx,
            layer_kind=ev_a.layer_kind,
            op_group=ev_a.op_group,
            op_name=ev_a.op_name,
            category="impl_id_mismatch",
            detail=(
                f"train=({ev_a.impl_id}, {ev_a.numeric_profile}) vs "
                f"rollout=({ev_b.impl_id}, {ev_b.numeric_profile})"
            ),
        )

    if ev_a.dtype != ev_b.dtype or ev_a.shape != ev_b.shape:
        return TraceDivergence(
            seq_idx=ev_a.seq_idx,
            layer_idx=ev_a.layer_idx,
            layer_kind=ev_a.layer_kind,
            op_group=ev_a.op_group,
            op_name=ev_a.op_name,
            category="dtype_or_shape_mismatch",
            detail=(f"train=({ev_a.dtype}, {ev_a.shape}) vs rollout=({ev_b.dtype}, {ev_b.shape})"),
        )

    if ev_a.quant != ev_b.quant:
        return TraceDivergence(
            seq_idx=ev_a.seq_idx,
            layer_idx=ev_a.layer_idx,
            layer_kind=ev_a.layer_kind,
            op_group=ev_a.op_group,
            op_name=ev_a.op_name,
            category="quant_contract_mismatch",
            detail=f"train={ev_a.quant.to_dict()} vs rollout={ev_b.quant.to_dict()}",
        )

    if ev_a.split_order != ev_b.split_order:
        return TraceDivergence(
            seq_idx=ev_a.seq_idx,
            layer_idx=ev_a.layer_idx,
            layer_kind=ev_a.layer_kind,
            op_group=ev_a.op_group,
            op_name=ev_a.op_name,
            category="split_order_mismatch",
            detail=f"train={ev_a.split_order!r} vs rollout={ev_b.split_order!r}",
        )

    if ev_a.routing.selection_kind != "none" or ev_b.routing.selection_kind != "none":
        fields = (
            "selection_kind", "indices_digest", "weights_digest", "top_k", "universe_size",
            "tie_break_order", "replay_mode",
        )
        changed = [k for k in fields if getattr(ev_a.routing, k) != getattr(ev_b.routing, k)]
        if changed:
            if "indices_digest" in changed:
                cnt, first, total = _diff_routing_hashes(ev_a, ev_b)
            elif "weights_digest" in changed and ev_a.routing.selection_kind == "moe_top16":
                cnt, first, total = _diff_row_hashes(ev_a, ev_b, dev_a, dev_b)
            else:
                cnt, first, total = -1, -1, ev_a.shape[0] if ev_a.shape else 1
            cat = (
                "dsa_key_divergence"
                if ev_a.routing.selection_kind == "dsa_top2048"
                or ev_b.routing.selection_kind == "dsa_top2048"
                else "routing_expert_divergence"
            )
            return TraceDivergence(
                seq_idx=ev_a.seq_idx,
                layer_idx=ev_a.layer_idx,
                layer_kind=ev_a.layer_kind,
                op_group=ev_a.op_group,
                op_name=ev_a.op_name,
                category=cat,
                detail=", ".join(
                    f"{k} train={getattr(ev_a.routing, k)} vs rollout={getattr(ev_b.routing, k)}"
                    for k in changed
                ),
                first_divergent_token=first,
                mismatched_tokens=cnt,
                total_tokens=total,
            )

    if ev_a.cache.state_digest != ev_b.cache.state_digest or (
        ev_a.cache.cache_kind != ev_b.cache.cache_kind or ev_a.cache.layout != ev_b.cache.layout
    ):
        return TraceDivergence(
            seq_idx=ev_a.seq_idx,
            layer_idx=ev_a.layer_idx,
            layer_kind=ev_a.layer_kind,
            op_group=ev_a.op_group,
            op_name=ev_a.op_name,
            category="cache_state_mismatch",
            detail=(
                f"cache train=({ev_a.cache.cache_kind}, {ev_a.cache.layout}, "
                f"{ev_a.cache.state_digest}) vs rollout=({ev_b.cache.cache_kind}, "
                f"{ev_b.cache.layout}, {ev_b.cache.state_digest})"
            ),
        )

    if ev_a.tensor_digest != ev_b.tensor_digest:
        cnt, first, total = _diff_row_hashes(ev_a, ev_b, dev_a, dev_b)
        return TraceDivergence(
            seq_idx=ev_a.seq_idx,
            layer_idx=ev_a.layer_idx,
            layer_kind=ev_a.layer_kind,
            op_group=ev_a.op_group,
            op_name=ev_a.op_name,
            category="numerical_bit_drift",
            detail=f"digest train={ev_a.tensor_digest} vs rollout={ev_b.tensor_digest}",
            first_divergent_token=first,
            mismatched_tokens=cnt,
            total_tokens=total,
        )

    return None


def compare_k31_traces(
    train: K31TraceEnvelope | K31OperatorTracer,
    rollout: K31TraceEnvelope | K31OperatorTracer,
) -> TraceComparisonReport:
    """Compare a training trace and rollout trace boundary by boundary."""
    train_tracer = train if isinstance(train, K31OperatorTracer) else None
    rollout_tracer = rollout if isinstance(rollout, K31OperatorTracer) else None
    env_a = train.envelope if isinstance(train, K31OperatorTracer) else train
    env_b = rollout.envelope if isinstance(rollout, K31OperatorTracer) else rollout

    policy_match = env_a.policy_version == env_b.policy_version
    schedule_match = env_a.layer_schedule == env_b.layer_schedule

    n_common = min(len(env_a.events), len(env_b.events))
    divergences: list[TraceDivergence] = []
    group_total: dict[str, int] = {}
    group_div: dict[str, int] = {}

    for idx in range(n_common):
        ev_a = env_a.events[idx]
        ev_b = env_b.events[idx]
        group_total[ev_a.op_group] = group_total.get(ev_a.op_group, 0) + 1
        dev_a = None if train_tracer is None else train_tracer.device_row_hashes(idx)
        dev_b = None if rollout_tracer is None else rollout_tracer.device_row_hashes(idx)
        div = _classify_event_divergence(ev_a, ev_b, dev_a, dev_b)
        if div is not None:
            divergences.append(div)
            group_div[ev_a.op_group] = group_div.get(ev_a.op_group, 0) + 1

    if len(env_a.events) != len(env_b.events):
        divergences.append(
            TraceDivergence(
                seq_idx=n_common,
                layer_idx=-1,
                layer_kind="global",
                op_group="global",
                op_name="event_count",
                category="event_count_mismatch",
                detail=f"train has {len(env_a.events)} events vs rollout {len(env_b.events)}",
            )
        )

    summaries = {
        grp: GroupAuditSummary(
            op_group=grp,
            total_events=tot,
            matched_events=tot - group_div.get(grp, 0),
            divergent_events=group_div.get(grp, 0),
        )
        for grp, tot in sorted(group_total.items())
    }
    matched = n_common - sum(1 for d in divergences if d.category != "event_count_mismatch")
    identical = policy_match and schedule_match and len(divergences) == 0
    return TraceComparisonReport(
        identical=identical,
        policy_version_match=policy_match,
        schedule_match=schedule_match,
        total_events_compared=n_common,
        matched_events=matched,
        divergences=divergences,
        first_divergence=divergences[0] if divergences else None,
        group_summaries=summaries,
    )
