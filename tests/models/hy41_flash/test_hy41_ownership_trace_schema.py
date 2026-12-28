# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""CPU unit tests for Hy4.1-flash ownership & rank-event trace schema (RFC #1408 row 32)."""

from __future__ import annotations

import dataclasses
import json

import pytest

from rl_engine.models.hy41_flash.ownership_trace import (
    CONTRACT,
    PARALLEL_GROUP_KINDS,
    EngramTablePlacement,
    GroupTopology,
    OwnershipTrace,
    ShardOwnership,
    build_synthetic_ownership_trace,
    is_registered_backend_id,
    validate_ownership_trace,
)


def test_synthetic_trace_valid_roundtrip_and_digest() -> None:
    topo = GroupTopology(
        tp_size=4, sp_size=4, ep_size=4, cp_size=2, pp_size=1, dp_size=1, world_size=8
    )
    trace = build_synthetic_ownership_trace(topology=topo, mode="Strict", prime_vocab_size=101)
    report = validate_ownership_trace(trace)
    assert report.contract == CONTRACT
    assert report.world_size == 8
    assert report.num_ops == len(PARALLEL_GROUP_KINDS)
    assert report.num_events == 8 * len(PARALLEL_GROUP_KINDS)

    # Canonical JSON round-trip yields identical SHA-256 digest.
    raw = json.loads(trace.to_canonical_json())
    rebuilt = OwnershipTrace.from_dict(raw)
    assert rebuilt == trace
    assert rebuilt.sha256_digest() == report.digest_sha256


def test_registered_backend_ids() -> None:
    assert is_registered_backend_id("triton_hy41_ws2_tp_gemm")
    assert is_registered_backend_id("cuda_hy41_moe_combine")
    assert is_registered_backend_id("pytorch_eager_reference")
    assert is_registered_backend_id("host_pinned_engram_lookup")
    assert not is_registered_backend_id("triton_hy41_")
    assert not is_registered_backend_id("fabricated_fast_kernel")
    assert not is_registered_backend_id("")


def test_rejects_duplicate_and_overlapping_owner() -> None:
    trace = build_synthetic_ownership_trace()
    ev0 = trace.events[0]
    ev1 = trace.events[1]
    bad_owner = dataclasses.replace(ev0.shard_owners[0], owner_rank=1)
    bad_ev1 = dataclasses.replace(ev1, shard_owners=(bad_owner, ev1.shard_owners[1]))
    bad_trace = dataclasses.replace(trace, events=(ev0, bad_ev1, *trace.events[2:]))
    with pytest.raises(ValueError, match=r"\[duplicate_owner\]"):
        validate_ownership_trace(bad_trace)

    overlap_owner = dataclasses.replace(ev0.shard_owners[1], global_start=0)
    bad_ev0 = dataclasses.replace(ev0, shard_owners=(ev0.shard_owners[0], overlap_owner))
    bad_ev1_o = dataclasses.replace(ev1, shard_owners=(ev0.shard_owners[0], overlap_owner))
    overlap_trace = dataclasses.replace(trace, events=(bad_ev0, bad_ev1_o, *trace.events[2:]))
    with pytest.raises(ValueError, match=r"\[overlapping_owner_span\]"):
        validate_ownership_trace(overlap_trace)


def test_rejects_absent_rank_and_out_of_range_rank() -> None:
    trace = build_synthetic_ownership_trace()
    missing_rank_trace = dataclasses.replace(trace, events=trace.events[1:])
    with pytest.raises(ValueError, match=r"\[absent_rank\]"):
        validate_ownership_trace(missing_rank_trace)

    bad_ev = dataclasses.replace(trace.events[0], rank=2)
    oob_trace = dataclasses.replace(trace, events=(bad_ev, *trace.events[1:]))
    with pytest.raises(ValueError, match=r"\[rank_out_of_range\]"):
        validate_ownership_trace(oob_trace)


def test_rejects_fabricated_backend_and_strict_fallback() -> None:
    trace = build_synthetic_ownership_trace()
    bad_ev0 = dataclasses.replace(trace.events[0], backend_id="totally_fake_backend")
    bad_ev1 = dataclasses.replace(trace.events[1], backend_id="totally_fake_backend")
    with pytest.raises(ValueError, match=r"\[fabricated_backend\]"):
        validate_ownership_trace(
            dataclasses.replace(trace, events=(bad_ev0, bad_ev1, *trace.events[2:]))
        )

    fb_ev = dataclasses.replace(
        trace.events[0], fallback_used=True, fallback_reason="forced test fallback"
    )
    with pytest.raises(ValueError, match=r"\[forbidden_fallback\]"):
        validate_ownership_trace(dataclasses.replace(trace, events=(fb_ev, *trace.events[1:])))

    audit_trace = build_synthetic_ownership_trace(mode="Audit")
    undeclared_fb = dataclasses.replace(audit_trace.events[0], fallback_used=True)
    with pytest.raises(ValueError, match=r"\[undeclared_fallback\]"):
        validate_ownership_trace(
            dataclasses.replace(audit_trace, events=(undeclared_fb, *audit_trace.events[1:]))
        )

    declared_fb = dataclasses.replace(
        audit_trace.events[0], fallback_used=True, fallback_reason="audit reference check"
    )
    assert validate_ownership_trace(
        dataclasses.replace(audit_trace, events=(declared_fb, *audit_trace.events[1:]))
    ).num_events == len(audit_trace.events)


def test_rejects_inconsistent_reduction_order_and_backend() -> None:
    trace = build_synthetic_ownership_trace()
    bad_red = dataclasses.replace(trace.events[1], reduction_order="none")
    with pytest.raises(ValueError, match=r"\[inconsistent_reduction_order\]"):
        validate_ownership_trace(
            dataclasses.replace(trace, events=(trace.events[0], bad_red, *trace.events[2:]))
        )

    bad_be = dataclasses.replace(trace.events[1], backend_id="pytorch_eager_reference")
    with pytest.raises(ValueError, match=r"\[inconsistent_backend\]"):
        validate_ownership_trace(
            dataclasses.replace(trace, events=(trace.events[0], bad_be, *trace.events[2:]))
        )


def test_rejects_invalid_engram_placements() -> None:
    trace = build_synthetic_ownership_trace(prime_vocab_size=101)
    engram_idx = next(i for i, e in enumerate(trace.events) if e.engram_placements)
    ev = trace.events[engram_idx]
    p0 = ev.engram_placements[0]

    def replace_p0(new_p0: EngramTablePlacement) -> OwnershipTrace:
        new_ev = dataclasses.replace(ev, engram_placements=(new_p0, *ev.engram_placements[1:]))
        evs = list(trace.events)
        evs[engram_idx] = new_ev
        return dataclasses.replace(trace, events=tuple(evs))

    # Double-decremented layer ID [1, 11, 21, 31] instead of 1-based [2, 12, 22, 32].
    with pytest.raises(ValueError, match=r"\[invalid_engram_layer\]"):
        validate_ownership_trace(replace_p0(dataclasses.replace(p0, layer_id_1based=1)))

    # Non-frozen table.
    with pytest.raises(ValueError, match=r"\[engram_not_frozen\]"):
        validate_ownership_trace(replace_p0(dataclasses.replace(p0, frozen=False)))

    # Non-prime vocab modulus.
    with pytest.raises(ValueError, match=r"\[invalid_engram_prime\]"):
        validate_ownership_trace(
            replace_p0(dataclasses.replace(p0, prime_vocab_size=100, row_end=100))
        )

    # Row coverage gap.
    with pytest.raises(ValueError, match=r"\[missing_engram_owner\]"):
        validate_ownership_trace(replace_p0(dataclasses.replace(p0, row_start=5)))

    # Duplicate conflicting shard owner.
    dup = dataclasses.replace(p0, owner_rank=(p0.owner_rank + 1) % trace.world_size)
    dup_ev = dataclasses.replace(ev, engram_placements=(p0, dup, *ev.engram_placements[1:]))
    evs = list(trace.events)
    evs[engram_idx] = dup_ev
    with pytest.raises(ValueError, match=r"\[duplicate_engram_owner\]"):
        validate_ownership_trace(dataclasses.replace(trace, events=tuple(evs)))


def test_rejects_bad_topology_and_gap_span() -> None:
    with pytest.raises(ValueError, match=r"\[invalid_topology\]"):
        GroupTopology(tp_size=2, sp_size=2, ep_size=2, world_size=4).validate()

    with pytest.raises(ValueError, match=r"\[invalid_topology\]"):
        GroupTopology(tp_size=4, sp_size=2, ep_size=2, world_size=4).validate()

    trace = build_synthetic_ownership_trace()
    ev0, ev1 = trace.events[0], trace.events[1]
    gap_shards = (
        ShardOwnership("TP", 0, 0, 2, 0, 100),
        ShardOwnership("TP", 1, 1, 2, 200, 300),
    )
    bad_ev0 = dataclasses.replace(ev0, shard_owners=gap_shards)
    bad_ev1 = dataclasses.replace(ev1, shard_owners=gap_shards)
    with pytest.raises(ValueError, match=r"\[missing_owner_span\]"):
        validate_ownership_trace(
            dataclasses.replace(trace, events=(bad_ev0, bad_ev1, *trace.events[2:]))
        )
