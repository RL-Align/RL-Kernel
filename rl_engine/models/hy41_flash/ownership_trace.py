# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Canonical ownership & rank-event trace schema for Hy4.1-flash WS2 (RFC #1408 row 32).

Covers:
- Parallel group topologies (``TP``, ``SP``, ``EP``, ``CP``, ``PP``, ``DP``)
- Per-rank event records with canonical reduction order, backend ID provenance,
  and explicit fallback declaration/rejection in ``Strict`` mode
- Frozen host-offloaded Engram table placement across 1-based layer IDs
  ``[2, 12, 22, 32]`` (0-based ``{1, 11, 21, 31}``) with disjoint contiguous
  row coverage and prime-modulus checks
- Deterministic canonical JSON serialization and SHA-256 digesting
- Fail-closed validation rejecting duplicate owners, absent ranks, fabricated
  backends, undeclared/strict fallbacks, inconsistent reduction orders, and
  invalid Engram placements.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

CONTRACT = "hy41-ownership-trace-schema-v1"

PARALLEL_GROUP_KINDS: tuple[str, ...] = ("TP", "SP", "EP", "CP", "PP", "DP")
PHASES: tuple[str, ...] = (
    "prefill",
    "decode",
    "old_policy",
    "grad_actor",
    "backward",
    "sync",
)
SOURCE_ROLES: tuple[str, ...] = ("rollout", "old_policy", "grad_actor", "sync")
RL_KERNEL_MODES: tuple[str, ...] = ("Off", "Audit", "Strict", "Auto")
REDUCTION_ORDERS: tuple[str, ...] = (
    "ascending_rank",
    "ascending_global_tile",
    "canonical_token_slot",
    "canonical_global_position",
    "none",
)

HY41_ENGRAM_LAYER_IDS_1BASED: tuple[int, ...] = (2, 12, 22, 32)
HY41_ENGRAM_LAYER_IDS_0BASED: tuple[int, ...] = (1, 11, 21, 31)
HY41_ENGRAM_ORDERS: tuple[int, ...] = (2, 3)
HY41_ENGRAM_HEADS_PER_ORDER = 8

REGISTERED_BACKEND_PREFIXES: tuple[str, ...] = (
    "triton_hy41_",
    "cuda_hy41_",
)
REGISTERED_BACKEND_IDS: frozenset[str] = frozenset(
    {
        "pytorch_eager_reference",
        "nccl_all_gather_canonical",
        "gloo_all_gather_canonical",
        "nccl_all_to_all_canonical",
        "host_pinned_engram_lookup",
        "cpu_engram_lookup",
    }
)


def _is_prime(n: int) -> bool:
    if n < 2:
        return False
    if n in (2, 3):
        return True
    if n % 2 == 0 or n % 3 == 0:
        return False
    d = 5
    while d * d <= n:
        if n % d == 0 or n % (d + 2) == 0:
            return False
        d += 6
    return True


def is_registered_backend_id(
    backend_id: str,
    *,
    allowed_backends: Iterable[str] | None = None,
) -> bool:
    """Return True iff ``backend_id`` is a known registered Hy4.1-flash backend."""
    if not isinstance(backend_id, str) or not backend_id:
        return False
    if allowed_backends is not None:
        return backend_id in set(allowed_backends)
    if backend_id in REGISTERED_BACKEND_IDS:
        return True
    return any(
        backend_id.startswith(prefix) and len(backend_id) > len(prefix)
        for prefix in REGISTERED_BACKEND_PREFIXES
    )


@dataclass(frozen=True)
class GroupTopology:
    """Parallelism layout for a Hy4.1-flash execution trace."""

    tp_size: int = 1
    sp_size: int = 1
    ep_size: int = 1
    cp_size: int = 1
    pp_size: int = 1
    dp_size: int = 1
    world_size: int = 1

    def validate(self) -> None:
        for field_name in (
            "tp_size",
            "sp_size",
            "ep_size",
            "cp_size",
            "pp_size",
            "dp_size",
            "world_size",
        ):
            val = getattr(self, field_name)
            if not isinstance(val, int) or isinstance(val, bool) or val <= 0:
                raise ValueError(
                    f"[invalid_topology] {field_name} must be a positive int, got {val!r}."
                )
        expected_world = self.tp_size * self.cp_size * self.pp_size * self.dp_size
        if self.world_size != expected_world:
            raise ValueError(
                f"[invalid_topology] world_size={self.world_size} != "
                f"tp*cp*pp*dp={expected_world}."
            )
        if self.sp_size not in (1, self.tp_size):
            raise ValueError(
                f"[invalid_topology] sp_size={self.sp_size} must be 1 or tp_size={self.tp_size}."
            )
        non_pp_ranks = self.tp_size * self.cp_size * self.dp_size
        if self.ep_size > non_pp_ranks or non_pp_ranks % self.ep_size != 0:
            raise ValueError(
                f"[invalid_topology] ep_size={self.ep_size} must divide "
                f"tp*cp*dp={non_pp_ranks}."
            )

    def to_dict(self) -> dict[str, int]:
        return {
            "tp_size": self.tp_size,
            "sp_size": self.sp_size,
            "ep_size": self.ep_size,
            "cp_size": self.cp_size,
            "pp_size": self.pp_size,
            "dp_size": self.dp_size,
            "world_size": self.world_size,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> GroupTopology:
        return cls(
            tp_size=int(raw["tp_size"]),
            sp_size=int(raw["sp_size"]),
            ep_size=int(raw["ep_size"]),
            cp_size=int(raw["cp_size"]),
            pp_size=int(raw["pp_size"]),
            dp_size=int(raw["dp_size"]),
            world_size=int(raw["world_size"]),
        )


@dataclass(frozen=True)
class ShardOwnership:
    """Declares single-rank ownership of one logical shard span."""

    group_kind: str
    shard_id: int
    owner_rank: int
    num_shards: int
    global_start: int
    global_end: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "group_kind": self.group_kind,
            "shard_id": self.shard_id,
            "owner_rank": self.owner_rank,
            "num_shards": self.num_shards,
            "global_start": self.global_start,
            "global_end": self.global_end,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> ShardOwnership:
        return cls(
            group_kind=str(raw["group_kind"]),
            shard_id=int(raw["shard_id"]),
            owner_rank=int(raw["owner_rank"]),
            num_shards=int(raw["num_shards"]),
            global_start=int(raw["global_start"]),
            global_end=int(raw["global_end"]),
        )


@dataclass(frozen=True)
class EngramTablePlacement:
    """Declares host-offloaded frozen Engram table shard placement."""

    layer_id_1based: int
    layer_id_0based: int
    ngram_order: int
    head_id: int
    shard_id: int
    owner_rank: int
    row_start: int
    row_end: int
    prime_vocab_size: int
    host_offloaded: bool = True
    frozen: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "layer_id_1based": self.layer_id_1based,
            "layer_id_0based": self.layer_id_0based,
            "ngram_order": self.ngram_order,
            "head_id": self.head_id,
            "shard_id": self.shard_id,
            "owner_rank": self.owner_rank,
            "row_start": self.row_start,
            "row_end": self.row_end,
            "prime_vocab_size": self.prime_vocab_size,
            "host_offloaded": self.host_offloaded,
            "frozen": self.frozen,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> EngramTablePlacement:
        return cls(
            layer_id_1based=int(raw["layer_id_1based"]),
            layer_id_0based=int(raw["layer_id_0based"]),
            ngram_order=int(raw["ngram_order"]),
            head_id=int(raw["head_id"]),
            shard_id=int(raw["shard_id"]),
            owner_rank=int(raw["owner_rank"]),
            row_start=int(raw["row_start"]),
            row_end=int(raw["row_end"]),
            prime_vocab_size=int(raw["prime_vocab_size"]),
            host_offloaded=bool(raw["host_offloaded"]),
            frozen=bool(raw["frozen"]),
        )


@dataclass(frozen=True)
class RankEvent:
    """Canonical per-rank execution and ownership record."""

    sample_id: str
    seq_id: int
    logical_pos_start: int
    logical_pos_end: int
    policy_version: int
    source_role: str
    rank: int
    world_size: int
    op_name: str
    backend_id: str
    mode: str
    phase: str
    reduction_order: str
    topology: GroupTopology
    shard_owners: tuple[ShardOwnership, ...] = ()
    engram_placements: tuple[EngramTablePlacement, ...] = ()
    fallback_used: bool = False
    fallback_reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "sample_id": self.sample_id,
            "seq_id": self.seq_id,
            "logical_pos_start": self.logical_pos_start,
            "logical_pos_end": self.logical_pos_end,
            "policy_version": self.policy_version,
            "source_role": self.source_role,
            "rank": self.rank,
            "world_size": self.world_size,
            "op_name": self.op_name,
            "backend_id": self.backend_id,
            "mode": self.mode,
            "phase": self.phase,
            "reduction_order": self.reduction_order,
            "topology": self.topology.to_dict(),
            "shard_owners": [s.to_dict() for s in self.shard_owners],
            "engram_placements": [e.to_dict() for e in self.engram_placements],
            "fallback_used": self.fallback_used,
            "fallback_reason": self.fallback_reason,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> RankEvent:
        return cls(
            sample_id=str(raw["sample_id"]),
            seq_id=int(raw["seq_id"]),
            logical_pos_start=int(raw["logical_pos_start"]),
            logical_pos_end=int(raw["logical_pos_end"]),
            policy_version=int(raw["policy_version"]),
            source_role=str(raw["source_role"]),
            rank=int(raw["rank"]),
            world_size=int(raw["world_size"]),
            op_name=str(raw["op_name"]),
            backend_id=str(raw["backend_id"]),
            mode=str(raw["mode"]),
            phase=str(raw["phase"]),
            reduction_order=str(raw["reduction_order"]),
            topology=GroupTopology.from_dict(raw["topology"]),
            shard_owners=tuple(ShardOwnership.from_dict(s) for s in raw.get("shard_owners", ())),
            engram_placements=tuple(
                EngramTablePlacement.from_dict(e) for e in raw.get("engram_placements", ())
            ),
            fallback_used=bool(raw.get("fallback_used", False)),
            fallback_reason=(
                None if raw.get("fallback_reason") is None else str(raw["fallback_reason"])
            ),
        )


@dataclass(frozen=True)
class OwnershipTrace:
    """Complete multi-rank ownership trace container with canonical digesting."""

    trace_id: str
    world_size: int
    topology: GroupTopology
    events: tuple[RankEvent, ...]
    contract: str = CONTRACT

    def to_dict(self) -> dict[str, Any]:
        return {
            "contract": self.contract,
            "trace_id": self.trace_id,
            "world_size": self.world_size,
            "topology": self.topology.to_dict(),
            "events": [e.to_dict() for e in self.events],
        }

    def to_canonical_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))

    def sha256_digest(self) -> str:
        return hashlib.sha256(self.to_canonical_json().encode("utf-8")).hexdigest()

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> OwnershipTrace:
        return cls(
            contract=str(raw["contract"]),
            trace_id=str(raw["trace_id"]),
            world_size=int(raw["world_size"]),
            topology=GroupTopology.from_dict(raw["topology"]),
            events=tuple(RankEvent.from_dict(e) for e in raw["events"]),
        )


@dataclass(frozen=True)
class ValidationReport:
    """Summary returned when an ``OwnershipTrace`` passes validation."""

    contract: str
    trace_id: str
    num_events: int
    num_ops: int
    world_size: int
    digest_sha256: str


def _validate_shard_owners(
    key: tuple[str, str],
    owners: Sequence[ShardOwnership],
    world_size: int,
) -> None:
    op_name, phase = key
    by_group: dict[str, dict[int, ShardOwnership]] = {}
    for shard in owners:
        if shard.group_kind not in PARALLEL_GROUP_KINDS:
            raise ValueError(
                f"[invalid_group_kind] ({op_name}, {phase}) has unknown group_kind "
                f"{shard.group_kind!r}."
            )
        if shard.owner_rank < 0 or shard.owner_rank >= world_size:
            raise ValueError(
                f"[rank_out_of_range] ({op_name}, {phase}, {shard.group_kind}) "
                f"shard {shard.shard_id} has invalid owner_rank={shard.owner_rank}."
            )
        if shard.num_shards <= 0 or shard.shard_id < 0 or shard.shard_id >= shard.num_shards:
            raise ValueError(
                f"[invalid_shard_id] ({op_name}, {phase}, {shard.group_kind}) "
                f"shard_id={shard.shard_id} out of [0, {shard.num_shards})."
            )
        if shard.global_start < 0 or shard.global_end <= shard.global_start:
            raise ValueError(
                f"[invalid_shard_span] ({op_name}, {phase}, {shard.group_kind}) "
                f"shard {shard.shard_id} has invalid span "
                f"[{shard.global_start}, {shard.global_end})."
            )
        grp_map = by_group.setdefault(shard.group_kind, {})
        existing = grp_map.get(shard.shard_id)
        if existing is not None:
            if existing != shard:
                raise ValueError(
                    f"[duplicate_owner] ({op_name}, {phase}, {shard.group_kind}) "
                    f"conflicting declarations for shard_id={shard.shard_id}: "
                    f"{existing} vs {shard}."
                )
            continue
        grp_map[shard.shard_id] = shard

    for group_kind, grp_map in by_group.items():
        sorted_shards = sorted(grp_map.values(), key=lambda s: (s.global_start, s.global_end))
        for prev, curr in zip(sorted_shards, sorted_shards[1:], strict=False):
            if curr.global_start < prev.global_end:
                raise ValueError(
                    f"[overlapping_owner_span] ({op_name}, {phase}, {group_kind}) "
                    f"shards {prev.shard_id} [{prev.global_start}, {prev.global_end}) and "
                    f"{curr.shard_id} [{curr.global_start}, {curr.global_end}) overlap."
                )
            if curr.global_start > prev.global_end:
                raise ValueError(
                    f"[missing_owner_span] ({op_name}, {phase}, {group_kind}) "
                    f"gap between [{prev.global_start}, {prev.global_end}) and "
                    f"[{curr.global_start}, {curr.global_end})."
                )


def _validate_engram_placements(
    placements: Sequence[EngramTablePlacement],
    world_size: int,
    *,
    require_full_coverage: bool = True,
) -> None:
    by_table: dict[tuple[int, int, int], dict[int, EngramTablePlacement]] = {}
    for p in placements:
        if p.layer_id_1based not in HY41_ENGRAM_LAYER_IDS_1BASED:
            raise ValueError(
                f"[invalid_engram_layer] layer_id_1based={p.layer_id_1based} must be in "
                f"{HY41_ENGRAM_LAYER_IDS_1BASED} (avoid double-decremented 0-based IDs)."
            )
        if p.layer_id_0based != p.layer_id_1based - 1:
            raise ValueError(
                f"[invalid_engram_layer] layer_id_0based={p.layer_id_0based} != "
                f"layer_id_1based-1 ({p.layer_id_1based - 1})."
            )
        if p.ngram_order not in HY41_ENGRAM_ORDERS:
            raise ValueError(
                f"[invalid_engram_order] ngram_order={p.ngram_order} must be in "
                f"{HY41_ENGRAM_ORDERS}."
            )
        if p.head_id < 0 or p.head_id >= HY41_ENGRAM_HEADS_PER_ORDER:
            raise ValueError(
                f"[invalid_engram_head] head_id={p.head_id} out of "
                f"[0, {HY41_ENGRAM_HEADS_PER_ORDER})."
            )
        if p.owner_rank < 0 or p.owner_rank >= world_size:
            raise ValueError(
                f"[rank_out_of_range] engram owner_rank={p.owner_rank} out of "
                f"[0, {world_size})."
            )
        if not p.frozen:
            raise ValueError(
                f"[engram_not_frozen] Engram table "
                f"(L{p.layer_id_1based}, n={p.ngram_order}, h={p.head_id}) must stay frozen."
            )
        if not _is_prime(p.prime_vocab_size):
            raise ValueError(
                f"[invalid_engram_prime] prime_vocab_size={p.prime_vocab_size} is not prime."
            )
        if p.row_start < 0 or p.row_end <= p.row_start or p.row_end > p.prime_vocab_size:
            raise ValueError(
                f"[invalid_engram_span] [{p.row_start}, {p.row_end}) invalid for "
                f"prime_vocab_size={p.prime_vocab_size}."
            )
        table_key = (p.layer_id_1based, p.ngram_order, p.head_id)
        table_shards = by_table.setdefault(table_key, {})
        existing = table_shards.get(p.shard_id)
        if existing is not None:
            if existing != p:
                raise ValueError(
                    f"[duplicate_engram_owner] Conflicting shard {p.shard_id} for "
                    f"table {table_key}: {existing} vs {p}."
                )
            continue
        table_shards[p.shard_id] = p

    for table_key, table_shards in by_table.items():
        ordered = sorted(table_shards.values(), key=lambda x: (x.row_start, x.row_end))
        vocab = ordered[0].prime_vocab_size
        if any(x.prime_vocab_size != vocab for x in ordered):
            raise ValueError(
                f"[inconsistent_engram_prime] Table {table_key} has mixed prime_vocab_size."
            )
        for prev, curr in zip(ordered, ordered[1:], strict=False):
            if curr.row_start < prev.row_end:
                raise ValueError(
                    f"[overlapping_engram_owner] Table {table_key} shards {prev.shard_id} "
                    f"[{prev.row_start}, {prev.row_end}) and {curr.shard_id} "
                    f"[{curr.row_start}, {curr.row_end}) overlap."
                )
            if curr.row_start > prev.row_end:
                raise ValueError(
                    f"[missing_engram_owner] Table {table_key} row gap between "
                    f"{prev.row_end} and {curr.row_start}."
                )
        if require_full_coverage and (ordered[0].row_start != 0 or ordered[-1].row_end != vocab):
            raise ValueError(
                f"[missing_engram_owner] Table {table_key} covers "
                f"[{ordered[0].row_start}, {ordered[-1].row_end}), expected [0, {vocab})."
            )


def validate_ownership_trace(
    trace: OwnershipTrace,
    *,
    require_all_ranks: bool = True,
    allowed_backends: Iterable[str] | None = None,
) -> ValidationReport:
    """Validate a complete ``OwnershipTrace`` and fail closed on any violation."""
    if trace.contract != CONTRACT:
        raise ValueError(f"[invalid_contract] Expected {CONTRACT!r}, got {trace.contract!r}.")
    if not trace.trace_id:
        raise ValueError("[invalid_trace_id] trace_id must be non-empty.")
    trace.topology.validate()
    if trace.world_size != trace.topology.world_size:
        raise ValueError(
            f"[invalid_topology] trace.world_size={trace.world_size} != "
            f"topology.world_size={trace.topology.world_size}."
        )
    if not trace.events:
        raise ValueError("[empty_trace] Trace must contain at least one RankEvent.")

    events_by_op: dict[tuple[str, str], list[RankEvent]] = {}
    all_engram_placements: list[EngramTablePlacement] = []

    for ev in trace.events:
        if ev.world_size != trace.world_size:
            raise ValueError(
                f"[invalid_world_size] Event ({ev.op_name}, rank={ev.rank}) "
                f"world_size={ev.world_size} != trace.world_size={trace.world_size}."
            )
        if ev.rank < 0 or ev.rank >= trace.world_size:
            raise ValueError(
                f"[rank_out_of_range] Event ({ev.op_name}) has invalid rank={ev.rank} "
                f"for world_size={trace.world_size}."
            )
        if ev.topology != trace.topology:
            raise ValueError(
                f"[inconsistent_topology] Event ({ev.op_name}, rank={ev.rank}) "
                f"topology={ev.topology} != trace.topology={trace.topology}."
            )
        if ev.source_role not in SOURCE_ROLES:
            raise ValueError(
                f"[invalid_source_role] Event ({ev.op_name}, rank={ev.rank}) "
                f"source_role={ev.source_role!r} not in {SOURCE_ROLES}."
            )
        if ev.mode not in RL_KERNEL_MODES:
            raise ValueError(
                f"[invalid_mode] Event ({ev.op_name}, rank={ev.rank}) "
                f"mode={ev.mode!r} not in {RL_KERNEL_MODES}."
            )
        if ev.phase not in PHASES:
            raise ValueError(
                f"[invalid_phase] Event ({ev.op_name}, rank={ev.rank}) "
                f"phase={ev.phase!r} not in {PHASES}."
            )
        if ev.reduction_order not in REDUCTION_ORDERS:
            raise ValueError(
                f"[invalid_reduction_order] Event ({ev.op_name}, rank={ev.rank}) "
                f"reduction_order={ev.reduction_order!r} not in {REDUCTION_ORDERS}."
            )
        if ev.logical_pos_start < 0 or ev.logical_pos_end < ev.logical_pos_start:
            raise ValueError(
                f"[invalid_logical_pos] Event ({ev.op_name}, rank={ev.rank}) "
                f"span [{ev.logical_pos_start}, {ev.logical_pos_end}) is invalid."
            )
        if not is_registered_backend_id(ev.backend_id, allowed_backends=allowed_backends):
            raise ValueError(
                f"[fabricated_backend] Event ({ev.op_name}, rank={ev.rank}) "
                f"uses unregistered backend_id={ev.backend_id!r}."
            )
        if ev.fallback_used:
            if ev.mode == "Strict":
                raise ValueError(
                    f"[forbidden_fallback] Event ({ev.op_name}, rank={ev.rank}) "
                    "reported fallback_used=True in Strict mode."
                )
            if not ev.fallback_reason or not ev.fallback_reason.strip():
                raise ValueError(
                    f"[undeclared_fallback] Event ({ev.op_name}, rank={ev.rank}) "
                    "reported fallback_used=True without fallback_reason."
                )
        events_by_op.setdefault((ev.op_name, ev.phase), []).append(ev)
        all_engram_placements.extend(ev.engram_placements)

    expected_ranks = set(range(trace.world_size))
    for key, op_events in events_by_op.items():
        op_name, phase = key
        present_ranks = {e.rank for e in op_events}
        if require_all_ranks and present_ranks != expected_ranks:
            missing = sorted(expected_ranks - present_ranks)
            raise ValueError(
                f"[absent_rank] ({op_name}, {phase}) missing ranks {missing} "
                f"(expected 0..{trace.world_size - 1})."
            )
        reduction_orders = {e.reduction_order for e in op_events}
        if len(reduction_orders) > 1:
            raise ValueError(
                f"[inconsistent_reduction_order] ({op_name}, {phase}) "
                f"mixed reduction_orders: {sorted(reduction_orders)}."
            )
        backends = {e.backend_id for e in op_events}
        if len(backends) > 1:
            raise ValueError(
                f"[inconsistent_backend] ({op_name}, {phase}) "
                f"mixed backends across ranks: {sorted(backends)}."
            )
        all_owners: list[ShardOwnership] = []
        for e in op_events:
            all_owners.extend(e.shard_owners)
        if all_owners:
            _validate_shard_owners(key, all_owners, trace.world_size)

    if all_engram_placements:
        _validate_engram_placements(all_engram_placements, trace.world_size)

    return ValidationReport(
        contract=trace.contract,
        trace_id=trace.trace_id,
        num_events=len(trace.events),
        num_ops=len(events_by_op),
        world_size=trace.world_size,
        digest_sha256=trace.sha256_digest(),
    )


def build_synthetic_ownership_trace(
    *,
    trace_id: str = "hy41-synthetic-ws2",
    topology: GroupTopology | None = None,
    mode: str = "Strict",
    prime_vocab_size: int = 101,
    seq_len: int = 128,
) -> OwnershipTrace:
    """Build a valid synthetic multi-rank trace covering all 6 groups & Engram layers."""
    if topology is None:
        topology = GroupTopology(
            tp_size=2, sp_size=2, ep_size=2, cp_size=1, pp_size=1, dp_size=1, world_size=2
        )
    topology.validate()
    ws = topology.world_size

    # Canonical shard ownership declarations spanning all 6 parallel group kinds.
    group_specs = (
        ("TP", "hy41_tp_row_proj", "triton_hy41_ws2_tp_gemm", "ascending_global_tile", 3072),
        ("SP", "hy41_sp_norm_ihc", "triton_hy41_ws2_sp_ihc", "ascending_rank", seq_len),
        ("EP", "hy41_ep_moe_combine", "cuda_hy41_moe_combine", "canonical_token_slot", 512),
        ("CP", "hy41_cp_swa_attn", "triton_hy41_cp_swa", "canonical_global_position", seq_len),
        ("PP", "hy41_pp_stage_handoff", "nccl_all_gather_canonical", "ascending_rank", 42),
        ("DP", "hy41_dp_logprob_sync", "triton_hy41_fp32_logp", "ascending_global_tile", 120832),
    )

    engram_placements: list[EngramTablePlacement] = []
    idx = 0
    for layer_1b in HY41_ENGRAM_LAYER_IDS_1BASED:
        for order in HY41_ENGRAM_ORDERS:
            for head_id in range(HY41_ENGRAM_HEADS_PER_ORDER):
                owner = idx % ws
                engram_placements.append(
                    EngramTablePlacement(
                        layer_id_1based=layer_1b,
                        layer_id_0based=layer_1b - 1,
                        ngram_order=order,
                        head_id=head_id,
                        shard_id=0,
                        owner_rank=owner,
                        row_start=0,
                        row_end=prime_vocab_size,
                        prime_vocab_size=prime_vocab_size,
                        host_offloaded=True,
                        frozen=True,
                    )
                )
                idx += 1
    engram_tuple = tuple(engram_placements)

    events: list[RankEvent] = []
    for group_kind, op_name, backend_id, red_order, total_dim in group_specs:
        shard_size = max(1, total_dim // ws)
        owners: list[ShardOwnership] = []
        for r in range(ws):
            start = r * shard_size
            end = total_dim if r == ws - 1 else (r + 1) * shard_size
            owners.append(
                ShardOwnership(
                    group_kind=group_kind,
                    shard_id=r,
                    owner_rank=r,
                    num_shards=ws,
                    global_start=start,
                    global_end=end,
                )
            )
        owners_tuple = tuple(owners)
        for r in range(ws):
            events.append(
                RankEvent(
                    sample_id="sample-0",
                    seq_id=0,
                    logical_pos_start=0,
                    logical_pos_end=seq_len,
                    policy_version=0,
                    source_role="grad_actor",
                    rank=r,
                    world_size=ws,
                    op_name=op_name,
                    backend_id=backend_id,
                    mode=mode,
                    phase="prefill",
                    reduction_order=red_order,
                    topology=topology,
                    shard_owners=owners_tuple,
                    engram_placements=engram_tuple if group_kind == "EP" and r == 0 else (),
                    fallback_used=False,
                    fallback_reason=None,
                )
            )

    return OwnershipTrace(
        trace_id=trace_id,
        world_size=ws,
        topology=topology,
        events=tuple(events),
    )


__all__ = [
    "CONTRACT",
    "HY41_ENGRAM_HEADS_PER_ORDER",
    "HY41_ENGRAM_LAYER_IDS_0BASED",
    "HY41_ENGRAM_LAYER_IDS_1BASED",
    "HY41_ENGRAM_ORDERS",
    "PARALLEL_GROUP_KINDS",
    "PHASES",
    "REDUCTION_ORDERS",
    "REGISTERED_BACKEND_IDS",
    "REGISTERED_BACKEND_PREFIXES",
    "RL_KERNEL_MODES",
    "SOURCE_ROLES",
    "EngramTablePlacement",
    "GroupTopology",
    "OwnershipTrace",
    "RankEvent",
    "ShardOwnership",
    "ValidationReport",
    "build_synthetic_ownership_trace",
    "is_registered_backend_id",
    "validate_ownership_trace",
]
