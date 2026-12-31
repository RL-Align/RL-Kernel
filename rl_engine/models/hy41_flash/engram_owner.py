# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Deterministic Engram host-table ownership and sharding for Hy4.1-flash (RFC #1408 row 30b).

Complements row 30a (EP2..32 routed MoE experts, PR #1474) and builds on row 18a
(prime-hash bucket IDs matching Transformers #50903 / PR #1503) by defining:
- ``EngramOwnershipPlan`` supporting both ``table_sharded`` (cleanly handling
  ``world_size`` in ``{1, 2, 4, 8, 16, 32}`` including empty ranks when
  ``world_size > 16``) and ``vocab_row_sharded`` (disjoint contiguous
  ``[row_start, row_end)`` spans across all ranks).
- Fail-closed plan validation rejecting missing owners, row gaps, duplicate
  or overlapping slots, invalid 1-based layer IDs, non-prime moduli, and
  mismatched ``prime_vocab_sizes`` lengths.
- Cross-rank canonical plan digest and local table setup error validation
  (``validate_engram_ownership_group``) executed once at setup so conflicting
  plans or bad local tables on any rank fail closed together without hanging.
- ``FrozenHostEngramStore`` enforcing frozen CPU-offloaded tables (pinned host
  memory + compact H2D transfer when CUDA is available) and uniform OOB-to-zero
  bucket ID handling (``id < 0`` or ``id >= prime_vocab_size``) across both
  ``table_sharded`` and ``vocab_row_sharded`` modes.
- Compact owned-row collective communication (``dist.all_to_all_single``) and
  unique-owner direct scatter fan-in (``hy41_engram_canonical_fanin``) with zero
  shard summation (preserving ``-0.0`` bit-for-bit) and strict ``ple_mask``
  zeroing. Distributed lookups require every rank in ``group`` to pass identical
  ``hash_ids`` (same ``T`` and exact bucket IDs), enforced fail-closed with zero
  extra collectives by piggybacking ``T`` and a 256-bit SHA-256 digest onto the
  row-counts ``all_gather``.
"""

from __future__ import annotations

import hashlib
import struct
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import torch
import torch.distributed as dist
from torch import Tensor

from rl_engine.backends.shared.triton.hy41_flash.engram_owner import (
    _TRITON_AVAILABLE,
    hy41_engram_canonical_scatter_fanin_triton,
)

CONTRACT = "hy41-engram-host-table-owner-v1"
HY41_ENGRAM_LAYER_IDS_1BASED: tuple[int, ...] = (2, 12, 22, 32)
HY41_ENGRAM_ORDERS: tuple[int, ...] = (2, 3)
HY41_ENGRAM_HEADS_PER_ORDER = 8
HY41_ENGRAM_HEAD_DIM = 96
HY41_ENGRAM_ORDER_DIM = 768
SUPPORTED_OWNERSHIP_MODES: tuple[str, ...] = ("table_sharded", "vocab_row_sharded")
_INTEGER_DTYPES = (torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64)


def _require_int_tensor(t: Tensor, name: str) -> None:
    if t.dtype not in _INTEGER_DTYPES:
        raise TypeError(f"{name} must have an integer dtype, got {t.dtype}.")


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


@dataclass(frozen=True)
class EngramShardSpec:
    """Single shard ownership assignment for one Hy4.1-flash Engram prime table."""

    layer_id_1based: int
    ngram_order: int
    head_id: int
    shard_id: int
    owner_rank: int
    row_start: int
    row_end: int
    prime_vocab_size: int

    @property
    def table_key(self) -> tuple[int, int, int]:
        return (self.layer_id_1based, self.ngram_order, self.head_id)


@dataclass(frozen=True)
class EngramOwnershipPlan:
    """Complete deterministic ownership plan for one Hy4.1-flash Engram layer."""

    layer_id_1based: int
    world_size: int
    mode: str
    prime_vocab_sizes: tuple[int, ...]  # length == len(orders) * heads_per_order
    shards: tuple[EngramShardSpec, ...]
    num_orders: int = len(HY41_ENGRAM_ORDERS)
    heads_per_order: int = HY41_ENGRAM_HEADS_PER_ORDER

    @property
    def num_slots(self) -> int:
        return self.num_orders * self.heads_per_order

    def shards_for_rank(self, rank: int) -> tuple[EngramShardSpec, ...]:
        return tuple(s for s in self.shards if s.owner_rank == rank)

    def plan_digest(self) -> str:
        """Return a canonical SHA-256 hex digest identifying this ownership plan."""
        h = hashlib.sha256()
        h.update(
            f"{CONTRACT}|L={self.layer_id_1based}|ws={self.world_size}|mode={self.mode}|"
            f"orders={self.num_orders}|hpo={self.heads_per_order}|"
            f"primes={self.prime_vocab_sizes}".encode()
        )
        canonical_shards = sorted(
            self.shards,
            key=lambda s: (
                s.layer_id_1based,
                s.ngram_order,
                s.head_id,
                s.shard_id,
                s.owner_rank,
                s.row_start,
                s.row_end,
                s.prime_vocab_size,
            ),
        )
        for s in canonical_shards:
            h.update(
                f"|{s.layer_id_1based},{s.ngram_order},{s.head_id},{s.shard_id},"
                f"{s.owner_rank},{s.row_start},{s.row_end},{s.prime_vocab_size}".encode()
            )
        return h.hexdigest()


def build_engram_ownership_plan(
    *,
    layer_id_1based: int,
    world_size: int,
    prime_vocab_sizes: Sequence[int],
    mode: str = "table_sharded",
    heads_per_order: int = HY41_ENGRAM_HEADS_PER_ORDER,
) -> EngramOwnershipPlan:
    """Build a canonical deterministic ownership plan for one Engram layer."""
    if mode not in SUPPORTED_OWNERSHIP_MODES:
        raise ValueError(f"Unsupported mode {mode!r}; expected {SUPPORTED_OWNERSHIP_MODES}.")
    if world_size <= 0:
        raise ValueError(f"world_size must be positive, got {world_size}.")
    if heads_per_order <= 0:
        raise ValueError(f"heads_per_order must be positive, got {heads_per_order}.")
    num_tables = len(HY41_ENGRAM_ORDERS) * heads_per_order
    if len(prime_vocab_sizes) != num_tables:
        raise ValueError(
            f"[invalid_prime_vocab_sizes] Expected {num_tables} prime_vocab_sizes, "
            f"got {len(prime_vocab_sizes)}."
        )
    primes = tuple(int(p) for p in prime_vocab_sizes)
    shards: list[EngramShardSpec] = []
    idx = 0
    for order in HY41_ENGRAM_ORDERS:
        for head_id in range(heads_per_order):
            vocab = primes[idx]
            if mode == "table_sharded":
                owner = idx % world_size
                shards.append(
                    EngramShardSpec(
                        layer_id_1based=layer_id_1based,
                        ngram_order=order,
                        head_id=head_id,
                        shard_id=0,
                        owner_rank=owner,
                        row_start=0,
                        row_end=vocab,
                        prime_vocab_size=vocab,
                    )
                )
            else:
                base_rows = vocab // world_size
                rem = vocab % world_size
                cursor = 0
                for r in range(world_size):
                    span = base_rows + (1 if r < rem else 0)
                    if span == 0:
                        continue
                    shards.append(
                        EngramShardSpec(
                            layer_id_1based=layer_id_1based,
                            ngram_order=order,
                            head_id=head_id,
                            shard_id=r,
                            owner_rank=r,
                            row_start=cursor,
                            row_end=cursor + span,
                            prime_vocab_size=vocab,
                        )
                    )
                    cursor += span
            idx += 1

    plan = EngramOwnershipPlan(
        layer_id_1based=layer_id_1based,
        world_size=world_size,
        mode=mode,
        prime_vocab_sizes=primes,
        shards=tuple(shards),
        num_orders=len(HY41_ENGRAM_ORDERS),
        heads_per_order=heads_per_order,
    )
    validate_engram_ownership_plan(plan)
    return plan


def validate_engram_ownership_plan(plan: EngramOwnershipPlan) -> None:
    """Fail-closed validation of an ``EngramOwnershipPlan``."""
    if plan.mode not in SUPPORTED_OWNERSHIP_MODES:
        raise ValueError(f"[invalid_mode] Unknown ownership mode {plan.mode!r}.")
    if plan.layer_id_1based not in HY41_ENGRAM_LAYER_IDS_1BASED:
        raise ValueError(
            f"[invalid_engram_layer] layer_id_1based={plan.layer_id_1based} must be in "
            f"{HY41_ENGRAM_LAYER_IDS_1BASED} (avoid double-decremented 0-based IDs)."
        )
    if plan.world_size <= 0:
        raise ValueError(f"[invalid_world_size] world_size={plan.world_size} must be positive.")
    if plan.num_orders != len(HY41_ENGRAM_ORDERS):
        raise ValueError(
            f"[invalid_num_orders] num_orders={plan.num_orders} != expected "
            f"{len(HY41_ENGRAM_ORDERS)}."
        )
    if plan.heads_per_order <= 0:
        raise ValueError(
            f"[invalid_heads_per_order] heads_per_order={plan.heads_per_order} must be positive."
        )
    expected_num_tables = plan.num_orders * plan.heads_per_order
    if len(plan.prime_vocab_sizes) != expected_num_tables:
        raise ValueError(
            f"[invalid_prime_vocab_sizes] Expected {expected_num_tables} prime_vocab_sizes, "
            f"got {len(plan.prime_vocab_sizes)}."
        )

    expected_tables: dict[tuple[int, int, int], int] = {}
    idx = 0
    for order in HY41_ENGRAM_ORDERS:
        for head_id in range(plan.heads_per_order):
            vocab = int(plan.prime_vocab_sizes[idx])
            if not _is_prime(vocab):
                raise ValueError(
                    f"[invalid_engram_prime] Table (L{plan.layer_id_1based}, n={order}, "
                    f"h={head_id}) has non-prime vocab_size={vocab}."
                )
            expected_tables[(plan.layer_id_1based, order, head_id)] = vocab
            idx += 1

    seen_shards: dict[tuple[tuple[int, int, int], int], EngramShardSpec] = {}
    by_table: dict[tuple[int, int, int], list[EngramShardSpec]] = {k: [] for k in expected_tables}
    for s in plan.shards:
        if s.owner_rank < 0 or s.owner_rank >= plan.world_size:
            raise ValueError(
                f"[rank_out_of_range] Shard {s.table_key}#{s.shard_id} has "
                f"owner_rank={s.owner_rank} for world_size={plan.world_size}."
            )
        if s.table_key not in expected_tables:
            raise ValueError(f"[unexpected_table] Unexpected table key {s.table_key}.")
        vocab = expected_tables[s.table_key]
        if s.prime_vocab_size != vocab:
            raise ValueError(
                f"[inconsistent_engram_prime] Shard {s.table_key}#{s.shard_id} has "
                f"prime_vocab_size={s.prime_vocab_size} != expected {vocab}."
            )
        if s.row_start < 0 or s.row_end <= s.row_start or s.row_end > vocab:
            raise ValueError(
                f"[invalid_row_span] Shard {s.table_key}#{s.shard_id} span "
                f"[{s.row_start}, {s.row_end}) out of [0, {vocab})."
            )
        sk = (s.table_key, s.shard_id)
        if sk in seen_shards:
            raise ValueError(f"[duplicate_owner] Duplicate shard declaration for {sk}.")
        seen_shards[sk] = s
        by_table[s.table_key].append(s)

    for table_key, t_shards in by_table.items():
        if not t_shards:
            raise ValueError(f"[missing_owner] Table {table_key} has no owning shard.")
        ordered = sorted(t_shards, key=lambda x: (x.row_start, x.row_end))
        vocab = expected_tables[table_key]
        if ordered[0].row_start != 0:
            raise ValueError(
                f"[missing_owner] Table {table_key} missing rows [0, {ordered[0].row_start})."
            )
        for prev, curr in zip(ordered, ordered[1:], strict=False):
            if curr.row_start < prev.row_end:
                raise ValueError(
                    f"[duplicate_owner] Table {table_key} overlapping rows "
                    f"[{prev.row_start}, {prev.row_end}) and [{curr.row_start}, {curr.row_end})."
                )
            if curr.row_start > prev.row_end:
                raise ValueError(
                    f"[missing_owner] Table {table_key} missing rows "
                    f"[{prev.row_end}, {curr.row_start})."
                )
        if ordered[-1].row_end != vocab:
            raise ValueError(
                f"[missing_owner] Table {table_key} missing rows [{ordered[-1].row_end}, {vocab})."
            )


def validate_engram_ownership_group(
    store_or_plan: FrozenHostEngramStore | EngramOwnershipPlan,
    group: dist.ProcessGroup,
    *,
    rank: int | None = None,
    local_error: str | None = None,
) -> str:
    """Compare the canonical plan digest and setup status across all ranks in ``group``.

    Every rank gathers every peer's digest, metadata, and any local table setup
    error before checking, so either all ranks return the agreed digest or all
    ranks raise ``ValueError`` together (preventing silent missing-owner /
    duplicate-slot corruption and single-rank setup hangs).
    """
    if isinstance(store_or_plan, FrozenHostEngramStore):
        plan = store_or_plan.plan
        declared_rank: int | None = store_or_plan.rank
    else:
        plan = store_or_plan
        declared_rank = rank

    ws = dist.get_world_size(group)
    actual_rank = dist.get_rank(group)
    plan_err: str | None = None
    try:
        validate_engram_ownership_plan(plan)
        digest = plan.plan_digest()
    except ValueError as exc:
        plan_err = str(exc)
        digest = ""

    payload = {
        "actual_rank": actual_rank,
        "declared_rank": declared_rank,
        "plan_world_size": plan.world_size,
        "mode": plan.mode,
        "layer_id_1based": plan.layer_id_1based,
        "digest": digest,
        "plan_err": plan_err,
        "local_error": local_error,
    }
    gathered: list[dict[str, object] | None] = [None] * ws
    dist.all_gather_object(gathered, payload, group=group)

    entries = [entry for entry in gathered if entry is not None]
    for entry in entries:
        if entry["plan_err"] is not None:
            raise ValueError(
                f"[plan_mismatch] Rank {entry['actual_rank']} has invalid plan: "
                f"{entry['plan_err']}"
            )
    bad_ws = [
        (entry["actual_rank"], entry["plan_world_size"])
        for entry in entries
        if entry["plan_world_size"] != ws
    ]
    if bad_ws:
        raise ValueError(
            f"[invalid_world_size] Ranks have plan world_size != group size {ws}: {bad_ws}."
        )
    bad_rank = [
        (entry["actual_rank"], entry["declared_rank"])
        for entry in entries
        if entry["declared_rank"] is not None and entry["declared_rank"] != entry["actual_rank"]
    ]
    if bad_rank:
        raise ValueError(
            f"[rank_mismatch] Store rank does not match process-group rank: {bad_rank}."
        )
    ref_digest = str(entries[0]["digest"])
    if any(str(entry["digest"]) != ref_digest for entry in entries[1:]):
        summary = [
            (
                f"r{entry['actual_rank']}(mode={entry['mode']},"
                f"L={entry['layer_id_1based']},digest={str(entry['digest'])[:12]})"
            )
            for entry in entries
        ]
        raise ValueError(
            "[plan_mismatch] Conflicting EngramOwnershipPlan across ranks in group "
            f"(missing-owner / duplicate-slot conflict): {', '.join(summary)}."
        )
    for entry in entries:
        if entry["local_error"] is not None:
            raise ValueError(
                f"[engram_setup_error] Rank {entry['actual_rank']} failed local store setup: "
                f"{entry['local_error']}"
            )
    return ref_digest


class FrozenHostEngramStore:
    """Rank-local frozen host-offloaded Engram table store with pinned H2D staging."""

    def __init__(
        self,
        plan: EngramOwnershipPlan,
        rank: int,
        local_tables: Mapping[tuple[tuple[int, int, int], int], Tensor],
        *,
        pin_memory: bool = False,
        group: dist.ProcessGroup | None = None,
    ) -> None:
        self.plan = plan
        self.rank = rank
        self.owned_shards: tuple[EngramShardSpec, ...] = ()
        self.pin_memory = bool(pin_memory and torch.cuda.is_available())
        self._tables: dict[tuple[tuple[int, int, int], int], Tensor] = {}
        self._verified_groups: list[dist.ProcessGroup] = []

        local_error: str | None = None
        try:
            validate_engram_ownership_plan(plan)
            if rank < 0 or rank >= plan.world_size:
                raise ValueError(
                    f"[rank_out_of_range] rank={rank} for world_size={plan.world_size}."
                )
            self.owned_shards = plan.shards_for_rank(rank)
            expected_keys = {(s.table_key, s.shard_id): s for s in self.owned_shards}
            if set(local_tables.keys()) != set(expected_keys.keys()):
                raise ValueError(
                    f"[ownership_mismatch] Rank {rank} local tables {sorted(local_tables.keys())} "
                    f"!= plan {sorted(expected_keys.keys())}."
                )
            for sk, spec in expected_keys.items():
                t = local_tables[sk]
                if t.requires_grad:
                    raise ValueError(
                        f"[engram_not_frozen] Rank {rank} table {sk} has requires_grad=True."
                    )
                if t.device.type != "cpu":
                    raise ValueError(
                        f"[engram_not_on_host] Rank {rank} table {sk} must reside on CPU, "
                        f"got {t.device}."
                    )
                expected_rows = spec.row_end - spec.row_start
                if t.ndim != 2 or t.shape[0] != expected_rows:
                    raise ValueError(
                        f"[engram_shape_mismatch] Rank {rank} table {sk} shape {tuple(t.shape)} "
                        f"expected rows={expected_rows}."
                    )
                stored = t.detach().contiguous()
                if self.pin_memory and not stored.is_pinned():
                    stored = stored.pin_memory()
                self._tables[sk] = stored
        except (ValueError, TypeError) as exc:
            if group is None:
                raise
            local_error = str(exc)

        if group is not None:
            validate_engram_ownership_group(self, group, local_error=local_error)
            self._verified_groups.append(group)

    @property
    def is_empty(self) -> bool:
        return len(self.owned_shards) == 0

    def verify_group_plan(self, group: dist.ProcessGroup) -> str:
        """Validate this store's plan digest across ``group`` (cached per group)."""
        if any(g is group for g in self._verified_groups):
            return self.plan.plan_digest()
        digest = validate_engram_ownership_group(self, group)
        self._verified_groups.append(group)
        return digest

    def head_dim(self) -> int | None:
        if not self._tables:
            return None
        return next(iter(self._tables.values())).shape[1]

    def sha256_digest(self) -> str:
        h = hashlib.sha256()
        for sk in sorted(self._tables):
            t = self._tables[sk]
            h.update(f"{sk}:{tuple(t.shape)}:{t.dtype}".encode())
            h.update(t.contiguous().view(torch.uint8).numpy().tobytes())
        return h.hexdigest()

    def lookup_local_compact(
        self,
        hash_ids: Tensor,
        *,
        device: torch.device | str = "cpu",
        head_dim: int = HY41_ENGRAM_HEAD_DIM,
        dtype: torch.dtype = torch.float32,
    ) -> tuple[Tensor, Tensor]:
        """Lookup only this rank's owned ``(token, slot)`` rows as compact ``(flat_idx, vals)``.

        Out-of-range bucket IDs (``id < 0`` such as the vLLM ``-1`` sentinel, or
        ``id >= prime_vocab_size``) are uniformly ignored in both ``table_sharded``
        and ``vocab_row_sharded`` modes so they resolve deterministically to zeros
        without raising ``IndexError``.

        Returns ``(flat_indices, values)`` on ``device`` with shapes ``[M]``
        (``int64``) and ``[M, head_dim]`` (``dtype``), where ``flat_idx = tok * num_slots + slot``
        and ``M <= T * num_slots``.
        """
        _require_int_tensor(hash_ids, "hash_ids")
        num_slots = self.plan.num_slots
        if hash_ids.ndim != 2 or hash_ids.shape[1] != num_slots:
            raise ValueError(f"hash_ids must be 2-D [T, {num_slots}], got {tuple(hash_ids.shape)}.")
        num_tokens = int(hash_ids.shape[0])
        target_dev = torch.device(device)
        if num_tokens == 0 or not self.owned_shards:
            return (
                torch.empty((0,), dtype=torch.int64, device=target_dev),
                torch.empty((0, head_dim), dtype=dtype, device=target_dev),
            )

        ids_cpu = hash_ids.detach().to(device="cpu", dtype=torch.int64)
        idx_chunks: list[Tensor] = []
        val_chunks: list[Tensor] = []
        for spec in self.owned_shards:
            slot_idx = (spec.ngram_order - HY41_ENGRAM_ORDERS[0]) * self.plan.heads_per_order + (
                spec.head_id
            )
            tbl = self._tables[(spec.table_key, spec.shard_id)]
            if tbl.shape[1] != head_dim:
                raise ValueError(
                    f"[engram_shape_mismatch] Table {spec.table_key}#{spec.shard_id} has "
                    f"head_dim={tbl.shape[1]} != requested {head_dim}."
                )
            slot_ids = ids_cpu[:, slot_idx]
            owned_mask = (slot_ids >= spec.row_start) & (slot_ids < spec.row_end)
            if bool(owned_mask.all()):
                tok_indices = torch.arange(num_tokens, dtype=torch.int64)
                local_ids = (slot_ids - spec.row_start).contiguous()
                idx_chunks.append(tok_indices * num_slots + slot_idx)
                val_chunks.append(tbl.index_select(0, local_ids).to(dtype))
            elif bool(owned_mask.any()):
                tok_indices = torch.nonzero(owned_mask, as_tuple=False).reshape(-1)
                local_ids = (slot_ids[tok_indices] - spec.row_start).contiguous()
                idx_chunks.append(tok_indices * num_slots + slot_idx)
                val_chunks.append(tbl.index_select(0, local_ids).to(dtype))

        if not idx_chunks:
            return (
                torch.empty((0,), dtype=torch.int64, device=target_dev),
                torch.empty((0, head_dim), dtype=dtype, device=target_dev),
            )

        flat_idx_cpu = torch.cat(idx_chunks, dim=0).contiguous()
        vals_cpu = torch.cat(val_chunks, dim=0).contiguous()
        if target_dev.type == "cpu":
            return flat_idx_cpu, vals_cpu
        if self.pin_memory:
            return (
                flat_idx_cpu.pin_memory().to(device=target_dev, non_blocking=True),
                vals_cpu.pin_memory().to(device=target_dev, non_blocking=True),
            )
        return (
            flat_idx_cpu.to(device=target_dev, non_blocking=False),
            vals_cpu.to(device=target_dev, non_blocking=False),
        )

    def lookup_local(
        self,
        hash_ids: Tensor,
        *,
        device: torch.device | str = "cpu",
        head_dim: int = HY41_ENGRAM_HEAD_DIM,
        dtype: torch.dtype = torch.float32,
    ) -> Tensor:
        """Lookup locally owned contributions into dense ``[T, num_slots, head_dim]``.

        Zeros appear wherever this rank is not the owner or ``hash_ids`` is
        out-of-range (``< 0`` or ``>= prime_vocab_size``). Preserves ``-0.0``
        bit-for-bit on owned rows.
        """
        flat_idx, vals = self.lookup_local_compact(
            hash_ids, device=device, head_dim=head_dim, dtype=dtype
        )
        num_tokens, num_slots = hash_ids.shape
        out = torch.zeros((num_tokens, num_slots, head_dim), dtype=dtype, device=vals.device)
        if flat_idx.numel() > 0:
            out.view(num_tokens * num_slots, head_dim)[flat_idx] = vals
        return out


def build_rank_stores_from_full_tables(
    plan: EngramOwnershipPlan,
    full_tables: Sequence[Tensor],
    *,
    pin_memory: bool = False,
) -> list[FrozenHostEngramStore]:
    """Partition full host tables across all ranks according to ``plan``."""
    validate_engram_ownership_plan(plan)
    num_tables = plan.num_slots
    if len(full_tables) != num_tables:
        raise ValueError(f"Expected {num_tables} full_tables, got {len(full_tables)}.")
    per_rank: list[dict[tuple[tuple[int, int, int], int], Tensor]] = [
        {} for _ in range(plan.world_size)
    ]
    for s in plan.shards:
        slot_idx = (s.ngram_order - HY41_ENGRAM_ORDERS[0]) * plan.heads_per_order + s.head_id
        tbl = full_tables[slot_idx]
        if tbl.requires_grad:
            raise ValueError(f"[engram_not_frozen] Table slot {slot_idx} has requires_grad=True.")
        if tbl.device.type != "cpu":
            raise ValueError(
                f"[engram_not_on_host] Table slot {slot_idx} must reside on CPU, got {tbl.device}."
            )
        per_rank[s.owner_rank][(s.table_key, s.shard_id)] = (
            tbl[s.row_start : s.row_end].detach().contiguous()
        )
    return [
        FrozenHostEngramStore(plan, r, per_rank[r], pin_memory=pin_memory)
        for r in range(plan.world_size)
    ]


def _validate_slot_order(
    num_slots: int,
    fanin_slot_order: Sequence[int] | None,
    *,
    enforce_canonical_order: bool,
) -> tuple[int, ...]:
    canonical = tuple(range(num_slots))
    if fanin_slot_order is None:
        return canonical
    order = tuple(int(v) for v in fanin_slot_order)
    if len(order) != num_slots or sorted(order) != list(canonical):
        raise ValueError(
            f"[reordered_fanin] fanin_slot_order {order} is not a permutation of "
            f"0..{num_slots - 1}."
        )
    if enforce_canonical_order and order != canonical:
        raise ValueError(f"[reordered_fanin] Fan-in slot order {order} != canonical {canonical}.")
    return order


def hy41_engram_canonical_fanin(
    flat_indices: Tensor,
    values: Tensor,
    ple_mask: Tensor,
    *,
    num_tokens: int,
    num_slots: int,
    head_dim: int,
    fanin_slot_order: Sequence[int] | None = None,
    enforce_canonical_order: bool = True,
) -> Tensor:
    """Assemble unique-owner compact rows into ``[T, num_slots, head_dim]`` with mask zeroing.

    Each ``(token, slot)`` may appear at most once in ``flat_indices`` (duplicates
    raise ``ValueError("[duplicate_slot] ...")``). Values are scattered directly
    without summation so ``-0.0`` is preserved bit-for-bit, and ``slot_map``
    controls the actual output slot placement (rejecting non-canonical slot
    orders when ``enforce_canonical_order=True``).
    """
    if ple_mask.shape != (num_tokens,):
        raise ValueError(f"ple_mask shape {tuple(ple_mask.shape)} != {(num_tokens,)}.")
    slot_order = _validate_slot_order(
        num_slots, fanin_slot_order, enforce_canonical_order=enforce_canonical_order
    )
    if flat_indices.ndim != 1 or values.ndim != 2:
        raise ValueError(
            f"Expected flat_indices [M] and values [M, D], got {tuple(flat_indices.shape)} and "
            f"{tuple(values.shape)}."
        )
    if flat_indices.shape[0] != values.shape[0] or values.shape[1] != head_dim:
        raise ValueError(
            f"Compact payload shape mismatch: flat_indices={tuple(flat_indices.shape)}, "
            f"values={tuple(values.shape)}, head_dim={head_dim}."
        )

    dev = values.device
    if num_tokens == 0:
        return torch.empty((0, num_slots, head_dim), device=dev, dtype=values.dtype)

    if flat_indices.numel() > 0:
        idx_i64 = flat_indices.to(device=dev, dtype=torch.int64)
        sorted_idx = torch.sort(idx_i64).values
        max_flat = num_tokens * num_slots
        if int(sorted_idx[0].item()) < 0 or int(sorted_idx[-1].item()) >= max_flat:
            raise ValueError(f"[invalid_slot_index] flat_indices outside [0, {max_flat}).")
        if sorted_idx.numel() > 1 and bool((sorted_idx[1:] == sorted_idx[:-1]).any()):
            raise ValueError(
                "[duplicate_slot] Multiple ranks or shards supplied the same (token, slot)."
            )
    else:
        idx_i64 = flat_indices.to(device=dev, dtype=torch.int64)

    mask_dev = ple_mask.to(device=dev, dtype=torch.bool)
    slot_map = torch.tensor(slot_order, dtype=torch.int64, device=dev)

    if values.is_cuda and _TRITON_AVAILABLE:
        return hy41_engram_canonical_scatter_fanin_triton(
            idx_i64,
            values,
            mask_dev,
            slot_map,
            num_tokens=num_tokens,
            num_slots=num_slots,
            head_dim=head_dim,
        )

    out = torch.zeros((num_tokens, num_slots, head_dim), device=dev, dtype=values.dtype)
    if idx_i64.numel() > 0:
        toks = torch.div(idx_i64, num_slots, rounding_mode="floor")
        slots = idx_i64 - toks * num_slots
        active = mask_dev[toks]
        if bool(active.any()):
            out[toks[active], slot_map[slots[active]]] = values[active]
    return out


def _hash_ids_digest_words(hash_ids: Tensor) -> tuple[int, int, int, int]:
    """Return a deterministic 256-bit SHA-256 digest of ``hash_ids`` as 4 signed int64 words."""
    ids_i64 = hash_ids.detach().to(device="cpu", dtype=torch.int64).contiguous()
    h = hashlib.sha256()
    h.update(f"{ids_i64.shape[0]}x{ids_i64.shape[1]}:".encode())
    h.update(ids_i64.numpy().astype("<i8", copy=False).tobytes())
    w0, w1, w2, w3 = struct.unpack("<4q", h.digest())
    return (int(w0), int(w1), int(w2), int(w3))


def _gather_compact_across_group(
    local_idx: Tensor,
    local_vals: Tensor,
    *,
    num_tokens: int,
    hash_digest: tuple[int, int, int, int],
    group: dist.ProcessGroup,
    target_dev: torch.device,
) -> tuple[Tensor, Tensor]:
    """Exchange only each rank's owned compact rows via ``all_to_all_single``.

    Piggybacks ``num_tokens`` (``T``) and the 256-bit ``hash_ids`` digest onto
    the single row-counts ``all_gather`` (zero extra collectives) and raises
    ``ValueError("[hash_ids_mismatch] ...")`` on every rank if any peer passed
    different ``T`` or bucket IDs.

    Total received rows across all ranks is ``sum(M_r) <= T * num_slots`` rather
    than ``world_size * T * num_slots``.
    """
    ws = dist.get_world_size(group)
    backend = str(dist.get_backend(group)).lower()
    if backend == "gloo":
        comm_dev = torch.device("cpu")
    elif backend == "nccl":
        if target_dev.type != "cuda":
            raise ValueError(f"NCCL group requires a CUDA target device, got {target_dev}.")
        comm_dev = target_dev
    else:
        comm_dev = target_dev

    local_idx_c = local_idx.to(device=comm_dev, dtype=torch.int64).contiguous()
    local_vals_c = local_vals.to(device=comm_dev).contiguous()
    m_local = int(local_idx_c.shape[0])
    head_dim = int(local_vals_c.shape[1])

    h0, h1, h2, h3 = hash_digest
    meta_in = torch.tensor(
        [m_local, num_tokens, h0, h1, h2, h3], dtype=torch.int64, device=comm_dev
    )
    meta_list = [torch.empty((6,), dtype=torch.int64, device=comm_dev) for _ in range(ws)]
    dist.all_gather(meta_list, meta_in, group=group)
    metas = [m.tolist() for m in meta_list]

    ref_t = metas[0][1]
    ref_digest = tuple(metas[0][2:6])
    if any(m[1] != ref_t or tuple(m[2:6]) != ref_digest for m in metas[1:]):
        summary = ", ".join(
            f"r{r}(T={m[1]},digest={m[2] & 0xFFFFFFFFFFFFFFFF:016x})" for r, m in enumerate(metas)
        )
        raise ValueError(
            "[hash_ids_mismatch] All ranks in group must pass identical hash_ids "
            f"(same T and bucket IDs): {summary}."
        )

    counts = [int(m[0]) for m in metas]
    total_rows = sum(counts)

    if total_rows == 0:
        return (
            torch.empty((0,), dtype=torch.int64, device=target_dev),
            torch.empty((0, head_dim), dtype=local_vals.dtype, device=target_dev),
        )

    in_splits = [m_local] * ws
    send_idx = local_idx_c.unsqueeze(0).expand(ws, m_local).reshape(ws * m_local).contiguous()
    recv_idx = torch.empty((total_rows,), dtype=torch.int64, device=comm_dev)
    dist.all_to_all_single(
        recv_idx,
        send_idx,
        output_split_sizes=counts,
        input_split_sizes=in_splits,
        group=group,
    )

    send_vals = (
        local_vals_c.unsqueeze(0)
        .expand(ws, m_local, head_dim)
        .reshape(ws * m_local, head_dim)
        .contiguous()
    )
    recv_vals = torch.empty((total_rows, head_dim), dtype=local_vals.dtype, device=comm_dev)
    dist.all_to_all_single(
        recv_vals,
        send_vals,
        output_split_sizes=counts,
        input_split_sizes=in_splits,
        group=group,
    )

    if comm_dev != target_dev:
        return recv_idx.to(device=target_dev), recv_vals.to(device=target_dev)
    return recv_idx, recv_vals


def hy41_distributed_engram_lookup(
    store_or_stores: FrozenHostEngramStore | Sequence[FrozenHostEngramStore],
    hash_ids: Tensor,
    ple_mask: Tensor,
    *,
    device: torch.device | str | None = None,
    head_dim: int = HY41_ENGRAM_HEAD_DIM,
    dtype: torch.dtype = torch.float32,
    group: dist.ProcessGroup | None = None,
    fanin_slot_order: Sequence[int] | None = None,
) -> Tensor:
    """Deterministic Engram lookup with compact communication & canonical fan-in.

    Takes precomputed ``hash_ids`` of shape ``[T, num_slots]`` (from row 18a /
    Transformers #50903). Out-of-range bucket IDs (``< 0`` or ``>= prime``)
    deterministically yield zeros in both ``table_sharded`` and
    ``vocab_row_sharded`` modes. Every valid ``(token, slot)`` is supplied by
    its unique owner without summation (preserving ``-0.0`` bit-for-bit).

    **Distributed input contract:** Every rank in ``group`` MUST pass identical
    ``hash_ids`` (same token count ``T`` and identical bucket IDs). This
    contract is enforced fail-closed with zero extra collectives by piggybacking
    ``T`` and a 256-bit SHA-256 digest of ``hash_ids`` onto the existing
    row-counts ``all_gather``; any mismatch raises
    ``ValueError("[hash_ids_mismatch] ...")`` on every rank before
    ``dist.all_to_all_single``.

    Supports both:
    - Real distributed execution (pass one ``FrozenHostEngramStore`` + ``group``),
      validating the canonical plan digest once per ``group`` and exchanging
      only owned compact rows via ``dist.all_to_all_single``.
    - Local multi-rank simulation (pass ``Sequence[FrozenHostEngramStore]`` for
      ``world_size = 1, 2, 4, 8, 16, 32`` including empty ranks).
    """
    _require_int_tensor(hash_ids, "hash_ids")
    if hash_ids.ndim != 2:
        raise ValueError(f"hash_ids must be 2-D [T, num_slots], got {tuple(hash_ids.shape)}.")
    num_tokens, num_slots = int(hash_ids.shape[0]), int(hash_ids.shape[1])
    if ple_mask.shape != (num_tokens,):
        raise ValueError(f"ple_mask shape {tuple(ple_mask.shape)} != {(num_tokens,)}.")
    _validate_slot_order(num_slots, fanin_slot_order, enforce_canonical_order=True)

    if isinstance(store_or_stores, FrozenHostEngramStore):
        store = store_or_stores
        if group is not None:
            store.verify_group_plan(group)
            backend = str(dist.get_backend(group)).lower()
            default_dev = (
                torch.device("cuda", torch.cuda.current_device())
                if backend == "nccl"
                else torch.device("cpu")
            )
            target_dev = torch.device(device) if device is not None else default_dev
            local_idx, local_vals = store.lookup_local_compact(
                hash_ids, device=target_dev, head_dim=head_dim, dtype=dtype
            )
            all_idx, all_vals = _gather_compact_across_group(
                local_idx,
                local_vals,
                num_tokens=num_tokens,
                hash_digest=_hash_ids_digest_words(hash_ids),
                group=group,
                target_dev=target_dev,
            )
        else:
            if store.plan.world_size != 1:
                raise ValueError(
                    f"[invalid_world_size] Single store without process group requires "
                    f"world_size=1, got {store.plan.world_size}."
                )
            target_dev = torch.device(device) if device is not None else torch.device("cpu")
            all_idx, all_vals = store.lookup_local_compact(
                hash_ids, device=target_dev, head_dim=head_dim, dtype=dtype
            )
    else:
        stores = list(store_or_stores)
        if not stores:
            raise ValueError("stores must be non-empty.")
        plan = stores[0].plan
        ref_digest = plan.plan_digest()
        if len(stores) != plan.world_size or any(
            s.plan.plan_digest() != ref_digest for s in stores
        ):
            raise ValueError("[plan_mismatch] Stores do not match a single consistent plan.")
        if sorted(s.rank for s in stores) != list(range(plan.world_size)):
            raise ValueError("[rank_mismatch] Stores must cover ranks 0..world_size-1 uniquely.")
        target_dev = torch.device(device) if device is not None else torch.device("cpu")
        idx_parts: list[Tensor] = []
        val_parts: list[Tensor] = []
        for s in stores:
            f_idx, f_vals = s.lookup_local_compact(
                hash_ids, device=target_dev, head_dim=head_dim, dtype=dtype
            )
            if f_idx.numel() > 0:
                idx_parts.append(f_idx)
                val_parts.append(f_vals)
        if idx_parts:
            all_idx = torch.cat(idx_parts, dim=0)
            all_vals = torch.cat(val_parts, dim=0)
        else:
            all_idx = torch.empty((0,), dtype=torch.int64, device=target_dev)
            all_vals = torch.empty((0, head_dim), dtype=dtype, device=target_dev)

    return hy41_engram_canonical_fanin(
        all_idx,
        all_vals,
        ple_mask,
        num_tokens=num_tokens,
        num_slots=num_slots,
        head_dim=head_dim,
        fanin_slot_order=fanin_slot_order,
        enforce_canonical_order=True,
    )


__all__ = [
    "CONTRACT",
    "HY41_ENGRAM_HEADS_PER_ORDER",
    "HY41_ENGRAM_HEAD_DIM",
    "HY41_ENGRAM_LAYER_IDS_1BASED",
    "HY41_ENGRAM_ORDERS",
    "HY41_ENGRAM_ORDER_DIM",
    "SUPPORTED_OWNERSHIP_MODES",
    "EngramOwnershipPlan",
    "EngramShardSpec",
    "FrozenHostEngramStore",
    "build_engram_ownership_plan",
    "build_rank_stores_from_full_tables",
    "hy41_distributed_engram_lookup",
    "hy41_engram_canonical_fanin",
    "validate_engram_ownership_group",
    "validate_engram_ownership_plan",
]
