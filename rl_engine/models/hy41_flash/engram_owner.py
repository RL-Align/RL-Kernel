# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Deterministic Engram host-table ownership and sharding for Hy4.1-flash (RFC #1408 row 30b).

Complements row 30a (EP2..32 routed MoE experts, PR #1474) by defining:
- ``EngramOwnershipPlan`` supporting both ``table_sharded`` (cleanly handling
  ``world_size`` in ``{1, 2, 4, 8, 16, 32}`` including empty ranks when
  ``world_size > 16``) and ``vocab_row_sharded`` (disjoint contiguous
  ``[row_start, row_end)`` spans across all ranks).
- Fail-closed plan validation rejecting missing owners, row gaps, duplicate
  or overlapping slots, invalid 1-based layer IDs, and non-prime moduli.
- ``FrozenHostEngramStore`` enforcing frozen CPU-offloaded tables (pinned host
  memory + non-blocking H2D transfer when CUDA is available) and SHA-256 digests.
- Deterministic prime-hash bigram/trigram lookup with packed-sequence boundary
  reset, chunked lookback preservation, strict canonical ``(token, order, head)``
  fan-in, and ``ple_mask`` zeroing via ``hy41_engram_canonical_fanin_triton``.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import torch
import torch.distributed as dist
from torch import Tensor

from rl_engine.backends.shared.triton.hy41_flash.engram_owner import (
    _TRITON_AVAILABLE,
    hy41_engram_canonical_fanin_triton,
    hy41_engram_canonical_shard_sum_triton,
)

CONTRACT = "hy41-engram-host-table-owner-v1"
HY41_ENGRAM_LAYER_IDS_1BASED: tuple[int, ...] = (2, 12, 22, 32)
HY41_ENGRAM_ORDERS: tuple[int, ...] = (2, 3)
HY41_ENGRAM_HEADS_PER_ORDER = 8
HY41_ENGRAM_HEAD_DIM = 96
HY41_ENGRAM_ORDER_DIM = 768
SUPPORTED_OWNERSHIP_MODES: tuple[str, ...] = ("table_sharded", "vocab_row_sharded")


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

    def shards_for_rank(self, rank: int) -> tuple[EngramShardSpec, ...]:
        return tuple(s for s in self.shards if s.owner_rank == rank)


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
    num_tables = len(HY41_ENGRAM_ORDERS) * heads_per_order
    if len(prime_vocab_sizes) != num_tables:
        raise ValueError(f"Expected {num_tables} prime_vocab_sizes, got {len(prime_vocab_sizes)}.")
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

    expected_tables: dict[tuple[int, int, int], int] = {}
    idx = 0
    for order in HY41_ENGRAM_ORDERS:
        for head_id in range(plan.heads_per_order):
            vocab = plan.prime_vocab_sizes[idx]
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


def compute_hy41_ngram_hash_ids(
    input_ids: Tensor,
    *,
    layer_id_1based: int,
    prime_vocab_sizes: Sequence[int],
    cu_seqlens: Tensor | None = None,
    lookback_tokens: Tensor | None = None,
    pad_token_id: int = 0,
    heads_per_order: int = HY41_ENGRAM_HEADS_PER_ORDER,
) -> Tensor:
    """Compute deterministic 8-head bigram/trigram multiplicative-XOR prime hashes.

    Returns int64 hash IDs of shape ``[T, 2 * heads_per_order]`` on CPU.
    History resets strictly at each packed sequence boundary in ``cu_seqlens``,
    and preserves ``lookback_tokens`` (up to 2 preceding tokens) across chunks.
    """
    if layer_id_1based not in HY41_ENGRAM_LAYER_IDS_1BASED:
        raise ValueError(
            f"[invalid_engram_layer] layer_id_1based={layer_id_1based} must be in "
            f"{HY41_ENGRAM_LAYER_IDS_1BASED}."
        )
    num_tables = len(HY41_ENGRAM_ORDERS) * heads_per_order
    if len(prime_vocab_sizes) != num_tables:
        raise ValueError(f"Expected {num_tables} prime_vocab_sizes, got {len(prime_vocab_sizes)}.")
    ids = input_ids.detach().to(device="cpu", dtype=torch.int64).contiguous()
    if ids.ndim != 1:
        raise ValueError(f"input_ids must be 1D [T], got {tuple(ids.shape)}.")
    T = ids.shape[0]
    out = torch.empty((T, num_tables), dtype=torch.int64, device="cpu")
    if T == 0:
        return out

    # Build previous-1 and previous-2 token arrays with boundary resets.
    prev1 = torch.full((T,), int(pad_token_id), dtype=torch.int64)
    prev2 = torch.full((T,), int(pad_token_id), dtype=torch.int64)

    if cu_seqlens is not None:
        if lookback_tokens is not None:
            raise ValueError("lookback_tokens is only supported for single-sequence chunks.")
        bounds = cu_seqlens.detach().to(device="cpu", dtype=torch.int64).tolist()
        if len(bounds) < 2 or bounds[0] != 0 or bounds[-1] != T:
            raise ValueError(f"Invalid cu_seqlens {bounds} for T={T}.")
        for s0, s1 in zip(bounds[:-1], bounds[1:], strict=False):
            if s1 < s0:
                raise ValueError(f"Non-monotonic cu_seqlens {bounds}.")
            if s1 - s0 >= 2:
                prev1[s0 + 1 : s1] = ids[s0 : s1 - 1]
            if s1 - s0 >= 3:
                prev2[s0 + 2 : s1] = ids[s0 : s1 - 2]
    else:
        lb = (
            lookback_tokens.detach().to(device="cpu", dtype=torch.int64).tolist()
            if lookback_tokens is not None
            else []
        )
        if len(lb) > 2:
            raise ValueError(f"lookback_tokens must have length <= 2, got {len(lb)}.")
        p1_init = lb[-1] if len(lb) >= 1 else int(pad_token_id)
        p2_init = lb[-2] if len(lb) >= 2 else int(pad_token_id)
        prev1[0] = p1_init
        prev2[0] = p2_init
        if T >= 2:
            prev1[1:] = ids[:-1]
            prev2[1] = p1_init
        if T >= 3:
            prev2[2:] = ids[:-2]

    # Deterministic odd multiplicative-XOR constants seeded by 1-based layer ID.
    m0 = 1315423911 + layer_id_1based * 2654435761
    m1 = 2246822519 + layer_id_1based * 3266489917
    m2 = 668265263 + layer_id_1based * 1597334677
    mask63 = (1 << 63) - 1

    col = 0
    for order in HY41_ENGRAM_ORDERS:
        for h in range(heads_per_order):
            prime = int(prime_vocab_sizes[col])
            hm = 1000003 * (h + 1) + 97 * order
            if order == 2:
                raw = ((ids * (m0 + hm)) ^ (prev1 * (m1 + hm))) & mask63
            else:
                raw = ((ids * (m0 + hm)) ^ (prev1 * (m1 + hm)) ^ (prev2 * (m2 + hm))) & mask63
            out[:, col] = raw % prime
            col += 1
    return out


class FrozenHostEngramStore:
    """Rank-local frozen host-offloaded Engram table store with pinned H2D staging."""

    def __init__(
        self,
        plan: EngramOwnershipPlan,
        rank: int,
        local_tables: Mapping[tuple[tuple[int, int, int], int], Tensor],
        *,
        pin_memory: bool = False,
    ) -> None:
        validate_engram_ownership_plan(plan)
        if rank < 0 or rank >= plan.world_size:
            raise ValueError(f"[rank_out_of_range] rank={rank} for world_size={plan.world_size}.")
        self.plan = plan
        self.rank = rank
        self.owned_shards = plan.shards_for_rank(rank)
        self.pin_memory = bool(pin_memory and torch.cuda.is_available())
        self._tables: dict[tuple[tuple[int, int, int], int], Tensor] = {}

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

    @property
    def is_empty(self) -> bool:
        return len(self.owned_shards) == 0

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

    def lookup_local(
        self,
        hash_ids: Tensor,
        *,
        device: torch.device | str = "cpu",
        head_dim: int = HY41_ENGRAM_HEAD_DIM,
        dtype: torch.dtype = torch.float32,
    ) -> Tensor:
        """Lookup all locally owned table contributions on host and transfer to ``device``.

        Returns ``[T, num_slots, head_dim]`` in ``dtype`` on ``device`` containing
        only this rank's owned slots/rows (zeros elsewhere).
        """
        num_tokens, num_slots = hash_ids.shape
        target_dev = torch.device(device)
        out_cpu = torch.zeros((num_tokens, num_slots, head_dim), dtype=dtype, device="cpu")
        if num_tokens == 0 or not self.owned_shards:
            if target_dev.type == "cpu":
                return out_cpu
            return out_cpu.to(device=target_dev, non_blocking=False)

        ids_cpu = hash_ids.detach().to(device="cpu", dtype=torch.int64)
        for spec in self.owned_shards:
            slot_idx = (spec.ngram_order - HY41_ENGRAM_ORDERS[0]) * self.plan.heads_per_order + (
                spec.head_id
            )
            tbl = self._tables[(spec.table_key, spec.shard_id)]
            slot_ids = ids_cpu[:, slot_idx]
            if self.plan.mode == "table_sharded":
                gathered = tbl.index_select(0, slot_ids).to(dtype)
                out_cpu[:, slot_idx, :] = gathered
            else:
                owned_mask = (slot_ids >= spec.row_start) & (slot_ids < spec.row_end)
                if owned_mask.any():
                    local_ids = (slot_ids[owned_mask] - spec.row_start).contiguous()
                    out_cpu[owned_mask, slot_idx, :] = tbl.index_select(0, local_ids).to(dtype)

        if target_dev.type == "cpu":
            return out_cpu
        if self.pin_memory:
            pinned = out_cpu.pin_memory()
            return pinned.to(device=target_dev, non_blocking=True)
        return out_cpu.to(device=target_dev, non_blocking=False)


def build_rank_stores_from_full_tables(
    plan: EngramOwnershipPlan,
    full_tables: Sequence[Tensor],
    *,
    pin_memory: bool = False,
) -> list[FrozenHostEngramStore]:
    """Partition full host tables across all ranks according to ``plan``."""
    validate_engram_ownership_plan(plan)
    num_tables = plan.num_orders * plan.heads_per_order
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


def _apply_canonical_fanin(slots: Tensor, ple_mask: Tensor) -> Tensor:
    if slots.is_cuda and _TRITON_AVAILABLE:
        return hy41_engram_canonical_fanin_triton(slots, ple_mask)
    mask = ple_mask.bool().view(-1, 1, 1)
    return torch.where(mask, slots, torch.zeros_like(slots))


def _canonical_shard_sum(partials: Tensor) -> Tensor:
    if partials.is_cuda and _TRITON_AVAILABLE:
        return hy41_engram_canonical_shard_sum_triton(partials)
    acc = torch.zeros(partials.shape[1:], device=partials.device, dtype=torch.float32)
    for r in range(partials.shape[0]):
        acc = acc + partials[r].float()
    return acc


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
    """Deterministic Engram lookup with canonical ``(token, order, head)`` fan-in & mask zeroing.

    Supports both:
    - Real distributed execution (pass one ``FrozenHostEngramStore`` + ``group``),
      gathering rank contributions in ascending rank order via ``all_gather``.
    - Local multi-rank simulation (pass ``Sequence[FrozenHostEngramStore]`` for
      ``world_size = 1, 2, 4, 8, 16, 32`` including empty ranks).
    """
    num_tokens, num_slots = hash_ids.shape
    if ple_mask.shape != (num_tokens,):
        raise ValueError(f"ple_mask shape {tuple(ple_mask.shape)} != {(num_tokens,)}.")
    expected_order = tuple(range(num_slots))
    if fanin_slot_order is not None and tuple(fanin_slot_order) != expected_order:
        raise ValueError(
            f"[reordered_fanin] Fan-in slot order {tuple(fanin_slot_order)} != canonical "
            f"{expected_order}."
        )

    if isinstance(store_or_stores, FrozenHostEngramStore):
        store = store_or_stores
        target_dev = (
            torch.device(device)
            if device is not None
            else (
                torch.device("cuda", torch.cuda.current_device())
                if group is not None
                else torch.device("cpu")
            )
        )
        local_contrib = store.lookup_local(
            hash_ids, device=target_dev, head_dim=head_dim, dtype=dtype
        )
        if group is not None:
            ws = dist.get_world_size(group)
            if ws != store.plan.world_size:
                raise ValueError(
                    f"[invalid_world_size] group size {ws} != plan world_size "
                    f"{store.plan.world_size}."
                )
            gathered = [torch.empty_like(local_contrib) for _ in range(ws)]
            dist.all_gather(gathered, local_contrib.contiguous(), group=group)
            partials = torch.stack(gathered, dim=0)
        else:
            partials = local_contrib.unsqueeze(0)
    else:
        stores = list(store_or_stores)
        if not stores:
            raise ValueError("stores must be non-empty.")
        plan = stores[0].plan
        if len(stores) != plan.world_size or any(s.plan != plan for s in stores):
            raise ValueError("[ownership_mismatch] Stores do not match a single consistent plan.")
        target_dev = torch.device(device) if device is not None else torch.device("cpu")
        parts = [
            s.lookup_local(hash_ids, device=target_dev, head_dim=head_dim, dtype=dtype)
            for s in stores
        ]
        partials = torch.stack(parts, dim=0)

    mask_dev = ple_mask.to(device=partials.device)
    if num_tokens == 0:
        return torch.empty((0, num_slots, head_dim), device=partials.device, dtype=dtype)

    if dtype == torch.float32:
        combined = _canonical_shard_sum(partials)
    else:
        combined = _canonical_shard_sum(partials).to(dtype)
    return _apply_canonical_fanin(combined, mask_dev)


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
    "compute_hy41_ngram_hash_ids",
    "hy41_distributed_engram_lookup",
    "validate_engram_ownership_plan",
]
