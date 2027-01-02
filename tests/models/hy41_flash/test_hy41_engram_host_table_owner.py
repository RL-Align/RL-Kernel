# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Tests for Hy4.1-flash Engram host-table ownership and sharding (RFC #1408 row 30b)."""

from __future__ import annotations

import os
import socket
from datetime import timedelta

import numpy as np
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from rl_engine.models.hy41_flash.engram_owner import (
    CONTRACT,
    HY41_ENGRAM_ORDERS,
    EngramOwnershipPlan,
    EngramShardSpec,
    FrozenHostEngramStore,
    build_engram_ownership_plan,
    build_rank_stores_from_full_tables,
    hy41_distributed_engram_lookup,
    hy41_engram_canonical_fanin,
    validate_engram_ownership_plan,
)

# 16 small deterministic prime moduli for fast host/GPU/Gloo/NCCL testing.
_PRIMES_16 = (
    101,
    103,
    107,
    109,
    113,
    127,
    131,
    137,
    139,
    149,
    151,
    157,
    163,
    167,
    173,
    179,
)

# Fixed reference bucket IDs computed with the Transformers #50903 reference
# formula (np.random.default_rng(seed + 10007 * layer_id), pad_token_id=120002,
# shared mix across the 8 heads of each order differing only in the prime).
_REF_PAD_TOKEN_ID = 120002
_REF_VOCAB_SIZE = 120003
_REF_TOKENS = (42, 1337, 99999, 7, 120002, 512)

# Layer 2, seed=0, identity lookup_table = arange(120003):
_REF_LAYER2_IDENTITY_MULTIPLIERS = (63175738860967, 30633365159847, 18700988550139)
_REF_LAYER2_IDENTITY_BUCKETS = (
    (79, 59, 34, 66, 91, 104, 83, 112, 21, 138, 41, 114, 111, 77, 122, 72),
    (24, 40, 55, 52, 60, 35, 77, 84, 23, 83, 112, 32, 142, 84, 130, 117),
    (55, 55, 88, 106, 26, 26, 77, 6, 75, 53, 134, 95, 5, 70, 15, 28),
    (45, 60, 14, 34, 34, 87, 102, 24, 120, 141, 122, 23, 28, 136, 83, 64),
    (93, 101, 24, 29, 77, 37, 55, 63, 58, 110, 147, 19, 37, 37, 149, 133),
    (25, 1, 41, 31, 38, 21, 87, 54, 69, 62, 38, 107, 159, 4, 108, 138),
)

# Layer 12, seed=0, compressed lookup_table = ((arange(120003) * 31 + 7) % 65536) with pad -> 65536:
_REF_LAYER12_COMPRESSED_MULTIPLIERS = (27498896012857, 63213932953827, 119814206748323)
_REF_LAYER12_COMPRESSED_BUCKETS = (
    (74, 80, 60, 23, 22, 53, 124, 39, 27, 58, 119, 142, 69, 107, 89, 15),
    (69, 57, 17, 71, 110, 100, 76, 26, 38, 33, 20, 101, 115, 100, 48, 157),
    (4, 102, 52, 58, 69, 6, 77, 24, 131, 75, 79, 141, 142, 106, 154, 114),
    (45, 50, 6, 60, 105, 71, 74, 28, 110, 50, 102, 7, 24, 161, 0, 133),
    (68, 18, 87, 87, 89, 7, 28, 60, 29, 119, 31, 13, 82, 126, 76, 163),
    (88, 22, 57, 12, 4, 30, 125, 74, 35, 132, 27, 1, 62, 16, 56, 161),
)


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _bits(t: torch.Tensor) -> torch.Tensor:
    if t.dtype == torch.float32:
        return t.contiguous().view(torch.int32)
    if t.dtype == torch.bfloat16:
        return t.contiguous().view(torch.uint16)
    return t.contiguous()


def _assert_bit_exact(a: torch.Tensor, b: torch.Tensor) -> None:
    """Assert exact bit-level equality including signed ``-0.0`` vs ``+0.0``."""
    assert a.shape == b.shape and a.dtype == b.dtype
    assert torch.equal(_bits(a), _bits(b))


def _transformers_50903_reference_hash(
    tokens: tuple[int, ...] | list[int],
    *,
    layer_id_1based: int,
    lookup_table: np.ndarray,
    primes: tuple[int, ...] = _PRIMES_16,
    pad_token_id: int = _REF_PAD_TOKEN_ID,
    seed: int = 0,
) -> tuple[tuple[int, ...], torch.Tensor]:
    """Independent reference matching Transformers #50903 build_ngram_tokens + hash_ngrams."""
    comp_vocab = int(lookup_table.max()) + 1
    half_bound = max(1, (np.iinfo(np.int64).max // comp_vocab) // 2)
    gen = np.random.default_rng(int(seed) + 10007 * int(layer_id_1based))
    mult = gen.integers(0, half_bound, size=3, dtype=np.int64) * 2 + 1
    windows: list[list[int]] = []
    hist = [pad_token_id, pad_token_id]
    for tok in tokens:
        cur = pad_token_id if int(tok) < 0 else int(tok)
        windows.append([cur, *hist])
        hist = [cur, hist[0]]
    w = np.asarray(windows, dtype=np.int64)
    compressed = lookup_table[w]
    mixed = compressed * mult[None, :]
    mix2 = np.bitwise_xor(mixed[:, 0], mixed[:, 1])
    mix3 = np.bitwise_xor(mix2, mixed[:, 2])
    out = np.empty((len(tokens), len(primes)), dtype=np.int64)
    for h in range(8):
        out[:, h] = np.remainder(mix2, primes[h])
        out[:, 8 + h] = np.remainder(mix3, primes[8 + h])
    return tuple(int(v) for v in mult.tolist()), torch.from_numpy(out)


def _make_tables(
    seed: int = 0, head_dim: int = 96, dtype: torch.dtype = torch.float32
) -> list[torch.Tensor]:
    g = torch.Generator(device="cpu").manual_seed(seed)
    return [
        torch.randn((p, head_dim), generator=g, dtype=torch.float32, device="cpu").to(dtype)
        for p in _PRIMES_16
    ]


def _make_hash_ids(num_tokens: int, seed: int = 0) -> torch.Tensor:
    g = torch.Generator(device="cpu").manual_seed(seed)
    cols = [torch.randint(0, p, (num_tokens,), generator=g, dtype=torch.int64) for p in _PRIMES_16]
    return torch.stack(cols, dim=1)


def _direct_table_lookup(
    tables: list[torch.Tensor],
    hash_ids: torch.Tensor,
    ple_mask: torch.Tensor,
    *,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    num_tokens, num_slots = hash_ids.shape
    head_dim = tables[0].shape[1]
    out = torch.zeros((num_tokens, num_slots, head_dim), dtype=dtype, device="cpu")
    for s, tbl in enumerate(tables):
        ids = hash_ids[:, s]
        valid = (ids >= 0) & (ids < tbl.shape[0]) & ple_mask
        if bool(valid.any()):
            out[valid, s, :] = tbl.index_select(0, ids[valid]).to(dtype)
    return out


def test_fixed_reference_bucket_ids_transformers_50903() -> None:
    """Verify frozen Transformers #50903 bucket IDs and exact distributed host-table lookup."""
    id_lt = np.arange(_REF_VOCAB_SIZE, dtype=np.int64)
    mult2, ids2 = _transformers_50903_reference_hash(
        _REF_TOKENS, layer_id_1based=2, lookup_table=id_lt
    )
    assert mult2 == _REF_LAYER2_IDENTITY_MULTIPLIERS
    expected_ids2 = torch.tensor(_REF_LAYER2_IDENTITY_BUCKETS, dtype=torch.int64)
    assert torch.equal(ids2, expected_ids2)

    comp_lt = (np.arange(_REF_VOCAB_SIZE, dtype=np.int64) * 31 + 7) % 65536
    comp_lt[_REF_PAD_TOKEN_ID] = 65536
    mult12, ids12 = _transformers_50903_reference_hash(
        _REF_TOKENS, layer_id_1based=12, lookup_table=comp_lt
    )
    assert mult12 == _REF_LAYER12_COMPRESSED_MULTIPLIERS
    expected_ids12 = torch.tensor(_REF_LAYER12_COMPRESSED_BUCKETS, dtype=torch.int64)
    assert torch.equal(ids12, expected_ids12)

    # Feed the fixed reference bucket IDs into both ownership modes across world_sizes 1..32.
    tables = _make_tables(seed=42, head_dim=32)
    ple_mask = torch.tensor([True, True, True, True, False, True], dtype=torch.bool)
    for layer_id, fixed_ids in ((2, expected_ids2), (12, expected_ids12)):
        golden = _direct_table_lookup(tables, fixed_ids, ple_mask)
        for mode in ("table_sharded", "vocab_row_sharded"):
            for ws in (1, 2, 4, 8, 16, 32):
                plan = build_engram_ownership_plan(
                    layer_id_1based=layer_id,
                    world_size=ws,
                    prime_vocab_sizes=_PRIMES_16,
                    mode=mode,
                )
                stores = build_rank_stores_from_full_tables(plan, tables)
                out = hy41_distributed_engram_lookup(stores, fixed_ids, ple_mask, head_dim=32)
                _assert_bit_exact(out, golden)


@pytest.mark.parametrize("mode", ["table_sharded", "vocab_row_sharded"])
@pytest.mark.parametrize("world_size", [1, 2, 4, 8, 16, 32])
def test_ownership_bitwise_equal_across_world_sizes(mode: str, world_size: int) -> None:
    tables = _make_tables(seed=7, head_dim=64)
    hash_ids = _make_hash_ids(37, seed=11)
    ple_mask = torch.ones(37, dtype=torch.bool)
    ple_mask[::5] = False

    ref_plan = build_engram_ownership_plan(
        layer_id_1based=12, world_size=1, prime_vocab_sizes=_PRIMES_16, mode=mode
    )
    ref_stores = build_rank_stores_from_full_tables(ref_plan, tables)
    ref_out = hy41_distributed_engram_lookup(ref_stores, hash_ids, ple_mask, head_dim=64)

    plan = build_engram_ownership_plan(
        layer_id_1based=12, world_size=world_size, prime_vocab_sizes=_PRIMES_16, mode=mode
    )
    stores = build_rank_stores_from_full_tables(plan, tables)
    if mode == "table_sharded" and world_size > 16:
        assert any(s.is_empty for s in stores)

    out = hy41_distributed_engram_lookup(stores, hash_ids, ple_mask, head_dim=64)
    _assert_bit_exact(out, ref_out)
    _assert_bit_exact(out[~ple_mask], torch.zeros_like(out[~ple_mask]))

    # Compact communication scaling check: total owned rows across all ranks == T * 16.
    per_rank_counts = [s.lookup_local_compact(hash_ids, head_dim=64)[0].numel() for s in stores]
    assert sum(per_rank_counts) == 37 * len(_PRIMES_16)
    if mode == "table_sharded" and world_size == 32:
        assert max(per_rank_counts) == 37
        assert per_rank_counts.count(0) == 16

    # Zero-token batch safety.
    empty_ids = torch.empty((0, len(_PRIMES_16)), dtype=torch.int64)
    empty_mask = torch.empty((0,), dtype=torch.bool)
    empty_out = hy41_distributed_engram_lookup(stores, empty_ids, empty_mask, head_dim=64)
    assert empty_out.shape == (0, len(_PRIMES_16), 64)


@pytest.mark.parametrize("mode", ["table_sharded", "vocab_row_sharded"])
@pytest.mark.parametrize("world_size", [1, 2, 4, 32])
def test_out_of_range_bucket_ids_zero_uniformly(mode: str, world_size: int) -> None:
    """Both modes MUST return zeros for <0 (e.g. -1 sentinel) and >=prime_vocab_size."""
    tables = [torch.full((p, 16), 2.5, dtype=torch.float32) for p in _PRIMES_16]
    hash_ids = _make_hash_ids(6, seed=19)
    # Inject all OOB edge cases: -1 sentinel, negative, == prime, > prime.
    hash_ids[0, 0] = -1
    hash_ids[1, 3] = -999
    hash_ids[2, 5] = _PRIMES_16[5]
    hash_ids[3, 15] = _PRIMES_16[15] + 12345
    # Entire row OOB.
    hash_ids[4, :] = -1
    ple_mask = torch.ones(6, dtype=torch.bool)

    plan = build_engram_ownership_plan(
        layer_id_1based=2, world_size=world_size, prime_vocab_sizes=_PRIMES_16, mode=mode
    )
    stores = build_rank_stores_from_full_tables(plan, tables)
    out = hy41_distributed_engram_lookup(stores, hash_ids, ple_mask, head_dim=16)
    golden = _direct_table_lookup(tables, hash_ids, ple_mask)
    _assert_bit_exact(out, golden)

    zero_vec = torch.zeros(16, dtype=torch.float32)
    valid_vec = torch.full((16,), 2.5, dtype=torch.float32)
    assert torch.equal(out[0, 0], zero_vec)
    assert torch.equal(out[1, 3], zero_vec)
    assert torch.equal(out[2, 5], zero_vec)
    assert torch.equal(out[3, 15], zero_vec)
    assert torch.equal(out[4], torch.zeros((16, 16), dtype=torch.float32))
    assert torch.equal(out[0, 1], valid_vec)

    # All-OOB batch returns exact all-zeros without error.
    all_oob = torch.full((4, len(_PRIMES_16)), -1, dtype=torch.int64)
    out_all_oob = hy41_distributed_engram_lookup(
        stores, all_oob, torch.ones(4, dtype=torch.bool), head_dim=16
    )
    _assert_bit_exact(out_all_oob, torch.zeros((4, len(_PRIMES_16), 16), dtype=torch.float32))


@pytest.mark.parametrize("mode", ["table_sharded", "vocab_row_sharded"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_negative_zero_bit_preserved_without_shard_sum(mode: str, dtype: torch.dtype) -> None:
    """Direct unique-owner scatter MUST preserve signed ``-0.0`` bit-for-bit."""
    tables = _make_tables(seed=23, head_dim=16, dtype=dtype)
    # Plant -0.0 rows across every table (at multiple positions spanning row shards).
    for tbl in tables:
        tbl[0, :] = -0.0
        tbl[tbl.shape[0] // 2, :] = -0.0
        tbl[-1, :] = -0.0

    hash_ids = torch.zeros((4, len(_PRIMES_16)), dtype=torch.int64)
    for s, p in enumerate(_PRIMES_16):
        hash_ids[0, s] = 0
        hash_ids[1, s] = p // 2
        hash_ids[2, s] = p - 1
        hash_ids[3, s] = 1  # regular non-zero row
    ple_mask = torch.tensor([True, True, True, True], dtype=torch.bool)
    golden = _direct_table_lookup(tables, hash_ids, ple_mask, dtype=dtype)

    for ws in (1, 2, 4, 8, 32):
        plan = build_engram_ownership_plan(
            layer_id_1based=22, world_size=ws, prime_vocab_sizes=_PRIMES_16, mode=mode
        )
        stores = build_rank_stores_from_full_tables(plan, tables)
        out = hy41_distributed_engram_lookup(stores, hash_ids, ple_mask, head_dim=16, dtype=dtype)
        _assert_bit_exact(out, golden)
        assert bool(torch.signbit(out[:3]).all()), f"Lost -0.0 signbit for mode={mode}, ws={ws}"


def test_negative_ownership_fanin_and_frozen_checks() -> None:
    assert CONTRACT == "hy41-engram-host-table-owner-v1"
    plan = build_engram_ownership_plan(
        layer_id_1based=2, world_size=2, prime_vocab_sizes=_PRIMES_16, mode="table_sharded"
    )

    # Short / empty / oversized prime_vocab_sizes raises clean ValueError (not IndexError).
    for bad_len_primes in ((), _PRIMES_16[:4], (*_PRIMES_16, 181)):
        with pytest.raises(ValueError, match=r"\[invalid_prime_vocab_sizes\]"):
            validate_engram_ownership_plan(
                EngramOwnershipPlan(
                    layer_id_1based=2,
                    world_size=2,
                    mode="table_sharded",
                    prime_vocab_sizes=bad_len_primes,
                    shards=plan.shards,
                )
            )

    # Missing owner.
    with pytest.raises(ValueError, match=r"\[missing_owner\]"):
        validate_engram_ownership_plan(
            EngramOwnershipPlan(
                layer_id_1based=2,
                world_size=2,
                mode="table_sharded",
                prime_vocab_sizes=_PRIMES_16,
                shards=plan.shards[1:],
            )
        )

    # Duplicate / overlapping owner.
    dup = EngramShardSpec(
        layer_id_1based=2,
        ngram_order=HY41_ENGRAM_ORDERS[0],
        head_id=0,
        shard_id=1,
        owner_rank=1,
        row_start=0,
        row_end=10,
        prime_vocab_size=_PRIMES_16[0],
    )
    with pytest.raises(ValueError, match=r"\[duplicate_owner\]"):
        validate_engram_ownership_plan(
            EngramOwnershipPlan(
                layer_id_1based=2,
                world_size=2,
                mode="table_sharded",
                prime_vocab_sizes=_PRIMES_16,
                shards=(*plan.shards, dup),
            )
        )

    # Double-decremented layer ID (1 instead of 2).
    with pytest.raises(ValueError, match=r"\[invalid_engram_layer\]"):
        build_engram_ownership_plan(layer_id_1based=1, world_size=2, prime_vocab_sizes=_PRIMES_16)

    # Non-prime vocab size.
    bad_primes = (100, *_PRIMES_16[1:])
    with pytest.raises(ValueError, match=r"\[invalid_engram_prime\]"):
        build_engram_ownership_plan(layer_id_1based=2, world_size=2, prime_vocab_sizes=bad_primes)

    # Real fan-in slot order negative test:
    # 1) Gather actual compact payloads from rank 0 (even slots) and rank 1 (odd slots).
    tables = _make_tables(seed=5, head_dim=32)
    stores = build_rank_stores_from_full_tables(plan, tables)
    hash_ids = _make_hash_ids(8, seed=3)
    ple_mask = torch.ones(8, dtype=torch.bool)
    f0_idx, f0_val = stores[0].lookup_local_compact(hash_ids, head_dim=32)
    f1_idx, f1_val = stores[1].lookup_local_compact(hash_ids, head_dim=32)
    all_idx = torch.cat([f0_idx, f1_idx], dim=0)
    all_val = torch.cat([f0_val, f1_val], dim=0)

    canonical_out = hy41_engram_canonical_fanin(
        all_idx, all_val, ple_mask, num_tokens=8, num_slots=16, head_dim=32
    )
    # Non-canonical rank-arrival order (even slots then odd slots) actually permutes output.
    rank_arrival_order = tuple(list(range(0, 16, 2)) + list(range(1, 16, 2)))
    reordered_out = hy41_engram_canonical_fanin(
        all_idx,
        all_val,
        ple_mask,
        num_tokens=8,
        num_slots=16,
        head_dim=32,
        fanin_slot_order=rank_arrival_order,
        enforce_canonical_order=False,
    )
    assert not torch.equal(reordered_out, canonical_out)
    for src_slot, dst_slot in enumerate(rank_arrival_order):
        _assert_bit_exact(reordered_out[:, dst_slot, :], canonical_out[:, src_slot, :])

    # Enforced canonical check rejects reordered fan-in in both entrypoints.
    with pytest.raises(ValueError, match=r"\[reordered_fanin\]"):
        hy41_engram_canonical_fanin(
            all_idx,
            all_val,
            ple_mask,
            num_tokens=8,
            num_slots=16,
            head_dim=32,
            fanin_slot_order=rank_arrival_order,
            enforce_canonical_order=True,
        )
    with pytest.raises(ValueError, match=r"\[reordered_fanin\]"):
        hy41_distributed_engram_lookup(
            stores, hash_ids, ple_mask, head_dim=32, fanin_slot_order=rank_arrival_order
        )

    # Duplicate (token, slot) in actual fan-in payload is rejected.
    dup_idx = torch.cat([all_idx, all_idx[:1]], dim=0)
    dup_val = torch.cat([all_val, all_val[:1]], dim=0)
    with pytest.raises(ValueError, match=r"\[duplicate_slot\]"):
        hy41_engram_canonical_fanin(
            dup_idx, dup_val, ple_mask, num_tokens=8, num_slots=16, head_dim=32
        )

    # Non-integer hash_ids rejected.
    with pytest.raises(TypeError, match="integer dtype"):
        hy41_distributed_engram_lookup(stores, hash_ids.float(), ple_mask, head_dim=32)

    # Trainable table rejection.
    tables[0].requires_grad_(True)
    with pytest.raises(ValueError, match=r"\[engram_not_frozen\]"):
        build_rank_stores_from_full_tables(plan, tables)


def _gloo_plan_conflict_worker(
    rank: int, world_size: int, port: int, scenario: str, at_setup: bool
) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group(backend="gloo", rank=rank, world_size=world_size)
    try:
        tables = [torch.ones((p, 16), dtype=torch.float32) for p in _PRIMES_16]
        if scenario == "mode_conflict":
            # Exact reproduction: rank 0 table_sharded vs rank 1 vocab_row_sharded.
            mode = "table_sharded" if rank == 0 else "vocab_row_sharded"
            primes = _PRIMES_16
            layer_id = 2
        elif scenario == "prime_conflict":
            mode = "table_sharded"
            primes = _PRIMES_16 if rank == 0 else (181, *_PRIMES_16[1:])
            layer_id = 2
            tables = [torch.ones((p, 16), dtype=torch.float32) for p in primes]
        else:
            mode = "table_sharded"
            primes = _PRIMES_16
            layer_id = 2 if rank == 0 else 12

        plan = build_engram_ownership_plan(
            layer_id_1based=layer_id,
            world_size=world_size,
            prime_vocab_sizes=primes,
            mode=mode,
        )
        local_tables = {
            (s.table_key, s.shard_id): tables[
                (s.ngram_order - HY41_ENGRAM_ORDERS[0]) * plan.heads_per_order + s.head_id
            ][s.row_start : s.row_end].contiguous()
            for s in plan.shards_for_rank(rank)
        }
        if at_setup:
            with pytest.raises(ValueError, match=r"\[plan_mismatch\]"):
                FrozenHostEngramStore(plan, rank, local_tables, group=dist.group.WORLD)
        else:
            store = FrozenHostEngramStore(plan, rank, local_tables)
            hash_ids = _make_hash_ids(16, seed=7)
            ple_mask = torch.ones(16, dtype=torch.bool)
            with pytest.raises(ValueError, match=r"\[plan_mismatch\]"):
                hy41_distributed_engram_lookup(
                    store, hash_ids, ple_mask, device="cpu", head_dim=16, group=dist.group.WORLD
                )
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("scenario", ["mode_conflict", "prime_conflict", "layer_conflict"])
@pytest.mark.parametrize("at_setup", [True, False])
def test_gloo_conflicting_plans_rejected_across_ranks(scenario: str, at_setup: bool) -> None:
    """Conflicting plans (e.g. rank 0 table_sharded vs rank 1 vocab_row_sharded) fail closed."""
    mp.spawn(
        _gloo_plan_conflict_worker,
        args=(2, _find_free_port(), scenario, at_setup),
        nprocs=2,
        join=True,
    )


def _gloo_hash_ids_mismatch_worker(
    rank: int, world_size: int, port: int, mode: str, t0: int, t1: int
) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group(
        backend="gloo", rank=rank, world_size=world_size, timeout=timedelta(seconds=30)
    )
    try:
        tables = _make_tables(seed=73, head_dim=16)
        plan = build_engram_ownership_plan(
            layer_id_1based=2, world_size=world_size, prime_vocab_sizes=_PRIMES_16, mode=mode
        )
        local_tables = {
            (s.table_key, s.shard_id): tables[
                (s.ngram_order - HY41_ENGRAM_ORDERS[0]) * plan.heads_per_order + s.head_id
            ][s.row_start : s.row_end].contiguous()
            for s in plan.shards_for_rank(rank)
        }
        store = FrozenHostEngramStore(plan, rank, local_tables, group=dist.group.WORLD)
        num_tokens = t0 if rank == 0 else t1
        hash_ids = _make_hash_ids(num_tokens, seed=101 + rank)
        ple_mask = torch.ones(num_tokens, dtype=torch.bool)
        with pytest.raises(ValueError, match=r"\[hash_ids_mismatch\]"):
            hy41_distributed_engram_lookup(
                store, hash_ids, ple_mask, device="cpu", head_dim=16, group=dist.group.WORLD
            )
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize(
    ("mode", "t0", "t1"),
    [
        ("table_sharded", 64, 64),
        ("table_sharded", 64, 32),
        ("vocab_row_sharded", 64, 64),
    ],
)
def test_gloo_mismatched_hash_ids_rejected_across_ranks(mode: str, t0: int, t1: int) -> None:
    """Ranks passing different hash_ids or different T all raise [hash_ids_mismatch] cleanly."""
    mp.spawn(
        _gloo_hash_ids_mismatch_worker,
        args=(2, _find_free_port(), mode, t0, t1),
        nprocs=2,
        join=True,
    )


def _gloo_bad_local_table_worker(rank: int, world_size: int, port: int) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group(
        backend="gloo", rank=rank, world_size=world_size, timeout=timedelta(seconds=30)
    )
    try:
        tables = _make_tables(seed=89, head_dim=16)
        plan = build_engram_ownership_plan(
            layer_id_1based=2,
            world_size=world_size,
            prime_vocab_sizes=_PRIMES_16,
            mode="table_sharded",
        )
        local_tables = {
            (s.table_key, s.shard_id): tables[
                (s.ngram_order - HY41_ENGRAM_ORDERS[0]) * plan.heads_per_order + s.head_id
            ][s.row_start : s.row_end].contiguous()
            for s in plan.shards_for_rank(rank)
        }
        if rank == 0:
            first_key = next(iter(local_tables))
            local_tables[first_key] = local_tables[first_key].clone().requires_grad_(True)
        with pytest.raises(ValueError, match=r"\[engram_not_frozen\]"):
            FrozenHostEngramStore(plan, rank, local_tables, group=dist.group.WORLD)
    finally:
        dist.destroy_process_group()


def test_gloo_single_rank_bad_table_raises_together() -> None:
    """If only one rank passes requires_grad=True during grouped setup, all ranks raise cleanly."""
    mp.spawn(
        _gloo_bad_local_table_worker,
        args=(2, _find_free_port()),
        nprocs=2,
        join=True,
    )


def _gloo_lookup_worker(rank: int, world_size: int, port: int, mode: str, ref_path: str) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group(backend="gloo", rank=rank, world_size=world_size)
    try:
        tables = _make_tables(seed=51, head_dim=32)
        tables[0][0, :] = -0.0
        tables[5][-1, :] = -0.0
        hash_ids = _make_hash_ids(24, seed=17)
        hash_ids[0, 0] = 0
        hash_ids[1, 5] = _PRIMES_16[5] - 1
        hash_ids[2, 3] = -1  # OOB sentinel
        hash_ids[3, 7] = _PRIMES_16[7]  # OOB upper bound
        ple_mask = torch.ones(24, dtype=torch.bool)
        ple_mask[4::5] = False

        plan = build_engram_ownership_plan(
            layer_id_1based=12, world_size=world_size, prime_vocab_sizes=_PRIMES_16, mode=mode
        )
        local_tables = {
            (s.table_key, s.shard_id): tables[
                (s.ngram_order - HY41_ENGRAM_ORDERS[0]) * plan.heads_per_order + s.head_id
            ][s.row_start : s.row_end].contiguous()
            for s in plan.shards_for_rank(rank)
        }
        store = FrozenHostEngramStore(plan, rank, local_tables, group=dist.group.WORLD)
        out = hy41_distributed_engram_lookup(
            store, hash_ids, ple_mask, head_dim=32, group=dist.group.WORLD
        )
        ref = torch.load(ref_path, map_location="cpu", weights_only=True)
        _assert_bit_exact(out, ref)
        assert bool(torch.signbit(out[0, 0]).all())
        assert bool(torch.signbit(out[1, 5]).all())
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("mode", ["table_sharded", "vocab_row_sharded"])
@pytest.mark.parametrize("world_size", [2, 4])
def test_gloo_multi_rank_compact_lookup_bit_exact(tmp_path, mode: str, world_size: int) -> None:
    """Real multi-rank Gloo execution verifying compact all_to_all, OOB zeroing, and -0.0."""
    tables = _make_tables(seed=51, head_dim=32)
    tables[0][0, :] = -0.0
    tables[5][-1, :] = -0.0
    hash_ids = _make_hash_ids(24, seed=17)
    hash_ids[0, 0] = 0
    hash_ids[1, 5] = _PRIMES_16[5] - 1
    hash_ids[2, 3] = -1
    hash_ids[3, 7] = _PRIMES_16[7]
    ple_mask = torch.ones(24, dtype=torch.bool)
    ple_mask[4::5] = False

    ref = _direct_table_lookup(tables, hash_ids, ple_mask)
    ref_path = str(tmp_path / f"gloo_ref_{mode}_{world_size}.pt")
    torch.save(ref, ref_path)
    mp.spawn(
        _gloo_lookup_worker,
        args=(world_size, _find_free_port(), mode, ref_path),
        nprocs=world_size,
        join=True,
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_pinned_host_offload_and_triton_fanin() -> None:
    tables = _make_tables(seed=13, head_dim=96)
    tables[0][0, :] = -0.0
    tables[9][-1, :] = -0.0
    hash_ids = _make_hash_ids(128, seed=29)
    hash_ids[0, 0] = 0
    hash_ids[1, 9] = _PRIMES_16[9] - 1
    hash_ids[2, 4] = -1
    hash_ids[3, 12] = _PRIMES_16[12] + 7
    ple_mask = torch.ones(128, dtype=torch.bool)
    ple_mask[5::4] = False

    ref_cpu = _direct_table_lookup(tables, hash_ids, ple_mask)

    for mode in ("table_sharded", "vocab_row_sharded"):
        for ws in (1, 2, 4, 8, 16, 32):
            plan = build_engram_ownership_plan(
                layer_id_1based=22, world_size=ws, prime_vocab_sizes=_PRIMES_16, mode=mode
            )
            stores = build_rank_stores_from_full_tables(plan, tables, pin_memory=True)
            out_cuda = hy41_distributed_engram_lookup(
                stores, hash_ids, ple_mask, device="cuda:0", head_dim=96
            )
            _assert_bit_exact(out_cuda.cpu(), ref_cpu)
            assert bool(torch.signbit(out_cuda[0, 0]).all())
            assert bool(torch.signbit(out_cuda[1, 9]).all())
            _assert_bit_exact(
                out_cuda[~ple_mask.cuda()], torch.zeros_like(out_cuda[~ple_mask.cuda()])
            )
            assert len(stores[0].sha256_digest()) == 64

    # Verify BF16 -0.0 preservation and real fanin_slot_order on CUDA Triton scatter kernel.
    tables_bf16 = _make_tables(seed=14, head_dim=96, dtype=torch.bfloat16)
    tables_bf16[0][0, :] = -0.0
    plan2 = build_engram_ownership_plan(
        layer_id_1based=22, world_size=2, prime_vocab_sizes=_PRIMES_16, mode="table_sharded"
    )
    stores_bf16 = build_rank_stores_from_full_tables(plan2, tables_bf16, pin_memory=True)
    out_bf16 = hy41_distributed_engram_lookup(
        stores_bf16, hash_ids, ple_mask, device="cuda:0", head_dim=96, dtype=torch.bfloat16
    )
    ref_bf16 = _direct_table_lookup(tables_bf16, hash_ids, ple_mask, dtype=torch.bfloat16)
    _assert_bit_exact(out_bf16.cpu(), ref_bf16)
    assert bool(torch.signbit(out_bf16[0, 0]).all())

    idx0, val0 = stores_bf16[0].lookup_local_compact(
        hash_ids, device="cuda:0", head_dim=96, dtype=torch.bfloat16
    )
    idx1, val1 = stores_bf16[1].lookup_local_compact(
        hash_ids, device="cuda:0", head_dim=96, dtype=torch.bfloat16
    )
    rank_order = tuple(list(range(0, 16, 2)) + list(range(1, 16, 2)))
    reordered_cuda = hy41_engram_canonical_fanin(
        torch.cat([idx0, idx1], dim=0),
        torch.cat([val0, val1], dim=0),
        ple_mask,
        num_tokens=128,
        num_slots=16,
        head_dim=96,
        fanin_slot_order=rank_order,
        enforce_canonical_order=False,
    )
    assert not torch.equal(reordered_cuda, out_bf16)
    for src_slot, dst_slot in enumerate(rank_order):
        _assert_bit_exact(reordered_cuda[:, dst_slot, :].cpu(), ref_bf16[:, src_slot, :])

    # Reject table accidentally placed on CUDA.
    plan1 = build_engram_ownership_plan(
        layer_id_1based=22, world_size=1, prime_vocab_sizes=_PRIMES_16, mode="table_sharded"
    )
    bad_local = {(s.table_key, s.shard_id): tables[i].cuda() for i, s in enumerate(plan1.shards)}
    with pytest.raises(ValueError, match=r"\[engram_not_on_host\]"):
        FrozenHostEngramStore(plan1, 0, bad_local)


def _engram_nccl_worker(rank: int, world_size: int, port: int, mode: str, ref_path: str) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    torch.cuda.set_device(rank)
    dist.init_process_group(backend="nccl", rank=rank, world_size=world_size)
    try:
        tables = _make_tables(seed=99, head_dim=96)
        tables[0][0, :] = -0.0
        tables[7][-1, :] = -0.0
        hash_ids = _make_hash_ids(64, seed=41)
        hash_ids[0, 0] = 0
        hash_ids[1, 7] = _PRIMES_16[7] - 1
        hash_ids[2, 2] = -1
        hash_ids[3, 14] = _PRIMES_16[14]
        ple_mask = torch.ones(64, dtype=torch.bool)
        ple_mask[4::3] = False
        plan = build_engram_ownership_plan(
            layer_id_1based=32, world_size=world_size, prime_vocab_sizes=_PRIMES_16, mode=mode
        )
        local_tables = {
            (s.table_key, s.shard_id): tables[
                (s.ngram_order - HY41_ENGRAM_ORDERS[0]) * plan.heads_per_order + s.head_id
            ][s.row_start : s.row_end].contiguous()
            for s in plan.shards_for_rank(rank)
        }
        rank_store = FrozenHostEngramStore(
            plan, rank, local_tables, pin_memory=True, group=dist.group.WORLD
        )
        out = hy41_distributed_engram_lookup(
            rank_store,
            hash_ids,
            ple_mask,
            device=f"cuda:{rank}",
            head_dim=96,
            group=dist.group.WORLD,
        )
        ref = torch.load(ref_path, map_location="cpu", weights_only=True)
        _assert_bit_exact(out.cpu(), ref)
        assert bool(torch.signbit(out[0, 0]).all())
        assert bool(torch.signbit(out[1, 7]).all())
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="Requires >=2 GPUs")
@pytest.mark.parametrize("mode", ["table_sharded", "vocab_row_sharded"])
@pytest.mark.parametrize("world_size", [2, 4, 8])
def test_multi_gpu_nccl_engram_bitwise_equal(tmp_path, mode: str, world_size: int) -> None:
    if torch.cuda.device_count() < world_size:
        pytest.skip(f"Requires {world_size} GPUs, found {torch.cuda.device_count()}")
    tables = _make_tables(seed=99, head_dim=96)
    tables[0][0, :] = -0.0
    tables[7][-1, :] = -0.0
    hash_ids = _make_hash_ids(64, seed=41)
    hash_ids[0, 0] = 0
    hash_ids[1, 7] = _PRIMES_16[7] - 1
    hash_ids[2, 2] = -1
    hash_ids[3, 14] = _PRIMES_16[14]
    ple_mask = torch.ones(64, dtype=torch.bool)
    ple_mask[4::3] = False
    ref = _direct_table_lookup(tables, hash_ids, ple_mask)
    ref_path = str(tmp_path / f"ref_{mode}_{world_size}.pt")
    torch.save(ref, ref_path)
    mp.spawn(
        _engram_nccl_worker,
        args=(world_size, _find_free_port(), mode, ref_path),
        nprocs=world_size,
        join=True,
    )
