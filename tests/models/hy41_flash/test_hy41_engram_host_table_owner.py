# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Tests for Hy4.1-flash Engram host-table ownership and sharding (RFC #1408 row 30b)."""

from __future__ import annotations

import os
import socket

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from rl_engine.models.hy41_flash.engram_owner import (
    CONTRACT,
    HY41_ENGRAM_HEADS_PER_ORDER,
    HY41_ENGRAM_ORDERS,
    EngramOwnershipPlan,
    EngramShardSpec,
    FrozenHostEngramStore,
    build_engram_ownership_plan,
    build_rank_stores_from_full_tables,
    compute_hy41_ngram_hash_ids,
    hy41_distributed_engram_lookup,
    validate_engram_ownership_plan,
)

# 16 small deterministic prime moduli for fast host/GPU/NCCL testing.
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


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _make_tables(seed: int = 0, head_dim: int = 96) -> list[torch.Tensor]:
    g = torch.Generator(device="cpu").manual_seed(seed)
    return [
        torch.randn((p, head_dim), generator=g, dtype=torch.float32, device="cpu")
        for p in _PRIMES_16
    ]


@pytest.mark.parametrize("mode", ["table_sharded", "vocab_row_sharded"])
@pytest.mark.parametrize("world_size", [1, 2, 4, 8, 16, 32])
def test_ownership_bitwise_equal_across_world_sizes(mode: str, world_size: int) -> None:
    tables = _make_tables(seed=7, head_dim=64)
    tokens = torch.randint(0, 500, (37,), dtype=torch.int64)
    ple_mask = torch.ones(37, dtype=torch.bool)
    ple_mask[::5] = False

    hash_ids = compute_hy41_ngram_hash_ids(tokens, layer_id_1based=12, prime_vocab_sizes=_PRIMES_16)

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
    assert torch.equal(out, ref_out)
    assert torch.equal(out[~ple_mask], torch.zeros_like(out[~ple_mask]))

    # Zero-token batch safety.
    empty_ids = torch.empty((0, len(_PRIMES_16)), dtype=torch.int64)
    empty_mask = torch.empty((0,), dtype=torch.bool)
    empty_out = hy41_distributed_engram_lookup(stores, empty_ids, empty_mask, head_dim=64)
    assert empty_out.shape == (0, len(_PRIMES_16), 64)


def test_chunked_lookback_and_packed_boundary_reset() -> None:
    tokens = torch.arange(10, 40, dtype=torch.int64)
    full = compute_hy41_ngram_hash_ids(tokens, layer_id_1based=2, prime_vocab_sizes=_PRIMES_16)
    c0 = compute_hy41_ngram_hash_ids(tokens[:13], layer_id_1based=2, prime_vocab_sizes=_PRIMES_16)
    c1 = compute_hy41_ngram_hash_ids(
        tokens[13:],
        layer_id_1based=2,
        prime_vocab_sizes=_PRIMES_16,
        lookback_tokens=tokens[11:13],
    )
    assert torch.equal(torch.cat([c0, c1], dim=0), full)

    # Packed sequence boundary resets history strictly at cu_seqlens.
    cu = torch.tensor([0, 11, 30], dtype=torch.int64)
    packed = compute_hy41_ngram_hash_ids(
        tokens, layer_id_1based=2, prime_vocab_sizes=_PRIMES_16, cu_seqlens=cu
    )
    s0 = compute_hy41_ngram_hash_ids(tokens[:11], layer_id_1based=2, prime_vocab_sizes=_PRIMES_16)
    s1 = compute_hy41_ngram_hash_ids(tokens[11:], layer_id_1based=2, prime_vocab_sizes=_PRIMES_16)
    assert torch.equal(packed, torch.cat([s0, s1], dim=0))


def test_negative_ownership_and_frozen_checks() -> None:
    assert CONTRACT == "hy41-engram-host-table-owner-v1"
    plan = build_engram_ownership_plan(
        layer_id_1based=2, world_size=2, prime_vocab_sizes=_PRIMES_16, mode="table_sharded"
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

    # Reordered fan-in rejection.
    tables = _make_tables(head_dim=32)
    stores = build_rank_stores_from_full_tables(plan, tables)
    hash_ids = compute_hy41_ngram_hash_ids(
        torch.arange(4, dtype=torch.int64), layer_id_1based=2, prime_vocab_sizes=_PRIMES_16
    )
    ple_mask = torch.ones(4, dtype=torch.bool)
    bad_order = list(range(len(HY41_ENGRAM_ORDERS) * HY41_ENGRAM_HEADS_PER_ORDER))
    bad_order[0], bad_order[1] = bad_order[1], bad_order[0]
    with pytest.raises(ValueError, match=r"\[reordered_fanin\]"):
        hy41_distributed_engram_lookup(
            stores, hash_ids, ple_mask, head_dim=32, fanin_slot_order=bad_order
        )

    # Trainable table rejection.
    tables[0].requires_grad_(True)
    with pytest.raises(ValueError, match=r"\[engram_not_frozen\]"):
        build_rank_stores_from_full_tables(plan, tables)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_pinned_host_offload_and_triton_fanin() -> None:
    tables = _make_tables(seed=13, head_dim=96)
    tokens = torch.randint(0, 500, (128,), dtype=torch.int64)
    ple_mask = torch.ones(128, dtype=torch.bool)
    ple_mask[3::4] = False
    hash_ids = compute_hy41_ngram_hash_ids(tokens, layer_id_1based=22, prime_vocab_sizes=_PRIMES_16)

    plan1 = build_engram_ownership_plan(
        layer_id_1based=22, world_size=1, prime_vocab_sizes=_PRIMES_16, mode="table_sharded"
    )
    ref_cpu = hy41_distributed_engram_lookup(
        build_rank_stores_from_full_tables(plan1, tables), hash_ids, ple_mask, head_dim=96
    )

    for mode in ("table_sharded", "vocab_row_sharded"):
        for ws in (1, 2, 4, 8, 16, 32):
            plan = build_engram_ownership_plan(
                layer_id_1based=22, world_size=ws, prime_vocab_sizes=_PRIMES_16, mode=mode
            )
            stores = build_rank_stores_from_full_tables(plan, tables, pin_memory=True)
            out_cuda = hy41_distributed_engram_lookup(
                stores, hash_ids, ple_mask, device="cuda:0", head_dim=96
            )
            assert torch.equal(out_cuda.cpu(), ref_cpu)
            assert torch.equal(
                out_cuda[~ple_mask.cuda()], torch.zeros_like(out_cuda[~ple_mask.cuda()])
            )
            # Check digest stability.
            assert len(stores[0].sha256_digest()) == 64

    # Reject table accidentally placed on CUDA.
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
        tokens = torch.arange(1, 65, dtype=torch.int64)
        ple_mask = torch.ones(64, dtype=torch.bool)
        ple_mask[::3] = False
        hash_ids = compute_hy41_ngram_hash_ids(
            tokens, layer_id_1based=32, prime_vocab_sizes=_PRIMES_16
        )
        plan = build_engram_ownership_plan(
            layer_id_1based=32, world_size=world_size, prime_vocab_sizes=_PRIMES_16, mode=mode
        )
        rank_store = build_rank_stores_from_full_tables(plan, tables, pin_memory=True)[rank]
        out = hy41_distributed_engram_lookup(
            rank_store,
            hash_ids,
            ple_mask,
            device=f"cuda:{rank}",
            head_dim=96,
            group=dist.group.WORLD,
        )
        ref = torch.load(ref_path, map_location="cpu", weights_only=True)
        assert torch.equal(out.cpu(), ref), f"Mismatch on rank {rank} ws={world_size} mode={mode}"
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="Requires >=2 GPUs")
@pytest.mark.parametrize("mode", ["table_sharded", "vocab_row_sharded"])
@pytest.mark.parametrize("world_size", [2, 4, 8])
def test_multi_gpu_nccl_engram_bitwise_equal(tmp_path, mode: str, world_size: int) -> None:
    if torch.cuda.device_count() < world_size:
        pytest.skip(f"Requires {world_size} GPUs, found {torch.cuda.device_count()}")
    tables = _make_tables(seed=99, head_dim=96)
    tokens = torch.arange(1, 65, dtype=torch.int64)
    ple_mask = torch.ones(64, dtype=torch.bool)
    ple_mask[::3] = False
    hash_ids = compute_hy41_ngram_hash_ids(tokens, layer_id_1based=32, prime_vocab_sizes=_PRIMES_16)
    ref_plan = build_engram_ownership_plan(
        layer_id_1based=32, world_size=1, prime_vocab_sizes=_PRIMES_16, mode=mode
    )
    ref = hy41_distributed_engram_lookup(
        build_rank_stores_from_full_tables(ref_plan, tables), hash_ids, ple_mask, head_dim=96
    )
    ref_path = str(tmp_path / f"ref_{mode}_{world_size}.pt")
    torch.save(ref, ref_path)
    mp.spawn(
        _engram_nccl_worker,
        args=(world_size, _find_free_port(), mode, ref_path),
        nprocs=world_size,
        join=True,
    )
