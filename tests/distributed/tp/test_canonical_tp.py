# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Pin arithmetic to global tiles across process counts and rank placements."""

import sys
from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from rl_engine.distributed.algorithms.canonical_tp import CanonicalTP, TPShard


def _same_bits(value, expected):
    assert value.shape == expected.shape
    assert value.dtype == expected.dtype == torch.float32
    assert torch.equal(
        value.contiguous().view(torch.int32), expected.contiguous().view(torch.int32)
    )


def _exercise(group, shards):
    base = CanonicalTP((TPShard(0, 19),), real_size=19, tile_size=4)
    layout = CanonicalTP(shards, real_size=19, tile_size=4, group=group)
    local = layout.local
    rng = torch.Generator().manual_seed(38)
    padded = max(shard.end for shard in shards)
    for dtype in (torch.float32, torch.float16, torch.bfloat16):
        full = torch.randn(5, 19, generator=rng).to(dtype)
        full[0, :4] = torch.tensor([16384, 1, -16384, 1], dtype=dtype)
        if dtype == torch.float32:
            full[1, :8] = torch.tensor([1e20, 1, -1e20, 1, 1e20, -1e20, 3, 4])
        values = torch.full((5, padded), torch.nan, dtype=dtype)
        values[:, :19] = full
        shard = values[:, local.start : local.end]
        _same_bits(layout.sum(shard), base.sum(full))
        stats = layout.vocab_stats(shard)
        single = base.vocab_stats(full)
        _same_bits(stats.maximum, single.maximum)
        _same_bits(stats.sum_exp, single.sum_exp)
        expected = torch.logsumexp(full.double(), dim=1).float()
        torch.testing.assert_close(stats.maximum + stats.sum_exp.log(), expected)
        assert layout.sum(shard[:0]).shape == (0,)


def _worker(rank, path):
    dist.init_process_group(
        "gloo", init_method=path, rank=rank, world_size=3, timeout=timedelta(seconds=45)
    )
    try:
        # Rank zero holds the end of the vocabulary. Rank two owns only padding.
        _exercise(dist.group.WORLD, (TPShard(12, 20), TPShard(0, 12), TPShard(20, 28)))
        pair = dist.new_group([0, 2], timeout=timedelta(seconds=45))
        if rank in (0, 2):
            _exercise(pair, (TPShard(0, 4), TPShard(4, 19)))
            _exercise(pair, (TPShard(8, 20), TPShard(0, 8)))
            with pytest.raises(ValueError, match="tile-aligned"):
                CanonicalTP((TPShard(0, 3), TPShard(3, 19)), 19, 4, group=pair)
        dist.barrier()
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="requires Gloo")
def test_tp_world_sizes_and_placements(tmp_path, monkeypatch):
    if sys.platform == "darwin":
        monkeypatch.setenv("GLOO_SOCKET_IFNAME", "lo0")
    mp.spawn(_worker, args=((tmp_path / "init").as_uri(),), nprocs=3)


def test_two_levels_of_pairwise_rounding():
    plan = CanonicalTP((TPShard(0, 10),), real_size=9, tile_size=4)
    # First tile rounds to zero, second to seven, third to minus one.
    x = torch.tensor([[1e20, 1, -1e20, 1, 1e20, -1e20, 3, 4, -1, torch.nan]])
    _same_bits(plan.sum(x), torch.tensor([6.0]))
    _same_bits(plan.sum_tiles(torch.tensor([[0.0, 7.0, -1.0]])), torch.tensor([6.0]))
    with pytest.raises(ValueError, match="width"):
        plan.sum(x[:, :-1])
    with pytest.raises(ValueError, match="partials"):
        plan.sum_tiles(x)
    with pytest.raises(TypeError, match="FP32"):
        plan.sum(x.long())


def test_singleton_ignores_whole_padding_tiles():
    plan = CanonicalTP((TPShard(0, 3),), real_size=1, tile_size=1)
    values = torch.tensor([[-0.0, torch.nan, torch.nan]])
    _same_bits(plan.sum(values), torch.tensor([-0.0]))
    _same_bits(plan.vocab_stats(values).sum_exp, torch.ones(1))


@pytest.mark.parametrize("tile", [0, -1, 3, True])
def test_invalid_tiles(tile):
    with pytest.raises(ValueError, match="power of two"):
        CanonicalTP((TPShard(0, 8),), 8, tile)


@pytest.mark.parametrize("size", [0, 9, True])
def test_real_width_excludes_out_of_bounds(size):
    with pytest.raises(ValueError, match="real_size"):
        CanonicalTP((TPShard(0, 8),), size, 4)
