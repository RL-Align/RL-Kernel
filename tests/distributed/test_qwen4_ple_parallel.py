# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""QW4-35 placement and bitwise lookup across real process groups."""

from dataclasses import replace
from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from rl_engine.distributed.algorithms.qwen4_ple import PLELayout, PLEParallelTable
from rl_engine.validation.distributed.qwen4_ple import verify_ple_lookup, verify_ple_placement

pytestmark = pytest.mark.ws2


def _exercise(rank, world, device):
    # Reverse group ranks so an implicit row-major mesh would read the wrong bytes.
    columns = 2 if world == 4 else 1
    rows = world // columns
    ranks = tuple(reversed(range(world)))
    layout = PLELayout(
        logical_rows=46,
        split_ngram_parts=4,
        divisor=16,
        head_dim=8,
        ple_parallel_size=rows,
        ple_fsdp_size=columns,
        rank_table=tuple(ranks[i : i + rows] for i in range(0, world, rows)),
    )
    bits = torch.arange(48 * 8, dtype=torch.int16).reshape(48, 8)
    bits[0, 0], bits[0, 1] = -32768, 0x7FC1  # Negative zero and a NaN payload.
    host = bits.view(torch.bfloat16)
    if device.type == "cuda":
        host = host.pin_memory()

    # Construct each slice independently of the routing implementation. The last
    # two checkpoint rows are real bytes, while runtime-only padding is poison.
    physical = torch.full((4, 16, 8), float("nan"), dtype=torch.bfloat16)
    physical[:, :12] = host.reshape(4, 12, 8)
    col, row = divmod(world - 1 - rank, rows)
    local = physical.chunk(rows, dim=1)[row].chunk(columns, dim=2)[col]
    shards = local.contiguous().to(device).unbind()
    table = PLEParallelTable(layout, shards, group=dist.group.WORLD)
    root_host = host if rank == 0 else None
    report = verify_ple_placement(table, root_host, checkpoint_revision="fixture-v1")
    assert report.backend == dist.get_backend()
    assert (
        verify_ple_placement(
            table, host, checkpoint_revision="fixture-v1", expected_ple_sha256=report.ple_sha256
        )
        == report
    )

    # Distinct requests per source and token, duplicates, shard and owner seams.
    heads = torch.tensor([45, 0, 7, 8, 11, 12, 19, 20, 23, 24, 31, 32, 35, 36, 44, 0])
    ids = torch.stack([heads.roll(rank + i) for i in range(rank + 1)])
    for batch in (ids, ids[:rank], ids[:0]):
        actual = table.lookup(batch.to(device))
        expected = host[batch].flatten(1)
        assert actual.device == device and actual.dtype == torch.bfloat16
        assert torch.equal(actual.cpu().view(torch.int16), expected.view(torch.int16))

    # A rank without requests must still see its peer's first bit mismatch.
    sample = ids[:rank].to(device)
    rollout = host[ids[:rank]].flatten(1)
    assert verify_ple_lookup(table, sample, rollout) == 16 * world * (world - 1) // 2
    if rank == 1:
        rollout.view(torch.int16)[0, 2 * 8 + 3] ^= 1
    with pytest.raises(ValueError, match="rank 1, token 0, head 2, channel 3"):
        verify_ple_lookup(table, sample, rollout)

    # A single bad sender must fail every rank before the variable-sized exchange.
    if rank == 0:
        ids[0, 0] = 46
    with pytest.raises(ValueError):
        table.lookup(ids.to(device))

    with pytest.raises(ValueError, match="layout"):
        inconsistent = replace(layout, rank_table=None) if rank == 1 else layout
        PLEParallelTable(inconsistent, shards, group=dist.group.WORLD)
    with pytest.raises(ValueError, match="rank 1"):
        verify_ple_placement(
            table, root_host, checkpoint_revision="fixture-v2" if rank == 1 else "fixture-v1"
        )
    if rank == 1:
        shards[0].requires_grad_(True)
    with pytest.raises(ValueError, match="rank 1"):
        verify_ple_placement(table, root_host, checkpoint_revision="fixture-v1")
    if rank == 1:
        shards[0].requires_grad_(False)

    # Corrupt a row absent from every request, on just one column owner.
    if col == row == 0:
        shards[0][1, 0] = 1.0
    with pytest.raises(ValueError):
        verify_ple_placement(table, host, checkpoint_revision="fixture-v1")


def _worker(rank, world, backend, path):
    torch.set_num_threads(1)
    device = torch.device("cpu")
    if backend == "nccl":
        device = torch.device("cuda", rank)
        torch.cuda.set_device(device)
    dist.init_process_group(
        backend,
        store=dist.FileStore(path, world),
        rank=rank,
        world_size=world,
        timeout=timedelta(seconds=90),
    )
    try:
        _exercise(rank, world, device)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="requires Gloo")
@pytest.mark.parametrize("world", [2, 4])
def test_ple_gloo(tmp_path, world):
    mp.spawn(_worker, (world, "gloo", str(tmp_path / "store")), nprocs=world)


@pytest.mark.cuda_only
@pytest.mark.parametrize("world", [2, 4, 8])
def test_ple_nccl(tmp_path, world):
    if not dist.is_nccl_available() or torch.cuda.device_count() < world:
        pytest.skip(f"requires NCCL and {world} CUDA devices")
    mp.spawn(_worker, (world, "nccl", str(tmp_path / "store")), nprocs=world)
