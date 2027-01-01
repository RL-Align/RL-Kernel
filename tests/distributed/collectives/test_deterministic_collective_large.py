# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""The multi-block CUDA collective paths (above the single-block fast path): FP32 all-reduce
and reduce-scatter equal the fixed tree bitwise with 16-byte loads and their scalar tails, the
all-gather is the rank-ordered copy (16-byte or byte loads), all-reduce equals reduce-scatter
followed by all-gather, and a payload filled in place reduces like a staged one and is safe from
every other call until then, and a refused reservation leaves nothing pending."""

from __future__ import annotations

import os
import socket
from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from rl_engine.distributed import create_deterministic_collective

_MAX_WORLD_SIZE = 8
_TP_SIZES = (2, 4, 8)
_EXTERNAL_WORLD_SIZE = int(os.environ.get("WORLD_SIZE", "1"))

pytestmark = [
    pytest.mark.cuda_only,
    pytest.mark.skipif(
        _EXTERNAL_WORLD_SIZE != 1,
        reason="this cross-TP test owns its worker processes; run pytest directly",
    ),
    pytest.mark.skipif(
        torch.cuda.device_count() < _MAX_WORLD_SIZE,
        reason="requires eight visible CUDA GPUs",
    ),
]


def _tree(values: list[torch.Tensor]) -> torch.Tensor:
    level = values
    while len(level) > 1:
        level = [level[i] + level[i + 1] for i in range(0, len(level), 2)]
    return level[0]


def _leaves(shape, dtype, device, seed) -> list[torch.Tensor]:
    gen = torch.Generator().manual_seed(seed)
    full = torch.randn(_MAX_WORLD_SIZE, *shape, generator=gen)
    return [t.to(device=device, dtype=dtype) for t in full.unbind()]


def _bits(t: torch.Tensor) -> torch.Tensor:
    return t.contiguous().view(torch.uint8)


def _check(collective, group_rank, tp, device) -> None:
    per = _MAX_WORLD_SIZE // tp

    def rank_input(leaves):
        return _tree(leaves[group_rank * per : (group_rank + 1) * per])

    # FP32 all-reduce above the fast path: aligned, odd length (scalar tail), misaligned out
    for numel in (2148 * 5376 // 4, 1_500_003, 300_001):
        leaves = _leaves((numel,), torch.float32, device, 7 + numel % 97)
        expected = _tree(leaves)
        out = collective.all_reduce(rank_input(leaves))
        assert torch.equal(_bits(out), _bits(expected)), ("all_reduce", numel)
        storage = torch.empty(numel + 1, dtype=torch.float32, device=device)
        mis = storage[1:]
        collective.all_reduce(rank_input(leaves), out=mis)
        assert torch.equal(_bits(mis), _bits(expected)), ("all_reduce misaligned", numel)

    # FP32 reduce-scatter: 16-byte rows, and rows whose offsets are not 16-byte aligned
    for rows, cols in ((tp * 537, 5376), (tp * 40_001, 3)):
        leaves = _leaves((rows, cols), torch.float32, device, 11 + cols)
        expected = _tree(leaves).chunk(tp)[group_rank]
        out = collective.reduce_scatter(rank_input(leaves))
        assert torch.equal(_bits(out), _bits(expected)), ("reduce_scatter", rows, cols)

    # all-gather: rank-ordered copy, multi-block (large) and fused single-block (small),
    # 16-byte and byte loads
    for shape, dtype in (
        ((537, 5376), torch.bfloat16),
        ((100_003, 3), torch.bfloat16),
        ((64, 64), torch.float32),
        ((1001, 3), torch.bfloat16),
    ):
        parts = _leaves(shape, dtype, device, 13 + shape[0] % 89)[:tp]
        out = collective.all_gather(parts[group_rank])
        assert torch.equal(_bits(out), _bits(torch.cat(parts))), ("all_gather", shape)

    # all-reduce == reduce-scatter + all-gather, element for element
    leaves = _leaves((tp * 537, 5376), torch.float32, device, 17)
    full = collective.all_reduce(rank_input(leaves))
    pieces = collective.all_gather(collective.reduce_scatter(rank_input(leaves)))
    assert torch.equal(_bits(full), _bits(pieces)), "all_reduce != reduce_scatter + all_gather"

    # reserve_staging: the caller fills the staging payload itself; same bytes as reduce_scatter,
    # and the next staged call sees none of it
    assert collective.supports_reserved_staging()
    for seed in (19, 23):
        leaves = _leaves((tp * 537, 5376), torch.float32, device, seed)
        payload = collective.reserve_staging((tp * 537, 5376), torch.float32)
        payload.copy_(rank_input(leaves))
        got = collective.reduce_scatter_reserved(payload)
        assert torch.equal(_bits(got), _bits(collective.reduce_scatter(rank_input(leaves))))

    # a refused reservation leaves nothing pending: dimension 0 that cannot be scattered although
    # the size is allowed, a negative shape, and ranks that disagree
    leaves = _leaves((tp * 40_001, 3), torch.float32, device, 27)
    expected = _tree(leaves).chunk(tp)[group_rank]
    for shape, error, match in (
        ((tp * 32_768 + 1,), ValueError, "divisible"),
        ((), ValueError, "divisible"),
        ((-tp, -65_537), RuntimeError, "shape"),
        ((tp * (65_537 + group_rank),), ValueError, "matching shapes"),
    ):
        with pytest.raises(error, match=match):
            collective.reserve_staging(shape, torch.float32)
        got = collective.reduce_scatter(rank_input(leaves))
        assert torch.equal(_bits(got), _bits(expected)), ("after a refused reservation", shape)

    # a pending reservation: every other call that writes the payload is refused, and so are a
    # tensor that is not the payload as reserved and an output inside it; the payload keeps its
    # bytes
    small = torch.ones(tp * 8, dtype=torch.float32, device=device)
    collective.prepare_direct_staging_views([(64,)], dtype=torch.float32)
    direct = collective.direct_staging_view((64,), dtype=torch.float32)
    native, handle = collective._extension, collective._handle
    shape = (tp * 537, 5376)
    leaves = _leaves(shape, torch.float32, device, 29)
    payload = collective.reserve_staging(shape, torch.float32)
    payload.copy_(rank_input(leaves))
    for call in (
        lambda: collective.all_reduce(small),
        lambda: collective.reduce_scatter(small),
        lambda: collective.all_gather(small),
        lambda: collective.all_gather_many((small, small)),
        lambda: native.deterministic_collective_prepare_staged(handle, direct),
        lambda: native.deterministic_collective_all_reduce_staged(
            handle, direct, torch.empty_like(direct)
        ),
        lambda: collective.reserve_staging(shape, torch.float32),
    ):
        with pytest.raises(RuntimeError, match="reserve"):
            call()
    # the views are over the payload's own bytes: only their dtype or shape is wrong
    for wrong in (
        payload.clone(),
        payload.view(torch.bfloat16),
        payload.view(torch.int32),
        payload.view(shape[0] * 2, shape[1] // 2),
        payload.view(-1),
        payload[:tp],
    ):
        with pytest.raises(ValueError, match="reserve_staging returned"):
            collective.reduce_scatter_reserved(wrong)
    with pytest.raises(ValueError, match="staging buffer"):
        collective.reduce_scatter_reserved(payload, out=payload[: shape[0] // tp])
    got = collective.reduce_scatter_reserved(payload)
    with pytest.raises(ValueError, match="reserve_staging returned"):
        collective.reduce_scatter_reserved(payload)  # published already
    assert torch.equal(_bits(got), _bits(_tree(leaves).chunk(tp)[group_rank]))
    assert torch.equal(_bits(got), _bits(collective.reduce_scatter(rank_input(leaves))))

    # the H3 grid's all-reduce (reduce-scatter + all-gather from 4 MB on, rows split evenly):
    # the all-reduce's bytes on both of its paths
    from rl_engine.backends.cuda.model_specific.minimax_h3 import parallel as par

    for rows in (tp * 537, tp * 537 + 1, tp * 8):
        leaves = _leaves((rows, 5376), torch.float32, device, 19 + rows % 7)
        want = collective.all_reduce(rank_input(leaves))
        got = par.all_reduce(collective, rank_input(leaves))
        assert torch.equal(_bits(got), _bits(want)), ("grid all_reduce", rows)


def _worker(rank: int, port: int) -> None:
    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    dist.init_process_group(
        backend="nccl",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=_MAX_WORLD_SIZE,
        timeout=timedelta(minutes=5),
    )
    try:
        groups = {tp: dist.new_group(ranks=list(range(tp))) for tp in _TP_SIZES}
        for tp, group in groups.items():
            if rank < tp:
                with create_deterministic_collective(
                    group=group, device=device, max_size_bytes=128 * 1024 * 1024
                ) as collective:
                    _check(collective, dist.get_rank(group=group), tp, device)
            dist.barrier()
    finally:
        dist.destroy_process_group()


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def test_deterministic_collectives_large_cuda() -> None:
    mp.spawn(_worker, args=(_find_free_port(),), nprocs=_MAX_WORLD_SIZE, join=True)
