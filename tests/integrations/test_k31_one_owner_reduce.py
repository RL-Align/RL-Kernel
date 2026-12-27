# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""``one_owner_all_reduce`` and the block exchange of ``tp_tree_all_reduce``: the fixed tree's bits.

Real process groups: two or four gloo ranks on the CPU, and NCCL with one rank per GPU (needs two).
"""

from __future__ import annotations

import datetime
import os
import socket

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from rl_engine.integrations.common import kimi_k31_strict_math as sm

ROWS, SLOTS, COLS = 24, 16, 96
#: -0, the largest and smallest subnormals of both signs, the smallest normal, the largest finite
EDGES = [0x8000, 0x007F, 0x807F, 0x0001, 0x8001, 0x0080, 0x7F7F]


def _parts(world: int) -> list[torch.Tensor]:
    """Every rank's input: each (row, slot) belongs to one rank, or to none."""
    g = torch.Generator().manual_seed(3)
    full = torch.randn(ROWS, SLOTS, COLS, generator=g).to(torch.bfloat16)
    bits = full.view(torch.int16)
    edges = torch.tensor([e - 0x10000 if e & 0x8000 else e for e in EDGES], dtype=torch.int16)
    bits[..., : len(EDGES)] = edges
    owner = torch.randint(-1, world, (ROWS, SLOTS, 1), generator=g)
    return [torch.where(owner == r, full, torch.zeros_like(full)) for r in range(world)]


def _bits(t: torch.Tensor) -> torch.Tensor:
    return t.contiguous().view(torch.int16)


def _dense_parts(world: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(11)
    mag = torch.exp2(torch.randint(-12, 13, (world, 16, 96), generator=g).float())
    return (torch.randn(world, 16, 96, generator=g) * mag).to(torch.bfloat16)


def _exchange_matches_the_gather(rank: int, world: int, device: str) -> None:
    """Every rank holds every value here, so the order of the ranks matters."""
    parts = _dense_parts(world)
    want = sm.fixed_tree_reference(list(parts))
    if world > 2:  # a sum of two does not depend on their order
        other = sm.fixed_tree_reference(list(parts.roll(1, 0)))
        assert not torch.equal(_bits(other), _bits(want))
    mine, group, seen = parts[rank].to(device), dist.group.WORLD, []
    real, sm._exchange_tree = sm._exchange_tree, lambda *a: seen.append(1) or real(*a)
    sm.TP_EXCHANGE_MIN_WORLD, least = 2, mine.numel() * 2 * world
    for min_bytes, used in ((least, 1), (least + 1, 0)):
        sm.TP_EXCHANGE_MIN_BYTES = min_bytes
        seen.clear()
        if used or device != "cpu":  # gloo has no BF16 all-gather
            got = sm.tp_tree_all_reduce(mine, group)
            assert torch.equal(_bits(got).cpu(), _bits(want)) and len(seen) == used
    sm.TP_EXCHANGE_MIN_BYTES = 1
    turned = sm.tp_tree_all_reduce(mine.mT.contiguous().mT, group)  # strided input
    assert torch.equal(_bits(turned).cpu(), _bits(want))


def _exchange_in_a_cuda_graph(rank: int, world: int, device: str) -> None:
    """Captured after two warm-ups and replayed on new data, as strict decode runs it."""
    parts, group = _dense_parts(world), dist.group.WORLD
    mine = parts[rank].to(device)
    sm.TP_EXCHANGE_MIN_WORLD, sm.TP_EXCHANGE_MIN_BYTES = 2, 1
    static, graph = torch.zeros_like(mine), torch.cuda.CUDAGraph()
    for _ in range(2):
        sm.tp_tree_all_reduce(static, group)
    torch.cuda.synchronize()
    with torch.cuda.graph(graph):
        out = sm.tp_tree_all_reduce(static, group)
    for sign in (1, -1):
        static.copy_(sign * mine)
        graph.replay()
        want = sm.fixed_tree_reference(list(sign * parts))
        assert torch.equal(_bits(out).cpu(), _bits(want))


def _worker(rank: int, world: int, port: int, backend: str, check: str) -> None:
    if backend == "gloo":
        os.environ["GLOO_SOCKET_IFNAME"] = "lo"
    dist.init_process_group(
        backend, init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=world,
        timeout=datetime.timedelta(seconds=60),
    )  # fmt: skip
    device = "cpu" if backend == "gloo" else f"cuda:{rank}"
    if backend == "nccl":
        torch.cuda.set_device(rank)  # the CUDA kernels run on the current device
    CHECKS[check](rank, world, device)
    dist.destroy_process_group()


def _one_owner(rank: int, world: int, device: str) -> None:
    parts = _parts(world)
    mine = parts[rank].to(device)
    kept = mine.clone()
    want = sm.fixed_tree_reference(parts)
    got = sm.one_owner_all_reduce(mine, dist.group.WORLD)
    assert torch.equal(_bits(got).cpu(), _bits(want))
    assert torch.equal(_bits(mine), _bits(kept))  # the input is not written
    if device != "cpu":
        assert torch.equal(_bits(sm.tp_tree_all_reduce(mine, dist.group.WORLD)), _bits(got))
    # sabotage: a value two ranks hold is not a sum of BF16 numbers here
    twice = torch.ones(2, dtype=torch.bfloat16, device=device)
    assert not torch.equal(
        sm.one_owner_all_reduce(twice, dist.group.WORLD).cpu(),
        torch.full((2,), float(world)).bfloat16(),
    )


CHECKS = {
    "one_owner": _one_owner,
    "exchange": _exchange_matches_the_gather,
    "exchange_graph": _exchange_in_a_cuda_graph,
}


@pytest.mark.parametrize(
    "backend, world, check",
    [
        ("gloo", 4, "one_owner"),
        ("gloo", 4, "exchange"),
        ("gloo", 2, "exchange"),
        ("nccl", 2, "one_owner"),
        ("nccl", 2, "exchange"),
        ("nccl", 2, "exchange_graph"),
    ],
)
def test_reductions_have_the_bits_of_the_fixed_tree(backend, world, check):
    if backend == "nccl" and torch.cuda.device_count() < world:
        pytest.skip("needs two GPUs")
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    mp.spawn(_worker, args=(world, port, backend, check), nprocs=world)


def test_one_owner_sum_refuses_other_inputs(monkeypatch):
    monkeypatch.setattr(sm.dist, "get_world_size", lambda group=None: 2)
    with pytest.raises(ValueError, match="even number of BF16"):
        sm.one_owner_all_reduce(torch.zeros(3, dtype=torch.bfloat16), "g")
    with pytest.raises(ValueError, match="even number of BF16"):
        sm.one_owner_all_reduce(torch.zeros(4), "g")
