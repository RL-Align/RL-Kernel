# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""``one_owner_all_reduce``: the bits of the fixed tree when one rank holds each value.

Real process groups: four gloo ranks on the CPU, and NCCL with one rank per GPU (needs two).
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


def _worker(rank: int, world: int, port: int, backend: str) -> None:
    if backend == "gloo":
        os.environ["GLOO_SOCKET_IFNAME"] = "lo"
    dist.init_process_group(
        backend, init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=world,
        timeout=datetime.timedelta(seconds=60),
    )  # fmt: skip
    device = "cpu" if backend == "gloo" else f"cuda:{rank}"
    if backend == "nccl":
        torch.cuda.set_device(rank)  # the CUDA kernels run on the current device
    parts = _parts(world)
    mine = parts[rank].to(device)
    kept = mine.clone()
    want = sm.fixed_tree_reference(parts)
    got = sm.one_owner_all_reduce(mine, dist.group.WORLD)
    assert torch.equal(_bits(got).cpu(), _bits(want))
    assert torch.equal(_bits(mine), _bits(kept))  # the input is not written
    if backend == "nccl":
        assert torch.equal(_bits(sm.tp_tree_all_reduce(mine, dist.group.WORLD)), _bits(got))
    # sabotage: a value two ranks hold is not a sum of BF16 numbers here
    twice = torch.ones(2, dtype=torch.bfloat16, device=device)
    assert not torch.equal(
        sm.one_owner_all_reduce(twice, dist.group.WORLD).cpu(),
        torch.full((2,), float(world)).bfloat16(),
    )
    dist.destroy_process_group()


@pytest.mark.parametrize("backend", ["gloo", "nccl"])
def test_one_owner_sum_has_the_bits_of_the_fixed_tree(backend):
    world = 4 if backend == "gloo" else 2
    if backend == "nccl" and torch.cuda.device_count() < world:
        pytest.skip("needs two GPUs")
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    mp.spawn(_worker, args=(world, port, backend), nprocs=world)


def test_one_owner_sum_refuses_other_inputs(monkeypatch):
    monkeypatch.setattr(sm.dist, "get_world_size", lambda group=None: 2)
    with pytest.raises(ValueError, match="even number of BF16"):
        sm.one_owner_all_reduce(torch.zeros(3, dtype=torch.bfloat16), "g")
    with pytest.raises(ValueError, match="even number of BF16"):
        sm.one_owner_all_reduce(torch.zeros(4), "g")
