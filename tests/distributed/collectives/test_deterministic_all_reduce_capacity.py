# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Arena capacity at larger Dense message sizes (RFC #872 task 24).

A strict TP all-reduce carries one ``[tokens, hidden]`` activation. The default
64 MiB arena holds Qwen3-8B's 8,192-token vLLM prefill exactly (8,192 x 4,096 x
2 B) but not Qwen3-32B's (8,192 x 5,120 x 2 B = 80 MiB) or a 16,384-token
training micro-batch (160 MiB). The arena must be sized for the message up
front (the oversize call is refused before any IPC traffic); a sized arena keeps
the fixed-tree result.
"""

from __future__ import annotations

import os
import socket
from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from rl_engine.distributed.algorithms.collectives import collective_for_group

_WORLD_SIZE = 4
_DEFAULT_CAPACITY = 64 << 20
# (tokens, hidden): 8B prefill at the vLLM default, 32B prefill, 32B training micro-batch.
_MESSAGES = ((8192, 4096), (8192, 5120), (16384, 5120))

pytestmark = [
    pytest.mark.cuda_only,
    pytest.mark.skipif(
        int(os.environ.get("WORLD_SIZE", "1")) != 1,
        reason="this test owns its worker processes; run pytest directly",
    ),
    pytest.mark.skipif(
        torch.cuda.device_count() < _WORLD_SIZE,
        reason=f"requires {_WORLD_SIZE} visible CUDA GPUs",
    ),
]


def _fixed_tree(values: list[torch.Tensor]) -> torch.Tensor:
    level = values
    while len(level) > 1:
        level = [level[index] + level[index + 1] for index in range(0, len(level), 2)]
    return level[0]


def _worker(rank: int, port: int, failures: dict) -> None:
    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    dist.init_process_group(
        backend="nccl",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=_WORLD_SIZE,
        timeout=timedelta(minutes=5),
    )
    try:
        group = dist.new_group(ranks=list(range(_WORLD_SIZE)))
        default = collective_for_group(group, device=device)
        assert default is not None
        assert default.max_size_bytes == _DEFAULT_CAPACITY
        for tokens, hidden in _MESSAGES:
            generator = torch.Generator().manual_seed(tokens + hidden)
            leaves = [
                torch.randn(tokens, hidden, generator=generator).to(device, torch.bfloat16)
                for _ in range(_WORLD_SIZE)
            ]
            message = tokens * hidden * 2
            unsized = collective_for_group(group, device=device)
            assert unsized is not None
            if message > unsized.max_size_bytes:
                with pytest.raises(ValueError, match=f"input requires {message} bytes"):
                    unsized.all_reduce(leaves[rank])
            collective = collective_for_group(group, min_size_bytes=message, device=device)
            assert collective is not None
            assert collective.max_size_bytes >= message
            output = collective.all_reduce(leaves[rank])
            assert torch.equal(output.view(torch.int16), _fixed_tree(leaves).view(torch.int16))
            peers = [torch.empty_like(output) for _ in range(_WORLD_SIZE)]
            dist.all_gather(peers, output, group=group)
            assert all(
                torch.equal(peer.view(torch.int16), output.view(torch.int16)) for peer in peers
            )
            del leaves, output, peers
        dist.barrier()
    except BaseException as exc:  # report through the parent, then re-raise
        failures[rank] = repr(exc)
        raise
    finally:
        dist.destroy_process_group()


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def test_tp_all_reduce_capacity_at_32b_message_sizes() -> None:
    with mp.Manager() as manager:
        failures = manager.dict()
        try:
            mp.spawn(_worker, args=(_free_port(), failures), nprocs=_WORLD_SIZE, join=True)
        finally:
            assert dict(failures) == {}
