# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Row-wise Qwen-Image operators on image shards against the single-GPU bytes (RFC #386)."""

from __future__ import annotations

import socket
from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from rl_engine.distributed.algorithms.sequence_parallel import SequenceParallelLayout, SequenceShard
from rl_engine.validation.common.bitwise import tensor_bytes_equal

pytestmark = [
    pytest.mark.ws2,
    pytest.mark.skipif(
        not torch.cuda.is_available() or torch.version.hip is not None,
        reason="NVIDIA CUDA required",
    ),
]


def _differences(actual, expected):
    assert actual.keys() == expected.keys()
    return {name for name, value in expected.items() if not tensor_bytes_equal(actual[name], value)}


def _check(tokens, batch, controls):
    from rl_engine.validation.fixtures.qwenimage_sp import (
        image_positions,
        make_image_block,
        run_image_block,
    )

    case = make_image_block(tokens, "cuda", batch=batch)
    positions = image_positions(tokens)
    rows, complete = run_image_block(case, positions)
    shard = SequenceShard(SequenceParallelLayout.from_group(tokens))
    own = slice(shard.layout.start, shard.layout.start + shard.layout.local_length)
    rows = {name: value[:, own] for name, value in rows.items()}
    local = case | {name: case[name][:, own] for name in ("image", "grad")}

    actual_rows, actual_complete = run_image_block(local, positions[own], shard)
    assert not _differences(actual_rows, rows), tokens
    assert not _differences(actual_complete, complete), tokens
    if not controls:
        return
    # The comparison must be able to fail. Positions that restart on each rank:
    restarted = positions[: shard.layout.local_length]
    wrong, _ = run_image_block(local, restarted, shard)
    assert ({"img_q_rope", "img_k_rope"} <= _differences(wrong, rows)) == (dist.get_rank() > 0)
    # Parameter gradients that are summed per rank and then added:
    _, wrong = run_image_block(local, positions[own], shard, mark_shard=False)
    for name in ("d_img_in.weight", "d_img_qkv.weight", "d_img_mlp_up.weight", "d_img_mlp_up.bias"):
        total = wrong[name].float()
        dist.all_reduce(total)
        assert not tensor_bytes_equal(total.to(torch.bfloat16), complete[name]), name


def _worker(rank, world, port, backend):
    torch.set_num_threads(4)
    torch.cuda.set_device(rank if backend == "nccl" else 0)
    dist.init_process_group(
        backend,
        init_method=f"tcp://127.0.0.1:{port}",
        world_size=world,
        rank=rank,
        timeout=timedelta(minutes=5),
    )
    try:
        _check(4096, 1, controls=True)
        if backend == "nccl":
            _check(6032, 1, controls=False)
            _check(6889, 1, controls=False)
            _check(4096, 2, controls=False)
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("world", [2, 4])
@pytest.mark.parametrize("backend", ["nccl", "gloo"])
def test_rowwise_operators_match_one_gpu(world, backend):
    # Gloo ranks share one GPU, so that one card can run the smallest case.
    if backend == "nccl" and torch.cuda.device_count() < world:
        pytest.skip(f"requires {world} NVIDIA GPUs")
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        port = int(sock.getsockname()[1])
    mp.spawn(_worker, args=(world, port, backend), nprocs=world, join=True)
