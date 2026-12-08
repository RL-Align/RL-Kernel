# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""The two-shot large all-reduce is bitwise identical to the one-shot schedule.

Each worker compares, on every rank, the two-shot output with the one-shot
output and with a PyTorch fixed-tree reference, across dtypes, element counts
that do not divide evenly into 16-byte slices, misaligned and aliased outputs,
interleaving with the other collectives on the same staging buffers, and CUDA
graph replay.
"""

from __future__ import annotations

import os
import socket
from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

import rl_engine.distributed.algorithms.collectives as collectives
from rl_engine.distributed import create_deterministic_collective
from rl_engine.distributed.algorithms.collectives import (
    TWO_SHOT_MIN_BYTES_ENV,
    deterministic_all_reduce_inplace,
)

_EXTERNAL_WORLD_SIZE = int(os.environ.get("WORLD_SIZE", "1"))
_SMALL_FAST_PATH_BYTES = 256 * 1024

pytestmark = [
    pytest.mark.cuda_only,
    pytest.mark.skipif(
        _EXTERNAL_WORLD_SIZE != 1,
        reason="this test owns its worker processes; run pytest directly",
    ),
    pytest.mark.skipif(
        torch.cuda.device_count() < 2,
        reason="requires at least two visible CUDA GPUs",
    ),
]


def _fixed_tree_reference(values: list[torch.Tensor]) -> torch.Tensor:
    level = values
    while len(level) > 1:
        level = [level[index] + level[index + 1] for index in range(0, len(level), 2)]
    return level[0]


def _rank_inputs(
    world_size: int, numel: int, dtype: torch.dtype, device: torch.device, seed: int
) -> list[torch.Tensor]:
    generator = torch.Generator().manual_seed(seed)
    leaves = torch.randn(world_size, numel, dtype=torch.float32, generator=generator)
    # Mixed magnitudes make the BF16/FP16 rounding of every tree node matter.
    leaves = leaves * torch.logspace(-3, 3, numel, dtype=torch.float32)
    return [leaf.to(device=device, dtype=dtype) for leaf in leaves.unbind()]


def _check_one(collective, inputs, rank, *, two_shot_min_bytes: int) -> torch.Tensor:
    collective.set_two_shot_min_bytes(-1)
    one_shot = collective.all_reduce(inputs[rank])
    collective.set_two_shot_min_bytes(two_shot_min_bytes)
    two_shot = collective.all_reduce(inputs[rank])
    expected = _fixed_tree_reference(inputs)
    assert torch.equal(two_shot.view(torch.uint8), one_shot.view(torch.uint8))
    assert torch.equal(two_shot.view(torch.uint8), expected.view(torch.uint8))
    return two_shot


def _check_eager_fast_path_contract(collective, world_size, rank, device) -> None:
    """The eager wrapper equals the registered op: same bits, same versions.

    Under inference mode the wrapper runs the op body directly (two-shot and
    one-shot sizes), then bumps the version counter as the dispatcher's
    ADInplaceOrView kernel does for the mutated argument. A tensor saved for
    backward and then reduced in place must still fail at backward.
    """

    handle = int(collective._handle)
    registered = collectives._deterministic_all_reduce_
    for min_bytes in (0, -1):
        collective.set_two_shot_min_bytes(min_bytes)
        inputs = _rank_inputs(world_size, 3 * 1024 * 1024 + 5, torch.bfloat16, device, 31)
        expected = _fixed_tree_reference(inputs)
        for make in ("normal", "view", "inference"):
            results, versions = [], []
            for call in (
                lambda t: deterministic_all_reduce_inplace(t, collective_handle=handle),
                lambda t: registered(t, handle),
            ):
                if make == "normal":
                    tensor = inputs[rank].clone()
                elif make == "view":
                    tensor = torch.cat([inputs[rank], inputs[rank][:3]])
                with torch.inference_mode():
                    if make == "view":
                        tensor = tensor[: inputs[rank].numel()]
                    elif make == "inference":
                        tensor = inputs[rank].clone()
                    before = None if tensor.is_inference() else tensor._version
                    call(tensor)
                    versions.append(None if before is None else tensor._version - before)
                results.append(tensor.clone())
            assert torch.equal(results[0], expected) and torch.equal(results[1], expected)
            assert versions[0] == versions[1] == (None if make == "inference" else 1)

    scale = torch.ones(8, device=device, requires_grad=True)
    saved = _rank_inputs(world_size, 8, torch.float32, device, 5)[rank]
    loss = (scale * saved).sum()
    with torch.inference_mode():
        deterministic_all_reduce_inplace(saved, collective_handle=handle)
    with pytest.raises(RuntimeError, match="modified by an inplace operation"):
        loss.backward()
    torch.cuda.synchronize(device)
    dist.barrier()


def _worker(rank: int, world_size: int, port: int) -> None:
    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    dist.init_process_group(
        backend="nccl",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=world_size,
        timeout=timedelta(minutes=5),
    )
    try:
        with create_deterministic_collective(
            device=device,
            max_size_bytes=40 * 1024 * 1024,
        ) as collective:
            default = collective.two_shot_min_bytes
            assert default == (8 * 1024 * 1024 if world_size >= 4 else -1)
            forced = 0
            element_counts = (
                _SMALL_FAST_PATH_BYTES // 2 + 1,  # just above the single-block path
                _SMALL_FAST_PATH_BYTES // 2 + 8 * world_size - 3,
                1024 * 1024 // 2 + 7,
                3 * 1024 * 1024 + 5,
                9 * 1024 * 1024 + 13,
            )
            for dtype in (torch.float32, torch.float16, torch.bfloat16):
                for index, numel in enumerate(element_counts):
                    if numel * torch.tensor([], dtype=dtype).element_size() > (40 << 20):
                        continue
                    inputs = _rank_inputs(world_size, numel, dtype, device, 7919 * index + 1)
                    output = _check_one(collective, inputs, rank, two_shot_min_bytes=forced)

                    peers = [torch.empty_like(output) for _ in range(world_size)]
                    dist.all_gather(peers, output)
                    assert all(torch.equal(peer, output) for peer in peers)

                    # Aliased output and misaligned output.
                    inplace = inputs[rank].clone()
                    assert collective.all_reduce(inplace, out=inplace) is inplace
                    assert torch.equal(inplace, output)
                    storage = torch.empty(numel + 1, dtype=dtype, device=device)
                    misaligned = storage[1:]
                    collective.all_reduce(inputs[rank], out=misaligned)
                    assert torch.equal(misaligned, output)

                    # Interleave with small fused all-reduce, reduce-scatter
                    # and all-gather on the same staging buffers.
                    small = inputs[rank][:1001].clone()
                    small_expected = _fixed_tree_reference([value[:1001] for value in inputs])
                    assert torch.equal(collective.all_reduce(small), small_expected)
                    rows = (numel // world_size) // 64 * world_size
                    if rows:
                        scatter_input = inputs[rank][: rows * 64].view(rows, 64).contiguous()
                        scattered = collective.reduce_scatter(scatter_input)
                        reference = _fixed_tree_reference(
                            [value[: rows * 64].view(rows, 64) for value in inputs]
                        )
                        per_rank = rows // world_size
                        assert torch.equal(
                            scattered, reference[rank * per_rank : (rank + 1) * per_rank]
                        )
                        gathered = collective.all_gather(scattered)
                        assert torch.equal(gathered, reference)
                    for _ in range(3):
                        assert torch.equal(collective.all_reduce(inputs[rank]), output)

            # CUDA graph replay of the in-place custom op (vLLM decode path).
            collective.set_two_shot_min_bytes(forced)
            numel = 512 * 1024 + 24
            static = torch.empty(numel, dtype=torch.bfloat16, device=device)
            handle = int(collective._handle)
            stream = torch.cuda.Stream(device=device)
            stream.wait_stream(torch.cuda.current_stream(device))
            with torch.cuda.stream(stream):
                static.copy_(_rank_inputs(world_size, numel, torch.bfloat16, device, 1)[rank])
                deterministic_all_reduce_inplace(static, collective_handle=handle)
            torch.cuda.current_stream(device).wait_stream(stream)
            torch.cuda.synchronize(device)
            dist.barrier()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                deterministic_all_reduce_inplace(static, collective_handle=handle)
            for replay in range(5):
                inputs = _rank_inputs(world_size, numel, torch.bfloat16, device, 100 + replay)
                static.copy_(inputs[rank])
                graph.replay()
                assert torch.equal(static, _fixed_tree_reference(inputs))
            torch.cuda.synchronize(device)
            dist.barrier()

            _check_eager_fast_path_contract(collective, world_size, rank, device)
    finally:
        dist.destroy_process_group()


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


@pytest.mark.parametrize("world_size", (2, 4, 8))
def test_two_shot_all_reduce_matches_one_shot_bitwise(world_size: int) -> None:
    if torch.cuda.device_count() < world_size:
        pytest.skip(f"requires {world_size} visible CUDA GPUs")
    if os.environ.get(TWO_SHOT_MIN_BYTES_ENV):
        pytest.skip(f"{TWO_SHOT_MIN_BYTES_ENV} overrides the default under test")
    mp.spawn(_worker, args=(world_size, _find_free_port()), nprocs=world_size, join=True)
