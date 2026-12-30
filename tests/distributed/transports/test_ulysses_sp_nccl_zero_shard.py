# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Opt-in supervised zero-shard NCCL probe (unrun locally).

Passing the world-2/world-4 probe is the release gate for CUDA zero-token claims.
The CPU fixture-validity test runs without CUDA and checks the shared probe
geometry used by both hardware worlds.
"""

from __future__ import annotations

import json
import os
import socket
import sys
from datetime import timedelta
from pathlib import Path

import pytest
import torch

from rl_engine.validation.distributed.ulysses_sp import run_supervised_probe

pytestmark = [pytest.mark.ws2]

_NUM_HEADS = 4
_HEAD_DIM = 3
_PROBE_TOKENS = 4


def _shard_lengths(world: int) -> tuple[int, ...]:
    if world not in (2, 4):
        raise ValueError("world must be 2 or 4")
    return (0,) * (world - 1) + (_PROBE_TOKENS,)


def _cpu_probe_inputs(world: int) -> list[torch.Tensor]:
    shards = _shard_lengths(world)
    return [
        torch.arange(length * _NUM_HEADS * _HEAD_DIM, dtype=torch.float32, device="cpu").reshape(
            length, _NUM_HEADS, _HEAD_DIM
        )
        + r * 100.0
        for r, length in enumerate(shards)
    ]


def _cpu_probe_grads(world: int) -> list[torch.Tensor]:
    local_heads = _NUM_HEADS // world
    return [
        (
            torch.arange(
                _PROBE_TOKENS * local_heads * _HEAD_DIM,
                dtype=torch.float32,
                device="cpu",
            ).reshape(_PROBE_TOKENS, local_heads, _HEAD_DIM)
            + 1.0
            + r * 1000.0
        )
        * 0.25
        for r in range(world)
    ]


def test_zero_shard_probe_fixture_valid_for_world2_and_world4():
    from rl_engine.distributed.algorithms.ulysses_sp import (
        UlyssesSPTopology,
        simulate_head_to_seq_sharded,
        simulate_seq_to_head_sharded,
    )

    assert _NUM_HEADS % 2 == 0 and _NUM_HEADS % 4 == 0
    for world in (2, 4):
        shards = _shard_lengths(world)
        topo = UlyssesSPTopology(world, 0, shards)
        inputs = _cpu_probe_inputs(world)
        assert len(inputs) == world
        for rank, (length, tensor) in enumerate(zip(shards, inputs, strict=True)):
            assert tuple(tensor.shape) == (length, _NUM_HEADS, _HEAD_DIM), rank
        local = simulate_seq_to_head_sharded(inputs, topo, num_heads=_NUM_HEADS)
        local_heads = _NUM_HEADS // world
        for dst in range(world):
            assert tuple(local[dst].shape) == (_PROBE_TOKENS, local_heads, _HEAD_DIM)
            expected = torch.cat(
                [
                    inputs[src][:, dst * local_heads : (dst + 1) * local_heads, :]
                    for src in range(world)
                ],
                dim=0,
            )
            assert torch.equal(local[dst], expected)
        grads = _cpu_probe_grads(world)
        assert all(int(torch.count_nonzero(g).item()) > 0 for g in grads)
        assert len({tuple(g.reshape(-1)[:3].tolist()) for g in grads}) == world
        routed = simulate_head_to_seq_sharded(grads, topo, num_heads=_NUM_HEADS)
        for rank, (length, tensor) in enumerate(zip(shards, inputs, strict=True)):
            assert tuple(routed[rank].shape) == (length, _NUM_HEADS, _HEAD_DIM)
            if length == 0:
                assert routed[rank].numel() == 0
            else:
                # Direct index math: tokens owned by this rank across all head shards.
                start = sum(shards[:rank])
                expected_grad = torch.cat(
                    [grads[src][start : start + length] for src in range(world)],
                    dim=1,
                )
                assert torch.equal(routed[rank], expected_grad)


def _free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def _worker(rank: int, world: int, port: int, rank_dir: str) -> None:
    import torch.distributed as dist

    torch.cuda.set_device(rank)
    dist.init_process_group(
        backend="nccl",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=world,
        timeout=timedelta(minutes=2),
    )
    try:
        from rl_engine.distributed.algorithms.ulysses_sp import (
            UlyssesSPTopology,
            simulate_head_to_seq_sharded,
            simulate_seq_to_head_sharded,
            ulysses_backward_anchor,
            ulysses_seq_to_head_sharded,
        )
        from rl_engine.distributed.transports.ulysses import TorchDistributedUlyssesTransport
        from rl_engine.validation.common.tensor_comparison import raw_bitwise_equal

        shards = _shard_lengths(world)
        topo = UlyssesSPTopology(world, rank, shards)
        transport = TorchDistributedUlyssesTransport()
        cpu_inputs = _cpu_probe_inputs(world)
        x = cpu_inputs[rank].to(f"cuda:{rank}").requires_grad_(True)
        y = ulysses_seq_to_head_sharded(x, topo, transport=transport)
        expected = simulate_seq_to_head_sharded(cpu_inputs, topo, num_heads=_NUM_HEADS)[rank]
        assert raw_bitwise_equal(y.detach().cpu(), expected)
        # Zero-loss anchor backward must still participate on every rank.
        loss = y.float().sum() * 0.0 + ulysses_backward_anchor(y)
        loss.backward()
        assert x.grad is not None
        assert tuple(x.grad.shape) == tuple(x.shape) and x.grad.dtype == x.dtype
        assert int(torch.count_nonzero(x.grad).item()) == 0

        # Nonzero per-rank-distinguishable gradients prove backward routing.
        x2 = cpu_inputs[rank].to(f"cuda:{rank}").requires_grad_(True)
        y2 = ulysses_seq_to_head_sharded(x2, topo, transport=transport)
        cpu_grads = _cpu_probe_grads(world)
        assert int(torch.count_nonzero(cpu_grads[rank]).item()) > 0
        y2.backward(cpu_grads[rank].to(f"cuda:{rank}"))
        expected_grad = simulate_head_to_seq_sharded(cpu_grads, topo, num_heads=_NUM_HEADS)[rank]
        assert raw_bitwise_equal(x2.grad.detach().cpu(), expected_grad)
        if shards[rank] > 0:
            assert int(torch.count_nonzero(x2.grad).item()) > 0
        Path(rank_dir).mkdir(parents=True, exist_ok=True)
        (Path(rank_dir) / f"rank{rank}.json").write_text(
            json.dumps(
                {
                    "ok": True,
                    "rank": rank,
                    "forward": True,
                    "backward": True,
                    "nonzero_gradient": True,
                }
            )
        )
    finally:
        dist.destroy_process_group()


def _child(world: int, marker_path: str, rank_dir: str) -> None:
    import torch.multiprocessing as mp

    mp.spawn(_worker, args=(world, _free_port(), rank_dir), nprocs=world, join=True)
    ranks = []
    for rank in range(world):
        data = json.loads((Path(rank_dir) / f"rank{rank}.json").read_text())
        assert (
            data.get("ok") is True
            and data.get("forward") is True
            and data.get("backward") is True
            and data.get("nonzero_gradient") is True
        )
        ranks.append(rank)
    Path(marker_path).write_text(json.dumps({"ok": True, "ranks": ranks, "world": world}))


@pytest.mark.skipif(
    os.environ.get("QW4_33_RUN_NCCL_ZERO_SHARD_PROBE") != "1"
    or int(os.environ.get("WORLD_SIZE", "1")) != 1,
    reason=(
        "opt-in world 2/4 CUDA zero-shard probe; set "
        "QW4_33_RUN_NCCL_ZERO_SHARD_PROBE=1 on target GPUs"
    ),
)
def test_supervised_zero_shard_probe_world2_and_world4(tmp_path):
    import torch.distributed as dist

    if (
        torch.version.hip is not None
        or not torch.cuda.is_available()
        or not dist.is_nccl_available()
    ):
        pytest.skip("requires CUDA + NCCL")
    evidence_dir = Path(os.environ.get("QW4_33_EVIDENCE_DIR", "artifacts"))
    evidence_dir.mkdir(parents=True, exist_ok=True)
    sidecar = evidence_dir / "qw4-33-nccl-zero-shard.json"
    probe: dict[str, dict[str, str]] = {}
    for world in (2, 4):
        if torch.cuda.device_count() < world:
            probe[f"world{world}"] = {
                "forward": "skipped_insufficient_gpus",
                "backward": "skipped_insufficient_gpus",
                "status": "skipped_insufficient_gpus",
            }
            continue
        marker = tmp_path / f"marker_world{world}.json"
        rank_dir = tmp_path / f"ranks_world{world}"
        result = run_supervised_probe(
            [sys.executable, str(Path(__file__).resolve()), str(world), str(marker), str(rank_dir)],
            timeout=300.0,
            marker_path=str(marker),
            env={**os.environ, "QW4_33_RUN_NCCL_ZERO_SHARD_PROBE": "1"},
        )
        probe[f"world{world}"] = {
            "forward": result["status"],
            "backward": result["status"],
            "status": result["status"],
        }
    sidecar.write_text(json.dumps({"zero_shard_probe": probe}, indent=2, sort_keys=True))
    assert probe["world2"]["status"] == "passed"
    if torch.cuda.device_count() >= 4:
        assert probe["world4"]["status"] == "passed"


if __name__ == "__main__":
    _child(int(sys.argv[1]), sys.argv[2], sys.argv[3])
