# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Opt-in supervised zero-shard NCCL probe (unrun locally).

Passing the world-2/world-4 probe is the release gate for CUDA zero-token claims.
"""

from __future__ import annotations

import json
import os
import socket
import sys
from datetime import timedelta
from pathlib import Path

import pytest

from rl_engine.validation.distributed.ulysses_sp import run_supervised_probe

pytestmark = [
    pytest.mark.ws2,
    pytest.mark.skipif(
        os.environ.get("QW4_33_RUN_NCCL_ZERO_SHARD_PROBE") != "1"
        or int(os.environ.get("WORLD_SIZE", "1")) != 1,
        reason=(
            "opt-in world 2/4 CUDA zero-shard probe; set "
            "QW4_33_RUN_NCCL_ZERO_SHARD_PROBE=1 on target GPUs"
        ),
    ),
]


def _free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def _worker(rank: int, world: int, port: int, rank_dir: str) -> None:
    import torch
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
            simulate_seq_to_head_sharded,
            ulysses_backward_anchor,
            ulysses_seq_to_head_sharded,
        )
        from rl_engine.distributed.transports.ulysses import TorchDistributedUlyssesTransport
        from rl_engine.validation.common.tensor_comparison import raw_bitwise_equal

        shards = (0,) * (world - 1) + (4,)
        topo = UlyssesSPTopology(world, rank, shards)
        transport = TorchDistributedUlyssesTransport()
        cpu_inputs = [
            torch.arange(length * 2 * 3, dtype=torch.float32).reshape(length, 2, 3) + r
            for r, length in enumerate(shards)
        ]
        x = cpu_inputs[rank].to(f"cuda:{rank}").requires_grad_(True)
        y = ulysses_seq_to_head_sharded(x, topo, transport=transport)
        expected = simulate_seq_to_head_sharded(cpu_inputs, topo, num_heads=2)[rank]
        assert raw_bitwise_equal(y.detach().cpu(), expected)
        loss = y.float().sum() * 0.0 + ulysses_backward_anchor(y)
        loss.backward()
        assert x.grad is not None
        assert tuple(x.grad.shape) == tuple(x.shape) and x.grad.dtype == x.dtype
        assert int(torch.count_nonzero(x.grad).item()) == 0
        Path(rank_dir).mkdir(parents=True, exist_ok=True)
        (Path(rank_dir) / f"rank{rank}.json").write_text(
            json.dumps({"ok": True, "rank": rank, "forward": True, "backward": True})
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
            data.get("ok") is True and data.get("forward") is True and data.get("backward") is True
        )
        ranks.append(rank)
    Path(marker_path).write_text(json.dumps({"ok": True, "ranks": ranks, "world": world}))


def test_supervised_zero_shard_probe_world2_and_world4(tmp_path):
    import torch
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
