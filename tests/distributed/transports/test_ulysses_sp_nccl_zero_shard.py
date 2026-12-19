# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Opt-in supervised zero-shard NCCL probe.

Skipped locally; passing it is the release gate for CUDA zero-token claims.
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


def _child(world: int, marker_path: str) -> None:
    import torch
    import torch.distributed as dist
    import torch.multiprocessing as mp

    def worker(rank: int, port: int) -> None:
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
        finally:
            dist.destroy_process_group()

    mp.spawn(worker, args=(_free_port(),), nprocs=world, join=True)
    marker = {"ok": True, "ranks": list(range(world)), "world": world}
    Path(marker_path).write_text(json.dumps(marker))


def test_supervised_zero_shard_probe_world2_and_world4(tmp_path):
    import torch
    import torch.distributed as dist

    if (
        torch.version.hip is not None
        or not torch.cuda.is_available()
        or not dist.is_nccl_available()
    ):
        pytest.skip("requires CUDA + NCCL")
    sidecar = tmp_path / "qw4-33-nccl-zero-shard.json"
    statuses = {}
    for world in (2, 4):
        if torch.cuda.device_count() < world:
            statuses[f"world{world}"] = {"status": "skipped_insufficient_gpus"}
            continue
        marker = tmp_path / f"marker_world{world}.json"
        script = (
            "import importlib.util,sys; "
            "spec=importlib.util.spec_from_file_location('zero_probe_mod', sys.argv[1]); "
            "mod=importlib.util.module_from_spec(spec); spec.loader.exec_module(mod); "
            "mod._child(int(sys.argv[2]), sys.argv[3])"
        )
        result = run_supervised_probe(
            [sys.executable, "-c", script, __file__, str(world), str(marker)],
            timeout=300.0,
            marker_path=str(marker),
            env={**os.environ, "QW4_33_RUN_NCCL_ZERO_SHARD_PROBE": "1"},
        )
        statuses[f"world{world}"] = {"status": result["status"], "returncode": result["returncode"]}
    sidecar.write_text(json.dumps({"zero_shard_probe": statuses}, indent=2, sort_keys=True))
    assert statuses["world2"]["status"] == "passed"
    if torch.cuda.device_count() >= 4:
        assert statuses["world4"]["status"] == "passed"
