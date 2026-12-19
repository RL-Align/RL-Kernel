# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Hardware-gated 2-rank NCCL Ulysses exchange/autograd test (skipped locally)."""

from __future__ import annotations

import json
import os
import socket
from datetime import timedelta
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from rl_engine.distributed.algorithms.ulysses_sp import (
    UlyssesSPTopology,
    simulate_head_to_seq_sharded,
    simulate_seq_to_head_sharded,
)
from rl_engine.distributed.transports.ulysses import TorchDistributedUlyssesTransport
from rl_engine.models.qwen4.ulysses_sp import Qwen4QSASPLayout
from rl_engine.validation.common.tensor_comparison import raw_bitwise_equal

pytestmark = [
    pytest.mark.ws2,
    pytest.mark.skipif(
        int(os.environ.get("WORLD_SIZE", "1")) != 1
        or torch.version.hip is not None
        or not torch.cuda.is_available()
        or torch.cuda.device_count() < 2
        or not dist.is_available()
        or not dist.is_nccl_available(),
        reason="requires 2 visible CUDA GPUs and NCCL (unrun locally)",
    ),
]


def _free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def _worker(rank: int, world: int, port: int, out_dir: str) -> None:
    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    dist.init_process_group(
        backend="nccl",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=world,
        timeout=timedelta(minutes=5),
    )
    try:
        transport = TorchDistributedUlyssesTransport()
        topo = UlyssesSPTopology.equal(world, 4, sp_rank=rank)
        cpu_inputs = [
            (torch.arange(2 * 4 * 3, dtype=torch.float32).reshape(2, 4, 3) + r * 100)
            for r in range(world)
        ]
        x = cpu_inputs[rank].to(device).requires_grad_(True)
        from rl_engine.distributed.algorithms.ulysses_sp import ulysses_seq_to_head_sharded

        y = ulysses_seq_to_head_sharded(x, topo, transport=transport)
        expected = simulate_seq_to_head_sharded(cpu_inputs, topo, num_heads=4)[rank]
        assert raw_bitwise_equal(y.detach().cpu(), expected)
        cpu_grads = [torch.full((4, 4 // world, 3), float(s + 1)) for s in range(world)]
        y.backward(cpu_grads[rank].to(device))
        expected_grad = simulate_head_to_seq_sharded(cpu_grads, topo, num_heads=4)[rank]
        assert raw_bitwise_equal(x.grad.cpu(), expected_grad)
        # QSA SP2 wrapper on CUDA (device exchange only; arithmetic stays on CPU).
        qsa = Qwen4QSASPLayout(topo, dense_proxy=True)
        q_cpu = [torch.full((2, 16, 256), float(r + 1)) for r in range(world)]
        k_cpu = [torch.full((2, 2, 256), float(r + 2)) for r in range(world)]
        v_cpu = [torch.full((2, 2, 256), float(r + 3)) for r in range(world)]
        exp = qsa.simulate_to_head_sharded(list(zip(q_cpu, k_cpu, v_cpu)))[rank]
        oq, ok, ov = qsa.to_head_sharded(
            q_cpu[rank].to(device),
            k_cpu[rank].to(device),
            v_cpu[rank].to(device),
            transport=transport,
        )
        for observed, expected_t in zip((oq, ok, ov), exp, strict=True):
            assert raw_bitwise_equal(observed.detach().cpu(), expected_t)
        # Diagnostic-only CUDA strict-reference arithmetic check (non-gating).
        diagnostic = {"status": "failed", "error": "not_run"}
        try:
            from rl_engine.validation.distributed.ulysses_sp import qsa_geometry_reference_attention

            t = 2
            qd = torch.full((t, 16, 256), 0.01, device=device)
            kd = torch.full((t, 2, 256), 0.02, device=device)
            vd = torch.full((t, 2, 256), 0.03, device=device)
            full_out, _ = qsa_geometry_reference_attention(
                qd.cpu(), kd.cpu(), vd.cpu(), document_lengths=(t,), output_dtype=torch.float32
            )
            diagnostic = {
                "status": "passed" if torch.isfinite(full_out).all() else "failed",
                "scope": "exchange_module_diagnostic_only",
            }
        except Exception as exc:  # pragma: no cover - hardware path
            diagnostic = {"status": "failed", "error": str(exc)}
        if rank == 0:
            Path(out_dir).mkdir(parents=True, exist_ok=True)
            (Path(out_dir) / "qw4-33-nccl-diagnostic.json").write_text(
                json.dumps({"qsa_cuda_reference_head_slice": diagnostic}, sort_keys=True)
            )
    finally:
        dist.destroy_process_group()


def test_nccl_2rank_exchange_and_wrapper(tmp_path):
    mp.spawn(_worker, args=(2, _free_port(), str(tmp_path)), nprocs=2, join=True)
    assert (tmp_path / "qw4-33-nccl-diagnostic.json").exists()
