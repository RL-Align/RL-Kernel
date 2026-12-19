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
        from rl_engine.distributed.algorithms.ulysses_sp import ulysses_seq_to_head_sharded

        for shards in ((2, 2), (1, 3)):
            topo = UlyssesSPTopology(2, rank, shards)
            cpu_inputs = [
                (torch.arange(length * 4 * 3, dtype=torch.float32).reshape(length, 4, 3) + r * 100)
                for r, length in enumerate(shards)
            ]
            x = cpu_inputs[rank].to(device).requires_grad_(True)
            y = ulysses_seq_to_head_sharded(x, topo, transport=transport)
            expected = simulate_seq_to_head_sharded(cpu_inputs, topo, num_heads=4)[rank]
            assert raw_bitwise_equal(y.detach().cpu(), expected)
            total = shards[0] + shards[1]
            cpu_grads = [torch.full((total, 4 // world, 3), float(s + 1)) for s in range(world)]
            y.backward(cpu_grads[rank].to(device))
            expected_grad = simulate_head_to_seq_sharded(cpu_grads, topo, num_heads=4)[rank]
            assert raw_bitwise_equal(x.grad.cpu(), expected_grad)
        topo = UlyssesSPTopology(2, rank, (2, 2))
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
            from rl_engine.reference.attention.cp_attention import (
                DeterministicCPAttentionReferenceOp,
            )

            t = 2
            op = DeterministicCPAttentionReferenceOp(strict_bitwise=True)
            qf = torch.full((1, 16, t, 256), 0.01, device=device)
            kf = torch.full((1, 2, t, 256), 0.02, device=device)
            vf = torch.full((1, 2, t, 256), 0.03, device=device)
            full_out, full_lse = op.forward_with_lse(
                qf, kf, vf, cp_world_size=1, output_dtype=torch.float32
            )
            local_out, local_lse = op.forward_with_lse(
                qf[:, :8].contiguous(),
                kf[:, :1].contiguous(),
                vf[:, :1].contiguous(),
                cp_world_size=1,
                output_dtype=torch.float32,
            )
            out_equal = raw_bitwise_equal(full_out[:, :8].detach().cpu(), local_out.detach().cpu())
            lse_equal = raw_bitwise_equal(full_lse[:, :8].detach().cpu(), local_lse.detach().cpu())
            diagnostic = {
                "status": "passed" if (out_equal and lse_equal) else "failed",
                "scope": "exchange_module_diagnostic_only",
                "output_bitwise_equal": bool(out_equal),
                "lse_bitwise_equal": bool(lse_equal),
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
    payload = json.loads((tmp_path / "qw4-33-nccl-diagnostic.json").read_text())
    assert payload["qsa_cuda_reference_head_slice"]["status"] in {"passed", "failed"}
