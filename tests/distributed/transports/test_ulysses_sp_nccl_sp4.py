# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Hardware-gated 4-rank NCCL Ulysses exchange/autograd test (skipped locally)."""

from __future__ import annotations

import os
import socket
from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from rl_engine.distributed.algorithms.ulysses_sp import (
    UlyssesSPPreflightError,
    UlyssesSPTopology,
    simulate_head_to_seq_sharded,
    simulate_seq_to_head_sharded,
    ulysses_seq_to_head_sharded,
)
from rl_engine.distributed.transports.ulysses import TorchDistributedUlyssesTransport
from rl_engine.models.qwen4.ulysses_sp import Qwen4GDNSPLayout, Qwen4QSASPLayout
from rl_engine.validation.common.tensor_comparison import raw_bitwise_equal

pytestmark = [
    pytest.mark.ws2,
    pytest.mark.skipif(
        int(os.environ.get("WORLD_SIZE", "1")) != 1
        or torch.version.hip is not None
        or not torch.cuda.is_available()
        or torch.cuda.device_count() < 4
        or not dist.is_available()
        or not dist.is_nccl_available(),
        reason="requires 4 visible CUDA GPUs and NCCL (unrun locally)",
    ),
]


def _free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def _worker(rank: int, port: int) -> None:
    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    dist.init_process_group(
        backend="nccl",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=4,
        timeout=timedelta(minutes=5),
    )
    try:
        transport = TorchDistributedUlyssesTransport()
        shards = (1, 0, 2, 1)
        topo = UlyssesSPTopology(4, rank, shards)
        cpu_inputs = [
            torch.arange(length * 4 * 3, dtype=torch.float32).reshape(length, 4, 3) + r * 100
            for r, length in enumerate(shards)
        ]
        x = cpu_inputs[rank].to(device).requires_grad_(True)
        y = ulysses_seq_to_head_sharded(x, topo, transport=transport)
        expected = simulate_seq_to_head_sharded(cpu_inputs, topo, num_heads=4)[rank]
        assert raw_bitwise_equal(y.detach().cpu(), expected)
        cpu_grads = [torch.full((4, 1, 3), float(s + 1)) for s in range(4)]
        y.backward(cpu_grads[rank].to(device))
        expected_grad = simulate_head_to_seq_sharded(cpu_grads, topo, num_heads=4)[rank]
        assert raw_bitwise_equal(x.grad.cpu(), expected_grad)
        # GDN SP4 wrapper forward (equal shards).
        sp4 = UlyssesSPTopology(4, rank, (1, 1, 1, 1))
        gdn = Qwen4GDNSPLayout(sp4)
        q_cpu = [torch.full((1, 16, 128), float(r + 1)) for r in range(4)]
        k_cpu = [torch.full((1, 16, 128), float(r + 2)) for r in range(4)]
        v_cpu = [torch.full((1, 32, 128), float(r + 3)) for r in range(4)]
        z_cpu = [torch.full((1, 32, 128), float(r + 4)) for r in range(4)]
        a_cpu = [torch.full((1, 32), float(r + 5)) for r in range(4)]
        b_cpu = [torch.full((1, 32), float(r + 6)) for r in range(4)]
        exp = gdn.simulate_to_head_sharded(
            [(q_cpu[r], k_cpu[r], v_cpu[r], z_cpu[r], a_cpu[r], b_cpu[r]) for r in range(4)]
        )[rank]
        outs = gdn.to_head_sharded(
            q_cpu[rank].to(device),
            k_cpu[rank].to(device),
            v_cpu[rank].to(device),
            z_cpu[rank].to(device),
            a_cpu[rank].to(device),
            b_cpu[rank].to(device),
            transport=transport,
        )
        for observed, expected_t in zip(outs, exp, strict=True):
            assert raw_bitwise_equal(observed.detach().cpu(), expected_t)
        # QSA SP4 unsupported negative.
        qsa4 = Qwen4QSASPLayout(sp4, dense_proxy=True)
        try:
            qsa4.to_sequence_sharded(torch.zeros(4, 4, 256, device=device), transport=transport)
        except UlyssesSPPreflightError:
            pass
        else:
            raise AssertionError("QSA SP4 should fail closed")
    finally:
        dist.destroy_process_group()


def test_nccl_4rank_exchange_and_gdn_sp4():
    mp.spawn(_worker, args=(_free_port(),), nprocs=4, join=True)
