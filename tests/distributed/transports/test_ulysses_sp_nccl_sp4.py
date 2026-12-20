# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Hardware-gated 4-rank NCCL Ulysses exchange/autograd test (skipped locally).

The hardware path is launched through the bounded parent supervisor
(``run_supervised_probe``) so a collective/preflight hang cannot hang the job.
A CPU-only fixture-validity test runs without GPUs.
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

from rl_engine.distributed.algorithms.ulysses_sp import (
    UlyssesSPError,
    UlyssesSPPreflightError,
    UlyssesSPTopology,
    simulate_head_to_seq_sharded,
    simulate_seq_to_head_sharded,
    ulysses_head_to_seq_sharded,
    ulysses_seq_to_head_sharded,
)
from rl_engine.models.qwen4.ulysses_sp import Qwen4GDNSPLayout, Qwen4QSASPLayout
from rl_engine.validation.common.tensor_comparison import raw_bitwise_equal
from rl_engine.validation.distributed.ulysses_sp import run_supervised_probe

pytestmark = [pytest.mark.ws2]

_WORLD = 4
_DTYPES = (torch.float32, torch.bfloat16, torch.float16)
_SHARDS = (1, 2, 1, 1)


def _pattern(shape, *, dtype=torch.float32, offset=0.0) -> torch.Tensor:
    numel = 1
    for dim in shape:
        numel *= dim
    base = ((torch.arange(numel, dtype=torch.float32) % 23) - 11.0) * 0.125
    return (base.reshape(*shape) + float(offset)).to(dtype).contiguous()


def _free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def test_nccl_4rank_fixture_geometry_and_patterns_cpu_valid():
    total = sum(_SHARDS)
    topo = UlyssesSPTopology(_WORLD, 0, _SHARDS)
    for dtype in _DTYPES:
        per_rank = [
            _pattern((length, 4, 3), dtype=dtype, offset=(r + 1) * 0.5)
            for r, length in enumerate(_SHARDS)
        ]
        local = simulate_seq_to_head_sharded(per_rank, topo, num_heads=4)
        for dst in range(_WORLD):
            assert tuple(local[dst].shape) == (total, 1, 3)
            expected = torch.cat(
                [per_rank[src][:, dst : dst + 1, :] for src in range(_WORLD)], dim=0
            )
            assert torch.equal(local[dst], expected)
        grads = [_pattern((total, 1, 3), dtype=dtype, offset=(s + 1) * 0.25) for s in range(_WORLD)]
        routed = simulate_head_to_seq_sharded(grads, topo, num_heads=4)
        starts = (0, 1, 3, 4)
        for rank, (start, length) in enumerate(zip(starts, _SHARDS)):
            expected = torch.cat(
                [grads[src][start : start + length] for src in range(_WORLD)], dim=1
            )
            assert torch.equal(routed[rank], expected)
    sp4 = UlyssesSPTopology(_WORLD, 0, (1, 1, 1, 1))
    gdn = Qwen4GDNSPLayout(sp4)
    gdn_inputs = [
        (
            _pattern((1, 16, 128), offset=0.5),
            _pattern((1, 16, 128), offset=0.75),
            _pattern((1, 32, 128), offset=1.0),
            _pattern((1, 32, 128), offset=1.25),
            _pattern((1, 32), offset=1.5),
            _pattern((1, 32), offset=1.75),
        )
        for _ in range(4)
    ]
    gdn_out = gdn.simulate_to_head_sharded(gdn_inputs)
    assert tuple(gdn_out[0][0].shape) == (4, 4, 128)
    assert tuple(gdn_out[0][2].shape) == (4, 8, 128)
    assert tuple(gdn_out[0][4].shape) == (4, 8)
    qsa4 = Qwen4QSASPLayout(sp4, dense_proxy=True)
    with pytest.raises(UlyssesSPError):
        qsa4.require_supported()


def _worker(rank: int, port: int) -> None:
    import torch.distributed as dist

    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    dist.init_process_group(
        backend="nccl",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=_WORLD,
        timeout=timedelta(minutes=5),
    )
    try:
        from rl_engine.distributed.transports.ulysses import TorchDistributedUlyssesTransport

        transport = TorchDistributedUlyssesTransport()
        topo = UlyssesSPTopology(_WORLD, rank, _SHARDS)
        total = sum(_SHARDS)
        for dtype in _DTYPES:
            for direction in ("seq_to_head", "head_to_seq"):
                if direction == "seq_to_head":
                    cpu_inputs = [
                        _pattern((length, 4, 3), dtype=dtype, offset=(r + 1) * 0.5)
                        for r, length in enumerate(_SHARDS)
                    ]
                    x = cpu_inputs[rank].to(device).requires_grad_(True)
                    y = ulysses_seq_to_head_sharded(x, topo, transport=transport)
                    expected = simulate_seq_to_head_sharded(cpu_inputs, topo, num_heads=4)[rank]
                    assert raw_bitwise_equal(y.detach().cpu(), expected)
                    cpu_grads = [
                        _pattern((total, 1, 3), dtype=dtype, offset=(s + 1) * 0.25)
                        for s in range(_WORLD)
                    ]
                    y.backward(cpu_grads[rank].to(device))
                    expected_grad = simulate_head_to_seq_sharded(cpu_grads, topo, num_heads=4)[rank]
                    assert raw_bitwise_equal(x.grad.detach().cpu(), expected_grad)
                    if _SHARDS[rank] > 0:
                        assert int(torch.count_nonzero(x.grad).item()) > 0
                else:
                    cpu_local = [
                        _pattern((total, 1, 3), dtype=dtype, offset=(r + 1) * 0.75)
                        for r in range(_WORLD)
                    ]
                    y = cpu_local[rank].to(device).requires_grad_(True)
                    back = ulysses_head_to_seq_sharded(y, topo, transport=transport)
                    expected = simulate_head_to_seq_sharded(cpu_local, topo, num_heads=4)[rank]
                    assert raw_bitwise_equal(back.detach().cpu(), expected)
                    cpu_grads = [
                        _pattern((length, 4, 3), dtype=dtype, offset=(s + 1) * 0.125)
                        for s, length in enumerate(_SHARDS)
                    ]
                    back.backward(cpu_grads[rank].to(device))
                    expected_grad = simulate_seq_to_head_sharded(cpu_grads, topo, num_heads=4)[rank]
                    assert raw_bitwise_equal(y.grad.detach().cpu(), expected_grad)
        # GDN SP4 wrapper forward/backward with full role gradients.
        sp4 = UlyssesSPTopology(_WORLD, rank, (1, 1, 1, 1))
        gdn = Qwen4GDNSPLayout(sp4)
        for dtype in _DTYPES:
            q_cpu = [_pattern((1, 16, 128), dtype=dtype, offset=(r + 1) * 0.5) for r in range(4)]
            k_cpu = [_pattern((1, 16, 128), dtype=dtype, offset=(r + 1) * 0.75) for r in range(4)]
            v_cpu = [_pattern((1, 32, 128), dtype=dtype, offset=(r + 1) * 1.0) for r in range(4)]
            z_cpu = [_pattern((1, 32, 128), dtype=dtype, offset=(r + 1) * 1.25) for r in range(4)]
            a_cpu = [_pattern((1, 32), dtype=dtype, offset=(r + 1) * 1.5) for r in range(4)]
            b_cpu = [_pattern((1, 32), dtype=dtype, offset=(r + 1) * 1.75) for r in range(4)]
            per_rank_cpu = [
                (q_cpu[r], k_cpu[r], v_cpu[r], z_cpu[r], a_cpu[r], b_cpu[r]) for r in range(4)
            ]
            exp = gdn.simulate_to_head_sharded(per_rank_cpu)[rank]
            args_r = [
                q_cpu[rank].to(device).requires_grad_(True),
                k_cpu[rank].to(device).requires_grad_(True),
                v_cpu[rank].to(device).requires_grad_(True),
                z_cpu[rank].to(device).requires_grad_(True),
                a_cpu[rank].to(device).requires_grad_(True),
                b_cpu[rank].to(device).requires_grad_(True),
            ]
            outs = gdn.to_head_sharded(*args_r, transport=transport)
            for idx, (observed, expected_t) in enumerate(zip(outs, exp, strict=True)):
                assert raw_bitwise_equal(observed.detach().cpu(), expected_t), idx
            role_heads = (16, 16, 32, 32, 32, 32)
            out_shapes = (
                (4, 4, 128),
                (4, 4, 128),
                (4, 8, 128),
                (4, 8, 128),
                (4, 8),
                (4, 8),
            )
            grad_cpu = [
                [
                    _pattern(shape, dtype=dtype, offset=(s + 1) * (0.125 * (role_i + 1)))
                    for s in range(4)
                ]
                for role_i, shape in enumerate(out_shapes)
            ]
            loss = sum((out * grad_cpu[i][rank].to(device)).sum() for i, out in enumerate(outs))
            loss.backward()
            for i, (arg, grads_rank, heads, shape) in enumerate(
                zip(args_r, grad_cpu, role_heads, out_shapes, strict=True)
            ):
                wire_grads = [g.unsqueeze(-1) if len(shape) == 2 else g for g in grads_rank]
                expected_g = simulate_head_to_seq_sharded(wire_grads, sp4, num_heads=heads)[rank]
                if len(shape) == 2:
                    expected_g = expected_g.squeeze(-1)
                assert arg.grad is not None
                assert raw_bitwise_equal(arg.grad.detach().cpu(), expected_g), i
                assert tuple(arg.grad.shape) == tuple(arg.shape) and arg.grad.dtype == dtype
                assert int(torch.count_nonzero(arg.grad).item()) > 0
            # Inverse GDN wrapper forward/backward.
            inv_cpu = [_pattern((4, 8, 128), dtype=dtype, offset=(r + 1) * 0.125) for r in range(4)]
            inv_y = inv_cpu[rank].to(device).requires_grad_(True)
            inv_back = gdn.to_sequence_sharded(inv_y, transport=transport)
            expected_inv = simulate_head_to_seq_sharded(inv_cpu, sp4, num_heads=32)[rank]
            assert raw_bitwise_equal(inv_back.detach().cpu(), expected_inv)
            inv_grads = [
                _pattern((1, 32, 128), dtype=dtype, offset=(s + 1) * 0.25) for s in range(4)
            ]
            inv_back.backward(inv_grads[rank].to(device))
            expected_inv_grad = simulate_seq_to_head_sharded(inv_grads, sp4, num_heads=32)[rank]
            assert raw_bitwise_equal(inv_y.grad.detach().cpu(), expected_inv_grad)
        # Non-default 2-rank subgroups with group-local rank convention.
        sub01 = dist.new_group(ranks=[0, 1])
        sub23 = dist.new_group(ranks=[2, 3])
        sub = sub01 if rank < 2 else sub23
        sub_transport = TorchDistributedUlyssesTransport(group=sub)
        local_rank = dist.get_rank(sub)
        assert sub_transport.rank == local_rank and sub_transport.world_size == 2
        sub_topo = UlyssesSPTopology(2, local_rank, (1, 3))
        sub_cpu = [
            _pattern((length, 4, 3), offset=(r + 1) * 0.5) for r, length in enumerate((1, 3))
        ]
        x_sub = sub_cpu[local_rank].to(device).requires_grad_(True)
        out_sub = ulysses_seq_to_head_sharded(x_sub, sub_topo, transport=sub_transport)
        expected_sub = simulate_seq_to_head_sharded(sub_cpu, sub_topo, num_heads=4)[local_rank]
        assert raw_bitwise_equal(out_sub.detach().cpu(), expected_sub)
        sub_grads = [_pattern((4, 2, 3), offset=(s + 1) * 0.25) for s in range(2)]
        out_sub.backward(sub_grads[local_rank].to(device))
        expected_sub_grad = simulate_head_to_seq_sharded(sub_grads, sub_topo, num_heads=4)[
            local_rank
        ]
        assert raw_bitwise_equal(x_sub.grad.detach().cpu(), expected_sub_grad)
        # QSA SP4 unsupported geometry fails closed on all ranks (NCCL preflight).
        qsa4 = Qwen4QSASPLayout(sp4, dense_proxy=True)
        try:
            qsa4.to_sequence_sharded(
                torch.zeros(4, 4, 256, dtype=torch.float32, device=device),
                transport=transport,
            )
        except UlyssesSPPreflightError:
            pass
        else:
            raise AssertionError("QSA SP4 should fail closed")
    finally:
        dist.destroy_process_group()


def _child(port: int, marker_path: str) -> None:
    import torch.multiprocessing as mp

    mp.spawn(_worker, args=(port,), nprocs=_WORLD, join=True)
    Path(marker_path).write_text(
        json.dumps({"ok": True, "world": _WORLD, "ranks": list(range(_WORLD))})
    )


@pytest.mark.skipif(
    int(os.environ.get("WORLD_SIZE", "1")) != 1
    or torch.version.hip is not None
    or not torch.cuda.is_available()
    or torch.cuda.device_count() < 4
    or not torch.distributed.is_available()
    or not torch.distributed.is_nccl_available(),
    reason="requires 4 visible CUDA GPUs and NCCL (unrun locally)",
)
def test_nccl_4rank_exchange_and_gdn_sp4(tmp_path):
    marker = tmp_path / "marker_world4.json"
    result = run_supervised_probe(
        [
            sys.executable,
            str(Path(__file__).resolve()),
            str(_free_port()),
            str(marker),
        ],
        timeout=900.0,
        marker_path=str(marker),
    )
    assert result["status"] == "passed", result


if __name__ == "__main__":
    _child(int(sys.argv[1]), sys.argv[2])
