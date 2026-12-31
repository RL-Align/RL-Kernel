# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Hardware-gated 2-rank NCCL Ulysses exchange/autograd test (skipped locally).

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

_WORLD = 2
_DTYPES = (torch.float32, torch.bfloat16, torch.float16)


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


def _qsa_diagnostic_success_update(*, out_equal: bool, lse_equal: bool, tokens: int):
    """Success-path diagnostic fields; clears the initial not_run error marker."""
    return {
        "status": "passed" if (out_equal and lse_equal) else "failed",
        "error": None,
        "scope": "exchange_module_diagnostic_only",
        "output_bitwise_equal": bool(out_equal),
        "lse_bitwise_equal": bool(lse_equal),
        "tokens": tokens,
        "input_distinct": True,
    }


def test_nccl_diagnostic_success_update_clears_not_run_and_reports_booleans():
    diagnostic: dict[str, object] = {
        "rank": 0,
        "status": "failed",
        "error": "not_run",
        "output_bitwise_equal": False,
        "lse_bitwise_equal": False,
    }
    diagnostic.update(_qsa_diagnostic_success_update(out_equal=False, lse_equal=True, tokens=2))
    assert diagnostic["error"] is None
    assert diagnostic["status"] == "failed"
    assert diagnostic["output_bitwise_equal"] is False
    assert diagnostic["lse_bitwise_equal"] is True
    diagnostic.update(_qsa_diagnostic_success_update(out_equal=True, lse_equal=True, tokens=2))
    assert diagnostic["status"] == "passed"
    assert diagnostic["error"] is None


def test_nccl_2rank_fixture_geometry_and_patterns_cpu_valid():
    topo = UlyssesSPTopology(2, 0, (1, 3))
    for dtype in _DTYPES:
        per_rank = [
            _pattern((length, 4, 3), dtype=dtype, offset=(r + 1) * 0.5)
            for r, length in enumerate((1, 3))
        ]
        assert all(int(torch.count_nonzero(t).item()) > 0 for t in per_rank)
        local = simulate_seq_to_head_sharded(per_rank, topo, num_heads=4)
        for dst in range(2):
            expected = torch.cat(
                [per_rank[src][:, dst * 2 : (dst + 1) * 2, :] for src in range(2)], dim=0
            )
            assert torch.equal(local[dst], expected)
        grads = [_pattern((4, 2, 3), dtype=dtype, offset=(s + 1) * 0.25) for s in range(2)]
        routed = simulate_head_to_seq_sharded(grads, topo, num_heads=4)
        for rank, length in enumerate((1, 3)):
            start = 0 if rank == 0 else 1
            expected = torch.cat([grads[src][start : start + length] for src in range(2)], dim=1)
            assert torch.equal(routed[rank], expected)
    qsa = Qwen4QSASPLayout(UlyssesSPTopology(2, 0, (2, 2)), dense_proxy=True)
    q_inputs = [_pattern((2, 16, 256), offset=(r + 1) * 0.5) for r in range(2)]
    k_inputs = [_pattern((2, 2, 256), offset=(r + 1) * 0.75) for r in range(2)]
    v_inputs = [_pattern((2, 2, 256), offset=(r + 1) * 1.0) for r in range(2)]
    out = qsa.simulate_to_head_sharded(list(zip(q_inputs, k_inputs, v_inputs)))
    assert tuple(out[0][0].shape) == (4, 8, 256)
    gdn = Qwen4GDNSPLayout(UlyssesSPTopology(2, 0, (2, 2)))
    gdn_inputs = [
        (
            _pattern((2, 16, 128), offset=0.5),
            _pattern((2, 16, 128), offset=0.75),
            _pattern((2, 32, 128), offset=1.0),
            _pattern((2, 32, 128), offset=1.25),
            _pattern((2, 32), offset=1.5),
            _pattern((2, 32), offset=1.75),
        )
        for _ in range(2)
    ]
    gdn_out = gdn.simulate_to_head_sharded(gdn_inputs)
    assert tuple(gdn_out[0][4].shape) == (4, 16)


def _run_exchange_case(rank: int, topo: UlyssesSPTopology, device, transport) -> None:
    shards = topo.shard_lengths
    total = topo.total_tokens
    for dtype in _DTYPES:
        for direction in ("seq_to_head", "head_to_seq"):
            if direction == "seq_to_head":
                per_rank = [
                    _pattern((length, 4, 3), dtype=dtype, offset=(r + 1) * 0.5)
                    .to(device)
                    .requires_grad_(True)
                    for r, length in enumerate(shards)
                ]
                x = per_rank[rank]
                y = ulysses_seq_to_head_sharded(x, topo, transport=transport)
                expected = simulate_seq_to_head_sharded(
                    [t.detach().cpu() for t in per_rank], topo, num_heads=4
                )[rank]
                assert raw_bitwise_equal(y.detach().cpu(), expected)
                cpu_grads = [
                    _pattern((total, 2, 3), dtype=dtype, offset=(s + 1) * 0.25)
                    for s in range(_WORLD)
                ]
                y.backward(cpu_grads[rank].to(device))
                expected_grad = simulate_head_to_seq_sharded(cpu_grads, topo, num_heads=4)[rank]
                assert x.grad is not None
                assert raw_bitwise_equal(x.grad.detach().cpu(), expected_grad)
                if shards[rank] > 0:
                    assert int(torch.count_nonzero(x.grad).item()) > 0
            else:
                local_cpu = [
                    _pattern((total, 2, 3), dtype=dtype, offset=(r + 1) * 0.75)
                    for r in range(_WORLD)
                ]
                local_inputs = [t.to(device).requires_grad_(True) for t in local_cpu]
                y = local_inputs[rank]
                back = ulysses_head_to_seq_sharded(y, topo, transport=transport)
                expected = simulate_head_to_seq_sharded(local_cpu, topo, num_heads=4)[rank]
                assert raw_bitwise_equal(back.detach().cpu(), expected)
                cpu_grads = [
                    _pattern((length, 4, 3), dtype=dtype, offset=(s + 1) * 0.125)
                    for s, length in enumerate(shards)
                ]
                back.backward(cpu_grads[rank].to(device))
                expected_grad = simulate_seq_to_head_sharded(cpu_grads, topo, num_heads=4)[rank]
                assert y.grad is not None
                assert raw_bitwise_equal(y.grad.detach().cpu(), expected_grad)


def _worker(rank: int, port: int, out_dir: str) -> None:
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
        for shards in ((2, 2), (1, 3)):
            topo = UlyssesSPTopology(_WORLD, rank, shards)
            _run_exchange_case(rank, topo, device, transport)

        topo2 = UlyssesSPTopology(_WORLD, rank, (2, 2))
        qsa = Qwen4QSASPLayout(topo2, dense_proxy=True)
        for dtype in _DTYPES:
            q_cpu = [_pattern((2, 16, 256), dtype=dtype, offset=(r + 1) * 0.5) for r in range(2)]
            k_cpu = [_pattern((2, 2, 256), dtype=dtype, offset=(r + 1) * 0.75) for r in range(2)]
            v_cpu = [_pattern((2, 2, 256), dtype=dtype, offset=(r + 1) * 1.0) for r in range(2)]
            exp = qsa.simulate_to_head_sharded(list(zip(q_cpu, k_cpu, v_cpu)))[rank]
            q = q_cpu[rank].to(device).requires_grad_(True)
            k = k_cpu[rank].to(device).requires_grad_(True)
            v = v_cpu[rank].to(device).requires_grad_(True)
            oq, ok, ov = qsa.to_head_sharded(q, k, v, transport=transport)
            for observed, expected_t in zip((oq, ok, ov), exp, strict=True):
                assert raw_bitwise_equal(observed.detach().cpu(), expected_t)
            grad_q = [_pattern((4, 8, 256), dtype=dtype, offset=(s + 1) * 0.25) for s in range(2)]
            grad_k = [_pattern((4, 1, 256), dtype=dtype, offset=(s + 1) * 0.5) for s in range(2)]
            grad_v = [_pattern((4, 1, 256), dtype=dtype, offset=(s + 1) * 0.75) for s in range(2)]
            loss = (
                (oq * grad_q[rank].to(device)).sum()
                + (ok * grad_k[rank].to(device)).sum()
                + (ov * grad_v[rank].to(device)).sum()
            )
            loss.backward()
            for name, grad, grad_cpu, num_heads, input_t in (
                ("q", q.grad, grad_q, 16, q),
                ("k", k.grad, grad_k, 2, k),
                ("v", v.grad, grad_v, 2, v),
            ):
                expected_g = simulate_head_to_seq_sharded(grad_cpu, topo2, num_heads=num_heads)[
                    rank
                ]
                assert grad is not None
                assert raw_bitwise_equal(grad.detach().cpu(), expected_g), name
                assert tuple(grad.shape) == tuple(input_t.shape) and grad.dtype == dtype
                assert int(torch.count_nonzero(grad).item()) > 0
            # Inverse QSA wrapper (head-sharded -> sequence-sharded) forward/backward.
            inv_cpu = [_pattern((4, 8, 256), dtype=dtype, offset=(r + 1) * 0.125) for r in range(2)]
            inv_y = inv_cpu[rank].to(device).requires_grad_(True)
            inv_back = qsa.to_sequence_sharded(inv_y, transport=transport)
            expected_inv = simulate_head_to_seq_sharded(inv_cpu, topo2, num_heads=16)[rank]
            assert raw_bitwise_equal(inv_back.detach().cpu(), expected_inv)
            inv_grads = [
                _pattern((2, 16, 256), dtype=dtype, offset=(s + 1) * 0.25) for s in range(2)
            ]
            inv_back.backward(inv_grads[rank].to(device))
            expected_inv_grad = simulate_seq_to_head_sharded(inv_grads, topo2, num_heads=16)[rank]
            assert raw_bitwise_equal(inv_y.grad.detach().cpu(), expected_inv_grad)

        gdn = Qwen4GDNSPLayout(topo2)
        for dtype in _DTYPES:
            g_inputs = [
                [_pattern((2, 16, 128), dtype=dtype, offset=(r + 1) * 0.5) for r in range(2)],
                [_pattern((2, 16, 128), dtype=dtype, offset=(r + 1) * 0.75) for r in range(2)],
                [_pattern((2, 32, 128), dtype=dtype, offset=(r + 1) * 1.0) for r in range(2)],
                [_pattern((2, 32, 128), dtype=dtype, offset=(r + 1) * 1.25) for r in range(2)],
                [_pattern((2, 32), dtype=dtype, offset=(r + 1) * 1.5) for r in range(2)],
                [_pattern((2, 32), dtype=dtype, offset=(r + 1) * 1.75) for r in range(2)],
            ]
            per_rank_cpu = [
                (
                    g_inputs[0][r],
                    g_inputs[1][r],
                    g_inputs[2][r],
                    g_inputs[3][r],
                    g_inputs[4][r],
                    g_inputs[5][r],
                )
                for r in range(2)
            ]
            exp_gdn = gdn.simulate_to_head_sharded(per_rank_cpu)[rank]
            args_r = [g_inputs[i][rank].to(device).requires_grad_(True) for i in range(6)]
            outs = gdn.to_head_sharded(*args_r, transport=transport)
            for idx, (observed, expected_t) in enumerate(zip(outs, exp_gdn, strict=True)):
                assert raw_bitwise_equal(observed.detach().cpu(), expected_t), idx
            role_heads = (16, 16, 32, 32, 32, 32)
            out_shapes = (
                (4, 8, 128),
                (4, 8, 128),
                (4, 16, 128),
                (4, 16, 128),
                (4, 16),
                (4, 16),
            )
            grad_cpu = [
                [
                    _pattern(shape, dtype=dtype, offset=(s + 1) * (0.125 * (role_i + 1)))
                    for s in range(2)
                ]
                for role_i, shape in enumerate(out_shapes)
            ]
            loss = sum((out * grad_cpu[i][rank].to(device)).sum() for i, out in enumerate(outs))
            loss.backward()
            for i, (arg, grads_rank, heads, shape) in enumerate(
                zip(args_r, grad_cpu, role_heads, out_shapes, strict=True)
            ):
                wire_grads = [g.unsqueeze(-1) if len(shape) == 2 else g for g in grads_rank]
                expected_g = simulate_head_to_seq_sharded(wire_grads, topo2, num_heads=heads)[rank]
                if len(shape) == 2:
                    expected_g = expected_g.squeeze(-1)
                assert arg.grad is not None
                assert raw_bitwise_equal(arg.grad.detach().cpu(), expected_g), i
                assert tuple(arg.grad.shape) == tuple(arg.shape) and arg.grad.dtype == dtype
                assert int(torch.count_nonzero(arg.grad).item()) > 0
            # Inverse GDN wrapper forward/backward.
            inv_cpu = [
                _pattern((4, 16, 128), dtype=dtype, offset=(r + 1) * 0.125) for r in range(2)
            ]
            inv_y = inv_cpu[rank].to(device).requires_grad_(True)
            inv_back = gdn.to_sequence_sharded(inv_y, transport=transport)
            expected_inv = simulate_head_to_seq_sharded(inv_cpu, topo2, num_heads=32)[rank]
            assert raw_bitwise_equal(inv_back.detach().cpu(), expected_inv)
            inv_grads = [
                _pattern((2, 32, 128), dtype=dtype, offset=(s + 1) * 0.25) for s in range(2)
            ]
            inv_back.backward(inv_grads[rank].to(device))
            expected_inv_grad = simulate_seq_to_head_sharded(inv_grads, topo2, num_heads=32)[rank]
            assert raw_bitwise_equal(inv_y.grad.detach().cpu(), expected_inv_grad)
        # Non-default subgroup (group-local rank convention).
        subgroup = dist.new_group(ranks=[0, 1])
        sub_transport = TorchDistributedUlyssesTransport(group=subgroup)
        assert sub_transport.rank == rank and sub_transport.world_size == _WORLD
        sub_topo = UlyssesSPTopology(_WORLD, rank, (1, 3))
        sub_cpu = [
            _pattern((length, 4, 3), offset=(r + 1) * 0.5) for r, length in enumerate((1, 3))
        ]
        x_sub = sub_cpu[rank].to(device).requires_grad_(True)
        out_sub = ulysses_seq_to_head_sharded(x_sub, sub_topo, transport=sub_transport)
        expected_sub = simulate_seq_to_head_sharded(sub_cpu, sub_topo, num_heads=4)[rank]
        assert raw_bitwise_equal(out_sub.detach().cpu(), expected_sub)
        sub_grads = [_pattern((4, 2, 3), offset=(s + 1) * 0.25) for s in range(2)]
        out_sub.backward(sub_grads[rank].to(device))
        expected_sub_grad = simulate_head_to_seq_sharded(sub_grads, sub_topo, num_heads=4)[rank]
        assert raw_bitwise_equal(x_sub.grad.detach().cpu(), expected_sub_grad)

        # Diagnostic-only CUDA strict-reference arithmetic head-slice check
        # (non-gating). Inputs are distinguishable per rank/head/token.
        diagnostic: dict[str, object] = {
            "rank": rank,
            "status": "failed",
            "error": "not_run",
            "q_head_range": [rank * 8, (rank + 1) * 8],
            "kv_head_range": [rank, rank + 1],
            "output_bitwise_equal": False,
            "lse_bitwise_equal": False,
        }
        try:
            from rl_engine.reference.attention.cp_attention import (
                DeterministicCPAttentionReferenceOp,
            )

            t = 2
            op = DeterministicCPAttentionReferenceOp(strict_bitwise=True)
            qf = _pattern((1, 16, t, 256), offset=(rank + 1) * 0.01).to(device)
            kf = _pattern((1, 2, t, 256), offset=(rank + 1) * 0.02).to(device)
            vf = _pattern((1, 2, t, 256), offset=(rank + 1) * 0.03).to(device)
            q_start = rank * 8
            kv_start = rank
            full_out, full_lse = op.forward_with_lse(
                qf, kf, vf, cp_world_size=1, output_dtype=torch.float32
            )
            local_out, local_lse = op.forward_with_lse(
                qf[:, q_start : q_start + 8].contiguous(),
                kf[:, kv_start : kv_start + 1].contiguous(),
                vf[:, kv_start : kv_start + 1].contiguous(),
                cp_world_size=1,
                output_dtype=torch.float32,
            )
            out_equal = raw_bitwise_equal(
                full_out[:, q_start : q_start + 8].detach().cpu(), local_out.detach().cpu()
            )
            lse_equal = raw_bitwise_equal(
                full_lse[:, q_start : q_start + 8].detach().cpu(), local_lse.detach().cpu()
            )
            diagnostic.update(
                _qsa_diagnostic_success_update(out_equal=out_equal, lse_equal=lse_equal, tokens=t)
            )
        except Exception as exc:  # pragma: no cover - hardware path
            diagnostic["error"] = str(exc)
        gathered = [None] * _WORLD
        dist.all_gather_object(gathered, diagnostic)
        if rank == 0:
            Path(out_dir).mkdir(parents=True, exist_ok=True)
            ranks = {f"r{r}": item for r, item in enumerate(gathered)}
            status = (
                "passed" if all(item.get("status") == "passed" for item in gathered) else "failed"
            )
            (Path(out_dir) / "qw4-33-nccl-diagnostic.json").write_text(
                json.dumps(
                    {
                        "qsa_cuda_reference_head_slice": {
                            "status": status,
                            "scope": "exchange_module_diagnostic_only",
                            "ranks": ranks,
                        }
                    },
                    sort_keys=True,
                )
            )
    finally:
        dist.destroy_process_group()


def _child(port: int, marker_path: str, out_dir: str) -> None:
    import torch.multiprocessing as mp

    mp.spawn(_worker, args=(port, out_dir), nprocs=_WORLD, join=True)
    Path(marker_path).write_text(
        json.dumps({"ok": True, "world": _WORLD, "ranks": list(range(_WORLD))})
    )


@pytest.mark.skipif(
    int(os.environ.get("WORLD_SIZE", "1")) != 1
    or torch.version.hip is not None
    or not torch.cuda.is_available()
    or torch.cuda.device_count() < 2
    or not torch.distributed.is_available()
    or not torch.distributed.is_nccl_available(),
    reason="requires 2 visible CUDA GPUs and NCCL (unrun locally)",
)
def test_nccl_2rank_exchange_and_wrapper(tmp_path):
    marker = tmp_path / "marker_world2.json"
    out_dir = tmp_path / "out"
    result = run_supervised_probe(
        [
            sys.executable,
            str(Path(__file__).resolve()),
            str(_free_port()),
            str(marker),
            str(out_dir),
        ],
        timeout=600.0,
        marker_path=str(marker),
    )
    assert result["status"] == "passed", result
    payload = json.loads((out_dir / "qw4-33-nccl-diagnostic.json").read_text())
    diagnostic = payload["qsa_cuda_reference_head_slice"]
    assert diagnostic["scope"] == "exchange_module_diagnostic_only"
    assert diagnostic["status"] in {"passed", "failed"}
    assert set(diagnostic["ranks"]) == {"r0", "r1"}
    assert all(
        isinstance(entry.get("output_bitwise_equal"), bool)
        and isinstance(entry.get("lse_bitwise_equal"), bool)
        for entry in diagnostic["ranks"].values()
    )


if __name__ == "__main__":
    _child(int(sys.argv[1]), sys.argv[2], sys.argv[3])
