#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Multi-rank verification script for Ascend HCCL / Gloo EP transport bindings (Task 25).

Supports ``--backend gloo`` (CPU multi-process) and ``--backend hccl`` (Ascend NPU
multi-process), verifying:
- Variable-count ``all_to_all`` and ``p2p`` exchanges across ``balanced``,
  ``severe_skew``, ``empty_rank``, and ``all_empty`` topologies in fp32/bf16/fp16.
- Async ``EPTransferHandle`` guarded access (``EPTransportUnfinishedAccessError`` before
  ``wait()``), completion event synchronization, and idempotent ``wait()``.
- ``EPBufferPool`` lease reuse and fail-closed ``EPTransportCapacityError`` overflow.
- End-to-end Task 24 EP plan/dispatch/return raw-byte parity against
  ``TorchDistributedEPTransport`` and single-device CPU golden.
"""

from __future__ import annotations

import argparse
import os
import socket
import sys
from datetime import timedelta

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from rl_engine.distributed.algorithms.expert_parallel import (
    EPTopology,
    TorchDistributedEPTransport,
    apply_local_experts,
    build_ep_dispatch_plan,
    dispatch,
    reference_single_device_moe_forward,
    return_and_combine,
)
from rl_engine.distributed.transports.hccl import (
    EPBufferPool,
    EPTransportBufferInUseError,
    EPTransportCapacityError,
    EPTransportMode,
    EPTransportUnfinishedAccessError,
    HCCLEPTransport,
    HCCLEPTransportConfig,
)

_DTYPES: tuple[tuple[str, torch.dtype], ...] = (
    ("fp32", torch.float32),
    ("bf16", torch.bfloat16),
    ("fp16", torch.float16),
)


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _assert_bitwise_equal(actual: torch.Tensor, expected: torch.Tensor, ctx: str) -> None:
    if actual.dtype != expected.dtype or actual.shape != expected.shape:
        raise AssertionError(
            f"Metadata mismatch ({ctx}): actual=({actual.dtype}, {tuple(actual.shape)}) "
            f"vs expected=({expected.dtype}, {tuple(expected.shape)})"
        )
    if actual.numel() == 0:
        return
    if not torch.equal(
        actual.contiguous().view(torch.uint8),
        expected.contiguous().view(torch.uint8),
    ):
        max_diff = (actual.float() - expected.float()).abs().max().item()
        raise AssertionError(f"Raw-byte bitwise mismatch ({ctx}): max_abs_diff={max_diff}")


def _build_count_matrix(scenario: str, world_size: int) -> list[list[int]]:
    if scenario == "balanced":
        return [[(src + dst) % 3 + 1 for dst in range(world_size)] for src in range(world_size)]
    if scenario == "severe_skew":
        return [[4 if dst == 0 else 0 for dst in range(world_size)] for _ in range(world_size)]
    if scenario == "empty_rank":
        return [
            [2 if src == 0 else 0 for dst in range(world_size)] for src in range(world_size)
        ]
    if scenario == "all_empty":
        return [[0 for _ in range(world_size)] for _ in range(world_size)]
    raise ValueError(f"unknown scenario: {scenario}")


def _make_deterministic_payload(
    src_rank: int,
    send_counts: list[int],
    hidden_dim: int,
    dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    total = sum(send_counts)
    if total == 0:
        return torch.empty((0, hidden_dim), dtype=dtype, device=device)
    rows: list[torch.Tensor] = []
    for dst, cnt in enumerate(send_counts):
        for i in range(cnt):
            base = float(src_rank * 100 + dst * 10 + i + 1)
            row = torch.linspace(base, base + 0.75, hidden_dim, dtype=torch.float32)
            rows.append(row.to(dtype=dtype))
    return torch.stack(rows, dim=0).to(device=device).contiguous()


def _expected_recv_payload(
    rank: int,
    matrix: list[list[int]],
    hidden_dim: int,
    dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    world_size = len(matrix)
    chunks: list[torch.Tensor] = []
    for src in range(world_size):
        cnt = matrix[src][rank]
        if cnt == 0:
            continue
        for i in range(cnt):
            base = float(src * 100 + rank * 10 + i + 1)
            row = torch.linspace(base, base + 0.75, hidden_dim, dtype=torch.float32)
            chunks.append(row.to(dtype=dtype))
    if not chunks:
        return torch.empty((0, hidden_dim), dtype=dtype, device=device)
    return torch.stack(chunks, dim=0).to(device=device).contiguous()


def _make_expert_fn(num_experts: int, hidden_dim: int):
    gen = torch.Generator().manual_seed(20261215)
    scales = torch.linspace(0.5, 1.5, num_experts, dtype=torch.float32).unsqueeze(-1)
    bias = torch.randn(num_experts, hidden_dim, generator=gen, dtype=torch.float32) * 0.25

    def expert_fn(global_eid: int, x: torch.Tensor) -> torch.Tensor:
        s = scales[global_eid].to(device=x.device, dtype=torch.float32)
        b = bias[global_eid].to(device=x.device, dtype=torch.float32)
        return (x.to(torch.float32) * s + b).to(dtype=x.dtype)

    return expert_fn


def _worker(
    rank: int,
    world_size: int,
    backend: str,
    port: int,
    modes: list[EPTransportMode],
    max_buffer_bytes: int | None,
) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    if backend == "hccl":
        import torch_npu  # noqa: F401

        torch.npu.set_device(rank)
        device = torch.device("npu", rank)
    else:
        device = torch.device("cpu")

    dist.init_process_group(
        backend=backend,
        rank=rank,
        world_size=world_size,
        timeout=timedelta(seconds=60),
    )
    try:
        hidden_dim = 16
        scenarios = ("balanced", "severe_skew", "empty_rank", "all_empty")

        for mode in modes:
            cfg = HCCLEPTransportConfig(
                mode=mode,
                max_buffer_bytes=max_buffer_bytes,
                max_inflight_ops=4,
                strict=True,
                verify_counts=True,
                use_dedicated_stream=(backend == "hccl"),
            )
            transport = HCCLEPTransport(device=device, config=cfg)

            # 1. Variable-count parity across scenarios and dtypes + async guard checks.
            for scenario in scenarios:
                matrix = _build_count_matrix(scenario, world_size)
                send_counts = matrix[rank]
                recv_counts = [matrix[src][rank] for src in range(world_size)]
                for dtype_name, dtype in _DTYPES:
                    send_buf = _make_deterministic_payload(
                        rank, send_counts, hidden_dim, dtype, device
                    )
                    expected = _expected_recv_payload(rank, matrix, hidden_dim, dtype, device)
                    handle = transport.exchange_async(
                        send_buf,
                        send_counts,
                        recv_counts,
                        tag=f"{mode.value}:{scenario}:{dtype_name}",
                    )
                    try:
                        _ = handle.output
                        raise AssertionError("Expected EPTransportUnfinishedAccessError")
                    except EPTransportUnfinishedAccessError:
                        pass
                    try:
                        handle.release()
                        raise AssertionError("Expected EPTransportBufferInUseError")
                    except EPTransportBufferInUseError:
                        pass
                    out = handle.wait()
                    out_again = handle.wait()
                    if out is not out_again:
                        raise AssertionError("wait() must be idempotent")
                    _assert_bitwise_equal(out, expected, f"{mode.value}/{scenario}/{dtype_name}")
                    handle.release()

            # 2. Buffer pool reuse + capacity overflow negative test.
            row_bytes = hidden_dim * 4
            pool_cap = max(row_bytes * world_size * 4, 512)
            pool = EPBufferPool(device=device, max_bytes=pool_cap)
            bal_matrix = _build_count_matrix("balanced", world_size)
            bal_send = bal_matrix[rank]
            bal_recv = [bal_matrix[src][rank] for src in range(world_size)]
            send_fp32 = _make_deterministic_payload(
                rank, bal_send, hidden_dim, torch.float32, device
            )
            exp_fp32 = _expected_recv_payload(rank, bal_matrix, hidden_dim, torch.float32, device)
            req_bytes = sum(bal_recv) * row_bytes

            lease1 = pool.acquire(req_bytes)
            h_pool = transport.exchange_async(
                send_fp32, bal_send, bal_recv, recv_lease=lease1, tag=f"pool1:{mode.value}"
            )
            out1 = h_pool.wait()
            _assert_bitwise_equal(out1, exp_fp32, f"pool_round1/{mode.value}")
            h_pool.release()

            lease2 = pool.acquire(req_bytes)
            if pool.reused_count < 1:
                raise AssertionError("Expected EPBufferPool to reuse released buffer")
            out2 = transport.exchange(
                send_fp32, bal_send, bal_recv, recv_lease=lease2, tag=f"pool2:{mode.value}"
            )
            _assert_bitwise_equal(out2, exp_fp32, f"pool_round2/{mode.value}")
            lease2.release()

            try:
                _ = pool.acquire(pool_cap + 64)
                raise AssertionError("Expected EPTransportCapacityError on pool overflow")
            except EPTransportCapacityError:
                pass
            pool.close()

            # 3. Task 24 EP plan/dispatch/return parity against TorchDistributedEPTransport.
            num_experts = world_size * 2
            top_k = 2
            topo = EPTopology.contiguous(num_experts, world_size, rank)
            expert_fn = _make_expert_fn(num_experts, hidden_dim)
            ref_transport = TorchDistributedEPTransport(device=device)

            gen = torch.Generator().manual_seed(9000 + rank)
            num_tokens = 4 + rank
            hidden_cpu = torch.randn(num_tokens, hidden_dim, generator=gen, dtype=torch.bfloat16)
            topk_ids_cpu = torch.randint(0, num_experts, (num_tokens, top_k), generator=gen)
            topk_w_cpu = torch.rand(num_tokens, top_k, generator=gen, dtype=torch.float32)
            valid_cpu = torch.ones((num_tokens, top_k), dtype=torch.bool)
            if num_tokens > 0:
                valid_cpu[0, 1] = False

            hidden = hidden_cpu.to(device=device)
            topk_ids = topk_ids_cpu.to(device=device)
            topk_w = topk_w_cpu.to(device=device)
            valid_mask = valid_cpu.to(device=device)

            plan_hccl = build_ep_dispatch_plan(
                topo,
                topk_ids,
                valid_mask=valid_mask,
                hidden_dim=hidden_dim,
                dtype=torch.bfloat16,
                transport=transport,
            )
            disp_hccl = dispatch(plan_hccl, hidden, transport=transport)
            exp_out_hccl = apply_local_experts(disp_hccl, expert_fn)
            comb_hccl = return_and_combine(
                plan_hccl, exp_out_hccl, topk_ids, topk_w, valid_mask, transport=transport
            )

            plan_ref = build_ep_dispatch_plan(
                topo,
                topk_ids,
                valid_mask=valid_mask,
                hidden_dim=hidden_dim,
                dtype=torch.bfloat16,
                transport=ref_transport,
            )
            disp_ref = dispatch(plan_ref, hidden, transport=ref_transport)
            exp_out_ref = apply_local_experts(disp_ref, expert_fn)
            comb_ref = return_and_combine(
                plan_ref, exp_out_ref, topk_ids, topk_w, valid_mask, transport=ref_transport
            )

            golden_cpu = reference_single_device_moe_forward(
                hidden_cpu, topk_ids_cpu, topk_w_cpu, valid_cpu, expert_fn
            )
            _assert_bitwise_equal(comb_hccl, comb_ref, f"task24_vs_ref/{mode.value}")
            _assert_bitwise_equal(comb_hccl.to("cpu"), golden_cpu, f"task24_vs_cpu/{mode.value}")

            st = transport.stats()
            print(
                f"[PASS] rank={rank}/{world_size} backend={backend} mode={mode.value} "
                f"launched={st.transfers_launched} completed={st.transfers_completed} "
                f"bytes_sent={st.bytes_sent} bytes_recv={st.bytes_received} "
                f"peak_buf_bytes={st.peak_active_buffer_bytes} "
                f"total_sync_ms={st.total_sync_ms:.3f} mismatches=0",
                flush=True,
            )
    finally:
        dist.destroy_process_group()


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Verify Ascend HCCL / Gloo EP transport bindings (Task 25)."
    )
    parser.add_argument("--backend", choices=("gloo", "hccl"), default="gloo")
    parser.add_argument("--world-size", type=int, default=2)
    parser.add_argument("--modes", type=str, default="all_to_all,p2p")
    parser.add_argument("--max-buffer-bytes", type=int, default=None)
    args = parser.parse_args()

    modes = [EPTransportMode(m.strip()) for m in args.modes.split(",") if m.strip()]
    if not modes:
        raise ValueError("--modes must specify at least one mode")
    port = _find_free_port()
    mp.spawn(
        _worker,
        args=(args.world_size, args.backend, port, modes, args.max_buffer_bytes),
        nprocs=args.world_size,
        join=True,
    )
    print(
        f"[PASS] verify_ascend_hccl_ep_transport backend={args.backend} "
        f"world_size={args.world_size} modes={[m.value for m in modes]}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
