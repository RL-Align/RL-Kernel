# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Unit, multi-rank Gloo, and torch_npu-gated 2-NPU HCCL tests for Task 25 EP transport."""

from __future__ import annotations

import concurrent.futures
import contextlib
import gc
import os
import socket
import threading
import time
import weakref
from dataclasses import FrozenInstanceError
from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

import rl_engine.distributed.transports.hccl as hccl_mod
from rl_engine.distributed.algorithms.expert_parallel import (
    EPTopology,
    EPTransport,
    TorchDistributedEPTransport,
    apply_local_experts,
    build_ep_dispatch_plan,
    dispatch,
    reference_single_device_moe_forward,
    return_and_combine,
)
from rl_engine.distributed.transports.hccl import (
    EPBufferLease,
    EPBufferLeaseState,
    EPBufferPool,
    EPTransferHandle,
    EPTransportBufferInUseError,
    EPTransportCapacityError,
    EPTransportError,
    EPTransportMismatchError,
    EPTransportMode,
    EPTransportUnfinishedAccessError,
    HCCLEPTransport,
    HCCLEPTransportConfig,
)

_EXTERNAL_WORLD_SIZE = int(os.environ.get("WORLD_SIZE", "1"))


def _has_two_npus() -> bool:
    try:
        import torch_npu  # noqa: F401

        return hasattr(torch, "npu") and int(torch.npu.device_count()) >= 2
    except Exception:
        return False


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _assert_bitwise_equal(actual: torch.Tensor, expected: torch.Tensor) -> None:
    assert actual.dtype == expected.dtype
    assert actual.shape == expected.shape
    if actual.numel() == 0:
        return
    assert torch.equal(
        actual.contiguous().view(torch.uint8),
        expected.contiguous().view(torch.uint8),
    )


def _count_matrix(scenario: str, world_size: int) -> list[list[int]]:
    if scenario == "balanced":
        return [[(s + d) % 3 + 1 for d in range(world_size)] for s in range(world_size)]
    if scenario == "severe_skew":
        return [[5 if d == 0 else 0 for d in range(world_size)] for _ in range(world_size)]
    if scenario == "empty_rank":
        return [[2 if s == 0 else 0 for d in range(world_size)] for s in range(world_size)]
    if scenario == "one_way_only":
        return [
            [3 if (s == 0 and d == world_size - 1) else 0 for d in range(world_size)]
            for s in range(world_size)
        ]
    if scenario == "all_empty":
        return [[0 for _ in range(world_size)] for _ in range(world_size)]
    raise ValueError(f"unknown scenario: {scenario}")


def _make_payload(
    src: int,
    send_counts: list[int],
    trailing: tuple[int, ...],
    dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    total = sum(send_counts)
    if total == 0:
        return torch.empty((0, *trailing), dtype=dtype, device=device)
    width = 1
    for d in trailing:
        width *= d
    rows: list[torch.Tensor] = []
    for dst, cnt in enumerate(send_counts):
        for i in range(cnt):
            base = src * 1000 + dst * 50 + i + 1
            if dtype == torch.int64:
                row = torch.arange(base, base + width, dtype=torch.int64)
            else:
                row = torch.linspace(float(base), float(base) + 0.5, width, dtype=torch.float32)
                row = row.to(dtype=dtype)
            rows.append(row.reshape(trailing))
    return torch.stack(rows, dim=0).to(device=device).contiguous()


def _expected_payload(
    rank: int,
    matrix: list[list[int]],
    trailing: tuple[int, ...],
    dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    width = 1
    for d in trailing:
        width *= d
    rows: list[torch.Tensor] = []
    for src, row_counts in enumerate(matrix):
        cnt = row_counts[rank]
        for i in range(cnt):
            base = src * 1000 + rank * 50 + i + 1
            if dtype == torch.int64:
                row = torch.arange(base, base + width, dtype=torch.int64)
            else:
                row = torch.linspace(float(base), float(base) + 0.5, width, dtype=torch.float32)
                row = row.to(dtype=dtype)
            rows.append(row.reshape(trailing))
    if not rows:
        return torch.empty((0, *trailing), dtype=dtype, device=device)
    return torch.stack(rows, dim=0).to(device=device).contiguous()


def _make_expert_fn(num_experts: int, hidden_dim: int, seed: int = 20261215):
    gen = torch.Generator().manual_seed(seed)
    scales = torch.linspace(0.6, 1.4, num_experts, dtype=torch.float32).unsqueeze(-1)
    bias = torch.randn(num_experts, hidden_dim, generator=gen, dtype=torch.float32) * 0.2

    def expert_fn(global_eid: int, x: torch.Tensor) -> torch.Tensor:
        s = scales[global_eid].to(device=x.device, dtype=torch.float32)
        b = bias[global_eid].to(device=x.device, dtype=torch.float32)
        return (x.to(torch.float32) * s + b).to(dtype=x.dtype)

    return expert_fn


# ---------------------------------------------------------------------------
# 1. Config & BufferPool Unit Tests
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_config_validation_and_immutability() -> None:
    cfg = HCCLEPTransportConfig(mode="p2p", max_buffer_bytes=1024, max_inflight_ops=4)
    assert cfg.mode is EPTransportMode.P2P
    assert cfg.strict is True
    assert cfg.verify_counts is True
    with pytest.raises(FrozenInstanceError):
        cfg.strict = False  # type: ignore[misc]

    with pytest.raises(EPTransportError):
        HCCLEPTransportConfig(mode="invalid_mode")  # type: ignore[arg-type]
    with pytest.raises(EPTransportCapacityError):
        HCCLEPTransportConfig(max_buffer_bytes=0)
    with pytest.raises(EPTransportCapacityError):
        HCCLEPTransportConfig(max_buffer_bytes=-16)
    with pytest.raises(EPTransportCapacityError):
        HCCLEPTransportConfig(max_buffer_bytes=True)  # type: ignore[arg-type]
    with pytest.raises(EPTransportCapacityError):
        HCCLEPTransportConfig(max_inflight_ops=0)
    with pytest.raises(EPTransportError):
        HCCLEPTransportConfig(strict=True, verify_counts=False)
    with pytest.raises(EPTransportError):
        HCCLEPTransportConfig(accounting_history_limit=0)


@pytest.mark.unit
def test_buffer_pool_lifecycle_capacity_and_reuse() -> None:
    with pytest.raises(EPTransportCapacityError):
        EPBufferPool(device="cpu", max_bytes=0)
    with pytest.raises(EPTransportCapacityError):
        EPBufferPool(device="cpu", max_bytes=True)  # type: ignore[arg-type]

    pool = EPBufferPool(device="cpu", max_bytes=256)
    l1 = pool.acquire(128)
    assert l1.state is EPBufferLeaseState.FREE
    assert pool.active_bytes == 128
    assert pool.allocated_count == 1
    assert pool.reused_count == 0

    l2 = pool.acquire(128)
    assert pool.active_bytes == 256
    assert pool.peak_active_bytes == 256

    with pytest.raises(EPTransportCapacityError):
        pool.acquire(1)

    # Simulate in-flight state: releasing or viewing while in-flight must fail closed.
    view = l1.view_as((32,), torch.float32)
    l1._bind_in_flight(EPBufferLeaseState.IN_FLIGHT_RECV, transfer_id=7, view=view)
    with pytest.raises(EPTransportBufferInUseError):
        l1.release()
    with pytest.raises(EPTransportUnfinishedAccessError):
        _ = l1.tensor
    with pytest.raises(EPTransportBufferInUseError):
        pool.close()

    l1._mark_ready()
    assert l1.state is EPBufferLeaseState.READY
    assert l1.tensor is view
    l1.release()
    assert l1.state is EPBufferLeaseState.RELEASED
    assert pool.active_bytes == 128
    assert pool.cached_bytes == 128
    with pytest.raises(EPTransportBufferInUseError):
        _ = l1.tensor

    # Re-acquiring 64 bytes reuses the 128-byte cached block.
    l3 = pool.acquire(64)
    assert pool.reused_count == 1
    assert l3.capacity_bytes == 128
    l2.release()
    l3.release()
    pool.close()
    assert pool.active_bytes == 0
    assert pool.cached_bytes == 0


# ---------------------------------------------------------------------------
# 2. World Size = 1 Local Semantics & Telemetry
# ---------------------------------------------------------------------------


def _worker_world_size_1(rank: int, port: int) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group("gloo", rank=rank, world_size=1, timeout=timedelta(seconds=20))
    try:
        cfg = HCCLEPTransportConfig(
            mode=EPTransportMode.ALL_TO_ALL,
            max_inflight_ops=2,
            accounting_history_limit=3,
        )
        transport = HCCLEPTransport(device="cpu", config=cfg)
        assert isinstance(transport, EPTransport)

        for mode in (EPTransportMode.ALL_TO_ALL, EPTransportMode.P2P):
            src = torch.arange(24, dtype=torch.float32).reshape(3, 2, 4)
            h = transport.exchange_async(src, [3], [3], mode=mode, tag="ws1")
            with pytest.raises(EPTransportUnfinishedAccessError):
                _ = h.output
            with pytest.raises(EPTransportBufferInUseError):
                h.release()
            out = h.wait()
            assert h.wait() is out
            _assert_bitwise_equal(out, src)
            h.release()

            # Empty world_size=1 transfer
            empty = torch.empty((0, 4), dtype=torch.bfloat16)
            out_empty = transport.exchange(empty, [0], [0], mode=mode)
            _assert_bitwise_equal(out_empty, empty)

            # Count mismatch on world_size=1 fails closed
            with pytest.raises(EPTransportMismatchError):
                transport.exchange(src, [3], [2], mode=mode)

        # Bounded history deque check
        assert len(transport.recent_transfers()) == 3
        st = transport.stats()
        assert st.transfers_launched == 4
        assert st.transfers_completed == 4
        assert st.transfers_failed == 2
        assert st.active_inflight_ops == 0
        assert st.active_buffer_bytes == 0
    finally:
        dist.destroy_process_group()


@pytest.mark.unit
@pytest.mark.skipif(_EXTERNAL_WORLD_SIZE > 1, reason="Self-spawns 1-rank Gloo process")
def test_world_size_1_and_bounded_telemetry() -> None:
    port = _find_free_port()
    mp.spawn(_worker_world_size_1, args=(port,), nprocs=1, join=True)


# ---------------------------------------------------------------------------
# 3. Variable-Count Parity (world_size 2 and 4, all_to_all and p2p)
# ---------------------------------------------------------------------------


def _worker_parity(rank: int, world_size: int, port: int) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group(
        "gloo", rank=rank, world_size=world_size, timeout=timedelta(seconds=30)
    )
    try:
        transport = HCCLEPTransport(
            device="cpu",
            config=HCCLEPTransportConfig(max_inflight_ops=4),
        )
        scenarios = ("balanced", "severe_skew", "empty_rank", "one_way_only", "all_empty")
        dtypes = (torch.float32, torch.bfloat16, torch.float16, torch.int64)
        shapes = ((8,), (4, 8), ())

        for mode in (EPTransportMode.ALL_TO_ALL, EPTransportMode.P2P):
            for scenario in scenarios:
                mat = _count_matrix(scenario, world_size)
                s_cnt = mat[rank]
                r_cnt = [mat[s][rank] for s in range(world_size)]
                for dtype in dtypes:
                    for trailing in shapes:
                        if dtype == torch.int64 and trailing == (4, 8):
                            continue
                        send_buf = _make_payload(rank, s_cnt, trailing, dtype, torch.device("cpu"))
                        expected = _expected_payload(
                            rank, mat, trailing, dtype, torch.device("cpu")
                        )
                        out = transport.exchange(
                            send_buf,
                            s_cnt,
                            r_cnt,
                            mode=mode,
                            tag=f"{mode.value}:{scenario}:{dtype}:{trailing}",
                        )
                        _assert_bitwise_equal(out, expected)
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("world_size", [2, 4])
@pytest.mark.skipif(_EXTERNAL_WORLD_SIZE > 1, reason="Self-spawns multi-rank Gloo processes")
def test_variable_count_parity_gloo(world_size: int) -> None:
    port = _find_free_port()
    mp.spawn(_worker_parity, args=(world_size, port), nprocs=world_size, join=True)


# ---------------------------------------------------------------------------
# 4. Async Pipelining, Buffer Pool & Aliasing Protection (2-rank Gloo)
# ---------------------------------------------------------------------------


def _worker_async_and_aliasing(rank: int, port: int) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group("gloo", rank=rank, world_size=2, timeout=timedelta(seconds=20))
    try:
        pool = EPBufferPool(device="cpu", max_bytes=2048)
        transport = HCCLEPTransport(
            device="cpu",
            config=HCCLEPTransportConfig(max_inflight_ops=2),
            buffer_pool=pool,
        )
        mat = [[2, 3], [1, 2]]
        s_cnt = mat[rank]
        r_cnt = [mat[s][rank] for s in range(2)]
        row_bytes = 8 * 4
        recv_bytes = sum(r_cnt) * row_bytes

        # A. Pipelined disjoint async handles (h1 and h2 both in flight)
        s1 = _make_payload(rank, s_cnt, (8,), torch.float32, torch.device("cpu"))
        s2 = s1 + 100.0
        exp1 = _expected_payload(rank, mat, (8,), torch.float32, torch.device("cpu"))
        exp2 = exp1 + 100.0

        lease1 = pool.acquire(recv_bytes)
        lease2 = pool.acquire(recv_bytes)
        h1 = transport.all_to_all_async(s1, s_cnt, r_cnt, recv_lease=lease1, tag="pipe1")
        h2 = transport.p2p_exchange_async(s2, s_cnt, r_cnt, recv_lease=lease2, tag="pipe2")

        assert transport.stats().active_inflight_ops == 2
        assert transport.stats().peak_inflight_ops == 2

        # Unfinished access & premature release checks
        with pytest.raises(EPTransportUnfinishedAccessError):
            _ = h1.output
        with pytest.raises(EPTransportUnfinishedAccessError):
            _ = h1.get_output()
        with pytest.raises(EPTransportBufferInUseError):
            h1.release()
        with pytest.raises(EPTransportBufferInUseError):
            lease1.release()

        # Max inflight overflow (3rd handle rejected atomically across both ranks)
        s3 = torch.zeros_like(s1)
        with pytest.raises(EPTransportCapacityError):
            transport.all_to_all_async(s3, s_cnt, r_cnt, tag="overflow_inflight")

        # Complete h1 & h2 via context manager / explicit wait and verify 0-bit parity
        with h1 as out1:
            _assert_bitwise_equal(out1, exp1)
        assert lease1.state is EPBufferLeaseState.RELEASED

        out2 = h2.wait()
        assert h2.wait() is out2
        _assert_bitwise_equal(out2, exp2)
        h2.release()
        assert lease2.state is EPBufferLeaseState.RELEASED
        assert transport.stats().active_inflight_ops == 0

        # B. Shifted slice and DLPack overlapping views against an active in-flight transfer
        big_send = torch.arange(16 * 8, dtype=torch.float32).reshape(16, 8)
        big_recv = torch.zeros((16, 8), dtype=torch.float32)
        active_send = big_send[: sum(s_cnt)]
        active_recv = big_recv[: sum(r_cnt)]

        h_active = transport.p2p_exchange_async(
            active_send, s_cnt, r_cnt, recv_buf=active_recv, tag="active_alias"
        )

        # Rank 0 attempts a shifted slice overlapping active_recv as its new send_buf
        if rank == 0:
            bad_send = big_recv[1 : 1 + sum(s_cnt)]
        else:
            bad_send = torch.zeros((sum(s_cnt), 8), dtype=torch.float32)
        with pytest.raises(EPTransportBufferInUseError):
            transport.p2p_exchange_async(bad_send, s_cnt, r_cnt, tag="shifted_slice_collision")

        # Rank 1 attempts a DLPack view overlapping active_send as its new recv_buf
        if rank == 1:
            dlpack_recv = torch.from_dlpack(big_send[: sum(r_cnt)])
            with pytest.raises(EPTransportBufferInUseError):
                transport.p2p_exchange_async(
                    torch.zeros((sum(s_cnt), 8), dtype=torch.float32),
                    s_cnt,
                    r_cnt,
                    recv_buf=dlpack_recv,
                    tag="dlpack_collision",
                )
        else:
            with pytest.raises(EPTransportBufferInUseError):
                transport.p2p_exchange_async(
                    torch.zeros((sum(s_cnt), 8), dtype=torch.float32),
                    s_cnt,
                    r_cnt,
                    tag="dlpack_collision",
                )

        # Same-call send/recv overlap (rank 0 only -> both ranks fail atomically)
        if rank == 0:
            same_buf = torch.ones((sum(s_cnt) + sum(r_cnt), 8), dtype=torch.float32)
            with pytest.raises(EPTransportBufferInUseError):
                transport.all_to_all(
                    same_buf[: sum(s_cnt)],
                    s_cnt,
                    r_cnt,
                    recv_buf=same_buf[: sum(r_cnt)],
                    tag="same_call_overlap",
                )
        else:
            with pytest.raises(EPTransportBufferInUseError):
                transport.all_to_all(
                    torch.ones((sum(s_cnt), 8), dtype=torch.float32),
                    s_cnt,
                    r_cnt,
                    tag="same_call_overlap",
                )

        # Original in-flight transfer must still complete uncorrupted!
        got_active = h_active.wait()
        assert got_active is active_recv
        h_active.release()

        # Subsequent valid transfer on the same group succeeds with 0-bit exact output!
        retry_out = transport.all_to_all(s1, s_cnt, r_cnt, tag="post_alias_retry")
        _assert_bitwise_equal(retry_out, exp1)
        pool.close()
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(_EXTERNAL_WORLD_SIZE > 1, reason="Self-spawns 2-rank Gloo processes")
def test_async_pipelining_pool_and_aliasing_gloo() -> None:
    port = _find_free_port()
    mp.spawn(_worker_async_and_aliasing, args=(port,), nprocs=2, join=True)


# ---------------------------------------------------------------------------
# 5. Atomic Cross-Rank Handshake Rejection + Exact Retry (2-rank Gloo)
# ---------------------------------------------------------------------------


def _worker_atomic_rejections(rank: int, port: int) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group("gloo", rank=rank, world_size=2, timeout=timedelta(seconds=15))
    try:
        transport = HCCLEPTransport(
            device="cpu",
            config=HCCLEPTransportConfig(max_buffer_bytes=512, max_inflight_ops=2),
        )
        mat = [[2, 1], [1, 2]]
        s_cnt = mat[rank]
        r_cnt = [mat[s][rank] for s in range(2)]
        valid_send = _make_payload(rank, s_cnt, (4,), torch.float32, torch.device("cpu"))
        valid_exp = _expected_payload(rank, mat, (4,), torch.float32, torch.device("cpu"))

        def _assert_retry_ok(label: str) -> None:
            out = transport.exchange(valid_send, s_cnt, r_cnt, tag=f"retry:{label}")
            _assert_bitwise_equal(out, valid_exp)

        # 1. Unilateral count-matrix mismatch
        bad_r_cnt = [r_cnt[0] + (1 if rank == 0 else 0), r_cnt[1]]
        with pytest.raises(EPTransportMismatchError):
            transport.all_to_all(valid_send, s_cnt, bad_r_cnt)
        _assert_retry_ok("count_mismatch")

        # 2. Unilateral dtype mismatch
        send_dt = valid_send.to(torch.bfloat16) if rank == 1 else valid_send
        with pytest.raises(EPTransportMismatchError):
            transport.all_to_all(send_dt, s_cnt, r_cnt)
        _assert_retry_ok("dtype_mismatch")

        # 3. Unilateral trailing-shape mismatch
        send_sh = (
            torch.zeros((sum(s_cnt), 8), dtype=torch.float32) if rank == 0 else valid_send
        )
        with pytest.raises(EPTransportMismatchError):
            transport.all_to_all(send_sh, s_cnt, r_cnt)
        _assert_retry_ok("shape_mismatch")

        # 4. Unilateral mode mismatch
        mode = EPTransportMode.P2P if rank == 0 else EPTransportMode.ALL_TO_ALL
        with pytest.raises(EPTransportMismatchError):
            transport.exchange(valid_send, s_cnt, r_cnt, mode=mode)
        _assert_retry_ok("mode_mismatch")

        # 5. Unilateral tag mismatch
        with pytest.raises(EPTransportMismatchError):
            transport.all_to_all(valid_send, s_cnt, r_cnt, tag="a" if rank == 0 else "b")
        _assert_retry_ok("tag_mismatch")

        # 6. Unilateral strict mismatch
        alt_transport = HCCLEPTransport(
            device="cpu",
            config=HCCLEPTransportConfig(strict=(rank == 0), verify_counts=(rank == 0)),
        )
        with pytest.raises(EPTransportMismatchError):
            alt_transport.all_to_all(valid_send, s_cnt, r_cnt)
        _assert_retry_ok("strict_mismatch")

        # 7. Unilateral negative count
        neg_cnt = [-1, 1] if rank == 0 else s_cnt
        with pytest.raises(EPTransportError):
            transport.all_to_all(valid_send, neg_cnt, r_cnt)
        _assert_retry_ok("neg_count")

        # 8. Unilateral non-contiguous send_buf
        non_contig = (
            torch.randn(4, sum(s_cnt), dtype=torch.float32).t() if rank == 1 else valid_send
        )
        with pytest.raises(EPTransportError):
            transport.all_to_all(non_contig, s_cnt, r_cnt)
        _assert_retry_ok("non_contig")

        # 9. Unilateral wrong recv_buf shape
        bad_recv = (
            torch.empty((sum(r_cnt) + 1, 4), dtype=torch.float32)
            if rank == 0
            else torch.empty((sum(r_cnt), 4), dtype=torch.float32)
        )
        with pytest.raises(EPTransportError):
            transport.all_to_all(valid_send, s_cnt, r_cnt, recv_buf=bad_recv)
        _assert_retry_ok("bad_recv_shape")

        # 10. Unilateral non-writable requires_grad leaf recv_buf
        grad_recv = (
            torch.empty((sum(r_cnt), 4), dtype=torch.float32, requires_grad=True)
            if rank == 0
            else torch.empty((sum(r_cnt), 4), dtype=torch.float32)
        )
        with pytest.raises(EPTransportError):
            transport.all_to_all(valid_send, s_cnt, r_cnt, recv_buf=grad_recv)
        _assert_retry_ok("grad_leaf_recv")

        # 11. Unilateral non-writable chunk-view requires_grad recv_buf
        if rank == 1:
            base_grad = torch.randn((sum(r_cnt) * 2, 4), dtype=torch.float32, requires_grad=True)
            chunk_recv = base_grad.chunk(2, dim=0)[0]
        else:
            chunk_recv = torch.empty((sum(r_cnt), 4), dtype=torch.float32)
        with pytest.raises(EPTransportError):
            transport.all_to_all(valid_send, s_cnt, r_cnt, recv_buf=chunk_recv)
        _assert_retry_ok("grad_chunk_recv")

        # 12. Unilateral max_buffer_bytes overflow (transport max_buffer_bytes=512)
        tight_transport = HCCLEPTransport(
            device="cpu",
            config=HCCLEPTransportConfig(max_buffer_bytes=32 if rank == 0 else 4096),
        )
        with pytest.raises(EPTransportCapacityError):
            tight_transport.all_to_all(valid_send, s_cnt, r_cnt)
        _assert_retry_ok("capacity_overflow")
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(_EXTERNAL_WORLD_SIZE > 1, reason="Self-spawns 2-rank Gloo processes")
def test_atomic_cross_rank_rejections_and_retry_gloo() -> None:
    port = _find_free_port()
    t0 = time.monotonic()
    mp.spawn(_worker_atomic_rejections, args=(port,), nprocs=2, join=True)
    elapsed = time.monotonic() - t0
    assert elapsed < 12.0, f"Atomic rejections took too long ({elapsed:.2f}s)"


# ---------------------------------------------------------------------------
# 6. Task 24 EP Plan/Dispatch/Return Integration (world_size 2 and 4)
# ---------------------------------------------------------------------------


def _worker_task24_integration(rank: int, world_size: int, port: int) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group(
        "gloo", rank=rank, world_size=world_size, timeout=timedelta(seconds=30)
    )
    try:
        num_experts = world_size * 2
        top_k = 2
        hidden_dim = 16
        topo = EPTopology.contiguous(num_experts, world_size, rank)
        expert_fn = _make_expert_fn(num_experts, hidden_dim)
        ref_transport = TorchDistributedEPTransport(device="cpu")

        scenarios = ("balanced", "severe_skew", "empty_rank", "empty_expert", "all_empty")
        for mode in (EPTransportMode.ALL_TO_ALL, EPTransportMode.P2P):
            hccl_transport = HCCLEPTransport(
                device="cpu",
                config=HCCLEPTransportConfig(mode=mode),
            )
            assert isinstance(hccl_transport, EPTransport)

            for sc_idx, scenario in enumerate(scenarios):
                gen = torch.Generator().manual_seed(5000 + sc_idx * 17 + rank)
                if scenario == "empty_rank" and rank > 0:
                    n_tok = 0
                elif scenario == "all_empty":
                    n_tok = 0
                else:
                    n_tok = 4 + rank

                hidden = torch.randn(n_tok, hidden_dim, generator=gen, dtype=torch.bfloat16)
                if scenario == "severe_skew":
                    topk_ids = torch.zeros((n_tok, top_k), dtype=torch.int64)
                    if top_k > 1:
                        topk_ids[:, 1] = 1
                elif scenario == "empty_expert":
                    # Avoid last expert completely
                    topk_ids = torch.randint(0, num_experts - 1, (n_tok, top_k), generator=gen)
                else:
                    topk_ids = torch.randint(0, num_experts, (n_tok, top_k), generator=gen)
                topk_weights = torch.rand(n_tok, top_k, generator=gen, dtype=torch.float32)
                valid_mask = torch.ones((n_tok, top_k), dtype=torch.bool)
                if n_tok > 0:
                    valid_mask[0, 0] = False

                plan_h = build_ep_dispatch_plan(
                    topo,
                    topk_ids,
                    valid_mask=valid_mask,
                    hidden_dim=hidden_dim,
                    dtype=torch.bfloat16,
                    transport=hccl_transport,
                )
                disp_h = dispatch(plan_h, hidden, transport=hccl_transport)
                exp_h = apply_local_experts(disp_h, expert_fn)
                out_h = return_and_combine(
                    plan_h, exp_h, topk_ids, topk_weights, valid_mask, transport=hccl_transport
                )

                plan_r = build_ep_dispatch_plan(
                    topo,
                    topk_ids,
                    valid_mask=valid_mask,
                    hidden_dim=hidden_dim,
                    dtype=torch.bfloat16,
                    transport=ref_transport,
                )
                disp_r = dispatch(plan_r, hidden, transport=ref_transport)
                exp_r = apply_local_experts(disp_r, expert_fn)
                out_r = return_and_combine(
                    plan_r, exp_r, topk_ids, topk_weights, valid_mask, transport=ref_transport
                )

                golden = reference_single_device_moe_forward(
                    hidden, topk_ids, topk_weights, valid_mask, expert_fn
                )
                _assert_bitwise_equal(out_h, out_r)
                _assert_bitwise_equal(out_h, golden)
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("world_size", [2, 4])
@pytest.mark.skipif(_EXTERNAL_WORLD_SIZE > 1, reason="Self-spawns multi-rank Gloo processes")
def test_task24_ep_integration_parity_gloo(world_size: int) -> None:
    port = _find_free_port()
    mp.spawn(_worker_task24_integration, args=(world_size, port), nprocs=world_size, join=True)


# ---------------------------------------------------------------------------
# 6b. Subgroup P2P / ALL_TO_ALL Mapping & Completion-State Guard Tests
# ---------------------------------------------------------------------------


class _FakeWork:
    def __init__(self, completed: bool) -> None:
        self._done = completed

    def is_completed(self) -> bool:
        return self._done

    def wait(self) -> None:
        self._done = True


class _AlwaysTrueUnrecordedEvent:
    """Mimics CUDA/NPU Event.query() returning True before record() is called."""

    def __init__(self) -> None:
        self.recorded = False

    def record(self, stream: object = None) -> None:
        del stream
        self.recorded = True

    def query(self) -> bool:
        return True


@pytest.mark.unit
def test_is_completed_guards_unrecorded_event_and_pending_work() -> None:
    class _DummyTransport:
        def _complete_transfer(self, handle: EPTransferHandle, *, sync_ms: float) -> None:
            del handle, sync_ms

    work = _FakeWork(completed=False)
    ev = _AlwaysTrueUnrecordedEvent()
    post_ran = False

    def _post() -> None:
        nonlocal post_ran
        post_ran = True

    handle = EPTransferHandle(
        transport=_DummyTransport(),  # type: ignore[arg-type]
        transfer_id=1,
        mode=EPTransportMode.ALL_TO_ALL,
        send_counts=(1,),
        recv_counts=(1,),
        dtype=torch.float32,
        trailing_shape=(4,),
        device=torch.device("cpu"),
        send_bytes=16,
        recv_bytes=16,
        staging_bytes=0,
        tracked_buffer_bytes=16,
        tag="guard",
        recv_tensor=torch.zeros((1, 4), dtype=torch.float32),
        completion_event=ev,
        comm_stream=None,
        caller_stream=None,
        works=[work],
        send_refs=[],
        staging_refs=[],
        post_wait_fn=_post,
    )
    assert handle.is_completed() is False
    work._done = True
    # Still False because post_wait_fn has not executed yet.
    assert handle.is_completed() is False

    # Even with no works and no post_wait_fn, unrecorded event must not report completed.
    handle_unrec = EPTransferHandle(
        transport=_DummyTransport(),  # type: ignore[arg-type]
        transfer_id=2,
        mode=EPTransportMode.P2P,
        send_counts=(0,),
        recv_counts=(0,),
        dtype=torch.float32,
        trailing_shape=(4,),
        device=torch.device("cpu"),
        send_bytes=0,
        recv_bytes=0,
        staging_bytes=0,
        tracked_buffer_bytes=0,
        tag="unrec",
        recv_tensor=torch.empty((0, 4), dtype=torch.float32),
        completion_event=_AlwaysTrueUnrecordedEvent(),
        comm_stream=None,
        caller_stream=None,
        works=[],
        send_refs=[],
        staging_refs=[],
        post_wait_fn=None,
    )
    assert handle_unrec.is_completed() is False
    _ = handle.wait()
    assert post_ran is True
    assert ev.recorded is True
    assert handle.is_completed() is True


def _worker_subgroup_p2p(rank: int, port: int) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group("gloo", rank=rank, world_size=4, timeout=timedelta(seconds=30))
    try:
        # Two disjoint subgroups with non-contiguous global ranks: [0, 2] and [1, 3]
        g_even = dist.new_group(ranks=[0, 2])
        g_odd = dist.new_group(ranks=[1, 3])
        my_group = g_even if rank % 2 == 0 else g_odd
        local_rank = dist.get_rank(group=my_group)

        for use_ded in (False, True):
            for mode in (EPTransportMode.ALL_TO_ALL, EPTransportMode.P2P):
                transport = HCCLEPTransport(
                    group=my_group,
                    device="cpu",
                    config=HCCLEPTransportConfig(
                        mode=mode,
                        use_dedicated_stream=use_ded,
                    ),
                )
                for scenario in ("balanced", "severe_skew", "empty_rank", "one_way_only"):
                    mat = _count_matrix(scenario, 2)
                    s_cnt = mat[local_rank]
                    r_cnt = [mat[s][local_rank] for s in range(2)]
                    send_buf = _make_payload(
                        local_rank, s_cnt, (8,), torch.bfloat16, torch.device("cpu")
                    )
                    expected = _expected_payload(
                        local_rank, mat, (8,), torch.bfloat16, torch.device("cpu")
                    )
                    out = transport.exchange(
                        send_buf,
                        s_cnt,
                        r_cnt,
                        tag=f"sub:{mode.value}:{use_ded}:{scenario}",
                    )
                    _assert_bitwise_equal(out, expected)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(_EXTERNAL_WORLD_SIZE > 1, reason="Self-spawns 4-rank Gloo processes")
def test_subgroup_p2p_and_all_to_all_gloo() -> None:
    port = _find_free_port()
    mp.spawn(_worker_subgroup_p2p, args=(port,), nprocs=4, join=True)


# ---------------------------------------------------------------------------
# 6c. Review Hardening Regression Tests (Wrappers, Quarantine, Concurrency, Streams)
# ---------------------------------------------------------------------------


def _worker_wrapper_and_lease_rejections(rank: int, port: int) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group("gloo", rank=rank, world_size=2, timeout=timedelta(seconds=15))
    try:
        t = HCCLEPTransport(device="cpu")
        x = torch.tensor([10.0 * rank + 1.0, 10.0 * rank + 2.0], dtype=torch.float32)
        c = [1, 1]
        exp_retry = torch.tensor(
            [101.0 + rank, 111.0 + rank], dtype=torch.float32
        )

        # 1. all_to_all_v with unilateral None -> atomic reject + exact retry (no batch mixing)
        with pytest.raises(EPTransportError):
            t.all_to_all_v(None if rank == 0 else x, c, c)  # type: ignore[arg-type]
        _assert_bitwise_equal(t.all_to_all_v(x + 100.0, c, c), exp_retry)

        # 2. all_to_all_v with unilateral meta tensor -> atomic reject + exact retry
        with pytest.raises(EPTransportError):
            t.all_to_all_v(torch.empty(2, device="meta") if rank == 0 else x, c, c)
        _assert_bitwise_equal(t.all_to_all_v(x + 100.0, c, c), exp_retry)

        # 3. all_gather_int64 with unilateral int32 and length mismatch -> atomic reject + retry
        with pytest.raises(EPTransportError):
            t.all_gather_int64(x.to(torch.int32 if rank == 0 else torch.int64))
        gathered = t.all_gather_int64(x.long())
        assert gathered.tolist() == [[1, 2], [11, 12]]

        with pytest.raises(EPTransportMismatchError):
            t.all_gather_int64(torch.zeros(2 if rank == 0 else 3, dtype=torch.int64))
        gathered2 = t.all_gather_int64(x.long())
        assert gathered2.tolist() == [[1, 2], [11, 12]]

        # 4. Unilateral local str subclass tag -> atomic reject without pickle crash
        class _LocalTag(str):
            pass

        with pytest.raises(EPTransportError):
            t.exchange(x, c, c, tag=_LocalTag("hi") if rank == 0 else "hi")
        _assert_bitwise_equal(t.all_to_all_v(x + 100.0, c, c), exp_retry)

        # 5. Unaligned EPBufferLease (offset 1) -> atomic pre-handshake reject, lease stays FREE
        lease = EPBufferLease(
            12,
            torch.empty(9, dtype=torch.uint8)[1:]
            if rank == 0
            else torch.empty(8, dtype=torch.uint8),
        )
        with pytest.raises(EPTransportError):
            t.exchange(x, c, c, recv_lease=lease)
        assert lease.state is EPBufferLeaseState.FREE
        assert t.stats().active_inflight_ops == 0
        assert t.stats().active_buffer_bytes == 0
        _assert_bitwise_equal(t.all_to_all_v(x + 100.0, c, c), exp_retry)

        # 6. Non-contiguous view aliasing in-flight recv via all_to_all_v must reject BEFORE copy
        buf = torch.full((2, 2), -88.0, dtype=torch.float32)
        s = x[:, None].repeat(1, 2)
        cnt = [1, 1] if rank == 0 else [1, 0]
        h = t.exchange_async(s[: sum(cnt)], cnt, cnt, recv_buf=buf[: sum(cnt)])
        with pytest.raises(EPTransportBufferInUseError):
            t.all_to_all_v(buf.T, c, c)
        actual = h.wait()
        if rank == 0:
            assert actual.tolist() == [[1.0, 1.0], [11.0, 11.0]]
        else:
            assert actual.tolist() == [[2.0, 2.0]]
        h.release()
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(_EXTERNAL_WORLD_SIZE > 1, reason="Self-spawns 2-rank Gloo processes")
def test_wrapper_tag_unaligned_and_alias_rejections_gloo() -> None:
    port = _find_free_port()
    mp.spawn(_worker_wrapper_and_lease_rejections, args=(port,), nprocs=2, join=True)


def _worker_lease_and_partial_p2p(rank: int, port: int) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group("gloo", rank=rank, world_size=2, timeout=timedelta(seconds=15))
    try:
        pool = EPBufferPool("cpu", 16)
        t = HCCLEPTransport(device="cpu", buffer_pool=pool)
        x = torch.tensor([10.0 * rank + 1.0, 10.0 * rank + 2.0], dtype=torch.float32)
        c = [1, 1]

        # 1. Direct lease.release() after wait() invalidates handle.output and handle.wait()
        l1 = pool.acquire(8)
        h1 = t.exchange_async(x, c, c, recv_lease=l1)
        _ = h1.wait()
        l1.release()
        with pytest.raises(EPTransportBufferInUseError):
            _ = h1.output
        with pytest.raises(EPTransportBufferInUseError):
            h1.wait()
        h1.release()

        # 2. Pool-owned send lease cannot be released while transfer is in flight
        l_send = pool.acquire(8)
        sx = l_send.view_as((2,), torch.float32)
        sx.copy_(x)
        h2 = t.exchange_async(sx, c, c)
        with pytest.raises(EPTransportBufferInUseError):
            l_send.release()
        _ = h2.wait()
        h2.release()
        l_send.release()

        # 3. Unleased recv tensor is dropped by handle.release()
        h3 = t.exchange_async(x, c, c)
        y3 = h3.wait()
        ref3 = weakref.ref(y3)
        del y3
        h3.release()
        gc.collect()
        assert ref3() is None

        # 4. Partial P2P launch failure quarantines in-flight Work/lease & poisons transport
        dist.barrier()
        l_quar = pool.acquire(8)
        orig_irecv = dist.irecv
        orig_isend = dist.isend
        submitted_works: list[object] = []

        def _recv(*args: object, **kwargs: object) -> object:
            if rank == 0:
                raise RuntimeError("inject after send")
            w = orig_irecv(*args, **kwargs)
            submitted_works.append(w)
            return w

        def _send(*args: object, **kwargs: object) -> object:
            if rank == 1:
                raise RuntimeError("inject after recv")
            w = orig_isend(*args, **kwargs)
            submitted_works.append(w)
            return w

        with patch.object(dist, "irecv", _recv), patch.object(dist, "isend", _send):
            with pytest.raises(RuntimeError, match="inject after"):
                t.p2p_exchange_async(x, c, c, recv_lease=l_quar)

        assert len(submitted_works) == 1
        assert l_quar.state is EPBufferLeaseState.IN_FLIGHT_RECV
        assert t.stats().active_buffer_bytes == 8
        assert t.poisoned is True
        with pytest.raises(EPTransportBufferInUseError):
            l_quar.release()
        with pytest.raises(EPTransportError, match="poisoned"):
            t.exchange(x, c, c)
        for w in submitted_works:
            w.wait()  # type: ignore[attr-defined]
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(_EXTERNAL_WORLD_SIZE > 1, reason="Self-spawns 2-rank Gloo processes")
def test_lease_invalidation_send_pinning_and_partial_p2p_quarantine_gloo() -> None:
    port = _find_free_port()
    mp.spawn(_worker_lease_and_partial_p2p, args=(port,), nprocs=2, join=True)


def _worker_event_rollback_and_concurrency(rank: int, port: int) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group("gloo", rank=rank, world_size=1, timeout=timedelta(seconds=15))
    try:
        t = HCCLEPTransport(
            device="cpu",
            config=HCCLEPTransportConfig(max_inflight_ops=1, max_buffer_bytes=8),
        )
        p = EPBufferPool("cpu", 8)
        x = torch.arange(2, dtype=torch.float32)
        lease = p.acquire(8)
        with patch.object(
            hccl_mod, "_create_completion_event", side_effect=RuntimeError("event unavailable")
        ):
            with pytest.raises(EPTransportError, match="event unavailable"):
                t.exchange_async(x, [2], [2], recv_lease=lease)
        assert lease.state is EPBufferLeaseState.FREE
        assert t.stats().active_inflight_ops == 0
        assert t.stats().active_buffer_bytes == 0
        assert t.stats().transfers_failed == 1
        lease.release()
        _assert_bitwise_equal(t.exchange(x, [2], [2]), x)

        # Concurrent launch capacity reservation: max_inflight_ops=1 cannot be exceeded
        t2 = HCCLEPTransport(
            device="cpu",
            config=HCCLEPTransportConfig(max_inflight_ops=1, max_buffer_bytes=8),
        )
        started = threading.Event()
        release_view = threading.Event()

        class _SlowLease(EPBufferLease):
            def view_as(self, *args: object, **kwargs: object) -> torch.Tensor:
                started.set()
                release_view.wait(timeout=0.25)
                return super().view_as(*args, **kwargs)  # type: ignore[arg-type]

        def _launch_first() -> EPTransferHandle:
            return t2.exchange_async(
                x, [2], [2], recv_lease=_SlowLease(1, torch.empty(8, dtype=torch.uint8))
            )

        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as tp:
            fut1 = tp.submit(_launch_first)
            assert started.wait(timeout=3.0)
            with pytest.raises(EPTransportCapacityError):
                t2.exchange_async(
                    x, [2], [2], recv_lease=EPBufferLease(2, torch.empty(8, dtype=torch.uint8))
                )
            release_view.set()
            h = fut1.result(timeout=5.0)
            assert t2.stats().active_inflight_ops == 1
            assert t2.stats().active_buffer_bytes == 8
            h.wait()
            h.release()
        p.close()
    finally:
        dist.destroy_process_group()


@pytest.mark.unit
@pytest.mark.skipif(_EXTERNAL_WORLD_SIZE > 1, reason="Self-spawns 1-rank Gloo process")
def test_event_rollback_and_concurrent_reservation() -> None:
    port = _find_free_port()
    mp.spawn(_worker_event_rollback_and_concurrency, args=(port,), nprocs=1, join=True)


@pytest.mark.unit
def test_cross_stream_wait_ordering_and_is_completed_mock() -> None:
    log: list[str] = []

    class _Stream:
        def __init__(self, name: str) -> None:
            self.name = name

        def wait_event(self, event: _Event) -> None:
            log.append(f"{self.name} waits {event.name}")

    class _Event:
        def __init__(self) -> None:
            self.name = ""
            self.done = False

        def record(self, stream: _Stream) -> None:
            self.name = stream.name
            log.append(f"record on {self.name}")

        def query(self) -> bool:
            return self.done

    class _Output:
        def numel(self) -> int:
            return 1

        def record_stream(self, s: _Stream) -> None:
            log.append(f"track {s.name}")

    a, b, c, d = _Stream("A"), _Stream("B"), _Stream("C"), _Stream("D")

    # Without dedicated stream: launched on A, waited on B -> record on A, B waits A, track B
    ev = _Event()
    dummy_t = SimpleNamespace(_complete_transfer=lambda *args, **kw: None)
    h = EPTransferHandle(
        transport=dummy_t,  # type: ignore[arg-type]
        transfer_id=1,
        mode=EPTransportMode.P2P,
        send_counts=(1, 1),
        recv_counts=(1, 1),
        dtype=torch.float32,
        trailing_shape=(),
        device=torch.device("cuda"),
        send_bytes=8,
        recv_bytes=8,
        staging_bytes=0,
        tracked_buffer_bytes=8,
        tag=None,
        recv_tensor=_Output(),  # type: ignore[arg-type]
        completion_event=ev,
        comm_stream=None,
        caller_stream=a,
        works=[_FakeWork(completed=True)],
        send_refs=[],
        staging_refs=[],
    )
    assert h.is_completed() is False
    with (
        patch.object(hccl_mod, "_current_device_stream", return_value=b),
        patch.object(hccl_mod, "_device_stream_ctx", return_value=contextlib.nullcontext()),
    ):
        h.wait()
    assert log == ["record on A", "B waits A", "track B"]
    assert h.is_completed() is False
    ev.done = True
    assert h.is_completed() is True

    # Implicit second wait on stream C must make C wait on A
    log.clear()
    with patch.object(hccl_mod, "_current_device_stream", return_value=c):
        h.wait()
    assert log == ["C waits A", "track C"]

    # With dedicated stream D: launched on A, waited on B -> record on D, B waits D, A waits D
    log.clear()
    ev2 = _Event()
    h2 = EPTransferHandle(
        transport=dummy_t,  # type: ignore[arg-type]
        transfer_id=2,
        mode=EPTransportMode.P2P,
        send_counts=(1, 1),
        recv_counts=(1, 1),
        dtype=torch.float32,
        trailing_shape=(),
        device=torch.device("cuda"),
        send_bytes=8,
        recv_bytes=8,
        staging_bytes=0,
        tracked_buffer_bytes=8,
        tag=None,
        recv_tensor=_Output(),  # type: ignore[arg-type]
        completion_event=ev2,
        comm_stream=d,
        caller_stream=a,
        works=[_FakeWork(completed=True)],
        send_refs=[],
        staging_refs=[],
    )
    with (
        patch.object(hccl_mod, "_current_device_stream", return_value=b),
        patch.object(hccl_mod, "_device_stream_ctx", return_value=contextlib.nullcontext()),
    ):
        h2.wait()
    assert log == ["record on D", "B waits D", "track B", "A waits D"]


# ---------------------------------------------------------------------------
# 6d. Second Review Hardening Regression Tests (Aliasing, Prep Atomicity, Release)
# ---------------------------------------------------------------------------


def _worker_recv_buf_pool_isolation(rank: int, port: int) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group("gloo", rank=rank, world_size=2, timeout=timedelta(seconds=15))
    try:
        x = torch.tensor([10.0 * rank + 1.0, 10.0 * rank + 2.0], dtype=torch.float32)
        c = [1, 1]

        # 1. recv_buf view into a same-pool lease binds that lease and blocks recycling.
        pool1 = EPBufferPool("cpu", 8)
        t1 = HCCLEPTransport(device="cpu", buffer_pool=pool1)
        l1 = pool1.acquire(8)
        recv_view = l1.view_as((2,), torch.float32)
        h1 = t1.exchange_async(x, c, c, recv_buf=recv_view)
        assert l1.state is EPBufferLeaseState.IN_FLIGHT_RECV
        with pytest.raises(EPTransportBufferInUseError):
            l1.release()
        with pytest.raises(EPTransportCapacityError):
            pool1.acquire(8)
        out1 = h1.wait()
        expected1 = torch.tensor([1.0 + rank, 11.0 + rank], dtype=torch.float32)
        _assert_bitwise_equal(out1, expected1)
        assert out1.data_ptr() == recv_view.data_ptr()
        h1.release()
        assert l1.state is EPBufferLeaseState.RELEASED
        assert pool1.active_bytes == 0
        l1b = pool1.acquire(8)
        l1b.release()
        pool1.close()

        # 2. Stale views of cached pool blocks are rejected as recv_buf and send_buf.
        pool2 = EPBufferPool("cpu", 8)
        t2 = HCCLEPTransport(device="cpu", buffer_pool=pool2)
        l_stale = pool2.acquire(8)
        stale = l_stale.view_as((2,), torch.float32)
        l_stale.release()
        assert pool2.cached_bytes == 8
        recv_arg = stale if rank == 0 else torch.empty((2,), dtype=torch.float32)
        with pytest.raises(EPTransportBufferInUseError):
            t2.exchange_async(x, c, c, recv_buf=recv_arg)
        send_arg = stale if rank == 1 else x
        with pytest.raises(EPTransportBufferInUseError):
            t2.exchange_async(send_arg, c, c)
        assert pool2.cached_bytes == 8
        retry2 = t2.exchange(x + 100.0, c, c)
        expected2 = torch.tensor([101.0 + rank, 111.0 + rank], dtype=torch.float32)
        _assert_bitwise_equal(retry2, expected2)
        pool2.clear_cache()
        pool2.close()

        # 3. Partial P2P failure with a recv_buf alias keeps the bound lease quarantined.
        pool3 = EPBufferPool("cpu", 8)
        t3 = HCCLEPTransport(device="cpu", buffer_pool=pool3)
        l3 = pool3.acquire(8)
        recv3 = l3.view_as((2,), torch.float32)
        recv3.fill_(-777.0)
        orig_irecv = dist.irecv
        orig_isend = dist.isend
        submitted: list[object] = []

        def _recv(*args: object, **kwargs: object) -> object:
            if rank == 0:
                raise RuntimeError("inject irecv after send")
            w = orig_irecv(*args, **kwargs)
            submitted.append(w)
            return w

        def _send(*args: object, **kwargs: object) -> object:
            if rank == 1:
                raise RuntimeError("inject isend after recv")
            w = orig_isend(*args, **kwargs)
            submitted.append(w)
            return w

        with patch.object(dist, "irecv", _recv), patch.object(dist, "isend", _send):
            with pytest.raises(RuntimeError, match="inject"):
                t3.p2p_exchange_async(x, c, c, recv_buf=recv3)
        assert t3.poisoned is True
        assert l3.state is EPBufferLeaseState.IN_FLIGHT_RECV
        assert len(submitted) == 1
        assert t3.stats().active_buffer_bytes == 8
        with pytest.raises(EPTransportBufferInUseError):
            l3.release()
        with pytest.raises(EPTransportCapacityError):
            pool3.acquire(8)
        for w in submitted:
            w.wait()  # type: ignore[attr-defined]
        # Matched backend Work is now complete, but the quarantined lease still cannot
        # be released or recycled, so peer/old data cannot be overwritten.
        with pytest.raises(EPTransportBufferInUseError):
            l3.release()
        with pytest.raises(EPTransportCapacityError):
            pool3.acquire(8)
        expected3 = [1.0, -777.0] if rank == 0 else [2.0, 12.0]
        assert recv3.tolist() == expected3
        with pytest.raises(EPTransportError, match="poisoned"):
            t3.exchange(x, c, c)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(_EXTERNAL_WORLD_SIZE > 1, reason="Self-spawns 2-rank Gloo processes")
def test_recv_buf_pool_alias_isolation_gloo() -> None:
    port = _find_free_port()
    mp.spawn(_worker_recv_buf_pool_isolation, args=(port,), nprocs=2, join=True)


def _worker_memory_prep_failure_atomic(rank: int, port: int) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group("gloo", rank=rank, world_size=2, timeout=timedelta(seconds=5))
    try:
        t = HCCLEPTransport(
            device="cpu",
            config=HCCLEPTransportConfig(max_inflight_ops=2, max_buffer_bytes=4096),
        )

        # 1. Unilateral recv allocation failure aborts both ranks before payload launch.
        mat1 = [[1, 1], [1, 1]]
        s1 = mat1[rank]
        r1 = [mat1[s][rank] for s in range(2)]
        send1 = _make_payload(rank, s1, (3,), torch.float32, torch.device("cpu"))
        exp1 = _expected_payload(rank, mat1, (3,), torch.float32, torch.device("cpu"))
        orig_empty = torch.empty

        def _failing_empty(*args: object, **kwargs: object) -> torch.Tensor:
            if (
                rank == 0
                and args
                and args[0] == (2, 3)
                and kwargs.get("dtype") == torch.float32
            ):
                raise RuntimeError("injected recv allocation failure")
            return orig_empty(*args, **kwargs)  # type: ignore[arg-type]

        t0 = time.monotonic()
        with patch.object(torch, "empty", _failing_empty):
            with pytest.raises(EPTransportError) as exc_info:
                t.exchange(send1, s1, r1)
        assert time.monotonic() - t0 < 2.0
        assert "injected recv allocation failure" in str(exc_info.value)
        assert t.poisoned is False
        assert t.stats().active_inflight_ops == 0
        assert t.stats().active_buffer_bytes == 0
        assert t._reserved_ops == 0
        assert t._reserved_bytes == 0
        retry1 = t.exchange(send1, s1, r1)
        _assert_bitwise_equal(retry1, exp1)

        # 2. Unilateral zero-fill padding buffer failure also aborts atomically & retries.
        mat2 = [[1, 1], [1, 0]]
        s2 = mat2[rank]
        r2 = [mat2[s][rank] for s in range(2)]
        send2 = _make_payload(rank, s2, (3,), torch.float32, torch.device("cpu"))
        exp2 = _expected_payload(rank, mat2, (3,), torch.float32, torch.device("cpu"))
        orig_zeros = torch.zeros

        def _failing_zeros(*args: object, **kwargs: object) -> torch.Tensor:
            if (
                rank == 0
                and args
                and args[0] == (2, 3)
                and kwargs.get("dtype") == torch.float32
            ):
                raise RuntimeError("injected zero-fill allocation failure")
            return orig_zeros(*args, **kwargs)  # type: ignore[arg-type]

        t0 = time.monotonic()
        with patch.object(torch, "zeros", _failing_zeros):
            with pytest.raises(EPTransportError) as exc_info:
                t.exchange(send2, s2, r2)
        assert time.monotonic() - t0 < 2.0
        assert "injected zero-fill allocation failure" in str(exc_info.value)
        assert t.poisoned is False
        assert t.stats().active_inflight_ops == 0
        assert t.stats().active_buffer_bytes == 0
        assert t._reserved_ops == 0
        assert t._reserved_bytes == 0
        retry2 = t.exchange(send2, s2, r2)
        _assert_bitwise_equal(retry2, exp2)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(_EXTERNAL_WORLD_SIZE > 1, reason="Self-spawns 2-rank Gloo processes")
def test_memory_prep_failure_atomic_retry_gloo() -> None:
    port = _find_free_port()
    mp.spawn(_worker_memory_prep_failure_atomic, args=(port,), nprocs=2, join=True)


def _worker_all_gather_inflight_guard(rank: int, port: int) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group("gloo", rank=rank, world_size=2, timeout=timedelta(seconds=15))
    try:
        t = HCCLEPTransport(device="cpu")
        x = torch.tensor([10 * rank + 1, 10 * rank + 2], dtype=torch.int64)
        mat = [[1, 1], [1, 0]]
        cnt = mat[rank]
        buf = torch.full((2,), -88, dtype=torch.int64)
        h = t.exchange_async(x[: sum(cnt)], cnt, cnt, recv_buf=buf[: sum(cnt)])

        # Both ranks alias the in-flight receive area: reject before reading.
        with pytest.raises(EPTransportBufferInUseError):
            t.all_gather_int64(buf)
        # Unilateral alias must also reject atomically across ranks.
        fresh = torch.tensor([rank + 100, rank + 200], dtype=torch.int64)
        vec = buf if rank == 0 else fresh
        with pytest.raises(EPTransportBufferInUseError):
            t.all_gather_int64(vec)
        assert fresh.tolist() == [rank + 100, rank + 200]

        out = h.wait()
        expected = [1, 11] if rank == 0 else [2]
        assert out.tolist() == expected
        h.release()

        # After wait completes, the same buffer is no longer in flight and can be read.
        gathered = t.all_gather_int64(buf)
        assert gathered.tolist() == [[1, 11], [2, -88]]
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(_EXTERNAL_WORLD_SIZE > 1, reason="Self-spawns 2-rank Gloo processes")
def test_all_gather_int64_inflight_recv_rejected_gloo() -> None:
    port = _find_free_port()
    mp.spawn(_worker_all_gather_inflight_guard, args=(port,), nprocs=2, join=True)


def _worker_handle_release_retry(rank: int, port: int) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group("gloo", rank=rank, world_size=2, timeout=timedelta(seconds=15))
    try:
        pool = EPBufferPool("cpu", 16)
        t = HCCLEPTransport(device="cpu", buffer_pool=pool)
        x = torch.tensor([10.0 * rank + 1.0, 10.0 * rank + 2.0], dtype=torch.float32)
        c = [1, 1]
        lease = pool.acquire(8)
        a = t.exchange_async(x, c, c, recv_lease=lease)
        out_a = a.wait()
        expected_a = torch.tensor([1.0 + rank, 11.0 + rank], dtype=torch.float32)
        _assert_bitwise_equal(out_a, expected_a)

        # Chain handle output as the next send buffer, pinning the lease in flight.
        b = t.exchange_async(a.wait(), c, c)
        with pytest.raises(EPTransportBufferInUseError):
            a.release()
        # Failed release preserves the handle association and output access.
        assert a.wait() is out_a
        assert a.output is out_a
        out_b = b.wait()
        expected_b = [1.0, 2.0] if rank == 0 else [11.0, 12.0]
        assert out_b.tolist() == expected_b
        b.release()

        # Retry through the same handle releases the lease back to the pool exactly once.
        a.release()
        assert lease.state is EPBufferLeaseState.RELEASED
        assert pool.active_bytes == 0
        assert pool.cached_bytes == 8
        a.release()
        assert pool.active_bytes == 0
        assert pool.cached_bytes == 8
        with pytest.raises(EPTransportBufferInUseError):
            _ = a.output
        with pytest.raises(EPTransportBufferInUseError):
            a.wait()
        new_lease = pool.acquire(8)
        assert pool.active_bytes == 8
        new_lease.release()
        assert pool.active_bytes == 0
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(_EXTERNAL_WORLD_SIZE > 1, reason="Self-spawns 2-rank Gloo processes")
def test_handle_release_retry_after_inflight_send_gloo() -> None:
    port = _find_free_port()
    mp.spawn(_worker_handle_release_retry, args=(port,), nprocs=2, join=True)


def _worker_reservation_window_and_staging(rank: int, port: int) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group("gloo", rank=rank, world_size=2, timeout=timedelta(seconds=15))
    try:
        x = torch.tensor([10.0 * rank + 1.0, 10.0 * rank + 2.0], dtype=torch.float32)
        c = [1, 1]

        # 1. Reservation stays charged until handle registration completes.
        tt = HCCLEPTransport(
            device="cpu",
            config=HCCLEPTransportConfig(max_inflight_ops=1, max_buffer_bytes=16),
        )
        orig_all_to_all_single = dist.all_to_all_single
        blocked = threading.Event()
        resume = threading.Event()

        def _staged(*args: object, **kwargs: object) -> object:
            work = orig_all_to_all_single(*args, **kwargs)
            if threading.current_thread() is not threading.main_thread():
                blocked.set()
                resume.wait(timeout=0.25)
            return work

        with (
            patch.object(dist, "all_to_all_single", _staged),
            concurrent.futures.ThreadPoolExecutor(max_workers=1) as tp,
        ):
            fut = tp.submit(tt.exchange_async, x, c, c)
            assert blocked.wait(5.0)
            try:
                with pytest.raises(EPTransportCapacityError, match="max_inflight_ops"):
                    tt.exchange_async(x + 100.0, c, c)
            finally:
                resume.set()
            h1 = fut.result(5.0)
            st_peak = tt.stats()
            assert st_peak.active_inflight_ops == 1
            assert st_peak.peak_inflight_ops == 1
            out1 = h1.wait()
            expected1 = [1.0, 11.0] if rank == 0 else [2.0, 12.0]
            assert out1.tolist() == expected1
            h1.release()
        st = tt.stats()
        assert st.active_inflight_ops == 0
        assert st.active_buffer_bytes == 0
        assert tt._reserved_ops == 0
        assert tt._reserved_bytes == 0
        retry = tt.exchange(x + 50.0, c, c)
        expected_retry = [51.0, 61.0] if rank == 0 else [52.0, 62.0]
        assert retry.tolist() == expected_retry

        # 2. Input staging copy is counted in accounting and max_buffer_bytes.
        noncontig = x.repeat(2, 1).T
        expected_nc = [[1.0, 1.0], [11.0, 11.0]] if rank == 0 else [[2.0, 2.0], [12.0, 12.0]]
        tt32 = HCCLEPTransport(
            device="cpu",
            config=HCCLEPTransportConfig(max_buffer_bytes=32),
        )
        out_nc = tt32.all_to_all_v(noncontig, c, c)
        assert out_nc.tolist() == expected_nc
        st32 = tt32.stats()
        assert st32.peak_active_buffer_bytes == 32
        assert st32.active_buffer_bytes == 0
        assert tt32.recent_transfers()[-1].staging_bytes == 16

        tt16 = HCCLEPTransport(
            device="cpu",
            config=HCCLEPTransportConfig(max_buffer_bytes=16),
        )
        with pytest.raises(EPTransportCapacityError, match="max_buffer_bytes"):
            tt16.all_to_all_v(noncontig, c, c)
        st16 = tt16.stats()
        assert st16.active_inflight_ops == 0
        assert st16.active_buffer_bytes == 0
        assert st16.peak_active_buffer_bytes == 0
        assert len(tt16.recent_transfers()) == 0
        # Contiguous input needs no input staging and fits in the same 16-byte cap.
        out_small = tt16.all_to_all_v(x, c, c)
        expected_small = [1.0, 11.0] if rank == 0 else [2.0, 12.0]
        assert out_small.tolist() == expected_small
        assert tt16.recent_transfers()[-1].staging_bytes == 0
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(_EXTERNAL_WORLD_SIZE > 1, reason="Self-spawns 2-rank Gloo processes")
def test_reservation_window_and_staging_accounting_gloo() -> None:
    port = _find_free_port()
    mp.spawn(_worker_reservation_window_and_staging, args=(port,), nprocs=2, join=True)


# ---------------------------------------------------------------------------
# 6e. Third Review Hardening Regression Tests (Concurrency, Ordering, Rollback)
# ---------------------------------------------------------------------------


def _worker_concurrent_tag_isolation(rank: int, port: int) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group("gloo", rank=rank, world_size=2, timeout=timedelta(seconds=15))
    try:
        x = torch.tensor([10.0 * rank + 1.0, 10.0 * rank + 2.0], dtype=torch.float32)
        c = [1, 1]
        expected = torch.tensor([1.0 + rank, 11.0 + rank], dtype=torch.float32)

        # 1. Out-of-order payload launch across threads must not mix tagged P2P batches.
        t = HCCLEPTransport(
            device="cpu",
            config=HCCLEPTransportConfig(max_inflight_ops=2, max_buffer_bytes=16),
        )
        evt = threading.Event()
        orig_gather = dist.all_gather_object

        def _pause(gathered: list[object], msg: object, **kwargs: object) -> None:
            orig_gather(gathered, msg, **kwargs)
            if (
                isinstance(msg, tuple)
                and len(msg) == 3
                and threading.current_thread() is not threading.main_thread()
                and rank == 0
            ):
                evt.set()
                hold = threading.Event()
                timer = threading.Timer(0.25, hold.set)
                timer.start()
                try:
                    assert hold.wait(6.0)
                finally:
                    timer.cancel()

        with (
            patch.object(dist, "all_gather_object", _pause),
            concurrent.futures.ThreadPoolExecutor(max_workers=1) as tp,
        ):
            fut_a = tp.submit(t.p2p_exchange_async, x, c, c, tag="A")
            if rank == 0:
                assert evt.wait(6.0)
            else:
                fut_a.result(6.0)
            hb = t.p2p_exchange_async(x + 100.0, c, c, tag="B")
            ha = fut_a.result(6.0)
        out_a = ha.wait()
        out_b = hb.wait()
        _assert_bitwise_equal(out_a, expected)
        _assert_bitwise_equal(out_b, expected + 100.0)
        assert out_a.data_ptr() != out_b.data_ptr()
        assert t.stats().transfers_failed == 0
        ha.release()
        hb.release()

        # 2. Opposite concurrent tag order across ranks fails closed, then retries exact.
        dist.barrier()
        t2 = HCCLEPTransport(
            device="cpu",
            config=HCCLEPTransportConfig(max_inflight_ops=1, max_buffer_bytes=16),
        )
        with pytest.raises(EPTransportMismatchError):
            t2.exchange(x, c, c, tag="A" if rank == 0 else "B")
        st2 = t2.stats()
        assert st2.active_inflight_ops == 0
        assert st2.active_buffer_bytes == 0
        assert st2.transfers_failed == 1
        assert t2.poisoned is False
        retry2 = t2.exchange(x + 100.0, c, c, tag="MATCH")
        _assert_bitwise_equal(retry2, expected + 100.0)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(_EXTERNAL_WORLD_SIZE > 1, reason="Self-spawns 2-rank Gloo processes")
def test_concurrent_p2p_tag_isolation_and_order_fail_closed_gloo() -> None:
    port = _find_free_port()
    mp.spawn(_worker_concurrent_tag_isolation, args=(port,), nprocs=2, join=True)


def _worker_non_overlapping_concurrent(rank: int, port: int) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group("gloo", rank=rank, world_size=2, timeout=timedelta(seconds=15))
    try:
        x = torch.tensor([10.0 * rank + 1.0, 10.0 * rank + 2.0], dtype=torch.float32)
        c = [1, 1]
        expected = torch.tensor([1.0 + rank, 11.0 + rank], dtype=torch.float32)
        for mode in (EPTransportMode.P2P, EPTransportMode.ALL_TO_ALL):
            t = HCCLEPTransport(
                device="cpu",
                config=HCCLEPTransportConfig(
                    mode=mode,
                    max_inflight_ops=2,
                    max_buffer_bytes=16,
                ),
            )
            b1 = torch.full((2,), -1.0, dtype=torch.float32)
            b2 = torch.full((2,), -2.0, dtype=torch.float32)
            first_meta = threading.Event()
            orig_gather = dist.all_gather_object

            def _signal_first(
                gathered: list[object],
                msg: object,
                *,
                _orig_gather: object = orig_gather,
                _first_meta: threading.Event = first_meta,
                **kwargs: object,
            ) -> None:
                _orig_gather(gathered, msg, **kwargs)  # type: ignore[operator]
                if isinstance(msg, tuple) and len(msg) != 3 and not _first_meta.is_set():
                    _first_meta.set()

            def _run_a(
                _t: HCCLEPTransport = t,
                _mode: EPTransportMode = mode,
                _b1: torch.Tensor = b1,
            ) -> EPTransferHandle:
                return _t.exchange_async(x, c, c, mode=_mode, recv_buf=_b1, tag="A")

            def _run_b(
                _t: HCCLEPTransport = t,
                _mode: EPTransportMode = mode,
                _b2: torch.Tensor = b2,
            ) -> EPTransferHandle:
                return _t.exchange_async(x + 100.0, c, c, mode=_mode, recv_buf=_b2, tag="B")

            with (
                patch.object(dist, "all_gather_object", _signal_first),
                concurrent.futures.ThreadPoolExecutor(max_workers=2) as tp,
            ):
                fut_a = tp.submit(_run_a)
                assert first_meta.wait(6.0)
                fut_b = tp.submit(_run_b)
                ha = fut_a.result(8.0)
                hb = fut_b.result(8.0)
            st = t.stats()
            assert st.active_inflight_ops == 2
            assert st.peak_inflight_ops == 2
            assert st.transfers_failed == 0
            out_a = ha.wait()
            out_b = hb.wait()
            _assert_bitwise_equal(out_a, expected)
            _assert_bitwise_equal(out_b, expected + 100.0)
            assert out_a.data_ptr() != out_b.data_ptr()
            ha.release()
            hb.release()
            dist.barrier()
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(_EXTERNAL_WORLD_SIZE > 1, reason="Self-spawns 2-rank Gloo processes")
def test_concurrent_non_overlapping_requests_gloo() -> None:
    port = _find_free_port()
    mp.spawn(_worker_non_overlapping_concurrent, args=(port,), nprocs=2, join=True)


def _worker_recv_buf_overlap_and_reuse(rank: int, port: int) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group("gloo", rank=rank, world_size=2, timeout=timedelta(seconds=15))
    try:
        x = torch.tensor([10.0 * rank + 1.0, 10.0 * rank + 2.0], dtype=torch.float32)
        c = [1, 1]
        expected = torch.tensor([1.0 + rank, 11.0 + rank], dtype=torch.float32)
        t = HCCLEPTransport(
            device="cpu",
            config=HCCLEPTransportConfig(max_inflight_ops=2, max_buffer_bytes=16),
        )
        buf = torch.full_like(x, -777.0)
        evt = threading.Event()
        orig_gather = dist.all_gather_object

        def _pause(gathered: list[object], msg: object, **kwargs: object) -> None:
            orig_gather(gathered, msg, **kwargs)
            if (
                isinstance(msg, tuple)
                and len(msg) == 3
                and threading.current_thread() is not threading.main_thread()
            ):
                evt.set()
                hold = threading.Event()
                timer = threading.Timer(0.25, hold.set)
                timer.start()
                try:
                    assert hold.wait(6.0)
                finally:
                    timer.cancel()

        with (
            patch.object(dist, "all_gather_object", _pause),
            concurrent.futures.ThreadPoolExecutor(max_workers=1) as tp,
        ):
            fut_a = tp.submit(
                t.exchange_async, x, c, c, recv_buf=buf, tag="A"
            )
            assert evt.wait(6.0)
            with pytest.raises(EPTransportBufferInUseError):
                t.exchange_async(x + 100.0, c, c, recv_buf=buf, tag="B")
            ha = fut_a.result(6.0)
        out_a = ha.wait()
        _assert_bitwise_equal(out_a, expected)
        ha.release()
        st = t.stats()
        assert st.active_inflight_ops == 0
        assert st.active_buffer_bytes == 0
        dist.barrier()

        # Reusable after normal completion.
        h2 = t.exchange_async(x + 100.0, c, c, recv_buf=buf, tag="C")
        _assert_bitwise_equal(h2.wait(), expected + 100.0)
        h2.release()
        dist.barrier()

        # Reusable after a phase-2 handshake failure rolls back pending spans.
        calls = {"n": 0}
        orig_gather2 = dist.all_gather_object

        def _fail_stage2(gathered: list[object], msg: object, **kwargs: object) -> None:
            orig_gather2(gathered, msg, **kwargs)
            calls["n"] += 1
            if calls["n"] == 2:
                raise RuntimeError("injected metadata failure")

        with (
            patch.object(dist, "all_gather_object", _fail_stage2),
            patch.object(
                dist,
                "all_to_all_single",
                side_effect=AssertionError("unexpected payload"),
            ),
        ):
            with pytest.raises(RuntimeError, match="injected metadata failure"):
                t.exchange_async(x + 500.0, c, c, recv_buf=buf, tag="D")
        st = t.stats()
        assert st.active_inflight_ops == 0
        assert st.active_buffer_bytes == 0
        assert t.poisoned is False
        assert t._reserved_ops == 0
        assert t._reserved_bytes == 0
        assert not t._pending_send_spans
        assert not t._pending_recv_spans
        assert buf.tolist() == (expected + 100.0).tolist()
        dist.barrier()
        h3 = t.exchange_async(x + 200.0, c, c, recv_buf=buf, tag="E")
        _assert_bitwise_equal(h3.wait(), expected + 200.0)
        h3.release()
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(_EXTERNAL_WORLD_SIZE > 1, reason="Self-spawns 2-rank Gloo processes")
def test_recv_buf_overlap_and_reuse_gloo() -> None:
    port = _find_free_port()
    mp.spawn(_worker_recv_buf_overlap_and_reuse, args=(port,), nprocs=2, join=True)


def _worker_handshake_exception_rollback(rank: int, port: int) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group("gloo", rank=rank, world_size=2, timeout=timedelta(seconds=15))
    try:
        x = torch.tensor([10.0 * rank + 1.0, 10.0 * rank + 2.0], dtype=torch.float32)
        c = [1, 1]
        expected = torch.tensor([1.0 + rank, 11.0 + rank], dtype=torch.float32)
        for stage in (1, 2):
            pool = EPBufferPool("cpu", 16)
            t = HCCLEPTransport(
                device="cpu",
                buffer_pool=pool,
                config=HCCLEPTransportConfig(max_inflight_ops=1, max_buffer_bytes=16),
            )
            send_lease = pool.acquire(8)
            recv_lease = pool.acquire(8)
            sx = send_lease.view_as((2,), torch.float32)
            sx.copy_(x)
            counter = 0
            orig_gather = dist.all_gather_object

            def _exception(
                *args: object,
                _stage: int = stage,
                _orig_gather: object = orig_gather,
                **kwargs: object,
            ) -> None:
                nonlocal counter
                counter += 1
                _orig_gather(*args, **kwargs)  # type: ignore[operator]
                if counter == _stage:
                    raise RuntimeError(f"injected handshake failure stage {_stage}")

            with (
                patch.object(dist, "all_gather_object", _exception),
                patch.object(
                    dist,
                    "all_to_all_single",
                    side_effect=AssertionError("unexpected payload"),
                ),
            ):
                with pytest.raises(
                    RuntimeError,
                    match=f"injected handshake failure stage {stage}",
                ):
                    t.exchange(sx, c, c, recv_lease=recv_lease)
            st = t.stats()
            assert st.active_inflight_ops == 0
            assert st.active_buffer_bytes == 0
            assert st.peak_active_buffer_bytes == 0
            assert st.transfers_failed == 1
            assert t.poisoned is False
            assert t._reserved_ops == 0
            assert t._reserved_bytes == 0
            assert not t._pending_send_spans
            assert not t._pending_recv_spans
            assert not send_lease.in_flight
            assert recv_lease.state is EPBufferLeaseState.FREE
            assert recv_lease.owner_transfer_id is None
            assert recv_lease._active_view is None
            send_lease.release()
            recv_lease.release()
            assert pool.active_bytes == 0
            retry = t.exchange(x, c, c)
            _assert_bitwise_equal(retry, expected)
            assert t.stats().transfers_failed == 1
            pool.clear_cache()
            pool.close()
            dist.barrier()
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(_EXTERNAL_WORLD_SIZE > 1, reason="Self-spawns 2-rank Gloo processes")
def test_handshake_exception_rollback_and_same_instance_retry_gloo() -> None:
    port = _find_free_port()
    mp.spawn(_worker_handshake_exception_rollback, args=(port,), nprocs=2, join=True)


# ---------------------------------------------------------------------------
# 6f. Fourth Review Hardening Regression Tests (Unified Ordering & Delays)
# ---------------------------------------------------------------------------


def _worker_ordered_pause_both_modes(rank: int, port: int) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group("gloo", rank=rank, world_size=2, timeout=timedelta(seconds=15))
    try:
        x = torch.tensor([10.0 * rank + 1.0, 10.0 * rank + 2.0], dtype=torch.float32)
        c = [1, 1]
        expected = torch.tensor([1.0 + rank, 11.0 + rank], dtype=torch.float32)
        cases = [
            (EPTransportMode.ALL_TO_ALL, (0,)),
            (EPTransportMode.ALL_TO_ALL, (1,)),
            (EPTransportMode.ALL_TO_ALL, (0, 1)),
            (EPTransportMode.P2P, (0,)),
            (EPTransportMode.P2P, (1,)),
            (EPTransportMode.P2P, (0, 1)),
        ]
        for mode, pause_ranks in cases:
            t = HCCLEPTransport(
                device="cpu",
                config=HCCLEPTransportConfig(
                    mode=mode,
                    max_inflight_ops=2,
                    max_buffer_bytes=16,
                ),
            )
            b1 = torch.full_like(x, -1.0)
            b2 = torch.full_like(x, -2.0)
            evt = threading.Event()
            orig_gather = dist.all_gather_object

            def _pause(
                gathered: list[object],
                msg: object,
                *,
                _orig_gather: object = orig_gather,
                _pause_ranks: tuple[int, ...] = pause_ranks,
                _evt: threading.Event = evt,
                **kwargs: object,
            ) -> None:
                _orig_gather(gathered, msg, **kwargs)  # type: ignore[operator]
                if (
                    isinstance(msg, tuple)
                    and len(msg) == 3
                    and threading.current_thread() is not threading.main_thread()
                    and rank in _pause_ranks
                ):
                    _evt.set()
                    hold = threading.Event()
                    timer = threading.Timer(0.25, hold.set)
                    timer.start()
                    try:
                        assert hold.wait(6.0)
                    finally:
                        timer.cancel()

            def _launch_a(
                _t: HCCLEPTransport = t,
                _mode: EPTransportMode = mode,
                _b1: torch.Tensor = b1,
            ) -> EPTransferHandle:
                return _t.exchange_async(
                    x, c, c, mode=_mode, recv_buf=_b1, tag="A"
                )

            with (
                patch.object(dist, "all_gather_object", _pause),
                concurrent.futures.ThreadPoolExecutor(max_workers=1) as tp,
            ):
                fut_a = tp.submit(_launch_a)
                ha: EPTransferHandle | None = None
                if rank in pause_ranks:
                    assert evt.wait(6.0)
                else:
                    ha = fut_a.result(8.0)
                hb = t.exchange_async(
                    x + 100.0, c, c, mode=mode, recv_buf=b2, tag="B"
                )
                if ha is None:
                    ha = fut_a.result(8.0)
            assert ha is not None
            out_a = ha.wait()
            out_b = hb.wait()
            _assert_bitwise_equal(out_a, expected)
            _assert_bitwise_equal(out_b, expected + 100.0)
            assert out_a.data_ptr() != out_b.data_ptr()
            assert t.stats().transfers_failed == 0
            ha.release()
            hb.release()
            dist.barrier()
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(_EXTERNAL_WORLD_SIZE > 1, reason="Self-spawns 2-rank Gloo processes")
def test_concurrent_ordering_pause_both_modes_gloo() -> None:
    port = _find_free_port()
    mp.spawn(_worker_ordered_pause_both_modes, args=(port,), nprocs=2, join=True)


def _worker_mixed_entrypoint_ordering(rank: int, port: int) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group("gloo", rank=rank, world_size=2, timeout=timedelta(seconds=15))
    try:
        x = torch.tensor([10.0 * rank + 1.0, 10.0 * rank + 2.0], dtype=torch.float32)
        c = [1, 1]
        expected = torch.tensor([1.0 + rank, 11.0 + rank], dtype=torch.float32)
        cases = [
            (mode, entry, ranks)
            for mode in (EPTransportMode.ALL_TO_ALL, EPTransportMode.P2P)
            for entry in ("int64", "object")
            for ranks in ((0,), (1,), (0, 1))
        ]
        for mode, entry, pause_ranks in cases:
            t = HCCLEPTransport(
                device="cpu",
                config=HCCLEPTransportConfig(
                    mode=mode,
                    max_inflight_ops=2,
                    max_buffer_bytes=16,
                ),
            )
            evt = threading.Event()
            orig_gather = dist.all_gather_object

            def _pause(
                gathered: list[object],
                msg: object,
                *,
                _orig_gather: object = orig_gather,
                _pause_ranks: tuple[int, ...] = pause_ranks,
                _evt: threading.Event = evt,
                **kwargs: object,
            ) -> None:
                _orig_gather(gathered, msg, **kwargs)  # type: ignore[operator]
                if (
                    isinstance(msg, tuple)
                    and len(msg) == 3
                    and threading.current_thread() is not threading.main_thread()
                    and rank in _pause_ranks
                ):
                    _evt.set()
                    hold = threading.Event()
                    timer = threading.Timer(0.2, hold.set)
                    timer.start()
                    try:
                        assert hold.wait(6.0)
                    finally:
                        timer.cancel()

            def _launch_a(
                _t: HCCLEPTransport = t,
                _mode: EPTransportMode = mode,
            ) -> EPTransferHandle:
                return _t.exchange_async(x, c, c, mode=_mode, tag="A")

            with (
                patch.object(dist, "all_gather_object", _pause),
                concurrent.futures.ThreadPoolExecutor(max_workers=1) as tp,
            ):
                fut_a = tp.submit(_launch_a)
                ha: EPTransferHandle | None = None
                if rank in pause_ranks:
                    assert evt.wait(6.0)
                else:
                    ha = fut_a.result(8.0)
                if entry == "int64":
                    gathered_b = t.all_gather_int64(x.long())
                else:
                    gathered_b = torch.tensor(t.all_gather_object(x.tolist()))
                if ha is None:
                    ha = fut_a.result(8.0)
            assert ha is not None
            out_a = ha.wait()
            out_b = gathered_b[:, rank].float()
            _assert_bitwise_equal(out_a, expected)
            _assert_bitwise_equal(out_b, expected)
            assert t.stats().transfers_failed == 0
            ha.release()
            retry = t.exchange(x + 100.0, c, c, mode=mode, tag=f"retry:{entry}")
            _assert_bitwise_equal(retry, expected + 100.0)
            st = t.stats()
            assert st.active_inflight_ops == 0
            assert st.active_buffer_bytes == 0
            dist.barrier()
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(_EXTERNAL_WORLD_SIZE > 1, reason="Self-spawns 2-rank Gloo processes")
def test_mixed_entrypoint_ordering_and_delays_gloo() -> None:
    port = _find_free_port()
    mp.spawn(_worker_mixed_entrypoint_ordering, args=(port,), nprocs=2, join=True)


# ---------------------------------------------------------------------------
# 7. Real 2-NPU HCCL Tests (Hardware-Gated)
# ---------------------------------------------------------------------------


def _worker_two_npu_hccl(rank: int, port: int) -> None:
    import torch_npu  # noqa: F401

    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    torch.npu.set_device(rank)
    device = torch.device("npu", rank)
    dist.init_process_group("hccl", rank=rank, world_size=2, timeout=timedelta(seconds=60))
    try:
        hidden_dim = 16
        compute_stream = torch.npu.Stream(device=device)
        stream_b = torch.npu.Stream(device=device)

        for use_dedicated in (False, True):
            for mode in (EPTransportMode.ALL_TO_ALL, EPTransportMode.P2P):
                pool = EPBufferPool(device=device, max_bytes=4096)
                transport = HCCLEPTransport(
                    device=device,
                    config=HCCLEPTransportConfig(
                        mode=mode,
                        max_inflight_ops=4,
                        use_dedicated_stream=use_dedicated,
                    ),
                    buffer_pool=pool,
                )

                # A. Variable-count fp32/bf16/fp16 + cross-stream wait WITHOUT masking sync
                for scenario in ("balanced", "severe_skew", "empty_rank", "all_empty"):
                    mat = _count_matrix(scenario, 2)
                    s_cnt = mat[rank]
                    r_cnt = [mat[s][rank] for s in range(2)]
                    for dtype in (torch.float32, torch.bfloat16, torch.float16):
                        send_buf = _make_payload(rank, s_cnt, (hidden_dim,), dtype, device)
                        expected = _expected_payload(rank, mat, (hidden_dim,), dtype, device)
                        handle = transport.exchange_async(
                            send_buf,
                            s_cnt,
                            r_cnt,
                            tag=f"npu:{mode.value}:{use_dedicated}:{scenario}:{dtype}",
                        )
                        # Explicit cross-stream wait -> immediate compute on compute_stream
                        out = handle.wait(stream=compute_stream)
                        with torch.npu.stream(compute_stream):
                            scaled = out * 2.0
                        # Implicit second wait on stream_b -> immediate compute on stream_b
                        with torch.npu.stream(stream_b):
                            out_b = handle.wait()
                            shifted = out_b + 1.0
                        compute_stream.synchronize()
                        stream_b.synchronize()
                        _assert_bitwise_equal(out.cpu(), expected.cpu())
                        _assert_bitwise_equal(scaled.cpu(), (expected * 2.0).cpu())
                        _assert_bitwise_equal(shifted.cpu(), (expected + 1.0).cpu())
                        handle.release()

                # B. EPBufferPool reuse across streams WITHOUT full-device synchronize masking
                bal_mat = _count_matrix("balanced", 2)
                s_cnt = bal_mat[rank]
                r_cnt = [bal_mat[s][rank] for s in range(2)]
                send_fp32 = _make_payload(rank, s_cnt, (hidden_dim,), torch.float32, device)
                exp_fp32 = _expected_payload(
                    rank, bal_mat, (hidden_dim,), torch.float32, device
                )
                req_bytes = sum(r_cnt) * hidden_dim * 4
                round_outputs: list[tuple[int, torch.Tensor, torch.Tensor]] = []
                for round_idx in range(3):
                    lease = pool.acquire(req_bytes)
                    h = transport.exchange_async(
                        send_fp32 + float(round_idx),
                        s_cnt,
                        r_cnt,
                        recv_lease=lease,
                        tag=f"npu_pool:{use_dedicated}:{round_idx}",
                    )
                    out = h.wait(stream=compute_stream)
                    with torch.npu.stream(compute_stream):
                        round_outputs.append((round_idx, out.clone(), (out * 2.0).clone()))
                    done_ev = torch.npu.Event(enable_timing=False)
                    done_ev.record(compute_stream)
                    torch.npu.current_stream(device).wait_event(done_ev)
                    h.release()
                compute_stream.synchronize()
                for round_idx, got, got_scaled in round_outputs:
                    exp_round = exp_fp32 + float(round_idx)
                    _assert_bitwise_equal(got.cpu(), exp_round.cpu())
                    _assert_bitwise_equal(got_scaled.cpu(), (exp_round * 2.0).cpu())
                assert pool.reused_count >= 2
                with pytest.raises(EPTransportCapacityError):
                    pool.acquire(8192)
                pool.close()

                # C. Task 24 EP plan/dispatch/return over HCCLEPTransport on 2x NPU
                num_experts = 4
                top_k = 2
                topo = EPTopology.contiguous(num_experts, 2, rank)
                expert_fn = _make_expert_fn(num_experts, hidden_dim)
                gen = torch.Generator().manual_seed(777 + rank)
                hidden_cpu = torch.randn(
                    5 + rank, hidden_dim, generator=gen, dtype=torch.bfloat16
                )
                topk_ids_cpu = torch.randint(0, num_experts, (5 + rank, top_k), generator=gen)
                topk_w_cpu = torch.rand(5 + rank, top_k, generator=gen, dtype=torch.float32)
                valid_cpu = torch.ones((5 + rank, top_k), dtype=torch.bool)

                hidden = hidden_cpu.to(device)
                topk_ids = topk_ids_cpu.to(device)
                topk_w = topk_w_cpu.to(device)
                valid = valid_cpu.to(device)

                plan = build_ep_dispatch_plan(
                    topo,
                    topk_ids,
                    valid_mask=valid,
                    hidden_dim=hidden_dim,
                    dtype=torch.bfloat16,
                    transport=transport,
                )
                disp = dispatch(plan, hidden, transport=transport)
                exp_out = apply_local_experts(disp, expert_fn)
                combined = return_and_combine(
                    plan, exp_out, topk_ids, topk_w, valid, transport=transport
                )
                golden = reference_single_device_moe_forward(
                    hidden_cpu, topk_ids_cpu, topk_w_cpu, valid_cpu, expert_fn
                )
                _assert_bitwise_equal(combined.cpu(), golden)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not _has_two_npus(), reason="Requires >= 2 Ascend NPUs with torch_npu/HCCL")
@pytest.mark.skipif(_EXTERNAL_WORLD_SIZE > 1, reason="Self-spawns 2-NPU HCCL processes")
def test_two_npu_hccl_ep_transport() -> None:
    port = _find_free_port()
    mp.spawn(_worker_two_npu_hccl, args=(port,), nprocs=2, join=True)


def test_async_wait_failure_poisons_transport_and_quarantines_buffers() -> None:
    """Codex P1 regression: work.wait() failure poisons transport and records failed transfer."""

    class _FailingWork:
        def is_completed(self) -> bool:
            return False

        def wait(self) -> None:
            raise RuntimeError("injected completion failure")

    port = _find_free_port()
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group("gloo", rank=0, world_size=1, timeout=timedelta(seconds=10))
    try:
        # 1. CPU wait() path (exact Codex repro: max_inflight_ops=1, all_to_all_async)
        pool = EPBufferPool("cpu", 16)
        transport = HCCLEPTransport(
            device="cpu",
            buffer_pool=pool,
            config=HCCLEPTransportConfig(max_inflight_ops=1, max_buffer_bytes=16),
        )
        send_lease = pool.acquire(8)
        recv_lease = pool.acquire(8)
        x = send_lease.view_as((2,), torch.float32)
        x.copy_(torch.tensor([1.0, 2.0], dtype=torch.float32))

        handle = transport.all_to_all_async(x, [2], [2], recv_lease=recv_lease)
        handle._works.append(_FailingWork())

        with pytest.raises(RuntimeError, match="injected completion failure"):
            handle.wait()

        assert transport.poisoned is True
        st = transport.stats()
        assert st.transfers_failed == 1
        assert st.transfers_completed == 0
        assert st.active_inflight_ops == 0
        assert handle.is_completed() is False
        # Buffers remain quarantined and cannot be released/recycled unsafely.
        assert recv_lease.state is EPBufferLeaseState.IN_FLIGHT_RECV
        assert send_lease.in_flight is True
        with pytest.raises(EPTransportBufferInUseError):
            handle.release()
        with pytest.raises(EPTransportBufferInUseError):
            recv_lease.release()
        with pytest.raises(EPTransportError, match="injected completion failure"):
            handle.get_output()
        # Repeat handle.wait() fails closed with stored poisoned failure.
        with pytest.raises(EPTransportError, match="injected completion failure"):
            handle.wait()
        # Second launch fails closed with poisoned-transport error (NOT EPTransportCapacityError).
        with pytest.raises(EPTransportError, match="poisoned") as exc_info:
            transport.all_to_all_async(torch.tensor([3.0, 4.0]), [2], [2])
        assert not isinstance(exc_info.value, EPTransportCapacityError)
        with pytest.raises(EPTransportError, match="poisoned"):
            transport.all_gather_object("ping")

        # 2. Device (npu/cuda) wait() path fails closed identically
        transport_dev = HCCLEPTransport(
            device="cpu",
            config=HCCLEPTransportConfig(max_inflight_ops=1),
        )
        handle_dev = transport_dev.all_to_all_async(
            torch.tensor([5.0, 6.0], dtype=torch.float32), [2], [2]
        )
        handle_dev.device = torch.device("cuda:0")
        handle_dev._comm_stream = object()
        handle_dev._caller_stream = None
        handle_dev._works.append(_FailingWork())
        with (
            patch(
                "rl_engine.distributed.transports.hccl._device_stream_ctx",
                return_value=contextlib.nullcontext(),
            ),
            patch(
                "rl_engine.distributed.transports.hccl._current_device_stream",
                return_value=None,
            ),
            pytest.raises(RuntimeError, match="injected completion failure"),
        ):
            handle_dev.wait()

        assert transport_dev.poisoned is True
        assert transport_dev.stats().transfers_failed == 1
        assert transport_dev.stats().active_inflight_ops == 0
        with pytest.raises(EPTransportError, match="injected completion failure"):
            handle_dev.wait()
        with pytest.raises(EPTransportError, match="poisoned") as exc_info2:
            transport_dev.all_to_all_async(torch.tensor([7.0, 8.0]), [2], [2])
        assert not isinstance(exc_info2.value, EPTransportCapacityError)
    finally:
        dist.destroy_process_group()
