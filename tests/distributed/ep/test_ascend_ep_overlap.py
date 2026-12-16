# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Unit, multi-rank Gloo, and torch_npu-gated 2-NPU HCCL tests for Task 27 EP overlap."""

from __future__ import annotations

import os
import socket
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from rl_engine.distributed.algorithms.expert_parallel import (
    DefaultFixedSlotCombineAdapter,
    EPPlanError,
    EPTopology,
    SimulatedEPFabric,
    TorchDistributedEPTransport,
    apply_local_experts,
    build_ep_dispatch_plan,
    dispatch,
    reference_single_device_moe_forward,
    return_and_combine,
)
from rl_engine.distributed.algorithms.expert_parallel_backward import (
    EPBackwardResult,
    ep_moe_backward,
    reference_single_device_moe_backward,
)
from rl_engine.distributed.algorithms.expert_parallel_overlap import (
    ChunkedEPTransport,
    EPOverlapPlan,
    NodeTopology,
    build_ep_overlap_plan,
    ep_moe_backward_overlapped,
    ep_moe_forward_overlapped,
)
from rl_engine.distributed.transports.hccl import (
    EPBufferPool,
    EPTransportError,
    HCCLEPTransport,
    HCCLEPTransportConfig,
    _group_init_state,
)
from rl_engine.ops.moe.ep_overlap import (
    dispatch_overlapped as ops_dispatch_overlapped,
    ep_moe_forward_overlapped as ops_forward_overlapped,
    return_and_combine_overlapped as ops_return_and_combine_overlapped,
)

_EXTERNAL_WORLD_SIZE = int(os.environ.get("WORLD_SIZE", "1"))
_FLOAT_DTYPES = (torch.float32, torch.bfloat16, torch.float16)
_COMBINE_ORDERS = ("expert_id", "slot_index")


def _npu_visible_count() -> int:
    try:
        import torch_npu  # noqa: F401

        return int(torch.npu.device_count())
    except Exception:
        return 0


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


def _make_experts(num_experts: int, hidden_dim: int, seed: int = 20261215):
    gen = torch.Generator().manual_seed(seed)
    scales = torch.linspace(0.6, 1.4, num_experts, dtype=torch.float32).unsqueeze(-1)
    bias = torch.randn(num_experts, hidden_dim, generator=gen, dtype=torch.float32) * 0.2

    def expert_fn(global_eid: int, x: torch.Tensor) -> torch.Tensor:
        s = scales[global_eid].to(device=x.device, dtype=torch.float32)
        b = bias[global_eid].to(device=x.device, dtype=torch.float32)
        return (x.to(torch.float32) * s + b).to(dtype=x.dtype)

    def expert_vjp_fn(global_eid: int, x: torch.Tensor, dy: torch.Tensor) -> torch.Tensor:
        del x
        s = scales[global_eid].to(device=dy.device, dtype=torch.float32)
        return (dy.to(torch.float32) * s).to(dtype=dy.dtype)

    return expert_fn, expert_vjp_fn


class _CaptureCombine(DefaultFixedSlotCombineAdapter):
    def __init__(self) -> None:
        self.slots: torch.Tensor | None = None

    def combine(
        self,
        slot_outputs,
        topk_ids,
        topk_weights,
        valid_mask,
        *,
        output_dtype,
        combine_order="expert_id",
    ):
        self.slots = slot_outputs.clone()
        return super().combine(
            slot_outputs,
            topk_ids,
            topk_weights,
            valid_mask,
            output_dtype=output_dtype,
            combine_order=combine_order,
        )


def _make_data(
    scenario: str,
    world_size: int,
    num_experts: int,
    hidden_dim: int,
    top_k: int,
    dtype: torch.dtype,
):
    gen = torch.Generator().manual_seed(7070 + world_size)
    base, rem = divmod(num_experts, world_size)
    excluded: set[int] = set()
    start = 0
    for r in range(world_size):
        count = base + (1 if r < rem else 0)
        if count > 0:
            excluded.add(start + count - 1)
        start += count
    allowed_empty = [e for e in range(num_experts) if e not in excluded] or [0]
    per_rank = []
    for rank in range(world_size):
        if scenario == "empty_rank" and rank > 0:
            n_tok = 0
        elif scenario == "all_empty":
            n_tok = 0
        else:
            n_tok = 5 + 2 * rank
        h = torch.randn(n_tok, hidden_dim, generator=gen).to(dtype)
        dy = torch.randn(n_tok, hidden_dim, generator=gen).to(dtype)
        if scenario == "skew":
            ids = torch.zeros((n_tok, top_k), dtype=torch.int64)
            for k in range(1, top_k):
                ids[:, k] = k % num_experts
        elif scenario == "empty_expert":
            picks = torch.randint(0, len(allowed_empty), (n_tok, top_k), generator=gen)
            ids = torch.tensor(
                [allowed_empty[int(p)] for p in picks.reshape(-1)], dtype=torch.int64
            ).view(n_tok, top_k)
        else:
            ids = torch.randint(0, num_experts, (n_tok, top_k), generator=gen, dtype=torch.int64)
        w = torch.rand(n_tok, top_k, generator=gen, dtype=torch.float32).to(dtype)
        mask = torch.ones((n_tok, top_k), dtype=torch.bool)
        if scenario == "masked" and n_tok > 0:
            ids[0, 0] = -1
            w[0, 0] = float("nan")
            mask[0, 0] = False
        branches = (
            torch.randn(n_tok, hidden_dim, generator=gen).to(dtype),
            torch.randn(n_tok, hidden_dim, generator=gen).to(dtype),
        )
        per_rank.append((h, ids, w, mask, dy, branches))
    return per_rank


def _run_threaded(world_size: int, fn):
    with ThreadPoolExecutor(max_workers=world_size) as pool:
        futures = [pool.submit(fn, rank) for rank in range(world_size)]
        return [future.result(timeout=20.0) for future in futures]


# ---------------------------------------------------------------------------
# 1. NodeTopology validation and layout
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_node_topology_layout_and_fail_closed() -> None:
    single = NodeTopology.single_node(4)
    assert single.node_of_rank == (0, 0, 0, 0)
    assert single.num_nodes == 1
    assert single.node_ranks(0) == (0, 1, 2, 3)
    assert single.local_rank(2) == 2
    assert not single.is_cross_node(0, 3)

    two_nodes = NodeTopology.from_ranks_per_node(4, 2)
    assert two_nodes.node_of_rank == (0, 0, 1, 1)
    assert two_nodes.num_nodes == 2
    assert two_nodes.node_ranks(1) == (2, 3)
    assert two_nodes.local_rank(3) == 1
    assert two_nodes.is_cross_node(0, 2)
    assert not two_nodes.is_cross_node(0, 1)
    assert two_nodes.to_dict()["num_nodes"] == 2

    four_nodes = NodeTopology.from_ranks_per_node(4, 1)
    assert four_nodes.node_of_rank == (0, 1, 2, 3)
    for bad in (
        dict(world_size=0, node_of_rank=()),
        dict(world_size=2, node_of_rank=(0,)),
        dict(world_size=2, node_of_rank=(-1, 0)),
        dict(world_size=2, node_of_rank=(0, 2)),
        dict(world_size=2, node_of_rank=(0, True)),
        dict(world_size=2, node_of_rank=[0, 0]),  # type: ignore[arg-type]
    ):
        with pytest.raises(EPPlanError):
            NodeTopology(**bad)
    for world_size, ranks_per_node in ((4, 3), (4, 0), (0, 1), (4, True)):
        with pytest.raises(EPPlanError):
            NodeTopology.from_ranks_per_node(world_size, ranks_per_node)


# ---------------------------------------------------------------------------
# 2. Overlap plan partition, conservation, and configuration validation
# ---------------------------------------------------------------------------


def _build_forward_state(
    world_size: int,
    scenario: str,
    dtype: torch.dtype = torch.float32,
    order: str = "expert_id",
    num_experts: int = 6,
    hidden_dim: int = 12,
    top_k: int = 2,
    fabric: SimulatedEPFabric | None = None,
):
    fabric = fabric or SimulatedEPFabric(world_size)
    expert_fn, expert_vjp_fn = _make_experts(num_experts, hidden_dim)
    per_rank = _make_data(scenario, world_size, num_experts, hidden_dim, top_k, dtype)
    state: dict[int, tuple] = {}

    def _setup(rank: int) -> None:
        h, ids, w, mask, dy, branches = per_rank[rank]
        topo = EPTopology.contiguous(num_experts, world_size, rank)
        transport = fabric.transport_for_rank(rank)
        plan = build_ep_dispatch_plan(
            topo,
            ids,
            topk_weights=w,
            valid_mask=mask,
            hidden_dim=hidden_dim,
            dtype=dtype,
            combine_order=order,
            transport=transport,
        )
        disp = dispatch(plan, h, transport)
        exp_out = apply_local_experts(disp, expert_fn)
        capture = _CaptureCombine()
        out = return_and_combine(plan, exp_out, ids, w, mask, transport, combine_adapter=capture)
        state[rank] = (plan, disp, capture.slots, out, h, ids, w, mask, dy, branches)

    _run_threaded(world_size, _setup)
    return state, per_rank, expert_fn, expert_vjp_fn


@pytest.mark.unit
def test_overlap_plan_partition_conservation_and_validation() -> None:
    world_size = 2
    state, *_ = _build_forward_state(world_size, "masked")
    for rank in range(world_size):
        plan = state[rank][0]
        for direction in ("dispatch", "return"):
            for config in (
                dict(num_chunks=1),
                dict(num_chunks=2),
                dict(num_chunks=3),
                dict(num_chunks=8),
                dict(chunk_rows=1),
                dict(chunk_rows=3),
                dict(chunk_rows=100),
            ):
                overlap_plan = build_ep_overlap_plan(
                    plan,
                    direction=direction,
                    node_topology=NodeTopology.from_ranks_per_node(world_size, 1),
                    **config,
                )
                assert isinstance(overlap_plan, EPOverlapPlan)
                assert overlap_plan.rank == rank
                assert overlap_plan.world_size == world_size
                if direction == "dispatch":
                    assert overlap_plan.send_rank_counts == plan.mappings.send_rank_counts
                    assert overlap_plan.recv_rank_counts == plan.mappings.recv_rank_counts
                else:
                    assert overlap_plan.send_rank_counts == plan.mappings.recv_rank_counts
                    assert overlap_plan.recv_rank_counts == plan.mappings.send_rank_counts
                send_ranges = overlap_plan.send_ranges
                assert len(send_ranges) == overlap_plan.num_chunks
                cursor = 0
                for start, end in send_ranges:
                    assert start == cursor
                    assert end >= start
                    cursor = end
                assert cursor == overlap_plan.total_send_rows
                for c in range(overlap_plan.num_chunks):
                    assert sum(overlap_plan.chunk_send_counts[c]) == (
                        send_ranges[c][1] - send_ranges[c][0]
                    )
                    assert (
                        sum(overlap_plan.chunk_recv_counts[c])
                        == (overlap_plan.chunk_recv_row_counts[c])
                    )
                for dst in range(world_size):
                    assert (
                        sum(row[dst] for row in overlap_plan.chunk_send_counts)
                        == overlap_plan.send_rank_counts[dst]
                    )
                for src in range(world_size):
                    assert (
                        sum(row[src] for row in overlap_plan.chunk_recv_counts)
                        == overlap_plan.recv_rank_counts[src]
                    )
                    seen_rows = 0
                    for c in range(overlap_plan.num_chunks):
                        count = overlap_plan.chunk_recv_counts[c][src]
                        if count > 0:
                            assert overlap_plan.chunk_recv_src_offsets[c][src] == (
                                overlap_plan.recv_row_offsets[src] + seen_rows
                            )
                            seen_rows += count
                    assert seen_rows == overlap_plan.recv_rank_counts[src]
                # Two-node placement crosses nodes for every inter-rank row.
                assert sum(overlap_plan.chunk_cross_node_send_rows) == sum(
                    count for dst, count in enumerate(overlap_plan.send_rank_counts) if dst != rank
                )
                assert overlap_plan.to_provenance_dict()["direction"] == direction

        single = build_ep_overlap_plan(plan, node_topology=NodeTopology.single_node(world_size))
        assert sum(single.chunk_cross_node_send_rows) == 0
        assert sum(single.chunk_cross_node_recv_rows) == 0

        for bad_kwargs in (
            dict(direction="bad"),
            dict(num_chunks=0),
            dict(num_chunks=True),
            dict(chunk_rows=0),
            dict(num_chunks=2, chunk_rows=2),
            dict(max_inflight=0),
            dict(node_topology=NodeTopology.single_node(world_size + 1)),
        ):
            with pytest.raises(EPPlanError):
                build_ep_overlap_plan(plan, **bad_kwargs)


# ---------------------------------------------------------------------------
# 3. Sync-fallback chunked parity on the simulated fabric
# ---------------------------------------------------------------------------


@pytest.mark.unit
@pytest.mark.parametrize("dtype", _FLOAT_DTYPES)
@pytest.mark.parametrize("order", _COMBINE_ORDERS)
@pytest.mark.parametrize(
    "scenario", ("balanced", "skew", "empty_rank", "empty_expert", "all_empty", "masked")
)
def test_simulated_overlap_matches_sync_baseline(
    dtype: torch.dtype, order: str, scenario: str
) -> None:
    world_size = 2
    num_experts = 6
    hidden_dim = 12
    top_k = 2
    state, per_rank, expert_fn, expert_vjp_fn = _build_forward_state(
        world_size,
        scenario,
        dtype=dtype,
        order=order,
        num_experts=num_experts,
        hidden_dim=hidden_dim,
        top_k=top_k,
    )
    fabric = SimulatedEPFabric(world_size)
    overlapped: dict[int, tuple] = {}

    def _run_rank_inner(rank: int) -> None:
        plan, sync_disp, sync_slots, sync_out, h, ids, w, mask, dy, branches = state[rank]
        transport = fabric.transport_for_rank(rank)
        node_topo = NodeTopology.from_ranks_per_node(world_size, 2)
        shared_expected = (h.to(torch.float32) * 0.5).to(dtype)
        work_calls: list[tuple[int, int]] = []
        fwd = ep_moe_forward_overlapped(
            plan,
            h,
            transport,
            topk_ids=ids,
            topk_weights=w,
            expert_fn=expert_fn,
            valid_mask=mask,
            output_dtype=dtype,
            num_chunks=3,
            node_topology=node_topo,
            max_inflight=2,
            shared_branch_fn=lambda x: (x.to(torch.float32) * 0.5).to(dtype),
            work_per_chunk=lambda call_idx, chunk_idx: work_calls.append((call_idx, chunk_idx)),
        )
        bwd_work: list[tuple[int, int]] = []
        bwd = ep_moe_backward_overlapped(
            plan,
            sync_disp,
            grad_output=dy,
            slot_outputs=sync_slots,
            topk_ids=ids,
            topk_weights=w,
            expert_vjp_fn=expert_vjp_fn,
            valid_mask=mask,
            transport=transport,
            other_branch_grads=branches,
            output_dtype=dtype,
            num_chunks=2,
            node_topology=node_topo,
            max_inflight=2,
            work_per_chunk=lambda call_idx, chunk_idx: bwd_work.append((call_idx, chunk_idx)),
        )
        _assert_bitwise_equal(fwd.output, sync_out)
        golden_fwd = reference_single_device_moe_forward(
            h, ids, w, mask, expert_fn, combine_order=order
        )
        _assert_bitwise_equal(fwd.output, golden_fwd)
        _assert_bitwise_equal(fwd.shared_output, shared_expected)
        _assert_bitwise_equal(fwd.dispatch_result.expert_inputs, sync_disp.expert_inputs)
        assert len(fwd.stats) == 2
        assert [s.direction for s in fwd.stats] == ["dispatch", "return"]
        assert not any(s.used_async for s in fwd.stats)
        assert work_calls and bwd_work
        golden = reference_single_device_moe_backward(
            h,
            ids,
            w,
            dy,
            expert_fn,
            expert_vjp_fn,
            mask,
            combine_order=order,
            other_branch_grads=branches,
            output_dtype=dtype,
        )
        _assert_bitwise_equal(bwd.result.input_grad, golden.input_grad)
        _assert_bitwise_equal(bwd.result.routed_input_grad, golden.routed_input_grad)
        _assert_bitwise_equal(bwd.result.slot_output_grads, golden.slot_output_grads)
        _assert_bitwise_equal(bwd.result.slot_input_grads, golden.slot_input_grads)
        _assert_bitwise_equal(bwd.result.topk_weight_grad, golden.topk_weight_grad)
        assert len(bwd.stats) == 2
        assert not any(s.used_async for s in bwd.stats)
        overlapped[rank] = (fwd, bwd)

    _run_threaded(world_size, _run_rank_inner)


# ---------------------------------------------------------------------------
# 4. Fail-closed config mismatch and work callback errors (simulated)
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_overlap_config_mismatch_and_work_errors_abort_atomically() -> None:
    world_size = 2
    dtype = torch.float32
    state, per_rank, expert_fn, expert_vjp_fn = _build_forward_state(
        world_size, "balanced", dtype=dtype
    )
    fabric = SimulatedEPFabric(world_size)
    transports = {rank: fabric.transport_for_rank(rank) for rank in range(world_size)}

    def _clean_forward(rank: int, *, num_chunks: int = 2, node_topo=None) -> torch.Tensor:
        plan, sync_disp, sync_slots, sync_out, h, ids, w, mask, dy, branches = state[rank]
        if node_topo is None:
            node_topo = NodeTopology.single_node(world_size)
        if rank == 1 and num_chunks == 2 and False:
            pass
        return ep_moe_forward_overlapped(
            plan,
            h,
            transports[rank],
            topk_ids=ids,
            topk_weights=w,
            expert_fn=expert_fn,
            valid_mask=mask,
            output_dtype=dtype,
            num_chunks=num_chunks,
            node_topology=node_topo,
            max_inflight=2,
        ).output

    def _clean_retry() -> None:
        outputs = _run_threaded(world_size, lambda r: _clean_forward(r, num_chunks=2))
        for rank, out in enumerate(outputs):
            _assert_bitwise_equal(out, state[rank][3])

    _clean_retry()

    # Chunk config mismatch across ranks.
    started = time.monotonic()
    with pytest.raises(EPPlanError):
        _run_threaded(
            world_size,
            lambda r: _clean_forward(r, num_chunks=(2 if r == 0 else 1)),
        )
    assert time.monotonic() - started < 5.0
    _clean_retry()

    # Invalid chunk configuration on one rank (wrapper init error) aborts all ranks.
    started = time.monotonic()
    with pytest.raises(EPPlanError):
        _run_threaded(
            world_size,
            lambda r: _clean_forward(r, num_chunks=(2 if r == 0 else 0)),
        )
    assert time.monotonic() - started < 5.0
    _clean_retry()

    # Node topology mismatch across ranks.
    started = time.monotonic()
    with pytest.raises(EPPlanError):
        _run_threaded(
            world_size,
            lambda r: _clean_forward(
                r,
                num_chunks=2,
                node_topo=NodeTopology.from_ranks_per_node(world_size, world_size if r == 0 else 1),
            ),
        )
    assert time.monotonic() - started < 5.0
    _clean_retry()

    # Work callback failure on one rank is exchanged by the post-transfer handshake.
    def _failing_forward(rank: int) -> torch.Tensor:
        plan, sync_disp, sync_slots, sync_out, h, ids, w, mask, dy, branches = state[rank]

        def _work(call_idx: int, chunk_idx: int) -> None:
            del call_idx, chunk_idx
            if rank == 0:
                raise RuntimeError("injected work callback failure")

        return ep_moe_forward_overlapped(
            plan,
            h,
            transports[rank],
            topk_ids=ids,
            topk_weights=w,
            expert_fn=expert_fn,
            valid_mask=mask,
            output_dtype=dtype,
            num_chunks=2,
            work_per_chunk=_work,
        ).output

    started = time.monotonic()
    with pytest.raises(EPPlanError):
        _run_threaded(world_size, _failing_forward)
    assert time.monotonic() - started < 5.0
    _clean_retry()

    # Shared-branch failure during dispatch is also atomic and leaves a clean retry.
    def _failing_shared(rank: int) -> torch.Tensor:
        plan, sync_disp, sync_slots, sync_out, h, ids, w, mask, dy, branches = state[rank]

        def _shared(x: torch.Tensor) -> torch.Tensor:
            if rank == 1:
                raise RuntimeError("injected shared branch failure")
            return x.clone()

        return ep_moe_forward_overlapped(
            plan,
            h,
            transports[rank],
            topk_ids=ids,
            topk_weights=w,
            expert_fn=expert_fn,
            valid_mask=mask,
            output_dtype=dtype,
            shared_branch_fn=_shared,
        ).output

    started = time.monotonic()
    with pytest.raises(EPPlanError):
        _run_threaded(world_size, _failing_shared)
    assert time.monotonic() - started < 5.0
    _clean_retry()

    # One-sided invalid max_inflight must abort atomically at the transfer handshake.
    def _bad_max_inflight_forward(rank: int) -> torch.Tensor:
        plan, sync_disp, sync_slots, sync_out, h, ids, w, mask, dy, branches = state[rank]
        return ep_moe_forward_overlapped(
            plan,
            h,
            transports[rank],
            topk_ids=ids,
            topk_weights=w,
            expert_fn=expert_fn,
            valid_mask=mask,
            output_dtype=dtype,
            num_chunks=2,
            max_inflight=(0 if rank == 0 else 2),
        ).output

    started = time.monotonic()
    with pytest.raises(EPPlanError):
        _run_threaded(world_size, _bad_max_inflight_forward)
    assert time.monotonic() - started < 5.0
    _clean_retry()

    def _bad_max_inflight_backward(rank: int) -> EPBackwardResult:
        plan, sync_disp, sync_slots, sync_out, h, ids, w, mask, dy, branches = state[rank]
        return ep_moe_backward_overlapped(
            plan,
            sync_disp,
            grad_output=dy,
            slot_outputs=sync_slots,
            topk_ids=ids,
            topk_weights=w,
            expert_vjp_fn=expert_vjp_fn,
            valid_mask=mask,
            transport=transports[rank],
            other_branch_grads=branches,
            output_dtype=dtype,
            num_chunks=2,
            max_inflight=(0 if rank == 0 else 2),
        ).result

    started = time.monotonic()
    with pytest.raises(EPPlanError):
        _run_threaded(world_size, _bad_max_inflight_backward)
    assert time.monotonic() - started < 5.0
    _clean_retry()


@pytest.mark.unit
def test_one_sided_expert_and_vjp_errors_abort_all_ranks_with_clean_retry() -> None:
    world_size = 2
    dtype = torch.float32
    state, per_rank, expert_fn, expert_vjp_fn = _build_forward_state(
        world_size, "skew", dtype=dtype
    )
    fabric = SimulatedEPFabric(world_size)
    transports = {rank: fabric.transport_for_rank(rank) for rank in range(world_size)}

    def _clean_forward(rank: int) -> torch.Tensor:
        plan, sync_disp, sync_slots, sync_out, h, ids, w, mask, dy, branches = state[rank]
        return ep_moe_forward_overlapped(
            plan,
            h,
            transports[rank],
            topk_ids=ids,
            topk_weights=w,
            expert_fn=expert_fn,
            valid_mask=mask,
            output_dtype=dtype,
            num_chunks=2,
            max_inflight=2,
        ).output

    def _clean_retry() -> None:
        outputs = _run_threaded(world_size, _clean_forward)
        for rank, out in enumerate(outputs):
            _assert_bitwise_equal(out, state[rank][3])

    _clean_retry()

    def _bad_expert_forward(rank: int) -> torch.Tensor:
        plan, sync_disp, sync_slots, sync_out, h, ids, w, mask, dy, branches = state[rank]

        def _bad_expert(eid: int, x: torch.Tensor) -> torch.Tensor:
            if rank == 0:
                raise RuntimeError("injected one-sided expert_fn failure")
            return expert_fn(eid, x)

        return ep_moe_forward_overlapped(
            plan,
            h,
            transports[rank],
            topk_ids=ids,
            topk_weights=w,
            expert_fn=_bad_expert,
            valid_mask=mask,
            output_dtype=dtype,
            num_chunks=2,
            max_inflight=2,
        ).output

    started = time.monotonic()
    with pytest.raises(EPPlanError):
        _run_threaded(world_size, _bad_expert_forward)
    assert time.monotonic() - started < 5.0
    _clean_retry()

    def _clean_backward(rank: int) -> EPBackwardResult:
        plan, sync_disp, sync_slots, sync_out, h, ids, w, mask, dy, branches = state[rank]
        return ep_moe_backward_overlapped(
            plan,
            sync_disp,
            grad_output=dy,
            slot_outputs=sync_slots,
            topk_ids=ids,
            topk_weights=w,
            expert_vjp_fn=expert_vjp_fn,
            valid_mask=mask,
            transport=transports[rank],
            other_branch_grads=branches,
            output_dtype=dtype,
            num_chunks=2,
            max_inflight=2,
        ).result

    def _bad_vjp_backward(rank: int) -> EPBackwardResult:
        plan, sync_disp, sync_slots, sync_out, h, ids, w, mask, dy, branches = state[rank]

        def _bad_vjp(eid: int, x: torch.Tensor, grad: torch.Tensor) -> torch.Tensor:
            if rank == 0:
                raise RuntimeError("injected one-sided expert_vjp failure")
            return expert_vjp_fn(eid, x, grad)

        return ep_moe_backward_overlapped(
            plan,
            sync_disp,
            grad_output=dy,
            slot_outputs=sync_slots,
            topk_ids=ids,
            topk_weights=w,
            expert_vjp_fn=_bad_vjp,
            valid_mask=mask,
            transport=transports[rank],
            other_branch_grads=branches,
            output_dtype=dtype,
            num_chunks=2,
            max_inflight=2,
        ).result

    started = time.monotonic()
    with pytest.raises(EPPlanError):
        _run_threaded(world_size, _bad_vjp_backward)
    assert time.monotonic() - started < 5.0
    clean_results = _run_threaded(world_size, _clean_backward)
    for rank, result in enumerate(clean_results):
        plan, sync_disp, sync_slots, sync_out, h, ids, w, mask, dy, branches = state[rank]
        golden = reference_single_device_moe_backward(
            h,
            ids,
            w,
            dy,
            expert_fn,
            expert_vjp_fn,
            mask,
            other_branch_grads=branches,
            output_dtype=dtype,
        )
        _assert_bitwise_equal(result.input_grad, golden.input_grad)


@pytest.mark.unit
def test_async_chunk_buffer_reuse_overlap_evidence_and_stats_single_rank() -> None:
    port = _find_free_port()
    dist.init_process_group(
        "gloo",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=0,
        world_size=1,
        timeout=timedelta(seconds=15),
    )
    try:
        transport = HCCLEPTransport(
            device="cpu",
            config=HCCLEPTransportConfig(max_inflight_ops=4, max_buffer_bytes=1 << 20),
        )
        num_experts = 4
        hidden_dim = 8
        top_k = 2
        dtype = torch.float32
        gen = torch.Generator().manual_seed(111)
        h = torch.randn(16, hidden_dim, generator=gen)
        ids = torch.randint(0, num_experts, (16, top_k), generator=gen, dtype=torch.int64)
        w = torch.rand(16, top_k, generator=gen)
        mask = torch.ones((16, top_k), dtype=torch.bool)
        expert_fn, _ = _make_experts(num_experts, hidden_dim, seed=111)
        topo = EPTopology.contiguous(num_experts, 1, 0)
        plan = build_ep_dispatch_plan(
            topo,
            ids,
            topk_weights=w,
            valid_mask=mask,
            hidden_dim=hidden_dim,
            dtype=dtype,
            transport=transport,
        )
        sync_disp = dispatch(plan, h, transport)
        sync_exp = apply_local_experts(sync_disp, expert_fn)
        sync_out = return_and_combine(plan, sync_exp, ids, w, mask, transport)
        samples: list[int] = []
        fwd = ep_moe_forward_overlapped(
            plan,
            h,
            transport,
            topk_ids=ids,
            topk_weights=w,
            expert_fn=expert_fn,
            valid_mask=mask,
            output_dtype=dtype,
            num_chunks=4,
            max_inflight=2,
            work_per_chunk=lambda call_idx, chunk_idx: samples.append(
                int(transport.stats().active_inflight_ops)
            ),
        )
        _assert_bitwise_equal(fwd.output, sync_out)
        dispatch_stats, return_stats = fwd.stats
        assert dispatch_stats.used_async
        assert dispatch_stats.active_chunks == 4
        assert dispatch_stats.max_inflight == 2
        assert dispatch_stats.buffer_allocations == 2
        assert dispatch_stats.buffer_reuses == 2
        assert dispatch_stats.peak_inflight_ops == 2
        assert dispatch_stats.work_calls == 4
        assert samples and max(samples) >= 1
        assert return_stats.used_async
        assert return_stats.buffer_allocations == 2
        assert return_stats.buffer_reuses >= 1
        assert dispatch_stats.to_dict()["direction"] == "dispatch"
    finally:
        dist.destroy_process_group()


@pytest.mark.unit
def test_direct_overlapped_dispatch_and_return_api_matches_sync() -> None:
    world_size = 2
    state, per_rank, expert_fn, _ = _build_forward_state(world_size, "balanced")
    fabric = SimulatedEPFabric(world_size)

    def _run_rank(rank: int) -> None:
        plan, sync_disp, sync_slots, sync_out, h, ids, w, mask, dy, branches = state[rank]
        del sync_slots, dy, branches
        transport = fabric.transport_for_rank(rank)
        disp = ops_dispatch_overlapped(plan, h, transport, num_chunks=2, max_inflight=2)
        _assert_bitwise_equal(disp.expert_inputs, sync_disp.expert_inputs)
        expert_outputs = apply_local_experts(disp, expert_fn)
        out = ops_return_and_combine_overlapped(
            plan,
            expert_outputs,
            ids,
            w,
            mask,
            transport,
            num_chunks=2,
            max_inflight=2,
        )
        _assert_bitwise_equal(out, sync_out)
        fwd = ops_forward_overlapped(
            plan,
            h,
            transport,
            topk_ids=ids,
            topk_weights=w,
            expert_fn=expert_fn,
            valid_mask=mask,
            num_chunks=2,
            max_inflight=2,
        )
        _assert_bitwise_equal(fwd.output, sync_out)

    _run_threaded(world_size, _run_rank)


class _CountingHCCLTransport(HCCLEPTransport):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.int_gather_calls = 0
        self.fixed_gather_calls = 0
        self.trusted_launch_calls = 0

    def all_gather_int64(self, local_vec: torch.Tensor) -> torch.Tensor:
        self.int_gather_calls += 1
        return super().all_gather_int64(local_vec)

    def all_gather_handshake_int64(self, local_vec: torch.Tensor) -> torch.Tensor:
        self.fixed_gather_calls += 1
        return super().all_gather_handshake_int64(local_vec)

    def all_to_all_async_trusted(self, *args, **kwargs):
        self.trusted_launch_calls += 1
        return super().all_to_all_async_trusted(*args, **kwargs)


@pytest.mark.unit
def test_overlap_handshake_fusion_and_trusted_chunk_launches() -> None:
    port = _find_free_port()
    dist.init_process_group(
        "gloo",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=0,
        world_size=1,
        timeout=timedelta(seconds=15),
    )
    try:
        transport = _CountingHCCLTransport(
            device="cpu",
            config=HCCLEPTransportConfig(max_inflight_ops=4, max_buffer_bytes=1 << 20),
        )
        num_experts = 4
        hidden_dim = 8
        top_k = 2
        num_tokens = 16
        dtype = torch.float32
        gen = torch.Generator().manual_seed(222)
        h = torch.randn(num_tokens, hidden_dim, generator=gen)
        ids = torch.randint(0, num_experts, (num_tokens, top_k), generator=gen, dtype=torch.int64)
        w = torch.rand(num_tokens, top_k, generator=gen)
        mask = torch.ones((num_tokens, top_k), dtype=torch.bool)
        dy = torch.randn(num_tokens, hidden_dim, generator=gen)
        expert_fn, expert_vjp_fn = _make_experts(num_experts, hidden_dim, seed=222)
        topo = EPTopology.contiguous(num_experts, 1, 0)
        plan = build_ep_dispatch_plan(
            topo,
            ids,
            topk_weights=w,
            valid_mask=mask,
            hidden_dim=hidden_dim,
            dtype=dtype,
            transport=transport,
        )
        dispatch_plan = build_ep_overlap_plan(
            plan, direction="dispatch", num_chunks=3, max_inflight=2
        )
        return_plan = build_ep_overlap_plan(plan, direction="return", num_chunks=3, max_inflight=2)
        capture = _CaptureCombine()
        fwd = ep_moe_forward_overlapped(
            plan,
            h,
            transport,
            topk_ids=ids,
            topk_weights=w,
            expert_fn=expert_fn,
            valid_mask=mask,
            combine_adapter=capture,
            output_dtype=dtype,
            num_chunks=3,
            max_inflight=2,
            dispatch_overlap_plan=dispatch_plan,
            return_overlap_plan=return_plan,
        )
        assert capture.slots is not None
        # Plan build + first dispatch/return wrapper handshake use the normal
        # gather; the second dispatch handshake and final post use the fast gather.
        assert transport.int_gather_calls == 3
        assert transport.fixed_gather_calls == 2
        forward_trusted = sum(s.active_chunks for s in fwd.stats)
        assert transport.trusted_launch_calls == forward_trusted == 6

        bwd = ep_moe_backward_overlapped(
            plan,
            fwd.dispatch_result,
            grad_output=dy,
            slot_outputs=capture.slots,
            topk_ids=ids,
            topk_weights=w,
            expert_vjp_fn=expert_vjp_fn,
            valid_mask=mask,
            transport=transport,
            output_dtype=dtype,
            num_chunks=3,
            max_inflight=2,
            dispatch_overlap_plan=dispatch_plan,
            return_overlap_plan=return_plan,
        )
        # Backward wrapper validates its first handshake with the normal gather;
        # the return handshake and final post use the fast gather.
        assert transport.int_gather_calls == 4
        assert transport.fixed_gather_calls == 4
        backward_trusted = sum(s.active_chunks for s in bwd.stats)
        assert backward_trusted == 6
        assert transport.trusted_launch_calls == forward_trusted + backward_trusted
        golden = reference_single_device_moe_backward(
            h,
            ids,
            w,
            dy,
            expert_fn,
            expert_vjp_fn,
            mask,
            output_dtype=dtype,
        )
        _assert_bitwise_equal(bwd.result.input_grad, golden.input_grad)
        with pytest.raises(EPPlanError):
            ep_moe_forward_overlapped(
                plan,
                h,
                transport,
                topk_ids=ids,
                topk_weights=w,
                expert_fn=expert_fn,
                valid_mask=mask,
                combine_adapter=_CaptureCombine(),
                output_dtype=dtype,
                num_chunks=3,
                max_inflight=2,
                dispatch_overlap_plan=return_plan,
                return_overlap_plan=return_plan,
            )
    finally:
        dist.destroy_process_group()


# ---------------------------------------------------------------------------
# 5. Gloo async overlap: parity, overlap evidence, buffer reuse, topologies
# ---------------------------------------------------------------------------


def _worker_gloo_overlap(rank: int, port: int) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group(
        "gloo",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=30),
    )
    try:
        transport = HCCLEPTransport(
            device="cpu",
            config=HCCLEPTransportConfig(max_inflight_ops=4),
        )
        num_experts = 6
        hidden_dim = 16
        top_k = 2
        expert_fn, expert_vjp_fn = _make_experts(num_experts, hidden_dim, seed=808)
        topo = EPTopology.contiguous(num_experts, 2, rank)
        topologies = (
            ("single_node", NodeTopology.single_node(2)),
            ("two_nodes", NodeTopology.from_ranks_per_node(2, 1)),
        )
        for dtype in (torch.float32, torch.bfloat16):
            for scenario in ("balanced", "masked", "empty_expert", "empty_rank"):
                per_rank = _make_data(scenario, 2, num_experts, hidden_dim, top_k, dtype)
                h, ids, w, mask, dy, branches = per_rank[rank]
                plan = build_ep_dispatch_plan(
                    topo,
                    ids,
                    topk_weights=w,
                    valid_mask=mask,
                    hidden_dim=hidden_dim,
                    dtype=dtype,
                    combine_order="expert_id",
                    transport=transport,
                )
                sync_disp = dispatch(plan, h, transport)
                sync_exp = apply_local_experts(sync_disp, expert_fn)
                sync_capture = _CaptureCombine()
                sync_out = return_and_combine(
                    plan, sync_exp, ids, w, mask, transport, combine_adapter=sync_capture
                )
                assert sync_capture.slots is not None
                golden_fwd = reference_single_device_moe_forward(h, ids, w, mask, expert_fn)
                _assert_bitwise_equal(sync_out, golden_fwd)
                sync_bwd = ep_moe_backward(
                    plan,
                    sync_disp,
                    grad_output=dy,
                    slot_outputs=sync_capture.slots,
                    topk_ids=ids,
                    topk_weights=w,
                    expert_vjp_fn=expert_vjp_fn,
                    valid_mask=mask,
                    transport=transport,
                    other_branch_grads=branches,
                    output_dtype=dtype,
                )
                golden_bwd = reference_single_device_moe_backward(
                    h,
                    ids,
                    w,
                    dy,
                    expert_fn,
                    expert_vjp_fn,
                    mask,
                    other_branch_grads=branches,
                    output_dtype=dtype,
                )
                _assert_bitwise_equal(sync_bwd.input_grad, golden_bwd.input_grad)

                for topo_name, node_topo in topologies:

                    def shared(x: torch.Tensor, _dtype=dtype) -> torch.Tensor:
                        return (x.to(torch.float32) * 0.25).to(_dtype)

                    work_samples: list[int] = []
                    capture = _CaptureCombine()
                    fwd = ep_moe_forward_overlapped(
                        plan,
                        h,
                        transport,
                        topk_ids=ids,
                        topk_weights=w,
                        expert_fn=expert_fn,
                        valid_mask=mask,
                        combine_adapter=capture,
                        output_dtype=dtype,
                        num_chunks=4,
                        node_topology=node_topo,
                        max_inflight=2,
                        shared_branch_fn=shared,
                        work_per_chunk=lambda call_idx, chunk_idx, _s=work_samples: _s.append(
                            int(transport.stats().active_inflight_ops)
                        ),
                    )
                    _assert_bitwise_equal(fwd.output, sync_out)
                    _assert_bitwise_equal(fwd.shared_output, shared(h))
                    _assert_bitwise_equal(
                        fwd.dispatch_result.expert_inputs, sync_disp.expert_inputs
                    )
                    assert capture.slots is not None
                    _assert_bitwise_equal(capture.slots, sync_capture.slots)
                    assert len(fwd.stats) == 2
                    assert any(s.used_async for s in fwd.stats)
                    if any(s.active_chunks for s in fwd.stats):
                        assert max(work_samples) >= 1
                    dispatch_stats, return_stats = fwd.stats
                    assert dispatch_stats.buffer_allocations <= 2
                    assert dispatch_stats.peak_inflight_ops <= 2
                    if topo_name == "single_node":
                        assert dispatch_stats.cross_node_bytes == 0
                        assert return_stats.cross_node_bytes == 0
                    else:
                        row_bytes = hidden_dim * torch.empty((), dtype=dtype).element_size()
                        expected_dispatch_cross = (
                            sum(
                                c
                                for dst, c in enumerate(plan.mappings.send_rank_counts)
                                if dst != rank
                            )
                            + sum(
                                c
                                for src, c in enumerate(plan.mappings.recv_rank_counts)
                                if src != rank
                            )
                        ) * row_bytes
                        assert dispatch_stats.cross_node_bytes == expected_dispatch_cross
                        assert dispatch_stats.cross_node_bytes > 0
                        assert return_stats.cross_node_bytes == (expected_dispatch_cross)

                    bwd_work_samples: list[int] = []
                    bwd = ep_moe_backward_overlapped(
                        plan,
                        fwd.dispatch_result,
                        grad_output=dy,
                        slot_outputs=capture.slots,
                        topk_ids=ids,
                        topk_weights=w,
                        expert_vjp_fn=expert_vjp_fn,
                        valid_mask=mask,
                        transport=transport,
                        other_branch_grads=branches,
                        output_dtype=dtype,
                        num_chunks=3,
                        node_topology=node_topo,
                        max_inflight=2,
                        work_per_chunk=lambda call_idx, chunk_idx, _s=bwd_work_samples: _s.append(
                            int(transport.stats().active_inflight_ops)
                        ),
                    )
                    _assert_bitwise_equal(bwd.result.input_grad, sync_bwd.input_grad)
                    _assert_bitwise_equal(bwd.result.routed_input_grad, sync_bwd.routed_input_grad)
                    _assert_bitwise_equal(bwd.result.slot_output_grads, sync_bwd.slot_output_grads)
                    _assert_bitwise_equal(bwd.result.slot_input_grads, sync_bwd.slot_input_grads)
                    _assert_bitwise_equal(bwd.result.topk_weight_grad, sync_bwd.topk_weight_grad)
                    _assert_bitwise_equal(bwd.result.input_grad, golden_bwd.input_grad)
                    assert len(bwd.stats) == 2
                    assert [s.direction for s in bwd.stats] == ["dispatch", "return"]
                    assert any(s.used_async for s in bwd.stats)
                    if bwd_work_samples:
                        assert max(bwd_work_samples) >= 1

        # Unilateral errors, work errors, and config mismatch over real Gloo HCCLEPTransport.
        per_rank = _make_data("balanced", 2, num_experts, hidden_dim, top_k, torch.float32)
        h, ids, w, mask, dy, branches = per_rank[rank]
        plan = build_ep_dispatch_plan(
            topo,
            ids,
            topk_weights=w,
            valid_mask=mask,
            hidden_dim=hidden_dim,
            dtype=torch.float32,
            transport=transport,
        )
        sync_disp = dispatch(plan, h, transport)
        sync_exp = apply_local_experts(sync_disp, expert_fn)
        sync_capture = _CaptureCombine()
        sync_out = return_and_combine(
            plan, sync_exp, ids, w, mask, transport, combine_adapter=sync_capture
        )
        assert sync_capture.slots is not None
        sync_bwd = ep_moe_backward(
            plan,
            sync_disp,
            grad_output=dy,
            slot_outputs=sync_capture.slots,
            topk_ids=ids,
            topk_weights=w,
            expert_vjp_fn=expert_vjp_fn,
            valid_mask=mask,
            transport=transport,
            other_branch_grads=branches,
        )
        overlap_ctx_capture = _CaptureCombine()
        overlap_ctx_fwd = ep_moe_forward_overlapped(
            plan,
            h,
            transport,
            topk_ids=ids,
            topk_weights=w,
            expert_fn=expert_fn,
            valid_mask=mask,
            combine_adapter=overlap_ctx_capture,
            output_dtype=torch.float32,
            num_chunks=2,
            max_inflight=2,
        )
        assert overlap_ctx_capture.slots is not None

        def _bwd_call(
            num_chunks: int = 2,
            bad_dy: torch.Tensor | None = None,
            work=None,
            vjp=expert_vjp_fn,
            max_inflight: int = 2,
        ):
            return ep_moe_backward_overlapped(
                plan,
                overlap_ctx_fwd.dispatch_result,
                grad_output=dy if bad_dy is None else bad_dy,
                slot_outputs=overlap_ctx_capture.slots,
                topk_ids=ids,
                topk_weights=w,
                expert_vjp_fn=vjp,
                valid_mask=mask,
                transport=transport,
                other_branch_grads=branches,
                num_chunks=num_chunks,
                max_inflight=max_inflight,
                work_per_chunk=work,
            )

        def _fwd_call(expert=expert_fn, max_inflight: int = 2):
            return ep_moe_forward_overlapped(
                plan,
                h,
                transport,
                topk_ids=ids,
                topk_weights=w,
                expert_fn=expert,
                valid_mask=mask,
                output_dtype=torch.float32,
                num_chunks=2,
                max_inflight=max_inflight,
            )

        # Rank that owns at least one receiving local expert (identical on all ranks).
        col_sums = [sum(plan.global_send_matrix[src][dst] for src in range(2)) for dst in range(2)]
        fail_rank = next(r for r, count in enumerate(col_sums) if count > 0)

        retry = _bwd_call()
        _assert_bitwise_equal(retry.result.input_grad, sync_bwd.input_grad)

        with pytest.raises(EPPlanError):
            _bwd_call(bad_dy=(dy[:1] if rank == 1 else dy))
        _assert_bitwise_equal(_bwd_call().result.input_grad, sync_bwd.input_grad)

        with pytest.raises(EPPlanError):
            _bwd_call(num_chunks=(2 if rank == 0 else 1))
        _assert_bitwise_equal(_bwd_call().result.input_grad, sync_bwd.input_grad)

        # One-sided max_inflight=0 on backend/forward paths must abort atomically.
        started = time.monotonic()
        with pytest.raises(EPPlanError):
            _bwd_call(max_inflight=(0 if rank == 0 else 2))
        assert time.monotonic() - started < 5.0
        _assert_bitwise_equal(_bwd_call().result.input_grad, sync_bwd.input_grad)

        started = time.monotonic()
        with pytest.raises(EPPlanError):
            _fwd_call(max_inflight=(0 if rank == 0 else 2))
        assert time.monotonic() - started < 5.0
        _assert_bitwise_equal(_fwd_call().output, sync_out)

        # One-sided expert_fn failure during forward must not hang the peer.
        def _bad_expert(eid: int, x: torch.Tensor) -> torch.Tensor:
            if rank == fail_rank:
                raise RuntimeError("injected one-sided expert_fn failure")
            return expert_fn(eid, x)

        started = time.monotonic()
        with pytest.raises(EPPlanError):
            _fwd_call(expert=_bad_expert)
        assert time.monotonic() - started < 5.0
        _assert_bitwise_equal(_fwd_call().output, sync_out)

        # One-sided expert_vjp failure during backward must not hang the peer.
        def _bad_vjp(eid: int, x: torch.Tensor, grad: torch.Tensor) -> torch.Tensor:
            if rank == fail_rank:
                raise RuntimeError("injected one-sided expert_vjp failure")
            return expert_vjp_fn(eid, x, grad)

        started = time.monotonic()
        with pytest.raises(EPPlanError):
            _bwd_call(vjp=_bad_vjp)
        assert time.monotonic() - started < 5.0
        _assert_bitwise_equal(_bwd_call().result.input_grad, sync_bwd.input_grad)

        def _bad_work(call_idx: int, chunk_idx: int) -> None:
            del call_idx, chunk_idx
            if rank == 0:
                raise RuntimeError("injected work failure")

        started = time.monotonic()
        with pytest.raises(EPPlanError):
            _bwd_call(work=_bad_work)
        assert time.monotonic() - started < 10.0
        _assert_bitwise_equal(_bwd_call().result.input_grad, sync_bwd.input_grad)

        # Wrong-stage unified handshake: overlap wrapper pre-meta vs forward dispatch.
        wrong_stage_failed = False
        try:
            if rank == 0:
                ov_plan = build_ep_overlap_plan(
                    plan, direction="dispatch", num_chunks=2, max_inflight=2
                )
                wrapper = ChunkedEPTransport(
                    plan,
                    transport,
                    overlap_plans=(ov_plan,),
                    directions=("dispatch",),
                    max_inflight=2,
                )
                send_buf = torch.zeros(
                    (sum(plan.mappings.send_rank_counts), hidden_dim),
                    dtype=torch.float32,
                )
                wrapper.all_to_all_v(
                    send_buf,
                    plan.mappings.send_rank_counts,
                    plan.mappings.recv_rank_counts,
                )
            else:
                dispatch(plan, h, transport)
        except EPPlanError:
            wrong_stage_failed = True
        assert wrong_stage_failed
        dist.barrier()
        retry_disp = dispatch(plan, h, transport)
        _assert_bitwise_equal(
            retry_disp.expert_inputs, overlap_ctx_fwd.dispatch_result.expert_inputs
        )
        dist.barrier()
    finally:
        dist.destroy_process_group()


@pytest.mark.ws2
@pytest.mark.skipif(_EXTERNAL_WORLD_SIZE != 1, reason="Self-spawns 2-rank Gloo processes")
def test_gloo_async_overlap_parity_and_errors() -> None:
    port = _find_free_port()
    mp.spawn(_worker_gloo_overlap, args=(port,), nprocs=2, join=True)


def _worker_gloo_topologies(rank: int, port: int) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group(
        "gloo",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=4,
        timeout=timedelta(seconds=30),
    )
    try:
        transport = TorchDistributedEPTransport(device="cpu")
        num_experts = 8
        hidden_dim = 16
        top_k = 2
        dtype = torch.float32
        expert_fn, expert_vjp_fn = _make_experts(num_experts, hidden_dim, seed=909)
        topo = EPTopology.contiguous(num_experts, 4, rank)
        per_rank = _make_data("masked", 4, num_experts, hidden_dim, top_k, dtype)
        h, ids, w, mask, dy, branches = per_rank[rank]
        plan = build_ep_dispatch_plan(
            topo,
            ids,
            topk_weights=w,
            valid_mask=mask,
            hidden_dim=hidden_dim,
            dtype=dtype,
            transport=transport,
        )
        sync_disp = dispatch(plan, h, transport)
        sync_exp = apply_local_experts(sync_disp, expert_fn)
        sync_capture = _CaptureCombine()
        sync_out = return_and_combine(
            plan, sync_exp, ids, w, mask, transport, combine_adapter=sync_capture
        )
        assert sync_capture.slots is not None
        sync_bwd = ep_moe_backward(
            plan,
            sync_disp,
            grad_output=dy,
            slot_outputs=sync_capture.slots,
            topk_ids=ids,
            topk_weights=w,
            expert_vjp_fn=expert_vjp_fn,
            valid_mask=mask,
            transport=transport,
            other_branch_grads=branches,
            output_dtype=dtype,
        )
        outputs = {}
        cross_bytes = {}
        for name, node_topo in (
            ("1node", NodeTopology.from_ranks_per_node(4, 4)),
            ("2node", NodeTopology.from_ranks_per_node(4, 2)),
            ("4node", NodeTopology.from_ranks_per_node(4, 1)),
        ):
            fwd = ep_moe_forward_overlapped(
                plan,
                h,
                transport,
                topk_ids=ids,
                topk_weights=w,
                expert_fn=expert_fn,
                valid_mask=mask,
                output_dtype=dtype,
                num_chunks=3,
                node_topology=node_topo,
                max_inflight=2,
            )
            bwd = ep_moe_backward_overlapped(
                plan,
                sync_disp,
                grad_output=dy,
                slot_outputs=sync_capture.slots,
                topk_ids=ids,
                topk_weights=w,
                expert_vjp_fn=expert_vjp_fn,
                valid_mask=mask,
                transport=transport,
                other_branch_grads=branches,
                output_dtype=dtype,
                num_chunks=2,
                node_topology=node_topo,
                max_inflight=2,
            )
            _assert_bitwise_equal(fwd.output, sync_out)
            _assert_bitwise_equal(bwd.result.input_grad, sync_bwd.input_grad)
            _assert_bitwise_equal(bwd.result.topk_weight_grad, sync_bwd.topk_weight_grad)
            outputs[name] = fwd.output
            cross_bytes[name] = sum(s.cross_node_bytes for s in fwd.stats)
            assert fwd.stats[0].num_nodes == node_topo.num_nodes
        assert cross_bytes["1node"] == 0
        assert cross_bytes["2node"] > 0
        assert cross_bytes["4node"] >= cross_bytes["2node"]
        _assert_bitwise_equal(outputs["4node"], outputs["1node"])
        _assert_bitwise_equal(outputs["2node"], outputs["1node"])
        dist.barrier()
    finally:
        dist.destroy_process_group()


@pytest.mark.ws2
@pytest.mark.skipif(_EXTERNAL_WORLD_SIZE != 1, reason="Self-spawns 4-rank Gloo processes")
def test_gloo_cross_node_topologies_independently() -> None:
    port = _find_free_port()
    mp.spawn(_worker_gloo_topologies, args=(port,), nprocs=4, join=True)


def _worker_gloo_handshake_poison_and_serialization(rank: int, port: int) -> None:
    import threading

    dist.init_process_group(
        "gloo",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=10),
    )
    try:
        transport = HCCLEPTransport(
            device="cpu",
            config=HCCLEPTransportConfig(max_inflight_ops=4, max_buffer_bytes=1 << 20),
        )
        # 1. Verify serialization on _group_init_state(group).init_lock.
        vec = torch.tensor([rank, rank + 10, 42], dtype=torch.int64)
        state = _group_init_state(transport.group)
        if rank == 0:
            lock_acquired = threading.Event()
            call_done = threading.Event()
            result_box: list[torch.Tensor] = []

            def _run_handshake() -> None:
                lock_acquired.wait(timeout=5.0)
                result_box.append(transport.all_gather_handshake_int64(vec))
                call_done.set()

            t = threading.Thread(target=_run_handshake)
            with state.init_lock:
                t.start()
                lock_acquired.set()
                time.sleep(0.15)
                assert not call_done.is_set(), (
                    "all_gather_handshake_int64 bypassed _serialized_on_group init_lock"
                )
            t.join(timeout=5.0)
            assert call_done.is_set()
            gathered = result_box[0]
        else:
            gathered = transport.all_gather_handshake_int64(vec)
        assert gathered.shape == (2, 3)
        assert gathered[0].tolist() == [0, 10, 42]
        assert gathered[1].tolist() == [1, 11, 42]

        # 2. Verify fail-closed on _poisoned BEFORE issuing dist.all_gather.
        transport._poison_fail_closed("injected_handshake_poison")
        orig_all_gather = dist.all_gather
        called = {"count": 0}

        def _forbid_all_gather(*args, **kwargs):
            called["count"] += 1
            return orig_all_gather(*args, **kwargs)

        dist.all_gather = _forbid_all_gather
        try:
            t0 = time.monotonic()
            with pytest.raises(EPTransportError, match="poisoned"):
                transport.all_gather_handshake_int64(vec)
            assert time.monotonic() - t0 < 5.0
            assert called["count"] == 0
        finally:
            dist.all_gather = orig_all_gather
        dist.barrier()
    finally:
        dist.destroy_process_group()


@pytest.mark.ws2
def test_gloo_handshake_int64_poison_and_serialization() -> None:
    port = _find_free_port()
    mp.spawn(_worker_gloo_handshake_poison_and_serialization, args=(port,), nprocs=2, join=True)


def _worker_gloo_unilateral_trusted_failures(rank: int, port: int) -> None:
    import rl_engine.distributed.algorithms.expert_parallel_overlap as ep_ov

    dist.init_process_group(
        "gloo",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=10),
    )
    try:
        num_experts = 4
        hidden_dim = 8
        top_k = 2
        dtype = torch.float32
        per_rank = _make_data("skew", 2, num_experts, hidden_dim, top_k, dtype)
        h, ids, w, mask, dy, branches = per_rank[rank]
        expert_fn, expert_vjp_fn = _make_experts(num_experts, hidden_dim, seed=555)
        topo = EPTopology.contiguous(num_experts, 2, rank)
        base_transport = HCCLEPTransport(
            device="cpu",
            config=HCCLEPTransportConfig(max_inflight_ops=4, max_buffer_bytes=1 << 20),
        )
        plan = build_ep_dispatch_plan(
            topo,
            ids,
            topk_weights=w,
            valid_mask=mask,
            hidden_dim=hidden_dim,
            dtype=dtype,
            transport=base_transport,
        )
        sync_disp = dispatch(plan, h, base_transport)
        sync_exp = apply_local_experts(sync_disp, expert_fn)
        sync_capture = _CaptureCombine()
        sync_out = return_and_combine(
            plan, sync_exp, ids, w, mask, base_transport, combine_adapter=sync_capture
        )
        assert sync_capture.slots is not None
        sync_bwd = ep_moe_backward(
            plan,
            sync_disp,
            grad_output=dy,
            slot_outputs=sync_capture.slots,
            topk_ids=ids,
            topk_weights=w,
            expert_vjp_fn=expert_vjp_fn,
            valid_mask=mask,
            transport=base_transport,
            other_branch_grads=branches,
            output_dtype=dtype,
        )

        # (i) Unilateral asymmetric max_buffer_bytes fails closed promptly on both ranks.
        asym_transport = HCCLEPTransport(
            device="cpu",
            config=HCCLEPTransportConfig(
                max_inflight_ops=4,
                max_buffer_bytes=128 if rank == 0 else (1 << 20),
            ),
        )
        t0 = time.monotonic()
        with pytest.raises(EPPlanError):
            ep_moe_forward_overlapped(
                plan,
                h,
                asym_transport,
                topk_ids=ids,
                topk_weights=w,
                expert_fn=expert_fn,
                valid_mask=mask,
                output_dtype=dtype,
                num_chunks=2,
                max_inflight=2,
            )
        assert time.monotonic() - t0 < 5.0
        t0 = time.monotonic()
        with pytest.raises(EPPlanError):
            ep_moe_backward_overlapped(
                plan,
                sync_disp,
                grad_output=dy,
                slot_outputs=sync_capture.slots,
                topk_ids=ids,
                topk_weights=w,
                expert_vjp_fn=expert_vjp_fn,
                valid_mask=mask,
                transport=asym_transport,
                other_branch_grads=branches,
                output_dtype=dtype,
                num_chunks=2,
                max_inflight=2,
            )
        assert time.monotonic() - t0 < 5.0

        # (ii) Unilateral active lease / in-flight bytes on rank 0 fails closed on both ranks
        # without hanging, and clean same-group retry succeeds with exact bitwise parity.
        pool = EPBufferPool(device="cpu", max_bytes=1 << 20)
        budget = 4096
        tight_transport = HCCLEPTransport(
            device="cpu",
            buffer_pool=pool,
            config=HCCLEPTransportConfig(max_inflight_ops=4, max_buffer_bytes=budget),
        )
        lease = pool.acquire(3600)
        dummy_send = torch.ones((2, 1), dtype=torch.float32)
        inflight_h = tight_transport.all_to_all_async(dummy_send, [1, 1], [1, 1], recv_lease=lease)
        if rank == 1:
            inflight_h.wait()
            inflight_h.release()
            lease.release()
        t0 = time.monotonic()
        with pytest.raises(EPPlanError):
            ep_moe_forward_overlapped(
                plan,
                h,
                tight_transport,
                topk_ids=ids,
                topk_weights=w,
                expert_fn=expert_fn,
                valid_mask=mask,
                output_dtype=dtype,
                num_chunks=2,
                max_inflight=2,
            )
        assert time.monotonic() - t0 < 5.0
        t0 = time.monotonic()
        with pytest.raises(EPPlanError):
            ep_moe_backward_overlapped(
                plan,
                sync_disp,
                grad_output=dy,
                slot_outputs=sync_capture.slots,
                topk_ids=ids,
                topk_weights=w,
                expert_vjp_fn=expert_vjp_fn,
                valid_mask=mask,
                transport=tight_transport,
                other_branch_grads=branches,
                output_dtype=dtype,
                num_chunks=2,
                max_inflight=2,
            )
        assert time.monotonic() - t0 < 5.0
        assert not tight_transport.poisoned
        if rank == 0:
            inflight_h.wait()
            inflight_h.release()
            lease.release()
        fwd_retry = ep_moe_forward_overlapped(
            plan,
            h,
            tight_transport,
            topk_ids=ids,
            topk_weights=w,
            expert_fn=expert_fn,
            valid_mask=mask,
            output_dtype=dtype,
            num_chunks=2,
            max_inflight=2,
        )
        _assert_bitwise_equal(fwd_retry.output, sync_out)
        bwd_retry = ep_moe_backward_overlapped(
            plan,
            sync_disp,
            grad_output=dy,
            slot_outputs=sync_capture.slots,
            topk_ids=ids,
            topk_weights=w,
            expert_vjp_fn=expert_vjp_fn,
            valid_mask=mask,
            transport=tight_transport,
            other_branch_grads=branches,
            output_dtype=dtype,
            num_chunks=2,
            max_inflight=2,
        )
        _assert_bitwise_equal(bwd_retry.result.input_grad, sync_bwd.input_grad)
        _assert_bitwise_equal(bwd_retry.result.topk_weight_grad, sync_bwd.topk_weight_grad)

        # (iii) Unilateral prep/allocation failure on rank 0 fails closed on both ranks
        # without poisoning, and clean same-group retry succeeds with exact bitwise parity.
        orig_prealloc = ep_ov._preallocate_chunk_buffers
        if rank == 0:
            def _fail_prealloc(*args, **kwargs):
                raise RuntimeError("simulated rank0 prep OOM")

            ep_ov._preallocate_chunk_buffers = _fail_prealloc
        try:
            t0 = time.monotonic()
            with pytest.raises(EPPlanError):
                ep_moe_forward_overlapped(
                    plan,
                    h,
                    base_transport,
                    topk_ids=ids,
                    topk_weights=w,
                    expert_fn=expert_fn,
                    valid_mask=mask,
                    output_dtype=dtype,
                    num_chunks=2,
                    max_inflight=2,
                )
            assert time.monotonic() - t0 < 5.0
            t0 = time.monotonic()
            with pytest.raises(EPPlanError):
                ep_moe_backward_overlapped(
                    plan,
                    sync_disp,
                    grad_output=dy,
                    slot_outputs=sync_capture.slots,
                    topk_ids=ids,
                    topk_weights=w,
                    expert_vjp_fn=expert_vjp_fn,
                    valid_mask=mask,
                    transport=base_transport,
                    other_branch_grads=branches,
                    output_dtype=dtype,
                    num_chunks=2,
                    max_inflight=2,
                )
            assert time.monotonic() - t0 < 5.0
        finally:
            ep_ov._preallocate_chunk_buffers = orig_prealloc
        assert not base_transport.poisoned
        fwd_after_oom = ep_moe_forward_overlapped(
            plan,
            h,
            base_transport,
            topk_ids=ids,
            topk_weights=w,
            expert_fn=expert_fn,
            valid_mask=mask,
            output_dtype=dtype,
            num_chunks=2,
            max_inflight=2,
        )
        _assert_bitwise_equal(fwd_after_oom.output, sync_out)
        bwd_after_oom = ep_moe_backward_overlapped(
            plan,
            sync_disp,
            grad_output=dy,
            slot_outputs=sync_capture.slots,
            topk_ids=ids,
            topk_weights=w,
            expert_vjp_fn=expert_vjp_fn,
            valid_mask=mask,
            transport=base_transport,
            other_branch_grads=branches,
            output_dtype=dtype,
            num_chunks=2,
            max_inflight=2,
        )
        _assert_bitwise_equal(bwd_after_oom.result.input_grad, sync_bwd.input_grad)
        _assert_bitwise_equal(bwd_after_oom.result.topk_weight_grad, sync_bwd.topk_weight_grad)

        # (iv) Unilateral _poisoned on rank 0 fails closed on both ranks promptly.
        poisoned_transport = HCCLEPTransport(
            device="cpu",
            config=HCCLEPTransportConfig(max_inflight_ops=4, max_buffer_bytes=1 << 20),
        )
        if rank == 0:
            poisoned_transport._poison_fail_closed("rank0_injected_poison")
        t0 = time.monotonic()
        with pytest.raises(EPTransportError):
            ep_moe_forward_overlapped(
                plan,
                h,
                poisoned_transport,
                topk_ids=ids,
                topk_weights=w,
                expert_fn=expert_fn,
                valid_mask=mask,
                output_dtype=dtype,
                num_chunks=2,
                max_inflight=2,
            )
        assert time.monotonic() - t0 < 5.0
        t0 = time.monotonic()
        with pytest.raises(EPTransportError):
            ep_moe_backward_overlapped(
                plan,
                sync_disp,
                grad_output=dy,
                slot_outputs=sync_capture.slots,
                topk_ids=ids,
                topk_weights=w,
                expert_vjp_fn=expert_vjp_fn,
                valid_mask=mask,
                transport=poisoned_transport,
                other_branch_grads=branches,
                output_dtype=dtype,
                num_chunks=2,
                max_inflight=2,
            )
        assert time.monotonic() - t0 < 5.0
        dist.barrier()
    finally:
        dist.destroy_process_group()


@pytest.mark.ws2
def test_gloo_unilateral_trusted_failures_fail_closed_and_retry() -> None:
    port = _find_free_port()
    mp.spawn(_worker_gloo_unilateral_trusted_failures, args=(port,), nprocs=2, join=True)


class _FailOnSecondChunkTransport(HCCLEPTransport):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.launch_count = 0

    def all_to_all_async_trusted(self, *args, **kwargs):
        self.launch_count += 1
        if self.launch_count == 2:
            raise RuntimeError("injected mid-loop chunk 1 failure")
        return super().all_to_all_async_trusted(*args, **kwargs)


def _worker_gloo_mid_loop_chunk_failure(rank: int, port: int) -> None:
    from rl_engine.distributed.algorithms.expert_parallel_overlap import _run_chunked_all_to_all

    dist.init_process_group(
        "gloo",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=10),
    )
    try:
        pool = EPBufferPool(device="cpu", max_bytes=1 << 20)
        transport = _FailOnSecondChunkTransport(
            device="cpu",
            buffer_pool=pool,
            config=HCCLEPTransportConfig(max_inflight_ops=4, max_buffer_bytes=1 << 20),
        )
        num_experts = 4
        hidden_dim = 8
        top_k = 2
        dtype = torch.float32
        per_rank = _make_data("normal", 2, num_experts, hidden_dim, top_k, dtype)
        h, ids, w, mask, _, _ = per_rank[rank]
        topo = EPTopology.contiguous(num_experts, 2, rank)
        plan = build_ep_dispatch_plan(
            topo,
            ids,
            topk_weights=w,
            valid_mask=mask,
            hidden_dim=hidden_dim,
            dtype=dtype,
            transport=transport,
        )
        overlap_plan = build_ep_overlap_plan(
            plan, direction="dispatch", num_chunks=3, max_inflight=2
        )
        total_send = overlap_plan.total_send_rows
        send_bytes = max(1, total_send * hidden_dim * 4)
        send_lease = pool.acquire(send_bytes)
        send_buf = send_lease.view_as((total_send, hidden_dim), dtype)
        send_buf.fill_(float(rank + 1))

        with pytest.raises(RuntimeError, match="injected mid-loop chunk 1 failure"):
            _run_chunked_all_to_all(
                overlap_plan,
                transport,
                send_buf,
                out_device=torch.device("cpu"),
                call_index=0,
                work_per_chunk=None,
                allow_trusted=True,
            )
        assert transport.launch_count == 2
        stats = transport.stats()
        assert stats.active_inflight_ops == 0
        assert stats.active_buffer_bytes == 0
        assert not send_lease.in_flight
        send_lease.release()
        assert pool.active_bytes == 0
        dist.barrier()
    finally:
        dist.destroy_process_group()


@pytest.mark.ws2
def test_gloo_mid_loop_chunk_failure_drains_pending_handles_and_leases() -> None:
    port = _find_free_port()
    mp.spawn(_worker_gloo_mid_loop_chunk_failure, args=(port,), nprocs=2, join=True)


# ---------------------------------------------------------------------------
# 6. torch_npu-gated 2-NPU HCCL overlap test
# ---------------------------------------------------------------------------


def _hccl_2npu_overlap_worker(rank: int, port: int) -> None:
    import torch_npu  # noqa: F401

    torch.npu.set_device(rank)
    device = torch.device("npu", rank)
    dist.init_process_group(
        backend="hccl",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=2,
        timeout=timedelta(minutes=3),
    )
    try:
        transport = HCCLEPTransport(
            device=device,
            config=HCCLEPTransportConfig(max_inflight_ops=4, use_dedicated_stream=True),
        )
        num_experts = 8
        hidden_dim = 32
        dtype = torch.bfloat16
        topo = EPTopology.contiguous(num_experts, 2, rank)
        expert_fn, expert_vjp_fn = _make_experts(num_experts, hidden_dim, seed=919)
        gen = torch.Generator().manual_seed(2026 + rank)
        h_cpu = torch.randn(6, hidden_dim, generator=gen, dtype=torch.float32).to(dtype)
        ids_cpu = torch.tensor([[7, 0], [3, 4], [5, 1], [2, 6], [4, 0], [1, -1]], dtype=torch.int64)
        w_cpu = torch.tensor(
            [[0.6, 0.4], [0.3, 0.7], [0.5, 0.5], [0.2, 0.8], [0.9, 0.1], [1.0, 0.0]],
            dtype=dtype,
        )
        m_cpu = torch.tensor(
            [
                [True, True],
                [True, True],
                [True, True],
                [True, True],
                [True, True],
                [True, False],
            ],
            dtype=torch.bool,
        )
        dy_cpu = torch.randn(6, hidden_dim, generator=gen, dtype=torch.float32).to(dtype)
        branches_cpu = (torch.randn(6, hidden_dim, generator=gen, dtype=torch.float32).to(dtype),)
        h = h_cpu.to(device)
        ids = ids_cpu.to(device)
        w = w_cpu.to(device)
        mask = m_cpu.to(device)
        dy = dy_cpu.to(device)
        branches = tuple(b.to(device) for b in branches_cpu)
        node_topo = NodeTopology.from_ranks_per_node(2, 1)
        plan = build_ep_dispatch_plan(
            topo,
            ids,
            topk_weights=w,
            valid_mask=mask,
            hidden_dim=hidden_dim,
            dtype=dtype,
            transport=transport,
        )
        sync_disp = dispatch(plan, h, transport)
        sync_exp = apply_local_experts(sync_disp, expert_fn)
        sync_capture = _CaptureCombine()
        sync_out = return_and_combine(
            plan, sync_exp, ids, w, mask, transport, combine_adapter=sync_capture
        )
        assert sync_capture.slots is not None
        golden_fwd = reference_single_device_moe_forward(h_cpu, ids_cpu, w_cpu, m_cpu, expert_fn)
        _assert_bitwise_equal(sync_out.to("cpu"), golden_fwd)
        sync_bwd = ep_moe_backward(
            plan,
            sync_disp,
            grad_output=dy,
            slot_outputs=sync_capture.slots,
            topk_ids=ids,
            topk_weights=w,
            expert_vjp_fn=expert_vjp_fn,
            valid_mask=mask,
            transport=transport,
            other_branch_grads=branches,
            output_dtype=dtype,
        )
        golden_bwd = reference_single_device_moe_backward(
            h_cpu,
            ids_cpu,
            w_cpu,
            dy_cpu,
            expert_fn,
            expert_vjp_fn,
            m_cpu,
            other_branch_grads=branches_cpu,
            output_dtype=dtype,
        )
        _assert_bitwise_equal(sync_bwd.input_grad.to("cpu"), golden_bwd.input_grad)

        fwd = ep_moe_forward_overlapped(
            plan,
            h,
            transport,
            topk_ids=ids,
            topk_weights=w,
            expert_fn=expert_fn,
            valid_mask=mask,
            output_dtype=dtype,
            num_chunks=3,
            node_topology=node_topo,
            max_inflight=2,
        )
        _assert_bitwise_equal(fwd.output.to("cpu"), sync_out.to("cpu"))
        bwd = ep_moe_backward_overlapped(
            plan,
            sync_disp,
            grad_output=dy,
            slot_outputs=sync_capture.slots,
            topk_ids=ids,
            topk_weights=w,
            expert_vjp_fn=expert_vjp_fn,
            valid_mask=mask,
            transport=transport,
            other_branch_grads=branches,
            output_dtype=dtype,
            num_chunks=2,
            node_topology=node_topo,
            max_inflight=2,
        )
        _assert_bitwise_equal(bwd.result.input_grad.to("cpu"), sync_bwd.input_grad.to("cpu"))
        _assert_bitwise_equal(
            bwd.result.topk_weight_grad.to("cpu"), sync_bwd.topk_weight_grad.to("cpu")
        )
        assert len(fwd.stats) == 2
        assert len(bwd.stats) == 2
        assert any(s.used_async for s in fwd.stats)
        assert any(s.cross_node_bytes > 0 for s in fwd.stats)
        dist.barrier()
    finally:
        dist.destroy_process_group()


@pytest.mark.ws2
@pytest.mark.skipif(
    _EXTERNAL_WORLD_SIZE != 1,
    reason="this 2-NPU HCCL test spawns its own worker processes; run pytest directly",
)
@pytest.mark.skipif(
    _npu_visible_count() < 2,
    reason="requires at least two visible Ascend NPUs with torch_npu",
)
def test_hccl_2npu_ep_overlap_bitwise_parity() -> None:
    port = _find_free_port()
    mp.spawn(_hccl_2npu_overlap_worker, args=(port,), nprocs=2, join=True)
