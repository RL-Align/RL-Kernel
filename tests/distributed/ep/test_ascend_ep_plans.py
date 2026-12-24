# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Unit, multi-rank Gloo, and torch_npu-gated 2-NPU HCCL tests for Task 24 EP plans."""

from __future__ import annotations

import os
import socket
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import FrozenInstanceError
from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from rl_engine.distributed.algorithms.expert_parallel import (
    DefaultFixedSlotCombineAdapter,
    DefaultTokenDispatchAdapter,
    EPDispatchPlan,
    EPForwardMappings,
    EPPlanError,
    EPTopology,
    ExpertPlacement,
    FixedSlotCombineAdapter,
    SimulatedEPFabric,
    SingleRankEPTransport,
    TokenDispatchAdapter,
    TorchDistributedEPTransport,
    apply_local_experts,
    build_ep_dispatch_plan,
    dispatch,
    reference_single_device_moe_forward,
    return_and_combine,
)
from scripts import verify_ascend_ep_plans as verifier

_EXTERNAL_WORLD_SIZE = int(os.environ.get("WORLD_SIZE", "1"))
_FLOAT_DTYPES = (torch.float32, torch.bfloat16, torch.float16)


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
    """Strict raw-byte equality (distinguishes dtype, shape, and +0.0 vs -0.0)."""
    assert actual.dtype == expected.dtype
    assert actual.shape == expected.shape
    if actual.numel() == 0:
        return
    assert torch.equal(
        actual.contiguous().view(torch.uint8),
        expected.contiguous().view(torch.uint8),
    )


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
# 1. Topology & Expert Ownership Validation (Unit)
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_hccl_default_device_requires_registered_npu(monkeypatch) -> None:
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_world_size", lambda group: 2)
    monkeypatch.setattr(dist, "get_rank", lambda group: 0)
    monkeypatch.setattr(dist, "get_backend", lambda group: "hccl")
    monkeypatch.delattr(torch, "npu", raising=False)
    with pytest.raises(EPPlanError, match="torch_npu"):
        TorchDistributedEPTransport()


@pytest.mark.unit
def test_torch_dist_single_rank_all_to_all_v_validates_recv_counts(monkeypatch) -> None:
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_world_size", lambda group: 1)
    monkeypatch.setattr(dist, "get_rank", lambda group: 0)
    monkeypatch.setattr(dist, "get_backend", lambda group: "gloo")
    tr = TorchDistributedEPTransport(device="cpu")
    buf = torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=torch.float32)

    with pytest.raises(EPPlanError, match="Single-rank all_to_all_v count mismatch"):
        tr.all_to_all_v(buf, send_counts=[2], recv_counts=[0])

    out = tr.all_to_all_v(buf, send_counts=[2], recv_counts=[2])
    _assert_bitwise_equal(out, buf)


@pytest.mark.unit
def test_reference_single_device_moe_forward_empty_batch_rejects_bad_combine_order() -> None:
    empty_h = torch.empty((0, 4), dtype=torch.float32)
    empty_ids = torch.empty((0, 2), dtype=torch.int64)
    empty_w = torch.empty((0, 2), dtype=torch.float32)
    with pytest.raises(EPPlanError, match="Unsupported combine_order"):
        reference_single_device_moe_forward(
            empty_h,
            empty_ids,
            empty_w,
            None,
            lambda _eid, x: x,
            combine_order="unsupported_order",
        )


@pytest.mark.unit
def test_slot_audit_detects_zero_identity_copied_into_masked_slot(monkeypatch) -> None:
    # Only (source=0, token=0, slot=0, expert=0, owner=0) is valid.
    ids = torch.tensor([[0, -1]])
    example = (torch.zeros(1, 5), ids, torch.ones(1, 2), ids >= 0)

    def gather_local(dst, src):
        dst[0] = src

    monkeypatch.setattr(verifier, "_build_scenario", lambda *args, **kwargs: [example])
    monkeypatch.setattr(dist, "get_rank", lambda: 0)
    monkeypatch.setattr(dist, "all_gather_object", gather_local)

    def audit() -> None:
        verifier._audit_owner_and_slot_identity(
            scenario="balanced",
            rank=0,
            world_size=1,
            num_experts=2,
            top_k=2,
            device=torch.device("cpu"),
            topology=EPTopology.contiguous(2, 1, 0),
            transport=SingleRankEPTransport(),
        )

    audit()
    unpack = DefaultTokenDispatchAdapter.unpack_from_return

    def corrupt_return(self, *args, **kwargs):
        slots = unpack(self, *args, **kwargs)
        slots[0, 1] = slots[0, 0]
        return slots

    monkeypatch.setattr(DefaultTokenDispatchAdapter, "unpack_from_return", corrupt_return)
    with pytest.raises(AssertionError, match="slot_identity"):
        audit()


@pytest.mark.unit
def test_topology_contiguous_and_custom_mapping() -> None:
    topo = EPTopology.contiguous(num_experts=10, ep_world_size=4, ep_rank=1)
    assert ExpertPlacement is EPTopology
    assert topo.expert_to_rank == (0, 0, 0, 1, 1, 1, 2, 2, 3, 3)
    assert topo.local_expert_ids(0) == (0, 1, 2)
    assert topo.local_expert_ids() == (3, 4, 5)
    assert topo.rank_expert_counts() == (3, 3, 2, 2)
    assert topo.global_to_local_expert(4) == (1, 1)
    assert topo.local_to_global_expert(2, rank=1) == 5
    assert topo.to_dict()["signature_hash"] == topo.signature_hash()

    pairs = [topo.global_to_local_expert(e) for e in range(topo.num_experts)]
    assert len(set(pairs)) == topo.num_experts

    custom = EPTopology.from_mapping([1, 0, 1, 0, 2, 2], ep_world_size=3, ep_rank=0)
    assert custom.local_expert_ids(0) == (1, 3)
    assert custom.local_expert_ids(1) == (0, 2)
    assert custom.local_expert_ids(2) == (4, 5)
    assert custom.signature_hash() != EPTopology.contiguous(6, 3, 0).signature_hash()


@pytest.mark.unit
@pytest.mark.parametrize(
    "kwargs",
    [
        {"ep_world_size": 0, "ep_rank": 0, "num_experts": 4, "expert_to_rank": (0, 0, 0, 0)},
        {"ep_world_size": True, "ep_rank": 0, "num_experts": 2, "expert_to_rank": (0, 0)},
        {"ep_world_size": 2, "ep_rank": False, "num_experts": 2, "expert_to_rank": (0, 1)},
        {"ep_world_size": 2, "ep_rank": 2, "num_experts": 4, "expert_to_rank": (0, 0, 1, 1)},
        {"ep_world_size": 4, "ep_rank": 0, "num_experts": 2, "expert_to_rank": (0, 1)},
        {"ep_world_size": 2, "ep_rank": 0, "num_experts": 4, "expert_to_rank": (0, 1, 2, 0)},
        {"ep_world_size": 2, "ep_rank": 0, "num_experts": 4, "expert_to_rank": (0, 1, 1)},
        {"ep_world_size": 2, "ep_rank": 0, "num_experts": 2, "expert_to_rank": (0, True)},
    ],
)
def test_topology_fail_closed(kwargs: dict) -> None:
    with pytest.raises(EPPlanError):
        EPTopology(**kwargs)


# ---------------------------------------------------------------------------
# 2. Conservation, Bijection & Masked/Dropped Slot Isolation
# ---------------------------------------------------------------------------


@pytest.mark.unit
@pytest.mark.parametrize("dtype", _FLOAT_DTYPES)
def test_conservation_bijection_and_masked_slot_isolation(dtype: torch.dtype) -> None:
    world_size = 2
    num_experts = 6
    hidden_dim = 16
    expert_fn = _make_expert_fn(num_experts, hidden_dim)
    fabric = SimulatedEPFabric(world_size)

    gen = torch.Generator().manual_seed(101)
    per_rank = []
    for _ in range(world_size):
        h = torch.randn(4, hidden_dim, generator=gen, dtype=torch.float32).to(dtype)
        ids = torch.tensor([[5, 0, 3], [2, 4, 1], [3, -1, 0], [-1, -1, -1]], dtype=torch.int64)
        w = torch.tensor(
            [[0.5, 0.3, 0.2], [0.4, 0.4, 0.2], [0.7, float("nan"), 0.3], [float("inf"), 0.0, 1.0]],
            dtype=torch.float32,
        ).to(dtype)
        mask = torch.tensor(
            [[True, True, True], [True, True, True], [True, False, True], [False, False, False]],
            dtype=torch.bool,
        )
        per_rank.append((h, ids, w, mask))

    def _run_rank(r: int) -> tuple[EPDispatchPlan, torch.Tensor]:
        topo = EPTopology.contiguous(num_experts, world_size, r)
        transport = fabric.transport_for_rank(r)
        h, ids, w, mask = per_rank[r]
        plan = build_ep_dispatch_plan(
            topo,
            ids,
            topk_weights=w,
            valid_mask=mask,
            hidden_dim=hidden_dim,
            dtype=dtype,
            transport=transport,
        )
        plan.verify_invariants()
        disp = dispatch(plan, h, transport)
        exp_out = apply_local_experts(disp, expert_fn)
        out = return_and_combine(plan, exp_out, ids, w, mask, transport)
        return plan, out

    with ThreadPoolExecutor(max_workers=world_size) as pool:
        results = list(pool.map(_run_rank, range(world_size)))

    total_valid = sum(int(m.sum().item()) for _, _, _, m in per_rank)
    total_sent = sum(sum(plan.mappings.send_rank_counts) for plan, _ in results)
    total_recv = sum(sum(plan.mappings.recv_rank_counts) for plan, _ in results)
    assert total_sent == total_valid
    assert total_recv == total_valid

    for r, (_, out) in enumerate(results):
        h, ids, w, mask = per_rank[r]
        golden = reference_single_device_moe_forward(h, ids, w, mask, expert_fn)
        _assert_bitwise_equal(out[3], torch.zeros_like(out[3]))
        assert torch.isfinite(out).all()
        _assert_bitwise_equal(out, golden)


# ---------------------------------------------------------------------------
# 3. Return-Path Parameter Drift & Saved-Mapping Mutation Protection
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_return_path_restores_saved_mask_and_rejects_drift() -> None:
    topo = EPTopology.contiguous(3, 1, 0)
    x = torch.tensor([[4.0]], dtype=torch.float32)
    bad_ids = torch.tensor([[0, -1]], dtype=torch.int64)
    mask = bad_ids >= 0
    weights = torch.tensor([[1.0, float("nan")]], dtype=torch.float32)

    plan = build_ep_dispatch_plan(topo, bad_ids, valid_mask=mask, hidden_dim=1, dtype=torch.float32)
    disp = dispatch(plan, x)

    # Omitting valid_mask MUST restore the saved forward mask (not all-True -> NaN!).
    out_omitted = return_and_combine(plan, disp.expert_inputs, bad_ids, weights)
    out_explicit = return_and_combine(plan, disp.expert_inputs, bad_ids, weights, mask)
    _assert_bitwise_equal(out_omitted, torch.tensor([[4.0]], dtype=torch.float32))
    _assert_bitwise_equal(out_omitted, out_explicit)

    # Non-normalized weights must be allowed without error.
    out_unnorm = return_and_combine(
        plan, disp.expert_inputs, bad_ids, torch.tensor([[2.5, float("nan")]]), mask
    )
    _assert_bitwise_equal(out_unnorm, torch.tensor([[10.0]], dtype=torch.float32))

    # Explicitly passing a drifted valid_mask must fail closed.
    with pytest.raises(EPPlanError):
        return_and_combine(plan, disp.expert_inputs, bad_ids, weights, torch.tensor([[True, True]]))

    # Drifting topk_ids on valid slots (e.g. changing combine order on [2^24, 1, -2^24])
    # must fail closed instead of silently re-ordering reduction.
    ids3 = torch.tensor([[0, 1, 2]], dtype=torch.int64)
    plan3 = build_ep_dispatch_plan(topo, ids3, hidden_dim=1, dtype=torch.float32)
    z = torch.tensor([[float(2**24)], [1.0], [float(-(2**24))]], dtype=torch.float32)
    w3 = torch.ones((1, 3), dtype=torch.float32)
    _assert_bitwise_equal(
        return_and_combine(plan3, z, ids3, w3), torch.tensor([[0.0]], dtype=torch.float32)
    )
    with pytest.raises(EPPlanError):
        return_and_combine(plan3, z, torch.tensor([[0, 2, 1]], dtype=torch.int64), w3)

    # Invalid topk_ids / topk_weights dtypes must fail closed.
    with pytest.raises(EPPlanError):
        return_and_combine(plan3, z, ids3.to(torch.float32), w3)
    with pytest.raises(EPPlanError):
        return_and_combine(plan3, z, ids3, w3.to(torch.int64))


@pytest.mark.unit
def test_saved_forward_mappings_defensive_clone_and_tamper_detection() -> None:
    topo = EPTopology.contiguous(3, 1, 0)
    x = torch.tensor([[4.0], [8.0]], dtype=torch.float32)
    ids = torch.tensor([[0], [1]], dtype=torch.int64)
    w = torch.ones((2, 1), dtype=torch.float32)
    plan = build_ep_dispatch_plan(topo, ids, hidden_dim=1, dtype=torch.float32)

    # Attempt in-place mutation on public saved_route tensor attributes.
    plan.saved_route.send_token_indices[1] = 0
    plan.saved_route.valid_flat_indices[1] = 0
    plan.saved_route.valid_expert_ids[1] = 2

    # Internal plan must remain completely intact and produce exact uncorrupted output.
    plan.verify_invariants()
    disp = dispatch(plan, x)
    y = apply_local_experts(disp, lambda e, v: v + e)
    out = return_and_combine(plan, y, ids, w)
    _assert_bitwise_equal(out, torch.tensor([[4.0], [9.0]], dtype=torch.float32))

    # Directly constructing a tampered EPForwardMappings with duplicate valid_flat_indices
    # or mismatched send_token_indices must fail verify_invariants().
    m = plan.saved_route
    tampered_dup = EPForwardMappings(
        topology=m.topology,
        num_tokens=m.num_tokens,
        top_k=m.top_k,
        num_valid_slots=m.num_valid_slots,
        valid_flat_indices=torch.tensor([0, 0], dtype=torch.int64),
        valid_token_indices=m.valid_token_indices,
        valid_slot_indices=m.valid_slot_indices,
        valid_expert_ids=m.valid_expert_ids,
        send_perm=m.send_perm,
        inv_send_perm=m.inv_send_perm,
        send_token_indices=m.send_token_indices,
        send_expert_ids=m.send_expert_ids,
        send_rank_counts=m.send_rank_counts,
        send_rank_offsets=m.send_rank_offsets,
        recv_rank_counts=m.recv_rank_counts,
        recv_rank_offsets=m.recv_rank_offsets,
        total_recv_slots=m.total_recv_slots,
        recv_expert_ids=m.recv_expert_ids,
        recv_local_expert_ids=m.recv_local_expert_ids,
        recv_expert_perm=m.recv_expert_perm,
        inv_recv_expert_perm=m.inv_recv_expert_perm,
        local_expert_counts=m.local_expert_counts,
        local_expert_offsets=m.local_expert_offsets,
    )
    with pytest.raises(EPPlanError):
        tampered_dup.verify_invariants()

    tampered_stok = EPForwardMappings(
        topology=m.topology,
        num_tokens=m.num_tokens,
        top_k=m.top_k,
        num_valid_slots=m.num_valid_slots,
        valid_flat_indices=m.valid_flat_indices,
        valid_token_indices=m.valid_token_indices,
        valid_slot_indices=m.valid_slot_indices,
        valid_expert_ids=m.valid_expert_ids,
        send_perm=m.send_perm,
        inv_send_perm=m.inv_send_perm,
        send_token_indices=torch.tensor([0, 0], dtype=torch.int64),
        send_expert_ids=m.send_expert_ids,
        send_rank_counts=m.send_rank_counts,
        send_rank_offsets=m.send_rank_offsets,
        recv_rank_counts=m.recv_rank_counts,
        recv_rank_offsets=m.recv_rank_offsets,
        total_recv_slots=m.total_recv_slots,
        recv_expert_ids=m.recv_expert_ids,
        recv_local_expert_ids=m.recv_local_expert_ids,
        recv_expert_perm=m.recv_expert_perm,
        inv_recv_expert_perm=m.inv_recv_expert_perm,
        local_expert_counts=m.local_expert_counts,
        local_expert_offsets=m.local_expert_offsets,
    )
    with pytest.raises(EPPlanError):
        tampered_stok.verify_invariants()

    # Undersized or negative local_expert_counts must fail verify_invariants() cleanly.
    for bad_counts, bad_offsets in (
        ((1, 1), (0, 1, 2)),
        ((3, -1, 0), (0, 3, 2, 2)),
    ):
        tampered_lec = EPForwardMappings(
            topology=m.topology,
            num_tokens=m.num_tokens,
            top_k=m.top_k,
            num_valid_slots=m.num_valid_slots,
            valid_flat_indices=m.valid_flat_indices,
            valid_token_indices=m.valid_token_indices,
            valid_slot_indices=m.valid_slot_indices,
            valid_expert_ids=m.valid_expert_ids,
            send_perm=m.send_perm,
            inv_send_perm=m.inv_send_perm,
            send_token_indices=m.send_token_indices,
            send_expert_ids=m.send_expert_ids,
            send_rank_counts=m.send_rank_counts,
            send_rank_offsets=m.send_rank_offsets,
            recv_rank_counts=m.recv_rank_counts,
            recv_rank_offsets=m.recv_rank_offsets,
            total_recv_slots=m.total_recv_slots,
            recv_expert_ids=m.recv_expert_ids,
            recv_local_expert_ids=m.recv_local_expert_ids,
            recv_expert_perm=m.recv_expert_perm,
            inv_recv_expert_perm=m.inv_recv_expert_perm,
            local_expert_counts=bad_counts,
            local_expert_offsets=bad_offsets,
        )
        with pytest.raises(EPPlanError, match="local_expert_counts"):
            tampered_lec.verify_invariants()


# ---------------------------------------------------------------------------
# 4. Peer Completion-Order, Slot-Order & Placement Independence (0-bit diff)
# ---------------------------------------------------------------------------


@pytest.mark.unit
@pytest.mark.parametrize("dtype", _FLOAT_DTYPES)
def test_arrival_order_slot_order_and_placement_bitwise_equality(dtype: torch.dtype) -> None:
    world_size = 4
    num_experts = 8
    hidden_dim = 24
    top_k = 4
    expert_fn = _make_expert_fn(num_experts, hidden_dim, seed=404)

    gen = torch.Generator().manual_seed(999)
    per_rank = []
    for r in range(world_size):
        n_tok = 3 + r
        h = torch.randn(n_tok, hidden_dim, generator=gen, dtype=torch.float32).to(dtype)
        ids = torch.stack(
            [torch.randperm(num_experts, generator=gen)[:top_k] for _ in range(n_tok)]
        )
        w = torch.rand(n_tok, top_k, generator=gen, dtype=torch.float32) + 0.05
        w = (w / w.sum(dim=-1, keepdim=True)).to(dtype)
        mask = torch.ones((n_tok, top_k), dtype=torch.bool)
        if n_tok > 1:
            mask[1, 2] = False
        per_rank.append((h, ids, w, mask))

    goldens = [
        reference_single_device_moe_forward(h, ids, w, m, expert_fn, combine_order="expert_id")
        for h, ids, w, m in per_rank
    ]

    arrival_orders = [(0, 1, 2, 3), (3, 2, 1, 0), (2, 0, 3, 1)]
    placements = [
        (0, 0, 1, 1, 2, 2, 3, 3),
        (3, 2, 1, 0, 0, 1, 2, 3),
    ]

    for placement in placements:
        for order in arrival_orders:
            for reverse_slots in (False, True):
                fabric = SimulatedEPFabric(world_size, arrival_order=order)

                def _run_rank(
                    r: int,
                    *,
                    _placement: tuple[int, ...] = placement,
                    _fabric: SimulatedEPFabric = fabric,
                    _reverse_slots: bool = reverse_slots,
                ) -> torch.Tensor:
                    topo = EPTopology.from_mapping(_placement, world_size, r)
                    transport = _fabric.transport_for_rank(r)
                    h, ids, w, m = per_rank[r]
                    if _reverse_slots:
                        ids = torch.flip(ids, dims=[1])
                        w = torch.flip(w, dims=[1])
                        m = torch.flip(m, dims=[1])
                    plan = build_ep_dispatch_plan(
                        topo,
                        ids,
                        topk_weights=w,
                        valid_mask=m,
                        hidden_dim=hidden_dim,
                        dtype=dtype,
                        transport=transport,
                    )
                    disp = dispatch(plan, h, transport)
                    exp_out = apply_local_experts(disp, expert_fn)
                    return return_and_combine(plan, exp_out, ids, w, m, transport)

                with ThreadPoolExecutor(max_workers=world_size) as pool:
                    outs = list(pool.map(_run_rank, range(world_size)))

                for r in range(world_size):
                    _assert_bitwise_equal(outs[r], goldens[r])


# ---------------------------------------------------------------------------
# 5. Empty Ranks & Empty Experts (In-Process Simulated)
# ---------------------------------------------------------------------------


@pytest.mark.unit
@pytest.mark.parametrize(
    "case",
    ["empty_rank1", "all_route_to_rank0", "all_ranks_empty", "empty_local_experts"],
)
def test_empty_ranks_and_empty_experts_simulated(case: str) -> None:
    world_size = 2
    num_experts = 4
    hidden_dim = 12
    top_k = 2
    dtype = torch.bfloat16
    expert_fn = _make_expert_fn(num_experts, hidden_dim, seed=55)
    fabric = SimulatedEPFabric(world_size, arrival_order=(1, 0))

    gen = torch.Generator().manual_seed(56)
    if case == "empty_rank1":
        h0 = torch.randn(5, hidden_dim, generator=gen, dtype=torch.float32).to(dtype)
        ids0 = torch.tensor([[0, 3], [2, 1], [3, 0], [1, 2], [2, 3]], dtype=torch.int64)
        w0 = torch.full((5, 2), 0.5, dtype=dtype)
        m0 = torch.ones((5, 2), dtype=torch.bool)
        per_rank = [
            (h0, ids0, w0, m0),
            (
                torch.empty((0, hidden_dim), dtype=dtype),
                torch.empty((0, top_k), dtype=torch.int64),
                torch.empty((0, top_k), dtype=dtype),
                torch.empty((0, top_k), dtype=torch.bool),
            ),
        ]
    elif case == "all_route_to_rank0":
        per_rank = []
        for _ in range(2):
            h = torch.randn(4, hidden_dim, generator=gen, dtype=torch.float32).to(dtype)
            ids = torch.tensor([[0, 1], [1, 0], [0, 0], [1, 1]], dtype=torch.int64)
            w = torch.full((4, 2), 0.5, dtype=dtype)
            m = torch.ones((4, 2), dtype=torch.bool)
            per_rank.append((h, ids, w, m))
    elif case == "all_ranks_empty":
        per_rank = [
            (
                torch.empty((0, hidden_dim), dtype=dtype),
                torch.empty((0, top_k), dtype=torch.int64),
                torch.empty((0, top_k), dtype=dtype),
                torch.empty((0, top_k), dtype=torch.bool),
            )
            for _ in range(2)
        ]
    else:
        per_rank = []
        for _ in range(2):
            h = torch.randn(3, hidden_dim, generator=gen, dtype=torch.float32).to(dtype)
            ids = torch.tensor([[0, 2], [2, 0], [0, 2]], dtype=torch.int64)
            w = torch.full((3, 2), 0.5, dtype=dtype)
            m = torch.ones((3, 2), dtype=torch.bool)
            per_rank.append((h, ids, w, m))

    def _run_rank(r: int) -> tuple[EPDispatchPlan, torch.Tensor]:
        topo = EPTopology.contiguous(num_experts, world_size, r)
        transport = fabric.transport_for_rank(r)
        h, ids, w, m = per_rank[r]
        plan = build_ep_dispatch_plan(
            topo,
            ids,
            topk_weights=w,
            valid_mask=m,
            hidden_dim=hidden_dim,
            dtype=dtype,
            transport=transport,
        )
        plan.verify_invariants()
        disp = dispatch(plan, h, transport)
        exp_out = apply_local_experts(disp, expert_fn)
        return plan, return_and_combine(plan, exp_out, ids, w, m, transport)

    with ThreadPoolExecutor(max_workers=world_size) as pool:
        results = list(pool.map(_run_rank, range(world_size)))

    if case == "all_route_to_rank0":
        assert results[1][0].mappings.total_recv_slots == 0
    if case == "empty_local_experts":
        assert results[0][0].mappings.local_expert_counts[1] == 0
        assert results[1][0].mappings.local_expert_counts[1] == 0

    for r, (_, out) in enumerate(results):
        h, ids, w, m = per_rank[r]
        golden = reference_single_device_moe_forward(h, ids, w, m, expert_fn)
        _assert_bitwise_equal(out, golden)


# ---------------------------------------------------------------------------
# 6. Task 26 Backward Readiness & Task 15/16 Adapter Hooks
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_saved_forward_mapping_integrity_and_task26_backward_roundtrip() -> None:
    world_size = 2
    num_experts = 4
    hidden_dim = 16
    dtype = torch.float32
    fabric = SimulatedEPFabric(world_size)

    gen = torch.Generator().manual_seed(321)
    per_rank_ids = [
        torch.tensor([[3, 0], [1, 2], [2, 0], [3, 1]], dtype=torch.int64),
        torch.tensor([[0, 2], [3, 1], [1, 0], [2, 3]], dtype=torch.int64),
    ]
    per_rank_dy = [
        torch.randn(4, hidden_dim, generator=gen, dtype=dtype) for _ in range(world_size)
    ]

    def _run_rank(r: int) -> tuple[EPForwardMappings, torch.Tensor]:
        topo = EPTopology.contiguous(num_experts, world_size, r)
        transport = fabric.transport_for_rank(r)
        plan = build_ep_dispatch_plan(
            topo,
            per_rank_ids[r],
            hidden_dim=hidden_dim,
            dtype=dtype,
            transport=transport,
        )
        saved: EPForwardMappings = plan.saved_route
        saved.verify_invariants()

        with pytest.raises(FrozenInstanceError):
            saved.num_tokens = 999  # type: ignore[misc]

        dy = per_rank_dy[r]
        send_dy = dy.index_select(0, saved.send_token_indices)
        recv_dy = transport.all_to_all_v(send_dy, saved.send_rank_counts, saved.recv_rank_counts)
        grouped_dy = recv_dy.index_select(0, saved.recv_expert_perm)
        local_scales = (
            saved.recv_expert_ids.index_select(0, saved.recv_expert_perm).to(dtype) + 1.0
        ).unsqueeze(-1)
        grouped_dx = grouped_dy * local_scales
        return_dx = grouped_dx.index_select(0, saved.inv_recv_expert_perm)
        returned_packed = transport.all_to_all_v(
            return_dx, saved.recv_rank_counts, saved.send_rank_counts
        )
        canonical_valid_dx = returned_packed.index_select(0, saved.inv_send_perm)
        return saved, canonical_valid_dx

    with ThreadPoolExecutor(max_workers=world_size) as pool:
        results = list(pool.map(_run_rank, range(world_size)))

    for r, (saved, canonical_dx) in enumerate(results):
        expected_scales = (saved.valid_expert_ids.to(dtype) + 1.0).unsqueeze(-1)
        expected_dx = per_rank_dy[r].index_select(0, saved.valid_token_indices) * expected_scales
        _assert_bitwise_equal(canonical_dx, expected_dx)


@pytest.mark.unit
def test_task15_and_task16_adapter_hooks() -> None:
    calls: list[str] = []

    class TrackingDispatchAdapter(DefaultTokenDispatchAdapter):
        def pack_for_dispatch(self, hidden_states, send_token_indices):
            calls.append("pack")
            return super().pack_for_dispatch(hidden_states, send_token_indices)

        def unpack_from_return(
            self, returned_slots, inv_send_perm, valid_flat_indices, num_tokens, top_k
        ):
            calls.append("unpack")
            return super().unpack_from_return(
                returned_slots, inv_send_perm, valid_flat_indices, num_tokens, top_k
            )

    class TrackingCombineAdapter(DefaultFixedSlotCombineAdapter):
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
            calls.append("combine")
            return super().combine(
                slot_outputs,
                topk_ids,
                topk_weights,
                valid_mask,
                output_dtype=output_dtype,
                combine_order=combine_order,
            )

    d_adapter = TrackingDispatchAdapter()
    c_adapter = TrackingCombineAdapter()
    assert isinstance(d_adapter, TokenDispatchAdapter)
    assert isinstance(c_adapter, FixedSlotCombineAdapter)

    topo = EPTopology.contiguous(4, 1, 0)
    h = torch.randn(3, 8, dtype=torch.float32)
    ids = torch.tensor([[2, 0], [3, 1], [1, 0]], dtype=torch.int64)
    w = torch.full((3, 2), 0.5, dtype=torch.float32)
    plan = build_ep_dispatch_plan(topo, ids, topk_weights=w, hidden_dim=8, dtype=torch.float32)
    assert plan.transport_backend_id == SingleRankEPTransport().backend_id
    disp = dispatch(plan, h, dispatch_adapter=d_adapter)
    out = return_and_combine(
        plan,
        disp.expert_inputs,
        ids,
        w,
        dispatch_adapter=d_adapter,
        combine_adapter=c_adapter,
    )
    assert calls == ["pack", "unpack", "combine"]
    _assert_bitwise_equal(out, h)


@pytest.mark.unit
def test_custom_dispatch_adapter_mutation_cannot_corrupt_plan() -> None:
    class MutatingAdapter(DefaultTokenDispatchAdapter):
        def pack_for_dispatch(self, hidden_states, send_token_indices):
            self.send_ref = send_token_indices
            return super().pack_for_dispatch(hidden_states, send_token_indices)

        def unpack_from_return(
            self, returned_slots, inv_send_perm, valid_flat_indices, num_tokens, top_k
        ):
            self.inv_ref = inv_send_perm
            self.flat_ref = valid_flat_indices
            return super().unpack_from_return(
                returned_slots, inv_send_perm, valid_flat_indices, num_tokens, top_k
            )

    ids = torch.tensor([[0], [1]], dtype=torch.int64)
    x = torch.tensor([[4.0], [8.0]], dtype=torch.float32)
    w = torch.ones((2, 1), dtype=torch.float32)
    plan = build_ep_dispatch_plan(EPTopology.contiguous(2, 1, 0), ids, hidden_dim=1, dtype=x.dtype)
    ad = MutatingAdapter()
    disp = dispatch(plan, x, dispatch_adapter=ad)
    out = return_and_combine(plan, disp.expert_inputs, ids, w, dispatch_adapter=ad)
    _assert_bitwise_equal(out, x)

    # Mutate all retained references in place; internal plan must remain completely intact.
    ad.send_ref[1] = 0
    ad.inv_ref[1] = 0
    ad.flat_ref[1] = 0
    plan.verify_invariants()
    disp2 = dispatch(plan, x)
    out2 = return_and_combine(plan, apply_local_experts(disp2, lambda e, v: v + e), ids, w)
    _assert_bitwise_equal(out2, torch.tensor([[4.0], [9.0]], dtype=torch.float32))


# ---------------------------------------------------------------------------
# 7. Cross-Rank Atomic Fail-Closed Checks (Simulated)
# ---------------------------------------------------------------------------


@pytest.mark.unit
@pytest.mark.parametrize(
    "mismatch_kind",
    [
        "num_experts",
        "topology_mapping",
        "top_k",
        "dtype",
        "hidden_dim",
        "combine_order",
        "invalid_combine_order",
        "invalid_expert_id_neg",
        "invalid_expert_id_oob",
    ],
)
def test_cross_rank_atomic_fail_closed_simulated(mismatch_kind: str) -> None:
    world_size = 2
    fabric = SimulatedEPFabric(world_size, timeout_seconds=5.0)

    def _run_rank(r: int) -> Exception | None:
        transport = fabric.transport_for_rank(r)
        num_experts = 4 if (r == 0 or mismatch_kind != "num_experts") else 6
        if mismatch_kind == "topology_mapping" and r == 1:
            topo = EPTopology.from_mapping([1, 0, 1, 0], world_size, r)
        else:
            topo = EPTopology.contiguous(num_experts, world_size, r)

        top_k = 2 if (r == 0 or mismatch_kind != "top_k") else 3
        dtype = torch.float32 if (r == 0 or mismatch_kind != "dtype") else torch.bfloat16
        hidden_dim = 16 if (r == 0 or mismatch_kind != "hidden_dim") else 32
        if mismatch_kind == "invalid_combine_order" and r == 1:
            combine_order = "unsupported_order"
        elif mismatch_kind == "combine_order" and r == 1:
            combine_order = "slot_index"
        else:
            combine_order = "expert_id"

        ids = torch.zeros((3, top_k), dtype=torch.int64)
        if r == 1 and mismatch_kind == "invalid_expert_id_neg":
            ids[1, 0] = -1
        elif r == 1 and mismatch_kind == "invalid_expert_id_oob":
            ids[2, 1] = num_experts

        try:
            build_ep_dispatch_plan(
                topo,
                ids,
                hidden_dim=hidden_dim,
                dtype=dtype,
                transport=transport,
                combine_order=combine_order,
            )
            return None
        except EPPlanError as exc:
            return exc

    with ThreadPoolExecutor(max_workers=world_size) as pool:
        errors = list(pool.map(_run_rank, range(world_size)))

    assert all(
        isinstance(err, EPPlanError) for err in errors
    ), f"Expected EPPlanError on all ranks, got {errors}"


# ---------------------------------------------------------------------------
# 8. Real Multi-Process Gloo Tests:
#    - Parity, Empty Rank, Skew
#    - Bounded-Timeout Unilateral Failures Across All Entry Points + Valid Retry
#    - Non-Contiguous EP=3 Owner/Slot Identity Audit + Fault-Injection Negative Tests
# ---------------------------------------------------------------------------


def _gloo_e2e_worker(rank: int, world_size: int, port: int) -> None:
    dist.init_process_group(
        backend="gloo",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=world_size,
        timeout=timedelta(seconds=3),
    )
    try:
        transport = TorchDistributedEPTransport(device="cpu")
        num_experts = 6
        hidden_dim = 16
        top_k = 2
        topo = EPTopology.contiguous(num_experts, world_size, rank)
        expert_fn = _make_expert_fn(num_experts, hidden_dim, seed=77)

        for dtype in _FLOAT_DTYPES:
            gen = torch.Generator().manual_seed(1000 + rank)
            h = torch.randn(4, hidden_dim, generator=gen, dtype=torch.float32).to(dtype)
            ids = torch.tensor([[5, 0], [2, 4], [1, 3], [4, -1]], dtype=torch.int64)
            w = torch.tensor([[0.6, 0.4], [0.3, 0.7], [0.5, 0.5], [1.0, 0.0]], dtype=dtype)
            mask = torch.tensor([[True, True], [True, True], [True, True], [True, False]])
            plan = build_ep_dispatch_plan(
                topo,
                ids,
                topk_weights=w,
                valid_mask=mask,
                hidden_dim=hidden_dim,
                dtype=dtype,
                transport=transport,
            )
            disp = dispatch(plan, h, transport)
            out = return_and_combine(
                plan, apply_local_experts(disp, expert_fn), ids, w, mask, transport
            )
            golden = reference_single_device_moe_forward(h, ids, w, mask, expert_fn)
            _assert_bitwise_equal(out, golden)

            # Empty rank 1 (0 local tokens).
            if rank == 0:
                h_e = h
                ids_e = torch.tensor([[5, 0], [3, 1], [4, 2], [0, 5]], dtype=torch.int64)
                w_e = w
                m_e = torch.ones((4, 2), dtype=torch.bool)
            else:
                h_e = torch.empty((0, hidden_dim), dtype=dtype)
                ids_e = torch.empty((0, top_k), dtype=torch.int64)
                w_e = torch.empty((0, top_k), dtype=dtype)
                m_e = torch.empty((0, top_k), dtype=torch.bool)
            plan_e = build_ep_dispatch_plan(
                topo,
                ids_e,
                topk_weights=w_e,
                valid_mask=m_e,
                hidden_dim=hidden_dim,
                dtype=dtype,
                transport=transport,
            )
            disp_e = dispatch(plan_e, h_e, transport)
            out_e = return_and_combine(
                plan_e, apply_local_experts(disp_e, expert_fn), ids_e, w_e, m_e, transport
            )
            golden_e = reference_single_device_moe_forward(h_e, ids_e, w_e, m_e, expert_fn)
            _assert_bitwise_equal(out_e, golden_e)

            # All tokens route to rank 0 (rank 1 receives 0 slots).
            ids_s = torch.tensor([[0, 1], [1, 2], [2, 0], [0, 2]], dtype=torch.int64)
            m_s = torch.ones((4, 2), dtype=torch.bool)
            plan_s = build_ep_dispatch_plan(
                topo,
                ids_s,
                topk_weights=w,
                valid_mask=m_s,
                hidden_dim=hidden_dim,
                dtype=dtype,
                transport=transport,
            )
            if rank == 1:
                assert plan_s.mappings.total_recv_slots == 0
            disp_s = dispatch(plan_s, h, transport)
            out_s = return_and_combine(
                plan_s, apply_local_experts(disp_s, expert_fn), ids_s, w, m_s, transport
            )
            golden_s = reference_single_device_moe_forward(h, ids_s, w, m_s, expert_fn)
            _assert_bitwise_equal(out_s, golden_s)

        dist.barrier()
    finally:
        dist.destroy_process_group()


def _gloo_unilateral_fail_and_retry_worker(rank: int, port: int) -> None:
    """Verify unilateral errors on rank 1 abort BOTH ranks fast and allow clean retry."""
    dist.init_process_group(
        backend="gloo",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=3),
    )
    try:
        transport = TorchDistributedEPTransport(device="cpu")
        topo = EPTopology.contiguous(4, 2, rank)
        ids = torch.tensor([[0, 3], [2, 1]], dtype=torch.int64)
        w = torch.tensor([[0.6, 0.4], [0.3, 0.7]], dtype=torch.float32)
        h = torch.tensor([[1.0 + rank, 2.0 + rank], [3.0 + rank, 4.0 + rank]], dtype=torch.float32)
        expert_fn = _make_expert_fn(4, 2, seed=88)

        def _assert_clean_retry() -> None:
            pl = build_ep_dispatch_plan(
                topo, ids, topk_weights=w, hidden_dim=2, dtype=torch.float32, transport=transport
            )
            dp = dispatch(pl, h, transport)
            out = return_and_combine(
                pl, apply_local_experts(dp, expert_fn), ids, w, transport=transport
            )
            golden = reference_single_device_moe_forward(h, ids, w, None, expert_fn)
            _assert_bitwise_equal(out, golden)

        # 1) Unilateral unsupported combine_order in build_ep_dispatch_plan.
        t0 = time.monotonic()
        with pytest.raises(EPPlanError):
            build_ep_dispatch_plan(
                topo,
                ids,
                hidden_dim=2,
                dtype=torch.float32,
                transport=transport,
                combine_order="unsupported" if rank == 1 else "expert_id",
            )
        assert time.monotonic() - t0 < 2.0
        _assert_clean_retry()

        # 2) Unilateral invalid expert_id in build_ep_dispatch_plan.
        bad_ids = ids.clone()
        if rank == 1:
            bad_ids[0, 1] = 4
        t0 = time.monotonic()
        with pytest.raises(EPPlanError):
            build_ep_dispatch_plan(
                topo, bad_ids, hidden_dim=2, dtype=torch.float32, transport=transport
            )
        assert time.monotonic() - t0 < 2.0
        _assert_clean_retry()

        # 3) Unilateral dtype mismatch in build_ep_dispatch_plan.
        t0 = time.monotonic()
        with pytest.raises(EPPlanError):
            build_ep_dispatch_plan(
                topo,
                ids,
                hidden_dim=2,
                dtype=torch.bfloat16 if rank == 1 else torch.float32,
                transport=transport,
            )
        assert time.monotonic() - t0 < 2.0
        _assert_clean_retry()

        # Build a valid plan for dispatch / return_and_combine unilateral failure tests.
        valid_plan = build_ep_dispatch_plan(
            topo, ids, topk_weights=w, hidden_dim=2, dtype=torch.float32, transport=transport
        )

        # 4) Unilateral wrong hidden_states shape in dispatch.
        bad_h = torch.ones((2, 3), dtype=torch.float32) if rank == 1 else h
        t0 = time.monotonic()
        with pytest.raises(EPPlanError):
            dispatch(valid_plan, bad_h, transport)
        assert time.monotonic() - t0 < 2.0
        _assert_clean_retry()

        # 5) Unilateral wrong topk_weights shape in return_and_combine.
        disp_ok = dispatch(valid_plan, h, transport)
        exp_ok = apply_local_experts(disp_ok, expert_fn)
        bad_w = torch.ones((2, 3), dtype=torch.float32) if rank == 1 else w
        t0 = time.monotonic()
        with pytest.raises(EPPlanError):
            return_and_combine(valid_plan, exp_ok, ids, bad_w, transport=transport)
        assert time.monotonic() - t0 < 2.0
        _assert_clean_retry()

        # 6) Unilateral drifted topk_ids in return_and_combine.
        drifted_ids = torch.flip(ids, dims=[1]) if rank == 1 else ids
        t0 = time.monotonic()
        with pytest.raises(EPPlanError):
            return_and_combine(valid_plan, exp_ok, drifted_ids, w, transport=transport)
        assert time.monotonic() - t0 < 2.0
        _assert_clean_retry()

        # 7) Unilateral drifted valid_mask in return_and_combine.
        drifted_mask = torch.tensor([[True, False], [True, True]]) if rank == 1 else None
        t0 = time.monotonic()
        with pytest.raises(EPPlanError):
            return_and_combine(valid_plan, exp_ok, ids, w, drifted_mask, transport=transport)
        assert time.monotonic() - t0 < 2.0
        _assert_clean_retry()

        dist.barrier()
    finally:
        dist.destroy_process_group()


class _FaultInjectingGlooTransport(TorchDistributedEPTransport):
    """Test-only transport wrapper injecting controlled wire faults."""

    def __init__(self, fault: str) -> None:
        super().__init__(device="cpu")
        self.fault = fault
        self.a2a_step = 0

    def all_to_all_v(self, send_buf, send_counts, recv_counts):
        self.a2a_step += 1
        if self.rank == 0 and (
            (self.fault == "owner_id" and self.a2a_step == 1)
            or (self.fault == "owner_act" and self.a2a_step == 2)
        ):
            send_buf = send_buf.flip(0)
        out = super().all_to_all_v(send_buf, send_counts, recv_counts)
        if self.a2a_step == 1:
            if self.rank == 1 and self.fault == "wrong_owner":
                out[0] = 0
            elif self.rank == 1 and self.fault == "out_of_range":
                out[0] = -1
            elif self.rank == 0 and self.fault == "invariant":
                # Break only the sender's saved mapping after the IDs are already on the wire.
                send_buf[0] = 1
        if self.rank == 0 and self.a2a_step == 3:
            if self.fault == "return_rev":
                out = out.flip(0)
            elif self.fault == "dup_missing" and out.size(0) >= 2:
                out = out.clone()
                out[1] = out[0]
        return out


def _gloo_post_exchange_worker(rank: int, port: int, fault: str, expected: str) -> None:
    dist.init_process_group(
        backend="gloo",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=3),
    )
    try:
        tr = _FaultInjectingGlooTransport(fault)
        topo = EPTopology.contiguous(2, 2, rank)
        ids = torch.tensor([[0, 1]])
        x = torch.tensor([[10.0 + rank]])

        def build() -> EPDispatchPlan:
            return build_ep_dispatch_plan(topo, ids, hidden_dim=1, dtype=x.dtype, transport=tr)

        start = time.monotonic()
        with pytest.raises(EPPlanError, match=expected):
            build()
        assert time.monotonic() - start < 2.0
        assert tr.a2a_step == 1

        # The fault was injected only once. Reuse both the process group and the transport.
        plan = build()
        y = apply_local_experts(dispatch(plan, x, tr), lambda eid, rows: rows + eid)
        out = return_and_combine(plan, y, ids, torch.tensor([[1.0, 2.0]]), transport=tr)
        _assert_bitwise_equal(out, 3 * x + 2)
    finally:
        dist.destroy_process_group()


@pytest.mark.ws2
@pytest.mark.skipif(_EXTERNAL_WORLD_SIZE != 1, reason="this test spawns its own processes")
@pytest.mark.parametrize(
    "fault,expected",
    [
        ("wrong_owner", "rank 1: .*not owned"),
        ("out_of_range", "rank 1: invalid_expert_id_out_of_range"),
        ("invariant", "rank 0: saved_plan_invariant_violation"),
    ],
)
def test_gloo_post_exchange_rejection_and_retry(fault: str, expected: str) -> None:
    mp.spawn(_gloo_post_exchange_worker, args=(_find_free_port(), fault, expected), nprocs=2)


class _CountingGlooTransport(TorchDistributedEPTransport):
    """Test-only transport counting all_to_all_v completions for post-exchange fault injection."""

    def __init__(self) -> None:
        super().__init__(device="cpu")
        self.a2a_calls = 0

    def all_to_all_v(self, send_buf, send_counts, recv_counts):
        out = super().all_to_all_v(send_buf, send_counts, recv_counts)
        self.a2a_calls += 1
        return out


def _gloo_plan_finalization_runtime_error_worker(rank: int, port: int) -> None:
    """Unilateral RuntimeError in plan finalization on rank 1 fails closed on both ranks."""
    dist.init_process_group(
        backend="gloo",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=3),
    )
    try:
        tr = _CountingGlooTransport()
        topo = EPTopology.contiguous(4, 2, rank)
        ids = torch.tensor([[0, 3], [2, 1]], dtype=torch.int64)
        w = torch.tensor([[0.6, 0.4], [0.3, 0.7]], dtype=torch.float32)
        h = torch.tensor(
            [[1.0 + rank, 2.0 + rank], [3.0 + rank, 4.0 + rank]], dtype=torch.float32
        )
        expert_fn = _make_expert_fn(4, 2, seed=99)

        orig_bincount = torch.bincount
        injected = False

        def _failing_bincount(*args, **kwargs):
            nonlocal injected
            if rank == 1 and tr.a2a_calls == 1 and not injected:
                injected = True
                raise RuntimeError("injected plan finalization runtime error")
            return orig_bincount(*args, **kwargs)

        torch.bincount = _failing_bincount
        try:
            t0 = time.monotonic()
            with pytest.raises(EPPlanError, match="rank 1: saved_plan_invariant_violation") as exc:
                build_ep_dispatch_plan(
                    topo,
                    ids,
                    topk_weights=w,
                    hidden_dim=2,
                    dtype=torch.float32,
                    transport=tr,
                )
            assert time.monotonic() - t0 < 2.0
            if rank == 1:
                assert "injected plan finalization runtime error" in str(exc.value)
        finally:
            torch.bincount = orig_bincount

        assert tr.a2a_calls == 1
        if rank == 1:
            assert injected

        # Subsequent valid build + full roundtrip on the same process group must succeed cleanly.
        plan = build_ep_dispatch_plan(
            topo, ids, topk_weights=w, hidden_dim=2, dtype=torch.float32, transport=tr
        )
        disp = dispatch(plan, h, tr)
        out = return_and_combine(
            plan, apply_local_experts(disp, expert_fn), ids, w, transport=tr
        )
        golden = reference_single_device_moe_forward(h, ids, w, None, expert_fn)
        _assert_bitwise_equal(out, golden)
        dist.barrier()
    finally:
        dist.destroy_process_group()


@pytest.mark.ws2
@pytest.mark.skipif(_EXTERNAL_WORLD_SIZE != 1, reason="this test spawns its own processes")
def test_gloo_plan_finalization_runtime_error_aborts_both_ranks_and_retries() -> None:
    mp.spawn(
        _gloo_plan_finalization_runtime_error_worker,
        args=(_find_free_port(),),
        nprocs=2,
        join=True,
    )


class _FaultyDispatchAdapter(DefaultTokenDispatchAdapter):
    """Test-only adapter injecting unilateral pack failures or malformed buffers."""

    def __init__(self, mode: str) -> None:
        self.mode = mode

    def pack_for_dispatch(self, hidden_states, send_token_indices):
        if self.mode == "raise":
            raise RuntimeError("injected custom dispatch adapter failure")
        packed = super().pack_for_dispatch(hidden_states, send_token_indices)
        if self.mode == "bad_shape":
            return packed[:-1]
        if self.mode == "bad_dtype":
            return packed.to(torch.bfloat16)
        return packed


def _gloo_dispatch_adapter_failure_worker(rank: int, port: int) -> None:
    """Unilateral custom TokenDispatchAdapter failure/bad buffer aborts both ranks fast."""
    dist.init_process_group(
        backend="gloo",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=3),
    )
    try:
        tr = TorchDistributedEPTransport(device="cpu")
        topo = EPTopology.contiguous(4, 2, rank)
        ids = torch.tensor([[0, 3], [2, 1]], dtype=torch.int64)
        w = torch.tensor([[0.6, 0.4], [0.3, 0.7]], dtype=torch.float32)
        h = torch.tensor(
            [[1.0 + rank, 2.0 + rank], [3.0 + rank, 4.0 + rank]], dtype=torch.float32
        )
        expert_fn = _make_expert_fn(4, 2, seed=105)
        golden = reference_single_device_moe_forward(h, ids, w, None, expert_fn)
        plan = build_ep_dispatch_plan(
            topo, ids, topk_weights=w, hidden_dim=2, dtype=torch.float32, transport=tr
        )

        def _assert_clean_dispatch_retry() -> None:
            disp = dispatch(plan, h, tr)
            out = return_and_combine(
                plan, apply_local_experts(disp, expert_fn), ids, w, transport=tr
            )
            _assert_bitwise_equal(out, golden)

        cases = (
            ("raise", "rank 1: saved_plan_invariant_violation"),
            ("bad_shape", "rank 1: invalid_input_shape_or_dtype"),
            ("bad_dtype", "rank 1: unsupported_activation_dtype"),
        )
        for mode, expected_match in cases:
            adapter = _FaultyDispatchAdapter(mode) if rank == 1 else None
            t0 = time.monotonic()
            with pytest.raises(EPPlanError, match=expected_match) as exc:
                dispatch(plan, h, tr, dispatch_adapter=adapter)
            assert time.monotonic() - t0 < 2.0
            if rank == 1 and mode == "raise":
                assert "injected custom dispatch adapter failure" in str(exc.value)
            _assert_clean_dispatch_retry()

        dist.barrier()
    finally:
        dist.destroy_process_group()


@pytest.mark.ws2
@pytest.mark.skipif(_EXTERNAL_WORLD_SIZE != 1, reason="this test spawns its own processes")
def test_gloo_dispatch_adapter_unilateral_failure_aborts_both_ranks_and_retries() -> None:
    mp.spawn(
        _gloo_dispatch_adapter_failure_worker,
        args=(_find_free_port(),),
        nprocs=2,
        join=True,
    )


class _SlotCaptureCombine(DefaultFixedSlotCombineAdapter):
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


def _gloo_owner_and_fault_audit_worker(rank: int, port: int) -> None:
    """Negative & positive audit for owner routing, reversed return, and dup+missing slots."""
    dist.init_process_group(
        backend="gloo",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=5),
    )
    try:
        owners = (0, 1)
        rows = [[[0], [1]], []]
        ids = torch.tensor(rows[rank], dtype=torch.int64).view(-1, 1)
        mask = ids >= 0
        w = torch.ones((len(ids), 1), dtype=torch.float32)
        x = torch.tensor([[10.0 * (rank + 1) + t] for t in range(len(ids))], dtype=torch.float32)
        x = x.view(-1, 1)
        topo = EPTopology.from_mapping(owners, 2, rank)
        expected_exec = [(0, 0, 0, 0), (0, 1, 1, 1)]
        expected_slots = torch.tensor(
            [[(rank + 1) * 100.0 + t * 10.0 + e] for t, r in enumerate(rows[rank]) for e in r],
            dtype=torch.float32,
        ).view(len(ids), 1, 1)

        for fault in ("ok", "owner_id", "owner_act", "return_rev", "dup_missing"):
            tr = _FaultInjectingGlooTransport(fault)
            seen: list[tuple[int, int, int, int]] = []
            observer = _SlotCaptureCombine()

            if fault == "owner_id":
                with pytest.raises(EPPlanError, match="not owned"):
                    build_ep_dispatch_plan(
                        topo, ids, valid_mask=mask, hidden_dim=1, dtype=x.dtype, transport=tr
                    )
                continue

            pl = build_ep_dispatch_plan(
                topo, ids, valid_mask=mask, hidden_dim=1, dtype=x.dtype, transport=tr
            )
            dp = dispatch(pl, x, tr)

            def _compute(
                eid: int,
                h_slice: torch.Tensor,
                *,
                _seen: list[tuple[int, int, int, int]] = seen,
            ) -> torch.Tensor:
                for val in h_slice[:, 0].tolist():
                    _seen.append((int(val) // 10 - 1, int(val) % 10, eid, dist.get_rank()))
                return h_slice * 10.0 + eid

            z = apply_local_experts(dp, _compute)
            return_and_combine(pl, z, ids, w, mask, tr, combine_adapter=observer)

            gathered_seen: list[list[tuple[int, int, int, int]]] = [[], []]
            dist.all_gather_object(gathered_seen, seen)
            actual_exec = sorted(item for sub in gathered_seen for item in sub)
            assert observer.slots is not None
            slots_ok = torch.equal(observer.slots, expected_slots)

            if fault == "ok":
                assert actual_exec == expected_exec
                assert slots_ok
            elif fault == "owner_act":
                # Swapped activations must be detected by owner/slot identity audit.
                assert actual_exec != expected_exec
                if rank == 0:
                    assert not slots_ok
            elif fault == "return_rev":
                if rank == 0:
                    assert not slots_ok
                    assert observer.slots.squeeze(-1).tolist() == [[111.0], [100.0]]
            elif fault == "dup_missing":
                if rank == 0:
                    assert not slots_ok
                    assert observer.slots.squeeze(-1).tolist() == [[100.0], [100.0]]

        dist.barrier()
    finally:
        dist.destroy_process_group()


@pytest.mark.ws2
@pytest.mark.skipif(
    _EXTERNAL_WORLD_SIZE != 1,
    reason="this multi-rank test spawns its own worker processes; run pytest directly",
)
def test_gloo_multirank_ep_plans_parity() -> None:
    port = _find_free_port()
    mp.spawn(_gloo_e2e_worker, args=(2, port), nprocs=2, join=True)


@pytest.mark.ws2
@pytest.mark.skipif(
    _EXTERNAL_WORLD_SIZE != 1,
    reason="this multi-rank test spawns its own worker processes; run pytest directly",
)
def test_gloo_unilateral_errors_abort_all_ranks_and_retry_cleanly() -> None:
    port = _find_free_port()
    mp.spawn(_gloo_unilateral_fail_and_retry_worker, args=(port,), nprocs=2, join=True)


def _gloo_mixed_plans_and_ep1_mismatch_worker(rank: int, port: int) -> None:
    """Round-2 P1 regressions:
    1) Mixing two same-count, different-routing plans A & B across ranks fails closed before
       transport on both dispatch and return_and_combine, and retries cleanly.
    2) Mixing dispatch on rank 0 with return_and_combine on rank 1 fails closed on stage mismatch.
    3) Passing an EP1 plan on rank 1 while rank 0 uses an EP2 plan on an EP2 transport fails
       closed on BOTH ranks without timeout for both dispatch and return_and_combine, and retries.
    """
    dist.init_process_group(
        backend="gloo",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=3),
    )
    try:
        tr = TorchDistributedEPTransport(device="cpu")
        topo = EPTopology.contiguous(4, 2, rank)
        x = torch.tensor([[10.0 + rank * 10.0]], dtype=torch.float32)
        w = torch.ones((1, 1), dtype=torch.float32)

        ids_a = torch.tensor([[2 * (1 - rank)]], dtype=torch.int64)  # r0->2, r1->0
        ids_b = torch.tensor([[2 * (1 - rank) + 1]], dtype=torch.int64)  # r0->3, r1->1
        plan_a = build_ep_dispatch_plan(topo, ids_a, hidden_dim=1, dtype=x.dtype, transport=tr)
        plan_b = build_ep_dispatch_plan(topo, ids_b, hidden_dim=1, dtype=x.dtype, transport=tr)

        # Identical count matrix [[0, 1], [1, 0]], but distinct routing -> distinct fingerprints!
        assert plan_a.global_send_matrix == plan_b.global_send_matrix == ((0, 1), (1, 0))
        assert plan_a.plan_fingerprint() != plan_b.plan_fingerprint()

        def _assert_valid_roundtrip(pl: EPDispatchPlan, ids: torch.Tensor) -> None:
            dp = dispatch(pl, x, tr)
            z = apply_local_experts(dp, lambda e, v: v + e)
            out = return_and_combine(pl, z, ids, w, transport=tr)
            _assert_bitwise_equal(out, x + ids.to(x.dtype))

        _assert_valid_roundtrip(plan_a, ids_a)
        _assert_valid_roundtrip(plan_b, ids_b)

        # 1a) Mixed plans A (rank 0) vs B (rank 1) in dispatch -> both fail closed fast.
        t0 = time.monotonic()
        with pytest.raises(EPPlanError, match="plan fingerprint mismatch"):
            dispatch(plan_a if rank == 0 else plan_b, x, tr)
        assert time.monotonic() - t0 < 2.0
        _assert_valid_roundtrip(plan_a, ids_a)

        # 1b) Mixed plans A (rank 0) vs B (rank 1) in return_and_combine -> both fail closed fast.
        z_a = apply_local_experts(dispatch(plan_a, x, tr), lambda e, v: v + e)
        z_b = apply_local_experts(dispatch(plan_b, x, tr), lambda e, v: v + e)
        t0 = time.monotonic()
        with pytest.raises(EPPlanError, match="plan fingerprint mismatch"):
            if rank == 0:
                return_and_combine(plan_a, z_a, ids_a, w, transport=tr)
            else:
                return_and_combine(plan_b, z_b, ids_b, w, transport=tr)
        assert time.monotonic() - t0 < 2.0
        _assert_valid_roundtrip(plan_a, ids_a)

        # 2) Stage mismatch: rank 0 calls dispatch while rank 1 calls return_and_combine.
        t0 = time.monotonic()
        with pytest.raises(EPPlanError, match="stage mismatch"):
            if rank == 0:
                dispatch(plan_a, x, tr)
            else:
                return_and_combine(plan_a, z_a, ids_a, w, transport=tr)
        assert time.monotonic() - t0 < 2.0
        _assert_valid_roundtrip(plan_a, ids_a)

        # 3a) Unilateral EP1 plan on rank 1 with EP2 transport in dispatch -> no timeout!
        ep1_plan = build_ep_dispatch_plan(
            EPTopology.contiguous(4, 1, 0), ids_a, hidden_dim=1, dtype=x.dtype
        )
        t0 = time.monotonic()
        with pytest.raises(EPPlanError, match="topology_rank_or_world_size_mismatch"):
            dispatch(ep1_plan if rank == 1 else plan_a, x, tr)
        assert time.monotonic() - t0 < 2.0
        _assert_valid_roundtrip(plan_a, ids_a)

        # 3b) Unilateral EP1 plan on rank 1 with EP2 transport in return_and_combine -> no timeout!
        t0 = time.monotonic()
        with pytest.raises(EPPlanError, match="topology_rank_or_world_size_mismatch"):
            return_and_combine(ep1_plan if rank == 1 else plan_a, z_a, ids_a, w, transport=tr)
        assert time.monotonic() - t0 < 2.0
        _assert_valid_roundtrip(plan_a, ids_a)

        dist.barrier()
    finally:
        dist.destroy_process_group()


@pytest.mark.ws2
@pytest.mark.skipif(
    _EXTERNAL_WORLD_SIZE != 1,
    reason="this multi-rank test spawns its own worker processes; run pytest directly",
)
def test_gloo_owner_and_fault_injection_negative_audits() -> None:
    port = _find_free_port()
    mp.spawn(_gloo_owner_and_fault_audit_worker, args=(port,), nprocs=2, join=True)


@pytest.mark.ws2
@pytest.mark.skipif(
    _EXTERNAL_WORLD_SIZE != 1,
    reason="this multi-rank test spawns its own worker processes; run pytest directly",
)
def test_gloo_mixed_plans_stage_mismatch_and_ep1_plan_on_ep2_transport() -> None:
    port = _find_free_port()
    mp.spawn(_gloo_mixed_plans_and_ep1_mismatch_worker, args=(port,), nprocs=2, join=True)


# ---------------------------------------------------------------------------
# 9. torch_npu-Gated 2-NPU HCCL Test
# ---------------------------------------------------------------------------


def _hccl_2npu_worker(rank: int, port: int) -> None:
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
        transport = TorchDistributedEPTransport(device=device)
        num_experts = 8
        hidden_dim = 32
        top_k = 2
        topo = EPTopology.contiguous(num_experts, 2, rank)
        expert_fn = _make_expert_fn(num_experts, hidden_dim, seed=910)

        for dtype in _FLOAT_DTYPES:
            gen = torch.Generator().manual_seed(2026 + rank)
            h_cpu = torch.randn(6, hidden_dim, generator=gen, dtype=torch.float32).to(dtype)
            ids_cpu = torch.tensor(
                [[7, 0], [3, 4], [5, 1], [2, 6], [4, 0], [1, -1]], dtype=torch.int64
            )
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
            golden_cpu = reference_single_device_moe_forward(
                h_cpu, ids_cpu, w_cpu, m_cpu, expert_fn
            )
            plan = build_ep_dispatch_plan(
                topo,
                ids_cpu.to(device),
                topk_weights=w_cpu.to(device),
                valid_mask=m_cpu.to(device),
                hidden_dim=hidden_dim,
                dtype=dtype,
                transport=transport,
            )
            disp = dispatch(plan, h_cpu.to(device), transport)
            out_dev = return_and_combine(
                plan,
                apply_local_experts(disp, expert_fn),
                ids_cpu.to(device),
                w_cpu.to(device),
                m_cpu.to(device),
                transport,
            )
            _assert_bitwise_equal(out_dev.to("cpu"), golden_cpu)

            ids_skew = torch.tensor([[0, 3], [1, 2], [3, 0], [2, 1], [0, 1], [2, 3]])
            m_skew = torch.ones((6, 2), dtype=torch.bool)
            golden_skew = reference_single_device_moe_forward(
                h_cpu, ids_skew, w_cpu, m_skew, expert_fn
            )
            plan_skew = build_ep_dispatch_plan(
                topo,
                ids_skew.to(device),
                topk_weights=w_cpu.to(device),
                valid_mask=m_skew.to(device),
                hidden_dim=hidden_dim,
                dtype=dtype,
                transport=transport,
            )
            if rank == 1:
                assert plan_skew.mappings.total_recv_slots == 0
            disp_skew = dispatch(plan_skew, h_cpu.to(device), transport)
            out_skew = return_and_combine(
                plan_skew,
                apply_local_experts(disp_skew, expert_fn),
                ids_skew.to(device),
                w_cpu.to(device),
                m_skew.to(device),
                transport,
            )
            _assert_bitwise_equal(out_skew.to("cpu"), golden_skew)

            if rank == 0:
                h_emp, ids_emp, w_emp, m_emp = h_cpu, ids_cpu, w_cpu, m_cpu
            else:
                h_emp = torch.empty((0, hidden_dim), dtype=dtype)
                ids_emp = torch.empty((0, top_k), dtype=torch.int64)
                w_emp = torch.empty((0, top_k), dtype=dtype)
                m_emp = torch.empty((0, top_k), dtype=torch.bool)
            golden_emp = reference_single_device_moe_forward(
                h_emp, ids_emp, w_emp, m_emp, expert_fn
            )
            plan_emp = build_ep_dispatch_plan(
                topo,
                ids_emp.to(device),
                topk_weights=w_emp.to(device),
                valid_mask=m_emp.to(device),
                hidden_dim=hidden_dim,
                dtype=dtype,
                transport=transport,
            )
            disp_emp = dispatch(plan_emp, h_emp.to(device), transport)
            out_emp = return_and_combine(
                plan_emp,
                apply_local_experts(disp_emp, expert_fn),
                ids_emp.to(device),
                w_emp.to(device),
                m_emp.to(device),
                transport,
            )
            _assert_bitwise_equal(out_emp.to("cpu"), golden_emp)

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
def test_hccl_2npu_ep_plans_and_bitwise_parity() -> None:
    port = _find_free_port()
    mp.spawn(_hccl_2npu_worker, args=(port,), nprocs=2, join=True)
