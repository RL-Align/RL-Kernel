# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Check exact route identities and integer offsets without float conversions."""

from __future__ import annotations

from dataclasses import dataclass, fields

import pytest
import torch

from rl_engine.ops.moe.dispatch_plan import MoEDispatchPlan
from rl_engine.reference.moe.dispatch_plan import PyTorchMoEDispatchPlanOp
from rl_engine.runtime.registry import KernelRegistry, OpBackend, kernel_registry


@dataclass(frozen=True)
class _Route:
    """Logical position of an assignment in the original router output."""

    token: int
    slot: int


@pytest.fixture(params=("pytorch_cpu", "pytorch_gpu", "triton_gpu"))
def implementation(request):
    """Exercise each backend directly so a fallback cannot pass for Triton."""
    if request.param == "pytorch_cpu":
        return kernel_registry.get_op("moe_dispatch_plan", "cpu"), "cpu"
    if not torch.cuda.is_available():
        pytest.skip("requires a CUDA or ROCm GPU")
    if request.param == "pytorch_gpu":
        return PyTorchMoEDispatchPlanOp(), "cuda"
    pytest.importorskip("triton")
    from rl_engine.backends.shared.triton.moe.dispatch_plan import TritonMoEDispatchPlanOp

    return TritonMoEDispatchPlanOp(), "cuda"


def _check_plan(plan: MoEDispatchPlan, ids: torch.Tensor, num_experts: int) -> None:
    """Append routes to Python buckets in token order, independently of sort and search."""
    buckets: list[list[_Route]] = [[] for _ in range(num_experts)]
    for token, choices in enumerate(ids.cpu().tolist()):
        for slot, expert in enumerate(choices):
            buckets[expert].append(_Route(token, slot))

    for field in fields(plan):
        value = getattr(plan, field.name)
        assert value.device == ids.device
        assert value.dtype == torch.int64
        assert value.is_contiguous()

    offsets = [0]
    row_experts = []
    row_tokens: list[int] = []
    row_slots = []
    inverse = torch.empty(ids.shape, dtype=torch.int64)
    for expert, bucket in enumerate(buckets):
        for route in bucket:
            inverse[route.token, route.slot] = len(row_tokens)
            row_experts.append(expert)
            row_tokens.append(route.token)
            row_slots.append(route.slot)
        offsets.append(len(row_tokens))

    assert plan.expert_counts.tolist() == [len(bucket) for bucket in buckets]
    assert plan.expert_offsets.tolist() == offsets
    assert plan.row_to_expert.tolist() == row_experts
    assert plan.row_to_token.tolist() == row_tokens
    assert plan.row_to_slot.tolist() == row_slots
    assert torch.equal(plan.slot_to_row.cpu(), inverse)


def test_pack_and_restore(implementation):
    """A token can appear in several expert batches and still recover each slot."""
    op, device = implementation
    ids = torch.tensor([[2, 0], [1, 2], [0, 2]], device=device)
    plan = op(ids, num_experts=4)
    assert plan.expert_counts.tolist() == [2, 1, 3, 0]
    assert plan.expert_offsets.tolist() == [0, 2, 3, 6, 6]
    assert plan.slot_to_row.tolist() == [[3, 0], [2, 4], [1, 5]]

    tokens = torch.tensor([[10, 11], [20, 21], [30, 31]], device=device)
    packed = tokens.index_select(0, plan.row_to_token)
    assert packed[:, 0].tolist() == [10, 30, 20, 10, 20, 30]
    assert torch.equal(packed[plan.slot_to_row], tokens[:, None, :].expand(-1, 2, -1))
    assert torch.equal(plan.row_to_expert[plan.slot_to_row], ids)


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize(
    "tokens,top_k,num_experts",
    [
        (0, 8, 256),  # Rank with no tokens.
        (1, 1, 1),
        (1, 8, 256),  # Decode, many empty experts.
        (17, 3, 13),  # Non-power-of-two slot count.
        (16, 8, 128),  # Exactly one row tile and a partial offset tile.
        (33, 8, 256),  # More routes than experts, including a partial row tile.
    ],
)
def test_stable_mapping(implementation, dtype, tokens, top_k, num_experts):
    op, device = implementation
    generator = torch.Generator().manual_seed(642)
    scores = torch.rand((tokens, num_experts), generator=generator)
    choices = scores.argsort(dim=1)[:, :top_k].to(device=device, dtype=dtype)
    ids = choices.repeat_interleave(2, dim=1)[:, ::2]
    original = ids.clone()
    plan = op(ids, num_experts)
    _check_plan(plan, ids, num_experts)
    assert torch.equal(ids, original)


def test_repeated_routes_and_skew(implementation):
    """Preserve every slot even when one expert receives almost all the routes."""
    op, device = implementation
    ids = torch.full((65, 8), 127, dtype=torch.int32, device=device)
    ids[0, 1] = 0
    ids[-1, 6] = 255
    plan = op(ids, 256)
    _check_plan(plan, ids, 256)
    assert plan.expert_counts[127].item() == ids.numel() - 2


def test_reordered_returns_keep_original_slot_identity(implementation):
    """A transport that moves rows must compose the inverse with the receive order."""
    op, device = implementation
    ids = torch.tensor([[7, 2, 4, 1, 0, 5, 6, 3], [2, 4, 7, 0, 1, 6, 3, 5]], device=device)
    plan = op(ids, 8)
    # Tag each mock expert output with its original route, then simulate a new row order.
    route_tags = plan.row_to_token * 8 + plan.row_to_slot
    arrival = torch.arange(ids.numel() - 1, -1, -1, device=device)
    returned = route_tags[arrival]
    slot_to_returned_row = torch.empty_like(plan.slot_to_row)
    tokens = plan.row_to_token[arrival]
    slots = plan.row_to_slot[arrival]
    slot_to_returned_row[tokens, slots] = torch.arange(ids.numel(), device=device)
    expected = torch.arange(ids.numel(), device=device).view_as(ids)
    assert not torch.equal(returned[plan.slot_to_row], expected)
    assert torch.equal(returned[slot_to_returned_row], expected)


@pytest.mark.parametrize("value", [-1, 4, 2**40])
def test_out_of_range_ids(value):
    # Keep deliberately invalid IDs on CPU to avoid a device assertion on GPU.
    ids = torch.tensor([[0, value], [2, 3]])
    with pytest.raises(RuntimeError, match="expert_ids"):
        PyTorchMoEDispatchPlanOp()(ids, 4)


@pytest.mark.parametrize("num_experts", [0, -1, True, 2.5])
def test_invalid_expert_count(num_experts):
    with pytest.raises(ValueError, match="num_experts"):
        PyTorchMoEDispatchPlanOp()(torch.tensor([[0]]), num_experts)


@pytest.mark.parametrize("shape", [(8,), (2, 0), (2, 1, 8)])
def test_invalid_shape(shape):
    with pytest.raises(ValueError, match="expert_ids.shape"):
        PyTorchMoEDispatchPlanOp()(torch.empty(shape, dtype=torch.int64), 8)


@pytest.mark.parametrize("dtype", [torch.bool, torch.int16, torch.float32])
def test_invalid_dtype(dtype):
    with pytest.raises(TypeError, match="expert_ids"):
        PyTorchMoEDispatchPlanOp()(torch.zeros((1, 1), dtype=dtype), 8)


def test_registry_and_fallback(monkeypatch):
    registry = KernelRegistry()
    reference = registry.get_op("moe_dispatch_plan", device="cpu")
    assert isinstance(reference, PyTorchMoEDispatchPlanOp)
    for platform in ("cuda", "rocm"):
        assert registry._priority_map[platform]["moe_dispatch_plan"] == [
            OpBackend.TRITON_MOE_DISPATCH_PLAN,
            OpBackend.PYTORCH_MOE_DISPATCH_PLAN,
        ]
    monkeypatch.setattr(registry, "_failed_backends", {OpBackend.TRITON_MOE_DISPATCH_PLAN.name})
    assert registry.get_op("moe_dispatch_plan", device="cuda:0") is reference
