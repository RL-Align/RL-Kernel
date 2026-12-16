# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Unit, multi-rank Gloo, and torch_npu-gated 2-NPU HCCL tests for Task 26 EP backward."""

from __future__ import annotations

import os
import socket
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from rl_engine.distributed.algorithms.expert_parallel import (
    DefaultFixedSlotCombineAdapter,
    EPDispatchPlan,
    EPDispatchResult,
    EPPlanError,
    EPTopology,
    SimulatedEPFabric,
    TorchDistributedEPTransport,
    build_ep_dispatch_plan,
    dispatch,
    apply_local_experts,
    reference_single_device_moe_forward,
    return_and_combine,
)
from rl_engine.distributed.algorithms.expert_parallel_backward import (
    EPBackwardResult,
    apply_local_expert_backward,
    combine_ep_input_gradients,
    compute_ep_slot_gradients,
    dispatch_slot_gradients_to_experts,
    ep_moe_backward,
    pack_ep_slot_gradients,
    reference_single_device_moe_backward,
    return_expert_input_gradients,
    unpack_ep_slot_gradients,
)
from rl_engine.distributed.transports.hccl import (
    HCCLEPTransport,
    HCCLEPTransportConfig,
)
from rl_engine.ops.moe.ep_backward import ep_moe_backward as ops_ep_moe_backward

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
    """Strict raw-byte equality (distinguishes dtype, shape, and +0.0 vs -0.0)."""
    assert actual.dtype == expected.dtype
    assert actual.shape == expected.shape
    if actual.numel() == 0:
        return
    assert torch.equal(
        actual.contiguous().view(torch.uint8),
        expected.contiguous().view(torch.uint8),
    )


def _make_linear_experts(num_experts: int, hidden_dim: int, seed: int = 20261215):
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
    """Capture the canonical socket outputs restored by the forward return path."""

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


def _run_forward(
    plan: EPDispatchPlan,
    hidden: torch.Tensor,
    ids: torch.Tensor,
    weights: torch.Tensor,
    mask: torch.Tensor,
    transport,
    expert_fn,
) -> tuple[EPDispatchResult, torch.Tensor, torch.Tensor]:
    disp = dispatch(plan, hidden, transport)
    exp_out = apply_local_experts(disp, expert_fn)
    capture = _CaptureCombine()
    out = return_and_combine(
        plan,
        exp_out,
        ids,
        weights,
        mask,
        transport,
        combine_adapter=capture,
    )
    assert capture.slots is not None
    return disp, capture.slots, out


# ---------------------------------------------------------------------------
# 1. Slot / gate-gradient primitive and masked-slot NaN isolation
# ---------------------------------------------------------------------------


@pytest.mark.unit
@pytest.mark.parametrize("dtype", _FLOAT_DTYPES)
@pytest.mark.parametrize("out_dtype", _FLOAT_DTYPES)
def test_compute_slot_gradients_dtypes_masks_and_nan_isolation(
    dtype: torch.dtype, out_dtype: torch.dtype
) -> None:
    gen = torch.Generator().manual_seed(777)
    num_tokens, top_k, hidden_dim = 5, 3, 8
    slot_outputs = torch.randn(
        num_tokens, top_k, hidden_dim, generator=gen, dtype=torch.float32
    ).to(dtype)
    grad_output = torch.randn(num_tokens, hidden_dim, generator=gen, dtype=torch.float32).to(dtype)
    topk_weights = torch.randn(num_tokens, top_k, generator=gen, dtype=torch.float32).to(dtype)
    mask = torch.tensor(
        [
            [True, True, False],
            [True, False, True],
            [False, False, False],
            [True, True, True],
            [False, True, True],
        ],
        dtype=torch.bool,
    )
    # Masked slots hold NaN/Inf so any leak into valid outputs is caught.
    slot_outputs_nan = slot_outputs.clone()
    slot_outputs_nan[~mask] = float("nan")
    topk_weights_inf = topk_weights.clone()
    topk_weights_inf[~mask] = float("inf")

    slot_grads, weight_grad = compute_ep_slot_gradients(
        slot_outputs_nan,
        grad_output,
        topk_weights_inf,
        mask,
        output_dtype=out_dtype,
    )
    assert slot_grads.dtype == out_dtype
    assert weight_grad.dtype == dtype
    assert torch.isfinite(slot_grads).all()
    assert torch.isfinite(weight_grad).all()
    assert torch.equal(slot_grads[~mask], torch.zeros_like(slot_grads[~mask]))
    assert torch.equal(weight_grad[~mask], torch.zeros_like(weight_grad[~mask]))

    # Independent float64 oracle on finite entries.
    slots_f64 = torch.where(mask.unsqueeze(-1), slot_outputs.to(torch.float64), 0.0)
    grad_f64 = grad_output.to(torch.float64)
    weights_f64 = torch.where(mask, topk_weights.to(torch.float64), 0.0)
    expected_slot = (grad_f64.unsqueeze(1) * weights_f64.unsqueeze(-1)).to(dtype=torch.float64)
    expected_weight = (slots_f64 * grad_f64.unsqueeze(1)).sum(dim=-1)
    tol_slot = {torch.float32: 1e-5, torch.bfloat16: 4e-2, torch.float16: 2e-3}[out_dtype]
    tol_weight = {torch.float32: 1e-5, torch.bfloat16: 4e-2, torch.float16: 2e-3}[dtype]
    torch.testing.assert_close(
        slot_grads.to(torch.float64), expected_slot, atol=tol_slot, rtol=tol_slot
    )
    torch.testing.assert_close(
        weight_grad.to(torch.float64), expected_weight, atol=tol_weight, rtol=tol_weight
    )


@pytest.mark.unit
def test_compute_slot_gradients_matches_autograd_fp32() -> None:
    gen = torch.Generator().manual_seed(1234)
    num_tokens, top_k, hidden_dim = 3, 2, 5
    slot_values = torch.randn(num_tokens, top_k, hidden_dim, generator=gen)
    grad_output = torch.randn(num_tokens, hidden_dim, generator=gen)
    weight_values = torch.randn(num_tokens, top_k, generator=gen)
    mask = torch.tensor([[True, False], [True, True], [False, True]], dtype=torch.bool)

    slot_leaf = slot_values.clone().requires_grad_(True)
    weight_leaf = weight_values.clone().requires_grad_(True)
    safe_slots = torch.where(mask.unsqueeze(-1), slot_leaf, 0.0)
    safe_weights = torch.where(mask, weight_leaf, 0.0)
    y = (safe_slots * safe_weights.unsqueeze(-1)).sum(dim=1)
    d_slot, d_weight = torch.autograd.grad((y * grad_output).sum(), [slot_leaf, weight_leaf])

    got_slot, got_weight = compute_ep_slot_gradients(slot_values, grad_output, weight_values, mask)
    torch.testing.assert_close(got_slot, d_slot, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(got_weight, d_weight, atol=1e-6, rtol=1e-6)
    assert torch.equal(got_slot[~mask], torch.zeros_like(got_slot[~mask]))


@pytest.mark.unit
def test_compute_slot_gradients_empty_and_fail_closed() -> None:
    empty_slots = torch.empty((0, 2, 4), dtype=torch.float32)
    empty_grad = torch.empty((0, 4), dtype=torch.float32)
    empty_weights = torch.empty((0, 2), dtype=torch.float32)
    slot_grads, weight_grad = compute_ep_slot_gradients(empty_slots, empty_grad, empty_weights)
    assert slot_grads.shape == (0, 2, 4)
    assert weight_grad.shape == (0, 2)

    slots = torch.ones((2, 2, 4), dtype=torch.float32)
    grad = torch.ones((2, 4), dtype=torch.float32)
    weights = torch.ones((2, 2), dtype=torch.float32)
    with pytest.raises(EPPlanError):
        compute_ep_slot_gradients(slots, grad[:1], weights)
    with pytest.raises(EPPlanError):
        compute_ep_slot_gradients(slots, grad, weights, torch.ones((2, 2)))
    with pytest.raises(EPPlanError):
        compute_ep_slot_gradients(slots.double(), grad, weights)


@pytest.mark.unit
@pytest.mark.parametrize("hidden_dim", (1, 5, 16, 17))
def test_weight_grad_uses_fixed_order_tree_reduction(hidden_dim: int) -> None:
    """Hidden-dim weight gradients use explicit pairwise tree order, not backend sum."""
    row = [float(i + 1) for i in range(hidden_dim)]
    # Make a value where reduction order matters: 2**24 + small terms.
    if hidden_dim >= 4:
        row[0] = float(2**24)
        row[1] = 1.0
        row[2] = 1.0
        row[3] = 1.0
    slot = torch.tensor([row], dtype=torch.float32).view(1, 1, hidden_dim)
    grad = torch.ones((1, hidden_dim), dtype=torch.float32)
    weights = torch.ones((1, 1), dtype=torch.float32)
    mask = torch.ones((1, 1), dtype=torch.bool)
    _, weight_grad = compute_ep_slot_gradients(slot, grad, weights, mask)

    # Independent explicit tree oracle: zero-pad to next power of two, half-fold.
    padded_width = 1
    while padded_width < hidden_dim:
        padded_width <<= 1
    values = [float(v) for v in row] + [0.0] * (padded_width - hidden_dim)
    while len(values) > 1:
        half = len(values) // 2
        values = [
            torch.tensor(values[i], dtype=torch.float32)
            .add(torch.tensor(values[i + half], dtype=torch.float32))
            .item()
            for i in range(half)
        ]
    expected = torch.tensor([[values[0]]], dtype=torch.float32)
    _assert_bitwise_equal(weight_grad, expected)


@pytest.mark.unit
@pytest.mark.parametrize("dtype", _FLOAT_DTYPES)
@pytest.mark.parametrize("hidden_dim", (1, 5, 16, 33))
def test_independent_fp64_reference_crosschecks_weight_and_input_grads(
    dtype: torch.dtype, hidden_dim: int
) -> None:
    """Cross-check production and bitwise reference against an independent FP64 oracle."""
    gen = torch.Generator().manual_seed(20261216 + hidden_dim)
    num_tokens, top_k, num_experts = 4, 2, 4
    expert_fn, expert_vjp_fn = _make_linear_experts(num_experts, hidden_dim, seed=91 + hidden_dim)
    hidden = torch.randn(num_tokens, hidden_dim, generator=gen, dtype=torch.float32).to(dtype)
    grad_output = torch.randn(num_tokens, hidden_dim, generator=gen, dtype=torch.float32).to(dtype)
    other_branches = (
        torch.randn(num_tokens, hidden_dim, generator=gen, dtype=torch.float32).to(dtype),
        torch.randn(num_tokens, hidden_dim, generator=gen, dtype=torch.float32).to(dtype),
    )
    ids = torch.tensor([[2, 0], [3, 1], [1, 2], [0, 3]], dtype=torch.int64)
    weights = (torch.rand(num_tokens, top_k, generator=gen, dtype=torch.float32) + 0.1).to(dtype)
    mask = torch.tensor(
        [[True, False], [True, True], [False, True], [True, True]],
        dtype=torch.bool,
    )
    ids[~mask] = -1
    weights[0, 1] = float("nan")
    weights[2, 0] = float("inf")

    topo = EPTopology.contiguous(num_experts, 1, 0)
    plan = build_ep_dispatch_plan(
        topo,
        ids,
        topk_weights=weights,
        valid_mask=mask,
        hidden_dim=hidden_dim,
        dtype=dtype,
    )
    disp, slots, _ = _run_forward(plan, hidden, ids, weights, mask, None, expert_fn)
    prod = ep_moe_backward(
        plan,
        disp,
        grad_output=grad_output,
        slot_outputs=slots,
        topk_ids=ids,
        topk_weights=weights,
        expert_vjp_fn=expert_vjp_fn,
        valid_mask=mask,
        other_branch_grads=other_branches,
        output_dtype=dtype,
    )
    ref = reference_single_device_moe_backward(
        hidden,
        ids,
        weights,
        grad_output,
        expert_fn,
        expert_vjp_fn,
        mask,
        other_branch_grads=other_branches,
        output_dtype=dtype,
    )
    # Preserve strict bitwise parity between production and reference.
    _assert_bitwise_equal(prod.input_grad, ref.input_grad)
    _assert_bitwise_equal(prod.routed_input_grad, ref.routed_input_grad)
    _assert_bitwise_equal(prod.slot_output_grads, ref.slot_output_grads)
    _assert_bitwise_equal(prod.slot_input_grads, ref.slot_input_grads)
    _assert_bitwise_equal(prod.topk_weight_grad, ref.topk_weight_grad)

    # Independent pure-PyTorch FP64 oracle (does not share _fixed_order_last_dim_sum).
    fp64_slot_grads = torch.zeros((num_tokens, top_k, hidden_dim), dtype=torch.float64)
    fp64_slot_dx = torch.zeros((num_tokens, top_k, hidden_dim), dtype=torch.float64)
    fp64_w_grad = torch.zeros((num_tokens, top_k), dtype=torch.float64)
    fp64_routed = torch.zeros((num_tokens, hidden_dim), dtype=torch.float64)
    for t in range(num_tokens):
        x_t = hidden[t : t + 1]
        dy_f64 = grad_output[t].to(torch.float64)
        for k in range(top_k):
            if not bool(mask[t, k].item()):
                continue
            eid = int(ids[t, k].item())
            expert_y_f64 = expert_fn(eid, x_t).squeeze(0).to(torch.float64)
            w_f64 = weights[t, k].to(torch.float64)
            d_slot = (dy_f64 * w_f64).to(dtype=dtype)
            fp64_slot_grads[t, k] = d_slot.to(torch.float64)
            fp64_w_grad[t, k] = (expert_y_f64 * dy_f64).sum(dim=-1)
            dx_row = expert_vjp_fn(eid, x_t, d_slot.unsqueeze(0)).squeeze(0)
            fp64_slot_dx[t, k] = dx_row.to(torch.float64)
            fp64_routed[t] = fp64_routed[t] + dx_row.to(torch.float64)
    fp64_total = fp64_routed.clone()
    for branch in other_branches:
        fp64_total = fp64_total + branch.to(torch.float64)

    tol = {
        torch.float32: (1e-5, 1e-5),
        torch.bfloat16: (2e-2, 2e-2),
        torch.float16: (5e-3, 5e-3),
    }[dtype]
    atol, rtol = tol
    torch.testing.assert_close(
        prod.topk_weight_grad.to(torch.float64), fp64_w_grad, atol=atol, rtol=rtol
    )
    torch.testing.assert_close(
        prod.input_grad.to(torch.float64), fp64_total, atol=atol, rtol=rtol
    )
    torch.testing.assert_close(
        prod.routed_input_grad.to(torch.float64), fp64_routed, atol=atol, rtol=rtol
    )
    torch.testing.assert_close(
        prod.slot_output_grads.to(torch.float64), fp64_slot_grads, atol=atol, rtol=rtol
    )
    torch.testing.assert_close(
        prod.slot_input_grads.to(torch.float64), fp64_slot_dx, atol=atol, rtol=rtol
    )
    assert torch.equal(prod.topk_weight_grad[~mask], torch.zeros_like(prod.topk_weight_grad[~mask]))
    assert torch.equal(
        prod.slot_output_grads[~mask], torch.zeros_like(prod.slot_output_grads[~mask])
    )


# ---------------------------------------------------------------------------
# 2. Fixed-order input-gradient combine, other branches, and permutation safety
# ---------------------------------------------------------------------------


@pytest.mark.unit
@pytest.mark.parametrize("dtype", _FLOAT_DTYPES)
@pytest.mark.parametrize("order", _COMBINE_ORDERS)
def test_combine_input_gradients_matches_slot_combine_and_fixed_order(
    dtype: torch.dtype, order: str
) -> None:
    gen = torch.Generator().manual_seed(2026)
    num_tokens, top_k, hidden_dim = 4, 3, 8
    slot_grads = torch.randn(num_tokens, top_k, hidden_dim, generator=gen, dtype=torch.float32).to(
        dtype
    )
    topk_ids = torch.tensor([[4, 1, 7], [2, 0, 5], [6, 3, 1], [0, 2, 4]], dtype=torch.int64)
    mask = torch.tensor(
        [
            [True, True, True],
            [True, False, True],
            [False, False, False],
            [True, True, False],
        ],
        dtype=torch.bool,
    )
    slot_grads_nan = slot_grads.clone()
    slot_grads_nan[~mask] = float("nan")
    branches = (
        torch.randn(num_tokens, hidden_dim, generator=gen).to(dtype),
        torch.randn(num_tokens, hidden_dim, generator=gen).to(dtype),
    )

    got = combine_ep_input_gradients(
        slot_grads_nan,
        topk_ids,
        mask,
        combine_order=order,
        other_branch_grads=branches,
        output_dtype=dtype,
    )

    # Reuse the Task 16 default adapter with unit weights as the slot-sum oracle.
    unit_weights = torch.ones((num_tokens, top_k), dtype=torch.float32)
    routed_f32 = DefaultFixedSlotCombineAdapter().combine(
        torch.where(mask.unsqueeze(-1), slot_grads_nan, 0.0),
        topk_ids,
        unit_weights,
        mask,
        output_dtype=torch.float32,
        combine_order=order,
    )
    expected_acc = routed_f32
    for branch in branches:
        expected_acc = expected_acc + branch.to(torch.float32)
    _assert_bitwise_equal(got, expected_acc.to(dtype))

    # Without other branches the combine must match the Task 16 adapter bitwise.
    routed_out = combine_ep_input_gradients(
        slot_grads_nan, topk_ids, mask, combine_order=order, output_dtype=dtype
    )
    _assert_bitwise_equal(
        routed_out,
        routed_f32.to(dtype),
    )


@pytest.mark.unit
def test_combine_input_gradients_fixed_branch_order_is_declared() -> None:
    num_tokens, top_k, hidden_dim = 2, 2, 4
    slot_grads = torch.zeros((num_tokens, top_k, hidden_dim), dtype=torch.float32)
    slot_grads[:, 0, :] = 1.0e8
    topk_ids = torch.zeros((num_tokens, top_k), dtype=torch.int64)
    mask = torch.ones((num_tokens, top_k), dtype=torch.bool)
    branch0 = torch.full((num_tokens, hidden_dim), -1.0e8, dtype=torch.float32)
    branch1 = torch.ones((num_tokens, hidden_dim), dtype=torch.float32)
    declared = combine_ep_input_gradients(
        slot_grads,
        topk_ids,
        mask,
        combine_order="expert_id",
        other_branch_grads=(branch0, branch1),
        output_dtype=torch.float32,
    )
    reversed_order = combine_ep_input_gradients(
        slot_grads,
        topk_ids,
        mask,
        combine_order="expert_id",
        other_branch_grads=(branch1, branch0),
        output_dtype=torch.float32,
    )
    # ((0 + 1e8) - 1e8) + 1 == 1, while ((0 + 1e8) + 1) - 1e8 == 0 in FP32.
    assert torch.equal(declared, torch.ones((num_tokens, hidden_dim)))
    assert torch.equal(reversed_order, torch.zeros((num_tokens, hidden_dim)))


@pytest.mark.unit
def test_combine_input_gradients_slot_permutation_invariance_and_empty() -> None:
    gen = torch.Generator().manual_seed(99)
    num_tokens, top_k, hidden_dim = 6, 3, 8
    base_ids = torch.tensor(
        [
            [0, 2, 5],
            [5, 1, 3],
            [4, 6, 2],
            [1, 0, 7],
            [3, 4, 1],
            [6, 5, 0],
        ],
        dtype=torch.int64,
    )
    mask = torch.tensor(
        [
            [True, True, True],
            [True, True, True],
            [True, False, True],
            [True, True, True],
            [True, True, False],
            [True, True, True],
        ],
        dtype=torch.bool,
    )
    slot_grads = torch.randn(num_tokens, top_k, hidden_dim, generator=gen, dtype=torch.bfloat16)
    canonical = combine_ep_input_gradients(slot_grads, base_ids, mask, combine_order="expert_id")
    perm = torch.tensor([2, 0, 1], dtype=torch.int64)
    permuted = combine_ep_input_gradients(
        slot_grads[:, perm, :],
        base_ids[:, perm],
        mask[:, perm],
        combine_order="expert_id",
    )
    _assert_bitwise_equal(permuted, canonical)

    empty = combine_ep_input_gradients(
        torch.empty((0, 2, 4), dtype=torch.float32),
        torch.empty((0, 2), dtype=torch.int64),
        torch.empty((0, 2), dtype=torch.bool),
        combine_order="expert_id",
    )
    assert empty.shape == (0, 4)
    with pytest.raises(EPPlanError):
        combine_ep_input_gradients(
            torch.ones((2, 2, 4)),
            torch.ones((2, 2), dtype=torch.int64),
            combine_order="not_an_order",
        )
    with pytest.raises(EPPlanError):
        combine_ep_input_gradients(
            torch.ones((2, 2, 4)),
            torch.ones((2, 2), dtype=torch.int64),
            other_branch_grads=(torch.ones((3, 4)),),
        )


# ---------------------------------------------------------------------------
# 3. Single-device reference vs autograd and single-rank EP path
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_reference_backward_matches_autograd_fp32() -> None:
    gen = torch.Generator().manual_seed(4321)
    num_tokens, top_k, hidden_dim = 3, 2, 5
    num_experts = 4
    expert_fn, expert_vjp_fn = _make_linear_experts(num_experts, hidden_dim, seed=55)
    hidden = torch.randn(num_tokens, hidden_dim, generator=gen)
    ids = torch.tensor([[0, 2], [3, 1], [2, 0]], dtype=torch.int64)
    weights = torch.rand(num_tokens, top_k, generator=gen)
    grad_output = torch.randn(num_tokens, hidden_dim, generator=gen)
    mask = torch.tensor([[True, True], [True, False], [True, True]], dtype=torch.bool)

    hidden_leaf = hidden.clone().requires_grad_(True)
    weights_leaf = weights.clone().requires_grad_(True)
    out = reference_single_device_moe_forward(hidden_leaf, ids, weights_leaf, mask, expert_fn)
    d_hidden, d_weights = torch.autograd.grad(
        (out * grad_output).sum(), [hidden_leaf, weights_leaf]
    )

    ref = reference_single_device_moe_backward(
        hidden, ids, weights, grad_output, expert_fn, expert_vjp_fn, mask
    )
    torch.testing.assert_close(ref.input_grad, d_hidden, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(ref.topk_weight_grad, d_weights, atol=1e-5, rtol=1e-5)


@pytest.mark.unit
@pytest.mark.parametrize("dtype", _FLOAT_DTYPES)
@pytest.mark.parametrize("order", _COMBINE_ORDERS)
def test_single_rank_ep_backward_matches_reference(dtype: torch.dtype, order: str) -> None:
    gen = torch.Generator().manual_seed(2468)
    num_experts, hidden_dim, top_k = 4, 8, 2
    num_tokens = 3
    expert_fn, expert_vjp_fn = _make_linear_experts(num_experts, hidden_dim, seed=77)
    hidden = torch.randn(num_tokens, hidden_dim, generator=gen).to(dtype)
    ids = torch.tensor([[3, 0], [1, 2], [2, 3]], dtype=torch.int64)
    weights = torch.rand(num_tokens, top_k, generator=gen).to(dtype)
    mask = torch.tensor([[True, True], [False, True], [True, True]], dtype=torch.bool)
    grad_output = torch.randn(num_tokens, hidden_dim, generator=gen).to(dtype)
    branches = (torch.randn(num_tokens, hidden_dim, generator=gen).to(dtype),)

    topo = EPTopology.contiguous(num_experts, 1, 0)
    plan = build_ep_dispatch_plan(
        topo,
        ids,
        topk_weights=weights,
        valid_mask=mask,
        hidden_dim=hidden_dim,
        dtype=dtype,
        combine_order=order,
    )
    plan.verify_invariants()
    disp, slots, _ = _run_forward(plan, hidden, ids, weights, mask, None, expert_fn)
    result = ops_ep_moe_backward(
        plan,
        disp,
        grad_output=grad_output,
        slot_outputs=slots,
        topk_ids=ids,
        topk_weights=weights,
        expert_vjp_fn=expert_vjp_fn,
        valid_mask=mask,
        transport=None,
        other_branch_grads=branches,
        output_dtype=dtype,
    )
    golden = reference_single_device_moe_backward(
        hidden,
        ids,
        weights,
        grad_output,
        expert_fn,
        expert_vjp_fn,
        mask,
        combine_order=order,
        other_branch_grads=branches,
        output_dtype=dtype,
    )
    _assert_bitwise_equal(result.input_grad, golden.input_grad)
    _assert_bitwise_equal(result.routed_input_grad, golden.routed_input_grad)
    _assert_bitwise_equal(result.slot_output_grads, golden.slot_output_grads)
    _assert_bitwise_equal(result.slot_input_grads, golden.slot_input_grads)
    _assert_bitwise_equal(result.topk_weight_grad, golden.topk_weight_grad)

    packed = pack_ep_slot_gradients(plan, result.slot_output_grads)
    unpacked = unpack_ep_slot_gradients(plan, packed)
    expected = torch.where(mask.unsqueeze(-1), result.slot_output_grads, 0.0)
    _assert_bitwise_equal(unpacked, expected)


# ---------------------------------------------------------------------------
# 4. Simulated multi-rank fabric: parity, skew/empty cases, arrival order
# ---------------------------------------------------------------------------


def _make_scenario(
    scenario: str,
    world_size: int,
    num_experts: int,
    hidden_dim: int,
    top_k: int,
    dtype: torch.dtype,
):
    gen = torch.Generator().manual_seed(3030 + world_size)
    per_rank = []
    for rank in range(world_size):
        if scenario == "empty_rank" and rank > 0:
            n_tok = 0
        elif scenario == "all_empty":
            n_tok = 0
        else:
            n_tok = 4 + rank
        h = torch.randn(n_tok, hidden_dim, generator=gen).to(dtype)
        dy = torch.randn(n_tok, hidden_dim, generator=gen).to(dtype)
        if scenario == "skew":
            ids = torch.zeros((n_tok, top_k), dtype=torch.int64)
            for k in range(1, top_k):
                ids[:, k] = k % num_experts
        elif scenario == "empty_expert":
            # Route only to experts other than each rank's last local expert so every
            # rank owns at least one expert that receives zero tokens.
            base, rem = divmod(num_experts, world_size)
            excluded: set[int] = set()
            start = 0
            for r in range(world_size):
                count = base + (1 if r < rem else 0)
                if count > 0:
                    excluded.add(start + count - 1)
                start += count
            allowed = [e for e in range(num_experts) if e not in excluded]
            probs = torch.ones(len(allowed), dtype=torch.float32) / len(allowed)
            picks = torch.multinomial(probs, n_tok * top_k, replacement=True, generator=gen)
            ids = torch.tensor([allowed[int(p)] for p in picks], dtype=torch.int64).view(
                n_tok, top_k
            )
        else:
            ids = torch.randint(0, num_experts, (n_tok, top_k), generator=gen, dtype=torch.int64)
        ids = ids.to(torch.int64)
        w = torch.rand(n_tok, top_k, generator=gen, dtype=torch.float32).to(dtype)
        mask = torch.ones((n_tok, top_k), dtype=torch.bool)
        if scenario == "masked" and n_tok > 0:
            ids[0, 0] = -1
            w[0, 0] = float("nan")
            mask[0, 0] = False
            if top_k > 1 and n_tok > 1:
                ids[-1, -1] = -1
                w[-1, -1] = float("inf")
                mask[-1, -1] = False
        branches = (
            torch.randn(n_tok, hidden_dim, generator=gen).to(dtype),
            torch.randn(n_tok, hidden_dim, generator=gen).to(dtype),
        )
        per_rank.append((h, ids, w, mask, dy, branches))
    return per_rank


@pytest.mark.unit
@pytest.mark.parametrize("dtype", _FLOAT_DTYPES)
@pytest.mark.parametrize("order", _COMBINE_ORDERS)
@pytest.mark.parametrize(
    "scenario", ("balanced", "skew", "empty_rank", "empty_expert", "all_empty", "masked")
)
def test_simulated_fabric_backward_matches_reference(
    dtype: torch.dtype, order: str, scenario: str
) -> None:
    world_size = 2
    num_experts = 6
    hidden_dim = 16
    top_k = 2
    expert_fn, expert_vjp_fn = _make_linear_experts(num_experts, hidden_dim, seed=101)
    fabric = SimulatedEPFabric(world_size)
    per_rank = _make_scenario(scenario, world_size, num_experts, hidden_dim, top_k, dtype)

    def _run_rank(rank: int) -> tuple[EPDispatchPlan, EPBackwardResult]:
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
        disp, slots, fwd = _run_forward(plan, h, ids, w, mask, transport, expert_fn)
        golden_fwd = reference_single_device_moe_forward(
            h, ids, w, mask, expert_fn, combine_order=order
        )
        _assert_bitwise_equal(fwd, golden_fwd)
        result = ep_moe_backward(
            plan,
            disp,
            grad_output=dy,
            slot_outputs=slots,
            topk_ids=ids,
            topk_weights=w,
            expert_vjp_fn=expert_vjp_fn,
            valid_mask=mask,
            transport=transport,
            other_branch_grads=branches,
            output_dtype=dtype,
        )
        return plan, result

    with ThreadPoolExecutor(max_workers=world_size) as pool:
        results = list(pool.map(_run_rank, range(world_size)))

    for rank, (plan, result) in enumerate(results):
        h, ids, w, mask, dy, branches = per_rank[rank]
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
        _assert_bitwise_equal(result.input_grad, golden.input_grad)
        _assert_bitwise_equal(result.routed_input_grad, golden.routed_input_grad)
        _assert_bitwise_equal(result.slot_output_grads, golden.slot_output_grads)
        _assert_bitwise_equal(result.slot_input_grads, golden.slot_input_grads)
        _assert_bitwise_equal(result.topk_weight_grad, golden.topk_weight_grad)
        masked = ~mask
        assert torch.equal(
            result.slot_input_grads[masked],
            torch.zeros_like(result.slot_input_grads[masked]),
        )
        assert torch.equal(
            result.topk_weight_grad[masked], torch.zeros_like(result.topk_weight_grad[masked])
        )
        if scenario == "empty_expert":
            assert any(count == 0 for count in plan.mappings.local_expert_counts)


@pytest.mark.unit
@pytest.mark.parametrize("arrival_order", ((2, 0, 1), (1, 2, 0), (0, 2, 1)))
def test_backward_is_bitwise_invariant_to_peer_arrival_order(
    arrival_order: tuple[int, ...],
) -> None:
    world_size = 3
    num_experts = 5
    hidden_dim = 12
    top_k = 2
    dtype = torch.bfloat16
    order = "expert_id"
    expert_fn, expert_vjp_fn = _make_linear_experts(num_experts, hidden_dim, seed=202)
    fabric = SimulatedEPFabric(world_size, arrival_order=arrival_order)
    per_rank = _make_scenario("balanced", world_size, num_experts, hidden_dim, top_k, dtype)

    def _run_rank(rank: int) -> EPBackwardResult:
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
        disp, slots, _ = _run_forward(plan, h, ids, w, mask, transport, expert_fn)
        return ep_moe_backward(
            plan,
            disp,
            grad_output=dy,
            slot_outputs=slots,
            topk_ids=ids,
            topk_weights=w,
            expert_vjp_fn=expert_vjp_fn,
            valid_mask=mask,
            transport=transport,
            other_branch_grads=branches,
            output_dtype=dtype,
        )

    with ThreadPoolExecutor(max_workers=world_size) as pool:
        results = list(pool.map(_run_rank, range(world_size)))
    for rank, result in enumerate(results):
        h, ids, w, mask, dy, branches = per_rank[rank]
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
        _assert_bitwise_equal(result.input_grad, golden.input_grad)
        _assert_bitwise_equal(result.topk_weight_grad, golden.topk_weight_grad)


@pytest.mark.unit
def test_low_level_backward_stages_compose_to_high_level_result() -> None:
    world_size = 2
    num_experts = 4
    hidden_dim = 16
    top_k = 2
    dtype = torch.float32
    order = "expert_id"
    expert_fn, expert_vjp_fn = _make_linear_experts(num_experts, hidden_dim, seed=303)
    fabric = SimulatedEPFabric(world_size)
    per_rank = _make_scenario("balanced", world_size, num_experts, hidden_dim, top_k, dtype)

    def _run_rank(rank: int) -> tuple[EPBackwardResult, EPBackwardResult]:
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
        disp, slots, _ = _run_forward(plan, h, ids, w, mask, transport, expert_fn)
        high = ep_moe_backward(
            plan,
            disp,
            grad_output=dy,
            slot_outputs=slots,
            topk_ids=ids,
            topk_weights=w,
            expert_vjp_fn=expert_vjp_fn,
            valid_mask=mask,
            transport=transport,
            other_branch_grads=branches,
            output_dtype=dtype,
        )

        slot_grads, weight_grad = compute_ep_slot_gradients(
            slots, dy, w, mask, output_dtype=plan.dtype
        )
        grouped_grads = dispatch_slot_gradients_to_experts(plan, slot_grads, transport)
        grouped_dx = apply_local_expert_backward(disp, grouped_grads, expert_vjp_fn)
        returned_slots = return_expert_input_gradients(plan, grouped_dx, transport)
        combined = combine_ep_input_gradients(
            returned_slots,
            ids,
            mask,
            combine_order=order,
            other_branch_grads=branches,
            output_dtype=dtype,
        )
        low = EPBackwardResult(
            input_grad=combined,
            routed_input_grad=combine_ep_input_gradients(
                returned_slots, ids, mask, combine_order=order, output_dtype=dtype
            ),
            slot_output_grads=compute_ep_slot_gradients(
                slots, dy, w, mask, output_dtype=plan.dtype
            )[0],
            slot_input_grads=returned_slots,
            topk_weight_grad=weight_grad,
        )
        return high, low

    with ThreadPoolExecutor(max_workers=world_size) as pool:
        results = list(pool.map(_run_rank, range(world_size)))
    for high, low in results:
        _assert_bitwise_equal(high.input_grad, low.input_grad)
        _assert_bitwise_equal(high.routed_input_grad, low.routed_input_grad)
        _assert_bitwise_equal(high.slot_output_grads, low.slot_output_grads)
        _assert_bitwise_equal(high.slot_input_grads, low.slot_input_grads)
        _assert_bitwise_equal(high.topk_weight_grad, low.topk_weight_grad)


# ---------------------------------------------------------------------------
# 5. Fail-closed handshakes, stale/mixed plans, and clean retry (simulated)
# ---------------------------------------------------------------------------


def _run_threaded(world_size: int, fn) -> list:
    with ThreadPoolExecutor(max_workers=world_size) as pool:
        futures = [pool.submit(fn, rank) for rank in range(world_size)]
        return [future.result(timeout=15.0) for future in futures]


@pytest.mark.unit
def test_backward_unilateral_errors_abort_all_ranks_and_retry_cleanly() -> None:
    world_size = 2
    num_experts = 4
    hidden_dim = 16
    top_k = 2
    dtype = torch.float32
    order = "expert_id"
    expert_fn, expert_vjp_fn = _make_linear_experts(num_experts, hidden_dim, seed=404)
    fabric = SimulatedEPFabric(world_size)
    per_rank = _make_scenario("balanced", world_size, num_experts, hidden_dim, top_k, dtype)

    # Build valid forward state on all ranks via a barrier-synchronized setup pass.
    setup: dict[int, tuple] = {}

    def _setup_rank(rank: int) -> None:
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
        disp, slots, _ = _run_forward(plan, h, ids, w, mask, transport, expert_fn)
        setup[rank] = (topo, transport, plan, disp, slots, h, ids, w, mask, dy, branches)

    _run_threaded(world_size, _setup_rank)

    def _clean_backward(rank: int) -> EPBackwardResult:
        topo, transport, plan, disp, slots, h, ids, w, mask, dy, branches = setup[rank]
        return ep_moe_backward(
            plan,
            disp,
            grad_output=dy,
            slot_outputs=slots,
            topk_ids=ids,
            topk_weights=w,
            expert_vjp_fn=expert_vjp_fn,
            valid_mask=mask,
            transport=transport,
            other_branch_grads=branches,
            output_dtype=dtype,
        )

    def _assert_clean_retry() -> None:
        retry = _run_threaded(world_size, _clean_backward)
        for rank, result in enumerate(retry):
            h, ids, w, mask, dy, branches = per_rank[rank]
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
            _assert_bitwise_equal(result.input_grad, golden.input_grad)

    def _call_with_fault(rank: int, fault: str) -> None:
        topo, transport, plan, disp, slots, h, ids, w, mask, dy, branches = setup[rank]
        kwargs = dict(
            grad_output=dy,
            slot_outputs=slots,
            topk_ids=ids,
            topk_weights=w,
            expert_vjp_fn=expert_vjp_fn,
            valid_mask=mask,
            transport=transport,
            other_branch_grads=branches,
            output_dtype=dtype,
        )
        if fault == "bad_grad_shape" and rank == 1:
            kwargs["grad_output"] = dy[:1]
        if fault == "drifted_ids" and rank == 1:
            kwargs["topk_ids"] = torch.flip(ids, dims=[1])
        if fault == "drifted_mask" and rank == 1:
            drifted = mask.clone()
            drifted[0, 0] = not bool(drifted[0, 0].item())
            kwargs["valid_mask"] = drifted
        if fault == "vjp_error":
            local_vjp = expert_vjp_fn

            def _boomy(eid, x, grad):
                if rank == 0:
                    raise RuntimeError("injected expert VJP failure")
                return local_vjp(eid, x, grad)

            kwargs["expert_vjp_fn"] = _boomy
        ep_moe_backward(plan, disp, **kwargs)

    for fault in ("bad_grad_shape", "drifted_ids", "drifted_mask", "vjp_error"):
        started = time.monotonic()
        with pytest.raises(EPPlanError):
            _run_threaded(world_size, lambda r, f=fault: _call_with_fault(r, f))
        assert time.monotonic() - started < 5.0
        _assert_clean_retry()

    # Mismatched plan/request across ranks must fail before any payload movement.
    other_per_rank = _make_scenario("masked", world_size, num_experts, hidden_dim, top_k, dtype)
    other_setup: dict[int, tuple] = {}

    def _setup_other(rank: int) -> None:
        h, ids, w, mask, dy, branches = other_per_rank[rank]
        topo, transport, plan, *_ = setup[rank]
        other_plan = build_ep_dispatch_plan(
            topo,
            ids,
            topk_weights=w,
            valid_mask=mask,
            hidden_dim=hidden_dim,
            dtype=dtype,
            combine_order=order,
            transport=transport,
        )
        other_disp, other_slots, _ = _run_forward(other_plan, h, ids, w, mask, transport, expert_fn)
        other_setup[rank] = (other_plan, other_disp, other_slots, h, ids, w, mask, dy, branches)

    _run_threaded(world_size, _setup_other)

    def _mixed_plan_call(rank: int) -> None:
        if rank == 0:
            topo, transport, plan, disp, slots, h, ids, w, mask, dy, branches = setup[rank]
        else:
            other_plan, other_disp, other_slots, h, ids, w, mask, dy, branches = other_setup[rank]
            transport = setup[rank][1]
            plan, disp, slots = other_plan, other_disp, other_slots
        ep_moe_backward(
            plan,
            disp,
            grad_output=dy,
            slot_outputs=slots,
            topk_ids=ids,
            topk_weights=w,
            expert_vjp_fn=expert_vjp_fn,
            valid_mask=mask,
            transport=transport,
            other_branch_grads=branches,
            output_dtype=dtype,
        )

    started = time.monotonic()
    with pytest.raises(EPPlanError):
        _run_threaded(world_size, _mixed_plan_call)
    assert time.monotonic() - started < 5.0
    _assert_clean_retry()


@pytest.mark.unit
def test_backward_rejects_mixed_forward_requests_with_same_routing() -> None:
    """Requests A/B share routing but differ in payload; mixing them must fail closed."""
    world_size = 2
    num_experts = 2
    hidden_dim = 1
    top_k = 1
    dtype = torch.float32
    fabric = SimulatedEPFabric(world_size)

    def expert_fn(eid: int, x: torch.Tensor) -> torch.Tensor:
        del eid
        return (x.to(torch.float32) * x.to(torch.float32)).to(dtype=x.dtype)

    def expert_vjp_fn(eid: int, x: torch.Tensor, dy: torch.Tensor) -> torch.Tensor:
        del eid
        return (2.0 * x.to(torch.float32) * dy.to(torch.float32)).to(dtype=dy.dtype)

    # Mutual cross-rank routing: rank 0 token -> expert 1 (rank 1), rank 1 token ->
    # expert 0 (rank 0). Request A x=(2, 7), request B x=(7, 2) -> expected dX A=(4, 14),
    # B=(14, 4); mixing A on rank 0 with B on rank 1 would silently return (14, 4).
    payloads = {"A": (2.0, 7.0), "B": (7.0, 2.0)}
    state: dict[tuple[str, int], tuple] = {}
    for name, values in payloads.items():
        hidden_by_rank = {
            rank: torch.tensor([[values[rank]]], dtype=dtype) for rank in range(world_size)
        }

        def _forward(rank: int, _hidden=hidden_by_rank, _name=name) -> None:
            topo = EPTopology.contiguous(num_experts, world_size, rank)
            transport = fabric.transport_for_rank(rank)
            ids = torch.tensor([[1 if rank == 0 else 0]], dtype=torch.int64)
            weights = torch.ones((1, top_k), dtype=dtype)
            mask = torch.ones((1, top_k), dtype=torch.bool)
            plan = build_ep_dispatch_plan(
                topo,
                ids,
                topk_weights=weights,
                valid_mask=mask,
                hidden_dim=hidden_dim,
                dtype=dtype,
                transport=transport,
            )
            disp = dispatch(plan, _hidden[rank], transport)
            exp_out = apply_local_experts(disp, expert_fn)
            capture = _CaptureCombine()
            forward = return_and_combine(
                plan, exp_out, ids, weights, mask, transport, combine_adapter=capture
            )
            assert capture.slots is not None
            state[(_name, rank)] = (
                plan,
                disp,
                capture.slots,
                ids,
                weights,
                mask,
                _hidden[rank],
                forward,
            )

        _run_threaded(world_size, _forward)

    for rank in range(world_size):
        plan_a, disp_a, *_ = state[("A", rank)]
        plan_b, disp_b, *_ = state[("B", rank)]
        assert plan_a.plan_fingerprint() == plan_b.plan_fingerprint()
        assert disp_a.request_digest != disp_b.request_digest
        assert disp_a.request_digest != -1

    def _backward_call(name: str, rank: int) -> EPBackwardResult:
        plan, disp, slots, ids, weights, mask, hidden, _ = state[(name, rank)]
        transport = fabric.transport_for_rank(rank)
        return ep_moe_backward(
            plan,
            disp,
            grad_output=torch.ones_like(hidden),
            slot_outputs=slots,
            topk_ids=ids,
            topk_weights=weights,
            expert_vjp_fn=expert_vjp_fn,
            valid_mask=mask,
            transport=transport,
            output_dtype=dtype,
        )

    def _mixed_backward_call(rank: int) -> EPBackwardResult:
        return _backward_call("A" if rank == 0 else "B", rank)

    started = time.monotonic()
    with pytest.raises(EPPlanError):
        _run_threaded(world_size, _mixed_backward_call)
    assert time.monotonic() - started < 5.0

    expected = {"A": ((4.0,), (14.0,)), "B": ((14.0,), (4.0,))}
    for name in ("A", "B"):
        results = _run_threaded(world_size, lambda r, _name=name: _backward_call(_name, r))
        for rank, result in enumerate(results):
            expected_dx = torch.tensor([[expected[name][rank][0]]], dtype=dtype)
            _assert_bitwise_equal(result.input_grad, expected_dx)
            _, _, _, _, _, _, _, forward = state[(name, rank)]
            # Forward values confirm the payload setup: 2^2=4, 7^2=49 summed per rank.
            assert forward.shape == (1, hidden_dim)

    # A dispatch result without a bound forward request digest must fail closed.
    def _unset_digest_call(rank: int) -> EPBackwardResult:
        plan, disp, slots, ids, weights, mask, hidden, _ = state[("A", rank)]
        unset = replace(disp, request_digest=-1)
        transport = fabric.transport_for_rank(rank)
        return ep_moe_backward(
            plan,
            unset,
            grad_output=torch.ones_like(hidden),
            slot_outputs=slots,
            topk_ids=ids,
            topk_weights=weights,
            expert_vjp_fn=expert_vjp_fn,
            valid_mask=mask,
            transport=transport,
            output_dtype=dtype,
        )

    with pytest.raises(EPPlanError):
        _run_threaded(world_size, _unset_digest_call)


@pytest.mark.unit
def test_backward_rejects_same_payload_different_forward_experts() -> None:
    """Two full forwards with identical x/w/route but different expert weights."""
    world_size = 2
    num_experts = 2
    hidden_dim = 1
    dtype = torch.float32
    fabric = SimulatedEPFabric(world_size)
    ids = {
        0: torch.tensor([[1]], dtype=torch.int64),
        1: torch.tensor([[0]], dtype=torch.int64),
    }
    hidden = torch.ones((1, 1), dtype=dtype)
    weights = torch.ones((1, 1), dtype=dtype)
    mask = torch.ones((1, 1), dtype=torch.bool)
    plans: dict[int, EPDispatchPlan] = {}

    def _build(rank: int) -> None:
        topo = EPTopology.contiguous(num_experts, world_size, rank)
        transport = fabric.transport_for_rank(rank)
        plans[rank] = build_ep_dispatch_plan(
            topo,
            ids[rank],
            topk_weights=weights,
            valid_mask=mask,
            hidden_dim=hidden_dim,
            dtype=dtype,
            transport=transport,
        )

    _run_threaded(world_size, _build)
    state: dict[tuple[str, int], tuple] = {}
    for name, multiplier in (("A", 2.0), ("B", 7.0)):

        def _forward(rank: int, _mul=multiplier, _name=name) -> None:
            plan = plans[rank]
            transport = fabric.transport_for_rank(rank)
            disp = dispatch(plan, hidden, transport)

            def expert_fn(eid: int, x: torch.Tensor, _m=_mul) -> torch.Tensor:
                del eid
                return (_m * x.to(torch.float32)).to(dtype=x.dtype)

            capture = _CaptureCombine()
            out = return_and_combine(
                plan,
                apply_local_experts(disp, expert_fn),
                ids[rank],
                weights,
                mask,
                transport,
                combine_adapter=capture,
            )
            assert capture.slots is not None
            state[(_name, rank)] = (plan, disp, capture.slots, out)

        _run_threaded(world_size, _forward)

    for rank in range(world_size):
        assert state[("A", rank)][3].item() == 2.0
        assert state[("B", rank)][3].item() == 7.0
        assert state[("A", rank)][1].request_digest != state[("B", rank)][1].request_digest

    def _vjp(multiplier: float):
        def expert_vjp_fn(eid: int, x: torch.Tensor, dy: torch.Tensor) -> torch.Tensor:
            del eid, x
            return (multiplier * dy.to(torch.float32)).to(dtype=dy.dtype)

        return expert_vjp_fn

    def _mixed_backward(rank: int) -> EPBackwardResult:
        name = "A" if rank == 0 else "B"
        multiplier = 2.0 if rank == 0 else 7.0
        dy_value = 3.0 if rank == 0 else 5.0
        plan, disp, slots, _ = state[(name, rank)]
        transport = fabric.transport_for_rank(rank)
        return ep_moe_backward(
            plan,
            disp,
            grad_output=torch.full_like(hidden, dy_value),
            slot_outputs=slots,
            topk_ids=ids[rank],
            topk_weights=weights,
            expert_vjp_fn=_vjp(multiplier),
            valid_mask=mask,
            transport=transport,
            output_dtype=dtype,
        )

    started = time.monotonic()
    with pytest.raises(EPPlanError):
        _run_threaded(world_size, _mixed_backward)
    assert time.monotonic() - started < 5.0

    for name, multiplier in (("A", 2.0), ("B", 7.0)):

        def _uniform_backward(rank: int, _name=name, _mul=multiplier) -> EPBackwardResult:
            plan, disp, slots, _ = state[(_name, rank)]
            dy_value = 3.0 if rank == 0 else 5.0
            return ep_moe_backward(
                plan,
                disp,
                grad_output=torch.full_like(hidden, dy_value),
                slot_outputs=slots,
                topk_ids=ids[rank],
                topk_weights=weights,
                expert_vjp_fn=_vjp(_mul),
                valid_mask=mask,
                transport=fabric.transport_for_rank(rank),
                output_dtype=dtype,
            )

        results = _run_threaded(world_size, _uniform_backward)
        expected = (multiplier * 3.0, multiplier * 5.0)
        assert results[0].input_grad.item() == pytest.approx(expected[0])
        assert results[1].input_grad.item() == pytest.approx(expected[1])


@pytest.mark.unit
def test_low_level_bad_digest_and_transposed_input_regressions() -> None:
    world_size = 2
    num_experts = 6
    hidden_dim = 12
    top_k = 2
    dtype = torch.float32
    fabric = SimulatedEPFabric(world_size, timeout_seconds=3.0)
    expert_fn, expert_vjp_fn = _make_linear_experts(num_experts, hidden_dim, seed=101)
    per_rank = _make_scenario("balanced", world_size, num_experts, hidden_dim, top_k, dtype)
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
            transport=transport,
        )
        disp = dispatch(plan, h, transport)
        exp_out = apply_local_experts(disp, expert_fn)
        capture = _CaptureCombine()
        out = return_and_combine(plan, exp_out, ids, w, mask, transport, combine_adapter=capture)
        assert capture.slots is not None
        state[rank] = (plan, disp, capture.slots, out, h, ids, w, mask, dy, branches)

    _run_threaded(world_size, _setup)

    def _slot_grads(rank: int) -> torch.Tensor:
        plan = state[rank][0]
        return torch.zeros(
            (plan.mappings.num_tokens, plan.mappings.top_k, plan.hidden_dim),
            dtype=plan.dtype,
        )

    def _grouped_dx(rank: int) -> torch.Tensor:
        plan = state[rank][0]
        return torch.zeros((plan.mappings.total_recv_slots, plan.hidden_dim), dtype=plan.dtype)

    def _bad_low_dispatch(rank: int) -> torch.Tensor:
        plan = state[rank][0]
        return dispatch_slot_gradients_to_experts(
            plan,
            _slot_grads(rank),
            fabric.transport_for_rank(rank),
            request_digest=("bad" if rank == 0 else 5),  # type: ignore[arg-type]
        )

    started = time.monotonic()
    with pytest.raises(EPPlanError):
        _run_threaded(world_size, _bad_low_dispatch)
    assert time.monotonic() - started < 5.0
    clean_dispatch = _run_threaded(
        world_size,
        lambda r: dispatch_slot_gradients_to_experts(
            state[r][0],
            _slot_grads(r),
            fabric.transport_for_rank(r),
            request_digest=7,
        ),
    )
    for rank, out in enumerate(clean_dispatch):
        plan = state[rank][0]
        assert out.shape == (plan.mappings.total_recv_slots, plan.hidden_dim)

    def _bad_low_return(rank: int) -> torch.Tensor:
        plan = state[rank][0]
        return return_expert_input_gradients(
            plan,
            _grouped_dx(rank),
            fabric.transport_for_rank(rank),
            request_digest=("bad" if rank == 0 else 5),  # type: ignore[arg-type]
        )

    started = time.monotonic()
    with pytest.raises(EPPlanError):
        _run_threaded(world_size, _bad_low_return)
    assert time.monotonic() - started < 5.0
    clean_return = _run_threaded(
        world_size,
        lambda r: return_expert_input_gradients(
            state[r][0],
            _grouped_dx(r),
            fabric.transport_for_rank(r),
            request_digest=7,
        ),
    )
    for rank, out in enumerate(clean_return):
        plan = state[rank][0]
        assert out.shape == (
            plan.mappings.num_tokens,
            plan.mappings.top_k,
            plan.hidden_dim,
        )

    # Negative and out-of-range digests must be rejected before truncation can make
    # rank 0 D and rank 1 D + 2**63 look equal.
    for bad_a, bad_b in (
        (7, (1 << 63) + 7),
        ((1 << 63) + 7, 7),
        (-1, 7),
        (7, -1),
    ):

        def _bad_dispatch_pair(rank: int, _a=bad_a, _b=bad_b) -> torch.Tensor:
            return dispatch_slot_gradients_to_experts(
                state[rank][0],
                _slot_grads(rank),
                fabric.transport_for_rank(rank),
                request_digest=_a if rank == 0 else _b,
            )

        started = time.monotonic()
        with pytest.raises(EPPlanError):
            _run_threaded(world_size, _bad_dispatch_pair)
        assert time.monotonic() - started < 5.0

        def _bad_return_pair(rank: int, _a=bad_a, _b=bad_b) -> torch.Tensor:
            return return_expert_input_gradients(
                state[rank][0],
                _grouped_dx(rank),
                fabric.transport_for_rank(rank),
                request_digest=_a if rank == 0 else _b,
            )

        started = time.monotonic()
        with pytest.raises(EPPlanError):
            _run_threaded(world_size, _bad_return_pair)
        assert time.monotonic() - started < 5.0

        retry_disp = _run_threaded(
            world_size,
            lambda r: dispatch_slot_gradients_to_experts(
                state[r][0],
                _slot_grads(r),
                fabric.transport_for_rank(r),
                request_digest=9,
            ),
        )
        retry_ret = _run_threaded(
            world_size,
            lambda r: return_expert_input_gradients(
                state[r][0],
                _grouped_dx(r),
                fabric.transport_for_rank(r),
                request_digest=9,
            ),
        )
        for rank in range(world_size):
            assert retry_disp[rank].shape == (
                state[rank][0].mappings.total_recv_slots,
                12,
            )
            assert retry_ret[rank].shape == (
                state[rank][0].mappings.num_tokens,
                state[rank][0].mappings.top_k,
                12,
            )

    # High-level tampered digest type aborts atomically too.
    def _tampered_high(rank: int) -> EPBackwardResult:
        plan, disp, slots, out, h, ids, weights, mask, dy, branches = state[rank]
        bad_disp = replace(disp, request_digest="bad")  # type: ignore[arg-type]
        return ep_moe_backward(
            plan,
            bad_disp,
            grad_output=dy,
            slot_outputs=slots,
            topk_ids=ids,
            topk_weights=weights,
            expert_vjp_fn=expert_vjp_fn,
            valid_mask=mask,
            transport=fabric.transport_for_rank(rank),
            other_branch_grads=branches,
            output_dtype=dtype,
        )

    started = time.monotonic()
    with pytest.raises(EPPlanError):
        _run_threaded(world_size, _tampered_high)
    assert time.monotonic() - started < 5.0

    # Transposed/non-contiguous hidden_states must be accepted without CPU hashing.
    num_tokens, top_k, hidden_dim = 4, 1, 1
    topo = EPTopology.contiguous(2, 1, 0)
    ids = torch.tensor([[0], [1], [0], [1]], dtype=torch.int64)
    weights = torch.ones((num_tokens, top_k), dtype=dtype)
    mask = torch.ones((num_tokens, top_k), dtype=torch.bool)
    plan = build_ep_dispatch_plan(
        topo,
        ids,
        topk_weights=weights,
        valid_mask=mask,
        hidden_dim=hidden_dim,
        dtype=dtype,
        transport=None,
    )
    transposed = torch.ones(1, 4).T
    assert tuple(transposed.shape) == (num_tokens, hidden_dim)
    disp_t = dispatch(plan, transposed, None)
    out_t = return_and_combine(
        plan,
        apply_local_experts(disp_t, lambda eid, x: x.clone()),
        ids,
        weights,
        mask,
        None,
    )
    disp_c = dispatch(plan, torch.ones(4, 1), None)
    out_c = return_and_combine(
        plan,
        apply_local_experts(disp_c, lambda eid, x: x.clone()),
        ids,
        weights,
        mask,
        None,
    )
    _assert_bitwise_equal(out_t, out_c)


@pytest.mark.unit
def test_backward_rejects_plan_and_dispatch_result_mismatch() -> None:
    num_experts = 4
    hidden_dim = 8
    top_k = 2
    num_tokens = 3
    dtype = torch.float32
    order = "expert_id"
    gen = torch.Generator().manual_seed(505)
    expert_fn, expert_vjp_fn = _make_linear_experts(num_experts, hidden_dim, seed=505)
    topo = EPTopology.contiguous(num_experts, 1, 0)
    hidden = torch.randn(num_tokens, hidden_dim, generator=gen)
    ids = torch.tensor([[0, 2], [3, 1], [2, 0]], dtype=torch.int64)
    ids_other = torch.tensor([[1, 3], [0, 2], [3, 1]], dtype=torch.int64)
    weights = torch.rand(num_tokens, top_k, generator=gen)
    mask = torch.tensor([[True, True], [False, True], [True, True]], dtype=torch.bool)
    dy = torch.randn(num_tokens, hidden_dim, generator=gen)
    branches = (torch.randn(num_tokens, hidden_dim, generator=gen),)

    plan = build_ep_dispatch_plan(
        topo,
        ids,
        topk_weights=weights,
        valid_mask=mask,
        hidden_dim=hidden_dim,
        dtype=dtype,
        combine_order=order,
        transport=None,
    )
    other_plan = build_ep_dispatch_plan(
        topo,
        ids_other,
        hidden_dim=hidden_dim,
        dtype=dtype,
        combine_order=order,
        transport=None,
    )
    disp, slots, _ = _run_forward(plan, hidden, ids, weights, mask, None, expert_fn)
    result = ep_moe_backward(
        plan,
        disp,
        grad_output=dy,
        slot_outputs=slots,
        topk_ids=ids,
        topk_weights=weights,
        expert_vjp_fn=expert_vjp_fn,
        valid_mask=mask,
        other_branch_grads=branches,
        output_dtype=dtype,
    )
    golden = reference_single_device_moe_backward(
        hidden,
        ids,
        weights,
        dy,
        expert_fn,
        expert_vjp_fn,
        mask,
        combine_order=order,
        other_branch_grads=branches,
        output_dtype=dtype,
    )
    _assert_bitwise_equal(result.input_grad, golden.input_grad)

    # A dispatch result produced by another plan/request must fail closed.
    other_disp = dispatch(other_plan, hidden, None)
    with pytest.raises(EPPlanError, match="saved_route"):
        ep_moe_backward(
            plan,
            other_disp,
            grad_output=dy,
            slot_outputs=slots,
            topk_ids=ids,
            topk_weights=weights,
            expert_vjp_fn=expert_vjp_fn,
            valid_mask=mask,
            output_dtype=dtype,
        )
    # Stale/foreign slot outputs (wrong dtype) fail closed too.
    with pytest.raises(EPPlanError):
        ep_moe_backward(
            plan,
            disp,
            grad_output=dy,
            slot_outputs=slots.double(),
            topk_ids=ids,
            topk_weights=weights,
            expert_vjp_fn=expert_vjp_fn,
            valid_mask=mask,
            output_dtype=dtype,
        )


# ---------------------------------------------------------------------------
# 6. Gloo multi-rank tests (CPU CI)
# ---------------------------------------------------------------------------


def _worker_gloo_backward(rank: int, port: int) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group(
        "gloo",
        rank=rank,
        world_size=2,
        init_method=f"tcp://127.0.0.1:{port}",
        timeout=timedelta(seconds=20),
    )
    try:
        from rl_engine.distributed.algorithms.expert_parallel import (
            TorchDistributedEPTransport,
        )

        transport = TorchDistributedEPTransport(device="cpu")
        num_experts = 6
        hidden_dim = 16
        top_k = 2
        topo = EPTopology.contiguous(num_experts, 2, rank)
        expert_fn, expert_vjp_fn = _make_linear_experts(num_experts, hidden_dim, seed=606)
        for dtype in (torch.float32, torch.bfloat16):
            for order in _COMBINE_ORDERS:
                per_rank = _make_scenario(
                    "masked" if rank == 1 else "balanced",
                    2,
                    num_experts,
                    hidden_dim,
                    top_k,
                    dtype,
                )
                h, ids, w, mask, dy, branches = per_rank[rank]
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
                disp, slots, _ = _run_forward(plan, h, ids, w, mask, transport, expert_fn)
                result = ep_moe_backward(
                    plan,
                    disp,
                    grad_output=dy,
                    slot_outputs=slots,
                    topk_ids=ids,
                    topk_weights=w,
                    expert_vjp_fn=expert_vjp_fn,
                    valid_mask=mask,
                    transport=transport,
                    other_branch_grads=branches,
                    output_dtype=dtype,
                )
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
                _assert_bitwise_equal(result.input_grad, golden.input_grad)
                _assert_bitwise_equal(result.routed_input_grad, golden.routed_input_grad)
                _assert_bitwise_equal(result.slot_output_grads, golden.slot_output_grads)
                _assert_bitwise_equal(result.slot_input_grads, golden.slot_input_grads)
                _assert_bitwise_equal(result.topk_weight_grad, golden.topk_weight_grad)

                if dtype is torch.float32 and order == "expert_id":
                    # Unilateral bad gradient shape aborts both ranks and retries cleanly.
                    bad_dy = dy[:1] if rank == 1 else dy
                    started = time.monotonic()
                    with pytest.raises(EPPlanError):
                        ep_moe_backward(
                            plan,
                            disp,
                            grad_output=bad_dy,
                            slot_outputs=slots,
                            topk_ids=ids,
                            topk_weights=w,
                            expert_vjp_fn=expert_vjp_fn,
                            valid_mask=mask,
                            transport=transport,
                            other_branch_grads=branches,
                            output_dtype=dtype,
                        )
                    assert time.monotonic() - started < 5.0
                    retry = ep_moe_backward(
                        plan,
                        disp,
                        grad_output=dy,
                        slot_outputs=slots,
                        topk_ids=ids,
                        topk_weights=w,
                        expert_vjp_fn=expert_vjp_fn,
                        valid_mask=mask,
                        transport=transport,
                        other_branch_grads=branches,
                        output_dtype=dtype,
                    )
                    _assert_bitwise_equal(retry.input_grad, golden.input_grad)
        # Low-level malformed digest must reject all ranks over Gloo and retry cleanly.
        low_slots = torch.zeros(
            (plan.mappings.num_tokens, plan.mappings.top_k, plan.hidden_dim),
            dtype=plan.dtype,
        )
        low_failed = False
        try:
            dispatch_slot_gradients_to_experts(
                plan,
                low_slots,
                transport,
                request_digest=("bad" if rank == 0 else 5),  # type: ignore[arg-type]
            )
        except EPPlanError:
            low_failed = True
        assert low_failed
        dist.barrier()
        retry_low = dispatch_slot_gradients_to_experts(plan, low_slots, transport, request_digest=7)
        assert retry_low.shape == (plan.mappings.total_recv_slots, plan.hidden_dim)
        dist.barrier()
    finally:
        dist.destroy_process_group()


@pytest.mark.ws2
@pytest.mark.skipif(_EXTERNAL_WORLD_SIZE != 1, reason="Self-spawns 2-rank Gloo processes")
def test_gloo_multirank_ep_backward_parity() -> None:
    port = _find_free_port()
    mp.spawn(_worker_gloo_backward, args=(port,), nprocs=2, join=True)


def _worker_gloo_wrong_stage(rank: int, port: int) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group(
        "gloo",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=20),
    )
    try:
        transport = TorchDistributedEPTransport(device="cpu")
        topo = EPTopology.contiguous(2, 2, rank)
        ids = torch.tensor([[1 if rank == 0 else 0]], dtype=torch.int64)
        weights = torch.ones((1, 1), dtype=torch.float32)
        mask = torch.ones((1, 1), dtype=torch.bool)
        hidden = torch.ones((1, 1), dtype=torch.float32)
        plan = build_ep_dispatch_plan(
            topo,
            ids,
            topk_weights=weights,
            valid_mask=mask,
            hidden_dim=1,
            dtype=torch.float32,
            transport=transport,
        )
        failed = False
        try:
            if rank == 0:
                dispatch(plan, hidden, transport)
            else:
                dispatch_slot_gradients_to_experts(
                    plan,
                    torch.zeros((1, 1, 1), dtype=torch.float32),
                    transport,
                    request_digest=123,
                )
        except EPPlanError:
            failed = True
        assert failed, "wrong-stage unified handshake must raise EPPlanError"
        dist.barrier()
        # Clean retry with matching stages succeeds.
        disp = dispatch(plan, hidden, transport)
        assert disp.expert_inputs.shape == (1, 1)
        dist.barrier()
    finally:
        dist.destroy_process_group()


@pytest.mark.ws2
@pytest.mark.skipif(_EXTERNAL_WORLD_SIZE != 1, reason="Self-spawns 2-rank Gloo processes")
def test_gloo_wrong_stage_handshakes_fail_closed_without_abort() -> None:
    port = _find_free_port()
    mp.spawn(_worker_gloo_wrong_stage, args=(port,), nprocs=2, join=True)


class _ExplodingTransport:
    @property
    def backend_id(self) -> str:
        return "exploding"

    @property
    def world_size(self) -> int:
        raise RuntimeError("boom reading world_size")

    @property
    def rank(self) -> int:
        return 0

    def all_gather_int64(self, local_vec: torch.Tensor) -> torch.Tensor:
        raise RuntimeError("should not be called")

    def all_to_all_v(self, send_buf, send_counts, recv_counts) -> torch.Tensor:
        raise RuntimeError("should not be called")


def _worker_gloo_unilateral_transport_and_plan_errors(rank: int, port: int) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group(
        "gloo",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=20),
    )
    try:
        transport = TorchDistributedEPTransport(device="cpu")
        num_experts, hidden_dim, top_k = 4, 8, 2
        expert_fn, expert_vjp_fn = _make_linear_experts(num_experts, hidden_dim, seed=321)
        per_rank = _make_scenario(
            "masked",
            world_size=2,
            num_experts=num_experts,
            hidden_dim=hidden_dim,
            top_k=top_k,
            dtype=torch.bfloat16,
        )
        h, ids, w, mask, dy, branches = per_rank[rank]
        topo = EPTopology.contiguous(num_experts, 2, rank)
        plan = build_ep_dispatch_plan(
            topo,
            ids,
            topk_weights=w,
            valid_mask=mask,
            hidden_dim=hidden_dim,
            dtype=torch.bfloat16,
            transport=transport,
        )
        disp, slots, _ = _run_forward(plan, h, ids, w, mask, transport, expert_fn)
        golden = reference_single_device_moe_backward(
            h,
            ids,
            w,
            dy,
            expert_fn,
            expert_vjp_fn,
            mask,
            other_branch_grads=branches,
            output_dtype=torch.bfloat16,
        )

        # 1. ep_moe_backward: unilateral transport=None on rank 0 (WORLD provable: ep_ws == ws).
        t0 = time.monotonic()
        with pytest.raises(EPPlanError):
            ep_moe_backward(
                plan,
                disp,
                grad_output=dy,
                slot_outputs=slots,
                topk_ids=ids,
                topk_weights=w,
                expert_vjp_fn=expert_vjp_fn,
                valid_mask=mask,
                transport=None if rank == 0 else transport,
                other_branch_grads=branches,
                output_dtype=torch.bfloat16,
            )
        assert time.monotonic() - t0 < 5.0, "unilateral transport=None hung peer"
        dist.barrier()

        # 2. ep_moe_backward: explicit valid WORLD transport + unilateral invalid plan on rank 0.
        t0 = time.monotonic()
        with pytest.raises(EPPlanError):
            ep_moe_backward(
                "bad_plan" if rank == 0 else plan,  # type: ignore[arg-type]
                disp,
                grad_output=dy,
                slot_outputs=slots,
                topk_ids=ids,
                topk_weights=w,
                expert_vjp_fn=expert_vjp_fn,
                valid_mask=mask,
                transport=transport,
                other_branch_grads=branches,
                output_dtype=torch.bfloat16,
            )
        assert time.monotonic() - t0 < 5.0, "unilateral bad plan with valid transport hung peer"
        dist.barrier()

        # 3. dispatch_slot_gradients_to_experts: unilateral transport=None on rank 0 (WORLD).
        low_slots, _ = compute_ep_slot_gradients(slots, dy, w, mask, output_dtype=plan.dtype)
        t0 = time.monotonic()
        with pytest.raises(EPPlanError):
            dispatch_slot_gradients_to_experts(
                plan,
                low_slots,
                None if rank == 0 else transport,
                request_digest=disp.request_digest,
            )
        assert time.monotonic() - t0 < 5.0, "low-level dispatch transport=None hung peer"
        dist.barrier()

        # 4. return_expert_input_gradients: explicit valid transport + unilateral invalid plan.
        dummy_dx = torch.zeros(
            (plan.mappings.total_recv_slots, hidden_dim), dtype=plan.dtype
        )
        t0 = time.monotonic()
        with pytest.raises(EPPlanError):
            return_expert_input_gradients(
                None if rank == 1 else plan,  # type: ignore[arg-type]
                dummy_dx,
                transport,
                request_digest=disp.request_digest,
            )
        assert time.monotonic() - t0 < 5.0, "low-level return bad plan hung peer"
        dist.barrier()

        # 5. Subsequent valid backward call on the same process group succeeds bitwise.
        retry = ep_moe_backward(
            plan,
            disp,
            grad_output=dy,
            slot_outputs=slots,
            topk_ids=ids,
            topk_weights=w,
            expert_vjp_fn=expert_vjp_fn,
            valid_mask=mask,
            transport=transport,
            other_branch_grads=branches,
            output_dtype=torch.bfloat16,
        )
        _assert_bitwise_equal(retry.input_grad, golden.input_grad)
        _assert_bitwise_equal(retry.routed_input_grad, golden.routed_input_grad)
        _assert_bitwise_equal(retry.slot_output_grads, golden.slot_output_grads)
        _assert_bitwise_equal(retry.slot_input_grads, golden.slot_input_grads)
        _assert_bitwise_equal(retry.topk_weight_grad, golden.topk_weight_grad)
        dist.barrier()
    finally:
        dist.destroy_process_group()


@pytest.mark.ws2
@pytest.mark.skipif(_EXTERNAL_WORLD_SIZE != 1, reason="Self-spawns 2-rank Gloo processes")
def test_gloo_unilateral_transport_none_and_bad_plan_fail_closed_and_retry() -> None:
    port = _find_free_port()
    mp.spawn(
        _worker_gloo_unilateral_transport_and_plan_errors,
        args=(port,),
        nprocs=2,
        join=True,
    )


def _worker_gloo_subgroup_no_world_fallback(rank: int, port: int) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group(
        "gloo",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=3,
        timeout=timedelta(seconds=20),
    )
    try:
        # 2-rank EP subgroup [0, 1] plus 1 non-EP rank [2] in a 3-rank WORLD.
        ep_group = dist.new_group(ranks=[0, 1])
        if rank in (0, 1):
            sub_transport = TorchDistributedEPTransport(group=ep_group, device="cpu")
            num_experts, hidden_dim, top_k = 4, 8, 2
            expert_fn, expert_vjp_fn = _make_linear_experts(num_experts, hidden_dim, seed=777)
            per_rank = _make_scenario(
                "masked",
                world_size=2,
                num_experts=num_experts,
                hidden_dim=hidden_dim,
                top_k=top_k,
                dtype=torch.bfloat16,
            )
            h, ids, w, mask, dy, branches = per_rank[rank]
            topo = EPTopology.contiguous(num_experts, 2, rank)
            plan = build_ep_dispatch_plan(
                topo,
                ids,
                topk_weights=w,
                valid_mask=mask,
                hidden_dim=hidden_dim,
                dtype=torch.bfloat16,
                transport=sub_transport,
            )
            disp, slots, _ = _run_forward(plan, h, ids, w, mask, sub_transport, expert_fn)
            golden = reference_single_device_moe_backward(
                h,
                ids,
                w,
                dy,
                expert_fn,
                expert_vjp_fn,
                mask,
                other_branch_grads=branches,
                output_dtype=torch.bfloat16,
            )

            # Case A: rank 0 alone calls backward with transport=None or invalid transport
            # while ep_world_size (2) < WORLD size (3) and rank 1 / non-EP rank 2 do NOT
            # enter backward. Must fail closed locally in <2s without touching WORLD.
            if rank == 0:
                low_slots, _ = compute_ep_slot_gradients(
                    slots, dy, w, mask, output_dtype=plan.dtype
                )
                dummy_dx = torch.zeros(
                    (plan.mappings.total_recv_slots, hidden_dim), dtype=plan.dtype
                )
                for bad_call in (
                    lambda: ep_moe_backward(
                        plan,
                        disp,
                        grad_output=dy,
                        slot_outputs=slots,
                        topk_ids=ids,
                        topk_weights=w,
                        expert_vjp_fn=expert_vjp_fn,
                        valid_mask=mask,
                        transport=None,
                        other_branch_grads=branches,
                        output_dtype=torch.bfloat16,
                    ),
                    lambda: ep_moe_backward(
                        "bad_plan",  # type: ignore[arg-type]
                        disp,
                        grad_output=dy,
                        slot_outputs=slots,
                        topk_ids=ids,
                        topk_weights=w,
                        expert_vjp_fn=expert_vjp_fn,
                        valid_mask=mask,
                        transport=None,
                        other_branch_grads=branches,
                        output_dtype=torch.bfloat16,
                    ),
                    lambda: ep_moe_backward(
                        plan,
                        disp,
                        grad_output=dy,
                        slot_outputs=slots,
                        topk_ids=ids,
                        topk_weights=w,
                        expert_vjp_fn=expert_vjp_fn,
                        valid_mask=mask,
                        transport="bad_transport",  # type: ignore[arg-type]
                        other_branch_grads=branches,
                        output_dtype=torch.bfloat16,
                    ),
                    lambda: ep_moe_backward(
                        plan,
                        disp,
                        grad_output=dy,
                        slot_outputs=slots,
                        topk_ids=ids,
                        topk_weights=w,
                        expert_vjp_fn=expert_vjp_fn,
                        valid_mask=mask,
                        transport=_ExplodingTransport(),  # type: ignore[arg-type]
                        other_branch_grads=branches,
                        output_dtype=torch.bfloat16,
                    ),
                    lambda: dispatch_slot_gradients_to_experts(
                        plan, low_slots, None, request_digest=disp.request_digest
                    ),
                    lambda: return_expert_input_gradients(
                        plan, dummy_dx, None, request_digest=disp.request_digest
                    ),
                ):
                    t0 = time.monotonic()
                    with pytest.raises(EPPlanError):
                        bad_call()
                    assert time.monotonic() - t0 < 2.0, (
                        "subgroup/invalid transport touched WORLD or hung"
                    )

            dist.barrier(group=ep_group)

            # Case B: explicit valid subgroup transport on both EP ranks while rank 0 passes
            # invalid plan -> fails closed atomically on BOTH EP ranks via subgroup without
            # touching WORLD / non-EP rank 2, then clean retry succeeds bitwise.
            t0 = time.monotonic()
            with pytest.raises(EPPlanError):
                ep_moe_backward(
                    "bad_plan" if rank == 0 else plan,  # type: ignore[arg-type]
                    disp,
                    grad_output=dy,
                    slot_outputs=slots,
                    topk_ids=ids,
                    topk_weights=w,
                    expert_vjp_fn=expert_vjp_fn,
                    valid_mask=mask,
                    transport=sub_transport,
                    other_branch_grads=branches,
                    output_dtype=torch.bfloat16,
                )
            assert time.monotonic() - t0 < 5.0, "subgroup unilateral bad plan hung peer"
            dist.barrier(group=ep_group)

            retry = ep_moe_backward(
                plan,
                disp,
                grad_output=dy,
                slot_outputs=slots,
                topk_ids=ids,
                topk_weights=w,
                expert_vjp_fn=expert_vjp_fn,
                valid_mask=mask,
                transport=sub_transport,
                other_branch_grads=branches,
                output_dtype=torch.bfloat16,
            )
            _assert_bitwise_equal(retry.input_grad, golden.input_grad)
            _assert_bitwise_equal(retry.routed_input_grad, golden.routed_input_grad)
            _assert_bitwise_equal(retry.slot_output_grads, golden.slot_output_grads)
            _assert_bitwise_equal(retry.slot_input_grads, golden.slot_input_grads)
            _assert_bitwise_equal(retry.topk_weight_grad, golden.topk_weight_grad)
            dist.barrier(group=ep_group)

        # All 3 WORLD ranks (including non-EP rank 2) synchronize cleanly.
        dist.barrier()
    finally:
        dist.destroy_process_group()


@pytest.mark.ws2
@pytest.mark.skipif(_EXTERNAL_WORLD_SIZE != 1, reason="Self-spawns 3-rank Gloo processes")
def test_gloo_subgroup_no_world_fallback_and_atomic_bad_plan_retry() -> None:
    port = _find_free_port()
    mp.spawn(
        _worker_gloo_subgroup_no_world_fallback,
        args=(port,),
        nprocs=3,
        join=True,
    )


# ---------------------------------------------------------------------------
# 7. torch_npu-gated 2-NPU HCCL test
# ---------------------------------------------------------------------------


def _hccl_2npu_backward_worker(rank: int, port: int) -> None:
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
        transport = HCCLEPTransport(device=device, config=HCCLEPTransportConfig(max_inflight_ops=4))
        num_experts = 8
        hidden_dim = 32
        topo = EPTopology.contiguous(num_experts, 2, rank)
        expert_fn, expert_vjp_fn = _make_linear_experts(num_experts, hidden_dim, seed=910)
        for dtype in (torch.float32, torch.bfloat16):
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
            dy_cpu = torch.randn(6, hidden_dim, generator=gen, dtype=torch.float32).to(dtype)
            branches_cpu = (
                torch.randn(6, hidden_dim, generator=gen, dtype=torch.float32).to(dtype),
            )
            golden = reference_single_device_moe_backward(
                h_cpu,
                ids_cpu,
                w_cpu,
                dy_cpu,
                expert_fn,
                expert_vjp_fn,
                m_cpu,
                combine_order="expert_id",
                other_branch_grads=branches_cpu,
                output_dtype=dtype,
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
            exp_out = apply_local_experts(disp, expert_fn)
            capture = _CaptureCombine()
            return_and_combine(
                plan,
                exp_out,
                ids_cpu.to(device),
                w_cpu.to(device),
                m_cpu.to(device),
                transport,
                combine_adapter=capture,
            )
            assert capture.slots is not None
            result = ep_moe_backward(
                plan,
                disp,
                grad_output=dy_cpu.to(device),
                slot_outputs=capture.slots,
                topk_ids=ids_cpu.to(device),
                topk_weights=w_cpu.to(device),
                expert_vjp_fn=expert_vjp_fn,
                valid_mask=m_cpu.to(device),
                transport=transport,
                other_branch_grads=tuple(b.to(device) for b in branches_cpu),
                output_dtype=dtype,
            )
            _assert_bitwise_equal(result.input_grad.to("cpu"), golden.input_grad)
            _assert_bitwise_equal(result.routed_input_grad.to("cpu"), golden.routed_input_grad)
            _assert_bitwise_equal(result.slot_output_grads.to("cpu"), golden.slot_output_grads)
            _assert_bitwise_equal(result.slot_input_grads.to("cpu"), golden.slot_input_grads)
            _assert_bitwise_equal(result.topk_weight_grad.to("cpu"), golden.topk_weight_grad)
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
def test_hccl_2npu_ep_backward_bitwise_parity() -> None:
    port = _find_free_port()
    mp.spawn(_hccl_2npu_backward_worker, args=(port,), nprocs=2, join=True)
