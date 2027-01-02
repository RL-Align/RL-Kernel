# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""MAGI-2 Preview Triton MoE router tests (RFC #1114 row 14)."""

from __future__ import annotations

import pytest
import torch

pytest.importorskip("triton")

from rl_engine.kernels.ops.pytorch.router.magi2_moe_router import (  # noqa: E402
    DEFAULT_ROUTE_SCALE,
    TOP_K,
    build_route_plan,
    route_backward_logits,
    route_topk,
)
from rl_engine.kernels.ops.triton.router.magi2_moe_router import (  # noqa: E402
    build_route_plan_triton,
    route_backward_logits_triton,
    route_topk_triton,
)
from rl_engine.models.magi2.mh_moe_router import (  # noqa: E402
    TRITON_ROUTER_BACKEND_ID,
    Magi2MoERouter,
    Magi2MoERouterConfig,
)
from rl_engine.models.magi2.strict_backend_profile import (  # noqa: E402
    Magi2ShapeRequest,
    Magi2Topology,
    TorchRuntimeReadbackProvider,
    get_strict_backend_profile,
    strict_backend_environment,
    verify_strict_readback,
)

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="Triton MAGI-2 router requires a GPU"
)


def _same_bits(a: torch.Tensor, b: torch.Tensor) -> bool:
    assert a.shape == b.shape and a.dtype == b.dtype
    return bool(torch.equal(a.contiguous().view(torch.int32), b.contiguous().view(torch.int32)))


@pytest.mark.parametrize("experts", [16, 128, 256, 384])
def test_triton_route_topk_matches_golden_bitwise(experts: int) -> None:
    torch.manual_seed(17 + experts)
    logits = torch.randn(2, 5, experts, device="cuda", dtype=torch.float32)
    bias = torch.randn(2, experts, device="cuda", dtype=torch.float32) * 0.1
    weights, ids = route_topk_triton(logits, bias)
    ref_weights, ref_ids = route_topk(logits, bias)
    assert ids.dtype == torch.int32 and weights.dtype == torch.float32
    assert torch.equal(ids, ref_ids)
    assert _same_bits(weights, ref_weights)
    torch.testing.assert_close(
        weights.sum(-1),
        torch.full((2, 5), DEFAULT_ROUTE_SCALE, device="cuda"),
        rtol=1e-5,
        atol=1e-6,
    )


def test_triton_route_topk_ties_and_near_ties() -> None:
    logits = torch.zeros(2, 3, 16, device="cuda", dtype=torch.float32)
    bias = torch.zeros(2, 16, device="cuda", dtype=torch.float32)
    logits[0, 0, 7] = 1e-6
    logits[0, 1, 7] = 1e-6
    logits[1, 0, 9] = -1e-6
    weights, ids = route_topk_triton(logits, bias)
    ref_weights, ref_ids = route_topk(logits, bias)
    assert torch.equal(ids, ref_ids)
    assert _same_bits(weights, ref_weights)
    assert ids[1, 1].tolist() == [0, 1, 2, 3, 4, 5]

    # All-zero scores hit the norm_eps clamp and must remain bit-identical.
    tiny_logits = torch.full((1, 1, 16), -1000.0, device="cuda", dtype=torch.float32)
    tiny_bias = torch.zeros(1, 16, device="cuda", dtype=torch.float32)
    w, i = route_topk_triton(tiny_logits, tiny_bias)
    rw, ri = route_topk(tiny_logits, tiny_bias)
    assert torch.equal(i, ri)
    assert _same_bits(w, rw)
    assert torch.equal(w, torch.zeros_like(w))


@pytest.mark.parametrize("route_norm", [True, False])
def test_triton_route_topk_route_norm_option(route_norm: bool) -> None:
    torch.manual_seed(23)
    logits = torch.randn(2, 4, 256, device="cuda", dtype=torch.float32)
    bias = torch.randn(2, 256, device="cuda", dtype=torch.float32) * 0.1
    weights, ids = route_topk_triton(logits, bias, route_norm=route_norm)
    ref_weights, ref_ids = route_topk(logits, bias, route_norm=route_norm)
    assert torch.equal(ids, ref_ids)
    assert _same_bits(weights, ref_weights)


@pytest.mark.parametrize("experts", [16, 256])
@pytest.mark.parametrize("route_norm", [True, False])
def test_triton_backward_logits_matches_golden_bitwise(experts: int, route_norm: bool) -> None:
    torch.manual_seed(31 + experts)
    logits = torch.randn(2, 4, experts, device="cuda", dtype=torch.float32)
    bias = torch.randn(2, experts, device="cuda", dtype=torch.float32) * 0.1
    weights, ids = route_topk(logits, bias, route_norm=route_norm)
    d_weights = torch.randn_like(weights)
    got = route_backward_logits_triton(logits, ids, d_weights, route_norm=route_norm)
    ref = route_backward_logits(logits, ids, d_weights, route_norm=route_norm)
    assert _same_bits(got, ref)
    mask = torch.zeros_like(logits, dtype=torch.bool).scatter_(-1, ids.long(), True)
    assert torch.equal(got[~mask], torch.zeros_like(got[~mask]))

    # Underflow path exercises the eps-clamped denominator branch.
    tiny_logits = torch.full((1, 1, 16), -1000.0, device="cuda", dtype=torch.float32)
    tiny_ids = torch.tensor([[[0, 1, 2, 3, 4, 5]]], device="cuda", dtype=torch.int32)
    tiny_d = torch.ones(1, 1, TOP_K, device="cuda", dtype=torch.float32)
    got_tiny = route_backward_logits_triton(tiny_logits, tiny_ids, tiny_d, route_norm=route_norm)
    ref_tiny = route_backward_logits(tiny_logits, tiny_ids, tiny_d, route_norm=route_norm)
    assert _same_bits(got_tiny, ref_tiny)


def test_triton_model_wrapper_and_strict_readback() -> None:
    torch.manual_seed(71)
    router = Magi2MoERouter(Magi2MoERouterConfig(num_experts=16))
    logits = torch.randn(12, 4, 16, device="cuda", dtype=torch.float32)
    bias = torch.randn(12, 16, device="cuda", dtype=torch.float32) * 0.1
    assert router.backend_id(logits, use_triton=True) == TRITON_ROUTER_BACKEND_ID
    weights, ids, readback = router.route_with_readback(logits, bias, use_triton=True, layer=2)
    ref_weights, ref_ids = route_topk(logits, bias)
    assert torch.equal(ids, ref_ids)
    assert _same_bits(weights, ref_weights)
    assert readback.requested_backend_id == TRITON_ROUTER_BACKEND_ID
    assert readback.actual_backend_id == TRITON_ROUTER_BACKEND_ID
    assert readback.fallback_triggered is False
    assert readback.fallback_approved is False
    assert readback.layer == 2

    d_weights = torch.randn_like(weights)
    got = router.backward_logits(logits, ids, d_weights, use_triton=True)
    ref = route_backward_logits(logits, ids, d_weights)
    assert _same_bits(got, ref)
    plan = router.route_plan(ids, weights, use_triton=True)
    ref_plan = build_route_plan(ids, weights, num_experts=16)
    _assert_plan_equal(plan, ref_plan)

    profile = get_strict_backend_profile("cuda")
    shape = Magi2ShapeRequest(
        hidden_size=384,
        num_streams=4,
        num_attention_heads=6,
        head_dim=64,
        moe_num_heads=12,
        moe_num_experts=16,
        moe_top_k=TOP_K,
        seq_len=4,
        batch_size=2,
        dtype="bfloat16",
    )
    with strict_backend_environment(profile):
        provider = TorchRuntimeReadbackProvider(
            topology=Magi2Topology(1, 1, 1),
            operator_readbacks={"mh_moe_router": readback},
        )
        report = verify_strict_readback(
            profile,
            provider=provider,
            requests=(router.operator_request(layer=2, backend="triton"),),
            shape=shape,
            expected_topology=Magi2Topology(1, 1, 1),
        )
    assert report.operators == (readback,)


def _assert_plan_equal(got, ref) -> None:
    assert got.num_heads == ref.num_heads
    assert got.seq_len == ref.seq_len
    assert got.num_experts == ref.num_experts
    assert got.top_k == ref.top_k
    assert torch.equal(got.gather_ids, ref.gather_ids)
    assert _same_bits(got.probs_sorted, ref.probs_sorted)
    assert torch.equal(got.expert_offsets, ref.expert_offsets)
    assert torch.equal(got.perm, ref.perm)
    assert torch.equal(got.inv, ref.inv)


@pytest.mark.parametrize(
    "heads,seq_len,experts",
    [(2, 3, 16), (2, 4, 256), (1, 3, 384), (2, 0, 16)],
)
def test_triton_route_plan_matches_golden(heads: int, seq_len: int, experts: int) -> None:
    torch.manual_seed(91 + experts + seq_len)
    logits = torch.randn(heads, max(seq_len, 1), experts, device="cuda", dtype=torch.float32)
    bias = torch.randn(heads, experts, device="cuda", dtype=torch.float32) * 0.1
    weights, ids = route_topk(logits, bias)
    if seq_len == 0:
        ids = ids[:, :0]
        weights = weights[:, :0]
    got = build_route_plan_triton(ids, weights, experts)
    ref = build_route_plan(ids, weights, experts)
    _assert_plan_equal(got, ref)


def test_triton_route_plan_empty_experts() -> None:
    ids = torch.zeros(2, 3, TOP_K, device="cuda", dtype=torch.int32)
    ids[1, :, :] = 5
    weights = torch.rand(2, 3, TOP_K, device="cuda", dtype=torch.float32)
    got = build_route_plan_triton(ids, weights, 16)
    ref = build_route_plan(ids, weights, 16)
    _assert_plan_equal(got, ref)


def test_triton_backward_rejects_invalid_ids() -> None:
    torch.manual_seed(67)
    logits = torch.randn(2, 3, 16, device="cuda", dtype=torch.float32)
    bias = torch.randn(2, 16, device="cuda", dtype=torch.float32) * 0.1
    _, ids = route_topk(logits, bias)
    d_weights = torch.ones(2, 3, TOP_K, device="cuda", dtype=torch.float32)
    negative = ids.clone()
    negative[0, 0, 0] = -1
    out_of_range = ids.clone()
    out_of_range[0, 1, 0] = 16
    duplicate = ids.clone()
    duplicate[0, 2, 1] = duplicate[0, 2, 0]
    with pytest.raises(ValueError, match="ids must be in"):
        route_backward_logits_triton(logits, negative, d_weights)
    with pytest.raises(ValueError, match="ids must be in"):
        route_backward_logits_triton(logits, out_of_range, d_weights)
    with pytest.raises(ValueError, match="ids must be unique within each row"):
        route_backward_logits_triton(logits, duplicate, d_weights)
    expected = route_backward_logits_triton(logits, ids, d_weights)
    got = route_backward_logits_triton(logits, ids, d_weights, validate_ids=False)
    assert _same_bits(got, expected)
    with pytest.raises(TypeError):
        route_backward_logits_triton(
            logits, ids, d_weights, validate_ids=1  # type: ignore[arg-type]
        )
    wide = ids.to(torch.int64).clone()
    wide[0, 0, 0] = 2**31
    with pytest.raises(ValueError, match="ids must be in"):
        route_backward_logits_triton(logits, wide, d_weights, validate_ids=False)


def test_triton_route_plan_int64_validates_before_narrowing() -> None:
    torch.manual_seed(73)
    logits = torch.randn(12, 4, 16, device="cuda", dtype=torch.float32)
    bias = torch.randn(12, 16, device="cuda", dtype=torch.float32) * 0.1
    weights, ids = route_topk(logits, bias)
    ids64 = ids.to(torch.int64)
    got = build_route_plan_triton(ids64, weights, 16)
    ref = build_route_plan(ids, weights, 16)
    _assert_plan_equal(got, ref)

    truncated_by_int32 = ids64.clone()
    truncated_by_int32[0, 0, 0] = 2**31
    with pytest.raises(ValueError, match="ids must be in"):
        build_route_plan_triton(truncated_by_int32, weights, 16)
    above_range = ids64.clone()
    above_range[0, 0, 0] = 17
    with pytest.raises(ValueError, match="ids must be in"):
        build_route_plan_triton(above_range, weights, 16)


@pytest.mark.parametrize("experts", [16, 256])
def test_triton_route_topk_autograd_matches_manual_backward(experts: int) -> None:
    torch.manual_seed(77 + experts)
    router = Magi2MoERouter(Magi2MoERouterConfig(num_heads=2, num_experts=experts))
    logits = torch.randn(2, 3, experts, device="cuda", dtype=torch.float32)
    bias = torch.randn(2, experts, device="cuda", dtype=torch.float32) * 0.1
    logits.requires_grad_(True)
    bias.requires_grad_(True)
    weights, ids = router.route(logits, bias, use_triton=True)
    assert weights.requires_grad and weights.grad_fn is not None
    assert ids.requires_grad is False

    torch.manual_seed(78 + experts)
    d_weights = torch.randn(2, 3, TOP_K, device="cuda", dtype=torch.float32)
    (weights * d_weights).sum().backward()
    assert logits.grad is not None
    golden_ref = route_backward_logits(logits.detach(), ids, d_weights)
    manual = route_backward_logits_triton(logits.detach(), ids, d_weights)
    manual_via_router = router.backward_logits(logits.detach(), ids, d_weights, use_triton=True)
    assert _same_bits(logits.grad, golden_ref)
    assert _same_bits(logits.grad, manual)
    assert _same_bits(logits.grad, manual_via_router)
    assert bias.grad is None

    with torch.no_grad():
        ng_weights, ng_ids = router.route(logits.detach(), bias.detach(), use_triton=True)
    assert ng_weights.grad_fn is None
    assert ng_ids.grad_fn is None


def test_triton_route_input_validation() -> None:
    logits = torch.zeros(1, 2, 16, device="cuda", dtype=torch.float32)
    bias = torch.zeros(1, 16, device="cuda", dtype=torch.float32)
    with pytest.raises(TypeError):
        route_topk_triton(logits.double(), bias)
    with pytest.raises(ValueError):
        route_topk_triton(logits, bias[:, :8])
    with pytest.raises(ValueError):
        route_topk_triton(logits, bias, top_k=5)
    with pytest.raises(ValueError):
        route_topk_triton(logits, bias, norm_eps=0.0)
    with pytest.raises(ValueError):
        route_topk_triton(logits.cpu(), bias.cpu())
    ids = torch.zeros(1, 2, TOP_K, device="cuda", dtype=torch.int32)
    d_weights = torch.zeros(1, 2, TOP_K, device="cuda", dtype=torch.float32)
    with pytest.raises(TypeError):
        route_backward_logits_triton(logits, ids.long().float(), d_weights)
    with pytest.raises(ValueError):
        route_backward_logits_triton(logits, ids, d_weights[:, :1])
    with pytest.raises(ValueError):
        build_route_plan_triton(ids, d_weights, 4)
    with pytest.raises(ValueError):
        build_route_plan_triton(ids.cpu(), d_weights.cpu(), 16)
