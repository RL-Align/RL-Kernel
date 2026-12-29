# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""MAGI-2 Preview MoE router (RFC #1114 row 14): golden, backward, plan, CUDA.

WS1 tier: reduction (linear/router normalization over six experts); output
weights are FP32 and ids/plan are integer-exact. Synthetic logits have RMS near
1 and upstream gradients are scaled to RMS near 1 (RFC §6 rule 1).

The pinned official helper (``inference/flash_mh_moe/route.py`` at revision
``073c84f...``) is reproduced locally for comparison. ``torch.topk`` tie order is
undefined, so official indices are compared only on inputs without ties.
"""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from rl_engine.kernels.ops.pytorch.router.magi2_moe_router import (
    DEFAULT_NORM_EPS,
    DEFAULT_ROUTE_SCALE,
    TOP_K,
    Magi2RoutePlan,
    build_route_plan,
    route_backward_logits,
    route_ids_to_int32,
    route_topk,
    sigmoid_fixed,
    validate_route_ids,
)


def _official_route(
    logits: torch.Tensor,
    bias: torch.Tensor,
    *,
    route_scale: float = DEFAULT_ROUTE_SCALE,
    norm_eps: float = DEFAULT_NORM_EPS,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pinned SandAI ``_compute_topk_probs_and_indices_torch_impl`` (sigmoid path)."""
    heads, _, experts = logits.shape
    router_scores = F.sigmoid(logits)
    topk_scores = router_scores + bias.view(heads, 1, experts)
    _, topk_indices = torch.topk(topk_scores, TOP_K, dim=-1)
    topk_probs = router_scores.gather(-1, topk_indices)
    topk_probs = F.normalize(topk_probs, p=1, dim=-1, eps=norm_eps)
    return topk_probs * route_scale, topk_indices


def _official_global_sort(
    topk_probs: torch.Tensor, topk_indices: torch.Tensor, num_experts: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pinned SandAI ``flash_mh_moe_global_sort``."""
    heads, seq_len, top_k = topk_indices.shape
    device = topk_indices.device
    head_offset = torch.arange(heads, device=device).view(heads, 1, 1) * num_experts
    global_indices = topk_indices + head_offset
    flat_indices = global_indices.reshape(-1)
    flat_probs = topk_probs.reshape(-1)
    flat_token_ids = (
        torch.arange(seq_len, device=device)
        .view(1, seq_len, 1)
        .expand(heads, seq_len, top_k)
        .reshape(-1)
    )
    sorted_order = flat_indices.argsort(stable=True)
    gather_ids = flat_token_ids[sorted_order].to(torch.int32)
    probs_sorted = flat_probs[sorted_order].float()
    expert_counts = torch.zeros(heads * num_experts, device=device, dtype=torch.long)
    expert_counts.scatter_add_(
        0, flat_indices[sorted_order], torch.ones_like(sorted_order, dtype=torch.long)
    )
    expert_offsets = torch.zeros(heads * num_experts + 1, device=device, dtype=torch.long)
    expert_offsets[1:] = expert_counts.cumsum(0)
    return gather_ids, probs_sorted, expert_offsets, sorted_order


def _logits(heads: int = 4, seq_len: int = 3, experts: int = 16, seed: int = 0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return torch.randn(heads, seq_len, experts, generator=g, dtype=torch.float32)


def _bias(heads: int, experts: int, seed: int, spread: float = 0.1) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed + 1000)
    return torch.randn(heads, experts, generator=g, dtype=torch.float32) * spread


def _unit_rms(x: torch.Tensor) -> torch.Tensor:
    scale = torch.sqrt(x.pow(2).mean())
    return x / scale if float(scale) > 0 else x


def _assert_no_ties(keys: torch.Tensor) -> None:
    values = torch.sort(keys, dim=-1, descending=True).values
    assert bool((values[..., :-1] > values[..., 1:]).all()), "test input has ties"


def _same_bits(a: torch.Tensor, b: torch.Tensor) -> bool:
    assert a.shape == b.shape and a.dtype == b.dtype and a.device == b.device
    int_dtype = {torch.float32: torch.int32, torch.int32: torch.int32}.get(a.dtype)
    if int_dtype is not None:
        return bool(torch.equal(a.contiguous().view(int_dtype), b.contiguous().view(int_dtype)))
    return bool(torch.equal(a, b))


def _reference_backward(
    logits: torch.Tensor,
    ids: torch.Tensor,
    d_weights: torch.Tensor,
    *,
    route_scale: float = DEFAULT_ROUTE_SCALE,
    route_norm: bool = True,
    norm_eps: float = DEFAULT_NORM_EPS,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Independent reference computed by autograd with the fixed PyTorch sum order."""
    x = logits.to(dtype).detach().requires_grad_(True)
    scores = sigmoid_fixed(x) if dtype == torch.float32 else torch.sigmoid(x)
    selected = scores.gather(-1, ids.long())
    if route_norm:
        total = ((selected[..., 0] + selected[..., 4]) + selected[..., 2]) + (
            (selected[..., 1] + selected[..., 5]) + selected[..., 3]
        )
        probs = selected / torch.clamp_min(total, norm_eps).unsqueeze(-1)
    else:
        probs = selected
    out = probs * route_scale
    (out * d_weights.to(dtype)).sum().backward()
    return x.grad


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA sigmoid parity test")
def test_cuda_sigmoid_fixed_matches_torch_sigmoid_bitwise() -> None:
    x = torch.linspace(-20.0, 20.0, 4_000_000, device="cuda", dtype=torch.float32)
    assert _same_bits(sigmoid_fixed(x), torch.sigmoid(x))


def test_route_nonties_matches_pinned_official_and_scales_by_4_9() -> None:
    logits = _logits(heads=12, seq_len=3, experts=16, seed=17)
    bias = _bias(12, 16, seed=17)
    weights, ids = route_topk(logits, bias)
    assert weights.shape == (12, 3, TOP_K) and weights.dtype == torch.float32
    assert ids.shape == (12, 3, TOP_K) and ids.dtype == torch.int32

    keys = sigmoid_fixed(logits) + bias[:, None, :]
    _assert_no_ties(keys)
    official_weights, official_ids = _official_route(logits, bias)
    assert torch.equal(ids.long(), official_ids)
    torch.testing.assert_close(weights, official_weights, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(
        weights.sum(-1), torch.full((12, 3), DEFAULT_ROUTE_SCALE), rtol=1e-5, atol=1e-6
    )

    # The released full expert count is also exercised on a small case.
    full_logits = _logits(heads=1, seq_len=2, experts=256, seed=18)
    full_bias = _bias(1, 256, seed=18)
    full_w, full_ids = route_topk(full_logits, full_bias)
    _assert_no_ties(sigmoid_fixed(full_logits) + full_bias[:, None, :])
    off_w, off_ids = _official_route(full_logits, full_bias)
    assert torch.equal(full_ids.long(), off_ids)
    torch.testing.assert_close(full_w, off_w, rtol=1e-5, atol=1e-6)


def test_tie_rule_smallest_expert_id_and_slot_order() -> None:
    logits = torch.zeros(1, 2, 16, dtype=torch.float32)
    bias = torch.zeros(1, 16, dtype=torch.float32)
    weights, ids = route_topk(logits, bias)
    assert ids[0, 0].tolist() == [0, 1, 2, 3, 4, 5]
    assert ids[0, 1].tolist() == [0, 1, 2, 3, 4, 5]
    expected_equal = (torch.full((TOP_K,), 0.5) / 3.0) * DEFAULT_ROUTE_SCALE
    torch.testing.assert_close(weights[0, 0], expected_equal, rtol=0, atol=0)

    # Tie at the top-6 boundary: expert 5 and 15 have equal keys; smaller id wins.
    boundary_bias = torch.full((1, 16), -10.0)
    boundary_bias[0, :5] = 10.0
    boundary_bias[0, 5] = 0.0
    boundary_bias[0, 15] = 0.0
    _, boundary_ids = route_topk(logits, boundary_bias)
    assert boundary_ids[0, 0].tolist() == [0, 1, 2, 3, 4, 5]

    # Ties inside the selected set are ordered by ascending expert id.
    order_bias = torch.full((1, 16), -10.0)
    order_bias[0, 2] = 5.0
    order_bias[0, 1] = 5.0
    order_bias[0, 0] = 5.0
    order_bias[0, 3] = 5.0
    order_bias[0, 4] = 5.0
    order_bias[0, 5] = 5.0
    _, order_ids = route_topk(logits, order_bias)
    assert order_ids[0, 0].tolist() == [0, 1, 2, 3, 4, 5]


def test_bias_changes_selection_not_unbiased_weight_formula() -> None:
    logits = torch.linspace(-1.0, 1.0, 16, dtype=torch.float32).view(1, 1, 16)
    zero_bias = torch.zeros(1, 16)
    shifted_bias = torch.full((1, 16), 0.37)
    bad_bias = torch.zeros(1, 16)
    bad_bias[0, 0] = 100.0

    w_zero, ids_zero = route_topk(logits, zero_bias)
    w_shift, ids_shift = route_topk(logits, shifted_bias)
    w_bad, ids_bad = route_topk(logits, bad_bias)

    # A constant bias cannot change selection or the unbiased weights.
    assert torch.equal(ids_zero, ids_shift)
    assert _same_bits(w_zero, w_shift)
    assert 0 in ids_bad[0, 0].tolist()

    # Weights are recomputed from the unbiased sigmoid scores at the new ids.
    scores = sigmoid_fixed(logits)
    selected = scores.gather(-1, ids_bad.long())
    total = ((selected[..., 0] + selected[..., 4]) + selected[..., 2]) + (
        (selected[..., 1] + selected[..., 5]) + selected[..., 3]
    )
    expected = selected / torch.clamp_min(total, DEFAULT_NORM_EPS).unsqueeze(-1)
    expected = expected * DEFAULT_ROUTE_SCALE
    torch.testing.assert_close(w_bad, expected, rtol=1e-6, atol=1e-7)
    assert not torch.equal(ids_zero, ids_bad)


def test_norm_eps_clamp_and_scale_are_finite() -> None:
    # All selected sigmoid scores underflow to zero: 0 / eps * 4.9 == 0.
    logits = torch.full((1, 1, 16), -1000.0)
    bias = torch.zeros(1, 16)
    weights, ids = route_topk(logits, bias)
    assert ids[0, 0].tolist() == [0, 1, 2, 3, 4, 5]
    assert torch.isfinite(weights).all()
    assert torch.equal(weights, torch.zeros_like(weights))

    # Sum below eps uses the clamp denominator, not the actual sum.
    tiny_logits = torch.full((1, 1, 16), -30.0)
    tiny_weights, _ = route_topk(tiny_logits, bias)
    scores = sigmoid_fixed(tiny_logits)
    selected = scores[..., :TOP_K]
    total = ((selected[..., 0] + selected[..., 4]) + selected[..., 2]) + (
        (selected[..., 1] + selected[..., 5]) + selected[..., 3]
    )
    assert float(total) < DEFAULT_NORM_EPS
    expected = selected / DEFAULT_NORM_EPS * DEFAULT_ROUTE_SCALE
    torch.testing.assert_close(tiny_weights, expected, rtol=1e-6, atol=0.0)


def test_near_ties_are_deterministic_and_batch_invariant() -> None:
    logits = torch.zeros(2, 3, 16, dtype=torch.float32)
    logits[0, 0, 7] = 1e-6
    logits[0, 1, 7] = 1e-6
    logits[1, 0, 9] = -1e-6
    bias = torch.zeros(2, 16)
    weights, ids = route_topk(logits, bias)

    single = route_topk(logits[0:1, 0:1], bias[0:1])
    assert torch.equal(ids[0:1, 0:1], single[1])
    assert _same_bits(weights[0:1, 0:1], single[0])

    # Reordering unrelated rows preserves each row's ids and weights exactly.
    permutation = torch.tensor([2, 0, 1])
    reordered = route_topk(logits[:, permutation], bias)
    for new_pos, old_pos in enumerate(permutation.tolist()):
        assert torch.equal(reordered[1][:, new_pos], ids[:, old_pos])
        assert _same_bits(reordered[0][:, new_pos], weights[:, old_pos])


def test_backward_logits_matches_reference_and_has_zero_unselected_entries() -> None:
    logits = _logits(heads=4, seq_len=3, experts=16, seed=23)
    bias = _bias(4, 16, seed=23)
    weights, ids = route_topk(logits, bias)
    g = torch.Generator().manual_seed(24)
    d_weights = _unit_rms(torch.randn(4, 3, TOP_K, generator=g, dtype=torch.float32))

    got = route_backward_logits(logits, ids, d_weights)
    ref = _reference_backward(logits, ids, d_weights)
    assert got.shape == logits.shape and got.dtype == torch.float32
    torch.testing.assert_close(got, ref, rtol=1e-5, atol=1e-6)

    # Only the selected experts have a non-zero gradient.
    mask = torch.zeros_like(logits, dtype=torch.bool).scatter_(-1, ids.long(), True)
    assert torch.equal(got[~mask], torch.zeros_like(got[~mask]))
    assert bool((got[mask] != 0).any())
    selected = got.gather(-1, ids.long())
    assert torch.isfinite(selected).all()

    # FP64 oracle for the selected-weight gradient (rule 1 independent check).
    ref64 = _reference_backward(logits, ids, d_weights, dtype=torch.float64)
    torch.testing.assert_close(got.double(), ref64, rtol=1e-4, atol=1e-6)
    assert bool((weights >= 0).all())


def _weights_match_no_norm(logits: torch.Tensor, ids: torch.Tensor, weights: torch.Tensor) -> bool:
    selected = sigmoid_fixed(logits).gather(-1, ids.long())
    return bool(torch.allclose(weights, selected * DEFAULT_ROUTE_SCALE, rtol=1e-6, atol=1e-7))


def test_backward_logits_eps_branch_and_no_norm() -> None:
    logits = torch.full((1, 1, 16), -30.0)
    bias = torch.zeros(1, 16)
    _, ids = route_topk(logits, bias)
    d_weights = torch.ones(1, 1, TOP_K)
    got = route_backward_logits(logits, ids, d_weights)
    ref = _reference_backward(logits, ids, d_weights)
    assert torch.isfinite(got).all()
    torch.testing.assert_close(got, ref, rtol=1e-4, atol=1e-12)
    assert bool((got != 0).any())

    logits2 = _logits(heads=2, seq_len=2, experts=16, seed=31)
    bias2 = _bias(2, 16, seed=31)
    w, ids2 = route_topk(logits2, bias2, route_norm=False)
    assert _weights_match_no_norm(logits2, ids2, w)
    d2 = d_weights[:1, :1].expand(2, 2, TOP_K)
    got2 = route_backward_logits(logits2, ids2, d2, route_norm=False)
    ref2 = _reference_backward(logits2, ids2, d2, route_norm=False)
    torch.testing.assert_close(got2, ref2, rtol=1e-5, atol=1e-6)


def test_backward_logits_validation_rejects_bad_ids() -> None:
    logits = _logits(heads=2, seq_len=3, experts=16, seed=83)
    bias = _bias(2, 16, seed=83)
    _, ids = route_topk(logits, bias)
    d_weights = torch.randn(2, 3, TOP_K, dtype=torch.float32)
    negative = ids.clone()
    negative[0, 0, 0] = -1
    out_of_range = ids.clone()
    out_of_range[0, 1, 0] = 16
    duplicate = ids.clone()
    duplicate[0, 2, 1] = duplicate[0, 2, 0]
    with pytest.raises(ValueError, match="ids must be in"):
        route_backward_logits(logits, negative, d_weights)
    with pytest.raises(ValueError, match="ids must be in"):
        route_backward_logits(logits, out_of_range, d_weights)
    with pytest.raises(ValueError, match="ids must be unique within each row"):
        route_backward_logits(logits, duplicate, d_weights)
    expected = route_backward_logits(logits, ids, d_weights)
    got = route_backward_logits(logits, ids, d_weights, validate_ids=False)
    assert _same_bits(got, expected)
    with pytest.raises(TypeError):
        route_backward_logits(logits, ids, d_weights, validate_ids=1)  # type: ignore[arg-type]


def test_route_id_helpers_validate_and_narrow() -> None:
    base = torch.tensor([[[0, 1, 2, 3, 4, 5]]], dtype=torch.int32)
    for dtype in (torch.int16, torch.int32, torch.int64):
        ids = base.to(dtype)
        validate_route_ids(ids, 16)
        out = route_ids_to_int32(ids, 16)
        assert out.dtype == torch.int32 and out.is_contiguous()
        assert torch.equal(out, base)

    empty = torch.empty(2, 0, TOP_K, dtype=torch.int64)
    validate_route_ids(empty, 16)
    out = route_ids_to_int32(empty, 16)
    assert out.shape == (2, 0, TOP_K) and out.dtype == torch.int32

    strided = torch.arange(TOP_K, dtype=torch.int32).view(1, 1, TOP_K).expand(2, 1, TOP_K)
    assert not strided.is_contiguous()
    out = route_ids_to_int32(strided, 16)
    assert out.is_contiguous() and torch.equal(out, strided)

    with pytest.raises(TypeError):
        validate_route_ids(base.float(), 16)
    with pytest.raises(TypeError):
        route_ids_to_int32(base.float(), 16)
    with pytest.raises(ValueError, match="ids must be"):
        validate_route_ids(torch.zeros(1, TOP_K, dtype=torch.int32), 16)
    with pytest.raises(ValueError, match=f"num_experts must be an integer >= {TOP_K}"):
        validate_route_ids(base, 4)
    with pytest.raises(ValueError, match=f"num_experts must be an integer >= {TOP_K}"):
        validate_route_ids(base, True)  # type: ignore[arg-type]
    negative = base.clone()
    negative[0, 0, 0] = -1
    with pytest.raises(ValueError, match="ids must be in"):
        validate_route_ids(negative, 16)
    upper = base.clone()
    upper[0, 0, 0] = 16
    with pytest.raises(ValueError, match="ids must be in"):
        validate_route_ids(upper, 16)
    duplicate = base.clone()
    duplicate[0, 0, 1] = 0
    with pytest.raises(ValueError, match="ids must be unique within each row"):
        validate_route_ids(duplicate, 16)

    wide = torch.tensor([[[0, 1, 2, 3, 4, 2**31]]], dtype=torch.int64)
    with pytest.raises(ValueError, match="ids must be in"):
        route_ids_to_int32(wide, 16)


def test_route_plan_matches_pinned_official_and_empty_experts() -> None:
    logits = _logits(heads=12, seq_len=4, experts=16, seed=41)
    bias = _bias(12, 16, seed=41)
    weights, ids = route_topk(logits, bias)
    plan = build_route_plan(ids, weights, num_experts=16)
    assert isinstance(plan, Magi2RoutePlan)
    assert plan.rows == 12 * 4 * TOP_K
    assert plan.gather_ids.dtype == torch.int32
    assert plan.probs_sorted.dtype == torch.float32
    assert plan.expert_offsets.dtype == torch.int64
    assert plan.expert_offsets.shape == (12 * 16 + 1,)

    off_gather, off_probs, off_offsets, off_order = _official_global_sort(weights, ids.long(), 16)
    assert torch.equal(plan.gather_ids, off_gather)
    assert _same_bits(plan.probs_sorted, off_probs)
    assert torch.equal(plan.expert_offsets, off_offsets)
    assert torch.equal(plan.perm, off_order)

    # Force empty experts: only experts 0..5 are selected in every head.
    empty_ids = torch.arange(TOP_K, dtype=torch.int32).view(1, 1, TOP_K).expand(12, 2, TOP_K)
    empty_w = torch.full((12, 2, TOP_K), DEFAULT_ROUTE_SCALE / TOP_K)
    empty_plan = build_route_plan(empty_ids, empty_w, num_experts=16)
    empty_gather, empty_probs, empty_offsets, empty_order = _official_global_sort(
        empty_w, empty_ids.long(), 16
    )
    assert torch.equal(empty_plan.gather_ids, empty_gather)
    assert _same_bits(empty_plan.probs_sorted, empty_probs)
    assert torch.equal(empty_plan.expert_offsets, empty_offsets)
    assert torch.equal(empty_plan.perm, empty_order)
    counts = empty_plan.expert_offsets[1:] - empty_plan.expert_offsets[:-1]
    assert torch.equal(counts, torch.tensor([2] * 6 + [0] * 10).repeat(12))


def test_route_plan_handles_zero_sequence() -> None:
    ids = torch.empty(4, 0, TOP_K, dtype=torch.int32)
    weights = torch.empty(4, 0, TOP_K, dtype=torch.float32)
    plan = build_route_plan(ids, weights, num_experts=16)
    assert plan.gather_ids.shape == (0,)
    assert plan.probs_sorted.shape == (0,)
    assert plan.perm.shape == (0,)
    assert plan.inv.shape == (0,)
    assert torch.equal(plan.expert_offsets, torch.zeros(4 * 16 + 1, dtype=torch.int64))


def test_golden_input_validation_fails_closed() -> None:
    logits = torch.zeros(12, 2, 256)
    bias = torch.zeros(12, 256)
    with pytest.raises(TypeError):
        route_topk(logits.double(), bias)
    with pytest.raises(TypeError):
        route_topk(logits, bias.double())
    with pytest.raises(TypeError):
        route_topk(logits[0], bias)
    with pytest.raises(ValueError):
        route_topk(logits, bias[:, :128])
    with pytest.raises(ValueError):
        route_topk(torch.zeros(12, 2, 4), torch.zeros(12, 4))
    with pytest.raises(ValueError):
        route_topk(logits, bias, top_k=5)
    with pytest.raises(ValueError):
        route_topk(logits, bias, norm_eps=0.0)
    with pytest.raises(ValueError):
        build_route_plan(torch.zeros(2, 3, TOP_K, dtype=torch.int32), torch.zeros(2, 3, TOP_K), 4)


def _cuda_ready() -> bool:
    if not torch.cuda.is_available() or torch.version.hip is not None:
        return False
    try:
        import rl_engine._C as ext
    except ImportError:
        return False
    return all(
        hasattr(ext, name)
        for name in (
            "magi2_moe_router_topk",
            "magi2_moe_router_backward_logits",
            "magi2_moe_router_global_sort",
        )
    )


_CUDA_READY = _cuda_ready()
_cuda_only = pytest.mark.skipif(not _CUDA_READY, reason="CUDA MAGI-2 router extension required")


@_cuda_only
@pytest.mark.parametrize("experts", [16, 256])
@pytest.mark.parametrize("seq_len", [0, 1, 7])
def test_cuda_topk_matches_golden_ties_and_batch_invariance(experts: int, seq_len: int) -> None:
    from rl_engine.kernels.ops.cuda.router.magi2_moe_router import route_topk_cuda

    logits = _logits(heads=2, seq_len=seq_len, experts=experts, seed=51).cuda()
    bias = _bias(2, experts, seed=51).cuda()
    ref_w, ref_ids = route_topk(logits, bias)
    got_w, got_ids = route_topk_cuda(logits, bias)
    assert torch.equal(got_ids, ref_ids)
    assert _same_bits(got_w, ref_w)
    repeat_w, repeat_ids = route_topk_cuda(logits, bias)
    assert torch.equal(repeat_w.view(torch.int32), got_w.view(torch.int32))
    assert torch.equal(repeat_ids, got_ids)

    tie_logits = torch.zeros(2, max(seq_len, 1), experts, device="cuda")
    tie_bias = torch.zeros(2, experts, device="cuda")
    tie_w, tie_ids = route_topk_cuda(tie_logits, tie_bias)
    ref_tie_w, ref_tie_ids = route_topk(tie_logits, tie_bias)
    assert torch.equal(tie_ids, ref_tie_ids)
    assert _same_bits(tie_w, ref_tie_w)
    assert torch.isfinite(tie_w).all()

    if seq_len >= 2:
        single_w, single_ids = route_topk_cuda(logits[:, :1].contiguous(), bias)
        assert torch.equal(single_ids, got_ids[:, :1])
        assert _same_bits(single_w, got_w[:, :1].contiguous())


@_cuda_only
@pytest.mark.parametrize("offset_logits,offset_bias", [(True, False), (False, True), (True, True)])
def test_cuda_topk_handles_unaligned_contiguous_views(
    offset_logits: bool, offset_bias: bool
) -> None:
    from rl_engine.kernels.ops.cuda.router.magi2_moe_router import route_topk_cuda

    heads, seq_len, experts = 2, 3, 256
    g = torch.Generator().manual_seed(53)
    logits_flat = torch.randn(
        heads * seq_len * experts + 1, generator=g, dtype=torch.float32
    ).cuda()
    bias_flat = (torch.randn(heads * experts + 1, generator=g, dtype=torch.float32) * 0.1).cuda()
    if offset_logits:
        logits = logits_flat.narrow(0, 1, heads * seq_len * experts).view(heads, seq_len, experts)
    else:
        logits = logits_flat.narrow(0, 0, heads * seq_len * experts).view(heads, seq_len, experts)
    if offset_bias:
        bias = bias_flat.narrow(0, 1, heads * experts).view(heads, experts)
    else:
        bias = bias_flat.narrow(0, 0, heads * experts).view(heads, experts)
    assert logits.is_contiguous() and bias.is_contiguous()
    if offset_logits:
        assert logits.data_ptr() % 16 != 0
    if offset_bias:
        assert bias.data_ptr() % 16 != 0

    ref_w, ref_ids = route_topk(logits, bias)
    got_w, got_ids = route_topk_cuda(logits, bias)
    assert torch.equal(got_ids, ref_ids)
    assert _same_bits(got_w, ref_w)


@_cuda_only
def test_cuda_topk_high24_collision_falls_back_to_exact() -> None:
    from rl_engine.kernels.ops.cuda.router.magi2_moe_router import route_topk_cuda

    # Equal logits make sigmoid == 0.5; the biases place five experts in distinct
    # 24-bit key prefixes and two at the cutoff in the same prefix. The lower-id
    # expert has the smaller full key, so the 24-bit fast path must fall back to
    # the exact comparator to select the ground-truth id and weights.
    logits = torch.zeros(1, 1, 256, device="cuda")
    block = 2.0**-16
    ulp = 2.0**-24
    bias = torch.full((1, 256), -10.0 * block, device="cuda", dtype=torch.float32)
    bias[0, 0:5] = torch.tensor([5 * block, 4 * block, 3 * block, 2 * block, block], device="cuda")
    bias[0, 5] = 2 * ulp
    bias[0, 6] = ulp
    weights, ids = route_topk_cuda(logits, bias)
    ref_weights, ref_ids = route_topk(logits, bias)
    assert torch.equal(ids, ref_ids)
    assert _same_bits(weights, ref_weights)
    assert ids[0, 0].tolist() == [0, 1, 2, 3, 4, 5]


@_cuda_only
@pytest.mark.parametrize("experts", [16, 256])
def test_cuda_backward_logits_matches_golden(experts: int) -> None:
    from rl_engine.kernels.ops.cuda.router.magi2_moe_router import (
        route_backward_logits_cuda,
        route_topk_cuda,
    )

    logits = _logits(heads=2, seq_len=5, experts=experts, seed=61).cuda()
    bias = _bias(2, experts, seed=61).cuda()
    _, ids = route_topk_cuda(logits, bias)
    g = torch.Generator(device="cuda").manual_seed(62)
    d_weights = _unit_rms(torch.randn(2, 5, TOP_K, generator=g, dtype=torch.float32, device="cuda"))
    ref = route_backward_logits(logits, ids, d_weights)
    got = route_backward_logits_cuda(logits, ids, d_weights)
    assert _same_bits(got, ref)
    repeat = route_backward_logits_cuda(logits, ids, d_weights)
    assert torch.equal(repeat.view(torch.int32), got.view(torch.int32))

    mask = torch.zeros_like(logits, dtype=torch.bool).scatter_(-1, ids.long(), True)
    assert torch.equal(got[~mask], torch.zeros_like(got[~mask]))


@_cuda_only
def test_cuda_backward_logits_rejects_invalid_ids() -> None:
    from rl_engine.kernels.ops.cuda.router.magi2_moe_router import (
        route_backward_logits_cuda,
        route_topk_cuda,
    )

    logits = _logits(heads=2, seq_len=3, experts=16, seed=67).cuda()
    bias = _bias(2, 16, seed=67).cuda()
    _, ids = route_topk_cuda(logits, bias)
    d_weights = torch.ones(2, 3, TOP_K, device="cuda", dtype=torch.float32)
    negative = ids.clone()
    negative[0, 0, 0] = -1
    out_of_range = ids.clone()
    out_of_range[0, 1, 0] = 16
    duplicate = ids.clone()
    duplicate[0, 2, 1] = duplicate[0, 2, 0]
    with pytest.raises(ValueError, match="ids must be in"):
        route_backward_logits_cuda(logits, negative, d_weights)
    with pytest.raises(ValueError, match="ids must be in"):
        route_backward_logits_cuda(logits, out_of_range, d_weights)
    with pytest.raises(ValueError, match="ids must be unique within each row"):
        route_backward_logits_cuda(logits, duplicate, d_weights)
    expected = route_backward_logits_cuda(logits, ids, d_weights)
    got = route_backward_logits_cuda(logits, ids, d_weights, validate_ids=False)
    assert _same_bits(got, expected)
    with pytest.raises(TypeError):
        route_backward_logits_cuda(logits, ids, d_weights, validate_ids=1)  # type: ignore[arg-type]


@_cuda_only
def test_cuda_route_plan_int64_validates_before_narrowing() -> None:
    from rl_engine.kernels.ops.cuda.router.magi2_moe_router import build_route_plan_cuda

    logits = _logits(heads=12, seq_len=4, experts=16, seed=73).cuda()
    bias = _bias(12, 16, seed=73).cuda()
    weights, ids = route_topk(logits, bias)
    ids64 = ids.to(torch.int64)
    got = build_route_plan_cuda(ids64, weights, num_experts=16)
    ref = build_route_plan(ids.cpu(), weights.cpu(), num_experts=16)
    assert torch.equal(got.gather_ids.cpu(), ref.gather_ids)
    assert torch.equal(got.probs_sorted.cpu().view(torch.int32), ref.probs_sorted.view(torch.int32))
    assert torch.equal(got.expert_offsets.cpu(), ref.expert_offsets)
    assert torch.equal(got.perm.cpu(), ref.perm)
    assert torch.equal(got.inv.cpu(), ref.inv)

    truncated_by_int32 = ids64.clone()
    truncated_by_int32[0, 0, 0] = 2**31
    with pytest.raises(ValueError, match="ids must be in"):
        build_route_plan_cuda(truncated_by_int32, weights, num_experts=16)
    above_range = ids64.clone()
    above_range[0, 0, 0] = 17
    with pytest.raises(ValueError, match="ids must be in"):
        build_route_plan_cuda(above_range, weights, num_experts=16)


@_cuda_only
@pytest.mark.parametrize("experts", [16, 256])
def test_cuda_route_topk_autograd_matches_manual_backward(experts: int) -> None:
    from rl_engine.kernels.ops.cuda.router.magi2_moe_router import route_backward_logits_cuda
    from rl_engine.models.magi2.mh_moe_router import Magi2MoERouter, Magi2MoERouterConfig

    router = Magi2MoERouter(Magi2MoERouterConfig(num_heads=2, num_experts=experts))
    g = torch.Generator().manual_seed(77 + experts)
    logits = torch.randn(2, 3, experts, generator=g, dtype=torch.float32).cuda()
    bias = (torch.randn(2, experts, generator=g, dtype=torch.float32) * 0.1).cuda()
    logits.requires_grad_(True)
    bias.requires_grad_(True)
    weights, ids = router.route(logits, bias, use_cuda=True)
    assert weights.requires_grad and weights.grad_fn is not None
    assert ids.requires_grad is False

    gd = torch.Generator().manual_seed(78 + experts)
    d_weights = torch.randn(2, 3, TOP_K, generator=gd, dtype=torch.float32).cuda()
    (weights * d_weights).sum().backward()
    assert logits.grad is not None
    golden_ref = route_backward_logits(logits.detach(), ids, d_weights)
    manual = route_backward_logits_cuda(logits.detach(), ids, d_weights)
    manual_via_router = router.backward_logits(logits.detach(), ids, d_weights, use_cuda=True)
    assert _same_bits(logits.grad, golden_ref)
    assert _same_bits(logits.grad, manual)
    assert _same_bits(logits.grad, manual_via_router)
    assert bias.grad is None

    with torch.no_grad():
        ng_weights, ng_ids = router.route(logits.detach(), bias.detach(), use_cuda=True)
    assert ng_weights.grad_fn is None
    assert ng_ids.grad_fn is None


@_cuda_only
def test_cuda_route_plan_matches_golden() -> None:
    from rl_engine.kernels.ops.cuda.router.magi2_moe_router import (
        build_route_plan_cuda,
        route_topk_cuda,
    )

    logits = _logits(heads=12, seq_len=4, experts=16, seed=71).cuda()
    bias = _bias(12, 16, seed=71).cuda()
    weights, ids = route_topk_cuda(logits, bias)
    ref = build_route_plan(ids.cpu(), weights.cpu(), num_experts=16)
    got = build_route_plan_cuda(ids, weights, num_experts=16)
    assert torch.equal(got.gather_ids.cpu(), ref.gather_ids)
    assert torch.equal(got.probs_sorted.cpu().view(torch.int32), ref.probs_sorted.view(torch.int32))
    assert torch.equal(got.expert_offsets.cpu(), ref.expert_offsets)
    assert torch.equal(got.perm.cpu(), ref.perm)
    assert torch.equal(got.inv.cpu(), ref.inv)

    empty_ids = (
        torch.arange(TOP_K, dtype=torch.int32, device="cuda")
        .view(1, 1, TOP_K)
        .expand(12, 2, TOP_K)
        .contiguous()
    )
    empty_w = torch.full((12, 2, TOP_K), DEFAULT_ROUTE_SCALE / TOP_K, device="cuda")
    got_empty = build_route_plan_cuda(empty_ids, empty_w, num_experts=16)
    ref_empty = build_route_plan(empty_ids.cpu(), empty_w.cpu(), num_experts=16)
    assert torch.equal(got_empty.expert_offsets.cpu(), ref_empty.expert_offsets)
    assert torch.equal(got_empty.gather_ids.cpu(), ref_empty.gather_ids)
