# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""DSv4 MoE route plan: dispatch order, combine / fan-in bytes, P6 policy."""

from __future__ import annotations

import pytest
import torch

from rl_engine.kernels.ops.pytorch.moe.route_plan import (
    build_plan,
    combine,
    combine_backward,
    dispatch,
    dispatch_backward,
    slot_sum,
    weights_backward,
)


def _ready() -> bool:
    if not torch.cuda.is_available() or torch.version.hip is not None:
        return False
    try:
        import rl_engine._C as ext
    except ImportError:
        return False
    return hasattr(ext, "moe_slot_sum")


pytestmark = pytest.mark.skipif(not _ready(), reason="CUDA rl_engine._C with moe_slot_sum")

E = 256


def _ids(t, seed, experts=E):
    g = torch.Generator(device="cuda").manual_seed(seed)
    # Six distinct experts per token, like the router.
    return torch.rand(t, experts, generator=g, device="cuda").topk(6, dim=-1).indices.int()


def test_plan_order_offsets_and_inverse():
    ids = _ids(333, 0)
    plan = build_plan(ids, E)
    flat = ids.reshape(-1).long()
    keys = flat[plan.perm] * (1 << 32) + plan.perm  # (expert, token * 6 + slot)
    assert torch.all(keys[1:] > keys[:-1])
    counts = torch.bincount(flat, minlength=E)
    assert torch.equal(plan.expert_offsets.long()[1:] - plan.expert_offsets.long()[:-1], counts)
    assert plan.expert_offsets[0].item() == 0 and plan.expert_offsets[-1].item() == 333 * 6
    assert torch.equal(plan.perm[plan.inv.reshape(-1)], torch.arange(333 * 6, device="cuda"))
    assert torch.equal(ids.long().reshape(-1)[plan.perm][plan.inv.reshape(-1)], flat)


def test_dispatch_and_gradients_are_exact():
    ids = _ids(64, 1)
    plan = build_plan(ids, E)
    x = torch.randn(64, 256, device="cuda").bfloat16()
    w = torch.rand(64, 6, device="cuda")
    rows, p_s, slot = dispatch(x, w, plan)
    for r in (0, 17, 383):
        t, s = divmod(int(slot[r]), 6)
        assert (
            torch.equal(rows[r], x[t])
            and p_s[r] == w[t, s]
            and ids[t, s] == ids.reshape(-1)[slot[r]]
        )
    assert torch.equal(weights_backward(p_s, plan), w)
    dy = torch.randn(64, 256, device="cuda")
    assert torch.equal(combine_backward(dy, plan), dy[plan.token])


def test_combine_follows_p6_policy():
    ids = _ids(16, 2)
    plan = build_plan(ids, E)
    g = torch.Generator(device="cuda").manual_seed(3)
    y = torch.randn(96, 64, generator=g, device="cuda").bfloat16()
    shared = torch.randn(16, 64, generator=g, device="cuda").bfloat16()
    res = torch.randn(16, 64, generator=g, device="cuda").bfloat16()
    out = combine(y, plan, shared, res)
    for t in (0, 9):
        acc = y[plan.inv[t, 0]].float()
        for s in range(1, 6):
            acc = acc + y[plan.inv[t, s]].float()
        assert torch.equal(out[t], ((acc + shared[t].float()) + res[t].float()).bfloat16())
    # Slot-0 row is copied, not added to zero: -0.0 survives.
    from rl_engine.kernels.ops.cuda.moe import slot_sum_cuda

    y.fill_(-0.0)  # zero-initialised accumulation would give +0
    neg_zero = torch.full((16, 64), -0.0, device="cuda").view(torch.int32)
    for fn in (slot_sum, slot_sum_cuda):
        z = fn(y, plan, out_dtype=torch.float32)
        assert torch.equal(z.view(torch.int32), neg_zero)


@pytest.mark.parametrize("row_dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("shared_dtype", [None, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("with_residual", [False, True])
@pytest.mark.parametrize("out_dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("tokens,hidden", [(0, 4096), (1, 4096), (257, 4096), (31, 2056)])
def test_cuda_slot_sum_byte_equal(
    row_dtype, shared_dtype, with_residual, out_dtype, tokens, hidden
):
    from rl_engine.kernels.ops.cuda.moe import slot_sum_cuda

    ids = _ids(tokens, 4)
    plan = build_plan(ids, E)
    g = torch.Generator(device="cuda").manual_seed(5)
    rows = (torch.randn(tokens * 6, hidden, generator=g, device="cuda") * 3).to(row_dtype)
    shared = None
    if shared_dtype is not None:
        shared = torch.randn(tokens, hidden, generator=g, device="cuda").to(shared_dtype)
    res = (
        torch.randn(tokens, hidden, generator=g, device="cuda").bfloat16()
        if with_residual
        else None
    )
    ref = slot_sum(rows, plan, shared, res, out_dtype)
    got = slot_sum_cuda(rows, plan, shared, res, out_dtype)
    view = torch.int16 if out_dtype == torch.bfloat16 else torch.int32
    assert got.dtype == out_dtype and torch.equal(got.view(view), ref.view(view))


def test_cuda_fanin_matches_golden_and_is_batch_invariant():
    from rl_engine.kernels.ops.cuda.moe import dispatch_backward_cuda

    ids = _ids(200, 6)
    plan = build_plan(ids, E)
    g = torch.Generator(device="cuda").manual_seed(7)
    dx_rows = torch.randn(1200, 4096, generator=g, device="cuda")
    dx_shared = torch.randn(200, 4096, generator=g, device="cuda")
    full = dispatch_backward_cuda(dx_rows, plan, dx_shared)
    assert torch.equal(full, dispatch_backward(dx_rows, plan, dx_shared))
    # Tokens 50..59 alone: their rows, in their own plan's order.
    sub = build_plan(ids[50:60], E)
    sub_rows = dx_rows[plan.inv[50:60].reshape(-1)][sub.perm]
    part = dispatch_backward_cuda(sub_rows, sub, dx_shared[50:60].contiguous())
    assert torch.equal(part, full[50:60])


def _plan_cuda_ready() -> bool:
    import rl_engine._C as ext

    return hasattr(ext, "moe_route_plan")


@pytest.mark.skipif(not _ready() or not _plan_cuda_ready(), reason="moe_route_plan build")
@pytest.mark.parametrize("t", [0, 1, 7, 85, 86, 333, 4096, 32768])
@pytest.mark.parametrize("experts", [256, 384])
@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_cuda_plan_equals_golden(t, experts, dtype):
    from rl_engine.kernels.ops.cuda.moe import build_plan_cuda

    ids = _ids(t, t + experts, experts).to(dtype)
    want = build_plan(ids, experts)
    got = build_plan_cuda(ids, experts)
    assert torch.equal(got.perm, want.perm)
    assert torch.equal(got.inv, want.inv)
    assert torch.equal(got.expert_offsets, want.expert_offsets)
    assert torch.equal(got.token, want.perm // 6)
    assert (got.num_tokens, got.num_experts) == (t, experts)


@pytest.mark.skipif(not _ready() or not _plan_cuda_ready(), reason="moe_route_plan build")
def test_cuda_plan_skewed_routing():
    """Hot experts (every token on experts 0-5) and a hash-like repeated pattern."""
    from rl_engine.kernels.ops.cuda.moe import build_plan_cuda

    hot = torch.arange(6, device="cuda", dtype=torch.int32).repeat(5000, 1)
    for ids in (hot, hot.flip(1), torch.randint(256, (777, 6), device="cuda")):
        want = build_plan(ids, 256)
        got = build_plan_cuda(ids, 256)
        assert torch.equal(got.perm, want.perm) and torch.equal(got.inv, want.inv)
        assert torch.equal(got.expert_offsets, want.expert_offsets)


def _ids_k(t, k, seed, experts=E):
    g = torch.Generator(device="cuda").manual_seed(seed)
    return torch.rand(t, experts, generator=g, device="cuda").topk(k, dim=-1).indices.int()


@pytest.mark.skipif(not _ready() or not _plan_cuda_ready(), reason="moe_route_plan build")
@pytest.mark.parametrize("row_dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("shared_dtype", [None, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("with_residual", [False, True])
@pytest.mark.parametrize("out_dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("tokens,hidden", [(0, 6144), (1, 6144), (65, 6144), (31, 2056)])
def test_glm54_top8_plan_and_slot_sum_byte_equal(
    row_dtype, shared_dtype, with_residual, out_dtype, tokens, hidden
):
    """GLM-5.4 top-8 route plan, combine and fan-in match golden byte-for-byte."""
    from rl_engine.kernels.ops.cuda.moe import build_plan_cuda, slot_sum_cuda
    from rl_engine.kernels.ops.pytorch.moe.route_plan import GLM54_TOP_K

    ids = _ids_k(tokens, GLM54_TOP_K, 100 + tokens + hidden)
    want_plan = build_plan(ids, E, top_k=GLM54_TOP_K)
    got_plan = build_plan_cuda(ids, E, top_k=GLM54_TOP_K)
    assert got_plan.top_k == GLM54_TOP_K
    assert torch.equal(got_plan.perm, want_plan.perm)
    assert torch.equal(got_plan.inv, want_plan.inv)
    assert torch.equal(got_plan.expert_offsets, want_plan.expert_offsets)
    assert torch.equal(got_plan.token, want_plan.perm // GLM54_TOP_K)

    g = torch.Generator(device="cuda").manual_seed(202)
    rows = (torch.randn(tokens * GLM54_TOP_K, hidden, generator=g, device="cuda") * 2).to(row_dtype)
    shared = (
        torch.randn(tokens, hidden, generator=g, device="cuda").to(shared_dtype)
        if shared_dtype is not None
        else None
    )
    res = (
        torch.randn(tokens, hidden, generator=g, device="cuda").bfloat16()
        if with_residual
        else None
    )
    ref = slot_sum(rows, want_plan, shared, res, out_dtype)
    got = slot_sum_cuda(rows, got_plan, shared, res, out_dtype)
    view = torch.int16 if out_dtype == torch.bfloat16 else torch.int32
    assert got.dtype == out_dtype and torch.equal(got.view(view), ref.view(view))


@pytest.mark.skipif(not _ready() or not _plan_cuda_ready(), reason="moe_route_plan build")
def test_glm54_top8_empty_experts_reordered_tokens_and_grouped_gemm():
    """Verify empty experts, grouped GEMM slices, reordered tokens and backward fan-in."""
    from rl_engine.kernels.ops.cuda.moe import build_plan_cuda, combine_cuda, dispatch_backward_cuda
    from rl_engine.kernels.ops.pytorch.moe.route_plan import GLM54_TOP_K

    tokens, hidden, num_experts = 48, 256, 256
    # Restrict routing to a sparse subset so most experts are empty.
    allowed = torch.tensor([0, 3, 7, 15, 31, 64, 127, 255, 19, 42, 99, 180], device="cuda")
    g = torch.Generator(device="cuda").manual_seed(808)
    idx = (
        torch.rand(tokens, allowed.numel(), generator=g, device="cuda")
        .topk(GLM54_TOP_K, dim=-1)
        .indices
    )
    ids = allowed[idx].int()
    weights = torch.softmax(torch.randn(tokens, GLM54_TOP_K, generator=g, device="cuda"), dim=-1)
    weights = weights * 2.5

    x = (torch.randn(tokens, hidden, generator=g, device="cuda") / (hidden**0.5)).bfloat16()
    w_experts = (
        torch.randn(num_experts, hidden, hidden, generator=g, device="cuda") / (hidden**0.5)
    ).bfloat16()
    shared = torch.randn(tokens, hidden, generator=g, device="cuda").bfloat16()
    res = torch.randn(tokens, hidden, generator=g, device="cuda").bfloat16()

    plan = build_plan_cuda(ids, num_experts, top_k=GLM54_TOP_K)
    counts = plan.expert_offsets[1:] - plan.expert_offsets[:-1]
    assert int((counts == 0).sum().item()) >= num_experts - allowed.numel()

    # Pin FP32 matmul precision (TF32 disabled) so the FP32 grouped-GEMM reference is
    # reproducible regardless of ambient process-global TF32 settings.
    prev_matmul_prec = torch.get_float32_matmul_precision()
    prev_allow_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        # Dispatch and execute grouped GEMM per expert (skipping empty experts).
        x_rows, p_s, _ = dispatch(x, weights, plan)
        y_rows = torch.empty_like(x_rows, dtype=torch.float32)
        offsets_cpu = plan.expert_offsets.cpu().tolist()
        for e in range(num_experts):
            lo, hi = offsets_cpu[e], offsets_cpu[e + 1]
            if lo == hi:
                continue
            ye = (x_rows[lo:hi].float() @ w_experts[e].float().t()) * p_s[lo:hi].unsqueeze(-1)
            y_rows[lo:hi] = ye

        out_cuda = combine_cuda(y_rows, plan, shared, res)
        out_gold = combine(y_rows, plan, shared, res)
        assert torch.equal(out_cuda.view(torch.int16), out_gold.view(torch.int16))

        # Reordered token batch matches bitwise after unshuffling.
        perm_tok = torch.randperm(tokens, generator=g, device="cuda")
        inv_tok = perm_tok.argsort()
        plan_shuf = build_plan_cuda(ids[perm_tok], num_experts, top_k=GLM54_TOP_K)
        x_rows_s, p_s_s, _ = dispatch(x[perm_tok], weights[perm_tok], plan_shuf)
        y_rows_s = torch.empty_like(x_rows_s, dtype=torch.float32)
        off_s = plan_shuf.expert_offsets.cpu().tolist()
        for e in range(num_experts):
            lo, hi = off_s[e], off_s[e + 1]
            if lo == hi:
                continue
            y_rows_s[lo:hi] = (x_rows_s[lo:hi].float() @ w_experts[e].float().t()) * p_s_s[
                lo:hi
            ].unsqueeze(-1)
        out_shuf = combine_cuda(y_rows_s, plan_shuf, shared[perm_tok], res[perm_tok])
        assert torch.equal(out_shuf[inv_tok].view(torch.int16), out_cuda.view(torch.int16))

        # Backward fan-in and route-weight gradients are exact & batch invariant.
        dy = torch.randn(tokens, hidden, generator=g, device="cuda")
        dy_rows = combine_backward(dy, plan)
        dx_rows = torch.empty_like(dy_rows)
        dp_s = torch.empty_like(p_s)
        for e in range(num_experts):
            lo, hi = offsets_cpu[e], offsets_cpu[e + 1]
            if lo == hi:
                continue
            raw_ye = x_rows[lo:hi].float() @ w_experts[e].float().t()
            dx_rows[lo:hi] = (dy_rows[lo:hi] * p_s[lo:hi].unsqueeze(-1)) @ w_experts[e].float()
            dp_s[lo:hi] = (dy_rows[lo:hi] * raw_ye).sum(dim=-1)

        dx_shared = torch.randn(tokens, hidden, generator=g, device="cuda")
        dx_cuda = dispatch_backward_cuda(dx_rows, plan, dx_shared)
        dx_gold = dispatch_backward(dx_rows, plan, dx_shared)
        assert torch.equal(dx_cuda.view(torch.int32), dx_gold.view(torch.int32))
        dp_w = weights_backward(dp_s, plan)
        assert dp_w.shape == (tokens, GLM54_TOP_K) and torch.isfinite(dp_w).all()

        # Cross-check hand-accumulated dx_cuda (routed part) and dp_w against PyTorch FP64 autograd.
        x_ref = x.double().requires_grad_(True)
        w_ref = weights.double().requires_grad_(True)
        y_ref = torch.zeros((tokens, hidden), device="cuda", dtype=torch.float64)
        for t_idx in range(tokens):
            for s_idx in range(GLM54_TOP_K):
                e_id = int(ids[t_idx, s_idx].item())
                y_ref[t_idx] = y_ref[t_idx] + w_ref[t_idx, s_idx] * (
                    x_ref[t_idx] @ w_experts[e_id].double().t()
                )
        dx_routed_ref, dp_w_ref = torch.autograd.grad(y_ref, (x_ref, w_ref), dy.double())
        dx_routed_cuda = dispatch_backward_cuda(dx_rows, plan, None)
        torch.testing.assert_close(dx_routed_cuda, dx_routed_ref.float(), atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(dp_w, dp_w_ref.float(), atol=1e-4, rtol=1e-4)
        # Negative controls: zero and negated gradients must fail decisively.
        for actual, ref in ((dx_routed_cuda, dx_routed_ref), (dp_w, dp_w_ref)):
            for bad in (torch.zeros_like(actual), -actual):
                with pytest.raises(AssertionError):
                    torch.testing.assert_close(bad, ref.float(), atol=1e-4, rtol=1e-4)
    finally:
        torch.set_float32_matmul_precision(prev_matmul_prec)
        torch.backends.cuda.matmul.allow_tf32 = prev_allow_tf32

    # Two distinct visits with different routing tables keep independent plans & outputs.
    ids_v1 = _ids_k(tokens, GLM54_TOP_K, 909, num_experts)
    plan_v1 = build_plan_cuda(ids_v1, num_experts, top_k=GLM54_TOP_K)
    assert not torch.equal(plan_v1.inv, plan.inv)
    y_rows_v1 = torch.randn(tokens * GLM54_TOP_K, hidden, generator=g, device="cuda")
    assert torch.equal(
        combine_cuda(y_rows_v1, plan_v1, shared, res).view(torch.int16),
        combine(y_rows_v1, plan_v1, shared, res).view(torch.int16),
    )


@pytest.mark.skipif(not _ready() or not _plan_cuda_ready(), reason="moe_route_plan build")
@pytest.mark.parametrize("k", [1, 4, 8, 10, 64, 65])
def test_variable_topk_general_and_neg_zero(k):
    from rl_engine.kernels.ops.cuda.moe import build_plan_cuda, slot_sum_cuda

    ids = _ids_k(37, k, 500 + k)
    want = build_plan(ids, E, top_k=k)
    got = build_plan_cuda(ids, E, top_k=k)
    assert torch.equal(got.perm, want.perm) and torch.equal(got.inv, want.inv)
    assert torch.equal(got.expert_offsets, want.expert_offsets)
    assert torch.equal(got.token, want.perm // k)

    # -0.0 survives on slot-0 copy across all K (including K=1 and K=8).
    y = torch.full((37 * k, 128), -0.0, device="cuda", dtype=torch.float32)
    neg_zero = torch.full((37, 128), -0.0, device="cuda").view(torch.int32)
    for fn in (slot_sum, slot_sum_cuda):
        z = fn(y, got, out_dtype=torch.float32)
        assert torch.equal(z.view(torch.int32), neg_zero)

    # Distinct nonzero rows verify every slot in the runtime-K loop matches golden bit-for-bit.
    g = torch.Generator(device="cuda").manual_seed(700 + k)
    rows_bf = torch.randn((37 * k, 128), generator=g, device="cuda").bfloat16()
    shared_bf = torch.randn((37, 128), generator=g, device="cuda").bfloat16()
    res_bf = torch.randn((37, 128), generator=g, device="cuda").bfloat16()
    got_bf = slot_sum_cuda(rows_bf, got, shared_bf, res_bf, torch.bfloat16)
    ref_bf = slot_sum(rows_bf, want, shared_bf, res_bf, torch.bfloat16)
    assert torch.equal(got_bf.view(torch.int16), ref_bf.view(torch.int16))

    rows_f32 = torch.randn((37 * k, 128), generator=g, device="cuda", dtype=torch.float32)
    got_f32 = slot_sum_cuda(rows_f32, got, None, None, torch.float32)
    ref_f32 = slot_sum(rows_f32, want, None, None, torch.float32)
    assert torch.equal(got_f32.view(torch.int32), ref_f32.view(torch.int32))

    # Explicit top_k mismatch fails closed.
    bad_k = k + 1
    with pytest.raises(ValueError, match=f"\\[T, {bad_k}\\]"):
        build_plan(ids, E, top_k=bad_k)
    with pytest.raises(ValueError, match=f"\\[T, {bad_k}\\]"):
        build_plan_cuda(ids, E, top_k=bad_k)


@pytest.mark.skipif(not _ready() or not _plan_cuda_ready(), reason="moe_route_plan build")
def test_glm54_top8_real_sequence_length_4096_and_validation():
    """Verify GLM-5.4 top-8 at real sequence length (4,096 tokens, H=6,144) & fail-closed guards."""
    from rl_engine.kernels.ops.cuda.moe import build_plan_cuda, combine_cuda, dispatch_backward_cuda
    from rl_engine.kernels.ops.pytorch.moe.route_plan import GLM54_TOP_K

    tokens, hidden = 4096, 6144
    ids = _ids_k(tokens, GLM54_TOP_K, 4096)
    want_plan = build_plan(ids, E, top_k=GLM54_TOP_K)
    got_plan = build_plan_cuda(ids, E, top_k=GLM54_TOP_K)
    assert torch.equal(got_plan.perm, want_plan.perm)
    assert torch.equal(got_plan.inv, want_plan.inv)
    assert torch.equal(got_plan.expert_offsets, want_plan.expert_offsets)

    g = torch.Generator(device="cuda").manual_seed(4096)
    rows = torch.randn(tokens * GLM54_TOP_K, hidden, generator=g, device="cuda").bfloat16()
    shared = torch.randn(tokens, hidden, generator=g, device="cuda").bfloat16()
    res = torch.randn(tokens, hidden, generator=g, device="cuda").bfloat16()
    out_cuda = combine_cuda(rows, got_plan, shared, res)
    out_gold = combine(rows, want_plan, shared, res)
    assert torch.equal(out_cuda.view(torch.int16), out_gold.view(torch.int16))

    dx_cuda = dispatch_backward_cuda(rows, got_plan, shared)
    dx_gold = dispatch_backward(rows, want_plan, shared)
    assert torch.equal(dx_cuda.view(torch.int32), dx_gold.view(torch.int32))

    # Fail-closed validation on invalid K / shape.
    empty_k = torch.empty((4, 0), device="cuda", dtype=torch.int32)
    ids_1d = torch.zeros((4,), device="cuda", dtype=torch.int32)
    for bad in (empty_k, ids_1d):
        with pytest.raises(ValueError, match="\\[T, K\\]"):
            build_plan(bad, E)
        with pytest.raises(ValueError, match="\\[T, K\\]"):
            build_plan_cuda(bad, E)


@pytest.mark.skipif(not _ready() or not _plan_cuda_ready(), reason="moe_route_plan build")
def test_moe_slot_sum_rejects_nonempty_tokens_with_insufficient_rows():
    """Direct guard test: empty or truncated rows (< T * K) must raise RuntimeError."""
    import rl_engine._C as ext

    # Empty rows with T > 0
    rows_empty = torch.empty((0, 128), device="cuda", dtype=torch.float32)
    inv_k6 = torch.zeros((2, 6), device="cuda", dtype=torch.int64)
    out_2 = torch.empty((2, 128), device="cuda", dtype=torch.float32)
    with pytest.raises(RuntimeError, match=r"at least T \* K rows"):
        ext.moe_slot_sum(rows_empty, inv_k6, None, None, out_2)

    # Truncated rows (e.g. T * 6 rows paired with a K=8 plan) must also be rejected before launch
    rows_trunc = torch.zeros((4 * 6, 128), device="cuda", dtype=torch.bfloat16)
    inv_k8 = torch.zeros((4, 8), device="cuda", dtype=torch.int64)
    out_4 = torch.empty((4, 128), device="cuda", dtype=torch.bfloat16)
    with pytest.raises(RuntimeError, match=r"at least T \* K rows"):
        ext.moe_slot_sum(rows_trunc, inv_k8, None, None, out_4)


@pytest.mark.skipif(not _ready() or not _plan_cuda_ready(), reason="moe_route_plan build")
@pytest.mark.parametrize("row_dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("out_dtype", [torch.bfloat16, torch.float32])
def test_moe_slot_sum_zero_hidden_dim_early_return(row_dtype, out_dtype):
    """T > 0, H == 0 must early-return cleanly instead of launching with grid.y == 0."""
    from rl_engine.kernels.ops.cuda.moe import build_plan_cuda, slot_sum_cuda
    from rl_engine.kernels.ops.pytorch.moe.route_plan import GLM54_TOP_K

    tokens = 8
    ids = _ids_k(tokens, GLM54_TOP_K, 1403)
    plan = build_plan_cuda(ids, E, top_k=GLM54_TOP_K)
    rows = torch.empty((tokens * GLM54_TOP_K, 0), device="cuda", dtype=row_dtype)
    shared = torch.empty((tokens, 0), device="cuda", dtype=row_dtype)
    residual = torch.empty((tokens, 0), device="cuda", dtype=torch.bfloat16)

    for sh, res in ((None, None), (shared, residual)):
        got = slot_sum_cuda(rows, plan, sh, res, out_dtype)
        ref = slot_sum(rows, plan, sh, res, out_dtype)
        assert got.shape == (tokens, 0) and got.dtype == out_dtype
        assert torch.equal(got, ref)
    torch.cuda.synchronize()


@pytest.mark.skipif(
    not (_ready() and torch.cuda.device_count() >= 2),
    reason="requires CUDA rl_engine._C and >= 2 GPUs for cross-device validation",
)
def test_moe_slot_sum_rejects_cross_device_operands():
    """Every operand (rows, inv, shared, residual) must reside on out.device()."""
    import rl_engine._C as ext

    d0 = torch.device("cuda:0")
    d1 = torch.device("cuda:1")
    for tokens in (4, 0):
        rows0 = torch.zeros((tokens * 8, 64), device=d0, dtype=torch.bfloat16)
        inv0 = torch.zeros((tokens, 8), device=d0, dtype=torch.int64)
        shared0 = torch.zeros((tokens, 64), device=d0, dtype=torch.bfloat16)
        res0 = torch.zeros((tokens, 64), device=d0, dtype=torch.bfloat16)
        out0 = torch.empty((tokens, 64), device=d0, dtype=torch.bfloat16)

        with pytest.raises(RuntimeError, match="rows and out must reside on the same CUDA device"):
            ext.moe_slot_sum(rows0.to(d1), inv0, shared0, res0, out0)
        with pytest.raises(RuntimeError, match="inv and out must reside on the same CUDA device"):
            ext.moe_slot_sum(rows0, inv0.to(d1), shared0, res0, out0)
        with pytest.raises(
            RuntimeError, match="shared and out must reside on the same CUDA device"
        ):
            ext.moe_slot_sum(rows0, inv0, shared0.to(d1), res0, out0)
        with pytest.raises(
            RuntimeError, match="residual and out must reside on the same CUDA device"
        ):
            ext.moe_slot_sum(rows0, inv0, shared0, res0.to(d1), out0)
        with pytest.raises(RuntimeError, match="same CUDA device"):
            ext.moe_slot_sum(rows0, inv0, shared0, res0, out0.to(d1))
