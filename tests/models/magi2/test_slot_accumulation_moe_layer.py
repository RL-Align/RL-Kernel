# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Tests for MAGI-2 slot accumulation and full MoE layer (RFC #1114 row 16)."""

from __future__ import annotations

import pytest
import torch

from rl_engine.kernels.ops.pytorch.router.magi2_moe_router import (
    build_route_plan,
    route_topk,
)
from rl_engine.models.magi2.slot_accumulation_moe_layer import (
    magi2_core_mh_moe_with_fixed_routes,
    magi2_moe_layer,
    magi2_slot_accumulate,
    magi2_slot_accumulate_reference,
)
from rl_engine.reference.model_specific.magi2.modal_dense_swiglu7 import (
    swiglu7_reference_fp32,
)
from rl_engine.reference.model_specific.magi2.routed_expert_swiglu7 import (
    routed_expert_swiglu7_reference_fp32,
)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_slot_accumulate_fwd_bwd_and_determinism() -> None:
    device = torch.device("cuda:0")
    gen = torch.Generator(device="cpu").manual_seed(20261228)
    heads, seq_len, experts, top_k, d_head = 3, 17, 8, 6, 64

    logits = torch.randn((heads, seq_len, experts), generator=gen, dtype=torch.float32).to(device)
    bias = (torch.randn((heads, experts), generator=gen, dtype=torch.float32) * 0.2).to(device)
    weights, ids = route_topk(logits, bias, top_k=top_k, route_scale=4.9, route_norm=True)
    plan = build_route_plan(ids, weights, experts)

    expert_out = (torch.randn((plan.rows, d_head), generator=gen, dtype=torch.bfloat16) * 0.5).to(
        device
    )
    grad_out = (torch.randn((seq_len, heads, d_head), generator=gen, dtype=torch.float32) * 0.5).to(
        device
    )

    eo = expert_out.clone().requires_grad_(True)
    w = weights.clone().requires_grad_(True)
    out = magi2_slot_accumulate(eo, plan, w, out_dtype=torch.float32)
    out.backward(grad_out)

    # Bitwise repeatability.
    out2 = magi2_slot_accumulate(expert_out, plan, weights, out_dtype=torch.float32)
    assert torch.equal(out.detach(), out2.detach())

    # Independent FP64 reference.
    eo_ref = expert_out.double().detach().requires_grad_(True)
    w_ref = weights.double().detach().requires_grad_(True)
    ref_out = magi2_slot_accumulate_reference(
        eo_ref, plan, w_ref, accum_dtype=torch.float64, out_dtype=torch.float64
    )
    ref_out.backward(grad_out.double())

    torch.testing.assert_close(out, ref_out.float(), atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(eo.grad.float(), eo_ref.grad.float(), atol=5e-3, rtol=5e-3)
    torch.testing.assert_close(w.grad, w_ref.grad.float(), atol=1e-4, rtol=1e-4)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_slot_accumulation_order_is_detectable() -> None:
    device = torch.device("cuda:0")
    heads, seq_len, experts, top_k, d_head = 1, 2, 6, 6, 16
    ids = (
        torch.arange(top_k, device=device, dtype=torch.int32)
        .view(1, 1, top_k)
        .expand(heads, seq_len, top_k)
    )
    weights = torch.ones((heads, seq_len, top_k), device=device, dtype=torch.float32)
    plan = build_route_plan(ids, weights, experts)

    # Large cancelling pair plus small value: ((1e8 + (-1e8)) + 1.0) != ((1e8 + 1.0) + (-1e8))
    vals = torch.tensor([1e8, -1e8, 1.0, 1e-2, 0.0, 0.0], device=device, dtype=torch.float32)
    expert_out = torch.zeros((plan.rows, d_head), device=device, dtype=torch.float32)
    inv = plan.inv.view(heads, seq_len, top_k)
    for k in range(top_k):
        expert_out[inv[:, :, k].reshape(-1)] = vals[k]

    canonical_kernel = magi2_slot_accumulate(expert_out, plan, weights, out_dtype=torch.float32)
    canonical_ref = magi2_slot_accumulate_reference(
        expert_out, plan, weights, slot_order=[0, 1, 2, 3, 4, 5], accum_dtype=torch.float32
    )
    reordered_ref = magi2_slot_accumulate_reference(
        expert_out, plan, weights, slot_order=[0, 2, 1, 3, 4, 5], accum_dtype=torch.float32
    )
    assert torch.equal(canonical_kernel, canonical_ref)
    assert not torch.equal(canonical_kernel, reordered_ref)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_fixed_route_core_moe_and_full_moe_layer_vs_fp32_reference() -> None:
    device = torch.device("cuda:0")
    gen = torch.Generator(device="cpu").manual_seed(16016)
    seq_len, hidden, mid = 12, 64, 64
    num_m, num_heads, num_experts, top_k = 3, 2, 8, 6
    d_head = mid // num_heads
    e_inter = 32
    s_inter, m_inter = 32, 16
    total_e = num_heads * num_experts

    x = (torch.randn((seq_len, hidden), generator=gen, dtype=torch.bfloat16) * 0.4).to(device)
    modality_ids = torch.tensor([0, 1, 2, 0, 1, 2, 0, 0, 1, 2, 1, 0], device=device)
    pre_norm_w = (torch.randn((num_m, hidden), generator=gen, dtype=torch.float32) * 0.1).to(device)
    split_w = (torch.randn((mid, hidden), generator=gen, dtype=torch.bfloat16) * 0.1).to(device)
    merge_w = (torch.randn((hidden, mid), generator=gen, dtype=torch.bfloat16) * 0.1).to(device)
    gate = (torch.randn((total_e, d_head), generator=gen, dtype=torch.float32) * 0.2).to(device)
    bias = (torch.randn((total_e,), generator=gen, dtype=torch.float32) * 0.1).to(device)
    w_gate = (
        torch.randn((total_e, d_head, e_inter), generator=gen, dtype=torch.bfloat16) * 0.1
    ).to(device)
    w_up = (torch.randn((total_e, d_head, e_inter), generator=gen, dtype=torch.bfloat16) * 0.1).to(
        device
    )
    w_down = (
        torch.randn((total_e, e_inter, d_head), generator=gen, dtype=torch.bfloat16) * 0.1
    ).to(device)
    sh_fc1 = (torch.randn((2 * s_inter, hidden), generator=gen, dtype=torch.bfloat16) * 0.1).to(
        device
    )
    sh_fc2 = (torch.randn((hidden, s_inter), generator=gen, dtype=torch.bfloat16) * 0.1).to(device)
    msh_fc1 = (
        torch.randn((num_m, 2 * m_inter, hidden), generator=gen, dtype=torch.bfloat16) * 0.1
    ).to(device)
    msh_fc2 = (torch.randn((num_m, hidden, m_inter), generator=gen, dtype=torch.bfloat16) * 0.1).to(
        device
    )
    grad_out = (torch.randn((seq_len, hidden), generator=gen, dtype=torch.bfloat16) * 0.4).to(
        device
    )

    # Full dynamic-routing MultiHeadMoELayer forward + backward.
    params = [
        x.clone().requires_grad_(True),
        pre_norm_w.clone().requires_grad_(True),
        split_w.clone().requires_grad_(True),
        merge_w.clone().requires_grad_(True),
        gate.clone().requires_grad_(True),
        w_gate.clone().requires_grad_(True),
        w_up.clone().requires_grad_(True),
        w_down.clone().requires_grad_(True),
        sh_fc1.clone().requires_grad_(True),
        sh_fc2.clone().requires_grad_(True),
        msh_fc1.clone().requires_grad_(True),
        msh_fc2.clone().requires_grad_(True),
    ]
    res = magi2_moe_layer(
        params[0],
        modality_ids,
        params[1],
        params[2],
        params[3],
        params[4],
        bias,
        params[5],
        params[6],
        params[7],
        params[8],
        params[9],
        params[10],
        params[11],
        num_heads=num_heads,
        num_experts=num_experts,
        top_k=top_k,
        route_scale=4.9,
        route_norm=True,
        router_use_triton=True,
        out_dtype=torch.bfloat16,
    )
    res.out.backward(grad_out)

    # Bitwise repeatability of full dynamic layer.
    res_repeat = magi2_moe_layer(
        x,
        modality_ids,
        pre_norm_w,
        split_w,
        merge_w,
        gate,
        bias,
        w_gate,
        w_up,
        w_down,
        sh_fc1,
        sh_fc2,
        msh_fc1,
        msh_fc2,
        num_heads=num_heads,
        num_experts=num_experts,
        top_k=top_k,
        route_scale=4.9,
        route_norm=True,
        router_use_triton=True,
        out_dtype=torch.bfloat16,
    )
    assert torch.equal(res.ids, res_repeat.ids)
    assert torch.equal(res.weights.detach(), res_repeat.weights.detach())
    assert torch.equal(res.out.detach(), res_repeat.out.detach())

    # Every parameter must receive a finite gradient.
    for idx, p in enumerate(params):
        assert p.grad is not None, f"param {idx} missing gradient"
        assert torch.isfinite(p.grad).all(), f"param {idx} has non-finite gradient"

    # Independent FP32 reference for the complete layer.
    x_r = x.float().detach().requires_grad_(True)
    pn_r = pre_norm_w.float().detach().requires_grad_(True)
    sp_r = split_w.float().detach().requires_grad_(True)
    mg_r = merge_w.float().detach().requires_grad_(True)
    sh1_r = sh_fc1.float().detach().requires_grad_(True)
    sh2_r = sh_fc2.float().detach().requires_grad_(True)
    msh1_r = msh_fc1.float().detach().requires_grad_(True)
    msh2_r = msh_fc2.float().detach().requires_grad_(True)

    # Per-modality RMSNorm(w+1).
    rstd = torch.rsqrt((x_r * x_r).mean(dim=-1, keepdim=True) + 1e-6)
    norm_r = x_r * rstd * (pn_r[modality_ids] + 1.0)
    moe_in_r = norm_r @ sp_r.t()
    moe_in_heads = moe_in_r.view(seq_len, num_heads, d_head)

    # Routed branch with the exact same router IDs; BF16 rounding of norm_out/moe_in
    # introduces ~1e-3 drift vs pure FP32 norm_r/moe_in_r.
    g3 = gate.view(num_heads, num_experts, d_head).float()
    ref_logits = torch.einsum("shd,hed->hse", moe_in_heads.detach(), g3)
    ref_w, ref_ids = route_topk(
        ref_logits, bias.view(num_heads, num_experts), top_k=top_k, route_scale=4.9, route_norm=True
    )
    assert torch.equal(res.ids, ref_ids)
    torch.testing.assert_close(res.weights.detach(), ref_w, atol=5e-3, rtol=5e-3)

    # Verify fixed-route core helper directly vs Row 15 reference.
    fixed_out = magi2_core_mh_moe_with_fixed_routes(
        moe_in_heads.to(torch.bfloat16).detach(),
        res.route_plan,
        res.weights.detach(),
        w_gate,
        w_up,
        w_down,
        out_dtype=torch.float32,
    )
    # Build sorted input on CPU/GPU reference.
    perm_head = res.route_plan.perm // (seq_len * top_k)
    x_sorted_ref = moe_in_heads[res.route_plan.gather_ids.long(), perm_head].to(torch.bfloat16)
    eo_ref = routed_expert_swiglu7_reference_fp32(
        x_sorted_ref, res.route_plan.expert_offsets, w_gate, w_up, w_down
    )
    core_ref = magi2_slot_accumulate_reference(
        eo_ref, res.route_plan, ref_w, accum_dtype=torch.float32, out_dtype=torch.float32
    )
    torch.testing.assert_close(fixed_out, core_ref, atol=2e-2, rtol=2e-2)

    moe_out_r = core_ref.view(seq_len, mid) @ mg_r.t()
    x1_r = norm_r @ sh1_r.t()
    x2_r = torch.stack([norm_r[i] @ msh1_r[modality_ids[i]].t() for i in range(seq_len)], dim=0)
    x_act_r = swiglu7_reference_fp32(torch.cat([x1_r, x2_r], dim=-1))
    a1_r, a2_r = x_act_r.split([s_inter, m_inter], dim=-1)
    sh1_out = a1_r @ sh2_r.t()
    sh2_out = torch.stack([a2_r[i] @ msh2_r[modality_ids[i]].t() for i in range(seq_len)], dim=0)
    layer_ref = moe_out_r + sh1_out + sh2_out
    torch.testing.assert_close(res.out.float(), layer_ref, atol=5e-2, rtol=5e-2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_moe_wrapper_components_accuracy_and_backward() -> None:
    """Explicitly check split_linear, merge_linear, shared & modal shared experts vs FP32."""
    from rl_engine.backends.cuda.model_specific.magi2.modal_dense_swiglu7 import (
        _DetLinearNoBiasFn,
        magi2_swiglu7,
    )
    from rl_engine.models.magi2.slot_accumulation_moe_layer import _modal_linear_no_bias

    device = torch.device("cuda:0")
    gen = torch.Generator(device="cpu").manual_seed(16099)
    seq_len, hidden, mid, s_inter, m_inter, num_m = 10, 64, 64, 32, 16, 3

    x = (torch.randn((seq_len, hidden), generator=gen, dtype=torch.bfloat16) * 0.4).to(device)
    mids = torch.tensor([0, 1, 2, 0, 2, 1, 0, 1, 2, 0], device=device)
    w_split = (torch.randn((mid, hidden), generator=gen, dtype=torch.bfloat16) * 0.1).to(device)
    w_merge = (torch.randn((hidden, mid), generator=gen, dtype=torch.bfloat16) * 0.1).to(device)
    sh1 = (torch.randn((2 * s_inter, hidden), generator=gen, dtype=torch.bfloat16) * 0.1).to(device)
    sh2 = (torch.randn((hidden, s_inter), generator=gen, dtype=torch.bfloat16) * 0.1).to(device)
    msh1 = (
        torch.randn((num_m, 2 * m_inter, hidden), generator=gen, dtype=torch.bfloat16) * 0.1
    ).to(device)
    msh2 = (torch.randn((num_m, hidden, m_inter), generator=gen, dtype=torch.bfloat16) * 0.1).to(
        device
    )
    go = (torch.randn((seq_len, hidden), generator=gen, dtype=torch.bfloat16) * 0.4).to(device)

    # 1. split_linear & merge_linear
    xs = x.clone().requires_grad_(True)
    ws = w_split.clone().requires_grad_(True)
    wm = w_merge.clone().requires_grad_(True)
    y_sm = _DetLinearNoBiasFn.apply(
        _DetLinearNoBiasFn.apply(xs, ws, torch.bfloat16), wm, torch.bfloat16
    )
    y_sm.backward(go)

    xs_r = x.float().detach().requires_grad_(True)
    ws_r = w_split.float().detach().requires_grad_(True)
    wm_r = w_merge.float().detach().requires_grad_(True)
    y_sm_r = (xs_r @ ws_r.t()) @ wm_r.t()
    y_sm_r.backward(go.float())
    torch.testing.assert_close(y_sm.float(), y_sm_r, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(xs.grad.float(), xs_r.grad, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(ws.grad.float(), ws_r.grad, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(wm.grad.float(), wm_r.grad, atol=2e-2, rtol=2e-2)

    # 2. shared_expert & modality_specific_shared_expert
    xe = x.clone().requires_grad_(True)
    s1 = sh1.clone().requires_grad_(True)
    s2 = sh2.clone().requires_grad_(True)
    ms1 = msh1.clone().requires_grad_(True)
    ms2 = msh2.clone().requires_grad_(True)
    a1 = magi2_swiglu7(_DetLinearNoBiasFn.apply(xe, s1, torch.bfloat16), out_dtype=torch.bfloat16)
    a2 = magi2_swiglu7(
        _modal_linear_no_bias(xe, mids, ms1, out_dtype=torch.bfloat16), out_dtype=torch.bfloat16
    )
    y_sh = _DetLinearNoBiasFn.apply(a1, s2, torch.bfloat16) + _modal_linear_no_bias(
        a2, mids, ms2, out_dtype=torch.bfloat16
    )
    y_sh.backward(go)

    xe_r = x.float().detach().requires_grad_(True)
    s1_r = sh1.float().detach().requires_grad_(True)
    s2_r = sh2.float().detach().requires_grad_(True)
    ms1_r = msh1.float().detach().requires_grad_(True)
    ms2_r = msh2.float().detach().requires_grad_(True)
    a1_r = swiglu7_reference_fp32(xe_r @ s1_r.t())
    a2_r = swiglu7_reference_fp32(
        torch.stack([xe_r[i] @ ms1_r[mids[i]].t() for i in range(seq_len)])
    )
    y_sh_r = (a1_r @ s2_r.t()) + torch.stack([a2_r[i] @ ms2_r[mids[i]].t() for i in range(seq_len)])
    y_sh_r.backward(go.float())
    torch.testing.assert_close(y_sh.float(), y_sh_r, atol=3e-2, rtol=3e-2)
    torch.testing.assert_close(xe.grad.float(), xe_r.grad, atol=3e-2, rtol=3e-2)
    torch.testing.assert_close(s1.grad.float(), s1_r.grad, atol=3e-2, rtol=3e-2)
    torch.testing.assert_close(s2.grad.float(), s2_r.grad, atol=3e-2, rtol=3e-2)
    torch.testing.assert_close(ms1.grad.float(), ms1_r.grad, atol=3e-2, rtol=3e-2)
    torch.testing.assert_close(ms2.grad.float(), ms2_r.grad, atol=3e-2, rtol=3e-2)
