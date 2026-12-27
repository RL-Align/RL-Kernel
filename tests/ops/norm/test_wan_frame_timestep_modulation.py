# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Tests for Streaming Wan per-frame timestep modulation (RFC #1354 row 04)."""

from __future__ import annotations

import pytest
import torch

from rl_engine.backends.cuda.norm import wan_frame_adaln as wfa
from rl_engine.backends.shared.triton.norm import wan_frame_adaln as wfa_triton
from rl_engine.reference.norm.wan_frame_adaln import (
    WAN_FREQ_DIM,
    wan_frame_adaln_modulate_reference_fp32,
    wan_frame_final_adaln_norm_reference_fp32,
    wan_frame_gated_residual_reference_fp32,
    wan_frame_timestep_condition_reference_fp32,
)

WS1_EW_BF16 = dict(atol=2.0e-2, rtol=1.6e-2)
WS1_EW_FP32 = dict(atol=1.0e-5, rtol=1.0e-5)
WS1_RED_BF16 = dict(atol=5.0e-2, rtol=2.0e-2)
WS1_RED_FP32 = dict(atol=1.0e-4, rtol=1.0e-4)


def _bits(t: torch.Tensor) -> torch.Tensor:
    return t.view(torch.int16 if t.dtype == torch.bfloat16 else torch.int32)


def _require_cuda() -> None:
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")


@pytest.mark.parametrize(("h", "f", "p"), [(1536, 3, 1560), (5120, 3, 64)])
@pytest.mark.parametrize("slot", [0, 1])
def test_frame_adaln_gated_residual_and_final_norm_vs_token_expansion(
    h: int, f: int, p: int, slot: int
) -> None:
    _require_cuda()
    gen = torch.Generator(device="cuda").manual_seed(h + f + p + slot)
    b, s = 2, f * p
    x0 = torch.randn((b, s, h), generator=gen, device="cuda", dtype=torch.bfloat16)
    tp0 = torch.randn((b, f, 6, h), generator=gen, device="cuda", dtype=torch.float32) * 0.25
    tbl0 = torch.randn((1, 6, h), generator=gen, device="cuda", dtype=torch.float32) * 0.25
    dy = torch.randn((b, s, h), generator=gen, device="cuda", dtype=torch.bfloat16)
    dg = torch.randn((b, f, h), generator=gen, device="cuda", dtype=torch.float32) * 0.25

    # Per-token expansion reference
    xr = x0.float().clone().requires_grad_(True)
    tpr = tp0.clone().requires_grad_(True)
    tblr = tbl0.clone().requires_grad_(True)
    yr, gr = wan_frame_adaln_modulate_reference_fp32(
        xr.bfloat16(), tpr, tblr, num_frames=f, slot=slot
    )
    # Build direct autograd graph in FP32 for exact reference gradients
    mod = tblr.unsqueeze(0) + tpr
    off = slot * 3
    y_ref = torch.nn.functional.layer_norm(xr, (h,), eps=1e-6) * (
        1.0 + mod[:, :, off + 1, :].repeat_interleave(p, dim=1)
    ) + mod[:, :, off, :].repeat_interleave(p, dim=1)
    g_ref = mod[:, :, off + 2, :]
    (y_ref * dy.float()).sum().add((g_ref * dg).sum()).backward()
    torch.testing.assert_close(yr, y_ref.detach(), **WS1_EW_FP32)
    torch.testing.assert_close(gr, g_ref.detach(), **WS1_EW_FP32)

    x = x0.clone().requires_grad_(True)
    tp = tp0.clone().requires_grad_(True)
    tbl = tbl0.clone().requires_grad_(True)
    y, g = wfa.wan_frame_adaln_modulate(x, tp, tbl, num_frames=f, slot=slot)
    torch.autograd.backward([y, g], [dy, dg])

    yf, gf = wfa.wan_frame_adaln_modulate(
        x0, tp0, tbl0, num_frames=f, slot=slot, out_dtype=torch.float32
    )
    dxf, _, _ = wfa_triton.frame_adaln_bwd(
        x0,
        tp0,
        tbl0,
        dy,
        num_frames=f,
        offset=off,
        eps=1e-6,
        need_mod=False,
        dx_dtype=torch.float32,
    )
    torch.testing.assert_close(yf, y_ref.detach(), **WS1_EW_FP32)
    torch.testing.assert_close(gf, g_ref.detach(), **WS1_EW_FP32)
    torch.testing.assert_close(dxf, xr.grad, **WS1_EW_FP32)
    assert torch.equal(_bits(y.detach()), _bits(yf.to(torch.bfloat16)))
    assert torch.equal(_bits(x.grad), _bits(dxf.to(torch.bfloat16)))
    scale = p**0.5
    torch.testing.assert_close(tp.grad / scale, tpr.grad / scale, **WS1_EW_FP32)
    torch.testing.assert_close(
        tbl.grad / (scale * (b * f) ** 0.5),
        tblr.grad / (scale * (b * f) ** 0.5),
        **WS1_EW_FP32,
    )

    # Single frame alone (F=1, S=P) vs inside chunk (F=3, S=3*P) is bitwise identical!
    f_idx = 1
    x1 = x0[:, f_idx * p : (f_idx + 1) * p].clone().requires_grad_(True)
    tp1 = tp0[:, f_idx : f_idx + 1].clone().requires_grad_(True)
    tbl1 = tbl0.clone().requires_grad_(True)
    y1, g1 = wfa.wan_frame_adaln_modulate(x1, tp1, tbl1, num_frames=1, slot=slot)
    torch.autograd.backward(
        [y1, g1], [dy[:, f_idx * p : (f_idx + 1) * p], dg[:, f_idx : f_idx + 1]]
    )
    assert torch.equal(_bits(y[:, f_idx * p : (f_idx + 1) * p].detach()), _bits(y1.detach()))
    assert torch.equal(_bits(g[:, f_idx : f_idx + 1].detach()), _bits(g1.detach()))
    assert torch.equal(_bits(x.grad[:, f_idx * p : (f_idx + 1) * p]), _bits(x1.grad))
    assert torch.equal(_bits(tp.grad[:, f_idx : f_idx + 1]), _bits(tp1.grad))


def test_clean_pass_timestep_zero_and_negative_control() -> None:
    _require_cuda()
    gen = torch.Generator(device="cuda").manual_seed(135404)
    b, f, p, h = 2, 3, 256, 1536
    w1 = torch.randn((h, WAN_FREQ_DIM), generator=gen, device="cuda", dtype=torch.bfloat16) * 0.05
    b1 = torch.randn((h,), generator=gen, device="cuda", dtype=torch.bfloat16) * 0.05
    w2 = torch.randn((h, h), generator=gen, device="cuda", dtype=torch.bfloat16) * 0.02
    b2 = torch.randn((h,), generator=gen, device="cuda", dtype=torch.bfloat16) * 0.05
    tp_w = torch.randn((6 * h, h), generator=gen, device="cuda", dtype=torch.bfloat16) * 0.02
    tp_b = torch.randn((6 * h,), generator=gen, device="cuda", dtype=torch.bfloat16) * 0.05

    ts_clean = torch.zeros((b, f), device="cuda", dtype=torch.float32)
    ts_last = torch.full((b, f), 250.0, device="cuda", dtype=torch.float32)

    temb_ref, tp_ref = wan_frame_timestep_condition_reference_fp32(
        ts_clean, w1, b1, w2, b2, tp_w, tp_b
    )
    temb_clean, tp_clean = wfa.wan_frame_timestep_condition(
        ts_clean, w1, b1, w2, b2, tp_w, tp_b, out_dtype=torch.float32
    )
    temb_last, tp_last = wfa.wan_frame_timestep_condition(
        ts_last, w1, b1, w2, b2, tp_w, tp_b, out_dtype=torch.float32
    )
    torch.testing.assert_close(temb_clean, temb_ref, **WS1_RED_BF16)
    torch.testing.assert_close(tp_clean, tp_ref, **WS1_RED_BF16)

    # Single frame (F=1) vs chunk (F=3) bitwise identical for timestep conditioning
    temb_1, tp_1 = wfa.wan_frame_timestep_condition(
        ts_clean[:, 1:2], w1, b1, w2, b2, tp_w, tp_b, out_dtype=torch.float32
    )
    assert torch.equal(_bits(temb_clean[:, 1:2]), _bits(temb_1))
    assert torch.equal(_bits(tp_clean[:, 1:2]), _bits(tp_1))

    # Full clean-pass chain: AdaLN -> gated residual -> final norm
    x = torch.randn((b, f * p, h), generator=gen, device="cuda", dtype=torch.bfloat16)
    res = torch.randn((b, f * p, h), generator=gen, device="cuda", dtype=torch.bfloat16)
    tbl = torch.randn((1, 6, h), generator=gen, device="cuda", dtype=torch.float32) * 0.25
    tbl_f = torch.randn((1, 2, h), generator=gen, device="cuda", dtype=torch.bfloat16) * 0.25

    y_clean, g_clean = wfa.wan_frame_adaln_modulate(x, tp_clean, tbl, num_frames=f)
    gr_clean = wfa.wan_frame_gated_residual(res, y_clean, g_clean, num_frames=f)
    fn_clean = wfa.wan_frame_final_adaln_norm(
        gr_clean, temb_clean.to(torch.bfloat16), tbl_f, num_frames=f
    )
    gr_ref = wan_frame_gated_residual_reference_fp32(res, y_clean, g_clean, num_frames=f)
    fn_ref = wan_frame_final_adaln_norm_reference_fp32(
        gr_clean, temb_clean.to(torch.bfloat16), tbl_f, num_frames=f
    )
    torch.testing.assert_close(gr_clean.float(), gr_ref, **WS1_EW_BF16)
    torch.testing.assert_close(fn_clean.float(), fn_ref, **WS1_EW_BF16)

    # Negative control: clean pass using last denoising timestep (250.0) fails >> 10x limit.
    y_wrong, g_wrong = wfa.wan_frame_adaln_modulate(x, tp_last, tbl, num_frames=f)
    with pytest.raises(AssertionError):
        torch.testing.assert_close(y_wrong.float(), y_clean.float(), **WS1_EW_BF16)
    assert (y_wrong.float() - y_clean.float()).abs().max().item() >= 10.0 * WS1_EW_BF16["atol"]
    assert not torch.equal(_bits(g_wrong), _bits(g_clean))


def test_distinct_timesteps_per_frame_catches_wrong_frame_index() -> None:
    """Every frame in a chunk carries a distinct timestep so frame-index bugs fail."""
    _require_cuda()
    gen = torch.Generator(device="cuda").manual_seed(135405)
    b, f, p, h = 2, 3, 256, 1536
    w1 = torch.randn((h, WAN_FREQ_DIM), generator=gen, device="cuda", dtype=torch.bfloat16) * 0.05
    b1 = torch.randn((h,), generator=gen, device="cuda", dtype=torch.bfloat16) * 0.05
    w2 = torch.randn((h, h), generator=gen, device="cuda", dtype=torch.bfloat16) * 0.02
    b2 = torch.randn((h,), generator=gen, device="cuda", dtype=torch.bfloat16) * 0.05
    tp_w = torch.randn((6 * h, h), generator=gen, device="cuda", dtype=torch.bfloat16) * 0.02
    tp_b = torch.randn((6 * h,), generator=gen, device="cuda", dtype=torch.bfloat16) * 0.05

    ts_distinct = torch.tensor(
        [[0.0, 250.0, 750.0], [100.0, 500.0, 950.0]], device="cuda", dtype=torch.float32
    )
    temb_ref, tp_ref = wan_frame_timestep_condition_reference_fp32(
        ts_distinct, w1, b1, w2, b2, tp_w, tp_b
    )
    temb_got, tp_got = wfa.wan_frame_timestep_condition(
        ts_distinct, w1, b1, w2, b2, tp_w, tp_b, out_dtype=torch.float32
    )
    torch.testing.assert_close(temb_got, temb_ref, **WS1_RED_BF16)
    torch.testing.assert_close(tp_got, tp_ref, **WS1_RED_BF16)

    x = torch.randn((b, f * p, h), generator=gen, device="cuda", dtype=torch.bfloat16)
    res = torch.randn((b, f * p, h), generator=gen, device="cuda", dtype=torch.bfloat16)
    tbl = torch.randn((1, 6, h), generator=gen, device="cuda", dtype=torch.float32) * 0.25
    tbl_f = torch.randn((1, 2, h), generator=gen, device="cuda", dtype=torch.bfloat16) * 0.25

    y_ref, g_ref = wan_frame_adaln_modulate_reference_fp32(x, tp_got, tbl, num_frames=f)
    y_got, g_got = wfa.wan_frame_adaln_modulate(x, tp_got, tbl, num_frames=f)
    gr_got = wfa.wan_frame_gated_residual(res, y_got, g_got, num_frames=f)
    fn_got = wfa.wan_frame_final_adaln_norm(
        gr_got, temb_got.to(torch.bfloat16), tbl_f, num_frames=f
    )
    torch.testing.assert_close(y_got.float(), y_ref, **WS1_EW_BF16)
    torch.testing.assert_close(g_got, g_ref, **WS1_EW_FP32)
    torch.testing.assert_close(
        gr_got.float(),
        wan_frame_gated_residual_reference_fp32(res, y_got, g_got, num_frames=f),
        **WS1_EW_BF16,
    )
    torch.testing.assert_close(
        fn_got.float(),
        wan_frame_final_adaln_norm_reference_fp32(
            gr_got, temb_got.to(torch.bfloat16), tbl_f, num_frames=f
        ),
        **WS1_EW_BF16,
    )

    # Swapping frame indices (0 <-> 2) must fail clearly against unswapped reference.
    tp_swapped = tp_got[:, [2, 1, 0]].contiguous()
    y_swapped, _ = wfa.wan_frame_adaln_modulate(x, tp_swapped, tbl, num_frames=f)
    with pytest.raises(AssertionError):
        torch.testing.assert_close(y_swapped.float(), y_ref, **WS1_EW_BF16)


def test_frame_timestep_condition_matches_row04_bitwise_and_has_autograd() -> None:
    _require_cuda()
    from rl_engine.backends.cuda.wan.timestep_condition import WanTimestepConditionCudaOp
    from rl_engine.reference.wan.timestep_condition import wan_timestep_sinusoid_diffusers_fp32

    gen = torch.Generator(device="cuda").manual_seed(135406)
    b, f, h = 2, 3, 1536
    w1_0 = torch.randn((h, WAN_FREQ_DIM), generator=gen, device="cuda", dtype=torch.bfloat16) * 0.05
    b1_0 = torch.randn((h,), generator=gen, device="cuda", dtype=torch.bfloat16) * 0.05
    w2_0 = torch.randn((h, h), generator=gen, device="cuda", dtype=torch.bfloat16) * 0.02
    b2_0 = torch.randn((h,), generator=gen, device="cuda", dtype=torch.bfloat16) * 0.05
    tp_w_0 = torch.randn((6 * h, h), generator=gen, device="cuda", dtype=torch.bfloat16) * 0.02
    tp_b_0 = torch.randn((6 * h,), generator=gen, device="cuda", dtype=torch.bfloat16) * 0.05
    ts = torch.tensor(
        [[0.0, 250.0, 750.0], [100.0, 500.0, 950.0]], device="cuda", dtype=torch.float32
    )

    # Bitwise match against merged row 04 WanTimestepConditionCudaOp on flattened timesteps.
    base_op = WanTimestepConditionCudaOp()
    temb_b, tp_b = base_op(ts.reshape(-1), w1_0, b1_0, w2_0, b2_0, tp_w_0, tp_b_0)
    temb_f, tp_f = wfa.wan_frame_timestep_condition(ts, w1_0, b1_0, w2_0, b2_0, tp_w_0, tp_b_0)
    assert torch.equal(_bits(temb_f), _bits(temb_b.view(b, f, h)))
    assert torch.equal(_bits(tp_f), _bits(tp_b.view(b, f, 6, h)))

    # Full autograd through all weights/biases matches FP32 reference with Diffusers cast contract.
    d_temb = torch.randn((b, f, h), generator=gen, device="cuda", dtype=torch.bfloat16)
    d_tp = torch.randn((b, f, 6, h), generator=gen, device="cuda", dtype=torch.bfloat16)
    params = [p.clone().requires_grad_(True) for p in (w1_0, b1_0, w2_0, b2_0, tp_w_0, tp_b_0)]
    temb_g, tp_g = wfa.wan_frame_timestep_condition(ts, *params)
    torch.autograd.backward([temb_g, tp_g], [d_temb, d_tp])
    for p in params:
        assert p.grad is not None and torch.isfinite(p.grad).all()

    prev = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        refs = [p.detach().float().requires_grad_(True) for p in params]
        sinus = wan_timestep_sinusoid_diffusers_fp32(ts.reshape(-1)).to(w1_0.dtype).float()
        h1 = torch.nn.functional.silu(torch.nn.functional.linear(sinus, refs[0], refs[1]))
        temb_r = torch.nn.functional.linear(h1, refs[2], refs[3])
        tp_r = torch.nn.functional.linear(torch.nn.functional.silu(temb_r), refs[4], refs[5])
        (temb_r.view(b, f, h) * d_temb.float()).sum().add(
            (tp_r.view(b, f, 6, h) * d_tp.float()).sum()
        ).backward()
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev

    for p, r in zip(params, refs, strict=True):
        s = float(r.grad.pow(2).mean().sqrt().item())
        torch.testing.assert_close(p.grad.float() / s, r.grad / s, **WS1_RED_BF16)


def test_frame_gated_residual_gradients_and_single_frame_invariance() -> None:
    _require_cuda()
    gen = torch.Generator(device="cuda").manual_seed(135407)
    b, f, p, h = 2, 3, 300, 1536
    s = f * p
    res0 = torch.randn((b, s, h), generator=gen, device="cuda", dtype=torch.bfloat16)
    br0 = torch.randn((b, s, h), generator=gen, device="cuda", dtype=torch.bfloat16)
    g0 = torch.randn((b, f, h), generator=gen, device="cuda", dtype=torch.float32) * 0.7 + 0.3
    dy = torch.randn((b, s, h), generator=gen, device="cuda", dtype=torch.bfloat16)

    res_r = res0.float().clone().requires_grad_(True)
    br_r = br0.float().clone().requires_grad_(True)
    g_r = g0.clone().requires_grad_(True)
    out_r = res_r + br_r * g_r.repeat_interleave(p, dim=1)
    out_r.backward(dy.float())

    res = res0.clone().requires_grad_(True)
    br = br0.clone().requires_grad_(True)
    g = g0.clone().requires_grad_(True)
    out = wfa.wan_frame_gated_residual(res, br, g, num_frames=f)
    out.backward(dy)

    torch.testing.assert_close(out.float(), out_r.detach(), **WS1_EW_BF16)
    torch.testing.assert_close(res.grad.float(), res_r.grad, **WS1_EW_FP32)
    torch.testing.assert_close(br.grad.float(), br_r.grad, **WS1_EW_BF16)
    scale = p**0.5
    torch.testing.assert_close(g.grad / scale, g_r.grad / scale, **WS1_EW_FP32)

    # F=1 vs F=3 bitwise equality on output and gradients.
    f_idx = 2
    res1 = res0[:, f_idx * p : (f_idx + 1) * p].clone().requires_grad_(True)
    br1 = br0[:, f_idx * p : (f_idx + 1) * p].clone().requires_grad_(True)
    g1 = g0[:, f_idx : f_idx + 1].clone().requires_grad_(True)
    out1 = wfa.wan_frame_gated_residual(res1, br1, g1, num_frames=1)
    out1.backward(dy[:, f_idx * p : (f_idx + 1) * p])
    assert torch.equal(_bits(out[:, f_idx * p : (f_idx + 1) * p].detach()), _bits(out1.detach()))
    assert torch.equal(_bits(br.grad[:, f_idx * p : (f_idx + 1) * p]), _bits(br1.grad))
    assert torch.equal(_bits(g.grad[:, f_idx : f_idx + 1]), _bits(g1.grad))


def test_frame_final_adaln_norm_gradients_and_bf16_one_plus_scale() -> None:
    _require_cuda()
    gen = torch.Generator(device="cuda").manual_seed(135408)
    b, f, p, h = 2, 3, 300, 1536
    s = f * p
    x0 = torch.randn((b, s, h), generator=gen, device="cuda", dtype=torch.bfloat16)
    t0 = torch.randn((b, f, h), generator=gen, device="cuda", dtype=torch.bfloat16) * 0.25
    tbl0 = torch.randn((1, 2, h), generator=gen, device="cuda", dtype=torch.bfloat16) * 0.25
    # Choose a scale around 2^-8 so (1 + scale_bf16) differs from (1 + scale_fp32).
    tbl0[0, 1, :64] = 2.0**-8 * 1.5
    t0[:, :, :64] = 0.0
    dy = torch.randn((b, s, h), generator=gen, device="cuda", dtype=torch.bfloat16)

    # Pre-rounding FP32 output must match BF16 (1 + scale), NOT FP32 (1 + scale).
    y_f32 = wfa.wan_frame_final_adaln_norm(x0, t0, tbl0, num_frames=f, out_dtype=torch.float32)
    y_ref_bf16_sc = wan_frame_final_adaln_norm_reference_fp32(x0, t0, tbl0, num_frames=f)
    torch.testing.assert_close(y_f32, y_ref_bf16_sc, **WS1_EW_FP32)

    mod_f = tbl0.float().unsqueeze(0) + t0.float().unsqueeze(2)
    mod_b = mod_f.to(torch.bfloat16)
    norm_r = torch.nn.functional.layer_norm(x0.float(), (h,), eps=1e-6)
    y_wrong_fp32_sc = norm_r * (1.0 + mod_b[:, :, 1, :].float()).repeat_interleave(
        p, dim=1
    ) + mod_b[:, :, 0, :].float().repeat_interleave(p, dim=1)
    with pytest.raises(AssertionError):
        torch.testing.assert_close(y_f32, y_wrong_fp32_sc, **WS1_EW_FP32)

    # Gradients for x, temb, and scale_shift_table vs FP32 autograd reference.
    xr = x0.float().clone().requires_grad_(True)
    tr = t0.float().clone().requires_grad_(True)
    tblr = tbl0.float().clone().requires_grad_(True)
    sh_r = (tblr[:, 0, :].unsqueeze(0) + tr).repeat_interleave(p, dim=1)
    sc_r = (tblr[:, 1, :].unsqueeze(0) + tr).repeat_interleave(p, dim=1)
    yr = torch.nn.functional.layer_norm(xr, (h,), eps=1e-6) * (1.0 + sc_r) + sh_r
    yr.backward(dy.float())

    x = x0.clone().requires_grad_(True)
    t = t0.clone().requires_grad_(True)
    tbl = tbl0.clone().requires_grad_(True)
    y = wfa.wan_frame_final_adaln_norm(x, t, tbl, num_frames=f)
    y.backward(dy)

    assert torch.equal(_bits(y.detach()), _bits(y_f32.to(torch.bfloat16)))
    torch.testing.assert_close(x.grad.float(), xr.grad, **WS1_EW_BF16)
    scale_t = p**0.5
    torch.testing.assert_close(t.grad.float() / scale_t, tr.grad / scale_t, **WS1_EW_BF16)
    scale_tbl = scale_t * (b * f) ** 0.5
    torch.testing.assert_close(tbl.grad.float() / scale_tbl, tblr.grad / scale_tbl, **WS1_EW_BF16)

    # Ensure shift and scale table gradients are distinct so swapping fails.
    assert not torch.allclose(tblr.grad[0, 0], tblr.grad[0, 1])

    # F=1 vs F=3 bitwise equality on output and gradients.
    f_idx = 1
    x1 = x0[:, f_idx * p : (f_idx + 1) * p].clone().requires_grad_(True)
    t1 = t0[:, f_idx : f_idx + 1].clone().requires_grad_(True)
    tbl1 = tbl0.clone().requires_grad_(True)
    y1 = wfa.wan_frame_final_adaln_norm(x1, t1, tbl1, num_frames=1)
    y1.backward(dy[:, f_idx * p : (f_idx + 1) * p])
    assert torch.equal(_bits(y[:, f_idx * p : (f_idx + 1) * p].detach()), _bits(y1.detach()))
    assert torch.equal(_bits(x.grad[:, f_idx * p : (f_idx + 1) * p]), _bits(x1.grad))
    assert torch.equal(_bits(t.grad[:, f_idx : f_idx + 1]), _bits(t1.grad))


@pytest.mark.parametrize("h", [1536, 3072, 5120])
def test_single_frame_matches_row11_bitwise(h: int) -> None:
    _require_cuda()
    from rl_engine.backends.cuda.norm.wan_adaln_gate import (
        wan_adaln_modulate,
        wan_final_adaln_norm,
        wan_gated_residual,
    )

    gen = torch.Generator(device="cuda").manual_seed(135409 + h)
    b, s = 2, 128
    x = torch.randn((b, s, h), generator=gen, device="cuda", dtype=torch.bfloat16)
    res = torch.randn((b, s, h), generator=gen, device="cuda", dtype=torch.bfloat16)
    tp = torch.randn((b, 6, h), generator=gen, device="cuda", dtype=torch.float32) * 0.25
    tbl = torch.randn((1, 6, h), generator=gen, device="cuda", dtype=torch.float32) * 0.25
    temb = torch.randn((b, h), generator=gen, device="cuda", dtype=torch.bfloat16) * 0.25
    tbl_f = torch.randn((1, 2, h), generator=gen, device="cuda", dtype=torch.bfloat16) * 0.25

    y_f, g_f = wfa.wan_frame_adaln_modulate(x, tp.unsqueeze(1), tbl, num_frames=1, slot=0)
    y_11, g_11 = wan_adaln_modulate(x, tp, tbl, slot=0)
    assert torch.equal(_bits(y_f), _bits(y_11))
    assert torch.equal(_bits(g_f), _bits(g_11))

    gr_f = wfa.wan_frame_gated_residual(res, y_f, g_f, num_frames=1)
    gr_11 = wan_gated_residual(res, y_11, g_11)
    assert torch.equal(_bits(gr_f), _bits(gr_11))

    fn_f = wfa.wan_frame_final_adaln_norm(gr_f, temb.unsqueeze(1), tbl_f, num_frames=1)
    fn_11 = wan_final_adaln_norm(gr_11, temb, tbl_f)
    assert torch.equal(_bits(fn_f), _bits(fn_11))
