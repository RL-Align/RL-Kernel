# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Tests for MAGI-2 modal dense SwiGLU7 MLP (RFC #1114 row 10)."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from rl_engine.backends.cuda.model_specific.magi2 import modal_dense_swiglu7 as mds
from rl_engine.backends.shared.triton.model_specific.magi2 import modal_dense_swiglu7 as mds_triton
from rl_engine.reference.model_specific.magi2.modal_dense_swiglu7 import (
    HIDDEN_SIZE,
    INTERMEDIATE_SIZE,
    NUM_MODALITIES,
    SWIGLU7_ALPHA,
    SWIGLU7_LIMIT,
    UP_GATE_SIZE,
    magi2_modal_dense_mlp_reference_fp32,
    swiglu7_reference_fp32,
)

WS1_EW_BF16 = dict(atol=2.0e-2, rtol=1.6e-2)
WS1_EW_FP32 = dict(atol=1.0e-5, rtol=1.0e-5)
WS1_RED_BF16 = dict(atol=5.0e-2, rtol=2.0e-2)
WS1_RED_FP32 = dict(atol=1.0e-4, rtol=1.0e-4)


def _bits(t: torch.Tensor) -> torch.Tensor:
    return t.view(torch.int16 if t.dtype == torch.bfloat16 else torch.int32)


def _rms(t: torch.Tensor) -> float:
    return float(t.float().pow(2).mean().sqrt().item())


def _require_cuda() -> None:
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")


def test_swiglu7_clamps_pre_rounding_and_four_negative_controls() -> None:
    _require_cuda()
    gen = torch.Generator(device="cuda").manual_seed(1010)
    # Scale by 5.0 so values frequently exceed +7.0 and -7.0, exercising both clamps.
    x0 = (
        torch.randn((8, UP_GATE_SIZE), generator=gen, device="cuda", dtype=torch.float32) * 5.0
    ).to(torch.bfloat16)
    dy = torch.randn((8, INTERMEDIATE_SIZE), generator=gen, device="cuda", dtype=torch.bfloat16)

    xr = x0.float().clone().requires_grad_(True)
    yr = swiglu7_reference_fp32(xr)
    yr.backward(dy.float())

    x = x0.clone().requires_grad_(True)
    y = mds.magi2_swiglu7(x, out_dtype=torch.bfloat16)
    y.backward(dy)

    yf = mds.magi2_swiglu7(x0, out_dtype=torch.float32)
    dxf = mds_triton.swiglu7_bwd(
        x0, dy, alpha=SWIGLU7_ALPHA, limit=SWIGLU7_LIMIT, dx_dtype=torch.float32
    )
    torch.testing.assert_close(yf, yr.detach(), **WS1_EW_FP32)
    torch.testing.assert_close(dxf, xr.grad, **WS1_EW_FP32)
    assert torch.equal(_bits(y.detach()), _bits(yf.to(torch.bfloat16)))
    assert torch.equal(_bits(x.grad), _bits(dxf.to(torch.bfloat16)))

    # (a) alpha=1.0 instead of 1.702
    y_bad_alpha = swiglu7_reference_fp32(x0, alpha=1.0)
    with pytest.raises(AssertionError):
        torch.testing.assert_close(y_bad_alpha, yr.detach(), **WS1_EW_BF16)
    # (b) missing +1.0 linear bias
    g = x0.float()[..., ::2].clamp(max=SWIGLU7_LIMIT)
    lin = x0.float()[..., 1::2].clamp(min=-SWIGLU7_LIMIT, max=SWIGLU7_LIMIT)
    y_no_plus1 = (g * torch.sigmoid(SWIGLU7_ALPHA * g)) * lin
    with pytest.raises(AssertionError):
        torch.testing.assert_close(y_no_plus1, yr.detach(), **WS1_EW_BF16)
    # (c) missing limit=7.0 clamping
    g_raw, l_raw = x0.float()[..., ::2], x0.float()[..., 1::2]
    y_no_clamp = (g_raw * torch.sigmoid(SWIGLU7_ALPHA * g_raw)) * (l_raw + 1.0)
    with pytest.raises(AssertionError):
        torch.testing.assert_close(y_no_clamp, yr.detach(), **WS1_EW_BF16)
    # (d) split-half chunk(2) instead of interleaved [::2]/[1::2]
    g_s, l_s = x0.float().chunk(2, dim=-1)
    g_s, l_s = g_s.clamp(max=SWIGLU7_LIMIT), l_s.clamp(min=-SWIGLU7_LIMIT, max=SWIGLU7_LIMIT)
    y_split = (g_s * torch.sigmoid(SWIGLU7_ALPHA * g_s)) * (l_s + 1.0)
    with pytest.raises(AssertionError):
        torch.testing.assert_close(y_split, yr.detach(), **WS1_EW_BF16)

    # Exact boundary values at +7.0 and -7.0 in both gate and linear channels:
    # torch.clamp passes the gradient through at the exact clamp boundary.
    xb = torch.tensor(
        [
            [
                SWIGLU7_LIMIT,
                SWIGLU7_LIMIT,
                SWIGLU7_LIMIT,
                -SWIGLU7_LIMIT,
                -SWIGLU7_LIMIT,
                SWIGLU7_LIMIT,
                -SWIGLU7_LIMIT,
                -SWIGLU7_LIMIT,
                SWIGLU7_LIMIT + 0.5,
                SWIGLU7_LIMIT + 0.5,
                -SWIGLU7_LIMIT - 0.5,
                -SWIGLU7_LIMIT - 0.5,
            ]
        ],
        device="cuda",
        dtype=torch.bfloat16,
    )
    dyb = torch.tensor([[1.0, -1.5, 0.75, -0.5, 1.25, -0.75]], device="cuda", dtype=torch.bfloat16)
    xbr = xb.float().clone().requires_grad_(True)
    swiglu7_reference_fp32(xbr).backward(dyb.float())
    dxb_f32 = mds_triton.swiglu7_bwd(
        xb, dyb, alpha=SWIGLU7_ALPHA, limit=SWIGLU7_LIMIT, dx_dtype=torch.float32
    )
    torch.testing.assert_close(dxb_f32, xbr.grad, **WS1_EW_FP32)
    # Boundary slots (g==+7, lin==+7, lin==-7) must have strictly non-zero gradients.
    assert dxb_f32[0, 0].abs().item() > 0.0
    assert dxb_f32[0, 1].abs().item() > 0.0
    assert dxb_f32[0, 3].abs().item() > 0.0
    assert dxb_f32[0, 8].item() == 0.0
    assert dxb_f32[0, 9].item() == 0.0
    assert dxb_f32[0, 11].item() == 0.0


def test_full_magi2_modal_dense_mlp_fwd_bwd_and_batch_invariance() -> None:
    _require_cuda()
    gen = torch.Generator(device="cuda").manual_seed(1020)
    # 257 mixed-modality rows (including modality 3 -> remapped to 2) so projection
    # weight gradients pass standard WS1 BF16 elementwise limits without loose L2 fallback.
    base_pattern = [0, 0, 1, 2, 0, 1, 3]
    mod = torch.tensor(
        [base_pattern[i % len(base_pattern)] for i in range(257)],
        device="cuda",
        dtype=torch.int64,
    )
    t_len = mod.shape[0]
    x0 = torch.randn((t_len, HIDDEN_SIZE), generator=gen, device="cuda", dtype=torch.bfloat16)
    nw0 = (
        torch.randn(
            (NUM_MODALITIES, HIDDEN_SIZE), generator=gen, device="cuda", dtype=torch.float32
        )
        * 0.1
    )
    up0 = (
        torch.randn(
            (NUM_MODALITIES, UP_GATE_SIZE, HIDDEN_SIZE),
            generator=gen,
            device="cuda",
            dtype=torch.float32,
        )
        * (HIDDEN_SIZE**-0.5)
    ).to(torch.bfloat16)
    dn0 = (
        torch.randn(
            (NUM_MODALITIES, HIDDEN_SIZE, INTERMEDIATE_SIZE),
            generator=gen,
            device="cuda",
            dtype=torch.float32,
        )
        * (INTERMEDIATE_SIZE**-0.5)
    ).to(torch.bfloat16)
    dy = torch.randn((t_len, HIDDEN_SIZE), generator=gen, device="cuda", dtype=torch.bfloat16)

    xr = x0.float().clone().requires_grad_(True)
    nwr = nw0.clone().requires_grad_(True)
    upr = up0.float().clone().requires_grad_(True)
    dnr = dn0.float().clone().requires_grad_(True)
    remapped = torch.where(mod == NUM_MODALITIES, NUM_MODALITIES - 1, mod)
    # Build direct FP32 reference graph for exact gradients
    y_ref = torch.zeros((t_len, HIDDEN_SIZE), device="cuda", dtype=torch.float32)
    for m in range(NUM_MODALITIES):
        idx = (remapped == m).nonzero(as_tuple=False).flatten()
        xm = xr.index_select(0, idx)
        rstd = torch.rsqrt(xm.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
        xn = xm * rstd * (nwr[m] + 1.0)
        up = F.linear(xn, upr[m], None)
        act = swiglu7_reference_fp32(up)
        dn = F.linear(act, dnr[m], None)
        y_ref = y_ref.index_copy(0, idx, dn)
    y_ref.backward(dy.float())
    torch.testing.assert_close(
        magi2_modal_dense_mlp_reference_fp32(x0, mod, nw0, up0, dn0),
        y_ref.detach(),
        **WS1_RED_FP32,
    )

    x = x0.clone().requires_grad_(True)
    nw = nw0.clone().requires_grad_(True)
    up = up0.clone().requires_grad_(True)
    dn = dn0.clone().requires_grad_(True)
    y = mds.magi2_modal_dense_mlp(x, mod, nw, up, dn)
    y.backward(dy)

    torch.testing.assert_close(y.float(), y_ref.detach(), **WS1_RED_BF16)
    torch.testing.assert_close(x.grad.float(), xr.grad, **WS1_RED_BF16)
    for got_g, ref_g in (
        (nw.grad, nwr.grad),
        (up.grad.float(), upr.grad),
        (dn.grad.float(), dnr.grad),
    ):
        s = _rms(ref_g)
        assert s > 0.0
        torch.testing.assert_close(got_g / s, ref_g / s, **WS1_RED_BF16)

    # Batch invariance with an unrelated row: modifying row 3 (text) leaves other rows'
    # forward outputs and input grads bitwise identical.
    x_alt = x0.clone()
    x_alt[3] = torch.randn((HIDDEN_SIZE,), generator=gen, device="cuda", dtype=torch.bfloat16) * 3.0
    x_alt_g = x_alt.clone().requires_grad_(True)
    y_alt = mds.magi2_modal_dense_mlp(x_alt_g, mod, nw0, up0, dn0)
    y_alt.backward(dy)
    for r in (0, 1, 2, 4, 5, 256):
        assert torch.equal(_bits(y[r].detach()), _bits(y_alt[r].detach()))
        assert torch.equal(_bits(x.grad[r]), _bits(x_alt_g.grad[r]))


@pytest.mark.parametrize("modality_id", [0, 1, 2, 3])
def test_single_modality_fast_path_selects_matching_weights(modality_id: int) -> None:
    """Single-modality fast path must use the matching modality's weights (not always video)."""
    _require_cuda()
    gen = torch.Generator(device="cuda").manual_seed(1040 + modality_id)
    t_len = 32
    mod = torch.full((t_len,), modality_id, device="cuda", dtype=torch.int64)
    x0 = torch.randn((t_len, 256), generator=gen, device="cuda", dtype=torch.bfloat16)
    nw0 = torch.randn((NUM_MODALITIES, 256), generator=gen, device="cuda", dtype=torch.float32)
    up0 = (
        torch.randn((NUM_MODALITIES, 1024, 256), generator=gen, device="cuda", dtype=torch.float32)
        * (256**-0.5)
    ).to(torch.bfloat16)
    dn0 = (
        torch.randn((NUM_MODALITIES, 256, 512), generator=gen, device="cuda", dtype=torch.float32)
        * (512**-0.5)
    ).to(torch.bfloat16)
    dy = torch.randn((t_len, 256), generator=gen, device="cuda", dtype=torch.bfloat16)

    m_eff = min(modality_id, NUM_MODALITIES - 1)
    xr = x0.float().clone().requires_grad_(True)
    nwr = nw0.clone().requires_grad_(True)
    upr = up0.float().clone().requires_grad_(True)
    dnr = dn0.float().clone().requires_grad_(True)
    rstd = torch.rsqrt(xr.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
    xn = xr * rstd * (nwr[m_eff] + 1.0)
    y_ref = F.linear(swiglu7_reference_fp32(F.linear(xn, upr[m_eff], None)), dnr[m_eff], None)
    y_ref.backward(dy.float())

    x = x0.clone().requires_grad_(True)
    nw = nw0.clone().requires_grad_(True)
    up = up0.clone().requires_grad_(True)
    dn = dn0.clone().requires_grad_(True)
    y = mds.magi2_modal_dense_mlp(x, mod, nw, up, dn)
    y.backward(dy)

    torch.testing.assert_close(y.float(), y_ref.detach(), **WS1_RED_BF16)
    torch.testing.assert_close(x.grad.float(), xr.grad, **WS1_RED_BF16)
    for m_other in range(NUM_MODALITIES):
        if m_other != m_eff:
            assert torch.all(nw.grad[m_other] == 0.0)
            assert torch.all(up.grad[m_other] == 0.0)
            assert torch.all(dn.grad[m_other] == 0.0)
        else:
            assert _rms(nw.grad[m_other]) > 0.0
            assert _rms(up.grad[m_other]) > 0.0
            assert _rms(dn.grad[m_other]) > 0.0


def test_empty_input_forward_and_backward() -> None:
    _require_cuda()
    x = torch.empty((0, 256), device="cuda", dtype=torch.bfloat16)
    mod = torch.empty((0,), device="cuda", dtype=torch.int64)
    nw = torch.zeros((NUM_MODALITIES, 256), device="cuda", dtype=torch.float32)
    up = torch.zeros((NUM_MODALITIES, 1024, 256), device="cuda", dtype=torch.bfloat16)
    dn = torch.zeros((NUM_MODALITIES, 256, 512), device="cuda", dtype=torch.bfloat16)
    y = mds.magi2_modal_dense_mlp(x, mod, nw, up, dn)
    assert y.shape == (0, 256) and y.dtype == torch.bfloat16
    x_sw = torch.empty((0, 1024), device="cuda", dtype=torch.bfloat16, requires_grad=True)
    y_sw = mds.magi2_swiglu7(x_sw)
    assert y_sw.shape == (0, 512) and y_sw.dtype == torch.bfloat16
    y_sw.backward(torch.empty_like(y_sw))
    assert x_sw.grad is not None and x_sw.grad.shape == (0, 1024)


def test_quack_vs_triton_bitwise_equality(monkeypatch: pytest.MonkeyPatch) -> None:
    """When quack is available (SM90/SM100), quack and Triton match bit-for-bit."""
    _require_cuda()
    monkeypatch.setenv(mds.ENV, "auto")
    mds._resolve_backend.cache_clear()
    if mds.backend(torch.device("cuda")) != "quack":
        pytest.skip("quack not active on this GPU")
    gen = torch.Generator(device="cuda").manual_seed(1030)
    mod = torch.tensor([0, 0, 1, 2], device="cuda", dtype=torch.int64)
    x0 = torch.randn((4, 512), generator=gen, device="cuda", dtype=torch.bfloat16)
    nw = torch.randn((3, 512), generator=gen, device="cuda", dtype=torch.float32) * 0.1
    up = (torch.randn((3, 2048, 512), generator=gen, device="cuda", dtype=torch.float32) * 0.05).to(
        torch.bfloat16
    )
    dn = (torch.randn((3, 512, 1024), generator=gen, device="cuda", dtype=torch.float32) * 0.05).to(
        torch.bfloat16
    )
    dy = torch.randn((4, 512), generator=gen, device="cuda", dtype=torch.bfloat16)

    xq = x0.clone().requires_grad_(True)
    yq = mds.magi2_modal_dense_mlp(xq, mod, nw, up, dn)
    yq.backward(dy)

    monkeypatch.setenv(mds.ENV, "triton")
    mds._resolve_backend.cache_clear()
    xt = x0.clone().requires_grad_(True)
    yt = mds.magi2_modal_dense_mlp(xt, mod, nw, up, dn)
    yt.backward(dy)

    assert torch.equal(_bits(yq.detach()), _bits(yt.detach()))
    assert torch.equal(_bits(xq.grad), _bits(xt.grad))


def test_live_row03_official_layer0_dense_mlp_fwd_and_bwd() -> None:
    """Compare layer-0 modal dense MLP against published Row 03 (rev 1b863543) fixtures."""
    import json
    import os
    from pathlib import Path

    fixtures_env = os.environ.get("MAGI2_ROW03_FIXTURES_DIR")
    if not fixtures_env:
        pytest.skip("set MAGI2_ROW03_FIXTURES_DIR to run live row 03 official check")
    _require_cuda()

    root = Path(fixtures_env)
    needed = (
        root / "manifest.json",
        root / "weights/layer_0_2_and_adapters.pt",
        root / "requests/seed17.pt",
        root / "raw/released_bf16/run1/seed17/rank_0000/taps/layers.0.mlp/call_0000.pt",
        root / "raw/fp32/run1/seed17/rank_0000/taps/layers.0.mlp/call_0000.pt",
    )
    if not all(p.is_file() for p in needed):
        pytest.skip("required row 03 layer-0 MLP fixture files missing")

    manifest = json.loads(needed[0].read_text(encoding="utf-8"))
    lim = manifest["limits"]["layers.0.mlp.output"]
    w = torch.load(needed[1], map_location="cpu", weights_only=True)["tensors"]
    req = torch.load(needed[2], map_location="cpu", weights_only=True)["tensors"]
    l0_b = torch.load(needed[3], map_location="cpu", weights_only=True)["tensors"]
    l0_f = torch.load(needed[4], map_location="cpu", weights_only=True)["tensors"]

    mod_raw = req["modality_mapping"].long()
    mod_perm = mod_raw[torch.argsort(mod_raw, stable=True)].cuda()
    nw0 = w["block.layers.0.mlp.pre_norm.weight"].view(NUM_MODALITIES, HIDDEN_SIZE).cuda()
    up0 = (
        w["block.layers.0.mlp.up_gate_proj.weight"]
        .view(NUM_MODALITIES, UP_GATE_SIZE, HIDDEN_SIZE)
        .cuda()
    )
    dn0 = (
        w["block.layers.0.mlp.down_proj.weight"]
        .view(NUM_MODALITIES, HIDDEN_SIZE, INTERMEDIATE_SIZE)
        .cuda()
    )

    x_full = l0_b["input.0"].cuda()
    ref_b = l0_b["output"].cuda().float()
    ref_f = l0_f["output"].cuda().float()
    y_full = mds.magi2_modal_dense_mlp(x_full, mod_perm, nw0, up0, dn0).float()

    for label, ref in (("released_bf16", ref_b), ("fp32", ref_f)):
        diff = y_full - ref
        rms = ref.pow(2).mean().sqrt().item()
        rel_l2 = (diff.norm() / ref.norm()).item()
        max_over_rms = diff.abs().max().item() / rms
        print(f"[row03 layer0.mlp vs {label}] rel_l2={rel_l2:.6f} max/rms={max_over_rms:.4f}")
        assert rel_l2 <= lim["rel_l2_limit"]
        assert max_over_rms <= lim["max_abs_over_ref_rms_limit"]

    # Backward check on a real mixed-modality slice (128 video + 128 audio + 128 text).
    sel = torch.cat(
        [(mod_perm == m).nonzero(as_tuple=False).flatten()[:128] for m in range(NUM_MODALITIES)]
    )
    x_s = x_full.index_select(0, sel).detach().clone()
    mod_s = mod_perm.index_select(0, sel)
    dy_s = (
        torch.randn(
            x_s.shape,
            generator=torch.Generator(device="cuda").manual_seed(1390),
            device="cuda",
            dtype=torch.bfloat16,
        )
        * 0.1
    )

    xr = x_s.float().clone().requires_grad_(True)
    nwr = nw0.detach().clone().requires_grad_(True)
    upr = up0.detach().float().clone().requires_grad_(True)
    dnr = dn0.detach().float().clone().requires_grad_(True)
    y_ref = torch.zeros((x_s.shape[0], HIDDEN_SIZE), device="cuda", dtype=torch.float32)
    for m in range(NUM_MODALITIES):
        idx = (mod_s == m).nonzero(as_tuple=False).flatten()
        xm = xr.index_select(0, idx)
        rstd = torch.rsqrt(xm.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
        xn = xm * rstd * (nwr[m] + 1.0)
        y_ref = y_ref.index_copy(
            0, idx, F.linear(swiglu7_reference_fp32(F.linear(xn, upr[m], None)), dnr[m], None)
        )
    y_ref.backward(dy_s.float())

    xg = x_s.detach().clone().requires_grad_(True)
    nwg = nw0.detach().clone().requires_grad_(True)
    upg = up0.detach().clone().requires_grad_(True)
    dng = dn0.detach().clone().requires_grad_(True)
    mds.magi2_modal_dense_mlp(xg, mod_s, nwg, upg, dng).backward(dy_s)

    for name, got_g, ref_g in (
        ("dx", xg.grad.float(), xr.grad),
        ("pre_norm", nwg.grad, nwr.grad),
        ("up_gate_proj", upg.grad.float(), upr.grad),
        ("down_proj", dng.grad.float(), dnr.grad),
    ):
        d = got_g - ref_g
        rms = _rms(ref_g)
        assert rms > 0.0
        rel_l2 = (d.norm() / ref_g.norm()).item()
        max_over_rms = d.abs().max().item() / rms
        print(f"[row03 layer0.mlp bwd {name}] rel_l2={rel_l2:.6f} max/rms={max_over_rms:.4f}")
        assert rel_l2 <= 0.01
        assert max_over_rms <= 2.0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA")
@pytest.mark.parametrize("shape", [(6144,), (8, 128), (64, 128)])
@pytest.mark.parametrize("shared", [True, False])
@pytest.mark.parametrize("input_dtype", [torch.float32, torch.bfloat16])
def test_482b_direct_scale(shape, shared, input_dtype):
    gen = torch.Generator(device="cuda").manual_seed(165408)
    d = shape[-1]

    def draw(*size):
        return torch.randn(*size, device="cuda", generator=gen)

    x = draw(513, *shape).to(input_dtype).requires_grad_()
    w = draw(d if shared else 3 * d)
    counts = (1, 256, 256)
    out = mds.magi2_modality_rmsnorm(x, w, counts)
    dtype = torch.bfloat16 if len(shape) == 1 else torch.float32
    assert out.dtype == dtype
    dy = draw(*out.shape).to(dtype)
    dx = torch.autograd.grad(out, x, dy)[0]
    gold_x = x.detach().double().requires_grad_()
    normalized = gold_x * torch.rsqrt(gold_x.square().mean(-1, True) + 1e-6)
    scales = w.double().view(-1, d).expand(3, d)
    scale = torch.repeat_interleave(scales, torch.tensor(counts, device=x.device), dim=0)
    if len(shape) == 2:
        scale = scale[:, None, :]
    ref = normalized * scale
    torch.testing.assert_close(
        out.double(), ref, **(WS1_RED_FP32 if dtype == torch.float32 else WS1_RED_BF16)
    )
    torch.testing.assert_close(
        dx.double(),
        torch.autograd.grad(ref, gold_x, dy.double())[0],
        **(WS1_RED_FP32 if input_dtype == dtype == torch.float32 else WS1_RED_BF16),
    )
    assert not torch.equal(out, (normalized * (scale + 1)).to(dtype))
    if not shared:
        assert not torch.equal(out, mds.magi2_modality_rmsnorm(x, w.roll(d), counts))
    for i, offset in enumerate((0, 1, 257)):
        for n in (1, 257, 513):
            rows = x[offset : offset + 1].detach().expand(n, *shape).contiguous().requires_grad_()
            actual = mds.magi2_modality_rmsnorm(
                rows, w, tuple(n if j == i else 0 for j in range(3))
            )
            grad = torch.autograd.grad(actual, rows, dy[offset : offset + 1].expand_as(actual))[0]
            assert torch.equal(_bits(actual), _bits(out[offset : offset + 1].expand_as(actual)))
            assert torch.equal(_bits(grad), _bits(dx[offset : offset + 1].expand_as(grad)))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA")
def test_482b_rmsnorm_rejects_bad_layout():
    x = torch.zeros(2, 8, 128, device="cuda")
    w = torch.ones(128, device="cuda")
    for counts in ((1, 0, 0), (1, -1, 2), (True, 1, 0)):
        with pytest.raises(ValueError, match="counts"):
            mds.magi2_modality_rmsnorm(x, w, counts)
    with pytest.raises(ValueError, match="weights"):
        mds.magi2_modality_rmsnorm(x, w.repeat(2), (1, 1, 0))
    with pytest.raises(TypeError, match="FP32 weights"):
        mds.magi2_modality_rmsnorm(x, w.bfloat16(), (1, 1, 0))
