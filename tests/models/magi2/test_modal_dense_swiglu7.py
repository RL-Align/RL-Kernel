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


def test_full_magi2_modal_dense_mlp_fwd_bwd_and_batch_invariance() -> None:
    _require_cuda()
    gen = torch.Generator(device="cuda").manual_seed(1020)
    mod = torch.tensor([0, 0, 1, 2, 0, 1], device="cuda", dtype=torch.int64)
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
    # Build direct FP32 reference graph for exact gradients
    y_ref = torch.zeros((t_len, HIDDEN_SIZE), device="cuda", dtype=torch.float32)
    for m in range(NUM_MODALITIES):
        idx = (mod == m).nonzero(as_tuple=False).flatten()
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
    nw_s = _rms(nwr.grad)
    assert nw_s > 0.0
    torch.testing.assert_close(nw.grad / nw_s, nwr.grad / nw_s, **WS1_RED_BF16)
    # 150M/75M-element weight grads across a 3-stage BF16 chain (with only 1-3 rows per
    # modality, producing ~38-40x RMS tails) are checked via relative L2 error (< 1%).
    for got_g, ref_g in ((up.grad.float(), upr.grad), (dn.grad.float(), dnr.grad)):
        ref_norm = float(ref_g.pow(2).sum().sqrt().item())
        assert ref_norm > 0.0
        rel_l2 = float((got_g - ref_g).pow(2).sum().sqrt().item()) / ref_norm
        assert rel_l2 <= 1.0e-2, f"unexpected rel_l2={rel_l2:.5f}"

    # Batch invariance with an unrelated row: modifying row 3 (text) leaves all other rows'
    # forward outputs and input grads bitwise identical.
    x_alt = x0.clone()
    x_alt[3] = torch.randn((HIDDEN_SIZE,), generator=gen, device="cuda", dtype=torch.bfloat16) * 3.0
    x_alt_g = x_alt.clone().requires_grad_(True)
    y_alt = mds.magi2_modal_dense_mlp(x_alt_g, mod, nw0, up0, dn0)
    y_alt.backward(dy)
    for r in (0, 1, 2, 4, 5):
        assert torch.equal(_bits(y[r].detach()), _bits(y_alt[r].detach()))
        assert torch.equal(_bits(x.grad[r]), _bits(x_alt_g.grad[r]))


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
