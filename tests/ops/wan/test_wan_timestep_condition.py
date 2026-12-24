# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Tests for Wan 2.1/2.2 timestep conditioning on CUDA (RFC #1352 row 04)."""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn.functional as F

from rl_engine.backends.cuda.wan.timestep_condition import (
    ACT_NONE,
    ACT_SILU,
    WanDetLinearCudaOp,
    WanTimeProjCudaOp,
    WanTimestepConditionCudaOp,
    WanTimestepMLPCudaOp,
    WanTimestepSinusoidCudaOp,
    wan_det_linear_cuda_available,
    wan_sinusoid_cuda_available,
)
from rl_engine.backends.extension import _C
from rl_engine.contracts.numerical import load_contract, resolve_tolerance
from rl_engine.reference.wan.timestep_condition import (
    WAN_FREQ_DIM,
    WAN_TIMESTEP_WIDTHS,
    wan_det_linear_reference_fp64,
    wan_time_proj_reference_fp64,
    wan_timestep_condition_reference_fp64,
    wan_timestep_mlp_reference_fp64,
    wan_timestep_sinusoid_diffusers_fp32,
    wan_timestep_sinusoid_fp64,
)

pytestmark = [
    pytest.mark.ws1,
    pytest.mark.cuda_only,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA"),
]

_WAN_TIMESTEPS = (0.0, 1.0, 250.0, 625.0, 833.3333129882812, 882.3529052734375, 937.5, 1000.0)


@pytest.fixture(autouse=True)
def _strict_cuda():
    assert wan_sinusoid_cuda_available(), "missing wan_timestep_sinusoid_forward in _C"
    assert wan_det_linear_cuda_available(), "missing wan_det_linear_* in _C"
    prev_matmul = torch.backends.cuda.matmul.allow_tf32
    prev_cudnn = torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    try:
        with torch.amp.autocast("cuda", enabled=False):
            yield
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_matmul
        torch.backends.cudnn.allow_tf32 = prev_cudnn


def _assert_bytes(actual: torch.Tensor, expected: torch.Tensor) -> None:
    assert actual.shape == expected.shape and actual.dtype == expected.dtype
    assert torch.isfinite(actual).all() and torch.isfinite(expected).all()
    assert torch.equal(
        actual.contiguous().view(torch.uint8), expected.contiguous().view(torch.uint8)
    )


def _limit(op_class: str, dtype: torch.dtype, *, gradient: bool = False):
    return resolve_tolerance(
        load_contract(),
        judgment="gradient_accuracy" if gradient else "forward_accuracy",
        op_class=op_class,
        dtype=dtype,
    )


def _scaled_matrix(shape: tuple[int, ...], gen: torch.Generator, *, scale: float) -> torch.Tensor:
    return (torch.randn(shape, device="cuda", generator=gen) * scale).bfloat16()


def test_wan_sinusoid_bitwise_diffusers_and_backward():
    op = WanTimestepSinusoidCudaOp()
    t = torch.tensor(_WAN_TIMESTEPS, device="cuda", dtype=torch.float32, requires_grad=True)
    y = op(t)
    ref_diffusers = wan_timestep_sinusoid_diffusers_fp32(t.detach())
    _assert_bytes(y.detach(), ref_diffusers)

    # Analytic backward vs FP64 golden (using Diffusers FP32 formula for the large-t check).
    g = torch.Generator(device="cuda").manual_seed(42)
    dy = torch.randn_like(y, generator=g) / math.sqrt(WAN_FREQ_DIM)
    (dt_cuda,) = torch.autograd.grad(y, (t,), dy)

    t_ref = t.detach().clone().requires_grad_(True)
    y_ref = wan_timestep_sinusoid_diffusers_fp32(t_ref)
    (dt_ref,) = torch.autograd.grad(y_ref, (t_ref,), dy)
    lim = _limit("elementwise", torch.float32, gradient=True)
    torch.testing.assert_close(dt_cuda, dt_ref, atol=lim.atol, rtol=lim.rtol)

    # At small timesteps, Diffusers FP32 also matches FP64 within elementwise tolerance.
    t_small = torch.tensor([0.0, 0.25, 1.0, 2.5], device="cuda", dtype=torch.float32)
    lim_fwd = _limit("elementwise", torch.float32)
    torch.testing.assert_close(
        op(t_small), wan_timestep_sinusoid_fp64(t_small), atol=lim_fwd.atol, rtol=lim_fwd.rtol
    )


def test_wan_sinusoid_batch_invariance():
    op = WanTimestepSinusoidCudaOp()
    t_all = torch.tensor(_WAN_TIMESTEPS, device="cuda", dtype=torch.float32)
    y_all = op(t_all)
    for i in range(len(_WAN_TIMESTEPS)):
        _assert_bytes(op(t_all[i : i + 1]), y_all[i : i + 1])


def test_wan_sinusoid_probe_a03_rejects_rounded_or_truncated_timestep():
    op = WanTimestepSinusoidCudaOp()
    # Fractional Wan timesteps that differ under BF16 rounding or integer truncation.
    t_exact = torch.tensor([833.3333129882812, 882.3529052734375, 937.5], device="cuda")
    y_exact = op(t_exact)
    lim = _limit("elementwise", torch.float32)

    t_bf16_round = t_exact.bfloat16().float()
    t_trunc = t_exact.to(torch.int64).float()
    assert not torch.equal(t_bf16_round, t_exact)
    assert not torch.equal(t_trunc, t_exact)

    for bad in (t_bf16_round, t_trunc):
        y_bad = op(bad)
        assert not torch.allclose(y_bad, y_exact, atol=lim.atol, rtol=lim.rtol)

    # Strict op also rejects non-FP32 input directly.
    with pytest.raises(TypeError, match="probe A03"):
        op(t_exact.bfloat16())


@pytest.mark.parametrize(
    "bad_values,exc",
    [
        ([-0.1], ValueError),
        ([1000.01], ValueError),
        ([float("nan")], ValueError),
        ([float("inf")], ValueError),
        ([[1.0]], ValueError),
        ([], ValueError),
    ],
)
def test_wan_sinusoid_validation(bad_values, exc):
    op = WanTimestepSinusoidCudaOp()
    bad_t = torch.tensor(bad_values, device="cuda", dtype=torch.float32)
    with pytest.raises(exc):
        op(bad_t)


def test_wan_sinusoid_odd_channels_rejected():
    op = WanTimestepSinusoidCudaOp()
    with pytest.raises(ValueError, match="even"):
        op(torch.tensor([1.0], device="cuda"), num_channels=255)


@pytest.mark.parametrize("width", WAN_TIMESTEP_WIDTHS)
@pytest.mark.parametrize("activation", [ACT_NONE, ACT_SILU])
def test_wan_det_linear_accuracy_and_prerounding(width, activation):
    op = WanDetLinearCudaOp()
    g = torch.Generator(device="cuda").manual_seed(width + activation * 7)
    rows, k_in, n_out = 4, WAN_FREQ_DIM if activation == ACT_SILU else width, width
    x = _scaled_matrix((rows, k_in), g, scale=1.0 / math.sqrt(k_in))
    w = _scaled_matrix((n_out, k_in), g, scale=1.0)
    b = _scaled_matrix((n_out,), g, scale=0.1)
    dy = _scaled_matrix((rows, n_out), g, scale=1.0 / math.sqrt(n_out))

    x_bf = x.clone().requires_grad_(True)
    w_bf = w.clone().requires_grad_(True)
    b_bf = b.clone().requires_grad_(True)
    y_bf = op(x_bf, w_bf, b_bf, activation=activation, out_fp32=False)
    dx_bf, dw_bf, db_bf = torch.autograd.grad(y_bf, (x_bf, w_bf, b_bf), dy)

    # Pre-rounding FP32 output check: BF16 output must equal single cast of FP32 output.
    y_f32 = op(x, w, b, activation=activation, out_fp32=True)
    _assert_bytes(y_bf.detach(), y_f32.bfloat16())

    x_ref = x.double().requires_grad_(True)
    w_ref = w.double().requires_grad_(True)
    b_ref = b.double().requires_grad_(True)
    y_ref = wan_det_linear_reference_fp64(x_ref, w_ref, b_ref, silu=(activation == ACT_SILU))
    dx_ref, dw_ref, db_ref = torch.autograd.grad(y_ref, (x_ref, w_ref, b_ref), dy.double())

    lim_bf16 = _limit("reduction", torch.bfloat16)
    lim_f32 = _limit("reduction", torch.float32)
    lim_bf16_g = _limit("reduction", torch.bfloat16, gradient=True)
    lim_f32_g = _limit("reduction", torch.float32, gradient=True)

    torch.testing.assert_close(y_bf.float(), y_ref.float(), atol=lim_bf16.atol, rtol=lim_bf16.rtol)
    torch.testing.assert_close(y_f32, y_ref.float(), atol=lim_f32.atol, rtol=lim_f32.rtol)
    for actual, ref in ((dx_bf, dx_ref), (dw_bf, dw_ref), (db_bf, db_ref)):
        torch.testing.assert_close(
            actual.float(), ref.float(), atol=lim_bf16_g.atol, rtol=lim_bf16_g.rtol
        )

    # Pre-rounding FP32 backward check directly via _C entry points.
    if activation == ACT_NONE:
        dy32 = dy.float().contiguous()
        dx_f32 = _C.wan_det_linear_backward_input(dy32, w, torch.float32)
        dw_f32, db_f32 = _C.wan_det_linear_backward_weight(dy32, x, torch.float32, True)
        _assert_bytes(dx_bf, dx_f32.bfloat16())
        _assert_bytes(dw_bf, dw_f32.bfloat16())
        _assert_bytes(db_bf, db_f32.bfloat16())
        for actual, ref in ((dx_f32, dx_ref), (dw_f32, dw_ref), (db_f32, db_ref)):
            torch.testing.assert_close(
                actual, ref.float(), atol=lim_f32_g.atol, rtol=lim_f32_g.rtol
            )


@pytest.mark.parametrize("width", WAN_TIMESTEP_WIDTHS)
def test_wan_det_linear_batch_invariance(width):
    op = WanDetLinearCudaOp()
    g = torch.Generator(device="cuda").manual_seed(100 + width)
    max_t = 16
    x = _scaled_matrix((max_t, WAN_FREQ_DIM), g, scale=1.0 / math.sqrt(WAN_FREQ_DIM))
    w = _scaled_matrix((width, WAN_FREQ_DIM), g, scale=1.0)
    b = _scaled_matrix((width,), g, scale=0.1)
    dy = _scaled_matrix((max_t, width), g, scale=1.0 / math.sqrt(width))

    xb = x.clone().requires_grad_(True)
    yb = op(xb, w, b, activation=ACT_SILU)
    (dxb,) = torch.autograd.grad(yb, (xb,), dy)

    for idx in (0, 3, 7, 15):
        xs = x[idx : idx + 1].clone().requires_grad_(True)
        ys = op(xs, w, b, activation=ACT_SILU)
        (dxs,) = torch.autograd.grad(ys, (xs,), dy[idx : idx + 1])
        _assert_bytes(ys.detach(), yb[idx : idx + 1].detach())
        _assert_bytes(dxs, dxb[idx : idx + 1])


@pytest.mark.parametrize("width", WAN_TIMESTEP_WIDTHS)
def test_wan_timestep_mlp_and_time_proj_vs_fp64(width):
    g = torch.Generator(device="cuda").manual_seed(2026 + width)
    rows = 4
    w1 = _scaled_matrix((width, WAN_FREQ_DIM), g, scale=1.0 / math.sqrt(WAN_FREQ_DIM))
    b1 = _scaled_matrix((width,), g, scale=0.05)
    w2 = _scaled_matrix((width, width), g, scale=1.0 / math.sqrt(width))
    b2 = _scaled_matrix((width,), g, scale=0.05)
    w_proj = _scaled_matrix((6 * width, width), g, scale=1.0 / math.sqrt(width))
    b_proj = _scaled_matrix((6 * width,), g, scale=0.05)
    features = _scaled_matrix((rows, WAN_FREQ_DIM), g, scale=1.0)
    dy_temb = _scaled_matrix((rows, width), g, scale=1.0)
    dy_proj = _scaled_matrix((rows, 6 * width), g, scale=1.0)

    mlp = WanTimestepMLPCudaOp()
    proj = WanTimeProjCudaOp()

    # Check MLP forward (BF16 + pre-rounding FP32) and gradients against FP64.
    f_bf = features.clone().requires_grad_(True)
    w1_bf, b1_bf = w1.clone().requires_grad_(True), b1.clone().requires_grad_(True)
    w2_bf, b2_bf = w2.clone().requires_grad_(True), b2.clone().requires_grad_(True)
    temb_bf = mlp(f_bf, w1_bf, b1_bf, w2_bf, b2_bf)
    grads_mlp = torch.autograd.grad(temb_bf, (f_bf, w1_bf, b1_bf, w2_bf, b2_bf), dy_temb)

    temb_f32 = mlp(features, w1, b1, w2, b2, out_fp32=True)
    _assert_bytes(temb_bf.detach(), temb_f32.bfloat16())

    f_d = features.double().requires_grad_(True)
    w1_d, b1_d = w1.double().requires_grad_(True), b1.double().requires_grad_(True)
    w2_d, b2_d = w2.double().requires_grad_(True), b2.double().requires_grad_(True)
    temb_ref = wan_timestep_mlp_reference_fp64(f_d, w1_d, b1_d, w2_d, b2_d)
    grads_mlp_ref = torch.autograd.grad(temb_ref, (f_d, w1_d, b1_d, w2_d, b2_d), dy_temb.double())

    lim_bf16 = _limit("reduction", torch.bfloat16)
    lim_bf16_g = _limit("reduction", torch.bfloat16, gradient=True)
    torch.testing.assert_close(
        temb_bf.float(), temb_ref.float(), atol=lim_bf16.atol, rtol=lim_bf16.rtol
    )
    for actual, ref in zip(grads_mlp, grads_mlp_ref, strict=True):
        torch.testing.assert_close(
            actual.float(), ref.float(), atol=lim_bf16_g.atol, rtol=lim_bf16_g.rtol
        )

    # Check time_proj forward (BF16 + pre-rounding FP32) and gradients against FP64.
    t_in = temb_bf.detach().clone().requires_grad_(True)
    wp_bf, bp_bf = w_proj.clone().requires_grad_(True), b_proj.clone().requires_grad_(True)
    out_bf = proj(t_in, wp_bf, bp_bf)
    grads_proj = torch.autograd.grad(out_bf, (t_in, wp_bf, bp_bf), dy_proj)

    out_f32 = proj(temb_bf.detach(), w_proj, b_proj, out_fp32=True)
    _assert_bytes(out_bf.detach(), out_f32.bfloat16())

    t_in_d = temb_bf.detach().double().requires_grad_(True)
    wp_d, bp_d = w_proj.double().requires_grad_(True), b_proj.double().requires_grad_(True)
    out_ref = wan_time_proj_reference_fp64(t_in_d, wp_d, bp_d)
    grads_proj_ref = torch.autograd.grad(out_ref, (t_in_d, wp_d, bp_d), dy_proj.double())

    torch.testing.assert_close(
        out_bf.float(), out_ref.float(), atol=lim_bf16.atol, rtol=lim_bf16.rtol
    )
    for actual, ref in zip(grads_proj, grads_proj_ref, strict=True):
        torch.testing.assert_close(
            actual.float(), ref.float(), atol=lim_bf16_g.atol, rtol=lim_bf16_g.rtol
        )

    # Check full end-to-end WanTimestepConditionCudaOp batch invariance, pre-rounding & FP64.
    cond = WanTimestepConditionCudaOp()
    ts = torch.tensor([0.0, 250.0, 833.3333129882812, 1000.0], device="cuda", dtype=torch.float32)
    temb_all, proj_all = cond(ts, w1, b1, w2, b2, w_proj, b_proj)
    temb_all_f32, proj_all_f32 = cond(ts, w1, b1, w2, b2, w_proj, b_proj, out_fp32=True)
    _assert_bytes(temb_all, temb_all_f32.bfloat16())
    _assert_bytes(proj_all, proj_all_f32.bfloat16())
    temb_r, proj_r = wan_timestep_condition_reference_fp64(ts, w1, b1, w2, b2, w_proj, b_proj)
    torch.testing.assert_close(
        temb_all.float(), temb_r.float(), atol=lim_bf16.atol, rtol=lim_bf16.rtol
    )
    torch.testing.assert_close(
        proj_all.float(), proj_r.float(), atol=lim_bf16.atol, rtol=lim_bf16.rtol
    )
    # Single row alone equals same row inside batch bitwise.
    for i in range(ts.numel()):
        t_one, p_one = cond(ts[i : i + 1], w1, b1, w2, b2, w_proj, b_proj)
        _assert_bytes(t_one, temb_all[i : i + 1])
        _assert_bytes(p_one, proj_all[i : i + 1])

    # Sanity check: F.linear matches tolerances without relying on hidden cast changes.
    ref_mlp_check = F.linear(F.silu(F.linear(features, w1, b1)), w2, b2)
    torch.testing.assert_close(
        temb_bf.float(), ref_mlp_check.float(), atol=lim_bf16.atol, rtol=lim_bf16.rtol
    )
