# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Tests for Wan 2.1/2.2 fused FFN up + tanh GELU (RFC #1352 row 08)."""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn.functional as F

from rl_engine.backends.cuda.gemm.wan_ffn_up_gelu import (
    wan_ffn_up_gelu,
    wan_ffn_up_gelu_backward_fp32,
    wan_gelu_tanh,
)
from rl_engine.backends.cuda.gemm.wan_token_linear import gemm as wan_token_gemm
from rl_engine.backends.cuda.gemm.wan_token_linear import wan_token_linear
from rl_engine.backends.shared.triton.gemm import wan_ffn_up_gelu as triton_ops
from rl_engine.contracts.numerical import load_contract, resolve_tolerance
from rl_engine.reference.gemm.wan_ffn_up_gelu import (
    WAN_FFN_SHAPES,
    WAN_TEXT_PROJ_SHAPES,
    wan_ffn_up_gelu_reference_fp64,
    wan_gelu_tanh_reference_fp64,
)

pytestmark = [
    pytest.mark.ws1,
    pytest.mark.cuda_only,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA"),
]


@pytest.fixture(autouse=True)
def _strict_cuda():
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


@pytest.mark.parametrize("k_in,n_out", WAN_FFN_SHAPES)
@pytest.mark.parametrize("tokens", [1, 64, 300])
def test_wan_ffn_up_gelu_accuracy_prerounding_and_backward(k_in, n_out, tokens):
    g = torch.Generator(device="cuda").manual_seed(tokens + k_in + n_out)
    # Keep RMS(pre) ~ 1 so tanh GELU operates across its sensitive region.
    x = (torch.randn((tokens, k_in), device="cuda", generator=g) / math.sqrt(k_in)).bfloat16()
    w = torch.randn((n_out, k_in), device="cuda", generator=g).bfloat16()
    b = (torch.randn((n_out,), device="cuda", generator=g) * 0.1).bfloat16()
    dy = (torch.randn((tokens, n_out), device="cuda", generator=g) / math.sqrt(n_out)).bfloat16()

    # Separate dy scaled by sqrt(K / M) so RMS(dW) ~ 1 and wrong BF16 dW cannot pass.
    dy_w = (
        torch.randn((tokens, n_out), device="cuda", generator=g) * math.sqrt(k_in / tokens)
    ).bfloat16()

    # BF16 path (dX and db checked with dy; dW checked with dy_w for O(1) RMS).
    x_bf = x.clone().requires_grad_(True)
    w_bf = w.clone().requires_grad_(True)
    b_bf = b.clone().requires_grad_(True)
    y_bf = wan_ffn_up_gelu(x_bf, w_bf, b_bf, out_dtype=torch.bfloat16)
    dx_bf, _, db_bf = torch.autograd.grad(y_bf, (x_bf, w_bf, b_bf), dy)

    w_bf_s = w.clone().requires_grad_(True)
    y_bf_s = wan_ffn_up_gelu(x, w_bf_s, b, out_dtype=torch.bfloat16)
    (dw_bf,) = torch.autograd.grad(y_bf_s, (w_bf_s,), dy_w)

    # Pre-rounding FP32 forward and backward (true IEEE FP32 via #1364 triton_ieee_gemm).
    y_f32, pre_f32 = triton_ops.ffn_up_gelu_forward(x, w, b, out_dtype=torch.float32, emit_pre=True)
    assert pre_f32 is not None
    dx_f32, dw_f32, db_f32 = wan_ffn_up_gelu_backward_fp32(dy.float(), pre_f32, x, w)
    assert db_f32 is not None

    # Single-cast parity between BF16 and pre-rounding FP32 forward.
    _assert_bytes(y_bf.detach(), y_f32.bfloat16())

    # Byte parity vs Row 07 (#1364): pre-activation, fused-vs-unfused output, dX, and dW.
    pre_wtl = wan_token_linear(x, w, b, out_dtype=torch.float32)
    _assert_bytes(pre_f32, pre_wtl)
    _assert_bytes(y_bf.detach(), wan_gelu_tanh(pre_wtl, out_dtype=torch.bfloat16))
    dpre_f32 = triton_ops.gelu_tanh_backward(dy, pre_f32, out_dtype=torch.float32)
    dpre_bf16 = dpre_f32.to(torch.bfloat16)
    dx_wtl = wan_token_gemm(dpre_bf16, w, out_dtype=torch.bfloat16)
    _assert_bytes(dx_bf, dx_wtl)
    dpre_w_bf16 = triton_ops.gelu_tanh_backward(dy_w, pre_f32, out_dtype=torch.float32).to(
        torch.bfloat16
    )
    dw_wtl = wan_token_gemm(dpre_w_bf16, x, out_dtype=torch.bfloat16, a_t=True)
    _assert_bytes(dw_bf, dw_wtl)

    # Independent FP64 golden.
    x_d = x.double().requires_grad_(True)
    w_d = w.double().requires_grad_(True)
    b_d = b.double().requires_grad_(True)
    y_ref = wan_ffn_up_gelu_reference_fp64(x_d, w_d, b_d)
    dx_ref, dw_ref, db_ref = torch.autograd.grad(y_ref, (x_d, w_d, b_d), dy.double())

    w_d_s = w.double().requires_grad_(True)
    y_ref_s = wan_ffn_up_gelu_reference_fp64(x.double(), w_d_s, b.double())
    (dw_ref_s,) = torch.autograd.grad(y_ref_s, (w_d_s,), dy_w.double())
    dw_rms = float(dw_ref_s.pow(2).mean().sqrt().item())
    assert 0.3 <= dw_rms <= 2.0, f"expected RMS(dw_ref) near 1, got {dw_rms:.4f}"

    lim_bf16 = _limit("reduction", torch.bfloat16)
    lim_f32 = _limit("reduction", torch.float32)
    lim_bf16_g = _limit("reduction", torch.bfloat16, gradient=True)
    lim_f32_g = _limit("reduction", torch.float32, gradient=True)

    torch.testing.assert_close(y_bf.float(), y_ref.float(), atol=lim_bf16.atol, rtol=lim_bf16.rtol)
    torch.testing.assert_close(y_f32, y_ref.float(), atol=lim_f32.atol, rtol=lim_f32.rtol)
    for actual, ref in ((dx_bf, dx_ref), (dw_bf, dw_ref_s), (db_bf, db_ref)):
        torch.testing.assert_close(
            actual.float(), ref.float(), atol=lim_bf16_g.atol, rtol=lim_bf16_g.rtol
        )
    # Negative controls on BF16 dW: zero and negated dW must fail.
    for bad_dw in (torch.zeros_like(dw_bf), -dw_bf):
        with pytest.raises(AssertionError):
            torch.testing.assert_close(
                bad_dw.float(), dw_ref_s.float(), atol=lim_bf16_g.atol, rtol=lim_bf16_g.rtol
            )
    for actual, ref in ((dx_f32, dx_ref), (dw_f32, dw_ref), (db_f32, db_ref)):
        torch.testing.assert_close(actual, ref.float(), atol=lim_f32_g.atol, rtol=lim_f32_g.rtol)

    # Rounded-dpre FP32 tier check: dX computed from the BF16-rounded dpre matches
    # FP64(dpre_bf16 @ W) within the FP32 reduction tier.
    dx_from_rounded_f32 = wan_token_gemm(dpre_bf16, w, out_dtype=torch.float32)
    dx_from_rounded_ref = (dpre_bf16.double() @ w.double()).float()
    torch.testing.assert_close(
        dx_from_rounded_f32, dx_from_rounded_ref, atol=lim_f32_g.atol, rtol=lim_f32_g.rtol
    )


def test_wan_ffn_up_gelu_real_sequence_length_9360():
    """Verify Wan 1.3B real sequence length (9,360 tokens, 1,536 -> 8,960)."""
    tokens, k_in, n_out = 9360, 1536, 8960
    g = torch.Generator(device="cuda").manual_seed(9360)
    x = (torch.randn((tokens, k_in), device="cuda", generator=g) / math.sqrt(k_in)).bfloat16()
    w = torch.randn((n_out, k_in), device="cuda", generator=g).bfloat16()
    b = (torch.randn((n_out,), device="cuda", generator=g) * 0.1).bfloat16()
    dy = (torch.randn((tokens, n_out), device="cuda", generator=g) / math.sqrt(n_out)).bfloat16()
    dy_w = (
        torch.randn((tokens, n_out), device="cuda", generator=g) * math.sqrt(k_in / tokens)
    ).bfloat16()

    y_f32, pre_f32 = triton_ops.ffn_up_gelu_forward(x, w, b, out_dtype=torch.float32, emit_pre=True)
    assert pre_f32 is not None
    pre_wtl = wan_token_linear(x, w, b, out_dtype=torch.float32)
    _assert_bytes(pre_f32, pre_wtl)

    y_bf = wan_ffn_up_gelu(x, w, b, out_dtype=torch.bfloat16)
    _assert_bytes(y_bf, y_f32.bfloat16())

    # Compare FP32 forward and BF16 dX/dW/db against FP64 on the full sequence.
    lim_f32 = _limit("reduction", torch.float32)
    lim_bf16_g = _limit("reduction", torch.bfloat16, gradient=True)
    y_ref = wan_ffn_up_gelu_reference_fp64(x, w, b).float()
    torch.testing.assert_close(y_f32, y_ref, atol=lim_f32.atol, rtol=lim_f32.rtol)

    x_bf = x.clone().requires_grad_(True)
    w_bf = w.clone().requires_grad_(True)
    b_bf = b.clone().requires_grad_(True)
    y_req = wan_ffn_up_gelu(x_bf, w_bf, b_bf, out_dtype=torch.bfloat16)
    dx_bf, _, db_bf = torch.autograd.grad(y_req, (x_bf, w_bf, b_bf), dy)
    w_bf_s = w.clone().requires_grad_(True)
    y_req_s = wan_ffn_up_gelu(x, w_bf_s, b, out_dtype=torch.bfloat16)
    (dw_bf,) = torch.autograd.grad(y_req_s, (w_bf_s,), dy_w)

    # FP64 reference gradients from the saved pre-activation for memory efficiency.
    dpre_f32 = triton_ops.gelu_tanh_backward(dy, pre_f32, out_dtype=torch.float32)
    dpre_w_f32 = triton_ops.gelu_tanh_backward(dy_w, pre_f32, out_dtype=torch.float32)
    dx_ref = (dpre_f32.double() @ w.double()).float()
    dw_ref = (dpre_w_f32.double().t() @ x.double()).float()
    db_ref = dpre_f32.double().sum(dim=0).float()

    torch.testing.assert_close(dx_bf.float(), dx_ref, atol=lim_bf16_g.atol, rtol=lim_bf16_g.rtol)
    torch.testing.assert_close(dw_bf.float(), dw_ref, atol=lim_bf16_g.atol, rtol=lim_bf16_g.rtol)
    torch.testing.assert_close(db_bf.float(), db_ref, atol=lim_bf16_g.atol, rtol=lim_bf16_g.rtol)
    with pytest.raises(AssertionError):
        torch.testing.assert_close(
            torch.zeros_like(dw_bf).float(), dw_ref, atol=lim_bf16_g.atol, rtol=lim_bf16_g.rtol
        )


@pytest.mark.parametrize("k_in,n_out", WAN_FFN_SHAPES)
def test_wan_ffn_up_gelu_invariance_and_repeatability(k_in, n_out, monkeypatch):
    g = torch.Generator(device="cuda").manual_seed(999 + k_in)
    x = (torch.randn((128, k_in), device="cuda", generator=g) / math.sqrt(k_in)).bfloat16()
    w = torch.randn((n_out, k_in), device="cuda", generator=g).bfloat16()
    b = (torch.randn((n_out,), device="cuda", generator=g) * 0.05).bfloat16()
    dy = (torch.randn((128, n_out), device="cuda", generator=g) / math.sqrt(n_out)).bfloat16()

    # Exact repeatability of forward and all three gradients.
    def _run_once(inp, grad_out):
        xi = inp.clone().requires_grad_(True)
        wi = w.clone().requires_grad_(True)
        bi = b.clone().requires_grad_(True)
        yi = wan_ffn_up_gelu(xi, wi, bi)
        dxi, dwi, dbi = torch.autograd.grad(yi, (xi, wi, bi), grad_out)
        return yi.detach(), dxi, dwi, dbi

    r1 = _run_once(x, dy)
    r2 = _run_once(x, dy)
    for a, c in zip(r1, r2, strict=True):
        _assert_bytes(a, c)

    # Single row alone matches the same row inside a 128-row batch bitwise (forward and dx).
    for idx in (0, 17, 63, 127):
        ys, dxs, _, _ = _run_once(x[idx : idx + 1], dy[idx : idx + 1])
        _assert_bytes(ys, r1[0][idx : idx + 1])
        _assert_bytes(dxs, r1[1][idx : idx + 1])

    # Inference must skip the FP32 pre-activation even with trainable weights.
    forward = triton_ops.ffn_up_gelu_forward
    observed = []

    def record_pre(*args, **kwargs):
        y, pre = forward(*args, **kwargs)
        observed.append((kwargs["emit_pre"], pre))
        return y, pre

    monkeypatch.setattr(triton_ops, "ffn_up_gelu_forward", record_pre)
    with torch.no_grad():
        _assert_bytes(wan_ffn_up_gelu(x, w.requires_grad_(), b), r1[0])
    assert observed == [(False, None)]


@pytest.mark.parametrize("seq_len,width", WAN_TEXT_PROJ_SHAPES)
def test_wan_gelu_tanh_text_projection(seq_len, width):
    g = torch.Generator(device="cuda").manual_seed(seq_len + width)
    x = torch.randn((2, seq_len, width), device="cuda", generator=g).bfloat16()
    dy = torch.randn_like(x)

    x_bf = x.clone().requires_grad_(True)
    y_bf = wan_gelu_tanh(x_bf, out_dtype=torch.bfloat16)
    (dx_bf,) = torch.autograd.grad(y_bf, (x_bf,), dy)

    x_f = x.float().requires_grad_(True)
    y_f32 = wan_gelu_tanh(x_f, out_dtype=torch.float32)
    (dx_f32,) = torch.autograd.grad(y_f32, (x_f,), dy.float())

    _assert_bytes(y_bf.detach(), y_f32.detach().bfloat16())

    x_d = x.double().requires_grad_(True)
    y_ref = wan_gelu_tanh_reference_fp64(x_d)
    (dx_ref,) = torch.autograd.grad(y_ref, (x_d,), dy.double())

    lim_bf16 = _limit("elementwise", torch.bfloat16)
    lim_f32 = _limit("elementwise", torch.float32)
    lim_bf16_g = _limit("elementwise", torch.bfloat16, gradient=True)
    lim_f32_g = _limit("elementwise", torch.float32, gradient=True)

    torch.testing.assert_close(y_bf.float(), y_ref.float(), atol=lim_bf16.atol, rtol=lim_bf16.rtol)
    torch.testing.assert_close(y_f32, y_ref.float(), atol=lim_f32.atol, rtol=lim_f32.rtol)
    torch.testing.assert_close(
        dx_bf.float(), dx_ref.float(), atol=lim_bf16_g.atol, rtol=lim_bf16_g.rtol
    )
    torch.testing.assert_close(dx_f32, dx_ref.float(), atol=lim_f32_g.atol, rtol=lim_f32_g.rtol)


def test_wan_gelu_tanh_64bit_offsets():
    """Merged CFG for four wan13-long samples crosses the signed int32 offset limit."""
    shape = (8, 32_760, 8_960)
    required = 4 * math.prod(shape) * torch.bfloat16.itemsize + 2**30
    if torch.cuda.mem_get_info()[0] < required:
        pytest.skip(f"needs {required / 2**30:.1f} GiB free for wan13-long merged CFG")

    g = torch.Generator(device="cuda").manual_seed(1352)
    x = torch.randn(shape, device="cuda", dtype=torch.bfloat16, generator=g).requires_grad_()
    dy = torch.randn(shape, device="cuda", dtype=torch.bfloat16, generator=g)
    y = wan_gelu_tanh(x)
    (dx,) = torch.autograd.grad(y, x, dy)

    # Replay the boundary and tail at small offsets without another full-size allocation.
    for window in (slice(2**31 - 1024, 2**31 + 1024), slice(-1024, None)):
        xs = x.flatten()[window]
        ys = wan_gelu_tanh(xs)
        (dxs,) = torch.autograd.grad(ys, xs, dy.flatten()[window])
        _assert_bytes(y.flatten()[window], ys)
        _assert_bytes(dx.flatten()[window], dxs)


def test_wan_ffn_up_gelu_rejects_exact_gelu_and_early_bias_cast():
    g = torch.Generator(device="cuda").manual_seed(77)
    x = (torch.randn((16, 1536), device="cuda", generator=g) / math.sqrt(1536)).bfloat16()
    w = torch.randn((8960, 1536), device="cuda", generator=g).bfloat16()
    b = (torch.randn((8960,), device="cuda", generator=g) * 0.25).bfloat16()

    ref_f32 = wan_ffn_up_gelu_reference_fp64(x, w, b).float()
    strict_f32 = wan_ffn_up_gelu(x, w, b, out_dtype=torch.float32)
    lim_f32 = _limit("reduction", torch.float32)
    torch.testing.assert_close(strict_f32, ref_f32, atol=lim_f32.atol, rtol=lim_f32.rtol)

    # Negative control 1: exact GELU instead of tanh-approximate GELU fails FP32 pre-rounding.
    pre_f32 = F.linear(x.float(), w.float(), b.float())
    wrong_exact = F.gelu(pre_f32, approximate="none")
    assert not torch.allclose(wrong_exact, ref_f32, atol=lim_f32.atol, rtol=lim_f32.rtol)

    # Negative control 2: casting matmul output to BF16 before adding bias fails FP32 pre-rounding.
    mm_bf16 = F.linear(x.float(), w.float()).bfloat16().float()
    wrong_bias = F.gelu(mm_bf16 + b.float(), approximate="tanh")
    assert not torch.allclose(wrong_bias, ref_f32, atol=lim_f32.atol, rtol=lim_f32.rtol)

    # Negative control 3: standalone exact GELU also fails elementwise FP32 check.
    z = torch.linspace(-2.5, 2.5, 1024, device="cuda", dtype=torch.float32)
    lim_elem = _limit("elementwise", torch.float32)
    assert torch.allclose(
        wan_gelu_tanh(z, out_dtype=torch.float32),
        wan_gelu_tanh_reference_fp64(z).float(),
        atol=lim_elem.atol,
        rtol=lim_elem.rtol,
    )
    assert not torch.allclose(
        F.gelu(z, approximate="none"),
        wan_gelu_tanh_reference_fp64(z).float(),
        atol=lim_elem.atol,
        rtol=lim_elem.rtol,
    )


def test_wan_ffn_up_gelu_shape_mismatch_rejected():
    x = torch.zeros((4, 1536), device="cuda", dtype=torch.bfloat16)
    w = torch.zeros((8960, 1024), device="cuda", dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="reduction dimension mismatch"):
        wan_ffn_up_gelu(x, w)
