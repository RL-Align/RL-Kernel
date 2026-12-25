# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Tests for Wan 2.1/2.2 unmerged LoRA linear & fused QKV (RFC #1352 row 13).

WS1 accuracy tier: ``reduction`` (BF16: atol=5e-2, rtol=2e-2; FP32: atol=1e-4, rtol=1e-4).
"""

from __future__ import annotations

import pytest
import torch

from rl_engine.backends.cuda.gemm import wan_lora_linear as wll
from rl_engine.backends.cuda.gemm import wan_token_linear as wtl
from rl_engine.reference.gemm.wan_lora_linear import (
    validate_wan_lora_linear,
    wan_lora_ffn_up_gelu_reference_fp32,
    wan_lora_linear_reference_fp32,
)

WS1_RED_BF16 = dict(atol=5.0e-2, rtol=2.0e-2)
WS1_RED_FP32 = dict(atol=1.0e-4, rtol=1.0e-4)
NON_POW2_SCALE = 3.0 / 7.0


def _bits(t: torch.Tensor) -> torch.Tensor:
    return t.view(torch.int16 if t.dtype == torch.bfloat16 else torch.int32)


def _rms(t: torch.Tensor) -> float:
    return float(t.float().pow(2).mean().sqrt().item())


def _require_cuda() -> None:
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")


def _make_lora_inputs(
    m: int,
    k: int,
    n: int,
    rank: int,
    *,
    lora_dtype: torch.dtype,
    bias_dtype: torch.dtype | None,
    seed: int,
):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    x = (torch.randn((m, k), generator=gen, device="cuda", dtype=torch.float32) * (k**-0.5)).to(
        torch.bfloat16
    )
    w = torch.randn((n, k), generator=gen, device="cuda", dtype=torch.bfloat16)
    a = (torch.randn((rank, k), generator=gen, device="cuda", dtype=torch.float32) * 0.5).to(
        lora_dtype
    )
    b = (torch.randn((n, rank), generator=gen, device="cuda", dtype=torch.float32) * 0.5).to(
        lora_dtype
    )
    bias = (
        (torch.randn((n,), generator=gen, device="cuda", dtype=torch.float32) * 0.25).to(bias_dtype)
        if bias_dtype is not None
        else None
    )
    dy = torch.randn((m, n), generator=gen, device="cuda", dtype=torch.bfloat16)
    return x, w, a, b, bias, dy


class TestValidation:
    def test_rejects_invalid_lora_inputs(self) -> None:
        x = torch.zeros(4, 16, dtype=torch.bfloat16)
        w = torch.zeros(32, 16, dtype=torch.bfloat16)
        a = torch.zeros(8, 16, dtype=torch.float32)
        b = torch.zeros(32, 8, dtype=torch.float32)
        assert validate_wan_lora_linear(x, w, a, b, NON_POW2_SCALE) == (
            4,
            16,
            32,
            8,
            torch.bfloat16,
        )
        with pytest.raises(ValueError, match="finite"):
            validate_wan_lora_linear(x, w, a, b, float("nan"))
        with pytest.raises(ValueError, match="ranks"):
            validate_wan_lora_linear(x, w, a, torch.zeros(32, 4, dtype=torch.float32), 0.5)
        with pytest.raises(TypeError, match="bfloat16"):
            validate_wan_lora_linear(x.float(), w, a, b, 0.5)


@pytest.mark.parametrize(("m", "k", "n"), [(128, 1536, 1536), (64, 3072, 3072)])
@pytest.mark.parametrize("lora_dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("bias_dtype", [None, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("gemm", ["fast", "ieee"])
def test_lora_linear_accuracy_and_frozen_base_grads(
    m: int, k: int, n: int, lora_dtype: torch.dtype, bias_dtype: torch.dtype | None, gemm: str
) -> None:
    _require_cuda()
    x0, w0, a0, b0, bias0, dy = _make_lora_inputs(
        m, k, n, 16, lora_dtype=lora_dtype, bias_dtype=bias_dtype, seed=m + k + n
    )

    x_ref = x0.detach().float().requires_grad_(True)
    w_ref = w0.detach().float().requires_grad_(False)
    a_ref = a0.detach().float().requires_grad_(True)
    b_ref = b0.detach().float().requires_grad_(True)
    bias_ref = bias0.detach().float() if bias0 is not None else None
    y_ref = wan_lora_linear_reference_fp32(x_ref, w_ref, a_ref, b_ref, NON_POW2_SCALE, bias_ref)
    y_ref.backward(dy.float())

    # Frozen base: w.grad and bias.grad must stay None.
    x = x0.clone().requires_grad_(True)
    w = w0.clone().requires_grad_(False)
    a = a0.clone().requires_grad_(True)
    b = b0.clone().requires_grad_(True)
    bias = bias0.clone().requires_grad_(False) if bias0 is not None else None
    y = wll.wan_lora_linear(x, w, a, b, NON_POW2_SCALE, bias, gemm=gemm)
    y.backward(dy)

    y_f = wll.wan_lora_linear(
        x0, w0, a0, b0, NON_POW2_SCALE, bias0, out_dtype=torch.float32, gemm=gemm
    )
    torch.testing.assert_close(y_f, y_ref.detach(), **WS1_RED_FP32)
    assert torch.equal(_bits(y.detach()), _bits(y_f.to(torch.bfloat16)))
    assert w.grad is None
    assert bias is None or bias.grad is None

    torch.testing.assert_close(y.float(), y_ref.detach(), **WS1_RED_BF16)
    torch.testing.assert_close(x.grad.float(), x_ref.grad, **WS1_RED_BF16)
    a_tol = WS1_RED_FP32 if lora_dtype == torch.float32 else WS1_RED_BF16
    a_s, b_s = _rms(a_ref.grad), _rms(b_ref.grad)
    torch.testing.assert_close(a.grad.float() / a_s, a_ref.grad / a_s, **a_tol)
    torch.testing.assert_close(b.grad.float() / b_s, b_ref.grad / b_s, **a_tol)


@pytest.mark.parametrize(("m", "k", "n"), [(128, 1536, 8960), (64, 3072, 14336)])
@pytest.mark.parametrize("gemm", ["fast", "ieee"])
def test_lora_ffn_up_gelu_and_zero_b_exact_base(m: int, k: int, n: int, gemm: str) -> None:
    _require_cuda()
    x0, w0, a0, b0, bias0, dy = _make_lora_inputs(
        m, k, n, 16, lora_dtype=torch.float32, bias_dtype=torch.float32, seed=k + n
    )
    # Zero-B gives exact base output bitwise for wan_lora_linear.
    b_zero = torch.zeros_like(b0)
    y_lora_zero = wll.wan_lora_linear(x0, w0, a0, b_zero, NON_POW2_SCALE, bias0, gemm=gemm)
    y_base = wtl.wan_token_linear(x0, w0, bias0)
    assert torch.equal(_bits(y_lora_zero), _bits(y_base))

    # Zero-B FFN-up+GELU matches merged Row 08's wan_ffn_up_gelu (no premature BF16 round).
    from rl_engine.backends.cuda.gemm.wan_ffn_up_gelu import wan_ffn_up_gelu

    y_ffn_lora_zero = wll.wan_lora_ffn_up_gelu(
        x0, w0, a0, b_zero, NON_POW2_SCALE, bias0, out_dtype=torch.float32, gemm=gemm
    )
    y_ffn_base = wan_ffn_up_gelu(x0, w0, bias0, out_dtype=torch.float32)
    torch.testing.assert_close(y_ffn_lora_zero, y_ffn_base, **WS1_RED_FP32)

    # wan_lora_ffn_up_gelu matches FP32 reference on pre-rounding output and gradients.
    x_ref = x0.detach().float().requires_grad_(True)
    a_ref = a0.detach().float().requires_grad_(True)
    b_ref = b0.detach().float().requires_grad_(True)
    y_ref = wan_lora_ffn_up_gelu_reference_fp32(
        x_ref, w0.float(), a_ref, b_ref, NON_POW2_SCALE, bias0.float()
    )
    y_ref.backward(dy.float())

    x = x0.clone().requires_grad_(True)
    a = a0.clone().requires_grad_(True)
    b = b0.clone().requires_grad_(True)
    y = wll.wan_lora_ffn_up_gelu(x, w0, a, b, NON_POW2_SCALE, bias0, gemm=gemm)
    y.backward(dy)
    y_f = wll.wan_lora_ffn_up_gelu(
        x0, w0, a0, b0, NON_POW2_SCALE, bias0, out_dtype=torch.float32, gemm=gemm
    )
    torch.testing.assert_close(y_f, y_ref.detach(), **WS1_RED_FP32)
    assert torch.equal(_bits(y.detach()), _bits(y_f.to(torch.bfloat16)))
    if gemm == "fast":
        dx_s = _rms(x_ref.grad)
        torch.testing.assert_close(x.grad.float() / dx_s, x_ref.grad / dx_s, **WS1_RED_BF16)
    else:
        torch.testing.assert_close(x.grad.float(), x_ref.grad, **WS1_RED_BF16)
    a_s, b_s = _rms(a_ref.grad), _rms(b_ref.grad)
    tol_ab = WS1_RED_BF16 if gemm == "fast" else WS1_RED_FP32
    torch.testing.assert_close(a.grad / a_s, a_ref.grad / a_s, **tol_ab)
    torch.testing.assert_close(b.grad / b_s, b_ref.grad / b_s, **tol_ab)


def test_fused_qkv_matches_three_separate_lora_linears_bitwise() -> None:
    _require_cuda()
    m, k, h = 128, 1536, 1536
    x0, w_q, a_q, b_q, bias_q, dy = _make_lora_inputs(
        m, k, h, 16, lora_dtype=torch.float32, bias_dtype=torch.float32, seed=11
    )
    _, w_k, a_k, b_k, bias_k, _ = _make_lora_inputs(
        m, k, h, 16, lora_dtype=torch.float32, bias_dtype=torch.float32, seed=22
    )
    _, w_v, a_v, b_v, bias_v, _ = _make_lora_inputs(
        m, k, h, 16, lora_dtype=torch.float32, bias_dtype=torch.float32, seed=33
    )
    dy_qkv = torch.randn((m, 3 * h), device="cuda", dtype=torch.bfloat16)
    w_qkv = torch.cat([w_q, w_k, w_v], dim=0).contiguous()
    bias_qkv = torch.cat([bias_q, bias_k, bias_v], dim=0).contiguous()

    scales = (3.0 / 7.0, 5.0 / 11.0, 2.0 / 9.0)
    # Three separate calls
    xs = x0.clone().requires_grad_(True)
    aqs, bqs = a_q.clone().requires_grad_(True), b_q.clone().requires_grad_(True)
    aks, bks = a_k.clone().requires_grad_(True), b_k.clone().requires_grad_(True)
    avs, bvs = a_v.clone().requires_grad_(True), b_v.clone().requires_grad_(True)
    yq = wll.wan_lora_linear(xs, w_q, aqs, bqs, scales[0], bias_q)
    yk = wll.wan_lora_linear(xs, w_k, aks, bks, scales[1], bias_k)
    yv = wll.wan_lora_linear(xs, w_v, avs, bvs, scales[2], bias_v)
    y_sep = torch.cat([yq, yk, yv], dim=-1)
    y_sep.backward(dy_qkv)

    # Fused QKV call
    xf = x0.clone().requires_grad_(True)
    aqf, bqf = a_q.clone().requires_grad_(True), b_q.clone().requires_grad_(True)
    akf, bkf = a_k.clone().requires_grad_(True), b_k.clone().requires_grad_(True)
    avf, bvf = a_v.clone().requires_grad_(True), b_v.clone().requires_grad_(True)
    y_fused = wll.wan_lora_qkv_linear(
        xf, w_qkv, (aqf, akf, avf), (bqf, bkf, bvf), scales, bias_qkv, splits=(h, h, h)
    )
    y_fused.backward(dy_qkv)

    assert torch.equal(_bits(y_fused.detach()), _bits(y_sep.detach()))
    assert torch.equal(_bits(aqf.grad), _bits(aqs.grad))
    assert torch.equal(_bits(bqf.grad), _bits(bqs.grad))
    assert torch.equal(_bits(akf.grad), _bits(aks.grad))
    assert torch.equal(_bits(bkf.grad), _bits(bks.grad))
    assert torch.equal(_bits(avf.grad), _bits(avs.grad))
    assert torch.equal(_bits(bvf.grad), _bits(bvs.grad))


def test_scale_folding_negative_control_and_batch_invariance() -> None:
    """Folding non-power-of-two scale into BF16 B on one side fails FP32 tier."""
    _require_cuda()
    m, k, n = 128, 1536, 1536
    x0, w0, a0, b0, bias0, dy = _make_lora_inputs(
        m, k, n, 16, lora_dtype=torch.bfloat16, bias_dtype=torch.float32, seed=777
    )
    y_good_f = wll.wan_lora_linear(x0, w0, a0, b0, NON_POW2_SCALE, bias0, out_dtype=torch.float32)
    b_folded = (b0.float() * NON_POW2_SCALE).to(torch.bfloat16)
    y_folded_f = wll.wan_lora_linear(x0, w0, a0, b_folded, 1.0, bias0, out_dtype=torch.float32)
    with pytest.raises(AssertionError):
        torch.testing.assert_close(y_folded_f, y_good_f, **WS1_RED_FP32)
    assert not torch.equal(_bits(y_good_f.to(torch.bfloat16)), _bits(y_folded_f.to(torch.bfloat16)))

    # Batch invariance: sample 2 alone vs inside batch of 4 is bitwise identical.
    x4 = x0[:4].clone().requires_grad_(True)
    y4 = wll.wan_lora_linear(x4, w0, a0, b0, NON_POW2_SCALE, bias0)
    y4.backward(dy[:4])
    x1 = x0[2:3].clone().requires_grad_(True)
    y1 = wll.wan_lora_linear(x1, w0, a0, b0, NON_POW2_SCALE, bias0)
    y1.backward(dy[2:3])
    assert torch.equal(_bits(y4[2:3].detach()), _bits(y1.detach()))
    assert torch.equal(_bits(x4.grad[2:3]), _bits(x1.grad))
