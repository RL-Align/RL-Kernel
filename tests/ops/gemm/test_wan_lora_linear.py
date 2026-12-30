# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Tests for Wan 2.1/2.2 unmerged LoRA linear & fused QKV (RFC #1352 row 13).

WS1 accuracy tier: ``reduction`` (BF16: atol=5e-2, rtol=2e-2; FP32: atol=1e-4, rtol=1e-4).
"""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from rl_engine.backends.cuda.gemm import wan_lora_linear as wll
from rl_engine.backends.cuda.gemm import wan_token_linear as wtl
from rl_engine.backends.shared.triton.gemm import wan_ffn_up_gelu as wffn_triton
from rl_engine.backends.shared.triton.gemm import wan_token_linear as wtl_triton
from rl_engine.ops.autograd.backward_runtime import (
    reset_backward_runtime,
    snapshot_backward_runtime,
)
from rl_engine.reference.gemm.wan_lora_linear import (
    validate_wan_lora_linear,
    wan_lora_ffn_up_gelu_reference_fp32,
    wan_lora_linear_reference_fp32,
)

WS1_RED_BF16 = dict(atol=5.0e-2, rtol=2.0e-2)
WS1_RED_FP32 = dict(atol=1.0e-4, rtol=1.0e-4)
NON_POW2_SCALE = 3.0 / 7.0

# Exact 2-way (pairwise) covering array for
# (shape[2], lora_dtype[2], bias_dtype[3], gemm[2]) — reduces 24 cases to 6.
PAIRWISE_LINEAR_CASES = [
    ((128, 1536, 1536), torch.bfloat16, None, "fast"),
    ((128, 1536, 1536), torch.float32, torch.bfloat16, "ieee"),
    ((128, 1536, 1536), torch.bfloat16, torch.float32, "ieee"),
    ((64, 3072, 3072), torch.float32, None, "ieee"),
    ((64, 3072, 3072), torch.bfloat16, torch.bfloat16, "fast"),
    ((64, 3072, 3072), torch.float32, torch.float32, "fast"),
]


def _bits(t: torch.Tensor) -> torch.Tensor:
    return t.view(torch.int16 if t.dtype == torch.bfloat16 else torch.int32)


def _rms(t: torch.Tensor) -> float:
    return float(t.float().pow(2).mean().sqrt().item())


def _require_cuda() -> None:
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")


def _require_cuda_quack() -> None:
    _require_cuda()
    if wtl.backend() != "quack":
        pytest.skip("needs quack backend")


def _contract_linear_ref_fp32(
    x: torch.Tensor,
    w: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    scale: float,
    bias: torch.Tensor | None,
    gemm: str,
) -> torch.Tensor:
    """Reference matching the op's declared rounding points (BF16 factors; fast z rounding)."""
    prev = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        xf = x.float()
        wf = w.float()
        bf = bias.float() if bias is not None else None
        base = F.linear(xf, wf, bf)
        a_bf16_f = a.to(torch.bfloat16).float()
        b_bf16_f = b.to(torch.bfloat16).float()
        z = F.linear(xf, a_bf16_f)
        if gemm == "fast":
            z = z.to(torch.bfloat16).float()
        return base + float(scale) * F.linear(z, b_bf16_f)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev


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
        with pytest.raises(ValueError, match="ranks"):
            validate_wan_lora_linear(
                x,
                w,
                torch.zeros(0, 16, dtype=torch.float32),
                torch.zeros(32, 0, dtype=torch.float32),
                0.5,
            )
        with pytest.raises(TypeError, match="bfloat16"):
            validate_wan_lora_linear(x.float(), w, a, b, 0.5)
        with pytest.raises(ValueError, match="unknown LoRA gemm mode"):
            wll.wan_lora_linear(x, w, a, b, 0.5, gemm="bogus")


@pytest.mark.parametrize(("shape", "lora_dtype", "bias_dtype", "gemm"), PAIRWISE_LINEAR_CASES)
def test_lora_linear_accuracy_and_frozen_base_grads(
    shape: tuple[int, int, int],
    lora_dtype: torch.dtype,
    bias_dtype: torch.dtype | None,
    gemm: str,
) -> None:
    _require_cuda()
    m, k, n = shape
    x0, w0, a0, b0, bias0, dy = _make_lora_inputs(
        m, k, n, 16, lora_dtype=lora_dtype, bias_dtype=bias_dtype, seed=m + k + n
    )

    x_ref = x0.detach().float().requires_grad_(True)
    w_ref = w0.detach().float().requires_grad_(False)
    a_ref = a0.detach().to(torch.bfloat16).float().requires_grad_(True)
    b_ref = b0.detach().to(torch.bfloat16).float().requires_grad_(True)
    bias_ref = bias0.detach().float() if bias0 is not None else None
    y_ref = wan_lora_linear_reference_fp32(x_ref, w_ref, a_ref, b_ref, NON_POW2_SCALE, bias_ref)
    y_ref.backward(dy.float())
    y_contract_f32 = _contract_linear_ref_fp32(x0, w0, a0, b0, NON_POW2_SCALE, bias0, gemm)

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
    if gemm == "ieee":
        torch.testing.assert_close(y_f, y_contract_f32, **WS1_RED_FP32)
    else:
        torch.testing.assert_close(y_f, y_contract_f32, **WS1_RED_BF16)
    assert torch.equal(_bits(y.detach()), _bits(y_f.to(torch.bfloat16)))
    assert w.grad is None
    assert bias is None or bias.grad is None
    assert a.grad.dtype == lora_dtype
    assert b.grad.dtype == lora_dtype

    y_s = _rms(y_ref.detach())
    dx_s = _rms(x_ref.grad)
    a_s, b_s = _rms(a_ref.grad), _rms(b_ref.grad)
    torch.testing.assert_close(y.float() / y_s, y_ref.detach() / y_s, **WS1_RED_BF16)
    torch.testing.assert_close(x.grad.float() / dx_s, x_ref.grad / dx_s, **WS1_RED_BF16)
    torch.testing.assert_close(a.grad.float() / a_s, a_ref.grad / a_s, **WS1_RED_BF16)
    torch.testing.assert_close(b.grad.float() / b_s, b_ref.grad / b_s, **WS1_RED_BF16)


@pytest.mark.parametrize(("m", "k", "n"), [(128, 1536, 8960), (64, 3072, 14336)])
@pytest.mark.parametrize("gemm", ["fast", "ieee"])
def test_lora_ffn_up_gelu_and_zero_b_exact_base(m: int, k: int, n: int, gemm: str) -> None:
    _require_cuda()
    from rl_engine.backends.cuda.gemm.wan_ffn_up_gelu import wan_ffn_up_gelu

    x0, w0, a0, b0, bias0, dy = _make_lora_inputs(
        m, k, n, 16, lora_dtype=torch.float32, bias_dtype=torch.float32, seed=k + n
    )
    # Zero-B gives exact base output bitwise for both wan_lora_linear and wan_lora_ffn_up_gelu.
    b_zero = torch.zeros_like(b0)
    y_lora_zero = wll.wan_lora_linear(x0, w0, a0, b_zero, NON_POW2_SCALE, bias0, gemm=gemm)
    y_base = wtl.wan_token_linear(x0, w0, bias0)
    assert torch.equal(_bits(y_lora_zero), _bits(y_base))

    for out_dt in (torch.float32, torch.bfloat16):
        y_ffn_lora_zero = wll.wan_lora_ffn_up_gelu(
            x0, w0, a0, b_zero, NON_POW2_SCALE, bias0, out_dtype=out_dt, gemm=gemm
        )
        y_ffn_base = wan_ffn_up_gelu(x0, w0, bias0, out_dtype=out_dt)
        assert torch.equal(_bits(y_ffn_lora_zero), _bits(y_ffn_base))

    # wan_lora_ffn_up_gelu matches contract pre-rounding output and pure-FP32 reference.
    x_ref = x0.detach().float().requires_grad_(True)
    a_ref = a0.detach().to(torch.bfloat16).float().requires_grad_(True)
    b_ref = b0.detach().to(torch.bfloat16).float().requires_grad_(True)
    y_ref = wan_lora_ffn_up_gelu_reference_fp32(
        x_ref, w0.float(), a_ref, b_ref, NON_POW2_SCALE, bias0.float()
    )
    y_ref.backward(dy.float())
    y_contract_f32 = F.gelu(
        _contract_linear_ref_fp32(x0, w0, a0, b0, NON_POW2_SCALE, bias0, gemm), approximate="tanh"
    )

    x = x0.clone().requires_grad_(True)
    a = a0.clone().requires_grad_(True)
    b = b0.clone().requires_grad_(True)
    y = wll.wan_lora_ffn_up_gelu(x, w0, a, b, NON_POW2_SCALE, bias0, gemm=gemm)
    y.backward(dy)
    y_f = wll.wan_lora_ffn_up_gelu(
        x0, w0, a0, b0, NON_POW2_SCALE, bias0, out_dtype=torch.float32, gemm=gemm
    )
    if gemm == "ieee":
        torch.testing.assert_close(y_f, y_contract_f32, **WS1_RED_FP32)
    else:
        torch.testing.assert_close(y_f, y_contract_f32, **WS1_RED_BF16)
    assert torch.equal(_bits(y.detach()), _bits(y_f.to(torch.bfloat16)))
    assert a.grad.dtype == torch.float32 and b.grad.dtype == torch.float32
    y_s = _rms(y_ref.detach())
    torch.testing.assert_close(y.float() / y_s, y_ref.detach() / y_s, **WS1_RED_BF16)
    dx_s = _rms(x_ref.grad)
    torch.testing.assert_close(x.grad.float() / dx_s, x_ref.grad / dx_s, **WS1_RED_BF16)
    a_s, b_s = _rms(a_ref.grad), _rms(b_ref.grad)
    torch.testing.assert_close(a.grad / a_s, a_ref.grad / a_s, **WS1_RED_BF16)
    torch.testing.assert_close(b.grad / b_s, b_ref.grad / b_s, **WS1_RED_BF16)


@pytest.mark.parametrize("gemm", ["fast", "ieee"])
def test_fp32_factors_bitwise_equal_to_bf16_factors_and_fp32_grads(gemm: str) -> None:
    """FP32 factors are rounded once to BF16 internally while grads stay unrounded FP32."""
    _require_cuda()
    m, k, n = 128, 1536, 1536
    x0, w0, a_f32, b_f32, bias0, dy = _make_lora_inputs(
        m, k, n, 16, lora_dtype=torch.float32, bias_dtype=torch.float32, seed=4242
    )
    a_bf16 = a_f32.to(torch.bfloat16)
    b_bf16 = b_f32.to(torch.bfloat16)

    for fn in (wll.wan_lora_linear, wll.wan_lora_ffn_up_gelu):
        x1 = x0.clone().requires_grad_(True)
        a1 = a_f32.clone().requires_grad_(True)
        b1 = b_f32.clone().requires_grad_(True)
        y1 = fn(x1, w0, a1, b1, NON_POW2_SCALE, bias0, gemm=gemm)
        y1.backward(dy)

        x2 = x0.clone().requires_grad_(True)
        a2 = a_bf16.clone().requires_grad_(True)
        b2 = b_bf16.clone().requires_grad_(True)
        y2 = fn(x2, w0, a2, b2, NON_POW2_SCALE, bias0, gemm=gemm)
        y2.backward(dy)

        assert torch.equal(_bits(y1.detach()), _bits(y2.detach()))
        assert torch.equal(_bits(x1.grad), _bits(x2.grad))
        assert a1.grad.dtype == torch.float32 and b1.grad.dtype == torch.float32
        assert a2.grad.dtype == torch.bfloat16 and b2.grad.dtype == torch.bfloat16
        assert not torch.equal(a1.grad, a1.grad.to(torch.bfloat16).float())


@pytest.mark.parametrize("bias_dtype", [torch.float32, torch.bfloat16])
def test_fused_qkv_matches_three_separate_lora_linears_bitwise(bias_dtype: torch.dtype) -> None:
    _require_cuda()
    m, k, h = 128, 1536, 1536
    x0, w_q, a_q, b_q, bias_q, dy = _make_lora_inputs(
        m, k, h, 16, lora_dtype=torch.float32, bias_dtype=bias_dtype, seed=11
    )
    _, w_k, a_k, b_k, bias_k, _ = _make_lora_inputs(
        m, k, h, 16, lora_dtype=torch.float32, bias_dtype=bias_dtype, seed=22
    )
    _, w_v, a_v, b_v, bias_v, _ = _make_lora_inputs(
        m, k, h, 16, lora_dtype=torch.float32, bias_dtype=bias_dtype, seed=33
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

    # Compare fused x.grad against pure FP32 QKV reference (catches missing Q/K/V LoRA dx).
    x_ref = x0.detach().float().requires_grad_(True)
    y_ref_q = wan_lora_linear_reference_fp32(
        x_ref, w_q.float(), a_q.float(), b_q.float(), scales[0], bias_q.float()
    )
    y_ref_k = wan_lora_linear_reference_fp32(
        x_ref, w_k.float(), a_k.float(), b_k.float(), scales[1], bias_k.float()
    )
    y_ref_v = wan_lora_linear_reference_fp32(
        x_ref, w_v.float(), a_v.float(), b_v.float(), scales[2], bias_v.float()
    )
    torch.cat([y_ref_q, y_ref_k, y_ref_v], dim=-1).backward(dy_qkv.float())
    dx_s = _rms(x_ref.grad)
    torch.testing.assert_close(xf.grad.float() / dx_s, x_ref.grad / dx_s, **WS1_RED_BF16)

    # Dropping V's LoRA contribution must fail clearly.
    x_nov = x0.detach().float().requires_grad_(True)
    y_nov_v = wan_lora_linear_reference_fp32(
        x_nov, w_v.float(), a_v.float(), torch.zeros_like(b_v).float(), scales[2], bias_v.float()
    )
    torch.cat(
        [
            wan_lora_linear_reference_fp32(
                x_nov, w_q.float(), a_q.float(), b_q.float(), scales[0], bias_q.float()
            ),
            wan_lora_linear_reference_fp32(
                x_nov, w_k.float(), a_k.float(), b_k.float(), scales[1], bias_k.float()
            ),
            y_nov_v,
        ],
        dim=-1,
    ).backward(dy_qkv.float())
    with pytest.raises(AssertionError):
        torch.testing.assert_close(xf.grad.float() / dx_s, x_nov.grad / dx_s, **WS1_RED_BF16)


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


@pytest.mark.parametrize("gemm", ["fast", "ieee"])
def test_lora_bias_grad_matches_fp64_and_qkv_split_bitwise(gemm: str) -> None:
    """Regression test: bias.requires_grad=True routes through triton_dbias cleanly."""
    _require_cuda()
    m, k, h = 64, 1536, 1536
    x0, w_q, a_q, b_q, bias_q, dy = _make_lora_inputs(
        m, k, h, 16, lora_dtype=torch.float32, bias_dtype=torch.float32, seed=101
    )
    _, w_k, a_k, b_k, bias_k, _ = _make_lora_inputs(
        m, k, h, 16, lora_dtype=torch.float32, bias_dtype=torch.float32, seed=202
    )
    _, w_v, a_v, b_v, bias_v, _ = _make_lora_inputs(
        m, k, h, 16, lora_dtype=torch.float32, bias_dtype=torch.float32, seed=303
    )

    # 1. wan_lora_linear with bias.requires_grad=True
    bq = bias_q.clone().requires_grad_(True)
    y_lin = wll.wan_lora_linear(x0, w_q, a_q, b_q, NON_POW2_SCALE, bq, gemm=gemm)
    y_lin.backward(dy)
    assert bq.grad is not None and torch.isfinite(bq.grad).all()
    b_ref = dy.double().sum(dim=0)
    b_s = _rms(b_ref.float())
    torch.testing.assert_close(bq.grad.float() / b_s, b_ref.float() / b_s, **WS1_RED_FP32)

    # 2. wan_lora_qkv_linear bias.grad bitwise equal to 3 separate calls
    dy_qkv = torch.randn((m, 3 * h), device="cuda", dtype=torch.bfloat16)
    bqs = bias_q.clone().requires_grad_(True)
    bks = bias_k.clone().requires_grad_(True)
    bvs = bias_v.clone().requires_grad_(True)
    y_sep = torch.cat(
        [
            wll.wan_lora_linear(x0, w_q, a_q, b_q, NON_POW2_SCALE, bqs, gemm=gemm),
            wll.wan_lora_linear(x0, w_k, a_k, b_k, NON_POW2_SCALE, bks, gemm=gemm),
            wll.wan_lora_linear(x0, w_v, a_v, b_v, NON_POW2_SCALE, bvs, gemm=gemm),
        ],
        dim=-1,
    )
    y_sep.backward(dy_qkv)

    w_qkv = torch.cat([w_q, w_k, w_v], dim=0).contiguous()
    b_qkv = torch.cat([bias_q, bias_k, bias_v], dim=0).contiguous().requires_grad_(True)
    y_fused = wll.wan_lora_qkv_linear(
        x0,
        w_qkv,
        (a_q, a_k, a_v),
        (b_q, b_k, b_v),
        NON_POW2_SCALE,
        b_qkv,
        splits=(h, h, h),
        gemm=gemm,
    )
    y_fused.backward(dy_qkv)
    assert b_qkv.grad is not None and torch.isfinite(b_qkv.grad).all()
    b_sep_cat = torch.cat([bqs.grad, bks.grad, bvs.grad], dim=0)
    assert torch.equal(_bits(b_qkv.grad), _bits(b_sep_cat))

    # 3. wan_lora_ffn_up_gelu with bias.requires_grad=True
    n_ffn = 256
    xf, wf, af, bf, bias_f, dy_f = _make_lora_inputs(
        m, k, n_ffn, 16, lora_dtype=torch.float32, bias_dtype=torch.float32, seed=404
    )
    bias_fg = bias_f.clone().requires_grad_(True)
    y_ffn = wll.wan_lora_ffn_up_gelu(xf, wf, af, bf, NON_POW2_SCALE, bias_fg, gemm=gemm)
    y_ffn.backward(dy_f)
    assert bias_fg.grad is not None and torch.isfinite(bias_fg.grad).all()
    bias_ref = bias_f.double().requires_grad_(True)
    af_d = af.to(torch.bfloat16).double()
    bf_d = bf.to(torch.bfloat16).double()
    z_d = F.linear(xf.double(), af_d)
    if gemm == "fast":
        z_d = z_d.to(torch.bfloat16).double()
    pre_d = F.linear(xf.double(), wf.double(), bias_ref) + NON_POW2_SCALE * F.linear(z_d, bf_d)
    y_ref = F.gelu(pre_d, approximate="tanh")
    y_ref.backward(dy_f.double())
    bf_s = _rms(bias_ref.grad.float())
    tol = WS1_RED_BF16 if gemm == "fast" else WS1_RED_FP32
    torch.testing.assert_close(bias_fg.grad.float() / bf_s, bias_ref.grad.float() / bf_s, **tol)


class TestBackwardProvenance:
    def test_fast_mixed_shape_records_each_dispatch(self) -> None:
        _require_cuda_quack()
        m, k, n, r = 128, 1536, 8960, 64
        x0, w0, a0, b0, bias0, dy = _make_lora_inputs(
            m, k, n, r, lora_dtype=torch.float32, bias_dtype=torch.float32, seed=555
        )
        # No bias grad: 6 GEMM dispatches (dz, d_b, d_a, lora_dx, fused gemm_add d_x, d_w).
        reset_backward_runtime()
        x = x0.clone().requires_grad_(True)
        w = w0.clone().requires_grad_(True)
        a = a0.clone().requires_grad_(True)
        b = b0.clone().requires_grad_(True)
        wll.wan_lora_linear(x, w, a, b, NON_POW2_SCALE, bias0, gemm="fast").backward(dy)
        rec = snapshot_backward_runtime()["wan_lora_linear"]
        assert rec["family"] == "cuda"
        expected_q = wtl.QUACK_KERNEL_ID
        expected_qadd = (
            wll.QUACK_GEMM_ADD_KERNEL_ID if wll._quack_gemm_add() is not None else expected_q
        )
        assert rec["kernel_ids"] == [
            expected_q,
            expected_q,
            expected_q,
            expected_q,
            expected_qadd,
            expected_q,
        ]

        # With bias grad: adds triton_dbias -> family becomes "triton".
        reset_backward_runtime()
        x = x0.clone().requires_grad_(True)
        w = w0.clone().requires_grad_(True)
        a = a0.clone().requires_grad_(True)
        b = b0.clone().requires_grad_(True)
        bi = bias0.clone().requires_grad_(True)
        wll.wan_lora_linear(x, w, a, b, NON_POW2_SCALE, bi, gemm="fast").backward(dy)
        rec_b = snapshot_backward_runtime()["wan_lora_linear"]
        assert rec_b["family"] == "triton"
        assert rec_b["kernel_ids"] == rec["kernel_ids"] + [wtl_triton.TRITON_DBIAS_KERNEL_ID]

    def test_ffn_up_fast_records_gelu_and_all_gemms(self) -> None:
        _require_cuda_quack()
        x0, w0, a0, b0, bias0, dy = _make_lora_inputs(
            128, 1536, 8960, 64, lora_dtype=torch.float32, bias_dtype=torch.float32, seed=556
        )
        reset_backward_runtime()
        wll.wan_lora_ffn_up_gelu(
            x0.clone().requires_grad_(True),
            w0.clone().requires_grad_(True),
            a0.clone().requires_grad_(True),
            b0.clone().requires_grad_(True),
            NON_POW2_SCALE,
            bias0.clone().requires_grad_(True),
            gemm="fast",
        ).backward(dy)
        rec = snapshot_backward_runtime()["wan_lora_ffn_up_gelu"]
        assert rec["family"] == "triton"
        expected_q = wtl.QUACK_KERNEL_ID
        expected_qadd = (
            wll.QUACK_GEMM_ADD_KERNEL_ID if wll._quack_gemm_add() is not None else expected_q
        )
        assert rec["kernel_ids"] == [
            wffn_triton.KERNEL_ID,
            expected_q,
            expected_q,
            expected_q,
            expected_q,
            expected_qadd,
            expected_q,
            wtl_triton.TRITON_DBIAS_KERNEL_ID,
        ]

    def test_ieee_mode_records_triton_ieee_gemms(self) -> None:
        _require_cuda()
        x0, w0, a0, b0, bias0, dy = _make_lora_inputs(
            64, 1536, 256, 16, lora_dtype=torch.float32, bias_dtype=torch.float32, seed=557
        )
        # BF16 output/dy with gemm="ieee": 4 LoRA GEMMs use TRITON_IEEE_KERNEL_ID,
        # 2 base GEMMs use Row 07 BF16 path (quack when TMA-aligned), plus dbias.
        reset_backward_runtime()
        wll.wan_lora_linear(
            x0.clone().requires_grad_(True),
            w0.clone().requires_grad_(True),
            a0.clone().requires_grad_(True),
            b0.clone().requires_grad_(True),
            NON_POW2_SCALE,
            bias0.clone().requires_grad_(True),
            gemm="ieee",
        ).backward(dy)
        rec = snapshot_backward_runtime()["wan_lora_linear"]
        assert rec["family"] == "triton"
        assert rec["kernel_ids"][:4] == [wtl_triton.TRITON_IEEE_KERNEL_ID] * 4
        assert rec["kernel_ids"][-1] == wtl_triton.TRITON_DBIAS_KERNEL_ID
        assert len(rec["kernel_ids"]) == 7

        # FP32 output/dy with gemm="ieee": ALL 6 GEMMs use TRITON_IEEE_KERNEL_ID.
        reset_backward_runtime()
        wll.wan_lora_linear(
            x0.clone().requires_grad_(True),
            w0.clone().requires_grad_(True),
            a0.clone().requires_grad_(True),
            b0.clone().requires_grad_(True),
            NON_POW2_SCALE,
            bias0.clone().requires_grad_(True),
            out_dtype=torch.float32,
            gemm="ieee",
        ).backward(dy.float())
        rec_f32 = snapshot_backward_runtime()["wan_lora_linear"]
        assert rec_f32["family"] == "triton"
        assert rec_f32["kernel_ids"] == [wtl_triton.TRITON_IEEE_KERNEL_ID] * 6 + [
            wtl_triton.TRITON_DBIAS_KERNEL_ID
        ]

        # FFN-up IEEE: gelu_tanh_backward + ALL 6 GEMMs IEEE + dbias.
        reset_backward_runtime()
        wll.wan_lora_ffn_up_gelu(
            x0.clone().requires_grad_(True),
            w0.clone().requires_grad_(True),
            a0.clone().requires_grad_(True),
            b0.clone().requires_grad_(True),
            NON_POW2_SCALE,
            bias0.clone().requires_grad_(True),
            gemm="ieee",
        ).backward(dy)
        rec_f = snapshot_backward_runtime()["wan_lora_ffn_up_gelu"]
        assert rec_f["family"] == "triton"
        assert rec_f["kernel_ids"] == [wffn_triton.KERNEL_ID] + [
            wtl_triton.TRITON_IEEE_KERNEL_ID
        ] * 6 + [wtl_triton.TRITON_DBIAS_KERNEL_ID]

        # QKV IEEE with FP32 dy: 3 * 4 LoRA + 3 base d_x + 1 d_w + 1 dbias = 16 IEEE + 1 dbias.
        h = 128
        xq, wq, aq, bq, bq_bias, dyq = _make_lora_inputs(
            32, 256, 3 * h, 16, lora_dtype=torch.float32, bias_dtype=torch.float32, seed=558
        )
        as_q = tuple(aq.clone().requires_grad_(True) for _ in range(3))
        bs_q = tuple(bq[:h].clone().requires_grad_(True) for _ in range(3))
        reset_backward_runtime()
        wll.wan_lora_qkv_linear(
            xq.clone().requires_grad_(True),
            wq.clone().requires_grad_(True),
            as_q,
            bs_q,
            NON_POW2_SCALE,
            bq_bias.clone().requires_grad_(True),
            splits=(h, h, h),
            out_dtype=torch.float32,
            gemm="ieee",
        ).backward(dyq.float())
        rec_q = snapshot_backward_runtime()["wan_lora_qkv_linear"]
        assert rec_q["family"] == "triton"
        assert rec_q["kernel_ids"] == [wtl_triton.TRITON_IEEE_KERNEL_ID] * 16 + [
            wtl_triton.TRITON_DBIAS_KERNEL_ID
        ]

    def test_layout_fallback_records_mixed_triton_and_quack(self, monkeypatch) -> None:
        _require_cuda_quack()
        # rank=4 makes LoRA B/z/dz stride % 8 != 0 (Triton fallback) while W/X/d_pre stay TMA.
        x0, w0, a0, b0, _, dy = _make_lora_inputs(
            128, 1536, 8960, 4, lora_dtype=torch.float32, bias_dtype=None, seed=559
        )
        reset_backward_runtime()
        wll.wan_lora_linear(
            x0.clone().requires_grad_(True),
            w0.clone().requires_grad_(True),
            a0.clone().requires_grad_(True),
            b0.clone().requires_grad_(True),
            NON_POW2_SCALE,
            None,
            gemm="fast",
        ).backward(dy)
        rec = snapshot_backward_runtime()["wan_lora_linear"]
        expected_q = wtl.QUACK_KERNEL_ID
        expected_qadd = (
            wll.QUACK_GEMM_ADD_KERNEL_ID if wll._quack_gemm_add() is not None else expected_q
        )
        assert rec["family"] == "triton"
        assert rec["kernel_ids"] == [
            wtl_triton.TRITON_GEMM_KERNEL_ID,
            wtl_triton.TRITON_GEMM_KERNEL_ID,
            wtl_triton.TRITON_GEMM_KERNEL_ID,
            wtl_triton.TRITON_GEMM_KERNEL_ID,
            expected_qadd,
            expected_q,
        ]

        # Forced Triton backend fallback records all TRITON_GEMM_KERNEL_ID.
        wtl._resolve.cache_clear()
        monkeypatch.setenv(wtl.ENV, "triton")
        try:
            reset_backward_runtime()
            wll.wan_lora_linear(
                x0.clone().requires_grad_(True),
                w0.clone().requires_grad_(True),
                a0.clone().requires_grad_(True),
                b0.clone().requires_grad_(True),
                NON_POW2_SCALE,
                None,
                gemm="fast",
            ).backward(dy)
            rec_t = snapshot_backward_runtime()["wan_lora_linear"]
            assert rec_t["family"] == "triton"
            assert rec_t["kernel_ids"] == [wtl_triton.TRITON_GEMM_KERNEL_ID] * 6
        finally:
            wtl._resolve.cache_clear()


@pytest.mark.parametrize("shape", [(0, 1536), (0, 4, 1536), (2, 0, 1536)])
@pytest.mark.parametrize("gemm", ["fast", "ieee"])
def test_empty_shapes_fwd_and_bwd(shape: tuple[int, ...], gemm: str) -> None:
    _require_cuda()
    k = shape[-1]
    n, r = 256, 16
    w = torch.randn((n, k), device="cuda", dtype=torch.bfloat16)
    a = torch.randn((r, k), device="cuda", dtype=torch.float32)
    b = torch.randn((n, r), device="cuda", dtype=torch.float32)
    bias = torch.randn((n,), device="cuda", dtype=torch.float32)
    expected_y_shape = (*shape[:-1], n)

    for fn in (wll.wan_lora_linear, wll.wan_lora_ffn_up_gelu):
        x = torch.empty(shape, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        wi = w.clone().requires_grad_(True)
        ai = a.clone().requires_grad_(True)
        bi = b.clone().requires_grad_(True)
        biasi = bias.clone().requires_grad_(True)
        reset_backward_runtime()
        y = fn(x, wi, ai, bi, NON_POW2_SCALE, biasi, gemm=gemm)
        assert y.shape == expected_y_shape and y.dtype == torch.bfloat16
        y.backward(torch.empty_like(y))
        assert x.grad.shape == shape and x.grad.dtype == torch.bfloat16
        assert torch.equal(wi.grad, torch.zeros_like(wi))
        assert torch.equal(ai.grad, torch.zeros_like(ai))
        assert torch.equal(bi.grad, torch.zeros_like(bi))
        assert torch.equal(biasi.grad, torch.zeros_like(biasi))

    # Empty QKV
    h = 128
    xq = torch.empty(shape, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    w_qkv = torch.randn((3 * h, k), device="cuda", dtype=torch.bfloat16, requires_grad=True)
    b_qkv = torch.randn((3 * h,), device="cuda", dtype=torch.float32, requires_grad=True)
    as_q = tuple(
        torch.randn((r, k), device="cuda", dtype=torch.float32, requires_grad=True)
        for _ in range(3)
    )
    bs_q = tuple(
        torch.randn((h, r), device="cuda", dtype=torch.float32, requires_grad=True)
        for _ in range(3)
    )
    yq = wll.wan_lora_qkv_linear(
        xq, w_qkv, as_q, bs_q, NON_POW2_SCALE, b_qkv, splits=(h, h, h), gemm=gemm
    )
    assert yq.shape == (*shape[:-1], 3 * h) and yq.dtype == torch.bfloat16
    yq.backward(torch.empty_like(yq))
    assert xq.grad.shape == shape
    assert torch.equal(w_qkv.grad, torch.zeros_like(w_qkv))
    assert torch.equal(b_qkv.grad, torch.zeros_like(b_qkv))
    for ai, bi in zip(as_q, bs_q, strict=True):
        assert torch.equal(ai.grad, torch.zeros_like(ai))
        assert torch.equal(bi.grad, torch.zeros_like(bi))


@pytest.mark.parametrize("gemm", ["fast", "ieee"])
def test_non_contiguous_inputs_match_contiguous_bitwise(gemm: str) -> None:
    _require_cuda()
    m, k, n, r = 64, 256, 512, 16
    x0, w0, a0, b0, bias0, dy0 = _make_lora_inputs(
        m, k, n, r, lora_dtype=torch.float32, bias_dtype=torch.float32, seed=808
    )

    def _strided_clone(t: torch.Tensor) -> torch.Tensor:
        if t.ndim == 1:
            buf = torch.empty((t.shape[0] * 2,), device=t.device, dtype=t.dtype)
            view = buf[::2]
        elif t.ndim == 2:
            buf = torch.empty((t.shape[0], t.shape[1] * 2), device=t.device, dtype=t.dtype)
            view = buf[:, ::2]
        else:
            raise AssertionError(t.shape)
        view.copy_(t)
        assert not view.is_contiguous()
        return view

    for fn in (wll.wan_lora_linear, wll.wan_lora_ffn_up_gelu):
        xc = x0.clone().requires_grad_(True)
        wc = w0.clone().requires_grad_(True)
        ac = a0.clone().requires_grad_(True)
        bc = b0.clone().requires_grad_(True)
        bic = bias0.clone().requires_grad_(True)
        yc = fn(xc, wc, ac, bc, NON_POW2_SCALE, bic, gemm=gemm)
        yc.backward(dy0)

        xnc = _strided_clone(x0).requires_grad_(True)
        wnc = _strided_clone(w0).requires_grad_(True)
        anc = _strided_clone(a0).requires_grad_(True)
        bnc = _strided_clone(b0).requires_grad_(True)
        binc = _strided_clone(bias0).requires_grad_(True)
        dync = _strided_clone(dy0)
        ync = fn(xnc, wnc, anc, bnc, NON_POW2_SCALE, binc, gemm=gemm)
        ync.backward(dync)

        assert torch.equal(_bits(ync.detach()), _bits(yc.detach()))
        assert torch.equal(_bits(xnc.grad), _bits(xc.grad))
        assert torch.equal(_bits(wnc.grad), _bits(wc.grad))
        assert torch.equal(_bits(anc.grad), _bits(ac.grad))
        assert torch.equal(_bits(bnc.grad), _bits(bc.grad))
        assert torch.equal(_bits(binc.grad), _bits(bic.grad))


def test_bf16_intermediate_rounding_contract_fwd_and_bwd() -> None:
    """Explicit regression protecting both fast-mode BF16 intermediate rounding points.

    Verifies:
    1. Forward ``z = round_bf16(x @ A_bf16^T)`` matches the rounded-z reference tightly
       and differs in a nonzero number of BF16 outputs when rounding is removed or z is
       perturbed by 0.4%.
    2. Backward ``dz = round_bf16(scale * (d_pre @ B_bf16))`` matches the rounded-dz
       reference tightly for ``d_a`` and ``lora_dx`` while unrounded ``dz`` diverges.
    3. ``gemm="ieee"`` skips both BF16 intermediate rounds and matches unrounded FP32.
    """
    _require_cuda()
    prev_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        m, k, n, r = 128, 512, 512, 32
        x0, _, a0, b0, _, dy = _make_lora_inputs(
            m, k, n, r, lora_dtype=torch.float32, bias_dtype=None, seed=909
        )
        # Zero base weight isolates the LoRA branch so rounding points are unambiguous.
        w_zero = torch.zeros((n, k), device="cuda", dtype=torch.bfloat16)
        xf = x0.float()
        af = a0.to(torch.bfloat16).float()
        bf = b0.to(torch.bfloat16).float()
        dyf = dy.float()

        # 1. Forward z rounding point
        z_exact_f32 = F.linear(xf, af)
        z_round_f32 = z_exact_f32.to(torch.bfloat16).float()
        y_fast_ref_f32 = NON_POW2_SCALE * F.linear(z_round_f32, bf)
        y_unrounded_ref_f32 = NON_POW2_SCALE * F.linear(z_exact_f32, bf)
        y_perturbed_ref_f32 = NON_POW2_SCALE * F.linear(z_round_f32 * 1.004, bf)

        y_fast_f32 = wll.wan_lora_linear(
            x0, w_zero, a0, b0, NON_POW2_SCALE, None, out_dtype=torch.float32, gemm="fast"
        )
        y_fast_bf16 = wll.wan_lora_linear(x0, w_zero, a0, b0, NON_POW2_SCALE, None, gemm="fast")
        y_ieee_f32 = wll.wan_lora_linear(
            x0, w_zero, a0, b0, NON_POW2_SCALE, None, out_dtype=torch.float32, gemm="ieee"
        )

        torch.testing.assert_close(y_fast_f32, y_fast_ref_f32, **WS1_RED_FP32)
        torch.testing.assert_close(y_ieee_f32, y_unrounded_ref_f32, **WS1_RED_FP32)
        assert not torch.allclose(y_fast_f32, y_unrounded_ref_f32, **WS1_RED_FP32)
        assert not torch.allclose(y_fast_f32, y_perturbed_ref_f32, **WS1_RED_FP32)
        # Count differing BF16 outputs directly (addresses fusheng-ji's non-blocking gap).
        diff_vs_contract = int(
            (_bits(y_fast_bf16) != _bits(y_fast_ref_f32.to(torch.bfloat16))).sum()
        )
        diff_vs_unrounded = int(
            (_bits(y_fast_bf16) != _bits(y_unrounded_ref_f32.to(torch.bfloat16))).sum()
        )
        diff_vs_perturbed = int(
            (_bits(y_fast_bf16) != _bits(y_perturbed_ref_f32.to(torch.bfloat16))).sum()
        )
        assert diff_vs_unrounded > diff_vs_contract
        assert diff_vs_perturbed > diff_vs_contract

        # 2. Backward dz rounding point
        dz_exact_f32 = NON_POW2_SCALE * (dyf @ bf)
        dz_round_f32 = dz_exact_f32.to(torch.bfloat16).float()
        da_round_ref = dz_round_f32.t() @ xf
        da_unrounded_ref = dz_exact_f32.t() @ xf
        dx_round_ref = dz_round_f32 @ af
        dx_unrounded_ref = dz_exact_f32 @ af

        x_f = x0.clone().requires_grad_(True)
        a_f = a0.clone().requires_grad_(True)
        b_f = b0.clone().requires_grad_(True)
        wll.wan_lora_linear(x_f, w_zero, a_f, b_f, NON_POW2_SCALE, None, gemm="fast").backward(dy)

        x_i = x0.clone().requires_grad_(True)
        a_i = a0.clone().requires_grad_(True)
        b_i = b0.clone().requires_grad_(True)
        wll.wan_lora_linear(x_i, w_zero, a_i, b_i, NON_POW2_SCALE, None, gemm="ieee").backward(dy)

        da_s = _rms(da_round_ref)
        dx_s = _rms(dx_round_ref)
        torch.testing.assert_close(a_f.grad / da_s, da_round_ref / da_s, **WS1_RED_FP32)
        torch.testing.assert_close(a_i.grad / da_s, da_unrounded_ref / da_s, **WS1_RED_FP32)
        assert not torch.allclose(a_f.grad / da_s, da_unrounded_ref / da_s, **WS1_RED_FP32)
        assert int((_bits(x_f.grad) != _bits(dx_unrounded_ref.to(torch.bfloat16))).sum()) > int(
            (_bits(x_f.grad) != _bits(dx_round_ref.to(torch.bfloat16))).sum()
        )
        torch.testing.assert_close(x_f.grad.float() / dx_s, dx_round_ref / dx_s, **WS1_RED_BF16)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32


def _offset_1elem(t: torch.Tensor) -> torch.Tensor:
    """Return a contiguous copy shifted by 1 element so ``data_ptr() % 16 != 0``."""
    buf = torch.empty(t.numel() + 1, device=t.device, dtype=t.dtype)
    view = buf[1:].view(t.shape)
    view.copy_(t)
    assert view.is_contiguous()
    assert view.data_ptr() % 16 != 0
    return view


@pytest.mark.parametrize("qkv", [False, True])
@pytest.mark.parametrize("out_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("bias_dtype", [torch.float32, torch.bfloat16])
def test_fast_dispatch_order_bias_bitwise_parity(
    qkv: bool,
    out_dtype: torch.dtype,
    bias_dtype: torch.dtype,
    monkeypatch,
) -> None:
    """Aligned ``quack.gemm_add`` and every fallback path agree bitwise on bias rounding."""
    _require_cuda_quack()
    if wll._quack_gemm_add() is None:
        pytest.skip("needs quack.gemm_interface.gemm_add")

    m, k, h, r = 512, 1536, 1536, 64
    if qkv:
        x0, w_q, a_q, b_q, bias_q, _ = _make_lora_inputs(
            m, k, h, r, lora_dtype=torch.float32, bias_dtype=bias_dtype, seed=1301
        )
        _, w_k, a_k, b_k, bias_k, _ = _make_lora_inputs(
            m, k, h, r, lora_dtype=torch.float32, bias_dtype=bias_dtype, seed=1302
        )
        _, w_v, a_v, b_v, bias_v, _ = _make_lora_inputs(
            m, k, h, r, lora_dtype=torch.float32, bias_dtype=bias_dtype, seed=1303
        )
        w0 = torch.cat([w_q, w_k, w_v], dim=0).contiguous()
        bias0 = torch.cat([bias_q, bias_k, bias_v], dim=0).contiguous()
        scales = (3.0 / 7.0, 5.0 / 11.0, 2.0 / 9.0)

        def _run(w: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
            return wll.wan_lora_qkv_linear(
                x0,
                w,
                (a_q, a_k, a_v),
                (b_q, b_k, b_v),
                scales,
                bias,
                splits=(h, h, h),
                out_dtype=out_dtype,
                gemm="fast",
            )

    else:
        x0, w0, a0, b0, bias0, _ = _make_lora_inputs(
            m, k, h, r, lora_dtype=torch.float32, bias_dtype=bias_dtype, seed=1300
        )

        def _run(w: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
            return wll.wan_lora_linear(
                x0, w, a0, b0, NON_POW2_SCALE, bias, out_dtype=out_dtype, gemm="fast"
            )

    assert wll._quack_applies_lora(x0, w0.t(), bias0, out_dtype)
    y_quack = _run(w0, bias0)

    w_off = _offset_1elem(w0)
    assert not wll._quack_applies_lora(x0, w_off.t(), bias0, out_dtype)
    y_off_w = _run(w_off, bias0)
    assert torch.equal(_bits(y_off_w), _bits(y_quack))

    bias_off = _offset_1elem(bias0)
    assert not wll._quack_applies_lora(x0, w0.t(), bias_off, out_dtype)
    y_off_b = _run(w0, bias_off)
    assert torch.equal(_bits(y_off_b), _bits(y_quack))

    wtl._resolve.cache_clear()
    monkeypatch.setenv(wtl.ENV, "triton")
    try:
        assert not wll._quack_applies_lora(x0, w0.t(), bias0, out_dtype)
        y_triton = _run(w0, bias0)
    finally:
        wtl._resolve.cache_clear()
    assert torch.equal(_bits(y_triton), _bits(y_quack))


@pytest.mark.parametrize("bias_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("out_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("mode", ["aligned", "offset_weight", "offset_bias", "triton"])
def test_zero_b_with_bias_matches_row07_bitwise(
    bias_dtype: torch.dtype,
    out_dtype: torch.dtype,
    mode: str,
    monkeypatch,
) -> None:
    """With zero ``lora_b``, ``(x W^T + 0) + bias`` equals Row 07 bitwise on every path."""
    _require_cuda()
    m, k, n, r = 64, 256, 512, 16
    x0, w0, a0, b0, bias0, _ = _make_lora_inputs(
        m, k, n, r, lora_dtype=torch.float32, bias_dtype=bias_dtype, seed=1400
    )
    b_zero = torch.zeros_like(b0)
    y_row07_aligned = wtl.wan_token_linear(x0, w0, bias0, out_dtype=out_dtype)

    w, bias = w0, bias0
    if mode == "offset_weight":
        w = _offset_1elem(w0)
    elif mode == "offset_bias":
        bias = _offset_1elem(bias0)
    elif mode == "triton":
        wtl._resolve.cache_clear()
        monkeypatch.setenv(wtl.ENV, "triton")

    try:
        y_lora = wll.wan_lora_linear(
            x0, w, a0, b_zero, NON_POW2_SCALE, bias, out_dtype=out_dtype, gemm="fast"
        )
        y_row07 = wtl.wan_token_linear(x0, w, bias, out_dtype=out_dtype)
    finally:
        if mode == "triton":
            wtl._resolve.cache_clear()

    assert torch.equal(_bits(y_lora), _bits(y_row07))
    assert torch.equal(_bits(y_lora), _bits(y_row07_aligned))


@pytest.mark.parametrize("out_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("bias_dtype", [torch.float32, torch.bfloat16])
def test_ffn_up_dispatch_order_bias_bitwise_parity(
    out_dtype: torch.dtype,
    bias_dtype: torch.dtype,
    monkeypatch,
) -> None:
    """Aligned ``quack.gemm_add_inplace`` and fallback agree bitwise on ``(xW^T+bias)+delta``."""
    _require_cuda_quack()
    if wll._quack_gemm_add_inplace() is None:
        pytest.skip("needs quack.gemm_interface.gemm_add_inplace")

    m, k, n, r = 512, 1536, 1536, 64
    x0, w0, a0, b0, bias0, _ = _make_lora_inputs(
        m, k, n, r, lora_dtype=torch.float32, bias_dtype=bias_dtype, seed=1500
    )

    def _run(w: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
        return wll.wan_lora_ffn_up_gelu(
            x0, w, a0, b0, NON_POW2_SCALE, bias, out_dtype=out_dtype, gemm="fast"
        )

    assert wll._quack_applies_lora(x0, w0.t(), bias0, torch.float32)
    y_quack = _run(w0, bias0)

    w_off = _offset_1elem(w0)
    assert not wll._quack_applies_lora(x0, w_off.t(), bias0, torch.float32)
    assert torch.equal(_bits(_run(w_off, bias0)), _bits(y_quack))

    bias_off = _offset_1elem(bias0)
    assert not wll._quack_applies_lora(x0, w0.t(), bias_off, torch.float32)
    assert torch.equal(_bits(_run(w0, bias_off)), _bits(y_quack))

    wtl._resolve.cache_clear()
    monkeypatch.setenv(wtl.ENV, "triton")
    try:
        assert not wll._quack_applies_lora(x0, w0.t(), bias0, torch.float32)
        y_triton = _run(w0, bias0)
    finally:
        wtl._resolve.cache_clear()
    assert torch.equal(_bits(y_triton), _bits(y_quack))
