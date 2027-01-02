# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Tests for MAGI-2 482B LoRA merge and FP32 factor backward (RFC #1654 row 17).

All tests use synthetic tensors only (zero 482B weights downloaded or loaded).
WS1 accuracy tier: ``reduction`` (BF16: atol=5e-2, rtol=2e-2; FP32: atol=1e-4, rtol=1e-4).
"""

from __future__ import annotations

import pytest
import torch

from rl_engine.backends.cuda.model_specific.magi2.lora_merge import (
    magi2_lora_merge,
    magi2_lora_merge_backward_fp32,
)
from rl_engine.reference.model_specific.magi2.lora_merge import (
    magi2_lora_merge_reference_fp64,
    validate_magi2_lora_merge,
)

WS1_RED_BF16 = dict(atol=5.0e-2, rtol=2.0e-2)
WS1_RED_FP32 = dict(atol=1.0e-4, rtol=1.0e-4)
NON_POW2_SCALE = 3.0 / 7.0


def _bits(t: torch.Tensor) -> torch.Tensor:
    return t.view(torch.int16 if t.dtype == torch.bfloat16 else torch.int32)


def _rms(t: torch.Tensor) -> float:
    return float(t.double().pow(2).mean().sqrt().item())


def _require_cuda() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")


def _make_inputs(
    shape: tuple[int, ...],
    rank: int,
    factor_dtype: torch.dtype,
    seed: int,
    *,
    dw_dtype: torch.dtype = torch.float32,
):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    if len(shape) == 2:
        n, k = shape
        w = torch.randn((n, k), generator=gen, device="cuda", dtype=torch.bfloat16)
        a = torch.randn((rank, k), generator=gen, device="cuda", dtype=factor_dtype) * (
            1.0 / (rank**0.5)
        )
        b = torch.randn((n, rank), generator=gen, device="cuda", dtype=factor_dtype) * 0.5
        dw = torch.randn((n, k), generator=gen, device="cuda", dtype=dw_dtype)
    else:
        e, n, k = shape
        w = torch.randn((e, n, k), generator=gen, device="cuda", dtype=torch.bfloat16)
        a = torch.randn((e, rank, k), generator=gen, device="cuda", dtype=factor_dtype) * (
            1.0 / (rank**0.5)
        )
        b = torch.randn((e, n, rank), generator=gen, device="cuda", dtype=factor_dtype) * 0.5
        dw = torch.randn((e, n, k), generator=gen, device="cuda", dtype=dw_dtype)
    return w, a, b, dw


def test_validation_rejects_bad_rank_and_mismatched_factor_dtype() -> None:
    w = torch.zeros((16, 32), dtype=torch.bfloat16)
    a_ok = torch.zeros((8, 32), dtype=torch.float32)
    b_ok = torch.zeros((16, 8), dtype=torch.float32)
    assert validate_magi2_lora_merge(w, a_ok, b_ok, 1.0, factor_dtype=torch.float32) == (
        False,
        1,
        16,
        32,
        8,
    )

    with pytest.raises(ValueError, match="unsupported LoRA rank 7"):
        validate_magi2_lora_merge(
            w,
            torch.zeros((7, 32), dtype=torch.float32),
            torch.zeros((16, 7), dtype=torch.float32),
            1.0,
        )
    with pytest.raises(ValueError, match="does not match declared factor_dtype"):
        validate_magi2_lora_merge(w, a_ok, b_ok.to(torch.bfloat16), 1.0, factor_dtype=torch.float32)
    with pytest.raises(ValueError, match="base weight must have dtype bfloat16"):
        validate_magi2_lora_merge(w.float(), a_ok, b_ok, 1.0)
    with pytest.raises(ValueError, match="scale must be a finite"):
        validate_magi2_lora_merge(w, a_ok, b_ok, float("nan"))


@pytest.mark.parametrize("rank", [8, 16, 32])
@pytest.mark.parametrize("factor_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("shape", [(6144, 6144), (4096, 512), (8, 4096, 512), (32, 512, 2048)])
def test_magi2_lora_merge_fwd_and_bwd_vs_fp64(
    rank: int,
    factor_dtype: torch.dtype,
    shape: tuple[int, ...],
) -> None:
    _require_cuda()
    w0, a0, b0, dw = _make_inputs(
        shape, rank, factor_dtype, seed=1000 + rank, dw_dtype=torch.float32
    )

    # Pre-rounding FP32 forward + backward check (WS1 FP32 reduction tier)
    a_f = a0.clone().requires_grad_(True)
    b_f = b0.clone().requires_grad_(True)
    y_fp32 = magi2_lora_merge(
        w0, a_f, b_f, NON_POW2_SCALE, factor_dtype=factor_dtype, out_dtype=torch.float32
    )
    y_fp32.backward(dw)

    ref_fp32 = magi2_lora_merge_reference_fp64(
        w0, a0, b0, NON_POW2_SCALE, factor_dtype=factor_dtype, out_dtype=torch.float32
    )
    a_ref = a0.double().requires_grad_(True)
    b_ref = b0.double().requires_grad_(True)
    if len(shape) == 3:
        y_ref_d = w0.double() + NON_POW2_SCALE * torch.bmm(b_ref, a_ref)
    else:
        y_ref_d = w0.double() + NON_POW2_SCALE * torch.matmul(b_ref, a_ref)
    y_ref_d.backward(dw.double())

    s_y = _rms(ref_fp32)
    s_a = _rms(a_ref.grad)
    s_b = _rms(b_ref.grad)
    torch.testing.assert_close(y_fp32.float() / s_y, ref_fp32.float() / s_y, **WS1_RED_FP32)
    assert a_f.grad is not None and a_f.grad.dtype == factor_dtype
    assert b_f.grad is not None and b_f.grad.dtype == factor_dtype
    grad_tol = WS1_RED_FP32 if factor_dtype == torch.float32 else WS1_RED_BF16
    torch.testing.assert_close(a_f.grad.float() / s_a, a_ref.grad.float() / s_a, **grad_tol)
    torch.testing.assert_close(b_f.grad.float() / s_b, b_ref.grad.float() / s_b, **grad_tol)

    # Unrounded FP32 gradient API always matches FP64 within FP32 reduction tier.
    da_fp32, db_fp32 = magi2_lora_merge_backward_fp32(
        dw, a0, b0, NON_POW2_SCALE, factor_dtype=factor_dtype
    )
    assert da_fp32.dtype == torch.float32 and db_fp32.dtype == torch.float32
    torch.testing.assert_close(da_fp32 / s_a, a_ref.grad.float() / s_a, **WS1_RED_FP32)
    torch.testing.assert_close(db_fp32 / s_b, b_ref.grad.float() / s_b, **WS1_RED_FP32)

    # Standard BF16 output check (WS1 BF16 reduction tier)
    y_bf16 = magi2_lora_merge(
        w0, a0, b0, NON_POW2_SCALE, factor_dtype=factor_dtype, out_dtype=torch.bfloat16
    )
    assert y_bf16.dtype == torch.bfloat16
    torch.testing.assert_close(y_bf16.float() / s_y, ref_fp32.float() / s_y, **WS1_RED_BF16)

    # Zero-B returns exact base weight raw bits
    b_zero = torch.zeros_like(b0)
    y_zero = magi2_lora_merge(
        w0, a0, b_zero, NON_POW2_SCALE, factor_dtype=factor_dtype, out_dtype=torch.bfloat16
    )
    assert torch.equal(_bits(y_zero), _bits(w0))


@pytest.mark.parametrize("rank", [8, 16, 32])
def test_magi2_lora_merge_per_call_vs_full_stack_and_no_global_flag(rank: int) -> None:
    _require_cuda()
    e_total, n, k = 64, 512, 256
    w0, a0, b0, dw = _make_inputs(
        (e_total, n, k), rank, torch.float32, seed=2026 + rank, dw_dtype=torch.bfloat16
    )

    # Full-stack merge with global deterministic flag OFF
    prev_flag = torch.are_deterministic_algorithms_enabled()
    try:
        torch.use_deterministic_algorithms(False)
        a_full = a0.clone().requires_grad_(True)
        b_full = b0.clone().requires_grad_(True)
        y_full = magi2_lora_merge(
            w0, a_full, b_full, NON_POW2_SCALE, factor_dtype=torch.float32, out_dtype=torch.bfloat16
        )
        y_full.backward(dw)

        # Full-stack merge with global deterministic flag ON
        torch.use_deterministic_algorithms(True)
        a_det = a0.clone().requires_grad_(True)
        b_det = b0.clone().requires_grad_(True)
        y_det = magi2_lora_merge(
            w0, a_det, b_det, NON_POW2_SCALE, factor_dtype=torch.float32, out_dtype=torch.bfloat16
        )
        y_det.backward(dw)
    finally:
        torch.use_deterministic_algorithms(prev_flag)

    assert torch.equal(_bits(y_full.detach()), _bits(y_det.detach()))
    assert torch.equal(_bits(a_full.grad), _bits(a_det.grad))
    assert torch.equal(_bits(b_full.grad), _bits(b_det.grad))

    # Per 8-expert chunk merge must match full 64-expert stack bitwise (fwd + bwd)
    ys, das, dbs = [], [], []
    for start in range(0, e_total, 8):
        end = start + 8
        ac = a0[start:end].clone().requires_grad_(True)
        bc = b0[start:end].clone().requires_grad_(True)
        yc = magi2_lora_merge(
            w0[start:end],
            ac,
            bc,
            NON_POW2_SCALE,
            factor_dtype=torch.float32,
            out_dtype=torch.bfloat16,
        )
        yc.backward(dw[start:end])
        ys.append(yc.detach())
        das.append(ac.grad)
        dbs.append(bc.grad)

    assert torch.equal(_bits(y_full.detach()), _bits(torch.cat(ys, dim=0)))
    assert torch.equal(_bits(a_full.grad), _bits(torch.cat(das, dim=0)))
    assert torch.equal(_bits(b_full.grad), _bits(torch.cat(dbs, dim=0)))


def test_magi2_lora_merge_negative_controls_bf16_and_double_round() -> None:
    _require_cuda()
    w0, a0, b0, _ = _make_inputs((1024, 1024), 16, torch.float32, seed=99)
    scale = NON_POW2_SCALE

    good_fp32 = magi2_lora_merge(
        w0, a0, b0, scale, factor_dtype=torch.float32, out_dtype=torch.float32
    )
    good_bf16 = magi2_lora_merge(
        w0, a0, b0, scale, factor_dtype=torch.float32, out_dtype=torch.bfloat16
    )

    # Negative control 1: merge computed in BF16 fails FP32 limit and differs in bytes.
    bad_bf16_merge = (
        w0.float() + (scale * torch.matmul(b0.to(torch.bfloat16), a0.to(torch.bfloat16)).float())
    ).to(torch.bfloat16)
    with pytest.raises(AssertionError):
        torch.testing.assert_close(bad_bf16_merge.float(), good_fp32, **WS1_RED_FP32)
    assert not torch.equal(_bits(bad_bf16_merge), _bits(good_bf16))

    # Negative control 2: double-rounding (round delta to BF16 before adding to W) fails FP32 tier.
    delta_bf16 = (scale * torch.matmul(b0, a0)).to(torch.bfloat16)
    bad_double_round_fp32 = w0.float() + delta_bf16.float()
    with pytest.raises(AssertionError):
        torch.testing.assert_close(bad_double_round_fp32, good_fp32, **WS1_RED_FP32)
    assert not torch.equal(_bits(bad_double_round_fp32.to(torch.bfloat16)), _bits(good_bf16))


def test_magi2_lora_merge_large_stack_int64_offsets() -> None:
    """Regression test for E * N * K > INT32_MAX (int64 stride offset arithmetic)."""
    _require_cuda()
    free_bytes, total_bytes = torch.cuda.mem_get_info()
    # W + out + dW in BF16 for (1040, 4096, 512) take ~13.1 GB total.
    if total_bytes < 24 * 1024**3 or free_bytes < 15 * 1024**3:
        pytest.skip(
            f"Need >=24 GiB total and >=15 GiB free VRAM for E=1040 test "
            f"(got {total_bytes / 1024**3:.1f} GiB total, {free_bytes / 1024**3:.1f} GiB free)"
        )

    e_total, n, k, rank = 1040, 4096, 512, 8
    assert e_total * n * k > 2**31 - 1
    check_indices = (0, e_total // 2, e_total - 1)

    w0 = a0 = b0 = dw = y_full = da_full = db_full = None
    try:
        w0, a0, b0, dw = _make_inputs(
            (e_total, n, k), rank, torch.float32, seed=4096, dw_dtype=torch.bfloat16
        )
        a_f = a0.clone().requires_grad_(True)
        b_f = b0.clone().requires_grad_(True)
        y_full = magi2_lora_merge(
            w0, a_f, b_f, NON_POW2_SCALE, factor_dtype=torch.float32, out_dtype=torch.bfloat16
        )
        y_full.backward(dw)
        da_full = a_f.grad
        db_full = b_f.grad
        assert da_full is not None and db_full is not None

        for idx in check_indices:
            a_s = a0[idx : idx + 1].clone().requires_grad_(True)
            b_s = b0[idx : idx + 1].clone().requires_grad_(True)
            y_s = magi2_lora_merge(
                w0[idx : idx + 1],
                a_s,
                b_s,
                NON_POW2_SCALE,
                factor_dtype=torch.float32,
                out_dtype=torch.bfloat16,
            )
            y_s.backward(dw[idx : idx + 1])
            assert torch.equal(_bits(y_full[idx : idx + 1].detach()), _bits(y_s.detach()))
            assert torch.equal(_bits(da_full[idx : idx + 1]), _bits(a_s.grad))
            assert torch.equal(_bits(db_full[idx : idx + 1]), _bits(b_s.grad))
    finally:
        del w0, a0, b0, dw, y_full, da_full, db_full
        torch.cuda.empty_cache()
