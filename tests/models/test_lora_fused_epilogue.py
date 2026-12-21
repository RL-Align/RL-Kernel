# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Fused dense-LoRA forward epilogue (`lora-v2`) functional tests.

Covers ``fused_lora_apply``: accuracy vs an FP32 reference, row/batch invariance
(slice equality), determinism, native base dtype, a wide shape sweep (edge sizes,
non-multiples, ranks around the block/eligibility bounds, empty batch), and the
non-eligible fallback returning ``None``.
"""

from __future__ import annotations

import pytest
import torch

from rl_engine.backends.shared.triton.gemm import lora_epilogue as epi

_CAP_MAJOR = torch.cuda.get_device_capability()[0] if torch.cuda.is_available() else -1

# (T, N, R): edge sizes, non-tile-multiples, ranks around BLOCK_R and the eligibility bound.
SHAPES = [
    (1, 1, 8),
    (1, 64, 16),
    (3, 63, 15),
    (7, 65, 17),
    (16, 128, 64),
    (63, 129, 63),
    (64, 4096, 65),
    (127, 512, 96),
    (256, 1024, 127),
    (333, 2048, 128),
    (512, 4096, 129),
    (1024, 1024, 256),
    (65, 8192, 16),
    (17, 16384, 32),
    (2, 32767, 64),
]


def _close(a, b, atol=3e-2, rtol=1e-2):
    return torch.allclose(a.float(), b.float(), atol=atol, rtol=rtol)


def _fp32_ref(base, h, b, scale):
    """FP32 reference, pinning off TF32 so it is a true oracle regardless of ambient settings."""
    prev = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        return (base.float() + scale * (h.float() @ b.float().t())).to(torch.bfloat16)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev


@pytest.mark.cuda_only
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.skipif(_CAP_MAJOR != 12, reason="fused epilogue validated on SM12x only")
@pytest.mark.parametrize("base_dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("shape", SHAPES)
def test_fused_apply_accuracy_and_invariance(shape, base_dtype):
    t, n, r = shape
    g = torch.Generator(device="cuda").manual_seed(0)
    h = torch.randn(t, r, generator=g, device="cuda", dtype=torch.bfloat16)
    b = torch.randn(n, r, generator=g, device="cuda", dtype=torch.bfloat16)
    base = torch.randn(t, n, generator=g, device="cuda").to(base_dtype)
    scale = 0.37

    y = epi.fused_lora_apply(base, h, b, scale)
    assert y is not None and y.dtype == torch.bfloat16 and y.shape == (t, n)

    ref = _fp32_ref(base, h, b, scale)
    assert _close(y, ref)

    slices = [(0, 1)] if t >= 1 else []
    if t >= 5:
        slices.append((2, 5))
    for lo, hi in slices:
        ys = epi.fused_lora_apply(base[lo:hi].clone(), h[lo:hi].clone(), b, scale)
        assert torch.equal(ys.view(torch.uint8), y[lo:hi].view(torch.uint8))

    assert torch.equal(
        epi.fused_lora_apply(base, h, b, scale).view(torch.uint8), y.view(torch.uint8)
    )


@pytest.mark.cuda_only
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.skipif(_CAP_MAJOR != 12, reason="fused epilogue validated on SM12x only")
def test_zero_tokens_returns_empty():
    n, r = 128, 16
    base = torch.empty(0, n, device="cuda", dtype=torch.bfloat16)
    h = torch.empty(0, r, device="cuda", dtype=torch.bfloat16)
    b = torch.randn(n, r, device="cuda", dtype=torch.bfloat16)
    y = epi.fused_lora_apply(base, h, b, 0.37)
    assert y is not None and y.dtype == torch.bfloat16 and y.shape == (0, n)


def _ineligible_cases():
    g = torch.Generator(device="cuda").manual_seed(2)
    t, n = 8, 16
    base = torch.randn(t, n, generator=g, device="cuda", dtype=torch.bfloat16)

    def bf16(r):
        return torch.randn(n, r, generator=g, device="cuda", dtype=torch.bfloat16)

    # rank above the eligibility bound (with padding -> 320 > 256)
    yield base, torch.randn(t, 257, generator=g, device="cuda", dtype=torch.bfloat16), bf16(257)
    # wrong h dtype
    yield base, torch.randn(t, 16, generator=g, device="cuda", dtype=torch.float32), bf16(16)
    # wrong b dtype
    yield base, torch.randn(t, 16, generator=g, device="cuda", dtype=torch.bfloat16), torch.randn(
        n, 16, generator=g, device="cuda", dtype=torch.float32
    )


@pytest.mark.cuda_only
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.skipif(_CAP_MAJOR != 12, reason="fused epilogue validated on SM12x only")
@pytest.mark.parametrize("case", list(range(3)))
def test_fallback_returns_none(case):
    base, h, b = list(_ineligible_cases())[case]
    assert epi.fused_lora_apply(base, h, b, 0.5) is None


def test_fallback_on_cpu():
    base = torch.randn(4, 8, dtype=torch.bfloat16)
    h = torch.randn(4, 16, dtype=torch.bfloat16)
    b = torch.randn(8, 16, dtype=torch.bfloat16)
    assert epi.fused_lora_apply(base, h, b, 0.5) is None


@pytest.mark.cuda_only
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.skipif(_CAP_MAJOR != 12, reason="fused epilogue validated on SM12x only")
@pytest.mark.parametrize(
    "rank,flag,expect_fused",
    [(16, "0", False), (16, "1", True), (257, "1", False)],
)
def test_lora_apply_integration_invariant_accurate(monkeypatch, rank, flag, expect_fused):
    from rl_engine.backends.shared.triton.gemm import lora_epilogue as epi_mod
    from rl_engine.models.deepseek_v4.lora import LoraAdapter, lora_apply

    monkeypatch.setenv("RLK_LORA_FUSED_EPILOGUE", flag)
    real = epi_mod.fused_lora_apply
    calls = []

    def spy(*args, **kwargs):
        out = real(*args, **kwargs)
        calls.append(out is not None)
        return out

    monkeypatch.setattr(epi_mod, "fused_lora_apply", spy)
    g = torch.Generator(device="cuda").manual_seed(4)
    ad = LoraAdapter.init(128, 320, rank, alpha=2 * rank, device="cuda", seed=rank, zero_b=False)
    x = torch.randn(65, 128, generator=g, device="cuda", dtype=torch.bfloat16)
    base = torch.randn(65, 320, generator=g, device="cuda", dtype=torch.bfloat16)

    y = lora_apply(base, x, ad)
    assert y.dtype == torch.bfloat16 and y.shape == base.shape
    assert any(calls) is expect_fused
    if flag == "0":
        assert calls == []

    h = (x.float() @ ad.a.float().t()).bfloat16().float()
    ref = base.float() + ad.scale * (h @ ad.b.float().t())
    assert float((y.float() - ref).norm() / ref.norm()) < 1e-2

    for lo, hi in ((0, 1), (5, 23), (64, 65)):
        assert torch.equal(lora_apply(base[lo:hi].clone(), x[lo:hi].clone(), ad), y[lo:hi])

    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        assert torch.equal(lora_apply(base, x, ad), y)


@pytest.mark.cuda_only
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.skipif(_CAP_MAJOR != 12, reason="fused epilogue validated on SM12x only")
def test_epilogue_rounds_mul_and_add_separately():
    base = torch.tensor([[0.216796875]], device="cuda", dtype=torch.bfloat16)
    h = torch.tensor([[1.0]], device="cuda", dtype=torch.bfloat16)
    b = torch.tensor([[-0.5859375]], device="cuda", dtype=torch.bfloat16)
    y = epi.fused_lora_apply(base, h, b, 0.37)
    # With FMA contraction this would be -2.79e-9; separate FP32 mul/add rounds to 0.
    ref = (base.float() + (h.float() @ b.float().t()) * 0.37).to(torch.bfloat16)
    assert ref.item() == 0.0
    assert torch.equal(y.view(torch.int16), ref.view(torch.int16))


@pytest.mark.cuda_only
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.skipif(_CAP_MAJOR != 12, reason="fused epilogue validated on SM12x only")
def test_lora_apply_fallback_has_no_projection_autograd(monkeypatch):
    from rl_engine.models.deepseek_v4.lora import LoraAdapter, lora_apply

    monkeypatch.setenv("RLK_LORA_FUSED_EPILOGUE", "0")
    g = torch.Generator(device="cuda").manual_seed(8)
    ad = LoraAdapter.init(64, 128, 16, alpha=32, device="cuda", seed=3, zero_b=False)
    x = torch.randn(8, 64, generator=g, device="cuda", dtype=torch.bfloat16).requires_grad_(True)
    base = torch.randn(8, 128, generator=g, device="cuda", dtype=torch.bfloat16)
    assert not lora_apply(base, x, ad).requires_grad


@pytest.mark.cuda_only
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_det_gemm_fp32_chunks_oversized_grid(monkeypatch):
    from rl_engine.models.deepseek_v4 import lora as lora_mod

    monkeypatch.setattr(lora_mod, "_MAX_GRID_ELEMS", 64)
    g = torch.Generator(device="cuda").manual_seed(6)
    a = torch.randn(130, 32, generator=g, device="cuda", dtype=torch.bfloat16)
    b = torch.randn(32, 150, generator=g, device="cuda", dtype=torch.bfloat16)
    out = lora_mod._det_gemm_fp32(a, b)
    assert out.shape == (130, 150) and out.dtype == torch.float32
    ref = a.float() @ b.float()
    assert torch.allclose(out, ref, atol=2e-2, rtol=2e-2)
    monkeypatch.setattr(lora_mod, "_MAX_GRID_ELEMS", 65535 * 64)
    assert torch.equal(out[63:65], lora_mod._det_gemm_fp32(a[63:65], b))


def test_cpu_fallback_preserves_matmul_precision(monkeypatch):
    from rl_engine.models.deepseek_v4.lora import LoraAdapter, lora_apply

    monkeypatch.delenv("RLK_LORA_FUSED_EPILOGUE", raising=False)
    prev = torch.get_float32_matmul_precision()
    try:
        torch.set_float32_matmul_precision("medium")
        g = torch.Generator().manual_seed(5)
        a = torch.randn(16, 32, generator=g).to(torch.bfloat16)
        b = torch.randn(24, 16, generator=g).to(torch.bfloat16)
        ad = LoraAdapter(a, b, 32.0)
        x = torch.randn(8, 32, generator=g).to(torch.bfloat16)
        base = torch.randn(8, 24, generator=g).to(torch.bfloat16)
        y = lora_apply(base, x, ad)
        assert torch.get_float32_matmul_precision() == "medium"
        assert y.dtype == torch.bfloat16 and y.shape == base.shape
        with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
            assert torch.equal(lora_apply(base, x, ad), y)
    finally:
        torch.set_float32_matmul_precision(prev)
