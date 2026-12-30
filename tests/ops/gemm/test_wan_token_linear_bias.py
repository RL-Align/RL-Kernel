# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Tests for Wan 2.1/2.2 strict token linear with FP32 bias (RFC #1352 row 07).

WS1 accuracy tier: ``reduction`` (BF16: atol=5e-2, rtol=2e-2; FP32: atol=1e-4, rtol=1e-4).
"""

from __future__ import annotations

import pytest
import torch

from rl_engine.backends.cuda.gemm import wan_token_linear as wtl
from rl_engine.ops.autograd.backward_runtime import (
    reset_backward_runtime,
    snapshot_backward_runtime,
)
from rl_engine.reference.gemm.wan_token_linear import (
    validate_wan_token_linear,
    wan_token_linear_reference_fp32,
)

# WS1 reduction tolerances (rl_engine/contracts/profiles/precision/ws1.json).
WS1_RED_BF16 = dict(atol=5.0e-2, rtol=2.0e-2)
WS1_RED_FP32 = dict(atol=1.0e-4, rtol=1.0e-4)

# Representative Wan 1.3B & 5B projection shapes: (M, K, N).
WAN_SHAPES = [
    (512, 1536, 1536),  # 1.3B self/cross Q/K/V/O
    (512, 1536, 4608),  # 1.3B fused QKV
    (512, 8960, 1536),  # 1.3B FFN down
    (512, 4096, 1536),  # 1.3B text proj
    (2640, 1536, 64),  # 1.3B proj_out
    (2640, 3072, 3072),  # 5B Q/K/V/O
    (2640, 3072, 9216),  # 5B fused QKV
    (2640, 14336, 3072),  # 5B FFN down
    (2640, 3072, 192),  # 5B proj_out
    (65, 1536, 1536),  # odd M
]


@pytest.fixture(autouse=True)
def _clear_backend_cache():
    wtl._resolve.cache_clear()
    yield
    wtl._resolve.cache_clear()


def _bits(t: torch.Tensor) -> torch.Tensor:
    return t.view(torch.int16 if t.dtype == torch.bfloat16 else torch.int32)


def _scaled_inputs(
    m: int,
    k: int,
    n: int,
    *,
    bias_dtype: torch.dtype | None,
    seed: int = 0,
    device: str = "cuda",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor]:
    """Generate BF16 inputs and grad_out scaled so FP32 reference output RMS ~ 1."""
    gen = torch.Generator(device=device).manual_seed(seed)
    x = torch.randn((m, k), generator=gen, device=device, dtype=torch.float32) * (k**-0.5)
    w = torch.randn((n, k), generator=gen, device=device, dtype=torch.float32)
    b = None
    if bias_dtype is not None:
        b = (torch.randn((n,), generator=gen, device=device, dtype=torch.float32) * 0.25).to(
            bias_dtype
        )
    dy = torch.randn((m, n), generator=gen, device=device, dtype=torch.float32) * (n**-0.5)
    return x.to(torch.bfloat16), w.to(torch.bfloat16), b, dy.to(torch.bfloat16)


def _require_cuda_quack() -> None:
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    try:
        wtl._quack_gemm()
    except ImportError:
        pytest.skip("needs quack")
    if torch.cuda.get_device_capability() not in wtl.AUTO_CAPABILITIES:
        pytest.skip("quack same-bytes check is pinned on SM90 and SM100")


class TestBackendSelectionAndValidation:
    def test_resolve_choices(self, monkeypatch) -> None:
        monkeypatch.setattr(wtl, "_quack_gemm", lambda: object())
        assert wtl._resolve("auto", (9, 0)) == "quack"
        assert wtl._resolve("auto", (10, 0)) == "quack"
        assert wtl._resolve("auto", (8, 0)) == "triton"
        assert wtl._resolve("auto", (12, 0)) == "triton"
        assert wtl._resolve("quack", (8, 0)) == "quack"
        assert wtl._resolve("triton", (9, 0)) == "triton"
        with pytest.raises(ValueError, match="expected one of"):
            wtl._resolve("invalid", (9, 0))

    def test_resolve_without_quack(self, monkeypatch) -> None:
        def missing():
            raise ImportError("no quack")

        monkeypatch.setattr(wtl, "_quack_gemm", missing)
        assert wtl._resolve("auto", (9, 0)) == "triton"
        with pytest.raises(RuntimeError, match="quack is not importable"):
            wtl._resolve("quack", (9, 0))

    def test_tma_layout_predicate(self) -> None:
        x = torch.zeros(16, 32, dtype=torch.bfloat16)
        assert wtl._tma_layout(x)
        assert wtl._tma_layout(x.t())
        assert wtl._tma_layout(x[:, 8:])
        assert not wtl._tma_layout(torch.zeros(7, 7, dtype=torch.bfloat16))
        assert not wtl._tma_layout(x[:, 1:])
        assert not wtl._tma_layout(x[::2, ::2])
        # Rows that share memory: a stride of 0, and one shorter than a row.
        assert not wtl._tma_layout(x[:1].expand(16, -1))
        assert not wtl._tma_layout(x[:1].expand(16, -1).t())
        assert not wtl._tma_layout(x.as_strided((2, 16), (8, 1)))

    def test_validation_errors(self) -> None:
        x = torch.zeros(4, 16, dtype=torch.bfloat16)
        w = torch.zeros(32, 16, dtype=torch.bfloat16)
        assert validate_wan_token_linear(x, w, None) == torch.bfloat16
        with pytest.raises(TypeError, match="bfloat16"):
            validate_wan_token_linear(x.float(), w, None)
        with pytest.raises(ValueError, match="reduction dimension"):
            validate_wan_token_linear(x, torch.zeros(32, 8, dtype=torch.bfloat16), None)
        with pytest.raises(ValueError, match="bias must have shape"):
            validate_wan_token_linear(x, w, torch.zeros(16, dtype=torch.float32))
        with pytest.raises(TypeError, match="out_dtype"):
            validate_wan_token_linear(x, w, None, out_dtype=torch.float16)


@pytest.mark.parametrize("bias_dtype", [None, torch.bfloat16, torch.float32])
@pytest.mark.parametrize(("m", "k", "n"), WAN_SHAPES)
def test_quack_equals_triton_bitwise_and_matches_ws1_fp32_ref(
    monkeypatch, m: int, k: int, n: int, bias_dtype: torch.dtype | None
) -> None:
    _require_cuda_quack()
    x0, w0, b0, dy = _scaled_inputs(m, k, n, bias_dtype=bias_dtype, seed=m + k + n)

    # Same-source FP32 reference (forward + dX/db) kept strictly in FP32.
    x_ref = x0.detach().float().requires_grad_(True)
    w_ref = w0.detach().float().requires_grad_(True)
    b_ref = b0.detach().float().requires_grad_(True) if b0 is not None else None
    # Separate upstream gradient scaled by sqrt(K / M) so reference dW RMS ~ 1
    # (x is already scaled by K**-0.5, so dy_dw.T @ x has element std ~ 1).
    gen_dw = torch.Generator(device="cuda").manual_seed(m * 3 + k + n)
    dy_dw = (
        torch.randn((m, n), generator=gen_dw, device="cuda", dtype=torch.float32) * ((k / m) ** 0.5)
    ).to(torch.bfloat16)
    prev_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        with torch.amp.autocast("cuda", enabled=False):
            y_ref = torch.nn.functional.linear(x_ref, w_ref, b_ref)
            y_ref.backward(dy.float())
            dw_ref = dy_dw.float().t() @ x0.detach().float()
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32
    dw_ref_rms = dw_ref.pow(2).mean().sqrt().item()
    assert 0.5 <= dw_ref_rms <= 2.0, f"expected dW_ref RMS ~ 1, got {dw_ref_rms:.4f}"

    results = {}
    calls: list[int] = []
    real_quack = wtl._quack_gemm()
    for choice in ("quack", "triton"):
        wtl._resolve.cache_clear()
        monkeypatch.setenv(wtl.ENV, choice)
        monkeypatch.setattr(
            wtl,
            "_quack_gemm",
            lambda: (lambda *a, **kw: calls.append(1) or real_quack(*a, **kw)),
        )
        reset_backward_runtime()
        calls.clear()
        x = x0.detach().clone().requires_grad_(True)
        w = w0.detach().clone().requires_grad_(True)
        b = b0.detach().clone().requires_grad_(True) if b0 is not None else None
        y = wtl.wan_token_linear(x, w, b)
        y.backward(dy)
        if choice == "quack":
            # Forward + dX + dW should all run on quack for TMA-aligned Wan shapes.
            assert len(calls) == 3, (m, k, n, bias_dtype, len(calls))
        else:
            assert len(calls) == 0
        rec = snapshot_backward_runtime()["wan_token_linear"]
        assert rec["impl"] == wtl.BACKWARD_IMPL

        # Second backward scaled for dW RMS ~ 1 so zero/half/+10% dW bugs fail WS1.
        w_dw = w0.detach().clone().requires_grad_(True)
        y_dw = wtl.wan_token_linear(x0.detach().clone(), w_dw, None)
        y_dw.backward(dy_dw)

        # WS1 reduction tier accuracy checks (BF16).
        torch.testing.assert_close(y.float(), y_ref.detach(), **WS1_RED_BF16)
        torch.testing.assert_close(x.grad.float(), x_ref.grad, **WS1_RED_BF16)
        torch.testing.assert_close(w_dw.grad.float(), dw_ref, **WS1_RED_BF16)
        if b is not None:
            tol = WS1_RED_FP32 if bias_dtype == torch.float32 else WS1_RED_BF16
            torch.testing.assert_close(b.grad.float(), b_ref.grad, **tol)

        # Pre-rounding FP32 checks (WS1 FP32 reduction tier) and single-cast identity.
        y_pre = wtl.gemm(x0, w0, bias=b0, out_dtype=torch.float32, b_t=True)
        dx_pre = wtl.gemm(dy, w0, out_dtype=torch.float32)
        dw_pre = wtl.gemm(dy_dw, x0, out_dtype=torch.float32, a_t=True)
        torch.testing.assert_close(y_pre, y_ref.detach(), **WS1_RED_FP32)
        torch.testing.assert_close(dx_pre, x_ref.grad, **WS1_RED_FP32)
        torch.testing.assert_close(dw_pre, dw_ref, **WS1_RED_FP32)
        assert torch.equal(_bits(y_pre.to(torch.bfloat16)), _bits(y.detach()))
        assert torch.equal(_bits(dx_pre.to(torch.bfloat16)), _bits(x.grad.detach()))
        assert torch.equal(_bits(dw_pre.to(torch.bfloat16)), _bits(w_dw.grad.detach()))

        results[choice] = (
            y.detach(),
            x.grad.detach(),
            w_dw.grad.detach(),
            b.grad.detach() if b is not None else None,
        )

    yq, dxq, dwq, dbq = results["quack"]
    yt, dxt, dwt, dbt = results["triton"]
    assert torch.equal(_bits(yq), _bits(yt))
    assert torch.equal(_bits(dxq), _bits(dxt))
    assert torch.equal(_bits(dwq), _bits(dwt))
    if dbq is not None:
        assert torch.equal(_bits(dbq), _bits(dbt))


@pytest.mark.parametrize("choice", ["quack", "triton"])
@pytest.mark.parametrize("hidden", [1536, 3072])
def test_fused_qkv_matches_three_separate_bitwise(monkeypatch, choice: str, hidden: int) -> None:
    _require_cuda_quack()
    monkeypatch.setenv(wtl.ENV, choice)
    m = 512
    x0, w_qkv0, b_qkv0, dy_qkv = _scaled_inputs(
        m, hidden, 3 * hidden, bias_dtype=torch.bfloat16, seed=hidden
    )

    x_fused = x0.clone().requires_grad_(True)
    w_fused = w_qkv0.clone().requires_grad_(True)
    b_fused = b_qkv0.clone().requires_grad_(True)
    y_fused = wtl.wan_token_linear(x_fused, w_fused, b_fused)
    y_fused.backward(dy_qkv)

    y_parts, dw_parts, db_parts = [], [], []
    for idx in range(3):
        sl = slice(idx * hidden, (idx + 1) * hidden)
        xs = x0.clone().requires_grad_(True)
        ws = w_qkv0[sl].clone().requires_grad_(True)
        bs = b_qkv0[sl].clone().requires_grad_(True)
        ys = wtl.wan_token_linear(xs, ws, bs)
        ys.backward(dy_qkv[:, sl].contiguous())
        y_parts.append(ys.detach())
        dw_parts.append(ws.grad.detach())
        db_parts.append(bs.grad.detach())

    assert torch.equal(_bits(y_fused.detach()), _bits(torch.cat(y_parts, dim=-1)))
    assert torch.equal(_bits(w_fused.grad.detach()), _bits(torch.cat(dw_parts, dim=0)))
    assert torch.equal(_bits(b_fused.grad.detach()), _bits(torch.cat(db_parts, dim=0)))


@pytest.mark.parametrize("choice", ["quack", "triton"])
def test_batch_invariance_and_3d_shape(monkeypatch, choice: str) -> None:
    _require_cuda_quack()
    monkeypatch.setenv(wtl.ENV, choice)
    x_full, w, b, dy_full = _scaled_inputs(320, 1536, 1536, bias_dtype=torch.bfloat16, seed=7)
    x_full_3d = x_full.view(4, 80, 1536).detach().clone().requires_grad_(True)
    w_full = w.detach().clone().requires_grad_(True)
    b_full = b.detach().clone().requires_grad_(True)
    y_full = wtl.wan_token_linear(x_full_3d, w_full, b_full)
    y_full.backward(dy_full.view(4, 80, 1536))

    x_one = x_full[80:160].detach().clone().requires_grad_(True)
    y_one = wtl.wan_token_linear(x_one, w.detach().clone(), b.detach().clone())
    y_one.backward(dy_full[80:160].detach().clone())

    assert torch.equal(_bits(y_full[1].detach()), _bits(y_one.detach()))
    assert torch.equal(_bits(x_full_3d.grad[1].detach()), _bits(x_one.grad.detach()))


def test_negative_control_post_cast_bias_differs_bitwise(monkeypatch) -> None:
    _require_cuda_quack()
    monkeypatch.setenv(wtl.ENV, "quack")
    # Choose moderate bias relative to GEMM output so FP32 vs BF16 post-cast rounding diverges.
    gen = torch.Generator(device="cuda").manual_seed(99)
    x = torch.randn((256, 1536), generator=gen, device="cuda", dtype=torch.bfloat16)
    w = torch.randn((1536, 1536), generator=gen, device="cuda", dtype=torch.bfloat16)
    b = torch.randn((1536,), generator=gen, device="cuda", dtype=torch.float32) * 0.5

    y_strict = wtl.wan_token_linear(x, w, b)
    y_nobias = wtl.wan_token_linear(x, w, None)
    y_post_cast = (y_nobias.float() + b).to(torch.bfloat16)
    assert not torch.equal(_bits(y_strict), _bits(y_post_cast))


def test_unaligned_layout_falls_back_to_triton(monkeypatch) -> None:
    _require_cuda_quack()
    monkeypatch.setenv(wtl.ENV, "quack")
    calls: list[int] = []
    real_quack = wtl._quack_gemm()
    monkeypatch.setattr(
        wtl,
        "_quack_gemm",
        lambda: (lambda *a, **kw: calls.append(1) or real_quack(*a, **kw)),
    )
    x_wide = torch.randn(64, 1537, device="cuda", dtype=torch.bfloat16)
    x = x_wide[:, 1:]  # unaligned start (data_ptr % 16 != 0)
    w = torch.randn(1536, 1536, device="cuda", dtype=torch.bfloat16)
    b = torch.randn(1536, device="cuda", dtype=torch.bfloat16)
    y = wtl.wan_token_linear(x, w, b)
    assert len(calls) == 0
    y_ref = wan_token_linear_reference_fp32(x, w, b)
    torch.testing.assert_close(y.float(), y_ref, **WS1_RED_BF16)


def test_fp32_output_path(monkeypatch) -> None:
    _require_cuda_quack()
    monkeypatch.setenv(wtl.ENV, "quack")
    x0, w0, b0, dy = _scaled_inputs(128, 1536, 1536, bias_dtype=torch.float32, seed=13)
    x = x0.clone().requires_grad_(True)
    w = w0.clone().requires_grad_(True)
    b = b0.clone().requires_grad_(True)
    op = wtl.WanTokenLinearOp()
    y = op.forward_fp32(x, w, b)
    assert y.dtype == torch.float32
    y.backward(dy.float())
    y_ref = wan_token_linear_reference_fp32(x0, w0, b0)
    torch.testing.assert_close(y.detach(), y_ref, **WS1_RED_FP32)
    assert x.grad.dtype == torch.bfloat16
    assert w.grad.dtype == torch.bfloat16
    assert b.grad.dtype == torch.float32

    # Check IEEE FP32 backward gradients directly (catches Triton SM100 TF32 lowering).
    from rl_engine.backends.shared.triton.gemm import wan_token_linear as wtl_triton

    x_ref = x0.detach().float().requires_grad_(True)
    w_ref = w0.detach().float().requires_grad_(True)
    prev_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        with torch.amp.autocast("cuda", enabled=False):
            y_r = torch.nn.functional.linear(x_ref, w_ref, b0.float())
            y_r.backward(dy.float())
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32
    dx_ieee = wtl_triton.triton_ieee_gemm(dy.float(), w0, out_dtype=torch.float32)
    dw_ieee = wtl_triton.triton_ieee_gemm(dy.float(), x0, out_dtype=torch.float32, a_t=True)
    torch.testing.assert_close(dx_ieee, x_ref.grad, **WS1_RED_FP32)
    torch.testing.assert_close(dw_ieee, w_ref.grad, **WS1_RED_FP32)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_fp32_output_gradients(monkeypatch) -> None:
    pytest.importorskip("triton")
    monkeypatch.setenv(wtl.ENV, "triton")
    torch.manual_seed(0)
    x = torch.randn(128, 256, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    w = torch.randn(512, 256, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    b = torch.randn(512, device="cuda", requires_grad=True)
    dy = torch.randn(128, 512, device="cuda")
    wtl.wan_token_linear(x, w, b, out_dtype=torch.float32).backward(dy)
    # Unscaled inputs, so that each gradient is far above the absolute limit.
    dx, dw = dy.double() @ w.detach().double(), dy.double().t() @ x.detach().double()
    torch.testing.assert_close(x.grad.double(), dx, **WS1_RED_BF16)
    torch.testing.assert_close(w.grad.double(), dw, **WS1_RED_BF16)
    torch.testing.assert_close(b.grad.double(), dy.double().sum(0), **WS1_RED_FP32)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_triton_tile_does_not_change_bytes(monkeypatch) -> None:
    pytest.importorskip("triton")
    from rl_engine.backends.shared.triton.gemm import wan_token_linear as wtl_triton

    monkeypatch.setenv(wtl.ENV, "triton")
    capability = torch.cuda.get_device_capability()
    if capability not in wtl_triton._TILE_CAPABILITIES:
        pytest.skip("this GPU always uses the large tile")

    def pick(m, n):
        return wtl_triton._tile(m, n, capability)[0]

    rows = (1, 128, 129, 512, 513)
    small, medium, large = wtl_triton._SMALL, wtl_triton._MEDIUM, wtl_triton.CONFIG_BF16
    assert [pick(m, 2040) for m in rows] == [small, small, medium, medium, large]
    # The same rows with all outputs, and with one third of them as Q, K and V have.
    assert [(pick(m, 2040), pick(m, 680)) for m in (129, 513)] == [(medium, small), (large, medium)]
    torch.manual_seed(0)
    for k in (96, 256):
        x = torch.randn(513, k, device="cuda", dtype=torch.bfloat16)
        weight = torch.randn(2040, k, device="cuda", dtype=torch.bfloat16)
        # FP32 output shows a change in the last bits that BF16 rounds away.
        full = wtl.wan_token_linear(x, weight, out_dtype=torch.float32)
        for m in rows:
            part = wtl.wan_token_linear(x[:m], weight, out_dtype=torch.float32)
            assert torch.equal(part, full[:m]), (k, m)
        for m in (129, 513):
            parts = [
                wtl.wan_token_linear(x[:m], w, out_dtype=torch.float32) for w in weight.chunk(3)
            ]
            assert torch.equal(torch.cat(parts, -1), full[:m]), (k, m)


def test_other_gpus_keep_the_large_tile() -> None:
    from rl_engine.backends.shared.triton.gemm import wan_token_linear as wtl_triton

    for capability in ((10, 0), (12, 0)):
        assert wtl_triton._tile(1, 2040, capability)[0] == wtl_triton._SMALL
    for capability in ((8, 0), (9, 0)):
        assert wtl_triton._tile(1, 2040, capability) == (wtl_triton.CONFIG_BF16, (1, 16))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_gemm_rejects_a_wrong_bias(monkeypatch) -> None:
    pytest.importorskip("triton")
    monkeypatch.setenv(wtl.ENV, "triton")
    a = torch.zeros(4, 64, device="cuda", dtype=torch.bfloat16)
    bias = torch.zeros(4, device="cuda")
    # The kernel would read a short bias past its end.
    for wrong in (bias[:3], bias[None], bias.double(), bias.cpu()):
        with pytest.raises((TypeError, ValueError), match="bias"):
            wtl.gemm(a, a, bias=wrong, b_t=True)
    assert wtl.gemm(a, a, bias=bias, b_t=True).shape == (4, 4)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_no_grad_path_same_bytes_and_errors(monkeypatch) -> None:
    pytest.importorskip("triton")
    from torch.autograd import forward_ad

    monkeypatch.setenv(wtl.ENV, "triton")
    torch.manual_seed(0)
    x = torch.randn(2, 3, 256, device="cuda", dtype=torch.bfloat16)
    weight = torch.randn(512, 256, device="cuda", dtype=torch.bfloat16)
    bias = torch.randn(512, device="cuda", dtype=torch.bfloat16)
    for args in ((x, weight), (x, weight, bias)):
        for dtype in (torch.bfloat16, torch.float32):
            with_grad = [t.clone().requires_grad_() for t in args]
            expected = wtl.wan_token_linear(*with_grad, out_dtype=dtype)
            assert expected.requires_grad
            with torch.no_grad():
                out = wtl.wan_token_linear(*args, out_dtype=dtype)
            assert out.dtype == dtype and torch.equal(out, expected)

    args = (x, weight, bias)
    with torch.no_grad():
        for i in range(3):
            with forward_ad.dual_level(), pytest.raises(NotImplementedError):
                dual = forward_ad.make_dual(args[i], args[i])
                wtl.wan_token_linear(*args[:i], dual, *args[i + 1 :])
        # Must not reach the kernel: it would read wrapped tensors as raw pointers.
        with pytest.raises(RuntimeError):
            torch.func.vmap(lambda _: wtl.wan_token_linear(*args))(x)
        monkeypatch.setattr(wtl, "_run", lambda *a: pytest.fail("raw kernel call"))
        with pytest.raises(RuntimeError):
            torch.func.functionalize(wtl.wan_token_linear)(*args)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("name", ["quack", "triton"])
def test_backward_record_names_the_backend_that_ran(monkeypatch, name) -> None:
    pytest.importorskip("triton")
    from rl_engine.backends.shared.triton.gemm import wan_token_linear as wtl_triton

    def fake_quack(a, b, *, bias, out_dtype, tuned, split_k):
        return wtl_triton.triton_gemm(a, b, bias=bias, out_dtype=out_dtype)

    monkeypatch.setattr(wtl, "_quack_gemm", lambda: fake_quack)
    monkeypatch.setenv(wtl.ENV, name)
    x = torch.randn(8, 256, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    weight = torch.randn(512, 256, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    reset_backward_runtime()
    out = wtl.wan_token_linear(x, weight)
    out.backward(torch.randn_like(out))
    record = snapshot_backward_runtime()["wan_token_linear"]
    kernel_id = {"quack": wtl.QUACK_KERNEL_ID, "triton": wtl_triton.TRITON_GEMM_KERNEL_ID}[name]
    assert kernel_id in record["kernel_id"], record
    assert record["family"] == {"quack": "cuda", "triton": "triton"}[name]
