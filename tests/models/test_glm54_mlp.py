# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Tests for GLM-5.4 dense FFN (12,288) and shared-expert MLP (2,048) (RFC #1388 row 23)."""

from __future__ import annotations

import math

import pytest
import torch

from rl_engine.contracts.numerical import load_contract, resolve_tolerance
from rl_engine.models.glm_loop.mlp import (
    GLM54_DENSE_INTERMEDIATE_SIZE,
    GLM54_HIDDEN_SIZE,
    GLM54_SHARED_EXPERT_INTERMEDIATE_SIZE,
    Glm54SwiGLUMLP,
    glm54_dense_ffn,
    glm54_mlp,
    glm54_mlp_reference_fp64,
    glm54_shared_expert_mlp,
    readback,
)
from rl_engine.ops.autograd.backward_runtime import (
    reset_backward_runtime,
    snapshot_backward_runtime,
)


def _ready() -> bool:
    if not torch.cuda.is_available() or torch.version.hip is not None:
        return False
    try:
        import rl_engine._C as ext
    except ImportError:
        return False
    need = (
        "swiglu_forward",
        "swiglu_backward",
        "swiglu_packed_forward",
        "swiglu_packed_backward",
    )
    return all(hasattr(ext, s) for s in need)


_REQUIRES_CUDA = pytest.mark.skipif(
    not _ready(), reason="requires CUDA rl_engine._C with SwiGLU kernels"
)


def _assert_bytes(actual: torch.Tensor, expected: torch.Tensor) -> None:
    assert actual.shape == expected.shape and actual.dtype == expected.dtype
    assert torch.isfinite(actual).all() and torch.isfinite(expected).all()
    assert torch.equal(
        actual.contiguous().view(torch.uint8), expected.contiguous().view(torch.uint8)
    )


def _limit(dtype: torch.dtype, *, gradient: bool = False):
    return resolve_tolerance(
        load_contract(),
        judgment="gradient_accuracy" if gradient else "forward_accuracy",
        op_class="reduction",
        dtype=dtype,
    )


def _make_weights(hidden: int, intermediate: int, seed: int):
    g = torch.Generator(device="cuda").manual_seed(seed)
    w_gate = (
        torch.randn((intermediate, hidden), device="cuda", generator=g) / math.sqrt(hidden)
    ).bfloat16()
    w_up = (
        torch.randn((intermediate, hidden), device="cuda", generator=g) / math.sqrt(hidden)
    ).bfloat16()
    w_down = (
        torch.randn((hidden, intermediate), device="cuda", generator=g) / math.sqrt(intermediate)
    ).bfloat16()
    return w_gate, w_up, w_down


def test_glm54_mlp_constants_and_cpu_validation():
    """Verify pinned GLM-5.4 widths and fail-closed CPU validation."""
    assert GLM54_HIDDEN_SIZE == 6144
    assert GLM54_DENSE_INTERMEDIATE_SIZE == 12288
    assert GLM54_SHARED_EXPERT_INTERMEDIATE_SIZE == 2048

    x = torch.zeros((2, 64), dtype=torch.bfloat16)
    wg = torch.zeros((128, 64), dtype=torch.bfloat16)
    wu = torch.zeros((128, 64), dtype=torch.bfloat16)
    wd = torch.zeros((64, 128), dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="CUDA device"):
        glm54_mlp(x, wg, wu, wd)
    with pytest.raises(ValueError, match="expected hidden_size=6144"):
        glm54_dense_ffn(x, wg, wu, wd)
    with pytest.raises(ValueError, match="expected hidden_size=6144"):
        glm54_shared_expert_mlp(x, wg, wu, wd)


@_REQUIRES_CUDA
@pytest.mark.parametrize(
    "kind,intermediate",
    [
        ("dense", GLM54_DENSE_INTERMEDIATE_SIZE),
        ("shared", GLM54_SHARED_EXPERT_INTERMEDIATE_SIZE),
    ],
)
@pytest.mark.parametrize("tokens", [1, 16, 65])
def test_glm54_mlp_fused_vs_unfused_and_fp64_gradients(kind, intermediate, tokens):
    """Verify GLM-5.4 dense (12,288) and shared (2,048) fused/unfused byte parity & FP64 grads."""
    hidden = GLM54_HIDDEN_SIZE
    g = torch.Generator(device="cuda").manual_seed(tokens + intermediate)
    x = torch.randn((tokens, hidden), device="cuda", generator=g).bfloat16()
    w_gate, w_up, w_down = _make_weights(hidden, intermediate, seed=100 + intermediate)
    w_fused = torch.cat((w_gate, w_up), dim=0).contiguous()

    # Scale dy so RMS(d_down_w), RMS(d_gate_w), and RMS(d_up_w) sit near ~0.5..1.0
    # (and zero/-dW negative controls fail decisively).
    # RMS(dw_down) ~ 0.6 * sqrt(T) * RMS(dy),
    # RMS(dw_gate) ~ 0.6 * sqrt(T * H / I) * RMS(dy).
    dy_x = torch.randn((tokens, hidden), device="cuda", generator=g).bfloat16()
    dy_w = (
        torch.randn((tokens, hidden), device="cuda", generator=g)
        * (0.6 / math.sqrt(tokens))
        * math.sqrt(intermediate / hidden)
    ).bfloat16()
    dy_down = (
        torch.randn((tokens, hidden), device="cuda", generator=g) * (0.8 / math.sqrt(tokens))
    ).bfloat16()

    fn = glm54_dense_ffn if kind == "dense" else glm54_shared_expert_mlp

    # Unfused path (forward + dX).
    x_u = x.clone().requires_grad_(True)
    wg_u = w_gate.clone().requires_grad_(True)
    wu_u = w_up.clone().requires_grad_(True)
    wd_u = w_down.clone().requires_grad_(True)
    y_u = fn(x_u, wg_u, wu_u, wd_u)
    (dx_u,) = torch.autograd.grad(y_u, (x_u,), dy_x)

    # Fused gate_up path (forward + dX).
    x_f = x.clone().requires_grad_(True)
    wf_f = w_fused.clone().requires_grad_(True)
    wd_f = w_down.clone().requires_grad_(True)
    y_f = fn(x_f, None, None, wd_f, fused_gate_up_weight=wf_f)
    (dx_f,) = torch.autograd.grad(y_f, (x_f,), dy_x)

    # Fused vs unfused outputs and dX are bitwise identical.
    _assert_bytes(y_u.detach(), y_f.detach())
    _assert_bytes(dx_u, dx_f)

    # Weight gradients with O(1) RMS scaling (fused vs unfused bitwise parity).
    wg_s = w_gate.clone().requires_grad_(True)
    wu_s = w_up.clone().requires_grad_(True)
    y_us = fn(x, wg_s, wu_s, w_down)
    dwg_u, dwu_u = torch.autograd.grad(y_us, (wg_s, wu_s), dy_w)

    wd_s = w_down.clone().requires_grad_(True)
    y_ud = fn(x, w_gate, w_up, wd_s)
    (dwd_u,) = torch.autograd.grad(y_ud, (wd_s,), dy_down)

    wf_s = w_fused.clone().requires_grad_(True)
    y_fs = fn(x, None, None, w_down, fused_gate_up_weight=wf_s)
    (dwf_f,) = torch.autograd.grad(y_fs, (wf_s,), dy_w)

    wd_fs = w_down.clone().requires_grad_(True)
    y_fd = fn(x, None, None, wd_fs, fused_gate_up_weight=w_fused)
    (dwd_f,) = torch.autograd.grad(y_fd, (wd_fs,), dy_down)

    _assert_bytes(torch.cat((dwg_u, dwu_u), dim=0), dwf_f)
    _assert_bytes(dwd_u, dwd_f)

    # Independent FP64 golden (forward, dX, and all three weight gradients).
    x_d = x.double().requires_grad_(True)
    y_ref = glm54_mlp_reference_fp64(x_d, w_gate, w_up, w_down)
    (dx_ref,) = torch.autograd.grad(y_ref, (x_d,), dy_x.double())

    wg_d = w_gate.double().requires_grad_(True)
    wu_d = w_up.double().requires_grad_(True)
    y_ref_s = glm54_mlp_reference_fp64(x.double(), wg_d, wu_d, w_down.double())
    dwg_ref, dwu_ref = torch.autograd.grad(y_ref_s, (wg_d, wu_d), dy_w.double())

    wd_d = w_down.double().requires_grad_(True)
    y_ref_d = glm54_mlp_reference_fp64(x.double(), w_gate.double(), w_up.double(), wd_d)
    (dwd_ref,) = torch.autograd.grad(y_ref_d, (wd_d,), dy_down.double())

    lim_bf = _limit(torch.bfloat16)
    lim_bf_g = _limit(torch.bfloat16, gradient=True)
    torch.testing.assert_close(y_u.float(), y_ref.float(), atol=lim_bf.atol, rtol=lim_bf.rtol)
    torch.testing.assert_close(dx_u.float(), dx_ref.float(), atol=lim_bf_g.atol, rtol=lim_bf_g.rtol)
    assert float(dx_ref.pow(2).mean().sqrt().item()) >= 0.25
    for bad_dx in (torch.zeros_like(dx_u), -dx_u):
        with pytest.raises(AssertionError):
            torch.testing.assert_close(
                bad_dx.float(), dx_ref.float(), atol=lim_bf_g.atol, rtol=lim_bf_g.rtol
            )
    for actual, ref in ((dwg_u, dwg_ref), (dwu_u, dwu_ref), (dwd_u, dwd_ref)):
        rms = float(ref.pow(2).mean().sqrt().item())
        assert rms >= 0.25, f"expected non-trivial dW RMS, got {rms:.4f}"
        torch.testing.assert_close(
            actual.float(), ref.float(), atol=lim_bf_g.atol, rtol=lim_bf_g.rtol
        )
        for bad in (torch.zeros_like(actual), -actual):
            with pytest.raises(AssertionError):
                torch.testing.assert_close(
                    bad.float(), ref.float(), atol=lim_bf_g.atol, rtol=lim_bf_g.rtol
                )


@_REQUIRES_CUDA
@pytest.mark.parametrize(
    "intermediate",
    [GLM54_DENSE_INTERMEDIATE_SIZE, GLM54_SHARED_EXPERT_INTERMEDIATE_SIZE],
)
def test_glm54_mlp_batch_invariance_repeatability_and_module(intermediate):
    """Single-token, shuffled-batch, and repeated runs match bit-for-bit."""
    hidden = GLM54_HIDDEN_SIZE
    tokens = 32
    g = torch.Generator(device="cuda").manual_seed(500 + intermediate)
    x = torch.randn((tokens, hidden), device="cuda", generator=g).bfloat16()
    dy = torch.randn((tokens, hidden), device="cuda", generator=g).bfloat16()

    mod = Glm54SwiGLUMLP(
        hidden_size=hidden,
        intermediate_size=intermediate,
        fused_gate_up=True,
        device="cuda",
        dtype=torch.bfloat16,
    )
    w_gate, w_up, w_down = _make_weights(hidden, intermediate, seed=700 + intermediate)
    with torch.no_grad():
        assert mod.gate_up_proj is not None
        mod.gate_up_proj.weight.copy_(torch.cat((w_gate, w_up), dim=0))
        mod.down_proj.weight.copy_(w_down)

    def _run(inp, grad_out):
        xi = inp.clone().requires_grad_(True)
        yi = mod(xi)
        (dxi,) = torch.autograd.grad(yi, (xi,), grad_out)
        return yi.detach(), dxi

    y1, dx1 = _run(x, dy)
    y2, dx2 = _run(x, dy)
    _assert_bytes(y1, y2)
    _assert_bytes(dx1, dx2)

    for idx in (0, 7, 15, 31):
        ys, dxs = _run(x[idx : idx + 1], dy[idx : idx + 1])
        _assert_bytes(ys, y1[idx : idx + 1])
        _assert_bytes(dxs, dx1[idx : idx + 1])

    perm = torch.randperm(tokens, generator=g, device="cuda")
    inv = perm.argsort()
    yp, dxp = _run(x[perm], dy[perm])
    _assert_bytes(yp[inv], y1)
    _assert_bytes(dxp[inv], dx1)


@_REQUIRES_CUDA
def test_glm54_mlp_dimension_guards_and_swapped_gate_up_negative_control():
    """Verify dense vs shared width guards, readback metadata, and swapped gate/up failure."""
    info = readback()
    assert info["gemm_backend"] in ("sm90", "triton_tree")
    assert info["swiglu_cuda"] is True and info["swiglu_packed_cuda"] is True

    hidden = GLM54_HIDDEN_SIZE
    w_gate, w_up, w_down = _make_weights(hidden, GLM54_SHARED_EXPERT_INTERMEDIATE_SIZE, seed=99)
    x = torch.randn((8, hidden), device="cuda", dtype=torch.bfloat16)

    # Dense wrapper rejects shared-expert width (2,048 != 12,288).
    with pytest.raises(ValueError, match="expected intermediate_size=12288"):
        glm54_dense_ffn(x, w_gate, w_up, w_down)

    # Swapping gate and up changes SiLU(gate) * up noticeably.
    y_ok = glm54_shared_expert_mlp(x, w_gate, w_up, w_down)
    y_swapped = glm54_shared_expert_mlp(x, w_up, w_gate, w_down)
    lim_bf = _limit(torch.bfloat16)
    assert not torch.allclose(y_ok.float(), y_swapped.float(), atol=lim_bf.atol, rtol=lim_bf.rtol)

    # Passing both separate (gate, up) and fused_gate_up_weight fails closed.
    w_fused = torch.cat((w_gate, w_up), dim=0).contiguous()
    with pytest.raises(ValueError, match="not both"):
        glm54_shared_expert_mlp(x, w_gate, w_up, w_down, fused_gate_up_weight=w_fused)


@_REQUIRES_CUDA
@pytest.mark.parametrize(
    "kind,intermediate",
    [
        ("dense", GLM54_DENSE_INTERMEDIATE_SIZE),
        ("shared", GLM54_SHARED_EXPERT_INTERMEDIATE_SIZE),
    ],
)
def test_glm54_mlp_real_seq_1024_3d_unfused_module_and_partial_grad(kind, intermediate):
    """Verify T=1,024 fused/unfused parity, 3D input, unfused module, and partial grad."""
    hidden = GLM54_HIDDEN_SIZE
    g = torch.Generator(device="cuda").manual_seed(1024 + intermediate)
    x_3d = torch.randn((2, 512, hidden), device="cuda", generator=g).bfloat16()
    w_gate, w_up, w_down = _make_weights(hidden, intermediate, seed=2048 + intermediate)
    w_fused = torch.cat((w_gate, w_up), dim=0).contiguous()

    mod_u = Glm54SwiGLUMLP(
        hidden_size=hidden,
        intermediate_size=intermediate,
        fused_gate_up=False,
        device="cuda",
        dtype=torch.bfloat16,
    )
    with torch.no_grad():
        assert mod_u.gate_proj is not None and mod_u.up_proj is not None
        mod_u.gate_proj.weight.copy_(w_gate)
        mod_u.up_proj.weight.copy_(w_up)
        mod_u.down_proj.weight.copy_(w_down)

    fn = glm54_dense_ffn if kind == "dense" else glm54_shared_expert_mlp
    y_u = mod_u(x_3d)
    y_f = fn(x_3d, None, None, w_down, fused_gate_up_weight=w_fused)
    assert y_u.shape == (2, 512, hidden)
    _assert_bytes(y_u, y_f)

    # Spot-check FP64 reference on the first 32 tokens of the 1,024-token batch.
    lim_bf = _limit(torch.bfloat16)
    y_ref = glm54_mlp_reference_fp64(x_3d.reshape(-1, hidden)[:32], w_gate, w_up, w_down)
    torch.testing.assert_close(
        y_u.reshape(-1, hidden)[:32].float(), y_ref.float(), atol=lim_bf.atol, rtol=lim_bf.rtol
    )

    # Partial grad: only down_weight requires grad (x, gate, up frozen).
    reset_backward_runtime()
    x_sub = x_3d[:, :16, :]
    dy_sub = (torch.randn_like(x_sub) * (0.8 / math.sqrt(32))).bfloat16()
    wd_only = w_down.clone().requires_grad_(True)
    y_p = fn(x_sub, None, None, wd_only, fused_gate_up_weight=w_fused)
    (dwd_only,) = torch.autograd.grad(y_p, (wd_only,), dy_sub)
    # SwiGLU backward did not execute and must not appear in backward runtime records.
    rec = snapshot_backward_runtime()["glm54_mlp"]
    assert all("swiglu" not in kid for kid in rec["kernel_ids"])
    wd_d = w_down.double().requires_grad_(True)
    y_pd = glm54_mlp_reference_fp64(x_sub.double(), w_gate.double(), w_up.double(), wd_d)
    (dwd_ref,) = torch.autograd.grad(y_pd, (wd_d,), dy_sub.double())
    lim_bf_g = _limit(torch.bfloat16, gradient=True)
    torch.testing.assert_close(
        dwd_only.float(), dwd_ref.float(), atol=lim_bf_g.atol, rtol=lim_bf_g.rtol
    )


@_REQUIRES_CUDA
def test_glm54_mlp_small_intermediate_fused_vs_unfused_dx_bitwise():
    """Preserve exact BF16 half-result dx rounding when 2 * I <= 32 (single leaf)."""
    x = torch.tensor([[1.0, 0.0]], device="cuda", dtype=torch.bfloat16)
    wg = torch.tensor([[1.0, -2.0]], device="cuda", dtype=torch.bfloat16)
    wu = torch.tensor([[1.0, -1.984375]], device="cuda", dtype=torch.bfloat16)
    wd = torch.tensor([[1.0], [0.0]], device="cuda", dtype=torch.bfloat16)
    dy = torch.tensor([[1.0, 0.0]], device="cuda", dtype=torch.bfloat16)
    w_fused = torch.cat((wg, wu), dim=0).contiguous()

    xu = x.clone().requires_grad_(True)
    yu = glm54_mlp(xu, wg, wu, wd)
    (dxu,) = torch.autograd.grad(yu, (xu,), dy)

    xf = x.clone().requires_grad_(True)
    yf = glm54_mlp(xf, None, None, wd, fused_gate_up_weight=w_fused)
    (dxf,) = torch.autograd.grad(yf, (xf,), dy)

    _assert_bytes(yu.detach(), yf.detach())
    _assert_bytes(dxu, dxf)


@_REQUIRES_CUDA
def test_glm54_mlp_sm90_cublaslt_and_unaligned_fused_vs_unfused_dx_bitwise(monkeypatch):
    """Fused and unfused dX must share exact BF16 rounding on SM90 cuBLASLt and unaligned I."""
    from rl_engine.models.glm_loop import mlp as mlp_mod

    # 1. Unaligned intermediate width (I = 40, 2*I = 80 > 32, I % 32 != 0) on triton_tree.
    g = torch.Generator(device="cuda").manual_seed(2340)
    x_ua = torch.randn((8, 64), device="cuda", generator=g).bfloat16()
    wg_ua, wu_ua, wd_ua = _make_weights(64, 40, seed=2341)
    wf_ua = torch.cat((wg_ua, wu_ua), dim=0).contiguous()
    dy_ua = torch.randn((8, 64), device="cuda", generator=g).bfloat16()

    xu = x_ua.clone().requires_grad_(True)
    (dxu,) = torch.autograd.grad(glm54_mlp(xu, wg_ua, wu_ua, wd_ua), (xu,), dy_ua)
    xf = x_ua.clone().requires_grad_(True)
    (dxf,) = torch.autograd.grad(
        glm54_mlp(xf, None, None, wd_ua, fused_gate_up_weight=wf_ua), (xf,), dy_ua
    )
    _assert_bytes(dxu, dxf)

    # 2. Simulated SM90 cuBLASLt path (full-K FP32 accumulation + single BF16 cast) on I = 64
    #    (2*I = 128 > 32): construct values where single-GEMM K=2*I rounds differently from
    #    bf16(d_gate @ W_gate) + bf16(d_up @ W_up), and verify fused matches unfused bit-for-bit.
    calls: list[tuple[int, int]] = []

    def _sim_sm90_fwd(a: torch.Tensor, w: torch.Tensor, *, native_op=None) -> torch.Tensor:
        del native_op
        return (a.float() @ w.float().t()).bfloat16()

    def _sim_sm90_dx(grad_out: torch.Tensor, w: torch.Tensor, *, native_op=None) -> torch.Tensor:
        del native_op
        calls.append((int(grad_out.shape[1]), int(w.shape[0])))
        return (grad_out.float() @ w.float()).bfloat16()

    def _sim_sm90_dw(a: torch.Tensor, grad_out: torch.Tensor, *, native_op=None) -> torch.Tensor:
        del native_op
        return (grad_out.float().t() @ a.float()).bfloat16()

    monkeypatch.setattr(
        mlp_mod, "resolve_mlp_gemm_backend", lambda device=None, backend=None: "sm90"
    )
    monkeypatch.setattr(mlp_mod, "det_gemm_linear", _sim_sm90_fwd)
    monkeypatch.setattr(mlp_mod, "det_gemm_linear_input_gradient", _sim_sm90_dx)
    monkeypatch.setattr(mlp_mod, "det_gemm_linear_weight_gradient", _sim_sm90_dw)

    inter = 64
    hidden = 64
    x_s = torch.randn((4, hidden), device="cuda", generator=g).bfloat16()
    wg_s, wu_s, wd_s = _make_weights(hidden, inter, seed=2364)
    wf_s = torch.cat((wg_s, wu_s), dim=0).contiguous()
    dy_s = torch.randn((4, hidden), device="cuda", generator=g).bfloat16()

    # Confirm the two rounding modes genuinely differ on this input (non-vacuous test).
    d_act_chk = _sim_sm90_dx(dy_s, wd_s)
    gu_chk = _sim_sm90_fwd(x_s, wf_s)
    dg_chk, du_chk = mlp_mod._C.swiglu_packed_backward(d_act_chk, gu_chk)
    dx_single_k = _sim_sm90_dx(torch.cat((dg_chk, du_chk), dim=-1), wf_s)
    dx_split_k = _sim_sm90_dx(dg_chk, wg_s) + _sim_sm90_dx(du_chk, wu_s)
    assert not torch.equal(
        dx_single_k.view(torch.uint16), dx_split_k.view(torch.uint16)
    ), "test input should distinguish single-K vs split-K BF16 rounding"

    calls.clear()
    xu_s = x_s.clone().requires_grad_(True)
    yu_s = glm54_mlp(xu_s, wg_s, wu_s, wd_s, backend="sm90")
    (dxu_s,) = torch.autograd.grad(yu_s, (xu_s,), dy_s)
    calls_unfused = list(calls)

    calls.clear()
    xf_s = x_s.clone().requires_grad_(True)
    yf_s = glm54_mlp(xf_s, None, None, wd_s, fused_gate_up_weight=wf_s, backend="sm90")
    (dxf_s,) = torch.autograd.grad(yf_s, (xf_s,), dy_s)
    calls_fused = list(calls)

    assert calls_fused == calls_unfused == [(hidden, hidden), (inter, inter), (inter, inter)]
    _assert_bytes(yu_s.detach(), yf_s.detach())
    _assert_bytes(dxu_s, dxf_s)
