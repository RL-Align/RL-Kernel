# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""GPU tests of the strict SiTU-GLU operator (``situ-glu-cuda-v1`` / ``situ-glu-triton-v1``).

Checks accuracy against an FP64 reference (forward and autograd backward), bitwise batch
invariance and run-to-run determinism, and saturation behaviour for large |g| / |u|.
"""

import pytest
import torch

from rl_engine.ops.activation.situ_glu import situ_glu, situ_glu_reference

pytestmark = [pytest.mark.ws1, pytest.mark.cuda_only]

if not torch.cuda.is_available():
    pytest.skip("CUDA is required", allow_module_level=True)

BETA = 4.0
# (rows, I): Kimi routed expert I = 3072, dense I = 33792 / TP8 = 4224, odd row counts, and an
# I that is not a multiple of 8 (the CUDA profile then reduces dw one column at a time).
SHAPES = [(1, 3072), (7, 3072), (33, 4224), (129, 3072), (5, 1001)]
IMPLS = ["cuda", "triton"]
DTYPES = [torch.bfloat16, torch.float32]
LBS = [25.0, None]


def _make(rows, inter, dtype, with_w, scale=2.0, seed=0):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    x = (torch.randn(rows, 2 * inter, device="cuda", generator=gen) * scale).to(dtype)
    dout = torch.randn(rows, inter, device="cuda", generator=gen).to(dtype)
    w = torch.rand(rows, device="cuda", generator=gen) + 0.1 if with_w else None
    return x, w, dout


def _run(x, w, dout, impl, lb, beta=BETA):
    xg = x.detach().clone().requires_grad_(True)
    wg = None if w is None else w.detach().clone().requires_grad_(True)
    out = situ_glu(xg, beta=beta, linear_beta=lb, routing_weights=wg, impl=impl)
    out.backward(dout)
    return out.detach(), xg.grad, None if wg is None else wg.grad


def _ref_grads(x, w, dout, lb, beta=BETA):
    x64 = x.detach().double().requires_grad_(True)
    w64 = None if w is None else w.detach().double().requires_grad_(True)
    out = situ_glu_reference(x64, beta, lb, w64)
    out.backward(dout.double())
    return out.detach(), x64.grad, None if w64 is None else w64.grad


def _rel(a, b):
    a, b = a.double(), b.double()
    return ((a - b).norm() / b.norm().clamp_min(1e-300)).item()


def _ordered(t):
    i = t.view(torch.int16).to(torch.int32)
    m = i & 0x7FFF
    return torch.where(i < 0, -m, m)


@pytest.mark.parametrize("impl", IMPLS)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("with_w", [False, True])
@pytest.mark.parametrize("lb", LBS)
@pytest.mark.parametrize("rows, inter", SHAPES)
def test_forward_vs_fp64(impl, dtype, with_w, lb, rows, inter):
    x, w, _ = _make(rows, inter, dtype, with_w)
    out = situ_glu(x, beta=BETA, linear_beta=lb, routing_weights=w, impl=impl)
    assert out.dtype == dtype and out.shape == (rows, inter)
    ref = situ_glu_reference(x, BETA, lb, w)
    if dtype == torch.float32:
        assert _rel(out, ref) < 1e-6
        return
    ref_bf = ref.to(torch.bfloat16)
    diff = (_ordered(out) - _ordered(ref_bf)).abs()
    assert (diff == 0).float().mean().item() >= 0.999
    assert diff.max().item() <= 1


@pytest.mark.parametrize("impl", IMPLS)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("with_w", [False, True])
@pytest.mark.parametrize("lb", LBS)
@pytest.mark.parametrize("rows, inter", SHAPES)
def test_backward_vs_fp64(impl, dtype, with_w, lb, rows, inter):
    x, w, dout = _make(rows, inter, dtype, with_w)
    _, dx, dw = _run(x, w, dout, impl, lb)
    _, dx_ref, dw_ref = _ref_grads(x, w, dout, lb)
    assert dx.dtype == dtype
    tol = 1e-5 if dtype == torch.float32 else 1e-2
    assert _rel(dx, dx_ref) < tol
    if with_w:
        assert dw.dtype == torch.float32 and dw.shape == w.shape
        assert _rel(dw, dw_ref) < 1e-5
    else:
        assert dw is None


@pytest.mark.parametrize("impl", IMPLS)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("with_w", [False, True])
@pytest.mark.parametrize("lb", LBS)
def test_batch_invariance_bitwise(impl, dtype, with_w, lb):
    rows, inter = 37, 3072
    x, w, dout = _make(rows, inter, dtype, with_w, seed=3)
    out, dx, dw = _run(x, w, dout, impl, lb)
    for r in (0, 18, rows - 1):
        sl = slice(r, r + 1)
        o1, dx1, dw1 = _run(
            x[sl].contiguous(),
            None if w is None else w[sl].contiguous(),
            dout[sl].contiguous(),
            impl,
            lb,
        )
        assert torch.equal(o1, out[sl])
        assert torch.equal(dx1, dx[sl])
        if with_w:
            assert torch.equal(dw1, dw[sl])
    # A different batch composition (rows 5..30) must agree as well.
    sl = slice(5, 31)
    o2, dx2, dw2 = _run(
        x[sl].contiguous(),
        None if w is None else w[sl].contiguous(),
        dout[sl].contiguous(),
        impl,
        lb,
    )
    assert torch.equal(o2, out[sl]) and torch.equal(dx2, dx[sl])
    if with_w:
        assert torch.equal(dw2, dw[sl])


@pytest.mark.parametrize("impl", IMPLS)
@pytest.mark.parametrize("dtype", DTYPES)
def test_dw_run_to_run_deterministic(impl, dtype):
    x, w, dout = _make(129, 3072, dtype, True, seed=5)
    _, _, first = _run(x, w, dout, impl, 25.0)
    for _ in range(5):
        _, _, again = _run(x, w, dout, impl, 25.0)
        assert torch.equal(first, again)


@pytest.mark.parametrize("impl", IMPLS)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("with_w", [False, True])
@pytest.mark.parametrize("lb", LBS)
def test_saturation_finite_and_matches(impl, dtype, with_w, lb):
    rows, inter = 9, 3072
    x, w, dout = _make(rows, inter, dtype, with_w, seed=7)
    gen = torch.Generator(device="cuda").manual_seed(11)
    x = ((torch.rand(rows, 2 * inter, device="cuda", generator=gen) * 2 - 1) * 200).to(dtype)
    out, dx, dw = _run(x, w, dout, impl, lb)
    assert torch.isfinite(out).all() and torch.isfinite(dx).all()
    if with_w:
        assert torch.isfinite(dw).all()
    ref, dx_ref, dw_ref = _ref_grads(x, w, dout, lb)
    tol = 1e-5 if dtype == torch.float32 else 1e-2
    assert _rel(out, ref) < tol
    assert _rel(dx, dx_ref) < tol
    if with_w:
        assert _rel(dw, dw_ref) < 1e-5


@pytest.mark.parametrize("impl", IMPLS)
@pytest.mark.parametrize("dtype", DTYPES)
def test_misaligned_storage_bitwise(impl, dtype):
    """A 16-byte-misaligned view selects scalar memory instructions, never another order."""
    rows, inter = 17, 3072
    x, w, dout = _make(rows, inter, dtype, True, seed=9)

    def shifted(t):
        buf = torch.empty(t.numel() + 1, dtype=t.dtype, device=t.device)
        view = buf[1:].view(t.shape)
        view.copy_(t)
        assert view.data_ptr() % 16 != 0
        return view

    ref = _run(x, w, dout, impl, 25.0)
    xs = shifted(x).requires_grad_(True)
    wg = w.detach().clone().requires_grad_(True)
    out = situ_glu(xs, beta=BETA, linear_beta=25.0, routing_weights=wg, impl=impl)
    out.backward(shifted(dout))
    for a, b in zip((out.detach(), xs.grad, wg.grad), ref, strict=True):
        assert torch.equal(a, b)


def test_routing_weight_dtype():
    x = torch.zeros(2, 8, device="cuda")
    w = torch.zeros(2, dtype=torch.bfloat16, device=x.device)
    with pytest.raises(ValueError, match="routing_weights must be FP32"):
        situ_glu(x, beta=BETA, linear_beta=None, routing_weights=w)


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires two CUDA devices")
def test_triton_uses_input_device():
    with torch.cuda.device(0):
        x = torch.randn(4, 128, device="cuda:1", requires_grad=True)
        out = situ_glu(x, beta=BETA, linear_beta=None, impl="triton")
        out.sum().backward()
        assert torch.cuda.current_device() == 0
        ref = situ_glu_reference(x, BETA, None)
        torch.testing.assert_close(out, ref.float(), atol=1e-6, rtol=1e-5)
        expected = torch.autograd.grad(ref.sum(), x)[0]
        torch.testing.assert_close(x.grad, expected, atol=1e-6, rtol=1e-5)
