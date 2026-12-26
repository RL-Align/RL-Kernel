# SPDX-License-Identifier: Apache-2.0
"""INK-56 fast dense linear: row independence, deterministic backward, accuracy."""

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")

if torch.cuda.is_available():
    from rl_engine.models.inkling2 import dense_linear as dl

DEV = "cuda"
F32, BF16 = torch.float32, torch.bfloat16
# (name, K, N, out dtype): the strict model's dense layers at Inkling 2 Mini size.
SHAPES = [
    ("wq", 2304, 3072, BF16),
    ("wk", 2304, 1024, BF16),
    ("wr", 2304, 384, BF16),
    ("sink", 2304, 24, BF16),
    ("sconv_proj", 2304, 32, BF16),
    ("wo", 3072, 2304, BF16),
    ("ctrl_down", 4608, 64, BF16),
    ("ctrl_gain", 64, 2304, BF16),
    ("router", 2304, 128, F32),
    ("expert_w2", 1152, 2304, BF16),
    ("odd", 200, 72, F32),
    ("odd_k", 100, 40, BF16),
]
IDS = [s[0] for s in SHAPES]


def _make(k, n, rows, seed=0):
    gen = torch.Generator(device=DEV).manual_seed(seed)
    x = (torch.randn(rows, k, device=DEV, generator=gen) * 0.5).bfloat16()
    w = (torch.randn(n, k, device=DEV, generator=gen) / k**0.5).bfloat16()
    return x, w


@pytest.mark.parametrize("name,k,n,out", SHAPES, ids=IDS)
def test_forward_is_row_independent_and_accurate(name, k, n, out):
    x, w = _make(k, n, 777)
    y = dl.fast_linear(x, w, out)
    assert y.dtype == out and y.shape == (777, n)
    ref = x.double() @ w.double().T
    tol = 1e-5 if out == F32 else 8e-3
    assert ((y.double() - ref).norm() / ref.norm()).item() < tol
    for idx in (
        torch.tensor([5], device=DEV),
        torch.arange(3, 777, 11, device=DEV),
        torch.randperm(777, device=DEV),
    ):
        assert torch.equal(dl.fast_linear(x[idx], w, out), y[idx])
    big = torch.cat([x, x.flip(0), x[:300]])
    assert torch.equal(dl.fast_linear(big, w, out)[:777], y)


def _grads(x0, w0, out, grad):
    x = x0.clone().requires_grad_()
    w = w0.clone().requires_grad_()
    dl.fast_linear(x, w, out).backward(grad)
    return x.grad, w.grad


@pytest.mark.parametrize("name,k,n,out", SHAPES, ids=IDS)
@pytest.mark.parametrize("rows", [300, 5000])
def test_backward_deterministic_and_close(name, k, n, out, rows):
    x, w = _make(k, n, rows, seed=1)
    grad = torch.randn(rows, n, device=DEV, generator=torch.Generator(device=DEV).manual_seed(2))
    grad = grad.to(out)
    dx1, dw1 = _grads(x, w, out, grad)
    dx2, dw2 = _grads(x, w, out, grad)
    assert torch.equal(dx1, dx2) and torch.equal(dw1, dw2)
    ref_dx = grad.double() @ w.double()
    ref_dw = grad.double().T @ x.double()
    assert ((dx1.double() - ref_dx).norm() / ref_dx.norm()).item() < 8e-3
    assert ((dw1.double() - ref_dw).norm() / ref_dw.norm()).item() < 8e-3
    # dX is row independent too
    sub = torch.arange(0, rows, 7, device=DEV)
    dx_sub, _ = _grads(x[sub], w, out, grad[sub])
    assert torch.equal(dx_sub, dx1[sub])


def test_lm_head_shape_misaligned_vocab():
    """2304 -> 200058 FP32 logits: the 200058-wide FP32 gradient rows are not
    16-byte aligned and take the zero-padded path."""
    x, w = _make(2304, 200058, 37, seed=3)
    y = dl.fast_linear(x, w, F32)
    ref = x.double() @ w.double().T
    assert ((y.double() - ref).norm() / ref.norm()).item() < 1e-5
    assert torch.equal(dl.fast_linear(x[:5], w, F32), y[:5])
    grad = torch.randn_like(y) * 1e-2
    dx, dw = _grads(x, w, F32, grad)
    dx2, dw2 = _grads(x, w, F32, grad)
    assert torch.equal(dx, dx2) and torch.equal(dw, dw2) and dw.shape == w.shape
    ref_dx = grad.double() @ w.double()
    assert ((dx.double() - ref_dx).norm() / ref_dx.norm()).item() < 8e-3


def test_leading_dims_and_empty_batch():
    x, w = _make(2304, 384, 24)
    y = dl.fast_linear(x.view(4, 6, 2304), w)
    assert torch.equal(y.view(24, 384), dl.fast_linear(x, w))
    empty = dl.fast_linear(x[:0], w)
    assert empty.shape == (0, 384)


def test_cuda_graph_capture():
    x, w = _make(2304, 1024, 512, seed=4)
    grad = torch.randn(512, 1024, device=DEV).bfloat16()
    eager = (dl.fast_linear(x, w), dl._input_grad(grad, w, BF16), dl._weight_grad(grad, x, BF16))
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):  # warm up outside the capture
        dl.fast_linear(x, w)
        dl._input_grad(grad, w, BF16)
        dl._weight_grad(grad, x, BF16)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = (
            dl.fast_linear(x, w),
            dl._input_grad(grad, w, BF16),
            dl._weight_grad(grad, x, BF16),
        )
    graph.replay()
    torch.cuda.synchronize()
    for a, b in zip(captured, eager, strict=True):
        assert torch.equal(a, b)


@pytest.mark.parametrize("name,k,n,out", SHAPES, ids=IDS)
def test_fast_gemm_fp32_matches_det_linear_patterns(name, k, n, out):
    """The strict model's det_linear calls the registry GEMM as x @ w.t(),
    grad @ w and grad.t() @ x; check all three against fast_linear."""
    x, w = _make(k, n, 600, seed=7)
    grad = torch.randn(600, n, device=DEV).to(out)
    y = dl.fast_gemm_fp32(x, w.t())
    assert y.dtype == F32
    assert torch.equal(y.to(out), dl.fast_linear(x, w, out))
    assert torch.equal(dl.fast_gemm_fp32(x[:7], w.t()), y[:7])
    dx_ref, dw_ref = _grads(x, w, out, grad)
    assert torch.equal(dl.fast_gemm_fp32(grad, w).to(BF16), dx_ref)
    assert torch.equal(dl.fast_gemm_fp32(grad.t(), x).to(BF16), dw_ref)


def test_concat_matches_separate_forward_and_is_deterministic():
    names = [("wq", 3072), ("wr", 384), ("gate", 3072), ("sink", 24)]
    gen = torch.Generator(device=DEV).manual_seed(11)
    x = (torch.randn(700, 2304, device=DEV, generator=gen) * 0.5).bfloat16()
    ws = [(torch.randn(n, 2304, device=DEV, generator=gen) / 48).bfloat16() for _, n in names]
    fused = dl.fast_linear_concat(x, ws)
    for out, w in zip(fused, ws, strict=True):
        assert torch.equal(out, dl.fast_linear(x, w))
    assert torch.equal(dl.fast_linear_concat(x[:9], ws)[3], fused[3][:9])

    def run():
        xg = x.clone().requires_grad_()
        wg = [w.clone().requires_grad_() for w in ws]
        outs = dl.fast_linear_concat(xg, wg)
        sum((o.float() * (i + 1)).sum() for i, o in enumerate(outs)).backward()
        return [xg.grad] + [w.grad for w in wg]

    first, second = run(), run()
    for a, b in zip(first, second, strict=True):
        assert torch.equal(a, b)
    ref_dx = sum((i + 1) * w.double().sum(0) for i, w in enumerate(ws)).expand(700, -1)
    assert ((first[0].double() - ref_dx).norm() / ref_dx.norm()).item() < 8e-3
    for i, (dw, w) in enumerate(zip(first[1:], ws, strict=True)):
        ref = (i + 1) * x.double().sum(0).expand(w.shape[0], -1)
        assert ((dw.double() - ref).norm() / ref.norm()).item() < 8e-3


@pytest.mark.parametrize("name,k,n,out", SHAPES, ids=IDS)
def test_linear_ops_equal_fp32_gemm_then_cast(name, k, n, out):
    """FAST_LINEAR_OPS (cast in the epilogue) == fast_gemm_fp32(...).to(dtype)."""
    if torch.cuda.get_device_capability()[0] != 10:
        pytest.skip("bitwise across tile widths is an SM100 property")
    ops = dl.FAST_LINEAR_OPS
    x, w = _make(k, n, 513, seed=17)
    grad = torch.randn(513, n, device=DEV).to(out)
    assert torch.equal(ops.forward(x, w, out), dl.fast_gemm_fp32(x, w.t()).to(out))
    assert torch.equal(ops.input_grad(grad, w, BF16), dl.fast_gemm_fp32(grad, w).to(BF16))
    assert torch.equal(ops.weight_grad(grad, x, BF16), dl.fast_gemm_fp32(grad.t(), x).to(BF16))
    big = torch.randn(5000, n, device=DEV).to(out)
    xb, _ = _make(k, n, 5000, seed=18)
    assert torch.equal(ops.weight_grad(big, xb, BF16), dl.fast_gemm_fp32(big.t(), xb).to(BF16))


@pytest.mark.parametrize("name,k,n,out", SHAPES, ids=IDS)
@pytest.mark.parametrize("rows", [1, 513, 5000])
def test_bf16_grouped_mm_reuse_matches_triton_kernel(name, k, n, out, rows):
    """torch._grouped_mm (one group) gives the Triton kernel's BF16 forward and dX
    bits, also on SM90, where the model keeps the Triton kernel for them.  dW and
    FP32 outputs always stay on the Triton kernel."""
    x, w = _make(k, n, rows, seed=23)
    grad = torch.randn(rows, n, device=DEV).to(out)
    triton_fwd = dl._triton_forward(x, w, out)
    triton_dx = dl._triton_input_grad(grad, w, BF16)
    if dl._grouped_mm_supports(x, w, out):
        assert torch.equal(dl._grouped_mm_forward(x, w), triton_fwd)
    if dl._grouped_mm_supports(grad, w, BF16):
        assert torch.equal(dl._grouped_mm_input_grad(grad, w), triton_dx)
    assert torch.equal(dl._forward(x, w, out), triton_fwd)
    assert torch.equal(dl._input_grad(grad, w, BF16), triton_dx)


@pytest.mark.parametrize("major", [9, 10])
def test_bf16_forward_and_dx_dispatch_by_arch(monkeypatch, major):
    """SM100 runs BF16 forward (above SMALL_ROWS) and dX on torch._grouped_mm; SM90 keeps
    the Triton kernel (faster there, same bits).  FP32 outputs use it on both."""
    from rl_engine.backends.shared.triton.moe import inkling2_moe as k

    monkeypatch.setattr(k, "_arch_major", lambda index: major)
    monkeypatch.setattr(dl, "_grouped_mm_forward", lambda x, w: "reuse")
    monkeypatch.setattr(dl, "_grouped_mm_input_grad", lambda g, w: "reuse")
    monkeypatch.setattr(dl, "_triton_forward", lambda x, w, o: "triton")
    monkeypatch.setattr(dl, "_triton_input_grad", lambda g, w, o: "triton")
    x, w = _make(2304, 3072, dl.SMALL_ROWS + 1)
    grad = torch.randn(64, 3072, device=DEV).bfloat16()
    want = "reuse" if major >= 10 else "triton"
    assert dl._forward(x, w, BF16) == want
    assert dl._input_grad(grad, w, BF16) == want
    assert dl._forward(x, w, F32) == "triton"
    assert dl._input_grad(grad.float(), w, F32) == "triton"


@pytest.mark.parametrize("name,k,n,out", [*SHAPES, ("q_group", 2304, 6552, BF16)])
@pytest.mark.parametrize("rows", [1, 8, 16, 17, 64, 200, 512, 513])
def test_small_tile_gives_the_pinned_bits(name, k, n, out, rows):
    """A decode-sized forward takes small tiles on SM100 and keeps every bit."""
    x, w = _make(k, n, rows, seed=31)
    small = dl._small_tile(x, w)
    sm100 = torch.cuda.get_device_capability()[0] >= 10
    assert (small is not None) == (sm100 and rows <= dl.SMALL_ROWS and k % 128 == 0)
    if small is not None:
        assert small.rows == (16 if rows <= 16 and n > 1024 and k % 256 == 0 else 64)
    pinned = dl._triton_forward(x, w, out)
    got = dl._forward(x, w, out)
    assert got.dtype == pinned.dtype and torch.equal(got, pinned)
    # the same rows inside a batch above the limit, and one row alone
    big = torch.cat([x, _make(k, n, dl.SMALL_ROWS, seed=32)[0]])
    assert torch.equal(dl._forward(big, w, out)[:rows], got)
    assert torch.equal(dl._forward(x[rows - 1 :], w, out), got[rows - 1 :])


def test_small_tile_in_a_cuda_graph():
    x, w = _make(2304, 1024, 64, seed=33)
    x2, _ = _make(2304, 1024, 64, seed=34)
    want = dl._triton_forward(x2, w, BF16)
    dl._forward(x, w, BF16)  # compile outside the capture
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = dl._forward(x, w, BF16)
    x.copy_(x2)
    graph.replay()
    assert torch.equal(out, want)
