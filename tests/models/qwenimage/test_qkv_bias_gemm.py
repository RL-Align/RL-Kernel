# SPDX-License-Identifier: Apache-2.0
"""Full-width CPU oracle, wrapper tests and native CUDA qualification."""

from types import SimpleNamespace

import pytest
import torch
from torch.nn import functional as F

from rl_engine.backends.cuda.model_specific.qwenimage import qkv_bias_gemm as cuda
from rl_engine.contracts.numerical import load_contract
from rl_engine.ops.autograd.canonical_backward import canonical_backward_session
from rl_engine.reference.model_specific.qwenimage.qkv_bias_gemm import QwenImageQKVBiasGemmReference
from rl_engine.runtime.registry import KernelRegistry
from rl_engine.validation.common.bitwise import tensor_bytes_equal

D = 3072
N = 3 * D
ref = QwenImageQKVBiasGemmReference()


def inputs(m, dtype):
    rng = torch.Generator().manual_seed(386)

    def rand(*shape):
        return (torch.randn(*shape, generator=rng) * 0.02).to(dtype)

    return rand(m, D), rand(N, D), rand(N), rand(m, N)


def check(actual, expected, dtype, judgment):
    spec = load_contract()["judgments"][judgment]["by_op_class"]["reduction"][
        str(dtype).split(".")[-1]
    ]
    torch.testing.assert_close(
        actual.cpu().float(), expected.float(), atol=spec["atol"], rtol=spec["rtol"]
    )


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_full_width_against_packed_linear(dtype):
    x, w, b, g = inputs(5, dtype)
    args = [t.float().requires_grad_() for t in (x, w, b)]
    y = ref.forward_fp32(*args)
    golden = F.linear(*args)
    check(y, golden, torch.float32, "forward_accuracy")
    for a, e in zip(
        torch.autograd.grad(y, args, g.float()),
        torch.autograd.grad(golden, args, g.float()),
        strict=True,
    ):
        check(a, e, torch.float32, "gradient_accuracy")
    assert tensor_bytes_equal(ref(x, w, b), y.detach().to(dtype))


def test_streams_and_rounding():
    x = torch.zeros(2, D * 2, dtype=torch.bfloat16)[:, ::2]
    x[:, 0] = 1
    x[:, 1] = 2**-9
    w = torch.zeros(N, D, dtype=x.dtype)
    w[:, :2] = 1
    for offset in (0, 4):
        b = torch.tensor([-1, 1 + offset, 2 + offset], dtype=x.dtype).repeat_interleave(D)
        y = ref(x, w, b).view(2, 3, 24, 128)
        # Rounding the dot before adding bias would yield zero in Q.
        for part, value in enumerate((2**-9, 2 + offset, 3 + offset)):
            assert (y[:, part] == value).all()


def test_dispatch_and_rejections():
    registry = KernelRegistry()
    name = "qwenimage_qkv_bias_gemm"
    assert isinstance(registry.get_op(name, "cpu"), type(ref))
    for platform in ("rocm", "musa", "npu"):
        assert registry._priority_map[platform][name] == []
    x, w, b = torch.empty(1, D), torch.empty(N, D), torch.empty(N)
    for args in ((x[:0], w, b), (x, w.T, b), (x, w, b[:-1]), (x, w[: N // 2], b[: N // 2])):
        with pytest.raises(ValueError):
            ref(*args)
    for args in ((x, w, None), (x, w, b.half()), (x.half(), w.half(), b.half())):
        with pytest.raises(TypeError):
            ref(*args)
    with pytest.raises(ValueError, match="NVIDIA"):
        cuda.require_device(x)


def run(op, data, order, cuts):
    x, w, b, g = data
    xx, ww, bb = [v.detach().requires_grad_() for v in (x[order], w, b)]
    keys = torch.stack([order, torch.zeros_like(order)], 1)
    with canonical_backward_session() as session:
        ys = [
            op(a, ww, bb, logical_keys=k, parameter_id="block0.image.qkv")
            for a, k in zip(xx.split(cuts), keys.split(cuts), strict=True)
        ]
        torch.autograd.backward(ys[::-1], list(g[order].split(cuts))[::-1])
    session.validate_complete()
    restore = order.argsort()
    return torch.cat(ys).detach()[restore], xx.grad[restore], ww.grad, bb.grad


@pytest.fixture
def cpu_op(monkeypatch):
    # Exercise the actual autograd/session wiring without claiming CUDA evidence.
    monkeypatch.setattr(cuda, "require_extension", lambda: None)
    monkeypatch.setattr(cuda, "require_device", lambda x: None)
    monkeypatch.setattr(cuda, "record_backward", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        cuda,
        "_C",
        SimpleNamespace(
            qwenimage_det_linear_forward=lambda x, w, b, act, save: (
                F.linear(x.float(), w.float(), b.float()).to(x.dtype),
            ),
            qwenimage_det_linear_backward_input=lambda g, w, d: (g @ w.float()).to(d),
            qwenimage_det_linear_backward_weight=lambda g, x, d, b: ((g.T @ x.float()).to(d),),
            qwenimage_det_linear_backward_bias=lambda g, d: g.sum(0).to(d),
        ),
    )
    return cuda.QwenImageQKVBiasGemmCudaOp()


def test_cpu_wrapper_with_standins(cpu_op):
    op = cpu_op
    x, w, b, g = inputs(5, torch.float32)
    with pytest.raises(RuntimeError, match="canonical"):
        op(x, w, b.requires_grad_())
    with pytest.raises(ValueError, match="logical_keys"):
        op(x, w, b, logical_keys=torch.zeros(5, 2))
    with torch.no_grad():
        assert torch.equal(op(x, w, b), F.linear(x, w, b))
    y, dx, dw, db = run(op, (x, w, b, g), torch.tensor([3, 1, 2, 4, 0]), 2)
    torch.testing.assert_close(y, F.linear(x, w, b))
    torch.testing.assert_close(dx, g @ w)
    assert tensor_bytes_equal(dw, g.T @ x)
    assert tensor_bytes_equal(db, g.sum(0))
    _, _, pdw, pdb = run(op, (x, w, b, g), torch.tensor([2, -1, 0, 1, 4, 3]), 3)
    assert tensor_bytes_equal(pdw, dw)
    assert tensor_bytes_equal(pdb, db)


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None, reason="NVIDIA CUDA required"
)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("m", [1, 17, 127, 128, 129, 4096, 6032, 6889])
def test_native_accuracy_and_replay(m, dtype):
    from rl_engine.backends.cuda.model_specific.qwenimage.tp_qkv_bias_gemm import (
        QwenImageTPQKVBiasGemmCudaOp,
    )

    data = inputs(m, dtype)
    args = [t.float().requires_grad_() for t in data[:3]]
    y = ref.forward_fp32(*args)
    grads = torch.autograd.grad(y, args, data[3].float())
    device_data = tuple(t.cuda() for t in data)
    op = cuda.QwenImageQKVBiasGemmCudaOp()
    order = torch.arange(m, device="cuda")
    base = run(op, device_data, order, m)
    check(base[0], y.detach(), dtype, "forward_accuracy")
    for a, e in zip(base[1:], grads, strict=True):
        check(a, e, dtype, "gradient_accuracy")
    for candidate in (
        run(op, device_data, order.flip(0), max(1, m // 2)),
        run(QwenImageTPQKVBiasGemmCudaOp(), device_data, order, m),
    ):
        for a, e in zip(candidate, base, strict=True):
            assert tensor_bytes_equal(a, e)


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None, reason="NVIDIA CUDA required"
)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_native_padding(dtype):
    data = tuple(t.cuda() for t in inputs(3, dtype))
    op = cuda.QwenImageQKVBiasGemmCudaOp()
    y, dx, dw, db = run(op, data, torch.arange(3, device="cuda"), 3)
    # -1 deliberately reuses a nonzero row and gradient with an inactive key.
    py, pdx, pdw, pdb = run(op, data, torch.tensor([2, -1, 0, 1], device="cuda"), 2)
    for a, e in zip((py[1:], pdx[1:], pdw, pdb), (y, dx, dw, db), strict=True):
        assert tensor_bytes_equal(a, e)


@pytest.mark.parametrize("m", [127, 128, 129])
def test_frozen_parameters_and_alignment(cpu_op, monkeypatch, m):
    # A contiguous offset view still needs realignment before vector loads.
    x = torch.zeros(m * D + 1)[1:].view(m, D).requires_grad_()
    w = torch.zeros(N, D)
    b = torch.zeros(N + 1)[1:]
    w[0, 0] = 2
    g = torch.zeros(m, N * 2)[:, ::2]
    g[:, 0] = torch.arange(m)
    calls = []

    def input_grad(grad, weight, dtype):
        assert grad.is_contiguous() and grad.data_ptr() % 16 == 0
        calls.append(len(grad))
        return grad @ weight

    monkeypatch.setattr(cuda._C, "qwenimage_det_linear_backward_input", input_grad)
    cpu_op(x, w, b).backward(g)
    assert calls == ([m] if m <= 128 else [128, 1])
    assert torch.equal(x.grad[:, 0], 2 * g[:, 0])
    assert torch.count_nonzero(x.grad[:, 1:]) == 0
    assert w.grad is b.grad is None


def test_paired_streams_and_reused_keys(cpu_op):
    paired_streams(cpu_op, "cpu")


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None, reason="NVIDIA CUDA required"
)
def test_native_paired_streams():
    paired_streams(cuda.QwenImageQKVBiasGemmCudaOp(), "cuda")


def paired_streams(op, device):
    # Exercise disjoint trainable subsets inside the same canonical session.
    x = torch.zeros(2, D, device=device)
    x[:, 0] = torch.tensor([2.0, 3.0], device=device)
    keys = torch.tensor([[0, 1, 0], [0, 1, 1]], device=device)
    wi = torch.zeros(N, D, device=device, requires_grad=True)
    bt = torch.ones(N, device=device, requires_grad=True)
    with canonical_backward_session() as session:
        image = op(
            x, wi, torch.zeros(N, device=device), logical_keys=keys, parameter_id="block0.image.qkv"
        )
        keys[1, 0] = -1
        text = op(x, torch.ones_like(wi), bt, logical_keys=keys, parameter_id="block0.text.qkv")
        keys.fill_(-1)
        torch.autograd.backward([text, image], [torch.full_like(text, 7), torch.ones_like(image)])
    session.validate_complete()
    assert (image == 0).all() and (text[0] == 3).all()
    assert (wi.grad[:, 0] == 5).all() and not torch.count_nonzero(wi.grad[:, 1:])
    assert (bt.grad == 7).all()


def test_bias_only_all_padding_rejected(cpu_op):
    x = torch.zeros(1, D)
    with canonical_backward_session(), pytest.raises(RuntimeError, match="no active logical rows"):
        cpu_op(
            x,
            torch.zeros(N, D),
            torch.zeros(N, requires_grad=True),
            logical_keys=torch.tensor([[-1, 0]]),
            parameter_id="image",
        ).sum().backward()


def cancellation_case(op, device, dtype):
    def offset(*shape):
        n = 1
        for size in shape:
            n *= size
        return torch.zeros(n + 1, device=device, dtype=dtype)[1:].view(shape)

    x = offset(3, D)
    x[:, :2] = 1
    w = offset(N, D)
    w[:, 0] = 1
    w[:, 1] = 2**-9
    b = offset(N).fill_(-1)
    g = offset(3, N)
    g[:, 0] = torch.tensor([1024, 1, -1024], device=device, dtype=dtype)
    keys = torch.tensor([[0, 0], [0, 1], [0, 2]], device=device)
    for t in (x, w, b):
        assert t.data_ptr() % 16 != 0
        t.requires_grad_()
    with canonical_backward_session() as session:
        y = op(x, w, b, logical_keys=keys, parameter_id="text.qkv")
        y.backward(g)
    session.validate_complete()
    # BF16 rounding before the bias or between gradient terms loses the residual.
    assert (y == 2**-9).all()
    assert (w.grad[0, :2] == 1).all() and torch.count_nonzero(w.grad) == 2
    assert b.grad[0] == 1 and torch.count_nonzero(b.grad) == 1
    assert torch.equal(x.grad[:, 0], g[:, 0])
    assert torch.equal(x.grad[:, 1], g[:, 0] * 2**-9)
    assert torch.count_nonzero(x.grad[:, 2:]) == 0
    with torch.no_grad():
        assert tensor_bytes_equal(y.detach(), op(x, w, b))


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_cpu_cancellation(cpu_op, dtype):
    cancellation_case(cpu_op, "cpu", dtype)


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None, reason="NVIDIA CUDA required"
)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_native_cancellation(dtype):
    cancellation_case(cuda.QwenImageQKVBiasGemmCudaOp(), "cuda", dtype)


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None, reason="NVIDIA CUDA required"
)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_native_dispatch_and_neighbors(dtype):
    from rl_engine.ops.autograd.backward_runtime import snapshot_backward_runtime

    op = KernelRegistry().get_op("qwenimage_qkv_bias_gemm", device="cuda")
    assert isinstance(op, cuda.QwenImageQKVBiasGemmCudaOp)
    x, w, b, g = [v.cuda() for v in inputs(129, dtype)]
    info = op.implementation_info(x, w, b)
    assert info["actual_backend"] == "cuda" and not info["fallback"]
    assert info["kernel_id"] == "rl_engine._C.qwenimage_det_linear_forward"
    lone = x[:1].detach().requires_grad_()
    y0 = op(lone, w, b)
    dx0 = torch.autograd.grad(y0, lone, g[:1])[0]
    x[-1].copy_(x[0])
    g[-1].copy_(g[0])
    y, dx, _, _ = run(op, (x, w, b, g), torch.arange(129, device=x.device), 129)
    for idx in (0, 128):
        assert tensor_bytes_equal(y[idx], y0[0])
        assert tensor_bytes_equal(dx[idx], dx0[0])
    trace = snapshot_backward_runtime()["qwenimage_qkv_bias_gemm"]
    assert trace["family"] == "cuda"
    assert trace["kernel_ids"] == [
        "rl_engine._C.qwenimage_det_linear_backward_" + name for name in ("input", "weight", "bias")
    ]


def test_failed_forward_preserves_session(cpu_op, monkeypatch):
    def fail(*args):
        raise RuntimeError("forward failed")

    monkeypatch.setattr(cuda._C, "qwenimage_det_linear_forward", fail)
    with canonical_backward_session() as session:
        with pytest.raises(RuntimeError, match="forward failed"):
            cpu_op(
                torch.zeros(1, D),
                torch.empty(N, D, requires_grad=True),
                torch.zeros(N),
                logical_keys=torch.tensor([[0, 0]]),
                parameter_id="image",
            )
        session.validate_complete()
