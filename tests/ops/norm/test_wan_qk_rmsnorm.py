# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Wan 2.1/2.2 normalizes projected Q and K before splitting into 128-wide heads."""

import math

import pytest
import torch

from rl_engine.backends.cuda.norm.rmsnorm import RMSNormCudaOp
from rl_engine.backends.extension import _C, _EXT_AVAILABLE
from rl_engine.contracts.numerical import load_contract, resolve_tolerance
from rl_engine.ops.autograd.canonical_backward import canonical_backward_session
from rl_engine.ops.norm.canonical_rmsnorm import canonical_cuda_rmsnorm
from rl_engine.reference.norm.rms_norm import NativeRMSNormOp

pytestmark = [
    pytest.mark.ws1,
    pytest.mark.cuda_only,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA"),
]
_EPS = 1e-6
_HEAD = 128


@pytest.fixture(autouse=True)
def _strict_cuda(monkeypatch):
    assert _EXT_AVAILABLE, "Wan Q/K RMSNorm requires the CUDA extension"
    for symbol in ("rmsnorm_forward", "rmsnorm_backward_dx", "reduce_rows_fp32_left_fold"):
        assert hasattr(_C, symbol), f"Missing CUDA kernel: {symbol}"
    monkeypatch.setattr(torch.backends.cuda.matmul, "allow_tf32", False)
    monkeypatch.setattr(torch.backends.cudnn, "allow_tf32", False)
    with torch.autocast("cuda", enabled=False):
        yield


def _inputs(width, tokens):
    g = torch.Generator(device="cuda").manual_seed(width + tokens)
    # Scale x and dy together to keep RMS(y), RMS(dx) and RMS(dw) near one.
    scale = math.sqrt(tokens)
    x = torch.randn(1, tokens, width, device="cuda", generator=g) / scale
    dy = torch.randn(1, tokens, width, device="cuda", generator=g) / scale
    weight = 1 + 0.2 * torch.randn(width, device="cuda", generator=g)
    # Different head energies make the wrong reduction axis observable.
    x.unflatten(-1, (-1, _HEAD)).mul_(
        torch.linspace(0.4, 1.5, width // _HEAD, device="cuda")[:, None]
    )
    return x.bfloat16(), weight.bfloat16(), dy.bfloat16()


def _run(op, x, weight, dy):
    x = x.detach().requires_grad_()
    weight = weight.detach().requires_grad_()
    y = op(x, weight, eps=_EPS)
    dx, dw = torch.autograd.grad(y, (x, weight), dy)
    return y.detach(), dx, dw


def _assert_bytes(actual, expected):
    assert actual.shape == expected.shape and actual.dtype == expected.dtype
    assert torch.isfinite(actual).all() and torch.isfinite(expected).all()
    assert torch.equal(
        actual.contiguous().view(torch.uint8), expected.contiguous().view(torch.uint8)
    )


def _limit(dtype, gradient=False):
    return resolve_tolerance(
        load_contract(),
        judgment="gradient_accuracy" if gradient else "forward_accuracy",
        op_class="reduction",
        dtype=dtype,
    )


@pytest.mark.parametrize(
    "width,tokens",
    [(1536, 512), (1536, 9360), (1536, 32760), (3072, 1024), (3072, 2640)],
)
def test_wan_qk_rmsnorm_accuracy_and_rounding(width, tokens):
    # Phase A text K and video Q/K lengths. Quantize before constructing the reference.
    inputs = _inputs(width, tokens)
    fp32 = tuple(t.float() for t in inputs)
    reference = _run(NativeRMSNormOp().forward_fp32, *fp32)
    actual = _run(RMSNormCudaOp(), *inputs)
    # Replay the same CUDA template in FP32 to check the arithmetic before the store.
    unrounded = _run(RMSNormCudaOp(), *fp32)
    for i, (low, high, ref) in enumerate(zip(actual, unrounded, reference, strict=True)):
        assert low.dtype == torch.bfloat16
        assert high.dtype == ref.dtype == torch.float32
        for candidate in (low, high):
            limit = _limit(candidate.dtype, gradient=i > 0)
            assert torch.isfinite(candidate).all()
            torch.testing.assert_close(candidate.float(), ref, atol=limit.atol, rtol=limit.rtol)
        _assert_bytes(low, high.bfloat16())


def _canonical(x, weight, dy, order, chunk):
    # Keys identify (sample, position) independently of the physical micro-batches.
    keys = torch.stack((order // 257, order % 257), dim=1)
    rows = x.index_select(0, order).requires_grad_()
    weight = weight.detach().requires_grad_()
    grads = dy.index_select(0, order).split(chunk)
    with canonical_backward_session() as session:
        # All uses of the shared parameter must be registered before backward.
        outputs = [
            canonical_cuda_rmsnorm(
                part, weight, eps=_EPS, logical_keys=ids, parameter_id="wan.norm_q.weight"
            )
            for part, ids in zip(rows.split(chunk), keys.split(chunk), strict=True)
        ]
        dx, dw = torch.autograd.grad(outputs, (rows, weight), grads)
        session.validate_complete()
    inverse = order.argsort()
    return torch.cat(outputs).detach()[inverse], dx[inverse], dw


@pytest.mark.parametrize("width", [1536, 3072])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_wan_qk_rmsnorm_rebatch_all_rows(width, dtype):
    tokens = 3 * 257
    x, weight, dy = (t.to(dtype).squeeze(0) for t in _inputs(width, tokens))
    expected = _run(RMSNormCudaOp(), x, weight, dy)
    indices = torch.arange(tokens, device=x.device)
    g = torch.Generator(device=x.device).manual_seed(width)
    shuffled = torch.randperm(tokens, generator=g, device=x.device)
    for order, chunk in [(indices, 257), (shuffled, 113)]:
        actual = _canonical(x, weight, dy, order, chunk)
        for result, ref in zip(actual, expected, strict=True):
            _assert_bytes(result, ref)


def test_wan_qk_rmsnorm_weight_gradient_order_and_rounding():
    # With x=8, x**2 + eps rounds to 64 in FP32. Each dW contribution equals dy.
    x = torch.full((4, 1536), 8.0, device="cuda", dtype=torch.bfloat16)
    weight = torch.ones_like(x[0])
    dy = torch.ones_like(x)
    dy[2] = -1
    dy[1::2] = 2**-10
    expected = _run(RMSNormCudaOp(), x, weight, dy)[2]
    halves = zip(x.chunk(2), dy.chunk(2), strict=True)
    partials = [_run(RMSNormCudaOp(), a, weight, b)[2] for a, b in halves]
    _assert_bytes(expected, torch.full_like(weight, 2**-9))
    assert not torch.equal(partials[0] + partials[1], expected)
    _assert_bytes(_canonical(x, weight, dy, torch.arange(4, device=x.device), 2)[2], expected)

    # The smaller increment is lost next to 1 even in FP32. Sorting now matters.
    dy[1::2] = 2**-26
    order = torch.tensor([0, 2, 1, 3], device=x.device)
    expected = _run(RMSNormCudaOp(), x, weight, dy)[2]
    _assert_bytes(expected, torch.full_like(weight, 2**-26))
    physical = _run(RMSNormCudaOp(), x[order], weight, dy[order])[2]
    assert not torch.equal(physical, expected)
    _assert_bytes(_canonical(x, weight, dy, order, 2)[2], expected)


@pytest.mark.parametrize("width", [1536, 3072])
def test_wan_qk_rmsnorm_epsilon(width):
    x = torch.full((1, width), 2**-10, device="cuda", dtype=torch.bfloat16)
    x[:, 1::2] *= -1
    weight = torch.ones_like(x[0])
    ref = NativeRMSNormOp().forward_fp32(x.float(), weight.float(), eps=1e-6)
    op = RMSNormCudaOp()
    actual = op(x.float(), weight.float(), eps=_EPS)
    limit = _limit(torch.float32)
    torch.testing.assert_close(actual, ref, atol=limit.atol, rtol=limit.rtol)
    _assert_bytes(op(x, weight, eps=_EPS), actual.bfloat16())
    wrong = op(x.float(), weight.float(), eps=1e-5)
    assert not torch.allclose(wrong, ref, atol=limit.atol, rtol=limit.rtol)


@pytest.mark.parametrize("width", [1536, 3072])
def test_wan_qk_rmsnorm_layout_invariance(width):
    x, weight, dy = _inputs(width, 257)
    op = RMSNormCudaOp()
    y, dx, dw = _run(op, x, weight, dy)
    with torch.no_grad():
        _assert_bytes(op(x, weight, eps=_EPS), y)
    g = torch.Generator(device="cuda").manual_seed(width)
    for batch, tokens in [(1, 257), (2, 257), (1, 513), (3, 1024)]:
        # Keep logical row order and add zero upstream gradients so dw is comparable.
        xb = torch.randn(batch, tokens, width, device=x.device, dtype=x.dtype, generator=g)
        grad = torch.zeros_like(xb)
        rows = (batch - 1, slice(tokens - 257, tokens))
        xb[rows] = x[0]
        grad[rows] = dy[0]
        yb, dxb, dwb = _run(op, xb, weight, grad)
        _assert_bytes(yb[rows], y[0])
        _assert_bytes(dxb[rows], dx[0])
        _assert_bytes(dwb, dw)


@pytest.mark.parametrize("width", [1536, 3072])
def test_wan_qk_rmsnorm_rejects_per_head_reference(width):
    x, weight, _ = _inputs(width, 17)
    full = NativeRMSNormOp().forward_fp32(x.float(), weight.float(), eps=_EPS)
    heads = x.float().unflatten(-1, (-1, _HEAD))
    wrong = torch.nn.functional.rms_norm(heads, (_HEAD,), eps=_EPS).flatten(-2) * weight.float()
    limit = _limit(torch.bfloat16)
    actual = RMSNormCudaOp()(x, weight, eps=_EPS)
    torch.testing.assert_close(actual.float(), full, atol=limit.atol, rtol=limit.rtol)
    assert not torch.allclose(wrong.bfloat16().float(), full, atol=limit.atol, rtol=limit.rtol)
