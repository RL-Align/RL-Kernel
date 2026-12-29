# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

import pytest
import torch

from rl_engine.backends.shared.triton.norm.rmsnorm import TwoRoundingsOp
from rl_engine.contracts.numerical import load_contract, resolve_tolerance
from rl_engine.models.qwen3tts.rmsnorm import rmsnorm_residual
from rl_engine.validation.common.batch_invariance import bits_equal


def test_reject_broadcast_and_wrong_precision():
    x = torch.zeros(2, 1024, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="residual"):
        rmsnorm_residual(x, x[0], x[:1])
    with pytest.raises(ValueError, match="BF16"):
        rmsnorm_residual(x, x[0].float())
    with pytest.raises(ValueError, match="residual"):
        rmsnorm_residual(x[:, :128], x[0, :128], x[:, :128])


def _run(x, w, r, dy, *, reference=False):
    inputs = [
        t.detach().to(torch.float64 if reference else t.dtype).requires_grad_()
        for t in (x, w, r)
        if t is not None
    ]
    x, w = inputs[:2]
    if reference:
        stream = x if r is None else (x + inputs[2]).bfloat16().double()
        y = stream * (stream.square().mean(-1, keepdim=True) + 1e-6).rsqrt()
        out = y.bfloat16().double() * w
    else:
        out, stream = rmsnorm_residual(*inputs)
    return (out, stream, *torch.autograd.grad(out, inputs, dy.to(out)))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("width,add", [(128, False), (1024, False), (1024, True)])
def test_accuracy_and_batching(width, add):
    torch.manual_seed(1478)

    def rand(*shape):
        return torch.randn(*shape, device="cuda", dtype=torch.bfloat16) / 16

    x = rand(256, width)
    w = (torch.rand(width, device="cuda") + 0.5).bfloat16()
    r = rand(*x.shape) if add else None
    dy = rand(*x.shape)
    actual = _run(x, w, r, dy)
    expected = _run(x, w, r, dy, reference=True)
    stream = x + r if add else x
    assert bits_equal(stream, actual[1])
    assert actual[0].numel() >= 10_000
    assert (actual[0] != expected[0].bfloat16()).double().mean() <= 0.01
    assert bits_equal(actual[0], TwoRoundingsOp()(stream, w, eps=1e-6))
    for i, (a, b) in enumerate(zip(actual, expected, strict=True)):
        tol = resolve_tolerance(
            load_contract(),
            judgment="forward_accuracy" if i < 2 else "gradient_accuracy",
            op_class="reduction",
            dtype=torch.bfloat16,
        )
        torch.testing.assert_close(a.double(), b, atol=tol.atol, rtol=tol.rtol)
    for shape in [(256, width), (2, 8, 16, width), (4, 64, width)]:
        other = _run(x.view(shape), w, r.view(shape) if add else None, dy.view(shape))
        for a, b in zip(actual, other, strict=True):
            assert bits_equal(a, b.reshape_as(a))
    for n in (1, 17, 129):
        small = _run(x[:n], w, r[:n] if add else None, dy[:n])
        masked = dy.clone()
        masked[n:] = 0
        padded = _run(x, w, r, masked)
        for a, b in zip(small, padded, strict=True):
            assert bits_equal(a, b if b.ndim == 1 else b[:n])
    if add:
        wrong = x.float() + r.float()
        wrong = (wrong * (wrong.square().mean(-1, keepdim=True) + 1e-6).rsqrt()).bfloat16() * w
        assert not bits_equal(actual[0], wrong)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_residual_branch_gradient():
    torch.manual_seed(7)
    x, r = [
        torch.randn(17, 1024, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        for _ in range(2)
    ]
    w = torch.randn_like(x[0], requires_grad=True)
    y, stream = rmsnorm_residual(x, w, r)
    dy, ds = torch.randn_like(y), torch.randn_like(stream)
    dx, dr, dw = torch.autograd.grad((y, stream), (x, r, w), (dy, ds))
    separate = (x + r).detach().requires_grad_()
    norm = TwoRoundingsOp()(separate, w, eps=1e-6)
    dnorm, dweight = torch.autograd.grad(norm, (separate, w), dy)
    assert bits_equal(dx, dnorm + ds) and bits_equal(dx, dr)
    assert bits_equal(dw, dweight)
