# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""CUDA checks shared by the model-specific token linear tests."""

import torch
import torch.nn.functional as F

from rl_engine.backends.cuda.gemm.token_linear import _gemm, token_linear
from tests.ops.gemm.test_token_linear import _check, _same_bits


def _inputs(m, k, n, *, bias=False):
    gen = torch.Generator(device="cuda").manual_seed(m)

    def draw(*shape, scale=1.0):
        value = torch.randn(*shape, device="cuda", generator=gen) * scale
        return value.bfloat16().requires_grad_()

    # Balance the forward, dX and dW products so each has RMS near one.
    x = draw(m, k, scale=(n / (m * k)) ** 0.25)
    w = draw(n, k, scale=(m / (n * k)) ** 0.25)
    dy = torch.randn(m, n, device="cuda", generator=gen) * (k / (m * n)) ** 0.25
    inputs = (x, w, draw(n)) if bias else (x, w)
    return inputs, dy


def _split_linear(backend, x, weight, parts):
    return torch.cat([token_linear(x, w, backend=backend) for w in weight.split(parts)], dim=-1)


def _check_rows(backend, inputs, y, dy, dx, *, parts=None):
    """Keep the same tokens and upstream gradients when changing the row count."""
    x, weight, *bias = (t.detach() for t in inputs)
    x, y, dy, dx = (t.flatten(0, -2) for t in (x, y, dy, dx))
    for count in (1, 8):
        rows = x[-count:].requires_grad_()
        if parts is None:
            out = token_linear(rows, weight, *bias, backend=backend)
        else:
            out = _split_linear(backend, rows, weight, parts)
        _same_bits(out, y[-count:])
        (grad,) = torch.autograd.grad(out, rows, dy[-count:])
        _same_bits(grad, dx[-count:])


def check_projection(backend, m, k, n, *, bias=False):
    """Check both output precisions and all gradients against FP64."""
    from rl_engine.backends.shared.triton.gemm.token_linear import bias_gradient

    inputs, dy = _inputs(m, k, n, bias=bias)
    x, w = inputs[:2]
    ref_inputs = tuple(t.detach().double().requires_grad_() for t in inputs)
    ref = F.linear(*ref_inputs)
    pre = token_linear(*inputs, backend=backend, out_dtype=torch.float32)
    y = token_linear(*inputs, backend=backend)
    _check(pre, ref, "forward_accuracy")
    _check(y, ref, "forward_accuracy")
    _same_bits(y, pre.bfloat16())

    for output in (y, pre):
        bf16 = output.dtype == torch.bfloat16
        grad = dy.to(output.dtype)
        grads = torch.autograd.grad(output, inputs, grad)
        expected = torch.autograd.grad(ref, ref_inputs, grad.double(), retain_graph=bf16)
        if bf16:
            _check_rows(backend, inputs, y, grad, grads[0])

        # FP32 upstream gradients always use the IEEE Triton path.
        route = backend if bf16 else "triton"
        accum = [
            _gemm(grad, w.detach(), None, torch.float32, route),
            _gemm(grad.t(), x.detach(), None, torch.float32, route),
        ]
        if bias:
            accum.append(bias_gradient(grad, torch.float32))
        for result, raw, gold in zip(grads, accum, expected, strict=True):
            _check(result, gold, "gradient_accuracy")
            _check(raw, gold, "gradient_accuracy")
            _same_bits(result, raw.to(result.dtype))


def check_packing(backend, rows, width, parts):
    """Compare a packed weight with its Q/K/V or gate/up slices."""
    n = sum(parts)
    (x, weight), dy = _inputs(2 * rows, width, n)
    x = x.view(2, rows, width)
    dy = dy.bfloat16().view(2, rows, n)
    fused = token_linear(x, weight, backend=backend)
    split = _split_linear(backend, x, weight, parts)
    _same_bits(fused, split)
    with torch.no_grad():
        _same_bits(fused[1], token_linear(x[1], weight, backend=backend))

    dx, dw = torch.autograd.grad(fused, (x, weight), dy)
    dx_split, dw_split = torch.autograd.grad(split, (x, weight), dy)
    _same_bits(dw, dw_split)
    _check_rows(backend, (x, weight), fused, dy, dx)
    _check_rows(backend, (x, weight), split, dy, dx_split, parts=parts)

    # Check the common result independently, without a full FP64 packed weight or dW.
    with torch.no_grad():
        pre = token_linear(x, weight, backend=backend, out_dtype=torch.float32)
        _same_bits(fused, pre.bfloat16())
        x64 = x.flatten(0, 1).double()
        dx64 = torch.zeros_like(x64)
        pre, fused, dy = (t.flatten(0, 1) for t in (pre, fused, dy))
        for start in range(0, n, 1024):
            cols = slice(start, start + 1024)
            w64 = weight[cols].double()
            grad = dy[:, cols].double()
            ref = F.linear(x64, w64)
            _check(pre[:, cols], ref, "forward_accuracy")
            _check(fused[:, cols], ref, "forward_accuracy")
            _check(dw[cols], grad.t() @ x64, "gradient_accuracy")
            dx64.addmm_(grad, w64)

    # Separately rounded dX contributions can differ from rounding one GEMM.
    _check(dx, dx64.view_as(dx), "gradient_accuracy")
    _check(dx_split, dx64.view_as(dx_split), "gradient_accuracy")
