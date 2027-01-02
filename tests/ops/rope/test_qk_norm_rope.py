# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Tests for qk_norm_rope (RFC #1477 row 07): FP64 reference and the Miles formula."""

from __future__ import annotations

import ast
import hashlib
import math
import os
from types import SimpleNamespace

import pytest
import torch
from torch._dynamo.exc import BackendCompilerFailed, Unsupported

from rl_engine.contracts.numerical import load_contract, resolve_tolerance
from rl_engine.ops.rope import qk_norm_rope as ops

BF16, FP32, EPS = torch.bfloat16, torch.float32, 1e-6
_MILES_SHA256 = "57b4766dddeca3513f1174837cd3c9fd1207c7c219e962c808a848c9b0b412d0"
_DEVICES = [
    "cpu",
    pytest.param(
        "cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
    ),
]


def _backend(device):
    return "triton" if device == "cuda" else "reference"


def _inputs(device, tokens, batch=1, seed=0, heads=24, width=128):
    """Q, weight, one table per sample and an output gradient."""
    generator = torch.Generator().manual_seed(seed)

    def normal(*shape):
        return torch.randn(shape, generator=generator)

    x, weight = normal(batch, tokens, heads, width), 1 + 0.3 * normal(width)
    angles = 3 * normal(batch, tokens, width // 2)
    grad = normal(batch, tokens, heads, width)
    return [
        tensor.to(device) for tensor in (x.to(BF16), weight.to(BF16), angles.cos(), angles.sin())
    ] + [grad.to(device, BF16)]


def _assert_bits(actual, expected):
    assert actual.dtype == expected.dtype and actual.shape == expected.shape
    assert torch.equal(
        actual.contiguous().view(torch.uint8), expected.contiguous().view(torch.uint8)
    )


# Flux3RMSNorm and apply_rope of miles/backends/fsdp_utils/models/native/flux3_image/modeling.py,
# radixark/miles_diffusion 300da2ae78bf, by the Miles authors.
def _miles(x, weight, cos, sin, eps=EPS, out_dtype=BF16):
    x_float = x.float()
    rrms = torch.rsqrt(torch.mean(x_float**2, dim=-1, keepdim=True) + eps)
    normed = x_float * rrms * weight.float()
    cos, sin = cos[..., None, :], sin[..., None, :]
    pairs = normed.reshape(*normed.shape[:-1], -1, 2)
    even = cos * pairs[..., 0] + (-sin) * pairs[..., 1]
    odd = sin * pairs[..., 0] + cos * pairs[..., 1]
    return torch.stack((even, odd), dim=-1).reshape_as(x).to(out_dtype)


def _fp64(x, weight, cos, sin, eps=EPS):
    values = x.double()
    normed = values / (values.square().mean(-1, keepdim=True) + eps).sqrt() * weight.double()
    pairs = torch.view_as_complex(normed.reshape(*x.shape[:-1], -1, 2))
    phase = torch.complex(cos.double(), sin.double())[..., None, :]
    return torch.view_as_real(pairs * phase).flatten(-2)


def _ratio(actual, reference, judgment):
    """Largest error over the WS1 reduction limit, with the reference RMS brought near 1."""
    tier = resolve_tolerance(
        load_contract(), judgment=judgment, op_class="reduction", dtype=actual.dtype
    )
    scale = 2.0 ** torch.log2(reference.square().mean().sqrt()).round()
    actual, reference = actual.double() / scale, reference / scale
    return ((actual - reference).abs() / (tier.atol + tier.rtol * reference.abs())).max().item()


def _split_halves(values, cos, sin, *, backend):
    first, second = values.chunk(2, dim=-1)
    cos, sin = cos[..., None, :], sin[..., None, :]
    return torch.cat((first * cos - second * sin, first * sin + second * cos), dim=-1)


def _pinned_miles():
    path = os.environ.get("FLUX3_MILES")
    if not path:
        return None
    with open(path, "rb") as file:
        source = file.read()
    assert hashlib.sha256(source).hexdigest() == _MILES_SHA256
    names = {"Flux3RMSNorm", "apply_rope"}
    body = [node for node in ast.parse(source).body if getattr(node, "name", "") in names]
    assert len(body) == 2
    future = ast.parse("from __future__ import annotations").body
    namespace = {"torch": torch, "nn": torch.nn}
    exec(compile(ast.Module(future + body, []), path, "exec"), namespace)

    def forward(x, weight, cos, sin):
        normed = namespace["Flux3RMSNorm"].forward(SimpleNamespace(scale=weight), x)
        return namespace["apply_rope"](normed, normed, torch.cat((cos, sin), dim=-1), BF16)[0]

    return forward


def _miles_oracles():
    """The copy above and, with FLUX3_MILES set, the pinned file."""
    return [oracle for oracle in (_miles, _pinned_miles()) if oracle]


@pytest.mark.parametrize("device", _DEVICES)
def test_output(monkeypatch, device):
    x, weight, cos, sin, _ = _inputs(device, 576)
    x[0, 0] = 0
    x[0, 1] = (x[0, 1].float() * 1e-3).to(BF16)
    backend = _backend(device)
    reference = _fp64(x, weight, cos, sin)
    assert 0.8 < reference.square().mean().sqrt() < 1.25

    def fp32():
        return ops.qk_norm_rope_fp32(x, weight, cos, sin, eps=EPS, backend=backend)

    def public(function=ops.qk_norm_rope):
        return function(x, weight, cos, sin, eps=EPS, backend=backend)

    value = fp32()
    assert _ratio(value, reference, "forward_accuracy") <= 1
    _assert_bits(public(), value.to(BF16))
    for oracle in _miles_oracles():
        _assert_bits(public(), oracle(x, weight, cos, sin))
    with torch.autocast(device, BF16):
        _assert_bits(public(), value.to(BF16))
    with torch.inference_mode():
        _assert_bits(public(), value.to(BF16))
    narrow = _inputs(device, 8, heads=1, width=8)[:4]
    _assert_bits(ops.qk_norm_rope(*narrow, eps=EPS, backend=backend), _miles(*narrow))
    rotate = ops.multi_axis_rope
    wrong = {
        "eps = 0": lambda: ops._norm_rope(x, weight, cos, sin, 0.0, backend, FP32),
        "split halves": _split_halves,
        "weight left out": lambda: ops.qk_norm_rope_fp32(
            x, torch.ones_like(weight), cos, sin, eps=EPS, backend=backend
        ),
        "rounded after the norm": lambda h, c, s, **kw: rotate(h.to(BF16).float(), c, s, **kw),
    }
    for name, fault in wrong.items():
        with monkeypatch.context() as patch:
            if name in ("split halves", "rounded after the norm"):
                patch.setattr(ops, "multi_axis_rope", fault)
                fault = fp32
            assert _ratio(fault()[:, 1:], reference[:, 1:], "forward_accuracy") > 1, name

    passed = []

    def record(h, c, s, *, backend):
        passed.append(backend)
        return rotate(h, c, s, backend=_backend(device))

    with monkeypatch.context() as patch:
        patch.setattr(ops, "multi_axis_rope", record)
        for function in (ops.qk_norm_rope, ops.qk_norm_rope_fp32):
            function(*narrow, eps=EPS)
            function(*narrow, eps=EPS, backend="given")
    assert passed == ["triton", "given"] * 2

    x, weight, cos, sin, _ = _inputs(device, 4608, seed=1)
    torch.compiler.reset()
    try:
        compiled = public(torch.compile(ops.qk_norm_rope))
    except BackendCompilerFailed as error:
        pytest.skip(f"torch.compile cannot build here: {error}")
    _assert_bits(compiled, public())
    torch.compiler.reset()
    _assert_bits(public(torch.compile(ops.qk_norm_rope, dynamic=True, backend="eager")), public())
    torch.compiler.reset()
    with pytest.raises(Unsupported):
        public(torch.compile(ops.qk_norm_rope, fullgraph=True))


class _RoundGradient(torch.autograd.Function):
    @staticmethod
    def forward(ctx, values):
        return values.clone()

    @staticmethod
    def backward(ctx, grad):
        return grad.to(BF16).float()


@pytest.mark.parametrize("tokens", [1, 576, 4608])
@pytest.mark.parametrize("device", _DEVICES)
def test_gradients(monkeypatch, device, tokens):
    x, weight, cos, sin, grad = _inputs(device, tokens)
    backend = _backend(device)

    def gradients(function, x, weight):
        x, weight = x.clone().requires_grad_(), weight.clone().requires_grad_()
        output = function(x, weight, cos, sin)
        output.backward(grad.to(output.dtype))
        return x.grad, weight.grad

    def public(x, weight, cos, sin):
        return ops.qk_norm_rope(x, weight, cos, sin, eps=EPS, backend=backend)

    def before_cast(x, weight, cos, sin):
        return ops._norm_rope(x, weight, cos, sin, EPS, backend, FP32)

    reference = gradients(_fp64, x.double(), weight.double())
    reference = [value.double() for value in reference]
    assert 0.8 < reference[0].square().mean().sqrt() < 1.25

    def ratios():
        dx, dw = gradients(public, x, weight)
        dx32, dw32 = gradients(before_cast, x.float(), weight.float())
        _assert_bits(dx32.to(BF16), dx)
        _assert_bits(dw32.to(BF16), dw)
        return [
            _ratio(actual, expected, "gradient_accuracy")
            for actual, expected in zip((dx32, dx, dw), (reference[0], *reference))
        ], _ratio(dw32, reference[1], "gradient_accuracy")

    graded, dw_fp32 = ratios()
    print(f"{device} {tokens} tokens: dX FP32, dX BF16, dW BF16", graded, "dW FP32", dw_fp32)
    assert all(ratio <= 1 for ratio in graded), graded
    dx, dw = gradients(public, x, weight)
    for oracle in _miles_oracles():
        for actual, expected in zip((dx, dw), gradients(oracle, x, weight)):
            _assert_bits(actual, expected)
    dx32 = gradients(before_cast, x.float(), weight.float())[0]
    for actual, expected in zip((dx32, dx, dw), (reference[0], *reference)):
        for factor in (0.0, 0.5, 1.1):
            assert _ratio(actual * factor, expected, "gradient_accuracy") > 1, factor

    rotate = ops.multi_axis_rope
    monkeypatch.setattr(
        ops, "multi_axis_rope", lambda h, c, s, **kw: rotate(_RoundGradient.apply(h), c, s, **kw)
    )
    early, early_dw = ratios()
    print("rotated gradient rounded before the norm", early, "dW FP32", early_dw)
    assert early[0] > 1, early


@pytest.mark.parametrize("function", [ops.qk_norm_rope, ops.qk_norm_rope_fp32])
@pytest.mark.parametrize("device", _DEVICES)
def test_rows_independent(monkeypatch, device, function):
    backend = _backend(device)
    x, weight, cos, sin, grad = _inputs(device, 4608, batch=2)

    def run(x, cos, sin, grad, weight=weight):
        x, weight = x.detach().requires_grad_(), weight.detach().requires_grad_()
        output = function(x, weight, cos, sin, eps=EPS, backend=backend)
        return output.detach(), *torch.autograd.grad(output, (x, weight), grad.to(output.dtype))

    def same(actual, expected):
        for left, right in zip(actual, expected, strict=True):
            _assert_bits(left, right)

    output, dx, dw = batch = run(x, cos, sin, grad)
    for b in range(2):
        for tokens in (slice(0, 1), slice(-8, None), slice(0, 576), slice(0, 4608)):
            alone = run(
                x[b : b + 1, tokens], cos[b, tokens], sin[b, tokens], grad[b : b + 1, tokens]
            )
            same(alone[:2], (output[b : b + 1, tokens], dx[b : b + 1, tokens]))

    for width, heads in [(2**k, 1) for k in range(1, 8)] + [(128, 24)]:
        for seed in range(3):
            q, scale, c, s, g = _inputs(device, 1024, seed=seed, heads=heads, width=width)
            long = run(q, c, s, g, scale)
            for tokens in range(1, 17):
                part = slice(None), slice(tokens)
                same(
                    run(q[part], c[part], s[part], g[part], scale)[:2],
                    (long[0][part], long[1][part]),
                )

    def joined(value):
        return value.flatten(0, 1)[None]

    same(run(*map(joined, (x, cos, sin, grad))), (joined(output), joined(dx), dw))

    def transposed(value):
        return value.transpose(1, 2).contiguous().transpose(1, 2)

    def strided(value):
        return torch.stack((value, -value), dim=-1)[..., 0]

    def width_outermost(value):
        return value.permute(3, 0, 1, 2).contiguous().permute(1, 2, 3, 0)

    for layout in (transposed, width_outermost, strided):
        assert not layout(x).is_contiguous()
        same(run(layout(x), cos, sin, layout(grad), strided(weight)), batch)
    expanded = x[:, :1].expand(-1, 576, -1, -1)
    rest = cos[:, :576], sin[:, :576], grad[:, :576]
    same(run(expanded, *rest), run(expanded.contiguous(), *rest))

    for samples, tokens in ((0, 4608), (2, 0)):
        part = slice(samples), slice(tokens)
        empty = run(x[part], cos[part], sin[part], grad[part])
        assert empty[0].shape == x[part].shape and not empty[2].any()

    rotate = ops.multi_axis_rope
    monkeypatch.setattr(
        ops,
        "multi_axis_rope",
        lambda h, c, s, **kw: rotate(h, c[:1].expand_as(c), s[:1].expand_as(s), **kw),
    )
    assert not torch.equal(run(x, cos, sin, grad)[0], output), "table of sample 0 for both samples"


def _zeros(*shape, dtype=BF16, **kwargs):
    return torch.zeros(shape, dtype=dtype, **kwargs)


_ARGUMENTS = {
    "x": _zeros(2, 3, 4, 8),
    "weight": _zeros(8),
    "cos": _zeros(3, 4, dtype=FP32),
    "sin": _zeros(3, 4, dtype=FP32),
    "eps": EPS,
}
_TABLES = r"cos and sin must both be \[3, 4\] or \[2, 3, 4\]"


@pytest.mark.parametrize(
    "change, error, message",
    [
        ({"x": _zeros(2, 3, 4, 8, dtype=FP32)}, TypeError, "x must be bfloat16"),
        ({"x": _zeros(3, 4, 8)}, ValueError, "x must be"),
        ({"x": _zeros(2, 3, 0, 8)}, ValueError, "x must be"),
        ({"x": _zeros(2, 3, 4, 7), "weight": _zeros(7)}, ValueError, "D must be"),
        ({"x": _zeros(2, 3, 4, 0), "weight": _zeros(0)}, ValueError, "D must be"),
        *[
            (
                {
                    "x": _zeros(2, 3, 4, width),
                    "weight": _zeros(width),
                    "cos": _zeros(3, width // 2, dtype=FP32),
                    "sin": _zeros(3, width // 2, dtype=FP32),
                },
                ValueError,
                "D must be",
            )
            for width in (1, 6, 96, 120, 256)
        ],
        ({"weight": _zeros(8, dtype=FP32)}, TypeError, "weight must be bfloat16"),
        ({"weight": _zeros(6)}, ValueError, "weight must be"),
        ({"weight": _zeros(1, 8)}, ValueError, "weight must be"),
        ({"cos": _zeros(3, 4)}, TypeError, "cos and sin must be float32"),
        ({"sin": _zeros(3, 4)}, TypeError, "cos and sin must be float32"),
        ({"cos": _zeros(3, 8, dtype=FP32), "sin": _zeros(3, 8, dtype=FP32)}, ValueError, _TABLES),
        ({"cos": _zeros(2, 4, dtype=FP32), "sin": _zeros(2, 4, dtype=FP32)}, ValueError, _TABLES),
        ({"sin": _zeros(2, 3, 4, dtype=FP32)}, ValueError, _TABLES),
        ({"x": _zeros(2, 3, 4, 8, device="meta")}, ValueError, "inputs must be on one device"),
        ({"weight": _zeros(8, device="meta")}, ValueError, "inputs must be on one device"),
        (
            {"cos": _zeros(3, 4, dtype=FP32, device="meta")},
            ValueError,
            "inputs must be on one device",
        ),
        (
            {"sin": _zeros(3, 4, dtype=FP32, device="meta")},
            ValueError,
            "inputs must be on one device",
        ),
        (
            {"cos": _zeros(3, 4, dtype=FP32, requires_grad=True)},
            ValueError,
            "cos and sin take no gradient",
        ),
        (
            {"sin": _zeros(3, 4, dtype=FP32, requires_grad=True)},
            ValueError,
            "cos and sin take no gradient",
        ),
        ({"eps": 0.0}, ValueError, "eps must be"),
        ({"eps": -EPS}, ValueError, "eps must be"),
        ({"eps": math.nan}, ValueError, "eps must be"),
        ({"eps": math.inf}, ValueError, "eps must be"),
        ({"eps": 1e-46}, ValueError, "eps must be"),
        ({"eps": 1e300}, ValueError, "eps must be"),
        ({"eps": None}, TypeError, "eps must be"),
        ({"eps": "1e-6"}, TypeError, "eps must be"),
        ({"eps": True}, TypeError, "eps must be"),
    ],
)
def test_rejects(change, error, message):
    for function in (ops.qk_norm_rope, ops.qk_norm_rope_fp32):
        function(**_ARGUMENTS, backend="reference")
        with pytest.raises(error, match=f"^qk_norm_rope: {message}"):
            function(**{**_ARGUMENTS, "backend": "reference", **change})
