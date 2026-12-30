# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""pi0.5 projection dimensions and the row-count and packing contracts of RFC #1538."""
import pytest
import torch

from rl_engine.contracts.numerical import load_contract, resolve_tolerance
from rl_engine.models.pi05.linear import project
from rl_engine.validation.common.batch_invariance import bits_equal

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None, reason="CUDA BF16"
)
SHAPES = [
    (1152, 1152, True),
    (1152, 3456, True),
    (1152, 4304, True),
    (4304, 1152, True),
    (1152, 2048, True),
    (2048, 2048, False),
    (2048, 256, False),
    (2048, 2560, False),
    (2048, 16384, False),
    (16384, 2048, False),
    (1024, 2048, False),
    (1024, 256, False),
    (1024, 2560, False),
    (2048, 1024, False),
    (1024, 4096, False),
    (4096, 1024, False),
]


def check(value, ref, judgment):
    from rl_engine.validation.operators.operator_specs import OP_SPECS

    limit = resolve_tolerance(
        load_contract(),
        judgment=judgment,
        op_class=OP_SPECS["token_linear"].op_class,
        dtype=value.dtype,
    )
    torch.testing.assert_close(value.double(), ref, atol=limit.atol, rtol=limit.rtol)


def test_project_adds_bias_before_bf16_rounding():
    # 1 + 2**-8 is exactly halfway between two BF16 values. Rounding
    # twice would lose both half steps and return 1 instead of 1 + 2**-7.
    x = torch.ones((1, 2), device="cuda", dtype=torch.bfloat16)
    w = x.new_tensor([[1, 2**-8]])
    bias = x.new_tensor([2**-8])
    expected = (x.float() @ w.float().T + bias.float()).bfloat16()
    assert bits_equal(project(x, w, bias), expected)


@pytest.mark.parametrize("k,n,bias", SHAPES)
def test_projection(k, n, bias):
    from rl_engine.backends.cuda.gemm.token_linear import token_linear

    rng = torch.Generator(device="cuda").manual_seed(153805)

    def draw(*shape):
        return torch.randn(*shape, generator=rng, device="cuda")

    m = 256
    # Balance forward, dx and dw RMS as in the shared operator tests.
    x = (draw(m, k) * (n / (m * k)) ** 0.25).bfloat16()
    w = (draw(n, k) * (m / (n * k)) ** 0.25).bfloat16()
    b = draw(n).bfloat16() if bias else None
    dy = (draw(m, n) * (k / (m * n)) ** 0.25).bfloat16()
    args = (x, w, b) if bias else (x, w)
    for t in args:
        t.requires_grad_()
    out = project(*args)
    ref = x.detach().double() @ w.detach().double().T
    if bias:
        ref += b.detach().double()
    check(out, ref, "forward_accuracy")
    check(token_linear(*args, fixed_tile=True, out_dtype=torch.float32), ref, "forward_accuracy")
    gradients = torch.autograd.grad(out, args, dy)
    expected = [dy.double() @ w.detach().double(), dy.double().T @ x.detach().double()]
    if bias:
        expected.append(dy.double().sum(0))
    repeated = torch.autograd.grad(project(*args), args, dy)
    for grad, gold, again in zip(gradients, expected, repeated, strict=True):
        check(grad, gold, "gradient_accuracy")
        assert bits_equal(grad, again)
    # Pad the input and upstream gradient with zeros, preserving the row order.
    extended = torch.nn.functional.pad(x.detach(), (0, 0, 0, 968 - m)).requires_grad_()
    y = project(extended, w, b)
    padded = torch.autograd.grad(
        y, (extended, *args[1:]), torch.nn.functional.pad(dy, (0, 0, 0, 968 - m))
    )
    assert bits_equal(project(x[:10], w, b), out[:10])
    assert bits_equal(y[:m], out)
    assert bits_equal(padded[0][:m], gradients[0])
    for a, c in zip(padded[1:], gradients[1:], strict=True):
        assert bits_equal(a, c)


@pytest.mark.parametrize(
    "k,split,bias",
    [
        (1152, (1152, 1152, 1152), True),
        (2048, (2048, 256, 256), False),
        (1024, (2048, 256, 256), False),
    ],
)
def test_packed_qkv(k, split, bias):
    rng = torch.Generator(device="cuda").manual_seed(14)

    def draw(*shape):
        return torch.randn(*shape, generator=rng, device="cuda", dtype=torch.bfloat16)

    x, w = draw(10, k), draw(sum(split), k)
    b = draw(sum(split)) if bias else None
    biases = b.split(split) if bias else (None,) * 3
    parts = [project(x, a, c) for a, c in zip(w.split(split), biases, strict=True)]
    assert bits_equal(project(x, w, b), torch.cat(parts, -1))


def test_project_pins_the_tile(monkeypatch):
    from rl_engine.backends.cuda.gemm.token_linear import _bf16_launcher
    from rl_engine.backends.shared.triton.gemm import token_linear as kernel

    configurations = []
    config = kernel._gemm_config

    def record(*args, **kwargs):
        result = config(*args, **kwargs)
        configurations.append((result[1][-4:-1], result[2]))
        return result

    monkeypatch.setattr(kernel, "_gemm_config", record)
    w = torch.ones(2048, 1024, device="cuda", dtype=torch.bfloat16)
    _bf16_launcher.cache_clear()
    for rows in (10, 968):
        project(w.new_ones(rows, 1024), w)
    assert len(configurations) == 2
    assert configurations[0] == configurations[1]
