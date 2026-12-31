# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""The FFN at the widths of Cosmos3-Nano."""

import pytest
import torch
import torch.nn.functional as F

from rl_engine.backends.cuda.activation.swiglu_two_roundings import swiglu_two_roundings
from rl_engine.backends.cuda.gemm.token_linear import token_linear
from rl_engine.models.cosmos3.swiglu_ffn import swiglu_ffn
from rl_engine.validation.common.batch_invariance import bits_equal
from tests.ops.gemm.test_token_linear import _check

pytestmark = [
    pytest.mark.ws1,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="requires NVIDIA CUDA"),
]
HIDDEN, INTERMEDIATE = 4096, 12288


def make_inputs(tokens):
    """The scales give the output and all gradients an RMS near 1."""
    generator = torch.Generator("cuda").manual_seed(tokens)

    def draw(rows, cols, scale):
        return (scale * torch.randn(rows, cols, device="cuda", generator=generator)).bfloat16()

    ratio = INTERMEDIATE / HIDDEN
    gate = (4 / ratio * (2 * ratio / tokens) ** 0.5) ** 0.2  # RMS of gate(x) and up(x)
    size, product = gate**3 * ratio**0.5 / 2, gate**2 / 2
    x = draw(tokens, HIDDEN, size)
    gate_up = draw(2 * INTERMEDIATE, HIDDEN, gate / size / HIDDEN**0.5)
    down = draw(HIDDEN, INTERMEDIATE, 1 / product / INTERMEDIATE**0.5)
    return x, gate_up, down, draw(tokens, HIDDEN, 1 / product / tokens**0.5)


def run(function, x, *weights, dy):
    """The output and the gradients of input and weights."""
    leaves = [t.detach().requires_grad_() for t in (x, *weights)]
    output = function(*leaves)
    return [output.detach(), *torch.autograd.grad(output, leaves, dy)]


def reference(x, gate_weight, up_weight, down_weight):
    """FP64 with the BF16 roundings of the FFN, forward and backward."""
    gate, up = (
        F.linear(x.bfloat16().double(), weight).bfloat16() for weight in (gate_weight, up_weight)
    )
    product = F.silu(gate.double()).bfloat16().double() * up.double()
    return F.linear(product.bfloat16().double(), down_weight)


def single_rounding(x, gate_weight, up_weight, down_weight):
    """The product in FP32, as in SGLang."""
    gate, up = (token_linear(x, weight).float() for weight in (gate_weight, up_weight))
    return token_linear((F.silu(gate) * up).bfloat16(), down_weight)


@pytest.mark.parametrize("tokens", [256, 390, 2730])
def test_reference(tokens):
    x, gate_up, down, dy = make_inputs(tokens)
    weights = *gate_up.chunk(2), down
    actual = run(swiglu_ffn, x, *weights, dy=dy)
    expected = run(reference, x.double(), *(weight.double() for weight in weights), dy=dy.double())
    for index, pair in enumerate(zip(actual, expected, strict=True)):
        _check(*pair, "gradient_accuracy" if index else "forward_accuracy")

    # The limits above also accept one rounding, but half of its outputs have other bits.
    rounded = expected[0].bfloat16()
    assert (actual[0] != rounded).double().mean() < 0.2
    assert (single_rounding(x, *weights) != rounded).double().mean() > 0.5


def test_one_matrix():
    """The same bits as with two matrices, which one product for both would not give."""
    x, gate_up, down, dy = make_inputs(390)
    output, dx, *grad_gate_up, grad_down = run(swiglu_ffn, x, *gate_up.chunk(2), down, dy=dy)
    two = output, dx, torch.cat(grad_gate_up), grad_down

    def split_matrix(x, gate_up, down):
        return swiglu_ffn(x, *gate_up.chunk(2), down)

    one = run(split_matrix, x, gate_up, down, dy=dy)
    assert all(map(bits_equal, one, two))

    def merged_product(x, gate_up, down):
        gate, up = token_linear(x, gate_up).chunk(2, dim=-1)
        return token_linear(swiglu_two_roundings(gate, up), down)

    merged = run(merged_product, x, gate_up, down, dy=dy)
    assert [bits_equal(*pair) for pair in zip(merged, two)] == [True, False, True, True]


def test_token_alone():
    x, gate_up, down, dy = make_inputs(390)
    weights = *gate_up.chunk(2), down
    alone, batch = (
        run(lambda x: swiglu_ffn(x, *weights), x[rows], dy=dy[rows])
        for rows in (slice(5, 6), slice(None))
    )
    assert all(bits_equal(a, b[5:6]) for a, b in zip(alone, batch))
