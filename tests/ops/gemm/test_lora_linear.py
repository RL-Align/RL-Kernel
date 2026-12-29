# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""``lora_linear`` on the GEN projections of Cosmos3-Edge."""

import pytest
import torch

from rl_engine.backends.cuda.gemm.fp32_linear import fp32_linear
from rl_engine.backends.cuda.gemm.token_linear import token_linear
from rl_engine.contracts.numerical import load_contract, resolve_tolerance
from rl_engine.ops.gemm.lora_linear import lora_linear
from rl_engine.validation.common.batch_invariance import bits_equal

pytestmark = [
    pytest.mark.ws1,
    pytest.mark.skipif(
        not torch.cuda.is_available() or torch.version.hip is not None,
        reason="requires NVIDIA CUDA",
    ),
]

WIDTH, RANK, SCALE = 2048, 64, 0.7
SPLIT = (2048, 1024, 1024)  # Q, K and V. The output projection has the shape of Q.


def make_inputs(tokens, outputs):
    """Input, weight, LoRA pair and output gradient. The scales give the base output, the LoRA
    output and the gradients of the base layer and the factors an RMS of 1, before ``SCALE``."""
    generator = torch.Generator("cuda").manual_seed(tokens)

    def draw(rows, cols, rms):
        return torch.randn(rows, cols, device="cuda", generator=generator) * rms

    size = ((outputs * RANK) ** 0.5 / (WIDTH * tokens)) ** (1 / 3)
    x = draw(tokens, WIDTH, size).bfloat16()
    weight = draw(outputs, WIDTH, WIDTH**-0.5 / size).bfloat16()
    lora_a = draw(RANK, WIDTH, (outputs / tokens) ** 0.5 / (WIDTH * size**2))
    lora_b = draw(outputs, RANK, (tokens * WIDTH) ** -0.5 / size**2)
    dy = draw(tokens, outputs, size * (WIDTH / outputs) ** 0.5).bfloat16()
    return x, weight, (lora_a, lora_b), dy


def run(x, weight, adapters, dy):
    """The output, its value before the last rounding, and the gradients of input and factors."""
    leaves = [t.detach().requires_grad_() for t in (x, *(f for pair in adapters for f in pair))]
    pairs = list(zip(leaves[1::2], leaves[2::2]))
    output = lora_linear(leaves[0], weight, pairs, SCALE)
    exact = lora_linear(x, weight, adapters, SCALE, out_dtype=torch.float32)
    return [output.detach(), exact, *torch.autograd.grad(output, leaves, dy)]


def check(actual, expected, judgment):
    limit = resolve_tolerance(
        load_contract(), judgment=judgment, op_class="reduction", dtype=actual.dtype
    )
    torch.testing.assert_close(actual.double(), expected, atol=limit.atol, rtol=limit.rtol)


@pytest.mark.parametrize("outputs", [2048, 1024])
@pytest.mark.parametrize("tokens", [256, 390, 2730])
def test_reference(tokens, outputs):
    x, weight, pair, dy = make_inputs(tokens, outputs)
    output, _, *grads = run(x, weight, [pair], dy)

    leaves = [t.double().requires_grad_() for t in (x, *pair)]
    base = leaves[0] @ weight.double().T
    lora = leaves[0] @ leaves[1].T @ leaves[2].T * SCALE
    expected = base.detach().float().bfloat16().double() + lora.detach()
    assert (output != expected.float().bfloat16()).double().mean() <= 0.01
    check(output, expected, "forward_accuracy")
    for actual, reference in zip(
        grads, torch.autograd.grad(base + lora, leaves, dy.double()), strict=True
    ):
        check(actual, reference, "gradient_accuracy")


def test_rounding_points():
    x, weight, (lora_a, lora_b), dy = make_inputs(256, 2048)
    output, exact, *_ = run(x, weight, [(lora_a, lora_b)], dy)
    base, lora = token_linear(x, weight), fp32_linear(fp32_linear(x.float(), lora_a), lora_b)
    assert bits_equal(exact, base.float() + lora * SCALE)
    assert bits_equal(output, exact.bfloat16())

    late = token_linear(x, weight, out_dtype=torch.float32) + lora * SCALE
    folded = lora_linear(x, weight, [(lora_a, lora_b * SCALE)], 1, out_dtype=torch.float32)
    low = lora_a.bfloat16(), lora_b.bfloat16()
    rounded = lora_linear(x, weight, [low], SCALE, out_dtype=torch.float32)
    for wrong in (late, folded, rounded):
        assert not bits_equal(wrong, exact) and not bits_equal(wrong.bfloat16(), output)

    # With BF16 factors, as in Miles, every step rounds.
    lora = token_linear(token_linear(x, low[0]), low[1])
    assert bits_equal(rounded, (base + (lora.float() * SCALE).bfloat16()).float())

    zero = lora_linear(x, weight, [(lora_a, torch.zeros_like(lora_b))], SCALE)
    assert bits_equal(zero, base)


def test_stacked_weight():
    parts = [make_inputs(256, n) for n in SPLIT]
    x = parts[0][0].view(2, 128, -1)
    parts = [(weight, [pair], dy.view(2, 128, -1)) for _, weight, pair, dy in parts]
    single = [run(x, *part) for part in parts]
    weights, pairs, grads = zip(*parts)
    stacked = run(x, torch.cat(weights), sum(pairs, []), torch.cat(grads, dim=-1))
    for i in range(2):
        assert bits_equal(stacked[i], torch.cat([s[i] for s in single], dim=-1))
    for actual, expected in zip(stacked[3:], [f for s in single for f in s[3:]], strict=True):
        assert bits_equal(actual, expected)


def test_batch():
    x, weight, pair, dy = make_inputs(3 * 256, 1024)
    batch = run(x.view(3, 256, -1), weight, [pair], dy.view(3, 256, -1))[:3]
    for i in range(3):
        rows = slice(256 * i, 256 * (i + 1))
        alone = run(x[rows], weight, [pair], dy[rows])[:3]
        for actual, expected in zip(batch, alone, strict=True):
            assert bits_equal(actual[i], expected)


def test_bias():
    x, weight, pair, _ = make_inputs(256, 1024)
    bias = weight[:, 0].contiguous()
    zero = pair[0], torch.zeros_like(pair[1])
    assert bits_equal(lora_linear(x, weight, [zero], SCALE, bias), token_linear(x, weight, bias))
