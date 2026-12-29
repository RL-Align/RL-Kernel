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


def make_inputs(tokens, outputs, seed=0):
    """Input, weight, LoRA pair and output gradient. The scales give the base output, the LoRA
    output and the gradients of the base layer and the factors an RMS of 1, before ``SCALE``."""
    generator = torch.Generator("cuda").manual_seed(tokens + seed)

    def draw(rows, cols, scale):
        return torch.randn(rows, cols, device="cuda", generator=generator) * scale

    size = ((outputs * RANK) ** 0.5 / (WIDTH * tokens)) ** (1 / 3)
    x = draw(tokens, WIDTH, size).bfloat16()
    weight = draw(outputs, WIDTH, WIDTH**-0.5 / size).bfloat16()
    lora_a = draw(RANK, WIDTH, (outputs / tokens) ** 0.5 / (WIDTH * size**2))
    lora_b = draw(outputs, RANK, (tokens * WIDTH) ** -0.5 / size**2)
    dy = draw(tokens, outputs, size * (WIDTH / outputs) ** 0.5).bfloat16()
    return x, weight, (lora_a, lora_b), dy


def run(x, weight, adapters, dy, out_dtype=torch.float32):
    """The output and the gradients of input and factors. BF16 could hide a difference."""
    leaves = [t.detach().requires_grad_() for t in (x, *(f for pair in adapters for f in pair))]
    pairs = list(zip(leaves[1::2], leaves[2::2]))
    output = lora_linear(leaves[0], weight, pairs, SCALE, out_dtype=out_dtype)
    return [output.detach(), *torch.autograd.grad(output, leaves, dy.to(out_dtype))]


def _check(actual, reference, judgment):
    limit = resolve_tolerance(
        load_contract(), judgment=judgment, op_class="reduction", dtype=actual.dtype
    )
    torch.testing.assert_close(actual.double(), reference, atol=limit.atol, rtol=limit.rtol)


@pytest.mark.parametrize("outputs", [2048, 1024])
@pytest.mark.parametrize("tokens", [256, 390, 2730])
def test_reference(tokens, outputs):
    x, weight, pair, dy = make_inputs(tokens, outputs)
    output, *grads = run(x, weight, [pair], dy, torch.bfloat16)

    leaves = [t.double().requires_grad_() for t in (x, *pair)]
    base = leaves[0] @ weight.double().T
    delta = leaves[0] @ leaves[1].T @ leaves[2].T
    reference = base.detach().float().bfloat16().double() + delta.detach() * SCALE
    assert (output != reference.float().bfloat16()).double().mean() <= 0.01
    _check(output, reference, "forward_accuracy")
    references = torch.autograd.grad(base + delta * SCALE, leaves, dy.double())
    for actual, reference in zip(grads, references, strict=True):
        _check(actual, reference, "gradient_accuracy")


def test_rounding_points():
    x, weight, (lora_a, lora_b), _ = make_inputs(256, 2048)
    output = lora_linear(x, weight, [(lora_a, lora_b)], SCALE)
    pre = lora_linear(x, weight, [(lora_a, lora_b)], SCALE, out_dtype=torch.float32)
    base, delta = token_linear(x, weight), fp32_linear(fp32_linear(x.float(), lora_a), lora_b)
    assert bits_equal(pre, base.float() + delta * SCALE)
    assert bits_equal(output, pre.bfloat16())

    late = token_linear(x, weight, out_dtype=torch.float32) + delta * SCALE
    folded = lora_linear(x, weight, [(lora_a, lora_b * SCALE)], 1, out_dtype=torch.float32)
    low = lora_a.bfloat16(), lora_b.bfloat16()
    rounded = lora_linear(x, weight, [tuple(f.float() for f in low)], SCALE, out_dtype=pre.dtype)
    for wrong in (late, folded, rounded):
        assert not bits_equal(wrong, pre) and not bits_equal(wrong.bfloat16(), output)

    # With BF16 factors, as in Miles, every step rounds.
    delta = token_linear(token_linear(x, low[0]), low[1])
    assert bits_equal(lora_linear(x, weight, [low], SCALE), base + (delta * SCALE))

    zero = lora_a, torch.zeros_like(lora_b)
    for bias in (None, weight[:, 0].contiguous()):
        assert bits_equal(
            lora_linear(x, weight, [zero], SCALE, bias), token_linear(x, weight, bias)
        )


def test_stacked_weight():
    x = make_inputs(256, WIDTH)[0].view(2, 128, -1)
    parts = [make_inputs(256, n, seed)[1:] for seed, n in enumerate(SPLIT)]
    parts = [(weight, [pair], dy.view(2, 128, -1)) for weight, pair, dy in parts]
    single = [run(x, *part) for part in parts]
    weights, pairs, dys = zip(*parts)
    output, _, *grads = run(x, torch.cat(weights), sum(pairs, []), torch.cat(dys, dim=-1))
    assert bits_equal(output, torch.cat([s[0] for s in single], dim=-1))
    for actual, expected in zip(grads, [f for s in single for f in s[2:]], strict=True):
        assert bits_equal(actual, expected)


def test_batch():
    x, weight, pair, dy = make_inputs(3 * 256, 1024)
    batch = run(x.view(3, 256, -1), weight, [pair], dy.view(3, 256, -1))[:2]
    for i in range(3):
        rows = slice(256 * i, 256 * (i + 1))
        alone = run(x[rows], weight, [pair], dy[rows])[:2]
        for actual, expected in zip(batch, alone, strict=True):
            assert bits_equal(actual[i], expected)
