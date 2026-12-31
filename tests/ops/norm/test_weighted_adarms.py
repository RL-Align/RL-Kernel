# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""The adaptive RMSNorm of LingBot-VLA 2.0, 51 tokens of width 768 (RFC #1539 row 11)."""

from functools import partial

import pytest
import torch

from rl_engine.backends.cuda.gemm.token_linear import token_linear
from rl_engine.contracts.numerical import load_contract, resolve_tolerance
from rl_engine.ops.norm.rms_norm import _pair_sum, adarms, rms_norm
from rl_engine.validation.common.batch_invariance import bits_equal

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
SAMPLES, TOKENS, WIDTH = 64, 51, 768


def make_inputs():
    """BF16 tokens, weight, scale, shift and output gradient."""
    generator = torch.Generator("cuda").manual_seed(0)
    randn = partial(torch.randn, generator=generator, device="cuda")
    x = randn(SAMPLES, TOKENS, WIDTH)
    x[0] *= 2**-10  # epsilon counts
    weight = 1 + 0.3 * randn(WIDTH)
    scale, shift = 0.3 * randn(2, SAMPLES, WIDTH)
    dy = randn(SAMPLES, TOKENS, WIDTH) / TOKENS**0.5
    return [t.bfloat16() for t in (x, weight, scale, shift, dy)]


def run(function, *inputs):
    """The output and the gradient of every input before the output gradient ``dy``."""
    *leaves, dy = inputs
    leaves = [t.detach().requires_grad_() for t in leaves]
    y = function(*leaves)
    return [y.detach(), *torch.autograd.grad(y, leaves, dy)]


def apply_norm(x, weight, scale, shift, **eps):
    y, gate = adarms(x, torch.cat([scale, shift], dim=-1), weight=weight, **eps)
    assert gate.numel() == 0
    return y


def reference(x, weight, scale, shift, eps=1e-6):
    normed = x * (x.square().mean(-1, keepdim=True) + eps).rsqrt()
    return (1 + scale[:, None]) * (weight * normed) + shift[:, None]


def within_tier(actual, expected, judgment="gradient_accuracy"):
    tier = resolve_tolerance(
        load_contract(), judgment=judgment, op_class="reduction", dtype=actual.dtype
    )
    error = (actual.double() - expected.double()).abs()
    return bool((error <= tier.atol + tier.rtol * expected.double().abs()).all())


@pytest.mark.parametrize("eps", [{}, {"eps": 1e-3}])
def test_reference(eps):
    """FP32 inputs show the values before the rounding. BF16 inputs round them once."""
    x, weight, scale, shift, dy = make_inputs()
    dy[0] /= 32
    # With these factors all gradients have an RMS near 1.
    inputs = x / 32, weight, scale * 0.6 - 1, shift * 3, dy
    function = partial(apply_norm, **eps)
    expected = run(partial(reference, **eps), *(t.double() for t in inputs))
    x, weight, scale, shift, dy = (t.float() for t in inputs)
    actual = run(function, x, weight, scale, shift, dy)
    assert within_tier(actual[0], expected[0], "forward_accuracy")
    assert all(map(within_tier, actual[1:], expected[1:]))
    for rounded, value in zip(run(function, *inputs), actual):
        assert bits_equal(rounded, value.bfloat16())

    for wrong in ((scale - 1, shift), (shift, scale)):  # without the one, swapped
        assert not within_tier(function(x, weight, *wrong), expected[0], "forward_accuracy")


def test_defaults():
    """A missing weight is one, also in the gradients, and a missing shift is zero."""
    x, weight, scale, shift, dy = make_inputs()
    ones = torch.ones_like(weight)
    expected = run(lambda x, *factors: apply_norm(x, ones, *factors), x, scale, shift, dy)
    actual = run(lambda x, *factors: adarms(x, torch.cat(factors, dim=-1))[0], x, scale, shift, dy)
    assert all(map(bits_equal, actual, expected))
    unshifted = rms_norm(x, scale.float()[:, None], weight=weight)
    assert bits_equal(unshifted, apply_norm(x, weight, scale, torch.zeros_like(shift)))
    modulation = torch.cat([scale, shift, dy[:, 0]], dim=-1).float().requires_grad_()
    y, gate = adarms(x, modulation, weight=weight)
    assert bits_equal(gate, dy[:, :1])
    dgate = -torch.zeros_like(gate)
    (dmodulation,) = torch.autograd.grad((y, gate), modulation, (dy, dgate))
    assert bits_equal(dmodulation[:, 2 * WIDTH :], dgate[:, 0].float())


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_chunk_size(dtype):
    """One sample has the same bits alone and in a chunk, also with other strides."""
    x, weight, scale, shift, dy = (t.to(dtype) for t in make_inputs())
    expected = run(apply_norm, x, weight, scale, shift, dy)
    for size in (1, 7):
        parts = [
            run(apply_norm, part[0], weight, *part[1:])
            for part in zip(*(t.split(size) for t in (x, scale, shift, dy)))
        ]
        parts = list(zip(*parts))
        dweight = parts.pop(2)
        for part, whole in zip(parts, (*expected[:2], *expected[3:])):
            assert bits_equal(torch.cat(part), whole)
        if size == 1 and dtype == torch.float32:
            # The documented order: in pairs over the tokens, then over the samples.
            assert bits_equal(_pair_sum(dy.mT)[..., 0], expected[4])
            assert bits_equal(_pair_sum(torch.stack(dweight, dim=-1))[:, 0], expected[2])
    x, dy = (t.mT.contiguous().mT for t in (x, dy))
    assert all(map(bits_equal, run(apply_norm, x, weight, scale, shift, dy), expected))


@pytest.mark.cuda_only
def test_modulation_layers():
    """With the two layers that give scale and shift, in chunks of 1 and 64."""
    x, weight, condition, _, dy = make_inputs()
    generator = torch.Generator("cuda").manual_seed(1)
    layers = (0.01 * torch.randn(2, WIDTH, WIDTH, generator=generator, device="cuda")).bfloat16()

    def norm(x, condition):
        scale, shift = (token_linear(condition, layer, fixed_tile=True) for layer in layers)
        return apply_norm(x, weight, scale, shift)

    y, dx, condition_gradient = run(norm, x, condition, dy)
    for i in (0, 5, SAMPLES - 1):
        row = slice(i, i + 1)
        alone = run(norm, x[row], condition[row], dy[row])
        assert bits_equal(alone[0], y[row]) and bits_equal(alone[1], dx[row])
        assert bits_equal(alone[2], condition_gradient[row])
