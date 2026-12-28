# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Row 11 tests. Set ``RLINF`` to a checkout of RLinf 926e01daf04e to run its norm as well."""

import functools
import importlib
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from rl_engine.ops.norm.rms_norm import adarms, rms_norm
from rl_engine.validation.common.batch_invariance import bits_equal
from tests.ops.gemm.test_fp32_linear import all_bits_equal, errors, needs_gpu, reversed_strides

pytestmark = needs_gpu
SAMPLES, TOKENS, WIDTH = 64, 10, 1024


def make_inputs(width=WIDTH):
    """BF16 tokens, FP32 modulation and the BF16 gradients of the output and of the gate."""
    generator = torch.Generator("cuda").manual_seed(0)

    def randn(*shape):
        return torch.randn(shape, generator=generator, device="cuda")

    x, dy = randn(2, SAMPLES, TOKENS, width).bfloat16()
    modulation = 0.3 * randn(SAMPLES, 3 * width)
    x[0] *= 2**-10  # epsilon counts
    dy[0] *= 2**-10
    # Long FP32 sums exceed the limits here: over the width, also in groups of 32, and over tokens.
    x[1], dy[1:3] = 0, 1
    x[1, ::2, :32] = x[1, ::2, ::32] = x[1, 1::2, -62:] = 1 / 128
    dy[1].masked_fill_(x[1] != 0, -1 / 128)
    x[2] = 0.5
    x[1:3, :, 0] = torch.tensor([[32], [8]])
    dy[1:3, :, 0] = 32
    dy[1, 1::2] *= -1
    dy[2, 5:] *= -1
    modulation[1:3] = 0
    modulation[1, width : 2 * width] = 1
    modulation[1, 0], modulation[1, width] = 1, -64
    return x, modulation, dy, randn(SAMPLES, 1, width).bfloat16()


def run(function, x, modulation, dy, dgate):
    """Output, gate, and the gradients of the tokens and of the modulation."""
    x, modulation = x.detach().requires_grad_(), modulation.detach().requires_grad_()
    outputs = function(x, modulation)
    gradients = torch.autograd.grad(outputs, (x, modulation), (dy, dgate))
    return [*(t.detach() for t in outputs), *gradients]


def reference(x, scale, shift=0, eps=1e-6):
    return x * (x.square().mean(-1, keepdim=True) + eps).rsqrt() * (1 + scale) + shift


def adarms_reference(x, modulation, **eps):
    scale, shift, gate = modulation[:, None].chunk(3, dim=-1)
    return reference(x, scale, shift, **eps), gate


@pytest.mark.parametrize("eps", [{}, {"eps": 1e-3}])
def test_reference(eps):
    """FP32 tokens show the result before its rounding. Then BF16 tokens round it once."""
    inputs = make_inputs()
    expected = run(functools.partial(adarms_reference, **eps), *(t.double() for t in inputs))
    function = functools.partial(adarms, **eps)
    actual = run(function, *(t.float() for t in inputs))
    largest = errors(actual, expected)
    print("adarms", *(f"{e:.4f}" for e in largest))
    assert all(e <= 1 for e in largest)
    *rounded, dmodulation = actual
    assert all_bits_equal(run(function, *inputs), [*(t.bfloat16() for t in rounded), dmodulation])

    x, modulation, *_ = inputs
    scale, shift, gate = modulation.chunk(3, dim=-1)
    swapped = torch.cat([shift, scale, gate], dim=-1)
    unshifted = torch.cat([scale - 1, shift, gate], dim=-1)
    for wrong in (swapped, unshifted, modulation.bfloat16().float()):
        assert errors([function(x.float(), wrong)[0]], expected[:1])[0] > 1


@pytest.mark.parametrize("width", [WIDTH, 2560])
def test_batch_size(width):
    """Also at the width of the prefix in #1539, where PyTorch adds in more than one order."""
    inputs = [t.float() for t in make_inputs(width)]
    expected = run(adarms, *inputs)
    assert all_bits_equal(run(adarms, *map(reversed_strides, inputs)), expected)
    for size in (1, 7):
        parts = [run(adarms, *part) for part in zip(*(t.split(size) for t in inputs))]
        assert all_bits_equal([torch.cat(part) for part in zip(*parts)], expected)


def test_token_count():
    """More tokens change no token before them, and without a gradient change no gradient."""
    x, modulation, dy, dgate = (t.float() for t in make_inputs())
    x, dy = (t.reshape(10, 64, WIDTH) for t in (x, dy))
    x[0], dy[0], modulation[0] = (
        -1,
        0,
        0,
    )  # The scale gradient adds -0.0, and 0.0 in the padding of 50.
    dy[:, 50:] = 0
    y, gate, dx, dmodulation = run(adarms, x, modulation[:10], dy, dgate[:10])
    actual = run(adarms, x[:, :50], modulation[:10], dy[:, :50], dgate[:10])
    assert all_bits_equal(actual, [y[:, :50], gate, dx[:, :50], dmodulation])


def test_stored_scale():
    """The other form: reference, one rounding, batch size, token count and memory layout."""
    generator = torch.Generator("cuda").manual_seed(1)
    x = torch.randn(4, 968, 2048, generator=generator, device="cuda").bfloat16()
    x[0] *= 2**-10
    scale = 0.3 * torch.randn(2048, generator=generator, device="cuda")
    y = rms_norm(x.float(), scale)
    assert errors([y], [reference(x.double(), scale.double())])[0] <= 1
    assert errors([rms_norm(x.float(), scale - 1)], [y.double()])[0] > 1  # without the one
    assert bits_equal(rms_norm(reversed_strides(x), scale), y.bfloat16())
    assert bits_equal(rms_norm(x[1:2, :557], scale), y[1:2, :557].bfloat16())


def test_rlinf(monkeypatch):
    """Both forms of RLinf before the rounding, with the modulation as the bias of its layer."""
    if "RLINF" not in os.environ:
        pytest.skip("RLINF is not set")
    # The module imports its neighbours, and the scheduler of RLinf, which the norm does not use.
    scheduler = SimpleNamespace(AcceleratorType=None, Worker=None)
    monkeypatch.setitem(sys.modules, "rlinf.scheduler", scheduler)
    monkeypatch.syspath_prepend(Path(os.environ["RLINF"], "rlinf/models/embodiment/openpi"))
    norm_class = importlib.import_module("modules.gemma").RMSNorm
    x, modulation = (t[:1].float() for t in make_inputs()[:2])
    native = norm_class(WIDTH, adaptive=True).cuda()
    native.ada_modulation.bias.data = modulation[0]
    expected = native(x, torch.zeros(1, WIDTH, device="cuda"))
    actual = adarms(x, modulation)
    assert errors([actual[0]], [expected[0]])[0] <= 1
    assert bits_equal(actual[1], expected[1])
    native = norm_class(WIDTH).cuda()
    native.scale.data = modulation[0, :WIDTH]
    assert errors([rms_norm(x, native.scale)], [native(x)[0]])[0] <= 1
