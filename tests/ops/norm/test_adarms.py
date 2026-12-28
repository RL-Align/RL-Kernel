# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Row 11 tests. Set ``RLINF`` to a checkout of RLinf 926e01daf04e to run its norm as well."""

import importlib
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from rl_engine.ops.norm.rms_norm import adarms, rms_norm
from rl_engine.validation.common.batch_invariance import bits_equal
from tests.ops.gemm.test_fp32_linear import all_bits_equal, errors, needs_gpu

pytestmark = needs_gpu
SAMPLES, TOKENS, WIDTH = 64, 10, 1024


def make_inputs():
    """BF16 tokens, FP32 modulation and the BF16 gradients of the output and of the gate."""
    generator = torch.Generator("cuda").manual_seed(0)

    def randn(*shape):
        return torch.randn(shape, generator=generator, device="cuda")

    x, dy = randn(2, SAMPLES, TOKENS, WIDTH).bfloat16()
    return x, 0.3 * randn(SAMPLES, 3 * WIDTH), dy, randn(SAMPLES, 1, WIDTH).bfloat16()


def run(function, x, modulation, dy, dgate):
    """Output, gate, and the gradients of the tokens and of the modulation."""
    x, modulation = x.detach().requires_grad_(), modulation.detach().requires_grad_()
    outputs = function(x, modulation)
    gradients = torch.autograd.grad(outputs, (x, modulation), (dy, dgate))
    return [*(t.detach() for t in outputs), *gradients]


def reference(x, scale, shift=0):
    return x * (x.square().mean(-1, keepdim=True) + 1e-6).rsqrt() * (1 + scale) + shift


def adaptive_reference(x, modulation):
    scale, shift, gate = modulation[:, None].chunk(3, dim=-1)
    return reference(x, scale, shift), gate


def test_adaptive_reference():
    """FP32 tokens show the result before its rounding. Then BF16 tokens round it once."""
    inputs = make_inputs()
    expected = run(adaptive_reference, *(t.double() for t in inputs))
    actual = run(adarms, *(t.float() for t in inputs))
    largest = errors(actual, expected)
    print("adarms", *(f"{e:.4f}" for e in largest))
    assert all(e <= 1 for e in largest)
    *rounded, dmodulation = actual
    assert all_bits_equal(run(adarms, *inputs), [*(t.bfloat16() for t in rounded), dmodulation])


def test_wrong_modulation():
    x, modulation, *_ = make_inputs()
    x = x.float()
    expected = adaptive_reference(x.double(), modulation.double())[0]
    scale, shift, gate = modulation.chunk(3, dim=-1)
    swapped = torch.cat([shift, scale, gate], dim=-1)
    unshifted = torch.cat([scale - 1, shift, gate], dim=-1)
    for wrong in (swapped, unshifted, modulation.bfloat16().float()):
        assert errors([adarms(x, wrong)[0]], [expected])[0] > 1


def transposed(t):
    """The same values in another memory layout."""
    return t.mT.contiguous().mT


def test_batch_size():
    inputs = make_inputs()
    expected = run(adarms, *inputs)
    x, modulation, dy, dgate = inputs
    assert all_bits_equal(run(adarms, transposed(x), modulation, transposed(dy), dgate), expected)
    for size in (1, 7):
        parts = [run(adarms, *part) for part in zip(*(t.split(size) for t in inputs))]
        assert all_bits_equal([torch.cat(part) for part in zip(*parts)], expected)


def test_token_count():
    """More tokens change no token before them, and without a gradient change no gradient."""
    x, modulation, dy, dgate = make_inputs()
    x, dy = (t.reshape(8, 80, WIDTH) for t in (x, dy))
    dy[:, 50:] = 0
    y, gate, dx, dmodulation = run(adarms, x, modulation[:8], dy, dgate[:8])
    actual = run(adarms, x[:, :50], modulation[:8], dy[:, :50], dgate[:8])
    assert all_bits_equal(actual, [y[:, :50], gate, dx[:, :50], dmodulation])


def test_stored_scale():
    """The other form: reference, one rounding, batch size, token count and memory layout."""
    generator = torch.Generator("cuda").manual_seed(1)
    x = torch.randn(4, 968, 2048, generator=generator, device="cuda").bfloat16()
    scale = 0.3 * torch.randn(2048, generator=generator, device="cuda")
    y = rms_norm(x.float(), scale)
    assert errors([y], [reference(x.double(), scale.double())])[0] <= 1
    assert errors([rms_norm(x.float(), scale - 1)], [y.double()])[0] > 1  # without the one
    assert bits_equal(rms_norm(transposed(x), scale), y.bfloat16())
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
