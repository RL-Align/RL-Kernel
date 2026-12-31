# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Row 20 tests. Set ``RLINF`` to a checkout of RLinf 926e01daf04e to run its value head as well."""

import os
import runpy
from functools import partial
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from rl_engine.contracts.numerical import load_contract, resolve_tolerance
from rl_engine.models.lingbot_vla2.value_head import value_head
from rl_engine.ops.reduction.prefix import prefix_mean
from rl_engine.validation.common.batch_invariance import bits_equal

pytestmark = [
    pytest.mark.cuda_only,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU"),
]
WIDTHS = (2560 + 55, 512, 128, 1)
# The end of the valid tokens and the first token after a missing camera, which starts at 64.
# The first sample has 283 valid tokens, and BF16 rounds this count to 284.
TOKENS, SPANS = 350, ((347, 128), (350, 64), (230, 64), (278, 128))


@pytest.fixture(scope="module")
def weights():
    """FP32 weights with the scales that RLinf starts from, and biases as after some training."""
    generator = torch.Generator("cuda").manual_seed(42)
    randn = partial(torch.randn, generator=generator, device="cuda")
    weights = {}
    for index, (inputs, outputs) in enumerate(zip(WIDTHS, WIDTHS[1:])):
        scale = (2 / outputs) ** 0.5 if outputs > 1 else 0.02
        weights[f"value_head.mlp.{2 * index}.weight"] = scale * randn(outputs, inputs)
        weights[f"value_head.mlp.{2 * index}.bias"] = 0.1 * randn(outputs)
    return weights


def make_inputs(samples):
    """BF16 tokens around the mean of their sample, the mask, and the state."""
    generator = torch.Generator("cuda").manual_seed(2)
    randn = partial(torch.randn, generator=generator, device="cuda")
    prefix_out = randn(samples, 1, 2560) + 0.5 * randn(samples, TOKENS, 2560)
    spans = torch.tensor(SPANS, device="cuda")[torch.arange(samples) % len(SPANS)]
    end, camera = spans.mT[..., None]
    index = torch.arange(TOKENS, device="cuda")
    mask = (index < end) & ((index < 64) | (index >= camera))
    return prefix_out.bfloat16(), mask, randn(samples, 55).bfloat16()


def run(function, weights, grad):
    """The values and the gradients of all weights."""
    weights = {name: x.detach().requires_grad_() for name, x in weights.items()}
    values = function(weights)
    return [values.detach(), *torch.autograd.grad(values, list(weights.values()), grad)]


def reference(mean, state, weights):
    """The MLP in FP64. Its casts round to BF16 after every layer, forward and backward."""
    hidden = torch.cat([mean, state], dim=-1)
    for index in (0, 2, 4):
        if index == 4:  # A unit near zero could change its sign, and with it a whole gradient.
            assert hidden.abs().min() > 0.01
        hidden = hidden.relu() if index else hidden
        weight, bias = (
            weights[f"value_head.mlp.{index}.{kind}"].bfloat16() for kind in ("weight", "bias")
        )
        hidden = F.linear(hidden.double(), weight.double(), bias.double()).bfloat16()
    return hidden


def compute_mismatch_mask(actual, expected, dtype=torch.bfloat16, judgment="gradient_accuracy"):
    """The elements over the limit, with both tensors scaled by a power of two to an RMS near 1.

    The layers return BF16, so its tier also holds for the values and gradients stored in FP32.
    """
    if not expected.any():
        return actual != 0
    scale = torch.exp2(-expected.double().square().mean().sqrt().log2().round())
    tier = resolve_tolerance(load_contract(), judgment=judgment, op_class="reduction", dtype=dtype)
    actual, expected = (scale * t.double() for t in (actual, expected))
    return ~((actual - expected).abs() <= tier.atol + tier.rtol * expected.abs())


def test_reference(weights):
    prefix_out, mask, state = make_inputs(4)
    count = mask.sum(1, keepdim=True)
    assert count[0] == 283
    # FP64 to BF16 without the first rounding to FP32 of a cast.
    significand, exponent = torch.frexp((prefix_out.double() * mask[..., None]).sum(1))
    total = (significand * 256).round() * torch.exp2((exponent - 8).double())
    mean = (total / count.bfloat16()).bfloat16()
    assert bits_equal(prefix_mean(prefix_out, mask), mean)
    for divisor in (TOKENS, count[0]):
        assert not bits_equal((total[0] / divisor).bfloat16(), mean[0])

    grad = torch.randn(4, 1, generator=torch.Generator("cuda").manual_seed(1), device="cuda")
    actual = run(partial(value_head, prefix_out, mask, state), weights, grad)
    expected = run(partial(reference, mean, state), weights, grad)
    assert actual[0].dtype == torch.float32
    assert not compute_mismatch_mask(actual[0], expected[0], judgment="forward_accuracy").any()
    fine = []  # In FP32 only the few gradients differ that follow another BF16 rounding.
    for pair in zip(actual[1:], expected[1:]):
        assert not compute_mismatch_mask(*pair).any()
        fine.append(compute_mismatch_mask(*pair, torch.float32).ravel())
    assert torch.cat(fine).double().mean() < 1e-3


def test_chunk_size(weights):
    """One sample has the same bits alone and in a chunk, and so have all its gradients."""
    inputs = make_inputs(16)
    first = torch.zeros(16, 1, device="cuda")
    first[0] = 1
    together = run(partial(value_head, *inputs), weights, first)
    alone = run(partial(value_head, *(t[:1] for t in inputs)), weights, first[:1])
    assert all(map(bits_equal, alone[1:], together[1:]))
    for size in (1, 7):
        parts = zip(*(t.split(size) for t in inputs))
        assert bits_equal(torch.cat([value_head(*part, weights) for part in parts]), together[0])


def test_padding(weights):
    """Other content of the masked tokens, and none of them."""
    prefix_out, mask, state = make_inputs(1)
    expected = value_head(prefix_out, mask, state, weights)
    unread = prefix_out.masked_fill(~mask[..., None], torch.nan)
    assert bits_equal(value_head(unread, mask, state, weights), expected)
    valid = mask[0]
    assert bits_equal(value_head(prefix_out[:, valid], mask[:, valid], state, weights), expected)


def test_rlinf(weights):
    if "RLINF" not in os.environ:
        pytest.skip("RLINF is not set")
    path = Path(os.environ["RLINF"], "rlinf/models/embodiment/modules/value_head.py")
    with torch.device("cuda"):
        head = runpy.run_path(str(path))["ValueHead"](WIDTHS[0], activation="relu", bias_last=True)
    head.load_state_dict({k.removeprefix("value_head."): x for k, x in weights.items()})
    head.bfloat16()
    prefix_out, mask, state = make_inputs(16)
    # The mean of RLinf, copied from LingbotVLAV2ActionModel._prefix.
    valid = mask.to(prefix_out.dtype).unsqueeze(-1)
    pooled = (prefix_out * valid).sum(1) / valid.sum(1).clamp_min(1)
    assert bits_equal(prefix_mean(prefix_out, mask), pooled)
    expected = head(torch.cat((pooled, state), dim=-1))
    values = value_head(prefix_out, mask, state, weights)
    assert not compute_mismatch_mask(values, expected, judgment="forward_accuracy").any()
