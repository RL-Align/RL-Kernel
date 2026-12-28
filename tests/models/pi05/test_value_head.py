# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Row 16 tests. Set ``RLINF`` to a checkout of RLinf 926e01daf04e to run its value head as well."""

import os
import runpy
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from rl_engine.models.pi05.checkpoint_identity import make_value_head
from rl_engine.models.pi05.value_head import prefix_mean, value_head
from rl_engine.validation.common.batch_invariance import bits_equal
from tests.ops.gemm.test_fp32_linear import set_precision  # noqa: F401
from tests.ops.gemm.test_fp32_linear import all_bits_equal, errors, needs_gpu, reject_all, run

pytestmark = needs_gpu
# Two cameras, the masked slot and the text, as in pi05-spatial.
CAMERAS, SLOT, TEXT = 512, 256, 200


@pytest.fixture(scope="module")
def weights():
    return {name: x.cuda() for name, x in make_value_head().items()}


def make_prefix(samples, text_lengths=(45, 1, 88, 200), seed=0):
    """BF16 tokens, each sample around its own mean, and the mask. The first has 557 valid."""
    generator = torch.Generator("cuda").manual_seed(seed)
    shape = (samples, CAMERAS + SLOT + TEXT, 2048)
    noise = torch.randn(shape, generator=generator, device="cuda")
    mean = torch.randn((samples, 1, 2048), generator=generator, device="cuda")
    lengths = torch.tensor(text_lengths, device="cuda").repeat(samples)[:samples, None]
    position = torch.arange(shape[1], device="cuda") - CAMERAS
    mask = (position < 0) | ((position >= SLOT) & (position < SLOT + lengths))
    return (2 * mean + noise).bfloat16(), mask


def reference_mean(prefix_out, mask, count=None):
    """FP64 with the three BF16 roundings of RLinf."""
    total = (prefix_out.double() * mask[..., None]).sum(1).bfloat16().double()
    count = mask.sum(1, keepdim=True).bfloat16() if count is None else count
    return (total / count).bfloat16()


def mlp(x, *weights):
    for weight, bias in zip(weights[:6:2], weights[1:6:2]):
        x = F.linear(x, weight, bias).relu()
    return F.linear(x, *weights[6:])[:, 0]


def scaled(tensors, expected):
    """Bring the reference to an RMS near 1. A power of two changes no error."""
    scales = [2.0 ** -e.square().mean().sqrt().log2().round().item() for e in expected]
    return [t * s for t, s in zip(tensors, scales, strict=True)]


def test_reference(weights):
    """The mean bit for bit, the values and all weight gradients under the WS1 FP32 limits."""
    prefix_out, mask = make_prefix(16)
    mean = reference_mean(prefix_out, mask)
    assert bits_equal(prefix_mean(prefix_out, mask), mean)

    g = torch.randn(16, device="cuda")
    inputs = [*weights.values(), g]
    exact = [t.double() for t in inputs]
    expected = run(lambda *w: mlp(mean.double(), *w), exact)
    actual = run(lambda *w: value_head(prefix_out, mask, dict(zip(weights, w))), inputs)
    largest = errors(scaled(actual, expected), scaled(expected, expected))
    print("value_head", *(f"{e:.4f}" for e in largest))
    assert all(e <= 1 for e in largest)
    for count in (mask.shape[1], mask.sum(1, keepdim=True)):
        wrong = reference_mean(prefix_out, mask, count)
        wrong = [t.float() for t in run(lambda *w: mlp(wrong.double(), *w), exact)]
        assert reject_all(scaled(wrong, expected), scaled(expected, expected))


def test_batch_size(weights):
    prefix_out, mask = make_prefix(32)
    values = value_head(prefix_out, mask, weights)
    for size in (1, 2, 17):
        parts = zip(prefix_out.split(size), mask.split(size))
        assert bits_equal(torch.cat([value_head(*part, weights) for part in parts]), values)


def test_padding(weights):
    """Other content in the masked tokens, and none at all, in one sample and in a batch."""
    prefix_out, mask = make_prefix(4, text_lengths=(45,))
    g = torch.randn(4, device="cuda")

    def result(*prefix):
        return run(lambda *w: value_head(*prefix, dict(zip(weights, w))), [*weights.values(), g])

    expected = result(prefix_out, mask)
    assert all_bits_equal(
        result(prefix_out.masked_fill(~mask[..., None], torch.nan), mask), expected
    )
    valid = mask[0]
    assert all_bits_equal(result(prefix_out[:, valid], mask[:, valid]), expected)


def test_tf32_setting(weights, set_precision):  # noqa: F811
    prefix = make_prefix(4)
    inputs = [*weights.values(), torch.randn(4, device="cuda")]
    results = []
    for precision in ("highest", "high"):
        set_precision(precision)
        results.append(run(lambda *w: value_head(*prefix, dict(zip(weights, w))), inputs))
    assert all_bits_equal(*results)


def test_rlinf(weights, set_precision):  # noqa: F811
    """The mean of RLinf bit for bit, and its values under the WS1 FP32 limit."""
    if "RLINF" not in os.environ:
        pytest.skip("RLINF is not set")
    root = Path(os.environ["RLINF"], "rlinf/models/embodiment")
    sampler = runpy.run_path(str(root / "openpi/sampling/rl_sampler.py"))
    head = runpy.run_path(str(root / "modules/value_head.py"))["ValueHead"](
        2048, (1024, 512, 256), activation="relu", bias_last=True
    )
    head.load_state_dict({name.removeprefix("value_head."): x for name, x in weights.items()})
    set_precision("highest")
    prefix = make_prefix(16)
    means = []
    head.cuda().register_forward_pre_hook(lambda _, args: means.append(args[0]))
    expected = sampler["value_from_prefix"](head, *prefix)
    assert bits_equal(prefix_mean(*prefix).float(), means[0])
    assert errors([value_head(*prefix, weights)], [expected])[0] <= 1
