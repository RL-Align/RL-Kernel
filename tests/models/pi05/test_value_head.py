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
from rl_engine.models.pi05.value_head import value_head
from rl_engine.ops.reduction.prefix import prefix_mean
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
    """BF16 tokens, each sample around its own mean, and the mask. A text of 45 makes 557 valid."""
    generator = torch.Generator("cuda").manual_seed(seed)
    shape = (samples, CAMERAS + SLOT + TEXT, 2048)
    noise = torch.randn(shape, generator=generator, device="cuda")
    mean = torch.randn((samples, 1, 2048), generator=generator, device="cuda")
    lengths = torch.tensor(text_lengths, device="cuda").repeat(samples)[:samples, None]
    position = torch.arange(shape[1], device="cuda") - CAMERAS
    mask = (position < 0) | ((position >= SLOT) & (position < SLOT + lengths))
    return (2 * mean + noise).bfloat16(), mask


def mlp(x, *weights):
    for weight, bias in zip(weights[:6:2], weights[1:6:2]):
        x = F.linear(x, weight, bias).relu()
    return F.linear(x, *weights[6:])[:, 0]


def test_reference(weights):
    """The mean bit for bit, the values and all weight gradients under the WS1 FP32 limits."""
    prefix_out, mask = make_prefix(16)
    prefix_out = prefix_out / 2  # The values then have an RMS near 1.
    # A sum just below 558, the midpoint of two BF16 numbers. FP32 gives 558, which rounds to 560.
    prefix_out[0] = 1
    prefix_out[0, 809] = 5
    prefix_out[0, 810:813] = torch.tensor([-6, 3, -3], device="cuda")[:, None] * 2**-18
    total = (prefix_out.double() * mask[..., None]).sum(1)
    spacing = torch.exp2((total.abs().log2().floor() - 7).clamp_min(-133))
    total = (total / spacing).round() * spacing
    count = mask.sum(1, keepdim=True)
    mean = (total / count.bfloat16()).bfloat16()
    assert bits_equal(prefix_mean(prefix_out, mask), mean)

    g = torch.randn(16, generator=torch.Generator("cuda").manual_seed(0), device="cuda")
    inputs = [*weights.values(), g]
    exact = [t.double() for t in inputs]
    expected = run(lambda *w: mlp(mean.double(), *w), exact)
    actual = run(lambda *w: value_head(prefix_out, mask, dict(zip(weights, w))), inputs)
    largest = errors(actual, expected)
    print("value_head", *(f"{e:.4f}" for e in largest))
    assert all(e <= 1 for e in largest)
    for divisor in (mask.shape[1], count):
        wrong = (total / divisor).bfloat16()
        wrong = [t.float() for t in run(lambda *w: mlp(wrong.double(), *w), exact)]
        # A hidden bias sees the input only through the ReLUs, so its gradient can stay right.
        assert reject_all([wrong[0], *wrong[1::2]], [expected[0], *expected[1::2]])


def test_batch_size(weights):
    prefix_out, mask = make_prefix(32)
    alone = prefix_mean(prefix_out[:1].cpu(), mask[:1].cpu())
    assert bits_equal(alone, prefix_mean(prefix_out, mask)[:1].cpu())
    values = value_head(prefix_out, mask, weights)
    for size in (1, 2, 17):
        parts = zip(prefix_out.split(size), mask.split(size))
        assert bits_equal(torch.cat([value_head(*part, weights) for part in parts]), values)


def test_padding(weights):
    """Other content and another place of the masked tokens, and none at all."""
    prefix_out, mask = make_prefix(4, text_lengths=(45,))
    # In another order this sum rounds to another BF16 value.
    prefix_out[0] = 0
    prefix_out[0, :4] = torch.tensor([-(2**-44), -(2**-44), 544, 14], device="cuda")[:, None]
    prefix_out[..., 0] = -0.0
    g = torch.randn(4, device="cuda")

    def result(*prefix):
        inputs = [*weights.values(), g]
        actual = run(lambda *w: value_head(*prefix, dict(zip(weights, w))), inputs)
        return [prefix_mean(*prefix).float(), *actual]

    expected = result(prefix_out, mask)
    assert expected[0][:, 0].signbit().all()
    assert all_bits_equal(
        result(prefix_out.masked_fill(~mask[..., None], torch.nan), mask), expected
    )
    assert all_bits_equal(result(prefix_out.roll(1, 1), mask.roll(1, 1)), expected)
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
    make_head = runpy.run_path(str(root / "modules/value_head.py"))["ValueHead"]
    with torch.device("cuda"):
        head = make_head(2048, (1024, 512, 256), activation="relu", bias_last=True)
    native = {name.removeprefix("value_head."): x for name, x in weights.items()}
    head.load_state_dict(native, assign=True)
    set_precision("highest")
    prefix = make_prefix(16)
    means = []
    head.register_forward_pre_hook(lambda _, args: means.append(args[0]))
    expected = sampler["value_from_prefix"](head, *prefix)
    assert bits_equal(prefix_mean(*prefix).float(), means[0])
    assert errors([value_head(*prefix, weights)], [expected])[0] <= 1
