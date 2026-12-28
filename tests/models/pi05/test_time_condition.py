# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""The time path of pi0.5: features, linear layer, SiLU, linear layer, SiLU."""

import pytest
import torch
import torch.nn.functional as F

from rl_engine.backends.cuda.gemm.fp32_linear import fp32_linear
from rl_engine.models.pi05.time_condition import time_condition
from rl_engine.validation.common.batch_invariance import RowwiseCase, differing_in_batch
from tests.ops.embedding.test_time_features import posemb_sincos, rollout_times
from tests.ops.gemm.test_fp32_linear import set_precision  # noqa: F401
from tests.ops.gemm.test_fp32_linear import (
    all_bits_equal,
    assert_wrong_results_fail,
    bf16_linear,
    errors,
    needs_gpu,
    reject_all,
    run,
)

pytestmark = needs_gpu
WIDTH = 1024
# The 22 time values of 3, 4, 5 and 10 steps.
TIMES = torch.cat([rollout_times(num_steps) for num_steps in (3, 4, 5, 10)])


def make_inputs(rows, seed=0):
    """Both weights and biases and the output gradient, scaled for an RMS near 1 everywhere."""
    generator = torch.Generator().manual_seed(seed)
    shapes = ((WIDTH, WIDTH), (WIDTH,), (WIDTH, WIDTH), (WIDTH,), (rows, WIDTH))
    scales = (2 / WIDTH**0.5, 0.5, 2 / WIDTH**0.5, 0.5, 1.6 / rows**0.5)
    return [(torch.randn(s, generator=generator) * c).cuda() for s, c in zip(shapes, scales)]


def time_path(features, linear, first=F.silu, last=F.silu):
    """The same path on given features, with its parts exchangeable."""
    return lambda w_in, b_in, w_out, b_out: last(
        linear(first(linear(features, w_in, b_in)), w_out, b_out)
    )


def test_reference_and_gradients():
    time = TIMES.repeat(3)[:64].cuda()
    inputs = make_inputs(len(time))
    features = posemb_sincos(time, WIDTH)
    expected = run(time_path(features.double(), F.linear), [t.double() for t in inputs])
    actual = run(lambda *weights: time_condition(time, *weights), inputs)
    largest = errors(actual, expected)
    print("time_condition", *(f"{e:.4f}" for e in largest))
    assert all(e <= 1 for e in largest)
    assert_wrong_results_fail(actual, expected)
    for wrong in (
        time_path(features, fp32_linear, last=lambda x: x),
        time_path(features, fp32_linear, first=lambda x: x),
        time_path(features, bf16_linear),
    ):
        assert reject_all(run(wrong, inputs), expected)


@pytest.mark.parametrize("rows", [1, 8, 64, 128])
def test_one_time_or_one_per_sample(rows):
    """The condition and the modulation layer behind it, for one time value, for the same value in
    each row, and for each row with its own value."""
    *weights, _ = make_inputs(1)
    generator = torch.Generator().manual_seed(1)
    modulation = torch.randn(3 * WIDTH, WIDTH, generator=generator).cuda() / WIDTH**0.5
    bias = torch.randn(3 * WIDTH, generator=generator).cuda()

    def both(linear, condition):
        return [condition, linear(condition, modulation, bias)]

    def strict(inputs):
        return both(fp32_linear, time_condition(inputs[0], *weights))

    def native(inputs):
        path = time_path(posemb_sincos(inputs[0], WIDTH), F.linear)
        return both(F.linear, path(*weights))

    def make_rows(count, seed):
        order = torch.randperm(len(TIMES), generator=torch.Generator().manual_seed(seed))
        return [TIMES[order[:count]].cuda()]

    names = ("condition", "modulation")
    assert differing_in_batch(RowwiseCase("strict", names, strict, make_rows), rows) == []
    # Whether PyTorch's layer has this property depends on the GPU, so it is only printed.
    changed = differing_in_batch(RowwiseCase("native", names, native, make_rows), rows)
    print(rows, "rows, native outputs that change:", changed)
    for time in TIMES.cuda().split(1):
        alone = [t.expand(rows, -1) for t in strict([time])]
        assert all_bits_equal(strict([time.repeat(rows)]), alone)


def test_tf32_and_autocast(set_precision):  # noqa: F811
    time = TIMES.cuda()
    inputs = make_inputs(len(time))

    def result():
        return run(lambda *weights: time_condition(time, *weights), inputs)

    set_precision("highest")
    expected = result()
    set_precision("high")
    assert all_bits_equal(result(), expected)
    with torch.autocast("cuda", torch.bfloat16):
        assert all_bits_equal(result(), expected)


@pytest.mark.parametrize("missing", [1, 3])
def test_rejects_a_missing_bias(missing):
    *weights, _ = make_inputs(1)
    weights[missing] = None
    with pytest.raises(TypeError, match="time_condition"):
        time_condition(TIMES.cuda(), *weights)
