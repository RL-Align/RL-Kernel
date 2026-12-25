# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

import math
from dataclasses import replace

import pytest
import torch

from rl_engine.validation.models.longcat_video_avatar.fixture_comparators import (
    FixtureLimits,
    measure_fixture,
)


def test_gradient_corruption_and_approval():
    ref = torch.tensor([[15.0, 20.0], [0.0, 0.0]])
    actual = ref.clone()
    actual[1] = torch.tensor([3.0, 4.0])
    result = measure_fixture(actual, ref, stream="blocks.2.grad", boundary="dmd")
    assert (result.stream, result.boundary) == ("blocks.2.grad", "dmd")
    assert (result.finite_count, result.first_mismatch) == (4, 2)
    assert result.max_abs == 4
    assert result.relative_l2 == 0.2
    assert result.max_abs_over_rms == 0.32

    proposal = FixtureLimits("blocks.2.grad", 0.2, 0.32)
    for limits in (None, proposal, FixtureLimits("latents", 0.2, 0.4, approved=True)):
        with pytest.raises(ValueError, match="approved"):
            result.within_limits(limits)
    assert result.within_limits(FixtureLimits("blocks.2.grad", 0.2, 0.32, approved=True))
    assert not result.within_limits(FixtureLimits("blocks.2.grad", 0.19, 0.4, approved=True))
    assert not result.within_limits(FixtureLimits("blocks.2.grad", 0.2, 0.31, approved=True))


def test_zero_audio_requires_exact_zeros():
    ref = torch.zeros(1, 5, 2)
    limits = FixtureLimits("speech", 0.5, 1, approved=True)
    exact = measure_fixture(ref, ref, stream="speech", boundary="input")
    assert exact.first_mismatch is None and exact.within_limits(limits)
    actual = ref.clone()
    actual[0, 1, 1] = 1e-14
    result = measure_fixture(actual, ref, stream="speech", boundary="input")
    assert result.relative_l2 == pytest.approx(0.01)
    assert not result.within_limits(limits)


def test_zero_candidate_cannot_hide_behind_epsilon():
    ref = torch.full((4,), 1e-14, dtype=torch.float64)
    limits = FixtureLimits("grad", 0.1, 1.1, approved=True)
    result = measure_fixture(torch.zeros_like(ref), ref, stream="grad", boundary="dmd")
    assert result.relative_l2 == pytest.approx(0.02)
    assert not result.within_limits(limits)
    nonzero = measure_fixture(ref * 0.99, ref, stream="grad", boundary="dmd")
    assert nonzero.within_limits(limits)


def test_invalid_metrics_cannot_bypass_measurement():
    zeros = torch.zeros(2)
    exact = measure_fixture(zeros, zeros, stream="speech", boundary="input")
    for field, bad in (
        ("max_abs", math.inf),
        ("relative_l2", math.nan),
        ("relative_l2", None),
        ("candidate_is_zero", None),
        ("max_abs_over_rms", math.inf),
    ):
        with pytest.raises(ValueError, match="metric"):
            replace(exact, **{field: bad})
    with pytest.raises(ValueError, match="count"):
        replace(exact, finite_count=0)


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf])
def test_nonfinite_on_either_side(bad):
    ref, corrupt = torch.ones(2), torch.tensor([1.0, bad])
    for actual, expected in ((ref, corrupt), (corrupt, ref)):
        with pytest.raises(ValueError, match="latents/step3: .*1/2 finite"):
            measure_fixture(actual, expected, stream="latents", boundary="step3")


def test_invalid_shapes_and_limits():
    with pytest.raises(ValueError, match="shapes"):
        measure_fixture(torch.ones(2, 1), torch.ones(2), stream="latents", boundary="step3")
    with pytest.raises(ValueError, match="relative L2"):
        FixtureLimits("latents", 1.0, 2, approved=True)
