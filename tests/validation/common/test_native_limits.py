# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Error measures and limits of native runs."""

import json
from math import inf

import pytest
import torch

from rl_engine.validation.common.native_limits import calibrate, measure_errors

pytestmark = pytest.mark.unit
ZEROS, REFERENCE = torch.zeros(4), torch.tensor([1.0, -1, 1, -1])


def test_errors():
    """The last value is off by -1, and the reference has a norm of 2 and an RMS of 1."""
    actual = torch.tensor([1.0, -1, 1, -2]).bfloat16()
    assert json.dumps(measure_errors(actual, REFERENCE)) == "[0.5, 1.0]"
    # The squares of these gradients are zero in FP32.
    assert measure_errors(2**-80 * actual, 2**-80 * REFERENCE) == (0.5, 1)
    assert measure_errors(torch.zeros(9), torch.ones(9)) == (1, 1)
    assert measure_errors(ZEROS, ZEROS) == (0, 0)
    assert measure_errors(actual, ZEROS) == (inf, inf)
    with pytest.raises(ValueError, match=r"^shape \(1,\), reference \(4,\)\Z"):
        measure_errors(actual[:1], REFERENCE)


def test_maxima():
    """Each measure has its largest value in another run."""
    spread = REFERENCE + 0.4375
    single = REFERENCE + torch.tensor([0, 0, 0, 0.75])
    runs = [({"x": value}, {"x": REFERENCE}) for value in (REFERENCE, spread, single)]
    for ordered in (runs, runs[::-1]):
        assert calibrate(ordered) == ({"x": (0.875, 1.5)}, {})


def test_invalid_threshold():
    """Twice a relative error of 0.5 is 1, which is not a limit."""
    wrong = REFERENCE + 0.5
    runs = [({"x": wrong, "y": ZEROS, "z": wrong}, {"x": REFERENCE, "y": ZEROS, "z": REFERENCE})]
    assert calibrate(runs) == ({"y": (0, 0)}, {"x": (0.5, 0.5), "z": (0.5, 0.5)})


@pytest.mark.parametrize("reference", [REFERENCE, ZEROS])
def test_nan_error(reference):
    runs = [({"x": REFERENCE * torch.nan}, {"x": reference})]
    with pytest.raises(ValueError, match=r"^x: the error is not a number\Z"):
        calibrate(runs)


@pytest.mark.parametrize("names", [("x", "y", "x", "x"), ("x", "x", "y", "y")])
def test_other_tensors(names):
    """Within a pair, and between two pairs."""
    first, second, third, fourth = ({name: REFERENCE} for name in names)
    with pytest.raises(ValueError, match="^the recorded runs have different tensors\\Z"):
        calibrate([(first, second), (third, fourth)])
