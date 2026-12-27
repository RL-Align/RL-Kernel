# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""The tests of ``calibrate`` and ``measure_errors`` come from #1564 (@abinzzz)."""

import json
from math import inf, nan

import pytest
import torch

from rl_engine.validation.common.native_limits import (
    calibrate,
    grade,
    limits_from_errors,
    measure_errors,
)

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


def test_limits_from_recorded_errors():
    """Errors of a JSON file give the limits of the tensors that they were measured on."""
    assert limits_from_errors([{"x": [0.1, 2]}, {"x": [0.2, 1]}]) == ({"x": (0.4, 4)}, {})
    for errors in ([nan, 0], [0, nan]):
        with pytest.raises(ValueError, match="^x: the error is not a number\\Z"):
            limits_from_errors([{"x": errors}])
    with pytest.raises(ValueError, match="no recorded errors"):
        limits_from_errors([])


# The native result is off by 0.25 everywhere: relative L2 0.25 and largest error 0.25.
NATIVE, LIMIT = REFERENCE + 0.25, (0.5, 0.5)


@pytest.mark.parametrize(
    ("change", "verdict"),
    [
        (0.0, "pass"),
        (0.5, "pass"),
        (0.625, "fail"),
        # Within one measure only: the relative L2 error is 0.31, the largest 0.625.
        (torch.tensor([0, 0, 0, 0.625]), "fail"),
    ],
)
def test_grade_needs_both_measures(change, verdict):
    """The errors are measured from the native result, here with an RMS of 1."""
    fp32 = REFERENCE + 0.0625
    assert grade(REFERENCE + change, REFERENCE, fp32, LIMIT).verdict == verdict


def test_grade_accepts_a_result_as_close_to_fp32_as_the_native_one():
    """The mirror image of the native error is outside a tight limit, and as close to FP32."""
    tight = (0.01, 0.01)
    mirrored = REFERENCE - 0.25
    result = grade(mirrored, NATIVE, REFERENCE, tight)
    assert result.verdict == "pass" and result.closer
    assert result.to_fp32 == result.native_to_fp32 == (0.25, 0.25)
    assert grade(REFERENCE - 0.375, NATIVE, REFERENCE, tight).verdict == "fail"
    # Closer in relative L2 (0.19) but with a larger single error.
    single = REFERENCE + torch.tensor([0, 0, 0, 0.375])
    assert grade(single, NATIVE, REFERENCE, tight).verdict == "fail"
    assert not grade(NATIVE, NATIVE, REFERENCE, tight).closer


def test_grade_without_a_limit_reports_the_difference():
    result = grade(REFERENCE, NATIVE, REFERENCE, None)
    assert result.verdict == "no limit" and result.to_native[0] > 0
    for limit in ((1.0, 5.0), (nan, 1.0), (0.1, nan), (-0.1, 1.0)):
        with pytest.raises(ValueError, match="not a valid limit"):
            grade(REFERENCE, NATIVE, REFERENCE, limit)


def test_grade_of_a_zero_reference():
    """Zero must stay zero, also when FP32 is not zero and the result is closer to it."""
    assert grade(ZEROS, ZEROS, ZEROS, (0, 0)).verdict == "pass"
    assert grade(REFERENCE, ZEROS, ZEROS, (0.5, 9)).verdict == "fail"
    assert grade(REFERENCE, ZEROS, REFERENCE, (0.5, 9)).verdict == "fail"
    assert grade(REFERENCE, ZEROS, REFERENCE, None).verdict == "fail"
    assert grade(ZEROS, REFERENCE, REFERENCE, (0.99, 9)).verdict == "fail"


def test_grade_refuses_a_zero_fp32_reference_of_a_nonzero_result():
    """Every error to it is infinite, so each wrong result would be as close as the native one."""
    for actual in (REFERENCE, -REFERENCE, ZEROS):
        for limit in ((0.1, 0.1), None):
            with pytest.raises(ValueError, match="the FP32 reference is all zero"):
                grade(actual, REFERENCE, ZEROS, limit)
    with pytest.raises(ValueError, match="^x: .* is not a valid error"):
        calibrate([({"x": REFERENCE}, {"x": ZEROS})])


@pytest.mark.parametrize("pair", [(inf, 0.1), (0.1, inf), (-0.1, 0.1), (0.1, -0.1), (-inf, 0.1)])
def test_errors_that_no_measurement_gives_are_refused(pair):
    for runs in ([{"x": pair}], [{"x": (0.1, 0.1)}, {"x": pair}]):
        with pytest.raises(ValueError, match="^x: .* is not a valid error"):
            limits_from_errors(runs)


@pytest.mark.parametrize("bad", [nan, inf])
def test_grade_of_values_that_are_not_finite(bad):
    wrong = torch.tensor([1.0, -1, 1, bad])
    assert grade(wrong, NATIVE, REFERENCE, LIMIT).verdict == "fail"
    assert grade(wrong, NATIVE, REFERENCE, None).verdict == "fail"
    for native, fp32 in ((wrong, REFERENCE), (NATIVE, wrong)):
        with pytest.raises(ValueError, match="reference must be finite"):
            grade(REFERENCE, native, fp32, LIMIT)


def test_grade_refuses_a_broadcast():
    for tensors in ((NATIVE[:1], NATIVE, REFERENCE), (NATIVE, NATIVE, REFERENCE[:1])):
        with pytest.raises(ValueError, match="^shape"):
            grade(*tensors, LIMIT)


def test_bit_equal_needs_the_same_dtype():
    """The same values in another dtype have no error, but are other bits."""
    native = torch.tensor([1.0, -0.5, 2.0], dtype=torch.bfloat16)
    assert grade(native, native, native.float(), (0.1, 0.1)).bit_equal
    widened = grade(native.float(), native, native.float(), (0.1, 0.1))
    assert widened.verdict == "pass" and widened.to_native == (0, 0) and not widened.bit_equal
