# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Native limits on aligned tensors, without a model or accelerator."""

import math

import pytest
import torch

from rl_engine.validation.common.artifacts import save_shard
from rl_engine.validation.common.native_limits import (
    compare_shards,
    freeze_limits,
    grade,
    measure_errors,
    pair_errors,
    verify_holdout,
)

pytestmark = pytest.mark.unit


def test_measure_errors():
    # The errors straddle the FP64 chunk boundary. Squaring the reference in FP32 underflows.
    size = (1 << 20) + 1
    ref = torch.full((size,), 2.0**-80)
    actual = ref.bfloat16()
    actual[0], actual[-1] = 0, 3 * ref[-1]
    assert measure_errors(actual, ref) == pytest.approx((math.sqrt(5 / size), 2))
    # A later chunk must neither rescale infinity to NaN nor overwrite an earlier NaN.
    bad = ref.double()
    bad[0], bad[-1] = math.inf, 1.0
    with pytest.raises(ValueError, match="non-finite"):
        measure_errors(bad, ref)
    bad[0], bad[-1] = math.nan, math.inf
    with pytest.raises(ValueError, match="not a number"):
        measure_errors(bad, ref)

    tiny = torch.tensor([1e-170], dtype=torch.float64)
    assert measure_errors(2 * tiny, tiny) == (1.0, 1.0)
    assert measure_errors(tiny, 0 * tiny) == (math.inf, math.inf)
    assert grade(0 * tiny, tiny, tiny, (0.0, 0.0)).verdict == "fail"

    zero = torch.zeros(2)
    assert measure_errors(zero, zero) == (0, 0)
    assert measure_errors(zero + 1, zero) == (math.inf, math.inf)
    with pytest.raises(ValueError, match="zero reference"):
        measure_errors(zero + 1, zero, allow_zero_reference=False)
    with pytest.raises(ValueError, match="shape"):
        measure_errors(zero.unsqueeze(0), zero)
    with pytest.raises(ValueError, match="not a number"):
        measure_errors(zero + torch.nan, zero)


def test_compare_shards(tmp_path):
    ref = torch.tensor([3.0, 4.0])
    actual = torch.tensor([2.0, 4.0], dtype=torch.bfloat16)
    a_path, r_path = tmp_path / "actual.safetensors", tmp_path / "ref.safetensors"
    a_sha = save_shard(a_path, {"x": actual})
    r_sha = save_shard(r_path, {"x": ref})
    a_specs = {"x": ((2,), torch.bfloat16)}
    r_specs = {"x": ((2,), torch.float32)}
    errors = compare_shards(a_path, a_sha, a_specs, r_path, r_sha, r_specs)
    assert errors["x"] == pytest.approx((1 / 5, math.sqrt(2) / 5))
    with pytest.raises(ValueError, match="unexpected or missing"):
        compare_shards(
            a_path,
            a_sha,
            a_specs | {"y": ((2,), torch.bfloat16)},
            r_path,
            r_sha,
            r_specs | {"y": ((2,), torch.float32)},
        )


def test_freeze_limits_and_holdout():
    ref = torch.ones(4)
    runs = {
        "spread": {"x": ref * 1.25, "grad": ref * 1.5},
        "peak": {"x": torch.tensor([1.375, 1, 1, 1]), "grad": ref},
    }
    reference = {"x": ref, "grad": ref}
    rows = {sample: pair_errors(run, reference) for sample, run in runs.items()}
    frozen = freeze_limits(rows)
    assert frozen["x"] == {
        "relative_l2": 0.5,
        "relative_l2_source": "spread",
        "max_abs_over_rms": 0.75,
        "max_abs_over_rms_source": "peak",
        "report_only": False,
    }
    assert frozen["grad"]["report_only"]
    assert grade(ref, ref, ref, frozen["grad"]).verdict == "no limit"
    assert grade(ref, ref, ref, frozen["x"]).verdict == "pass"
    observed = {"x": (0.5, 0.875), "grad": (2.0, 2.0)}
    assert verify_holdout(frozen, observed) == ["x.max_abs_over_rms"]
    with pytest.raises(ValueError, match="incomplete"):
        verify_holdout(frozen, {"x": (0, 0)})
    with pytest.raises(ValueError, match="incomplete"):
        verify_holdout({}, {})
    with pytest.raises(ValueError, match="different tensors"):
        pair_errors({"x": ref}, reference)
    with pytest.raises(ValueError, match="different tensors"):
        freeze_limits(rows | {"missing": {"x": (0, 0)}})
    with pytest.raises(ValueError, match="invalid calibration"):
        freeze_limits({"bad": {"x": (0, math.inf)}})


def test_grade():
    ref = torch.ones(4)
    native = ref + 0.25
    limit = (0.01, 0.01)
    assert grade(native, native, ref, limit).bit_equal
    # Outside the limit, a tie with native on both FP32 errors still passes.
    mirror = grade(ref - 0.25, native, ref, limit)
    assert mirror.verdict == "pass" and mirror.closer
    # Lower L2 but a larger peak than native.
    spike = ref + torch.tensor([0, 0, 0, 0.375])
    assert grade(spike, native, ref, limit).verdict == "fail"
    # Published JSON pairs have the same inclusive bounds as frozen entries.
    assert grade(spike, ref, ref, [0.2, 0.375]).verdict == "pass"
    assert grade(spike, ref, ref, [0.2, 0.25]).verdict == "fail"

    zero, one = torch.zeros(2), torch.ones(2)
    assert grade(one, zero, one, (0.5, 1)).verdict == "fail"
    assert grade(zero, zero, zero, (0, 0)).verdict == "pass"
    # A poor native result must not disqualify an exact FP32 match or excuse an all-zero output.
    exact = grade(one, -one, one, (0.5, 1))
    assert exact.verdict == "pass" and exact.closer
    assert grade(zero, -one, one, (0.5, 1)).verdict == "fail"
    assert grade(one * torch.nan, one, one, None).verdict == "fail"
    assert not grade(-zero, zero, zero, None).bit_equal
    with pytest.raises(ValueError, match="FP32 reference is all zero"):
        grade(one, one, zero, None)
    with pytest.raises(ValueError, match="reference must be finite"):
        grade(one, one, one * torch.inf, None)
