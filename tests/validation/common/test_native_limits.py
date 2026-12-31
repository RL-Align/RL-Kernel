# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Native limits on aligned tensors, without a model or accelerator."""

import math

import pytest
import torch

from rl_engine.validation.common.artifacts import save_shard
from rl_engine.validation.common.native_limits import (
    calibrate,
    compare_shards,
    freeze_limits,
    measure_errors,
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
    zero = torch.zeros(2)
    assert measure_errors(zero, zero) == (0, 0)
    assert measure_errors(zero + 1, zero) == (math.inf, math.inf)
    with pytest.raises(ValueError, match="zero reference"):
        measure_errors(zero + 1, zero, allow_zero_reference=False)
    with pytest.raises(ValueError, match="shape"):
        measure_errors(zero.unsqueeze(0), zero)
    with pytest.raises(ValueError, match="not a number"):
        calibrate([({"x": zero + torch.nan}, {"x": zero})])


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


def test_calibrate_and_freeze():
    ref = torch.ones(4)
    runs = {
        "spread": {"x": ref * 1.25, "grad": ref * 1.5},
        "peak": {"x": torch.tensor([1.375, 1, 1, 1]), "grad": ref},
    }
    reference = {"x": ref, "grad": ref}
    limits, invalid = calibrate((run, reference) for run in runs.values())
    assert limits == {"x": (0.5, 0.75)}
    assert invalid == {"grad": (0.5, 0.5)}

    rows = {k: {n: measure_errors(t, ref) for n, t in run.items()} for k, run in runs.items()}
    frozen = freeze_limits(rows)
    assert frozen["x"]["relative_l2_source"] == "spread"
    assert frozen["x"]["max_abs_over_rms_source"] == "peak"
    assert frozen["grad"]["report_only"]
    observed = {"x": (0.5, 0.875), "grad": (2.0, 2.0)}
    assert verify_holdout(frozen, observed) == ["x.max_abs_over_rms"]
    with pytest.raises(ValueError, match="incomplete"):
        verify_holdout(frozen, limits)
    with pytest.raises(ValueError, match="different tensors"):
        calibrate([(reference, reference), ({"x": ref}, {"x": ref})])
