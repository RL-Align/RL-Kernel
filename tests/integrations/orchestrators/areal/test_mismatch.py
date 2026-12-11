# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Coverage for the training/rollout log-probability comparison.

Pure numpy: these tests pin the arithmetic that decides whether a run may claim
"zero same-version mismatches", and that keeps policy lag out of the numerical
error.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from rl_engine.integrations.orchestrators.areal import mismatch


def test_identical_values_are_reported_as_bitwise_consistent() -> None:
    values = np.array([-1.5, -2.25, -0.125], dtype=np.float32)

    comparison = mismatch.compare(values, values.copy())

    assert comparison.tokens == 3
    assert comparison.mismatched == 0
    assert comparison.mismatch_rate == 0.0
    assert comparison.same_version.mismatch_rate == 0.0
    assert comparison.historical_version.tokens == 0


def test_a_single_ulp_difference_counts_as_a_mismatch() -> None:
    train = np.array([-1.5, -2.25], dtype=np.float32)
    roll = train.copy()
    roll[1] = np.nextafter(roll[1], np.float32(-np.inf))

    comparison = mismatch.compare(train, roll)

    assert comparison.mismatched == 1
    assert comparison.mismatch_rate == pytest.approx(0.5)
    assert comparison.logp_error.maximum == pytest.approx(float(roll[1] - train[1]) * -1)


def test_versions_split_the_result_into_same_and_historical() -> None:
    train = np.array([0.0, 0.0, 0.0, 0.0], dtype=np.float32)
    roll = np.array([0.0, 1.0, 0.0, 1.0], dtype=np.float32)
    policy = np.array([1, 1, 2, 2])
    behaviour = np.array([1, 1, 1, 1])

    comparison = mismatch.compare(train, roll, policy_version=policy, behaviour_version=behaviour)

    assert comparison.same_version.tokens == 2
    assert comparison.same_version.mismatched == 1
    assert comparison.historical_version.tokens == 2
    assert comparison.historical_version.mismatched == 1
    assert comparison.same_version.share == pytest.approx(0.5)
    # The mismatch rate is reported per bucket, so a lagging bucket cannot hide
    # behind a large consistent one.
    assert comparison.same_version.mismatch_rate == pytest.approx(0.5)


def test_without_versions_every_token_is_same_version() -> None:
    train = np.zeros(4, dtype=np.float32)
    roll = np.zeros(4, dtype=np.float32)

    comparison = mismatch.compare(train, roll)

    assert comparison.same_version.tokens == 4
    assert comparison.historical_version.tokens == 0


def test_mask_restricts_the_comparison_to_selected_tokens() -> None:
    train = np.array([0.0, 0.0, 0.0], dtype=np.float32)
    roll = np.array([0.0, 0.0, 5.0], dtype=np.float32)
    mask = np.array([True, True, False])

    comparison = mismatch.compare(train, roll, mask=mask)

    assert comparison.tokens == 2
    assert comparison.mismatched == 0


def test_importance_ratio_is_one_when_both_engines_agree() -> None:
    values = np.array([-2.0, -1.0], dtype=np.float32)

    comparison = mismatch.compare(values, values.copy())

    assert comparison.importance_ratio.minimum == pytest.approx(1.0, rel=1e-6)
    assert comparison.importance_ratio.maximum == pytest.approx(1.0, rel=1e-6)


def test_importance_ratio_uses_exp_of_the_log_probability_difference() -> None:
    train = np.array([-2.0], dtype=np.float32)
    roll = np.array([-1.0], dtype=np.float32)

    comparison = mismatch.compare(train, roll)

    # ratio = pi_theta / pi_behaviour = exp(logp_train - logp_rollout)
    assert comparison.importance_ratio.mean == pytest.approx(float(np.exp(-1.0)), rel=1e-5)


def test_clip_rate_counts_ratios_outside_the_band() -> None:
    train = np.array([0.0, 0.0, 0.0], dtype=np.float32)
    roll = np.array([0.0, np.log(10.0), np.log(0.1)], dtype=np.float32)

    comparison = mismatch.compare(train, roll, clip=5.0)

    assert comparison.clipped_tokens == 2
    assert comparison.clip_rate == pytest.approx(2 / 3)


@pytest.mark.parametrize("clip", [0.5, 0.0, -1.0])
def test_clip_below_one_is_rejected(clip: float) -> None:
    with pytest.raises(ValueError, match="clip must be >= 1"):
        mismatch.compare(np.zeros(2), np.zeros(2), clip=clip)


def test_mismatched_shapes_are_rejected() -> None:
    with pytest.raises(ValueError, match="same shape"):
        mismatch.compare(np.zeros(2), np.zeros(3))


def test_mask_shape_is_validated() -> None:
    with pytest.raises(ValueError, match="mask must match"):
        mismatch.compare(np.zeros(3), np.zeros(3), mask=np.ones(2, dtype=bool))


def test_empty_input_is_a_zero_comparison() -> None:
    comparison = mismatch.compare(np.zeros(0), np.zeros(0))

    assert comparison.tokens == 0
    assert comparison.mismatch_rate == 0.0
    assert comparison.logp_error.count == 0


def test_comparison_is_written_atomically(tmp_path) -> None:
    comparison = mismatch.compare(np.zeros(2), np.zeros(2))

    path = mismatch.write_comparison(tmp_path, "step-1", comparison)

    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["schema_version"] == 1
    assert payload["tokens"] == 2
    assert payload["same_version"]["mismatch_rate"] == 0.0
    assert not path.with_suffix(".tmp").exists()


def test_compare_and_record_returns_both(tmp_path) -> None:
    comparison, path = mismatch.compare_and_record(tmp_path, "trial0", np.zeros(1), np.zeros(1))

    assert path.parent == tmp_path
    assert path.name == "trial0.json"
    assert comparison.tokens == 1


def test_summarize_keeps_policy_lag_out_of_the_numerical_rate() -> None:
    train = np.zeros(4, dtype=np.float32)
    roll = np.array([0.0, 0.0, 1.0, 1.0], dtype=np.float32)
    summary = mismatch.summarize(
        mismatch.compare(
            train,
            roll,
            policy_version=np.array([1, 1, 2, 2]),
            behaviour_version=np.array([1, 1, 1, 1]),
        )
    )

    assert summary["mismatch_rate"] == pytest.approx(0.5)
    assert summary["same_version_mismatch_rate"] == 0.0
    assert summary["historical_version_share"] == pytest.approx(0.5)
