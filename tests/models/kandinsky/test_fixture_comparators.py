# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""CPU tests for Kandinsky fixture tensor comparators."""

from __future__ import annotations

import json

import pytest
import torch

from rl_engine.models.kandinsky.comparators import (
    COMPARISON_SCHEMA_VERSION,
    NORMALIZED_L2_EPSILON,
    NORMALIZED_L2_EPSILON_VERSION,
    ComparisonLimits,
    FixtureComparisonError,
    FixtureTensorPair,
    ThresholdProposal,
    compare_fixture,
    compare_tensors,
)


def test_metrics_are_reported_separately():
    reference = torch.tensor([3.0, 4.0], dtype=torch.float32)
    candidate = torch.tensor([4.0, 4.0], dtype=torch.float32)
    result = compare_tensors(
        candidate,
        reference,
        stream="video",
        boundary="block.0.output",
        name="block_output",
    )

    assert result.schema_version == COMPARISON_SCHEMA_VERSION
    assert result.name == "block_output"
    assert result.stream == "video"
    assert result.boundary == "block.0.output"
    assert result.candidate_dtype == "float32"
    assert result.reference_dtype == "float32"
    assert result.dtype_matches is True
    assert result.candidate_shape == (2,)
    assert result.reference_shape == (2,)
    assert result.candidate_numel == 2
    assert result.reference_numel == 2
    assert result.candidate_finite_count == 2
    assert result.reference_finite_count == 2
    assert result.all_finite is True
    assert result.max_abs_error == 1.0
    assert result.max_relative_error == pytest.approx(1.0 / 3.0)
    assert result.normalized_l2_error == pytest.approx(0.2)
    assert result.relative_l2_error == result.normalized_l2_error
    assert result.normalized_l2_denominator == pytest.approx(5.0)
    assert result.epsilon == NORMALIZED_L2_EPSILON
    assert result.epsilon_version == NORMALIZED_L2_EPSILON_VERSION
    assert result.first_mismatch is not None
    assert result.first_mismatch.stream == "video"
    assert result.first_mismatch.boundary == "block.0.output"
    assert result.first_mismatch.flat_index == 0
    assert result.first_mismatch.coordinate == (0,)
    assert result.first_mismatch.candidate_value == 4.0
    assert result.first_mismatch.reference_value == 3.0
    assert result.first_mismatch.abs_error == 1.0
    assert result.first_mismatch.reason == "value_mismatch"
    assert result.limits is None
    assert result.passed is None
    assert result.failure_reason == "no_limits"


def test_identical_tensors_pass_zero_limits():
    tensor = torch.tensor([[1.0, -2.0], [3.5, 0.25]], dtype=torch.float32)
    result = compare_tensors(
        tensor.clone(),
        tensor,
        stream="audio",
        boundary="head.output",
        limits=ComparisonLimits(
            max_abs_error=0.0,
            max_relative_error=0.0,
            normalized_l2_error=0.0,
        ),
    )
    assert result.max_abs_error == 0.0
    assert result.max_relative_error == 0.0
    assert result.normalized_l2_error == 0.0
    assert result.first_mismatch is None
    assert result.violated_limits == ()
    assert result.failure_reason is None
    assert result.passed is True


def test_zero_and_small_denominators_use_versioned_epsilon():
    zero = torch.tensor([0.0, 0.0], dtype=torch.float32)
    candidate = torch.tensor([0.0, 1e-3], dtype=torch.float32)
    result = compare_tensors(
        candidate,
        zero,
        stream="audio",
        boundary="velocity",
        limits=ComparisonLimits(normalized_l2_error=1.0),
    )
    assert result.all_finite is True
    assert result.max_abs_error == pytest.approx(1e-3)
    assert result.max_relative_error == pytest.approx(1e9)
    assert result.normalized_l2_denominator == NORMALIZED_L2_EPSILON
    assert result.normalized_l2_error == pytest.approx(1e9)
    assert result.first_mismatch is not None
    assert result.first_mismatch.flat_index == 1
    assert result.first_mismatch.coordinate == (1,)
    assert result.violated_limits == ("normalized_l2_error",)
    assert result.failure_reason == "limit_exceeded"
    assert result.passed is False

    both_zero = compare_tensors(zero, zero, stream="audio", boundary="velocity")
    assert both_zero.max_relative_error == 0.0
    assert both_zero.normalized_l2_error == 0.0
    assert both_zero.normalized_l2_denominator == NORMALIZED_L2_EPSILON

    tiny = compare_tensors(
        torch.tensor([0.0]),
        torch.tensor([1e-13]),
        stream="video",
        boundary="tiny",
        epsilon=1e-13,
        epsilon_version="fixture-epsilon-v2",
    )
    assert tiny.normalized_l2_denominator == 1e-13
    assert tiny.normalized_l2_error == pytest.approx(1.0)
    assert tiny.epsilon == 1e-13
    assert tiny.epsilon_version == "fixture-epsilon-v2"


def test_nonfinite_values_fail_and_report_finite_counts():
    reference = torch.tensor([1.0, 2.0, 3.0, 4.0], dtype=torch.float32)
    candidate = torch.tensor([1.0, float("nan"), float("inf"), 4.0], dtype=torch.float32)
    result = compare_tensors(
        candidate,
        reference,
        stream="video",
        boundary="velocity",
        limits=ComparisonLimits(max_abs_error=1.0),
    )
    assert result.candidate_finite_count == 2
    assert result.reference_finite_count == 4
    assert result.all_finite is False
    assert result.max_abs_error is None
    assert result.max_relative_error is None
    assert result.normalized_l2_error is None
    assert result.normalized_l2_denominator is None
    assert result.passed is False
    assert result.failure_reason == "nonfinite_values"
    assert result.violated_limits == ()
    assert result.first_mismatch is not None
    assert result.first_mismatch.flat_index == 1
    assert result.first_mismatch.coordinate == (1,)
    assert result.first_mismatch.candidate_value is None
    assert result.first_mismatch.reference_value == 2.0
    assert result.first_mismatch.abs_error is None
    assert result.first_mismatch.reason == "nonfinite"


def test_shape_and_axis_changes_are_detected():
    reference = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=torch.float32)
    wrong_shape = compare_tensors(
        reference.T.contiguous(),
        reference,
        stream="video",
        boundary="block.input",
    )
    assert wrong_shape.candidate_shape == (3, 2)
    assert wrong_shape.reference_shape == (2, 3)
    assert wrong_shape.max_abs_error is None
    assert wrong_shape.first_mismatch is not None
    assert wrong_shape.first_mismatch.reason == "shape_mismatch"
    assert wrong_shape.first_mismatch.stream == "video"
    assert wrong_shape.first_mismatch.boundary == "block.input"
    assert wrong_shape.first_mismatch.coordinate is None
    assert wrong_shape.first_mismatch.candidate_shape == (3, 2)
    assert wrong_shape.first_mismatch.reference_shape == (2, 3)
    assert wrong_shape.failure_reason == "shape_mismatch"
    assert wrong_shape.passed is False

    square = torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=torch.float32)
    swapped_axes = compare_tensors(
        square.T.contiguous(),
        square,
        stream="audio",
        boundary="block.0.output",
        limits=ComparisonLimits(max_abs_error=0.0),
    )
    assert swapped_axes.candidate_shape == square.shape
    assert swapped_axes.max_abs_error == 1.0
    assert swapped_axes.passed is False
    assert swapped_axes.violated_limits == ("max_abs_error",)
    assert swapped_axes.first_mismatch is not None
    assert swapped_axes.first_mismatch.flat_index == 1
    assert swapped_axes.first_mismatch.coordinate == (0, 1)
    assert swapped_axes.first_mismatch.candidate_value == 3.0
    assert swapped_axes.first_mismatch.reference_value == 2.0


def test_dtype_change_is_recorded_and_fails_tight_limits():
    reference = torch.tensor([0.1, 0.2, 0.3], dtype=torch.float32)
    candidate = reference.to(torch.bfloat16)
    result = compare_tensors(
        candidate,
        reference,
        stream="video",
        boundary="latent",
        limits=ComparisonLimits(max_abs_error=0.0),
    )
    assert result.candidate_dtype == "bfloat16"
    assert result.reference_dtype == "float32"
    assert result.dtype_matches is False
    assert result.candidate_shape == result.reference_shape == (3,)
    assert result.max_abs_error > 0.0
    assert result.passed is False
    assert result.failure_reason == "dtype_mismatch"
    assert "max_abs_error" in result.violated_limits
    assert result.first_mismatch is not None

    same_values = compare_tensors(
        reference.to(torch.float64),
        reference,
        stream="video",
        boundary="latent",
        limits=ComparisonLimits(
            max_abs_error=0.0,
            max_relative_error=0.0,
            normalized_l2_error=0.0,
        ),
    )
    assert same_values.dtype_matches is False
    assert same_values.max_abs_error == 0.0
    assert same_values.normalized_l2_error == 0.0
    assert same_values.failure_reason == "dtype_mismatch"
    assert same_values.passed is False

    declared = compare_tensors(
        reference.to(torch.float64),
        reference,
        stream="video",
        boundary="latent",
        limits=ComparisonLimits(
            max_abs_error=0.0,
            max_relative_error=0.0,
            normalized_l2_error=0.0,
        ),
        expected_dtype_pair=("float64", "float32"),
    )
    assert declared.passed is True
    assert declared.failure_reason is None
    wrong_pair = compare_tensors(
        reference.to(torch.float64),
        reference,
        stream="video",
        boundary="latent",
        limits=ComparisonLimits(max_abs_error=0.0),
        expected_dtype_pair=("float32", "float64"),
    )
    assert wrong_pair.passed is False
    assert wrong_pair.failure_reason == "dtype_mismatch"


def test_compare_fixture_tracks_first_mismatch_by_stream_and_boundary():
    pairs = [
        FixtureTensorPair(
            name="video_latent",
            stream="video",
            boundary="step0.video_latent",
            candidate=torch.tensor([1.0, 2.0]),
            reference=torch.tensor([1.0, 2.0]),
        ),
        FixtureTensorPair(
            name="audio_velocity",
            stream="audio",
            boundary="step0.audio_velocity",
            candidate=torch.tensor([1.0, 2.0]),
            reference=torch.tensor([1.0, 2.5]),
        ),
        FixtureTensorPair(
            name="audio_velocity_2",
            stream="audio",
            boundary="step0.audio_velocity_2",
            candidate=torch.tensor([1.0, 2.0]),
            reference=torch.tensor([1.0, 3.0]),
        ),
    ]
    report = compare_fixture(pairs, limits=ComparisonLimits(max_abs_error=0.0))
    assert report.schema_version == COMPARISON_SCHEMA_VERSION
    assert report.passed is False
    assert len(report.comparisons) == 3
    assert report.first_mismatch is not None
    assert report.first_mismatch.stream == "audio"
    assert report.first_mismatch.boundary == "step0.audio_velocity"
    assert report.first_mismatch.coordinate == (1,)
    assert report.first_mismatch_by_stream["video"] is None
    assert report.first_mismatch_by_stream["audio"] is not None
    assert report.first_mismatch_by_stream["audio"].boundary == "step0.audio_velocity"
    assert report.first_mismatch_by_boundary["step0.video_latent"] is None
    assert report.first_mismatch_by_boundary["step0.audio_velocity"].stream == "audio"
    payload = report.to_dict()
    assert payload["first_mismatch"]["boundary"] == "step0.audio_velocity"
    assert json.loads(json.dumps(payload, allow_nan=False)) == payload


def test_fixture_tensor_pair_identity_comparison_does_not_evaluate_tensor_truth():
    first = FixtureTensorPair(
        name="latent",
        stream="video",
        boundary="step0",
        candidate=torch.zeros(2, 2),
        reference=torch.ones(2, 2),
    )
    second = FixtureTensorPair(
        name="latent",
        stream="video",
        boundary="step0",
        candidate=torch.zeros(2, 2),
        reference=torch.ones(2, 2),
    )
    assert first == first
    assert first != second
    assert [first].index(first) == 0


def test_huge_integer_validation_errors_are_wrapped():
    with pytest.raises(FixtureComparisonError, match="finite non-negative"):
        ComparisonLimits(max_abs_error=10**400)
    tensor = torch.zeros(2)
    with pytest.raises(FixtureComparisonError, match="finite positive"):
        compare_tensors(
            tensor,
            tensor,
            stream="video",
            boundary="huge",
            epsilon=10**400,
        )
    with pytest.raises(FixtureComparisonError, match="finite non-negative"):
        ThresholdProposal(
            case_id="seed17",
            proposed_thresholds={"max_abs_error": 10**400},
            reference_variance={"max_abs_error": 0.0},
        )


def test_empty_tensors_are_rejected():
    empty = torch.empty((0, 3), dtype=torch.float32)
    other = torch.empty((0, 3), dtype=torch.float32)
    with pytest.raises(FixtureComparisonError, match="candidate must not be empty"):
        compare_tensors(empty, other, stream="video", boundary="empty")


def test_comparison_without_limits_is_not_graded():
    tensor = torch.ones(2)
    zero = torch.zeros(2)
    result = compare_tensors(tensor, zero, stream="video", boundary="ungraded")
    assert result.passed is None
    assert result.failure_reason == "no_limits"
    empty_limits = compare_tensors(
        tensor,
        zero,
        stream="video",
        boundary="ungraded",
        limits=ComparisonLimits(),
    )
    assert empty_limits.passed is None
    assert empty_limits.failure_reason == "no_limits"
    report = compare_fixture(
        [
            FixtureTensorPair(
                name="pair",
                stream="video",
                boundary="ungraded",
                candidate=tensor,
                reference=zero,
            )
        ]
    )
    assert report.passed is None
    assert report.comparisons[0].failure_reason == "no_limits"


def test_compare_fixture_supports_per_pair_limits_and_ungraded_mix():
    first_pair = FixtureTensorPair(
        name="first",
        stream="video",
        boundary="block0",
        candidate=torch.ones(2),
        reference=torch.ones(2),
        limits=ComparisonLimits(max_abs_error=0.0),
    )
    second_pair = FixtureTensorPair(
        name="second",
        stream="audio",
        boundary="block9",
        candidate=torch.ones(2),
        reference=torch.zeros(2),
    )
    report = compare_fixture([first_pair, second_pair])
    assert report.comparisons[0].passed is True
    assert report.comparisons[1].passed is None
    assert report.passed is None

    failing_report = compare_fixture([first_pair], limits=ComparisonLimits(max_abs_error=10.0))
    assert failing_report.passed is True
    first_pair_failing = FixtureTensorPair(
        name="first",
        stream="video",
        boundary="block0",
        candidate=torch.ones(2),
        reference=torch.zeros(2),
        limits=ComparisonLimits(max_abs_error=0.0),
    )
    assert compare_fixture([first_pair_failing]).passed is False


def test_first_mismatch_includes_shape_failure_by_stream_and_boundary():
    pairs = [
        FixtureTensorPair(
            name="video_latent",
            stream="video",
            boundary="block0",
            candidate=torch.zeros(2, 3),
            reference=torch.zeros(3, 2),
        ),
        FixtureTensorPair(
            name="audio_velocity",
            stream="audio",
            boundary="block9",
            candidate=torch.ones(2),
            reference=torch.zeros(2),
        ),
    ]
    report = compare_fixture(pairs, limits=ComparisonLimits(max_abs_error=0.0))
    assert report.passed is False
    assert report.first_mismatch is not None
    assert report.first_mismatch.stream == "video"
    assert report.first_mismatch.boundary == "block0"
    assert report.first_mismatch.reason == "shape_mismatch"
    assert report.first_mismatch_by_stream["video"] is not None
    assert report.first_mismatch_by_stream["video"].reason == "shape_mismatch"


def test_epsilon_version_is_bound_to_epsilon_value():
    tensor = torch.zeros(2)
    with pytest.raises(FixtureComparisonError, match="requires epsilon_version"):
        compare_tensors(
            tensor,
            tensor,
            stream="video",
            boundary="b",
            epsilon=NORMALIZED_L2_EPSILON,
            epsilon_version="fixture-epsilon-v2",
        )
    with pytest.raises(FixtureComparisonError, match="custom epsilon requires a new "):
        compare_tensors(
            tensor,
            tensor,
            stream="video",
            boundary="b",
            epsilon=1e9,
        )
    with pytest.raises(FixtureComparisonError, match="custom epsilon requires a new "):
        ThresholdProposal(
            case_id="seed17",
            proposed_thresholds={"max_abs_error": 0.1},
            reference_variance={"max_abs_error": 0.0},
            epsilon=1e9,
        )


def test_threshold_proposal_rejects_unknown_metric_names():
    with pytest.raises(FixtureComparisonError, match="unsupported metric"):
        ThresholdProposal(
            case_id="seed17",
            proposed_thresholds={"max_abs_eror": 0.1},
            reference_variance={"max_abs_error": 0.0},
        )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"max_abs_error": -1.0},
        {"max_relative_error": float("nan")},
        {"normalized_l2_error": float("inf")},
        {"max_abs_error": True},
        {"max_abs_error": "0.1"},
    ],
)
def test_invalid_limits_are_rejected(kwargs):
    with pytest.raises(FixtureComparisonError):
        ComparisonLimits(**kwargs)


def test_first_mismatch_prefers_earlier_finite_difference_before_later_nonfinite():
    candidate = torch.tensor([2.0, float("nan")], dtype=torch.float32)
    reference = torch.tensor([1.0, 1.0], dtype=torch.float32)
    result = compare_tensors(
        candidate,
        reference,
        stream="video",
        boundary="block.output",
    )
    assert result.all_finite is False
    assert result.failure_reason == "nonfinite_values"
    assert result.passed is False
    assert result.first_mismatch is not None
    assert result.first_mismatch.flat_index == 0
    assert result.first_mismatch.reason == "value_mismatch"
    assert result.first_mismatch.candidate_value == 2.0
    assert result.first_mismatch.reference_value == 1.0
    assert result.first_mismatch.abs_error == 1.0


def test_rejects_integer_tensors_to_avoid_lossy_conversion():
    candidate = torch.tensor([2**53 + 1], dtype=torch.int64)
    reference = torch.tensor([2**53], dtype=torch.int64)
    with pytest.raises(FixtureComparisonError, match="floating-point"):
        compare_tensors(
            candidate,
            reference,
            stream="video",
            boundary="integer",
        )


def test_large_finite_reference_norm_ratio_is_scaled_without_overflow():
    candidate = torch.zeros(4, dtype=torch.float64)
    reference = torch.full((4,), 1e308, dtype=torch.float64)
    result = compare_tensors(
        candidate,
        reference,
        stream="video",
        boundary="large",
        limits=ComparisonLimits(normalized_l2_error=0.0),
    )
    assert result.all_finite is True
    assert result.max_abs_error == pytest.approx(1e308)
    assert result.max_relative_error == pytest.approx(1.0)
    assert result.normalized_l2_error == pytest.approx(1.0)
    assert result.normalized_l2_denominator is None
    assert result.violated_limits == ("normalized_l2_error",)
    assert result.failure_reason == "limit_exceeded"
    assert result.passed is False
    assert json.loads(json.dumps(result.to_dict(), allow_nan=False)) == result.to_dict()


def test_nonfinite_derived_metrics_fail_closed_and_stay_json_safe():
    candidate = torch.full((4,), 1e308, dtype=torch.float64)
    reference = torch.zeros(4, dtype=torch.float64)
    result = compare_tensors(
        candidate,
        reference,
        stream="audio",
        boundary="overflow",
        limits=ComparisonLimits(normalized_l2_error=0.0),
    )
    assert result.all_finite is True
    assert result.max_abs_error == pytest.approx(1e308)
    assert result.max_relative_error is None
    assert result.normalized_l2_error is None
    assert result.passed is False
    assert result.failure_reason == "nonfinite_metrics"
    assert result.violated_limits == ()
    payload = result.to_dict()
    assert json.loads(json.dumps(payload, allow_nan=False)) == payload


def test_invalid_comparison_inputs_are_rejected():
    tensor = torch.zeros(2)
    with pytest.raises(FixtureComparisonError, match="stream"):
        compare_tensors(tensor, tensor, stream="", boundary="b")
    with pytest.raises(FixtureComparisonError, match="boundary"):
        compare_tensors(tensor, tensor, stream="video", boundary="")
    with pytest.raises(FixtureComparisonError, match="torch.Tensor"):
        compare_tensors([0.0], tensor, stream="video", boundary="b")
    with pytest.raises(FixtureComparisonError, match="CPU tensor"):
        compare_tensors(
            torch.empty(2, device="meta"),
            tensor,
            stream="video",
            boundary="b",
        )
    with pytest.raises(FixtureComparisonError, match="real-valued"):
        compare_tensors(
            torch.zeros(2, dtype=torch.complex64),
            tensor,
            stream="video",
            boundary="b",
        )
    with pytest.raises(FixtureComparisonError, match="strided"):
        sparse = torch.sparse_coo_tensor(
            torch.tensor([[0, 1]]),
            torch.tensor([1.0, 2.0]),
            (2,),
            check_invariants=False,
        )
        compare_tensors(sparse, sparse, stream="video", boundary="b")
    with pytest.raises(FixtureComparisonError, match="epsilon"):
        compare_tensors(tensor, tensor, stream="video", boundary="b", epsilon=0.0)
    with pytest.raises(FixtureComparisonError, match="epsilon_version"):
        compare_tensors(
            tensor,
            tensor,
            stream="video",
            boundary="b",
            epsilon_version="",
        )
    with pytest.raises(FixtureComparisonError, match="ComparisonLimits"):
        compare_tensors(tensor, tensor, stream="video", boundary="b", limits={})
    with pytest.raises(FixtureComparisonError, match="must not be empty"):
        compare_fixture([])
    with pytest.raises(FixtureComparisonError, match="FixtureTensorPair"):
        compare_fixture([object()])


def test_threshold_proposal_keeps_limits_separate_from_reference_variance():
    proposed = {"max_abs_error": 0.05, "normalized_l2_error": 0.01}
    variance = {"max_abs_error": 0.0002, "normalized_l2_error": 0.0}
    proposal = ThresholdProposal(
        case_id="seed17",
        proposed_thresholds=proposed,
        reference_variance=variance,
    )
    assert dict(proposal.proposed_thresholds) == proposed
    assert dict(proposal.reference_variance) == variance
    assert proposal.proposed_thresholds is not proposal.reference_variance
    proposed["max_abs_error"] = 999.0
    variance["max_abs_error"] = 999.0
    assert proposal.proposed_thresholds["max_abs_error"] == 0.05
    assert proposal.reference_variance["max_abs_error"] == 0.0002
    payload = proposal.to_dict()
    assert payload == {
        "case_id": "seed17",
        "proposed_thresholds": {"max_abs_error": 0.05, "normalized_l2_error": 0.01},
        "reference_variance": {"max_abs_error": 0.0002, "normalized_l2_error": 0.0},
        "epsilon": NORMALIZED_L2_EPSILON,
        "epsilon_version": NORMALIZED_L2_EPSILON_VERSION,
    }
    assert json.loads(json.dumps(payload, allow_nan=False)) == payload
    with pytest.raises(TypeError):
        proposal.proposed_thresholds["max_abs_error"] = 1.0


def test_invalid_threshold_proposals_are_rejected():
    valid = {"max_abs_error": 0.1}
    with pytest.raises(FixtureComparisonError, match="case_id"):
        ThresholdProposal(
            case_id="",
            proposed_thresholds=valid,
            reference_variance=valid,
        )
    with pytest.raises(FixtureComparisonError, match="mapping"):
        ThresholdProposal(
            case_id="seed17",
            proposed_thresholds=[],
            reference_variance=valid,
        )
    with pytest.raises(FixtureComparisonError, match="non-negative"):
        ThresholdProposal(
            case_id="seed17",
            proposed_thresholds={"max_abs_error": -0.1},
            reference_variance=valid,
        )
    with pytest.raises(FixtureComparisonError, match="non-negative"):
        ThresholdProposal(
            case_id="seed17",
            proposed_thresholds=valid,
            reference_variance={"max_abs_error": float("nan")},
        )
    with pytest.raises(FixtureComparisonError, match="key"):
        ThresholdProposal(
            case_id="seed17",
            proposed_thresholds={"": 0.1},
            reference_variance=valid,
        )
    with pytest.raises(FixtureComparisonError, match="epsilon"):
        ThresholdProposal(
            case_id="seed17",
            proposed_thresholds=valid,
            reference_variance=valid,
            epsilon=-1.0,
        )
    with pytest.raises(FixtureComparisonError, match="epsilon_version"):
        ThresholdProposal(
            case_id="seed17",
            proposed_thresholds=valid,
            reference_variance=valid,
            epsilon_version="",
        )
