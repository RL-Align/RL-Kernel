# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""CPU fixture tensor comparisons for Kandinsky 6.0 reference validation."""

from __future__ import annotations

import math
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Mapping, Sequence

import torch

COMPARISON_SCHEMA_VERSION = "kandinsky6-fixture-comparison-v1"
NORMALIZED_L2_EPSILON = 1e-12
NORMALIZED_L2_EPSILON_VERSION = "kandinsky6-normalized-l2-v1"
METRIC_NAMES = (
    "max_abs_error",
    "max_relative_error",
    "normalized_l2_error",
)


class FixtureComparisonError(ValueError):
    """Raised when a fixture tensor comparison is malformed."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise FixtureComparisonError(message)


def _require_label(value: Any, name: str) -> str:
    _require(isinstance(value, str) and bool(value), f"{name} must be a non-empty string")
    return value


def _require_positive_number(value: Any, name: str) -> float:
    _require(
        isinstance(value, (int, float)) and not isinstance(value, bool),
        f"{name} must be a finite positive number, got {value!r}",
    )
    try:
        normalized = float(value)
    except (OverflowError, ValueError) as exc:
        raise FixtureComparisonError(
            f"{name} must be a finite positive number, got {value!r}"
        ) from exc
    _require(
        math.isfinite(normalized) and normalized > 0.0,
        f"{name} must be a finite positive number, got {value!r}",
    )
    return normalized


def _require_nonnegative_number(value: Any, name: str) -> float:
    _require(
        isinstance(value, (int, float)) and not isinstance(value, bool),
        f"{name} must be a finite non-negative number, got {value!r}",
    )
    try:
        normalized = float(value)
    except (OverflowError, ValueError) as exc:
        raise FixtureComparisonError(
            f"{name} must be a finite non-negative number, got {value!r}"
        ) from exc
    _require(
        math.isfinite(normalized) and normalized >= 0.0,
        f"{name} must be a finite non-negative number, got {value!r}",
    )
    return normalized


def _validate_tensor(tensor: Any, name: str) -> torch.Tensor:
    _require(isinstance(tensor, torch.Tensor), f"{name} must be a torch.Tensor")
    _require(
        tensor.device.type == "cpu",
        f"{name} must be a CPU tensor, got device {tensor.device}",
    )
    _require(not tensor.is_complex(), f"{name} must be a real-valued tensor")
    _require(
        tensor.is_floating_point(),
        f"{name} must be a floating-point tensor, got {tensor.dtype}",
    )
    _require(
        tensor.layout == torch.strided,
        f"{name} must have a strided tensor layout, got {tensor.layout}",
    )
    _require(tensor.numel() > 0, f"{name} must not be empty")
    return tensor


def _validate_epsilon(epsilon: Any, epsilon_version: Any) -> tuple[float, str]:
    normalized_epsilon = _require_positive_number(epsilon, "epsilon")
    version = _require_label(epsilon_version, "epsilon_version")
    if normalized_epsilon == NORMALIZED_L2_EPSILON:
        _require(
            version == NORMALIZED_L2_EPSILON_VERSION,
            f"epsilon {normalized_epsilon!r} requires epsilon_version "
            f"{NORMALIZED_L2_EPSILON_VERSION!r}",
        )
    else:
        _require(
            version != NORMALIZED_L2_EPSILON_VERSION,
            "custom epsilon requires a new epsilon_version",
        )
    return normalized_epsilon, version


def _dtype_name(dtype: torch.dtype) -> str:
    return str(dtype).replace("torch.", "")


def _normalize_dtype_operand(value: Any, name: str) -> str:
    if isinstance(value, torch.dtype):
        return _dtype_name(value)
    return _require_label(value, name)


def _validate_expected_dtype_pair(
    expected_dtype_pair: Any,
) -> tuple[str, str] | None:
    if expected_dtype_pair is None:
        return None
    _require(
        isinstance(expected_dtype_pair, (tuple, list)) and len(expected_dtype_pair) == 2,
        "expected_dtype_pair must be a (candidate_dtype, reference_dtype) pair or None",
    )
    return (
        _normalize_dtype_operand(expected_dtype_pair[0], "expected_dtype_pair candidate"),
        _normalize_dtype_operand(expected_dtype_pair[1], "expected_dtype_pair reference"),
    )


def _finite_or_none(value: float) -> float | None:
    return value if math.isfinite(value) else None


def _coordinate(flat_index: int, shape: tuple[int, ...]) -> tuple[int, ...]:
    coordinates = []
    remainder = flat_index
    for dim in reversed(shape):
        coordinates.append(remainder % dim)
        remainder //= dim
    return tuple(reversed(coordinates))


@dataclass(frozen=True)
class ComparisonLimits:
    """Plain-data proposed limits for one fixture tensor comparison."""

    max_abs_error: float | None = None
    max_relative_error: float | None = None
    normalized_l2_error: float | None = None

    def __post_init__(self) -> None:
        for field_name in METRIC_NAMES:
            value = getattr(self, field_name)
            if value is not None:
                object.__setattr__(
                    self,
                    field_name,
                    _require_nonnegative_number(value, field_name),
                )

    def to_dict(self) -> dict[str, float | None]:
        return {field_name: getattr(self, field_name) for field_name in METRIC_NAMES}


@dataclass(frozen=True)
class FirstMismatch:
    """First differing element, tagged with its fixture stream and boundary."""

    name: str
    stream: str
    boundary: str
    flat_index: int
    coordinate: tuple[int, ...] | None
    candidate_value: float | None
    reference_value: float | None
    abs_error: float | None
    reason: str
    candidate_shape: tuple[int, ...] | None = None
    reference_shape: tuple[int, ...] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "stream": self.stream,
            "boundary": self.boundary,
            "flat_index": self.flat_index,
            "coordinate": None if self.coordinate is None else list(self.coordinate),
            "candidate_value": self.candidate_value,
            "reference_value": self.reference_value,
            "abs_error": self.abs_error,
            "reason": self.reason,
            "candidate_shape": (
                None if self.candidate_shape is None else list(self.candidate_shape)
            ),
            "reference_shape": (
                None if self.reference_shape is None else list(self.reference_shape)
            ),
        }


@dataclass(frozen=True)
class TensorComparison:
    """Metrics, finite counts and first mismatch for one tensor pair."""

    name: str
    stream: str
    boundary: str
    schema_version: str
    candidate_dtype: str
    reference_dtype: str
    dtype_matches: bool
    candidate_shape: tuple[int, ...]
    reference_shape: tuple[int, ...]
    candidate_numel: int
    reference_numel: int
    candidate_finite_count: int
    reference_finite_count: int
    all_finite: bool
    max_abs_error: float | None
    max_relative_error: float | None
    normalized_l2_error: float | None
    normalized_l2_denominator: float | None
    epsilon: float
    epsilon_version: str
    first_mismatch: FirstMismatch | None
    limits: ComparisonLimits | None
    violated_limits: tuple[str, ...]
    failure_reason: str | None
    passed: bool | None

    @property
    def relative_l2_error(self) -> float | None:
        """The section-3 relative L2 metric with max(||reference||_2, epsilon) denominator."""
        return self.normalized_l2_error

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "stream": self.stream,
            "boundary": self.boundary,
            "schema_version": self.schema_version,
            "candidate_dtype": self.candidate_dtype,
            "reference_dtype": self.reference_dtype,
            "dtype_matches": self.dtype_matches,
            "candidate_shape": list(self.candidate_shape),
            "reference_shape": list(self.reference_shape),
            "candidate_numel": self.candidate_numel,
            "reference_numel": self.reference_numel,
            "candidate_finite_count": self.candidate_finite_count,
            "reference_finite_count": self.reference_finite_count,
            "all_finite": self.all_finite,
            "max_abs_error": self.max_abs_error,
            "max_relative_error": self.max_relative_error,
            "normalized_l2_error": self.normalized_l2_error,
            "normalized_l2_denominator": self.normalized_l2_denominator,
            "epsilon": self.epsilon,
            "epsilon_version": self.epsilon_version,
            "first_mismatch": (
                None if self.first_mismatch is None else self.first_mismatch.to_dict()
            ),
            "limits": None if self.limits is None else self.limits.to_dict(),
            "violated_limits": list(self.violated_limits),
            "failure_reason": self.failure_reason,
            "passed": self.passed,
        }


@dataclass(frozen=True, eq=False)
class FixtureTensorPair:
    """Named candidate/reference pair with stream and boundary metadata."""

    name: str
    stream: str
    boundary: str
    candidate: torch.Tensor
    reference: torch.Tensor
    limits: ComparisonLimits | None = None


@dataclass(frozen=True)
class FixtureComparisonReport:
    """Comparison report over an ordered fixture tensor list."""

    comparisons: tuple[TensorComparison, ...]
    passed: bool | None
    first_mismatch: FirstMismatch | None
    schema_version: str = COMPARISON_SCHEMA_VERSION

    def _first_mismatch_by(
        self,
        attribute: str,
    ) -> Mapping[str, FirstMismatch | None]:
        grouped: dict[str, FirstMismatch | None] = {}
        for comparison in self.comparisons:
            key = getattr(comparison, attribute)
            if key not in grouped:
                grouped[key] = comparison.first_mismatch
            elif grouped[key] is None and comparison.first_mismatch is not None:
                grouped[key] = comparison.first_mismatch
        return MappingProxyType(grouped)

    @property
    def first_mismatch_by_stream(self) -> Mapping[str, FirstMismatch | None]:
        return self._first_mismatch_by("stream")

    @property
    def first_mismatch_by_boundary(self) -> Mapping[str, FirstMismatch | None]:
        return self._first_mismatch_by("boundary")

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "passed": self.passed,
            "first_mismatch": (
                None if self.first_mismatch is None else self.first_mismatch.to_dict()
            ),
            "first_mismatch_by_stream": {
                key: None if value is None else value.to_dict()
                for key, value in self.first_mismatch_by_stream.items()
            },
            "first_mismatch_by_boundary": {
                key: None if value is None else value.to_dict()
                for key, value in self.first_mismatch_by_boundary.items()
            },
            "comparisons": [comparison.to_dict() for comparison in self.comparisons],
        }


@dataclass(frozen=True)
class ThresholdProposal:
    """Plain-data proposal keeping limits separate from measured variance."""

    case_id: str
    proposed_thresholds: Mapping[str, float]
    reference_variance: Mapping[str, float]
    epsilon: float = NORMALIZED_L2_EPSILON
    epsilon_version: str = NORMALIZED_L2_EPSILON_VERSION

    def __post_init__(self) -> None:
        _require_label(self.case_id, "case_id")
        epsilon, epsilon_version = _validate_epsilon(self.epsilon, self.epsilon_version)
        object.__setattr__(self, "epsilon", epsilon)
        object.__setattr__(self, "epsilon_version", epsilon_version)
        for field_name in ("proposed_thresholds", "reference_variance"):
            mapping = getattr(self, field_name)
            _require(
                isinstance(mapping, Mapping),
                f"{field_name} must be a mapping",
            )
            normalized: dict[str, float] = {}
            for key, value in mapping.items():
                _require_label(key, f"{field_name} key")
                _require(
                    key in METRIC_NAMES,
                    f"{field_name} has unsupported metric {key!r}",
                )
                normalized[key] = _require_nonnegative_number(value, f"{field_name}[{key!r}]")
            object.__setattr__(self, field_name, MappingProxyType(normalized))

    def to_dict(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "proposed_thresholds": dict(self.proposed_thresholds),
            "reference_variance": dict(self.reference_variance),
            "epsilon": self.epsilon,
            "epsilon_version": self.epsilon_version,
        }


def _first_mismatch(
    candidate: torch.Tensor,
    *,
    candidate_fp64: torch.Tensor,
    reference_fp64: torch.Tensor,
    stream: str,
    boundary: str,
    name: str,
) -> FirstMismatch | None:
    nonfinite = ~(torch.isfinite(candidate_fp64) & torch.isfinite(reference_fp64))
    different = (candidate_fp64 != reference_fp64) | nonfinite
    if not bool(different.any().item()):
        return None
    flat_index = int(torch.nonzero(different.reshape(-1), as_tuple=False)[0].item())
    raw_candidate = float(candidate_fp64.reshape(-1)[flat_index].item())
    raw_reference = float(reference_fp64.reshape(-1)[flat_index].item())
    if bool(nonfinite.reshape(-1)[flat_index].item()):
        reason = "nonfinite"
        candidate_value = raw_candidate if math.isfinite(raw_candidate) else None
        reference_value = raw_reference if math.isfinite(raw_reference) else None
        abs_error = None
    else:
        reason = "value_mismatch"
        candidate_value = raw_candidate
        reference_value = raw_reference
        difference = raw_candidate - raw_reference
        abs_error = abs(difference) if math.isfinite(difference) else None
    return FirstMismatch(
        name=name,
        stream=stream,
        boundary=boundary,
        flat_index=flat_index,
        coordinate=_coordinate(flat_index, tuple(candidate.shape)),
        candidate_value=candidate_value,
        reference_value=reference_value,
        abs_error=abs_error,
        reason=reason,
    )


def compare_tensors(
    candidate: torch.Tensor,
    reference: torch.Tensor,
    *,
    stream: str,
    boundary: str,
    name: str = "tensor",
    limits: ComparisonLimits | None = None,
    expected_dtype_pair: tuple[str | torch.dtype, str | torch.dtype] | None = None,
    epsilon: float = NORMALIZED_L2_EPSILON,
    epsilon_version: str = NORMALIZED_L2_EPSILON_VERSION,
) -> TensorComparison:
    """Compare two CPU tensors with absolute, relative and normalized L2 metrics."""
    candidate = _validate_tensor(candidate, "candidate")
    reference = _validate_tensor(reference, "reference")
    stream = _require_label(stream, "stream")
    boundary = _require_label(boundary, "boundary")
    name = _require_label(name, "name")
    epsilon, epsilon_version = _validate_epsilon(epsilon, epsilon_version)
    if limits is not None:
        _require(
            isinstance(limits, ComparisonLimits),
            "limits must be a ComparisonLimits instance",
        )
    dtype_pair = _validate_expected_dtype_pair(expected_dtype_pair)

    candidate_dtype = _dtype_name(candidate.dtype)
    reference_dtype = _dtype_name(reference.dtype)
    dtype_matches = candidate.dtype == reference.dtype
    dtype_ok = (
        dtype_matches if dtype_pair is None else (candidate_dtype, reference_dtype) == dtype_pair
    )
    candidate_shape = tuple(int(dim) for dim in candidate.shape)
    reference_shape = tuple(int(dim) for dim in reference.shape)
    candidate_numel = int(candidate.numel())
    reference_numel = int(reference.numel())
    candidate_finite_count = int(torch.isfinite(candidate).sum().item())
    reference_finite_count = int(torch.isfinite(reference).sum().item())
    all_finite = (
        candidate_finite_count == candidate_numel and reference_finite_count == reference_numel
    )

    if candidate_shape != reference_shape:
        return TensorComparison(
            name=name,
            stream=stream,
            boundary=boundary,
            schema_version=COMPARISON_SCHEMA_VERSION,
            candidate_dtype=candidate_dtype,
            reference_dtype=reference_dtype,
            dtype_matches=dtype_matches,
            candidate_shape=candidate_shape,
            reference_shape=reference_shape,
            candidate_numel=candidate_numel,
            reference_numel=reference_numel,
            candidate_finite_count=candidate_finite_count,
            reference_finite_count=reference_finite_count,
            all_finite=all_finite,
            max_abs_error=None,
            max_relative_error=None,
            normalized_l2_error=None,
            normalized_l2_denominator=None,
            epsilon=epsilon,
            epsilon_version=epsilon_version,
            first_mismatch=FirstMismatch(
                name=name,
                stream=stream,
                boundary=boundary,
                flat_index=0,
                coordinate=None,
                candidate_value=None,
                reference_value=None,
                abs_error=None,
                reason="shape_mismatch",
                candidate_shape=candidate_shape,
                reference_shape=reference_shape,
            ),
            limits=limits,
            violated_limits=(),
            failure_reason="shape_mismatch",
            passed=False,
        )

    candidate_fp64 = candidate.to(torch.float64)
    reference_fp64 = reference.to(torch.float64)
    first_mismatch = _first_mismatch(
        candidate,
        candidate_fp64=candidate_fp64,
        reference_fp64=reference_fp64,
        stream=stream,
        boundary=boundary,
        name=name,
    )

    if not all_finite:
        return TensorComparison(
            name=name,
            stream=stream,
            boundary=boundary,
            schema_version=COMPARISON_SCHEMA_VERSION,
            candidate_dtype=candidate_dtype,
            reference_dtype=reference_dtype,
            dtype_matches=dtype_matches,
            candidate_shape=candidate_shape,
            reference_shape=reference_shape,
            candidate_numel=candidate_numel,
            reference_numel=reference_numel,
            candidate_finite_count=candidate_finite_count,
            reference_finite_count=reference_finite_count,
            all_finite=False,
            max_abs_error=None,
            max_relative_error=None,
            normalized_l2_error=None,
            normalized_l2_denominator=None,
            epsilon=epsilon,
            epsilon_version=epsilon_version,
            first_mismatch=first_mismatch,
            limits=limits,
            violated_limits=(),
            failure_reason="nonfinite_values",
            passed=False,
        )

    normalized_l2_denominator: float | None
    if candidate_numel == 0:
        max_abs_raw = 0.0
        max_relative_raw = 0.0
        normalized_l2_raw = 0.0
        normalized_l2_denominator = epsilon
    else:
        difference = candidate_fp64 - reference_fp64
        if not bool(torch.isfinite(difference).all().item()):
            max_abs_raw = float("inf")
            max_relative_raw = float("inf")
            normalized_l2_raw = float("inf")
            normalized_l2_denominator = None
        else:
            abs_difference = difference.abs()
            max_abs_raw = float(abs_difference.max().item())
            max_relative_denominator = torch.clamp(reference_fp64.abs(), min=epsilon)
            max_relative_raw = float((abs_difference / max_relative_denominator).max().item())
            reference_scale = float(reference_fp64.abs().max().item())
            error_scale = float(abs_difference.max().item())
            if reference_scale == 0.0:
                reference_scaled_norm = 0.0
            else:
                reference_scaled_norm = float(
                    torch.linalg.vector_norm(reference_fp64.abs() / reference_scale).item()
                )
            if error_scale == 0.0:
                error_scaled_norm = 0.0
            else:
                error_scaled_norm = float(
                    torch.linalg.vector_norm(abs_difference / error_scale).item()
                )
            if reference_scale == 0.0:
                normalized_l2_denominator = epsilon
                normalized_l2_raw = (error_scale * error_scaled_norm) / epsilon
            else:
                reference_norm = reference_scale * reference_scaled_norm
                if math.isfinite(reference_norm) and reference_norm > epsilon:
                    normalized_l2_denominator = reference_norm
                    normalized_l2_raw = (error_scale / reference_scale) * (
                        error_scaled_norm / reference_scaled_norm
                    )
                elif math.isfinite(reference_norm):
                    normalized_l2_denominator = epsilon
                    normalized_l2_raw = (error_scale * error_scaled_norm) / epsilon
                else:
                    normalized_l2_denominator = None
                    normalized_l2_raw = (error_scale / reference_scale) * (
                        error_scaled_norm / reference_scaled_norm
                    )
    max_abs_error = _finite_or_none(max_abs_raw)
    max_relative_error = _finite_or_none(max_relative_raw)
    normalized_l2_error = _finite_or_none(normalized_l2_raw)
    metrics = {
        "max_abs_error": max_abs_error,
        "max_relative_error": max_relative_error,
        "normalized_l2_error": normalized_l2_error,
    }
    violated_limits: tuple[str, ...] = ()
    passed: bool | None
    if any(value is None for value in metrics.values()):
        passed = False
        failure_reason = "nonfinite_metrics"
    else:
        has_graded_limit = False
        if limits is not None:
            limit_values = limits.to_dict()
            has_graded_limit = any(value is not None for value in limit_values.values())
            violated_limits = tuple(
                metric_name
                for metric_name in METRIC_NAMES
                if limit_values[metric_name] is not None
                and metrics[metric_name] > limit_values[metric_name]
            )
        if not dtype_ok:
            passed = False
            failure_reason = "dtype_mismatch"
        elif not has_graded_limit:
            passed = None
            failure_reason = "no_limits"
        elif violated_limits:
            passed = False
            failure_reason = "limit_exceeded"
        else:
            passed = True
            failure_reason = None

    return TensorComparison(
        name=name,
        stream=stream,
        boundary=boundary,
        schema_version=COMPARISON_SCHEMA_VERSION,
        candidate_dtype=candidate_dtype,
        reference_dtype=reference_dtype,
        dtype_matches=dtype_matches,
        candidate_shape=candidate_shape,
        reference_shape=reference_shape,
        candidate_numel=candidate_numel,
        reference_numel=reference_numel,
        candidate_finite_count=candidate_finite_count,
        reference_finite_count=reference_finite_count,
        all_finite=True,
        max_abs_error=max_abs_error,
        max_relative_error=max_relative_error,
        normalized_l2_error=normalized_l2_error,
        normalized_l2_denominator=normalized_l2_denominator,
        epsilon=epsilon,
        epsilon_version=epsilon_version,
        first_mismatch=first_mismatch,
        limits=limits,
        violated_limits=violated_limits,
        failure_reason=failure_reason,
        passed=passed,
    )


def compare_fixture(
    pairs: Sequence[FixtureTensorPair],
    *,
    limits: ComparisonLimits | None = None,
    epsilon: float = NORMALIZED_L2_EPSILON,
    epsilon_version: str = NORMALIZED_L2_EPSILON_VERSION,
) -> FixtureComparisonReport:
    """Compare an ordered fixture list and preserve stream/boundary first mismatches."""
    _require(
        not isinstance(pairs, (str, bytes)) and isinstance(pairs, Sequence),
        "pairs must be a sequence of FixtureTensorPair",
    )
    _require(bool(pairs), "pairs must not be empty")
    comparisons: list[TensorComparison] = []
    for index, pair in enumerate(pairs):
        _require(
            isinstance(pair, FixtureTensorPair),
            f"pairs[{index}] must be a FixtureTensorPair",
        )
        pair_limits = pair.limits if pair.limits is not None else limits
        comparisons.append(
            compare_tensors(
                pair.candidate,
                pair.reference,
                stream=pair.stream,
                boundary=pair.boundary,
                name=pair.name,
                limits=pair_limits,
                epsilon=epsilon,
                epsilon_version=epsilon_version,
            )
        )
    first_mismatch = next(
        (comparison.first_mismatch for comparison in comparisons if comparison.first_mismatch),
        None,
    )
    if any(comparison.passed is False for comparison in comparisons):
        report_passed: bool | None = False
    elif any(comparison.passed is None for comparison in comparisons):
        report_passed = None
    else:
        report_passed = True
    return FixtureComparisonReport(
        comparisons=tuple(comparisons),
        passed=report_passed,
        first_mismatch=first_mismatch,
    )
