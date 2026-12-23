# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Deterministic Pareto cost-quality report derived from an ablation matrix report.

The Pareto report is a pure function of the sealed ``AblationReport``: every
matrix row is kept in matrix order, rows without usable cost/quality evidence or
with invalid/unverified provenance carry an honest ``excluded_reason`` instead of
being dropped, and both artifacts (JSON and markdown) are byte-deterministic with
no timestamps or hostnames.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Mapping, Optional

from rl_engine.validation.ablation.report import (
    VALID_COMPARISON_STATUSES,
    AblationReport,
    CaseReportRow,
)
from rl_engine.validation.cross_config.schema import SerializableModel

__all__ = [
    "DEFAULT_COST_METRIC",
    "DEFAULT_QUALITY_METRIC",
    "PARETO_REPORT_JSON_FILENAME",
    "PARETO_REPORT_MARKDOWN_FILENAME",
    "PARETO_REPORT_SCHEMA_VERSION",
    "QUALITY_METRICS",
    "ParetoReport",
    "ParetoRow",
    "build_pareto_report",
    "render_pareto_markdown",
    "write_pareto_report",
]

PARETO_REPORT_SCHEMA_VERSION = "ablation.pareto.v1"
PARETO_REPORT_JSON_FILENAME = "pareto_report.json"
PARETO_REPORT_MARKDOWN_FILENAME = "pareto_report.md"

DEFAULT_QUALITY_METRIC = "mismatch_rate"
DEFAULT_COST_METRIC = "total_ms"

QUALITY_METRICS = ("mismatch_rate", "logp_abs_p99", "clip_rate", "tis_trunc_rate")

EXCLUDED_ROW_MISSING = "row_missing"
EXCLUDED_INVALID_METRICS = "invalid_metrics"
EXCLUDED_FAILED_STATUS = "failed_status"
EXCLUDED_FAILURE_REASON = "failure_reason"
EXCLUDED_SELECTION_MISMATCH = "selection_mismatch"
EXCLUDED_READBACK_INVALID = "readback_invalid"
EXCLUDED_UNVERIFIED_STRICT = "unverified_strict"
EXCLUDED_FALLBACK_DETECTED = "fallback_detected"
EXCLUDED_SYNTHETIC_MODEL = "synthetic_model"
EXCLUDED_COST_MISSING = "cost_missing"
EXCLUDED_QUALITY_MISSING = "quality_missing"

_PARETO_COLUMNS = (
    "case_id",
    "category",
    "present",
    "rollout_ms",
    "training_ms",
    "total_ms",
    "quality_value",
    "mismatch_rate",
    "logp_abs_p99",
    "clip_rate",
    "tis_trunc_rate",
    "cost_vs_native",
    "quality_vs_native",
    "pareto_eligible",
    "pareto_optimal",
    "status",
    "flags",
    "failure_reason",
    "excluded_reason",
)


@dataclass(frozen=True)
class ParetoRow(SerializableModel):
    """One configuration's cost/quality standing, in matrix order, honestly marked."""

    case_id: str
    category: str
    present: bool
    cost_rollout_ms: Optional[float]
    cost_training_ms: Optional[float]
    cost_total_ms: Optional[float]
    quality_metric: str
    quality_value: Optional[float]
    cost_vs_native: Optional[float] = None
    quality_vs_native: Optional[float] = None
    pareto_eligible: bool = True
    pareto_optimal: Optional[bool] = None
    excluded_reason: Optional[str] = None
    invalid_metrics: bool = False
    selection_match: Optional[bool] = None
    readback_valid: Optional[bool] = None
    unverified_strict: bool = False
    fallback_detected: bool = False
    failure_reason: Optional[str] = None
    status: str = ""
    mismatch_rate: Optional[float] = None
    logp_abs_p99: Optional[float] = None
    clip_rate: Optional[float] = None
    tis_trunc_rate: Optional[float] = None
    schema_version: str = PARETO_REPORT_SCHEMA_VERSION
    synthetic_model: bool = False
    group_readback_degraded: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "present", bool(self.present))
        object.__setattr__(self, "pareto_eligible", bool(self.pareto_eligible))
        object.__setattr__(self, "invalid_metrics", bool(self.invalid_metrics))
        object.__setattr__(self, "unverified_strict", bool(self.unverified_strict))
        object.__setattr__(self, "fallback_detected", bool(self.fallback_detected))
        object.__setattr__(self, "synthetic_model", bool(self.synthetic_model))
        object.__setattr__(self, "group_readback_degraded", bool(self.group_readback_degraded))


@dataclass(frozen=True)
class ParetoReport(SerializableModel):
    """The whole matrix as a deterministic Pareto frontier over cost and error."""

    experiment_id: str
    quality_metric: str
    cost_metric: str = DEFAULT_COST_METRIC
    rows: tuple[ParetoRow, ...] = ()
    schema_version: str = PARETO_REPORT_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.quality_metric not in QUALITY_METRICS:
            raise ValueError(
                f"unknown quality_metric {self.quality_metric!r};"
                f" expected one of {list(QUALITY_METRICS)}"
            )
        object.__setattr__(self, "rows", tuple(self.rows))


def build_pareto_report(
    report: AblationReport,
    *,
    quality_metric: str = DEFAULT_QUALITY_METRIC,
) -> ParetoReport:
    """Build the Pareto frontier view of a matrix report, keeping every row."""

    if quality_metric not in QUALITY_METRICS:
        raise ValueError(
            f"unknown quality_metric {quality_metric!r};"
            f" expected one of {list(QUALITY_METRICS)}"
        )

    native_row = report.native_row
    native_cost_total: Optional[float] = None
    native_quality: Optional[float] = None
    if native_row is not None:
        cand_cost_total = _extract_cost(native_row.cost)[2]
        cand_quality = _clean_non_negative_number(getattr(native_row, quality_metric, None))
        if not _exclusion_reasons(native_row, cand_cost_total, cand_quality):
            native_cost_total = cand_cost_total
            native_quality = cand_quality

    rows: list[ParetoRow] = []
    for matrix_row in report.rows:
        rollout_ms, training_ms, total_ms = _extract_cost(matrix_row.cost)
        quality_value = _clean_non_negative_number(getattr(matrix_row, quality_metric, None))
        exclusion_reasons = _exclusion_reasons(matrix_row, total_ms, quality_value)
        rows.append(
            ParetoRow(
                case_id=matrix_row.case_id,
                category=matrix_row.category,
                present=bool(matrix_row.present),
                cost_rollout_ms=rollout_ms,
                cost_training_ms=training_ms,
                cost_total_ms=total_ms,
                quality_metric=quality_metric,
                quality_value=quality_value,
                cost_vs_native=_ratio(total_ms, native_cost_total),
                quality_vs_native=_ratio(quality_value, native_quality),
                pareto_eligible=not exclusion_reasons,
                excluded_reason=",".join(exclusion_reasons) if exclusion_reasons else None,
                invalid_metrics=bool(matrix_row.invalid_metrics),
                selection_match=matrix_row.selection_match,
                readback_valid=matrix_row.readback_valid,
                unverified_strict=bool(matrix_row.unverified_strict),
                fallback_detected=bool(matrix_row.fallback_detected),
                synthetic_model=bool(matrix_row.synthetic_model),
                group_readback_degraded=bool(matrix_row.group_readback_degraded),
                failure_reason=matrix_row.failure_reason,
                status=str(matrix_row.status),
                mismatch_rate=_clean_non_negative_number(matrix_row.mismatch_rate),
                logp_abs_p99=_clean_non_negative_number(matrix_row.logp_abs_p99),
                clip_rate=_clean_non_negative_number(matrix_row.clip_rate),
                tis_trunc_rate=_clean_non_negative_number(matrix_row.tis_trunc_rate),
            )
        )

    participants: dict[int, tuple[float, float]] = {}
    for index, row in enumerate(rows):
        if row.pareto_eligible and row.cost_total_ms is not None and row.quality_value is not None:
            participants[index] = (row.cost_total_ms, row.quality_value)
    optimal = {
        index
        for index, (cost, quality) in participants.items()
        if not _is_dominated(index, cost, quality, participants)
    }
    resolved = tuple(
        replace(
            row,
            pareto_optimal=(index in optimal) if index in participants else None,
        )
        for index, row in enumerate(rows)
    )
    return ParetoReport(
        experiment_id=report.experiment_id,
        quality_metric=quality_metric,
        rows=resolved,
    )


def render_pareto_markdown(report: ParetoReport) -> str:
    """Render the Pareto table as byte-deterministic markdown."""
    lines = [
        f"# Pareto cost-quality report: {_escape_markdown_cell(report.experiment_id)}",
        "",
        f"Schema: `{report.schema_version}`;"
        f" quality metric: `{report.quality_metric}`; cost metric: `{report.cost_metric}`",
        "",
        "| " + " | ".join(_PARETO_COLUMNS) + " |",
        "| " + " | ".join(["---"] * len(_PARETO_COLUMNS)) + " |",
    ]
    for row in report.rows:
        lines.append(_pareto_row_line(row))
    lines.append("")
    return "\n".join(lines)


def write_pareto_report(report: ParetoReport, output_dir: str | Path) -> dict[str, Path]:
    """Write `pareto_report.json` and `pareto_report.md` deterministically."""

    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    json_path = directory / PARETO_REPORT_JSON_FILENAME
    markdown_path = directory / PARETO_REPORT_MARKDOWN_FILENAME
    json_path.write_text(
        json.dumps(report.to_dict(), indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    markdown_path.write_text(render_pareto_markdown(report), encoding="utf-8")
    return {"json": json_path, "markdown": markdown_path}


def _exclusion_reasons(
    matrix_row: CaseReportRow,
    total_ms: Optional[float],
    quality_value: Optional[float],
) -> tuple[str, ...]:
    """Return deterministic reasons why a matrix row may not enter the frontier."""
    if not matrix_row.present:
        return (EXCLUDED_ROW_MISSING,)
    reasons: list[str] = []
    if matrix_row.invalid_metrics:
        reasons.append(EXCLUDED_INVALID_METRICS)
    if matrix_row.status not in VALID_COMPARISON_STATUSES:
        reasons.append(EXCLUDED_FAILED_STATUS)
    if matrix_row.failure_reason:
        reasons.append(EXCLUDED_FAILURE_REASON)
    if matrix_row.selection_match is False:
        reasons.append(EXCLUDED_SELECTION_MISMATCH)
    if matrix_row.readback_valid is False:
        reasons.append(EXCLUDED_READBACK_INVALID)
    if matrix_row.unverified_strict:
        reasons.append(EXCLUDED_UNVERIFIED_STRICT)
    if matrix_row.fallback_detected:
        reasons.append(EXCLUDED_FALLBACK_DETECTED)
    if matrix_row.synthetic_model:
        reasons.append(EXCLUDED_SYNTHETIC_MODEL)
    if total_ms is None:
        reasons.append(EXCLUDED_COST_MISSING)
    elif quality_value is None:
        reasons.append(EXCLUDED_QUALITY_MISSING)
    return tuple(reasons)


def _is_dominated(
    index: int,
    cost: float,
    quality: float,
    participants: Mapping[int, tuple[float, float]],
) -> bool:
    """True when another participant weakly beats this point on both minimized axes."""
    for other_index, (other_cost, other_quality) in participants.items():
        if other_index == index:
            continue
        if (
            other_cost <= cost
            and other_quality <= quality
            and (other_cost < cost or other_quality < quality)
        ):
            return True
    return False


def _pareto_row_line(row: ParetoRow) -> str:
    return (
        f"| {_escape_markdown_cell(row.case_id)}"
        f" | {_escape_markdown_cell(row.category)}"
        f" | {_format_bool(row.present)}"
        f" | {_format_float(row.cost_rollout_ms)}"
        f" | {_format_float(row.cost_training_ms)}"
        f" | {_format_float(row.cost_total_ms)}"
        f" | {_format_float(row.quality_value)}"
        f" | {_format_float(row.mismatch_rate)}"
        f" | {_format_float(row.logp_abs_p99)}"
        f" | {_format_float(row.clip_rate)}"
        f" | {_format_float(row.tis_trunc_rate)}"
        f" | {_format_float(row.cost_vs_native)}"
        f" | {_format_float(row.quality_vs_native)}"
        f" | {_format_bool(row.pareto_eligible)}"
        f" | {_format_optional_bool(row.pareto_optimal)}"
        f" | {_format_optional_text(row.status or None)}"
        f" | {_format_validity_flags(row)}"
        f" | {_format_optional_text(row.failure_reason)}"
        f" | {_format_optional_text(row.excluded_reason)} |"
    )


def _format_validity_flags(row: ParetoRow) -> str:
    if not row.present:
        return "[MISSING]"
    tags: list[str] = []
    if row.invalid_metrics:
        tags.append("[INVALID-METRICS]")
    if row.unverified_strict:
        tags.append("[UNVERIFIED-STRICT]")
    if row.readback_valid is False:
        tags.append("[READBACK-INVALID]")
    if row.selection_match is False:
        tags.append("[SELECTION-MISMATCH]")
    if row.fallback_detected:
        tags.append("[FALLBACK]")
    if row.status not in VALID_COMPARISON_STATUSES:
        tags.append("[FAILED-STATUS]")
    if row.failure_reason:
        tags.append("[FAILURE]")
    if row.synthetic_model:
        tags.append("[SYNTHETIC]")
    if row.group_readback_degraded:
        tags.append("[READBACK-DEGRADED]")
    return " ".join(tags) if tags else "-"


def _format_bool(value: bool) -> str:
    return "yes" if value else "no"


def _format_optional_bool(value: Optional[bool]) -> str:
    return "-" if value is None else ("yes" if value else "no")


def _format_optional_text(value: Optional[str]) -> str:
    return "-" if value is None else _escape_markdown_cell(value)


def _format_float(value: Optional[float]) -> str:
    return f"{value:.3e}" if value is not None else "-"


def _escape_markdown_cell(value: str) -> str:
    """Keep a markdown table cell on one line without breaking the column layout."""
    return value.replace("|", "\\|").replace("\r", " ").replace("\n", " ")


def _extract_cost(
    cost: Optional[Mapping[str, Any]],
) -> tuple[Optional[float], Optional[float], Optional[float]]:
    rollout_ms: Optional[float] = None
    training_ms: Optional[float] = None
    if isinstance(cost, Mapping):
        rollout_ms = _clean_non_negative_number(cost.get("rollout_ms"))
        training_ms = _clean_non_negative_number(cost.get("training_ms"))
    if rollout_ms is None or training_ms is None:
        return rollout_ms, training_ms, None
    return rollout_ms, training_ms, rollout_ms + training_ms


def _clean_non_negative_number(value: Any) -> Optional[float]:
    number = _clean_finite_number(value)
    if number is None or number < 0.0:
        return None
    return number


def _clean_finite_number(value: Any) -> Optional[float]:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    result = float(value)
    return result if math.isfinite(result) else None


def _ratio(value: Optional[float], reference: Optional[float]) -> Optional[float]:
    if value is None or reference is None or reference <= 0.0:
        return None
    return value / reference
