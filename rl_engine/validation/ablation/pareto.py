# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Deterministic Pareto cost-quality report derived from an ablation matrix report.

The Pareto report is a pure function of the sealed ``AblationReport``: every
matrix row is kept in matrix order, rows without usable cost or quality evidence
carry an honest ``excluded_reason`` instead of being dropped, and both artifacts
(JSON and markdown) are byte-deterministic with no timestamps or hostnames.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Mapping, Optional

from rl_engine.validation.ablation.report import AblationReport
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
    "pareto_optimal",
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
    pareto_optimal: Optional[bool] = None
    excluded_reason: Optional[str] = None
    mismatch_rate: Optional[float] = None
    logp_abs_p99: Optional[float] = None
    clip_rate: Optional[float] = None
    tis_trunc_rate: Optional[float] = None
    schema_version: str = PARETO_REPORT_SCHEMA_VERSION

    def __post_init__(self) -> None:
        object.__setattr__(self, "present", bool(self.present))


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
        native_cost_total = _extract_cost(native_row.cost)[2]
        native_quality = _clean_non_negative_number(getattr(native_row, quality_metric, None))

    rows: list[ParetoRow] = []
    for matrix_row in report.rows:
        rollout_ms, training_ms, total_ms = _extract_cost(matrix_row.cost)
        quality_value = _clean_non_negative_number(getattr(matrix_row, quality_metric, None))
        if not matrix_row.present:
            excluded_reason: Optional[str] = EXCLUDED_ROW_MISSING
        elif total_ms is None:
            excluded_reason = EXCLUDED_COST_MISSING
        elif quality_value is None:
            excluded_reason = EXCLUDED_QUALITY_MISSING
        else:
            excluded_reason = None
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
                excluded_reason=excluded_reason,
                mismatch_rate=_clean_non_negative_number(matrix_row.mismatch_rate),
                logp_abs_p99=_clean_non_negative_number(matrix_row.logp_abs_p99),
                clip_rate=_clean_non_negative_number(matrix_row.clip_rate),
                tis_trunc_rate=_clean_non_negative_number(matrix_row.tis_trunc_rate),
            )
        )

    participants: dict[int, tuple[float, float]] = {}
    for index, row in enumerate(rows):
        if row.present and row.cost_total_ms is not None and row.quality_value is not None:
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
        f" | {_format_optional_bool(row.pareto_optimal)}"
        f" | {_format_optional_text(row.excluded_reason)} |"
    )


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
