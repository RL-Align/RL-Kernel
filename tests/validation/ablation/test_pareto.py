# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""CPU coverage for the deterministic Pareto cost-quality report module."""

from __future__ import annotations

import json
import math
from typing import Any, Mapping, Optional

import pytest

from rl_engine.validation.ablation.pareto import (
    DEFAULT_QUALITY_METRIC,
    PARETO_REPORT_JSON_FILENAME,
    PARETO_REPORT_MARKDOWN_FILENAME,
    PARETO_REPORT_SCHEMA_VERSION,
    QUALITY_METRICS,
    ParetoReport,
    build_pareto_report,
    render_pareto_markdown,
    write_pareto_report,
)
from rl_engine.validation.ablation.report import AblationReport, CaseReportRow

_EXPERIMENT_ID = "pareto-exp"


def _row(
    case_id: str,
    category: str,
    *,
    present: bool = True,
    status: Optional[str] = None,
    cost: Optional[Mapping[str, Any]] = None,
    **metrics: Any,
) -> CaseReportRow:
    return CaseReportRow(
        case_id=case_id,
        category=category,
        units={},
        present=present,
        status=status if status is not None else ("pass" if present else "missing"),
        attempt_id="attempt-1" if present else "",
        active_token_count=4 if present else 0,
        mismatch_count=0,
        mismatch_bits=0 if present else None,
        fixed_threshold=None,
        cost=cost,
        **metrics,
    )


def _source(rows: tuple[CaseReportRow, ...]) -> AblationReport:
    return AblationReport(experiment_id=_EXPERIMENT_ID, rows=rows)


def _by_id(pareto_report: ParetoReport) -> dict[str, Any]:
    return {row.case_id: row for row in pareto_report.rows}


def _frontier_rows() -> tuple[CaseReportRow, ...]:
    """native (cheap, wrong), strict (pricey, perfect), mid/tie, dominated interior."""
    return (
        _row(
            "native",
            "native-baseline",
            cost={"rollout_ms": 5.0, "training_ms": 5.0},
            mismatch_rate=0.4,
        ),
        _row(
            "strict",
            "strict",
            cost={"rollout_ms": 40.0, "training_ms": 40.0},
            mismatch_rate=0.0,
        ),
        _row(
            "mid",
            "single-group",
            cost={"rollout_ms": 10.0, "training_ms": 10.0},
            mismatch_rate=0.1,
        ),
        _row(
            "mid-tie",
            "single-group",
            cost={"rollout_ms": 10.0, "training_ms": 10.0},
            mismatch_rate=0.1,
        ),
        _row(
            "interior",
            "single-group",
            cost={"rollout_ms": 15.0, "training_ms": 15.0},
            mismatch_rate=0.2,
        ),
    )


def _determinism_rows() -> tuple[CaseReportRow, ...]:
    return _frontier_rows() + (_row("absent", "single-group", present=False),)


def test_frontier_membership_and_exact_ties():
    pareto = build_pareto_report(_source(_frontier_rows()))

    assert pareto.experiment_id == _EXPERIMENT_ID
    assert pareto.quality_metric == DEFAULT_QUALITY_METRIC
    assert pareto.cost_metric == "total_ms"
    assert pareto.schema_version == PARETO_REPORT_SCHEMA_VERSION
    # Every row is kept in matrix order; dominated rows are never dropped.
    assert [row.case_id for row in pareto.rows] == [
        "native",
        "strict",
        "mid",
        "mid-tie",
        "interior",
    ]
    by_id = _by_id(pareto)
    assert by_id["native"].cost_rollout_ms == pytest.approx(5.0)
    assert by_id["native"].cost_training_ms == pytest.approx(5.0)
    assert by_id["native"].cost_total_ms == pytest.approx(10.0)
    assert by_id["native"].quality_value == pytest.approx(0.4)
    assert by_id["strict"].cost_total_ms == pytest.approx(80.0)
    assert by_id["mid"].cost_total_ms == pytest.approx(20.0)
    assert by_id["interior"].pareto_optimal is False
    for case_id in ("native", "strict", "mid", "mid-tie"):
        assert by_id[case_id].pareto_optimal is True
    assert all(row.excluded_reason is None for row in pareto.rows)
    assert all(row.quality_metric == DEFAULT_QUALITY_METRIC for row in pareto.rows)
    assert all(row.schema_version == PARETO_REPORT_SCHEMA_VERSION for row in pareto.rows)


def test_native_ratio_computation():
    pareto = build_pareto_report(_source(_frontier_rows()))
    by_id = _by_id(pareto)

    assert by_id["native"].cost_vs_native == pytest.approx(1.0)
    assert by_id["native"].quality_vs_native == pytest.approx(1.0)
    assert by_id["strict"].cost_vs_native == pytest.approx(8.0)
    assert by_id["strict"].quality_vs_native == pytest.approx(0.0)
    assert by_id["mid"].cost_vs_native == pytest.approx(2.0)
    assert by_id["mid"].quality_vs_native == pytest.approx(0.25)
    assert by_id["mid-tie"].cost_vs_native == pytest.approx(2.0)
    assert by_id["mid-tie"].quality_vs_native == pytest.approx(0.25)
    assert by_id["interior"].cost_vs_native == pytest.approx(3.0)
    assert by_id["interior"].quality_vs_native == pytest.approx(0.5)


def test_zero_denominators_yield_none_ratios():
    rows = (
        _row(
            "native",
            "native-baseline",
            cost={"rollout_ms": 0.0, "training_ms": 0.0},
            mismatch_rate=0.0,
        ),
        _row(
            "strict",
            "strict",
            cost={"rollout_ms": 40.0, "training_ms": 40.0},
            mismatch_rate=0.0,
        ),
        _row(
            "cheap",
            "single-group",
            cost={"rollout_ms": 2.5, "training_ms": 2.5},
            mismatch_rate=0.1,
        ),
    )
    pareto = build_pareto_report(_source(rows))
    by_id = _by_id(pareto)

    # Native error and native cost are exactly 0.0: the denominators are zero,
    # so no ratio may be reported for any row.
    assert all(row.quality_vs_native is None for row in pareto.rows)
    assert all(row.cost_vs_native is None for row in pareto.rows)
    # A zero-cost, zero-error native still participates and owns the frontier.
    assert by_id["native"].pareto_optimal is True
    assert by_id["native"].excluded_reason is None
    assert by_id["strict"].pareto_optimal is False
    assert by_id["cheap"].pareto_optimal is False


def test_ratios_require_a_finite_native_reference():
    rows = (
        _row(
            "native",
            "native-baseline",
            cost={"rollout_ms": 10.0, "training_ms": 10.0},
        ),
        _row(
            "mid",
            "single-group",
            cost={"rollout_ms": 10.0, "training_ms": 10.0},
            mismatch_rate=0.1,
        ),
    )
    pareto = build_pareto_report(_source(rows))
    native, mid = pareto.rows

    assert native.cost_vs_native is None
    assert native.quality_vs_native is None
    # The native row itself lacks quality evidence, so it is excluded honestly
    # and cannot act as the ratio reference for any row.
    assert native.excluded_reason == "quality_missing"
    assert native.pareto_eligible is False
    assert native.pareto_optimal is None
    assert mid.cost_vs_native is None
    assert mid.quality_vs_native is None
    assert mid.excluded_reason is None
    assert mid.pareto_optimal is True


@pytest.mark.parametrize(
    ("native_overrides", "expected_reason"),
    [
        ({"invalid_metrics": True}, "invalid_metrics"),
        ({"fallback_detected": True}, "fallback_detected"),
        ({"readback_valid": False}, "readback_invalid"),
        ({"synthetic_model": True}, "synthetic_model"),
        ({"failure_reason": "zero active tokens"}, "failure_reason"),
        ({"status": "invalid_identity"}, "failed_status"),
        ({"selection_match": False}, "selection_mismatch"),
        ({"unverified_strict": True}, "unverified_strict"),
        ({"cost": None}, "cost_missing"),
    ],
)
def test_disqualified_native_baseline_cannot_reference_ratios(native_overrides, expected_reason):
    native_kwargs: dict[str, Any] = {
        "cost": {"rollout_ms": 5.0, "training_ms": 5.0},
        "mismatch_rate": 0.4,
    }
    native_kwargs.update(native_overrides)
    rows = (
        _row("native", "native-baseline", **native_kwargs),
        _row(
            "strict",
            "strict",
            cost={"rollout_ms": 40.0, "training_ms": 40.0},
            mismatch_rate=0.0,
        ),
    )
    pareto = build_pareto_report(_source(rows))
    by_id = _by_id(pareto)

    native = by_id["native"]
    assert native.pareto_eligible is False
    assert native.pareto_optimal is None
    assert native.excluded_reason == expected_reason
    assert all(row.cost_vs_native is None for row in pareto.rows)
    assert all(row.quality_vs_native is None for row in pareto.rows)
    assert by_id["strict"].pareto_eligible is True
    assert by_id["strict"].pareto_optimal is True


def test_synthetic_model_rows_are_excluded_from_measured_frontier(tmp_path):
    rows = (
        _row(
            "native",
            "native-baseline",
            cost={"rollout_ms": 10.0, "training_ms": 10.0},
            mismatch_rate=0.2,
        ),
        _row(
            "synthetic-cheap",
            "single-group",
            cost={"rollout_ms": 1.0, "training_ms": 1.0},
            mismatch_rate=0.0,
            synthetic_model=True,
        ),
    )
    pareto = build_pareto_report(_source(rows))
    paths = write_pareto_report(pareto, tmp_path / "out")
    payload = json.loads(paths["json"].read_text(encoding="utf-8"))
    markdown = paths["markdown"].read_text(encoding="utf-8")
    by_id = _by_id(pareto)

    synthetic = by_id["synthetic-cheap"]
    assert synthetic.synthetic_model is True
    assert synthetic.pareto_eligible is False
    assert synthetic.pareto_optimal is None
    assert synthetic.excluded_reason == "synthetic_model"
    assert synthetic.cost_total_ms == pytest.approx(2.0)
    assert synthetic.quality_value == pytest.approx(0.0)
    # The cheaper, zero-error synthetic row must not dominate the real baseline.
    assert by_id["native"].pareto_eligible is True
    assert by_id["native"].pareto_optimal is True

    synthetic_payload = payload["rows"][1]
    assert synthetic_payload["synthetic_model"] is True
    assert synthetic_payload["group_readback_degraded"] is False
    assert synthetic_payload["excluded_reason"] == "synthetic_model"
    assert synthetic_payload["pareto_eligible"] is False
    assert synthetic_payload["pareto_optimal"] is None

    header = next(line for line in markdown.splitlines() if line.startswith("| case_id |"))
    columns = [cell.strip() for cell in header.strip("|").split("|")]
    synthetic_line = next(
        line for line in markdown.splitlines() if line.startswith("| synthetic-cheap |")
    )
    synthetic_cells = [cell.strip() for cell in synthetic_line.strip("|").split("|")]
    cells = dict(zip(columns, synthetic_cells, strict=True))
    assert cells["flags"] == "[SYNTHETIC]"
    assert cells["pareto_eligible"] == "no"
    assert cells["pareto_optimal"] == "-"
    assert cells["excluded_reason"] == "synthetic_model"


def test_group_readback_degraded_is_audited_without_excluding_row(tmp_path):
    rows = (
        _row(
            "native",
            "native-baseline",
            cost={"rollout_ms": 10.0, "training_ms": 10.0},
            mismatch_rate=0.2,
        ),
        _row(
            "degraded-but-valid",
            "single-group",
            cost={"rollout_ms": 15.0, "training_ms": 15.0},
            mismatch_rate=0.05,
            group_readback_degraded=True,
        ),
    )
    pareto = build_pareto_report(_source(rows))
    paths = write_pareto_report(pareto, tmp_path / "out")
    payload = json.loads(paths["json"].read_text(encoding="utf-8"))
    markdown = paths["markdown"].read_text(encoding="utf-8")
    by_id = _by_id(pareto)

    degraded = by_id["degraded-but-valid"]
    assert degraded.group_readback_degraded is True
    assert degraded.pareto_eligible is True
    assert degraded.pareto_optimal is True
    assert degraded.excluded_reason is None

    degraded_payload = payload["rows"][1]
    assert degraded_payload["group_readback_degraded"] is True
    assert degraded_payload["synthetic_model"] is False
    assert degraded_payload["pareto_eligible"] is True
    assert degraded_payload["pareto_optimal"] is True
    assert degraded_payload["excluded_reason"] is None

    header = next(line for line in markdown.splitlines() if line.startswith("| case_id |"))
    columns = [cell.strip() for cell in header.strip("|").split("|")]
    degraded_line = next(
        line for line in markdown.splitlines() if line.startswith("| degraded-but-valid |")
    )
    degraded_cells = [cell.strip() for cell in degraded_line.strip("|").split("|")]
    cells = dict(zip(columns, degraded_cells, strict=True))
    assert cells["flags"] == "[READBACK-DEGRADED]"
    assert cells["pareto_eligible"] == "yes"
    assert cells["pareto_optimal"] == "yes"
    assert cells["excluded_reason"] == "-"


def test_ratios_without_a_native_row_are_none():
    rows = (
        _row(
            "mid",
            "single-group",
            cost={"rollout_ms": 10.0, "training_ms": 10.0},
            mismatch_rate=0.1,
        ),
    )
    pareto = build_pareto_report(_source(rows))
    row = pareto.rows[0]

    assert row.cost_vs_native is None
    assert row.quality_vs_native is None
    assert row.pareto_optimal is True


def test_negative_quality_values_are_rejected_as_quality_missing():
    rows = (
        _row(
            "native",
            "native-baseline",
            cost={"rollout_ms": 10.0, "training_ms": 10.0},
            mismatch_rate=0.2,
        ),
        _row(
            "cheaper-negative-quality",
            "single-group",
            cost={"rollout_ms": 5.0, "training_ms": 5.0},
            mismatch_rate=-0.5,
        ),
        _row(
            "positive-quality",
            "single-group",
            cost={"rollout_ms": 20.0, "training_ms": 20.0},
            mismatch_rate=0.1,
        ),
    )
    pareto = build_pareto_report(_source(rows))
    by_id = _by_id(pareto)

    negative = by_id["cheaper-negative-quality"]
    assert negative.excluded_reason == "quality_missing"
    assert negative.quality_value is None
    assert negative.mismatch_rate is None
    assert negative.quality_vs_native is None
    assert negative.pareto_optimal is None
    # The negative value must be excluded rather than dominating and flipping
    # native off the frontier.
    assert by_id["native"].excluded_reason is None
    assert by_id["native"].pareto_optimal is True
    assert by_id["positive-quality"].excluded_reason is None
    assert by_id["positive-quality"].pareto_optimal is True


def test_excluded_rows_are_kept_and_marked_honestly():
    rows = (
        _row(
            "native",
            "native-baseline",
            cost={"rollout_ms": 5.0, "training_ms": 5.0},
            mismatch_rate=0.2,
        ),
        _row("absent", "single-group", present=False),
        _row("no-cost", "single-group", mismatch_rate=0.1),
        _row(
            "bool-cost",
            "single-group",
            cost={"rollout_ms": True, "training_ms": 5.0},
            mismatch_rate=0.1,
        ),
        _row(
            "nan-cost",
            "single-group",
            cost={"rollout_ms": math.nan, "training_ms": 5.0},
            mismatch_rate=0.1,
        ),
        _row(
            "neg-cost",
            "single-group",
            cost={"rollout_ms": -1.0, "training_ms": 5.0},
            mismatch_rate=0.1,
        ),
        _row(
            "inf-cost",
            "single-group",
            cost={"rollout_ms": 5.0, "training_ms": math.inf},
            mismatch_rate=0.1,
        ),
        _row(
            "partial-cost",
            "single-group",
            cost={"rollout_ms": 5.0},
            mismatch_rate=0.1,
        ),
        _row(
            "no-quality",
            "single-group",
            cost={"rollout_ms": 5.0, "training_ms": 5.0},
        ),
        _row(
            "nan-quality",
            "single-group",
            cost={"rollout_ms": 5.0, "training_ms": 5.0},
            mismatch_rate=math.nan,
        ),
        _row(
            "bool-quality",
            "single-group",
            cost={"rollout_ms": 5.0, "training_ms": 5.0},
            mismatch_rate=True,
        ),
        _row(
            "absent-but-measured",
            "single-group",
            present=False,
            cost={"rollout_ms": 5.0, "training_ms": 5.0},
            mismatch_rate=0.1,
        ),
        _row(
            "inf-side-column",
            "single-group",
            cost={"rollout_ms": 6.0, "training_ms": 6.0},
            mismatch_rate=0.1,
            clip_rate=math.inf,
        ),
    )
    pareto = build_pareto_report(_source(rows))

    # Nothing is dropped and matrix order is preserved.
    assert [row.case_id for row in pareto.rows] == [row.case_id for row in rows]
    by_id = _by_id(pareto)

    assert by_id["absent"].excluded_reason == "row_missing"
    assert by_id["absent"].pareto_optimal is None
    assert by_id["no-cost"].excluded_reason == "cost_missing"
    assert by_id["no-cost"].pareto_optimal is None
    assert by_id["bool-cost"].excluded_reason == "cost_missing"
    assert by_id["bool-cost"].cost_rollout_ms is None
    assert by_id["bool-cost"].cost_training_ms == pytest.approx(5.0)
    assert by_id["bool-cost"].cost_total_ms is None
    for case_id in ("nan-cost", "neg-cost", "inf-cost", "partial-cost"):
        assert by_id[case_id].excluded_reason == "cost_missing"
        assert by_id[case_id].cost_total_ms is None
        assert by_id[case_id].pareto_optimal is None
    assert by_id["nan-cost"].cost_rollout_ms is None
    assert by_id["neg-cost"].cost_rollout_ms is None
    assert by_id["inf-cost"].cost_rollout_ms == pytest.approx(5.0)
    assert by_id["inf-cost"].cost_training_ms is None
    assert by_id["partial-cost"].cost_rollout_ms == pytest.approx(5.0)
    assert by_id["partial-cost"].cost_training_ms is None
    for case_id in ("no-quality", "nan-quality", "bool-quality"):
        assert by_id[case_id].excluded_reason == "quality_missing"
        assert by_id[case_id].quality_value is None
        assert by_id[case_id].pareto_optimal is None
    # row_missing wins over any recorded cost/quality slot on an absent row.
    assert by_id["absent-but-measured"].excluded_reason == "row_missing"
    assert by_id["absent-but-measured"].pareto_optimal is None
    assert by_id["absent-but-measured"].cost_total_ms == pytest.approx(10.0)
    assert by_id["absent-but-measured"].quality_value == pytest.approx(0.1)
    # A non-finite side quality column is reported as None but does not exclude.
    assert by_id["inf-side-column"].excluded_reason is None
    assert by_id["inf-side-column"].clip_rate is None
    assert by_id["inf-side-column"].pareto_optimal is True
    assert by_id["native"].pareto_optimal is True


@pytest.mark.parametrize(
    ("row_kwargs", "field_name", "field_value", "expected_reason"),
    [
        ({"invalid_metrics": True}, "invalid_metrics", True, "invalid_metrics"),
        ({"selection_match": False}, "selection_match", False, "selection_mismatch"),
        ({"readback_valid": False}, "readback_valid", False, "readback_invalid"),
        ({"unverified_strict": True}, "unverified_strict", True, "unverified_strict"),
        ({"fallback_detected": True}, "fallback_detected", True, "fallback_detected"),
        ({"status": "invalid_identity"}, "status", "invalid_identity", "failed_status"),
        (
            {"failure_reason": "zero active tokens"},
            "failure_reason",
            "zero active tokens",
            "failure_reason",
        ),
    ],
)
def test_invalid_or_unverified_rows_are_excluded_and_cannot_dominate(
    row_kwargs, field_name, field_value, expected_reason
):
    rows = (
        _row(
            "valid-slow",
            "single-group",
            cost={"rollout_ms": 10.0, "training_ms": 10.0},
            mismatch_rate=0.2,
        ),
        _row(
            "invalid-cheap",
            "single-group",
            cost={"rollout_ms": 1.0, "training_ms": 1.0},
            mismatch_rate=0.0,
            **row_kwargs,
        ),
    )
    pareto = build_pareto_report(_source(rows))
    by_id = _by_id(pareto)

    invalid = by_id["invalid-cheap"]
    assert invalid.pareto_eligible is False
    assert invalid.pareto_optimal is None
    assert invalid.excluded_reason == expected_reason
    assert getattr(invalid, field_name) == field_value
    # The invalid row keeps its artificially attractive metrics in the table,
    # but it is excluded from dominance so the valid row stays on the frontier.
    assert invalid.cost_total_ms == pytest.approx(2.0)
    assert invalid.quality_value == pytest.approx(0.0)

    valid = by_id["valid-slow"]
    assert valid.pareto_eligible is True
    assert valid.pareto_optimal is True
    assert valid.excluded_reason is None


def test_multiple_exclusion_reasons_are_recorded_deterministically():
    rows = (
        _row(
            "multi-invalid",
            "single-group",
            cost={"rollout_ms": 1.0, "training_ms": 1.0},
            mismatch_rate=0.0,
            invalid_metrics=True,
            selection_match=False,
            readback_valid=False,
            unverified_strict=True,
            fallback_detected=True,
            failure_reason="zero active tokens",
        ),
        _row(
            "valid-slow",
            "single-group",
            cost={"rollout_ms": 10.0, "training_ms": 10.0},
            mismatch_rate=0.2,
        ),
    )
    pareto = build_pareto_report(_source(rows))
    invalid, valid = pareto.rows

    assert invalid.pareto_eligible is False
    assert invalid.pareto_optimal is None
    assert invalid.excluded_reason == (
        "invalid_metrics,failure_reason,selection_mismatch,"
        "readback_invalid,unverified_strict,fallback_detected"
    )
    assert valid.pareto_eligible is True
    assert valid.pareto_optimal is True
    assert valid.excluded_reason is None


def test_failed_comparison_status_remains_a_valid_measurement():
    rows = (
        _row(
            "mismatched",
            "single-group",
            status="fail",
            cost={"rollout_ms": 10.0, "training_ms": 10.0},
            mismatch_rate=0.5,
        ),
    )
    row = build_pareto_report(_source(rows)).rows[0]

    assert row.status == "fail"
    assert row.pareto_eligible is True
    assert row.pareto_optimal is True
    assert row.excluded_reason is None


@pytest.mark.parametrize("quality_metric", QUALITY_METRICS)
def test_all_quality_metrics_select_the_matching_column(quality_metric):
    rows = (
        _row(
            "native",
            "native-baseline",
            cost={"rollout_ms": 5.0, "training_ms": 5.0},
            mismatch_rate=0.2,
            logp_abs_p99=1.0,
            clip_rate=0.04,
            tis_trunc_rate=0.02,
        ),
        _row(
            "mid",
            "single-group",
            cost={"rollout_ms": 10.0, "training_ms": 10.0},
            mismatch_rate=0.1,
            logp_abs_p99=0.5,
            clip_rate=0.02,
            tis_trunc_rate=0.01,
        ),
    )
    expected = {
        "mismatch_rate": 0.1,
        "logp_abs_p99": 0.5,
        "clip_rate": 0.02,
        "tis_trunc_rate": 0.01,
    }

    pareto = build_pareto_report(_source(rows), quality_metric=quality_metric)

    assert pareto.quality_metric == quality_metric
    native, mid = pareto.rows
    assert mid.quality_value == pytest.approx(expected[quality_metric])
    assert native.quality_value == pytest.approx(expected[quality_metric] * 2.0)
    assert mid.quality_vs_native == pytest.approx(0.5)
    assert native.quality_vs_native == pytest.approx(1.0)
    assert mid.cost_vs_native == pytest.approx(2.0)
    assert native.cost_vs_native == pytest.approx(1.0)
    assert mid.pareto_optimal is True
    assert native.pareto_optimal is True
    # The concise quality columns are carried onto the row verbatim.
    assert mid.mismatch_rate == pytest.approx(0.1)
    assert mid.logp_abs_p99 == pytest.approx(0.5)
    assert mid.clip_rate == pytest.approx(0.02)
    assert mid.tis_trunc_rate == pytest.approx(0.01)


def test_build_pareto_report_rejects_unknown_quality_metric():
    with pytest.raises(ValueError, match="unknown quality_metric"):
        build_pareto_report(_source(_frontier_rows()), quality_metric="accuracy")


def test_pareto_report_rejects_unknown_quality_metric():
    with pytest.raises(ValueError, match="unknown quality_metric"):
        ParetoReport(experiment_id=_EXPERIMENT_ID, quality_metric="accuracy")


def test_render_markdown_is_byte_deterministic():
    first = render_pareto_markdown(build_pareto_report(_source(_determinism_rows())))
    second = render_pareto_markdown(build_pareto_report(_source(_determinism_rows())))

    assert first == second
    assert first.startswith("# Pareto cost-quality report: pareto-exp")
    assert f"Schema: `{PARETO_REPORT_SCHEMA_VERSION}`" in first
    assert "`mismatch_rate`" in first
    assert "`total_ms`" in first
    assert "| pareto_eligible |" in first
    assert "| pareto_optimal |" in first
    assert "| status |" in first
    assert "| flags |" in first
    assert " - " in first
    assert first.endswith("\n")
    assert "\r" not in first


def test_markdown_escapes_cells_and_marks_missing_values():
    rows = (
        _row(
            "pipe|case",
            "native-baseline",
            cost={"rollout_ms": 5.0, "training_ms": 5.0},
            mismatch_rate=0.2,
        ),
        _row("bad\nid", "single-group", present=False),
    )
    markdown = render_pareto_markdown(build_pareto_report(_source(rows)))

    assert "pipe\\|case" in markdown
    assert "pipe|case" not in markdown
    assert "bad id" in markdown
    assert "bad\nid" not in markdown
    header = next(line for line in markdown.splitlines() if line.startswith("| case_id |"))
    columns = [cell.strip() for cell in header.strip("|").split("|")]
    absent_line = next(line for line in markdown.splitlines() if line.startswith("| bad id |"))
    absent_cells = [cell.strip() for cell in absent_line.strip("|").split("|")]
    cells = dict(zip(columns, absent_cells, strict=True))
    assert cells["case_id"] == "bad id"
    assert cells["present"] == "no"
    assert cells["pareto_eligible"] == "no"
    assert cells["pareto_optimal"] == "-"
    assert cells["status"] == "missing"
    assert cells["flags"] == "[MISSING]"
    assert cells["failure_reason"] == "-"
    assert cells["excluded_reason"] == "row_missing"


def test_write_pareto_report_outputs_json_and_markdown(tmp_path):
    pareto = build_pareto_report(_source(_determinism_rows()))

    paths = write_pareto_report(pareto, tmp_path / "out")
    assert set(paths) == {"json", "markdown"}
    assert paths["json"].name == PARETO_REPORT_JSON_FILENAME
    assert paths["markdown"].name == PARETO_REPORT_MARKDOWN_FILENAME
    assert paths["markdown"].read_text(encoding="utf-8") == render_pareto_markdown(pareto)
    payload = json.loads(paths["json"].read_text(encoding="utf-8"))
    assert payload["schema_version"] == PARETO_REPORT_SCHEMA_VERSION
    assert payload["experiment_id"] == _EXPERIMENT_ID
    assert payload["quality_metric"] == DEFAULT_QUALITY_METRIC
    assert payload["cost_metric"] == "total_ms"
    assert [entry["case_id"] for entry in payload["rows"]] == [
        "native",
        "strict",
        "mid",
        "mid-tie",
        "interior",
        "absent",
    ]
    assert payload["rows"][0]["cost_total_ms"] == pytest.approx(10.0)
    assert payload["rows"][0]["pareto_eligible"] is True
    assert payload["rows"][0]["invalid_metrics"] is False
    assert payload["rows"][0]["selection_match"] is None
    assert payload["rows"][0]["readback_valid"] is None
    assert payload["rows"][0]["unverified_strict"] is False
    assert payload["rows"][0]["fallback_detected"] is False
    assert payload["rows"][0]["synthetic_model"] is False
    assert payload["rows"][0]["group_readback_degraded"] is False
    assert payload["rows"][0]["failure_reason"] is None
    assert payload["rows"][0]["status"] == "pass"
    assert payload["rows"][2]["pareto_optimal"] is True
    assert payload["rows"][4]["pareto_optimal"] is False
    assert payload["rows"][5]["pareto_eligible"] is False
    assert payload["rows"][5]["pareto_optimal"] is None
    assert payload["rows"][5]["excluded_reason"] == "row_missing"

    repeat = write_pareto_report(pareto, tmp_path / "out-again")
    assert repeat["json"].read_bytes() == paths["json"].read_bytes()
    assert repeat["markdown"].read_bytes() == paths["markdown"].read_bytes()


def test_invalid_rows_are_rendered_and_serialized_with_flags(tmp_path):
    rows = (
        _row(
            "valid-slow",
            "single-group",
            cost={"rollout_ms": 10.0, "training_ms": 10.0},
            mismatch_rate=0.2,
        ),
        _row(
            "invalid-cheap",
            "single-group",
            cost={"rollout_ms": 1.0, "training_ms": 1.0},
            mismatch_rate=0.0,
            invalid_metrics=True,
            selection_match=False,
            readback_valid=False,
            unverified_strict=True,
            fallback_detected=True,
            failure_reason="zero active tokens",
        ),
    )
    pareto = build_pareto_report(_source(rows))
    paths = write_pareto_report(pareto, tmp_path / "out")
    payload = json.loads(paths["json"].read_text(encoding="utf-8"))
    invalid_payload = payload["rows"][1]

    assert invalid_payload["case_id"] == "invalid-cheap"
    assert invalid_payload["pareto_eligible"] is False
    assert invalid_payload["pareto_optimal"] is None
    assert invalid_payload["excluded_reason"] == (
        "invalid_metrics,failure_reason,selection_mismatch,"
        "readback_invalid,unverified_strict,fallback_detected"
    )
    assert invalid_payload["invalid_metrics"] is True
    assert invalid_payload["selection_match"] is False
    assert invalid_payload["readback_valid"] is False
    assert invalid_payload["unverified_strict"] is True
    assert invalid_payload["fallback_detected"] is True
    assert invalid_payload["failure_reason"] == "zero active tokens"
    assert invalid_payload["status"] == "pass"
    assert payload["rows"][0]["pareto_optimal"] is True

    markdown = paths["markdown"].read_text(encoding="utf-8")
    header = next(line for line in markdown.splitlines() if line.startswith("| case_id |"))
    columns = [cell.strip() for cell in header.strip("|").split("|")]
    invalid_line = next(
        line for line in markdown.splitlines() if line.startswith("| invalid-cheap |")
    )
    invalid_cells = [cell.strip() for cell in invalid_line.strip("|").split("|")]
    cells = dict(zip(columns, invalid_cells, strict=True))
    assert cells["pareto_eligible"] == "no"
    assert cells["pareto_optimal"] == "-"
    assert cells["status"] == "pass"
    assert cells["failure_reason"] == "zero active tokens"
    assert cells["excluded_reason"] == (
        "invalid_metrics,failure_reason,selection_mismatch,"
        "readback_invalid,unverified_strict,fallback_detected"
    )
    for tag in (
        "[INVALID-METRICS]",
        "[UNVERIFIED-STRICT]",
        "[READBACK-INVALID]",
        "[SELECTION-MISMATCH]",
        "[FALLBACK]",
        "[FAILURE]",
    ):
        assert tag in cells["flags"]
