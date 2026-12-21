# SPDX-License-Identifier: Apache-2.0
"""Report from run records under the task 16 protocol (CPU, synthetic runs)."""

from __future__ import annotations

import copy
import csv
import importlib.util
import json

import pytest

from rl_engine.integrations.orchestrators.areal.experiments.outcome import report
from rl_engine.integrations.orchestrators.areal.experiments.outcome.protocol_view import (
    ProtocolView,
    load_view,
)

pytestmark = pytest.mark.unit


@pytest.fixture(scope="module")
def view():
    return load_view()


def _view_with(view, **targets) -> ProtocolView:
    data = copy.deepcopy(dict(view.data))
    data["targets"] = {**data["targets"], **targets}
    return ProtocolView(data, source="test")


def _record(view, run_id, arm, primary, *, secondary=None, step_s=10.0, status="completed",
            mode="async", phase="pilot_a", seed=1, startup=400.0, lag0=0.4):  # fmt: skip
    """Evaluations every cadence updates; ``primary[i]`` is the score at i x cadence."""

    cadence = view.cadence
    n = (len(primary) - 1) * cadence
    steps, clock = [], 0.0
    for updates in range(1, n + 1):
        clock += step_s
        steps.append(
            {
                "updates": updates,
                "global_step": updates - 1,
                "duration_s": step_s,
                "excluded_s": 0.0,
                "train_clock_s": clock,
                "launch_clock_s": clock + startup,
                "generated_tokens": 1e5,
                "cum_generated_tokens": 1e5 * updates,
                "reward": 0.1,
                "grad_norm": 1.0,
                "entropy": 1.0,
                "train_accuracy": 0.5,
                "timeperf": {"rollout": 5.0, "train_step": 3.0},
            }
        )
    secondary = secondary or [0.1] * len(primary)
    evals = {}
    for bench in view.benchmark_ids:
        values = primary if bench == view.primary else secondary
        evals[bench] = [{"updates": cadence * i, "score": s} for i, s in enumerate(values)]
    return {
        "run_id": run_id, "arm": arm, "mode": mode, "phase": phase, "seed": seed,
        "status": status, "n_gpus": 8, "steps_planned": n, "steps_completed": n,
        "startup_s": startup, "steps": steps, "evals": evals,
        "realized_staleness": {"lag0_fraction": lag0, "mean_lag": 1 - lag0},
    }  # fmt: skip


def test_target_from_b0_gain_and_sustained_rule(view):
    k = view.consecutive
    # s0 0.2; B0 rises to 0.6 and stays: final window mean 0.6
    b0 = [0.2, 0.3, 0.45, 0.6, 0.6, 0.6, 0.6, 0.6]
    built = report.build_report([_record(view, "b0", "B0", b0)], view)
    (group,) = built["groups"]
    target = 0.2 + view.gain_fraction * 0.4
    assert group["targets"][view.primary] == pytest.approx(target)
    first = next(i for i, s in enumerate(b0) if all(x >= target for x in b0[i : i + k]))
    (row,) = group["rows"]
    assert row["steps_to_target"] == first * view.cadence
    clock = first * view.cadence * 10.0 + 400.0  # launch clock includes start-up
    assert row["hours_to_target"] == pytest.approx(clock / 3600)
    assert row["gpu_hours_to_target"] == pytest.approx(clock * 8 / 3600)


def test_uninformative_when_b0_gain_is_too_small(view):
    gain = view.min_gain(view.primary) / 2
    flat = [0.2] + [0.2 + gain] * 6
    built = report.build_report([_record(view, "b0", "B0", flat)], view)
    (group,) = built["groups"]
    assert group["targets"][view.primary] is None
    assert group["target_notes"][view.primary].startswith("uninformative")
    assert group["rows"][0]["n_reached"] == 0


def test_frozen_targets_win(view):
    frozen = _view_with(view, frozen_targets={view.primary: 0.9})
    built = report.build_report([_record(view, "b0", "B0", [0.2] + [0.6] * 6)], frozen)
    (group,) = built["groups"]
    assert group["targets"][view.primary] == 0.9 and group["target_notes"][view.primary] == "frozen"
    assert group["rows"][0]["n_reached"] == 0


def test_crossing_too_late_is_censored(view):
    k = view.consecutive
    scores = [0.2, 0.6, 0.6, 0.6, 0.6] + [0.1] * 3 + [0.9] * (k - 1)
    records = [
        _record(view, "b0", "B0", scores),
        _record(view, "b1", "B1", [0.2] * 8 + [0.9] * (k - 1)),
    ]
    built = report.build_report(records, view)
    rows = {r["arm"]: r for r in built["groups"][0]["rows"]}
    assert rows["B1"]["n_reached"] == 0  # not confirmed before the run ends


def test_margins_pilot_decision_and_step_time(view):
    b0 = [0.2, 0.3, 0.4, 0.5, 0.6, 0.6, 0.6, 0.6]
    b1 = [0.2, 0.45, 0.6, 0.6, 0.6, 0.6, 0.6, 0.6]  # reaches earlier, same final
    records = [
        _record(view, "b0", "B0", b0, step_s=10.0, lag0=0.40),
        _record(view, "b1", "B1", b1, step_s=12.0, lag0=0.45),
        _record(view, "b0p", "B0+", [0.2] + [0.3] * 7, step_s=10.0, lag0=0.80, status="failed"),
    ]
    built = report.build_report(records, view)
    (group,) = built["groups"]
    rows = {r["arm"]: r for r in group["rows"]}
    assert [r["arm"] for r in group["rows"]] == ["B0", "B0+", "B1"]
    assert rows["B1"]["quality"][view.primary]["within_margin"] is True
    assert rows["B0+"]["quality"][view.primary]["within_margin"] is False
    assert rows["B1"]["step_time_vs_native"] == pytest.approx(1.2)
    assert (
        rows["B0+"]["staleness"]["confound"] is True
        and rows["B1"]["staleness"]["confound"] is False
    )
    assert rows["B0+"]["n_failed"] == 1 and rows["B0+"]["stability"]["events"] >= 1
    decision = group["pilot_decision"]
    b1 = next(r for r in decision["results"] if r["arm"] == "B1")
    assert b1["steps_ratio"] < 1 and b1["within_margin"] is True
    assert decision["outcome"] in ("confirm_arm", "optimize_strict_first")
    lines = report.table_lines(group, view)
    assert len(lines) == 2 + 3 and "1.00x" in lines[2] and "1.20x" in lines[4]


def test_groups_split_by_phase_and_mode(view):
    built = report.build_report(
        [
            _record(view, "a", "B0", [0.2] + [0.6] * 6),
            _record(view, "s", "B0", [0.2] + [0.6] * 6, mode="sync", phase="full_sync_control"),
        ],
        view,
    )
    assert [(g["phase"], g["mode"]) for g in built["groups"]] == [
        ("full_sync_control", "sync"), ("pilot_a", "async"),
    ]  # fmt: skip


def test_stability_events():
    steps = []
    for u in range(1, 31):
        steps.append({"updates": u, "grad_norm": 1.0, "entropy": 1.0, "train_accuracy": 0.6})
    steps[24]["grad_norm"] = 20.0  # > 10 x median of the previous 20
    steps[25]["entropy"] = 0.05  # < 10 % of step 1
    steps[29]["train_accuracy"] = 0.3  # dropped by 0.3 within 10 updates
    steps[10]["grad_norm_nonfinite"] = True
    del steps[15]  # a missing update: restart / gap
    events = report.stability_events({"steps": steps, "status": "timeout"})
    kinds = {e["event"] for e in events}
    assert kinds == {
        "grad_norm_spike_10x_median_of_previous_20", "entropy_below_10pct_of_step_1",
        "train_accuracy_drop_0.2_over_10_steps", "non_finite_loss_or_grad", "crash_or_restart",
    }  # fmt: skip


def test_duplicate_run_ids_are_refused(view):
    with pytest.raises(ValueError, match="unique"):
        report.build_report(
            [_record(view, "x", "B0", [0.1]), _record(view, "x", "B1", [0.1])], view
        )


def test_write_report_outputs(view, tmp_path):
    records = [
        _record(view, "b0", "B0", [0.2, 0.4, 0.6, 0.6, 0.6, 0.6]),
        _record(view, "b1", "B1", [0.2, 0.5, 0.6, 0.6, 0.6, 0.6], step_s=12.0),
    ]
    records[1]["deviations_from_protocol"] = {"steps": 50}
    has_mpl = importlib.util.find_spec("matplotlib") is not None
    built = report.build_report(records, view)
    report.write_report(built, view, tmp_path, figures=has_mpl)
    payload = json.loads((tmp_path / "report.json").read_text())
    assert payload["schema"] == report.SCHEMA and payload["protocol"] == view.label
    assert {"_summaries", "_records"}.isdisjoint(payload)
    markdown = (tmp_path / "REPORT.md").read_text()
    assert "| Native (async)" in markdown and "| Strict (async) †" in markdown
    per_eval = (tmp_path / "per_eval.csv").read_text().splitlines()
    assert per_eval[0].split(",")[:7] == [
        "run_id", "arm", "phase", "mode", "seed", "benchmark", "updates",
    ]  # fmt: skip
    assert len(per_eval) == 1 + 2 * 6 * len(view.benchmark_ids)
    per_step = (tmp_path / "per_step.csv").read_text().splitlines()
    header = per_step[0].split(",")
    for name in report.PER_STEP_FIELDS:
        assert name in header
    if has_mpl:
        assert (tmp_path / "figures" / f"heldout_{view.primary}.png").stat().st_size > 0
        assert (tmp_path / "figures" / "training.png").is_file()


def test_per_step_csv_carries_task13_ratio_fields(view, tmp_path):
    """per_step.csv reports same-version and stale ratio deviations from the steps."""

    record = _record(view, "b0", "B0", [0.2] + [0.6] * 6)
    n = len(record["steps"])
    for i, step in enumerate(record["steps"]):
        step["same_version_ratio_abs_dev"] = 0.05 * (i + 1)
        step["stale_ratio_abs_dev"] = 0.30 - 0.01 * i
    built = report.build_report([record], view)
    report.write_report(built, view, tmp_path, figures=False)
    with (tmp_path / "per_step.csv").open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == n
    for i, row in enumerate(rows):
        assert float(row["same_version_ratio_abs_dev"]) == pytest.approx(0.05 * (i + 1))
        assert float(row["stale_ratio_abs_dev"]) == pytest.approx(0.30 - 0.01 * i)


def test_per_step_csv_preserves_nonfinite_metric_flags(view, tmp_path):
    """NaN/inf flags captured in run_record.json survive into the outcome report."""

    record = _record(view, "b0", "B0", [0.2] + [0.6] * 6)
    steps = record["steps"]
    steps[0]["same_version_ratio_abs_dev_nonfinite"] = True
    steps[0]["stale_ratio_abs_dev_nonfinite"] = True
    steps[1]["grad_norm_nonfinite"] = True
    del steps[1]["grad_norm"]
    steps[1]["actor_loss_nonfinite"] = True
    steps[2]["same_version_ratio_abs_dev_max_nonfinite"] = True
    built = report.build_report([record], view)
    report.write_report(built, view, tmp_path, figures=False)
    with (tmp_path / "per_step.csv").open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert rows[0]["same_version_ratio_abs_dev"] == ""
    assert rows[0]["same_version_ratio_abs_dev_nonfinite"] == "True"
    assert rows[0]["stale_ratio_abs_dev"] == ""
    assert rows[0]["stale_ratio_abs_dev_nonfinite"] == "True"
    assert rows[1]["grad_norm"] == ""
    assert rows[1]["grad_norm_nonfinite"] == "True"
    assert rows[1]["actor_loss_nonfinite"] == "True"
    assert rows[2]["same_version_ratio_abs_dev_max_nonfinite"] == "True"
    payload = json.loads((tmp_path / "report.json").read_text())
    nonfinite = payload["runs"][0]["nonfinite"]
    assert nonfinite["same_version_ratio_abs_dev"] == [1]
    assert nonfinite["stale_ratio_abs_dev"] == [1]
    assert nonfinite["grad_norm"] == [2]
    assert nonfinite["actor_loss"] == [2]
    assert nonfinite["same_version_ratio_abs_dev_max"] == [3]
    markdown = (tmp_path / "REPORT.md").read_text()
    assert "nonfinite" in markdown and "grad_norm (1)" in markdown


def test_per_step_csv_ratio_fields_stay_empty_without_task13(view, tmp_path):
    """Backward compatibility: steps without the ratio keys get empty cells, not errors."""

    record = _record(view, "b0", "B0", [0.2] + [0.6] * 6)
    built = report.build_report([record], view)
    report.write_report(built, view, tmp_path, figures=False)
    with (tmp_path / "per_step.csv").open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert rows
    for row in rows:
        assert row["same_version_ratio_abs_dev"] == ""
        assert row["stale_ratio_abs_dev"] == ""
        assert float(row["train_reward"]) == pytest.approx(0.1)


def test_no_target_is_not_no_gain(view):
    """Targets, rule 4: a B0 gain below the minimum asks for a protocol revision."""

    n = 7
    small_gain = [0.2] + [0.2 + view.min_gain(view.primary) / 2] * n
    high = [0.2] + [0.6] * n
    records = [_record(view, "b0", "B0", small_gain), _record(view, "b1", "B1", high)]
    (group,) = report.build_report(records, view)["groups"]
    assert group["targets"][view.primary] is None
    assert group["pilot_decision"]["outcome"] == "uninformative"
    assert group["pilot_decision"]["arms"] == []
    for item in records:
        item["evals"] = {}
    (group,) = report.build_report(records, view)["groups"]
    assert group["pilot_decision"]["outcome"] is None  # nothing evaluated: no decision
