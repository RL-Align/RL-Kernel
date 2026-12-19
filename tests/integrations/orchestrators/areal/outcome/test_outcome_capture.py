# SPDX-License-Identifier: Apache-2.0
"""Run capture on recorded round-1 H100 artefacts and on synthetic runs (CPU).

The fixtures under ``fixtures/round1`` are trimmed copies (timing, token and consistency
keys only) of the joint re-run on ``handoff/h100-areal-rerun-results-20261129``.
"""

from __future__ import annotations

import json
import shutil
import statistics
from pathlib import Path

import pytest

from rl_engine.integrations.orchestrators.areal.experiments.outcome import capture, report

pytestmark = pytest.mark.unit
ROUND1 = Path(__file__).parent / "fixtures" / "round1"
SEED3 = Path(__file__).parent / "fixtures" / "pilot_a_seed3"


def _round1(name: str) -> dict:
    run = ROUND1 / name
    return capture.capture(run, stats_path=run / "stats.jsonl", run_json=run / "run.json")


@pytest.mark.parametrize(
    "name, step_s",
    [
        # Published in the re-run SUMMARY (rr_table.py "step" column).
        ("S2-sync-native-fused", 21.98),
        ("S3-sync-rlk-round1", 26.16),
        ("Y2-async-rlk-round1", 20.90),
        ("Y3-async-native-fused", 16.52),
    ],
)
def test_round1_steady_step_time_matches_published_table(name, step_s):
    record = _round1(name)
    assert record["status"] == "completed"
    assert record["steps_completed"] == record["steps_planned"] == 10
    assert record["n_gpus"] == 8
    assert statistics.fmean(report.steady_durations(record)) == pytest.approx(step_s, abs=0.006)
    assert 300 < record["startup_s"] < 500  # model load + vLLM start, outside the train clock


def test_round1_strict_vs_fused_native_ratio():
    sync = report.ratio_with_ci(
        report.steady_durations(_round1("S2-sync-native-fused")),
        report.steady_durations(_round1("S3-sync-rlk-round1")),
    )
    assert sync[0] == pytest.approx(1.19, abs=0.005)
    assert sync[1] < sync[0] < sync[2]
    asynchronous = report.ratio_with_ci(
        report.steady_durations(_round1("Y3-async-native-fused")),
        report.steady_durations(_round1("Y2-async-rlk-round1")),
    )
    assert asynchronous[0] == pytest.approx(1.265, abs=0.005)


def test_round1_tokens_and_consistency_fields():
    native = _round1("S2-sync-native-fused")
    strict = _round1("S3-sync-rlk-round1")
    assert native["steps"][-1]["cum_generated_tokens"] == 1274889
    # Same-version mismatches: the strict arm is bitwise, the native arm is not.
    assert sum(s.get("same_version_mismatch", 0) for s in strict["steps"]) == 0
    assert sum(s.get("same_version_mismatch", 0) for s in native["steps"]) > 0
    clocks = [s["train_clock_s"] for s in native["steps"]]
    assert clocks == sorted(clocks) and clocks[-1] < native["elapsed_s"]


def _row(step: int, wall: float, *, save: float = 0.0, tokens: float = 1000.0) -> dict:
    return {
        "wall_time": wall,
        "trainer_started": 0.0,
        "epoch": 0,
        "step": step,
        "global_step": step,
        "index": 0,
        "stats": {
            "timeperf/rollout": 6.0,
            "timeperf/train_step": 4.0,
            "timeperf/save": save,
            "ppo_actor/update/version_stats/n_valid_generated_tokens": tokens,
            "ppo_actor/task_reward/avg": 0.1 * step,
        },
    }


def _write_run(root: Path, rows: list[dict], run: dict | None, steps: int = 4) -> Path:
    launch = root / "launch"
    launch.mkdir(parents=True)
    with (launch / "stats.jsonl").open("w") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")
    if run is not None:
        (launch / "run.json").write_text(json.dumps(run))
    spec = {"run_id": root.name, "arm": "B0", "mode": "async", "seed": 1, "steps": steps,
            "n_gpus": 8}  # fmt: skip
    (root / "run_spec.json").write_text(json.dumps(spec))
    return root


def test_clocks_exclude_startup_and_checkpoint_time(tmp_path):
    rows = [_row(0, 110.0), _row(1, 120.0, save=3.0), _row(2, 130.0), _row(3, 140.0)]
    record = capture.capture(_write_run(tmp_path / "r", rows, {"returncode": 0}))
    steps = record["steps"]
    assert record["startup_s"] == pytest.approx(100.0)  # 110 - (6 + 4)
    assert [s["duration_s"] for s in steps] == [10.0, 10.0, 10.0, 10.0]
    assert [s["train_clock_s"] for s in steps] == [10.0, 17.0, 27.0, 37.0]
    assert steps[-1]["launch_clock_s"] == pytest.approx(137.0)
    assert steps[-1]["cum_generated_tokens"] == 4000.0
    assert [s["updates"] for s in steps] == [1, 2, 3, 4]
    assert record["status"] == "completed"


def test_duplicate_and_partial_rows(tmp_path):
    root = _write_run(tmp_path / "r", [_row(0, 10.0), _row(1, 20.0)], {"returncode": 0})
    with (root / "launch" / "stats.jsonl").open("a") as handle:
        handle.write(json.dumps({**_row(1, 25.0), "index": 1}) + "\n")  # second item: ignored
        handle.write(json.dumps(_row(1, 21.0)) + "\n")  # re-commit of step 1: last wins
        handle.write('{"wall_time": 30.0, "glob')  # killed mid-write
    record = capture.capture(root)
    assert [s["global_step"] for s in record["steps"]] == [0, 1]
    assert record["steps"][1]["duration_s"] == pytest.approx(11.0)


@pytest.mark.parametrize(
    "run, rows, status",
    [
        ({"returncode": 0}, 4, "completed"),
        ({"returncode": 0}, 2, "incomplete"),  # AReaL exited 0 but steps are missing
        ({"returncode": 1}, 2, "failed"),
        ({"returncode": "timeout"}, 2, "timeout"),
        ({"returncode": None, "status": "timeout"}, 3, "timeout"),
        ({"returncode": None, "status": "running"}, 1, "running"),
        (None, 2, "unknown"),
    ],
)
def test_status_keeps_failed_and_short_runs(tmp_path, run, rows, status):
    data = [_row(i, 10.0 * (i + 1)) for i in range(rows)]
    record = capture.capture(_write_run(tmp_path / "r", data, run))
    assert record["status"] == status
    assert record["steps_completed"] == rows


@pytest.mark.parametrize(
    "run, status",
    [
        ({"returncode": None, "status": "running"}, "cancelled"),  # launcher killed with the run
        ({"returncode": 0, "status": "exited"}, "incomplete"),  # stopped, but exit was recorded
        ({"returncode": "timeout", "status": "timeout"}, "timeout"),
    ],
)
def test_stop_note_marks_an_unfinalised_run_cancelled(tmp_path, run, status):
    root = _write_run(tmp_path / "r", [_row(i, 10.0 * (i + 1)) for i in range(2)], run)
    (root / "STOP.txt").write_text("cancelled at update 2/4: operator lane exit\nmore\n")
    record = capture.capture(root)
    assert record["status"] == status
    assert record["stop_note"] == "cancelled at update 2/4: operator lane exit"


def test_no_stop_note_without_stop_file(tmp_path):
    root = _write_run(
        tmp_path / "r", [_row(i, 10.0 * (i + 1)) for i in range(4)], {"returncode": 0}
    )
    assert capture.capture(root)["stop_note"] is None


def test_eval_files_are_collected(tmp_path):
    root = _write_run(
        tmp_path / "r", [_row(i, 10.0 * (i + 1)) for i in range(4)], {"returncode": 0}
    )
    for updates, score in ((0, 0.1), (2, 0.2), (4, 0.3)):
        path = root / "eval" / "aime24" / f"step_{updates:05d}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"updates": updates, "score": score, "n_problems": 30}))
    record = capture.capture(root)
    assert [p["score"] for p in record["evals"]["aime24"]] == [0.1, 0.2, 0.3]
    path = capture.write_record(root, record)
    assert json.loads(path.read_text())["schema"] == capture.SCHEMA


def test_round1_realized_staleness():
    sync = _round1("S2-sync-native-fused")["realized_staleness"]
    assert sync["lag0_fraction"] == pytest.approx(1.0) and sync["mean_lag"] == 0.0
    run = _round1("Y3-async-native-fused")  # max_head_offpolicyness 1
    asynchronous = run["realized_staleness"]
    assert 0.3 < asynchronous["lag0_fraction"] < 0.5
    assert asynchronous["lag0_fraction"] + asynchronous["lag1_fraction"] + asynchronous[
        "lag2plus_fraction"
    ] == pytest.approx(1.0, abs=1e-6)
    assert 0.5 < asynchronous["mean_lag"] < 0.7 and asynchronous["max_lag"] >= 1
    assert all(0.0 <= s["train_accuracy"] <= 1.0 for s in run["steps"])


def test_staleness_is_token_weighted():
    steps = [
        {"generated_tokens": 100.0, "age_fractions": [1.0] + [0.0] * 17},
        {"generated_tokens": 300.0, "age_fractions": [0.0, 0.5, 0.5] + [0.0] * 15},
    ]
    out = capture.realized_staleness(steps)
    assert out["lag0_fraction"] == pytest.approx(0.25)
    assert out["lag1_fraction"] == pytest.approx(0.375)
    assert out["lag2plus_fraction"] == pytest.approx(0.375)
    assert out["mean_lag"] == pytest.approx(0.375 + 2 * 0.375)
    assert out["max_lag"] == 2.0
    assert capture.realized_staleness([])["mean_lag"] is None


# Task 13 (AReaL#3 log_rollout_train_consistency_stats): importance-ratio deviations.
RATIO_ABS_DEV_KEYS = {
    "same_version_ratio_abs_dev": (
        "compute_logp/consistency/same_version_importance_ratio_abs_dev/avg"
    ),
    "same_version_ratio_abs_dev_max": (
        "compute_logp/consistency/same_version_importance_ratio_abs_dev/max"
    ),
    "stale_ratio_abs_dev": "compute_logp/consistency/stale_importance_ratio_abs_dev/avg",
    "stale_ratio_abs_dev_max": "compute_logp/consistency/stale_importance_ratio_abs_dev/max",
}


def test_task13_ratio_abs_dev_keys_are_captured(tmp_path):
    """The full AReaL#3 avg/max ratio keys land in the per-step records."""

    rows = [_row(0, 10.0), _row(1, 20.0)]
    values = {
        "same_version_ratio_abs_dev": [0.25, 0.5],
        "same_version_ratio_abs_dev_max": [1.0, 2.0],
        "stale_ratio_abs_dev": [0.05, 0.15],
        "stale_ratio_abs_dev_max": [0.5, 1.5],
    }
    for i, row in enumerate(rows):
        for name, key in RATIO_ABS_DEV_KEYS.items():
            row["stats"][key] = values[name][i]
    record = capture.capture(_write_run(tmp_path / "r", rows, {"returncode": 0}))
    steps = record["steps"]
    assert steps[0]["same_version_ratio_abs_dev"] == pytest.approx(0.25)
    assert steps[0]["same_version_ratio_abs_dev_max"] == pytest.approx(1.0)
    assert steps[0]["stale_ratio_abs_dev"] == pytest.approx(0.05)
    assert steps[1]["stale_ratio_abs_dev"] == pytest.approx(0.15)
    assert steps[1]["stale_ratio_abs_dev_max"] == pytest.approx(1.5)


def test_task13_nonfinite_ratio_abs_dev_keeps_only_the_flag(tmp_path):
    """NaN/inf ratios (teed as strings or floats) are flagged, never read as values."""

    row = _row(0, 10.0)
    row["stats"].update(
        {
            "compute_logp/consistency/same_version_importance_ratio_abs_dev/avg": "nan",
            "compute_logp/consistency/same_version_importance_ratio_abs_dev/max": "inf",
            "compute_logp/consistency/stale_importance_ratio_abs_dev/avg": float("inf"),
            "compute_logp/consistency/stale_importance_ratio_abs_dev/max": 0.25,
        }
    )
    step = capture.capture(_write_run(tmp_path / "r", [row], {"returncode": 0}))["steps"][0]
    for name in ("same_version_ratio_abs_dev", "same_version_ratio_abs_dev_max",
                 "stale_ratio_abs_dev"):  # fmt: skip
        assert name not in step
        assert step[f"{name}_nonfinite"] is True
    assert step["stale_ratio_abs_dev_max"] == pytest.approx(0.25)
    assert "stale_ratio_abs_dev_max_nonfinite" not in step


def test_task13_ratio_abs_dev_keys_are_omitted_per_step_when_absent(tmp_path):
    """Older stats without the keys leave the fields out instead of writing zeros."""

    rows = [_row(0, 10.0), _row(1, 20.0)]
    rows[0]["stats"]["compute_logp/consistency/stale_importance_ratio_abs_dev/avg"] = 0.4
    record = capture.capture(_write_run(tmp_path / "r", rows, {"returncode": 0}))
    assert record["steps"][0]["stale_ratio_abs_dev"] == pytest.approx(0.4)
    for step in record["steps"][1:]:
        for metric in RATIO_ABS_DEV_KEYS:
            assert metric not in step


def test_pilot_a_seed3_regression_omits_ratio_abs_dev(tmp_path):
    """The seed-3 pilot fixtures predate task 13: capture stays clean without the keys."""

    for run_name in ("pilot_a-B0-s3", "pilot_a-B1-s3"):
        run = tmp_path / run_name
        (run / "launch").mkdir(parents=True)
        shutil.copy(SEED3 / run_name / "stats.jsonl", run / "launch" / "stats.jsonl")
        record = capture.capture(run)
        assert record["steps_completed"] == 10
        assert record["steps"][0]["same_version_tokens"] > 0
        for step in record["steps"]:
            for metric in RATIO_ABS_DEV_KEYS:
                assert metric not in step
