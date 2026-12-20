# SPDX-License-Identifier: Apache-2.0
"""Pilot-a report (task 18) from synthetic runs and the round-1 fixtures (CPU)."""

from __future__ import annotations

import importlib.util
import json
import shutil
from pathlib import Path

import pytest

from rl_engine.integrations.orchestrators.areal.experiments import protocol as P
from rl_engine.integrations.orchestrators.areal.experiments.outcome import capture
from rl_engine.integrations.orchestrators.areal.experiments.outcome import pilot_a_report as R
from rl_engine.integrations.orchestrators.areal.experiments.outcome.protocol_view import load_view

pytestmark = pytest.mark.unit

ROUND1 = Path(__file__).parent / "fixtures" / "round1"
SEED3 = Path(__file__).parent / "fixtures" / "pilot_a_seed3"


@pytest.fixture(scope="module")
def view():
    return load_view()


def _record(view, run_id, arm, primary, *, step_s, rollout_s, lag0, mismatch_rate,
            secondary=None):  # fmt: skip
    """Evaluations every cadence updates; ``primary[i]`` is the score at i x cadence."""

    cadence = view.cadence
    n = (len(primary) - 1) * cadence
    steps, clock, startup = [], 0.0, 400.0
    for updates in range(1, n + 1):
        clock += step_s
        same = 1000.0 if updates % 2 else 0.0  # async: every other update is all lag-1
        steps.append({
            "updates": updates, "global_step": updates - 1, "duration_s": step_s,
            "excluded_s": 0.0, "train_clock_s": clock, "launch_clock_s": clock + startup,
            "generated_tokens": 1e5, "cum_generated_tokens": 1e5 * updates,
            "reward": 0.1, "grad_norm": 1.0, "entropy": 1.0, "train_accuracy": 0.5,
            "timeperf": {"rollout": rollout_s, "recompute_logp": 2.0, "train_step": 6.0,
                         "update_weights": 2.0, "compute_advantage": 0.5,
                         "clear_batches": 0.0},
            "same_version_tokens": same, "same_version_mismatch": same * mismatch_rate,
            **({"same_version_mismatch_rate": mismatch_rate} if same else {}),
        })  # fmt: skip
    secondary = secondary or [0.1] * len(primary)
    evals = {
        bench: [{"updates": cadence * i, "score": s}
                for i, s in enumerate(primary if bench == view.primary else secondary)]
        for bench in view.benchmark_ids
    }  # fmt: skip
    return {
        "run_id": run_id, "arm": arm, "mode": "async", "phase": "pilot_a", "seed": 1,
        "status": "completed", "n_gpus": 8, "steps_planned": n, "steps_completed": n,
        "startup_s": startup, "steps": steps, "evals": evals,
        "deviations_from_protocol": {},
        "realized_staleness": {"lag0_fraction": lag0, "lag1_fraction": 1 - lag0,
                               "lag2plus_fraction": 0.0, "mean_lag": 1 - lag0, "max_lag": 1.0},
    }  # fmt: skip


B0_SCORES = [0.2, 0.3, 0.4, 0.5, 0.6, 0.6, 0.6, 0.6, 0.6, 0.6, 0.6]
B1_SCORES = [0.2, 0.35, 0.5, 0.6, 0.6, 0.6, 0.6, 0.6, 0.6, 0.6, 0.6]


def _pair(view, *, b1_step=12.7):
    b0 = _record(view, "pilot_a-B0-s1", "B0", B0_SCORES, step_s=10.0, rollout_s=4.0,
                 lag0=0.40, mismatch_rate=0.6)  # fmt: skip
    b1 = _record(view, "pilot_a-B1-s1", "B1", B1_SCORES, step_s=b1_step, rollout_s=5.5,
                 lag0=0.38, mismatch_rate=0.0)  # fmt: skip
    return b0, b1


def _dirs(tmp_path, *records, matched=True, gate="PASS"):
    dirs = {}
    for record in records:
        run = tmp_path / record["run_id"]
        run.mkdir()
        dirs[record["run_id"]] = run
        (run / "arm.json").write_text(json.dumps({"name": record["arm"], "launcher": "prototype"}))
        if record["arm"] == "B1":
            if gate is not None:
                (run / "consistency.json").write_text(json.dumps({
                    "verdict": gate, "expect": "strict", "same_version_tokens": 5000.0,
                    "same_version_mismatch": 0.0, "problems": []}))  # fmt: skip
            for name in ("matching-preflight.json", "matching.json"):
                (run / name).write_text(
                    json.dumps(
                        {
                            "matched": matched,
                            "mismatched_controls": [] if matched else ["optimizer"],
                            "reference": {"run": "pilot_a-B0-s1", "arm": "B0"},
                            "allowed_revision_differences": [
                                {"key": "revisions.rl_kernel.git.commit"}
                            ],
                        }
                    )
                )
    return dirs


def test_time_to_target_breakdown_and_partial_decision(view, tmp_path):
    b0, b1 = _pair(view)
    pilot = R.build_pilot_report([b0, b1], view, run_dirs=_dirs(tmp_path, b0, b1))
    assert pilot["problems"] == []
    target = 0.2 + view.gain_fraction * 0.4  # B0: 0.2 -> 0.6
    assert pilot["targets"][view.primary] == pytest.approx(target)
    ttt = pilot["time_to_target"][view.primary]
    # sustained rule: first of 3 consecutive evaluations >= target
    k = view.consecutive
    first = {name: next(i for i, s in enumerate(scores)
                        if all(x >= target for x in scores[i : i + k]))
             for name, scores in (("B0", B0_SCORES), ("B1", B1_SCORES))}  # fmt: skip
    assert ttt["B0"]["steps"] == first["B0"] * view.cadence
    assert ttt["B1"]["steps"] == first["B1"] * view.cadence
    assert ttt["steps_ratio"] == pytest.approx(first["B1"] / first["B0"])
    expected_time = (first["B1"] * view.cadence * 12.7 + 400) / (
        first["B0"] * view.cadence * 10 + 400
    )
    assert ttt["hours_ratio"] == pytest.approx(expected_time)
    assert ttt["gpu_hours_ratio"] == pytest.approx(expected_time)  # same 8 GPUs
    assert ttt["tokens_ratio"] == pytest.approx(first["B1"] / first["B0"])

    b0_break, b1_break = (pilot["arms"][a]["step_breakdown"] for a in ("B0", "B1"))
    assert b0_break["step"] == pytest.approx(10.0)
    assert b0_break["other"] == pytest.approx(10.0 - 14.5)  # async phases overlap the step
    assert pilot["step_breakdown_ratio_b1_over_b0"]["rollout"] == pytest.approx(5.5 / 4.0)
    assert pilot["step_breakdown_ratio_b1_over_b0"]["step"] == pytest.approx(1.27)

    row = pilot["decision_row"]
    assert row["final"] is False and "task 19" in row["waits_for"]
    assert row["within_margin"] is True
    assert row["steps_ratio"] == pytest.approx(first["B1"] / first["B0"])
    assert row["step_time_vs_native"] == pytest.approx(1.27)
    assert row["break_even_step_saving"] == pytest.approx(P.break_even_step_fraction(1.27))
    if expected_time <= view.faster_time_ratio:
        expected = "confirm_arm"
    elif first["B1"] / first["B0"] <= view.fewer_steps_ratio:
        expected = "optimize_strict_first"
    else:
        expected = "no_gain"
    assert row["provisional_outcome"] == expected
    assert pilot["arms"]["B1"]["consistency"]["verdict"] == "PASS"
    assert pilot["arms"]["B1"]["ratio_decomposition"]["status"] == "absent"


def test_slower_strict_arm_is_not_faster_in_time(view, tmp_path):
    b0, b1 = _pair(view, b1_step=30.0)
    pilot = R.build_pilot_report([b0, b1], view, run_dirs=_dirs(tmp_path, b0, b1))
    row = pilot["decision_row"]
    assert row["faster_in_time"] is False
    assert row["provisional_outcome"] in ("optimize_strict_first", "no_gain")


def test_censored_arm_is_kept(view, tmp_path):
    b0, b1 = _pair(view)
    flat = [0.2, 0.25] + [0.3] * 9
    b1 = _record(view, "pilot_a-B1-s1", "B1", flat, step_s=12.7, rollout_s=5.5, lag0=0.38,
                 mismatch_rate=0.0)  # fmt: skip
    pilot = R.build_pilot_report([b0, b1], view, run_dirs=_dirs(tmp_path, b0, b1))
    ttt = pilot["time_to_target"][view.primary]
    assert ttt["B1"] is None and ttt["censored"] == ["B1"]
    row = pilot["decision_row"]
    assert row["within_margin"] is False and row["time_ratio"] is None
    assert row["provisional_outcome"] == "no_gain"


def test_missing_gate_mismatch_and_deviations_are_problems(view, tmp_path):
    b0, b1 = _pair(view)
    b1["deviations_from_protocol"] = {"steps": 3}
    pilot = R.build_pilot_report(
        [b0, b1], view, run_dirs=_dirs(tmp_path, b0, b1, matched=False, gate="FAIL")
    )
    problems = " ".join(pilot["problems"])
    assert "zero-mismatch gate: FAIL" in problems
    assert "matched-controls check" in problems
    assert "deviates from the protocol" in problems
    assert pilot["arms"]["B1"]["ratio_decomposition"]["pure_policy_lag"] is False
    no_dirs = R.build_pilot_report([b0, b1], view)
    assert any("not measured" in p for p in no_dirs["problems"])
    assert no_dirs["arms"]["B1"]["ratio_decomposition"]["strict_gate"] == "not measured"


def test_round1_fixtures_through_capture(view, tmp_path):
    """Round-1 Y3 (fused native) and Y2 (strict), both async, as a 10-update pilot."""

    dirs = {}
    for name, arm in (("Y3-async-native-fused", "B0"), ("Y2-async-rlk-round1", "B1")):
        run = tmp_path / name
        (run / "launch").mkdir(parents=True)
        shutil.copy(ROUND1 / name / "stats.jsonl", run / "launch" / "stats.jsonl")
        spec = json.loads((ROUND1 / name / "run_spec.json").read_text())
        spec.update(phase="pilot_a", n_gpus=8)
        (run / "run_spec.json").write_text(json.dumps(spec))
        (run / "launch" / "run.json").write_text(json.dumps({"returncode": 0}))
        capture.write_record(run, capture.capture(run))
        dirs[name] = run
    records = [json.loads((d / "run_record.json").read_text()) for d in dirs.values()]
    pilot = R.build_pilot_report(records, view, run_dirs=dirs)
    ratio = pilot["step_breakdown_ratio_b1_over_b0"]
    assert ratio["step"] == pytest.approx(20.90 / 16.52, abs=0.01)  # published 1.26-1.27x
    assert ratio["train_step"] > 1.0  # strict training path is slower
    # Round-1 stats predate the non-finite, mixed-sequence and maximum counters: zero
    # same-version mismatches, but the gate fails as not measured, and the report says so.
    gate = pilot["arms"]["B1"]["consistency"]
    assert gate["verdict"] == "FAIL" and gate["same_version_mismatch"] == 0
    assert any("nonfinite_tokens not measured" in p for p in gate["problems"])
    assert "B1 same-version zero-mismatch gate: FAIL" in pilot["problems"]
    assert pilot["arms"]["B0"]["consistency"]["same_version_mismatch_rate"] > 0.5
    ratio = {a: pilot["arms"][a]["ratio_decomposition"] for a in ("B0", "B1")}
    assert all(r["status"] == "absent" for r in ratio.values())
    assert ratio["B0"]["regime"] == R.REGIME_NATIVE
    assert ratio["B1"]["regime"] == R.REGIME_STRICT_GATE_FAILED
    assert ratio["B1"]["strict_gate"] == "FAIL"
    assert ratio["B1"]["pure_policy_lag"] is False
    assert "pure policy lag" not in R.render_markdown(pilot, view)
    lag0 = {a: pilot["arms"][a]["realized_staleness"]["lag0_fraction"] for a in ("B0", "B1")}
    assert 0.35 < lag0["B0"] < 0.45 and 0.35 < lag0["B1"] < 0.45
    # no evaluations in the fixtures: no target, no decision
    assert pilot["decision_row"]["steps_ratio"] is None
    assert any("matched-controls check: missing" in p for p in pilot["problems"])


@pytest.mark.skipif(importlib.util.find_spec("matplotlib") is None, reason="needs matplotlib")
def test_write_and_cli(view, tmp_path):
    b0, b1 = _pair(view)
    dirs = _dirs(tmp_path, b0, b1)
    for record in (b0, b1):
        (dirs[record["run_id"]] / "run_record.json").write_text(json.dumps(record))
    out = tmp_path / "report"
    assert R.main(["--runs", *map(str, dirs.values()), "--out", str(out)]) == 0
    text = (out / "PILOT_A.md").read_text()
    for heading in (
        "Time to target",
        "Step-time breakdown",
        "Realized staleness",
        "Same-version consistency",
        "Matched controls",
        "Ratio decomposition",
        "Pilot decision row (partial: B1 only)",
    ):
        assert heading in text, heading  # fmt: skip
    assert "| B1 | pilot_a-B1-s1 | prototype | completed |" in text
    saved = json.loads((out / "pilot_a.json").read_text())
    assert saved["schema"] == R.SCHEMA and "_base" not in saved
    for name in (
        "REPORT.md",
        "per_eval.csv",
        "per_step.csv",
        "pilot_a_curves.csv",
        "figures/pilot_a_overview.png",
        f"figures/heldout_{view.primary}.png",
    ):
        assert (out / name).is_file(), name  # fmt: skip
    header = (out / "pilot_a_curves.csv").read_text().splitlines()[0]
    assert "generated_tokens" in header and "gpu_hours" in header and "wall_clock_h" in header


def test_ratio_decomposition_measured_b0_vs_b1(view, tmp_path):
    """Task 13 measured: exact means and steps, distinct regimes, side-by-side rendering."""

    b0, b1 = _pair(view)
    for step in b0["steps"]:  # native: the stale metric can be smaller than same-version
        step["same_version_ratio_abs_dev"] = 0.4
        step["stale_ratio_abs_dev"] = 0.2
    for step in b1["steps"]:  # strict: same-version is 0, stale is pure policy lag
        step["same_version_ratio_abs_dev"] = 0.0
        step["stale_ratio_abs_dev"] = 0.2
    gate = {"verdict": "PASS", "expect": "strict"}
    r0, r1 = R.ratio_decomposition(b0), R.ratio_decomposition(b1, consistency=gate)
    n = len(b0["steps"])
    assert r0["status"] == r1["status"] == "measured"
    assert r0["same_version_ratio_abs_dev"] == {
        "mean": pytest.approx(0.4),
        "steps": n,
        "nonfinite_steps": 0,
    }
    assert r0["stale_ratio_abs_dev"] == {
        "mean": pytest.approx(0.2),
        "steps": n,
        "nonfinite_steps": 0,
    }
    assert r1["same_version_ratio_abs_dev"]["mean"] == pytest.approx(0.0)
    assert r1["stale_ratio_abs_dev"]["mean"] == pytest.approx(0.2)
    assert r1["stale_ratio_abs_dev"]["steps"] == n
    assert r1["stale_ratio_abs_dev"]["nonfinite_steps"] == 0
    assert r0["regime"] == R.REGIME_NATIVE and r1["regime"] == R.REGIME_STRICT
    assert r1["strict_gate"] == "PASS" and r1["pure_policy_lag"] is True

    pilot = R.build_pilot_report([b0, b1], view, run_dirs=_dirs(tmp_path, b0, b1))
    section = R.render_markdown(pilot, view).split("## Ratio decomposition (task 13)", 1)[1]
    assert (
        "| arm | regime | same-version ratio dev | same-version steps | "
        "same-version nonfinite steps | stale ratio dev | stale steps | stale nonfinite steps "
        "| status |" in section
    )
    assert "never subtracted" in section and "disjoint token sets" in section
    assert "pure policy lag" in section
    assert "mixes policy lag with numerical mismatch" in section
    assert "B1 strict consistency gate: PASS" in section
    # stale < same-version is rendered as-is: no stale-minus-same-version subtraction.
    assert f"| B0 | {R.REGIME_NATIVE} | 0.400 | {n} | 0 | 0.200 | {n} | 0 | measured |" in section
    assert f"| B1 | {R.REGIME_STRICT} | 0.000 | {n} | 0 | 0.200 | {n} | 0 | measured |" in section


def test_ratio_decomposition_partial_when_stale_is_absent(view):
    """All tokens same-version: the stale metric is never logged, so status is partial."""

    b1 = _record(view, "pilot_a-B1-s1", "B1", B1_SCORES, step_s=12.7, rollout_s=5.5,
                 lag0=1.0, mismatch_rate=0.0)  # fmt: skip
    for step in b1["steps"]:
        step["same_version_ratio_abs_dev"] = 0.0
    gate = {"verdict": "PASS", "expect": "strict"}
    ratio = R.ratio_decomposition(b1, consistency=gate)
    assert ratio["status"] == "partial"
    n = len(b1["steps"])
    assert ratio["same_version_ratio_abs_dev"] == {
        "mean": pytest.approx(0.0),
        "steps": n,
        "nonfinite_steps": 0,
    }
    assert ratio["stale_ratio_abs_dev"] == {
        "mean": None,
        "steps": 0,
        "nonfinite_steps": 0,
    }
    assert ratio["regime"] == R.REGIME_STRICT


def test_ratio_regime_covers_arms():
    pass_gate = {"verdict": "PASS", "expect": "strict"}
    fail_gate = {"verdict": "FAIL", "expect": "strict"}
    missing = R.ratio_decomposition({"arm": "b1", "steps": []})
    assert missing["regime"] == R.REGIME_STRICT_GATE_UNVERIFIED
    assert missing["strict_gate"] == "not measured" and missing["pure_policy_lag"] is False
    assert (
        R.ratio_decomposition({"arm": "b1", "steps": []}, consistency=pass_gate)["regime"]
        == R.REGIME_STRICT
    )
    assert (
        R.ratio_decomposition({"arm": "b1", "steps": []}, consistency=fail_gate)["regime"]
        == R.REGIME_STRICT_GATE_FAILED
    )
    observed = R.ratio_decomposition(
        {"arm": "b1", "steps": []}, consistency={"verdict": "OBSERVED", "expect": "observe"}
    )
    assert observed["regime"] == R.REGIME_STRICT_GATE_UNVERIFIED
    assert observed["strict_gate"] == "OBSERVED" and observed["pure_policy_lag"] is False
    assert R.ratio_decomposition({"arm": "B2", "steps": []})["regime"] == R.REGIME_RELAXED
    assert R.ratio_decomposition({"arm": "B0", "steps": []})["regime"] == R.REGIME_NATIVE
    assert (
        R.ratio_decomposition({"arm": "B0+", "steps": []})["regime"] == R.REGIME_NATIVE_CORRECTION
    )
    assert R.ratio_decomposition({"arm": "B9", "steps": []})["regime"] == R.REGIME_UNKNOWN
    assert R.ratio_decomposition({"steps": []})["regime"] == R.REGIME_UNKNOWN
    assert R.ratio_decomposition({"steps": []})["status"] == "absent"


def test_ratio_decomposition_preserves_nonfinite_flags(view, tmp_path):
    """Capture's non-finite flags survive into pilot_a.json and PILOT_A.md."""

    b0, b1 = _pair(view)
    n = len(b1["steps"])
    for step in b1["steps"][:2]:
        step["same_version_ratio_abs_dev_nonfinite"] = True
        step["stale_ratio_abs_dev_nonfinite"] = True
    for step in b1["steps"][2:]:
        step["same_version_ratio_abs_dev"] = 0.0
        step["stale_ratio_abs_dev"] = 0.2
    gate = {"verdict": "PASS", "expect": "strict"}
    ratio = R.ratio_decomposition(b1, consistency=gate)
    assert ratio["same_version_ratio_abs_dev"] == {
        "mean": pytest.approx(0.0),
        "steps": n - 2,
        "nonfinite_steps": 2,
    }
    assert ratio["stale_ratio_abs_dev"] == {
        "mean": pytest.approx(0.2),
        "steps": n - 2,
        "nonfinite_steps": 2,
    }
    assert ratio["status"] == "measured"

    pilot = R.build_pilot_report([b0, b1], view, run_dirs=_dirs(tmp_path, b0, b1))
    saved = pilot["arms"]["B1"]["ratio_decomposition"]
    assert saved["same_version_ratio_abs_dev"]["nonfinite_steps"] == 2
    assert saved["stale_ratio_abs_dev"]["nonfinite_steps"] == 2
    section = R.render_markdown(pilot, view).split("## Ratio decomposition (task 13)", 1)[1]
    assert (
        f"| B1 | {R.REGIME_STRICT} | 0.000 | {n - 2} | 2 | 0.200 | {n - 2} | 2 | measured |"
        in section
    )

    all_nonfinite = _record(
        view,
        "pilot_a-B1-s1",
        "B1",
        B1_SCORES,
        step_s=12.7,
        rollout_s=5.5,
        lag0=0.38,
        mismatch_rate=0.0,
    )
    for step in all_nonfinite["steps"]:
        step["same_version_ratio_abs_dev_nonfinite"] = True
        step["stale_ratio_abs_dev_nonfinite"] = True
    missing = R.ratio_decomposition(all_nonfinite, consistency=gate)
    n_all = len(all_nonfinite["steps"])
    assert missing["status"] == "nonfinite"
    assert missing["same_version_ratio_abs_dev"]["mean"] is None
    assert missing["stale_ratio_abs_dev"]["mean"] is None
    assert missing["same_version_ratio_abs_dev"]["nonfinite_steps"] == n_all


def test_pure_policy_lag_is_conditional_on_b1_strict_gate(view, tmp_path):
    """Only a PASS strict gate permits the pure policy-lag interpretation for B1."""

    b0, b1 = _pair(view)
    cases = {}
    for name, gate in (("pass", "PASS"), ("fail", "FAIL"), ("missing", None)):
        root = tmp_path / name
        root.mkdir()
        cases[name] = R.build_pilot_report([b0, b1], view, run_dirs=_dirs(root, b0, b1, gate=gate))

    passed = cases["pass"]
    passed_ratio = passed["arms"]["B1"]["ratio_decomposition"]
    assert passed_ratio["regime"] == R.REGIME_STRICT
    assert passed_ratio["strict_gate"] == "PASS"
    assert passed_ratio["pure_policy_lag"] is True
    passed_md = R.render_markdown(passed, view)
    passed_section = passed_md.split("## Ratio decomposition (task 13)", 1)[1]
    assert "pure policy lag" in passed_section
    assert "B1 strict consistency gate: PASS" in passed_section

    failed = cases["fail"]
    failed_ratio = failed["arms"]["B1"]["ratio_decomposition"]
    assert failed_ratio["regime"] == R.REGIME_STRICT_GATE_FAILED
    assert failed_ratio["strict_gate"] == "FAIL"
    assert failed_ratio["pure_policy_lag"] is False
    failed_md = R.render_markdown(failed, view)
    failed_section = failed_md.split("## Ratio decomposition (task 13)", 1)[1]
    assert "pure policy lag" not in failed_section
    assert "B1 strict consistency gate: FAIL" in failed_section
    assert "not policy-lag-only" in failed_section

    missing = cases["missing"]
    missing_ratio = missing["arms"]["B1"]["ratio_decomposition"]
    assert missing_ratio["regime"] == R.REGIME_STRICT_GATE_UNVERIFIED
    assert missing_ratio["strict_gate"] == "not measured"
    assert missing_ratio["pure_policy_lag"] is False
    missing_md = R.render_markdown(missing, view)
    missing_section = missing_md.split("## Ratio decomposition (task 13)", 1)[1]
    assert "pure policy lag" not in missing_section
    assert "B1 strict consistency gate: not measured" in missing_section
    assert "not policy-lag-only" in missing_section


def test_ratio_decomposition_absent_on_old_fixtures(tmp_path):
    """Seed-3 pilot-a fixtures predate task 13: absent, no exception."""

    for run_name in ("pilot_a-B0-s3", "pilot_a-B1-s3"):
        run = tmp_path / run_name
        (run / "launch").mkdir(parents=True)
        shutil.copy(SEED3 / run_name / "stats.jsonl", run / "launch" / "stats.jsonl")
        ratio = R.ratio_decomposition(capture.capture(run))
        assert ratio["status"] == "absent"
        assert ratio["same_version_ratio_abs_dev"] == {
            "mean": None,
            "steps": 0,
            "nonfinite_steps": 0,
        }
        assert ratio["stale_ratio_abs_dev"] == {
            "mean": None,
            "steps": 0,
            "nonfinite_steps": 0,
        }
