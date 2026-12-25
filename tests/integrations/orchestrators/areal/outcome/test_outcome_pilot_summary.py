# SPDX-License-Identifier: Apache-2.0
"""Pilot summary (task 19) on synthetic B0/B1/B2 runs: every decision-table row (CPU)."""

from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path

import pytest

from rl_engine.integrations.orchestrators.areal.experiments.outcome import pilot_summary
from rl_engine.integrations.orchestrators.areal.experiments.outcome.protocol_view import load_view
from rl_engine.runtime.groups import PROVISIONAL_GROUP_PRESETS, GroupSwitchPlan

pytestmark = pytest.mark.unit

STEPS = 300
STARTUP = 400.0


@pytest.fixture(scope="module")
def view():
    return load_view()


def ramp(reach: float, start: float = 0.40, final: float = 0.60):
    """Score that rises linearly from ``start`` to ``final`` at update ``reach``, then stays."""

    return lambda u: start + (final - start) * min(u / reach, 1.0)


def record(view, arm, score, *, step_s=10.0, seed=1, status="completed", steps=STEPS,
           phase=None, lag0=0.4, mode="async", sv=None, deviations=None):  # fmt: skip
    phase = phase or pilot_summary.PHASE_OF_ARM.get(arm, "full_async")
    rows, clock = [], 0.0
    for u in range(1, steps + 1):
        clock += step_s
        row = {
            "updates": u, "global_step": u - 1, "duration_s": step_s, "excluded_s": 0.0,
            "train_clock_s": clock, "launch_clock_s": clock + STARTUP, "generated_tokens": 1e5,
            "cum_generated_tokens": 1e5 * u, "reward": 0.1, "grad_norm": 1.0, "entropy": 1.0,
            "train_accuracy": 0.5,
            "timeperf": {"rollout": 0.6 * step_s, "train_step": 0.3 * step_s,
                         "recompute_logp": 0.05 * step_s, "update_weights": 0.05 * step_s},
        }  # fmt: skip
        if sv is not None:
            row.update(same_version_tokens=1000.0, same_version_mismatch=1000.0 * sv)
        rows.append(row)
    evals = {}
    for bench in view.benchmark_ids:
        f = score if bench == view.primary else (lambda u: 0.1)
        evals[bench] = [{"updates": u, "score": f(u)} for u in range(0, steps + 1, view.cadence)]
    return {
        "run_id": f"{phase}-{arm}-s{seed}", "arm": arm, "mode": mode, "phase": phase, "seed": seed,
        "status": status, "n_gpus": 8, "steps_planned": STEPS, "steps_completed": steps,
        "startup_s": STARTUP, "steps": rows, "evals": evals,
        "realized_staleness": {"lag0_fraction": lag0, "mean_lag": 1 - lag0},
        "deviations_from_protocol": deviations or {},
        "revisions": {"areal": {"commit": "a" * 40}, "rl_kernel": {"git": {"commit": "b" * 40}},
                      "packages": {"vllm": "0.11.0"}},
    }  # fmt: skip


def runs(*records, selection=None, evidence=None, gates=None):
    out = []
    for r in records:
        run = pilot_summary.PilotRun(r, r["run_id"])
        if r["arm"] == "B2":
            run.selection, run.evidence = selection, evidence
        run.gate = (gates or {}).get(r["arm"])
        out.append(run)
    return out


B0 = ramp(190)  # target 0.56 first sustained at update 160 (time 1600 s + start-up)


def summarize(view, *records, **kwargs):
    return pilot_summary.build_summary(runs(*records, **kwargs), view, seed=1)


# --------------------------------------------------------------------------- decision table


def test_row1_confirm_arm(view):
    s = summarize(view, record(view, "B0", B0), record(view, "B1", ramp(95), step_s=12.0),
                  record(view, "B2", ramp(190), step_s=10.5))  # fmt: skip
    d = s["decision"]
    assert d["outcome"] == "confirm_arm" and d["arms"] == ["B1"]
    assert d["next_runs"]["phase"] == "full_async" and "B1" in d["next_runs"]["arms"]
    results = {r["arm"]: r for r in d["results"]}
    assert results["B1"]["steps_ratio"] == pytest.approx(80 / 160)
    assert results["B1"]["time_ratio"] == pytest.approx((80 * 12 + STARTUP) / (160 * 10 + STARTUP))
    assert "missing arm" not in " ".join(d["provisional"])


def test_row2_confirm_relaxed_first(view):
    s = summarize(view, record(view, "B0", B0), record(view, "B1", ramp(155), step_s=14.0),
                  record(view, "B2", ramp(155), step_s=10.5))  # fmt: skip
    d = s["decision"]
    assert d["outcome"] == "confirm_relaxed_first" and d["arms"] == ["B2"]
    assert d["next_runs"]["arms"] == ["B0", "B0+", "B2"]
    assert "strict" in d["next_runs"]["note"]


def test_row3_optimize_strict_first(view):
    s = summarize(view, record(view, "B0", B0), record(view, "B1", ramp(155), step_s=14.0),
                  record(view, "B2", ramp(190), step_s=11.0))  # fmt: skip
    d = s["decision"]
    assert d["outcome"] == "optimize_strict_first" and d["arms"] == ["B1"]
    assert "task 22" in d["next_runs"]["phase"]


def test_row4_no_gain_none_faster(view):
    s = summarize(view, record(view, "B0", B0), record(view, "B1", ramp(190), step_s=12.0),
                  record(view, "B2", ramp(190), step_s=11.0))  # fmt: skip
    d = s["decision"]
    assert d["outcome"] == "no_gain" and d["arms"] == []
    # The protocol: B0 and the most promising arm. B2 is closer to a gain (shorter steps).
    assert d["next_runs"]["seeds"] == [2, 3] and d["next_runs"]["arms"] == ["B0", "B2"]
    assert "most promising arm, B2 (lowest time-to-target ratio)" in d["next_runs"]["note"]
    comment = pilot_summary.render_comment(s, view)
    assert "`no_gain`" in comment  # negative results are published as such


def test_most_promising_arm_is_the_lowest_time_ratio(view):
    faster_b1 = summarize(view, record(view, "B0", B0), record(view, "B1", ramp(190), step_s=11.0),
                          record(view, "B2", ramp(190), step_s=12.0))  # fmt: skip
    assert faster_b1["decision"]["next_runs"]["arms"] == ["B0", "B1"]
    only_b1 = summarize(view, record(view, "B0", B0), record(view, "B1", ramp(190), step_s=12.0))
    assert only_b1["decision"]["next_runs"]["arms"] == ["B0", "B1"]
    # Neither arm reaches the target: the lower step ratio does not exist either, so B1 first.
    never = summarize(view, record(view, "B0", B0), record(view, "B1", ramp(190, final=0.45)),
                      record(view, "B2", ramp(190, final=0.45)))  # fmt: skip
    nxt = never["decision"]["next_runs"]
    assert nxt["arms"] == ["B0", "B1"]
    assert "B1 (no arm has a time- or steps-to-target ratio" in nxt["note"]
    assert "lowest" not in nxt["note"]


def test_most_promising_names_what_it_was_chosen_by():
    def item(arm, time, steps):
        return {"arm": arm, "time_ratio": time, "steps_ratio": steps}

    ran = ["B0", "B1", "B2"]
    best = pilot_summary.most_promising
    assert best([item("B1", 1.3, 1.0), item("B2", 1.2, 1.1)], ran) == (
        "B2", "lowest time-to-target ratio")  # fmt: skip
    # One arm is censored: the other has the only ratio.
    assert best([item("B1", None, None), item("B2", 1.2, 1.1)], ran) == (
        "B2", "lowest time-to-target ratio")  # fmt: skip
    arm, reason = best([item("B1", None, 1.2), item("B2", None, 1.1)], ran)
    assert arm == "B2" and reason.startswith("lowest steps-to-target ratio")
    assert best([], ["B0"]) is None


def test_targets_come_from_b0_only(view):
    """B1's step-0 score does not stand in for a B0 run that has none."""

    b0 = record(view, "B0", B0)
    for points in b0["evals"].values():
        points[:] = [p for p in points if p["updates"] > 0]
    s = summarize(view, b0, record(view, "B1", ramp(95), step_s=12.0))
    assert s["targets"][view.primary] is None
    assert s["target_notes"][view.primary] == "no B0 step-0 or final-window score"


def test_row4_no_gain_outside_margin(view):
    def peak_then_drop(u):  # reaches the target early, ends 0.05 below B0
        return 0.62 if 60 <= u <= 150 else (0.40 + 0.22 * u / 60 if u < 60 else 0.55)

    s = summarize(view, record(view, "B0", B0), record(view, "B1", peak_then_drop, step_s=10.0),
                  record(view, "B2", ramp(190), step_s=11.0))  # fmt: skip
    d = s["decision"]
    results = {r["arm"]: r for r in d["results"]}
    assert results["B1"]["within_margin"] is False and results["B1"]["time_ratio"] < 0.95
    assert d["outcome"] == "no_gain"
    row = next(r for r in s["rows"] if r["arm"] == "B1")
    assert row["quality"][view.primary]["within_margin"] is False


# --------------------------------------------------------------------------- missing / censored


def test_missing_b2_still_decides_but_provisional(view):
    s = summarize(view, record(view, "B0", B0), record(view, "B1", ramp(95), step_s=12.0))
    assert s["decision"]["outcome"] == "confirm_arm" and s["missing_arms"] == ["B2"]
    assert "missing arm(s): B2" in s["decision"]["provisional"]
    table = pilot_summary.table_lines(s, view)
    assert any(line.startswith("| Relaxed (async) | not run") for line in table)


def test_missing_b0_gives_no_decision(view):
    s = summarize(view, record(view, "B1", ramp(95)), record(view, "B2", ramp(95)))
    assert s["decision"]["outcome"] is None
    assert s["decision"]["next_runs"]["note"].startswith("no decision")
    assert "missing arm(s): B0" in s["decision"]["provisional"]
    assert "Pilot decision: none" in pilot_summary.render_markdown(s, view)


def test_nothing_given(view):
    s = pilot_summary.build_summary([], view)
    assert s["decision"]["outcome"] is None and s["missing_arms"] == ["B0", "B1", "B2"]
    pilot_summary.render_comment(s, view)


def test_censored_b0_is_reported(view):
    def late(u):  # B0 rises only for the last two evaluations: never sustained
        return 0.60 if u >= 290 else 0.40

    s = summarize(view, record(view, "B0", late), record(view, "B1", ramp(95)),
                  record(view, "B2", ramp(95)))  # fmt: skip
    assert s["arms"]["B0"]["hit"][view.primary] is None
    assert s["decision"]["outcome"] == "no_gain"  # #906's pilot rule: no ratio without B0
    assert any("B0 did not reach" in p for p in s["decision"]["provisional"])


def test_failed_arm_is_kept_and_censored(view):
    s = summarize(view, record(view, "B0", B0),
                  record(view, "B1", ramp(95), status="failed", steps=70),
                  record(view, "B2", ramp(190), step_s=11.0))  # fmt: skip
    b1 = s["arms"]["B1"]
    assert b1["status"] == "failed" and b1["steps"] == [70, STEPS]
    assert b1["hit"][view.primary] is None  # 70 updates: not sustained before the end
    assert any("B1 run" in p and "failed" in p for p in s["decision"]["provisional"])


def test_uninformative_target(view):
    flat = ramp(190, final=0.42)  # B0 gains 0.02 < min_b0_gain
    s = summarize(view, record(view, "B0", flat), record(view, "B1", ramp(95)))
    assert s["targets"][view.primary] is None
    d = s["decision"]  # Targets, rule 4: revise the protocol, do not run seeds 2 and 3
    assert d["outcome"] == "uninformative" and d["arms"] == []
    assert "revise the protocol" in d["next"] and "revise the protocol" in d["next_runs"]["note"]
    assert d["next_runs"]["seeds"] == [] and d["next_runs"]["arms"] == []
    assert "`uninformative`" in pilot_summary.render_comment(s, view)
    assert any("no math500 target" in p for p in s["decision"]["provisional"])


# --------------------------------------------------------------------------- B2, B0+, selection


def _b2_files(deviates: bool):
    consistency = {
        "preset": {"name": "relaxed-dense-v0", "version": "0.1.0", "sha256": "c" * 64,
                   "error_bounds": {"p99": 1e-3}},
        "rl_kernel_groups": ["G1", "G3", "G4"], "native_groups": ["G2", "G5"],
        "groups": {"G1": "rl_kernel", "G2": "native", "G3": "rl_kernel", "G4": "rl_kernel",
                   "G5": "native"},
    }  # fmt: skip
    evidence = {"status": "deviated" if deviates else "as_preset",
                "deviates_from_preset": deviates,
                "reasons": ["G4 rollout: 1 fallback(s) to native"] if deviates else [],
                "evidence_missing": []}  # fmt: skip
    return consistency, evidence


def test_b2_preset_identity_and_deviation(view):
    consistency, evidence = _b2_files(deviates=True)
    s = summarize(view, record(view, "B0", B0), record(view, "B1", ramp(190), step_s=12.0),
                  record(view, "B2", ramp(155), step_s=10.5), selection=consistency,
                  evidence=evidence)  # fmt: skip
    preset = s["arms"]["B2"]["preset"]
    assert preset["name"] == "relaxed-dense-v0" and preset["bitwise_claim"] is False
    assert (
        preset["deviates_from_preset"]
        and "B2 preset adherence: deviated" in s["decision"]["provisional"]
    )
    table = "\n".join(pilot_summary.table_lines(s, view))
    assert "| Relaxed ‡ (async)" in table
    detail = "\n".join(pilot_summary.arm_detail_lines(s))
    assert "relaxed `relaxed-dense-v0` 0.1.0" in detail and "not bitwise" in detail


def test_b2_without_selection_file_is_flagged(view):
    s = summarize(view, record(view, "B0", B0), record(view, "B2", ramp(155), step_s=10.5))
    assert s["arms"]["B2"]["preset"]["adherence"] == "no_selection"


def test_b2_provisional_preset_record_matches_pilot_summary_contract(view):
    provisional = PROVISIONAL_GROUP_PRESETS["relaxed-dense-v0"]
    plan = GroupSwitchPlan.resolve("relaxed", preset="relaxed-dense-v0")
    selection = plan.to_preset_selection_record()
    assert selection == provisional.to_preset_selection_record()
    evidence = {
        "preset": {"sha256": provisional.sha256},
        "status": "as_preset",
        "deviates_from_preset": False,
        "reasons": [],
        "evidence_missing": [],
    }
    s = summarize(
        view,
        record(view, "B0", B0),
        record(view, "B1", ramp(190), step_s=12.0),
        record(view, "B2", ramp(155), step_s=10.5),
        selection=selection,
        evidence=evidence,
    )
    preset = s["arms"]["B2"]["preset"]
    assert preset["problems"] == []
    assert preset["name"] == "relaxed-dense-v0"
    assert preset["version"] == "0.1.0-provisional"
    assert preset["sha256"] == provisional.sha256
    assert preset["rl_kernel_groups"] == ["G1", "G3", "G4"]
    assert preset["native_groups"] == ["G2", "G5"]
    assert preset["error_bounds"] == {}
    assert preset["adherence"] == "as_preset"
    assert preset["bitwise_claim"] is False
    assert s["arms"]["B2"]["bitwise"] == "not bitwise (relaxed)"
    detail = "\n".join(pilot_summary.arm_detail_lines(s))
    assert "relaxed `relaxed-dense-v0` 0.1.0-provisional" in detail
    assert "not bitwise (relaxed)" in detail


def test_b0_plus_shown_but_not_decided(view):
    plus = record(view, "B0+", ramp(95), step_s=9.0, phase="full_async")
    s = summarize(view, record(view, "B0", B0), record(view, "B1", ramp(190), step_s=12.0), plus)
    assert {r["arm"] for r in s["rows"]} == {"B0", "B0+", "B1"}
    assert [r["arm"] for r in s["decision"]["results"]] == ["B1"]
    assert s["decision"]["outcome"] == "no_gain"


def test_selection_excludes_and_keeps_reruns(view):
    wrong_seed = record(view, "B1", ramp(95), seed=2)
    wrong_phase = record(view, "B2", ramp(95), phase="pilot_a")
    wrong_phase["run_id"] = "b2-in-pilot-a"
    failed = record(view, "B1", ramp(95), status="failed", steps=40)
    failed["run_id"] = "pilot_a-B1-s1-first"
    s = summarize(view, record(view, "B0", B0), record(view, "B1", ramp(95)), wrong_seed,
                  wrong_phase, failed)  # fmt: skip
    assert s["arms"]["B1"]["run_id"] == "pilot_a-B1-s1"
    assert [r["run_id"] for r in s["reported_only"]] == ["pilot_a-B1-s1-first"]
    reasons = {e["run_id"]: e["reason"] for e in s["excluded"]}
    assert "seed 2" in reasons["pilot_a-B1-s2"] and "pilot_b" in reasons["b2-in-pilot-a"]


def test_protocol_deviation_and_staleness_confound_make_it_provisional(view):
    s = summarize(view, record(view, "B0", B0),
                  record(view, "B1", ramp(95), lag0=0.8, deviations={"steps": 20}))  # fmt: skip
    text = " ".join(s["decision"]["provisional"])
    assert "deviates from the protocol" in text and "realized staleness" in text


def test_same_version_mismatch_and_breakdown(view):
    s = summarize(view, record(view, "B0", B0, sv=0.6), record(view, "B1", ramp(95), sv=0.0))
    assert s["arms"]["B0"]["same_version_mismatch"]["rate"] == pytest.approx(0.6)
    assert s["arms"]["B1"]["same_version_mismatch"]["rate"] == 0.0
    breakdown = s["arms"]["B0"]["step_breakdown_s"]  # task 18's definition, shared with pilot a
    assert breakdown["rollout"] == pytest.approx(6.0) and breakdown["step"] == pytest.approx(10.0)


# --------------------------------------------------------------------------- run dirs, controls


def _write_run(
    root: Path,
    rec: dict,
    *,
    spec_overrides=None,
    rlk="b" * 40,
    code=None,
    name=None,
    launched="2026-01-01T00:00:00Z",
    config=None,
    git=None,
) -> Path:
    """A run directory; ``name`` differs from the run id for a second launch of the same run."""

    run_dir = root / (name or rec["run_id"])
    (run_dir / "launch").mkdir(parents=True)
    trial = f"{rec['run_id']}-{launched[:19].replace('-', '').replace(':', '')}"
    spec = {"run_id": rec["run_id"], "arm": rec["arm"], "phase": rec["phase"], "seed": 1,
            "steps": STEPS, "mode": "async", "model": "/x/model", "train_tp": 4,
            "config_overrides": {"gconfig.n_samples": 8, "actor.use_decoupled_loss": False},
            "extra_env": {}, "deviations_from_protocol": {}}  # fmt: skip
    spec.update(spec_overrides or {})
    rev = {"schema": "x", "created": launched, "areal": {"commit": "a" * 40, "dirty": False},
           "rl_kernel": {"git": {"commit": rlk, "dirty": False, **(git or {})},
                         "c_ext": {"sha256_16": "c" * 16}},
           "packages": {"vllm": "0.11.0"},
           "gpus": {"visible": 8, "models": ["NVIDIA H100 80GB HBM3"]}}  # fmt: skip
    code = code or {"grader": "g" * 16, "software.csrc": "k" * 16, "software.backends": "b" * 16}
    layout = {"n_nodes": 2, "n_gpus_per_node": 4, "train_tp": 4, "rollout_tp": 4,
              "max_offpolicyness": 1}  # fmt: skip
    rec = {**rec, "revisions": rev, "layout": layout}
    settings = {"trial_name": trial, "seed": 1, "gconfig": {"n_samples": 8}, **(config or {})}
    (run_dir / "launch" / "config.yaml").write_text(json.dumps(settings))  # JSON is YAML
    for file, payload in (
        ("launch/run.json", {"trial_name": trial}),
        ("run_spec.json", spec),
        ("revisions.json", rev),
        ("run_record.json", rec),
        ("code_fingerprint.json", code),
        (
            "arm.json",
            {"name": rec["arm"], "launcher": "relaxed" if rec["arm"] == "B2" else "proto"},
        ),
    ):
        (run_dir / file).write_text(json.dumps(payload))
    return run_dir


def test_run_dirs_controls_and_written_files(view, tmp_path):
    root = tmp_path / "runs"
    b0 = _write_run(root, record(view, "B0", B0))
    b1 = _write_run(
        root,
        record(view, "B1", ramp(95), step_s=12.0),
        spec_overrides={
            "config_overrides": {"gconfig.n_samples": 4, "actor.use_decoupled_loss": False}
        },
    )
    (b1 / "consistency.json").write_text(json.dumps(
        {"expect": "strict", "verdict": "PASS", "same_version_tokens": 5e6,
         "same_version_mismatch": 0.0, "same_version_mismatch_rate": 0.0, "problems": []}
    ))  # fmt: skip
    newer = {"grader": "g" * 16, "software.csrc": "k" * 16, "software.backends": "n" * 16}
    b2 = _write_run(root, record(view, "B2", ramp(155), step_s=10.5), rlk="d" * 40, code=newer,
                    spec_overrides={"extra_env": {"RL_KERNEL_MODE": "relaxed"}})  # fmt: skip
    consistency, _ = _b2_files(False)
    (b2 / pilot_summary.PRESET_SELECTION_FILE).write_text(json.dumps(consistency))
    # no preset_evidence.json: adherence unverified
    loaded = [pilot_summary.load_run(p) for p in (b0, b1, b2)]
    s = pilot_summary.build_summary(loaded, view)
    b1_controls = s["arms"]["B1"]["controls"]
    assert b1_controls["ok"] is False and b1_controls["source"] == "redone"
    assert b1_controls["mismatched_controls"] == ["algorithm_and_hyperparameters"]
    assert s["arms"]["B1"]["bitwise"] == "bitwise: 0 of 5000000 same-version tokens differ"
    b2_controls = s["arms"]["B2"]["controls"]
    # phase, preset export, RL-Kernel revision and Python code: expected for B2, not mismatches
    assert b2_controls["ok"], b2_controls
    assert len(b2_controls["expected"]) == 6  # + the launcher
    assert s["arms"]["B2"]["bitwise"] == "not bitwise (relaxed)"
    assert s["arms"]["B2"]["preset"]["adherence"] == "no_evidence"
    assert any("B1 controls differ" in p for p in s["decision"]["provisional"])

    out = tmp_path / "summary"
    has_mpl = importlib.util.find_spec("matplotlib") is not None  # figures need matplotlib
    pilot_summary.write_summary(s, view, out, figures=has_mpl)
    for name in ("pilot_summary.json", "PILOT_SUMMARY.md", "comment-872.md"):
        assert (out / name).is_file()
    if has_mpl:
        for name in pilot_summary.FIGURE_FILES:
            assert (out / "figures" / name).stat().st_size > 10_000
    else:
        assert not (out / "figures").exists()
    comment = (out / "comment-872.md").read_text()
    assert "{{ASSET:pilot-heldout.png}}" in comment
    for text in (comment, (out / "PILOT_SUMMARY.md").read_text(),
                 (out / "pilot_summary.json").read_text()):  # fmt: skip
        assert str(tmp_path) not in text and "/x/" not in text  # no paths published


def test_b2_newer_kernels_are_expected_but_outcome_code_must_match(view, tmp_path):
    root = tmp_path / "runs"
    b0 = _write_run(root, record(view, "B0", B0))
    newer = {"grader": "g" * 16, "software.csrc": "z" * 16, "software.backends": "n" * 16}
    b2 = _write_run(root, record(view, "B2", ramp(155)), code=newer, rlk="d" * 40)
    rev = json.loads((b2 / "revisions.json").read_text())
    rev["rl_kernel"]["c_ext"] = {"sha256_16": "e" * 16}  # fresh build: its own _C
    (b2 / "revisions.json").write_text(json.dumps(rev))
    text = json.loads((b2 / "run_record.json").read_text())
    (b2 / "run_record.json").write_text(json.dumps({**text, "revisions": rev}))
    s = pilot_summary.build_summary([pilot_summary.load_run(p) for p in (b0, b2)], view)
    controls = s["arms"]["B2"]["controls"]
    assert controls["ok"], controls
    # launcher, phase, git commit, Python code, kernel sources and the built _C
    assert len(controls["expected"]) == 6
    other_grader = {**newer, "grader": "q" * 16}
    b2b = _write_run(root, {**record(view, "B2", ramp(155)), "run_id": "b2-other-grader"},
                     code=other_grader, rlk="d" * 40)  # fmt: skip
    s = pilot_summary.build_summary([pilot_summary.load_run(p) for p in (b0, b2b)], view)
    assert s["arms"]["B2"]["controls"]["ok"] is False
    for key in ("code.software.backends", "code.software.csrc", "arm.launcher",
                "revisions.rl_kernel.c_ext.sha256_16"):  # fmt: skip
        assert pilot_summary.b2_expected(key), key
    for key in ("code.software.baseline", "code.grader", "code.protocol", "revisions.areal.commit"):
        assert not pilot_summary.b2_expected(key), key


def test_b1_without_gate_is_unverified(view):
    s = summarize(view, record(view, "B0", B0), record(view, "B1", ramp(95), step_s=12.0))
    assert s["arms"]["B1"]["bitwise"] == "bitwise unverified (no strict gate result)"
    assert any("B1 bitwise unverified" in p for p in s["decision"]["provisional"])
    failed = {"B1": {"expect": "strict", "verdict": "FAIL", "same_version_tokens": 10.0,
                     "same_version_mismatch": 3.0, "same_version_mismatch_rate": 0.3}}  # fmt: skip
    s = summarize(view, record(view, "B0", B0), record(view, "B1", ramp(95)), gates=failed)
    assert s["arms"]["B1"]["bitwise"].startswith("strict gate FAILED (3")


def test_cli_end_to_end(view, tmp_path):
    root = tmp_path / "runs"
    dirs = [_write_run(root, record(view, "B0", B0)),
            _write_run(root, record(view, "B1", ramp(95), step_s=12.0))]  # fmt: skip
    assert pilot_summary.main(["--runs", *map(str, dirs), "--out", str(tmp_path / "o"),
                               "--no-figures"]) == 0  # fmt: skip
    payload = json.loads((tmp_path / "o" / "pilot_summary.json").read_text())
    assert payload["decision"]["outcome"] == "confirm_arm"


def test_frozen_targets_from_pilot_a_summary(view, tmp_path):
    seed1 = summarize(view, record(view, "B0", B0), record(view, "B1", ramp(95)))
    path = tmp_path / "pilot_summary.json"
    path.write_text(json.dumps({k: v for k, v in seed1.items() if not k.startswith("_")}))
    frozen = pilot_summary.frozen_targets_from(path, view)
    assert frozen.targets[view.primary] == pytest.approx(seed1["targets"][view.primary])
    assert frozen.source == "frozen from seed 1 B0 (pilot_a-B0-s1)"
    assert frozen.sha256 == hashlib.sha256(path.read_bytes()).hexdigest()

    # Seed 2's own B0 rises higher, so its own target would be higher than the frozen one.
    high = ramp(190, final=0.80)
    runs2 = runs(record(view, "B0", high, seed=2), record(view, "B1", ramp(95, final=0.80), seed=2))
    own = pilot_summary.build_summary(runs2, view, seed=2)
    held = pilot_summary.build_summary(runs2, view, seed=2, frozen=frozen)
    assert view.frozen_targets == {}  # the loaded protocol is not changed
    assert own["targets"][view.primary] > held["targets"][view.primary]
    assert held["targets"][view.primary] == pytest.approx(frozen.targets[view.primary])
    assert held["target_notes"][view.primary] == frozen.source
    assert held["targets_source"] == frozen.source and own["targets_source"] == "this seed's B0"
    assert "frozen from seed 1" in pilot_summary.render_markdown(held, view)


def test_no_gain_next_seeds_on_a_check_seed(view):
    s1 = summarize(view, record(view, "B0", B0), record(view, "B1", ramp(190), step_s=12.0))
    assert s1["decision"]["next_runs"]["seeds"] == [2, 3]
    runs2 = runs(record(view, "B0", B0, seed=2), record(view, "B1", ramp(190), step_s=12.0, seed=2))
    s2 = pilot_summary.build_summary(runs2, view, seed=2)
    nxt = s2["decision"]["next_runs"]
    assert nxt["seeds"] == [2, 3] and nxt["note"].startswith("seed 2 is part of that check")


def test_cli_frozen_targets_option(view, tmp_path):
    root = tmp_path / "runs"
    dirs = [
        _write_run(root, record(view, "B0", B0)),
        _write_run(root, record(view, "B1", ramp(95))),
    ]
    assert pilot_summary.main(["--runs", *map(str, dirs), "--out", str(tmp_path / "s1"),
                               "--no-figures"]) == 0  # fmt: skip
    assert pilot_summary.main(["--runs", *map(str, dirs), "--out", str(tmp_path / "s1f"),
                               "--no-figures", "--frozen-targets-from",
                               str(tmp_path / "s1" / "pilot_summary.json")]) == 0  # fmt: skip
    payload = json.loads((tmp_path / "s1f" / "pilot_summary.json").read_text())
    assert payload["targets_source"].startswith("frozen from seed 1")
