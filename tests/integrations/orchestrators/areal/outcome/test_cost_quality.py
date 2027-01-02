# SPDX-License-Identifier: Apache-2.0
"""Cost-to-quality report over synthetic multi-seed comparisons (CPU, task 21).

Runs are written as run directories and captured with the task 17 ``capture`` step
(``synthetic_comparison``), so the report reads real ``run_record.json`` files.
"""

from __future__ import annotations

import copy
import csv
import importlib.util
import json
from dataclasses import replace
from pathlib import Path

import pytest

from rl_engine.integrations.orchestrators.areal.experiments.outcome import cost_quality as CQ
from rl_engine.integrations.orchestrators.areal.experiments.outcome import cost_quality_render as R
from rl_engine.integrations.orchestrators.areal.experiments.outcome import cost_quality_stats as S
from rl_engine.integrations.orchestrators.areal.experiments.outcome import (
    publication_manifest as PM,
)
from rl_engine.integrations.orchestrators.areal.experiments.outcome.cost_quality_evidence import (
    rejected_by,
)
from rl_engine.integrations.orchestrators.areal.experiments.outcome.protocol_view import (
    ProtocolView,
    load_view,
)
from tests.integrations.orchestrators.areal.outcome import synthetic_comparison as SC
from tests.integrations.orchestrators.areal.outcome.synthetic_comparison import Arm

pytestmark = pytest.mark.unit
SEEDS = (1, 2, 3)


@pytest.fixture(scope="module")
def view():
    return load_view()


def _native(**changes):
    return [Arm("B0", seed, tau=SC.seed_tau(60, seed), **changes) for seed in SEEDS]


def _arm(name, tau=48.0, step_s=63.0, **changes):
    return [Arm(name, seed, tau=SC.seed_tau(tau, seed), step_s=step_s, **changes) for seed in SEEDS]


def _build(root: Path, view, arms, *, comparison=True, pilot=(), **comparison_extra):
    root.mkdir(parents=True, exist_ok=True)
    for arm in arms:
        SC.write_run(root, arm)
    if comparison:
        SC.write_comparison(root, list(arms), **comparison_extra)
    attempts = [CQ.load_attempt(p) for p in CQ.find_records([root])]
    pilots = [CQ.load_attempt(p).record for p in CQ.find_records(list(pilot))]
    loaded = CQ.load_comparison(root / "comparison.json")
    return CQ.build(attempts, view, comparison=loaded, pilot_records=pilots)


def _row(built, arm, phase="full_async"):
    group = next(g for g in built["groups"] if g["phase"] == phase)
    return next(r for r in group["arms"] if r["arm"] == arm)


# --------------------------------------------------------------------------- verdicts


def test_worthwhile_arm_is_recommended(tmp_path, view):
    built = _build(tmp_path, view, _native() + _arm("B2"))
    row = _row(built, "B2")
    result = row["verdict"]
    assert result["verdict"] == "worthwhile", result
    assert result["conditions"]["non_inferior"] == {"math500": True, "aime2024": True}
    assert row["recommendation"]["id"] == "use_for_cost"
    hours = row["vs_native"]["cost"]["math500"]["hours"]
    assert hours["mean"] < 0.95 and hours["n_faster"] == 3 and hours["bounds"] == []
    assert row["vs_native"]["quality"]["math500"]["budget"]["sign_flip_p"] == pytest.approx(0.25)
    group = built["groups"][0]
    assert group["confirmatory"] and group["target_source"] == "frozen_comparison"
    table = "\n".join(R.summary_table_lines(group, view))
    assert "| Relaxed |" in table and "3/3 reached" in table


def test_quality_below_margin_is_a_negative_result(tmp_path, view):
    built = _build(tmp_path, view, _native() + _arm("B2", gain=0.27))
    row = _row(built, "B2")
    assert row["verdict"]["verdict"] == "not_worthwhile"
    assert row["verdict"]["conditions"]["non_inferior"]["math500"] is False
    assert row["recommendation"]["id"] == "negative_quality"
    diff = row["vs_native"]["quality"]["math500"]["budget"]["mean"]
    assert diff < -view.margin("math500")


def test_one_bad_seed_fails_non_inferiority_even_with_a_good_mean(tmp_path, view):
    arms = _arm("B2", gain=0.33)
    arms[2] = replace(arms[2], gain=0.255)  # about -4.5 points: below -2 x margin
    built = _build(tmp_path, view, _native() + arms)
    block = _row(built, "B2")["vs_native"]["quality"]["math500"]["budget"]
    assert block["mean"] > -view.margin("math500")
    assert block["min"] < -2 * view.margin("math500")
    assert _row(built, "B2")["verdict"]["conditions"]["non_inferior"]["math500"] is False


def test_slower_strict_is_negative_cost_with_the_strict_note(tmp_path, view):
    built = _build(tmp_path, view, _native() + _arm("B1", tau=60, step_s=80.0, mismatch=0.0))
    row = _row(built, "B1")
    assert row["verdict"]["verdict"] == "not_worthwhile"
    assert row["verdict"]["failed"] == ["faster"]
    assert row["recommendation"]["id"] == "negative_cost"
    assert CQ.STRICT_NOTE in row["recommendation"]["notes"]
    # At native's wall-clock the slower arm has done fewer updates: lower score.
    quality = row["vs_native"]["quality"]["math500"]
    assert quality["at_ref_clock"]["mean"] < quality["budget"]["mean"]
    assert row["vs_native"]["step_time_ratio"]["mean"] == pytest.approx(80 / 60)


def test_strict_note_follows_the_measured_mismatch(tmp_path, view):
    strict = _arm("B1", tau=60, step_s=80.0, mismatch=0.01, retained=True)
    built = _build(tmp_path, view, _native() + strict)
    notes = _row(built, "B1")["recommendation"]["notes"]
    assert CQ.STRICT_NOTE not in notes
    assert any("showed same-version mismatches" in note for note in notes)


def _strict(**changes):
    """A strict arm that is as good as native and faster, so only the evidence decides."""

    return _arm("B1", mismatch=0.0, **changes)


def _verdict(built, arm):
    row = _row(built, arm)
    return row["verdict"], row["recommendation"]


def test_strict_is_worthwhile_only_with_a_passed_gate_in_every_seed(tmp_path, view):
    result, _ = _verdict(_build(tmp_path / "pass", view, _native() + _strict()), "B1")
    assert result["verdict"] == "worthwhile", result
    assert result["conditions"]["consistent"] is True

    # One failed gate, although the recorded mismatch rate is zero (a fallback, say). The owner
    # may keep the run in the table; it still supports no verdict.
    arms = _strict()
    arms[1] = replace(arms[1], gate="FAIL", retained=True)
    result, rec = _verdict(_build(tmp_path / "fail", view, _native() + arms), "B1")
    assert result["verdict"] == "inconclusive" and result["conditions"]["consistent"] is False
    assert "the consistency gate failed for seeds [2]" in result["reasons"]
    assert rec["id"] == "no_recommendation" and CQ.STRICT_NOTE not in rec["notes"]

    # A mismatch in the record counts even if somebody ran the gate in observe mode.
    arms[1] = replace(arms[1], gate="OBSERVED", mismatch=1e-4)
    result, _ = _verdict(_build(tmp_path / "rate", view, _native() + arms), "B1")
    assert result["verdict"] == "inconclusive"
    assert "strict has same-version mismatches in seeds [2]" in result["reasons"]

    # Not measured is not passed.
    arms[1] = replace(arms[1], gate=None, mismatch=0.0)
    result, _ = _verdict(_build(tmp_path / "none", view, _native() + arms), "B1")
    assert result["verdict"] == "inconclusive" and result["conditions"]["consistent"] is None
    assert "no strict consistency gate result for seeds [2]" in result["reasons"]


def _edit_record(root: Path, run_id: str, edit) -> None:
    path = root / run_id / "run_record.json"
    record = json.loads(path.read_text())
    edit(record)
    path.write_text(json.dumps(record))


def test_strict_needs_a_measured_mismatch_rate(tmp_path, view):
    arms = _native() + _strict()
    _build(tmp_path, view, arms)

    def drop_rate(record):
        for step in record["steps"]:
            step.pop("same_version_mismatch_rate")

    _edit_record(tmp_path, "full_async-B1-s2", drop_rate)  # its consistency.json stays PASS
    result, _ = _verdict(_reload(tmp_path, view), "B1")
    assert result["verdict"] == "inconclusive" and result["conditions"]["consistent"] is None
    assert "no same-version mismatch rate recorded for strict seeds [2]" in result["reasons"]


def _drop_evals(root: Path, run_id: str, bench: str, first: int) -> None:
    for path in (root / run_id / "eval" / bench).glob("step_*.json"):
        if int(path.stem.partition("_")[2]) >= first:
            path.unlink()
    # The record is captured again, as after an evaluation that stopped early.
    SC.capture.write_record(root / run_id, SC.capture.capture(root / run_id))


@pytest.mark.parametrize("first", [0, 280])  # no AIME at all; the last three evaluations missing
@pytest.mark.parametrize("arm", ["B2", "B0"])
def test_two_of_three_seeds_with_aime_are_inconclusive(tmp_path, view, arm, first):
    arms = _native() + _arm("B2")
    for run in arms:
        SC.write_run(tmp_path, run)
    _drop_evals(tmp_path, f"full_async-{arm}-s3", "aime2024", first)
    SC.write_comparison(tmp_path, arms)
    attempts = [CQ.load_attempt(p) for p in CQ.find_records([tmp_path])]
    built = CQ.build(attempts, view, comparison=CQ.load_comparison(tmp_path / "comparison.json"))
    result, rec = _verdict(built, "B2")
    assert result["conditions"]["non_inferior"] == {"math500": True, "aime2024": None}
    assert result["verdict"] == "inconclusive" and rec["id"] == "no_recommendation"
    assert "aime2024: no complete evaluation for seeds [3]" in result["reasons"]


def test_gaps_in_the_primary_evaluation_decide_nothing(tmp_path, view):
    arms = _native() + _arm("B2")
    for run in arms:
        SC.write_run(tmp_path, run)
    # Native's evaluation stopped early: its target would look not reached (B2 "faster").
    _drop_evals(tmp_path, "full_async-B0-s2", "math500", 60)
    SC.write_comparison(tmp_path, arms)
    attempts = [CQ.load_attempt(p) for p in CQ.find_records([tmp_path])]
    built = CQ.build(attempts, view, comparison=CQ.load_comparison(tmp_path / "comparison.json"))
    result, _ = _verdict(built, "B2")
    conditions = result["conditions"]
    assert conditions["faster"] is None and conditions["reaches_target"] is None
    assert result["verdict"] == "inconclusive"


def test_unmatched_runs_support_no_verdict(tmp_path, view):
    arms = _native() + _arm("B2")
    matched = SC.matched_block(arms)
    entry = matched["full_async"]["per_seed"]["2"]["arms"]["B2"]
    entry.update(matched=False, mismatched_controls=["optimizer"])
    result, rec = _verdict(_build(tmp_path / "arm", view, arms, matched=matched), "B2")
    assert result["verdict"] == "inconclusive" and result["conditions"]["matched"] is False
    assert "controls not matched: seed 2 (optimizer)" in result["reasons"]
    assert rec["id"] == "no_recommendation"

    matched = SC.matched_block(arms)
    matched["full_async"]["cross_seed_native"]["3"].update(
        matched=False, mismatched_controls=["checkpoint"]
    )
    result, _ = _verdict(_build(tmp_path / "cross", view, arms, matched=matched), "B2")
    assert result["verdict"] == "inconclusive"
    assert any("native seed 3 against seed 1 (checkpoint)" in r for r in result["reasons"])

    # A negative verdict needs comparable runs as well.
    matched = SC.matched_block(arms)
    matched["full_async"]["per_seed"]["1"]["arms"]["B2"]["matched"] = False
    slow = _native() + _arm("B2", tau=60, step_s=80.0)
    result, _ = _verdict(_build(tmp_path / "slow", view, slow, matched=matched), "B2")
    assert result["failed"] == ["faster"] and result["verdict"] == "inconclusive"


def test_a_matched_check_must_be_recorded_for_the_analysed_runs(tmp_path, view):
    arms = _native() + _arm("B2")
    result, _ = _verdict(_build(tmp_path / "none", view, arms, matched=None), "B2")
    assert result["verdict"] == "inconclusive" and result["conditions"]["matched"] is None
    assert any(r.startswith("no matched check recorded: seed 1") for r in result["reasons"])

    matched = SC.matched_block(arms)
    matched["full_async"]["per_seed"]["2"]["arms"]["B2"]["candidate"] += "-a2"  # another attempt
    result, _ = _verdict(_build(tmp_path / "other", view, arms, matched=matched), "B2")
    assert result["verdict"] == "inconclusive"
    assert "no matched check recorded: seed 2" in result["reasons"]


def _reload(root: Path, view, comparison=None):
    attempts = [CQ.load_attempt(p) for p in CQ.find_records([root])]
    path = root / "comparison.json"
    return CQ.build(attempts, view, comparison=comparison or CQ.load_comparison(path))


@pytest.mark.parametrize("arm", ["B2", "B0"])  # the arm's run, or the B0 run it is paired with
@pytest.mark.parametrize(
    "name, payload, reason",
    [
        ("consistency.json", {"verdict": "FAIL"}, "consistency gate FAIL"),
        (
            "matching.json",
            {"matched": False, "mismatched_controls": ["optimizer"]},
            "controls not matched (optimizer)",
        ),
        ("check.json", {"verdict": "NOT_TRUSTED"}, "run not trusted"),
    ],
)
def test_a_rejected_run_is_analysed_only_if_retained(tmp_path, view, arm, name, payload, reason):
    arms = _native() + _arm("B2")
    _build(tmp_path, view, arms)
    run_id = f"full_async-{arm}-s2"
    (tmp_path / run_id / name).write_text(json.dumps(payload))
    # Without comparison.json the run's own files decide, although it completed its budget.
    built = _reload(tmp_path, view, comparison={"seeds": [1, 2, 3]})
    entry = next(a for a in built["attempts"] if a["run_id"] == run_id)
    assert entry["role"] == "unusable" and reason in entry["reason"]
    assert "not retained by the owner" in entry["reason"]
    row = _row(built, "B2")["vs_native"]
    assert row["arm_missing_seeds" if arm == "B2" else "ref_missing_seeds"] == [2]
    # Retained by the owner: analysed, but it supports no verdict.
    arms = [replace(a, retained=a.run_id == run_id) for a in arms]
    SC.write_comparison(tmp_path, arms)
    built = _reload(tmp_path, view)
    entry = next(a for a in built["attempts"] if a["run_id"] == run_id)
    assert entry["role"] == "analysis" and "retained by the owner" in entry["reason"]
    result, _ = _verdict(built, "B2")
    assert result["verdict"] == "inconclusive"


def test_preset_exports_alone_do_not_reject_a_relaxed_run(tmp_path, view):
    run = SC.write_run(tmp_path, _arm("B2")[0])
    diff = {"key": "spec.extra_env.RL_KERNEL_GROUPS", "reference": None, "candidate": "G1,G3,G4"}
    result = {"matched": False, "controls": {"other": {"differences": [diff]}}}
    (run / "matching.json").write_text(json.dumps(result))
    assert rejected_by(run) == []
    result["controls"]["other"]["differences"].append({"key": "config.gconfig.top_p"})
    (run / "matching.json").write_text(json.dumps(result))
    assert rejected_by(run) == ["controls not matched (other)"]


def test_evaluation_files_missing_from_the_record_are_named(tmp_path, view):
    arms = _native() + _arm("B2")
    _build(tmp_path, view, arms)
    # What a queue leaves that never refreshes the record: scores on disk, none in the record.
    for run in arms:
        path = tmp_path / run.run_id / "run_record.json"
        path.write_text(json.dumps({**json.loads(path.read_text()), "evals": {}}))
    result, _ = _verdict(_reload(tmp_path, view), "B2")
    assert result["verdict"] == "inconclusive"
    assert any("does not list every evaluation file" in r for r in result["reasons"])
    assert "math500: no complete evaluation for seeds [1, 2, 3]" in result["reasons"]


@pytest.mark.parametrize("where", ["arm", "native", "seed"])
def test_generation_settings_must_agree_across_arms_and_seeds(tmp_path, view, where):
    arms = _native() + _arm("B2")
    changed = {"arm": [4], "native": [1], "seed": [2, 5]}[where]  # one run, or a whole seed
    for index in changed:
        arms[index] = replace(arms[index], temperature=0.8)
    result, _ = _verdict(_build(tmp_path, view, arms), "B2")  # comparison.json says matched
    assert result["verdict"] == "inconclusive" and result["conditions"]["matched"] is False
    assert any("spec.temperature in " + arms[changed[0]].run_id in r for r in result["reasons"])


@pytest.mark.parametrize("setting", ["protocol", "grader_sha256", "samples"])
def test_evaluation_settings_that_no_run_recorded_are_missing(tmp_path, view, setting):
    arms = _native() + _arm("B2")
    _build(tmp_path, view, arms)

    def drop(record):
        for points in record["evals"].values():
            for point in points:
                point.pop(setting)

    for run in arms:
        _edit_record(tmp_path, run.run_id, drop)
    result, _ = _verdict(_reload(tmp_path, view), "B2")
    assert result["verdict"] == "inconclusive" and result["conditions"]["matched"] is None
    (reason,) = [r for r in result["reasons"] if "that no run recorded" in r]
    assert all(f"{setting} of {bench}" in reason for bench in SC.BENCHES)


def _reasons(root, view, arm="B2"):
    result, _ = _verdict(_reload(root, view), arm)
    assert result["verdict"] == "inconclusive"
    return result, "; ".join(result["reasons"])


@pytest.mark.parametrize("text", ["{", "[]", "\xff"])
@pytest.mark.parametrize("name", ["consistency.json", "matching.json", "check.json"])
def test_unreadable_verdict_files_are_named_not_a_crash(tmp_path, view, name, text):
    _build(tmp_path, view, _native() + _strict())
    path = tmp_path / "full_async-B1-s2" / name
    path.write_bytes(text.encode("latin-1"))
    result, reasons = _reasons(tmp_path, view, "B1")
    assert f"cannot be read: full_async-B1-s2/{name}" in reasons
    conditions = result["conditions"]
    assert conditions["consistent"] is (None if name == "consistency.json" else True)
    assert conditions["matched"] is (None if name == "matching.json" else True)


@pytest.mark.parametrize("name, text", [("step_last.json", None), ("step_00300.json", "{")])
def test_malformed_evaluation_files_are_named_not_a_crash(tmp_path, view, name, text):
    _build(tmp_path, view, _native() + _arm("B2"))
    path = tmp_path / "full_async-B2-s2" / "eval" / "math500" / name
    path.write_text(text or (path.parent / "step_00300.json").read_text())
    _, reasons = _reasons(tmp_path, view)
    assert f"cannot be read: full_async-B2-s2/eval/math500/{name}" in reasons


def test_same_cost_is_neutral(tmp_path, view):
    built = _build(tmp_path, view, _native() + _arm("B2", tau=60, step_s=60.5))
    row = _row(built, "B2")
    assert row["verdict"]["verdict"] == "not_worthwhile"
    assert row["recommendation"]["id"] == "neutral"


def test_fewer_steps_alone_is_not_enough(tmp_path, view):
    built = _build(tmp_path, view, _native() + _strict(tau=42, step_s=78.0))
    row = _row(built, "B1")
    cost = row["vs_native"]["cost"]["math500"]
    assert cost["steps"]["mean"] <= view.fewer_steps_ratio
    assert cost["hours"]["mean"] > 0.95
    assert row["verdict"]["conditions"]["faster"] is False
    assert any("fewer steps alone" in note for note in row["recommendation"]["notes"])


# --------------------------------------------------------------------------- censoring


def test_censored_arm_seed_is_kept_as_a_slower_bound(tmp_path, view):
    arms = _arm("B2")
    arms[1] = replace(arms[1], gain=0.235)  # never confirms the 0.66 target
    built = _build(tmp_path, view, _native() + arms)
    row = _row(built, "B2")
    seeds = row["vs_native"]["cost"]["math500"]["hours"]["per_seed"]
    censored = next(p for p in seeds if p["seed"] == 2)
    assert censored["class"] == S.ARM_CENSORED and censored["bound"] == ">="
    assert censored["faster"] is False and censored["ratio"] > 1
    assert row["vs_native"]["reached"] == {"arm": 2, "ref": 3}
    assert row["verdict"]["conditions"]["reaches_target"] is False
    assert row["to_target"]["math500"]["hours"]["n_reached"] == 2
    rows = R.per_seed_rows(built, view)
    kept = next(
        r for r in rows if r["run_id"] == "full_async-B2-s2" and r["benchmark"] == "math500"
    )
    assert kept["reached"] is False and kept["hours_to_target"] is None
    assert kept["hours_at_end"] > 0
    assert "censored" in R.render_markdown(built, view)


def test_native_only_censored_counts_as_faster(tmp_path, view):
    native = _native()
    native[0] = replace(native[0], gain=0.235)
    built = _build(tmp_path, view, native + _arm("B2"))
    seeds = _row(built, "B2")["vs_native"]["cost"]["math500"]["hours"]["per_seed"]
    first = next(p for p in seeds if p["seed"] == 1)
    assert first["class"] == S.REF_CENSORED and first["bound"] == "<=" and first["faster"]


def test_target_nobody_reaches_is_inconclusive(tmp_path, view):
    built = _build(
        tmp_path, view, _native() + _arm("B2"), frozen_targets={"math500": 0.9, "aime2024": 0.9}
    )
    row = _row(built, "B2")
    hours = row["vs_native"]["cost"]["math500"]["hours"]
    assert hours["n_excluded"] == 3 and hours["mean"] is None
    assert row["verdict"]["verdict"] == "inconclusive"
    assert row["recommendation"]["id"] == "no_recommendation"
    assert "both arms censored in every seed" in row["recommendation"]["text"]
    native = _row(built, "B0")
    assert native["to_target"]["math500"]["hours"]["median"] is None


# --------------------------------------------------------------------------- attempts


def test_failed_attempt_is_superseded_by_its_rerun(tmp_path, view):
    arms = _arm("B2")
    failed = replace(arms[0], stop_at=100, status="failed")
    rerun = replace(arms[0], attempt=2, rerun_of=failed.run_id)
    built = _build(tmp_path, view, _native() + [failed, rerun] + arms[1:])
    roles = {a["run_id"]: a for a in built["attempts"]}
    assert roles[failed.run_id]["role"] == "superseded"
    assert roles[failed.run_id]["status"] == "failed"
    assert roles[rerun.run_id]["role"] == "analysis" and roles[rerun.run_id]["attempt"] == 2
    row = _row(built, "B2")
    assert row["attempts"]["failed_or_cancelled"] == [failed.run_id]
    assert row["verdict"]["verdict"] == "worthwhile"
    assert "1 failed/cancelled" in "\n".join(R.summary_table_lines(built["groups"][0], view))


def test_failed_seed_without_rerun_makes_the_verdict_inconclusive(tmp_path, view):
    arms = _arm("B2")
    arms[2] = replace(arms[2], stop_at=120, status="failed")
    built = _build(tmp_path, view, _native() + arms)
    roles = {a["run_id"]: a["role"] for a in built["attempts"]}
    assert roles[arms[2].run_id] == "unusable"
    row = _row(built, "B2")
    assert row["vs_native"]["arm_missing_seeds"] == [3]
    assert row["verdict"]["verdict"] == "inconclusive"
    assert any("seeds [3]" in reason for reason in row["verdict"]["reasons"])


def test_cancelled_attempt_is_listed_with_its_note(tmp_path, view):
    arms = _arm("B2")
    cancelled = replace(arms[0], stop_at=40, status="cancelled", stop_note="stopped by hand")
    rerun = replace(arms[0], attempt=2, rerun_of=cancelled.run_id)
    built = _build(tmp_path, view, _native() + [cancelled, rerun] + arms[1:])
    entry = next(a for a in built["attempts"] if a["run_id"] == cancelled.run_id)
    assert entry["status"] == "cancelled" and entry["stop_note"] == "stopped by hand"
    assert "stopped by hand" in R.render_markdown(built, view)


def test_missing_planned_seed_is_reported(tmp_path, view):
    built = _build(tmp_path, view, _native() + _arm("B2")[:2])
    row = _row(built, "B2")
    assert row["vs_native"]["arm_missing_seeds"] == [3]
    assert row["verdict"]["verdict"] == "inconclusive"


def test_deviating_and_declared_excluded_runs_never_enter_statistics(tmp_path, view):
    smoke = Arm("B0", 9, steps=30, deviations={"steps": 30})
    built = _build(tmp_path, view, _native() + _arm("B2") + [smoke])
    roles = {a["run_id"]: a for a in built["attempts"]}
    assert roles[smoke.run_id]["role"] == "excluded"
    assert "deviates from the protocol" in roles[smoke.run_id]["reason"]
    # comparison.json can exclude a run too
    data = json.loads((tmp_path / "comparison.json").read_text())
    data["runs"].append({"run_id": "full_async-B2-s3", "role": "excluded", "reason": "bad node"})
    attempts = [CQ.load_attempt(p) for p in CQ.find_records([tmp_path])]
    built = CQ.build(attempts, view, comparison=data)
    roles = {a["run_id"]: a for a in built["attempts"]}
    assert roles["full_async-B2-s3"]["role"] == "excluded"
    assert roles["full_async-B2-s3"]["reason"] == "bad node"
    assert _row(built, "B2")["vs_native"]["arm_missing_seeds"] == [3]


def test_duplicate_run_ids_are_rejected(view):
    record = {"run_id": "x", "arm": "B0", "phase": "full_async", "mode": "async", "seed": 1}
    with pytest.raises(ValueError, match="unique"):
        CQ.build([CQ.attempt_from_record(record), CQ.attempt_from_record(record)], view)


def test_comparison_schema_is_checked(tmp_path):
    path = tmp_path / "comparison.json"
    path.write_text(json.dumps({"schema": "other"}))
    with pytest.raises(ValueError, match="schema"):
        CQ.load_comparison(path)
    assert CQ.load_comparison(tmp_path / "missing.json") is None


# --------------------------------------------------------------------------- targets, n


def test_unfrozen_targets_from_the_group_are_descriptive_only(tmp_path, view):
    built = _build(tmp_path, view, _native() + _arm("B2"), comparison=False)
    group = built["groups"][0]
    assert built["inferred_layout"]
    assert group["target_source"] == "group_b0" and not group["confirmatory"]
    assert _row(built, "B2")["verdict"]["verdict"] == "descriptive"
    assert "not frozen" in group["target_notes"]["math500"]


def test_pilot_b0_target_is_confirmatory(tmp_path, view):
    pilot = tmp_path / "pilot"
    SC.write_run(pilot, Arm("B0", 1, phase="pilot_a"))
    arms = _native() + _arm("B2")
    built = _build(tmp_path / "full", view, arms, frozen_targets={}, pilot=[pilot])
    group = built["groups"][0]
    assert group["target_source"] == "pilot_a_b0" and group["confirmatory"]
    assert "pilot-a B0 (pilot_a-B0-s1)" in group["target_notes"]["math500"]
    assert _row(built, "B2")["verdict"]["verdict"] == "worthwhile"
    # Without comparison.json nobody checked the controls: no positive verdict.
    built = _build(tmp_path / "bare", view, arms, comparison=False, pilot=[pilot])
    assert built["groups"][0]["confirmatory"]
    assert _row(built, "B2")["verdict"]["verdict"] == "inconclusive"


def test_protocol_frozen_targets_win(tmp_path, view):
    data = copy.deepcopy(dict(view.data))
    data["targets"] = {**data["targets"], "frozen_targets": {"math500": 0.65, "aime2024": 0.18}}
    frozen = ProtocolView(data, source="test")
    built = _build(tmp_path, frozen, _native() + _arm("B2"))
    group = built["groups"][0]
    assert group["target_source"] == "frozen_protocol"
    assert group["targets"]["math500"] == pytest.approx(0.65)


def test_single_seed_degrades_to_descriptive(tmp_path, view):
    built = _build(tmp_path, view, _native()[:1] + _arm("B2")[:1], seeds=[1])
    row = _row(built, "B2")
    budget = row["vs_native"]["quality"]["math500"]["budget"]
    assert budget["n"] == 1 and budget["ci95"] is None and budget["sign_flip_p"] is None
    assert row["verdict"]["verdict"] == "descriptive"
    assert row["recommendation"]["id"] == "no_recommendation"
    assert "per-seed values only" in row["recommendation"]["text"]
    assert R.issue_table(built, view).count("| Relaxed |") == 1


def test_native_only_group_renders(tmp_path, view):
    built = _build(tmp_path, view, _native())
    (row,) = built["groups"][0]["arms"]
    assert row["vs_native"] is None and row["recommendation"]["id"] == "baseline"
    assert "| Native |" in R.issue_table(built, view)


def test_staleness_confound_is_flagged(tmp_path, view):
    built = _build(tmp_path, view, _native() + _arm("B2", lag0=0.3))
    row = _row(built, "B2")
    assert row["vs_native"]["staleness_confound_seeds"] == [1, 2, 3]
    assert any("staleness" in note for note in row["recommendation"]["notes"])
    # A flag among the reasons, as the protocol has it: it does not change the verdict.
    assert row["verdict"]["verdict"] == "worthwhile"
    assert any("possible confounder" in reason for reason in row["verdict"]["reasons"])


def test_correction_arm_and_comparison_with_it(tmp_path, view):
    built = _build(tmp_path, view, _native() + _arm("B0+", tau=60, step_s=60.6) + _strict())
    group = built["groups"][0]
    assert [c["arm"] for c in group["vs_correction"]] == ["B1"]
    assert group["vs_correction"][0]["ref"] == "B0+"
    b0p = _row(built, "B0+")
    assert b0p["correction"]["behave_filtered_ratio"] == pytest.approx(0.003)
    # task 13's fields under the names capture writes: a renamed field would leave a blank column
    for row in group["arms"]:
        assert row["correction"]["stale_ratio_abs_dev"] == pytest.approx(0.03)
        rate = row["correction"]["same_version_mismatch_rate"]
        assert row["correction"]["same_version_ratio_abs_dev"] == pytest.approx(0.01 * rate)
    assert b0p["verdict"] is not None  # same statistics as the RL-Kernel arms


# --------------------------------------------------------------------------- outputs


def test_write_outputs_and_manifest(tmp_path, view):
    arms = _native() + _arm("B2")
    arms[3] = replace(
        arms[3],
        config_extra="data: /home/someone/data\nowner: someone@example.org\n",
        rl_kernel_commit="f" * 40,
    )
    built = _build(tmp_path / "runs", view, arms)
    (tmp_path / "runs" / "full_async-B2-s1" / "consistency.json").write_text("{}")
    out = tmp_path / "report"
    CQ.write(built, view, out, figures=False, redact_patterns=[r"node-[ab]"], code_revision="abc")
    for name in (
        "REPORT.md",
        "issue872-summary-table.md",
        "cost_quality.json",
        "per_seed.csv",
        "paired.csv",
        "summary_table.csv",
        "attempts.csv",
        "manifest.json",
        "MANIFEST.md",
        "per_run/per_eval.csv",
        "per_run/per_step.csv",
    ):
        assert (out / name).is_file(), name
    payload = json.loads((out / "cost_quality.json").read_text())
    assert payload["schema"] == CQ.SCHEMA and payload["headline"] == ["full_async", "async"]
    with (out / "paired.csv").open() as handle:
        paired = list(csv.DictReader(handle))
    assert {r["metric"] for r in paired} >= {"final_budget", "hours_to_target", "step_time"}
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["report_code_revision"] == "abc"
    assert manifest["seeds"] == [1, 2, 3]
    assert not manifest["redaction"]["clean"]
    entry = next(e for e in manifest["runs"] if e["run_id"] == "full_async-B2-s1")
    assert entry["redaction_hits"]["launch/config.yaml"] == {"absolute_path": 1, "email": 1}
    assert any(f["path"] == "eval/math500/step_00300.json" for f in entry["files"])
    assert any(f["path"] == "consistency.json" for f in entry["files"])
    mismatch = [m for m in manifest["revision_mismatches"] if m["field"] == "rl_kernel.git.commit"]
    assert mismatch and mismatch[0]["values"]["full_async-B2-s1"] == "f" * 40
    text = (out / "MANIFEST.md").read_text()
    assert "someone@example.org" not in text and "/home/someone" not in text


def test_redaction_scan_allows_public_noreply_addresses():
    hits = PM.scan_text(
        "by x <1+u@users.noreply.github.com> at 10.0.0.1 /data/x", PM.DEFAULT_PATTERNS
    )
    assert hits == {"ipv4": 1, "absolute_path": 1}
    assert PM.scan_text("version 1.2.3.4000", PM.DEFAULT_PATTERNS) == {}
    # placeholders left by an earlier redaction pass are not hits
    redacted = "<ROOT>/data/dapo.parquet ${HOME}/x /tmp/rlk-<USER>/y"
    assert PM.scan_text(redacted, PM.DEFAULT_PATTERNS) == {}
    assert PM.scan_text("/tmp/rlk-alice/y /home/alice", PM.DEFAULT_PATTERNS) == {"absolute_path": 2}


@pytest.mark.skipif(importlib.util.find_spec("matplotlib") is None, reason="needs matplotlib")
def test_figures_for_the_example(tmp_path, view):
    from rl_engine.integrations.orchestrators.areal.experiments.outcome import cost_quality_figures

    root = SC.write_example(tmp_path / "runs")
    attempts = [CQ.load_attempt(p) for p in CQ.find_records([root])]
    built = CQ.build(attempts, view, comparison=CQ.load_comparison(root / "comparison.json"))
    written = cost_quality_figures.write_figures(built, view, tmp_path / "figures")
    names = {p.name for p in written}
    assert "full_async_async_paired.png" in names
    assert "full_async_async_reach_math500.png" in names
    assert "full_sync_control_sync_breakdown.png" in names
    assert all(p.stat().st_size > 0 for p in written)


def test_cli_on_the_example(tmp_path, view):
    root = SC.write_example(tmp_path / "runs")
    out = tmp_path / "report"
    assert CQ.main(["--runs", str(root), "--out", str(out), "--no-figures"]) == 0
    payload = json.loads((out / "cost_quality.json").read_text())
    verdicts = {
        row["arm"]: (row["verdict"] or {}).get("verdict") for row in payload["groups"][0]["arms"]
    }
    assert verdicts == {
        "B0": None,
        "B0+": "not_worthwhile",
        "B2": "worthwhile",
        "B1": "not_worthwhile",
    }
    recs = {row["arm"]: row["recommendation"]["id"] for row in payload["groups"][0]["arms"]}
    assert recs["B1"] in ("neutral", "negative_cost")
    sync = payload["groups"][1]
    assert sync["phase"] == "full_sync_control" and not sync["confirmatory"]
    attempts = {a["run_id"]: a["role"] for a in payload["attempts"]}
    assert attempts["full_async-B1-s3"] == "superseded"
    assert attempts["full_async-B2-s1"] == "superseded"
    assert attempts["full_async-B1-s3-r2"] == "analysis"


def test_renamed_attempt_sharing_a_run_id_is_named_by_its_directory(tmp_path, view):
    # As in the T17 records: a cancelled first attempt moved aside to <run_id>-cancelled112,
    # its record still says run_id <run_id> and status "running" (captured before STOP.txt).
    arms = _native() + _arm("B2")
    first = replace(arms[3], stop_at=50, status="cancelled", stop_note="stopped by hand")
    moved = tmp_path / "runs" / f"{first.run_id}-cancelled50"
    SC.write_run(tmp_path / "runs", first).rename(moved)
    record = json.loads((moved / "run_record.json").read_text())
    record["status"] = "running"
    (moved / "run_record.json").write_text(json.dumps(record))
    built = _build(tmp_path / "runs", view, arms)
    entry = next(a for a in built["attempts"] if a["run_id"] == moved.name)
    assert entry["status"] == "cancelled" and entry["stop_note"] == "stopped by hand"
    assert entry["role"] == "superseded"
    attempt = next(a for a in built["_attempts"] if a.run_id == moved.name)
    assert attempt.record["declared_run_id"] == first.run_id
    assert _row(built, "B2")["verdict"]["verdict"] == "worthwhile"


def _task20_comparison(arms, primaries, outcomes, states=None):
    """comparison.json as task 20's queue writes it (full_comparison.v1)."""

    phases: dict = {}
    for a in arms:
        seed = phases.setdefault(a.phase, {"seeds": {}})["seeds"].setdefault(
            str(a.seed), {"native_cell": f"{a.phase}/B0/s{a.seed}", "arms": {}}
        )
        cell = seed["arms"].setdefault(
            a.arm, {"cell": f"{a.phase}/{a.arm}/s{a.seed}", "attempts": []}
        )
        cell["attempts"].append(
            {"run_id": a.run_id, "attempt": a.attempt, "outcome": outcomes.get(a.run_id, "done")}
        )
        cell["primary"] = primaries.get((a.arm, a.seed), a.run_id)
        cell["state"] = (states or {}).get((a.arm, a.seed), "done")
    return {
        "schema": CQ.FULL_COMPARISON_SCHEMA,
        "protocol": "areal-dense-v0 0.1.0",
        "frozen_targets": {"math500": 0.66, "aime2024": 0.19},
        "frozen_targets_source": {"source": "pilot_a_b0", "run_id": "pilot_a-B0-s1"},
        "selection": {"arms": ["B2"], "outcome": "confirm_arm"},
        "phases": phases,
        "matched": SC.matched_block(arms),
    }


def test_task20_comparison_format_and_queue_primary(tmp_path, view):
    native = _native()
    arms = _arm("B2")
    failed = replace(arms[0], stop_at=100, status="failed")
    rerun = replace(arms[0], attempt=2, rerun_of=failed.run_id, run_suffix="a")
    exhausted = replace(arms[2], stop_at=150, status="failed")
    runs = native + [failed, rerun, arms[1], exhausted]
    for a in runs:
        SC.write_run(tmp_path, a)
    data = _task20_comparison(
        runs,
        {},
        {failed.run_id: "failed", exhausted.run_id: "failed"},
        {("B2", 3): "retained"},
    )
    data["phases"]["full_async"]["seeds"]["3"]["arms"]["B2"]["decisions"] = [
        {"action": "retain", "reason": "failed twice"}
    ]
    (tmp_path / "comparison.json").write_text(json.dumps(data))
    comparison = CQ.load_comparison(tmp_path / "comparison.json")
    assert comparison["seeds"] == [1, 2, 3] and comparison["selected_arms"] == ["B2"]
    attempts = [CQ.load_attempt(p) for p in CQ.find_records([tmp_path])]
    built = CQ.build(attempts, view, comparison=comparison, pilot_records=[])
    roles = {a["run_id"]: a for a in built["attempts"]}
    assert rerun.run_id.endswith("-a2") and roles[rerun.run_id]["attempt"] == 2
    assert roles[rerun.run_id]["role"] == "analysis"
    assert "queue outcome failed" in roles[failed.run_id]["reason"]
    # The owner retained the cell that failed twice; its run is analysed but incomplete.
    assert roles[exhausted.run_id]["role"] == "analysis"
    assert "failed, retained by the owner (failed twice)" in roles[exhausted.run_id]["reason"]
    group = built["groups"][0]
    assert group["target_source"] == "frozen_comparison" and group["confirmatory"]
    assert group["target_notes"]["math500"] == (
        "frozen (comparison.json, from pilot_a_b0 pilot_a-B0-s1)"
    )
    row = _row(built, "B2")
    assert row["vs_native"]["arm_incomplete_seeds"] == [3]
    assert row["verdict"]["verdict"] in ("inconclusive", "not_worthwhile")
    assert any("did not complete" in r for r in row["verdict"]["reasons"])


@pytest.mark.parametrize("outcome", CQ.REJECTED_OUTCOMES)
@pytest.mark.parametrize("primary", ["null", "named"])  # named: a queue that did not wait
def test_task20_attempts_that_wait_for_the_owner_are_not_analysed(tmp_path, view, outcome, primary):
    arms = _native() + _arm("B2")
    for a in arms:
        SC.write_run(tmp_path, a)
    waiting = arms[4]  # B2 seed 2; its record says completed
    named = None if primary == "null" else waiting.run_id
    data = _task20_comparison(
        arms, {("B2", 2): named}, {waiting.run_id: outcome}, {("B2", 2): "needs_owner"}
    )
    built = _reload(tmp_path, view, comparison=CQ.normalize_full_comparison(data))
    entry = next(a for a in built["attempts"] if a["run_id"] == waiting.run_id)
    assert entry["role"] == "unusable" and f"queue outcome {outcome}" in entry["reason"]
    row = _row(built, "B2")
    assert row["vs_native"]["arm_missing_seeds"] == [2]
    assert row["verdict"]["verdict"] == "inconclusive" and row["verdict"]["reasons"]
