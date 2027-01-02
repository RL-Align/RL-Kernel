# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Whether a paired comparison may support a verdict (task 21).

The statistics of ``cost_quality`` say how an arm compares with native. This module says
whether the runs behind them can be compared at all:

- **consistent**: the strict arm passed the zero-mismatch gate in every paired seed
  (``consistency.json``, task 18) and its records show no same-version mismatch. A recorded
  ``FAIL`` counts for every arm and for native;
- **matched**: task 20's matched check (``matched`` in ``comparison.json``) holds for every arm
  against its seed's native run and for the native runs across seeds, no run's own
  ``matching.json`` says otherwise, and the generation and evaluation settings recorded by the
  runs themselves are equal;
- **trusted**: no run's ``check.json`` says otherwise;
- **evaluated**: every evaluation up to a run's last update is present. The final score is the
  mean of the last evaluations found, so a gap would score an earlier checkpoint.

A failed check makes the comparison ``invalid``: neither a positive nor a negative verdict
follows from it. A check that nobody recorded is ``missing``: it blocks a positive verdict. So
does a file of a run that is ``unreadable``; it is named, and what it should show is not recorded.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from rl_engine.integrations.orchestrators.areal.experiments.outcome import matching
from rl_engine.integrations.orchestrators.areal.experiments.outcome.protocol_view import (
    ProtocolView,
)

# Controls of ``matching`` that hold the generation settings of training and evaluation.
GENERATION_CONTROLS = ("rollout_and_eval_sampling", "effective_batch")
EVAL_SETTINGS = ("protocol", "grader_sha256", "samples")
# The relaxed arm exports its preset; task 20 lists these keys apart, a pilot's file does not.
PRESET_EXPORT = "spec.extra_env.RL_KERNEL_"
VERDICT_FILES = ("consistency.json", "matching.json", "check.json")


@dataclass(frozen=True)
class Evidence:
    """``True`` / ``False`` / ``None`` (not recorded, or not required for ``consistent``)."""

    consistent: bool | None = None
    matched: bool | None = None
    invalid: tuple[str, ...] = ()
    missing: tuple[str, ...] = ()
    # benchmark -> seeds where the arm or native lacks evaluations it should have
    eval_gaps: Mapping[str, Sequence[Any]] = field(default_factory=dict)
    # runs with evaluation files that run_record.json does not list
    stale_records: tuple[str, ...] = ()
    # "<run id>/<file>" of verdict and evaluation files that cannot be read
    unreadable: tuple[str, ...] = ()


def _verdict_file(run_dir: Path | None, name: str) -> dict[str, Any]:
    """The run's recorded verdict; empty if there is none or ``unreadable_files`` names it."""

    path = None if run_dir is None else run_dir / name
    if path is None or not path.is_file():
        return {}
    return matching.read_object(path) or {}


def _unmatched_controls(run_dir: Path | None) -> list[str]:
    """Controls that the run's own ``matching.json`` (after the run) found different."""

    result = _verdict_file(run_dir, "matching.json")
    if result.get("matched") is not False:
        return []
    controls = result.get("controls") or {}
    differing = {
        name: [d for d in c.get("differences") or [] if not d["key"].startswith(PRESET_EXPORT)]
        for name, c in controls.items()
    }
    if controls and not any(differing.values()):
        return []
    names = [n for n, diffs in differing.items() if diffs] or result.get("mismatched_controls")
    return list(names or ["?"])


def _untrusted(run_dir: Path | None) -> bool:
    return _verdict_file(run_dir, "check.json").get("verdict", "TRUSTED") != "TRUSTED"


def rejected_by(run_dir: Path | None) -> list[str]:
    """The checks that a run's own files say it failed (empty: none, or none recorded)."""

    out = []
    if _verdict_file(run_dir, "consistency.json").get("verdict") == "FAIL":
        out.append("consistency gate FAIL")
    if names := _unmatched_controls(run_dir):
        out.append(f"controls not matched ({', '.join(names)})")
    if _untrusted(run_dir):
        out.append("run not trusted (check.json)")
    return out


def _eval_files(run_dir: Path | None) -> list[Path]:
    return [] if run_dir is None else sorted((run_dir / "eval").glob("*/step_*.json"))


def _eval_update(path: Path) -> int | None:
    """The update in an evaluation file's name (``step_NNNNN.json``)."""

    number = path.stem.partition("_")[2]
    return int(number) if number.isdecimal() else None


def unreadable_files(run_dir: Path | None) -> list[str]:
    """Verdict files without a JSON object, and evaluation files without one or without an update
    in their name."""

    if run_dir is None:
        return []
    verdicts = [run_dir / name for name in VERDICT_FILES if (run_dir / name).is_file()]
    return [
        path.relative_to(run_dir).as_posix()
        for path in verdicts + _eval_files(run_dir)
        if matching.read_object(path) is None
        or (path not in verdicts and _eval_update(path) is None)
    ]


def stale_record(run_dir: Path | None, record: Mapping[str, Any]) -> bool:
    """Whether the run has evaluation files that its record does not list."""

    evals = record.get("evals") or {}
    listed = {(bench, int(p["updates"])) for bench, points in evals.items() for p in points}
    return any(
        (path.parent.name, update) not in listed
        for path in _eval_files(run_dir)
        if (update := _eval_update(path)) is not None
    )


def _consistency(
    strict: bool, arm: Mapping[Any, Any], native: Mapping[Any, Any], seeds: Sequence[Any]
) -> tuple[bool | None, list[str], list[str]]:
    failed, mismatching, unmeasured, no_rate = [], [], [], []
    native_failed = [
        seed
        for seed in seeds
        if _verdict_file(native[seed].attempt.run_dir, "consistency.json").get("verdict") == "FAIL"
    ]
    for seed in seeds:
        run = arm[seed]
        gate = _verdict_file(run.attempt.run_dir, "consistency.json").get("verdict")
        rate = run.correction.get("same_version_mismatch_rate")
        if gate == "FAIL":
            failed.append(seed)
        elif strict and (rate or 0.0) > 0:
            mismatching.append(seed)
        elif strict and gate != "PASS":
            unmeasured.append(seed)
        elif strict and rate is None:
            no_rate.append(seed)
    invalid = []
    if failed:
        invalid.append(f"the consistency gate failed for seeds {failed}")
    if native_failed:
        invalid.append(f"the consistency gate failed for native seeds {native_failed}")
    if mismatching:
        invalid.append(f"strict has same-version mismatches in seeds {mismatching}")
    missing = [f"no strict consistency gate result for seeds {unmeasured}"] if unmeasured else []
    if no_rate:
        missing.append(f"no same-version mismatch rate recorded for strict seeds {no_rate}")
    return (False if invalid else (True if strict and not missing else None)), invalid, missing


def _matched_result(
    results: Mapping[str, Any] | None, reference: str, candidate: str
) -> Mapping[str, Any] | None:
    """The recorded check of exactly these two runs; one of another attempt does not count."""

    if not results or (results.get("reference"), results.get("candidate")) != (
        reference,
        candidate,
    ):
        return None
    return results


def _recorded_matches(
    recorded: Mapping[str, Any],
    arm_name: str,
    arm: Mapping[Any, Any],
    native: Mapping[Any, Any],
    seeds: Sequence[Any],
) -> tuple[list[str], list[str]]:
    per_seed = recorded.get("per_seed") or {}
    checks = [
        (
            f"seed {seed}",
            native[seed].run_id,
            arm[seed].run_id,
            ((per_seed.get(str(seed)) or {}).get("arms") or {}).get(arm_name),
        )
        for seed in seeds
    ]
    first = seeds[0]
    checks += [
        (
            f"native seed {seed} against seed {first}",
            native[first].run_id,
            native[seed].run_id,
            (recorded.get("cross_seed_native") or {}).get(str(seed)),
        )
        for seed in seeds[1:]
    ]
    differ, absent = [], []
    for label, reference, candidate, results in checks:
        result = _matched_result(results, reference, candidate)
        if result is None:
            absent.append(label)
        elif not result.get("matched"):
            differ.append(f"{label} ({', '.join(result.get('mismatched_controls') or ['?'])})")
    invalid = ["controls not matched: " + "; ".join(differ)] if differ else []
    missing = ["no matched check recorded: " + "; ".join(absent)] if absent else []
    return invalid, missing


def _generation_settings(view: ProtocolView, runs: Sequence[Any]) -> tuple[list[str], list[str]]:
    """Differences of every run from the first one, read from the runs' own files."""

    invalid, missing = [], []
    loaded = {
        run.run_id: matching.RunArtefacts.from_dir(run.attempt.run_dir, data=False)
        for run in runs
        if run.attempt.run_dir is not None and run.attempt.spec
    }
    if absent := [run.run_id for run in runs if run.run_id not in loaded]:
        missing.append(f"no run_spec.json for {', '.join(absent)}: generation settings not checked")
    keys: dict[str, None] = {}
    names = list(loaded)
    for name in names[1:]:
        result = matching.compare(loaded[names[0]], loaded[name], protocol=view.data)
        for control, compared in result["controls"].items():
            for diff in compared["differences"]:
                if control in GENERATION_CONTROLS or ".gconfig." in diff["key"]:
                    keys[f"{diff['key']} in {name}"] = None
    evals: dict[tuple[str, str], set[Any]] = {}
    for run in runs:
        for bench, points in (run.attempt.record.get("evals") or {}).items():
            for setting in EVAL_SETTINGS:
                evals.setdefault((bench, setting), set()).update(p.get(setting) for p in points)
    unrecorded = []
    for (bench, setting), values in evals.items():
        if len(values) > 1:
            keys[f"evaluation {setting} of {bench}"] = None
        elif values == {None}:
            unrecorded.append(f"{setting} of {bench}")
    if unrecorded:
        missing.append(f"evaluation settings that no run recorded: {', '.join(unrecorded)}")
    if keys:
        invalid.append("generation or evaluation settings differ: " + ", ".join(keys))
    return invalid, missing


def eval_gaps(record: Mapping[str, Any], view: ProtocolView, bench: str) -> list[int]:
    """Updates up to the run's last one whose evaluation is not in the record."""

    found = {int(p["updates"]) for p in (record.get("evals") or {}).get(bench, [])}
    last = int(record.get("steps_completed") or 0)
    return [step for step in range(0, last + 1, view.cadence) if step not in found]


def assess(
    view: ProtocolView,
    arm_name: str,
    arm: Mapping[Any, Any],
    native: Mapping[Any, Any],
    seeds: Sequence[Any],
    recorded: Mapping[str, Any] | None,
) -> Evidence:
    """Evidence for ``arm`` against ``native`` over the paired ``seeds`` (analysis runs)."""

    if not seeds:
        return Evidence()
    strict = view.data["arms"].get(arm_name, {}).get("consistency_mode") == "strict"
    consistent, invalid, missing = _consistency(strict, arm, native, seeds)
    match_invalid, match_missing = _recorded_matches(recorded or {}, arm_name, arm, native, seeds)
    runs = [run for seed in seeds for run in (native[seed], arm[seed])]
    own_invalid, own_missing = _generation_settings(view, runs)
    match_invalid += own_invalid
    match_missing += own_missing
    for run in runs:
        if names := _unmatched_controls(run.attempt.run_dir):
            match_invalid.append(f"{run.run_id}: controls not matched ({', '.join(names)})")
        if _untrusted(run.attempt.run_dir):
            invalid.append(f"{run.run_id}: run not trusted (check.json)")
    unreadable = [
        f"{run.run_id}/{name}" for run in runs for name in unreadable_files(run.attempt.run_dir)
    ]
    match_unknown = match_missing or any(name.endswith("/matching.json") for name in unreadable)
    return Evidence(
        consistent=consistent,
        matched=False if match_invalid else (None if match_unknown else True),
        invalid=(*invalid, *match_invalid),
        missing=(*missing, *match_missing),
        eval_gaps={
            bench: gaps
            for bench in view.scored_benchmarks
            if (
                gaps := [
                    seed
                    for seed in seeds
                    if eval_gaps(arm[seed].attempt.record, view, bench)
                    or eval_gaps(native[seed].attempt.record, view, bench)
                ]
            )
        },
        stale_records=tuple(
            run.run_id for run in runs if stale_record(run.attempt.run_dir, run.attempt.record)
        ),
        unreadable=tuple(unreadable),
    )


__all__ = ["Evidence", "assess", "eval_gaps", "rejected_by", "stale_record", "unreadable_files"]
