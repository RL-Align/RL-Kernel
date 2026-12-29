# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Pilot summary of RFC #872 (task 19): B0, B1 (pilot a) and B2 (pilot b) in one table.

Pilot a (B0 native vs B1 strict) and pilot b (B2 relaxed) are separate protocol phases with the
same budget, seed and mode, so the task 17 report, which groups runs by phase, never pairs B2
with B0. This module joins them into one comparison and scores it with the task 16 rules:

- target per benchmark from B0 (``target_from_b0``), sustained time-to-target, final-window
  score and margin, stability, realized staleness and step time vs B0: the task 17 report
  functions (``report.build_report``) on the joined records;
- the pilot decision: ``classify_pilot_outcome`` through ``report.pilot_decision`` on the
  RL-Kernel arms (B1, B2) paired with B0 by seed; B0+ (if a run is given) is shown in the
  table and left out of the decision;
- per arm: matched controls against the B0 run used here (task 18's ``matching``, redone from
  both run directories and combined with the run's ``matching.json`` when that names the same
  runs; for B2 through ``b2_view``, whose exemptions are listed key by key), same-version
  consistency (task 18's ``consistency.json``: B1's zero-mismatch gate verdict, observed rates
  for the others), B2's preset identity and adherence (``preset_selection.json``,
  ``preset_evidence.json``), the step-time breakdown (task 18's ``pilot_a_report.step_breakdown``);
- what to confirm next, from the protocol's ``pilot_decision.outcomes``.

Missing or censored arms and negative results are reported, never dropped. When B0's gain is
below the protocol's minimum the outcome is ``uninformative``: the protocol is revised before any
further run (Targets, rule 4). The decision is marked provisional, with reasons, when an arm is
missing or has several runs, B0 does not reach its target, a run failed, deviates from the protocol
or preset or ran from a dirty tree, controls do not match or are not verified against the B0 run
used, targets are frozen outside the protocol, or realized staleness is confounded. B2's
exemptions from the matched controls are stated as a protocol amendment.

An arm may have several runs with one run id (a rerun keeps it): give all of them. The first
completed one by launch time is used (``choose_run``) and the others are listed.

    python -m rl_engine.integrations.orchestrators.areal.experiments.outcome.pilot_summary \\
        --runs <run dir> [...] --out <dir> [--protocol <yaml>] [--seed 1] \\
        [--frozen-targets-from <pilot a's pilot_summary.json>] [--no-figures]

Writes ``pilot_summary.json``, ``PILOT_SUMMARY.md``, ``comment-872.md`` (draft for the #872
summary comment, chart links as ``{{ASSET:<file>}}``) and ``figures/``. No absolute paths, hosts
or users are written; runs are named by their trial names (run id plus launch time). The
protocol file's sha256 and the RL-Kernel revision that made the summary are recorded.
"""

from __future__ import annotations

import argparse
import copy
import functools
import hashlib
import itertools
import json
import random
import statistics
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from rl_engine.integrations.orchestrators.areal.experiments import protocol as protocol_module
from rl_engine.integrations.orchestrators.areal.experiments.outcome import (
    matching,
    pilot_a_report,
    report,
    revisions,
)
from rl_engine.integrations.orchestrators.areal.experiments.outcome.protocol_view import (
    ProtocolView,
    load_view,
)
from rl_engine.integrations.orchestrators.areal.experiments.outcome.spec import REPO_ROOT

SCHEMA = "rlkernel.areal.outcome.pilot_summary.v2"
OWN_TARGETS = "this seed's B0"
PILOT_SEED = 1  # the seed of phases pilot_a and pilot_b
# B2's per-run files (written by the B2 launch path; read here only).
PRESET_SELECTION_FILE = "preset_selection.json"
PRESET_EVIDENCE_FILE = "preset_evidence.json"
# Matched-controls keys ("<source>.<key>" of ``matching.compare``) on which B2 may differ from
# pilot a's B0, listed one by one: anything else that differs is a mismatch. In particular these
# stay matched: ``code.software.capture`` (it defines the clocks behind time-to-target),
# ``code.software.spec`` and ``.baseline``, the protocol, graders, evaluation and data
# preparation, and ``revisions.rl_kernel.git.dirty``.
B2_SELECTION_ENV = (  # the consistency selection, exported by the task 1 and task 2 interfaces
    "RL_KERNEL_MODE", "RL_KERNEL_CONSISTENCY",
    "RL_KERNEL_ATTENTION_CASE", "RL_KERNEL_FFN_CASE", "RL_KERNEL_LOGP_CASE",
    "RL_KERNEL_GROUPS", "RL_KERNEL_GROUP_MODE", "RL_KERNEL_MODEL_FAMILY", "RL_KERNEL_PRESET",
    "RL_KERNEL_GROUPS_VALIDATED",
)  # fmt: skip
B2_ARM_KEYS = ("spec.phase", *(f"spec.extra_env.{name}" for name in B2_SELECTION_ENV))
# The protocol lists the software revisions as a matched control, so these are a stated amendment
# to it: relaxed needs RL-Kernel code, a launcher and a kernel build newer than pilot a's tree.
B2_AMENDED_KEYS = (
    "arm.launcher",
    "revisions.rl_kernel.git.commit",
    "revisions.rl_kernel.git.describe",
    "revisions.rl_kernel.git.tree",
    "revisions.rl_kernel.tree_id",
    "revisions.rl_kernel.c_ext.name",
    "revisions.rl_kernel.c_ext.sha256_16",
    "code.software.arms",
    "code.software.backends",
    "code.software.common",
    "code.software.csrc",
    "code.software.distributed",
    "code.software.engines",
    "code.software.launcher",
    "code.software.prototype",
    "code.software.run_arm",
)
B2_EXPECTED = frozenset(B2_ARM_KEYS + B2_AMENDED_KEYS)
# AReaL is exempted by value, not by key. B2 needs the numerics-backend hook, so it runs on pilot
# a's AReaL (2.1.1) plus RL-Align/AReaL PRs 1-3 and nothing else; any other AReaL is a mismatch.
# Pilot a installed AReaL as a package, so its records may hold no commit.
AREAL_KEY = "revisions.areal."
PILOT_A_AREAL = {
    "commit": "b7ae4034740756fbc6f97e7ac8896e8495de55d0",
    "tree": "44174eac85b69a0313b7269856eceeb3e7d80f3c",
}
B2_AREAL = {
    "commit": "ee91b91754d8eb6ca6ab1f49c35f01621d72c1ac",
    "tree": "d6d0834f1f2558012f654728a7ace3503dbd7c71",
}
# Update durations are autocorrelated (they follow the output length, which drifts over tens of
# updates), so the step-time interval resamples blocks of updates, not single updates. The seed
# fixes the data order of both arms, so update i of one run and of the other see the same prompts
# and the drift is largely shared: both arms are resampled at the same block starts.
BLOCK_UPDATES = 30
COMBINED_PHASE = "pilot"
PHASE_OF_ARM = {"B0": "pilot_a", "B1": "pilot_a", "B2": "pilot_b"}
PILOT_ARMS = ("B0", "B1", "B2")
CANDIDATES = ("B1", "B2")
OPTIONAL_ARMS = ("B0+",)
ARM_TEXT = {
    "B0": "native AReaL, fused kernels",
    "B0+": "native + decoupled loss with a capped behaviour weight",
    "B1": "RL-Kernel strict (G1-G5)",
    "B2": "RL-Kernel relaxed preset",
}


@dataclass
class PilotRun:
    record: dict[str, Any]
    source: str
    selection: dict[str, Any] | None = None  # B2: preset_selection.json
    evidence: dict[str, Any] | None = None  # B2: preset_evidence.json
    gate: dict[str, Any] | None = None  # consistency.json (task 18 consistency_gate)
    matching: dict[str, Any] | None = None  # matching.json (after the run)
    run_dir: Path | None = None
    trial: str | None = None  # AReaL trial name: run id plus launch time, unique per launch

    @property
    def run_id(self) -> str:
        return str(self.record["run_id"])

    @property
    def arm(self) -> str:
        return str(self.record.get("arm"))

    @property
    def label(self) -> str:
        """Names one launch: a rerun keeps the run id, so the id alone does not."""

        return self.trial or self.source

    @property
    def created(self) -> str | None:
        value = (self.record.get("revisions") or {}).get("created")
        return str(value) if value else None

    @property
    def progress(self) -> str:
        record = self.record
        return (
            f"{record.get('status')} at {record.get('steps_completed')}/"
            f"{record.get('steps_planned')} updates"
        )

    @property
    def completed(self) -> bool:
        planned = int(self.record.get("steps_planned") or 0)
        done = int(self.record.get("steps_completed") or 0)
        return self.record.get("status") == "completed" and planned > 0 and done >= planned


def load_run(path: Path) -> PilotRun:
    run_dir = path if path.is_dir() else path.parent
    record = report.load_record(path)

    def optional(name: str) -> dict[str, Any] | None:
        file = run_dir / name
        return json.loads(file.read_text(encoding="utf-8")) if file.is_file() else None

    trial = (optional("launch/run.json") or {}).get("trial_name")
    return PilotRun(
        record,
        run_dir.name,
        selection=optional(PRESET_SELECTION_FILE),
        evidence=optional(PRESET_EVIDENCE_FILE),
        gate=optional("consistency.json"),
        matching=optional("matching.json"),
        run_dir=run_dir if path.is_dir() else None,
        trial=str(trial) if trial else None,
    )


# --------------------------------------------------------------------------- selection


@dataclass
class Selection:
    runs: dict[str, PilotRun] = field(default_factory=dict)  # arm -> run used
    reported_only: list[dict[str, Any]] = field(default_factory=list)  # other attempts
    excluded: list[dict[str, Any]] = field(default_factory=list)
    reasons: list[str] = field(default_factory=list)  # why the choice is provisional


def _launch_order(run: PilotRun) -> tuple[bool, str, str]:
    return (run.created is None, run.created or "", run.label)


def choose_run(arm: str, seed: int, members: Sequence[PilotRun]) -> tuple[PilotRun, list[str]]:
    """The run that stands for ``arm``, and why the choice is provisional (empty: only one run).

    The protocol's rerun policy: one rerun per failed run with the same seed, both reported. The
    first completed run by launch time is used, whatever order the runs are given in and whatever
    they score; without a completed run, the one with the most updates (first launched on a tie).
    """

    ordered = sorted(members, key=_launch_order)
    completed = [run for run in ordered if run.completed]
    used = completed[0] if completed else max(
        ordered, key=lambda run: int(run.record.get("steps_completed") or 0)
    )  # fmt: skip
    if len(ordered) == 1:
        return used, []
    others = "; ".join(f"{run.label} ({run.progress})" for run in ordered if run is not used)
    reasons = [
        (
            f"{arm} seed {seed} has {len(ordered)} runs: {used.label} ({used.progress}) is used "
            f"(first completed by launch time), not used: {others}"
            if completed
            else f"{arm} seed {seed} has {len(ordered)} runs and none completed: {used.label} "
            f"({used.progress}) is used, not used: {others}"
        )
    ]
    if len(completed) > 1:
        reasons.append(
            f"{arm} seed {seed} has {len(completed)} completed runs; the protocol only allows a "
            "rerun of a failed one"
        )
    if len(ordered) > 2:
        reasons.append(
            f"{arm} seed {seed} was launched {len(ordered)} times; the protocol allows one rerun"
        )
    if any(run.created is None for run in ordered):
        reasons.append(f"{arm} seed {seed}: a run has no launch time, so their order is by name")
    return used, reasons


def select_runs(runs: Sequence[PilotRun], view: ProtocolView, seed: int) -> Selection:
    """One run per arm: pilot phases, the pilot mode and seed. Others are listed, not used."""

    mode = str(view.phase("pilot_a")["rollout_mode"])
    selection = Selection()
    by_arm: dict[str, list[PilotRun]] = {}
    seen: set[Path] = set()
    for run in runs:
        record = run.record
        if run.run_dir is not None:
            if run.run_dir.resolve() in seen:
                continue  # the same directory given twice is one run
            seen.add(run.run_dir.resolve())
        reason = None
        if run.arm not in PILOT_ARMS + OPTIONAL_ARMS:
            reason = f"arm {run.arm} is not a pilot arm"
        elif run.arm in PHASE_OF_ARM and record.get("phase") != PHASE_OF_ARM[run.arm]:
            reason = f"phase {record.get('phase')}, pilot {run.arm} runs in {PHASE_OF_ARM[run.arm]}"
        elif record.get("mode") != mode:
            reason = f"mode {record.get('mode')}, the pilots are {mode}"
        elif record.get("seed") != seed:
            reason = f"seed {record.get('seed')}, the pilot seed is {seed}"
        if reason:
            selection.excluded.append(
                {"run_id": run.run_id, "run": run.label, "arm": run.arm, "reason": reason}
            )
        else:
            by_arm.setdefault(run.arm, []).append(run)
    for arm, members in by_arm.items():
        used, reasons = choose_run(arm, seed, members)
        selection.runs[arm] = used
        selection.reasons += reasons
        for other in sorted((m for m in members if m is not used), key=_launch_order):
            selection.reported_only.append(
                {"run_id": other.run_id, "run": other.label, "directory": other.source,
                 "arm": arm, "status": other.record.get("status"),
                 "reason": f"{other.progress}; {used.label} is used for {arm}"}  # fmt: skip
            )
    return selection


# --------------------------------------------------------------------------- per arm extras


def _mean(values: Sequence[float | None]) -> float | None:
    present = [float(v) for v in values if v is not None]
    return statistics.fmean(present) if present else None


def same_version_mismatch(run: PilotRun) -> dict[str, Any]:
    """From the run's ``consistency.json`` (task 18 gate) if present, else the run record."""

    gate = run.gate
    if gate is not None:
        tokens = gate.get("same_version_tokens")
        return {
            "source": "consistency.json",
            "expect": gate.get("expect"),
            "verdict": gate.get("verdict"),
            "tokens": tokens,
            "mismatched": gate.get("same_version_mismatch"),
            "rate": gate.get("same_version_mismatch_rate"),
            "problems": list(gate.get("problems") or []),
        }
    steps = run.record.get("steps", [])
    tokens = sum(float(s.get("same_version_tokens") or 0.0) for s in steps)
    mismatched = sum(float(s.get("same_version_mismatch") or 0.0) for s in steps)
    return {
        "source": "run_record" if tokens else None,
        "expect": None,
        "verdict": None,
        "tokens": tokens or None,
        "mismatched": mismatched if tokens else None,
        "rate": mismatched / tokens if tokens else None,
        "problems": [],
    }


def bitwise_status(arm: str, sv: Mapping[str, Any]) -> str:
    """How the arm may be reported (#872 section 2): only a passed strict gate is bitwise."""

    if arm == "B2":
        return "not bitwise (relaxed)"
    if arm != "B1":
        return "native"
    if sv.get("expect") == "strict" and sv.get("verdict") == "PASS":
        return f"bitwise: 0 of {_fmt(sv.get('tokens'), 0)} same-version tokens differ"
    if sv.get("verdict") == "FAIL":
        return f"strict gate FAILED ({_fmt(sv.get('mismatched'), 0)} same-version tokens differ)"
    return "bitwise unverified (no strict gate result)"


def _b2_areal_expected(leaf: str, diff: Mapping[str, Any]) -> bool:
    """Whether an AReaL revision difference is pilot a's AReaL against B2's pinned one."""

    reference, candidate = diff.get("reference"), diff.get("candidate")
    if leaf in B2_AREAL:
        return candidate == B2_AREAL[leaf] and reference in (None, PILOT_A_AREAL[leaf])
    if leaf == "describe":  # "<tag>-<n>-g<short commit>", or the short commit without tags
        short = str(candidate or "").rsplit("-g", 1)[-1]
        return len(short) >= 7 and B2_AREAL["commit"].startswith(short)
    return leaf == "dirty" and reference is None and candidate is False


def b2_areal_problem(revisions: Mapping[str, Any]) -> str | None:
    """Two unrecorded commits compare as equal, so B2 has to record the AReaL it ran on."""

    if (revisions.get("areal") or {}).get("commit"):
        return None
    return "B2's AReaL commit is not recorded (run it from a git checkout, --areal-root)"


def b2_expected(key: str, diff: Mapping[str, Any] | None = None) -> bool:
    """Whether a matched-controls difference is one B2 may have (exact keys; AReaL by value)."""

    if key.startswith(AREAL_KEY) and diff is not None:
        return _b2_areal_expected(key.removeprefix(AREAL_KEY), diff)
    if key == "spec.extra_env" and diff is not None:
        # an empty extra_env flattens to one leaf; B2's selection export replaces it
        return all(diff.get(side) in ({}, None) for side in ("reference", "candidate"))
    if key == "revisions.rl_kernel.c_ext" and diff is not None:
        # a tree without a built _C records null instead of the two leaves
        return any(diff.get(side) is None for side in ("reference", "candidate"))
    return key in B2_EXPECTED


def b2_view(result: Mapping[str, Any]) -> dict[str, Any]:
    """``matching.compare`` result with B2's exempted differences moved out, verdict redone.

    A result that already went through a B2 view is classified again from scratch, so an older or
    wider exemption list never survives into the summary.
    """

    out = copy.deepcopy(dict(result))
    for diff in out.pop("b2_expected_differences", None) or []:
        source, _, rest = str(diff["key"]).partition(".")
        control = out["controls"].setdefault(
            matching.control_for(source, rest), {"compared": 0, "differences": []}
        )
        control["differences"].append(diff)
    expected: list[dict[str, Any]] = []
    for control in out["controls"].values():
        kept: list[dict[str, Any]] = []
        for diff in control["differences"]:
            (expected if b2_expected(str(diff["key"]), diff) else kept).append(diff)
        control["differences"] = kept
        control["matched"] = not kept
    # Revision keys allowed by name when the run was launched face the same list.
    allowed: list[dict[str, Any]] = []
    for diff in out.get("allowed_revision_differences") or []:
        (expected if b2_expected(str(diff["key"]), diff) else allowed).append(diff)
    if allowed:
        out["controls"].setdefault("software_revisions", {"compared": 0, "differences": []})
        out["controls"]["software_revisions"]["differences"] += allowed
        out["controls"]["software_revisions"]["matched"] = False
    out["allowed_revision_differences"] = []
    mismatched = [name for name, control in out["controls"].items() if not control["matched"]]
    out["b2_expected_differences"] = expected
    out["mismatched_controls"] = mismatched
    out["matched"] = not mismatched
    out["b2_rule"] = [*sorted(B2_EXPECTED), f"{AREAL_KEY}commit={B2_AREAL['commit']}"]
    return out


def recorded_matching_problems(
    result: Mapping[str, Any], run: PilotRun, reference: PilotRun
) -> list[str]:
    """Why a recorded ``matching.json`` cannot be counted for the two runs this summary uses."""

    problems = []
    trials = result.get("trials") or {}
    for side, selected in (("reference", reference), ("candidate", run)):
        # A run id is shared by reruns, so only the trial name ties the file to a run.
        if not trials.get(side):
            problems.append(f"it does not name its {side}'s trial (run matching again)")
        elif str(trials[side]) != selected.trial:
            problems.append(f"its {side} is {trials[side]}, this summary uses {selected.label}")
    flat = {
        side: matching.flatten(selected.record.get("revisions") or {})
        for side, selected in (("reference", reference), ("candidate", run))
    }
    prefix = "revisions."
    for diff in result.get("allowed_revision_differences") or []:
        key = str(diff["key"]).removeprefix(prefix)
        for side in ("reference", "candidate"):
            if flat[side] and flat[side].get(key) != diff.get(side):
                problems.append(f"{prefix}{key} of its {side} is not the selected run's")
    return problems


def _artefacts(run: PilotRun) -> matching.RunArtefacts | None:
    """The run's settings files, or None when the directory lacks one the comparison needs."""

    if run.run_dir is None:
        return None
    artefacts = matching.RunArtefacts.from_dir(run.run_dir)
    return artefacts if artefacts.spec and artefacts.config and artefacts.revisions else None


def controls_against_b0(
    run: PilotRun, reference: PilotRun | None, view: ProtocolView
) -> dict[str, Any] | None:
    """Matched controls of ``run`` against the B0 run this summary uses (B2 through its view).

    ``matching.json`` was written when the run ended, possibly against another launch of B0. So
    the comparison is redone here from the two run directories, and the recorded result is used
    only when its trial names are those of the two runs: it adds the code fingerprints, which the
    B0 directory does not carry. ``ok`` is True only when the redone comparison and the recorded
    one (if any) both match; None when nothing ties the check to the selected B0.
    """

    if run.arm == "B0":
        return None
    out: dict[str, Any] = {
        "ok": None, "source": None, "reference": None if reference is None else reference.label,
        "mismatched_controls": [], "differing_keys": [], "expected": [],
        "allowed_revision_differences": [], "problems": [], "notes": [],
    }  # fmt: skip
    if reference is None:
        out["problems"] = ["no B0 run to compare with"]
        return out
    recorded = run.matching
    results = {}
    if recorded is not None:
        stale = recorded_matching_problems(recorded, run, reference)
        if stale:
            out["problems"] += [f"matching.json is not counted: {text}" for text in stale]
        else:
            results["matching.json"] = recorded
    mine, base = _artefacts(run), _artefacts(reference)
    if mine is not None and base is not None:
        allowed = [
            str(diff["key"]).removeprefix("revisions.")
            for diff in (results.get("matching.json") or {}).get("allowed_revision_differences", [])
        ]
        results["redone"] = matching.compare(
            base, mine, protocol=view.data, allow_revision_keys=allowed
        )
    else:
        out["problems"].append(
            "not redone against the selected B0 (run_spec.json, revisions.json or "
            "launch/config.yaml missing)"
        )
    if not results:
        return out
    if run.arm == "B2":
        results = {name: b2_view(result) for name, result in results.items()}
        areal = b2_areal_problem(run.record.get("revisions") or {})
        out["problems"] += [areal] if areal else []
    differences: set[str] = set()
    expected: set[str] = set()
    allowed_keys: set[str] = set()
    mismatched: set[str] = set()
    for result in results.values():
        mismatched.update(result["mismatched_controls"])
        for control in result["controls"].values():
            differences.update(str(diff["key"]) for diff in control["differences"])
        expected.update(str(d["key"]) for d in result.get("b2_expected_differences") or [])
        allowed_keys.update(str(d["key"]) for d in result["allowed_revision_differences"])
    code_compared = any(
        not any("code not compared" in note for note in result.get("notes") or [])
        for result in results.values()
    )
    if not code_compared:
        out["problems"].append("code fingerprints not compared")
    out.update(
        source=" + ".join(results),
        mismatched_controls=sorted(mismatched),
        differing_keys=sorted(differences),
        expected=sorted(expected),
        allowed_revision_differences=sorted(allowed_keys),
        notes=sorted({n for result in results.values() for n in result.get("notes") or []}),
    )
    if differences or mismatched:
        out["ok"] = False
    elif "redone" in results and not out["problems"]:
        out["ok"] = True
    return out


def dirty_trees(run: PilotRun) -> list[str]:
    revs = run.record.get("revisions") or {}
    nodes = {"AReaL": revs.get("areal"), "RL-Kernel": (revs.get("rl_kernel") or {}).get("git")}
    return [name for name, node in nodes.items() if (node or {}).get("dirty")]


def preset_block(run: PilotRun, protocol_preset: str | None) -> dict[str, Any] | None:
    if run.arm != "B2":
        return None
    selection = run.selection or {}
    preset = selection.get("preset") or {}
    evidence = run.evidence or {}
    # Without the selection file there is no preset identity, whatever the evidence says.
    adherence = evidence.get("status", "no_evidence") if run.selection else "no_selection"
    problems = []
    if run.selection is None:
        problems.append(f"{PRESET_SELECTION_FILE} missing: no preset identity or group selection")
    else:
        if preset.get("name") != protocol_preset:
            problems.append(f"preset {preset.get('name')}, the protocol's B2 is {protocol_preset}")
        if not preset.get("sha256") or not selection.get("rl_kernel_groups"):
            problems.append(f"{PRESET_SELECTION_FILE} has no preset hash or group selection")
        observed = (evidence.get("preset") or {}).get("sha256")
        if observed is not None and observed != preset.get("sha256"):
            problems.append(f"{PRESET_EVIDENCE_FILE} is about another preset")
    return {
        "name": preset.get("name"),
        "version": preset.get("version"),
        "sha256": preset.get("sha256"),
        "rl_kernel_groups": selection.get("rl_kernel_groups"),
        "native_groups": selection.get("native_groups"),
        "error_bounds": preset.get("error_bounds"),
        "adherence": adherence,
        "problems": problems,
        "deviates_from_preset": evidence.get("deviates_from_preset"),
        "deviation_reasons": evidence.get("reasons", []),
        "evidence_missing": evidence.get("evidence_missing", []),
        "bitwise_claim": False,
    }


def _prefix_sums(values: Sequence[float]) -> list[float]:
    """Running sums over the values written twice, so a circular block is one subtraction."""

    return [0.0, *itertools.accumulate([*values, *values])]


def _block_means(
    prefixes: Sequence[Sequence[float]], block: int, rng: random.Random
) -> list[float]:
    """Means of one circular-block resample, the same blocks taken from every run."""

    n = (len(prefixes[0]) - 1) // 2
    totals, left = [0.0] * len(prefixes), n
    while left > 0:
        start, size = rng.randrange(n), min(block, left)
        for i, prefix in enumerate(prefixes):
            totals[i] += prefix[start + size] - prefix[start]
        left -= size
    return [total / n for total in totals]


def block_ratio_ci(
    base: Sequence[tuple[int, float]],
    candidate: Sequence[tuple[int, float]],
    *,
    block: int = BLOCK_UPDATES,
    samples: int = report.BOOTSTRAP_SAMPLES,
    seed: int = 0,
) -> list[float] | None:
    """95 % interval of mean(candidate)/mean(base), resampling circular blocks of updates.

    Each run is its (update, duration) pairs, as ``report.steady_updates`` gives them.
    Both runs are resampled at the same block starts, because update i of each saw the same
    prompts: the drift they share cancels in the ratio and is not counted as noise. None for runs
    that do not cover the same updates (they do not pair) and with fewer than two blocks per run
    (too short to see how much the autocorrelated durations vary).
    """

    if [update for update, _ in base] != [update for update, _ in candidate]:
        return None
    if len(base) < 2 * block:
        return None
    rng = random.Random(seed)
    prefixes = tuple(_prefix_sums([seconds for _, seconds in run]) for run in (candidate, base))
    draws = sorted(
        ours / theirs
        for ours, theirs in (_block_means(prefixes, block, rng) for _ in range(samples))
    )
    return [draws[int(0.025 * samples)], draws[int(0.975 * samples) - 1]]


def time_ratio_bracket(mine: Any, base: Any, view: ProtocolView) -> dict[str, float | None]:
    """The time-to-target ratio had the arm reached the target one evaluation earlier or later.

    Evaluations come every ``evaluation.cadence_steps`` updates, so the crossing, and with it the
    ratio, is known only to one evaluation.
    """

    hit, ref = mine.hit.get(view.primary), base.hit.get(view.primary)
    out: dict[str, float | None] = {"earlier": None, "later": None}
    if not hit or not ref or not ref["hours"]:
        return out
    clocks = {p.updates: p.clock_s for p in mine.points if p.clock_s is not None}
    for name, updates in (("earlier", hit["steps"] - view.cadence),
                          ("later", hit["steps"] + view.cadence)):  # fmt: skip
        if updates > 0 and updates in clocks:
            out[name] = clocks[updates] / 3600 / ref["hours"]
    return out


# --------------------------------------------------------------------------- summary


REVISE_PROTOCOL = "revise the protocol before any further run (Targets, rule 4)"


def _outcome_next(view: ProtocolView, outcome: str) -> str:
    for item in view.data["pilot_decision"]["outcomes"]:
        if item["id"] == outcome:
            return str(item["next"])
    return REVISE_PROTOCOL if outcome == report.UNINFORMATIVE else ""


def most_promising(
    results: Sequence[Mapping[str, Any]], ran: Sequence[str]
) -> tuple[str, str] | None:
    """The candidate that comes closest to a gain, and what it was chosen by: the lowest
    time-to-target ratio, else the lowest steps-to-target ratio, else the first that ran (B1
    before B2)."""

    candidates = [arm for arm in CANDIDATES if arm in ran]
    by_arm = {item["arm"]: item for item in results}

    def rank(arm: str) -> tuple[bool, float, bool, float]:
        item = by_arm.get(arm) or {}
        time, steps = item.get("time_ratio"), item.get("steps_ratio")
        return (time is None, time or 0.0, steps is None, steps or 0.0)

    if not candidates:
        return None
    best = min(candidates, key=rank)
    no_time, _, no_steps, _ = rank(best)
    if not no_time:
        return best, "lowest time-to-target ratio"
    if not no_steps:
        return best, "lowest steps-to-target ratio; no arm has a time-to-target ratio"
    return best, "no arm has a time- or steps-to-target ratio, so the first in arm order"


def next_runs(view: ProtocolView, outcome: str | None, arms: Sequence[str], ran: Sequence[str],
              seed: int, results: Sequence[Mapping[str, Any]] = ()) -> dict[str, Any]:  # fmt: skip
    """What to run after the pilot, per the decision table."""

    full = view.phase("full_async")
    # The protocol's multi-seed check after a no_gain pilot: the full comparison's other seeds.
    check_seeds = [s for s in full["seeds"] if s != PILOT_SEED]
    if outcome == "confirm_arm":
        return {"phase": "full_async", "arms": ["B0", "B0+", *arms], "seeds": list(full["seeds"]),
                "note": "finalize presets after the multi-seed comparison (task 15)"}  # fmt: skip
    if outcome == "confirm_relaxed_first":
        return {"phase": "full_async", "arms": ["B0", "B0+", "B2"], "seeds": list(full["seeds"]),
                "note": "strict (B1) stays the numerical reference"}  # fmt: skip
    if outcome == "optimize_strict_first":
        return {
            "phase": "task 22 first",
            "arms": list(arms),
            "seeds": list(full["seeds"]),
            "note": "reduce strict-path step time (task 22), then confirm these arms",
        }
    if outcome == "no_gain":
        note = (
            "small multi-seed check before concluding; if confirmed on Dense, longer "
            "sequences or MoE; if still none, report strict as a reproducibility and "
            "diagnosis tool"
        )
        if seed in check_seeds:
            note = f"seed {seed} is part of that check; read it with the other seeds. " + note
        best = most_promising(results, ran)
        if best is not None:
            note += f". Run B0 and the most promising arm, {best[0]} ({best[1]})"
        return {"phase": "pilot check", "arms": ["B0", *([best[0]] if best else [])],
                "seeds": check_seeds, "note": note}  # fmt: skip
    if outcome == report.UNINFORMATIVE:
        return {"phase": "protocol revision", "arms": [], "seeds": [],
                "note": "B0's gain is below the protocol's minimum, so the task is uninformative "
                        "at this budget; " + REVISE_PROTOCOL}  # fmt: skip
    return {"phase": None, "arms": [], "seeds": [],
            "note": "no decision: run the missing arms and evaluations"}  # fmt: skip


def _targets_rule(view: ProtocolView) -> str:
    """sha256 of the protocol sections that define a target and its score."""

    sections = {k: view.data[k] for k in ("evaluation", "targets", "score_margin",
                                          "time_to_target", "phases")}  # fmt: skip
    # Which seeds a phase registers does not change how a target is computed.
    sections["phases"] = {k: v for k, v in sections["phases"]["pilot_a"].items() if k != "seeds"}
    return hashlib.sha256(json.dumps(sections, sort_keys=True).encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class FrozenTargets:
    targets: dict[str, float]
    source: str
    file: str
    sha256: str


def frozen_targets_from(path: Path, view: ProtocolView) -> FrozenTargets:
    """Pilot a's targets from its ``pilot_summary.json``; raises ValueError unless that summary
    can serve as the protocol's freeze: this schema, protocol and targets rule, the pilot seed,
    targets computed from its own completed B0 run, and values the protocol validator accepts."""

    raw = path.read_bytes()
    payload = json.loads(raw.decode("utf-8"))
    b0 = (payload.get("arms") or {}).get("B0") or {}
    steps = b0.get("steps") or [None, None]
    targets = payload.get("targets") or {}
    problems = []
    if payload.get("schema") != SCHEMA:
        problems.append(f"schema {payload.get('schema')}, expected {SCHEMA}")
    if payload.get("protocol") != view.label:
        problems.append(f"protocol {payload.get('protocol')}, this summary uses {view.label}")
    if (payload.get("provenance") or {}).get("targets_rule_sha256") != _targets_rule(view):
        problems.append("its protocol defines targets or evaluation differently")
    if payload.get("seed") != PILOT_SEED:
        problems.append(f"seed {payload.get('seed')}, the pilot seed is {PILOT_SEED}")
    if payload.get("targets_source") != OWN_TARGETS:
        problems.append(f"its targets come from: {payload.get('targets_source')}")
    if b0.get("status") != "completed" or steps[0] != steps[1]:
        problems.append(f"its B0 run is {b0.get('status')} at {steps[0]}/{steps[1]} updates")
    if targets.get(view.primary) is None:
        problems.append(f"no {view.primary} target")
    values = {bench: value for bench, value in targets.items() if value is not None}
    # The validator rejects frozen targets in a proposal; that status is reported as a reason for
    # a provisional decision, and everything else it checks (names, ranges) is enforced here.
    accepted = {**view.data, "status": "accepted",
                "targets": {**view.data["targets"], "frozen_targets": values}}  # fmt: skip
    problems += protocol_module.validate_protocol(accepted)
    if view.frozen_targets:
        problems.append("the protocol file already has frozen_targets; use those")
    if problems:
        raise ValueError(f"{path.name} cannot freeze the targets: " + "; ".join(problems))
    return FrozenTargets(
        targets={bench: float(value) for bench, value in values.items()},
        source=f"frozen from seed {payload['seed']} B0 ({b0.get('run', b0.get('run_id'))})",
        file=path.name,
        sha256=hashlib.sha256(raw).hexdigest(),
    )


def with_frozen_targets(view: ProtocolView, frozen: FrozenTargets) -> ProtocolView:
    """``view`` with the frozen targets set in memory; the protocol file is not changed."""

    data = copy.deepcopy(dict(view.data))
    data["targets"] = {**data["targets"], "frozen_targets": dict(frozen.targets)}
    return ProtocolView(data, source=view.source)


def _public_path(path: Path) -> str:
    """Repository-relative path, or the bare file name: absolute paths are never written."""

    try:
        return path.resolve().relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return path.name


@functools.cache
def _generator_revision() -> dict[str, Any] | None:
    """The RL-Kernel tree this process runs from; read once (git status is slow on shared disks)."""

    return revisions.git_revision(REPO_ROOT)


def provenance(view: ProtocolView, protocol: Path | None = None) -> dict[str, Any]:
    """What this summary was made from: the protocol file and the RL-Kernel revision."""

    path = Path(protocol) if protocol is not None else protocol_module.DEFAULT_PROTOCOL_PATH
    return {
        "protocol_file": _public_path(path),
        "protocol_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "targets_rule_sha256": _targets_rule(view),
        "generated_by": _generator_revision(),
    }


def pilot_setup(run: PilotRun | None, view: ProtocolView) -> dict[str, Any]:
    """Model and data from the protocol, hardware and layout from the run's record."""

    record = {} if run is None else run.record
    layout = record.get("layout") or {}
    gpus = ((record.get("revisions") or {}).get("gpus") or {}).get("models") or []
    return {
        "model": view.model_name.rsplit("/", 1)[-1],
        "train_data": str(view.data["data"]["train"]["name"]),
        "n_nodes": layout.get("n_nodes"),
        "n_gpus_per_node": layout.get("n_gpus_per_node"),
        "gpu": " / ".join(str(name).removeprefix("NVIDIA ") for name in gpus) or None,
        "n_gpus": record.get("n_gpus"),
        "train_tp": layout.get("train_tp"),
        "rollout_tp": layout.get("rollout_tp"),
        "max_offpolicyness": layout.get("max_offpolicyness"),
    }


def hardware_text(setup: Mapping[str, Any]) -> str:
    if setup["n_nodes"] is None or setup["n_gpus_per_node"] is None:
        return "hardware not recorded"
    return f"{setup['n_nodes']} × {setup['n_gpus_per_node']} {setup['gpu'] or 'GPUs'}"


def build_summary(
    runs: Sequence[PilotRun],
    view: ProtocolView,
    *,
    seed: int = 1,
    frozen: FrozenTargets | None = None,
    protocol: Path | None = None,
) -> dict[str, Any]:
    """Score one seed. ``frozen``: pilot a's targets instead of this seed's B0 (``view`` is the
    protocol as loaded). ``protocol``: the file ``view`` was loaded from, for the provenance."""

    origin = provenance(view, protocol)
    if frozen is not None:
        view = with_frozen_targets(view, frozen)
    selection = select_runs(runs, view, seed)
    used = selection.runs
    joined = []
    for run in used.values():
        record = copy.deepcopy(run.record)
        record["source_phase"] = record.get("phase")
        record["phase"] = COMBINED_PHASE
        joined.append(record)
    built = report.build_report(joined, view) if joined else {"groups": [], "_summaries": []}
    group = built["groups"][0] if built["groups"] else None
    summaries = {s.arm: s for s in built["_summaries"]}
    decision = None
    if group is not None:
        decision = report.pilot_decision(
            view,
            [s for s in built["_summaries"] if s.arm in PILOT_ARMS],
            group["targets"],
            group["target_notes"],
        )

    provisional: list[str] = list(selection.reasons)
    phase_seeds = list(view.phase("pilot_a")["seeds"])
    if used and seed not in phase_seeds:
        provisional.append(
            f"seed {seed} is not registered for pilot_a in {origin['protocol_file']} "
            f"({phase_seeds})"
        )
    if frozen is not None:
        provisional.append(
            f"targets {frozen.source} through {frozen.file}, not through the protocol: its status "
            f"is {view.status}, and it accepts frozen_targets only once accepted"
        )
        if seed != PILOT_SEED:
            provisional.append(
                f"the protocol fixes the targets for full-comparison seeds (Targets, rule 5) and "
                f"does not say which targets the check seed {seed} uses"
            )
    missing = [arm for arm in PILOT_ARMS if arm not in used]
    if missing:
        provisional.append(f"missing arm(s): {', '.join(missing)}")
    primary = view.primary
    targets = group["targets"] if group else {}
    if group and targets.get(primary) is None:
        provisional.append(f"no {primary} target: {group['target_notes'].get(primary)}")
    b0 = summaries.get("B0")
    for result in decision["results"] if decision else []:
        result["time_ratio_bracket"] = time_ratio_bracket(summaries[result["arm"]], b0, view)
    if b0 is not None and targets.get(primary) is not None and not b0.hit.get(primary):
        provisional.append(
            f"B0 did not reach the {primary} target (censored); the pilot rule then counts no arm "
            "as faster in time (the full comparison would count a censored B0 seed as 'faster')"
        )
    planned = int(view.phase("pilot_a")["steps"])
    arms_out: dict[str, Any] = {}
    reference = used.get("B0")
    for arm, run in sorted(used.items(), key=lambda kv: report.ARM_ORDER.index(kv[0])
                           if kv[0] in report.ARM_ORDER else 99):  # fmt: skip
        s = summaries.get(arm)
        record = run.record
        if record.get("status") != "completed":
            provisional.append(f"{arm} run {run.label} status {record.get('status')}")
        if record.get("deviations_from_protocol"):
            provisional.append(f"{arm} run deviates from the protocol "
                               f"({sorted(record['deviations_from_protocol'])})")  # fmt: skip
        if int(record.get("steps_planned") or 0) != planned:
            provisional.append(
                f"{arm} budget {record.get('steps_planned')} updates, protocol {planned}"
            )
        controls = controls_against_b0(run, reference, view)
        if controls is not None and controls["ok"] is False:
            provisional.append(
                f"{arm} controls differ from B0 ({', '.join(controls['mismatched_controls'])}): "
                f"{', '.join(controls['differing_keys'])}"
            )
        elif controls is not None and controls["ok"] is None:
            provisional.append(f"{arm} controls not verified against the B0 run used")
        provisional += [f"{arm} controls: {text}" for text in (controls or {}).get("problems", [])]
        provisional += [f"{arm} ran from a dirty {name} tree" for name in dirty_trees(run)]
        sv = same_version_mismatch(run)
        bitwise = bitwise_status(arm, sv)
        if arm == "B1" and not bitwise.startswith("bitwise:"):
            provisional.append(f"B1 {bitwise}")
        preset = preset_block(run, view.data["arms"]["B2"].get("preset"))
        if preset is not None:
            provisional += [f"B2 preset: {text}" for text in preset["problems"]]
            if preset["adherence"] != "as_preset" or preset["deviates_from_preset"]:
                provisional.append(f"B2 preset adherence: {preset['adherence']}")
        arms_out[arm] = {
            "run_id": run.run_id,
            "run": run.label,
            "directory": run.source,
            "created": run.created,
            "label": ARM_TEXT.get(arm, arm),
            "status": record.get("status"),
            "steps": [record.get("steps_completed"), record.get("steps_planned")],
            "final": None if s is None else s.final,
            "hit": None if s is None else s.hit,
            "steady_step_s": None if s is None else s.steady_step_s,
            "startup_s": record.get("startup_s"),
            "step_breakdown_s": pilot_a_report.step_breakdown(record),
            "same_version_mismatch": sv,
            "staleness": record.get("realized_staleness") or {},
            "controls": controls,
            "preset": preset,
            "bitwise": bitwise,
            "ratio_deviation": pilot_a_report.ratio_decomposition(record, consistency=run.gate),
            "revisions": _short_revisions(record.get("revisions") or {}),
        }
    rows = group["rows"] if group else []
    durations = {arm: report.steady_updates(run.record) for arm, run in used.items()}
    for row in rows:
        row["step_time_vs_native_ci95_iid"] = row["step_time_vs_native_ci95"]
        row["step_time_vs_native_ci95"] = (
            block_ratio_ci(durations["B0"], durations[row["arm"]])
            if "B0" in durations and row["arm"] != "B0"
            else None
        )
        if row["staleness"]["confound"]:
            provisional.append(f"{row['arm']} realized staleness differs from B0 (lag0 > 0.10)")
    outcome = decision["outcome"] if decision else None
    winners = decision["arms"] if decision else []
    return {
        "schema": SCHEMA,
        "protocol": view.label,
        "seed": seed,
        "mode": view.phase("pilot_a")["rollout_mode"],
        "budget_updates": planned,
        "primary": primary,
        "targets": targets,
        "target_notes": {
            bench: frozen.source if frozen is not None and bench in frozen.targets else note
            for bench, note in (group["target_notes"] if group else {}).items()
        },
        "targets_source": (
            frozen.source if frozen is not None
            else "protocol frozen_targets" if view.frozen_targets
            else OWN_TARGETS
        ),  # fmt: skip
        "targets_file": None if frozen is None else {"file": frozen.file, "sha256": frozen.sha256},
        "provenance": origin,
        "setup": pilot_setup(reference or next(iter(used.values()), None), view),
        "rows": rows,
        "decision": {
            "outcome": outcome,
            "arms": winners,
            "next": _outcome_next(view, outcome) if outcome else None,
            "results": decision["results"] if decision else [],
            "provisional": list(dict.fromkeys(provisional)),
            "amendments": protocol_amendments(arms_out),
            "faster_time_ratio": view.faster_time_ratio,
            "fewer_steps_ratio": view.fewer_steps_ratio,
            "cadence": view.cadence,
            "next_runs": next_runs(
                view, outcome, winners, list(used), seed, decision["results"] if decision else ()
            ),
        },
        "arms": arms_out,
        "missing_arms": missing,
        "reported_only": selection.reported_only,
        "excluded": selection.excluded,
        "_built": built,
    }


def protocol_amendments(arms: Mapping[str, Any]) -> list[str]:
    """Where the comparison departs from the protocol on purpose, for the decision text."""

    def commit(arm: str) -> str:
        revisions = (arms.get(arm) or {}).get("revisions") or {}
        return str(revisions.get("rl_kernel") or "not recorded")

    base = commit("B0")
    out = []
    controls = (arms.get("B1") or {}).get("controls") or {}
    allowed = list(controls.get("allowed_revision_differences") or [])
    if allowed:
        ours = commit("B1")
        if controls.get("ok"):
            rest = "No other revision, code fingerprint or built `_C` hash differs"
        elif controls.get("mismatched_controls"):
            rest = f"Other controls differ too: {', '.join(controls['mismatched_controls'])}"
        else:
            rest = "Whether anything else differs is not verified"
        out.append(
            f"B1 runs on RL-Kernel {ours}, pilot a's B0 on {base}. The protocol lists the "
            "RL-Kernel revision as a matched control (Matched controls); B1's launch allowed "
            f"these revision names to differ: {', '.join(allowed)}. {rest}"
        )
    expected = ((arms.get("B2") or {}).get("controls") or {}).get("expected", [])
    used = [key for key in expected if key in B2_AMENDED_KEYS]
    if used:
        ours = commit("B2")
        out.append(
            f"B2 runs on RL-Kernel {ours}, pilot a's B0 on {base}. The protocol lists the "
            "RL-Kernel revision as a matched control (Matched controls); B2 is exempted from it "
            "because relaxed needs code, a launcher and a kernel build that pilot a's tree does "
            f"not have. Differences under this exemption: {', '.join(used)}"
        )
    if any(key.startswith(AREAL_KEY) for key in expected):
        theirs = _areal((arms.get("B0") or {}).get("revisions") or {})
        out.append(
            f"B2 runs on AReaL {B2_AREAL['commit'][:9]}, pilot a's B0 on {theirs}. The protocol "
            "lists the AReaL revision as a matched control (Matched controls); B2 is exempted "
            "from it for this one commit: pilot a's AReaL plus the numerics-backend hook, the "
            "vLLM extra arguments and the consistency statistics (RL-Align/AReaL PRs 1-3)"
        )
    return out


def _short_revisions(rev: Mapping[str, Any]) -> dict[str, Any]:
    def commit(node: Any) -> str | None:
        value = (node or {}).get("commit") if isinstance(node, Mapping) else None
        return value[:9] if isinstance(value, str) else None

    packages = rev.get("packages") or {}
    gpus = rev.get("gpus") or {}
    return {
        "areal": commit(rev.get("areal")),
        "areal_version": packages.get("areal"),
        "rl_kernel": commit((rev.get("rl_kernel") or {}).get("git")),
        "vllm": packages.get("vllm"),
        "torch": packages.get("torch"),
        "megatron_core": packages.get("megatron-core"),
        "gpus": gpus.get("models"),
    }


# --------------------------------------------------------------------------- rendering


def _fmt(value: Any, digits: int = 3) -> str:
    return report._fmt(value, digits)


def _ratio(results: Sequence[Mapping[str, Any]], arm: str, key: str) -> str:
    for item in results:
        if item["arm"] == arm:
            return _fmt(item[key], 2) + ("x" if item[key] is not None else "")
    return "n/a"


def _bracket(item: Mapping[str, Any]) -> str:
    bracket = item.get("time_ratio_bracket") or {}
    if bracket.get("earlier") is None and bracket.get("later") is None:
        return ""
    return f" [{_fmt(bracket.get('earlier'), 2)}, {_fmt(bracket.get('later'), 2)}]"


def decision_lines(summary: Mapping[str, Any]) -> list[str]:
    d = summary["decision"]
    if d["outcome"] is None:
        lines = [
            "**Pilot decision: none.** It needs B0 with its step-0 and final evaluations, and at "
            "least one of B1/B2."
        ]
    else:
        arms = ", ".join(d["arms"]) or "none"
        lines = [f"**Pilot decision: `{d['outcome']}`** (arms: {arms}). Protocol: {d['next']}."]
        lines.append("")
        lines.append(
            f"Rule (#906 `classify_pilot_outcome`): faster in time = time-to-target ratio vs B0 "
            f"≤ {d['faster_time_ratio']}; fewer steps = steps-to-target ratio ≤ "
            f"{d['fewer_steps_ratio']}; within margin = final-window {summary['primary']} not "
            "below B0 by more than the score margin. In brackets: the time ratio had the arm "
            f"reached the target one evaluation ({d['cadence']} updates) earlier or later."
        )
        lines.append("")
        lines.append("| arm | within margin | steps-to-target / B0 | time-to-target / B0 |")
        lines.append("|---|---|---:|---:|")
        for item in d["results"]:
            lines.append(
                f"| {item['arm']} | {'yes' if item['within_margin'] else 'no'} | "
                f"{_ratio(d['results'], item['arm'], 'steps_ratio')} | "
                f"{_ratio(d['results'], item['arm'], 'time_ratio')}{_bracket(item)} |"
            )
    nxt = d["next_runs"]
    arms_text = ", ".join(nxt["arms"]) or "—"
    seeds_text = ", ".join(str(seed) for seed in nxt["seeds"]) or "—"
    lines += ["", f"Next: {nxt['phase'] or '—'}; arms {arms_text}; seeds {seeds_text}. "
                  f"{nxt['note'][:1].upper()}{nxt['note'][1:]}."]  # fmt: skip
    if d["amendments"]:
        lines += ["", "Protocol amendment:"] + [f"- {text}." for text in d["amendments"]]
    if d["provisional"]:
        lines += ["", "Provisional because:"] + [f"- {reason}" for reason in d["provisional"]]
    return lines


def _groups(groups: Sequence[str] | None) -> str:
    return ", ".join(groups) if groups else "n/a"


def arm_detail_lines(summary: Mapping[str, Any]) -> list[str]:
    lines = [
        "| arm | run | status | updates | step s (rollout / train / recompute / weights / other) | "
        "same-version mismatch | lag0 / mean lag | controls vs B0 | consistency |",
        "|---|---|---|---:|---|---:|---|---|---|",
    ]
    for arm, info in summary["arms"].items():
        b = info["step_breakdown_s"]
        breakdown = " / ".join(
            _fmt(b.get(k), 1)
            for k in ("rollout", "train_step", "recompute_logp", "update_weights", "other")
        )
        sv = info["same_version_mismatch"]
        mismatch = "n/a" if sv["rate"] is None else f"{sv['rate']:.2%}"
        st = info["staleness"]
        controls = info["controls"]
        if controls is None:
            ctl = "reference"
        elif controls["ok"] is None:
            ctl = "not verified"
        else:
            differ = ", ".join(controls["mismatched_controls"])
            ctl = f"matched ({controls['reference']})" if controls["ok"] else f"differ: {differ}"
        if controls is not None and controls["expected"]:
            ctl += f"; {len(controls['expected'])} exempted for B2"
        if controls is not None and controls["allowed_revision_differences"]:
            ctl += f"; {len(controls['allowed_revision_differences'])} revision names allowed"
        if arm == "B2" and info["preset"]:
            p = info["preset"]
            consistency = (
                f"relaxed `{p['name']}` {p['version']} (sha256 {str(p['sha256'])[:12]}), "
                f"RL-Kernel {_groups(p['rl_kernel_groups'])}, "
                f"native {_groups(p['native_groups'])}; "
                f"adherence {p['adherence']}; {info['bitwise']}"
            )
        elif arm == "B1":
            consistency = f"strict G1-G5; {info['bitwise']}"
        else:
            consistency = "native"
        steps = info["steps"]
        lines.append(
            f"| {arm} | {info['run']} | {info['status']} | {steps[0]}/{steps[1]} | "
            f"{_fmt(info['steady_step_s'], 1)} ({breakdown}) | {mismatch} | "
            f"{_fmt(st.get('lag0_fraction'), 2)} / {_fmt(st.get('mean_lag'), 2)} | {ctl} | "
            f"{consistency} |"
        )
    return lines


def ratio_deviation_lines(summary: Mapping[str, Any]) -> list[str]:
    """Task 13's importance-ratio deviations, side by side; nothing when no run logged them."""

    arms = {arm: info["ratio_deviation"] for arm, info in summary["arms"].items()}
    if all(entry["status"] == "absent" for entry in arms.values()):
        return []
    lines = [
        "",
        "Importance-ratio deviation (task 13; disjoint token sets, never subtracted):",
        "",
        "| arm | same-version | stale | regime | status |",
        "|---|---:|---:|---|---|",
    ]
    for arm, entry in arms.items():
        same, stale = (_fmt(entry[name]["mean"], 5) for name in pilot_a_report.RATIO_FIELDS)
        lines.append(f"| {arm} | {same} | {stale} | {entry['regime']} | {entry['status']} |")
    return lines


def provenance_line(summary: Mapping[str, Any]) -> str:
    origin = summary["provenance"]
    made = origin["generated_by"] or {}
    revision = (made.get("commit") or "not recorded")[:9]
    if made.get("dirty"):
        revision += " with uncommitted changes"
    text = (
        f"Protocol file `{origin['protocol_file']}`, sha256 `{origin['protocol_sha256'][:16]}`; "
        f"summary generated with RL-Kernel {revision}."
    )
    if summary["targets_file"]:
        text += (
            f" Targets from `{summary['targets_file']['file']}`, "
            f"sha256 `{summary['targets_file']['sha256'][:16]}`."
        )
    return text


def interval_note() -> str:
    return (
        f"Step-time interval: 95 % bootstrap over blocks of {BLOCK_UPDATES} updates, the same "
        "blocks in both arms (update durations are autocorrelated and the arms see the same "
        "prompts)."
    )


def _areal(rev: Mapping[str, Any]) -> str:
    if rev.get("areal"):
        return str(rev["areal"])
    version = rev.get("areal_version")
    return f"{version} (commit not recorded)" if version else "not recorded"


def table_lines(summary: Mapping[str, Any], view: ProtocolView) -> list[str]:
    group = {"rows": summary["rows"], "mode": summary["mode"]}
    lines = report.table_lines(group, view)
    for arm in summary["missing_arms"]:
        label = report.MODE_LABELS.get(arm, arm)
        lines.append(f"| {label} ({summary['mode']}) | not run | n/a | n/a | n/a | n/a | n/a |")
    out = []
    for line in lines:
        b2 = summary["arms"].get("B2", {}).get("preset") or {}
        if line.startswith("| Relaxed (") and b2.get("deviates_from_preset"):
            line = line.replace("| Relaxed (", "| Relaxed ‡ (", 1)
        out.append(line)
    return out


def target_lines(summary: Mapping[str, Any]) -> list[str]:
    return [
        f"- target {bench}: {_fmt(value)} ({summary['target_notes'].get(bench)})"
        for bench, value in summary["targets"].items()
    ]


def render_markdown(summary: Mapping[str, Any], view: ProtocolView) -> str:
    lines = [
        "# AReaL pilot summary (RFC #872, tasks 18-19)",
        "",
        f"Protocol {summary['protocol']}; {summary['mode']}, seed {summary['seed']}, "
        f"{summary['budget_updates']} updates per arm; primary benchmark {summary['primary']}. "
        "A single-seed pilot only selects arms to confirm.",
        "",
        *target_lines(summary),
        "",
        *table_lines(summary, view),
        "",
        "† run deviates from the protocol; ‡ B2 left its preset (fallback recorded). "
        + interval_note(),
        "",
        *decision_lines(summary),
        "",
        "## Per arm",
        "",
        *arm_detail_lines(summary),
        *ratio_deviation_lines(summary),
        "",
    ]
    if summary["reported_only"] or summary["excluded"]:
        lines += ["## Other runs given", "", *other_run_lines(summary), ""]
    lines += ["## Provenance", "", provenance_line(summary), ""]
    return "\n".join(lines)


def other_run_lines(summary: Mapping[str, Any]) -> list[str]:
    return [
        f"- {item['run']} ({item['arm']}): {item['reason']}"
        for item in summary["reported_only"] + summary["excluded"]
    ]


FIGURE_FILES = ("pilot-heldout.png", "pilot-cost-to-target.png", "pilot-step-time.png")


def render_comment(summary: Mapping[str, Any], view: ProtocolView) -> str:
    """Draft of the #872 pilot-summary comment (Wenbo posts it, whatever the outcome)."""

    d = summary["decision"]
    headline = (
        f"`{d['outcome']}`" + (f" ({', '.join(d['arms'])})" if d["arms"] else "")
        if d["outcome"] else "no decision yet"
    )  # fmt: skip
    revs = {arm: info["revisions"] for arm, info in summary["arms"].items()}
    setup = summary["setup"]
    lines = [
        "## Pilot summary: native, strict and relaxed (tasks 18 and 19)",
        "",
        f"{setup['model']}, {setup['train_data']}, {summary['mode']} (max offpolicyness "
        f"{setup['max_offpolicyness']}), seed {summary['seed']}, {summary['budget_updates']} "
        f"updates per arm, Megatron TP{setup['train_tp']} + vLLM TP{setup['rollout_tp']} on "
        f"{hardware_text(setup)}; protocol {summary['protocol']} from #906, reports from run "
        "artefacts (#908). One seed only selects which arms to confirm; conclusions, positive or "
        "negative, come from the multi-seed comparison (task 20).",
        "",
        f"**Outcome: {headline}.**",
        "",
        *table_lines(summary, view),
        "",
        interval_note(),
        "",
        *target_lines(summary),
        "",
        *decision_lines(summary),
        "",
        *[f"![{name}]({{{{ASSET:{name}}}}})" for name in FIGURE_FILES],
        "",
        "<details><summary>Per arm: step time, same-version mismatches, staleness, controls, "
        "preset</summary>",
        "",
        *arm_detail_lines(summary),
        *ratio_deviation_lines(summary),
        "",
        *([*other_run_lines(summary), ""] if summary["reported_only"] else []),
        "B2 is relaxed: its enabled groups use the strict operators and contract, the rest stay "
        "native, and it is never reported as bitwise-consistent. Revisions per arm: "
        + "; ".join(
            f"{arm} AReaL {_areal(r)}, RL-Kernel {r.get('rl_kernel') or 'not recorded'}, "
            f"vLLM {r.get('vllm') or 'not recorded'}"
            for arm, r in revs.items()
        )
        + ". "
        + provenance_line(summary),
        "",
        "</details>",
        "",
    ]
    return "\n".join(lines)


def write_summary(summary: Mapping[str, Any], view: ProtocolView, out: Path, *,
                  figures: bool = True) -> None:  # fmt: skip
    out.mkdir(parents=True, exist_ok=True)
    payload = {k: v for k, v in summary.items() if not k.startswith("_")}
    for name, text in (
        ("pilot_summary.json", json.dumps(payload, indent=2, sort_keys=True)),
        ("PILOT_SUMMARY.md", render_markdown(summary, view)),
        ("comment-872.md", render_comment(summary, view)),
    ):
        (out / name).write_text(text + "\n", encoding="utf-8")
    if figures and summary["_built"].get("_summaries"):
        from rl_engine.integrations.orchestrators.areal.experiments.outcome import summary_figures

        summary_figures.write_figures(summary, view, out / "figures")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--runs",
        type=Path,
        nargs="+",
        required=True,
        help="run directories (or run_record.json files) of B0, B1, B2 [, B0+]",
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--protocol", type=Path)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--no-figures", action="store_true")
    parser.add_argument(
        "--frozen-targets-from",
        type=Path,
        help="pilot a's pilot_summary.json (seed 1): use its targets instead of this seed's B0; "
        "validated against this protocol, and the decision stays provisional",
    )
    args = parser.parse_args(argv)
    view = load_view(args.protocol)
    frozen = None
    if args.frozen_targets_from is not None:
        try:
            frozen = frozen_targets_from(args.frozen_targets_from, view)
        except ValueError as exc:
            parser.error(str(exc))
    summary = build_summary(
        [load_run(path) for path in args.runs],
        view,
        seed=args.seed,
        frozen=frozen,
        protocol=args.protocol,
    )
    write_summary(summary, view, args.out, figures=not args.no_figures)
    print("\n".join(table_lines(summary, view)))
    print("\n".join(decision_lines(summary)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = ["PilotRun", "build_summary", "load_run", "render_comment", "render_markdown",
           "select_runs", "write_summary"]  # fmt: skip
