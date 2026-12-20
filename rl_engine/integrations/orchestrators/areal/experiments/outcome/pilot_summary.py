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
- per arm: matched controls against B0 (task 18's ``matching``: the run's ``matching.json``,
  else computed from both run directories; for B2 through ``b2_view``), same-version
  consistency (task 18's ``consistency.json``: B1's zero-mismatch gate verdict, observed rates
  for the others), B2's preset identity and adherence (``preset_selection.json``,
  ``preset_evidence.json``), the step-time breakdown (task 18's ``pilot_a_report.step_breakdown``);
- what to confirm next, from the protocol's ``pilot_decision.outcomes``.

Missing or censored arms and negative results are reported, never dropped. The decision is
marked provisional, with reasons, when an arm is missing, B0 does not reach its target, a run
failed or deviates from the protocol or preset, controls do not match, or realized staleness
is confounded.

    python -m rl_engine.integrations.orchestrators.areal.experiments.outcome.pilot_summary \\
        --runs <run dir> [...] --out <dir> [--protocol <yaml>] [--seed 1] [--no-figures]

Writes ``pilot_summary.json``, ``PILOT_SUMMARY.md``, ``comment-872.md`` (draft for the #872
summary comment, chart links as ``{{ASSET:<file>}}``) and ``figures/``. No paths, hosts or
users are written; runs are named by their run ids.
"""

from __future__ import annotations

import argparse
import copy
import json
import statistics
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from rl_engine.integrations.orchestrators.areal.experiments.outcome import (
    matching,
    pilot_a_report,
    report,
)
from rl_engine.integrations.orchestrators.areal.experiments.outcome.protocol_view import (
    ProtocolView,
    load_view,
)

SCHEMA = "rlkernel.areal.outcome.pilot_summary.v1"
PILOT_SEED = 1  # the seed of phases pilot_a and pilot_b
# B2's per-run files (written by the B2 launch path; read here only).
PRESET_SELECTION_FILE = "preset_selection.json"
PRESET_EVIDENCE_FILE = "preset_evidence.json"
# Matched-controls differences B2 has by construction ("<source>.<key>" prefixes of
# ``matching.compare``): it is a separate phase, its consistency selection travels in RL-Kernel's
# own environment, and it needs RL-Kernel code (Python and kernels) newer than pilot a's tree, so a
# fresh build with its own ``_C``. They are listed apart, never dropped.
B2_EXPECTED = (
    "arm.launcher",
    "spec.phase",
    "spec.extra_env.RL_KERNEL_",
    "revisions.rl_kernel.git",
    "revisions.rl_kernel.tree_id",
    "revisions.rl_kernel.c_ext",
    "code.software.",
)
# ... except these, which define the runs and must still match.
B2_STILL_MATCHED = ("code.software.baseline",)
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

    @property
    def run_id(self) -> str:
        return str(self.record["run_id"])

    @property
    def arm(self) -> str:
        return str(self.record.get("arm"))


def load_run(path: Path) -> PilotRun:
    run_dir = path if path.is_dir() else path.parent
    record = report.load_record(path)

    def optional(name: str) -> dict[str, Any] | None:
        file = run_dir / name
        return json.loads(file.read_text(encoding="utf-8")) if file.is_file() else None

    return PilotRun(
        record,
        run_dir.name,
        selection=optional(PRESET_SELECTION_FILE),
        evidence=optional(PRESET_EVIDENCE_FILE),
        gate=optional("consistency.json"),
        matching=optional("matching.json"),
        run_dir=run_dir if path.is_dir() else None,
    )


# --------------------------------------------------------------------------- selection


@dataclass
class Selection:
    runs: dict[str, PilotRun] = field(default_factory=dict)  # arm -> run used
    reported_only: list[dict[str, Any]] = field(default_factory=list)  # reruns etc.
    excluded: list[dict[str, Any]] = field(default_factory=list)


def _rank(run: PilotRun) -> tuple[int, int]:
    record = run.record
    return (int(record.get("status") == "completed"), int(record.get("steps_completed") or 0))


def select_runs(runs: Sequence[PilotRun], view: ProtocolView, seed: int) -> Selection:
    """One run per arm: pilot phases, the pilot mode and seed. Others are listed, not used."""

    mode = str(view.phase("pilot_a")["rollout_mode"])
    selection = Selection()
    by_arm: dict[str, list[PilotRun]] = {}
    for run in runs:
        record = run.record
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
            selection.excluded.append({"run_id": run.run_id, "arm": run.arm, "reason": reason})
        else:
            by_arm.setdefault(run.arm, []).append(run)
    for arm, members in by_arm.items():
        members.sort(key=_rank, reverse=True)
        selection.runs[arm] = members[0]
        for other in members[1:]:
            selection.reported_only.append(
                {"run_id": other.run_id, "arm": arm, "status": other.record.get("status"),
                 "reason": f"rerun of {arm}; {members[0].run_id} is used"}  # fmt: skip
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


def b2_expected(key: str, diff: Mapping[str, Any] | None = None) -> bool:
    """Whether a matched-controls difference is one B2 has by construction."""

    if any(key.startswith(prefix) for prefix in B2_STILL_MATCHED):
        return False
    if key == "spec.extra_env" and diff is not None:
        # an empty extra_env flattens to one leaf; B2's selection export replaces it
        return all(diff.get(side) in ({}, None) for side in ("reference", "candidate"))
    return any(key.startswith(prefix) for prefix in B2_EXPECTED)


def b2_view(result: Mapping[str, Any]) -> dict[str, Any]:
    """``matching.compare`` result with B2's expected differences moved out, verdict redone."""

    out = copy.deepcopy(dict(result))
    expected: list[dict[str, Any]] = []
    for control in out["controls"].values():
        kept: list[dict[str, Any]] = []
        for diff in control["differences"]:
            (expected if b2_expected(str(diff["key"]), diff) else kept).append(diff)
        control["differences"] = kept
        control["matched"] = not kept
    mismatched = [name for name, control in out["controls"].items() if not control["matched"]]
    out["b2_expected_differences"] = expected
    out["mismatched_controls"] = mismatched
    out["matched"] = not mismatched
    out["b2_rule"] = {"expected": list(B2_EXPECTED), "still_matched": list(B2_STILL_MATCHED)}
    return out


def controls_against_b0(
    run: PilotRun, reference: PilotRun | None, view: ProtocolView
) -> dict[str, Any] | None:
    """Task 18's matched-controls result for ``run`` against B0 (B2 through its view)."""

    if run.arm == "B0":
        return None
    result = run.matching
    source = "matching.json"
    if result is None and reference is not None and reference.run_dir and run.run_dir:
        result = matching.compare(
            matching.RunArtefacts.from_dir(reference.run_dir),
            matching.RunArtefacts.from_dir(run.run_dir),
            protocol=view.data,
        )
        source = "computed"
    if result is None:
        return {"ok": None, "source": None, "mismatched_controls": [], "differences": 0,
                "expected": 0, "notes": ["run directories of B0 and this arm needed"]}  # fmt: skip
    if run.arm == "B2" and "b2_expected_differences" not in result:
        result = b2_view(result)
    differences = sum(len(c["differences"]) for c in result["controls"].values())
    return {
        "ok": bool(result["matched"]),
        "source": source,
        "mismatched_controls": list(result["mismatched_controls"]),
        "differences": differences,
        "expected": len(result.get("b2_expected_differences") or []),
        "allowed_revision_differences": len(result.get("allowed_revision_differences") or []),
        "notes": list(result.get("notes") or []),
    }


def preset_block(run: PilotRun) -> dict[str, Any] | None:
    if run.arm != "B2":
        return None
    consistency = run.selection or {}
    preset = consistency.get("preset") or {}
    evidence = run.evidence or {}
    return {
        "name": preset.get("name"),
        "version": preset.get("version"),
        "sha256": preset.get("sha256"),
        "rl_kernel_groups": consistency.get("rl_kernel_groups"),
        "native_groups": consistency.get("native_groups"),
        "error_bounds": preset.get("error_bounds"),
        "adherence": evidence.get("status", "no_evidence" if consistency else "no_selection"),
        "deviates_from_preset": evidence.get("deviates_from_preset"),
        "deviation_reasons": evidence.get("reasons", []),
        "evidence_missing": evidence.get("evidence_missing", []),
        "bitwise_claim": False,
    }


# --------------------------------------------------------------------------- summary


def _outcome_next(view: ProtocolView, outcome: str) -> str:
    for item in view.data["pilot_decision"]["outcomes"]:
        if item["id"] == outcome:
            return str(item["next"])
    return ""


def next_runs(view: ProtocolView, outcome: str | None, arms: Sequence[str], ran: Sequence[str],
              seed: int) -> dict[str, Any]:  # fmt: skip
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
        return {"phase": "pilot check", "arms": ["B0", *[a for a in CANDIDATES if a in ran]],
                "seeds": check_seeds, "note": note}  # fmt: skip
    return {"phase": None, "arms": [], "seeds": [], "note": "no decision: run the missing arms"}


def with_frozen_targets(view: ProtocolView, targets: Mapping[str, float]) -> ProtocolView:
    """``view`` with ``targets.frozen_targets`` set, without editing the protocol file.

    The protocol freezes the targets after pilot a and later seeds do not recompute them
    (``targets.freeze_after``); until its file carries the numbers (which needs status
    ``accepted``), a summary of a later seed takes them from pilot a's summary.
    """

    data = copy.deepcopy(dict(view.data))
    data["targets"] = {**data["targets"], "frozen_targets": dict(targets)}
    return ProtocolView(data, source=view.source)


def frozen_targets_from(path: Path) -> tuple[dict[str, float], str]:
    """Targets and their origin from an earlier ``pilot_summary.json`` (pilot a, seed 1)."""

    payload = json.loads(path.read_text(encoding="utf-8"))
    targets = {b: float(v) for b, v in (payload.get("targets") or {}).items() if v is not None}
    if not targets:
        raise ValueError(f"{path.name} has no targets to freeze")
    b0 = (payload.get("arms") or {}).get("B0") or {}
    source = f"frozen from seed {payload.get('seed')} B0 ({b0.get('run_id', 'n/a')})"
    return targets, source


def build_summary(
    runs: Sequence[PilotRun],
    view: ProtocolView,
    *,
    seed: int = 1,
    targets_source: str | None = None,
) -> dict[str, Any]:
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
            view, [s for s in built["_summaries"] if s.arm in PILOT_ARMS]
        )

    provisional: list[str] = []
    missing = [arm for arm in PILOT_ARMS if arm not in used]
    if missing:
        provisional.append(f"missing arm(s): {', '.join(missing)}")
    primary = view.primary
    targets = group["targets"] if group else {}
    if group and targets.get(primary) is None:
        provisional.append(f"no {primary} target: {group['target_notes'].get(primary)}")
    b0 = summaries.get("B0")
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
            provisional.append(f"{arm} run {run.run_id} status {record.get('status')}")
        if record.get("deviations_from_protocol"):
            provisional.append(f"{arm} run deviates from the protocol "
                               f"({sorted(record['deviations_from_protocol'])})")  # fmt: skip
        if int(record.get("steps_planned") or 0) != planned:
            provisional.append(
                f"{arm} budget {record.get('steps_planned')} updates, protocol {planned}"
            )
        controls = controls_against_b0(run, reference, view)
        if controls is not None and controls["ok"] is None:
            provisional.append(f"{arm} controls not checked (run directories needed)")
        elif controls is not None and not controls["ok"]:
            provisional.append(f"{arm} controls differ from B0: {controls['mismatched_controls']}")
        sv = same_version_mismatch(run)
        bitwise = bitwise_status(arm, sv)
        if arm == "B1" and not bitwise.startswith("bitwise:"):
            provisional.append(f"B1 {bitwise}")
        preset = preset_block(run)
        if preset is not None and preset["adherence"] != "as_preset":
            provisional.append(f"B2 preset adherence: {preset['adherence']}")
        arms_out[arm] = {
            "run_id": run.run_id,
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
            "revisions": _short_revisions(record.get("revisions") or {}),
        }
    rows = group["rows"] if group else []
    for row in rows:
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
        "target_notes": (
            {b: (targets_source if b in view.frozen_targets and targets_source else note)
             for b, note in group["target_notes"].items()}
            if group else {}
        ),  # fmt: skip
        "targets_source": targets_source
        or ("protocol frozen_targets" if view.frozen_targets else "this seed's B0"),
        "rows": rows,
        "decision": {
            "outcome": outcome,
            "arms": winners,
            "next": _outcome_next(view, outcome) if outcome else None,
            "results": decision["results"] if decision else [],
            "provisional": sorted(set(provisional)),
            "faster_time_ratio": view.faster_time_ratio,
            "fewer_steps_ratio": view.fewer_steps_ratio,
            "next_runs": next_runs(view, outcome, winners, list(used), seed),
        },
        "arms": arms_out,
        "missing_arms": missing,
        "reported_only": selection.reported_only,
        "excluded": selection.excluded,
        "_built": built,
    }


def _short_revisions(rev: Mapping[str, Any]) -> dict[str, Any]:
    def commit(node: Any) -> str | None:
        value = (node or {}).get("commit") if isinstance(node, Mapping) else None
        return value[:9] if isinstance(value, str) else None

    packages = rev.get("packages") or {}
    gpus = rev.get("gpus") or {}
    return {
        "areal": commit(rev.get("areal")),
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


def decision_lines(summary: Mapping[str, Any]) -> list[str]:
    d = summary["decision"]
    if d["outcome"] is None:
        lines = ["**Pilot decision: none.** B0 and at least one of B1/B2 are needed."]
    else:
        arms = ", ".join(d["arms"]) or "none"
        lines = [f"**Pilot decision: `{d['outcome']}`** (arms: {arms}). Protocol: {d['next']}."]
        lines.append("")
        lines.append(
            f"Rule (#906 `classify_pilot_outcome`): faster in time = time-to-target ratio vs B0 "
            f"≤ {d['faster_time_ratio']}; fewer steps = steps-to-target ratio ≤ "
            f"{d['fewer_steps_ratio']}; within margin = final-window {summary['primary']} not "
            "below B0 by more than the score margin."
        )
        lines.append("")
        lines.append("| arm | within margin | steps-to-target / B0 | time-to-target / B0 |")
        lines.append("|---|---|---:|---:|")
        for item in d["results"]:
            lines.append(
                f"| {item['arm']} | {'yes' if item['within_margin'] else 'no'} | "
                f"{_ratio(d['results'], item['arm'], 'steps_ratio')} | "
                f"{_ratio(d['results'], item['arm'], 'time_ratio')} |"
            )
    nxt = d["next_runs"]
    arms_text = ", ".join(nxt["arms"]) or "—"
    seeds_text = ", ".join(str(seed) for seed in nxt["seeds"]) or "—"
    lines += ["", f"Next: {nxt['phase'] or '—'}; arms {arms_text}; seeds {seeds_text}. "
                  f"{nxt['note'][:1].upper()}{nxt['note'][1:]}."]  # fmt: skip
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
        elif controls.get("ok") is None:
            ctl = "not checked"
        else:
            differ = ", ".join(controls["mismatched_controls"])
            ctl = "matched" if controls["ok"] else f"differ: {differ}"
            if controls.get("expected"):
                ctl += f"; {controls['expected']} expected for B2 (RL-Kernel code/revision)"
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
            f"| {arm} | {info['run_id']} | {info['status']} | {steps[0]}/{steps[1]} | "
            f"{_fmt(info['steady_step_s'], 1)} ({breakdown}) | {mismatch} | "
            f"{_fmt(st.get('lag0_fraction'), 2)} / {_fmt(st.get('mean_lag'), 2)} | {ctl} | "
            f"{consistency} |"
        )
    return lines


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
        "† run deviates from the protocol; ‡ B2 left its preset (fallback recorded).",
        "",
        *decision_lines(summary),
        "",
        "## Per arm",
        "",
        *arm_detail_lines(summary),
        "",
    ]
    if summary["reported_only"] or summary["excluded"]:
        lines += ["## Other runs given", ""]
        for item in summary["reported_only"] + summary["excluded"]:
            lines.append(f"- {item['run_id']} ({item['arm']}): {item['reason']}")
        lines.append("")
    return "\n".join(lines)


FIGURE_FILES = ("pilot-heldout.png", "pilot-cost-to-target.png", "pilot-step-time.png")


def render_comment(summary: Mapping[str, Any], view: ProtocolView) -> str:
    """Draft of the #872 pilot-summary comment (Wenbo posts it, whatever the outcome)."""

    d = summary["decision"]
    headline = (
        f"`{d['outcome']}`" + (f" ({', '.join(d['arms'])})" if d["arms"] else "")
        if d["outcome"] else "no decision yet"
    )  # fmt: skip
    revs = {arm: info["revisions"] for arm, info in summary["arms"].items()}
    lines = [
        "## Pilot summary: native, strict and relaxed (tasks 18 and 19)",
        "",
        f"Qwen3-8B-Base, DAPO-Math-17k, {summary['mode']} (max offpolicyness 1), seed "
        f"{summary['seed']}, {summary['budget_updates']} updates per arm, Megatron TP4 + vLLM TP4 "
        f"on 2 × 4 H100; protocol {summary['protocol']} from #906, reports from run artefacts "
        "(#908). One seed only selects which arms to confirm; conclusions, positive or negative, "
        "come from the multi-seed comparison (task 20).",
        "",
        f"**Outcome: {headline}.**",
        "",
        *table_lines(summary, view),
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
        "",
        "B2 is relaxed: its enabled groups use the strict operators and contract, the rest stay "
        "native, and it is never reported as bitwise-consistent. Revisions per arm: "
        + "; ".join(
            f"{arm} AReaL {r.get('areal')}, RL-Kernel {r.get('rl_kernel')}, vLLM {r.get('vllm')}"
            for arm, r in revs.items()
        )
        + ".",
        "",
        "</details>",
        "",
    ]
    return "\n".join(lines)


def write_summary(summary: Mapping[str, Any], view: ProtocolView, out: Path, *,
                  figures: bool = True) -> None:  # fmt: skip
    out.mkdir(parents=True, exist_ok=True)
    payload = {k: v for k, v in summary.items() if not k.startswith("_")}
    (out / "pilot_summary.json").write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    (out / "PILOT_SUMMARY.md").write_text(render_markdown(summary, view) + "\n")
    (out / "comment-872.md").write_text(render_comment(summary, view) + "\n")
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
        help="pilot a's pilot_summary.json: use its targets (the protocol freezes them after "
        "pilot a) instead of this seed's B0",
    )
    args = parser.parse_args(argv)
    view = load_view(args.protocol)
    source = None
    if args.frozen_targets_from is not None:
        frozen, source = frozen_targets_from(args.frozen_targets_from)
        view = with_frozen_targets(view, frozen)
    summary = build_summary(
        [load_run(p) for p in args.runs], view, seed=args.seed, targets_source=source
    )
    write_summary(summary, view, args.out, figures=not args.no_figures)
    print("\n".join(table_lines(summary, view)))
    print("\n".join(decision_lines(summary)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = ["PilotRun", "build_summary", "load_run", "render_comment", "render_markdown",
           "select_runs", "write_summary"]  # fmt: skip
