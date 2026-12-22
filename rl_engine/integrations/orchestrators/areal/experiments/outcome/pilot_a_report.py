# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Pilot-a report (RFC #872, task 18): B0 native against B1 strict, from run artefacts only.

Builds on the outcome report (``report.build_report``: targets, sustained time-to-target,
margins, summary-table rows, curves) and adds what task 18 delivers for both arms:

- held-out curves against updates, generated tokens, wall-clock and GPU-hours
  (``pilot_a_curves.csv``; figures ``heldout_<benchmark>.png`` from ``figures.py``);
- time-to-target per benchmark under the protocol's sustained rule, with B1/B0 ratios;
- the step-time breakdown: steady-state mean per AReaL ``timeperf`` phase, the rest of the
  step as ``other``, and B1/B0 per phase;
- realized staleness (``controls.realized_staleness``) and the confound flag;
- same-version consistency per arm and B1's zero-mismatch gate (``consistency_gate``), and
  the matched-controls check (``matching``) the launch wrote;
- task 13's ratio decomposition: ``same_version_ratio_abs_dev`` and ``stale_ratio_abs_dev``
  aggregated side by side per arm (never subtracted), with non-finite flags preserved, the
  consistency regime, and a measured / partial / nonfinite / absent status; B1 is read as
  pure policy lag only when its strict consistency gate passed;
- the **partial** pilot-decision row for B1. The decision table itself needs pilot b's B2
  (task 19); this row is marked provisional.

    python -m rl_engine.integrations.orchestrators.areal.experiments.outcome.pilot_a_report \\
        --runs <runs>/pilot_a-B0-s1 <runs>/pilot_a-B1-s1 --out <report dir> [--protocol FILE]

Writes the outcome report files (``REPORT.md``, ``report.json``, CSVs, ``figures/``) plus
``PILOT_A.md``, ``pilot_a.json``, ``pilot_a_curves.csv`` and ``figures/pilot_a_overview.png``.
"""

from __future__ import annotations

import argparse
import json
import statistics
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from rl_engine.integrations.orchestrators.areal.experiments import protocol as P
from rl_engine.integrations.orchestrators.areal.experiments.outcome import consistency_gate, report
from rl_engine.integrations.orchestrators.areal.experiments.outcome.protocol_view import (
    ProtocolView,
    load_view,
)

SCHEMA = "rlkernel.areal.outcome.pilot_a.v2"
PHASE = "pilot_a"
BASELINE, CANDIDATE = "B0", "B1"
# AReaL timeperf phases of one update, in pipeline order (save/eval/recovery are excluded).
PHASES = (
    "rollout", "recompute_logp", "compute_advantage", "train_step", "update_weights",
    "clear_batches",
)  # fmt: skip
RATIO_FIELDS = ("same_version_ratio_abs_dev", "stale_ratio_abs_dev")
STALENESS_FIELDS = ("lag0_fraction", "lag1_fraction", "lag2plus_fraction", "mean_lag", "max_lag")


def _mean(values: Sequence[float]) -> float | None:
    return statistics.fmean(values) if values else None


def _ratio(a: float | None, b: float | None) -> float | None:
    return a / b if a is not None and b not in (None, 0) else None


# --------------------------------------------------------------------------- per run


def step_breakdown(
    record: Mapping[str, Any], skip: int = report.STEADY_SKIP
) -> dict[str, float | None]:
    """Steady-state mean seconds per phase; ``other`` = step time minus the phases."""

    steps = record.get("steps", [])[skip:]
    out: dict[str, float | None] = {}
    for phase in PHASES:
        out[phase] = _mean([float(s.get("timeperf", {}).get(phase) or 0.0) for s in steps])
    totals = [float(s["duration_s"]) - float(s.get("excluded_s", 0.0)) for s in steps]
    out["step"] = _mean(totals)
    if out["step"] is not None:
        out["other"] = out["step"] - sum(out[p] or 0.0 for p in PHASES)
    else:
        out["other"] = None
    return out


REGIME_STRICT = "Strict (stale = policy lag)"
REGIME_STRICT_GATE_FAILED = "Strict (gate FAIL: stale mixes lag + mismatch)"
REGIME_STRICT_GATE_UNVERIFIED = "Strict (gate not passed: stale interpretation unverified)"
REGIME_RELAXED = "Relaxed (mixed)"
REGIME_NATIVE = "Native (mixed lag + numeric)"
REGIME_NATIVE_CORRECTION = "Native + correction (mixed lag + numeric)"
REGIME_UNKNOWN = "Unknown"
_REGIME_BY_ARM = {
    "b2": REGIME_RELAXED,
    "b0": REGIME_NATIVE,
    "b0+": REGIME_NATIVE_CORRECTION,
}


def _arm_key(record: Mapping[str, Any]) -> str:
    return str(record.get("arm") or "").strip().lower()


def _gate_state(consistency: Mapping[str, Any] | None) -> str:
    if not consistency:
        return "not measured"
    verdict = consistency.get("verdict")
    return str(verdict) if verdict else "not measured"


def _strict_gate_passed(consistency: Mapping[str, Any] | None) -> bool:
    return (
        consistency is not None
        and _gate_state(consistency) == "PASS"
        and consistency.get("expect") in (None, "strict")
    )


def _ratio_regime(record: Mapping[str, Any], consistency: Mapping[str, Any] | None = None) -> str:
    """What the stale ratio metric means for this arm's consistency regime.

    B1 is read as pure policy lag only when its strict consistency gate passed; otherwise
    the regime records the gate state without claiming policy-lag-only.
    """

    arm = _arm_key(record)
    if arm == "b1":
        if _strict_gate_passed(consistency):
            return REGIME_STRICT
        if _gate_state(consistency) == "FAIL":
            return REGIME_STRICT_GATE_FAILED
        return REGIME_STRICT_GATE_UNVERIFIED
    return _REGIME_BY_ARM.get(arm, REGIME_UNKNOWN)


def ratio_decomposition(
    record: Mapping[str, Any], consistency: Mapping[str, Any] | None = None
) -> dict[str, Any]:
    """Task 13's ratio deviations per arm, each field aggregated independently.

    The two metrics live on disjoint token sets and are never subtracted. ``status`` is
    ``measured`` when both fields cover finite steps, ``partial`` when exactly one does,
    ``nonfinite`` when at least one field was captured only as a non-finite flag, and
    ``absent`` when neither was captured (runs that predate task 13). ``nonfinite_steps``
    preserves capture's ``<metric>_nonfinite`` flags. B1's regime and ``pure_policy_lag``
    are conditional on its strict consistency gate.
    """

    steps = list(record.get("steps", []))
    out: dict[str, Any] = {}
    for name in RATIO_FIELDS:
        values = [float(s[name]) for s in steps if s.get(name) is not None]
        nonfinite = sum(1 for s in steps if s.get(f"{name}_nonfinite"))
        out[name] = {
            "mean": _mean(values),
            "steps": len(values),
            "nonfinite_steps": nonfinite,
        }
    arm = _arm_key(record)
    out["regime"] = _ratio_regime(record, consistency)
    finite_steps = [out[name]["steps"] for name in RATIO_FIELDS]
    nonfinite_steps = [out[name]["nonfinite_steps"] for name in RATIO_FIELDS]
    if all(finite_steps):
        out["status"] = "measured"
    elif any(finite_steps):
        out["status"] = "partial"
    elif any(nonfinite_steps):
        out["status"] = "nonfinite"
    else:
        out["status"] = "absent"
    if arm == "b1":
        out["strict_gate"] = _gate_state(consistency)
        out["pure_policy_lag"] = _strict_gate_passed(consistency)
    return out


def curve_rows(summary: report.RunSummary) -> list[dict[str, Any]]:
    rows = []
    for point in summary.points:
        row: dict[str, Any] = {
            "run_id": summary.run_id,
            "arm": summary.arm,
            "updates": point.updates,
            "generated_tokens": point.tokens,
            "wall_clock_h": None if point.clock_s is None else point.clock_s / 3600,
            "gpu_hours": point.gpu_hours,
        }
        row.update({f"score_{bench}": score for bench, score in sorted(point.scores.items())})
        rows.append(row)
    return rows


def run_consistency(run_dir: Path | None, record: Mapping[str, Any]) -> dict[str, Any] | None:
    """``consistency.json`` of the run, or the gate computed from its stats, or None."""

    if run_dir is None:
        return None
    path = run_dir / "consistency.json"
    if path.is_file():
        return dict(json.loads(path.read_text(encoding="utf-8")))
    if (run_dir / "launch" / "stats.jsonl").is_file():
        expect = "strict" if record.get("arm") == CANDIDATE else "observe"
        return consistency_gate.gate_run(run_dir, expect=expect)
    return None


def run_launcher(run_dir: Path | None) -> str | None:
    """The launcher that ran the arm (``arm.json``, written by ``run_arm``)."""

    if run_dir is None or not (run_dir / "arm.json").is_file():
        return None
    return json.loads((run_dir / "arm.json").read_text(encoding="utf-8")).get("launcher")


def run_matching(run_dir: Path | None) -> dict[str, Any] | None:
    if run_dir is None:
        return None
    out: dict[str, Any] = {}
    for stage, name in (("preflight", "matching-preflight.json"), ("after_run", "matching.json")):
        path = run_dir / name
        if path.is_file():
            payload = json.loads(path.read_text(encoding="utf-8"))
            out[stage] = {
                "matched": payload.get("matched"),
                "mismatched_controls": payload.get("mismatched_controls"),
                "reference": payload.get("reference"),
                "allowed_revision_differences": [
                    d["key"] for d in payload.get("allowed_revision_differences", [])
                ],
            }
    return out or None


# --------------------------------------------------------------------------- pilot


def _protocol_checks(records: Mapping[str, Mapping[str, Any]], view: ProtocolView) -> list[str]:
    problems = []
    phase = view.phase(PHASE)
    arms = sorted(str(r.get("arm")) for r in records.values())
    if arms != sorted(phase["arms"]):
        problems.append(f"pilot a needs arms {phase['arms']}, got {arms}")
    for run_id, record in records.items():
        if record.get("phase") != PHASE:
            problems.append(f"{run_id}: phase {record.get('phase')!r}, not {PHASE}")
        if record.get("mode") != phase["rollout_mode"]:
            problems.append(f"{run_id}: mode {record.get('mode')!r}, not {phase['rollout_mode']}")
        if record.get("seed") not in phase["seeds"]:
            problems.append(f"{run_id}: seed {record.get('seed')!r} not in {phase['seeds']}")
        if record.get("deviations_from_protocol"):
            problems.append(f"{run_id}: deviates from the protocol (smoke or calibration)")
        if record.get("status") != "completed":
            problems.append(f"{run_id}: status {record.get('status')}")
    if len({r.get("seed") for r in records.values()}) > 1:
        problems.append("arms ran with different seeds")
    return problems


def time_to_target(
    group: Mapping[str, Any], by_arm: Mapping[str, report.RunSummary], view: ProtocolView
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for bench in view.scored_benchmarks:
        entry: dict[str, Any] = {"target": group["targets"].get(bench),
                                 "target_note": group["target_notes"].get(bench)}  # fmt: skip
        for arm, summary in by_arm.items():
            entry[arm] = summary.hit.get(bench)
        base, cand = entry.get(BASELINE), entry.get(CANDIDATE)
        for key in ("steps", "hours", "gpu_hours", "tokens"):
            entry[f"{key}_ratio"] = _ratio(cand.get(key), base.get(key)) if base and cand else None
        entry["censored"] = [arm for arm in by_arm if not entry.get(arm)]
        out[bench] = entry
    return out


def decision_row(
    group: Mapping[str, Any], ttt: Mapping[str, Any], view: ProtocolView
) -> dict[str, Any] | None:
    """B1's row of the pilot decision; provisional until pilot b (task 19) adds B2."""

    decision = group.get("pilot_decision")
    if not decision:
        return None
    result = next((r for r in decision["results"] if r["arm"] == CANDIDATE), None)
    if result is None:
        return None
    row_by_arm = {row["arm"]: row for row in group["rows"]}
    candidate = row_by_arm.get(CANDIDATE, {})
    step_ratio = candidate.get("step_time_vs_native")
    primary = ttt.get(view.primary, {})
    quality = candidate.get("quality", {}).get(view.primary, {})
    faster = result["time_ratio"] is not None and result["time_ratio"] <= view.faster_time_ratio
    fewer = result["steps_ratio"] is not None and result["steps_ratio"] <= view.fewer_steps_ratio
    outcome: str | None = decision["outcome"]
    arms: list[str] = []
    if outcome not in (None, report.UNINFORMATIVE):  # without a target the table does not apply
        outcome, arms = P.classify_pilot_outcome(
            [P.ArmPilotResult(**result)], view.faster_time_ratio, view.fewer_steps_ratio
        )
    return {
        "arm": CANDIDATE,
        "benchmark": view.primary,
        "final_diff_vs_b0": quality.get("diff_vs_b0"),
        "margin": view.margin(view.primary),
        "within_margin": result["within_margin"],
        "steps_ratio": result["steps_ratio"],
        "time_ratio": result["time_ratio"],
        "gpu_hours_ratio": primary.get("gpu_hours_ratio"),
        "tokens_ratio": primary.get("tokens_ratio"),
        "censored": primary.get("censored", []),
        "fewer_steps": fewer,
        "faster_in_time": faster,
        "step_time_vs_native": step_ratio,
        "step_time_vs_native_ci95": candidate.get("step_time_vs_native_ci95"),
        "break_even_step_saving": (
            P.break_even_step_fraction(step_ratio) if step_ratio and step_ratio > 0 else None
        ),
        "thresholds": {
            "faster_time_ratio": view.faster_time_ratio,
            "fewer_steps_ratio": view.fewer_steps_ratio,
        },
        "provisional_outcome": outcome,
        "provisional_arms": arms,
        "final": False,
        "waits_for": "pilot b (task 19): B2 with relaxed-dense-v0, then the decision table",
    }


def build_pilot_report(
    records: Sequence[Mapping[str, Any]],
    view: ProtocolView,
    *,
    run_dirs: Mapping[str, Path] | None = None,
) -> dict[str, Any]:
    run_dirs = dict(run_dirs or {})
    base = report.build_report(records, view)
    by_id = base["_records"]
    groups = [g for g in base["groups"] if g["phase"] == PHASE]
    group = groups[0] if len(groups) == 1 else None
    summaries = {s.run_id: s for s in base["_summaries"]}
    by_arm = {str(s.arm): s for s in base["_summaries"] if s.phase == PHASE}
    problems = _protocol_checks({k: v for k, v in by_id.items() if v.get("phase") == PHASE}
                                or by_id, view)  # fmt: skip
    if group is None:
        problems.append(f"expected one {PHASE} group, found {len(groups)}")
    arms: dict[str, Any] = {}
    for run_id, record in by_id.items():
        summary = summaries[run_id]
        consistency = run_consistency(run_dirs.get(run_id), record)
        arms[str(record.get("arm"))] = {
            "run_id": run_id,
            "launcher": run_launcher(run_dirs.get(run_id)),
            "status": record.get("status"),
            "steps": f"{record.get('steps_completed')}/{record.get('steps_planned')}",
            "startup_s": record.get("startup_s"),
            "final": summary.final,
            "step_breakdown": step_breakdown(record),
            "realized_staleness": {
                k: (record.get("realized_staleness") or {}).get(k) for k in STALENESS_FIELDS
            },
            "consistency": None if consistency is None else {
                k: consistency.get(k) for k in (
                    "verdict", "expect", "same_version_tokens", "same_version_mismatch",
                    "same_version_mismatch_rate", "stale_tokens", "stale_mismatch_rate",
                    "updates_with_same_version_tokens", "first_mismatch_update", "problems",
                )
            },  # fmt: skip
            "matching": run_matching(run_dirs.get(run_id)),
            "ratio_decomposition": ratio_decomposition(record, consistency=consistency),
        }
    breakdown_ratio: dict[str, float | None] = {}
    if BASELINE in arms and CANDIDATE in arms:
        b0, b1 = arms[BASELINE]["step_breakdown"], arms[CANDIDATE]["step_breakdown"]
        breakdown_ratio = {k: _ratio(b1.get(k), b0.get(k)) for k in (*PHASES, "other", "step")}
    gate = (arms.get(CANDIDATE, {}).get("consistency") or {}).get("verdict")
    if CANDIDATE in arms and gate != "PASS":
        problems.append(f"B1 same-version zero-mismatch gate: {gate or 'not measured'}")
    matched = (arms.get(CANDIDATE, {}).get("matching") or {}).get("after_run") or {}
    if CANDIDATE in arms and matched.get("matched") is not True:
        problems.append(
            "B1 matched-controls check: "
            + ("missing" if not matched else str(matched.get("mismatched_controls")))
        )
    ttt = time_to_target(group, by_arm, view) if group else {}
    return {
        "schema": SCHEMA,
        "protocol": view.label,
        "phase": PHASE,
        "targets": group["targets"] if group else {},
        "target_notes": group["target_notes"] if group else {},
        "summary_rows": group["rows"] if group else [],
        "arms": arms,
        "time_to_target": ttt,
        "step_breakdown_ratio_b1_over_b0": breakdown_ratio,
        "decision_row": decision_row(group, ttt, view) if group else None,
        "problems": problems,
        "_base": base,
    }


# --------------------------------------------------------------------------- render


def _f(value: Any, digits: int = 3) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def render_markdown(pilot: Mapping[str, Any], view: ProtocolView) -> str:
    arms = pilot["arms"]
    order = [a for a in (BASELINE, CANDIDATE) if a in arms]
    gate = arms.get(CANDIDATE, {}).get("consistency")
    gate_state = _gate_state(gate)
    gate_passed = _strict_gate_passed(gate)
    lines = [
        "# Pilot a: B0 native vs B1 strict (RFC #872 task 18)",
        "",
        f"Protocol {pilot['protocol']}; phase `{PHASE}`. Every number comes from the run "
        "artefacts. The summary table and curves are in `REPORT.md` and `figures/`.",
        "",
    ]
    if pilot["problems"]:
        lines += ["**Problems:**", "", *[f"- {p}" for p in pilot["problems"]], ""]
    lines += ["## Runs", "", "| arm | run | launcher | status | steps | start-up s | "
              + " | ".join(f"final {b}" for b in view.benchmark_ids) + " |",
              "|---|---|---|---|---|---:|" + "---:|" * len(view.benchmark_ids)]  # fmt: skip
    for arm in order:
        a = arms[arm]
        lines.append(
            f"| {arm} | {a['run_id']} | {_f(a['launcher'])} | {a['status']} | {a['steps']} | "
            f"{_f(a['startup_s'], 0)} | "
            + " | ".join(_f(a["final"].get(b)) for b in view.benchmark_ids)
            + " |"
        )
    lines += ["", "## Time to target (sustained rule)", "",
              "| benchmark | target | B0 steps / h / GPU-h | B1 steps / h / GPU-h | "
              "B1/B0 steps | B1/B0 time | B1/B0 GPU-h | B1/B0 tokens |",
              "|---|---:|---|---|---:|---:|---:|---:|"]  # fmt: skip
    for bench, entry in pilot["time_to_target"].items():
        cells = []
        for arm in (BASELINE, CANDIDATE):
            hit = entry.get(arm)
            cells.append(
                f"{hit['steps']} / {hit['hours']:.2f} / {_f(hit['gpu_hours'], 1)}"
                if hit
                else "censored"
            )
        lines.append(
            f"| {bench} | {_f(entry['target'])} | {cells[0]} | {cells[1]} | "
            f"{_f(entry['steps_ratio'], 2)} | {_f(entry['hours_ratio'], 2)} | "
            f"{_f(entry['gpu_hours_ratio'], 2)} | {_f(entry['tokens_ratio'], 2)} |"
        )
    lines += ["", "## Step-time breakdown (steady state, seconds per update)", "",
              "| phase | " + " | ".join(order) + " | B1/B0 |",
              "|---|" + "---:|" * (len(order) + 1)]  # fmt: skip
    ratio = pilot["step_breakdown_ratio_b1_over_b0"]
    for phase in (*PHASES, "other", "step"):
        lines.append(
            f"| {phase} | "
            + " | ".join(_f(arms[a]["step_breakdown"].get(phase), 2) for a in order)
            + f" | {_f(ratio.get(phase), 2)} |"
        )
    lines += ["", "In async mode `rollout` is the wait for the next batch; generation overlaps "
              "training, so the phases do not add up to the rollout engine's busy time.", "",
              "## Realized staleness (token-weighted)", "",
              "| arm | " + " | ".join(STALENESS_FIELDS) + " |",
              "|---|" + "---:|" * len(STALENESS_FIELDS)]  # fmt: skip
    for arm in order:
        st = arms[arm]["realized_staleness"]
        lines.append(f"| {arm} | " + " | ".join(_f(st.get(k)) for k in STALENESS_FIELDS) + " |")
    flags = [r["arm"] for r in pilot["summary_rows"] if r["staleness"]["confound"]]
    lines += ["", f"Confound flag (lag0 differs from B0 by > {report.STALENESS_CONFOUND}): "
              f"{flags or 'none'}", "",
              "## Same-version consistency", "",
              "| arm | expect | verdict | same-version tokens | mismatching | rate | "
              "stale mismatch rate |", "|---|---|---|---:|---:|---:|---:|"]  # fmt: skip
    for arm in order:
        c = arms[arm]["consistency"] or {}
        lines.append(
            f"| {arm} | {_f(c.get('expect'))} | {_f(c.get('verdict'))} | "
            f"{_f(c.get('same_version_tokens'), 0)} | {_f(c.get('same_version_mismatch'), 0)} | "
            f"{_f(c.get('same_version_mismatch_rate'), 4)} | "
            f"{_f(c.get('stale_mismatch_rate'), 4)} |"
        )
    lines += ["", "## Matched controls", ""]
    for arm in order:
        m = arms[arm]["matching"]
        if not m:
            lines.append(f"- {arm}: reference run (no check)" if arm == BASELINE
                         else f"- {arm}: no matching record")  # fmt: skip
            continue
        for stage, entry in m.items():
            lines.append(
                f"- {arm} {stage}: {'matched' if entry['matched'] else 'NOT matched'} "
                f"against {entry['reference']}; allowed revision differences: "
                f"{entry['allowed_revision_differences'] or 'none'}"
            )
    lines += [
        "",
        "## Ratio decomposition (task 13)",
        "",
        "`same_version_ratio_abs_dev` and `stale_ratio_abs_dev` live on disjoint token sets "
        "and are reported side by side, never subtracted: the stale deviation can be smaller "
        "than the same-version one. Under Strict (`B1`), same-version tokens compare identical "
        "weights (deviation 0); whether the stale metric is policy-lag-only depends on B1 "
        "passing the strict consistency gate. Under Relaxed (`B2`) it mixes policy lag with "
        "residual mismatch; under Native (`B0`) and Native + correction (`B0+`) it mixes "
        "policy lag with numerical mismatch.",
        "",
        "| arm | regime | same-version ratio dev | same-version steps | "
        "same-version nonfinite steps | stale ratio dev | stale steps | stale nonfinite steps "
        "| status |",
        "|---|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for arm in order:
        r = arms[arm]["ratio_decomposition"]
        same = r["same_version_ratio_abs_dev"]
        stale = r["stale_ratio_abs_dev"]
        lines.append(
            f"| {arm} | {r['regime']} | {_f(same['mean'])} | {_f(same['steps'])} | "
            f"{_f(same['nonfinite_steps'])} | {_f(stale['mean'])} | {_f(stale['steps'])} | "
            f"{_f(stale['nonfinite_steps'])} | {r['status']} |"
        )
    if CANDIDATE in arms:
        if gate_passed:
            lines += [
                "",
                "B1 strict consistency gate: PASS; its stale ratio deviation is interpreted as "
                "pure policy lag.",
            ]
        else:
            lines += [
                "",
                f"B1 strict consistency gate: {gate_state}; its stale ratio deviation is not "
                "policy-lag-only and may mix policy lag with residual same-version mismatch.",
            ]
    row = pilot["decision_row"]
    lines += ["", "## Pilot decision row (partial: B1 only)", ""]
    if row is None:
        lines.append("No decision row: B0 and B1 of the same seed are needed.")
    else:
        lines += [
            "| arm | final diff vs B0 | within margin | steps ratio | time ratio | GPU-h ratio "
            "| step time vs native | break-even step saving | provisional |",
            "|---|---:|---|---:|---:|---:|---:|---:|---|",
            f"| B1 | {_f(row['final_diff_vs_b0'])} (margin {_f(row['margin'])}) | "
            f"{_f(row['within_margin'])} | {_f(row['steps_ratio'], 2)} | "
            f"{_f(row['time_ratio'], 2)} | {_f(row['gpu_hours_ratio'], 2)} | "
            f"{_f(row['step_time_vs_native'], 2)} | {_f(row['break_even_step_saving'], 3)} | "
            f"{row['provisional_outcome'] or 'n/a (no target)'} |",
            "",
            "Thresholds: faster in time if time ratio <= "
            f"{row['thresholds']['faster_time_ratio']}, fewer steps if steps ratio <= "
            f"{row['thresholds']['fewer_steps_ratio']}. "
            f"Censored: {row['censored'] or 'none'}. Not final: {row['waits_for']}.",
        ]
    return "\n".join(lines) + "\n"


def overview_figure(pilot: Mapping[str, Any], records: Mapping[str, Any], path: Path) -> None:
    """Step-time breakdown, realized staleness and same-version mismatch per update."""

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from rl_engine.integrations.orchestrators.areal.experiments.outcome.figures import ARM_COLORS

    arms = pilot["arms"]
    order = [a for a in (BASELINE, CANDIDATE) if a in arms]
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.6))
    ax = axes[0]
    shades = ("#4c72b0", "#55a868", "#c44e52", "#8172b2", "#ccb974", "#64b5cd", "#b0b0b0")
    for i, arm in enumerate(order):
        left = 0.0
        breakdown = arms[arm]["step_breakdown"]
        for j, phase in enumerate((*PHASES, "other")):
            width = max(0.0, breakdown.get(phase) or 0.0)
            ax.barh(i, width, left=left, color=shades[j % len(shades)],
                    label=phase if i == 0 else None)  # fmt: skip
            left += width
        ax.text(left, i, f" {_f(breakdown.get('step'), 1)} s", va="center", fontsize=8)
    ax.set_yticks(range(len(order)), order)
    ax.set_xlabel("steady-state seconds per update")
    ax.legend(fontsize=6, ncol=2, loc="lower right")
    ax = axes[1]
    labels = ("lag0_fraction", "lag1_fraction", "lag2plus_fraction")
    for i, arm in enumerate(order):
        bottom = 0.0
        st = arms[arm]["realized_staleness"]
        for j, key in enumerate(labels):
            value = st.get(key) or 0.0
            ax.bar(i, value, bottom=bottom, color=shades[j], label=key if i == 0 else None)
            bottom += value
    ax.set_xticks(range(len(order)), order)
    ax.set_ylabel("token fraction")
    ax.set_title("realized staleness", fontsize=9)
    ax.legend(fontsize=7)
    ax = axes[2]
    for arm in order:
        steps = records[arms[arm]["run_id"]].get("steps", [])
        xs = [s["updates"] for s in steps if s.get("same_version_tokens")]
        ys = [
            s.get("same_version_mismatch_rate", 0.0) for s in steps if s.get("same_version_tokens")
        ]
        if xs:
            ax.plot(xs, ys, marker="o", markersize=3, linewidth=1.2,
                    color=ARM_COLORS.get(arm, "#9467bd"), label=arm)  # fmt: skip
    ax.set_xlabel("updates")
    ax.set_ylabel("same-version mismatch rate")
    ax.set_ylim(bottom=0)
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    import csv

    if not rows:
        return
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def write_pilot_report(
    pilot: Mapping[str, Any], view: ProtocolView, out: Path, *, figures: bool
) -> None:
    base = pilot["_base"]
    report.write_report(base, view, out, figures=figures)
    payload = {k: v for k, v in pilot.items() if not k.startswith("_")}
    (out / "pilot_a.json").write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    (out / "PILOT_A.md").write_text(render_markdown(pilot, view))
    rows = [row for s in base["_summaries"] for row in curve_rows(s)]
    _write_csv(out / "pilot_a_curves.csv", rows)
    if figures:
        overview_figure(pilot, base["_records"], out / "figures" / "pilot_a_overview.png")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--runs", type=Path, nargs="+", required=True, help="B0 and B1 run dirs")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--protocol", type=Path)
    parser.add_argument("--no-figures", action="store_true")
    args = parser.parse_args(argv)
    view = load_view(args.protocol)
    records, run_dirs = [], {}
    for path in args.runs:
        record = report.load_record(path)
        records.append(record)
        run_dirs[str(record["run_id"])] = path if path.is_dir() else path.parent
    pilot = build_pilot_report(records, view, run_dirs=run_dirs)
    write_pilot_report(pilot, view, args.out, figures=not args.no_figures)
    print((args.out / "PILOT_A.md").read_text())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
