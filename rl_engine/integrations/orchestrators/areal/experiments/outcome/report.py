# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Training-outcome report, generated only from ``run_record.json`` files.

Decision rules come from the task 16 protocol and its functions
(``target_from_b0``, ``final_window_score``, ``sustained_time_to_target``,
``classify_pilot_outcome``); this module joins them with the run artefacts:

- curves of every benchmark against updates, generated tokens, wall-clock and GPU-hours;
- per group (phase, mode): the target per benchmark (frozen, or from B0's gain), and per arm
  the summary-table row: quality at the step budget, steps/time/GPU-hours to the sustained
  target (censored runs counted, never dropped), stability, realized staleness, step time
  against B0;
- the pilot decision of the protocol's ``pilot_decision`` table when B0 and other arms ran;
- ``reporting.per_eval`` and ``reporting.per_step`` as CSV, ``stability.events`` per run.

    python -m rl_engine.integrations.orchestrators.areal.experiments.outcome.report \\
        --runs <run dir or run_record.json> [...] --out <report dir> [--protocol <yaml>]

Writes ``report.json``, ``REPORT.md``, ``per_eval.csv``, ``per_step.csv`` and ``figures/``.

``configs/integrations/orchestrators/areal/protocol_v0.yaml`` (``reporting.per_step``) stays
frozen at ``v0.1.0`` with the legacy placeholder names (``ratio_deviation_numeric``,
``ratio_deviation_policy_lag``), which ``report.py`` and ``pilot_a_report.py`` expose as
``same_version_ratio_abs_dev`` and ``stale_ratio_abs_dev`` so Native runs are not misread
as pure policy lag and Strict runs are read that way only when B1 passes the strict
consistency gate. Non-finite metric values stay as ``<metric>_nonfinite`` flags.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import statistics
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from rl_engine.integrations.orchestrators.areal.experiments import protocol as P
from rl_engine.integrations.orchestrators.areal.experiments.outcome.protocol_view import (
    ProtocolView,
    load_view,
)

SCHEMA = "rlkernel.areal.outcome.report.v2"
MODE_LABELS = {"B0": "Native", "B0+": "Native + correction", "B2": "Relaxed", "B1": "Strict"}
ARM_ORDER = ("B0", "B0+", "B2", "B1")
STEADY_SKIP = 1  # the first update carries one-off costs
BOOTSTRAP_SAMPLES = 2000
STALENESS_CONFOUND = 0.10  # protocol controls.realized_staleness.confound_flag_lag0_fraction_diff
# protocol reporting.per_step -> run_record step field (missing keys stay empty)
PER_STEP_FIELDS = {
    "train_reward": "reward",
    "entropy": "entropy",
    "grad_norm": "grad_norm",
    "clip_fraction": "clip_ratio",
    "behavior_weight_clamp_fraction": "behave_filtered_ratio",
    "same_version_mismatch_rate": "same_version_mismatch_rate",
    "same_version_ratio_abs_dev": "same_version_ratio_abs_dev",
    "stale_ratio_abs_dev": "stale_ratio_abs_dev",
}
PER_STEP_TIMES = {
    "rollout_time": "rollout",
    "train_time": "train_step",
    "recompute_time": "recompute_logp",
    "weight_update_time": "update_weights",
}


# --------------------------------------------------------------------------- curves


@dataclass
class Point:
    updates: int
    clock_s: float | None  # protocol clock: launch to step end, minus eval and save
    startup_s: float | None
    tokens: float | None
    gpu_hours: float | None
    scores: dict[str, float]


def eval_points(record: Mapping[str, Any], view: ProtocolView) -> list[Point]:
    steps = {int(s["updates"]): s for s in record.get("steps", [])}
    n_gpus = record.get("n_gpus")
    startup = record.get("startup_s")
    scores: dict[int, dict[str, float]] = defaultdict(dict)
    for name, points in record.get("evals", {}).items():
        if name in view.benchmark_ids:
            for point in points:
                scores[int(point["updates"])][name] = float(point["score"])
    result = []
    for updates in sorted(scores):
        clock: float | None
        tokens: float | None
        if updates == 0:
            clock, tokens = 0.0, 0.0
        elif updates in steps:
            clock = float(steps[updates].get("launch_clock_s", steps[updates]["train_clock_s"]))
            tokens = float(steps[updates]["cum_generated_tokens"])
        else:
            clock = tokens = None
        gpu_hours = clock * n_gpus / 3600 if clock is not None and n_gpus else None
        result.append(Point(updates, clock, startup, tokens, gpu_hours, scores[updates]))
    return result


def series(points: Sequence[Point], bench: str, budget: int | None = None) -> list[Point]:
    return [p for p in points if bench in p.scores and (budget is None or p.updates <= budget)]


def final_score(points: Sequence[Point], bench: str, window: int, budget: int) -> float | None:
    values = [p.scores[bench] for p in series(points, bench, budget)]
    try:
        return P.final_window_score(values, window)
    except ValueError:
        return None


def step0_score(points: Sequence[Point], bench: str) -> float | None:
    for p in points:
        if p.updates == 0 and bench in p.scores:
            return p.scores[bench]
    return None


# --------------------------------------------------------------------------- stability


def steady_updates(record: Mapping[str, Any], skip: int = STEADY_SKIP) -> list[tuple[int, float]]:
    """(update, duration) of every steady-state update that has a usable duration."""

    values = []
    for step in record.get("steps", [])[skip:]:
        duration = float(step["duration_s"]) - float(step.get("excluded_s", 0.0))
        if duration > 0:
            values.append((int(step["updates"]), duration))
    return values


def steady_durations(record: Mapping[str, Any], skip: int = STEADY_SKIP) -> list[float]:
    return [duration for _, duration in steady_updates(record, skip)]


def stability_events(record: Mapping[str, Any]) -> list[dict[str, Any]]:
    """The protocol's ``stability.events`` found in one run."""

    steps = record.get("steps", [])
    events: list[dict[str, Any]] = []
    grads: list[float] = []
    entropy0 = next((s["entropy"] for s in steps if "entropy" in s), None)
    accuracy: dict[int, float] = {}
    previous_update = 0
    for step in steps:
        u = int(step["updates"])
        if step.get("grad_norm_nonfinite") or step.get("actor_loss_nonfinite"):
            events.append({"event": "non_finite_loss_or_grad", "updates": u})
        grad = step.get("grad_norm")
        if grad is not None:
            window = grads[-20:]
            if len(window) >= 5 and grad > 10 * statistics.median(window):
                events.append({"event": "grad_norm_spike_10x_median_of_previous_20", "updates": u})
            grads.append(float(grad))
        entropy = step.get("entropy")
        if entropy0 and entropy is not None and entropy < 0.1 * entropy0:
            events.append({"event": "entropy_below_10pct_of_step_1", "updates": u})
        if "train_accuracy" in step:
            accuracy[u] = float(step["train_accuracy"])
            if u - 10 in accuracy and accuracy[u] < accuracy[u - 10] - 0.2:
                events.append({"event": "train_accuracy_drop_0.2_over_10_steps", "updates": u})
        if u != previous_update + 1:
            events.append({"event": "crash_or_restart", "updates": u, "detail": "step gap"})
        previous_update = u
    if record.get("status") not in ("completed", None):
        events.append(
            {"event": "crash_or_restart", "updates": previous_update, "detail": record["status"]}
        )
    return events


def max_drawdown(values: Sequence[float]) -> float | None:
    if not values:
        return None
    peak, worst = -math.inf, 0.0
    for value in values:
        peak = max(peak, value)
        worst = max(worst, peak - value)
    return worst


def nonfinite_metrics(record: Mapping[str, Any]) -> dict[str, list[int]]:
    """Per metric: updates whose captured value was non-finite (``<metric>_nonfinite``)."""

    out: dict[str, list[int]] = {}
    for step in record.get("steps", []):
        updates = int(step["updates"])
        for key, value in step.items():
            if value and key.endswith("_nonfinite"):
                out.setdefault(key[: -len("_nonfinite")], []).append(updates)
    return dict(sorted(out.items()))


# --------------------------------------------------------------------------- per run


@dataclass
class RunSummary:
    run_id: str
    arm: str | None
    mode: str | None
    phase: str | None
    seed: Any
    status: str
    steps_completed: int
    steps_planned: int
    deviates: bool
    startup_s: float | None
    final: dict[str, float | None]
    step0: dict[str, float | None]
    hit: dict[str, dict[str, Any] | None]
    steady_step_s: float | None
    staleness: dict[str, Any]
    events: list[dict[str, Any]]
    drawdown: float | None
    nonfinite: dict[str, list[int]]
    points: list[Point] = field(default_factory=list)


def summarize_run(
    record: Mapping[str, Any], view: ProtocolView, targets: Mapping[str, float | None]
) -> RunSummary:
    points = eval_points(record, view)
    budget = int(record.get("steps_planned") or 0)
    hit: dict[str, dict[str, Any] | None] = {}
    for bench in view.scored_benchmarks:
        target = targets.get(bench)
        evals = [
            P.EvalPoint(p.updates, p.clock_s, p.scores[bench])
            for p in series(points, bench)
            if p.clock_s is not None
        ]
        found = (
            P.sustained_time_to_target(evals, target, view.consecutive)
            if target is not None
            else None
        )
        if found is None:
            hit[bench] = None
            continue
        point = next(p for p in points if p.updates == found.step)
        hit[bench] = {
            "steps": found.step,
            "hours": found.clock_s / 3600,
            "gpu_hours": point.gpu_hours,
            "tokens": point.tokens,
        }
    durations = steady_durations(record)
    primary = [p.scores[view.primary] for p in series(points, view.primary, budget)]
    return RunSummary(
        run_id=str(record.get("run_id")),
        arm=record.get("arm"),
        mode=record.get("mode"),
        phase=record.get("phase"),
        seed=record.get("seed"),
        status=str(record.get("status")),
        steps_completed=int(record.get("steps_completed") or 0),
        steps_planned=budget,
        deviates=bool(record.get("deviations_from_protocol")),
        startup_s=record.get("startup_s"),
        final={b: final_score(points, b, view.final_window, budget) for b in view.benchmark_ids},
        step0={b: step0_score(points, b) for b in view.benchmark_ids},
        hit=hit,
        steady_step_s=statistics.fmean(durations) if durations else None,
        staleness=dict(record.get("realized_staleness") or {}),
        events=stability_events(record),
        drawdown=max_drawdown(primary),
        nonfinite=nonfinite_metrics(record),
        points=points,
    )


# --------------------------------------------------------------------------- per group


def _mean(values: Sequence[float | None]) -> float | None:
    present = [v for v in values if v is not None]
    return statistics.fmean(present) if present else None


def resolve_targets(
    view: ProtocolView, runs: Sequence[RunSummary]
) -> tuple[dict[str, float | None], dict[str, str]]:
    """Per benchmark: frozen target, or ``target_from_b0`` on this group's B0 runs."""

    b0 = [r for r in runs if r.arm == view.baseline_arm]
    targets: dict[str, float | None] = {}
    notes: dict[str, str] = {}
    for bench in view.scored_benchmarks:
        if bench in view.frozen_targets:
            targets[bench] = float(view.frozen_targets[bench])
            notes[bench] = "frozen"
            continue
        s0 = _mean([r.step0[bench] for r in b0])  # targets come from B0 only (Targets, rule 1)
        final = _mean([r.final[bench] for r in b0])
        if s0 is None or final is None:
            targets[bench] = None
            notes[bench] = "no B0 step-0 or final-window score"
            continue
        try:
            targets[bench] = P.target_from_b0(s0, final, view.gain_fraction, view.min_gain(bench))
            notes[bench] = f"s0 {s0:.4f} + {view.gain_fraction:g} x (B0 final {final:.4f} - s0)"
        except ValueError as exc:
            targets[bench] = None
            notes[bench] = f"{UNINFORMATIVE}: {exc}"
    return targets, notes


def ratio_with_ci(
    base: Sequence[float],
    candidate: Sequence[float],
    *,
    samples: int = BOOTSTRAP_SAMPLES,
    seed: int = 0,
) -> tuple[float | None, float | None, float | None]:
    """mean(candidate)/mean(base) with a 95 % bootstrap interval (updates resampled)."""

    if not base or not candidate:
        return None, None, None
    ratio = statistics.fmean(candidate) / statistics.fmean(base)
    if len(base) < 2 or len(candidate) < 2:
        return ratio, None, None
    rng = random.Random(seed)
    draws = sorted(
        statistics.fmean(rng.choices(candidate, k=len(candidate)))
        / statistics.fmean(rng.choices(base, k=len(base)))
        for _ in range(samples)
    )
    return ratio, draws[int(0.025 * samples)], draws[int(0.975 * samples) - 1]


def _quality(
    view: ProtocolView, arm: str, members: Sequence[RunSummary], native: Sequence[RunSummary]
) -> dict[str, Any]:
    quality: dict[str, Any] = {}
    for bench in view.scored_benchmarks:
        finals = [f for f in (r.final[bench] for r in members) if f is not None]
        native_final = _mean([r.final[bench] for r in native])
        mean = _mean(finals)
        margin = view.margin(bench)
        diff: float | None = None
        within: bool | None = None
        if (
            arm != view.baseline_arm
            and mean is not None
            and native_final is not None
            and margin is not None
        ):
            diff = mean - native_final
            within = diff >= -margin
        quality[bench] = {
            "final": mean,
            "sd": statistics.pstdev(finals) if len(finals) > 1 else None,
            "n": len(finals),
            "diff_vs_b0": diff,
            "within_margin": within,
        }
    return quality


def arm_rows(
    view: ProtocolView,
    runs: Sequence[RunSummary],
    records: Mapping[str, Mapping[str, Any]],
) -> list[dict[str, Any]]:
    by_arm: dict[str, list[RunSummary]] = defaultdict(list)
    for run in runs:
        by_arm[str(run.arm)].append(run)
    native = by_arm.get(view.baseline_arm, [])
    native_steps = [d for r in native for d in steady_durations(records[r.run_id])]
    native_lag0 = _mean([r.staleness.get("lag0_fraction") for r in native])
    order = {arm: i for i, arm in enumerate(ARM_ORDER)}
    rows = []
    for arm in sorted(by_arm, key=lambda a: (order.get(a, 99), a)):
        members = by_arm[arm]
        own_steps = [d for r in members for d in steady_durations(records[r.run_id])]
        ratio, low, high = ratio_with_ci(native_steps, own_steps)
        reached = [r.hit[view.primary] for r in members if r.hit.get(view.primary)]
        lag0 = _mean([r.staleness.get("lag0_fraction") for r in members])
        confound = None
        if lag0 is not None and native_lag0 is not None and arm != view.baseline_arm:
            confound = abs(lag0 - native_lag0) > STALENESS_CONFOUND
        rows.append(
            {
                "arm": arm,
                "label": MODE_LABELS.get(arm, arm),
                "runs": [r.run_id for r in members],
                "n_runs": len(members),
                "n_failed": sum(1 for r in members if r.status != "completed"),
                "n_deviating": sum(1 for r in members if r.deviates),
                "n_reached": len(reached),
                "quality": _quality(view, arm, members, native),
                "steps_to_target": _mean([h["steps"] for h in reached if h]),
                "hours_to_target": _mean([h["hours"] for h in reached if h]),
                "gpu_hours_to_target": _mean([h["gpu_hours"] for h in reached if h]),
                "tokens_to_target": _mean([h["tokens"] for h in reached if h]),
                "stability": {
                    "events": sum(len(r.events) for r in members),
                    "event_kinds": sorted({e["event"] for r in members for e in r.events}),
                    "max_drawdown": _mean([r.drawdown for r in members]),
                },
                "staleness": {
                    "lag0_fraction": lag0,
                    "mean_lag": _mean([r.staleness.get("mean_lag") for r in members]),
                    "confound": confound,
                },
                "startup_s": _mean([r.startup_s for r in members]),
                "step_time_s": statistics.fmean(own_steps) if own_steps else None,
                "step_time_vs_native": ratio,
                "step_time_vs_native_ci95": [low, high] if low is not None else None,
            }
        )
    return rows


UNINFORMATIVE = "uninformative"  # Targets rule 4: B0's gain is below the protocol's minimum


def pilot_decision(
    view: ProtocolView,
    runs: Sequence[RunSummary],
    targets: Mapping[str, float | None] | None = None,
    notes: Mapping[str, str] | None = None,
) -> dict[str, Any] | None:
    """The protocol's pilot decision for one group, pairing each arm with B0 by seed.

    ``targets`` and ``notes`` are ``resolve_targets``' result. Without a primary target the
    decision table does not apply: the outcome is ``uninformative`` when B0's gain is below the
    minimum (the protocol is then revised before any further run), and None when B0's scores are
    missing.
    """

    b0 = {r.seed: r for r in runs if r.arm == view.baseline_arm}
    others = [r for r in runs if r.arm != view.baseline_arm and r.seed in b0]
    if not b0 or not others:
        return None
    bench = view.primary
    margin = view.margin(bench) or 0.0
    results = []
    for run in others:
        base = b0[run.seed]
        mine, ref = run.hit.get(bench), base.hit.get(bench)
        final, base_final = run.final.get(bench), base.final.get(bench)
        within = final is not None and base_final is not None and final - base_final >= -margin
        steps_ratio = mine["steps"] / ref["steps"] if mine and ref and ref["steps"] else None
        time_ratio = mine["hours"] / ref["hours"] if mine and ref and ref["hours"] else None
        results.append(P.ArmPilotResult(str(run.arm), within, steps_ratio, time_ratio))
    if targets is not None and targets.get(bench) is None:
        uninformative = str((notes or {}).get(bench, "")).startswith(UNINFORMATIVE)
        return {
            "outcome": UNINFORMATIVE if uninformative else None,
            "arms": [],
            "results": [asdict(r) for r in results],
        }
    outcome, arms = P.classify_pilot_outcome(
        results, view.faster_time_ratio, view.fewer_steps_ratio
    )
    return {"outcome": outcome, "arms": arms, "results": [asdict(r) for r in results]}


# --------------------------------------------------------------------------- build / render


def build_report(records: Sequence[Mapping[str, Any]], view: ProtocolView) -> dict[str, Any]:
    by_id = {str(r["run_id"]): r for r in records}
    if len(by_id) != len(records):
        raise ValueError("run_id values must be unique across the report")
    groups: dict[tuple[str, str], list[Mapping[str, Any]]] = defaultdict(list)
    for record in records:
        groups[(str(record.get("phase")), str(record.get("mode")))].append(record)
    out_groups = []
    summaries: list[RunSummary] = []
    for (phase, mode), members in sorted(groups.items()):
        preliminary = [summarize_run(r, view, {}) for r in members]
        targets, notes = resolve_targets(view, preliminary)
        runs = [summarize_run(r, view, targets) for r in members]
        summaries.extend(runs)
        out_groups.append(
            {
                "phase": phase,
                "mode": mode,
                "targets": targets,
                "target_notes": notes,
                "rows": arm_rows(view, runs, by_id),
                "pilot_decision": pilot_decision(view, runs, targets, notes),
            }
        )
    return {
        "schema": SCHEMA,
        "protocol": view.label,
        "protocol_source": view.source,
        "clock": view.clock,
        "groups": out_groups,
        "runs": [{k: v for k, v in asdict(run).items() if k != "points"} for run in summaries],
        # Not serialised; used by rendering and figures.
        "_summaries": summaries,
        "_records": by_id,
    }


def _fmt(value: Any, digits: int = 3) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def _nonfinite_cell(nonfinite: Mapping[str, Sequence[int]]) -> str:
    if not nonfinite:
        return "none"
    return ", ".join(f"{name} ({len(updates)})" for name, updates in nonfinite.items())


def table_lines(group: Mapping[str, Any], view: ProtocolView) -> list[str]:
    header = (
        "| Mode | Quality at fixed budget | Steps-to-target | Time-to-target | "
        "GPU-hours-to-target | Stability | Step time vs native |"
    )
    lines = [header, "|---|---|---:|---:|---:|---|---:|"]
    for row in group["rows"]:
        parts = []
        for bench in view.scored_benchmarks:
            q = row["quality"][bench]
            text = f"{bench} {_fmt(q['final'])}"
            if q["sd"] is not None:
                text += f" ± {q['sd']:.3f}"
            if q["within_margin"] is not None:
                text += " (within margin)" if q["within_margin"] else " (outside margin)"
            parts.append(text)
        quality = "; ".join(parts) + f"; n={row['n_runs']}"
        steps = f"{_fmt(row['steps_to_target'], 0)} ({row['n_reached']}/{row['n_runs']} reached)"
        hours = row["hours_to_target"]
        time_cell = f"{hours:.2f} h" if hours is not None else "n/a"
        stab = row["stability"]
        stability_cell = (
            f"{stab['events']} events, drawdown {_fmt(stab['max_drawdown'])}, "
            f"{row['n_failed']}/{row['n_runs']} failed"
        )
        if row["arm"] == view.baseline_arm:
            speed = "1.00x"
        elif row["step_time_vs_native"] is None:
            speed = "n/a"
        else:
            speed = f"{row['step_time_vs_native']:.2f}x"
            if row["step_time_vs_native_ci95"]:
                low, high = row["step_time_vs_native_ci95"]
                speed += f" [{low:.2f}, {high:.2f}]"
        label = f"{row['label']} ({group['mode']})" + (" †" if row["n_deviating"] else "")
        lines.append(
            f"| {label} | {quality} | {steps} | {time_cell} | "
            f"{_fmt(row['gpu_hours_to_target'], 1)} | {stability_cell} | {speed} |"
        )
    return lines


def run_lines(runs: Sequence[RunSummary], view: ProtocolView) -> list[str]:
    benches = view.benchmark_ids
    header = (
        "| run | arm | phase | mode | seed | status | steps | start-up s | "
        + " | ".join(f"final {b}" for b in benches)
        + f" | {view.primary} steps / h to target | step s | lag0 | mean lag | events | "
        "nonfinite |"
    )
    lines = [header, "|" + "---|" * (header.count("|") - 1)]
    for r in runs:
        hit = r.hit.get(view.primary)
        reach = f"{hit['steps']} / {hit['hours']:.2f}" if hit else "censored"
        lines.append(
            f"| {r.run_id}{' †' if r.deviates else ''} | {r.arm} | {r.phase} | {r.mode} | "
            f"{r.seed} | {r.status} | {r.steps_completed}/{r.steps_planned} | "
            f"{_fmt(r.startup_s, 0)} | "
            + " | ".join(_fmt(r.final.get(b)) for b in benches)
            + f" | {reach} | {_fmt(r.steady_step_s, 2)} | "
            f"{_fmt(r.staleness.get('lag0_fraction'))} | "
            f"{_fmt(r.staleness.get('mean_lag'), 2)} | {len(r.events)} | "
            f"{_nonfinite_cell(r.nonfinite)} |"
        )
    return lines


def render_markdown(report: Mapping[str, Any], view: ProtocolView) -> str:
    lines = [
        "# AReaL training-outcome report",
        "",
        f"Protocol {report['protocol']} (`{report['protocol_source']}`). Primary benchmark "
        f"{view.primary}; final score = mean of the last {view.final_window} evaluations "
        f"within the step budget; time-to-target = first of {view.consecutive} consecutive "
        f"evaluations at or above the target (censored if not confirmed); clock "
        f"`{view.clock}` (start-up reported separately); GPU-hours = clock x all GPUs.",
        "",
        f"Held-out scores: `{view.eval_grader['id']}` (targets and margins); the strict "
        f"`{view.eval_grader.get('also_report')}` score is in `per_eval.csv` (`score_strict`).",
        "",
        "† = run deviates from the protocol (smoke or calibration settings).",
        "",
    ]
    for group in report["groups"]:
        lines += [f"## {group['phase']} ({group['mode']})", ""]
        for bench, target in group["targets"].items():
            lines.append(f"- target {bench}: {_fmt(target)} ({group['target_notes'][bench]})")
        lines += ["", *table_lines(group, view), ""]
        decision = group["pilot_decision"]
        if decision and decision["outcome"]:
            lines += [f"Pilot decision: **{decision['outcome']}** {decision['arms']}", ""]
        flags = [r["arm"] for r in group["rows"] if r["staleness"]["confound"]]
        if flags:
            lines += [f"Realized-staleness confound (lag0 differs from B0 by > 0.10): {flags}", ""]
    lines += [
        "Step time = steady-state mean per-update wall time (first update skipped, checkpoint "
        "and eval time removed); interval = 95 % bootstrap over updates.",
        "",
        "## Runs",
        "",
        *run_lines(report["_summaries"], view),
        "",
    ]
    return "\n".join(lines)


def per_eval_rows(records: Mapping[str, Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Protocol ``reporting.per_eval`` against the four axes."""

    rows = []
    for run_id, record in records.items():
        steps = {int(s["updates"]): s for s in record.get("steps", [])}
        n_gpus = record.get("n_gpus")
        for bench, points in sorted(record.get("evals", {}).items()):
            for point in points:
                updates = int(point["updates"])
                step = steps.get(updates, {})
                clock = 0.0 if updates == 0 else step.get("launch_clock_s")
                tokens = 0.0 if updates == 0 else step.get("cum_generated_tokens")
                row = {
                    "run_id": run_id,
                    "arm": record.get("arm"),
                    "phase": record.get("phase"),
                    "mode": record.get("mode"),
                    "seed": record.get("seed"),
                    "benchmark": bench,
                    "updates": updates,
                    "generated_tokens": tokens,
                    "wall_clock_h": None if clock is None else clock / 3600,
                    "gpu_hours": None if clock is None or not n_gpus else clock * n_gpus / 3600,
                }
                for key in (
                    "score", "score_strict", "std_over_samples", "mean_response_tokens",
                    "truncation_rate",
                ):  # fmt: skip
                    row[key] = point.get(key)
                rows.append(row)
    return rows


def per_step_rows(records: Mapping[str, Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Protocol ``reporting.per_step``, preserving capture's non-finite metric flags."""

    rows = []
    for run_id, record in records.items():
        for step in record.get("steps", []):
            row: dict[str, Any] = {
                "run_id": run_id,
                "arm": record.get("arm"),
                "updates": step["updates"],
            }
            mapped_flags: set[str] = set()
            for name, key in PER_STEP_FIELDS.items():
                row[name] = step.get(key)
                if key:
                    flag_key = f"{key}_nonfinite"
                    mapped_flags.add(flag_key)
                    if step.get(flag_key) is not None:
                        row[f"{name}_nonfinite"] = step[flag_key]
            for key, value in step.items():
                if key.endswith("_nonfinite") and key not in mapped_flags:
                    row[key] = value
            row["step_time"] = step["duration_s"] - step.get("excluded_s", 0.0)
            for name, key in PER_STEP_TIMES.items():
                row[name] = step.get("timeperf", {}).get(key)
            row["train_accuracy"] = step.get("train_accuracy")
            rows.append(row)
    return rows


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    if not rows:
        return
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def load_record(path: Path) -> dict[str, Any]:
    if path.is_dir():
        path = path / "run_record.json"
    return json.loads(path.read_text(encoding="utf-8"))


def write_report(
    report: Mapping[str, Any], view: ProtocolView, out: Path, *, figures: bool
) -> None:
    out.mkdir(parents=True, exist_ok=True)
    payload = {k: v for k, v in report.items() if not k.startswith("_")}
    (out / "report.json").write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    (out / "REPORT.md").write_text(render_markdown(report, view) + "\n")
    _write_csv(out / "per_eval.csv", per_eval_rows(report["_records"]))
    _write_csv(out / "per_step.csv", per_step_rows(report["_records"]))
    if figures:
        from rl_engine.integrations.orchestrators.areal.experiments.outcome import figures as fig

        fig.write_figures(report, view, out / "figures")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--runs", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--protocol", type=Path)
    parser.add_argument("--no-figures", action="store_true")
    args = parser.parse_args(argv)
    view = load_view(args.protocol)
    report = build_report([load_record(path) for path in args.runs], view)
    write_report(report, view, args.out, figures=not args.no_figures)
    for group in report["groups"]:
        print(f"## {group['phase']} ({group['mode']})")
        print("\n".join(table_lines(group, view)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
