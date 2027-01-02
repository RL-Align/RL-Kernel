# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Cost-to-quality report of the full comparison (RFC #872, task 21).

A layer over the task 17 report (``report.py``): it reads the run records of N runs x arms
x seeds, pairs every arm with native (B0) by seed, and writes

- the #872 summary table (quality at a fixed budget, steps/time/GPU-hours to target,
  stability, step time vs native) with intervals over seeds;
- per arm: the protocol's success criterion (non-inferior, faster, reaches the target) as a
  verdict, and a recommendation that can be neutral or negative;
- paired per-seed differences and ratios, censored (non-reaching) runs kept as bounds,
  failed, cancelled and superseded attempts listed, the step-time breakdown, realized
  staleness and correction metrics per arm;
- the task 17 per-run report of the same records (``per_run/``) and a publication manifest of
  configs, seeds, revisions and logs (``manifest.json``).

    python -m rl_engine.integrations.orchestrators.areal.experiments.outcome.cost_quality \\
        --runs <comparison root or run dirs> [...] --out <dir> [--pilot-runs <dirs>] \\
        [--comparison comparison.json] [--protocol <yaml>] [--redact-pattern REGEX] \\
        [--no-figures]

Method and table mapping: ``docs/integrations/orchestrators/areal/cost_quality_report.md``.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import statistics
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rl_engine.integrations.orchestrators.areal.experiments.outcome import cost_quality_stats as S
from rl_engine.integrations.orchestrators.areal.experiments.outcome import report
from rl_engine.integrations.orchestrators.areal.experiments.outcome.cost_quality_evidence import (
    Evidence,
    assess,
    rejected_by,
)
from rl_engine.integrations.orchestrators.areal.experiments.outcome.protocol_view import (
    ProtocolView,
    load_view,
)

SCHEMA = "rlkernel.areal.outcome.cost_quality.v1"
COMPARISON_SCHEMA = "rlkernel.areal.outcome.comparison.v1"
# Written by task 20's queue (``full_comparison.py``): phases -> seeds -> arms -> attempts.
FULL_COMPARISON_SCHEMA = "rlkernel.areal.outcome.full_comparison.v1"
HEADLINE_PHASE = "full_async"
CANDIDATE_ARMS = ("B1", "B2")
CORRECTION_ARM = "B0+"
TTT_METRICS = ("steps", "tokens", "hours", "gpu_hours")
TTT_UNITS = {"steps": "", "tokens": " M tok", "hours": " h", "gpu_hours": " GPU-h"}
TTT_SCALE = {"steps": 1.0, "tokens": 1e-6, "hours": 1.0, "gpu_hours": 1.0}
BREAKDOWN = (
    ("rollout", "rollout"),
    ("recompute_logp", "recompute logp"),
    ("train_step", "train step"),
    ("update_weights", "weight update"),
)
CORRECTION_FIELDS = (
    "same_version_mismatch_rate",
    "train_infer_logp_abs_diff",
    "train_infer_kl_k3",
    "behave_filtered_ratio",
    "same_version_ratio_abs_dev",
    "stale_ratio_abs_dev",
)
STALENESS_FIELDS = ("lag0_fraction", "lag1_fraction", "lag2plus_fraction", "mean_lag", "max_lag")
TARGET_SOURCES = ("frozen_protocol", "frozen_comparison", "pilot_a_b0", "group_b0", "none")
CONFIRMATORY_TARGETS = ("frozen_protocol", "frozen_comparison", "pilot_a_b0")
# Queue outcomes (task 20) that wait for the owner: such a run is analysed only if retained.
REJECTED_OUTCOMES = ("timeout", "gate_failed", "not_matched", "not_trusted")
_RERUN_SUFFIX = re.compile(r"-[ra](\d+)$")  # -r2 (this report's fixtures), -a2 (task 20)

VERDICTS = ("worthwhile", "not_worthwhile", "inconclusive", "descriptive")
RECOMMENDATIONS = {
    "use_for_cost": "Same quality as native within the margin, and lower time and GPU-hours "
    "to the target.",
    "neutral": "Same quality and cost as native within noise.",
    "negative_cost": "Same quality, but more time and GPU-hours to the target than native.",
    "negative_quality": "Final score below native by more than the margin.",
    "no_recommendation": "No recommendation from these runs.",
    "baseline": "Reference.",
}
STRICT_NOTE = (
    "Strict had zero same-version mismatches in these runs: use it as a reproducibility and "
    "diagnosis tool, not for training cost (#872 pilot table, last row)."
)
STRICT_MISMATCH_NOTE = (
    "Strict showed same-version mismatches (mean rate {rate:.2g}) in these runs: check the "
    "strict consistency gate before using it for reproducibility."
)
STRICT_UNMEASURED_NOTE = (
    "Same-version mismatch was not recorded for strict: its reproducibility is not shown by "
    "these runs."
)


# --------------------------------------------------------------------------- protocol values


def success_rules(view: ProtocolView) -> dict[str, Any]:
    """The protocol's ``success`` block as numbers (task 16 values)."""

    success = view.data["success"]
    faster = success["faster"]
    full = view.data["phases"].get(HEADLINE_PHASE, {})
    return {
        "worst_seed_factor": float(success["non_inferiority"]["worst_seed_min_difference_factor"]),
        "max_ratio": float(faster["max_ratio"]),
        "min_faster_seeds": int(faster["min_faster_seeds"]),
        "seeds": list(full.get("seeds") or []),
        "fewer_steps_ratio": view.fewer_steps_ratio,
        "staleness_confound": float(
            view.data["controls"]["realized_staleness"]["confound_flag_lag0_fraction_diff"]
        ),
    }


# --------------------------------------------------------------------------- loading


@dataclass
class Attempt:
    """One run directory (one attempt of one (phase, arm, seed))."""

    record: dict[str, Any]
    run_dir: Path | None
    spec: dict[str, Any]
    attempt: int
    rerun_of: str | None
    role: str = "unassigned"  # analysis | superseded | unusable | excluded
    reason: str = ""

    @property
    def run_id(self) -> str:
        return str(self.record.get("run_id"))

    @property
    def key(self) -> tuple[str, str, str, str]:
        r = self.record
        return (str(r.get("phase")), str(r.get("mode")), str(r.get("arm")), str(r.get("seed")))

    @property
    def completed(self) -> bool:
        r = self.record
        return r.get("status") == "completed" and int(r.get("steps_completed") or 0) >= int(
            r.get("steps_planned") or 0
        )


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def find_records(paths: Iterable[Path]) -> list[Path]:
    """``run_record.json`` files given directly, in a run dir, or anywhere below a root."""

    found: dict[Path, None] = {}
    for path in paths:
        if path.is_file():
            found[path.resolve()] = None
        elif (path / "run_record.json").is_file():
            found[(path / "run_record.json").resolve()] = None
        elif path.is_dir():
            for item in sorted(path.rglob("run_record.json")):
                found[item.resolve()] = None
        else:
            raise FileNotFoundError(path)
    return list(found)


def load_attempt(record_path: Path) -> Attempt:
    """One run directory's record, named by its directory.

    A directory renamed after the run (e.g. a cancelled first attempt moved aside before the
    rerun reused its run id) keeps the record's id as ``declared_run_id``. A record left
    ``running`` next to an operator's ``STOP.txt`` is a cancelled run (capture's own rule).
    """

    record = _read_json(record_path)
    run_dir = record_path.parent
    if record.get("run_id") != run_dir.name:
        record["declared_run_id"] = record.get("run_id")
        record["run_id"] = run_dir.name
    stop = run_dir / "STOP.txt"
    if record.get("status") == "running" and stop.is_file():
        record["status"] = "cancelled"
        lines = stop.read_text(encoding="utf-8").splitlines()
        record.setdefault("stop_note", lines[0].strip() if lines else "")
    spec_path = run_dir / "run_spec.json"
    spec = _read_json(spec_path) if spec_path.is_file() else {}
    attempt = spec.get("attempt", record.get("attempt"))
    if attempt is None:
        match = _RERUN_SUFFIX.search(str(record.get("run_id", "")))
        attempt = int(match.group(1)) if match else 1
    rerun_of = spec.get("rerun_of", record.get("rerun_of"))
    return Attempt(record, run_dir, spec, int(attempt), rerun_of)


def attempt_from_record(record: Mapping[str, Any]) -> Attempt:
    """An attempt without a run directory (tests, records passed in memory)."""

    match = _RERUN_SUFFIX.search(str(record.get("run_id", "")))
    attempt = record.get("attempt") or (int(match.group(1)) if match else 1)
    return Attempt(dict(record), None, {}, int(attempt), record.get("rerun_of"))


def normalize_full_comparison(data: Mapping[str, Any]) -> dict[str, Any]:
    """Task 20's ``full_comparison.v1`` as this report's comparison form.

    Every attempt becomes a ``runs`` entry; the cell's ``primary`` attempt (task 20's choice: its
    done attempt, or the last one of a cell the owner retained) gets ``role: analysis``, every
    other one ``role: attempt``, which is never analysed.
    """

    runs = []
    for phase, phase_data in (data.get("phases") or {}).items():
        for seed, seed_data in (phase_data.get("seeds") or {}).items():
            for arm, cell in (seed_data.get("arms") or {}).items():
                retained = cell.get("state") == "retained"
                decisions = [d for d in cell.get("decisions") or [] if d.get("action") == "retain"]
                for attempt in cell.get("attempts") or []:
                    runs.append(
                        {
                            "run_id": attempt.get("run_id"),
                            "phase": phase,
                            "arm": arm,
                            "seed": int(seed),
                            "attempt": attempt.get("attempt"),
                            "role": (
                                "analysis"
                                if attempt.get("run_id") == cell.get("primary")
                                else "attempt"
                            ),
                            "outcome": attempt.get("outcome"),
                            "reason": attempt.get("reason"),
                            "retained": retained,
                            "retain_reason": decisions[-1].get("reason") if decisions else None,
                        }
                    )
    selection = data.get("selection") or {}
    seeds = (data.get("phases") or {}).get(HEADLINE_PHASE, {}).get("seeds") or {}
    return {
        "schema": COMPARISON_SCHEMA,
        "source_schema": FULL_COMPARISON_SCHEMA,
        "protocol": data.get("protocol"),
        "protocol_sha256": data.get("protocol_sha256"),
        "frozen_targets": data.get("frozen_targets") or {},
        "frozen_targets_source": data.get("frozen_targets_source"),
        "selected_arms": selection.get("arms"),
        "selected_by": selection.get("outcome") or selection.get("reason"),
        "seeds": sorted(int(seed) for seed in seeds),
        "matched": data.get("matched"),
        "runs": runs,
    }


def load_comparison(path: Path | None) -> dict[str, Any] | None:
    """``comparison.json``: this report's schema, or task 20's ``full_comparison.v1``."""

    if path is None or not path.is_file():
        return None
    data = _read_json(path)
    if data.get("schema") == FULL_COMPARISON_SCHEMA:
        return normalize_full_comparison(data)
    if data.get("schema") != COMPARISON_SCHEMA:
        raise ValueError(
            f"{path.name}: schema must be {COMPARISON_SCHEMA!r} or {FULL_COMPARISON_SCHEMA!r}"
        )
    return data


def _rejection(attempt: Attempt, declared: Mapping[str, Any]) -> str | None:
    """Why an attempt may not be analysed, unless its owner retained it.

    The queue's outcome if comparison.json has one, else the checks in the run's own files. A
    plain failure is no rejection: the run is analysed as one that did not complete.
    """

    if declared.get("retained"):
        return None
    outcome = declared.get("outcome")
    if outcome in REJECTED_OUTCOMES:
        return f"queue outcome {outcome}"
    if outcome is None and (failed := rejected_by(attempt.run_dir)):
        return "; ".join(failed)
    return None


def assign_roles(attempts: Sequence[Attempt], comparison: Mapping[str, Any] | None) -> None:
    """Mark each attempt analysis / superseded / unusable / excluded, with a reason.

    Per (phase, mode, arm, seed) the analysis run is the attempt comparison.json names with
    ``role: analysis`` (task 20's ``primary``), else the latest attempt that completed its
    step budget. An attempt that failed the consistency gate, the matched check or the trust
    check is not analysed unless the owner retained it. If nothing is left, no attempt is
    analysed and every attempt is listed as unusable.
    """

    ids = [a.run_id for a in attempts]
    duplicates = sorted({i for i in ids if ids.count(i) > 1})
    if duplicates:
        raise ValueError(f"run_id values must be unique: {duplicates}")
    roles = {
        str(item["run_id"]): item
        for item in (comparison or {}).get("runs") or []
        if isinstance(item, Mapping) and "run_id" in item
    }
    by_key: dict[tuple[str, str, str, str], list[Attempt]] = defaultdict(list)
    for attempt in attempts:
        deviations = attempt.record.get("deviations_from_protocol") or {}
        declared = roles.get(attempt.run_id, {})
        if declared.get("role") == "excluded":
            attempt.role = "excluded"
            attempt.reason = str(declared.get("reason") or "excluded in comparison.json")
        elif deviations:
            attempt.role = "excluded"
            attempt.reason = "deviates from the protocol: " + ", ".join(sorted(deviations))
        else:
            by_key[attempt.key].append(attempt)
    for members in by_key.values():
        members.sort(key=lambda a: (a.attempt, a.run_id))
        rejected = {a.run_id: _rejection(a, roles.get(a.run_id, {})) for a in members}
        usable = [a for a in members if rejected[a.run_id] is None]
        declared_primary = [a for a in usable if roles.get(a.run_id, {}).get("role") == "analysis"]
        # Task 20 lists every attempt: one it does not name is not a candidate.
        completed = [
            a for a in usable if a.completed and roles.get(a.run_id, {}).get("role") != "attempt"
        ]
        candidates = declared_primary or completed
        chosen: Attempt | None = candidates[-1] if candidates else None
        for attempt in members:
            declared = roles.get(attempt.run_id, {})
            outcome = declared.get("outcome")
            note = rejected[attempt.run_id]
            if attempt is chosen:
                attempt.role = "analysis"
                attempt.reason = f"attempt {attempt.attempt}" + (
                    " (rerun)" if attempt.attempt > 1 else ""
                )
                if declared_primary:
                    attempt.reason += "; named in comparison.json"
                if declared.get("retained"):
                    attempt.reason += f"; {outcome or 'retained'}, retained by the owner" + (
                        f" ({declared['retain_reason']})" if declared.get("retain_reason") else ""
                    )
                if not attempt.completed:
                    attempt.reason += (
                        f"; ended {attempt.record.get('status')} at "
                        f"{attempt.record.get('steps_completed')}/"
                        f"{attempt.record.get('steps_planned')}"
                    )
            elif chosen is not None:
                attempt.role = "superseded"
                attempt.reason = (
                    f"status {attempt.record.get('status')} at "
                    f"{attempt.record.get('steps_completed')}/"
                    f"{attempt.record.get('steps_planned')}"
                    + (f" (queue outcome {outcome})" if outcome else f" ({note})" if note else "")
                    + f"; {chosen.run_id} used"
                )
            else:
                attempt.role = "unusable"
                attempt.reason = (
                    f"status {attempt.record.get('status')} at "
                    f"{attempt.record.get('steps_completed')}/"
                    f"{attempt.record.get('steps_planned')}; "
                    + (f"{note}, not retained by the owner" if note else "no completed attempt")
                )


# --------------------------------------------------------------------------- per run


@dataclass
class SeedRun:
    """One analysis run with everything the paired comparison needs."""

    attempt: Attempt
    summary: report.RunSummary
    final: dict[str, float | None]
    final_se: dict[str, float | None]
    end: dict[str, float | None]  # run end on each to-target axis
    to_target: dict[str, dict[str, S.Censored]]  # bench -> metric -> value
    final_clock_s: float | None
    step_time_s: float | None
    breakdown: dict[str, float | None]
    correction: dict[str, float | None]
    staleness: dict[str, float | None]

    @property
    def run_id(self) -> str:
        return self.summary.run_id

    @property
    def seed(self) -> Any:
        return self.summary.seed


def _step_mean(steps: Sequence[Mapping[str, Any]], key: str) -> float | None:
    values = [float(s[key]) for s in steps if isinstance(s.get(key), (int, float))]
    return statistics.fmean(values) if values else None


def step_breakdown(record: Mapping[str, Any]) -> dict[str, float | None]:
    """Mean seconds per steady-state update: rollout, recompute, train, update, other."""

    steps = record.get("steps", [])[report.STEADY_SKIP :]
    out: dict[str, float | None] = {}
    totals = []
    for step in steps:
        totals.append(float(step["duration_s"]) - float(step.get("excluded_s", 0.0)))
    for key, _ in BREAKDOWN:
        values = [float((s.get("timeperf") or {}).get(key) or 0.0) for s in steps]
        out[key] = statistics.fmean(values) if values else None
    if totals:
        known = sum(v or 0.0 for v in out.values())
        out["other"] = max(0.0, statistics.fmean(totals) - known)
        out["total"] = statistics.fmean(totals)
    else:
        out["other"] = out["total"] = None
    return out


def window_at_clock(
    points: Sequence[report.Point], bench: str, window: int, budget: int, clock_s: float
) -> float | None:
    """Mean of the last ``window`` evaluations at or before ``clock_s`` (and the budget)."""

    values = [
        p.scores[bench]
        for p in report.series(points, bench, budget)
        if p.clock_s is not None and p.clock_s <= clock_s + 1e-6
    ]
    return statistics.fmean(values[-window:]) if len(values) >= window else None


def _eval_se(
    record: Mapping[str, Any], view: ProtocolView, bench: str, budget: int
) -> float | None:
    points = [p for p in record.get("evals", {}).get(bench, []) if int(p["updates"]) <= budget]
    window = points[-view.final_window :]
    if len(window) < view.final_window:
        return None
    return S.eval_noise_se(
        [p.get("std_over_samples") for p in window], view.benchmark(bench).samples_per_problem
    )


def seed_run(attempt: Attempt, view: ProtocolView, targets: Mapping[str, float | None]) -> SeedRun:
    record = attempt.record
    summary = report.summarize_run(record, view, targets)
    budget = summary.steps_planned
    steps = record.get("steps", [])
    last = steps[-1] if steps else {}
    n_gpus = record.get("n_gpus")
    end_clock = last.get("launch_clock_s", last.get("train_clock_s"))
    end = {
        "steps": float(last["updates"]) if last else None,
        "tokens": last.get("cum_generated_tokens"),
        "hours": None if end_clock is None else float(end_clock) / 3600,
        "gpu_hours": None if end_clock is None or not n_gpus else end_clock * n_gpus / 3600,
    }
    to_target: dict[str, dict[str, S.Censored]] = {}
    for bench in view.scored_benchmarks:
        if targets.get(bench) is None:
            continue
        hit = summary.hit.get(bench)
        to_target[bench] = {
            metric: (
                S.Censored(True, None if hit[metric] is None else float(hit[metric]))
                if hit
                else S.Censored(False, end[metric])
            )
            for metric in TTT_METRICS
        }
    completed = attempt.completed
    durations = report.steady_durations(record)
    final_step = next((s for s in steps if int(s["updates"]) == budget), None)
    return SeedRun(
        attempt=attempt,
        summary=summary,
        final={b: summary.final[b] if completed else None for b in view.benchmark_ids},
        final_se={b: _eval_se(record, view, b, budget) for b in view.benchmark_ids},
        end=end,
        to_target=to_target,
        final_clock_s=(
            None
            if final_step is None
            else float(final_step.get("launch_clock_s", final_step["train_clock_s"]))
        ),
        step_time_s=statistics.fmean(durations) if durations else None,
        breakdown=step_breakdown(record),
        correction={key: _step_mean(steps, key) for key in CORRECTION_FIELDS},
        staleness={k: summary.staleness.get(k) for k in STALENESS_FIELDS},
    )


# --------------------------------------------------------------------------- targets


def resolve_group_targets(
    view: ProtocolView,
    group_runs: Sequence[report.RunSummary],
    comparison: Mapping[str, Any] | None,
    pilot_records: Sequence[Mapping[str, Any]],
) -> tuple[dict[str, float | None], dict[str, str], str]:
    """Targets per benchmark, notes, and where they came from (``TARGET_SOURCES``)."""

    if view.frozen_targets:
        targets: dict[str, float | None] = {
            b: (float(view.frozen_targets[b]) if b in view.frozen_targets else None)
            for b in view.scored_benchmarks
        }
        return targets, {b: "frozen (protocol)" for b in targets}, "frozen_protocol"
    frozen = (comparison or {}).get("frozen_targets") or {}
    if frozen:
        targets = {b: (float(frozen[b]) if b in frozen else None) for b in view.scored_benchmarks}
        origin = (comparison or {}).get("frozen_targets_source") or {}
        note = "frozen (comparison.json"
        if origin.get("source"):
            note += f", from {origin['source']}"
            if origin.get("run_id"):
                note += f" {origin['run_id']}"
        note += ")"
        return targets, {b: note for b in targets}, "frozen_comparison"
    pilot_b0 = [r for r in pilot_records if r.get("arm") == view.baseline_arm]
    if pilot_b0:
        summaries = [report.summarize_run(r, view, {}) for r in pilot_b0]
        targets, notes = report.resolve_targets(view, summaries)
        runs = ", ".join(str(r.get("run_id")) for r in pilot_b0)
        return targets, {b: f"pilot-a B0 ({runs}): {n}" for b, n in notes.items()}, "pilot_a_b0"
    if any(r.arm == view.baseline_arm for r in group_runs):
        targets, notes = report.resolve_targets(view, group_runs)
        return (
            targets,
            {b: f"from this group's B0 (not frozen): {n}" for b, n in notes.items()},
            "group_b0",
        )
    return {b: None for b in view.scored_benchmarks}, {}, "none"


# --------------------------------------------------------------------------- paired


def _interval_dict(interval: S.Interval) -> dict[str, Any]:
    return {
        "n": interval.n,
        "mean": interval.mean,
        "ci95": None if interval.low is None else [interval.low, interval.high],
        "sd": interval.sd,
        "min": interval.minimum,
        "max": interval.maximum,
    }


def _paired_differences(
    seeds: Sequence[Any],
    arm: Mapping[Any, SeedRun],
    ref: Mapping[Any, SeedRun],
    value: Any,
    se: Any = None,
) -> dict[str, Any]:
    per_seed = []
    for seed in seeds:
        a = value(arm[seed], ref[seed]) if seed in arm and seed in ref else None
        b = value(ref[seed], ref[seed]) if seed in ref else None
        diff = None if a is None or b is None else a - b
        seed_se: float | None = None
        if se is not None and seed in arm and seed in ref:
            sa, sb = se(arm[seed]), se(ref[seed])
            seed_se = None if sa is None or sb is None else math.hypot(sa, sb)
        per_seed.append({"seed": seed, "arm": a, "ref": b, "diff": diff, "eval_se": seed_se})
    diffs = [row["diff"] for row in per_seed if row["diff"] is not None]
    noise = [row["eval_se"] for row in per_seed if row["eval_se"] is not None]
    return {
        **_interval_dict(S.t_interval(diffs)),
        "sign_flip_p": S.sign_flip_p(diffs),
        # eval-sampling SE of the mean difference: sqrt(sum se_i^2) / n
        "eval_se_mean": math.sqrt(sum(v**2 for v in noise)) / len(noise) if noise else None,
        "per_seed": per_seed,
    }


def _paired_ratio_block(pairs: Sequence[S.PairedRatio]) -> dict[str, Any]:
    summary = S.summarize_ratios(pairs)
    return {
        **_interval_dict(summary.interval),
        "n_faster": summary.n_faster,
        "n_slower": summary.n_slower,
        "n_excluded": summary.n_excluded,
        "bounds": list(summary.bounds),
        "per_seed": [
            {
                "seed": p.seed,
                "class": p.klass,
                "ratio": p.ratio,
                "bound": p.bound,
                "faster": p.faster,
            }
            for p in pairs
        ],
    }


def compare(
    view: ProtocolView,
    arm_name: str,
    ref_name: str,
    arm: Mapping[Any, SeedRun],
    ref: Mapping[Any, SeedRun],
    seeds: Sequence[Any],
    confound: float,
) -> dict[str, Any]:
    """Paired comparison of ``arm`` with ``ref`` over ``seeds`` (analysis runs only)."""

    paired = [s for s in seeds if s in arm and s in ref]
    window = view.final_window

    def at_ref_clock(bench: str) -> Any:
        def value(run: SeedRun, base: SeedRun) -> float | None:
            if run is base:
                return run.final[bench]
            if base.final_clock_s is None or run.final[bench] is None:
                return None  # native's budget clock unknown, or the arm did not complete
            return window_at_clock(
                run.summary.points, bench, window, run.summary.steps_planned, base.final_clock_s
            )

        return value

    quality = {}
    for bench in view.scored_benchmarks:
        quality[bench] = {
            "budget": _paired_differences(
                paired,
                arm,
                ref,
                lambda run, _base, b=bench: run.final[b],
                lambda run, b=bench: run.final_se[b],
            ),
            "at_ref_clock": _paired_differences(paired, arm, ref, at_ref_clock(bench)),
        }
    cost: dict[str, dict[str, Any]] = {}
    for bench in view.scored_benchmarks:
        if not all(bench in arm[s].to_target and bench in ref[s].to_target for s in paired):
            continue
        if not paired:
            continue
        cost[bench] = {
            metric: _paired_ratio_block(
                [
                    S.paired_ratio(
                        s, arm[s].to_target[bench][metric], ref[s].to_target[bench][metric]
                    )
                    for s in paired
                ]
            )
            for metric in TTT_METRICS
        }
    step_ratios = []
    for s in paired:
        mine, base = arm[s].step_time_s, ref[s].step_time_s
        if mine and base:
            step_ratios.append(mine / base)
    lag0 = _paired_differences(
        paired, arm, ref, lambda run, _base: run.staleness.get("lag0_fraction")
    )
    confounded = [
        row["seed"]
        for row in lag0["per_seed"]
        if row["diff"] is not None and abs(row["diff"]) > confound
    ]
    reached = {
        "arm": sum(1 for s in paired if (arm[s].summary.hit.get(view.primary) is not None)),
        "ref": sum(1 for s in paired if (ref[s].summary.hit.get(view.primary) is not None)),
    }
    return {
        "arm": arm_name,
        "ref": ref_name,
        "seeds": list(seeds),
        "paired_seeds": paired,
        "arm_missing_seeds": [s for s in seeds if s not in arm],
        "arm_incomplete_seeds": [s for s in paired if not arm[s].attempt.completed],
        "ref_incomplete_seeds": [s for s in paired if not ref[s].attempt.completed],
        "ref_missing_seeds": [s for s in seeds if s not in ref],
        "quality": quality,
        "cost": cost,
        "step_time_ratio": _interval_dict(S.geometric_interval(step_ratios))
        | {"per_seed": step_ratios},
        "lag0_diff": lag0,
        "staleness_confound_seeds": confounded,
        "reached": reached,
    }


# --------------------------------------------------------------------------- verdict


def verdict(
    view: ProtocolView,
    cmp: Mapping[str, Any],
    *,
    rules: Mapping[str, Any],
    confirmatory: bool,
    target_note: str | None,
    evidence: Evidence,
) -> dict[str, Any]:
    """The protocol's success criterion for one arm, with every condition and reason.

    ``evidence`` says whether the runs can be compared. An invalid comparison gives no verdict
    in either direction; missing evidence or a seed without its scores blocks ``worthwhile``.
    """

    reasons: list[str] = list(evidence.invalid)
    n_paired = len(cmp["paired_seeds"])
    required = [s for s in rules["seeds"]]
    noninferior: dict[str, bool | None] = {}
    for bench in view.scored_benchmarks:
        block = cmp["quality"][bench]["budget"]
        margin = view.margin(bench)
        gaps = set(evidence.eval_gaps.get(bench, ()))
        scores = {
            row["seed"]: row["diff"]
            for row in block["per_seed"]
            if row["diff"] is not None and row["seed"] not in gaps
        }
        needed = required if confirmatory else cmp["paired_seeds"]
        unscored = [s for s in cmp["paired_seeds"] if s not in scores]
        if unscored and margin is not None:
            reasons.append(f"{bench}: no complete evaluation for seeds {unscored}")
        if margin is None:
            reasons.append(f"{bench}: the protocol has no margin")
        if margin is None or not scores:
            noninferior[bench] = None
            continue
        if min(scores.values()) < -rules["worst_seed_factor"] * margin - 1e-12:
            noninferior[bench] = False  # one such seed fails, whatever the others give
        elif not set(needed) <= set(scores):
            noninferior[bench] = None  # the mean is over every required seed
        else:
            noninferior[bench] = bool(block["mean"] >= -margin - 1e-12)
    if evidence.stale_records:
        reasons.append(
            "run_record.json does not list every evaluation file (capture the run again; task 20: "
            f"finish-eval): {', '.join(evidence.stale_records)}"
        )
    if evidence.unreadable:
        reasons.append(f"files that cannot be read: {', '.join(evidence.unreadable)}")
    cost = cmp["cost"].get(view.primary, {}).get("hours")
    # A run with evaluation gaps may have reached the target where nobody looked.
    decidable = cost is not None and not evidence.eval_gaps.get(view.primary)
    faster: bool | None = None
    if not decidable:
        pass
    elif cost["n"] > 0:
        faster = bool(
            cost["mean"] is not None
            and cost["mean"] <= rules["max_ratio"]
            and cost["n_faster"] >= min(rules["min_faster_seeds"], n_paired)
        )
    elif cost["n_excluded"] == n_paired and n_paired:
        reasons.append("both arms censored in every seed")  # faster cannot be decided
    reaches: bool | None = None
    if decidable:
        reaches = cmp["reached"]["arm"] >= cmp["reached"]["ref"]
    conditions = {
        "non_inferior": noninferior,
        "faster": faster,
        "reaches_target": reaches,
        "consistent": evidence.consistent,
        "matched": evidence.matched,
    }

    checked = [v for v in noninferior.values() if v is not None]
    failed = []
    if any(v is False for v in checked):
        failed.append(
            "non-inferiority (" + ", ".join(b for b, v in noninferior.items() if v is False) + ")"
        )
    if faster is False:
        failed.append("faster")
    if reaches is False:
        failed.append("reaches the target in as many seeds as native")
    if cmp["arm_missing_seeds"]:
        reasons.append(f"arm has no completed run for seeds {cmp['arm_missing_seeds']}")
    if cmp["arm_incomplete_seeds"]:
        reasons.append(
            f"arm's run did not complete its budget for seeds {cmp['arm_incomplete_seeds']}"
        )
    if cmp["ref_incomplete_seeds"]:
        reasons.append(
            f"native's run did not complete its budget for seeds {cmp['ref_incomplete_seeds']}"
        )
    if cmp["ref_missing_seeds"]:
        reasons.append(f"native has no completed run for seeds {cmp['ref_missing_seeds']}")
    if target_note:
        reasons.append(target_note)
    # The protocol flags this one; it does not decide the verdict.
    confounded = cmp["staleness_confound_seeds"]
    flags = (
        [
            f"possible confounder: realized staleness differs from native's by more than "
            f"{rules['staleness_confound']:.2f} lag-0 fraction in seeds {confounded}"
        ]
        if confounded
        else []
    )
    if cost is None:
        reasons.append(f"no time-to-target for {view.primary} (no informative target)")

    if n_paired < 2 or not confirmatory:
        name = "descriptive"
        if n_paired < 2:
            reasons.insert(0, f"{n_paired} paired seed(s): per-seed values only")
        reasons += flags
        return {"verdict": name, "conditions": conditions, "failed": failed, "reasons": reasons}
    reasons += evidence.missing
    if evidence.invalid:
        name = "inconclusive"
    elif failed:
        name = "not_worthwhile"
    elif (
        reasons
        or len(checked) < len(noninferior)
        or faster is None
        or reaches is None
        or not set(required) <= set(cmp["paired_seeds"])
    ):
        name = "inconclusive"
        missing = sorted(set(required) - set(cmp["paired_seeds"]), key=str)
        if missing and not any("seeds" in r for r in reasons):
            reasons.append(f"protocol seeds {missing} not paired")
        if not reasons:
            undecided = [b for b, v in noninferior.items() if v is None]
            undecided += [n for n, v in (("faster", faster), ("target", reaches)) if v is None]
            reasons.append(f"not decided: {', '.join(undecided)}")
    else:
        name = "worthwhile"
    reasons += flags
    return {"verdict": name, "conditions": conditions, "failed": failed, "reasons": reasons}


def recommend(
    view: ProtocolView,
    arm: str,
    cmp: Mapping[str, Any] | None,
    result: Mapping[str, Any] | None,
    rules: Mapping[str, Any],
    *,
    mismatch_rate: float | None = None,
) -> dict[str, Any]:
    """Map a verdict and its statistics to a recommendation (can be neutral or negative).

    ``mismatch_rate``: the arm's mean same-version mismatch rate; for strict it decides
    whether the reproducibility note is backed by these runs.
    """

    if arm == view.baseline_arm or cmp is None or result is None:
        return {"id": "baseline", "text": RECOMMENDATIONS["baseline"], "notes": []}
    notes: list[str] = []
    cost = cmp["cost"].get(view.primary, {})
    hours, steps = cost.get("hours"), cost.get("steps")
    if (
        steps
        and hours
        and steps["mean"] is not None
        and steps["mean"] <= rules["fewer_steps_ratio"]
        and not (hours["mean"] is not None and hours["mean"] <= rules["max_ratio"])
    ):
        notes.append(
            f"Fewer steps to target (x{steps['mean']:.2f}) but not less time: fewer steps alone "
            "are not enough; step-time work (task 22) decides whether this becomes a gain."
        )
    if cmp["staleness_confound_seeds"]:
        notes.append(
            "Realized staleness differs from native by more than "
            f"{rules['staleness_confound']:.2f} lag-0 fraction in seeds "
            f"{cmp['staleness_confound_seeds']}: possible confounder."
        )
    name = result["verdict"]
    noninferior = result["conditions"]["non_inferior"]
    if name in ("inconclusive", "descriptive"):
        rec = "no_recommendation"
    elif name == "worthwhile":
        rec = "use_for_cost"
    elif any(v is False for v in noninferior.values()):
        rec = "negative_quality"
    else:
        ratio = hours["mean"] if hours else None
        ci = hours["ci95"] if hours else None
        slower_most = bool(hours) and hours["n_slower"] > len(cmp["paired_seeds"]) / 2
        neutral_max = 1.0 / rules["max_ratio"]
        if ratio is None:
            rec = "no_recommendation"
        elif ratio <= neutral_max or (ci and ci[0] <= 1.0 <= ci[1]):
            rec = "neutral"
        elif slower_most:
            rec = "negative_cost"
        else:
            rec = "neutral"
    text = RECOMMENDATIONS[rec]
    if rec == "no_recommendation" and result["reasons"]:
        text = "No recommendation: " + "; ".join(result["reasons"]) + "."
    if arm == "B1":
        gate_failed = result["conditions"]["consistent"] is False
        if mismatch_rate is None:
            notes.append(STRICT_UNMEASURED_NOTE)
        elif mismatch_rate > 0:
            notes.append(STRICT_MISMATCH_NOTE.format(rate=mismatch_rate))
        elif rec in ("neutral", "negative_cost", "no_recommendation") and not gate_failed:
            notes.append(STRICT_NOTE)
    return {"id": rec, "text": text, "notes": notes}


# --------------------------------------------------------------------------- per arm


def _censored_block(items: Sequence[S.Censored]) -> dict[str, Any]:
    reached = [i.value for i in items if i.reached and i.value is not None]
    return {
        "n": len(items),
        "n_reached": sum(1 for i in items if i.reached),
        "median": S.censored_median(items),
        "min": min(reached) if reached else None,
        "max": max(reached) if reached else None,
        "per_seed": [{"reached": i.reached, "value": i.value} for i in items],
    }


def arm_summary(view: ProtocolView, arm: str, runs: Sequence[SeedRun]) -> dict[str, Any]:
    finals = {
        b: _interval_dict(S.t_interval([v for v in (r.final[b] for r in runs) if v is not None]))
        for b in view.benchmark_ids
    }
    ttt = {
        bench: {
            metric: _censored_block([r.to_target[bench][metric] for r in runs])
            for metric in TTT_METRICS
        }
        for bench in view.scored_benchmarks
        if runs and all(bench in r.to_target for r in runs)
    }

    def mean_of(values: Iterable[float | None]) -> float | None:
        present = [v for v in values if v is not None]
        return statistics.fmean(present) if present else None

    events = [e for r in runs for e in r.summary.events]
    return {
        "arm": arm,
        "label": report.MODE_LABELS.get(arm, arm),
        "seeds": [r.seed for r in runs],
        "runs": [r.run_id for r in runs],
        "final": finals,
        "to_target": ttt,
        "step_time": _interval_dict(
            S.t_interval([r.step_time_s for r in runs if r.step_time_s is not None])
        ),
        "breakdown": {
            key: mean_of(r.breakdown.get(key) for r in runs)
            for key in [k for k, _ in BREAKDOWN] + ["other", "total"]
        },
        "staleness": {k: mean_of(r.staleness.get(k) for r in runs) for k in STALENESS_FIELDS},
        "correction": {k: mean_of(r.correction.get(k) for r in runs) for k in CORRECTION_FIELDS},
        "stability": {
            "events": len(events),
            "runs_with_events": sum(1 for r in runs if r.summary.events),
            "event_kinds": sorted({e["event"] for e in events}),
            "max_drawdown": mean_of(r.summary.drawdown for r in runs),
        },
        "startup_s": mean_of(r.summary.startup_s for r in runs),
    }


# --------------------------------------------------------------------------- build


def _order(arms: Iterable[str]) -> list[str]:
    rank = {arm: i for i, arm in enumerate(report.ARM_ORDER)}
    return sorted(arms, key=lambda a: (rank.get(a, 99), a))


def _seed_key(seed: Any) -> tuple[int, Any]:
    return (0, seed) if isinstance(seed, int) else (1, str(seed))


def build(
    attempts: Sequence[Attempt],
    view: ProtocolView,
    *,
    comparison: Mapping[str, Any] | None = None,
    pilot_records: Sequence[Mapping[str, Any]] = (),
) -> dict[str, Any]:
    assign_roles(attempts, comparison)
    rules = success_rules(view)
    analysis = [a for a in attempts if a.role == "analysis"]
    groups: dict[tuple[str, str], list[Attempt]] = defaultdict(list)
    for attempt in analysis:
        groups[(str(attempt.record.get("phase")), str(attempt.record.get("mode")))].append(attempt)
    out_groups: list[dict[str, Any]] = []
    seed_runs: list[SeedRun] = []
    for (phase, mode), members in sorted(groups.items()):
        preliminary = [report.summarize_run(a.record, view, {}) for a in members]
        targets, notes, source = resolve_group_targets(view, preliminary, comparison, pilot_records)
        runs = [seed_run(a, view, targets) for a in members]
        seed_runs.extend(runs)
        by_arm: dict[str, dict[Any, SeedRun]] = defaultdict(dict)
        for run in runs:
            by_arm[str(run.summary.arm)][run.seed] = run
        seeds = sorted({run.seed for run in runs}, key=_seed_key)
        # Seeds the comparison planned also count when a run of them is missing entirely.
        planned = (comparison or {}).get("seeds") if phase == HEADLINE_PHASE else None
        if planned:
            seeds = sorted(set(seeds) | set(planned), key=_seed_key)
        confirmatory = phase == HEADLINE_PHASE and source in CONFIRMATORY_TARGETS
        target_note = None
        if source == "group_b0":
            target_note = "targets not frozen: computed from this group's B0 (protocol deviation)"
        elif source == "none":
            target_note = "no target: no native run and no frozen targets"
        native = by_arm.get(view.baseline_arm, {})
        recorded = ((comparison or {}).get("matched") or {}).get(phase)
        arms = _order(by_arm)
        comparisons = []
        arm_rows = []
        for arm in arms:
            row = arm_summary(
                view, arm, [by_arm[arm][s] for s in sorted(by_arm[arm], key=_seed_key)]
            )
            cmp = result = None
            if arm != view.baseline_arm and native:
                cmp = compare(
                    view,
                    arm,
                    view.baseline_arm,
                    by_arm[arm],
                    native,
                    seeds,
                    rules["staleness_confound"],
                )
                if arm in CANDIDATE_ARMS or arm == CORRECTION_ARM:
                    result = verdict(
                        view,
                        cmp,
                        rules=rules,
                        confirmatory=confirmatory,
                        target_note=target_note,
                        evidence=assess(
                            view, arm, by_arm[arm], native, cmp["paired_seeds"], recorded
                        ),
                    )
                comparisons.append(cmp)
            row["vs_native"] = cmp
            row["verdict"] = result
            row["recommendation"] = recommend(
                view,
                arm,
                cmp,
                result,
                rules,
                mismatch_rate=row["correction"].get("same_version_mismatch_rate"),
            )
            row["attempts"] = {
                "failed_or_cancelled": [
                    a.run_id
                    for a in attempts
                    if a.record.get("arm") == arm
                    and a.record.get("phase") == phase
                    and a.record.get("mode") == mode
                    and a.role in ("superseded", "unusable")
                ]
            }
            arm_rows.append(row)
        vs_correction = []
        corrected = by_arm.get(CORRECTION_ARM)
        if corrected:
            for arm in arms:
                if arm in CANDIDATE_ARMS:
                    vs_correction.append(
                        compare(
                            view,
                            arm,
                            CORRECTION_ARM,
                            by_arm[arm],
                            corrected,
                            seeds,
                            rules["staleness_confound"],
                        )
                    )
        out_groups.append(
            {
                "phase": phase,
                "mode": mode,
                "seeds": seeds,
                "targets": targets,
                "target_notes": notes,
                "target_source": source,
                "confirmatory": confirmatory,
                "arms": arm_rows,
                "vs_correction": vs_correction,
            }
        )
    headline: dict[str, Any] | None = next(
        (g for g in out_groups if g["phase"] == HEADLINE_PHASE), None
    )
    if headline is None and out_groups:
        # Most seeds, then async (the protocol's main mode), then most arms.
        headline = max(
            out_groups,
            key=lambda g: (len(g["seeds"]), g["mode"] == "async", len(g["arms"])),
        )
    return {
        "schema": SCHEMA,
        "protocol": view.label,
        "protocol_source": view.source,
        "clock": view.clock,
        "rules": rules,
        "comparison": {k: v for k, v in (comparison or {}).items() if k not in ("runs", "matched")}
        or None,
        "inferred_layout": comparison is None,
        "headline": None if headline is None else [headline["phase"], headline["mode"]],
        "groups": out_groups,
        "attempts": [
            {
                "run_id": a.run_id,
                "arm": a.record.get("arm"),
                "phase": a.record.get("phase"),
                "mode": a.record.get("mode"),
                "seed": a.record.get("seed"),
                "attempt": a.attempt,
                "rerun_of": a.rerun_of,
                "status": a.record.get("status"),
                "stop_note": a.record.get("stop_note"),
                "steps": f"{a.record.get('steps_completed')}/{a.record.get('steps_planned')}",
                "role": a.role,
                "reason": a.reason,
            }
            for a in sorted(attempts, key=lambda a: a.run_id)
        ],
        "_seed_runs": seed_runs,
        "_attempts": list(attempts),
    }


def write(
    built: Mapping[str, Any],
    view: ProtocolView,
    out: Path,
    *,
    figures: bool,
    redact_patterns: Sequence[str] = (),
    code_revision: str | None = None,
) -> None:
    from rl_engine.integrations.orchestrators.areal.experiments.outcome import (
        cost_quality_render as R,
    )
    from rl_engine.integrations.orchestrators.areal.experiments.outcome import publication_manifest

    out.mkdir(parents=True, exist_ok=True)
    payload = {k: v for k, v in built.items() if not k.startswith("_")}
    (out / "cost_quality.json").write_text(
        json.dumps(R.jsonable(payload), indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (out / "REPORT.md").write_text(R.render_markdown(built, view) + "\n", encoding="utf-8")
    (out / "issue872-summary-table.md").write_text(R.issue_table(built, view), encoding="utf-8")
    R.write_csv(out / "per_seed.csv", R.per_seed_rows(built, view))
    R.write_csv(out / "paired.csv", R.paired_rows(built))
    R.write_csv(out / "summary_table.csv", R.summary_rows(built, view))
    R.write_csv(out / "attempts.csv", built["attempts"])
    # The task 17 report over every attempt (failed and excluded ones included).
    records = [a.record for a in built["_attempts"]]
    if records:
        per_run = report.build_report(records, view)
        report.write_report(per_run, view, out / "per_run", figures=figures)
    manifest = publication_manifest.build_manifest(
        built["_attempts"], view, redact_patterns=redact_patterns, code_revision=code_revision
    )
    publication_manifest.write_manifest(manifest, out)
    if figures:
        from rl_engine.integrations.orchestrators.areal.experiments.outcome import (
            cost_quality_figures,
        )

        cost_quality_figures.write_figures(built, view, out / "figures")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--runs", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--pilot-runs", type=Path, nargs="*", default=[])
    parser.add_argument(
        "--comparison", type=Path, help="default: <first --runs dir>/comparison.json"
    )
    parser.add_argument("--protocol", type=Path)
    parser.add_argument("--redact-pattern", action="append", default=[])
    parser.add_argument("--code-revision", help="RL-Kernel commit of this report's code")
    parser.add_argument("--no-figures", action="store_true")
    args = parser.parse_args(argv)
    view = load_view(args.protocol)
    comparison_path = args.comparison
    if comparison_path is None and args.runs[0].is_dir():
        comparison_path = args.runs[0] / "comparison.json"
    comparison = load_comparison(comparison_path)
    attempts = [load_attempt(path) for path in find_records(args.runs)]
    pilots = [load_attempt(path).record for path in find_records(args.pilot_runs)]
    built = build(attempts, view, comparison=comparison, pilot_records=pilots)
    write(
        built,
        view,
        args.out,
        figures=not args.no_figures,
        redact_patterns=args.redact_pattern,
        code_revision=args.code_revision,
    )
    from rl_engine.integrations.orchestrators.areal.experiments.outcome import cost_quality_render

    print(cost_quality_render.issue_table(built, view))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
