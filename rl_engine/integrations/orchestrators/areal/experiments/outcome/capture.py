# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Collect one run's artefacts into ``run_record.json``, the input of every report.

Inputs (all optional except the stats): ``run_spec.json``, ``revisions.json``,
``launch/run.json``, ``launch/stats.jsonl`` (the per-step AReaL stats teed by the
launcher) and ``eval/<set>/step_*.json``. A failed, timed-out or short run is captured
too, with its status, so it stays in the report. ``STOP.txt`` is an operator's note that the
run was stopped by hand: its first line is kept as ``stop_note``, and a run whose ``run.json``
was never finalised (still ``running``) is captured as ``cancelled``.

Clocks (seconds), per update ``n`` (``n = global_step + 1``):

- ``train_clock``: sum of step durations up to ``n`` minus checkpoint save, evaluation
  and recovery-checkpoint time. A step's duration is the time between two stats commits;
  the first step's duration is the sum of its ``timeperf/*`` phases, so start-up (model
  load, vLLM start, CUDA graph capture) is not in it.
- ``launch_clock``: ``train_clock`` plus start-up, i.e. from the trainer's start.

Generated tokens per step come from AReaL's ``version_stats/n_valid_generated_tokens``,
falling back to ``ppo_actor/n_valid_tokens``.
"""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

SCHEMA = "rlkernel.areal.outcome.run_record.v1"
STEP_PHASES = (
    "timeperf/rollout",
    "timeperf/recompute_logp",
    "timeperf/compute_advantage",
    "timeperf/train_step",
    "timeperf/update_weights",
    "timeperf/clear_batches",
    "timeperf/save",
    "timeperf/eval",
    "timeperf/checkpoint_for_recover",
)
EXCLUDED_PHASES = ("timeperf/save", "timeperf/eval", "timeperf/checkpoint_for_recover")
TOKEN_KEYS = (
    "ppo_actor/update/version_stats/n_valid_generated_tokens",
    "ppo_actor/n_valid_tokens",
)
REWARD_KEYS = ("ppo_actor/task_reward/avg", "rollout/reward")
# Per-step training metrics kept in the record (missing keys are left out).
KEPT_METRICS = {
    "reward": "ppo_actor/task_reward/avg",
    "correct_seqs": "ppo_actor/correct_n_seqs",
    "incorrect_seqs": "ppo_actor/incorrect_n_seqs",
    "actor_loss": "ppo_actor/update/actor_loss/avg",
    "n_seqs": "ppo_actor/n_seqs",
    "seq_len": "ppo_actor/seq_len/avg",
    "no_eos_ratio": "ppo_actor/no_eos_ratios/avg",
    "entropy": "ppo_actor/update/entropy/avg",
    "grad_norm": "ppo_actor/update/grad_norm",
    "clip_ratio": "ppo_actor/update/clip_ratio/avg",
    "importance_weight_max": "ppo_actor/update/importance_weight/max",
    "behave_imp_weight_avg": "ppo_actor/update/behave_imp_weight/avg",
    "behave_filtered_ratio": "ppo_actor/update/behave_filtered_ratio/avg",
    "stale_token_fraction": "ppo_actor/update/version_stats/stale_token_fraction",
    "staleness_avg": "ppo_actor/update/version_stats/sample_staleness_theta_avg",
    "train_infer_logp_abs_diff": "ppo_actor/train_infer/logp_abs_diff/avg",
    "train_infer_kl_k3": "ppo_actor/train_infer/kl_k3",
    "train_infer_ratio_outside_2": "ppo_actor/train_infer/ratio_outside_2",
    "same_version_tokens": "compute_logp/consistency/n_same_version_tokens",
    "same_version_mismatch": "compute_logp/consistency/same_version_mismatch_tokens",
    "stale_tokens": "compute_logp/consistency/n_stale_tokens",
    "stale_mismatch": "compute_logp/consistency/stale_mismatch_tokens",
    # Task 13 (AReaL#3 log_rollout_train_consistency_stats): importance-ratio deviations on
    # disjoint token sets, reported side by side (never subtracted in the reports).
    "same_version_ratio_abs_dev": (
        "compute_logp/consistency/same_version_importance_ratio_abs_dev/avg"
    ),
    "same_version_ratio_abs_dev_max": (
        "compute_logp/consistency/same_version_importance_ratio_abs_dev/max"
    ),
    "stale_ratio_abs_dev": "compute_logp/consistency/stale_importance_ratio_abs_dev/avg",
    "stale_ratio_abs_dev_max": "compute_logp/consistency/stale_importance_ratio_abs_dev/max",
}


AGE_KEY = "ppo_actor/update/version_stats/age_{}_fraction"
AGE_GT_KEY = "ppo_actor/update/version_stats/age_gt_16_fraction"
MAX_AGE = 16


def age_fractions(stats: Mapping[str, Any]) -> list[float] | None:
    """Token fractions by policy lag 0..16 and >16 (AReaL version_stats), or None."""

    values = [_number(stats.get(AGE_KEY.format(k))) for k in range(MAX_AGE + 1)]
    values.append(_number(stats.get(AGE_GT_KEY)))
    if all(v is None for v in values):
        return None
    return [v or 0.0 for v in values]


def realized_staleness(steps: list[dict[str, Any]]) -> dict[str, float | None]:
    """Protocol controls.realized_staleness, token-weighted over the run."""

    total = [0.0] * (MAX_AGE + 2)
    weight = 0.0
    for step in steps:
        fractions = step.get("age_fractions")
        if not fractions:
            continue
        tokens = float(step.get("generated_tokens") or 1.0)
        weight += tokens
        for k, value in enumerate(fractions):
            total[k] += value * tokens
    if weight == 0:
        keys = ("lag0_fraction", "lag1_fraction", "lag2plus_fraction", "mean_lag", "max_lag")
        return {key: None for key in keys}
    mix = [value / weight for value in total]
    present = [k for k, value in enumerate(mix) if value > 0]
    return {
        "lag0_fraction": mix[0],
        "lag1_fraction": mix[1],
        "lag2plus_fraction": sum(mix[2:]),
        # >16 counts as 17 (a lower bound)
        "mean_lag": sum(k * value for k, value in enumerate(mix)),
        "max_lag": float(max(present)) if present else 0.0,
    }


def _number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    value = float(value)
    return value if math.isfinite(value) else None


def _nonfinite(value: Any) -> bool:
    if isinstance(value, float):
        return not math.isfinite(value)
    return isinstance(value, str) and value.strip().lower() in ("nan", "inf", "-inf")


def read_stats(path: Path) -> list[dict[str, Any]]:
    """Stats rows, one per update (index 0 of each commit; the last commit wins)."""

    rows: dict[int, dict[str, Any]] = {}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue  # a run killed mid-write leaves a partial last line
            if row.get("index", 0) != 0 or "global_step" not in row:
                continue
            rows[int(row["global_step"])] = row
    return [rows[key] for key in sorted(rows)]


def _first(stats: Mapping[str, Any], keys: Iterable[str]) -> float | None:
    for key in keys:
        value = _number(stats.get(key))
        if value is not None:
            return value
    return None


def step_records(rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], float | None]:
    """Per-update records with clocks; also returns the start-up seconds."""

    records: list[dict[str, Any]] = []
    train_clock = 0.0
    tokens_total = 0.0
    startup: float | None = None
    previous_wall: float | None = None
    for position, row in enumerate(rows):
        stats = row.get("stats", {})
        phases = {key: _number(stats.get(key)) or 0.0 for key in STEP_PHASES}
        wall = _number(row.get("wall_time"))
        if position == 0 or previous_wall is None or wall is None:
            duration = sum(phases.values())
            started = _number(row.get("trainer_started"))
            if position == 0 and wall is not None and started is not None:
                startup = max(0.0, wall - started - duration)
        else:
            duration = wall - previous_wall
        previous_wall = wall
        excluded = sum(phases[key] for key in EXCLUDED_PHASES)
        train_clock += max(0.0, duration - excluded)
        tokens = _first(stats, TOKEN_KEYS) or 0.0
        tokens_total += tokens
        record: dict[str, Any] = {
            "updates": int(row["global_step"]) + 1,
            "global_step": int(row["global_step"]),
            "duration_s": duration,
            "excluded_s": excluded,
            "train_clock_s": train_clock,
            "generated_tokens": tokens,
            "cum_generated_tokens": tokens_total,
            "timeperf": {key.split("/", 1)[1]: value for key, value in phases.items()},
        }
        for name, key in KEPT_METRICS.items():
            raw = stats.get(key)
            value = _number(raw)
            if value is not None:
                record[name] = value
            elif _nonfinite(raw):
                # The stats tee writes NaN/inf as strings; keep the fact, not the value.
                record[f"{name}_nonfinite"] = True
        fractions = age_fractions(stats)
        if fractions is not None:
            record["age_fractions"] = fractions
        if "correct_seqs" in record and "incorrect_seqs" in record:
            seqs = record["correct_seqs"] + record["incorrect_seqs"]
            if seqs > 0:
                record["train_accuracy"] = record["correct_seqs"] / seqs
        if record.get("same_version_tokens"):
            record["same_version_mismatch_rate"] = (
                record.get("same_version_mismatch", 0.0) / record["same_version_tokens"]
            )
        if "reward" not in record:
            reward = _first(stats, REWARD_KEYS)
            if reward is not None:
                record["reward"] = reward
        records.append(record)
    for record in records:
        record["launch_clock_s"] = record["train_clock_s"] + (startup or 0.0)
    return records, startup


# Protocol reporting.per_eval plus provenance; per-problem detail stays in the eval files.
EVAL_FIELDS = (
    "score_strict", "std_over_samples", "mean_response_tokens", "truncation_rate", "n_problems",
    "samples", "role", "protocol", "grader", "grader_also_report", "equivalence", "grader_sha256",
)  # fmt: skip


def read_evals(eval_dir: Path) -> dict[str, list[dict[str, Any]]]:
    evals: dict[str, list[dict[str, Any]]] = {}
    if not eval_dir.is_dir():
        return evals
    for set_dir in sorted(p for p in eval_dir.iterdir() if p.is_dir()):
        points = []
        for path in sorted(set_dir.glob("step_*.json")):
            payload = json.loads(path.read_text(encoding="utf-8"))
            point = {"updates": int(payload["updates"]), "score": float(payload["score"])}
            for key in EVAL_FIELDS:
                if key in payload:
                    point[key] = payload[key]
            points.append(point)
        evals[set_dir.name] = sorted(points, key=lambda p: p["updates"])
    return evals


def run_status(
    run: Mapping[str, Any] | None, steps_completed: int, steps_planned: int, stopped: bool = False
) -> str:
    """completed | failed | timeout | incomplete | cancelled | running | unknown.

    ``stopped``: an operator stopped the run by hand (``STOP.txt``). A launcher killed with
    the run never writes its final status, so ``running`` then means ``cancelled``.
    """

    if run is None:
        return "unknown" if steps_completed < steps_planned else "completed"
    status = run.get("status")
    if status == "timeout" or run.get("returncode") == "timeout":
        return "timeout"
    if status == "running" and stopped:
        return "cancelled"
    if status in ("running", "dry_run"):
        return str(status)
    returncode = run.get("returncode")
    if returncode not in (0, None):
        return "failed"
    # A zero exit with missing steps is not a success (AReaL can exit 0 after a worker died).
    return "completed" if steps_completed >= steps_planned else "incomplete"


def capture(
    run_dir: Path,
    *,
    stats_path: Path | None = None,
    run_json: Path | None = None,
    spec: Mapping[str, Any] | None = None,
    steps_planned: int | None = None,
) -> dict[str, Any]:
    stats_path = stats_path or run_dir / "launch" / "stats.jsonl"
    run_json = run_json or run_dir / "launch" / "run.json"
    if spec is None and (run_dir / "run_spec.json").is_file():
        spec = json.loads((run_dir / "run_spec.json").read_text(encoding="utf-8"))
    spec = dict(spec or {})
    run = json.loads(run_json.read_text(encoding="utf-8")) if run_json.is_file() else None
    rows = read_stats(stats_path) if stats_path.is_file() else []
    steps, startup = step_records(rows)
    planned = int(steps_planned or spec.get("steps") or len(steps))
    completed = steps[-1]["updates"] if steps else 0
    n_gpus = spec.get("n_gpus")
    if n_gpus is None and spec.get("n_nodes") and spec.get("n_gpus_per_node"):
        n_gpus = int(spec["n_nodes"]) * int(spec["n_gpus_per_node"])
    revisions = run_dir / "revisions.json"
    stop = run_dir / "STOP.txt"
    stop_lines = stop.read_text(encoding="utf-8").splitlines() if stop.is_file() else []
    record = {
        "schema": SCHEMA,
        "run_id": spec.get("run_id", run_dir.name),
        "arm": spec.get("arm"),
        "mode": spec.get("mode"),
        "seed": spec.get("seed"),
        "protocol_id": spec.get("protocol_id"),
        "baseline_id": spec.get("baseline_id"),
        "n_gpus": n_gpus,
        "layout": {
            key: spec.get(key)
            for key in ("n_nodes", "n_gpus_per_node", "train_tp", "train_cp", "rollout_tp",
                        "rollout_dp", "vllm_execution", "max_offpolicyness")
        },  # fmt: skip
        "status": run_status(run, completed, planned, stopped=stop.is_file()),
        "stop_note": (stop_lines[0].strip() if stop_lines else "") if stop.is_file() else None,
        "returncode": None if run is None else run.get("returncode"),
        "steps_planned": planned,
        "steps_completed": completed,
        "startup_s": startup,
        "elapsed_s": None if run is None else run.get("elapsed_seconds"),
        "steps": steps,
        "realized_staleness": realized_staleness(steps),
        "deviations_from_protocol": spec.get("deviations_from_protocol") or {},
        "phase": spec.get("phase"),
        "protocol": spec.get("protocol"),
        "evals": read_evals(run_dir / "eval"),
        "revisions": (
            json.loads(revisions.read_text(encoding="utf-8")) if revisions.is_file() else None
        ),
    }
    return record


def write_record(run_dir: Path, record: Mapping[str, Any]) -> Path:
    path = run_dir / "run_record.json"
    path.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--stats", type=Path, help="default: <run_dir>/launch/stats.jsonl")
    parser.add_argument("--run-json", type=Path, help="default: <run_dir>/launch/run.json")
    parser.add_argument("--spec", type=Path, help="default: <run_dir>/run_spec.json")
    parser.add_argument("--steps", type=int, help="planned steps when there is no spec")
    args = parser.parse_args(argv)
    spec = json.loads(args.spec.read_text()) if args.spec else None
    record = capture(
        args.run_dir,
        stats_path=args.stats,
        run_json=args.run_json,
        spec=spec,
        steps_planned=args.steps,
    )
    path = write_record(args.run_dir, record)
    evals = {name: len(points) for name, points in record["evals"].items()}
    print(
        f"[capture] {record['run_id']}: status={record['status']} "
        f"steps={record['steps_completed']}/{record['steps_planned']} evals={evals} -> {path}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
