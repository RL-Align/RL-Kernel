# SPDX-License-Identifier: Apache-2.0
"""Synthetic full-comparison run directories for the task 21 report (CPU, no GPU).

Each run is written the way task 20 writes it (``run_spec.json``, ``revisions.json``,
``launch/{run.json,stats.jsonl,config.yaml}``, ``eval/<bench>/step_NNNNN.json``) and then
captured with the task 17 ``capture`` step, so the report reads real ``run_record.json`` files.

Held-out curves are ``s0 + gain * (1 - exp(-updates / tau))`` plus a small deterministic
per-seed wiggle. ``write_example`` builds the mixed example of the PR (all values synthetic).

    python tests/integrations/orchestrators/areal/outcome/synthetic_comparison.py <root>
"""

from __future__ import annotations

import json
import math
import sys
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from rl_engine.integrations.orchestrators.areal.experiments.outcome import capture

BENCHES = {"math500": 4, "aime2024": 32, "gsm8k": 1}
PROBLEMS = {"math500": 500, "aime2024": 30, "gsm8k": 1319}
CADENCE = 10
STARTUP_S = 300.0
SAVE_S = 20.0  # checkpoint save at every evaluation step; excluded from the clock


@dataclass(frozen=True)
class Arm:
    """Shape of one synthetic run."""

    arm: str
    seed: int = 1
    phase: str = "full_async"
    mode: str = "async"
    steps: int = 300
    tau: float = 60.0  # updates to 63 % of the gain
    gain: float = 0.31  # math500 gain over s0 at convergence
    s0: float = 0.42
    aime_s0: float = 0.025
    aime_gain: float = 0.22
    step_s: float = 60.0
    lag0: float = 0.10
    mismatch: float = 0.64
    wiggle: float = 0.004
    stop_at: int | None = None  # last completed update of a run that ended early
    status: str = "completed"  # completed | failed | cancelled
    attempt: int = 1
    rerun_of: str | None = None
    stop_note: str | None = None
    deviations: Mapping[str, Any] = field(default_factory=dict)
    config_extra: str = ""
    rl_kernel_commit: str = "0" * 40
    eval_std: float = 0.012
    temperature: float = 1.0
    gate: str | None = "auto"  # consistency.json verdict; "auto": the gate's own rule
    retained: bool = False  # the owner keeps a run that failed a check
    run_suffix: str = "r"  # "a" = task 20's queue naming

    @property
    def run_id(self) -> str:
        base = f"{self.phase}-{self.arm}-s{self.seed}"
        return base if self.attempt == 1 else f"{base}-{self.run_suffix}{self.attempt}"


def _score(a: Arm, bench: str, updates: int) -> float:
    if bench == "gsm8k":
        s0, gain = 0.80, 0.14
    elif bench == "aime2024":
        s0, gain = a.aime_s0, a.aime_gain
    else:
        s0, gain = a.s0, a.gain
    wiggle = a.wiggle * math.sin(0.7 * updates + 1.3 * a.seed) if updates else 0.0
    return min(1.0, max(0.0, s0 + gain * (1 - math.exp(-updates / a.tau)) + wiggle))


def _stats_rows(a: Arm) -> list[dict[str, Any]]:
    last = a.stop_at if a.stop_at is not None else a.steps
    rows = []
    started = 1000.0
    wall = started + STARTUP_S
    rollout = 0.55 * a.step_s
    train = 0.25 * a.step_s
    recompute = 0.10 * a.step_s
    update = 0.05 * a.step_s
    for g in range(last):
        updates = g + 1
        save = SAVE_S if updates % CADENCE == 0 else 0.0
        duration = a.step_s + save
        wall += duration
        tokens = 256 * 1500.0
        correct = 128 + int(80 * (1 - math.exp(-updates / a.tau)))
        stats = {
            "timeperf/rollout": rollout,
            "timeperf/recompute_logp": recompute,
            "timeperf/train_step": train,
            "timeperf/update_weights": update,
            "timeperf/save": save,
            "ppo_actor/update/version_stats/n_valid_generated_tokens": tokens,
            "ppo_actor/task_reward/avg": -1 + 2 * correct / 256,
            "ppo_actor/correct_n_seqs": correct,
            "ppo_actor/incorrect_n_seqs": 256 - correct,
            "ppo_actor/update/entropy/avg": 0.6,
            "ppo_actor/update/grad_norm": 0.2,
            "ppo_actor/update/clip_ratio/avg": 0.001,
            "ppo_actor/train_infer/logp_abs_diff/avg": 0.02 if a.mismatch else 0.0,
            "ppo_actor/update/version_stats/age_0_fraction": a.lag0,
            "ppo_actor/update/version_stats/age_1_fraction": 1 - a.lag0,
            "compute_logp/consistency/n_same_version_tokens": 1e5,
            "compute_logp/consistency/same_version_mismatch_tokens": 1e5 * a.mismatch,
            "compute_logp/consistency/same_version_importance_ratio_abs_dev/avg": 0.01 * a.mismatch,
            "compute_logp/consistency/stale_importance_ratio_abs_dev/avg": 0.03,
        }
        if a.arm == "B0+":
            stats["ppo_actor/update/behave_filtered_ratio/avg"] = 0.003
        row: dict[str, Any] = {"global_step": g, "index": 0, "wall_time": wall, "stats": stats}
        if g == 0:
            row["trainer_started"] = started
            row["wall_time"] = started + STARTUP_S + rollout + train + recompute + update + save
            wall = row["wall_time"]
        rows.append(row)
    return rows


def write_run(root: Path, a: Arm) -> Path:
    run_dir = root / a.run_id
    (run_dir / "launch").mkdir(parents=True, exist_ok=True)
    last = a.stop_at if a.stop_at is not None else a.steps
    spec = {
        "run_id": a.run_id,
        "arm": a.arm,
        "mode": a.mode,
        "phase": a.phase,
        "seed": a.seed,
        "steps": a.steps,
        "n_nodes": 2,
        "n_gpus_per_node": 4,
        "train_tp": 4,
        "rollout_tp": 4,
        "max_offpolicyness": 0 if a.mode == "sync" else 1,
        "temperature": a.temperature,
        "top_p": 1.0,
        "max_new_tokens": 8192,
        "n_samples": 8,
        "batch_size": 32,
        "protocol_id": "areal-dense-v0",
        "protocol": "areal-dense-v0 0.1.0 (proposal)",
        "attempt": a.attempt,
        "deviations_from_protocol": dict(a.deviations),
    }
    if a.rerun_of:
        spec["rerun_of"] = a.rerun_of
    (run_dir / "run_spec.json").write_text(json.dumps(spec, indent=2))
    revisions = {
        "schema": "rlkernel.areal.outcome.revisions.v1",
        "rl_kernel": {"git": {"commit": a.rl_kernel_commit}, "c_ext": {"sha256_16": "1" * 16}},
        "areal": {"commit": "a" * 40},
        "packages": {"areal": "2.1.1", "vllm": "0.19.1", "torch": "2.10.0"},
        "model": {"config_sha256_16": "3bd01d7ad7a2e203"},
        "gpus": {"models": ["NVIDIA H100"]},
    }
    (run_dir / "revisions.json").write_text(json.dumps(revisions, indent=2))
    (run_dir / "launch" / "config.yaml").write_text(
        f"experiment_name: {a.run_id}\nseed: {a.seed}\n{a.config_extra}"
    )
    gate = a.gate
    if gate == "auto":
        gate = ("FAIL" if a.mismatch else "PASS") if a.arm == "B1" else "OBSERVED"
    if gate is not None:
        (run_dir / "consistency.json").write_text(json.dumps({"verdict": gate}))
    with (run_dir / "launch" / "stats.jsonl").open("w") as handle:
        for row in _stats_rows(a):
            handle.write(json.dumps(row) + "\n")
    if a.status == "cancelled":
        run = {"status": "running"}
        (run_dir / "STOP.txt").write_text((a.stop_note or "stopped by hand") + "\n")
    elif a.status == "failed":
        run = {"status": "failed", "returncode": 1, "elapsed_seconds": last * a.step_s}
    else:
        run = {"status": "completed", "returncode": 0, "elapsed_seconds": last * a.step_s}
    (run_dir / "launch" / "run.json").write_text(json.dumps(run))
    for bench, k in BENCHES.items():
        out = run_dir / "eval" / bench
        out.mkdir(parents=True, exist_ok=True)
        for updates in range(0, last + 1, CADENCE):
            payload = {
                "updates": updates,
                "score": _score(a, bench, updates),
                "score_strict": _score(a, bench, updates) - 0.03,
                "std_over_samples": a.eval_std if k > 1 else 0.0,
                "mean_response_tokens": 1400.0,
                "truncation_rate": 0.002,
                "samples": k * PROBLEMS[bench],
                "protocol": spec["protocol"],
                "grader_sha256": "3d69b1df",
            }
            (out / f"step_{updates:05d}.json").write_text(json.dumps(payload))
    record = capture.capture(run_dir)
    capture.write_record(run_dir, record)
    return run_dir


def matched_block(runs: list[Arm]) -> dict[str, Any]:
    """Task 20's ``matched`` block: every arm against its seed's B0, every B0 against seed 1's."""

    def result(reference: Arm, candidate: Arm) -> dict[str, Any]:
        return {
            "reference": reference.run_id,
            "candidate": candidate.run_id,
            "matched": True,
            "mismatched_controls": [],
        }

    last = {(a.phase, a.seed, a.arm): a for a in runs if not a.deviations}
    out: dict[str, Any] = {}
    for (phase, seed, arm), run in last.items():
        block = out.setdefault(phase, {"per_seed": {}, "cross_seed_native": {}})
        native = last.get((phase, seed, "B0"))
        if native is None:
            continue
        entry = block["per_seed"].setdefault(str(seed), {"native": native.run_id, "arms": {}})
        if arm != "B0":
            entry["arms"][arm] = result(native, run)
        elif (first := last.get((phase, 1, "B0"))) is not None and seed != 1:
            block["cross_seed_native"][str(seed)] = result(first, run)
    return out


def write_comparison(root: Path, runs: list[Arm], **extra: Any) -> Path:
    data = {
        "schema": "rlkernel.areal.outcome.comparison.v1",
        "protocol_id": "areal-dense-v0",
        "protocol_version": "0.1.0",
        "frozen_targets": {"math500": 0.66, "aime2024": 0.19},
        "selected_arms": ["B1", "B2"],
        "selected_by": "confirm_arm (synthetic)",
        "seeds": [1, 2, 3],
        "steps": {"full_async": 300, "full_sync_control": 150},
        "eval_engine": {"vllm": "0.19.1", "hardware": "H100"},
        "matched": matched_block(runs),
        "runs": [
            {
                "run_id": a.run_id,
                "phase": a.phase,
                "arm": a.arm,
                "seed": a.seed,
                "attempt": a.attempt,
                "role": "rerun" if a.attempt > 1 else "primary",
                "retained": a.retained,
            }
            for a in runs
        ],
        **extra,
    }
    path = root / "comparison.json"
    path.write_text(json.dumps(data, indent=2))
    return path


def seed_tau(tau: float, seed: int) -> float:
    return tau * (1 + 0.06 * (seed - 2))


def example_arms() -> list[Arm]:
    """Mixed synthetic example: a worthwhile relaxed arm, a slower strict arm, a censored and
    lower B0+ seed, a failed and a cancelled attempt with reruns, and a sync control."""

    arms: list[Arm] = []
    for seed in (1, 2, 3):
        arms.append(Arm("B0", seed, tau=seed_tau(60, seed)))
        b0p = Arm("B0+", seed, tau=seed_tau(62, seed), step_s=60.6)
        if seed == 2:
            b0p = replace(b0p, gain=0.235)  # never confirms the target: censored
        arms.append(b0p)
        strict = Arm("B1", seed, tau=seed_tau(50, seed), step_s=76.2, lag0=0.24, mismatch=0.0)
        if seed == 3:
            arms.append(replace(strict, stop_at=140, status="failed"))
            strict = replace(strict, attempt=2, rerun_of=strict.run_id)
        arms.append(strict)
        relaxed = Arm("B2", seed, tau=seed_tau(48, seed), step_s=63.0, lag0=0.12, mismatch=0.05)
        if seed == 1:
            arms.append(
                replace(
                    relaxed,
                    stop_at=60,
                    status="cancelled",
                    stop_note="stopped by hand: maintenance window",
                )
            )
            relaxed = replace(relaxed, attempt=2, rerun_of=relaxed.run_id)
        arms.append(relaxed)
    for arm, tau, step_s in (("B0", 60, 80.0), ("B1", 50, 95.0), ("B2", 48, 84.0)):
        arms.append(
            Arm(
                arm,
                1,
                phase="full_sync_control",
                mode="sync",
                steps=150,
                tau=tau,
                step_s=step_s,
                lag0=1.0,
                mismatch=0.0 if arm == "B1" else 0.6,
            )
        )
    return arms


def write_example(root: Path) -> Path:
    arms = example_arms()
    for a in arms:
        write_run(root, a)
    write_comparison(root, arms)
    return root


if __name__ == "__main__":
    print(write_example(Path(sys.argv[1])))
