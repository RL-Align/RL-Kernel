# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Thin launch interface between the outcome experiments and an AReaL launcher.

The experiments need three things from a launcher: the AReaL config for one arm, the
environment of the controller and workers, and the command that starts training with
per-step stats teed to ``stats.jsonl``. ``Launcher.plan`` returns them; ``execute`` runs
the plan and writes ``run.json``.

``PrototypeLauncher`` delegates to the launch wrapper of the AReaL prototype
(``rl_engine.integrations.orchestrators.areal.launch`` / ``run_trainer`` / ``worker``,
branch ``perf/areal-training-overhead-round1``), which ran pilot a. ``AdapterLauncher``
(``adapter_launcher``) runs every arm, relaxed included, through the AReaL adapter that has
replaced the prototype at that path. A tree has one or the other, so both are imported lazily.
"""

from __future__ import annotations

import copy
import importlib
import json
import os
import subprocess
import sys
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from types import ModuleType
from typing import Any, Protocol

from rl_engine.integrations.orchestrators.areal.experiments.outcome.arms import Arm, ArmUnavailable
from rl_engine.integrations.orchestrators.areal.experiments.outcome.spec import RunSpec

PROTOTYPE_LAUNCH_MODULE = "rl_engine.integrations.orchestrators.areal.launch"
# The prototype's API. Task 4's adapter (RL-Align/RL-Kernel#904) adds a different module at
# the same path; it is detected here instead of failing later with an AttributeError.
PROTOTYPE_API = ("read_vocabulary", "ExperimentSpec", "arm_environment", "build_config",
                 "scrubbed_environment")  # fmt: skip
PROTOTYPE_TRAINER_MODULE = "rl_engine.integrations.orchestrators.areal.run_trainer"
# The training script: RLVRWorkflow with the pinned grader and plain-text prompts.
TRAIN_SCRIPT = Path(__file__).with_name("train_dapo.py")
# AReaL's Megatron GRPO example config, the base every arm's config is edited from.
EXAMPLE_CONFIG = "examples/math/gsm8k_grpo_megatron.yaml"
STATS_FILE = "stats.jsonl"
RUN_FILE = "run.json"
CONFIG_FILE = "config.yaml"


@dataclass
class LaunchPlan:
    launcher: str
    arm_dir: Path
    config: dict[str, Any]
    env: dict[str, str]
    arm_env: dict[str, str]
    command: list[str]
    cwd: Path
    trial_name: str
    checkpoint_root: Path
    notes: list[str] = field(default_factory=list)
    selection: dict[str, Any] | None = None  # relaxed arms: the preset_selection.json record

    @property
    def stats_path(self) -> Path:
        return self.arm_dir / STATS_FILE


class Launcher(Protocol):
    name: str

    def unsupported_reason(self, arm: Arm) -> str | None: ...

    def plan(
        self,
        spec: RunSpec,
        arm: Arm,
        run_dir: Path,
        *,
        areal_root: Path,
        base_config: Mapping[str, Any],
    ) -> LaunchPlan: ...


def set_dotted(node: dict[str, Any], dotted: str, value: Any) -> None:
    keys = dotted.split(".")
    for key in keys[:-1]:
        child = node.get(key)
        if not isinstance(child, dict):
            child = {}
            node[key] = child
        node = child
    node[keys[-1]] = copy.deepcopy(value)


def outcome_settings(spec: RunSpec, arm: Arm, *, arm_dir: Path) -> dict[str, Any]:
    """AReaL config keys every launcher sets for an outcome run (beyond the layout).

    ``spec.config_overrides`` (the protocol's ``arm_overrides`` for this arm, phase and seed)
    is applied last, so the protocol decides every training setting it names.
    """

    settings: dict[str, Any] = {
        "experiment_name": f"rlk-outcome-{spec.mode}",
        "train_dataset.path": spec.train_data,
        "train_dataset.max_length": spec.max_prompt_length,
        "valid_dataset.path": spec.train_data,  # unused: train_dapo passes no valid set
        "valid_dataset.max_length": spec.max_prompt_length,
        "gconfig.temperature": spec.temperature,
        "gconfig.top_p": spec.top_p,
        "gconfig.n_samples": spec.n_samples,
        "gconfig.max_new_tokens": spec.max_new_tokens,
        "gconfig.max_tokens": spec.max_prompt_length + spec.max_new_tokens,
        "vllm.max_model_len": max(32768, spec.max_prompt_length + spec.max_new_tokens),
        # Held-out evaluation runs offline on HF checkpoints, outside the training clock.
        "saver.freq_steps": spec.checkpoint_every,
        "saver.freq_epochs": None,
        "saver.freq_secs": None,
        "saver.mode": "sync",
        "evaluator.freq_steps": None,
        "evaluator.freq_epochs": None,
        "evaluator.freq_secs": None,
        # The dataset is larger than the run: one epoch bound never stops it early.
        "total_train_epochs": 100,
    }
    settings.update(spec.config_overrides)
    return settings


def apply_settings(config: Mapping[str, Any], settings: Mapping[str, Any]) -> dict[str, Any]:
    updated = copy.deepcopy(dict(config))
    for dotted, value in settings.items():
        set_dotted(updated, dotted, value)
    return updated


def checkpoint_root(config: Mapping[str, Any]) -> Path:
    """Where AReaL's Saver writes ``epoch*epochstep*globalstep*`` directories."""

    fileroot = Path(str(config["cluster"]["fileroot"]))
    user = os.environ.get("USER") or os.environ.get("LOGNAME") or "root"
    return (
        fileroot / "checkpoints" / user / str(config["experiment_name"])
        / str(config["trial_name"]) / "default"
    )  # fmt: skip


class PrototypeLauncher:
    """Launch through the AReaL prototype wrapper (until the task 4 adapter lands)."""

    name = "prototype"

    def __init__(self, module: ModuleType | None = None) -> None:
        self._module = module

    @property
    def launch(self) -> ModuleType:
        if self._module is None:
            try:
                self._module = importlib.import_module(PROTOTYPE_LAUNCH_MODULE)
            except ImportError as exc:
                raise ArmUnavailable(
                    "the prototype launcher needs rl_engine.integrations.orchestrators.areal."
                    "launch (branch perf/areal-training-overhead-round1) on the import path"
                ) from exc
            missing = [name for name in PROTOTYPE_API if not hasattr(self._module, name)]
            if missing:
                self._module = None
                raise ArmUnavailable(
                    f"{PROTOTYPE_LAUNCH_MODULE} is not the prototype launcher (missing "
                    f"{', '.join(missing)}); this tree has the adapter: use --launcher adapter"
                )
        return self._module

    def unsupported_reason(self, arm: Arm) -> str | None:
        if arm.numerics == "native":
            return None
        if arm.numerics == "strict":
            return None  # the prototype's rlkernel arm is the full strict route
        return f"the prototype launcher has no {arm.numerics} numerics ({', '.join(arm.requires)})"

    def plan(
        self,
        spec: RunSpec,
        arm: Arm,
        run_dir: Path,
        *,
        areal_root: Path,
        base_config: Mapping[str, Any],
    ) -> LaunchPlan:
        reason = self.unsupported_reason(arm)
        if reason:
            raise ArmUnavailable(f"arm {arm.name}: {reason}")
        launch = self.launch
        vocab, _tied = launch.read_vocabulary(spec.model)
        experiment = launch.ExperimentSpec(
            model=spec.model,
            mode=spec.mode,
            steps=spec.steps,
            seed=spec.seed,
            train_tp=spec.train_tp,
            train_cp=spec.train_cp,
            rollout_tp=spec.rollout_tp,
            rollout_dp=spec.rollout_dp,
            n_gpus_per_node=spec.n_gpus_per_node,
            n_nodes=spec.n_nodes,
            scheduler=spec.scheduler,
            batch_size=spec.batch_size,
            n_samples=spec.n_samples,
            max_new_tokens=spec.max_new_tokens,
            max_offpolicyness=spec.max_offpolicyness,
            lm_head_chunk_size=spec.lm_head_chunk_size,
            max_num_seqs=spec.max_num_seqs,
            max_tokens_per_mb=spec.max_tokens_per_mb,
            vllm_execution=spec.vllm_execution,
            real_vocab_size=vocab,
            padded_vocab_size=vocab,
            dataset_path=spec.train_data,
            extra_env=dict(spec.extra_env),
            native_rope_fusion=arm.is_native and arm.native_fused_kernels,
        )
        experiment.validate()
        arm_dir = (run_dir / "launch").resolve()
        arm_dir.mkdir(parents=True, exist_ok=True)
        stats = arm_dir / STATS_FILE
        arm_env = launch.arm_environment(
            experiment, arm.launcher_arm, readback_dir=arm_dir / "readback", stats_path=stats
        )
        trial = f"{spec.run_id}-{time.strftime('%Y%m%d-%H%M%S')}"
        config = launch.build_config(
            base_config,
            experiment,
            arm.launcher_arm,
            arm_dir=arm_dir,
            env_vars=arm_env,
            trial_name=trial,
        )
        config = apply_settings(config, outcome_settings(spec, arm, arm_dir=arm_dir))
        env = launch.scrubbed_environment(os.environ)
        env.update(arm_env)
        command = [
            sys.executable,
            "-m",
            PROTOTYPE_TRAINER_MODULE,
            str(TRAIN_SCRIPT),
            "--config",
            str(arm_dir / CONFIG_FILE),
        ]
        return LaunchPlan(
            launcher=self.name,
            arm_dir=arm_dir,
            config=config,
            env=env,
            arm_env=dict(arm_env),
            command=command,
            cwd=areal_root,
            trial_name=trial,
            checkpoint_root=checkpoint_root(config),
        )


def _adapter_launcher() -> Launcher:
    from rl_engine.integrations.orchestrators.areal.experiments.outcome import adapter_launcher

    return adapter_launcher.AdapterLauncher()


LAUNCHERS: dict[str, Callable[[], Launcher]] = {
    "prototype": PrototypeLauncher,
    "adapter": _adapter_launcher,
}


def get_launcher(name: str) -> Launcher:
    try:
        return LAUNCHERS[name]()
    except KeyError:
        raise ValueError(f"unknown launcher {name!r}; known: {sorted(LAUNCHERS)}") from None


def _dump_yaml(path: Path, payload: Mapping[str, Any]) -> None:
    import yaml

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(dict(payload), sort_keys=False), encoding="utf-8")


def write_plan(plan: LaunchPlan) -> Path:
    path = plan.arm_dir / CONFIG_FILE
    _dump_yaml(path, plan.config)
    return path


def validate_with_areal(config_path: Path) -> dict[str, Any]:
    """Load the written config with AReaL's own parser (needs AReaL importable).

    Catches unknown or misspelled keys before GPUs are spent; returns a few resolved
    values for the log.
    """

    from areal.api.cli_args import GRPOConfig, load_expr_config

    config, _ = load_expr_config(["--config", str(config_path)], GRPOConfig)
    return {
        "total_train_steps": config.total_train_steps,
        "saver.freq_steps": config.saver.freq_steps,
        "gconfig.max_tokens": config.gconfig.max_tokens,
        "gconfig.max_new_tokens": config.gconfig.max_new_tokens,
        "rollout.max_head_offpolicyness": config.rollout.max_head_offpolicyness,
        "actor.rejection_sampling": str(config.actor.rejection_sampling),
    }


def execute(plan: LaunchPlan, *, timeout_minutes: float = 0, dry_run: bool = False) -> dict:
    """Run the plan; ``run.json`` records the outcome, also for failed runs."""

    write_plan(plan)
    if plan.stats_path.exists():
        plan.stats_path.unlink()
    record: dict[str, Any] = {
        "launcher": plan.launcher,
        "command": plan.command,
        "arm_env": plan.arm_env,
        "trial_name": plan.trial_name,
        "returncode": None,
        "status": "dry_run" if dry_run else "running",
    }
    run_file = plan.arm_dir / RUN_FILE
    run_file.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
    if dry_run:
        return record
    record["started"] = time.time()
    with (plan.arm_dir / "trainer.log").open("w", encoding="utf-8") as log:
        try:
            completed = subprocess.run(
                plan.command,
                cwd=str(plan.cwd),
                env=plan.env,
                stdout=log,
                stderr=subprocess.STDOUT,
                timeout=timeout_minutes * 60 if timeout_minutes > 0 else None,
                check=False,
            )
            record["returncode"] = completed.returncode
            record["status"] = "exited"
        except subprocess.TimeoutExpired:
            record["returncode"] = None
            record["status"] = "timeout"
    record["finished"] = time.time()
    record["elapsed_seconds"] = record["finished"] - record["started"]
    run_file.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
    return record


__all__ = [
    "LAUNCHERS",
    "LaunchPlan",
    "Launcher",
    "PrototypeLauncher",
    "apply_settings",
    "checkpoint_root",
    "execute",
    "get_launcher",
    "outcome_settings",
    "set_dotted",
    "validate_with_areal",
    "write_plan",
]
