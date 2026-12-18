# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Run and verify single-GPU AReaL smoke arms against local staged inputs."""

from __future__ import annotations

import argparse
import importlib
import json
import math
import os
import re
import subprocess
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from time import monotonic
from typing import Any, Sequence

import torch
import yaml

from rl_engine.integrations.orchestrators.areal.config import (
    check_vocab_layout,
    tied_qwen_embeddings,
)
from rl_engine.integrations.orchestrators.areal.gpu_smoke_probe import (
    MAX_LOGP_ABS_DIFF_AVG,
    ROLLOUT_PARALLEL_SIZE,
    forward_zero_mismatch_verdict,
    validate_forward_probe,
    validate_forward_zero_mismatch,
    validate_rollout_probe,
)
from rl_engine.integrations.orchestrators.areal.launch import _planning_document
from rl_engine.integrations.orchestrators.areal.topology import (
    CANONICAL_TP_ENV,
    CANONICAL_VOCAB_ENV,
    select_leaf,
)
from rl_engine.integrations.orchestrators.areal.verify import check_directory

_MODULE = "rl_engine.integrations.orchestrators.areal"
_ROOT = Path(__file__).resolve().parents[4]
_CONFIG = _ROOT / "configs/integrations/orchestrators/areal/gsm8k-2step-native-smoke.yaml"
_PROBE = Path(__file__).with_name("gpu_smoke_probe.py")
_PROFILES = {(9, 0): "hopper", (12, 0): "blackwell"}
_ROUTES = ("attention", "ffn", "logp")
_SUMMARY = "gpu-smoke.json"
_STEP = re.compile(r"\bTrain step (\d+)/(\d+) done\.")
_ROLLOUT_TRAIN_DIFF = "compute_logp/r3/rollout_train_logp_abs_diff/avg"
_METRIC = re.compile(
    r"\u2502\s*([\w./-]+)\s*\u2502\s*"
    r"([+-]?(?:\d+(?:\.\d*)?(?:e[+-]?\d+)?|nan|inf))\s*(?=\u2502)",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class Arm:
    name: str
    kind: str
    command: list[str]
    mode: str = "strict"
    variant: str = "default"
    padded_vocab: int | None = None
    expected_steps: int | None = None
    environment: dict[str, str] = field(default_factory=dict)


def _capability() -> tuple[int, int]:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; use a CUDA worker or --dry-run with --profile")
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Expose one CUDA device with CUDA_VISIBLE_DEVICES")
    major, minor = torch.cuda.get_device_capability(0)
    return int(major), int(minor)


def _profile(requested: str, capability: tuple[int, int] | None) -> str:
    if capability is None:
        if requested == "auto":
            raise ValueError("--dry-run on CPU requires --profile hopper or blackwell")
        return requested
    detected = _PROFILES.get(capability)
    if detected is None:
        raise ValueError(f"unsupported CUDA capability SM {capability[0]}.{capability[1]}")
    if requested not in ("auto", detected):
        raise ValueError(f"--profile {requested} disagrees with detected {detected}")
    return detected


def _check_model_vocab(model: Path, padded_vocab: int) -> None:
    config = json.loads((model / "config.json").read_text(encoding="utf-8"))
    value = config.get("vocab_size")
    if type(value) is not int or value < 1:
        raise ValueError(f"{model}/config.json must declare a positive vocab_size")
    check_vocab_layout(
        value,
        padded_vocab,
        tied_embeddings=tied_qwen_embeddings(config),
    )


def _preflight(args: argparse.Namespace) -> tuple[int, int]:
    capability = _capability()
    try:
        importlib.import_module("rl_engine._C")
    except (ImportError, OSError) as error:
        raise RuntimeError(f"Cannot import the compiled rl_engine._C extension: {error}") from error
    for name, path in (
        ("AReaL checkout", args.areal_dir / "areal/__init__.py"),
        ("AReaL entrypoint", args.entrypoint),
        ("smoke config", args.areal_config),
        ("model config", args.model_path / "config.json"),
    ):
        if not path.is_file():
            raise FileNotFoundError(f"{name} is missing: {path}")
    if not args.dataset_path.exists():
        raise FileNotFoundError(f"dataset path is missing: {args.dataset_path}")
    if args.include_qwen3_rollout_probe and not (args.qwen3_model_path / "config.json").is_file():
        raise FileNotFoundError(f"Qwen3 model config is missing: {args.qwen3_model_path}")
    return capability


def _override(key: str, path: Path) -> list[str]:
    return ["--areal-override", f"{key}={json.dumps(str(path))}"]


def _plan(args: argparse.Namespace, profile: str) -> list[Arm]:
    original = yaml.safe_load(args.areal_config.read_text(encoding="utf-8"))
    if not isinstance(original, dict):
        raise ValueError(f"{args.areal_config} must contain a YAML mapping")
    config, _ = _planning_document(original, args.areal_override)
    expected_steps = select_leaf(config, "total_train_steps")
    if type(expected_steps) is not int or expected_steps < 1:
        raise ValueError("GPU smoke requires a positive total_train_steps")
    arms = []
    train_variant = "default" if profile == "hopper" else "strict-no-attention"
    for mode in ("off", "observe", "strict"):
        variant = train_variant if mode == "strict" else "default"
        name = variant if variant != "default" else mode
        arms.append(_launch_arm(args, name, mode, expected_steps=expected_steps, variant=variant))
    if profile == "blackwell":
        arms.append(
            _rollout_arm(args, "full-strict-rollout", args.model_path, args.padded_vocab, "0.30")
        )
    arms.append(
        _launch_arm(
            args,
            "full-strict-forward",
            "strict",
            expected_steps=expected_steps,
            forward=True,
        )
    )
    if args.include_qwen3_rollout_probe:
        arms.append(
            _rollout_arm(
                args, "qwen3-strict-rollout", args.qwen3_model_path, args.qwen3_padded_vocab, "0.80"
            )
        )
    return arms


def _launch_arm(
    args: argparse.Namespace,
    name: str,
    mode: str,
    *,
    expected_steps: int,
    variant: str = "default",
    forward: bool = False,
) -> Arm:
    root = args.output_dir / name
    command = [
        sys.executable,
        "-m",
        f"{_MODULE}.launch",
        "--injection",
        "native",
        "--mode",
        mode,
        "--variant",
        variant,
        "--areal-config",
        str(args.areal_config),
        "--script",
        str(_PROBE),
        "--work-dir",
        str(root / "generated"),
    ]
    if mode != "off":
        command.extend(
            (
                "--readback-dir",
                str(root / "readbacks"),
                "--verify-output",
                str(root / "verify.json"),
            )
        )
    if mode == "strict":
        command.extend(
            (
                "--canonical-tp",
                "1",
                "--canonical-vocab-size",
                str(args.padded_vocab),
            )
        )
    for key, path in {
        "actor.path": args.model_path,
        "train_dataset.path": args.dataset_path,
        "valid_dataset.path": args.dataset_path,
        "cluster.fileroot": root / "areal",
        "cluster.name_resolve.nfs_record_root": root / "names",
    }.items():
        command.extend(_override(key, path))
    for override in args.areal_override:
        command.extend(("--areal-override", override))
    env = {"RLK_SMOKE_TRAIN_ENTRYPOINT": str(args.entrypoint)}
    if forward:
        env.update(
            RL_KERNEL_PRECOMPILE_FA4="0",
            RLK_SMOKE_PROBE_OUTPUT=str(root / "probe.json"),
        )
    return Arm(
        name,
        "forward" if forward else "train",
        command,
        mode,
        variant,
        padded_vocab=args.padded_vocab if mode == "strict" else None,
        expected_steps=None if forward else expected_steps,
        environment=env,
    )


def _rollout_arm(args: argparse.Namespace, name: str, model: Path, padded: int, memory: str) -> Arm:
    root = args.output_dir / name
    return Arm(
        name,
        "rollout",
        [
            sys.executable,
            "-m",
            f"{_MODULE}.gpu_smoke_probe",
            "--model",
            str(model),
            "--padded-vocab",
            str(padded),
            "--gpu-memory-utilization",
            memory,
            "--readback-dir",
            str(root / "readbacks"),
            "--output",
            str(root / "probe.json"),
        ],
        padded_vocab=padded,
    )


def extract_step_metrics(text: str) -> list[dict[str, Any]]:
    """Read AReaL's step completion markers and scalar tables."""
    steps: list[dict[str, Any]] = []
    current: dict[str, Any] | None = None
    for line in text.splitlines():
        marker = _STEP.search(line)
        if marker:
            current = {"step": int(marker[1]), "total_steps": int(marker[2]), "metrics": {}}
            steps.append(current)
        if current is not None:
            for key, value in _METRIC.findall(line):
                if _is_logp_metric(key) or key.startswith("timeperf/"):
                    number = float(value)
                    if not math.isfinite(number):
                        raise ValueError(f"step {current['step']}: non-finite {key}={value}")
                    current["metrics"][key] = number
    return steps


def _is_logp_metric(key: str) -> bool:
    return key.endswith(("/logp_abs_diff/avg", "/rollout_train_logp_abs_diff/avg")) or key in {
        "logp_abs_diff/avg",
        "rollout_train_logp_abs_diff/avg",
    }


def _training_issues(steps: list[dict[str, Any]], expected_steps: int) -> list[str]:
    if [row["step"] for row in steps] != list(range(1, expected_steps + 1)):
        return [f"expected completion markers for train steps 1..{expected_steps} in order"]
    issues = []
    for row in steps:
        step = row["step"]
        if row["total_steps"] != expected_steps:
            issues.append(
                f"step {step}: expected total {expected_steps}, found {row['total_steps']}"
            )
        metrics = row["metrics"]
        if _ROLLOUT_TRAIN_DIFF not in metrics:
            issues.append(f"step {step}: missing {_ROLLOUT_TRAIN_DIFF}")
        for key, value in metrics.items():
            if _is_logp_metric(key) and not 0 <= value <= MAX_LOGP_ABS_DIFF_AVG:
                issues.append(f"step {step}: {key}={value} outside [0, {MAX_LOGP_ABS_DIFF_AVG}]")
        if not any(key.startswith("timeperf/train_step") for key in metrics):
            issues.append(f"step {row['step']}: missing train step timing")
    return issues


def _execute_arm(arm: Arm, root: Path, cwd: Path, env: dict[str, str]) -> dict[str, Any]:
    directory = root / arm.name
    directory.mkdir()
    log_path = directory / "run.log"
    started = monotonic()
    issues: list[str] = []
    row: dict[str, Any] = {
        **asdict(arm),
        "process_exit_code": None,
        "log": str(log_path),
        "issues": issues,
    }
    try:
        with log_path.open("w", encoding="utf-8") as log:
            child = subprocess.run(
                arm.command,
                cwd=cwd,
                env={**env, **arm.environment},
                stdout=log,
                stderr=subprocess.STDOUT,
                check=False,
            )
        row["process_exit_code"] = child.returncode
        _collect_evidence(arm, directory, log_path, row)
    except (OSError, ValueError) as error:
        issues.append(str(error))
    row["wall_seconds"] = monotonic() - started
    row["exit_code"] = row["process_exit_code"] or int(bool(issues))
    return row


def _collect_evidence(arm: Arm, directory: Path, log_path: Path, row: dict[str, Any]) -> None:
    if arm.kind in ("train", "forward"):
        row["tolerance_passed"] = False
    if arm.kind == "forward":
        row["zero_mismatch_passed"] = False
    issues = row["issues"]
    verdict = None
    if arm.kind == "rollout":
        verdict = check_directory(
            directory / "readbacks",
            expected_targets=("rollout",),
            expected_worker_counts={"rollout": ROLLOUT_PARALLEL_SIZE},
            expected_routes=_ROUTES,
            expected_layout={
                CANONICAL_TP_ENV: str(ROLLOUT_PARALLEL_SIZE),
                CANONICAL_VOCAB_ENV: str(arm.padded_vocab),
            },
        ).to_dict()
    elif arm.mode != "off":
        verification = directory / "verify.json"
        if verification.is_file():
            verdict = json.loads(verification.read_text(encoding="utf-8"))
        elif row["process_exit_code"] == 0:
            issues.append("launch did not produce a worker verification verdict")
    if verdict is not None:
        row["verify"] = verdict
        issues.extend(verdict["failures"])
        for worker in verdict["files"]:
            if worker["target"] == "rollout":
                missing = [route for route in _ROUTES if worker["call_counts"].get(route, 0) <= 0]
                if missing:
                    issues.append(f"{worker['path']}: zero real calls: {', '.join(missing)}")
    if arm.kind == "train":
        assert arm.expected_steps is not None
        row["steps"] = extract_step_metrics(log_path.read_text(encoding="utf-8", errors="replace"))
        training_issues = _training_issues(row["steps"], arm.expected_steps)
        row["tolerance_passed"] = row["process_exit_code"] == 0 and not training_issues
        issues.extend(training_issues)
        return
    probe_path = directory / "probe.json"
    if row["process_exit_code"] == 0 or probe_path.is_file():
        probe = json.loads(probe_path.read_text(encoding="utf-8"))
        row["probe"] = probe
        if arm.kind == "forward":
            row["zero_mismatch"] = forward_zero_mismatch_verdict(probe)
            row["zero_mismatch_passed"] = row["zero_mismatch"]["passed"]
            try:
                validate_forward_probe(probe)
            except ValueError:
                row["tolerance_passed"] = False
                raise
            row["tolerance_passed"] = True
            validate_forward_zero_mismatch(probe)
        else:
            validate_rollout_probe(probe)


def _parse_args(argv: Sequence[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    for flag, variable in (
        ("areal-dir", "AREAL_DIR"),
        ("model-path", "MODEL_PATH"),
        ("dataset-path", "DATASET_PATH"),
        ("output-dir", "OUTPUT_DIR"),
    ):
        default = os.getenv(variable)
        parser.add_argument(f"--{flag}", type=Path, default=default, required=not default)
    parser.add_argument(
        "--entrypoint", type=Path, help="AReaL training script, relative to AREAL_DIR"
    )
    parser.add_argument("--areal-config", type=Path, default=_CONFIG)
    parser.add_argument("--areal-override", action="append", default=[], metavar="KEY=VAL")
    parser.add_argument("--profile", choices=("auto", "hopper", "blackwell"), default="auto")
    parser.add_argument("--padded-vocab", type=int, default=151936)
    parser.add_argument("--include-qwen3-rollout-probe", action="store_true")
    parser.add_argument("--qwen3-model-path", type=Path, default=os.getenv("QWEN3_MODEL_PATH"))
    parser.add_argument("--qwen3-padded-vocab", type=int, default=151936)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(list(argv))
    if args.include_qwen3_rollout_probe and args.qwen3_model_path is None:
        parser.error(
            "--include-qwen3-rollout-probe requires --qwen3-model-path or QWEN3_MODEL_PATH"
        )
    for field_name in (
        "areal_dir",
        "model_path",
        "dataset_path",
        "output_dir",
        "areal_config",
        "qwen3_model_path",
    ):
        path = getattr(args, field_name)
        if path is not None:
            setattr(args, field_name, path.resolve())
    args.entrypoint = (args.areal_dir / (args.entrypoint or "examples/math/gsm8k_rl.py")).resolve()
    return args


def _run(args: argparse.Namespace) -> int:
    if args.dry_run:
        capability = _capability() if args.profile == "auto" and torch.cuda.is_available() else None
    else:
        capability = _preflight(args)
        _check_model_vocab(args.model_path, args.padded_vocab)
        if args.include_qwen3_rollout_probe:
            _check_model_vocab(args.qwen3_model_path, args.qwen3_padded_vocab)
    profile = _profile(args.profile, capability)
    arms = _plan(args, profile)
    summary: dict[str, Any] = {
        "schema_version": 1,
        "profile": profile,
        "compute_capability": capability,
        "areal_dir": str(args.areal_dir),
        "arms": {},
    }
    if args.dry_run:
        summary["arms"] = {arm.name: asdict(arm) for arm in arms}
        print(json.dumps(summary, indent=2))
        return 0

    args.output_dir.mkdir(parents=True, exist_ok=True)
    if any(args.output_dir.iterdir()):
        raise ValueError(f"use an empty output directory: {args.output_dir}")
    env = dict(os.environ)
    env.pop("RL_KERNEL_PRECOMPILE_FA4", None)
    env.pop("RLK_SMOKE_PROBE_OUTPUT", None)
    env["PYTHONPATH"] = os.pathsep.join(
        part for part in (str(_ROOT), str(args.areal_dir), env.get("PYTHONPATH")) if part
    )
    env["PATH"] = os.pathsep.join((str(Path(sys.executable).parent), env.get("PATH", "")))
    for arm in arms:
        print(f"{arm.name}: {args.output_dir / arm.name / 'run.log'}", flush=True)
        row = _execute_arm(arm, args.output_dir, args.areal_dir, env)
        summary["arms"][arm.name] = row
        status = f"{arm.name}: exit={row['exit_code']}"
        if arm.kind == "forward":
            status += (
                f" (tolerance={'PASS' if row.get('tolerance_passed') else 'FAIL'}, "
                f"zero_mismatch={'PASS' if row.get('zero_mismatch_passed') else 'FAIL'})"
            )
        print(status, flush=True)
    tolerance_arms = [
        row for row in summary["arms"].values() if row.get("kind") in ("train", "forward")
    ]
    forward_arms = [row for row in summary["arms"].values() if row.get("kind") == "forward"]
    summary["checks"] = {
        "tolerance_passed": bool(tolerance_arms)
        and all(bool(row.get("tolerance_passed")) for row in tolerance_arms),
        "zero_mismatch_passed": bool(forward_arms)
        and all(bool(row.get("zero_mismatch_passed")) for row in forward_arms),
    }
    summary["ok"] = all(row["exit_code"] == 0 for row in summary["arms"].values())
    output = args.output_dir / _SUMMARY
    output.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(output)
    return 0 if summary["ok"] else 1


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(sys.argv[1:] if argv is None else argv)
    try:
        return _run(args)
    except (OSError, RuntimeError, ValueError) as error:
        print(f"AReaL GPU smoke: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
