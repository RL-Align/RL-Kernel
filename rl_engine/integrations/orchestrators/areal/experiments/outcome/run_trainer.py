# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Run an AReaL training script and tee every committed step to JSONL.

    RL_KERNEL_AREAL_STATS_JSONL=/path/stats.jsonl \\
    python -m rl_engine.integrations.orchestrators.areal.experiments.outcome.run_trainer \\
        train_dapo.py --config config.yaml

The trainer wrapper of the AReaL prototype pilot a ran on, with the same variables and the same
rows, so the clocks of both launchers read the same. Training behaviour is unchanged:

- ``StatsLogger.commit`` also writes the values AReaL logs, with the wall-clock time;
- ``RL_KERNEL_AREAL_VLLM_SERVER_ARGS`` (JSON object) is added to the vLLM server arguments, for
  options AReaL's config has no field for, such as the CUDA graph capture sizes;
- ``RLK_AREAL_WORKERS_READY_TIMEOUT`` (seconds) replaces AReaL's fixed 30 s wait for the first
  data-service worker, which imports AReaL from a shared file system;
- ``RLK_AREAL_RAY_ROLE_RESOURCES`` (``role=resource[,...]``) pins a role to the nodes whose
  raylet offers that custom resource.
"""

from __future__ import annotations

import functools
import json
import math
import os
import runpy
import sys
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

STATS_ENV = "RL_KERNEL_AREAL_STATS_JSONL"
VLLM_SERVER_ARGS_ENV = "RL_KERNEL_AREAL_VLLM_SERVER_ARGS"
# Launch settings, not numerics: outside the RL_KERNEL_ prefix that is scrubbed for every arm.
WORKERS_READY_TIMEOUT_ENV = "RLK_AREAL_WORKERS_READY_TIMEOUT"
RAY_ROLE_RESOURCES_ENV = "RLK_AREAL_RAY_ROLE_RESOURCES"
_ROLE_RESOURCE_AMOUNT = 0.001


def _plain(value: Any) -> Any:
    if value is None or isinstance(value, (bool, int, str)):
        return value
    try:
        number = float(value)  # also 0-d tensors and NumPy scalars
    except (TypeError, ValueError, RuntimeError):
        return repr(value)
    return number if math.isfinite(number) else repr(number)


def install_stats_tee(path: str | os.PathLike[str]) -> None:
    from areal.utils.stats_logger import StatsLogger

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    original = StatsLogger.commit
    started = time.time()

    @functools.wraps(original)
    def commit(self: Any, epoch: int, step: int, global_step: int, data: Any) -> Any:
        with target.open("a", encoding="utf-8") as handle:
            for index, item in enumerate(data if isinstance(data, list) else [data]):
                row = {
                    "wall_time": time.time(),
                    "trainer_started": started,
                    "epoch": epoch,
                    "step": step,
                    "global_step": global_step,
                    "index": index,
                    "stats": {str(key): _plain(value) for key, value in dict(item).items()},
                }
                handle.write(json.dumps(row, sort_keys=True) + "\n")
        return original(self, epoch, step, global_step, data)

    StatsLogger.commit = commit


def merge_server_args(args: Mapping[str, Any], overrides: Mapping[str, Any]) -> dict[str, Any]:
    """``args`` with ``overrides`` added; an argument AReaL already set is never replaced."""

    if args.get("enforce_eager") and "compilation_config" in overrides:
        raise RuntimeError("vLLM CUDA graph arguments requested while vllm.enforce_eager=True")
    conflicts = sorted(
        key
        for key, value in overrides.items()
        if args.get(key) not in (None, False, "") and args[key] != value
    )
    if conflicts:
        raise RuntimeError(f"vLLM server arguments already set by the AReaL config: {conflicts}")
    return {**args, **overrides}


def install_vllm_server_overrides(raw: str) -> None:
    overrides = json.loads(raw)
    if not isinstance(overrides, dict) or not overrides:
        raise SystemExit(f"{VLLM_SERVER_ARGS_ENV} must be a non-empty JSON object")
    from areal.api.cli_args import vLLMConfig

    original = vLLMConfig.build_args

    def build_args(*args: Any, **kwargs: Any) -> dict[str, Any]:
        return merge_server_args(original(*args, **kwargs), overrides)

    vLLMConfig.build_args = staticmethod(build_args)
    print(f"[RL-Kernel][outcome] vLLM server arguments: {json.dumps(overrides)}", flush=True)


def install_workers_ready_timeout(raw: str) -> None:
    seconds = float(raw)
    if not seconds > 0:
        raise SystemExit(f"{WORKERS_READY_TIMEOUT_ENV} must be positive")
    from areal.infra.data_service.controller.controller import DataController

    DataController._WORKERS_READY_TIMEOUT = seconds
    print(f"[RL-Kernel][outcome] data-service worker start-up timeout: {seconds}s", flush=True)


def parse_role_resources(raw: str) -> dict[str, str]:
    roles: dict[str, str] = {}
    for item in filter(None, (part.strip() for part in raw.split(","))):
        role, _, resource = (part.strip() for part in item.partition("="))
        if not role or not resource:
            raise SystemExit(
                f"{RAY_ROLE_RESOURCES_ENV} entries must be role=resource, got {item!r}"
            )
        roles[role] = resource
    return roles


def install_ray_role_resources(raw: str) -> None:
    roles = parse_role_resources(raw)
    from areal.infra.scheduler.ray import RayScheduler

    original = RayScheduler._create_placement_group

    @functools.wraps(original)
    def create(self: Any, role: str, bundles: list[dict[str, Any]], timeout: float) -> Any:
        if role in roles:
            bundles = [{**bundle, roles[role]: _ROLE_RESOURCE_AMOUNT} for bundle in bundles]
        return original(self, role, bundles, timeout)

    RayScheduler._create_placement_group = create
    print(f"[RL-Kernel][outcome] Ray role resources: {json.dumps(roles)}", flush=True)


OPTIONAL = {
    VLLM_SERVER_ARGS_ENV: install_vllm_server_overrides,
    WORKERS_READY_TIMEOUT_ENV: install_workers_ready_timeout,
    RAY_ROLE_RESOURCES_ENV: install_ray_role_resources,
}


def main(argv: list[str] | None = None) -> None:
    args = list(sys.argv[1:] if argv is None else argv)
    if not args or not args[0].endswith(".py"):
        raise SystemExit("usage: run_trainer <areal_training_script.py> [args...]")
    stats_path = os.getenv(STATS_ENV, "").strip()
    if not stats_path:
        raise SystemExit(f"{STATS_ENV} must point to the JSONL output file")
    install_stats_tee(stats_path)
    for name, install in OPTIONAL.items():
        raw = os.getenv(name, "").strip()
        if raw:
            install(raw)
    sys.argv = args
    sys.path.insert(0, str(Path(args[0]).resolve().parent))
    runpy.run_path(args[0], run_name="__main__")


if __name__ == "__main__":
    main()
