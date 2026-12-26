# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Launcher wiring the Ascend Megatron training hook into verl's main_ppo entry.

The Vime orchestrator accepts ``--custom-megatron-init-path`` through its own
wrapper, but ``verl.trainer.main_ppo`` has no such option.  The RL-Kernel
profile therefore runs through this module.  The launcher installs the merged
Task 36 Megatron training hook (#752/#1509/#1510) in the driver for early
validation, and exports the worker-side import hook through
``VERL_USE_EXTERNAL_MODULES`` so every verl/Ray worker process that imports
verl executes the same training hook before building its model.
"""

from __future__ import annotations

import importlib
import importlib.util
import os
import runpy
import sys
from typing import Any, MutableMapping, Optional, Sequence

TRAINING_HOOK_ENTRYPOINT = (
    "rl_engine.integrations.engines.train.megatron.runtime.initialize_from_environment"
)
ORCHESTRATOR_ENTRYPOINT = "verl.trainer.main_ppo"
WORKER_HOOK_MODULE = "rl_engine.integrations.orchestrators.verl.megatron_worker_init"
WORKER_HOOK_ENV = "VERL_USE_EXTERNAL_MODULES"
REQUIRED_EXTERNAL_MODULES = ("verl", "hydra", "megatron", "vllm")


class VerlLaunchError(RuntimeError):
    """Raised when a required verl entry or RL-Kernel training hook is missing."""


def validate_required_external_modules(
    modules: Sequence[str] = REQUIRED_EXTERNAL_MODULES,
) -> None:
    """Fail closed with explicit diagnostics when the external stack is absent."""

    missing: list[str] = []
    broken: list[str] = []
    for name in modules:
        try:
            spec = importlib.util.find_spec(name)
        except Exception as exc:
            broken.append(f"{name} ({exc})")
            continue
        if spec is None:
            missing.append(name)
    try:
        hook_spec = importlib.util.find_spec(WORKER_HOOK_MODULE)
    except Exception as exc:
        broken.append(f"{WORKER_HOOK_MODULE} ({exc})")
        hook_spec = None
    if hook_spec is None and WORKER_HOOK_MODULE not in missing:
        broken.append(f"{WORKER_HOOK_MODULE} (module not found)")
    if missing or broken:
        problems = []
        if missing:
            problems.append("missing modules: " + ", ".join(missing))
        if broken:
            problems.append("unimportable modules: " + ", ".join(broken))
        raise VerlLaunchError(
            "verl launch requires the external verl/Megatron/Hydra/vLLM stack and the "
            "RL-Kernel worker hook; " + "; ".join(problems) + ". Install the pinned stack "
            "or use the paired-config dry-run mode for CPU validation."
        )


def configure_worker_hook_environment(
    environ: Optional[MutableMapping[str, str]] = None,
) -> str:
    """Ensure verl workers inherit the Ascend Megatron worker import hook module."""

    target = os.environ if environ is None else environ
    modules = [item.strip() for item in target.get(WORKER_HOOK_ENV, "").split(",") if item.strip()]
    if WORKER_HOOK_MODULE not in modules:
        modules.append(WORKER_HOOK_MODULE)
    target[WORKER_HOOK_ENV] = ",".join(modules)
    return target[WORKER_HOOK_ENV]


def resolve_entrypoint(reference: str) -> Any:
    if ":" in reference:
        module_name, _, attribute = reference.partition(":")
    else:
        module_name, _, attribute = reference.rpartition(".")
    if not module_name or not attribute:
        raise VerlLaunchError(
            f"entry point reference must be module:attribute or module.attribute, got {reference!r}"
        )
    try:
        module = importlib.import_module(module_name)
    except Exception as exc:
        raise VerlLaunchError(f"cannot import {module_name!r} for {reference!r}: {exc}") from exc
    target = getattr(module, attribute, None)
    if not callable(target):
        raise VerlLaunchError(f"{reference!r} is missing or not callable")
    return target


def main(argv: Optional[Sequence[str]] = None) -> int:
    try:
        validate_required_external_modules()
        configure_worker_hook_environment()
        hook = resolve_entrypoint(TRAINING_HOOK_ENTRYPOINT)
        hook()
        if argv is not None:
            sys.argv = [sys.argv[0], *[str(token) for token in argv]]
        runpy.run_module(ORCHESTRATOR_ENTRYPOINT, run_name="__main__", alter_sys=True)
    except SystemExit as exc:
        code = exc.code
        if code is None:
            return 0
        if isinstance(code, int):
            return code
        raise
    except VerlLaunchError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except (ImportError, ModuleNotFoundError) as exc:
        print(
            "error: required verl launch dependency or entry point is missing: "
            f"{exc}. Install the pinned verl/Megatron/Hydra/vLLM stack.",
            file=sys.stderr,
        )
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
