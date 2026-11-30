# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""How the integration is attached to AReaL, behind a replaceable strategy.

Issue #872 asks for a launch wrapper first and for AReaL's own hooks later, and it
is explicit that the wrapper is transitional. That makes the attachment point a
thing with a lifetime, not a detail: two strategies are named here, one exists in
this branch and one is reserved for the upstream work, and every run records which
one produced it.

The interface is deliberately narrow -- it can rewrite a configuration document and
say whether a worker entry is needed. Anything framework-specific belongs in the
strategy, so replacing the wrapper touches one class instead of the launcher.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any, Mapping, Protocol, runtime_checkable

from rl_engine.integrations.orchestrators.areal.config import ArealConfig
from rl_engine.integrations.orchestrators.areal.worker_entry import CONFIG_FLAG

logger = logging.getLogger(__name__)

#: Roles whose command this integration may rewrite. ``ref`` shares the actor spec
#: in every AReaL example; it is rewritten only when it defines one.
TRAINING_ROLES = ("actor", "ref")

WORKER_ENTRY_MODULE = "rl_engine.integrations.orchestrators.areal.worker_entry"

#: AReaL's SPMD launcher (kept here to avoid importing launch.py, which imports us).
DEFAULT_LAUNCHER_MODULE = "areal.infra.launcher.local"

#: Strategies selectable from the command line. ``auto`` resolves to what the
#: pinned AReaL can actually do, which today is the wrapper.
STRATEGIES = ("auto", "cmd", "env", "native")


def worker_command(python: str, config_path: Path) -> str:
    """The command that installs routes, then serves, inside a training worker."""
    return f"{python} -m {WORKER_ENTRY_MODULE} {CONFIG_FLAG} {config_path}"


@runtime_checkable
class Injection(Protocol):
    """One way of attaching RL-Kernel to AReaL."""

    name: str

    def rewrite(
        self,
        document: Mapping[str, Any],
        *,
        config: ArealConfig,
        python: str,
        config_path: Path,
    ) -> tuple[dict, tuple[str, ...]]:
        """Return the configuration document and the roles that were changed."""

    def worker_entry_module(self) -> str | None:
        """The module a rewritten command must name, or ``None`` if unneeded."""

    def launch_command(self, *, python: str, script: str | None, yaml_path: Path) -> list[str]:
        """How the run itself is started, given this strategy."""


class CmdInjection:
    """Repoint the training role's ``SchedulingSpec.cmd`` at a worker entry.

    This is the strategy the issue calls the launch wrapper: AReaL's scheduler reads
    this field, shlex-splits it and appends its own arguments, so a value that runs
    a different module is a configuration change rather than a code patch.
    """

    name = "cmd"

    def rewrite(
        self,
        document: Mapping[str, Any],
        *,
        config: ArealConfig,
        python: str,
        config_path: Path,
    ) -> tuple[dict, tuple[str, ...]]:
        rewritten = dict(document)
        roles: list[str] = []
        for role in TRAINING_ROLES:
            section = rewritten.get(role)
            if not isinstance(section, dict):
                continue
            specs = section.get("scheduling_spec")
            if not isinstance(specs, list):
                continue
            new_specs: list[Any] = []
            changed = False
            for spec in specs:
                if not isinstance(spec, dict):
                    new_specs.append(spec)
                    continue
                updated = dict(spec)
                updated["cmd"] = worker_command(python, config_path)
                new_specs.append(updated)
                changed = True
            if changed:
                section = dict(section)
                section["scheduling_spec"] = new_specs
                rewritten[role] = section
                roles.append(role)
        return rewritten, tuple(roles)

    def worker_entry_module(self) -> str | None:
        return WORKER_ENTRY_MODULE

    def launch_command(self, *, python: str, script: str | None, yaml_path: Path) -> list[str]:
        """Single controller: the training script runs directly, workers come from the config."""
        if not script:
            raise ValueError(
                "the single-controller entry needs --script: the training script is started "
                "directly, not through AReaL's launcher"
            )
        return [python, script, "--config", str(yaml_path)]


class EnvHookInjection:
    """Hand the trainer an environment instead of a command.

    AReaL's SPMD launcher starts the trainer with ``torchrun <script> --config``
    and ignores ``SchedulingSpec.cmd``, but it does forward
    ``SchedulingSpec.env_vars``.  So the configuration travels there: a directory
    holding a generated ``sitecustomize.py`` goes on ``PYTHONPATH`` and
    ``RLK_AREAL_CONFIG`` names the config file.  The hook installs before the
    trainer imports Megatron.
    """

    name = "env"

    def rewrite(
        self,
        document: Mapping[str, Any],
        *,
        config: ArealConfig,
        python: str,
        config_path: Path,
    ) -> tuple[dict, tuple[str, ...]]:
        rewritten = dict(document)
        roles: list[str] = []
        for role in TRAINING_ROLES:
            section = rewritten.get(role)
            if not isinstance(section, dict):
                continue
            specs = section.get("scheduling_spec")
            if not isinstance(specs, list):
                continue
            new_specs: list[Any] = []
            changed = False
            for spec in specs:
                if not isinstance(spec, dict):
                    new_specs.append(spec)
                    continue
                updated = dict(spec)
                existing = dict(updated.get("env_vars") or {})
                old_path = str(existing.get("PYTHONPATH") or "")
                shim = str(config_path.parent)
                parts = [part for part in (shim, old_path) if part]
                existing["PYTHONPATH"] = os.pathsep.join(parts)
                existing["RLK_AREAL_CONFIG"] = str(config_path)
                updated["env_vars"] = existing
                new_specs.append(updated)
                changed = True
            if changed:
                section = dict(section)
                section["scheduling_spec"] = new_specs
                rewritten[role] = section
                roles.append(role)
        return rewritten, tuple(roles)

    def worker_entry_module(self) -> str | None:
        return None

    def launch_command(self, *, python: str, script: str | None, yaml_path: Path) -> list[str]:
        """AReaL's own launcher starts the run; the hook installs inside the trainer."""
        command = [python, "-m", DEFAULT_LAUNCHER_MODULE]
        if script:
            command.append(script)
        return command + ["--config", str(yaml_path)]


class NativeHookInjection:
    """Use AReaL's own numerics-backend hook (issue #872 task 5, U1).

    Reserved, not implemented: the hook does not exist in the pinned AReaL, and the
    field names in the issue are explicitly provisional. It is named here so the
    replacement is a class, and so nothing else has to be invented later.
    """

    name = "native"

    def rewrite(
        self,
        document: Mapping[str, Any],
        *,
        config: ArealConfig,
        python: str,
        config_path: Path,
    ) -> tuple[dict, tuple[str, ...]]:
        raise NotImplementedError(
            "native injection needs AReaL's numerics-backend hook (issue #872 task 5); "
            "this branch ships the launch-wrapper strategy only"
        )

    def worker_entry_module(self) -> str | None:
        return None

    def launch_command(self, *, python: str, script: str | None, yaml_path: Path) -> list[str]:
        raise NotImplementedError("native injection does not start the run itself")


def select_injection(strategy: str = "cmd") -> Injection:
    """Resolve a strategy name. ``auto`` picks what the pinned AReaL supports."""
    normalized = str(strategy).strip().lower()
    if normalized not in STRATEGIES:
        raise ValueError(f"injection must be one of {', '.join(STRATEGIES)}; got {strategy!r}")
    if normalized == "native":
        return NativeHookInjection()
    if normalized == "env":
        return EnvHookInjection()
    if normalized == "auto":
        # AReaL at b7ae403 has no numerics-backend field, so auto means the wrapper.
        # The check belongs to the strategy, not to prepare().
        logger.debug("injection=auto resolved to cmd on the pinned AReaL")
        return CmdInjection()
    return CmdInjection()


__all__ = [
    "STRATEGIES",
    "TRAINING_ROLES",
    "WORKER_ENTRY_MODULE",
    "CmdInjection",
    "EnvHookInjection",
    "Injection",
    "NativeHookInjection",
    "select_injection",
    "worker_command",
]
