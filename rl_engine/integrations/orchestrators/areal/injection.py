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

import copy
import logging
import os
import re
import shlex
from pathlib import Path
from typing import Any, Mapping, Protocol, runtime_checkable

from omegaconf import OmegaConf

from rl_engine.integrations.orchestrators.areal.bootstrap import CONFIG_ENV, STRICT_AT_START_ENV
from rl_engine.integrations.orchestrators.areal.config import ArealConfig
from rl_engine.integrations.orchestrators.areal.worker_entry import (
    CONFIG_FLAG,
    DEFAULT_SERVER_MODULE,
)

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


_INTERPOLATION = re.compile(r"\$\{([^{}]+)\}")


def _plain(value: Any) -> Any:
    if OmegaConf.is_config(value):
        return OmegaConf.to_container(value, resolve=False)
    return value


def _select(root: Any, path: str) -> Any:
    return _plain(OmegaConf.select(root, path, throw_on_missing=True))


def _scheduling_specs(root: Any, role: str) -> Any:
    path = f"{role}.scheduling_spec"
    specs = _select(root, path)
    if isinstance(specs, list):
        for index, spec in enumerate(specs):
            if isinstance(spec, dict):
                for key in ("task_type", "cmd", "env_vars"):
                    if key in spec:
                        spec[key] = _select(root, f"{path}[{index}].{key}")
    return specs


def _prepare_document(document: Mapping[str, Any]) -> dict:
    root = OmegaConf.create(dict(document))
    targets = ("actor.scheduling_spec", "ref.scheduling_spec")

    def depends(value: Any, seen: set[str]) -> bool:
        if not isinstance(value, str):
            return False
        for match in _INTERPOLATION.finditer(value):
            path = match.group(1)
            if any(
                path == target
                or path.startswith(target + ".")
                or path.startswith(target + "[")
                or target.startswith(path + ".")
                for target in targets
            ):
                return True
            if path not in seen:
                raw: Any = document
                try:
                    for part in path.replace("[", ".").replace("]", "").split("."):
                        raw = raw[int(part)] if isinstance(raw, list) else raw[part]
                except (KeyError, IndexError, TypeError, ValueError):
                    continue
                if depends(raw, seen | {path}):
                    return True
        return False

    def protect(value: Any, path: str) -> Any:
        if isinstance(value, str) and depends(value, set()):
            for role in TRAINING_ROLES:
                if value == f"${{{role}.scheduling_spec}}":
                    specs = _scheduling_specs(root, role)
                    if isinstance(specs, list):
                        for index, spec in enumerate(specs):
                            if isinstance(spec, dict) and isinstance(spec.get("env_vars"), dict):
                                if "PYTHONPATH" in spec["env_vars"]:
                                    spec["env_vars"]["PYTHONPATH"] = _select(
                                        root, f"{role}.scheduling_spec[{index}].env_vars.PYTHONPATH"
                                    )
                    return specs
            return copy.deepcopy(_select(root, path))
        if isinstance(value, Mapping):
            return {k: protect(v, f"{path}.{k}" if path else str(k)) for k, v in value.items()}
        if isinstance(value, list):
            return [protect(v, f"{path}[{i}]") for i, v in enumerate(value)]
        return copy.deepcopy(value)

    result = copy.deepcopy(dict(document))
    for name, value in document.items():
        if name == "ref" and not _reference_enabled(root):
            if isinstance(value, Mapping) and "scheduling_spec" in value:
                result[name]["scheduling_spec"] = protect(
                    value["scheduling_spec"], "ref.scheduling_spec"
                )
            continue
        if name in (*TRAINING_ROLES, "rollout"):
            value = _select(root, name)
        result[name] = protect(value, name)
    return result


def _reference_enabled(root: Any) -> bool:
    return _select(root, "actor.kl_ctl") not in (None, 0)


def _stock_command(command: Any) -> bool:
    if command is None or command == "":
        return True
    if not isinstance(command, str):
        return False
    try:
        parts = shlex.split(command)
    except ValueError:
        return False
    return (
        len(parts) == 3
        and Path(parts[0]).name.startswith("python")
        and parts[1:] == ["-m", DEFAULT_SERVER_MODULE]
    )


def worker_command(python: str, config_path: Path) -> str:
    """The command that installs routes, then serves, inside a training worker."""
    return shlex.join([python, "-m", WORKER_ENTRY_MODULE, CONFIG_FLAG, str(config_path)])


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

    def launch_command(
        self,
        *,
        python: str,
        script: str | None,
        yaml_path: Path,
        launcher: str = DEFAULT_LAUNCHER_MODULE,
    ) -> list[str]:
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
        root = OmegaConf.create(dict(document))
        rewritten = _prepare_document(document)
        roles: list[str] = []
        for role in TRAINING_ROLES:
            if role == "ref" and not _reference_enabled(root):
                continue
            section = rewritten.get(role)
            if not isinstance(section, dict):
                continue
            backend = _select(root, f"{role}.backend")
            if (
                not isinstance(backend, str)
                or backend.partition(":")[0].partition("[")[0] != "megatron"
            ):
                continue
            specs = _scheduling_specs(root, role)
            if not isinstance(specs, list):
                if config.mode == "strict":
                    raise ValueError(
                        f"{role}.scheduling_spec cannot be resolved for strict injection"
                    )
                continue
            if _select(root, f"{role}.scheduling_strategy.type") == "colocation":
                if OmegaConf.select(root, f"{role}.scheduling_strategy.fork", default=True):
                    if config.mode == "strict":
                        raise ValueError(
                            f"{role}.scheduling_spec[0]: colocated fork ignores cmd in strict mode"
                        )
                    continue
            new_specs = copy.deepcopy(specs)
            changed = False
            for index, spec in enumerate(new_specs):
                if not isinstance(spec, dict):
                    if config.mode == "strict":
                        raise ValueError(f"{role}.scheduling_spec[{index}] is not a mapping")
                    continue
                if spec.get("task_type") not in (None, "", "worker", "engine"):
                    if config.mode == "strict":
                        raise ValueError(
                            f"{role}.scheduling_spec[{index}] would launch without strict injection"
                        )
                    continue
                if not _stock_command(spec.get("cmd")):
                    if config.mode == "strict":
                        raise ValueError(
                            f"{role}.scheduling_spec[{index}] custom command "
                            "would skip strict injection"
                        )
                    continue
                env = spec.get("env_vars")
                if env is None:
                    env = {}
                if not isinstance(env, dict):
                    raise ValueError(f"{role}.scheduling_spec[{index}].env_vars must be a mapping")
                env = dict(env)
                env[STRICT_AT_START_ENV] = "1" if config.mode == "strict" else "0"
                new_specs[index] = {
                    **spec,
                    "cmd": worker_command(python, config_path),
                    "env_vars": env,
                }
                changed = True
            if changed:
                rewritten[role] = dict(section, scheduling_spec=new_specs)
                roles.append(role)
        return rewritten, tuple(roles)

    def launch_command(
        self,
        *,
        python: str,
        script: str | None,
        yaml_path: Path,
        launcher: str = DEFAULT_LAUNCHER_MODULE,
    ) -> list[str]:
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
        root = OmegaConf.create(dict(document))
        rewritten = _prepare_document(document)
        section = rewritten.get("actor")
        if not isinstance(section, dict):
            return rewritten, ()
        specs = _scheduling_specs(root, "actor")
        if not isinstance(specs, list) or not specs or not isinstance(specs[0], dict):
            return rewritten, ()
        new_specs = copy.deepcopy(specs)
        updated = dict(new_specs[0])
        if updated.get("task_type") not in (None, "", "worker", "engine"):
            if config.mode == "strict":
                raise ValueError(
                    "actor.scheduling_spec[0] must be a worker for strict env injection"
                )
            return rewritten, ()
        new_specs[0] = updated
        existing = updated.get("env_vars")
        if existing is None:
            existing = {}
        if not isinstance(existing, dict):
            raise ValueError("actor.scheduling_spec[0].env_vars must be a mapping")
        existing = copy.deepcopy(existing)
        old_path = str(_select(root, "actor.scheduling_spec[0].env_vars.PYTHONPATH") or "")
        existing["PYTHONPATH"] = os.pathsep.join(
            part for part in (str(config_path.parent), old_path) if part
        )
        existing[CONFIG_ENV] = str(config_path)
        existing[STRICT_AT_START_ENV] = "1" if config.mode == "strict" else "0"
        updated["env_vars"] = existing
        rewritten["actor"] = dict(section, scheduling_spec=new_specs)
        return rewritten, ("actor",)

    def launch_command(
        self,
        *,
        python: str,
        script: str | None,
        yaml_path: Path,
        launcher: str = DEFAULT_LAUNCHER_MODULE,
    ) -> list[str]:
        """AReaL's own launcher starts the run; the hook installs inside the trainer."""
        command = [python, "-m", launcher]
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

    def launch_command(
        self,
        *,
        python: str,
        script: str | None,
        yaml_path: Path,
        launcher: str = DEFAULT_LAUNCHER_MODULE,
    ) -> list[str]:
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
