# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""How the integration is attached to AReaL, behind a replaceable strategy.

Issue #872 asks for a launch wrapper first and for AReaL's own hooks later:
``cmd`` and ``env`` attach from outside AReaL on pinned stock AReaL, while
``native`` targets AReaL's ``areal.megatron_numerics_backends`` entry-point hook
alongside per-role rollout ``SchedulingSpec.env_vars``. Every run records which
strategy produced it.

The interface is deliberately narrow -- it can rewrite a configuration document,
say whether a worker entry is needed, and build the launch command. Anything
framework-specific belongs in the strategy, so adding or replacing an attachment
mechanism touches one class instead of the launcher.
"""

from __future__ import annotations

import copy
import logging
import os
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path
from typing import Any, Mapping, Protocol, runtime_checkable

from rl_engine.integrations.orchestrators.areal.bootstrap import CONFIG_ENV
from rl_engine.integrations.orchestrators.areal.config import NUMERICS_BACKEND_NAME, ArealConfig
from rl_engine.integrations.orchestrators.areal.install import export_rollout_environment
from rl_engine.integrations.orchestrators.areal.topology import (
    resolve_reference,
    resolve_reference_chain,
)
from rl_engine.integrations.orchestrators.areal.worker_entry import (
    CONFIG_FLAG,
    DEFAULT_SERVER_MODULE,
)

logger = logging.getLogger(__name__)

#: Roles whose training configuration this integration may rewrite. ``ref`` shares
#: the actor configuration in AReaL examples; it is rewritten only when it defines
#: its own independent spec or Megatron config.
TRAINING_ROLES = ("actor", "ref")

WORKER_ENTRY_MODULE = "rl_engine.integrations.orchestrators.areal.worker_entry"

#: AReaL's SPMD launcher (kept here to avoid importing launch.py, which imports us).
DEFAULT_LAUNCHER_MODULE = "areal.infra.launcher.local"
SINGLE_CONTROLLER_SCHEDULER = "local"

DEFAULT_CHUNKED_LOGITS_SIZE = 1024
STRICT_AT_START_ENV = "RL_KERNEL_AREAL_STRICT_AT_START"

#: Strategies selectable from the command line. ``auto`` resolves to what the
#: pinned AReaL can actually do, which today is the wrapper.
STRATEGIES = ("auto", "cmd", "env", "native", "sitecustomize")

_NON_MEGATRON_BACKENDS = frozenset({"archon", "deepspeed", "fsdp", "hf", "huggingface"})


def worker_command(python: str, config_path: Path) -> str:
    """The command that installs routes, then serves, inside a training worker."""
    return f"{python} -m {WORKER_ENTRY_MODULE} {CONFIG_FLAG} {config_path}"


def single_controller_command(*, python: str, script: str | None, yaml_path: Path) -> list[str]:
    """Single controller: the training script runs directly, workers come from the config."""
    if not script:
        raise ValueError(
            "the single-controller entry needs --script: the training script is started "
            "directly, not through AReaL's launcher"
        )
    return [python, script, "--config", str(yaml_path)]


def spmd_launcher_command(
    *,
    python: str,
    script: str | None,
    yaml_path: Path,
    launcher: str = DEFAULT_LAUNCHER_MODULE,
) -> list[str]:
    """AReaL's SPMD launcher starts the run and passes the rewritten config through."""
    command = [python, "-m", launcher or DEFAULT_LAUNCHER_MODULE]
    if script:
        command.append(script)
    return command + ["--config", str(yaml_path)]


def _merge_env_vars(
    spec: Mapping[str, Any],
    updates: Mapping[str, str],
    *,
    prepend_pythonpath: str | None = None,
) -> dict[str, Any]:
    """Return a copy of ``spec`` with ``updates`` merged into ``env_vars``."""
    updated = dict(spec)
    raw_env = updated.get("env_vars")
    if raw_env is None:
        env_vars: dict[str, Any] = {}
    elif isinstance(raw_env, Mapping):
        env_vars = dict(raw_env)
    else:
        raise ValueError(
            f"scheduling_spec env_vars must be a mapping; got {type(raw_env).__name__}"
        )
    if prepend_pythonpath:
        old_path = str(env_vars.get("PYTHONPATH") or "")
        env_vars["PYTHONPATH"] = os.pathsep.join(
            part for part in (prepend_pythonpath, old_path) if part
        )
    env_vars.update(updates)
    updated["env_vars"] = env_vars
    return updated


def _rewrite_specs(
    specs: Sequence[Any],
    transform: Callable[[Mapping[str, Any]], dict[str, Any]],
) -> tuple[list[Any], bool]:
    """Apply ``transform`` to each mapping entry in a ``scheduling_spec`` list."""
    new_specs: list[Any] = []
    changed = False
    for spec in specs:
        if not isinstance(spec, Mapping):
            new_specs.append(spec)
            continue
        new_specs.append(transform(spec))
        changed = True
    return new_specs, changed


def _rewrite_training_specs(
    document: Mapping[str, Any],
    roles: Iterable[str],
    transform: Callable[[Mapping[str, Any]], dict[str, Any]],
) -> tuple[dict[str, Any], tuple[str, ...]]:
    """Copy ``document`` and rewrite ``scheduling_spec`` for roles that define their own."""
    rewritten = dict(document)
    changed_roles: list[str] = []
    for role in roles:
        section = rewritten.get(role)
        if not isinstance(section, Mapping):
            continue
        specs = section.get("scheduling_spec")
        if not isinstance(specs, list):
            continue
        new_specs, changed = _rewrite_specs(specs, transform)
        if changed:
            updated_section = dict(section)
            updated_section["scheduling_spec"] = new_specs
            rewritten[role] = updated_section
            changed_roles.append(role)
    return rewritten, tuple(changed_roles)


def _shares_spec_identity(candidate: Any, target: Any) -> bool:
    """Whether ``candidate`` and ``target`` share a list or spec dict via YAML anchors."""
    if candidate is target:
        return True
    if not isinstance(candidate, list) or not isinstance(target, list):
        return False
    target_ids = {id(item) for item in target if isinstance(item, Mapping)}
    return any(id(item) in target_ids for item in candidate if isinstance(item, Mapping))


def _detach_rollout_alias(
    rewritten: dict[str, Any],
    original: Mapping[str, Any],
    rewritten_roles: Iterable[str],
) -> None:
    """Break ``rollout.scheduling_spec`` aliasing before training env vars reach rollout."""
    rollout = rewritten.get("rollout")
    if not isinstance(rollout, Mapping) or "scheduling_spec" not in rollout:
        return
    raw_specs = rollout.get("scheduling_spec")
    role_set = set(rewritten_roles)
    if not role_set:
        return

    if isinstance(raw_specs, str):
        chain, resolved = resolve_reference_chain(original, raw_specs, allow_unresolved=True)
        if any(step.split(".", 1)[0] in role_set for step in chain):
            if isinstance(resolved, str):
                resolved = resolve_reference(original, raw_specs)
            rollout_copy = dict(rollout)
            rollout_copy["scheduling_spec"] = copy.deepcopy(resolved)
            rewritten["rollout"] = rollout_copy
        return

    for role in role_set:
        orig_section = original.get(role)
        if not isinstance(orig_section, Mapping):
            continue
        orig_specs = orig_section.get("scheduling_spec")
        if orig_specs is not None and _shares_spec_identity(raw_specs, orig_specs):
            rollout_copy = dict(rollout)
            rollout_copy["scheduling_spec"] = copy.deepcopy(raw_specs)
            rewritten["rollout"] = rollout_copy
            return


def _is_megatron_role(document: Mapping[str, Any], section: Mapping[str, Any]) -> bool:
    """Return whether a training role uses Megatron rather than an HF-only backend."""
    raw_backend = section.get("backend")
    if raw_backend is not None:
        resolved_backend = resolve_reference(document, raw_backend)
        if resolved_backend is not None:
            text = str(resolved_backend).strip().lower()
            prefix = text.partition(":")[0].partition("[")[0].strip()
            if prefix == "megatron":
                return True
            if ":" in text or prefix in _NON_MEGATRON_BACKENDS:
                return False
    return section.get("megatron") is not None


def _rewrite_native_training_role(
    rewritten: dict[str, Any],
    original: Mapping[str, Any],
    role: str,
    config: ArealConfig,
    rewritten_roles: Sequence[str],
) -> bool:
    """Attach native ``numerics_backend`` settings to a Megatron training role."""
    section = original.get(role)
    if not isinstance(section, Mapping):
        return False
    if not _is_megatron_role(original, section):
        return False

    raw_megatron = section.get("megatron")
    if role == "ref" and "actor" in rewritten_roles:
        chain, _ = resolve_reference_chain(original, raw_megatron, allow_unresolved=True)
        if "actor.megatron" in chain:
            return False

    if raw_megatron is None:
        megatron: dict[str, Any] = {}
    else:
        resolved_megatron = resolve_reference(original, raw_megatron)
        if resolved_megatron is None:
            megatron = {}
        elif not isinstance(resolved_megatron, Mapping):
            raise ValueError(
                f"{role}.megatron must be a mapping; got {type(resolved_megatron).__name__}"
            )
        else:
            megatron = copy.deepcopy(dict(resolved_megatron))

    existing_backend = megatron.get("numerics_backend")
    if existing_backend is not None and existing_backend != NUMERICS_BACKEND_NAME:
        raise ValueError(
            f"{role}.megatron.numerics_backend is already set to {existing_backend!r}; "
            f"expected {NUMERICS_BACKEND_NAME!r} or unset"
        )
    megatron["numerics_backend"] = NUMERICS_BACKEND_NAME
    megatron["numerics_options"] = config.to_numerics_options()

    if config.mode == "strict":
        if megatron.get("entropy_requires_grad") is True:
            raise ValueError(
                f"{role}.megatron.entropy_requires_grad=True is incompatible with strict "
                "chunked logits"
            )
        chunked = megatron.get("enable_chunked_logits")
        if chunked is False:
            raise ValueError(
                f"{role}.megatron.enable_chunked_logits=False conflicts with strict mode"
            )
        if chunked is not None and not isinstance(chunked, bool):
            raise ValueError(
                f"{role}.megatron.enable_chunked_logits must be a boolean; got {chunked!r}"
            )
        megatron["enable_chunked_logits"] = True

        chunk_size = megatron.get("lm_head_loss_chunk_size")
        if chunk_size is None or chunk_size == 0:
            if isinstance(chunk_size, bool):
                raise ValueError(
                    f"{role}.megatron.lm_head_loss_chunk_size must be an integer; "
                    f"got {chunk_size!r}"
                )
            megatron["lm_head_loss_chunk_size"] = DEFAULT_CHUNKED_LOGITS_SIZE
        else:
            if isinstance(chunk_size, bool) or not isinstance(chunk_size, int):
                raise ValueError(
                    f"{role}.megatron.lm_head_loss_chunk_size must be an integer; "
                    f"got {chunk_size!r}"
                )
            if chunk_size < 0:
                raise ValueError(
                    f"{role}.megatron.lm_head_loss_chunk_size must be positive in strict mode; "
                    f"got {chunk_size}"
                )

    updated_section = dict(section)
    updated_section["megatron"] = megatron
    rewritten[role] = updated_section
    return True


def _rewrite_native_rollout(
    rewritten: dict[str, Any],
    original: Mapping[str, Any],
    rollout_env: Mapping[str, str],
) -> bool:
    """Materialize or copy-on-write ``rollout.scheduling_spec`` with rollout env vars."""
    rollout = original.get("rollout")
    if not isinstance(rollout, Mapping):
        return False

    if "scheduling_spec" not in rollout or rollout["scheduling_spec"] is None:
        new_specs: list[Any] = [
            {"cmd": f"python -m {DEFAULT_SERVER_MODULE}", "env_vars": dict(rollout_env)}
        ]
    else:
        raw_specs = rollout["scheduling_spec"]
        if isinstance(raw_specs, str):
            resolved = resolve_reference(original, raw_specs)
        else:
            resolved = raw_specs
        if not isinstance(resolved, list):
            raise ValueError(
                f"rollout.scheduling_spec must be a list of specs; got {type(resolved).__name__}"
            )
        if not resolved:
            raise ValueError("rollout.scheduling_spec must not be empty")
        copied_specs = copy.deepcopy(resolved)
        new_specs, changed = _rewrite_specs(
            copied_specs, lambda spec: _merge_env_vars(spec, rollout_env)
        )
        if not changed:
            raise ValueError("rollout.scheduling_spec must contain mapping entries")

    rollout_copy = dict(rollout)
    rollout_copy["scheduling_spec"] = new_specs
    rewritten["rollout"] = rollout_copy
    return True


def validate_off_backend(document: Mapping[str, Any]) -> None:
    """Reject an explicitly configured RL-Kernel backend in an off run."""
    for role in TRAINING_ROLES:
        section = document.get(role)
        if not isinstance(section, Mapping):
            continue
        _, megatron = resolve_reference_chain(
            document, section.get("megatron"), allow_unresolved=True
        )
        if isinstance(megatron, Mapping):
            _, backend = resolve_reference_chain(
                document, megatron.get("numerics_backend"), allow_unresolved=True
            )
            if backend == NUMERICS_BACKEND_NAME:
                raise ValueError(
                    f"{role}.megatron.numerics_backend={NUMERICS_BACKEND_NAME!r} conflicts "
                    "with off mode"
                )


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

    def launch_command(
        self,
        *,
        python: str,
        script: str | None,
        yaml_path: Path,
        scheduler_type: str | None = None,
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
        return _rewrite_training_specs(
            document,
            TRAINING_ROLES,
            lambda spec: {**spec, "cmd": worker_command(python, config_path)},
        )

    def worker_entry_module(self) -> str | None:
        return WORKER_ENTRY_MODULE

    def launch_command(
        self,
        *,
        python: str,
        script: str | None,
        yaml_path: Path,
        scheduler_type: str | None = None,
        launcher: str = DEFAULT_LAUNCHER_MODULE,
    ) -> list[str]:
        """Single controller: the training script runs directly, workers come from the config."""
        return single_controller_command(python=python, script=script, yaml_path=yaml_path)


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
        env = {CONFIG_ENV: str(config_path)}
        if config.mode == "strict":
            env[STRICT_AT_START_ENV] = "1"
        rewritten, roles = _rewrite_training_specs(
            document,
            TRAINING_ROLES,
            lambda spec: _merge_env_vars(spec, env, prepend_pythonpath=str(config_path.parent)),
        )
        _detach_rollout_alias(rewritten, document, roles)
        return rewritten, roles

    def worker_entry_module(self) -> str | None:
        return None

    def launch_command(
        self,
        *,
        python: str,
        script: str | None,
        yaml_path: Path,
        scheduler_type: str | None = None,
        launcher: str = DEFAULT_LAUNCHER_MODULE,
    ) -> list[str]:
        """AReaL's own launcher starts the run; the hook installs inside the trainer."""
        return spmd_launcher_command(
            python=python, script=script, yaml_path=yaml_path, launcher=launcher
        )


class NativeHookInjection:
    """Attach through AReaL's ``areal.megatron_numerics_backends`` entry-point hook.

    Writes ``numerics_backend`` and ``numerics_options`` onto Megatron training
    roles (plus chunked-logits flags in ``strict`` mode) and injects rollout
    environment variables into ``rollout.scheduling_spec[*].env_vars`` without
    touching training ``scheduling_spec`` or emitting ``sitecustomize.py``.
    """

    name = "native"

    def rewrite(
        self,
        document: Mapping[str, Any],
        *,
        config: ArealConfig,
        python: str,
        config_path: Path,
        rollout_environment: Mapping[str, str] | None = None,
    ) -> tuple[dict, tuple[str, ...]]:
        if not config.enabled:
            validate_off_backend(document)
            return dict(document), ()

        rewritten = dict(document)
        roles: list[str] = []
        for role in TRAINING_ROLES:
            if _rewrite_native_training_role(rewritten, document, role, config, roles):
                roles.append(role)

        rollout_env = (
            export_rollout_environment(config)
            if rollout_environment is None
            else dict(rollout_environment)
        )
        if _rewrite_native_rollout(rewritten, document, rollout_env):
            roles.append("rollout")
        return rewritten, tuple(roles)

    def worker_entry_module(self) -> str | None:
        return None

    def launch_command(
        self,
        *,
        python: str,
        script: str | None,
        yaml_path: Path,
        scheduler_type: str | None = None,
        launcher: str = DEFAULT_LAUNCHER_MODULE,
    ) -> list[str]:
        if scheduler_type == SINGLE_CONTROLLER_SCHEDULER:
            return single_controller_command(python=python, script=script, yaml_path=yaml_path)
        return spmd_launcher_command(
            python=python, script=script, yaml_path=yaml_path, launcher=launcher
        )


def select_injection(strategy: str = "cmd") -> Injection:
    """Resolve a strategy name. ``auto`` picks what the pinned AReaL supports."""
    normalized = str(strategy).strip().lower()
    if normalized not in STRATEGIES:
        raise ValueError(f"injection must be one of {', '.join(STRATEGIES)}; got {strategy!r}")
    if normalized == "native":
        return NativeHookInjection()
    if normalized in {"env", "sitecustomize"}:
        return EnvHookInjection()
    if normalized == "auto":
        # Pinned stock AReaL (b7ae4034) has no areal.megatron_numerics_backends hook,
        # so auto keeps CmdInjection here while launch.py routes SPMD configs to env.
        logger.debug("injection=auto resolved to cmd on the pinned AReaL")
        return CmdInjection()
    return CmdInjection()


__all__ = [
    "DEFAULT_CHUNKED_LOGITS_SIZE",
    "DEFAULT_LAUNCHER_MODULE",
    "NUMERICS_BACKEND_NAME",
    "SINGLE_CONTROLLER_SCHEDULER",
    "STRATEGIES",
    "TRAINING_ROLES",
    "WORKER_ENTRY_MODULE",
    "CmdInjection",
    "EnvHookInjection",
    "Injection",
    "NativeHookInjection",
    "select_injection",
    "single_controller_command",
    "spmd_launcher_command",
    "worker_command",
]
