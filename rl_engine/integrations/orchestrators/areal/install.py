# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Single-process installation entry for the AReaL orchestrator integration.

Stock AReaL has no callback point that RL-Kernel may hook (issue #872 task 3
adds one upstream), so this module is the piece a launcher calls directly: it
turns :class:`ArealConfig` into installed Megatron routes inside one training
worker.  Nothing here imports AReaL, and with the integration off the worker
stays exactly native.

Three independent switches decide what a strict worker actually does, and this
module sets all three so they cannot disagree:

``RL_KERNEL_{ATTENTION,FFN,LOGP}_CASE``
    selected by the plan through :func:`configure_integration_environment`.
``RL_KERNEL_MODE``
    read by :func:`rl_engine.runtime.policy.strict_contract_enabled`.
``VIME_RL_KERNEL_STRICT``
    read by the selected-logprob provider itself; it never consults
    ``RL_KERNEL_MODE``, so leaving it unset would install strict routes next to
    a provider that degrades instead of failing closed.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Iterable
from typing import Any, Mapping

from rl_engine.integrations.common.readiness import selected_modules
from rl_engine.integrations.common.state import get_active_integration
from rl_engine.integrations.engines.train.megatron.runtime import (
    initialize_from_environment,
    install_megatron_integration,
)
from rl_engine.integrations.orchestrators.areal.config import ArealConfig
from rl_engine.integrations.common.layout import CANONICAL_TP_ENV, CANONICAL_VOCAB_ENV
from rl_engine.runtime.plan import configure_integration_environment

PROVIDER_STRICT_ENV = "VIME_RL_KERNEL_STRICT"

#: Read by RL-Kernel's vLLM general plugin (``register_vllm_plugin``); the plugin
#: is registered through the ``vllm.general_plugins`` entry point but stays inert
#: until this switch is on.
VLLM_INTEGRATION_ENV = "RL_KERNEL_VLLM_INTEGRATION"

#: Variables ``export_runtime_environment`` and ``export_rollout_environment``
#: own.  Snapshotted so a failed install can put the process back the way it was.
EXPORTED_ENVIRON = (
    "RL_KERNEL_MODE",
    PROVIDER_STRICT_ENV,
    VLLM_INTEGRATION_ENV,
    "RL_KERNEL_ATTENTION_CASE",
    "RL_KERNEL_FFN_CASE",
    "RL_KERNEL_LOGP_CASE",
    "RL_KERNEL_READBACK_DIR",
    CANONICAL_TP_ENV,
    CANONICAL_VOCAB_ENV,
)

logger = logging.getLogger(__name__)


def export_runtime_environment(config: ArealConfig) -> None:
    """Publish the selected policy where RL-Kernel and its child processes read it.

    Exporting before installing matters: a rollout worker spawned later inherits
    these values, so the two sides of one run cannot end up on different routes.
    """
    os.environ["RL_KERNEL_MODE"] = config.policy_mode
    os.environ[PROVIDER_STRICT_ENV] = "1" if config.provider_strict else "0"
    configure_integration_environment(config.plan, readback_dir=config.readback_dir)
    _publish_canonical(config)


def _publish_canonical(config: ArealConfig) -> None:
    """Write the canonical layout this run derived, or clear one that no longer applies.

    Both strict sites default the canonical TP to their own physical TP, so an
    inherited value is not harmless: it is the difference between one tree and
    two.  Publishing from the configuration -- and removing the variable when the
    configuration has nothing to say -- keeps a stale shell from deciding it.
    """
    for name, value in (
        (CANONICAL_TP_ENV, config.canonical_tp),
        (CANONICAL_VOCAB_ENV, config.canonical_vocab_size),
    ):
        if value is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = str(value)


def _snapshot_environ() -> dict[str, str | None]:
    return {name: os.environ.get(name) for name in EXPORTED_ENVIRON}


def _restore_environ(snapshot: Mapping[str, str | None]) -> None:
    for name, value in snapshot.items():
        if value is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = value


def install_from_config(
    config: ArealConfig,
    *,
    attention_classes: Iterable[type[Any]] | None = None,
    ffn_classes: Iterable[type[Any]] | None = None,
    args: Any = None,
) -> Any:
    """Install the Megatron routes described by ``config`` in this process.

    Two install paths, one behaviour: with no explicit classes the call goes
    through the same public entry point the Vime integration uses (which also
    applies the process-wide compatibility steps that entry owns); with explicit
    classes it installs the plan against those classes only.  Tests use the
    latter to exercise routing without a Megatron checkout.
    """
    if not config.enabled:
        if get_active_integration("megatron") is not None:
            raise RuntimeError(
                f"{__name__}: the AReaL integration is off but a Megatron "
                "integration is already active in this process"
            )
        logger.info("AReaL integration off; the Megatron worker stays native")
        return None

    logger.info(
        "AReaL integration installing: mode=%s cases=%s readback_dir=%s",
        config.mode,
        {module: case.case_id for module, case in config.plan.cases.items()},
        config.readback_dir,
    )

    snapshot = _snapshot_environ()
    export_runtime_environment(config)
    try:
        if attention_classes is None and ffn_classes is None:
            integration = initialize_from_environment(args)
        else:
            integration = install_megatron_integration(
                config.plan,
                attention_classes=attention_classes,
                ffn_classes=ffn_classes,
            )
        assert_installation_ready(config, integration)
    except ModuleNotFoundError as error:
        # A strict install reaches for megatron APIs this integration does not own.
        # When the pinned megatron lacks one, the bare ModuleNotFoundError reads
        # like our bug; say what it actually means instead.
        _restore_environ(snapshot)
        if error.name and "linear_cross_entropy" in error.name:
            raise RuntimeError(
                "strict routes need megatron.core.transformer.linear_cross_entropy, which "
                f"this megatron-core does not ship ({error.name}). Run this stack with "
                "mode=observe, or use a megatron-core that provides that module."
            ) from error
        raise
    except BaseException:
        # A fail-closed install must not leave the process advertising a policy
        # it never installed: a caller that catches the error would otherwise
        # keep a strict environment with native routes.
        _restore_environ(snapshot)
        raise
    logger.info("AReaL integration installed in pid=%d", os.getpid())
    return integration


def assert_installation_ready(config: ArealConfig, integration: Any) -> None:
    """Fail at startup if a selected route was not hooked.

    This is the half of strict readiness that can be decided before anything
    runs: "the route is installed in this process".  Whether it *executed* is a
    later question, decided by
    :func:`rl_engine.integrations.orchestrators.areal.verify.check_directory` over
    the readbacks, because at this point no forward has happened yet.
    """
    if integration is None:
        raise RuntimeError("AReaL integration is enabled but nothing was installed")
    readback = integration.readback()
    hooks = readback.get("installed_hooks", {}) or {}
    missing = [module for module in selected_modules(readback) if module not in hooks]
    if missing:
        raise RuntimeError(
            "AReaL integration is not ready: selected route(s) not installed: " + ", ".join(missing)
        )


def export_rollout_environment(config: ArealConfig) -> dict[str, str]:
    """Values the rollout side needs, for the process that starts the vLLM servers.

    AReaL starts vLLM servers with ``os.environ.copy()`` of the launching process
    (``areal.infra.launcher.vllm_server.launch_server_cmd``), while training
    workers get a whitelisted environment.  So this half of the configuration has
    to live in the launcher's environment, and the returned mapping is what the
    wrapper adds before starting AReaL.

    Off returns an empty mapping: an off run must behave like stock AReaL even if
    the shell that started it still carries stale RL-Kernel variables.
    """
    if not config.enabled:
        return {}
    values = {
        VLLM_INTEGRATION_ENV: "1",
        "RL_KERNEL_MODE": config.policy_mode,
        PROVIDER_STRICT_ENV: "1" if config.provider_strict else "0",
        "RL_KERNEL_ATTENTION_CASE": config.plan.cases["attention"].case_id,
        "RL_KERNEL_FFN_CASE": config.plan.cases["ffn"].case_id,
        "RL_KERNEL_LOGP_CASE": config.plan.cases["logp"].case_id,
    }
    if config.readback_dir:
        values["RL_KERNEL_READBACK_DIR"] = config.readback_dir
    # One number, both channels: the worker reads the same value from its JSON, so
    # a rollout server and a training worker cannot reduce in different trees.
    if config.canonical_tp is not None:
        values[CANONICAL_TP_ENV] = str(config.canonical_tp)
    if config.canonical_vocab_size is not None:
        values[CANONICAL_VOCAB_ENV] = str(config.canonical_vocab_size)
    return values


__all__ = [
    "PROVIDER_STRICT_ENV",
    "assert_installation_ready",
    "VLLM_INTEGRATION_ENV",
    "export_rollout_environment",
    "export_runtime_environment",
    "install_from_config",
]
