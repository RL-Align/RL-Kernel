# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Single-process installation entry for the AReaL orchestrator integration.

Stock AReaL has no callback point that RL-Kernel may hook (issue #872 task 3
adds one upstream), so this module is the piece a launcher calls directly: it
turns :class:`ArealConfig` into installed Megatron routes inside one training
worker.  Nothing here imports AReaL, and with the integration off the worker
runs the ``off`` selection: every group native and no strict-only behavior.

The exported environment has one source per field, mirroring
:func:`rl_engine.runtime.consistency.configure_consistency_environment`:

``RL_KERNEL_{ATTENTION,FFN,LOGP}_CASE``
    selected by the consistency selection's integration plan through
    :func:`integration_environment_updates`.
``RL_KERNEL_MODE`` and ``RL_KERNEL_CONSISTENCY``
    exported from the same selection for every mode, ``off`` included, so
    :func:`rl_engine.runtime.policy.rl_kernel_mode_policy` reports off instead
    of its absent-variable ``strict`` default.  They are applied as a mapping
    instead of through that helper because the install transaction below must
    snapshot every managed variable for rollback.
``RL_KERNEL_READBACK_DIR``
    owned by this adapter: exported when configured, removed otherwise, so a
    mode switch never leaves a stale directory behind.
Strict-only toggles
    ``VIME_RL_KERNEL_STRICT``, ``RL_KERNEL_STRICT_CANONICAL_{TP,VOCAB_SIZE}``,
    ``RL_KERNEL_MEGATRON_STRICT_MOE`` and ``RL_KERNEL_CANONICAL_CP_GRAD`` --
    the last two are read by :func:`initialize_from_environment` -- exist only
    under ``strict``: strict passes the launcher's values through, observe and
    off remove them so no strict-only operator survives a mode switch.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Iterable
from typing import Any

from rl_engine.integrations.common.state import get_active_integration
from rl_engine.integrations.engines.train.megatron.runtime import (
    discard_staged_megatron_install,
    initialize_from_environment,
    install_megatron_integration,
    megatron_install_transaction,
    staged_megatron_install,
)
from rl_engine.integrations.orchestrators.areal.config import ArealConfig
from rl_engine.runtime.consistency import CONSISTENCY_ENV
from rl_engine.runtime.plan import apply_environment_updates, integration_environment_updates

PROVIDER_STRICT_ENV = "VIME_RL_KERNEL_STRICT"

VLLM_INTEGRATION_ENV = "RL_KERNEL_VLLM_INTEGRATION"

#: Toggles that only mean something under ``strict``.  ``initialize_from_environment``
#: reads the Megatron MoE and canonical-CP switches, so leaving them set outside
#: strict would silently install strict-only operators.
_STRICT_ONLY_TOGGLES = (
    "RL_KERNEL_STRICT_CANONICAL_TP",
    "RL_KERNEL_STRICT_CANONICAL_VOCAB_SIZE",
    "RL_KERNEL_MEGATRON_STRICT_MOE",
    "RL_KERNEL_CANONICAL_CP_GRAD",
)

logger = logging.getLogger(__name__)


def _runtime_environment_updates(
    config: ArealConfig | None, *, rollout: bool = False
) -> dict[str, str | None]:
    if config is None:
        # The managed-name shape for "nothing configured": the off selection.
        config = ArealConfig(mode="off")
    strict = config.provider_strict
    updates: dict[str, str | None] = {
        **integration_environment_updates(config.plan),
        "RL_KERNEL_MODE": config.policy_mode,
        CONSISTENCY_ENV: config.consistency_environment,
        "RL_KERNEL_READBACK_DIR": config.readback_dir,
        PROVIDER_STRICT_ENV: "1" if strict else None,
        VLLM_INTEGRATION_ENV: "1" if config.enabled and rollout else None,
    }
    updates.update(
        {
            name: os.environ.get(name) if strict else None
            for name in _STRICT_ONLY_TOGGLES
        }
    )
    return updates


EXPORTED_ENVIRON = tuple(_runtime_environment_updates(None))


def export_runtime_environment(config: ArealConfig) -> None:
    """Publish the selected policy where RL-Kernel and its child processes read it."""
    apply_environment_updates(os.environ, _runtime_environment_updates(config))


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
    with megatron_install_transaction() as transaction:
        updates = _runtime_environment_updates(config)
        snapshot = {name: os.environ.get(name) for name in updates}
        transaction.on_rollback(lambda: apply_environment_updates(os.environ, snapshot))
        if not config.enabled:
            if get_active_integration("megatron") is not None:
                raise RuntimeError(
                    f"{__name__}: the AReaL integration is off but a Megatron "
                    "integration is already active in this process"
                )
            if staged_megatron_install() is not None:
                # Last call wins: undo the staged install here, because a
                # savepoint's exception handler would restore the very
                # integration this discard drops -- and an enclosing
                # transaction that exits without error would then commit it.
                discard_staged_megatron_install()
                logger.warning(
                    "AReaL integration off; discarded the Megatron install "
                    "staged on the enclosing transaction"
                )
            apply_environment_updates(os.environ, updates)
            logger.info("AReaL integration off; the Megatron worker stays native")
            return None

        logger.info(
            "AReaL integration installing: mode=%s cases=%s readback_dir=%s",
            config.mode,
            {module: case.case_id for module, case in config.plan.cases.items()},
            config.readback_dir,
        )

        apply_environment_updates(os.environ, updates)
        if attention_classes is None and ffn_classes is None:
            integration = initialize_from_environment(args)
        else:
            integration = install_megatron_integration(
                config.plan,
                attention_classes=attention_classes,
                ffn_classes=ffn_classes,
            )
    logger.info("AReaL integration installed in pid=%d", os.getpid())
    return integration


def export_rollout_environment(config: ArealConfig) -> dict[str, str]:
    """Return the explicit additions to the launcher's rollout environment."""
    if not config.enabled:
        return {}
    return {
        name: value
        for name, value in _runtime_environment_updates(config, rollout=True).items()
        if value is not None
    }


__all__ = [
    "PROVIDER_STRICT_ENV",
    "VLLM_INTEGRATION_ENV",
    "export_rollout_environment",
    "export_runtime_environment",
    "install_from_config",
]
