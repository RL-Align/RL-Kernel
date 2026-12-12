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
from typing import Any

from rl_engine.integrations.common.state import get_active_integration
from rl_engine.integrations.engines.train.megatron.runtime import (
    initialize_from_environment,
    install_megatron_integration,
    megatron_install_transaction,
)
from rl_engine.integrations.orchestrators.areal.config import ArealConfig
from rl_engine.runtime.plan import apply_environment_updates, integration_environment_updates

PROVIDER_STRICT_ENV = "VIME_RL_KERNEL_STRICT"

logger = logging.getLogger(__name__)


def _runtime_environment_updates(config: ArealConfig | None) -> dict[str, str | None]:
    enabled = config is not None and config.enabled
    strict = config is not None and config.provider_strict
    return {
        **integration_environment_updates(
            config.plan if config is not None and enabled else None,
            readback_dir=config.readback_dir if config is not None and enabled else None,
        ),
        "RL_KERNEL_MODE": config.policy_mode if config is not None and enabled else None,
        PROVIDER_STRICT_ENV: ("1" if strict else "0") if enabled else None,
        **{
            name: os.environ.get(name) if strict else None
            for name in (
                "RL_KERNEL_STRICT_CANONICAL_TP",
                "RL_KERNEL_STRICT_CANONICAL_VOCAB_SIZE",
            )
        },
    }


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


__all__ = ["PROVIDER_STRICT_ENV", "export_runtime_environment", "install_from_config"]
