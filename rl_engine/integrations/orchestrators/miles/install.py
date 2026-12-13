# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Single-process installation entry for the miles orchestrator integration.

Miles resolves ``custom_megatron_init_path`` through
``miles.utils.function_registry.load_function`` and calls it on every Megatron
worker after Megatron init and before model construction, passing a merged
args namespace.  ``CUSTOM_MEGATRON_INIT_PATH`` is the path string in that
format and ``custom_megatron_init`` is the function it names.

Settings reach the callback two ways.  The orchestration config is the reliable
one: ``custom_megatron_init_path`` may carry a ``config`` mapping whose fields
Miles validates against ``add_arguments`` below and merges into the callback
args, so no process-inheritance assumption is involved.  The ``RL_KERNEL_*``
environment variables remain as the local fallback.  Disabled configuration
never reaches an install call, so a native worker stays native; it fails closed
when a Megatron integration is already active in this process.
"""

from __future__ import annotations

import logging
import os
from argparse import ArgumentParser
from collections.abc import Callable, Iterable
from functools import partial
from types import SimpleNamespace
from typing import Any

from rl_engine.integrations.common.state import (
    MegatronInstallTransaction,
    get_active_integration,
    megatron_installation,
)
from rl_engine.integrations.engines.train.megatron.runtime import (
    check_megatron_install_compatibility,
    initialize_from_environment,
    install_megatron_integration,
    snapshot_attention_training_args,
)
from rl_engine.integrations.orchestrators.miles.config import (
    CALLBACK_CASE_FIELDS,
    CALLBACK_ENABLED_FIELD,
    CALLBACK_READBACK_FIELD,
    MilesConfig,
    parse_flag,
)
from rl_engine.runtime.plan import configure_integration_environment

CUSTOM_MEGATRON_INIT_PATH = (
    "rl_engine.integrations.orchestrators.miles.install.custom_megatron_init"
)

_INSTALLATION_ENVIRONMENT_KEYS = (
    "RL_KERNEL_ATTENTION_CASE",
    "RL_KERNEL_FFN_CASE",
    "RL_KERNEL_LOGP_CASE",
    "RL_KERNEL_READBACK_DIR",
)

logger = logging.getLogger(__name__)


def callback_arguments(parser: ArgumentParser) -> None:
    """Declare the fields Miles validates for ``custom_megatron_init_path.config``."""

    parser.add_argument("--rl-kernel-miles-enabled", dest=CALLBACK_ENABLED_FIELD, default=None)
    for module, field in CALLBACK_CASE_FIELDS.items():
        parser.add_argument(f"--rl-kernel-{module}-case", dest=field, default=None)
    parser.add_argument("--rl-kernel-readback-dir", dest=CALLBACK_READBACK_FIELD, default=None)


def _installation_environment(
    config: MilesConfig, transaction: MegatronInstallTransaction
) -> str | None:
    """Validate and export the plan variables, rolling them back on failure."""

    readback_dir = "" if config.readback_disabled else config.readback_dir
    check_megatron_install_compatibility(config.plan, readback_dir, export_readback=True)
    before = {name: os.environ.get(name) for name in _INSTALLATION_ENVIRONMENT_KEYS}

    def restore() -> None:
        for name, value in before.items():
            if value is None:
                os.environ.pop(name, None)
            elif os.environ.get(name) != value:
                os.environ[name] = value

    transaction.add_undo(restore)
    try:
        configure_integration_environment(config.plan)
        transaction.check_owner()
        if config.readback_disabled:
            os.environ.pop("RL_KERNEL_READBACK_DIR", None)
        elif readback_dir is not None:
            os.environ["RL_KERNEL_READBACK_DIR"] = readback_dir
        transaction.check_owner()
    except BaseException:
        restore()
        raise
    return readback_dir


def _ensure_no_active_megatron_integration() -> None:
    if get_active_integration("megatron") is not None:
        raise RuntimeError(
            "miles integration is disabled but a Megatron integration is already "
            "active in this process"
        )


def _log_installation(config: MilesConfig, readback_dir: str | None) -> None:
    logger.info(
        "miles integration installed: plan=%s readback_dir=%s",
        {module: case.case_id for module, case in config.plan.cases.items()},
        readback_dir,
    )


def _install(
    resolve_config: Callable[[], MilesConfig],
    initialize: Callable[..., Any],
    *,
    log_disabled: bool = False,
) -> Any:
    with megatron_installation() as tx:
        config = resolve_config()
        if not config.enabled:
            _ensure_no_active_megatron_integration()
            if log_disabled:
                tx.before_publish = partial(
                    logger.info, "miles integration disabled; Megatron worker stays native"
                )
            return None
        readback_dir = _installation_environment(config, tx)
        integration = initialize(plan=config.plan, readback_dir=readback_dir, transaction=tx)
        tx.before_publish = partial(_log_installation, config, readback_dir)
    return integration


def custom_megatron_init(args: Any = None) -> Any:
    """Install in this Megatron worker when the callback config or environment enables it."""

    enabled = getattr(args, CALLBACK_ENABLED_FIELD, None)
    source = CALLBACK_ENABLED_FIELD
    if enabled is None:
        source = "RL_KERNEL_MILES_INTEGRATION"
        enabled = os.getenv(source, "0")
    enabled = parse_flag(enabled, source=source)
    fields: tuple[str, ...] = (CALLBACK_READBACK_FIELD,)
    if enabled:
        fields += tuple(CALLBACK_CASE_FIELDS.values())
    values = {field: getattr(args, field, None) for field in fields}
    callback = SimpleNamespace(
        **{field: str(value) for field, value in values.items() if value is not None},
        **{CALLBACK_ENABLED_FIELD: enabled},
    )
    attention_case = vars(callback).get(CALLBACK_CASE_FIELDS["attention"])
    attention_args = (
        snapshot_attention_training_args(args)
        if enabled and (attention_case is None or attention_case.strip().upper() in {"R/R", "R/P"})
        else None
    )
    return _install(
        lambda: MilesConfig.resolve(callback),
        partial(initialize_from_environment, attention_args),
        log_disabled=True,
    )


setattr(custom_megatron_init, "add_arguments", callback_arguments)


def install_from_config(
    config: MilesConfig,
    *,
    attention_classes: Iterable[type[Any]] | None = None,
    ffn_classes: Iterable[type[Any]] | None = None,
) -> Any:
    """Install the Megatron routes described by ``config`` in this process."""

    config = MilesConfig(config.enabled, config.plan, config.readback_dir, config.readback_disabled)
    attention = (
        None if not config.enabled or attention_classes is None else tuple(attention_classes)
    )
    ffn = None if not config.enabled or ffn_classes is None else tuple(ffn_classes)
    return _install(
        lambda: config,
        partial(
            install_megatron_integration,
            attention_classes=attention,
            ffn_classes=ffn,
        ),
    )


__all__ = [
    "CUSTOM_MEGATRON_INIT_PATH",
    "callback_arguments",
    "custom_megatron_init",
    "install_from_config",
]
