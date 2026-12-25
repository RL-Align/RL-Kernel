# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Single-process installation entry for the AReaL orchestrator integration.

The AReaL numerics backend calls this module to install Megatron routes
from ArealConfig inside a training worker. The launcher can also call it
directly. This module does not import AReaL, and with the integration off the
worker runs the ``off`` selection: every group native and no strict-only
behavior.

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
    ``VIME_RL_KERNEL_STRICT``, ``RL_KERNEL_MEGATRON_STRICT_MOE`` and
    ``RL_KERNEL_CANONICAL_CP_GRAD`` -- the last two are read by
    :func:`initialize_from_environment` -- exist only under ``strict``: strict
    passes the launcher's values through, the other modes remove them so no
    strict-only operator survives a mode switch.
Reduction layout
    ``RL_KERNEL_STRICT_CANONICAL_{TP,VOCAB_SIZE}`` and the rollout vocabulary
    pair are exported when a selected kernel needs them: strict, and relaxed
    with G4 or G5.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Callable, Iterable
from typing import Any

from rl_engine.integrations.common.layout import CANONICAL_TP_ENV, CANONICAL_VOCAB_ENV
from rl_engine.integrations.common.readiness import selected_modules
from rl_engine.integrations.common.state import get_active_integration
from rl_engine.integrations.engines.train.megatron.runtime import (
    discard_staged_megatron_install,
    initialize_from_environment,
    install_megatron_integration,
    megatron_install_transaction,
    staged_megatron_install,
)
from rl_engine.integrations.orchestrators.areal.config import (
    CANONICAL_VOCAB_FIELD,
    PADDED_VOCAB_ENV,
    REAL_VOCAB_ENV,
    REAL_VOCAB_FIELD,
    ArealConfig,
    check_vocab_layout,
)
from rl_engine.integrations.orchestrators.areal.consistency_stats import (
    install_consistency_stats_fallback,
)
from rl_engine.runtime.consistency import CONSISTENCY_ENV
from rl_engine.runtime.groups import OperatorGroup
from rl_engine.runtime.plan import apply_environment_updates, integration_environment_updates

PROVIDER_STRICT_ENV = "VIME_RL_KERNEL_STRICT"

#: Read by RL-Kernel's vLLM general plugin (``register_vllm_plugin``); the plugin
#: is registered through the ``vllm.general_plugins`` entry point but stays inert
#: until this switch is on.
VLLM_INTEGRATION_ENV = "RL_KERNEL_VLLM_INTEGRATION"

#: Toggles that only mean something under ``strict``.  ``initialize_from_environment``
#: reads the Megatron MoE and canonical-CP switches, so leaving them set outside
#: strict would silently install strict-only operators.
_STRICT_ONLY_TOGGLES = (
    "RL_KERNEL_MEGATRON_STRICT_MOE",
    "RL_KERNEL_CANONICAL_CP_GRAD",
)

logger = logging.getLogger(__name__)
_AREAL_CONFIG_ATTR = "_rl_kernel_areal_config"


def _runtime_environment_updates(
    config: ArealConfig | None, *, rollout: bool = False
) -> dict[str, str | None]:
    if config is None:
        # The managed-name shape for "nothing configured": the off selection.
        config = ArealConfig(mode="off")
    strict = config.provider_strict
    layout = config.requires_canonical_layout
    canonical_tp = config.canonical_tp if layout else None
    canonical_vocab = config.canonical_vocab_size if layout else None
    real_vocab = config.real_vocab_size if layout else None
    if rollout and real_vocab is not None:
        if canonical_vocab is None:
            raise ValueError(
                f"{REAL_VOCAB_FIELD}={real_vocab} needs {CANONICAL_VOCAB_FIELD}, the "
                "padded vocabulary the rollout LM head is built at"
            )
        check_vocab_layout(real_vocab, canonical_vocab)

    updates: dict[str, str | None] = {
        **integration_environment_updates(config.plan),
        "RL_KERNEL_MODE": config.policy_mode,
        CONSISTENCY_ENV: config.consistency_environment,
        "RL_KERNEL_READBACK_DIR": config.readback_dir,
        PROVIDER_STRICT_ENV: "1" if strict else None,
        VLLM_INTEGRATION_ENV: "1" if config.enabled and rollout else None,
        CANONICAL_TP_ENV: str(canonical_tp) if canonical_tp is not None else None,
        CANONICAL_VOCAB_ENV: str(canonical_vocab) if canonical_vocab is not None else None,
        REAL_VOCAB_ENV: str(real_vocab) if real_vocab is not None else None,
        PADDED_VOCAB_ENV: (
            str(canonical_vocab) if real_vocab is not None and canonical_vocab is not None else None
        ),
    }
    updates.update(
        {name: os.environ.get(name) if strict else None for name in _STRICT_ONLY_TOGGLES}
    )
    return updates


EXPORTED_ENVIRON = tuple(_runtime_environment_updates(None))


def export_runtime_environment(config: ArealConfig) -> None:
    """Publish the selected policy where RL-Kernel and its child processes read it."""
    apply_environment_updates(os.environ, _runtime_environment_updates(config))


def _apply_install_environment(
    config: ArealConfig, on_rollback: Callable[[Callable[[], None]], None]
) -> None:
    updates = _runtime_environment_updates(config)
    snapshot = {name: os.environ.get(name) for name in updates}
    on_rollback(lambda: apply_environment_updates(os.environ, snapshot))
    apply_environment_updates(os.environ, updates)


def install_from_config(
    config: ArealConfig,
    *,
    attention_classes: Iterable[type[Any]] | None = None,
    ffn_classes: Iterable[type[Any]] | None = None,
    args: Any = None,
    patch_logp_output_layer: bool = True,
    hook_logp_id: str | None = None,
    assert_logp_hook: bool = True,
) -> Any:
    """Install the Megatron routes described by ``config`` in this process.

    Two install paths, one behaviour: with no explicit classes the call goes
    through the same public entry point the Vime integration uses (which also
    applies the process-wide compatibility steps that entry owns); with explicit
    classes it installs the plan against those classes only.  Tests use the
    latter to exercise routing without a Megatron checkout.

    ``patch_logp_output_layer`` and ``hook_logp_id`` reach the Megatron installer
    only when set away from their defaults, so the default call is exactly the
    one above.  ``assert_logp_hook=False`` is for a host that binds the LM-head
    log-probability function after the model is built (AReaL's
    ``lm_head_logprobs_fn``): every other selected route is asserted here, and
    the logp route is left to that hook.
    """
    try:
        install_consistency_stats_fallback()
    except Exception as error:
        logger.warning("AReaL consistency stats fallback install failed: %s", error)
    expected_modules = None if assert_logp_hook else ("attention", "ffn")
    with megatron_install_transaction() as transaction:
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
            _apply_install_environment(config, transaction.on_rollback)
            logger.info("AReaL integration off; the Megatron worker stays native")
            return None

        existing = staged_megatron_install() or get_active_integration("megatron")
        if existing is not None:
            installed_config = getattr(existing, _AREAL_CONFIG_ATTR, None)
            if installed_config != config:
                raise RuntimeError(
                    "Megatron integration is already active with a different AReaL "
                    f"configuration (installed={installed_config!r}, requested={config!r})"
                )
            assert_installation_ready(config, existing, expected_modules=expected_modules)
            return existing

        logger.info(
            "AReaL integration installing: mode=%s cases=%s readback_dir=%s",
            config.mode,
            {module: case.case_id for module, case in config.plan.cases.items()},
            config.readback_dir,
        )

        overrides: dict[str, Any] = {}
        if not patch_logp_output_layer:
            overrides["patch_logp_output_layer"] = False
        if hook_logp_id is not None:
            overrides["hook_logp_id"] = hook_logp_id
        _apply_install_environment(config, transaction.on_rollback)
        if attention_classes is None and ffn_classes is None:
            integration = initialize_from_environment(args, **overrides)
        else:
            integration = install_megatron_integration(
                config.plan,
                attention_classes=attention_classes,
                ffn_classes=ffn_classes,
                **overrides,
            )
        assert_installation_ready(config, integration, expected_modules=expected_modules)
        transaction.patch_attribute(integration, _AREAL_CONFIG_ATTR, config)
    logger.info("AReaL integration installed in pid=%d", os.getpid())
    return integration


def assert_installation_ready(
    config: ArealConfig, integration: Any, *, expected_modules: Iterable[str] | None = None
) -> None:
    """Fail at startup if a selected route was not hooked.

    This is the half of strict readiness that can be decided before anything
    runs: "the route is installed in this process".  Whether it *executed* is a
    later question, decided by
    :func:`rl_engine.integrations.orchestrators.areal.verify.check_directory` over
    the readbacks, because at this point no forward has happened yet.

    ``expected_modules`` narrows the check to those selected routes: a host that
    binds the log-probability route after the model is built passes the rest and
    leaves ``logp`` to its own hook.
    """
    if integration is None:
        raise RuntimeError("AReaL integration is enabled but nothing was installed")
    readback = integration.readback()
    if readback.get("plan") != config.plan.to_dict():
        raise RuntimeError("installed Megatron plan does not match the AReaL configuration")
    hooks = readback.get("installed_hooks", {}) or {}
    selected = selected_modules(readback)
    if expected_modules is not None:
        expected = frozenset(expected_modules)
        selected = [module for module in selected if module in expected]
    missing = [module for module in selected if module not in hooks]
    if config.plan.uses_group_routing:
        # G1 and G5 have no module of their own, so the cases above cannot show them.
        deferred = expected_modules is not None and "logp" not in expected
        missing += [
            name
            for name, evidence in readback["groups"].items()
            if evidence["enabled"]
            and not evidence["installed_hooks"]
            and not (deferred and name == OperatorGroup.G4.value)
        ]
    if missing:
        raise RuntimeError(
            "AReaL integration is not ready: selected route(s) not installed: " + ", ".join(missing)
        )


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
    "assert_installation_ready",
    "VLLM_INTEGRATION_ENV",
    "export_rollout_environment",
    "export_runtime_environment",
    "install_from_config",
]
