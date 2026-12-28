# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Opt-in registration of Hy4.1-flash into NVIDIA Megatron-Lite's model registry (RFC #1408 #23).

Never modifies NVIDIA Megatron-LM upstream source and never alters existing built-in
registrations (e.g. ``deepseek_v4``, ``qwen3``, ``glm5``, ``kimi_k2``). Without calling
:func:`register_hy41_mlite_model` (or setting ``RL_KERNEL_HY41_MLITE=1`` and calling
:func:`maybe_register_from_env`), Megatron-Lite's registry remains untouched.
"""

from __future__ import annotations

import os
from typing import Any

from rl_engine.integrations.hy41_flash.mlite_config import (
    HY41_MLITE_IMPL,
    HY41_MLITE_MODEL_NAME,
    HY41_MODEL_TYPE,
    Hy41ModelProtocolError,
)

CONTRACT = "hy41-i1-mlite-registry-v1"
ENV_FLAG = "RL_KERNEL_HY41_MLITE"
PROTOCOL_MODULE = "rl_engine.integrations.hy41_flash.mlite_protocol"
PACKAGE_MODULE = "rl_engine.integrations.hy41_flash.mlite_model"

_FORBIDDEN_DS_ALIASES = frozenset({"deepseek_v4", "deepseek_v3", "dsv4", "dsv41", "v4"})


def _import_mlite_registry() -> Any:
    try:
        from megatron.lite.model import registry
    except ImportError as exc:
        raise RuntimeError(
            "NVIDIA Megatron-LM dev experimental/lite (`megatron.lite`) is required to "
            "register Hy4.1-flash in Megatron-Lite."
        ) from exc
    return registry


def is_hy41_mlite_registered() -> bool:
    """Return True iff ``(hy41_flash, lite)`` is currently registered in ``megatron.lite``."""
    registry = _import_mlite_registry()
    return (
        HY41_MLITE_MODEL_NAME in registry.MODEL_PACKAGES
        and (HY41_MLITE_MODEL_NAME, HY41_MLITE_IMPL) in registry._IMPL_TO_RUNTIME_MODEL
        and registry.TRAIN_RUNTIME_MODULES.get(HY41_MLITE_MODEL_NAME) == PROTOCOL_MODULE
    )


def register_hy41_mlite_model() -> str:
    """Opt-in register ``hy41_flash`` (``hf_model_types=['hy_v4_flash']``, ``impl='lite'``)."""
    registry = _import_mlite_registry()
    existing = registry.MODEL_PACKAGES.get(HY41_MLITE_MODEL_NAME)
    if existing is not None and existing != PACKAGE_MODULE:
        raise Hy41ModelProtocolError(
            f"{HY41_MLITE_MODEL_NAME!r} is already registered to unexpected package {existing!r}"
        )
    registry.register_model(
        HY41_MLITE_MODEL_NAME,
        package=PACKAGE_MODULE,
        hf_model_types=[HY41_MODEL_TYPE],
        impls={HY41_MLITE_IMPL: PROTOCOL_MODULE},
    )
    return HY41_MLITE_MODEL_NAME


def unregister_hy41_mlite_model() -> None:
    """Remove only the Hy4.1-flash registration (leaves all built-in models untouched)."""
    registry = _import_mlite_registry()
    if registry.MODEL_PACKAGES.get(HY41_MLITE_MODEL_NAME) == PACKAGE_MODULE:
        registry.MODEL_PACKAGES.pop(HY41_MLITE_MODEL_NAME, None)
    if registry._HF_MODEL_TYPE_MAP.get(HY41_MODEL_TYPE) == HY41_MLITE_MODEL_NAME:
        registry._HF_MODEL_TYPE_MAP.pop(HY41_MODEL_TYPE, None)
    key = (HY41_MLITE_MODEL_NAME, HY41_MLITE_IMPL)
    if registry._IMPL_TO_RUNTIME_MODEL.get(key) == HY41_MLITE_MODEL_NAME:
        registry._IMPL_TO_RUNTIME_MODEL.pop(key, None)
    if registry.TRAIN_RUNTIME_MODULES.get(HY41_MLITE_MODEL_NAME) == PROTOCOL_MODULE:
        registry.TRAIN_RUNTIME_MODULES.pop(HY41_MLITE_MODEL_NAME, None)


def maybe_register_from_env() -> bool:
    """Register Hy4.1-flash iff ``RL_KERNEL_HY41_MLITE=1``."""
    if os.environ.get(ENV_FLAG) == "1":
        register_hy41_mlite_model()
        return True
    return False


def resolve_hy41_runtime_key(model_name: str, impl: str) -> str:
    """Fail-closed resolver rejecting unknown aliases and DeepSeek-V4 fallback."""
    if model_name in _FORBIDDEN_DS_ALIASES:
        raise Hy41ModelProtocolError(
            f"Refusing DeepSeek fallback model_name={model_name!r} for Hy4.1-flash protocol"
        )
    if model_name != HY41_MLITE_MODEL_NAME or impl != HY41_MLITE_IMPL:
        raise Hy41ModelProtocolError(
            f"Unsupported Hy4.1-flash runtime pair ({model_name!r}, {impl!r}); "
            f"expected ({HY41_MLITE_MODEL_NAME!r}, {HY41_MLITE_IMPL!r})"
        )
    registry = _import_mlite_registry()
    return str(registry.resolve_runtime_model_name(model_name, impl))


__all__ = [
    "CONTRACT",
    "ENV_FLAG",
    "PACKAGE_MODULE",
    "PROTOCOL_MODULE",
    "is_hy41_mlite_registered",
    "maybe_register_from_env",
    "register_hy41_mlite_model",
    "resolve_hy41_runtime_key",
    "unregister_hy41_mlite_model",
]
