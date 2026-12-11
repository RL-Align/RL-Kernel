# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Pinned Qwen3.8-27B foundation: checkpoint identity and architecture fingerprint."""

from __future__ import annotations

from typing import Any

__all__ = [
    "ArchFingerprint",
    "ArchFingerprintError",
    "CheckpointIdentityError",
    "CheckpointManifest",
    "load_arch_fingerprint",
    "keyset_sha256",
    "load_checkpoint_manifest",
    "load_release_config",
    "render_model_identity_table",
    "validate_release_config",
]

_EXPORTS = {
    "ArchFingerprint": ("arch_fingerprint", "ArchFingerprint"),
    "ArchFingerprintError": ("arch_fingerprint", "ArchFingerprintError"),
    "keyset_sha256": ("arch_fingerprint", "keyset_sha256"),
    "load_arch_fingerprint": ("arch_fingerprint", "load_arch_fingerprint"),
    "load_release_config": ("arch_fingerprint", "load_release_config"),
    "render_model_identity_table": ("arch_fingerprint", "render_model_identity_table"),
    "validate_release_config": ("arch_fingerprint", "validate_release_config"),
    "CheckpointIdentityError": ("checkpoint_identity", "CheckpointIdentityError"),
    "CheckpointManifest": ("checkpoint_identity", "CheckpointManifest"),
    "load_checkpoint_manifest": ("checkpoint_identity", "load_checkpoint_manifest"),
}


def __getattr__(name: str) -> Any:
    try:
        module_name, attribute = _EXPORTS[name]
    except KeyError as exc:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from exc
    from importlib import import_module

    module = import_module(f"{__name__}.{module_name}")
    value = getattr(module, attribute)
    globals()[name] = value
    return value
