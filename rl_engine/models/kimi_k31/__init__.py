# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Kimi-K3.1-Pro model identity, configuration, and architecture fingerprint package."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from rl_engine.models.kimi_k31.arch_fingerprint import (
        ARCH_REPORT_SCHEMA_VERSION,
        KimiK31ArchFingerprint,
        compute_arch_fingerprint_digest,
        validate_k31_config,
        validate_weight_map_keys,
        verify_architecture_fingerprint,
    )
    from rl_engine.models.kimi_k31.checkpoint_identity import (
        CANONICAL_COMMIT_SHA,
        CANONICAL_REPO_ID,
        MANIFEST_SCHEMA_VERSION,
        MAX_SAFETENSORS_HEADER_BYTES,
        CheckpointIdentityError,
        CheckpointIdentityManifest,
        ExcludedFileSpec,
        IndexSummarySpec,
        LicenseSpec,
        PinnedFileSpec,
        PinnedShardSpec,
        RejectedAliasSpec,
        VerificationReport,
        compute_file_sha256,
        compute_manifest_digest,
        fetch_hf_tree_entries,
        load_pinned_manifest,
        parse_safetensors_header,
        suggest_canonical_repo_id,
        validate_commit_sha,
        validate_repo_id,
        verify_checkpoint_dir,
        verify_manifest_against_hf_tree,
        verify_shard_file,
    )
    from rl_engine.models.kimi_k31.config import (
        ARCH_FINGERPRINT_SCHEMA_VERSION,
        OFFICIAL_DSA_LAYERS_1BASED,
        OFFICIAL_KDA_LAYERS_1BASED,
        OFFICIAL_NUM_HIDDEN_LAYERS,
        OFFICIAL_QUANT_IGNORE,
        OFFICIAL_QUANT_TARGETS,
        PINNED_FULL_KEYSET_SHA256,
        ArchFingerprintError,
        AttnResBlockSpec,
        KimiK31Config,
        KimiK31LayerRole,
        QuantizationContractSpec,
        compute_keyset_sha256,
        load_release_config_dict,
    )

_IDENTITY_EXPORTS = {
    "CANONICAL_COMMIT_SHA",
    "CANONICAL_REPO_ID",
    "CheckpointIdentityError",
    "CheckpointIdentityManifest",
    "ExcludedFileSpec",
    "IndexSummarySpec",
    "LicenseSpec",
    "MANIFEST_SCHEMA_VERSION",
    "MAX_SAFETENSORS_HEADER_BYTES",
    "PinnedFileSpec",
    "PinnedShardSpec",
    "RejectedAliasSpec",
    "VerificationReport",
    "compute_file_sha256",
    "compute_manifest_digest",
    "fetch_hf_tree_entries",
    "load_pinned_manifest",
    "parse_safetensors_header",
    "suggest_canonical_repo_id",
    "validate_commit_sha",
    "validate_repo_id",
    "verify_checkpoint_dir",
    "verify_manifest_against_hf_tree",
    "verify_shard_file",
}

_CONFIG_EXPORTS = {
    "ARCH_FINGERPRINT_SCHEMA_VERSION",
    "ArchFingerprintError",
    "AttnResBlockSpec",
    "KimiK31Config",
    "KimiK31LayerRole",
    "OFFICIAL_DSA_LAYERS_1BASED",
    "OFFICIAL_KDA_LAYERS_1BASED",
    "OFFICIAL_NUM_HIDDEN_LAYERS",
    "OFFICIAL_QUANT_IGNORE",
    "OFFICIAL_QUANT_TARGETS",
    "PINNED_FULL_KEYSET_SHA256",
    "QuantizationContractSpec",
    "compute_keyset_sha256",
    "load_release_config_dict",
}

_ARCH_EXPORTS = {
    "ARCH_REPORT_SCHEMA_VERSION",
    "KimiK31ArchFingerprint",
    "compute_arch_fingerprint_digest",
    "validate_k31_config",
    "validate_weight_map_keys",
    "verify_architecture_fingerprint",
}

__all__ = [
    "ARCH_FINGERPRINT_SCHEMA_VERSION",
    "ARCH_REPORT_SCHEMA_VERSION",
    "ArchFingerprintError",
    "AttnResBlockSpec",
    "CANONICAL_COMMIT_SHA",
    "CANONICAL_REPO_ID",
    "CheckpointIdentityError",
    "CheckpointIdentityManifest",
    "ExcludedFileSpec",
    "IndexSummarySpec",
    "KimiK31ArchFingerprint",
    "KimiK31Config",
    "KimiK31LayerRole",
    "LicenseSpec",
    "MANIFEST_SCHEMA_VERSION",
    "MAX_SAFETENSORS_HEADER_BYTES",
    "OFFICIAL_DSA_LAYERS_1BASED",
    "OFFICIAL_KDA_LAYERS_1BASED",
    "OFFICIAL_NUM_HIDDEN_LAYERS",
    "OFFICIAL_QUANT_IGNORE",
    "OFFICIAL_QUANT_TARGETS",
    "PINNED_FULL_KEYSET_SHA256",
    "PinnedFileSpec",
    "PinnedShardSpec",
    "QuantizationContractSpec",
    "RejectedAliasSpec",
    "VerificationReport",
    "compute_arch_fingerprint_digest",
    "compute_file_sha256",
    "compute_keyset_sha256",
    "compute_manifest_digest",
    "fetch_hf_tree_entries",
    "load_pinned_manifest",
    "load_release_config_dict",
    "parse_safetensors_header",
    "suggest_canonical_repo_id",
    "validate_commit_sha",
    "validate_k31_config",
    "validate_repo_id",
    "validate_weight_map_keys",
    "verify_architecture_fingerprint",
    "verify_checkpoint_dir",
    "verify_manifest_against_hf_tree",
    "verify_shard_file",
]


def __getattr__(name: str) -> Any:
    if name in _IDENTITY_EXPORTS:
        from rl_engine.models.kimi_k31 import checkpoint_identity

        return getattr(checkpoint_identity, name)
    if name in _CONFIG_EXPORTS:
        from rl_engine.models.kimi_k31 import config

        return getattr(config, name)
    if name in _ARCH_EXPORTS:
        from rl_engine.models.kimi_k31 import arch_fingerprint

        return getattr(arch_fingerprint, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
