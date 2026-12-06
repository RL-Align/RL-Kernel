# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Kimi-K3.1-Pro model identity and checkpoint verification package."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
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

__all__ = [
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
]

_EXPORTS = set(__all__)


def __getattr__(name: str) -> Any:
    if name in _EXPORTS:
        from rl_engine.models.kimi_k31 import checkpoint_identity

        return getattr(checkpoint_identity, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
