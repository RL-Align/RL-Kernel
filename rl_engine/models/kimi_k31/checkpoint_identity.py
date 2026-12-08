# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Pinned checkpoint identity manifest and fail-closed verifier for Kimi-K3.1-Pro (RFC #924 #01).

Pins the official ``moonshotai/Kimi-K3.1-Pro`` HuggingFace revision, configuration, tokenizer,
processor, license, ``model.safetensors.index.json``, and all 96 safetensors shard byte sizes,
LFS SHA-256 digests, and per-shard tensor counts.

Design invariants:
- Pure stdlib internals (zero GPU/CUDA or third-party ``safetensors`` runtime requirement;
  invoking via ``python -m rl_engine.models.kimi_k31.checkpoint_identity`` imports
  ``rl_engine/__init__.py``, which loads CPU PyTorch).
- Fail closed on every identity or content mismatch (including the Miles #4666/#4667
  ``moonshotai/Kimi-K3.1`` naming discrepancy).
- Any shard listed in ``VerificationReport.verified_shards`` MUST have passed full-file
  streaming SHA-256 verification; structure-only checks are isolated into
  ``structure_checked_shards`` and forbidden in ``mode="full"``.
- ``parse_safetensors_header`` checks ``0 < header_len <= max_header_bytes`` BEFORE reading
  header bytes and validates tensor ``data_offsets`` relative to payload start ``8 + header_len``.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import math
import pathlib
import re
import struct
import sys
import urllib.request
from dataclasses import dataclass
from typing import Any, Literal, Sequence

MANIFEST_SCHEMA_VERSION = "kimi_k31.checkpoint_identity.v1"
REPORT_SCHEMA_VERSION = "kimi_k31.checkpoint_verification_report.v1"
CANONICAL_REPO_ID = "moonshotai/Kimi-K3.1-Pro"
CANONICAL_COMMIT_SHA = "80aff651e9b2d2f5b9f70f92a0a7a77054418e16"
MAX_SAFETENSORS_HEADER_BYTES = 100_000_000  # 100 MB, matching safetensors MAX_HEADER_SIZE
SHA256_CHUNK_BYTES = 8 * 1024 * 1024  # 8 MiB streaming hash chunks

_HEX40_RE = re.compile(r"^[0-9a-f]{40}$")
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
# Official Safetensors dtype bit-widths (https://github.com/huggingface/safetensors)
_SAFETENSORS_DTYPE_BITS: dict[str, int] = {
    "BOOL": 8,
    "F4": 4,
    "F6_E2M3": 6,
    "F6_E3M2": 6,
    "U8": 8,
    "I8": 8,
    "F8_E5M2": 8,
    "F8_E4M3": 8,
    "F8_E8M0": 8,
    "F8_E4M3FNUZ": 8,
    "F8_E5M2FNUZ": 8,
    "I16": 16,
    "U16": 16,
    "F16": 16,
    "BF16": 16,
    "I32": 32,
    "U32": 32,
    "F32": 32,
    "C64": 64,
    "I64": 64,
    "U64": 64,
    "F64": 64,
}
_PACKAGE_DIR = pathlib.Path(__file__).resolve().parent
_DEFAULT_MANIFEST_PATH = _PACKAGE_DIR / "checkpoint_manifest.json"

VerificationMode = Literal["full", "partial_shards", "metadata_only"]


class CheckpointIdentityError(ValueError):
    """Fail-closed exception raised on any Kimi-K3.1-Pro checkpoint identity mismatch."""

    def __init__(
        self,
        reason_code: str,
        message: str,
        *,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(f"[{reason_code}] {message}")
        self.reason_code = reason_code
        self.details: dict[str, Any] = dict(details) if details is not None else {}


@dataclass(frozen=True)
class PinnedFileSpec:
    path: str
    category: str
    required: bool
    size_bytes: int
    git_oid: str
    sha256: str
    is_lfs: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "category": self.category,
            "required": self.required,
            "size_bytes": self.size_bytes,
            "git_oid": self.git_oid,
            "sha256": self.sha256,
            "is_lfs": self.is_lfs,
        }


@dataclass(frozen=True)
class ExcludedFileSpec:
    path: str
    size_bytes: int
    git_oid: str
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "size_bytes": self.size_bytes,
            "git_oid": self.git_oid,
            "reason": self.reason,
        }


@dataclass(frozen=True)
class RejectedAliasSpec:
    repo_id: str
    source: str
    hf_api_status: int | None
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "repo_id": self.repo_id,
            "source": self.source,
            "hf_api_status": self.hf_api_status,
            "reason": self.reason,
        }


@dataclass(frozen=True)
class PinnedShardSpec:
    path: str
    shard_index: int
    size_bytes: int
    sha256: str
    git_oid: str
    num_tensors: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "shard_index": self.shard_index,
            "size_bytes": self.size_bytes,
            "sha256": self.sha256,
            "git_oid": self.git_oid,
            "num_tensors": self.num_tensors,
        }


@dataclass(frozen=True)
class IndexSummarySpec:
    filename: str
    size_bytes: int
    sha256: str
    total_weight_bytes: int
    num_tensors: int
    num_shards: int
    prefix_tensor_counts: dict[str, int]

    def to_dict(self) -> dict[str, Any]:
        return {
            "filename": self.filename,
            "size_bytes": self.size_bytes,
            "sha256": self.sha256,
            "total_weight_bytes": self.total_weight_bytes,
            "num_tensors": self.num_tensors,
            "num_shards": self.num_shards,
            "prefix_tensor_counts": dict(self.prefix_tensor_counts),
        }


@dataclass(frozen=True)
class LicenseSpec:
    name: str
    hf_license_tag: str
    hf_license_name: str
    filename: str
    size_bytes: int
    sha256: str
    spdx_id: str | None
    has_commercial_threshold_terms: bool
    commercial_threshold_clauses: tuple[str, ...]
    internal_use_exempt: bool
    upstream_notice_file: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "hf_license_tag": self.hf_license_tag,
            "hf_license_name": self.hf_license_name,
            "filename": self.filename,
            "size_bytes": self.size_bytes,
            "sha256": self.sha256,
            "spdx_id": self.spdx_id,
            "has_commercial_threshold_terms": self.has_commercial_threshold_terms,
            "commercial_threshold_clauses": list(self.commercial_threshold_clauses),
            "internal_use_exempt": self.internal_use_exempt,
            "upstream_notice_file": self.upstream_notice_file,
        }


@dataclass(frozen=True)
class CheckpointIdentityManifest:
    schema_version: str
    repo_id: str
    commit_sha: str
    last_modified: str
    gated: bool
    model_architecture: dict[str, Any]
    rejected_aliases: tuple[RejectedAliasSpec, ...]
    excluded_repo_files: tuple[ExcludedFileSpec, ...]
    license: LicenseSpec
    token_ids: dict[str, Any]
    artifacts: tuple[PinnedFileSpec, ...]
    index_summary: IndexSummarySpec
    total_shard_bytes: int
    shards: tuple[PinnedShardSpec, ...]

    @property
    def artifact_map(self) -> dict[str, PinnedFileSpec]:
        return {a.path: a for a in self.artifacts}

    @property
    def shard_map(self) -> dict[str, PinnedShardSpec]:
        return {s.path: s for s in self.shards}

    @property
    def excluded_map(self) -> dict[str, ExcludedFileSpec]:
        return {e.path: e for e in self.excluded_repo_files}

    @property
    def rejected_alias_map(self) -> dict[str, RejectedAliasSpec]:
        return {r.repo_id: r for r in self.rejected_aliases}

    @property
    def required_artifacts(self) -> tuple[PinnedFileSpec, ...]:
        return tuple(a for a in self.artifacts if a.required)

    @property
    def optional_artifacts(self) -> tuple[PinnedFileSpec, ...]:
        return tuple(a for a in self.artifacts if not a.required)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "repo_id": self.repo_id,
            "commit_sha": self.commit_sha,
            "last_modified": self.last_modified,
            "gated": self.gated,
            "model_architecture": dict(self.model_architecture),
            "rejected_aliases": [r.to_dict() for r in self.rejected_aliases],
            "excluded_repo_files": [e.to_dict() for e in self.excluded_repo_files],
            "license": self.license.to_dict(),
            "token_ids": dict(self.token_ids),
            "artifacts": [a.to_dict() for a in self.artifacts],
            "index_summary": self.index_summary.to_dict(),
            "total_shard_bytes": self.total_shard_bytes,
            "shards": [s.to_dict() for s in self.shards],
        }


@dataclass(frozen=True)
class VerificationReport:
    schema_version: str
    mode: VerificationMode
    checkpoint_dir: str
    manifest_digest: str
    expected_identity: dict[str, str]
    declared_identity: dict[str, dict[str, Any]]
    verified_files: tuple[str, ...]
    missing_optional_files: tuple[str, ...]
    index_verified: bool
    index_summary_checked: dict[str, Any]
    shard_digests_verified: bool
    verified_shards: tuple[str, ...]
    structure_checked_shards: tuple[str, ...]
    unverified_shards: tuple[str, ...]
    shard_details: tuple[dict[str, Any], ...]
    hf_tree_audit: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        total_shards = (
            len(self.verified_shards)
            + len(self.structure_checked_shards)
            + len(self.unverified_shards)
        )
        all_shards_verified_locally = bool(
            self.shard_digests_verified
            and len(self.verified_shards) == total_shards
            and total_shards > 0
            and len(self.unverified_shards) == 0
            and len(self.structure_checked_shards) == 0
        )
        if all_shards_verified_locally:
            scope_summary = f"full: {total_shards}/{total_shards} shards byte-verified locally"
        elif self.mode == "partial_shards" and self.shard_digests_verified:
            scope_summary = (
                f"partial_shards: {len(self.verified_shards)}/{total_shards} shards "
                f"byte-verified locally by SHA-256; "
                f"{len(self.unverified_shards)}/{total_shards} shards unverified locally "
                "(pinned via HF LFS metadata)"
            )
        elif self.mode == "partial_shards":
            scope_summary = (
                f"partial_shards (structure-only, no SHA-256): "
                f"{len(self.structure_checked_shards)}/{total_shards} shards "
                f"structure-checked locally; "
                f"{len(self.unverified_shards)}/{total_shards} shards unverified locally"
            )
        else:
            scope_summary = (
                f"metadata_only: 0/{total_shards} shards verified locally "
                f"({len(self.unverified_shards)}/{total_shards} shards unverified locally)"
            )

        out: dict[str, Any] = {
            "schema_version": self.schema_version,
            "mode": self.mode,
            "checkpoint_dir": self.checkpoint_dir,
            "manifest_digest": self.manifest_digest,
            "expected_identity": dict(self.expected_identity),
            "declared_identity": {k: dict(v) for k, v in self.declared_identity.items()},
            "verified_files_count": len(self.verified_files),
            "verified_files": list(self.verified_files),
            "missing_optional_files": list(self.missing_optional_files),
            "index_verified": self.index_verified,
            "index_summary_checked": dict(self.index_summary_checked),
            "all_shards_verified_locally": all_shards_verified_locally,
            "verification_scope_summary": scope_summary,
            "shard_digests_verified": self.shard_digests_verified,
            "verified_shards_count": len(self.verified_shards),
            "verified_shards": list(self.verified_shards),
            "structure_checked_shards_count": len(self.structure_checked_shards),
            "structure_checked_shards": list(self.structure_checked_shards),
            "unverified_shards_count": len(self.unverified_shards),
            "unverified_shards": list(self.unverified_shards),
            "total_shards": total_shards,
            "shard_details": [dict(d) for d in self.shard_details],
        }
        if self.hf_tree_audit is not None:
            out["hf_tree_audit"] = dict(self.hf_tree_audit)
        return out


def _is_strict_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _validate_hex40(value: Any, field_name: str) -> str:
    if not isinstance(value, str) or not _HEX40_RE.fullmatch(value):
        raise CheckpointIdentityError(
            "invalid_manifest",
            f"Field '{field_name}' must be a 40-char lowercase hex SHA-1/git OID, got {value!r}.",
            details={"field": field_name, "value": value},
        )
    return value


def _validate_hex64(value: Any, field_name: str) -> str:
    if not isinstance(value, str) or not _HEX64_RE.fullmatch(value):
        raise CheckpointIdentityError(
            "invalid_manifest",
            f"Field '{field_name}' must be a 64-char lowercase hex SHA-256, got {value!r}.",
            details={"field": field_name, "value": value},
        )
    return value


def _validate_manifest(manifest: CheckpointIdentityManifest) -> None:
    if manifest.schema_version != MANIFEST_SCHEMA_VERSION:
        raise CheckpointIdentityError(
            "invalid_manifest",
            f"Unsupported manifest schema_version {manifest.schema_version!r}; "
            f"expected {MANIFEST_SCHEMA_VERSION!r}.",
        )
    if not manifest.repo_id:
        raise CheckpointIdentityError("invalid_manifest", "Manifest repo_id must be non-empty.")
    _validate_hex40(manifest.commit_sha, "commit_sha")

    seen_artifact_paths: set[str] = set()
    for art in manifest.artifacts:
        if not art.path or art.path in seen_artifact_paths:
            raise CheckpointIdentityError(
                "invalid_manifest",
                f"Duplicate or empty artifact path {art.path!r}.",
            )
        seen_artifact_paths.add(art.path)
        if not _is_strict_int(art.size_bytes) or art.size_bytes < 0:
            raise CheckpointIdentityError(
                "invalid_manifest",
                f"Invalid artifact size_bytes for {art.path!r}: {art.size_bytes!r}.",
            )
        _validate_hex40(art.git_oid, f"artifacts[{art.path}].git_oid")
        _validate_hex64(art.sha256, f"artifacts[{art.path}].sha256")

    seen_excluded_paths: set[str] = set()
    for excl in manifest.excluded_repo_files:
        if not excl.path or excl.path in seen_excluded_paths or excl.path in seen_artifact_paths:
            raise CheckpointIdentityError(
                "invalid_manifest",
                f"Invalid or overlapping excluded_repo_files path {excl.path!r}.",
            )
        seen_excluded_paths.add(excl.path)
        if not _is_strict_int(excl.size_bytes) or excl.size_bytes < 0:
            raise CheckpointIdentityError(
                "invalid_manifest",
                f"Invalid excluded file size_bytes for {excl.path!r}.",
            )
        _validate_hex40(excl.git_oid, f"excluded_repo_files[{excl.path}].git_oid")

    if not manifest.shards:
        raise CheckpointIdentityError("invalid_manifest", "Manifest shards list must be non-empty.")

    seen_shard_paths: set[str] = set()
    seen_shard_hashes: set[str] = set()
    expected_indices = list(range(1, len(manifest.shards) + 1))
    actual_indices = [s.shard_index for s in manifest.shards]
    if actual_indices != expected_indices:
        raise CheckpointIdentityError(
            "invalid_manifest",
            f"Shard indices must be contiguous 1..{len(manifest.shards)}, got {actual_indices!r}.",
        )

    shard_bytes_sum = 0
    shard_tensors_sum = 0
    for shard in manifest.shards:
        if (
            not shard.path
            or shard.path in seen_shard_paths
            or shard.path in seen_artifact_paths
            or shard.path in seen_excluded_paths
        ):
            raise CheckpointIdentityError(
                "invalid_manifest",
                f"Duplicate or overlapping shard path {shard.path!r}.",
            )
        seen_shard_paths.add(shard.path)
        if not _is_strict_int(shard.size_bytes) or shard.size_bytes <= 0:
            raise CheckpointIdentityError(
                "invalid_manifest",
                f"Invalid shard size_bytes for {shard.path!r}: {shard.size_bytes!r}.",
            )
        if not _is_strict_int(shard.num_tensors) or shard.num_tensors <= 0:
            raise CheckpointIdentityError(
                "invalid_manifest",
                f"Invalid shard num_tensors for {shard.path!r}: {shard.num_tensors!r}.",
            )
        _validate_hex40(shard.git_oid, f"shards[{shard.path}].git_oid")
        _validate_hex64(shard.sha256, f"shards[{shard.path}].sha256")
        if shard.sha256 in seen_shard_hashes:
            raise CheckpointIdentityError(
                "invalid_manifest",
                f"Duplicate shard SHA-256 {shard.sha256} for {shard.path!r}.",
            )
        seen_shard_hashes.add(shard.sha256)
        shard_bytes_sum += shard.size_bytes
        shard_tensors_sum += shard.num_tensors

    if shard_bytes_sum != manifest.total_shard_bytes:
        raise CheckpointIdentityError(
            "invalid_manifest",
            f"Sum of shard sizes ({shard_bytes_sum}) != total_shard_bytes "
            f"({manifest.total_shard_bytes}).",
        )
    if len(manifest.shards) != manifest.index_summary.num_shards:
        raise CheckpointIdentityError(
            "invalid_manifest",
            f"len(shards) ({len(manifest.shards)}) != index_summary.num_shards "
            f"({manifest.index_summary.num_shards}).",
        )
    if shard_tensors_sum != manifest.index_summary.num_tensors:
        raise CheckpointIdentityError(
            "invalid_manifest",
            f"Sum of shard num_tensors ({shard_tensors_sum}) != index_summary.num_tensors "
            f"({manifest.index_summary.num_tensors}).",
        )
    index_art = manifest.artifact_map.get(manifest.index_summary.filename)
    if index_art is None:
        raise CheckpointIdentityError(
            "invalid_manifest",
            f"index_summary.filename {manifest.index_summary.filename!r} missing from artifacts.",
        )
    if (
        index_art.size_bytes != manifest.index_summary.size_bytes
        or index_art.sha256 != manifest.index_summary.sha256
    ):
        raise CheckpointIdentityError(
            "invalid_manifest",
            "index_summary size/sha256 disagrees with artifacts entry.",
        )
    lic_art = manifest.artifact_map.get(manifest.license.filename)
    if lic_art is None:
        raise CheckpointIdentityError(
            "invalid_manifest",
            f"license.filename {manifest.license.filename!r} missing from artifacts.",
        )
    if (
        lic_art.size_bytes != manifest.license.size_bytes
        or lic_art.sha256 != manifest.license.sha256
    ):
        raise CheckpointIdentityError(
            "invalid_manifest",
            "license size/sha256 disagrees with artifacts entry.",
        )


def load_pinned_manifest(
    manifest_path: pathlib.Path | None = None,
) -> CheckpointIdentityManifest:
    """Load and self-validate the pinned Kimi-K3.1-Pro checkpoint identity manifest."""
    path = _DEFAULT_MANIFEST_PATH if manifest_path is None else pathlib.Path(manifest_path)
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise CheckpointIdentityError(
            "manifest_load_error",
            f"Failed to load checkpoint manifest from {path}: {exc}",
            details={"path": str(path)},
        ) from exc

    try:
        lic = raw["license"]
        idx = raw["index_summary"]
        manifest = CheckpointIdentityManifest(
            schema_version=str(raw["schema_version"]),
            repo_id=str(raw["repo_id"]),
            commit_sha=str(raw["commit_sha"]),
            last_modified=str(raw["last_modified"]),
            gated=bool(raw["gated"]),
            model_architecture=dict(raw["model_architecture"]),
            rejected_aliases=tuple(
                RejectedAliasSpec(
                    repo_id=str(r["repo_id"]),
                    source=str(r["source"]),
                    hf_api_status=r["hf_api_status"],
                    reason=str(r["reason"]),
                )
                for r in raw["rejected_aliases"]
            ),
            excluded_repo_files=tuple(
                ExcludedFileSpec(
                    path=str(e["path"]),
                    size_bytes=int(e["size_bytes"]),
                    git_oid=str(e["git_oid"]),
                    reason=str(e["reason"]),
                )
                for e in raw["excluded_repo_files"]
            ),
            license=LicenseSpec(
                name=str(lic["name"]),
                hf_license_tag=str(lic["hf_license_tag"]),
                hf_license_name=str(lic["hf_license_name"]),
                filename=str(lic["filename"]),
                size_bytes=int(lic["size_bytes"]),
                sha256=str(lic["sha256"]),
                spdx_id=lic["spdx_id"],
                has_commercial_threshold_terms=bool(lic["has_commercial_threshold_terms"]),
                commercial_threshold_clauses=tuple(
                    str(c) for c in lic["commercial_threshold_clauses"]
                ),
                internal_use_exempt=bool(lic["internal_use_exempt"]),
                upstream_notice_file=str(lic["upstream_notice_file"]),
            ),
            token_ids=dict(raw["token_ids"]),
            artifacts=tuple(
                PinnedFileSpec(
                    path=str(a["path"]),
                    category=str(a["category"]),
                    required=bool(a["required"]),
                    size_bytes=int(a["size_bytes"]),
                    git_oid=str(a["git_oid"]),
                    sha256=str(a["sha256"]),
                    is_lfs=bool(a["is_lfs"]),
                )
                for a in raw["artifacts"]
            ),
            index_summary=IndexSummarySpec(
                filename=str(idx["filename"]),
                size_bytes=int(idx["size_bytes"]),
                sha256=str(idx["sha256"]),
                total_weight_bytes=int(idx["total_weight_bytes"]),
                num_tensors=int(idx["num_tensors"]),
                num_shards=int(idx["num_shards"]),
                prefix_tensor_counts={
                    str(k): int(v) for k, v in idx["prefix_tensor_counts"].items()
                },
            ),
            total_shard_bytes=int(raw["total_shard_bytes"]),
            shards=tuple(
                PinnedShardSpec(
                    path=str(s["path"]),
                    shard_index=int(s["shard_index"]),
                    size_bytes=int(s["size_bytes"]),
                    sha256=str(s["sha256"]),
                    git_oid=str(s["git_oid"]),
                    num_tensors=int(s["num_tensors"]),
                )
                for s in raw["shards"]
            ),
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise CheckpointIdentityError(
            "invalid_manifest",
            f"Malformed manifest structure in {path}: {exc}",
            details={"path": str(path)},
        ) from exc

    _validate_manifest(manifest)
    return manifest


def compute_manifest_digest(manifest: CheckpointIdentityManifest) -> str:
    """Compute a deterministic SHA-256 digest of the canonicalized manifest."""
    canonical = json.dumps(
        manifest.to_dict(), sort_keys=True, separators=(",", ":"), ensure_ascii=True
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def suggest_canonical_repo_id(
    repo_id: str,
    manifest: CheckpointIdentityManifest | None = None,
) -> dict[str, Any]:
    """Return non-bypassing diagnostic guidance for a candidate HuggingFace repo ID."""
    m = load_pinned_manifest() if manifest is None else manifest
    if repo_id == m.repo_id:
        return {
            "input_repo_id": repo_id,
            "is_canonical": True,
            "canonical_repo_id": m.repo_id,
            "canonical_commit_sha": m.commit_sha,
            "hint": "Matches canonical Kimi-K3.1-Pro repository ID.",
        }
    alias = m.rejected_alias_map.get(repo_id)
    if alias is not None:
        return {
            "input_repo_id": repo_id,
            "is_canonical": False,
            "canonical_repo_id": m.repo_id,
            "canonical_commit_sha": m.commit_sha,
            "known_rejected_alias": True,
            "source": alias.source,
            "hf_api_status": alias.hf_api_status,
            "hint": (
                f"{repo_id!r} is a known non-canonical identifier ({alias.source}). "
                f"{alias.reason} Switch to {m.repo_id}@{m.commit_sha} and verify local files "
                "by SHA-256."
            ),
        }
    return {
        "input_repo_id": repo_id,
        "is_canonical": False,
        "canonical_repo_id": m.repo_id,
        "canonical_commit_sha": m.commit_sha,
        "known_rejected_alias": False,
        "hint": (
            f"Expected canonical repository ID {m.repo_id!r} at commit {m.commit_sha}; "
            f"got {repo_id!r}. Verify local files by SHA-256."
        ),
    }


def validate_repo_id(
    repo_id: str,
    manifest: CheckpointIdentityManifest | None = None,
) -> str:
    """Strictly validate a HuggingFace repository ID against the pinned manifest."""
    m = load_pinned_manifest() if manifest is None else manifest
    if repo_id == m.repo_id:
        return repo_id
    alias = m.rejected_alias_map.get(repo_id)
    if alias is not None:
        raise CheckpointIdentityError(
            "rejected_repo_alias",
            f"Rejected non-canonical repo_id {repo_id!r} ({alias.source}): {alias.reason} "
            f"Strict verification requires canonical {m.repo_id!r}@{m.commit_sha} "
            "and content SHA-256 verification.",
            details={
                "repo_id": repo_id,
                "expected_repo_id": m.repo_id,
                "expected_commit_sha": m.commit_sha,
                "source": alias.source,
                "hf_api_status": alias.hf_api_status,
            },
        )
    raise CheckpointIdentityError(
        "unexpected_repo_id",
        f"Repo ID {repo_id!r} does not match pinned canonical repo ID {m.repo_id!r} "
        f"(pinned commit {m.commit_sha}).",
        details={
            "repo_id": repo_id,
            "expected_repo_id": m.repo_id,
            "expected_commit_sha": m.commit_sha,
        },
    )


def validate_commit_sha(
    commit_sha: str,
    manifest: CheckpointIdentityManifest | None = None,
) -> str:
    """Strictly validate a HuggingFace commit SHA against the pinned manifest."""
    m = load_pinned_manifest() if manifest is None else manifest
    if commit_sha != m.commit_sha:
        raise CheckpointIdentityError(
            "commit_sha_mismatch",
            f"Commit SHA {commit_sha!r} does not match pinned commit {m.commit_sha!r} "
            f"for {m.repo_id}.",
            details={
                "commit_sha": commit_sha,
                "expected_commit_sha": m.commit_sha,
                "expected_repo_id": m.repo_id,
            },
        )
    return commit_sha


def compute_file_sha256(path: pathlib.Path, *, chunk_bytes: int = SHA256_CHUNK_BYTES) -> str:
    """Compute SHA-256 hex digest of a file using fixed-size streaming reads."""
    if not _is_strict_int(chunk_bytes) or chunk_bytes <= 0:
        raise CheckpointIdentityError(
            "invalid_argument",
            f"chunk_bytes must be a positive integer, got {chunk_bytes!r}.",
            details={"chunk_bytes": chunk_bytes},
        )
    digest = hashlib.sha256()
    with pathlib.Path(path).open("rb") as fh:
        while True:
            chunk = fh.read(chunk_bytes)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def parse_safetensors_header(
    path: pathlib.Path,
    *,
    max_header_bytes: int = MAX_SAFETENSORS_HEADER_BYTES,
) -> tuple[dict[str, dict[str, Any]], int]:
    """Parse and validate a safetensors header without reading tensor payload bytes.

    Checks ``0 < header_len <= max_header_bytes`` and ``8 + header_len <= file_size``
    BEFORE allocating/reading the header JSON, and validates every tensor's
    ``data_offsets = [begin, end]`` relative to the payload start ``8 + header_len``.
    """
    p = pathlib.Path(path)
    if not _is_strict_int(max_header_bytes) or max_header_bytes <= 0:
        raise CheckpointIdentityError(
            "invalid_argument",
            f"max_header_bytes must be a positive integer, got {max_header_bytes!r}.",
        )
    if not p.is_file():
        raise CheckpointIdentityError(
            "missing_shard",
            f"Safetensors file does not exist: {p}",
            details={"path": str(p)},
        )
    file_size = p.stat().st_size
    if file_size < 8:
        raise CheckpointIdentityError(
            "safetensors_truncated",
            f"Safetensors file {p} is smaller than 8 bytes ({file_size} bytes).",
            details={"path": str(p), "file_size": file_size},
        )

    with p.open("rb") as fh:
        raw_len = fh.read(8)
        if len(raw_len) != 8:
            raise CheckpointIdentityError(
                "safetensors_truncated",
                f"Failed to read 8-byte header length from {p}.",
                details={"path": str(p)},
            )
        (header_len,) = struct.unpack("<Q", raw_len)
        if header_len == 0:
            raise CheckpointIdentityError(
                "safetensors_invalid_header",
                f"Safetensors file {p} has zero-length header.",
                details={"path": str(p)},
            )
        if header_len > max_header_bytes:
            raise CheckpointIdentityError(
                "safetensors_header_too_large",
                f"Safetensors header length {header_len} in {p} exceeds "
                f"max_header_bytes={max_header_bytes}; refusing to read header into memory.",
                details={
                    "path": str(p),
                    "header_len": header_len,
                    "max_header_bytes": max_header_bytes,
                },
            )
        if 8 + header_len > file_size:
            raise CheckpointIdentityError(
                "safetensors_truncated",
                f"Safetensors header length {header_len} exceeds file size {file_size} in {p}.",
                details={"path": str(p), "header_len": header_len, "file_size": file_size},
            )
        header_bytes = fh.read(header_len)

    if len(header_bytes) != header_len:
        raise CheckpointIdentityError(
            "safetensors_truncated",
            f"Short read of safetensors header in {p}: expected {header_len}, "
            f"got {len(header_bytes)}.",
            details={"path": str(p), "header_len": header_len},
        )

    try:
        header_obj = json.loads(header_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise CheckpointIdentityError(
            "safetensors_invalid_header",
            f"Invalid UTF-8/JSON safetensors header in {p}: {exc}",
            details={"path": str(p)},
        ) from exc

    if not isinstance(header_obj, dict):
        raise CheckpointIdentityError(
            "safetensors_invalid_header",
            f"Safetensors header in {p} must be a JSON object.",
            details={"path": str(p)},
        )

    payload_size = file_size - (8 + header_len)
    tensors: dict[str, dict[str, Any]] = {}
    for key, entry in header_obj.items():
        if key == "__metadata__":
            if not isinstance(entry, dict) or not all(
                isinstance(mk, str) and isinstance(mv, str) for mk, mv in entry.items()
            ):
                raise CheckpointIdentityError(
                    "safetensors_invalid_header",
                    f"__metadata__ in {p} must be a JSON object mapping strings to strings.",
                    details={"path": str(p)},
                )
            continue
        if not isinstance(entry, dict):
            raise CheckpointIdentityError(
                "safetensors_invalid_header",
                f"Tensor entry {key!r} in {p} must be a JSON object.",
                details={"path": str(p), "tensor": key},
            )
        dtype = entry.get("dtype")
        shape = entry.get("shape")
        offsets = entry.get("data_offsets")
        if not isinstance(dtype, str) or dtype not in _SAFETENSORS_DTYPE_BITS:
            raise CheckpointIdentityError(
                "safetensors_invalid_header",
                f"Tensor {key!r} in {p} has unsupported or invalid dtype {dtype!r}.",
                details={"path": str(p), "tensor": key, "dtype": dtype},
            )
        if not isinstance(shape, list) or not all(_is_strict_int(d) and d >= 0 for d in shape):
            raise CheckpointIdentityError(
                "safetensors_invalid_header",
                f"Tensor {key!r} in {p} has invalid shape {shape!r}.",
                details={"path": str(p), "tensor": key},
            )
        if (
            not isinstance(offsets, list)
            or len(offsets) != 2
            or not _is_strict_int(offsets[0])
            or not _is_strict_int(offsets[1])
        ):
            raise CheckpointIdentityError(
                "safetensors_invalid_header",
                f"Tensor {key!r} in {p} has invalid data_offsets {offsets!r}.",
                details={"path": str(p), "tensor": key},
            )
        begin, end = offsets[0], offsets[1]
        if begin < 0 or end < begin or end > payload_size:
            raise CheckpointIdentityError(
                "safetensors_offset_out_of_bounds",
                f"Tensor {key!r} in {p} has data_offsets [{begin}, {end}] outside "
                f"payload_size={payload_size} "
                f"(file_size={file_size}, header_end={8 + header_len}).",
                details={
                    "path": str(p),
                    "tensor": key,
                    "data_offsets": [begin, end],
                    "payload_size": payload_size,
                    "file_size": file_size,
                    "header_len": header_len,
                },
            )
        total_bits = math.prod(shape) * _SAFETENSORS_DTYPE_BITS[dtype]
        if total_bits % 8 != 0 or (end - begin) != total_bits // 8:
            raise CheckpointIdentityError(
                "safetensors_size_mismatch",
                f"Tensor {key!r} in {p} has dtype={dtype} shape={shape} requiring "
                f"{total_bits} bits, but data_offsets [{begin}, {end}] spans "
                f"{end - begin} bytes.",
                details={
                    "path": str(p),
                    "tensor": key,
                    "dtype": dtype,
                    "shape": shape,
                    "data_offsets": [begin, end],
                    "expected_bits": total_bits,
                    "actual_bytes": end - begin,
                },
            )
        tensors[key] = entry

    spans = sorted(
        (
            (entry["data_offsets"][0], entry["data_offsets"][1], name)
            for name, entry in tensors.items()
        ),
        key=lambda item: (item[0], item[1], item[2]),
    )
    cursor = 0
    for begin, end, name in spans:
        if begin < cursor:
            raise CheckpointIdentityError(
                "safetensors_offset_overlap",
                f"Tensor {name!r} in {p} has overlapping data_offsets [{begin}, {end}] "
                f"(previous tensor ended at {cursor}).",
                details={
                    "path": str(p),
                    "tensor": name,
                    "data_offsets": [begin, end],
                    "cursor": cursor,
                },
            )
        if begin > cursor:
            raise CheckpointIdentityError(
                "safetensors_offset_gap",
                f"Tensor {name!r} in {p} starts at offset {begin}, leaving an unreferenced "
                f"gap after offset {cursor}.",
                details={
                    "path": str(p),
                    "tensor": name,
                    "data_offsets": [begin, end],
                    "cursor": cursor,
                },
            )
        cursor = end
    if cursor != payload_size:
        raise CheckpointIdentityError(
            "safetensors_offset_gap",
            f"Safetensors payload in {p} has {payload_size - cursor} trailing unreferenced "
            f"bytes (tensors end at {cursor}, payload_size={payload_size}).",
            details={"path": str(p), "cursor": cursor, "payload_size": payload_size},
        )

    return tensors, header_len


def verify_shard_file(
    path: pathlib.Path,
    expected: PinnedShardSpec,
    *,
    verify_sha256: bool = True,
    expected_tensor_names: set[str] | None = None,
    max_header_bytes: int = MAX_SAFETENSORS_HEADER_BYTES,
) -> dict[str, Any]:
    """Verify a safetensors shard for exact size, header validity, tensor set, and SHA-256."""
    p = pathlib.Path(path)
    if not p.is_file():
        raise CheckpointIdentityError(
            "missing_shard",
            f"Expected shard file not found: {p}",
            details={"path": expected.path, "filesystem_path": str(p)},
        )
    actual_size = p.stat().st_size
    if actual_size != expected.size_bytes:
        raise CheckpointIdentityError(
            "shard_size_mismatch",
            f"Shard {expected.path} byte size mismatch: expected {expected.size_bytes}, "
            f"got {actual_size}.",
            details={
                "path": expected.path,
                "expected_size_bytes": expected.size_bytes,
                "actual_size_bytes": actual_size,
            },
        )

    tensors, header_len = parse_safetensors_header(p, max_header_bytes=max_header_bytes)
    if len(tensors) != expected.num_tensors:
        raise CheckpointIdentityError(
            "shard_tensor_count_mismatch",
            f"Shard {expected.path} tensor count mismatch: expected {expected.num_tensors}, "
            f"got {len(tensors)}.",
            details={
                "path": expected.path,
                "expected_num_tensors": expected.num_tensors,
                "actual_num_tensors": len(tensors),
            },
        )
    if expected_tensor_names is not None:
        actual_names = set(tensors.keys())
        if actual_names != expected_tensor_names:
            missing = sorted(expected_tensor_names - actual_names)
            extra = sorted(actual_names - expected_tensor_names)
            raise CheckpointIdentityError(
                "shard_tensor_names_mismatch",
                f"Shard {expected.path} tensor names disagree with model.safetensors.index.json: "
                f"{len(missing)} missing, {len(extra)} unexpected.",
                details={
                    "path": expected.path,
                    "missing_sample": missing[:5],
                    "extra_sample": extra[:5],
                    "missing_count": len(missing),
                    "extra_count": len(extra),
                },
            )

    actual_sha256: str | None = None
    if verify_sha256:
        actual_sha256 = compute_file_sha256(p)
        if actual_sha256 != expected.sha256:
            raise CheckpointIdentityError(
                "sha256_mismatch",
                f"Shard {expected.path} SHA-256 mismatch: expected {expected.sha256}, "
                f"got {actual_sha256}.",
                details={
                    "path": expected.path,
                    "expected_sha256": expected.sha256,
                    "actual_sha256": actual_sha256,
                },
            )

    return {
        "path": expected.path,
        "shard_index": expected.shard_index,
        "size_bytes": actual_size,
        "header_bytes": header_len,
        "num_tensors": len(tensors),
        "expected_sha256": expected.sha256,
        "actual_sha256": actual_sha256,
        "sha256_verified": bool(verify_sha256),
        "tensor_names_verified": expected_tensor_names is not None,
    }


def _verify_artifact_file(checkpoint_dir: pathlib.Path, spec: PinnedFileSpec) -> None:
    p = checkpoint_dir / spec.path
    actual_size = p.stat().st_size
    if actual_size != spec.size_bytes:
        raise CheckpointIdentityError(
            "artifact_size_mismatch",
            f"Artifact {spec.path} byte size mismatch: expected {spec.size_bytes}, "
            f"got {actual_size}.",
            details={
                "path": spec.path,
                "expected_size_bytes": spec.size_bytes,
                "actual_size_bytes": actual_size,
            },
        )
    actual_sha256 = compute_file_sha256(p)
    if actual_sha256 != spec.sha256:
        raise CheckpointIdentityError(
            "sha256_mismatch",
            f"Artifact {spec.path} SHA-256 mismatch: expected {spec.sha256}, got {actual_sha256}.",
            details={
                "path": spec.path,
                "expected_sha256": spec.sha256,
                "actual_sha256": actual_sha256,
            },
        )


def _verify_index_file(
    index_path: pathlib.Path,
    manifest: CheckpointIdentityManifest,
) -> tuple[dict[str, set[str]], dict[str, Any]]:
    try:
        idx_obj = json.loads(index_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise CheckpointIdentityError(
            "invalid_index_json",
            f"Failed to parse {index_path}: {exc}",
            details={"path": str(index_path)},
        ) from exc

    if not isinstance(idx_obj, dict):
        raise CheckpointIdentityError("invalid_index_json", "Index JSON root must be an object.")
    metadata = idx_obj.get("metadata")
    weight_map = idx_obj.get("weight_map")
    if not isinstance(metadata, dict) or not isinstance(weight_map, dict):
        raise CheckpointIdentityError(
            "invalid_index_json",
            "Index JSON must contain 'metadata' and 'weight_map' objects.",
        )

    actual_total_size = metadata.get("total_size")
    if actual_total_size != manifest.index_summary.total_weight_bytes:
        raise CheckpointIdentityError(
            "index_total_size_mismatch",
            f"Index metadata.total_size mismatch: expected "
            f"{manifest.index_summary.total_weight_bytes}, got {actual_total_size!r}.",
            details={
                "expected_total_weight_bytes": manifest.index_summary.total_weight_bytes,
                "actual_total_weight_bytes": actual_total_size,
            },
        )

    if len(weight_map) != manifest.index_summary.num_tensors:
        raise CheckpointIdentityError(
            "index_tensor_count_mismatch",
            f"Index weight_map tensor count mismatch: expected "
            f"{manifest.index_summary.num_tensors}, got {len(weight_map)}.",
            details={
                "expected_num_tensors": manifest.index_summary.num_tensors,
                "actual_num_tensors": len(weight_map),
            },
        )

    expected_shard_counts = {s.path: s.num_tensors for s in manifest.shards}
    actual_shard_counts = dict(collections.Counter(weight_map.values()))
    if set(actual_shard_counts.keys()) != set(expected_shard_counts.keys()):
        missing_shards = sorted(set(expected_shard_counts) - set(actual_shard_counts))
        extra_shards = sorted(set(actual_shard_counts) - set(expected_shard_counts))
        raise CheckpointIdentityError(
            "index_shard_set_mismatch",
            f"Index weight_map shard set mismatch: {len(missing_shards)} missing, "
            f"{len(extra_shards)} unexpected.",
            details={"missing_shards": missing_shards[:10], "extra_shards": extra_shards[:10]},
        )

    mismatched_counts = {
        shard_path: {
            "expected": expected_shard_counts[shard_path],
            "actual": actual_shard_counts[shard_path],
        }
        for shard_path in sorted(expected_shard_counts)
        if actual_shard_counts[shard_path] != expected_shard_counts[shard_path]
    }
    if mismatched_counts:
        raise CheckpointIdentityError(
            "index_shard_tensor_count_mismatch",
            f"Per-shard tensor count mismatch between model.safetensors.index.json and "
            f"manifest for {len(mismatched_counts)} shard(s).",
            details={"mismatched_shards": mismatched_counts},
        )

    actual_prefix_counts = dict(
        sorted(collections.Counter(k.split(".")[0] for k in weight_map).items())
    )
    if actual_prefix_counts != manifest.index_summary.prefix_tensor_counts:
        raise CheckpointIdentityError(
            "index_prefix_count_mismatch",
            f"Top-level tensor prefix counts mismatch: expected "
            f"{manifest.index_summary.prefix_tensor_counts}, got {actual_prefix_counts}.",
            details={
                "expected_prefix_tensor_counts": manifest.index_summary.prefix_tensor_counts,
                "actual_prefix_tensor_counts": actual_prefix_counts,
            },
        )

    shard_to_tensors: dict[str, set[str]] = collections.defaultdict(set)
    for tensor_name, shard_name in weight_map.items():
        shard_to_tensors[shard_name].add(tensor_name)

    summary = {
        "filename": manifest.index_summary.filename,
        "total_weight_bytes": actual_total_size,
        "num_tensors": len(weight_map),
        "num_shards": len(actual_shard_counts),
        "per_shard_tensor_counts_matched": len(expected_shard_counts),
        "prefix_tensor_counts": actual_prefix_counts,
    }
    return dict(shard_to_tensors), summary


def _resolve_declared_identity(
    repo_id: str | None,
    commit_sha: str | None,
    manifest: CheckpointIdentityManifest,
) -> dict[str, dict[str, Any]]:
    declared_identity: dict[str, dict[str, Any]] = {}
    if repo_id is not None:
        validate_repo_id(repo_id, manifest)
        declared_identity["repo_id"] = {"value": repo_id, "status": "matched"}
    else:
        declared_identity["repo_id"] = {"value": None, "status": "not_provided"}

    if commit_sha is not None:
        validate_commit_sha(commit_sha, manifest)
        declared_identity["commit_sha"] = {"value": commit_sha, "status": "matched"}
    else:
        declared_identity["commit_sha"] = {"value": None, "status": "not_provided"}
    return declared_identity


def verify_checkpoint_dir(
    checkpoint_dir: pathlib.Path,
    *,
    mode: VerificationMode = "full",
    verify_sha256: bool = True,
    repo_id: str | None = None,
    commit_sha: str | None = None,
    allow_missing_optional: bool = False,
    max_header_bytes: int = MAX_SAFETENSORS_HEADER_BYTES,
) -> VerificationReport:
    """Verify a local Kimi-K3.1-Pro checkpoint directory against the packaged official manifest."""
    return _verify_checkpoint_dir_with_manifest(
        checkpoint_dir,
        mode=mode,
        verify_sha256=verify_sha256,
        repo_id=repo_id,
        commit_sha=commit_sha,
        allow_missing_optional=allow_missing_optional,
        manifest=load_pinned_manifest(),
        max_header_bytes=max_header_bytes,
    )


def _verify_checkpoint_dir_with_manifest(
    checkpoint_dir: pathlib.Path,
    *,
    manifest: CheckpointIdentityManifest,
    mode: VerificationMode = "full",
    verify_sha256: bool = True,
    repo_id: str | None = None,
    commit_sha: str | None = None,
    allow_missing_optional: bool = False,
    max_header_bytes: int = MAX_SAFETENSORS_HEADER_BYTES,
) -> VerificationReport:
    """Internal verifier parameterized by manifest for offline unit-test fixtures."""
    m = manifest
    if mode not in ("full", "partial_shards", "metadata_only"):
        raise CheckpointIdentityError(
            "invalid_mode",
            f"Unsupported verification mode {mode!r}; expected 'full', 'partial_shards', or "
            "'metadata_only'.",
            details={"mode": mode},
        )
    if mode == "full" and not verify_sha256:
        raise CheckpointIdentityError(
            "full_mode_requires_sha256",
            "mode='full' forbids verify_sha256=False; full-checkpoint verification MUST "
            "cryptographically verify every shard SHA-256.",
        )

    declared_identity = _resolve_declared_identity(repo_id, commit_sha, m)

    root = pathlib.Path(checkpoint_dir)
    if not root.is_dir():
        raise CheckpointIdentityError(
            "missing_checkpoint_dir",
            f"Checkpoint directory does not exist: {root}",
            details={"checkpoint_dir": str(root)},
        )

    verified_files: list[str] = []
    missing_optional: list[str] = []
    for spec in sorted(m.artifacts, key=lambda a: a.path):
        file_path = root / spec.path
        if not file_path.is_file():
            if spec.required:
                raise CheckpointIdentityError(
                    "missing_required_file",
                    f"Required checkpoint file missing: {spec.path}",
                    details={"path": spec.path, "checkpoint_dir": str(root)},
                )
            if allow_missing_optional:
                missing_optional.append(spec.path)
                continue
            raise CheckpointIdentityError(
                "missing_optional_file",
                f"Optional metadata file missing with allow_missing_optional=False: {spec.path}",
                details={"path": spec.path, "checkpoint_dir": str(root)},
            )
        _verify_artifact_file(root, spec)
        verified_files.append(spec.path)

    shard_to_tensors, index_summary_checked = _verify_index_file(root / m.index_summary.filename, m)

    present_safetensors = sorted(p.name for p in root.glob("*.safetensors") if p.is_file())
    expected_shard_map = m.shard_map
    unexpected_shards = [name for name in present_safetensors if name not in expected_shard_map]
    if unexpected_shards:
        raise CheckpointIdentityError(
            "unexpected_shard_file",
            f"Unexpected .safetensors file(s) in {root}: {unexpected_shards[:5]}",
            details={"unexpected_shards": unexpected_shards},
        )

    verified_shards: list[str] = []
    structure_checked_shards: list[str] = []
    shard_details: list[dict[str, Any]] = []

    if mode == "metadata_only":
        unverified_shards = sorted(expected_shard_map.keys())
        shard_digests_verified = False
    else:
        if mode == "full":
            missing_shards = sorted(set(expected_shard_map.keys()) - set(present_safetensors))
            if missing_shards:
                raise CheckpointIdentityError(
                    "missing_shards",
                    f"mode='full' requires all {len(expected_shard_map)} shards; "
                    f"{len(missing_shards)} missing (e.g. {missing_shards[:5]}).",
                    details={
                        "missing_count": len(missing_shards),
                        "missing_sample": missing_shards[:10],
                    },
                )
            shards_to_check = sorted(expected_shard_map.keys())
        else:
            if not present_safetensors:
                raise CheckpointIdentityError(
                    "no_shards_present",
                    f"mode='partial_shards' requires at least 1 pinned .safetensors shard in "
                    f"{root}; found 0.",
                    details={"checkpoint_dir": str(root)},
                )
            shards_to_check = present_safetensors

        for shard_name in shards_to_check:
            detail = verify_shard_file(
                root / shard_name,
                expected_shard_map[shard_name],
                verify_sha256=verify_sha256,
                expected_tensor_names=shard_to_tensors[shard_name],
                max_header_bytes=max_header_bytes,
            )
            shard_details.append(detail)
            if verify_sha256:
                verified_shards.append(shard_name)
            else:
                structure_checked_shards.append(shard_name)

        checked_set = set(shards_to_check)
        unverified_shards = sorted(k for k in expected_shard_map if k not in checked_set)
        shard_digests_verified = bool(verify_sha256)

    return VerificationReport(
        schema_version=REPORT_SCHEMA_VERSION,
        mode=mode,
        checkpoint_dir=str(root),
        manifest_digest=compute_manifest_digest(m),
        expected_identity={"repo_id": m.repo_id, "commit_sha": m.commit_sha},
        declared_identity=declared_identity,
        verified_files=tuple(sorted(verified_files)),
        missing_optional_files=tuple(sorted(missing_optional)),
        index_verified=True,
        index_summary_checked=index_summary_checked,
        shard_digests_verified=shard_digests_verified,
        verified_shards=tuple(sorted(verified_shards)),
        structure_checked_shards=tuple(sorted(structure_checked_shards)),
        unverified_shards=tuple(unverified_shards),
        shard_details=tuple(shard_details),
    )


def verify_manifest_against_hf_tree(
    manifest: CheckpointIdentityManifest,
    tree_entries: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    """Verify every pinned shard, artifact, and excluded asset 1-to-1 against HF tree entries."""
    tree_files: dict[str, dict[str, Any]] = {}
    for entry in tree_entries:
        if entry.get("type") != "file":
            continue
        path = str(entry["path"])
        if path in tree_files:
            raise CheckpointIdentityError(
                "hf_tree_duplicate_path",
                f"Duplicate file path {path!r} in HF tree payload.",
                details={"path": path},
            )
        tree_files[path] = entry

    expected_paths = (
        set(manifest.artifact_map) | set(manifest.shard_map) | set(manifest.excluded_map)
    )
    actual_paths = set(tree_files)
    if actual_paths != expected_paths:
        missing = sorted(expected_paths - actual_paths)
        extra = sorted(actual_paths - expected_paths)
        raise CheckpointIdentityError(
            "hf_tree_file_set_mismatch",
            f"HF tree file set disagrees with manifest: {len(missing)} missing, "
            f"{len(extra)} unexpected.",
            details={"missing_sample": missing[:10], "extra_sample": extra[:10]},
        )

    for shard in manifest.shards:
        entry = tree_files[shard.path]
        size = entry.get("size")
        oid = entry.get("oid")
        lfs = entry.get("lfs")
        lfs_oid = lfs.get("oid") if isinstance(lfs, dict) else None
        lfs_size = lfs.get("size") if isinstance(lfs, dict) else None
        if (
            size != shard.size_bytes
            or oid != shard.git_oid
            or lfs_oid != shard.sha256
            or lfs_size != shard.size_bytes
        ):
            raise CheckpointIdentityError(
                "hf_tree_shard_mismatch",
                f"HF tree mismatch for shard {shard.path}: expected "
                f"(size={shard.size_bytes}, oid={shard.git_oid}, lfs_sha256={shard.sha256}), "
                f"got (size={size}, oid={oid}, lfs_sha256={lfs_oid}, lfs_size={lfs_size}).",
                details={
                    "path": shard.path,
                    "expected": {
                        "size_bytes": shard.size_bytes,
                        "git_oid": shard.git_oid,
                        "sha256": shard.sha256,
                    },
                    "actual": {
                        "size_bytes": size,
                        "git_oid": oid,
                        "lfs_sha256": lfs_oid,
                        "lfs_size": lfs_size,
                    },
                },
            )

    for art in manifest.artifacts:
        entry = tree_files[art.path]
        size = entry.get("size")
        oid = entry.get("oid")
        lfs = entry.get("lfs")
        is_lfs = isinstance(lfs, dict)
        lfs_oid = lfs.get("oid") if isinstance(lfs, dict) else None
        lfs_size = lfs.get("size") if isinstance(lfs, dict) else None
        if size != art.size_bytes or oid != art.git_oid or is_lfs != art.is_lfs:
            raise CheckpointIdentityError(
                "hf_tree_artifact_mismatch",
                f"HF tree metadata mismatch for artifact {art.path}.",
                details={
                    "path": art.path,
                    "expected": {
                        "size_bytes": art.size_bytes,
                        "git_oid": art.git_oid,
                        "is_lfs": art.is_lfs,
                    },
                    "actual": {"size_bytes": size, "git_oid": oid, "is_lfs": is_lfs},
                },
            )
        if art.is_lfs and (lfs_oid != art.sha256 or lfs_size != art.size_bytes):
            raise CheckpointIdentityError(
                "hf_tree_artifact_mismatch",
                f"HF tree LFS digest mismatch for artifact {art.path}.",
                details={
                    "path": art.path,
                    "expected_sha256": art.sha256,
                    "actual_lfs_sha256": lfs_oid,
                    "expected_size_bytes": art.size_bytes,
                    "actual_lfs_size": lfs_size,
                },
            )

    for excl in manifest.excluded_repo_files:
        entry = tree_files[excl.path]
        if entry.get("size") != excl.size_bytes or entry.get("oid") != excl.git_oid:
            raise CheckpointIdentityError(
                "hf_tree_excluded_mismatch",
                f"HF tree metadata mismatch for excluded file {excl.path}.",
                details={
                    "path": excl.path,
                    "expected_size_bytes": excl.size_bytes,
                    "actual_size_bytes": entry.get("size"),
                    "expected_git_oid": excl.git_oid,
                    "actual_git_oid": entry.get("oid"),
                },
            )

    return {
        "status": "passed",
        "repo_id": manifest.repo_id,
        "commit_sha": manifest.commit_sha,
        "shards_matched": len(manifest.shards),
        "shards_total": len(manifest.shards),
        "artifacts_matched": len(manifest.artifacts),
        "artifacts_total": len(manifest.artifacts),
        "excluded_matched": len(manifest.excluded_repo_files),
        "total_repo_files_matched": len(expected_paths),
    }


def fetch_hf_tree_entries(
    repo_id: str = CANONICAL_REPO_ID,
    commit_sha: str = CANONICAL_COMMIT_SHA,
    *,
    timeout: float = 30.0,
) -> list[dict[str, Any]]:
    """Fetch the full paginated HuggingFace tree metadata for a pinned repository commit."""
    url: str | None = (
        f"https://huggingface.co/api/models/{repo_id}/tree/{commit_sha}"
        "?recursive=true&expand=true"
    )
    entries: list[dict[str, Any]] = []
    while url is not None:
        req = urllib.request.Request(url, headers={"User-Agent": "rl-kernel-kimi-k31-identity/1.0"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            page_data = json.loads(resp.read().decode("utf-8"))
            if not isinstance(page_data, list):
                raise CheckpointIdentityError(
                    "hf_tree_fetch_error",
                    f"Unexpected non-list HF tree response from {url}.",
                )
            entries.extend(page_data)
            link_header = resp.headers.get("Link", "")
        match = re.search(r'<([^>]+)>;\s*rel="next"', link_header)
        url = match.group(1) if match else None
    return entries


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Verify a local Kimi-K3.1-Pro checkpoint and/or audit the pinned HF tree."
    )
    parser.add_argument(
        "--checkpoint-dir",
        type=pathlib.Path,
        default=None,
        help="Path to local checkpoint directory to verify.",
    )
    parser.add_argument(
        "--mode",
        choices=("full", "partial_shards", "metadata_only"),
        default="full",
        help="Verification mode for --checkpoint-dir (default: full).",
    )
    parser.add_argument(
        "--repo-id",
        type=str,
        default=None,
        help="Declared HuggingFace repo ID (validated strictly against pinned canonical ID).",
    )
    parser.add_argument(
        "--commit-sha",
        type=str,
        default=None,
        help="Declared HuggingFace commit SHA (validated strictly against pinned commit).",
    )
    parser.add_argument(
        "--allow-missing-optional",
        action="store_true",
        help="Allow optional repo metadata files (README.md, .gitattributes) to be absent.",
    )
    parser.add_argument(
        "--no-verify-sha256",
        action="store_true",
        help=(
            "Skip shard SHA-256 in partial_shards mode (routes shards to "
            "structure_checked_shards; forbidden in full mode)."
        ),
    )
    parser.add_argument(
        "--verify-hf-tree",
        action="store_true",
        help="Fetch pinned HF revision tree API and verify all 96 shards + 15 artifacts per-path.",
    )
    parser.add_argument(
        "--hf-tree-json",
        type=pathlib.Path,
        default=None,
        help="Offline JSON snapshot of paginated HF tree API entries to verify per-path.",
    )
    parser.add_argument(
        "--checkpoint-dir-label",
        type=str,
        default=None,
        help=(
            "Optional label written to report.checkpoint_dir instead of the local filesystem "
            "path (e.g. '<KIMI_K31_CHECKPOINT_DIR>')."
        ),
    )
    parser.add_argument(
        "--out",
        type=pathlib.Path,
        default=None,
        help="Write structured JSON verification report to this file (with trailing LF).",
    )
    parser.add_argument(
        "--print-manifest-digest",
        action="store_true",
        help="Print the canonical SHA-256 digest of the pinned manifest and exit.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_arg_parser()
    args = parser.parse_args(argv)
    # Production CLI trusts ONLY the packaged official Kimi-K3.1-Pro manifest.
    manifest = load_pinned_manifest()

    if args.print_manifest_digest:
        print(compute_manifest_digest(manifest))
        return 0

    if args.checkpoint_dir is None and not args.verify_hf_tree and args.hf_tree_json is None:
        parser.error("Provide --checkpoint-dir, --verify-hf-tree, or --hf-tree-json.")

    # Validate declared repo_id / commit_sha upfront across all verification modes.
    declared_identity = _resolve_declared_identity(args.repo_id, args.commit_sha, manifest)

    hf_tree_audit: dict[str, Any] | None = None
    if args.hf_tree_json is not None:
        tree_entries = json.loads(args.hf_tree_json.read_text(encoding="utf-8"))
        hf_tree_audit = verify_manifest_against_hf_tree(manifest, tree_entries)
    elif args.verify_hf_tree:
        tree_entries = fetch_hf_tree_entries(manifest.repo_id, manifest.commit_sha)
        hf_tree_audit = verify_manifest_against_hf_tree(manifest, tree_entries)

    payload: dict[str, Any]
    if args.checkpoint_dir is not None:
        report = verify_checkpoint_dir(
            args.checkpoint_dir,
            mode=args.mode,
            verify_sha256=not args.no_verify_sha256,
            repo_id=args.repo_id,
            commit_sha=args.commit_sha,
            allow_missing_optional=args.allow_missing_optional,
        )
        payload = report.to_dict()
        if args.checkpoint_dir_label is not None:
            payload["checkpoint_dir"] = args.checkpoint_dir_label
        if hf_tree_audit is not None:
            payload["hf_tree_audit"] = hf_tree_audit
    else:
        assert hf_tree_audit is not None
        payload = {
            "schema_version": REPORT_SCHEMA_VERSION,
            "mode": "hf_tree_only",
            "manifest_digest": compute_manifest_digest(manifest),
            "expected_identity": {
                "repo_id": manifest.repo_id,
                "commit_sha": manifest.commit_sha,
            },
            "declared_identity": declared_identity,
            "hf_tree_audit": hf_tree_audit,
        }

    rendered = json.dumps(payload, indent=2, sort_keys=False) + "\n"
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(rendered, encoding="utf-8")
    else:
        sys.stdout.write(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
