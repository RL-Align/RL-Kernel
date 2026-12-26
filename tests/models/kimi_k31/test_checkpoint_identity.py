# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Offline unit and synthetic fixture tests for Kimi-K3.1-Pro checkpoint identity (#924 #01)."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import pathlib
import struct
from typing import Any

import pytest

from rl_engine.models.kimi_k31 import (
    CANONICAL_COMMIT_SHA,
    CANONICAL_REPO_ID,
    MANIFEST_SCHEMA_VERSION,
    CheckpointIdentityError,
    CheckpointIdentityManifest,
)
from rl_engine.models.kimi_k31 import checkpoint_identity as ci_mod
from rl_engine.models.kimi_k31 import (
    compute_file_sha256,
    compute_manifest_digest,
    load_pinned_manifest,
    parse_safetensors_header,
    suggest_canonical_repo_id,
    validate_commit_sha,
    validate_repo_id,
    verify_checkpoint_dir,
    verify_manifest_against_hf_tree,
    verify_shard_file,
)
from rl_engine.models.kimi_k31.checkpoint_identity import _verify_checkpoint_dir_with_manifest
from rl_engine.models.kimi_k31.checkpoint_identity import main as cli_main

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
_PKG_DIR = _REPO_ROOT / "rl_engine" / "models" / "kimi_k31"


def _git_blob_oid(raw: bytes) -> str:
    header = f"blob {len(raw)}\x00".encode("utf-8")
    return hashlib.sha1(header + raw).hexdigest()


def _write_synthetic_safetensors(
    path: pathlib.Path,
    tensors: dict[str, tuple[str, list[int], bytes]],
    *,
    metadata: dict[str, str] | None = None,
) -> int:
    """Write a minimal valid safetensors file and return payload byte count."""
    header: dict[str, Any] = {}
    if metadata is not None:
        header["__metadata__"] = metadata
    offset = 0
    payload_parts: list[bytes] = []
    for name, (dtype, shape, raw_bytes) in tensors.items():
        end = offset + len(raw_bytes)
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [offset, end]}
        payload_parts.append(raw_bytes)
        offset = end
    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(header_bytes)) + header_bytes + b"".join(payload_parts))
    return offset


def _build_synthetic_checkpoint(
    tmp_path: pathlib.Path,
    *,
    include_optional: bool = True,
) -> tuple[pathlib.Path, CheckpointIdentityManifest, list[dict[str, Any]]]:
    """Create a 2-shard synthetic checkpoint directory, matching manifest, and HF tree payload."""
    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()

    shard1_name = "model-00001-of-000002.safetensors"
    shard2_name = "model-00002-of-000002.safetensors"
    payload1 = _write_synthetic_safetensors(
        ckpt / shard1_name,
        {
            "language_model.model.embed_tokens.weight": ("BF16", [2, 2], b"\x01\x02" * 4),
            "language_model.lm_head.weight": ("BF16", [2, 2], b"\x03\x04" * 4),
        },
        metadata={"format": "pt"},
    )
    payload2 = _write_synthetic_safetensors(
        ckpt / shard2_name,
        {"mm_projector.post_norm.weight": ("BF16", [4], b"\x05\x06" * 4)},
    )

    weight_map = {
        "language_model.model.embed_tokens.weight": shard1_name,
        "language_model.lm_head.weight": shard1_name,
        "mm_projector.post_norm.weight": shard2_name,
    }
    index_bytes = json.dumps(
        {"metadata": {"total_size": payload1 + payload2}, "weight_map": weight_map},
        indent=2,
    ).encode("utf-8")

    raw_files: dict[str, tuple[str, bool, bool, bytes]] = {
        "config.json": ("config", True, False, b'{"model_type":"kimi_k31"}'),
        "LICENSE": ("license", True, False, b"Kimi K3.1-Pro License\n"),
        "model.safetensors.index.json": ("index", True, True, index_bytes),
        "README.md": ("repo_metadata", False, False, b"# Synthetic K3.1\n"),
        ".gitattributes": ("repo_metadata", False, False, b"*.safetensors filter=lfs\n"),
    }

    artifacts_json: list[dict[str, Any]] = []
    tree_entries: list[dict[str, Any]] = []
    for fname, (category, required, is_lfs, content) in sorted(raw_files.items()):
        if required or include_optional:
            (ckpt / fname).write_bytes(content)
        sha = hashlib.sha256(content).hexdigest()
        oid = _git_blob_oid(content)
        artifacts_json.append(
            {
                "path": fname,
                "category": category,
                "required": required,
                "size_bytes": len(content),
                "git_oid": oid,
                "sha256": sha,
                "is_lfs": is_lfs,
            }
        )
        entry: dict[str, Any] = {
            "type": "file",
            "path": fname,
            "size": len(content),
            "oid": oid,
        }
        if is_lfs:
            entry["lfs"] = {"oid": sha, "size": len(content), "pointerSize": 130}
        tree_entries.append(entry)

    excl_bytes = b"PNG-LOGO"
    excl_oid = _git_blob_oid(excl_bytes)
    tree_entries.append(
        {
            "type": "file",
            "path": "assets/kimi-logo.png",
            "size": len(excl_bytes),
            "oid": excl_oid,
        }
    )

    shards_json: list[dict[str, Any]] = []
    for idx_num, (sname, n_tensors) in enumerate(((shard1_name, 2), (shard2_name, 1)), start=1):
        raw_shard = (ckpt / sname).read_bytes()
        sha = hashlib.sha256(raw_shard).hexdigest()
        oid = _git_blob_oid(raw_shard)
        shards_json.append(
            {
                "path": sname,
                "shard_index": idx_num,
                "size_bytes": len(raw_shard),
                "sha256": sha,
                "git_oid": oid,
                "num_tensors": n_tensors,
            }
        )
        tree_entries.append(
            {
                "type": "file",
                "path": sname,
                "size": len(raw_shard),
                "oid": oid,
                "lfs": {"oid": sha, "size": len(raw_shard), "pointerSize": 135},
            }
        )

    art_by_path = {a["path"]: a for a in artifacts_json}
    manifest_dict = {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "repo_id": CANONICAL_REPO_ID,
        "commit_sha": CANONICAL_COMMIT_SHA,
        "last_modified": "2026-11-25T03:03:38.000Z",
        "gated": False,
        "model_architecture": {"model_type": "kimi_k31"},
        "rejected_aliases": [
            {
                "repo_id": "moonshotai/Kimi-K3.1",
                "source": "radixark/miles#4666 and radixark/miles#4667 (scripts/run_kimi_k3.py)",
                "hf_api_status": 401,
                "reason": "Not an accessible public HF Hub repository (HTTP 401).",
            }
        ],
        "excluded_repo_files": [
            {
                "path": "assets/kimi-logo.png",
                "size_bytes": len(excl_bytes),
                "git_oid": excl_oid,
                "reason": "README visual asset only",
            }
        ],
        "license": {
            "name": "Kimi K3.1-Pro License",
            "hf_license_tag": "other",
            "hf_license_name": "kimi-k3.1-pro",
            "filename": "LICENSE",
            "size_bytes": art_by_path["LICENSE"]["size_bytes"],
            "sha256": art_by_path["LICENSE"]["sha256"],
            "spdx_id": None,
            "has_commercial_threshold_terms": True,
            "commercial_threshold_clauses": ["maas_20m_12m"],
            "internal_use_exempt": True,
            "upstream_notice_file": "THIRD_PARTY_LICENSE_KIMI_K31_PRO.txt",
        },
        "token_ids": {"vocab_size": 163840},
        "artifacts": artifacts_json,
        "index_summary": {
            "filename": "model.safetensors.index.json",
            "size_bytes": art_by_path["model.safetensors.index.json"]["size_bytes"],
            "sha256": art_by_path["model.safetensors.index.json"]["sha256"],
            "total_weight_bytes": payload1 + payload2,
            "num_tensors": 3,
            "num_shards": 2,
            "prefix_tensor_counts": {"language_model": 2, "mm_projector": 1},
        },
        "total_shard_bytes": sum(s["size_bytes"] for s in shards_json),
        "shards": shards_json,
    }
    manifest_file = tmp_path / "synthetic_manifest.json"
    manifest_file.write_text(json.dumps(manifest_dict, indent=2) + "\n", encoding="utf-8")
    return ckpt, load_pinned_manifest(manifest_file), tree_entries


# ---------------------------------------------------------------------------
# 1. Pinned manifest self-consistency, release_config.json, license & packaging
# ---------------------------------------------------------------------------


def test_pinned_manifest_self_consistency() -> None:
    manifest = load_pinned_manifest()
    assert manifest.schema_version == MANIFEST_SCHEMA_VERSION
    assert manifest.repo_id == CANONICAL_REPO_ID
    assert manifest.commit_sha == CANONICAL_COMMIT_SHA
    assert manifest.gated is False
    assert len(manifest.shards) == 96
    assert [s.shard_index for s in manifest.shards] == list(range(1, 97))
    assert manifest.total_shard_bytes == 1_561_293_160_568
    assert sum(s.size_bytes for s in manifest.shards) == 1_561_293_160_568
    assert manifest.index_summary.num_tensors == 497_340
    assert sum(s.num_tensors for s in manifest.shards) == 497_340
    assert manifest.index_summary.total_weight_bytes == 1_561_217_377_280

    assert len(manifest.artifacts) == 15
    assert len(manifest.required_artifacts) == 13
    assert {a.path for a in manifest.optional_artifacts} == {"README.md", ".gitattributes"}
    assert [e.path for e in manifest.excluded_repo_files] == ["assets/kimi-logo.png"]
    assert len(manifest.artifacts) + len(manifest.excluded_repo_files) + len(manifest.shards) == 112

    shard95 = manifest.shard_map["model-00095-of-000096.safetensors"]
    assert shard95.size_bytes == 92_289_328
    assert shard95.num_tensors == 3
    assert shard95.sha256 == "db95f23534af1cb3b09d321d632b87f2103865fda2e96734c83379d80c114cfe"

    assert manifest.token_ids["vocab_size"] == 163_840
    assert manifest.token_ids["config_eos_token_id"] == 163_586
    assert manifest.token_ids["tokenizer_eos_token_id"] == 163_585

    d1 = compute_manifest_digest(manifest)
    d2 = compute_manifest_digest(manifest)
    assert d1 == d2 and len(d1) == 64


def test_release_config_and_third_party_license_packaging() -> None:
    manifest = load_pinned_manifest()
    release_cfg = _PKG_DIR / "release_config.json"
    raw_bytes = release_cfg.read_bytes()
    assert raw_bytes.endswith(b"\n")
    assert len(raw_bytes) == 7304
    stripped = raw_bytes.removesuffix(b"\n")
    assert len(stripped) == manifest.artifact_map["config.json"].size_bytes
    assert hashlib.sha256(stripped).hexdigest() == manifest.artifact_map["config.json"].sha256
    parsed = json.loads(raw_bytes.decode("utf-8"))
    assert parsed["model_type"] == "kimi_k31"
    assert parsed["text_config"]["num_hidden_layers"] == 93

    notice_path = _PKG_DIR / manifest.license.upstream_notice_file
    assert notice_path.is_file()
    notice_text = notice_path.read_text(encoding="utf-8")
    assert notice_text.endswith("\n")
    assert "Kimi K3.1-Pro License" in notice_text
    assert "Copyright (c) 2026 Moonshot AI" in notice_text
    assert "release_config.json" in notice_text

    pyproject_text = (_REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    manifest_in_text = (_REPO_ROOT / "MANIFEST.in").read_text(encoding="utf-8")
    assert "models/kimi_k31/THIRD_PARTY_LICENSE_KIMI_K31_PRO.txt" in pyproject_text
    assert "rl_engine/models/kimi_k31/THIRD_PARTY_LICENSE_KIMI_K31_PRO.txt" in manifest_in_text


# ---------------------------------------------------------------------------
# 2. Miles naming discrepancy & per-field declared_identity provenance
# ---------------------------------------------------------------------------


def test_repo_id_and_commit_validation_rejects_miles_alias() -> None:
    assert validate_repo_id(CANONICAL_REPO_ID) == CANONICAL_REPO_ID
    assert validate_commit_sha(CANONICAL_COMMIT_SHA) == CANONICAL_COMMIT_SHA

    with pytest.raises(CheckpointIdentityError) as exc_info:
        validate_repo_id("moonshotai/Kimi-K3.1")
    assert exc_info.value.reason_code == "rejected_repo_alias"
    assert "4666" in str(exc_info.value)
    assert "401" in str(exc_info.value)
    assert CANONICAL_REPO_ID in str(exc_info.value)

    for stale_id in ("moonshotai/Kimi-K3", "Pinaster/Kimi-K3-4layer-64experts"):
        with pytest.raises(CheckpointIdentityError) as exc_stale:
            validate_repo_id(stale_id)
        assert exc_stale.value.reason_code == "rejected_repo_alias"

    with pytest.raises(CheckpointIdentityError) as exc_unknown:
        validate_repo_id("org/completely-unrelated")
    assert exc_unknown.value.reason_code == "unexpected_repo_id"

    with pytest.raises(CheckpointIdentityError) as exc_commit:
        validate_commit_sha("0" * 40)
    assert exc_commit.value.reason_code == "commit_sha_mismatch"

    hint = suggest_canonical_repo_id("moonshotai/Kimi-K3.1")
    assert hint["is_canonical"] is False
    assert hint["known_rejected_alias"] is True
    assert hint["canonical_repo_id"] == CANONICAL_REPO_ID


@pytest.mark.parametrize(
    ("repo_id", "commit_sha", "expected_repo_status", "expected_commit_status"),
    [
        (None, None, "not_provided", "not_provided"),
        (CANONICAL_REPO_ID, None, "matched", "not_provided"),
        (None, CANONICAL_COMMIT_SHA, "not_provided", "matched"),
        (CANONICAL_REPO_ID, CANONICAL_COMMIT_SHA, "matched", "matched"),
    ],
)
def test_declared_identity_per_field_status(
    tmp_path: pathlib.Path,
    repo_id: str | None,
    commit_sha: str | None,
    expected_repo_status: str,
    expected_commit_status: str,
) -> None:
    ckpt, manifest, _ = _build_synthetic_checkpoint(tmp_path)
    report = _verify_checkpoint_dir_with_manifest(
        ckpt,
        mode="metadata_only",
        repo_id=repo_id,
        commit_sha=commit_sha,
        manifest=manifest,
    )
    assert report.declared_identity["repo_id"] == {
        "value": repo_id,
        "status": expected_repo_status,
    }
    assert report.declared_identity["commit_sha"] == {
        "value": commit_sha,
        "status": expected_commit_status,
    }
    assert report.expected_identity == {
        "repo_id": CANONICAL_REPO_ID,
        "commit_sha": CANONICAL_COMMIT_SHA,
    }


# ---------------------------------------------------------------------------
# 3. Per-path HF tree cross-check (catches swapped shard SHA-256s)
# ---------------------------------------------------------------------------


def test_hf_tree_cross_check_passes_and_catches_swapped_shard_hashes(
    tmp_path: pathlib.Path,
) -> None:
    _, manifest, tree_entries = _build_synthetic_checkpoint(tmp_path)
    res = verify_manifest_against_hf_tree(manifest, tree_entries)
    assert res["status"] == "passed"
    assert res["shards_matched"] == 2
    assert res["artifacts_matched"] == 5
    assert res["excluded_matched"] == 1

    # Swap SHA-256 between the two shards (same set of hashes, same total size!)
    s0, s1 = manifest.shards
    swapped_manifest = dataclasses.replace(
        manifest,
        shards=(
            dataclasses.replace(s0, sha256=s1.sha256),
            dataclasses.replace(s1, sha256=s0.sha256),
        ),
    )
    with pytest.raises(CheckpointIdentityError) as exc_info:
        verify_manifest_against_hf_tree(swapped_manifest, tree_entries)
    assert exc_info.value.reason_code == "hf_tree_shard_mismatch"

    # Missing file in tree fails closed
    with pytest.raises(CheckpointIdentityError) as exc_missing:
        verify_manifest_against_hf_tree(manifest, tree_entries[:-1])
    assert exc_missing.value.reason_code == "hf_tree_file_set_mismatch"


# ---------------------------------------------------------------------------
# 4. Synthetic checkpoint verification: full, partial_shards, metadata_only
# ---------------------------------------------------------------------------


def test_public_verify_checkpoint_dir_pins_packaged_manifest(tmp_path: pathlib.Path) -> None:
    ckpt, manifest, _ = _build_synthetic_checkpoint(tmp_path)
    # Public API MUST NOT accept a caller-supplied manifest override
    with pytest.raises(TypeError):
        verify_checkpoint_dir(ckpt, mode="full", manifest=manifest)  # type: ignore[call-arg]
    # Passing a synthetic 2-shard directory to the public API MUST fail closed against the
    # packaged official 96-shard Kimi-K3.1-Pro manifest
    with pytest.raises(CheckpointIdentityError) as exc_info:
        verify_checkpoint_dir(ckpt, mode="full")
    assert exc_info.value.reason_code in ("missing_required_file", "artifact_size_mismatch")


def test_full_mode_pass_and_forbids_skipping_sha256(tmp_path: pathlib.Path) -> None:
    ckpt, manifest, _ = _build_synthetic_checkpoint(tmp_path)
    report = _verify_checkpoint_dir_with_manifest(
        ckpt,
        mode="full",
        verify_sha256=True,
        repo_id=CANONICAL_REPO_ID,
        commit_sha=CANONICAL_COMMIT_SHA,
        manifest=manifest,
    )
    assert report.shard_digests_verified is True
    assert len(report.verified_shards) == 2
    assert report.structure_checked_shards == ()
    assert report.unverified_shards == ()
    assert report.to_dict()["all_shards_verified_locally"] is True
    assert "2/2" in report.to_dict()["verification_scope_summary"]
    assert report.index_summary_checked["per_shard_tensor_counts_matched"] == 2

    with pytest.raises(CheckpointIdentityError) as exc_info:
        _verify_checkpoint_dir_with_manifest(
            ckpt, mode="full", verify_sha256=False, manifest=manifest
        )
    assert exc_info.value.reason_code == "full_mode_requires_sha256"

    # Deleting 1 shard fails full mode
    (ckpt / "model-00002-of-000002.safetensors").unlink()
    with pytest.raises(CheckpointIdentityError) as exc_missing:
        _verify_checkpoint_dir_with_manifest(ckpt, mode="full", manifest=manifest)
    assert exc_missing.value.reason_code == "missing_shards"


def test_partial_shards_separates_verified_and_structure_checked(tmp_path: pathlib.Path) -> None:
    ckpt, manifest, _ = _build_synthetic_checkpoint(tmp_path)
    (ckpt / "model-00001-of-000002.safetensors").unlink()

    report_strict = _verify_checkpoint_dir_with_manifest(
        ckpt,
        mode="partial_shards",
        verify_sha256=True,
        manifest=manifest,
    )
    assert report_strict.shard_digests_verified is True
    assert report_strict.verified_shards == ("model-00002-of-000002.safetensors",)
    assert report_strict.structure_checked_shards == ()
    assert report_strict.unverified_shards == ("model-00001-of-000002.safetensors",)
    assert report_strict.to_dict()["all_shards_verified_locally"] is False
    assert "1/2 shards unverified locally" in report_strict.to_dict()["verification_scope_summary"]

    report_fast = _verify_checkpoint_dir_with_manifest(
        ckpt,
        mode="partial_shards",
        verify_sha256=False,
        manifest=manifest,
    )
    assert report_fast.shard_digests_verified is False
    assert report_fast.verified_shards == ()
    assert report_fast.structure_checked_shards == ("model-00002-of-000002.safetensors",)
    assert report_fast.unverified_shards == ("model-00001-of-000002.safetensors",)
    assert report_fast.to_dict()["all_shards_verified_locally"] is False

    (ckpt / "model-00002-of-000002.safetensors").unlink()
    with pytest.raises(CheckpointIdentityError) as exc_none:
        _verify_checkpoint_dir_with_manifest(ckpt, mode="partial_shards", manifest=manifest)
    assert exc_none.value.reason_code == "no_shards_present"


def test_optional_file_policy_across_missing_present_and_corrupted(tmp_path: pathlib.Path) -> None:
    ckpt, manifest, _ = _build_synthetic_checkpoint(tmp_path, include_optional=False)

    with pytest.raises(CheckpointIdentityError) as exc_strict:
        _verify_checkpoint_dir_with_manifest(
            ckpt,
            mode="metadata_only",
            allow_missing_optional=False,
            manifest=manifest,
        )
    assert exc_strict.value.reason_code == "missing_optional_file"

    report = _verify_checkpoint_dir_with_manifest(
        ckpt,
        mode="metadata_only",
        allow_missing_optional=True,
        manifest=manifest,
    )
    assert report.missing_optional_files == (".gitattributes", "README.md")
    assert "README.md" not in report.verified_files
    assert ".gitattributes" not in report.verified_files

    # Corrupted optional file ALWAYS fails closed even with allow_missing_optional=True
    readme_spec = manifest.artifact_map["README.md"]
    (ckpt / "README.md").write_bytes(b"X" * readme_spec.size_bytes)
    with pytest.raises(CheckpointIdentityError) as exc_corrupt:
        _verify_checkpoint_dir_with_manifest(
            ckpt,
            mode="metadata_only",
            allow_missing_optional=True,
            manifest=manifest,
        )
    assert exc_corrupt.value.reason_code == "sha256_mismatch"


def test_single_byte_payload_corruption_fails_closed(tmp_path: pathlib.Path) -> None:
    ckpt, manifest, _ = _build_synthetic_checkpoint(tmp_path)
    shard_path = ckpt / "model-00002-of-000002.safetensors"
    raw = bytearray(shard_path.read_bytes())
    # Flip the very last byte (inside tensor payload; file size & safetensors header unchanged)
    raw[-1] ^= 0xFF
    shard_path.write_bytes(bytes(raw))

    # Header still parses cleanly with identical size and tensor names
    tensors, _ = parse_safetensors_header(shard_path)
    assert set(tensors.keys()) == {"mm_projector.post_norm.weight"}

    # Full and partial_shards with verify_sha256=True MUST fail closed on sha256_mismatch
    for mode in ("full", "partial_shards"):
        with pytest.raises(CheckpointIdentityError) as exc_info:
            _verify_checkpoint_dir_with_manifest(
                ckpt, mode=mode, verify_sha256=True, manifest=manifest
            )
        assert exc_info.value.reason_code == "sha256_mismatch"


def test_swapped_per_shard_num_tensors_fails_against_index(tmp_path: pathlib.Path) -> None:
    ckpt, manifest, _ = _build_synthetic_checkpoint(tmp_path)
    s0, s1 = manifest.shards
    assert s0.num_tensors == 2 and s1.num_tensors == 1
    swapped_counts_manifest = dataclasses.replace(
        manifest,
        shards=(
            dataclasses.replace(s0, num_tensors=1),
            dataclasses.replace(s1, num_tensors=2),
        ),
    )
    with pytest.raises(CheckpointIdentityError) as exc_info:
        _verify_checkpoint_dir_with_manifest(
            ckpt, mode="metadata_only", manifest=swapped_counts_manifest
        )
    assert exc_info.value.reason_code == "index_shard_tensor_count_mismatch"


def test_safetensors_header_cap_and_payload_relative_offsets(tmp_path: pathlib.Path) -> None:
    # (a) Header length exceeding max_header_bytes fails BEFORE reading header body
    oversized = tmp_path / "oversized_header.safetensors"
    oversized.write_bytes(struct.pack("<Q", 2048) + b"{}" + b"\x00" * 4096)
    with pytest.raises(CheckpointIdentityError) as exc_cap:
        parse_safetensors_header(oversized, max_header_bytes=1024)
    assert exc_cap.value.reason_code == "safetensors_header_too_large"

    # (b) data_offsets relative to payload start (8 + header_len):
    #     payload_size = 8 bytes, header_end = 8 + header_len > 40,
    #     end = 10 is < file_size but > payload_size -> MUST fail closed!
    bad_offset = tmp_path / "bad_offset.safetensors"
    hdr = json.dumps(
        {"t": {"dtype": "BF16", "shape": [2, 2], "data_offsets": [0, 10]}},
        separators=(",", ":"),
    ).encode("utf-8")
    bad_offset.write_bytes(struct.pack("<Q", len(hdr)) + hdr + b"\x00" * 8)
    assert 10 < bad_offset.stat().st_size
    with pytest.raises(CheckpointIdentityError) as exc_off:
        parse_safetensors_header(bad_offset)
    assert exc_off.value.reason_code == "safetensors_offset_out_of_bounds"

    # (c) Truncated header
    trunc = tmp_path / "truncated.safetensors"
    trunc.write_bytes(struct.pack("<Q", 500) + b"{")
    with pytest.raises(CheckpointIdentityError) as exc_trunc:
        parse_safetensors_header(trunc)
    assert exc_trunc.value.reason_code == "safetensors_truncated"

    # (d) Invalid JSON header
    bad_json = tmp_path / "bad_json.safetensors"
    bad_json.write_bytes(struct.pack("<Q", 4) + b"not!")
    with pytest.raises(CheckpointIdentityError) as exc_json:
        parse_safetensors_header(bad_json)
    assert exc_json.value.reason_code == "safetensors_invalid_header"


def test_fail_closed_on_missing_required_extra_shard_and_size_mismatch(
    tmp_path: pathlib.Path,
) -> None:
    ckpt, manifest, _ = _build_synthetic_checkpoint(tmp_path)

    # Extra stray .safetensors file
    stray = ckpt / "extra-stray.safetensors"
    stray.write_bytes(b"stray")
    with pytest.raises(CheckpointIdentityError) as exc_stray:
        _verify_checkpoint_dir_with_manifest(ckpt, mode="partial_shards", manifest=manifest)
    assert exc_stray.value.reason_code == "unexpected_shard_file"
    stray.unlink()

    # Shard size mismatch
    shard_path = ckpt / "model-00002-of-000002.safetensors"
    orig_bytes = shard_path.read_bytes()
    shard_path.write_bytes(orig_bytes + b"\x00")
    with pytest.raises(CheckpointIdentityError) as exc_size:
        _verify_checkpoint_dir_with_manifest(ckpt, mode="partial_shards", manifest=manifest)
    assert exc_size.value.reason_code == "shard_size_mismatch"
    shard_path.write_bytes(orig_bytes)

    # Missing required artifact
    (ckpt / "config.json").unlink()
    with pytest.raises(CheckpointIdentityError) as exc_req:
        _verify_checkpoint_dir_with_manifest(ckpt, mode="metadata_only", manifest=manifest)
    assert exc_req.value.reason_code == "missing_required_file"

    # Shard tensor names disagree with index weight_map
    shard2_spec = manifest.shard_map["model-00002-of-000002.safetensors"]
    with pytest.raises(CheckpointIdentityError) as exc_names:
        verify_shard_file(
            shard_path,
            shard2_spec,
            verify_sha256=False,
            expected_tensor_names={"mm_projector.wrong_name.weight"},
        )
    assert exc_names.value.reason_code == "shard_tensor_names_mismatch"


def test_safetensors_header_checks_dtype_shape_byte_length(tmp_path: pathlib.Path) -> None:
    # (a) Change a BF16 [2, 2] tensor shape to [3, 2] (needs 12 bytes) while keeping the
    #     exact same 8-byte data_offsets and identical total file size -> MUST fail closed!
    ckpt, manifest, _ = _build_synthetic_checkpoint(tmp_path)
    shard_path = ckpt / "model-00001-of-000002.safetensors"
    orig_bytes = shard_path.read_bytes()
    mutated = orig_bytes.replace(b'"shape":[2,2]', b'"shape":[3,2]', 1)
    assert mutated != orig_bytes
    assert len(mutated) == len(orig_bytes)
    shard_path.write_bytes(mutated)

    with pytest.raises(CheckpointIdentityError) as exc_hdr:
        parse_safetensors_header(shard_path)
    assert exc_hdr.value.reason_code == "safetensors_size_mismatch"

    # Even fast structure-only partial_shards (verify_sha256=False) MUST fail closed!
    with pytest.raises(CheckpointIdentityError) as exc_fast:
        _verify_checkpoint_dir_with_manifest(
            ckpt, mode="partial_shards", verify_sha256=False, manifest=manifest
        )
    assert exc_fast.value.reason_code == "safetensors_size_mismatch"

    # (b) Unknown dtype fails closed
    bad_dtype = tmp_path / "bad_dtype.safetensors"
    hdr = json.dumps(
        {"t": {"dtype": "BOGUS_DTYPE", "shape": [2], "data_offsets": [0, 4]}},
        separators=(",", ":"),
    ).encode("utf-8")
    bad_dtype.write_bytes(struct.pack("<Q", len(hdr)) + hdr + b"\x00" * 4)
    with pytest.raises(CheckpointIdentityError) as exc_dtype:
        parse_safetensors_header(bad_dtype)
    assert exc_dtype.value.reason_code == "safetensors_invalid_header"

    # (c) Non-string __metadata__ value (equal-length replacement "pt" -> 1234) fails closed
    shard_path.write_bytes(orig_bytes)
    bad_meta = orig_bytes.replace(b'"format":"pt"', b'"format":1234', 1)
    assert bad_meta != orig_bytes and len(bad_meta) == len(orig_bytes)
    shard_path.write_bytes(bad_meta)
    with pytest.raises(CheckpointIdentityError) as exc_meta:
        parse_safetensors_header(shard_path)
    assert exc_meta.value.reason_code == "safetensors_invalid_header"
    with pytest.raises(CheckpointIdentityError) as exc_meta_fast:
        _verify_checkpoint_dir_with_manifest(
            ckpt, mode="partial_shards", verify_sha256=False, manifest=manifest
        )
    assert exc_meta_fast.value.reason_code == "safetensors_invalid_header"


def test_safetensors_header_rejects_overlap_and_gap_and_allows_zero_len(
    tmp_path: pathlib.Path,
) -> None:
    # (a) Shift tensor #2 offsets [8, 16] back by 1 byte to [7, 15] -> overlaps tensor #1 [0, 8]
    #     while keeping exact file size, shape, and per-tensor byte length!
    ckpt, manifest, _ = _build_synthetic_checkpoint(tmp_path)
    shard_path = ckpt / "model-00001-of-000002.safetensors"
    orig_bytes = shard_path.read_bytes()
    mutated = orig_bytes.replace(b'"data_offsets":[8,16]', b'"data_offsets":[7,15]', 1)
    assert mutated != orig_bytes and len(mutated) == len(orig_bytes)
    shard_path.write_bytes(mutated)

    with pytest.raises(CheckpointIdentityError) as exc_overlap:
        parse_safetensors_header(shard_path)
    assert exc_overlap.value.reason_code == "safetensors_offset_overlap"

    with pytest.raises(CheckpointIdentityError) as exc_fast:
        _verify_checkpoint_dir_with_manifest(
            ckpt, mode="partial_shards", verify_sha256=False, manifest=manifest
        )
    assert exc_fast.value.reason_code == "safetensors_offset_overlap"

    # (b) Unreferenced gap / trailing bytes in payload fails closed
    gap_file = tmp_path / "gap.safetensors"
    gap_hdr = json.dumps(
        {
            "a": {"dtype": "U8", "shape": [4], "data_offsets": [0, 4]},
            "b": {"dtype": "U8", "shape": [4], "data_offsets": [6, 10]},
        },
        separators=(",", ":"),
    ).encode("utf-8")
    gap_file.write_bytes(struct.pack("<Q", len(gap_hdr)) + gap_hdr + b"\x00" * 10)
    with pytest.raises(CheckpointIdentityError) as exc_gap:
        parse_safetensors_header(gap_file)
    assert exc_gap.value.reason_code == "safetensors_offset_gap"

    trailing_file = tmp_path / "trailing.safetensors"
    tr_hdr = json.dumps(
        {"a": {"dtype": "U8", "shape": [4], "data_offsets": [0, 4]}},
        separators=(",", ":"),
    ).encode("utf-8")
    trailing_file.write_bytes(struct.pack("<Q", len(tr_hdr)) + tr_hdr + b"\x00" * 8)
    with pytest.raises(CheckpointIdentityError) as exc_tr:
        parse_safetensors_header(trailing_file)
    assert exc_tr.value.reason_code == "safetensors_offset_gap"

    # (c) Zero-length tensors at valid boundaries pass cleanly
    zero_file = tmp_path / "zero_len.safetensors"
    _write_synthetic_safetensors(
        zero_file,
        {
            "empty_start": ("BF16", [0, 4], b""),
            "weights": ("BF16", [2, 2], b"\x01\x02" * 4),
            "empty_end": ("F32", [0], b""),
        },
    )
    tensors, _ = parse_safetensors_header(zero_file)
    assert set(tensors.keys()) == {"empty_start", "weights", "empty_end"}


@pytest.mark.parametrize("dtype_name", ["F8_E8M0", "F8_E4M3FNUZ", "F8_E5M2FNUZ"])
def test_safetensors_header_supports_safetensors_080_fp8_dtypes(
    tmp_path: pathlib.Path, dtype_name: str
) -> None:
    st_file = tmp_path / f"{dtype_name.lower()}.safetensors"
    _write_synthetic_safetensors(st_file, {"scale_or_w": (dtype_name, [2, 4], b"\x7f" * 8)})
    tensors, _ = parse_safetensors_header(st_file)
    assert tensors["scale_or_w"]["dtype"] == dtype_name


@pytest.mark.parametrize("bad_chunk_bytes", [0, -1, -1024, False, True])
def test_compute_file_sha256_rejects_invalid_chunk_bytes(
    tmp_path: pathlib.Path, bad_chunk_bytes: Any
) -> None:
    sample = tmp_path / "sample.bin"
    sample.write_bytes(b"non-empty-payload")
    with pytest.raises(CheckpointIdentityError) as exc_info:
        compute_file_sha256(sample, chunk_bytes=bad_chunk_bytes)
    assert exc_info.value.reason_code == "invalid_argument"


def test_cli_end_to_end_offline_and_rejects_manifest_override(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ckpt, manifest, tree_entries = _build_synthetic_checkpoint(tmp_path)
    manifest_file = tmp_path / "synthetic_manifest.json"
    tree_file = tmp_path / "tree.json"
    out_file = tmp_path / "report.json"
    tree_file.write_text(json.dumps(tree_entries), encoding="utf-8")

    # Production CLI MUST reject --manifest override so synthetic fixtures cannot forge official IDs
    with pytest.raises(SystemExit) as exc_arg:
        cli_main(["--manifest", str(manifest_file), "--print-manifest-digest"])
    assert exc_arg.value.code == 2

    # Fixture injection stays strictly in the test layer via monkeypatch
    monkeypatch.setattr(ci_mod, "load_pinned_manifest", lambda *_a, **_kw: manifest)

    rc = cli_main(
        [
            "--checkpoint-dir",
            str(ckpt),
            "--checkpoint-dir-label",
            "<KIMI_K31_CHECKPOINT_DIR>",
            "--mode",
            "full",
            "--repo-id",
            CANONICAL_REPO_ID,
            "--commit-sha",
            CANONICAL_COMMIT_SHA,
            "--hf-tree-json",
            str(tree_file),
            "--out",
            str(out_file),
        ]
    )
    assert rc == 0
    raw = out_file.read_text(encoding="utf-8")
    assert raw.endswith("\n")
    report = json.loads(raw)
    assert report["checkpoint_dir"] == "<KIMI_K31_CHECKPOINT_DIR>"
    assert report["all_shards_verified_locally"] is True
    assert report["verified_shards_count"] == 2
    assert report["hf_tree_audit"]["shards_matched"] == 2
    assert report["manifest_digest"] == compute_manifest_digest(manifest)
    assert compute_file_sha256(out_file) == hashlib.sha256(raw.encode("utf-8")).hexdigest()


def test_cli_hf_tree_only_validates_declared_identity(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, manifest, tree_entries = _build_synthetic_checkpoint(tmp_path)
    tree_file = tmp_path / "tree.json"
    out_file = tmp_path / "tree_report.json"
    tree_file.write_text(json.dumps(tree_entries), encoding="utf-8")
    monkeypatch.setattr(ci_mod, "load_pinned_manifest", lambda *_a, **_kw: manifest)

    # Wrong Miles alias MUST fail closed even in hf_tree_only mode
    with pytest.raises(CheckpointIdentityError) as exc_alias:
        cli_main(["--hf-tree-json", str(tree_file), "--repo-id", "moonshotai/Kimi-K3.1"])
    assert exc_alias.value.reason_code == "rejected_repo_alias"

    # Wrong commit SHA MUST fail closed even in hf_tree_only mode
    with pytest.raises(CheckpointIdentityError) as exc_commit:
        cli_main(["--hf-tree-json", str(tree_file), "--commit-sha", "0" * 40])
    assert exc_commit.value.reason_code == "commit_sha_mismatch"

    # Valid partial declaration (repo_id only) passes and records per-field declared_identity
    rc = cli_main(
        [
            "--hf-tree-json",
            str(tree_file),
            "--repo-id",
            CANONICAL_REPO_ID,
            "--out",
            str(out_file),
        ]
    )
    assert rc == 0
    report = json.loads(out_file.read_text(encoding="utf-8"))
    assert report["mode"] == "hf_tree_only"
    assert report["declared_identity"] == {
        "repo_id": {"value": CANONICAL_REPO_ID, "status": "matched"},
        "commit_sha": {"value": None, "status": "not_provided"},
    }
    assert report["hf_tree_audit"]["shards_matched"] == 2


# ---------------------------------------------------------------------------
# 5. Optional env-gated real-shard verification test (skips in offline CI)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    not os.environ.get("RLK_KIMI_K31_CHECKPOINT_DIR"),
    reason="Set RLK_KIMI_K31_CHECKPOINT_DIR to run real Kimi-K3.1-Pro shard #95 verification",
)
def test_real_shard95_checkpoint_verification() -> None:
    ckpt_dir = pathlib.Path(os.environ["RLK_KIMI_K31_CHECKPOINT_DIR"])
    report = verify_checkpoint_dir(
        ckpt_dir,
        mode="partial_shards",
        verify_sha256=True,
        repo_id=CANONICAL_REPO_ID,
        commit_sha=CANONICAL_COMMIT_SHA,
    )
    assert "model-00095-of-000096.safetensors" in report.verified_shards
    assert report.shard_digests_verified is True
    assert report.index_summary_checked["per_shard_tensor_counts_matched"] == 96
