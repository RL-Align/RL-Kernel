# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Tests for MAGI-2 Preview checkpoint identity and metadata validator (RFC #1114 row 01)."""

from __future__ import annotations

import copy
import json
import struct
from pathlib import Path
from typing import Any

import pytest

from rl_engine.models.magi2.checkpoint_identity import (
    EXPECTED_LICENSE_SPDX,
    PREVIEW_NUM_LAYERS,
    PREVIEW_NUM_SHARDS,
    PREVIEW_NUM_WEIGHT_KEYS,
    PREVIEW_TOTAL_SIZE_BYTES,
    PUBLISHED_CODE_COMPONENT_HASHES,
    PUBLISHED_CONFIG_HASHES,
    PUBLISHED_INDEX_HASHES,
    SANDAI_CODE_REVISION,
    SANDAI_WEIGHTS_REVISION,
    CheckpointIdentityError,
    CheckpointIdentitySpec,
    detect_license_spdx_from_text,
    expected_preview_weight_keys,
    read_safetensors_header,
    sha256_file,
    validate_checkpoint_metadata,
    validate_local_checkpoint,
)


def _make_valid_preview_config() -> dict[str, Any]:
    return {
        "engine_config": {
            "seed": 42,
            "cp_size": 8,
            "ep_size": 8,
            "cp_strategy": "cp_ulysses",
        },
        "arch_config": {
            "num_layers": 40,
            "hidden_size": 3072,
            "head_dim": 128,
            "num_query_groups": 24,
            "video_in_channels": 48,
            "audio_in_channels": 64,
            "text_in_channels": 5120,
            "params_dtype": "bfloat16",
            "mm_layers": [0, 1, 38, 39],
            "activation_type": "swiglu7",
            "attn_gating": {"enable": True},
            "attn_sinks": {"enable": True, "sink_token_num": 1},
            "mhc_config": {"enable": True, "num_stream": 4, "alpha_init": 0.01},
            "moe_config": {
                "num_experts": 256,
                "top_k": 6,
                "score_func": "sigmoid",
                "route_norm": True,
                "route_scale": 4.9,
                "moe_layers": list(range(2, 38)),
                "expert_intermediate_size": 1280,
                "num_heads": 12,
            },
        },
        "evaluation_config": {
            "shift": 7.0,
            "num_inference_steps": 100,
            "video_txt_guidance_scale": 5.0,
            "audio_txt_guidance_scale": 7.0,
            "data_proxy_config": {"add_time_token": False},
        },
    }


def _make_valid_preview_index(
    num_shards: int = PREVIEW_NUM_SHARDS,
) -> tuple[dict[str, Any], list[str]]:
    keys = sorted(expected_preview_weight_keys())
    shards = [f"model-{i:05d}-of-{num_shards:05d}.safetensors" for i in range(1, num_shards + 1)]
    weight_map = {key: shards[idx % num_shards] for idx, key in enumerate(keys)}
    index = {
        "metadata": {"total_size": PREVIEW_TOTAL_SIZE_BYTES},
        "weight_map": weight_map,
    }
    return index, shards


def _write_minimal_safetensors(path: Path, tensor_names: list[str]) -> None:
    header: dict[str, Any] = {"__metadata__": {"format": "pt"}}
    offset = 0
    for name in tensor_names:
        header[name] = {"dtype": "BF16", "shape": [1], "data_offsets": [offset, offset + 2]}
        offset += 2
    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    payload = b"\x00" * offset
    path.write_bytes(struct.pack("<Q", len(header_bytes)) + header_bytes + payload)


def test_pinned_constants_and_canonical_key_count() -> None:
    keys = expected_preview_weight_keys()
    assert len(keys) == PREVIEW_NUM_WEIGHT_KEYS == 1371
    assert SANDAI_CODE_REVISION == "073c84f2102ec3c9287623113a103c14402770ad"
    assert SANDAI_WEIGHTS_REVISION == "2dea51b64db47ee5b4402d36fd90829a0c58913b"
    assert EXPECTED_LICENSE_SPDX == "Apache-2.0"
    assert "configs/magi2_preview.json" in PUBLISHED_CONFIG_HASHES
    assert "preview/model.safetensors.index.json" in PUBLISHED_INDEX_HASHES
    assert "inference/model/magi2_preview.py" in PUBLISHED_CODE_COMPONENT_HASHES


def test_valid_metadata_separates_published_and_locally_verified_hashes() -> None:
    config = _make_valid_preview_config()
    index, shards = _make_valid_preview_index()
    # Provide only one locally verified hash; all others must remain published_only (not copied).
    one_path = "configs/magi2_preview.json"
    one_hash = PUBLISHED_CONFIG_HASHES[one_path]

    report = validate_checkpoint_metadata(
        code_revision=SANDAI_CODE_REVISION,
        weights_revision=SANDAI_WEIGHTS_REVISION,
        preview_config=config,
        preview_index=index,
        available_shards=shards,
        locally_verified_hashes={one_path: one_hash},
        code_license_spdx="Apache-2.0",
        weights_license_spdx="Apache-2.0",
        license_sources=("code:LICENSE", "weights:README.md"),
    )
    assert report.valid is True
    assert report.checked_shards == PREVIEW_NUM_SHARDS
    assert report.checked_weight_keys == PREVIEW_NUM_WEIGHT_KEYS
    assert report.license_check.passed is True
    assert report.license_check.checked_sources == ("code:LICENSE", "weights:README.md")
    # Strict separation: published_hashes has all pinned entries, locally_verified has only 1.
    assert len(report.published_hashes) == (
        len(PUBLISHED_CONFIG_HASHES)
        + len(PUBLISHED_INDEX_HASHES)
        + len(PUBLISHED_CODE_COMPONENT_HASHES)
    )
    assert dict(report.locally_verified_hashes) == {one_path: one_hash}
    by_path = {entry.path: entry for entry in report.hash_entries}
    assert by_path[one_path].status == "verified"
    assert by_path["preview/model.safetensors.index.json"].status == "published_only"
    assert by_path["preview/model.safetensors.index.json"].local_sha256 is None

    # JSON serialization round-trips cleanly.
    parsed = json.loads(report.to_json())
    assert parsed["valid"] is True
    assert parsed["locally_verified_hashes"] == {one_path: one_hash}


def test_rejects_wrong_code_and_weights_revisions() -> None:
    config = _make_valid_preview_config()
    index, shards = _make_valid_preview_index()

    with pytest.raises(CheckpointIdentityError) as exc_info:
        validate_checkpoint_metadata(
            code_revision="1" * 40,
            weights_revision="2" * 40,
            preview_config=config,
            preview_index=index,
            available_shards=shards,
            code_license_spdx="Apache-2.0",
        )
    codes = {issue.code for issue in exc_info.value.issues}
    assert "code_revision_mismatch" in codes
    assert "weights_revision_mismatch" in codes


def test_rejects_missing_shards_missing_keys_and_path_traversal() -> None:
    config = _make_valid_preview_config()
    index, shards = _make_valid_preview_index()

    # Missing two shards from available_shards.
    with pytest.raises(CheckpointIdentityError) as exc_shard:
        validate_checkpoint_metadata(
            code_revision=SANDAI_CODE_REVISION,
            weights_revision=SANDAI_WEIGHTS_REVISION,
            preview_config=config,
            preview_index=index,
            available_shards=shards[:-2],
            code_license_spdx="Apache-2.0",
        )
    assert any(i.code == "missing_shard" for i in exc_shard.value.issues)

    # Missing required weight key.
    index_missing_key = copy.deepcopy(index)
    del index_missing_key["weight_map"]["block.layers.2.mlp.moe_mlp.W_gate"]
    with pytest.raises(CheckpointIdentityError) as exc_key:
        validate_checkpoint_metadata(
            code_revision=SANDAI_CODE_REVISION,
            weights_revision=SANDAI_WEIGHTS_REVISION,
            preview_config=config,
            preview_index=index_missing_key,
            available_shards=shards,
            code_license_spdx="Apache-2.0",
        )
    assert any(
        i.code == "missing_weight_key" and "block.layers.2.mlp.moe_mlp.W_gate" in i.message
        for i in exc_key.value.issues
    )

    # Path traversal shard name in weight_map rejected.
    index_traversal = copy.deepcopy(index)
    index_traversal["weight_map"]["pre_adapter.rope.bands"] = "../evil.safetensors"
    with pytest.raises(CheckpointIdentityError) as exc_trav:
        validate_checkpoint_metadata(
            code_revision=SANDAI_CODE_REVISION,
            weights_revision=SANDAI_WEIGHTS_REVISION,
            preview_config=config,
            preview_index=index_traversal,
            available_shards=shards,
            code_license_spdx="Apache-2.0",
        )
    assert any(i.code == "invalid_shard_name" for i in exc_trav.value.issues)


def test_rejects_incompatible_layer_expert_mhc_and_time_token_metadata() -> None:
    index, shards = _make_valid_preview_index()
    bad_cfg = _make_valid_preview_config()
    bad_cfg["arch_config"]["num_layers"] = 30
    bad_cfg["arch_config"]["moe_config"]["num_heads"] = 16
    bad_cfg["arch_config"]["moe_config"]["top_k"] = 8
    bad_cfg["arch_config"]["moe_config"]["route_scale"] = 2.5
    bad_cfg["arch_config"]["mhc_config"]["num_stream"] = 2
    bad_cfg["evaluation_config"]["data_proxy_config"]["add_time_token"] = True

    with pytest.raises(CheckpointIdentityError) as exc_info:
        validate_checkpoint_metadata(
            code_revision=SANDAI_CODE_REVISION,
            weights_revision=SANDAI_WEIGHTS_REVISION,
            preview_config=bad_cfg,
            preview_index=index,
            available_shards=shards,
            code_license_spdx="Apache-2.0",
        )
    fields = {issue.field for issue in exc_info.value.issues}
    assert "config.arch_config.num_layers" in fields
    assert "config.arch_config.moe_config.num_heads" in fields
    assert "config.arch_config.moe_config.top_k" in fields
    assert "config.arch_config.moe_config.route_scale" in fields
    assert "config.arch_config.mhc_config" in fields
    assert "config.evaluation_config.data_proxy_config.add_time_token" in fields


def test_rejects_hash_mismatch_and_license_mismatch() -> None:
    config = _make_valid_preview_config()
    index, shards = _make_valid_preview_index()

    with pytest.raises(CheckpointIdentityError) as exc_info:
        validate_checkpoint_metadata(
            code_revision=SANDAI_CODE_REVISION,
            weights_revision=SANDAI_WEIGHTS_REVISION,
            preview_config=config,
            preview_index=index,
            available_shards=shards,
            locally_verified_hashes={"configs/magi2_preview.json": "0" * 64},
            code_license_spdx="MIT",
            weights_license_spdx="Apache-2.0",
        )
    codes = {issue.code for issue in exc_info.value.issues}
    assert "hash_mismatch" in codes
    assert "license_mismatch" in codes

    # Missing license when require_license=True is also rejected.
    with pytest.raises(CheckpointIdentityError) as exc_no_lic:
        validate_checkpoint_metadata(
            code_revision=SANDAI_CODE_REVISION,
            weights_revision=SANDAI_WEIGHTS_REVISION,
            preview_config=config,
            preview_index=index,
            available_shards=shards,
        )
    assert any(i.code == "license_mismatch" for i in exc_no_lic.value.issues)


def test_local_directory_validation_with_header_only_safetensors_check(tmp_path: Path) -> None:
    # Build a synthetic reduced-shard local checkout + weights dir to verify file hashing,
    # license parsing, and zero-copy safetensors header validation without multi-GB weights.
    code_dir = tmp_path / "code"
    weights_dir = tmp_path / "weights"
    (code_dir / "configs").mkdir(parents=True)
    (weights_dir / "preview").mkdir(parents=True)

    cfg = _make_valid_preview_config()
    cfg_path = code_dir / "configs/magi2_preview.json"
    cfg_path.write_text(json.dumps(cfg), encoding="utf-8")

    (code_dir / "LICENSE").write_text(
        "Apache License\nVersion 2.0, January 2004\n", encoding="utf-8"
    )
    (weights_dir / "README.md").write_text(
        "---\nlicense: apache-2.0\n---\n# MAGI-2\n", encoding="utf-8"
    )

    index, shards = _make_valid_preview_index(num_shards=2)
    index_path = weights_dir / "preview/model.safetensors.index.json"
    index_path.write_text(json.dumps(index), encoding="utf-8")

    shard_keys: dict[str, list[str]] = {s: [] for s in shards}
    for key, shard in index["weight_map"].items():
        shard_keys[shard].append(key)
    for shard, keys in shard_keys.items():
        _write_minimal_safetensors(weights_dir / "preview" / shard, keys)

    spec = CheckpointIdentitySpec(
        published_config_hashes={"configs/magi2_preview.json": sha256_file(cfg_path)},
        published_index_hashes={"preview/model.safetensors.index.json": sha256_file(index_path)},
        published_code_component_hashes={},
        expected_num_shards=2,
        expected_total_size_bytes=PREVIEW_TOTAL_SIZE_BYTES,
    )

    report = validate_local_checkpoint(
        code_dir=code_dir,
        weights_dir=weights_dir,
        code_revision=SANDAI_CODE_REVISION,
        weights_revision=SANDAI_WEIGHTS_REVISION,
        inspect_shard_headers=True,
        spec=spec,
    )
    assert report.valid is True
    assert report.checked_shards == 2
    assert report.checked_weight_keys == PREVIEW_NUM_WEIGHT_KEYS
    assert report.license_check.code_license_spdx == "Apache-2.0"
    assert report.license_check.weights_license_spdx == "Apache-2.0"
    assert report.locally_verified_hashes["configs/magi2_preview.json"] == sha256_file(cfg_path)

    # Removing one key from shard 1 header is caught by zero-copy header validation.
    _write_minimal_safetensors(weights_dir / "preview" / shards[0], shard_keys[shards[0]][1:])
    with pytest.raises(CheckpointIdentityError) as exc_hdr:
        validate_local_checkpoint(
            code_dir=code_dir,
            weights_dir=weights_dir,
            code_revision=SANDAI_CODE_REVISION,
            weights_revision=SANDAI_WEIGHTS_REVISION,
            inspect_shard_headers=True,
            spec=spec,
        )
    assert any(i.code == "missing_weight_key" for i in exc_hdr.value.issues)

    # Restore shard 0 and corrupt weights README license -> fails despite valid code LICENSE.
    _write_minimal_safetensors(weights_dir / "preview" / shards[0], shard_keys[shards[0]])
    (weights_dir / "README.md").write_text(
        "# MAGI-2 without license frontmatter\n", encoding="utf-8"
    )
    with pytest.raises(CheckpointIdentityError) as exc_lic:
        validate_local_checkpoint(
            code_dir=code_dir,
            weights_dir=weights_dir,
            code_revision=SANDAI_CODE_REVISION,
            weights_revision=SANDAI_WEIGHTS_REVISION,
            inspect_shard_headers=True,
            spec=spec,
        )
    assert any(i.code == "license_mismatch" for i in exc_lic.value.issues)


def test_safetensors_header_reader_and_license_detector_edge_cases(tmp_path: Path) -> None:
    # Truncated file rejected.
    bad_file = tmp_path / "trunc.safetensors"
    bad_file.write_bytes(b"\x01\x02")
    with pytest.raises(ValueError, match="truncated"):
        read_safetensors_header(bad_file)

    # Oversized header length rejected safely without huge allocation.
    huge_hdr = tmp_path / "huge.safetensors"
    huge_hdr.write_bytes(struct.pack("<Q", 1024 * 1024 * 1024) + b"{}")
    with pytest.raises(ValueError, match="invalid header length"):
        read_safetensors_header(huge_hdr)

    # License detection handles HF frontmatter, Apache LICENSE text, and unknown text.
    assert detect_license_spdx_from_text("---\nlicense: apache-2.0\n---\n") == "Apache-2.0"
    assert (
        detect_license_spdx_from_text("   Apache License\nVersion 2.0, January 2004")
        == "Apache-2.0"
    )
    assert detect_license_spdx_from_text("Proprietary license") is None
    assert PREVIEW_NUM_LAYERS == 40
