# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""CPU-only tests for the pinned Qwen3.8-27B checkpoint identity."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import pytest

from rl_engine.config.workload import weight_snapshot_hash
from rl_engine.models.qwen3_8.checkpoint_identity import (
    MODEL_ID,
    REVISION,
    CheckpointIdentityError,
    CheckpointManifest,
    default_manifest_path,
    load_checkpoint_manifest,
)


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _write_synthetic_checkpoint(
    tmp_path: Path,
    *,
    corrupt_file: bool = False,
    corrupt_shard: bool = False,
    index_shard: str | None = None,
) -> CheckpointManifest:
    config = b'{"model_type": "qwen3_5"}\n'
    (tmp_path / "config.json").write_bytes(config)
    file_record = {
        "path": "config.json",
        "size_bytes": len(config),
        "sha256": _sha(config),
    }

    shards = []
    weight_map = {}
    total_size = 0
    for index in range(1, 19):
        name = f"model-{index:05d}-of-00018.safetensors"
        payload = f"synthetic-shard-{index}\n".encode()
        (tmp_path / name).write_bytes(payload)
        shards.append(
            {
                "filename": name,
                "size_bytes": len(payload),
                "sha256": _sha(payload),
            }
        )
        weight_map[f"tensor.{index}"] = name
        total_size += len(payload)

    index_payload = json.dumps(
        {
            "metadata": {"total_size": total_size},
            "weight_map": weight_map,
        }
    ).encode()
    (tmp_path / "model.safetensors.index.json").write_bytes(index_payload)
    index_record = {
        "path": "model.safetensors.index.json",
        "size_bytes": len(index_payload),
        "sha256": _sha(index_payload),
        "tensor_count": len(weight_map),
        "total_size_bytes": total_size,
        "shard_count": len(shards),
    }

    if corrupt_file:
        file_record["sha256"] = "0" * 64
    if corrupt_shard:
        shards[0]["sha256"] = "0" * 64
        (tmp_path / shards[0]["filename"]).write_bytes(b"tampered\n")
        shards[0]["size_bytes"] = len(b"tampered\n")
    if index_shard is not None:
        weight_map["tensor.1"] = index_shard
        index_payload = json.dumps(
            {"metadata": {"total_size": total_size}, "weight_map": weight_map}
        ).encode()
        (tmp_path / "model.safetensors.index.json").write_bytes(index_payload)
        index_record["size_bytes"] = len(index_payload)
        index_record["sha256"] = _sha(index_payload)

    raw = {
        "schema": "qwen3_8_27b.checkpoint_identity.v1",
        "model_id": MODEL_ID,
        "revision": REVISION,
        "short_revision": "37561816",
        "license": "apache-2.0",
        "architectures": ["Qwen3_5ForConditionalGeneration"],
        "files": [file_record],
        "weight_index": index_record,
        "shards": shards,
        "weight_snapshot_content_hash": weight_snapshot_hash(shards),
    }
    manifest_path = tmp_path / "checkpoint_manifest.json"
    manifest_path.write_text(json.dumps(raw), encoding="utf-8")
    return CheckpointManifest.load(manifest_path)


def test_committed_manifest_pins_real_checkpoint():
    manifest = load_checkpoint_manifest()
    assert manifest.model_id == MODEL_ID
    assert manifest.revision == REVISION
    assert manifest.license == "apache-2.0"
    assert len(manifest.files) == 10
    assert len(manifest.shards) == 18
    assert manifest.weight_index.tensor_count == 1199
    assert manifest.weight_index.total_size_bytes == 55_562_855_904
    assert manifest.weight_index.shard_count == 18
    assert tuple(record.path for record in manifest.files) == (
        "config.json",
        "generation_config.json",
        "tokenizer_config.json",
        "tokenizer.json",
        "vocab.json",
        "merges.txt",
        "chat_template.jinja",
        "preprocessor_config.json",
        "video_preprocessor_config.json",
        "LICENSE",
    )
    assert manifest.weight_snapshot_content_hash == (
        "4948fb6009cd7295e9ab7cfff8746698867a5eaea1089b3632d495f0f4847fc4"
    )


def test_committed_manifest_path_is_repo_relative():
    path = default_manifest_path()
    assert path.is_file()
    assert path.parent.name == "qwen3_8_27b"
    assert path.parent.parent.name == "models"


def test_manifest_verifies_synthetic_checkpoint(tmp_path):
    manifest = _write_synthetic_checkpoint(tmp_path)
    result = manifest.verify(tmp_path, verify_shards="all")
    assert result["ok"] is True
    assert result["files_verified"] == 2
    assert result["shards_verified"] == 18
    assert result["tensor_count"] == 18


def test_manifest_rejects_wrong_file_hash(tmp_path):
    manifest = _write_synthetic_checkpoint(tmp_path, corrupt_file=True)
    with pytest.raises(CheckpointIdentityError, match="sha256"):
        manifest.verify(tmp_path)


def test_manifest_rejects_wrong_shard_hash(tmp_path):
    manifest = _write_synthetic_checkpoint(tmp_path, corrupt_shard=True)
    with pytest.raises(CheckpointIdentityError, match="sha256"):
        manifest.verify(tmp_path, verify_shards="all")


def test_manifest_rejects_missing_shard(tmp_path):
    manifest = _write_synthetic_checkpoint(tmp_path)
    (tmp_path / "model-00001-of-00018.safetensors").unlink()
    with pytest.raises(CheckpointIdentityError, match="missing weight shard"):
        manifest.verify(tmp_path, verify_shards="all")


def test_manifest_rejects_index_shard_mismatch(tmp_path):
    manifest = _write_synthetic_checkpoint(tmp_path, index_shard="model-99999-of-00018.safetensors")
    with pytest.raises(CheckpointIdentityError, match="shard set mismatch"):
        manifest.verify(tmp_path)


def test_manifest_rejects_non_nonexistent_shard_selection(tmp_path):
    manifest = _write_synthetic_checkpoint(tmp_path)
    with pytest.raises(CheckpointIdentityError, match="unknown shard selection"):
        manifest.verify(tmp_path, verify_shards="model-99999-of-00018.safetensors")


def test_manifest_content_hash_is_order_independent(tmp_path):
    manifest = _write_synthetic_checkpoint(tmp_path)
    reordered = dict(manifest.raw)
    reordered["shards"] = list(reversed(manifest.raw["shards"]))
    reordered_manifest = CheckpointManifest(raw=reordered, path=manifest.path)
    assert reordered_manifest.weight_snapshot_content_hash == (
        manifest.weight_snapshot_content_hash
    )


@pytest.mark.skipif(
    not os.environ.get("RLK_QWEN38_CHECKPOINT_DIR"),
    reason="set RLK_QWEN38_CHECKPOINT_DIR to verify a local checkpoint",
)
def test_real_checkpoint_metadata_if_available():
    root = Path(os.environ["RLK_QWEN38_CHECKPOINT_DIR"])
    result = load_checkpoint_manifest().verify(root, verify_shards="none")
    assert result["ok"] is True
    assert result["tensor_count"] == 1199
