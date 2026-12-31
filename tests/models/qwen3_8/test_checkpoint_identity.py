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
    REQUIRED_FILES,
    REVISION,
    EXPECTED_WEIGHT_SNAPSHOT_CONTENT_HASH,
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
    index_total_size: object | None = None,
) -> CheckpointManifest:
    file_records = []
    for name in REQUIRED_FILES:
        payload = b'{"model_type": "qwen3_5"}\n' if name == "config.json" else f"{name}\n".encode()
        (tmp_path / name).write_bytes(payload)
        file_records.append(
            {
                "path": name,
                "size_bytes": len(payload),
                "sha256": _sha(payload),
            }
        )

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

    metadata_total_size = total_size if index_total_size is None else index_total_size
    index_payload = json.dumps(
        {
            "metadata": {"total_size": metadata_total_size},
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
        file_records[0]["sha256"] = "0" * 64
    if corrupt_shard:
        # Same length, different bytes: this isolates the hash-only mismatch
        # and keeps the index total size consistent.
        shard_path = tmp_path / shards[0]["filename"]
        length = len(shard_path.read_bytes())
        shard_path.write_bytes(b"x" * length)
        shards[0]["sha256"] = "0" * 64
    if index_shard is not None:
        weight_map["tensor.1"] = index_shard
        index_payload = json.dumps(
            {"metadata": {"total_size": metadata_total_size}, "weight_map": weight_map}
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
        "files": file_records,
        "weight_index": index_record,
        "shards": shards,
        "weight_snapshot_content_hash": weight_snapshot_hash(shards),
    }
    manifest_path = tmp_path / "checkpoint_manifest.json"
    manifest_path.write_text(json.dumps(raw), encoding="utf-8")
    # Synthetic shards cannot satisfy the production snapshot-hash pin, so
    # construct directly; tests that exercise load() mutate one field and
    # expect validation to fail before/at the hash pin.
    return CheckpointManifest(raw=raw, path=manifest_path)


def test_committed_manifest_pins_real_checkpoint():
    manifest = load_checkpoint_manifest()
    # Independent literals: a coordinated change to MODEL_ID/REVISION and a
    # regenerated manifest must still fail this pinned-identity test.
    assert manifest.model_id == "Qwen/Qwen3.8-27B"
    assert manifest.revision == "37561816e66b5b9153b1b64c10968c18c1e6f4a0"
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
    assert manifest.weight_snapshot_content_hash == EXPECTED_WEIGHT_SNAPSHOT_CONTENT_HASH


def test_load_checkpoint_manifest_rejects_forged_snapshot_hash(monkeypatch, tmp_path):
    raw = json.loads(json.dumps(load_checkpoint_manifest().raw))
    raw["shards"][0]["sha256"] = "0" * 64
    raw["weight_snapshot_content_hash"] = weight_snapshot_hash(raw["shards"])
    assert raw["weight_snapshot_content_hash"] != EXPECTED_WEIGHT_SNAPSHOT_CONTENT_HASH
    path = tmp_path / "checkpoint_manifest.json"
    path.write_text(json.dumps(raw), encoding="utf-8")
    monkeypatch.setenv("RLK_QWEN38_MODEL_DIR", str(tmp_path))
    with pytest.raises(CheckpointIdentityError, match="pinned checkpoint"):
        load_checkpoint_manifest()


def test_committed_manifest_path_is_repo_relative():
    path = default_manifest_path()
    assert path.is_file()
    assert path.parent.name == "qwen3_8_27b"
    assert path.parent.parent.name == "models"


def test_manifest_verifies_synthetic_checkpoint(tmp_path):
    manifest = _write_synthetic_checkpoint(tmp_path)
    result = manifest.verify(tmp_path, verify_shards="all")
    assert result["ok"] is True
    assert result["full_integrity"] is True
    assert result["files_verified"] == 11
    assert result["shards_present"] == 18
    assert result["shards_verified"] == 18
    assert result["tensor_count"] == 18


def test_manifest_none_checks_shard_presence_without_hashing(tmp_path):
    manifest = _write_synthetic_checkpoint(tmp_path)
    result = manifest.verify(tmp_path, verify_shards="none")
    assert result["ok"] is True
    assert result["full_integrity"] is False
    assert result["shards_present"] == 18
    assert result["shards_verified"] == 0


def test_manifest_skip_files_is_not_full_integrity(tmp_path):
    manifest = _write_synthetic_checkpoint(tmp_path)
    result = manifest.verify(tmp_path, verify_files=False)
    assert result["ok"] is True
    assert result["full_integrity"] is False


def test_manifest_deduplicates_shard_selection(tmp_path):
    manifest = _write_synthetic_checkpoint(tmp_path)
    name = "model-00001-of-00018.safetensors"
    result = manifest.verify(tmp_path, verify_shards=f"{name},{name}")
    assert result["shards_verified"] == 1
    assert result["full_integrity"] is False


def test_manifest_none_still_detects_missing_shard(tmp_path):
    manifest = _write_synthetic_checkpoint(tmp_path)
    (tmp_path / "model-00001-of-00018.safetensors").unlink()
    with pytest.raises(CheckpointIdentityError, match="missing weight shard"):
        manifest.verify(tmp_path, verify_shards="none")


def test_manifest_none_selects_full_verification(tmp_path):
    manifest = _write_synthetic_checkpoint(tmp_path)
    result = manifest.verify(tmp_path, verify_shards=None)
    assert result["shards_verified"] == 18


def test_default_model_dir_skips_non_json_manifest(monkeypatch, tmp_path):
    target = tmp_path / "not-a-manifest.txt"
    target.write_text("materialized symlink text, not JSON", encoding="utf-8")
    link = tmp_path / "checkpoint_manifest.json"
    try:
        link.symlink_to(target)
    except OSError:
        pytest.skip("filesystem does not support symlinks")
    from rl_engine.models.qwen3_8 import checkpoint_identity as identity

    monkeypatch.setattr(identity, "_DEFAULT_MODEL_DIR", tmp_path)
    assert identity.default_model_dir() == Path(identity.__file__).resolve().parent


def test_default_model_dir_rejects_drifted_mirror(monkeypatch, tmp_path):
    from rl_engine.models.qwen3_8 import checkpoint_identity as identity

    package_dir = Path(identity.__file__).resolve().parent
    for name in identity.PACKAGED_ARTIFACTS:
        (tmp_path / name).write_bytes((package_dir / name).read_bytes())
    drifted = tmp_path / "release_config.json"
    drifted.write_bytes(drifted.read_bytes() + b"\n")
    monkeypatch.setattr(identity, "_DEFAULT_MODEL_DIR", tmp_path)
    with pytest.raises(CheckpointIdentityError, match="artifact mirror drift"):
        identity.default_model_dir()


def test_manifest_default_hashes_all_shards(tmp_path):
    manifest = _write_synthetic_checkpoint(tmp_path)
    result = manifest.verify(tmp_path)
    assert result["ok"] is True
    assert result["full_integrity"] is True
    assert result["shards_present"] == 18
    assert result["shards_verified"] == 18


def test_manifest_default_rejects_missing_shard(tmp_path):
    manifest = _write_synthetic_checkpoint(tmp_path)
    (tmp_path / "model-00001-of-00018.safetensors").unlink()
    with pytest.raises(CheckpointIdentityError, match="missing weight shard"):
        manifest.verify(tmp_path)


def test_manifest_rejects_size_only_shard_mismatch(tmp_path):
    manifest = _write_synthetic_checkpoint(tmp_path)
    (tmp_path / "model-00001-of-00018.safetensors").write_bytes(b"")
    with pytest.raises(CheckpointIdentityError, match="size 0 != pinned"):
        manifest.verify(tmp_path)


def test_manifest_rejects_missing_required_artifact(tmp_path):
    manifest = _write_synthetic_checkpoint(tmp_path)
    raw = json.loads(json.dumps(manifest.raw))
    raw["files"] = [item for item in raw["files"] if item["path"] != "LICENSE"]
    path = tmp_path / "checkpoint_manifest.json"
    path.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(CheckpointIdentityError, match="required artifacts"):
        CheckpointManifest.load(path)


def test_manifest_skip_files_still_verifies_index_digest(tmp_path):
    manifest = _write_synthetic_checkpoint(tmp_path)
    index_path = tmp_path / "model.safetensors.index.json"
    tampered = index_path.read_bytes().replace(b'"tensor.1"', b'"tensor.0"')
    assert len(tampered) == index_path.stat().st_size
    index_path.write_bytes(tampered)
    with pytest.raises(CheckpointIdentityError, match="sha256"):
        manifest.verify(tmp_path, verify_files=False)


def test_manifest_rejects_wrong_file_hash(tmp_path):
    manifest = _write_synthetic_checkpoint(tmp_path, corrupt_file=True)
    with pytest.raises(CheckpointIdentityError, match="sha256"):
        manifest.verify(tmp_path)


def test_manifest_rejects_wrong_shard_hash(tmp_path):
    manifest = _write_synthetic_checkpoint(tmp_path, corrupt_shard=True)
    with pytest.raises(CheckpointIdentityError, match="sha256"):
        manifest.verify(tmp_path, verify_shards="all")


def test_manifest_rejects_invalid_utf8_manifest(tmp_path):
    path = tmp_path / "checkpoint_manifest.json"
    path.write_bytes(b"\xff\xfe\x00")
    with pytest.raises(CheckpointIdentityError, match="cannot read manifest"):
        CheckpointManifest.load(path)


def test_manifest_rejects_invalid_utf8_weight_index(tmp_path):
    manifest = _write_synthetic_checkpoint(tmp_path)
    bad = b"\xff\xfe"
    (tmp_path / "model.safetensors.index.json").write_bytes(bad)
    raw = json.loads(json.dumps(manifest.raw))
    raw["weight_index"]["size_bytes"] = len(bad)
    raw["weight_index"]["sha256"] = _sha(bad)
    path = tmp_path / "checkpoint_manifest.json"
    path.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(CheckpointIdentityError, match="cannot read weight index"):
        CheckpointManifest(raw=raw, path=path).verify(tmp_path)


def test_manifest_rejects_malformed_file_record(tmp_path):
    manifest = _write_synthetic_checkpoint(tmp_path)
    raw = json.loads(json.dumps(manifest.raw))
    raw["files"][0]["sha256"] = "not-a-digest"
    path = tmp_path / "checkpoint_manifest.json"
    path.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(CheckpointIdentityError, match="64-hex"):
        CheckpointManifest.load(path)


def test_manifest_rejects_non_integer_file_size(tmp_path):
    manifest = _write_synthetic_checkpoint(tmp_path)
    raw = json.loads(json.dumps(manifest.raw))
    raw["files"][0]["size_bytes"] = 4312.9
    path = tmp_path / "checkpoint_manifest.json"
    path.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(CheckpointIdentityError, match="expected an integer"):
        CheckpointManifest.load(path)


def test_manifest_rejects_malformed_weight_index_record(tmp_path):
    manifest = _write_synthetic_checkpoint(tmp_path)
    raw = json.loads(json.dumps(manifest.raw))
    raw["weight_index"]["size_bytes"] = "not-an-int"
    path = tmp_path / "checkpoint_manifest.json"
    path.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(CheckpointIdentityError, match="weight_index"):
        CheckpointManifest.load(path)


def test_manifest_rejects_non_integer_shard_count(tmp_path):
    manifest = _write_synthetic_checkpoint(tmp_path)
    raw = json.loads(json.dumps(manifest.raw))
    raw["weight_index"]["shard_count"] = "not-an-int"
    path = tmp_path / "checkpoint_manifest.json"
    path.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(CheckpointIdentityError, match="shard_count.*expected an integer"):
        CheckpointManifest.load(path)


def test_manifest_rejects_non_integer_index_total_size(tmp_path):
    manifest = _write_synthetic_checkpoint(tmp_path, index_total_size="not-an-int")
    with pytest.raises(CheckpointIdentityError, match="total_size is not an integer"):
        manifest.verify(tmp_path)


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
    # Independent canonical payload built from the synthetic shard files
    # without calling weight_snapshot_hash, so the literal catches encoding or
    # field-set changes in the helper.
    records = []
    for index in range(1, 19):
        name = f"model-{index:05d}-of-00018.safetensors"
        payload = f"synthetic-shard-{index}\n".encode()
        records.append((name, _sha(payload), len(payload)))
    blob = "".join(f"{name}\t{digest}\t{size}\n" for name, digest, size in sorted(records))
    expected = hashlib.sha256(blob.encode("utf-8")).hexdigest()
    assert expected == "1305a0557e92f56e4dd54580c397df761786b89d1e094b968598bc9307b5d574"
    assert (
        weight_snapshot_hash([{"filename": n, "sha256": d, "size_bytes": s} for n, d, s in records])
        == expected
    )
    reordered = dict(manifest.raw)
    reordered.pop("weight_snapshot_content_hash", None)
    reordered["shards"] = list(reversed(manifest.raw["shards"]))
    reordered_manifest = CheckpointManifest(raw=reordered, path=manifest.path)
    assert reordered_manifest.weight_snapshot_content_hash == expected
    assert manifest.weight_snapshot_content_hash == expected


@pytest.mark.real_checkpoint
def test_real_checkpoint_metadata_if_available():
    checkpoint = os.environ.get("RLK_QWEN38_CHECKPOINT_DIR")
    if not checkpoint:
        message = "set RLK_QWEN38_CHECKPOINT_DIR to verify a local checkpoint"
        if os.environ.get("RLK_QWEN38_REQUIRE_REAL"):
            pytest.fail(message)
        pytest.skip(message)
    root = Path(checkpoint)
    manifest = load_checkpoint_manifest()
    missing = [shard.filename for shard in manifest.shards if not (root / shard.filename).is_file()]
    if missing:
        message = f"checkpoint dir has no weight shards (missing {len(missing)}/18)"
        if os.environ.get("RLK_QWEN38_REQUIRE_REAL"):
            pytest.fail(message)
        pytest.skip(message)
    result = manifest.verify(root, verify_shards="all")
    assert result["ok"] is True
    assert result["shards_present"] == 18
    assert result["shards_verified"] == 18
    assert result["tensor_count"] == 1199
