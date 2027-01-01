# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""CPU unit tests for MAGI-2 (482B) checkpoint identity (RFC #1654 row 01)."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from rl_engine.models.magi2.checkpoint_identity import (
    MAGI2_482B_NUM_LAYERS,
    MAGI2_482B_NUM_SHARDS,
    MAGI2_482B_NUM_WEIGHT_KEYS,
    MAGI2_482B_PUBLISHED_METADATA_FILES,
    MAGI2_482B_PUBLISHED_SHARDS,
    MAGI2_482B_TOTAL_SHARD_FILE_BYTES,
    MAGI2_482B_TOTAL_SIZE_BYTES,
    MAGI2_482B_WEIGHTS_REVISION,
    compute_checkpoint_tensor_digest,
    detect_magi2_482b_license,
    expected_magi2_482b_tensor_spec,
    expected_magi2_482b_weight_keys,
    magi2_482b_tensor_owner_row,
    validate_magi2_482b_checkpoint,
    validate_magi2_482b_tensor_ownership,
)
from rl_engine.models.magi2.evidence import tensor_digest
from rl_engine.models.magi2.safetensors_loader import (
    ShardedSafetensorsReader,
    WeightLoadError,
    ep_rank_slice_bounds,
    read_ep_rank_slice,
)


def _write_synthetic_checkpoint(root: Path, shards: dict[str, dict[str, torch.Tensor]]) -> None:
    root.mkdir(parents=True, exist_ok=True)
    weight_map: dict[str, str] = {}
    for shard_name, tensors in shards.items():
        save_file(tensors, str(root / shard_name))
        for key in tensors:
            weight_map[key] = shard_name
    (root / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": weight_map}), encoding="utf-8"
    )


def test_482b_pinned_manifest_counts_and_sizes():
    keys = expected_magi2_482b_weight_keys()
    assert len(keys) == MAGI2_482B_NUM_WEIGHT_KEYS == 856
    assert len(MAGI2_482B_PUBLISHED_SHARDS) == MAGI2_482B_NUM_SHARDS == 41
    shard_total = sum(size for size, _ in MAGI2_482B_PUBLISHED_SHARDS.values())
    assert shard_total == MAGI2_482B_TOTAL_SHARD_FILE_BYTES
    dtype_bytes = {"BF16": 2, "F32": 4}
    payload_total = 0
    for key in keys:
        spec = expected_magi2_482b_tensor_spec(key)
        assert spec is not None
        dtype, shape = spec
        payload_total += math.prod(shape) * dtype_bytes[dtype]
    assert payload_total == MAGI2_482B_TOTAL_SIZE_BYTES
    # On-disk shard bytes include the 41 safetensors headers on top of metadata.total_size.
    assert shard_total > MAGI2_482B_TOTAL_SIZE_BYTES
    digests = [digest for _, digest in MAGI2_482B_PUBLISHED_SHARDS.values()]
    assert len(digests) == len(set(digests)) == MAGI2_482B_NUM_SHARDS
    assert all(len(d) == 64 and all(c in "0123456789abcdef" for c in d) for d in digests)
    assert set(MAGI2_482B_PUBLISHED_METADATA_FILES) == {
        "LICENSE",
        "NOTICE",
        "README.md",
        "model.safetensors.index.json",
    }
    for key in keys:
        spec = expected_magi2_482b_tensor_spec(key)
        assert spec is not None
        dtype, shape = spec
        assert dtype in ("F32", "BF16")
        assert all(dim > 0 for dim in shape)


def test_482b_tensor_ownership_and_missing_row_11():
    owner_map, unowned = validate_magi2_482b_tensor_ownership()
    assert len(owner_map) == 856
    assert unowned == ()

    # RFC #1654 §2 check: leaving out row 11 reports exactly the 160 mHC tensors.
    expected_mhc_keys = {
        f"block.layers.{i}.{suffix}"
        for i in range(MAGI2_482B_NUM_LAYERS)
        for suffix in (
            "mhc_attn.bias",
            "mhc_attn.proj.weight",
            "mhc_mlp.bias",
            "mhc_mlp.proj.weight",
        )
    }
    active = set(owner_map.values()) - {11}
    owner_map_no_11, unowned_no_11 = validate_magi2_482b_tensor_ownership(active_rows=active)
    assert len(unowned_no_11) == 160
    assert len(owner_map_no_11) == 856 - 160
    assert set(unowned_no_11) == expected_mhc_keys


def test_482b_license_detection():
    assert detect_magi2_482b_license("MAGI Model Community License Agreement v1.0")
    assert not detect_magi2_482b_license("Apache License Version 2.0")


def test_482b_validator_rejects_preview_and_missing_files(tmp_path: Path):
    (tmp_path / "preview").mkdir()
    (tmp_path / "preview" / "model.safetensors.index.json").write_text("{}", encoding="utf-8")
    (tmp_path / "LICENSE").write_text("Apache License 2.0", encoding="utf-8")

    ok, issues = validate_magi2_482b_checkpoint(
        tmp_path, weights_revision="0000", inspect_shard_headers=False
    )
    assert not ok
    codes = {issue.code for issue in issues}
    assert "weights_revision_mismatch" in codes
    assert "license_mismatch" in codes
    assert "missing_notice" in codes
    assert "preview_checkpoint_rejected" in codes
    assert "missing_index_file" in codes


def test_482b_validator_rejects_missing_and_unowned_keys(tmp_path: Path):
    (tmp_path / "LICENSE").write_text(
        "MAGI Model Community License Agreement v1.0", encoding="utf-8"
    )
    (tmp_path / "NOTICE").write_text("Copyright © 2026 SANDAI PTE. LIMITED.", encoding="utf-8")
    _write_synthetic_checkpoint(
        tmp_path,
        {
            "model-00001-of-00041.safetensors": {
                "block.layers.0.mhc_attn.bias": torch.zeros(24, dtype=torch.float32),
                "unexpected.extra.weight": torch.zeros(4, dtype=torch.float32),
            }
        },
    )
    ok, issues = validate_magi2_482b_checkpoint(
        tmp_path,
        weights_revision=MAGI2_482B_WEIGHTS_REVISION,
        active_rows={7, 8, 9, 12, 13, 14, 15},
    )
    assert not ok
    codes = {issue.code for issue in issues}
    assert "missing_weight_key" in codes
    assert "unexpected_weight_key" in codes
    assert "unowned_tensor" in codes
    assert "missing_shard" in codes


def test_checkpoint_tensor_digest_matches_evidence_and_distinguishes_dtype_and_shape(
    tmp_path: Path,
):
    t_a = torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=torch.bfloat16)
    t_b = torch.tensor([5.0, 6.0, 7.0], dtype=torch.float32)

    dir1 = tmp_path / "c1"
    dir2 = tmp_path / "c2"
    dir3 = tmp_path / "c3"
    dir_f32_zero = tmp_path / "f32_zero"
    dir_bf16_zero = tmp_path / "bf16_zero"
    dir_flat = tmp_path / "flat"
    dir_mat = tmp_path / "mat"

    _write_synthetic_checkpoint(
        dir1,
        {
            "model-00001-of-00002.safetensors": {"a": t_a},
            "model-00002-of-00002.safetensors": {"b": t_b},
        },
    )
    _write_synthetic_checkpoint(
        dir2,
        {"model-00001-of-00001.safetensors": {"b": t_b, "a": t_a}},
    )
    t_b_mut = t_b.clone()
    t_b_mut[1] = 6.5
    _write_synthetic_checkpoint(
        dir3,
        {
            "model-00001-of-00002.safetensors": {"a": t_a},
            "model-00002-of-00002.safetensors": {"b": t_b_mut},
        },
    )

    d1 = compute_checkpoint_tensor_digest(dir1)
    d2 = compute_checkpoint_tensor_digest(dir2)
    d3 = compute_checkpoint_tensor_digest(dir3)

    assert d1.tensor_count == 2
    assert d1.total_bytes == t_a.numel() * 2 + t_b.numel() * 4
    assert d1.per_tensor_digests["a"] == tensor_digest(t_a, layout="contiguous")
    assert d1.per_tensor_digests["b"] == tensor_digest(t_b, layout="contiguous")
    assert d1.overall_digest == d2.overall_digest
    assert d1.overall_digest != d3.overall_digest
    assert d1.per_tensor_digests["a"] == d3.per_tensor_digests["a"]
    assert d1.per_tensor_digests["b"] != d3.per_tensor_digests["b"]

    expected_overall = hashlib.sha256()
    for key in ("a", "b"):
        expected_overall.update(key.encode("utf-8"))
        expected_overall.update(b"\0")
        expected_overall.update(d1.per_tensor_digests[key].encode("ascii"))
        expected_overall.update(b"\n")
    assert d1.overall_digest == expected_overall.hexdigest()

    # Same raw byte count (16 bytes of zeros), different dtype -> different digest.
    _write_synthetic_checkpoint(
        dir_f32_zero,
        {"model-00001-of-00001.safetensors": {"z": torch.zeros(4, dtype=torch.float32)}},
    )
    _write_synthetic_checkpoint(
        dir_bf16_zero,
        {"model-00001-of-00001.safetensors": {"z": torch.zeros(8, dtype=torch.bfloat16)}},
    )
    assert (
        compute_checkpoint_tensor_digest(dir_f32_zero).overall_digest
        != compute_checkpoint_tensor_digest(dir_bf16_zero).overall_digest
    )

    # Same dtype and raw bytes, different shape -> different digest.
    _write_synthetic_checkpoint(
        dir_flat,
        {"model-00001-of-00001.safetensors": {"z": torch.zeros(4, dtype=torch.float32)}},
    )
    _write_synthetic_checkpoint(
        dir_mat,
        {"model-00001-of-00001.safetensors": {"z": torch.zeros((2, 2), dtype=torch.float32)}},
    )
    assert (
        compute_checkpoint_tensor_digest(dir_flat).overall_digest
        != compute_checkpoint_tensor_digest(dir_mat).overall_digest
    )


def test_ep_rank_slice_qualifies_reader_for_expert_shares(tmp_path: Path):
    experts = torch.arange(16 * 4, dtype=torch.float32).reshape(16, 4)
    _write_synthetic_checkpoint(
        tmp_path,
        {"model-00001-of-00001.safetensors": {"block.layers.2.mlp.moe_mlp.W_down": experts}},
    )
    assert ep_rank_slice_bounds(4096, ep_rank=3, ep_size=8, num_heads=16) == (1536, 2048)
    with pytest.raises(ValueError, match="divisible"):
        ep_rank_slice_bounds(10, ep_rank=0, ep_size=3)
    with pytest.raises(ValueError, match="split MoE heads"):
        ep_rank_slice_bounds(4096, ep_rank=1, ep_size=32, num_heads=16)
    for bad_dim in (0, -8, True):
        with pytest.raises(ValueError, match="dim_size must be a positive int"):
            ep_rank_slice_bounds(bad_dim, ep_rank=0, ep_size=2)

    with ShardedSafetensorsReader(tmp_path) as reader:
        parts = [
            read_ep_rank_slice(
                reader,
                "block.layers.2.mlp.moe_mlp.W_down",
                ep_rank=rank,
                ep_size=8,
            )
            for rank in range(8)
        ]
        assert all(part.shape == (2, 4) for part in parts)
        assert torch.equal(torch.cat(parts, dim=0), experts)
        with pytest.raises(ValueError, match="split MoE heads"):
            read_ep_rank_slice(reader, "block.layers.2.mlp.moe_mlp.W_down", ep_rank=0, ep_size=32)


def test_owner_row_rejects_invalid_layer_and_wrong_layer_type():
    assert magi2_482b_tensor_owner_row("block.layers.99.attention.pre_norm.weight") is None
    assert magi2_482b_tensor_owner_row("block.layers.0.mlp.split_linear.weight") is None
    assert magi2_482b_tensor_owner_row("block.layers.2.mlp.split_linear.weight") == 9


def test_validator_enforces_metadata_extra_artifacts_header_keys_and_safe_paths(tmp_path: Path):
    (tmp_path / "LICENSE").write_text(
        "MAGI Model Community License Agreement v1.0 (tampered)", encoding="utf-8"
    )
    (tmp_path / "NOTICE").write_text("Wrong notice", encoding="utf-8")
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "metadata": {"total_size": 123},
                "weight_map": {
                    "block.layers.0.mhc_attn.bias": "../escape.safetensors",
                    "block.layers.0.mhc_mlp.bias": "model-00001-of-00041.safetensors",
                    "block.layers.1.mhc_attn.bias": ["bad-non-string"],
                },
            }
        ),
        encoding="utf-8",
    )
    save_file(
        {"unexpected.extra": torch.zeros(1, dtype=torch.float32)},
        str(tmp_path / "model-00001-of-00041.safetensors"),
    )

    ok, issues = validate_magi2_482b_checkpoint(tmp_path)
    assert not ok
    codes = {issue.code for issue in issues}
    assert "notice_mismatch" in codes
    assert "missing_readme" in codes
    assert "missing_extra_artifact" in codes
    assert "file_size_mismatch" in codes
    assert "total_size_mismatch" in codes
    assert "invalid_shard_name" in codes
    assert "missing_shard_tensor" in codes
    assert "unexpected_shard_tensor" in codes

    # Corrupt shard header returns (False, issues) instead of raising.
    (tmp_path / "model-00001-of-00041.safetensors").write_bytes(b"\x01\x02")
    ok2, issues2 = validate_magi2_482b_checkpoint(tmp_path)
    assert not ok2
    assert any(issue.code == "invalid_shard_header" for issue in issues2)


def test_digest_rejects_path_traversal(tmp_path: Path):
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": {"a": "../secret.safetensors"}}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="unsafe or invalid shard filename"):
        compute_checkpoint_tensor_digest(tmp_path)


def test_read_ep_rank_slice_rejects_replicated_key_and_wraps_header_errors(tmp_path: Path):
    _write_synthetic_checkpoint(
        tmp_path,
        {
            "model-00001-of-00001.safetensors": {
                "block.layers.2.attention.linear_qkv.weight": torch.zeros(16, 4),
                "block.layers.2.mlp.moe_mlp.W_down": torch.zeros(16, 4),
            }
        },
    )
    with ShardedSafetensorsReader(tmp_path) as reader:
        with pytest.raises(WeightLoadError) as exc_rep:
            read_ep_rank_slice(
                reader, "block.layers.2.attention.linear_qkv.weight", ep_rank=0, ep_size=8
            )
        assert exc_rep.value.issues[0].code == "unsupported_ep_slice_key"

    # Corrupt the shard after closing the reader, then open a fresh reader.
    (tmp_path / "model-00001-of-00001.safetensors").write_bytes(b"bad")
    with ShardedSafetensorsReader(tmp_path) as fresh_reader:
        with pytest.raises(WeightLoadError) as exc_hdr:
            read_ep_rank_slice(
                fresh_reader, "block.layers.2.mlp.moe_mlp.W_down", ep_rank=0, ep_size=8
            )
        assert exc_hdr.value.issues[0].code == "invalid_shard_header"
