# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""CPU unit tests for MAGI-2 (482B) checkpoint identity (RFC #1654 row 01)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from rl_engine.models.magi2.checkpoint_identity import (
    MAGI2_482B_FIXTURES,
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
    validate_magi2_482b_checkpoint,
    validate_magi2_482b_tensor_ownership,
)
from rl_engine.models.magi2.safetensors_loader import (
    ShardedSafetensorsReader,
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
    # On-disk shard bytes include the 41 safetensors headers on top of metadata.total_size.
    assert shard_total > MAGI2_482B_TOTAL_SIZE_BYTES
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

    # RFC #1654 §2 check: leaving out row 11 reports exactly 160 unowned mHC tensors.
    active = {7, 8, 9, 12, 13, 14, 15}
    owner_map_no_11, unowned_no_11 = validate_magi2_482b_tensor_ownership(active_rows=active)
    assert len(unowned_no_11) == 160
    assert len(owner_map_no_11) == 856 - 160
    assert all(".mhc_" in key for key in unowned_no_11)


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


def test_checkpoint_tensor_digest_deterministic_and_byte_sensitive(tmp_path: Path):
    t_a = torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=torch.bfloat16)
    t_b = torch.tensor([5.0, 6.0, 7.0], dtype=torch.float32)

    dir1 = tmp_path / "c1"
    dir2 = tmp_path / "c2"
    dir3 = tmp_path / "c3"

    _write_synthetic_checkpoint(
        dir1,
        {
            "model-00001-of-00002.safetensors": {"a": t_a},
            "model-00002-of-00002.safetensors": {"b": t_b},
        },
    )
    # Different shard placement, identical tensor names/dtypes/bytes.
    _write_synthetic_checkpoint(
        dir2,
        {
            "model-00001-of-00001.safetensors": {"b": t_b, "a": t_a},
        },
    )
    # Single element changed.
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
    assert d1.overall_digest == d2.overall_digest
    assert d1.per_tensor_digests["b"] == hashlib.sha256(t_b.numpy().tobytes()).hexdigest()
    assert d1.overall_digest != d3.overall_digest
    assert d1.per_tensor_digests["a"] == d3.per_tensor_digests["a"]
    assert d1.per_tensor_digests["b"] != d3.per_tensor_digests["b"]


def test_ep_rank_slice_qualifies_reader_for_expert_shares(tmp_path: Path):
    experts = torch.arange(16 * 4, dtype=torch.float32).reshape(16, 4)
    _write_synthetic_checkpoint(
        tmp_path,
        {"model-00001-of-00001.safetensors": {"block.layers.2.mlp.moe_mlp.W_down": experts}},
    )
    assert ep_rank_slice_bounds(4096, ep_rank=3, ep_size=8) == (1536, 2048)
    with pytest.raises(ValueError, match="divisible"):
        ep_rank_slice_bounds(10, ep_rank=0, ep_size=3)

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


def test_482b_fixtures_contract():
    assert set(MAGI2_482B_FIXTURES) == {"magi2-recipe", "magi2-longest", "magi2-short"}
    for spec in MAGI2_482B_FIXTURES.values():
        assert spec.no_identifiable_real_person is True
        assert spec.source_license == "CC BY 4.0"
        assert "MultiRef-Compass" in spec.source_dataset
        assert spec.width == 448 and spec.height == 256 and spec.fps == 25
        assert "valid_tokens" in spec.required_packed_fields
    assert MAGI2_482B_FIXTURES["magi2-short"].frames < MAGI2_482B_FIXTURES["magi2-recipe"].frames
    assert MAGI2_482B_FIXTURES["magi2-longest"].includes_reference_video is True
