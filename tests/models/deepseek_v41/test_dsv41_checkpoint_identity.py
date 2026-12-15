# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Tests for DSv4.1 multi-revision checkpoint identity and SHA-256 verification (#1125 01)."""

from __future__ import annotations

import json
import os
import pathlib

import pytest

from rl_engine.models.deepseek_v41 import (
    DEFAULT_REVISION_TAG,
    OFFICIAL_CONFIG_SHA256,
    OFFICIAL_TOKENIZER_SHA256,
    REVISIONS,
    Dsv41Config,
    check_config_bytes,
    get_revision,
    release_config,
    verify_checkpoint_identity,
)
from rl_engine.models.deepseek_v41.config import RELEASE_CONFIG
from rl_engine.models.deepseek_v41.loader import load_model
from rl_engine.models.deepseek_v41.revisions import (
    detect_revision_from_index_sha256,
    revision_provenance_table,
    sha256_bytes,
)


def test_registry_pins_0909_1017_1214():
    assert set(REVISIONS) == {"0909", "1017", "1214"}
    assert DEFAULT_REVISION_TAG == "1214"
    spec = get_revision("1214")
    assert spec.hf_repo_id == "deepseek-ai/DeepSeek-V4.1-Flash-1214"
    assert spec.hf_revision == "8108c1f477ea07125394e8be834696f6f9b13cfe"
    assert spec.modelscope_repo_id == "deepseek-ai/DeepSeek-V4.1-Flash-1214"
    assert spec.modelscope_revision == "master"
    assert spec.config_sha256 == OFFICIAL_CONFIG_SHA256
    assert spec.tokenizer_sha256 == OFFICIAL_TOKENIZER_SHA256
    assert spec.vision_blocks_layout == "multishard_00003_00034"
    assert spec.prompt_contract == "prompt_boundary_v1"
    assert spec.num_shards == 48 and spec.num_tensors == 96085
    assert spec.total_size_bytes == 510_286_023_000
    assert len(spec.engram_shards) == 2

    # Lookup by short SHA, full SHA, and HF repo ID
    assert get_revision("8108c1f4") == spec
    assert get_revision("8108c1f477ea07125394e8be834696f6f9b13cfe") == spec
    assert get_revision("deepseek-ai/DeepSeek-V4.1-Flash-1214") == spec
    assert get_revision("08c8657f").tag == "1017"
    assert get_revision("314113f8").tag == "0909"


@pytest.mark.parametrize("bad", ["", "9999", "deadbeef", "1234567", "deepseek-ai/DeepSeek-V4"])
def test_get_revision_fails_closed(bad):
    with pytest.raises(ValueError):
        get_revision(bad)


def test_release_config_matches_official_sha256_for_all_revisions():
    raw = RELEASE_CONFIG.read_bytes()
    assert sha256_bytes(raw) == OFFICIAL_CONFIG_SHA256
    check_config_bytes(raw)
    for tag in ("0909", "1017", "1214"):
        cfg_dict = release_config(revision=tag, verify=True)
        cfg = Dsv41Config.from_dict(cfg_dict)
        assert cfg.num_hidden_layers == 40
        assert check_config_bytes(raw, revision=tag) == REVISIONS[tag]

    with pytest.raises(ValueError, match="config.json sha256"):
        check_config_bytes(raw + b"\n", revision="1214")


def test_detect_revision_from_index_sha256():
    assert detect_revision_from_index_sha256(REVISIONS["0909"].index_sha256) == ("0909", "1017")
    assert detect_revision_from_index_sha256(REVISIONS["1214"].index_sha256) == ("1214",)
    with pytest.raises(ValueError, match="unrecognized"):
        detect_revision_from_index_sha256("0" * 64)


def test_expected_vision_block_shard_layout():
    for tag in ("0909", "1017"):
        spec = REVISIONS[tag]
        assert all(
            spec.expected_vision_block_shard(i) == "model-00001-of-00048.safetensors"
            for i in range(32)
        )
    spec1214 = REVISIONS["1214"]
    assert spec1214.expected_vision_block_shard(0) == "model-00003-of-00048.safetensors"
    assert spec1214.expected_vision_block_shard(31) == "model-00034-of-00048.safetensors"
    with pytest.raises(ValueError, match="out of range"):
        spec1214.expected_vision_block_shard(32)


def test_verify_checkpoint_identity_and_fail_closed(tmp_path: pathlib.Path):
    raw_cfg = RELEASE_CONFIG.read_bytes()
    (tmp_path / "config.json").write_bytes(raw_cfg)

    for tag in ("0909", "1017", "1214"):
        prov = verify_checkpoint_identity(
            tmp_path, tag, require_tokenizer=False, require_index=False
        )
        assert prov["revision_tag"] == tag
        assert prov["verified_files"]["config.json"]["sha256"] == OFFICIAL_CONFIG_SHA256

    cfg = Dsv41Config.from_pretrained(tmp_path, verify_revision="1214")
    assert cfg.hidden_size == 5120

    # Missing required tokenizer fails closed
    with pytest.raises(ValueError, match="missing required checkpoint file 'tokenizer.json'"):
        verify_checkpoint_identity(tmp_path, "1214", require_tokenizer=True, require_index=False)

    # Tampered tokenizer fails closed
    (tmp_path / "tokenizer.json").write_bytes(b"corrupted")
    with pytest.raises(ValueError, match="tokenizer.json: size"):
        verify_checkpoint_identity(tmp_path, "1214", require_tokenizer=True, require_index=False)

    # Tampered config fails closed in both verify_checkpoint_identity and from_pretrained
    (tmp_path / "config.json").write_bytes(raw_cfg.replace(b"5120", b"5121"))
    with pytest.raises(ValueError, match="config.json: sha256"):
        verify_checkpoint_identity(tmp_path, "1214", require_tokenizer=False, require_index=False)
    with pytest.raises(ValueError, match="config.json sha256"):
        Dsv41Config.from_pretrained(tmp_path, verify_revision="1214")

    # Missing directory fails closed
    with pytest.raises(ValueError, match="does not exist"):
        verify_checkpoint_identity(tmp_path / "missing", "1214")

    # load_model rejects verify_revision with a mapping
    with pytest.raises(ValueError, match="verify_revision requires a checkpoint directory"):
        load_model({}, Dsv41Config.from_dict(release_config()), verify_revision="1214")


def test_release_tensors_json_matches_registry():
    path = pathlib.Path(__file__).with_name("release_tensors.json")
    data = json.loads(path.read_text(encoding="utf-8"))
    assert set(data["revisions"]) == {"0909", "1017", "1214"}
    for row in revision_provenance_table():
        rec = data["revisions"][row["tag"]]
        assert rec["hf_repo_id"] == row["hf_repo_id"]
        assert rec["hf_revision"] == row["hf_revision"]
        assert rec["config_sha256"] == row["config_sha256"]
        assert rec["tokenizer_sha256"] == row["tokenizer_sha256"]
        assert rec["index_sha256"] == row["index_sha256"]
        assert rec["engram_l1_sha256"] == row["engram_l1_sha256"]
        assert rec["engram_l14_sha256"] == row["engram_l14_sha256"]
        assert rec["vision_blocks_layout"] == row["vision_blocks_layout"]


def test_real_1214_metadata_directory_when_provided():
    meta_dir = os.environ.get("DSV41_1214_META")
    if not meta_dir or not pathlib.Path(meta_dir).is_dir():
        pytest.skip("set DSV41_1214_META to verify downloaded 1214 metadata directory")
    prov = verify_checkpoint_identity(
        meta_dir,
        "1214",
        require_tokenizer=True,
        require_index=True,
        verify_shards=False,
        verify_extra_files=True,
    )
    assert prov["revision_tag"] == "1214"
    assert prov["index_structure"]["num_tensors"] == 96085
    assert prov["index_structure"]["num_shards"] == 48
    assert len(prov["index_structure"]["vision_block_shards"]) == 32
    assert prov["index_structure"]["vision_block_shards"][0] == "model-00003-of-00048.safetensors"
    assert prov["index_structure"]["vision_block_shards"][-1] == "model-00034-of-00048.safetensors"

    # Cross-revision fail-closed check: 1214 metadata must be rejected when pinned as 1017
    with pytest.raises(ValueError, match="model.safetensors.index.json: sha256"):
        verify_checkpoint_identity(meta_dir, "1017", require_tokenizer=True, require_index=True)
