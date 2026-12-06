# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Offline and real-index tests for Kimi-K3.1-Pro architecture fingerprint (RFC #924 #05)."""

from __future__ import annotations

import copy
import json
import os
import pathlib
from typing import Any

import pytest

from rl_engine.models.kimi_k31 import (
    ARCH_FINGERPRINT_SCHEMA_VERSION,
    OFFICIAL_DSA_LAYERS_1BASED,
    OFFICIAL_KDA_LAYERS_1BASED,
    PINNED_FULL_KEYSET_SHA256,
    ArchFingerprintError,
    KimiK31ArchFingerprint,
    KimiK31Config,
    compute_arch_fingerprint_digest,
    compute_keyset_sha256,
    load_release_config_dict,
    validate_k31_config,
    validate_weight_map_keys,
    verify_architecture_fingerprint,
)
from rl_engine.models.kimi_k31.arch_fingerprint import main as cli_main

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
_PKG_DIR = _REPO_ROOT / "rl_engine" / "models" / "kimi_k31"


def _make_reduced_config(num_layers: int) -> dict[str, Any]:
    cfg = copy.deepcopy(load_release_config_dict())
    tc = cfg["text_config"]
    tc["num_hidden_layers"] = num_layers
    dsa = [n for n in OFFICIAL_DSA_LAYERS_1BASED if n <= num_layers]
    kda = [n for n in OFFICIAL_KDA_LAYERS_1BASED if n <= num_layers]
    tc["linear_attn_config"]["kda_layers"] = kda
    tc["linear_attn_config"]["full_attn_layers"] = dsa
    tc["dsa_config"]["dsa_layers"] = list(dsa)
    return cfg


def _write_fixture_files(
    tmp_path: pathlib.Path,
    config_dict: dict[str, Any],
    keys: list[str],
) -> tuple[pathlib.Path, pathlib.Path]:
    cfg_path = tmp_path / "config.json"
    idx_path = tmp_path / "model.safetensors.index.json"
    cfg_path.write_text(json.dumps(config_dict, indent=2) + "\n", encoding="utf-8")
    idx_path.write_text(
        json.dumps(
            {
                "metadata": {"total_size": 0},
                "weight_map": {k: "model-00001-of-000001.safetensors" for k in keys},
            }
        )
        + "\n",
        encoding="utf-8",
    )
    return cfg_path, idx_path


# ---------------------------------------------------------------------------
# 1. Official release_config.json & independent 497,340-key SHA-256 ground truth
# ---------------------------------------------------------------------------


def test_official_release_config_and_layer_roles() -> None:
    cfg = KimiK31Config.from_release_config()
    assert cfg.is_full_model is True
    assert cfg.num_hidden_layers == 93
    assert cfg.num_kda_layers == 69
    assert cfg.num_dsa_layers == 24
    assert cfg.dsa_layers == OFFICIAL_DSA_LAYERS_1BASED
    assert cfg.kda_layers == OFFICIAL_KDA_LAYERS_1BASED
    # Consecutive trailing Gated DSA layers: 1-based 92 & 93 -> 0-based 91 & 92
    assert cfg.layer_role(91).attention_type == "gated_dsa"
    assert cfg.layer_role(92).attention_type == "gated_dsa"
    assert cfg.layer_role(90).attention_type == "kda"

    # Layer 0 is KDA + Dense MLP; layers 1..92 are Latent MoE
    r0 = cfg.layer_role(0)
    assert r0.layer_number == 1
    assert r0.attention_type == "kda"
    assert r0.mlp_type == "dense"
    assert r0.attn_res_block_id == 0
    assert r0.is_attn_res_block_end is False

    for idx in range(1, 93):
        assert cfg.layer_role(idx).mlp_type == "latent_moe"

    # AttnRes block-of-12 layout: 8 blocks (7 full 12-layer blocks + 1 trailing 9-layer block)
    blocks = cfg.attn_res_blocks()
    assert len(blocks) == 8
    assert [(b.start_layer_idx, b.end_layer_idx, b.num_layers) for b in blocks] == [
        (0, 11, 12),
        (12, 23, 12),
        (24, 35, 12),
        (36, 47, 12),
        (48, 59, 12),
        (60, 71, 12),
        (72, 83, 12),
        (84, 92, 9),
    ]
    assert cfg.layer_role(11).is_attn_res_block_end is True
    assert cfg.layer_role(12).is_attn_res_block_end is False
    assert cfg.layer_role(92).is_attn_res_block_end is True

    fp1 = validate_k31_config(load_release_config_dict())
    fp2 = KimiK31ArchFingerprint.from_config(cfg)
    assert fp1 == fp2
    assert fp1.schema_version == ARCH_FINGERPRINT_SCHEMA_VERSION
    d1 = compute_arch_fingerprint_digest(fp1)
    d2 = compute_arch_fingerprint_digest(fp2)
    assert d1 == d2 and len(d1) == 64


def test_independent_offline_497340_keyset_sha256_ground_truth() -> None:
    cfg = KimiK31Config.from_release_config()
    assert len(cfg.expected_layer_keys(0)) == 23
    assert len(cfg.expected_layer_keys(1)) == 5404  # KDA + MoE
    assert len(cfg.expected_layer_keys(3)) == 5403  # Gated DSA + MoE
    assert cfg.expected_key_count(include_vision=True) == 497_340
    assert cfg.expected_key_count(include_vision=False) == 497_172

    keys = cfg.expected_parameter_keys(include_vision=True)
    assert len(keys) == 497_340
    # Independent SHA-256 pinned from the real moonshotai/Kimi-K3.1-Pro@80aff651 index
    assert compute_keyset_sha256(keys) == PINNED_FULL_KEYSET_SHA256

    summary = validate_weight_map_keys(keys, cfg, include_vision=True)
    assert summary["num_keys_verified"] == 497_340
    assert summary["matches_pinned_full_keyset_sha256"] is True
    assert summary["quantized_expert_key_count"] == 92 * 896 * 6
    assert summary["layer_key_counts_summary"] == {
        "dense_kda_layers": 1,
        "kda_moe_layers": 68,
        "dsa_moe_layers": 24,
        "keys_per_dense_layer": 23,
        "keys_per_kda_moe_layer": 5404,
        "keys_per_dsa_moe_layer": 5403,
    }


# ---------------------------------------------------------------------------
# 2. Stale K3 & config drift fail-closed matrix (standalone validate_k31_config)
# ---------------------------------------------------------------------------


def test_stale_k3_and_schedule_drift_rejected() -> None:
    base = load_release_config_dict()

    # Missing dsa_config (classic K3)
    c = copy.deepcopy(base)
    del c["text_config"]["dsa_config"]
    with pytest.raises(ArchFingerprintError) as exc:
        validate_k31_config(c)
    assert exc.value.reason_code == "stale_k3_missing_dsa_config"

    # Empty dsa_layers
    c = copy.deepcopy(base)
    c["text_config"]["dsa_config"]["dsa_layers"] = []
    with pytest.raises(ArchFingerprintError) as exc:
        validate_k31_config(c)
    assert exc.value.reason_code == "stale_k3_missing_dsa_config"

    # Stale K3 model_type
    c = copy.deepcopy(base)
    c["model_type"] = "kimi_k3"
    with pytest.raises(ArchFingerprintError) as exc:
        validate_k31_config(c)
    assert exc.value.reason_code == "unsupported_model_type"

    # dsa_layers missing layer 93 (simple %4==0 mistake!)
    c = copy.deepcopy(base)
    c["text_config"]["dsa_config"]["dsa_layers"] = [4 * i for i in range(1, 24)]
    with pytest.raises(ArchFingerprintError) as exc:
        validate_k31_config(c)
    assert exc.value.reason_code == "layer_schedule_mismatch"

    # Both dsa_layers and full_attn_layers drop layer 93 -> still fails official schedule check
    c = copy.deepcopy(base)
    c["text_config"]["dsa_config"]["dsa_layers"] = [4 * i for i in range(1, 24)]
    c["text_config"]["linear_attn_config"]["full_attn_layers"] = [4 * i for i in range(1, 24)]
    c["text_config"]["linear_attn_config"]["kda_layers"].append(93)
    with pytest.raises(ArchFingerprintError) as exc:
        validate_k31_config(c)
    assert exc.value.reason_code == "layer_schedule_mismatch"

    # Overlapping kda_layers & full_attn_layers
    c = copy.deepcopy(base)
    c["text_config"]["linear_attn_config"]["kda_layers"].append(4)
    with pytest.raises(ArchFingerprintError) as exc:
        validate_k31_config(c)
    assert exc.value.reason_code == "layer_schedule_mismatch"


def test_dsa_mla_moe_and_activation_drift_rejected() -> None:
    base = load_release_config_dict()

    # DeepSeek-style RoPE indexer or RMSNorm key norm
    for field, bad_val in (
        ("index_rope_dim", 64),
        ("index_k_norm_type", "rmsnorm"),
        ("index_topk", 512),
        ("index_topk_freq", 2),
        ("index_num_heads", 64),
    ):
        c = copy.deepcopy(base)
        c["text_config"]["dsa_config"][field] = bad_val
        with pytest.raises(ArchFingerprintError) as exc:
            validate_k31_config(c)
        assert exc.value.reason_code == "unsupported_dsa_config"

    # MLA NoPE / output gate disabled
    for field, bad_val in (("mla_use_nope", False), ("mla_use_output_gate", False)):
        c = copy.deepcopy(base)
        c["text_config"][field] = bad_val
        with pytest.raises(ArchFingerprintError) as exc:
            validate_k31_config(c)
        assert exc.value.reason_code == "unsupported_mla_config"

    # Activation / AttnRes drift
    for field, bad_val in (("attn_res_block_size", 8), ("hidden_act", "silu")):
        c = copy.deepcopy(base)
        c["text_config"][field] = bad_val
        with pytest.raises(ArchFingerprintError) as exc:
            validate_k31_config(c)
        assert exc.value.reason_code == "unsupported_activation_or_residual"

    # MoE drift
    for field, bad_val in (
        ("num_experts", 256),
        ("num_experts_per_token", 8),
        ("first_k_dense_replace", 0),
    ):
        c = copy.deepcopy(base)
        c["text_config"][field] = bad_val
        with pytest.raises(ArchFingerprintError) as exc:
            validate_k31_config(c)
        assert exc.value.reason_code == "unsupported_moe_config"


@pytest.mark.parametrize("allow_reduced", [False, True])
def test_quantization_canonical_json_subtree_negative_cases(allow_reduced: bool) -> None:
    base = _make_reduced_config(13) if allow_reduced else load_release_config_dict()

    # (a) dynamic: False -> True
    c = copy.deepcopy(base)
    c["text_config"]["quantization_config"]["config_groups"]["group_0"]["weights"]["dynamic"] = True
    with pytest.raises(ArchFingerprintError) as exc:
        validate_k31_config(c, allow_reduced_fixture=allow_reduced)
    assert exc.value.reason_code == "unsupported_quantization_config"

    # (b) dynamic: False -> 0 (JSON number vs boolean; Python dict == would miss this!)
    c = copy.deepcopy(base)
    c["text_config"]["quantization_config"]["config_groups"]["group_0"]["weights"]["dynamic"] = 0
    with pytest.raises(ArchFingerprintError) as exc:
        validate_k31_config(c, allow_reduced_fixture=allow_reduced)
    assert exc.value.reason_code == "unsupported_quantization_config"

    # (c) Add a second quantization group
    c = copy.deepcopy(base)
    c["text_config"]["quantization_config"]["config_groups"]["group_1"] = copy.deepcopy(
        c["text_config"]["quantization_config"]["config_groups"]["group_0"]
    )
    with pytest.raises(ArchFingerprintError) as exc:
        validate_k31_config(c, allow_reduced_fixture=allow_reduced)
    assert exc.value.reason_code == "unsupported_quantization_config"

    # (d) Append ignore rule matching all routed experts -> fails standalone validate_k31_config
    c = copy.deepcopy(base)
    c["text_config"]["quantization_config"]["ignore"].append(r"re:.*block_sparse_moe\.experts.*")
    with pytest.raises(ArchFingerprintError) as exc:
        validate_k31_config(c, allow_reduced_fixture=allow_reduced)
    assert exc.value.reason_code == "unsupported_quantization_config"

    # (e) Wrong targets or missing ignore rule
    c = copy.deepcopy(base)
    c["text_config"]["quantization_config"]["config_groups"]["group_0"]["targets"] = ["Conv2d"]
    with pytest.raises(ArchFingerprintError) as exc:
        validate_k31_config(c, allow_reduced_fixture=allow_reduced)
    assert exc.value.reason_code == "unsupported_quantization_config"

    c = copy.deepcopy(base)
    c["text_config"]["quantization_config"]["ignore"].pop()
    with pytest.raises(ArchFingerprintError) as exc:
        validate_k31_config(c, allow_reduced_fixture=allow_reduced)
    assert exc.value.reason_code == "unsupported_quantization_config"


# ---------------------------------------------------------------------------
# 3. Parameter-key contract negative cases (fast 4-layer original-shape fixture)
# ---------------------------------------------------------------------------


def test_weight_map_key_contract_violations() -> None:
    cfg = KimiK31Config.from_dict(_make_reduced_config(4), allow_reduced_fixture=True)
    valid_keys = set(cfg.expected_parameter_keys(include_vision=False))
    assert len(valid_keys) == 16_239

    # (a) Missing DSA indexer k_norm.bias (stale K3 or RMSNorm drift)
    bad = set(valid_keys)
    bad.remove("language_model.model.layers.3.self_attn.indexer.k_norm.bias")
    with pytest.raises(ArchFingerprintError) as exc:
        validate_weight_map_keys(bad, cfg, include_vision=False)
    assert exc.value.reason_code == "stale_k3_missing_indexer_keys"

    # (b) Unquantized routed expert .weight replacing .weight_packed/.weight_scale
    bad = set(valid_keys)
    bad.remove("language_model.model.layers.1.block_sparse_moe.experts.0.w1.weight_packed")
    bad.remove("language_model.model.layers.1.block_sparse_moe.experts.0.w1.weight_scale")
    bad.add("language_model.model.layers.1.block_sparse_moe.experts.0.w1.weight")
    with pytest.raises(ArchFingerprintError) as exc:
        validate_weight_map_keys(bad, cfg, include_vision=False)
    assert exc.value.reason_code == "quantized_key_contract_violation"

    # (c) Quantized ignored projection (shared_experts)
    bad = set(valid_keys)
    bad.remove("language_model.model.layers.1.block_sparse_moe.shared_experts.gate_proj.weight")
    bad.add("language_model.model.layers.1.block_sparse_moe.shared_experts.gate_proj.weight_packed")
    bad.add("language_model.model.layers.1.block_sparse_moe.shared_experts.gate_proj.weight_scale")
    with pytest.raises(ArchFingerprintError) as exc:
        validate_weight_map_keys(bad, cfg, include_vision=False)
    assert exc.value.reason_code == "quantized_key_contract_violation"

    # (d) Missing output AttnRes key
    bad = set(valid_keys)
    bad.remove("language_model.model.output_attn_res_proj.weight")
    with pytest.raises(ArchFingerprintError) as exc:
        validate_weight_map_keys(bad, cfg, include_vision=False)
    assert exc.value.reason_code == "weight_map_keys_mismatch"

    # (e) Duplicate keys
    dup_list = list(valid_keys) + ["language_model.lm_head.weight"]
    with pytest.raises(ArchFingerprintError) as exc:
        validate_weight_map_keys(dup_list, cfg, include_vision=False)
    assert exc.value.reason_code == "duplicate_weight_map_keys"


# ---------------------------------------------------------------------------
# 4. Reduced fixtures (4-layer / 13-layer text-only) & end-to-end CLI
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("num_layers", "expected_dsa", "expected_text_keys", "expected_blocks"),
    [
        (4, (4,), 16_239, 1),
        (13, (4, 8, 12), 64_873, 2),
    ],
)
def test_reduced_text_only_fixtures_end_to_end_cli(
    tmp_path: pathlib.Path,
    num_layers: int,
    expected_dsa: tuple[int, ...],
    expected_text_keys: int,
    expected_blocks: int,
) -> None:
    cfg_dict = _make_reduced_config(num_layers)
    cfg = KimiK31Config.from_dict(cfg_dict, allow_reduced_fixture=True)
    assert cfg.is_full_model is False
    assert cfg.dsa_layers == expected_dsa
    if num_layers == 13:
        assert cfg.layer_role(12).attention_type == "kda"  # 1-based layer 13 is KDA

    text_keys = sorted(cfg.expected_parameter_keys(include_vision=False))
    assert len(text_keys) == expected_text_keys
    cfg_path, idx_path = _write_fixture_files(tmp_path, cfg_dict, text_keys)

    # Fails under default full-model check
    with pytest.raises(ArchFingerprintError) as exc_full:
        verify_architecture_fingerprint(
            config_path=cfg_path, index_path=idx_path, allow_reduced_fixture=False
        )
    assert exc_full.value.reason_code == "reduced_fixture_not_allowed"

    # Fails when include_vision=True (missing 168 vision keys)
    with pytest.raises(ArchFingerprintError) as exc_vis:
        verify_architecture_fingerprint(
            config_path=cfg_path,
            index_path=idx_path,
            allow_reduced_fixture=True,
            include_vision=True,
        )
    assert exc_vis.value.reason_code == "weight_map_keys_mismatch"

    # Passes end-to-end through CLI with --allow-reduced-fixture --text-only
    out_file = tmp_path / f"report_{num_layers}l.json"
    rc = cli_main(
        [
            "--config-path",
            str(cfg_path),
            "--index-path",
            str(idx_path),
            "--allow-reduced-fixture",
            "--text-only",
            "--out",
            str(out_file),
        ]
    )
    assert rc == 0
    report = json.loads(out_file.read_text(encoding="utf-8"))
    assert report["is_full_model"] is False
    assert report["include_vision"] is False
    assert report["num_keys_verified"] == expected_text_keys
    assert len(report["attn_res_blocks"]) == expected_blocks


def test_reduced_fixture_rejects_wrong_schedule_and_64_experts() -> None:
    # 13-layer fixture trying to make layer 13 DSA -> fails even with allow_reduced_fixture=True
    c = _make_reduced_config(13)
    c["text_config"]["linear_attn_config"]["kda_layers"].remove(13)
    c["text_config"]["linear_attn_config"]["full_attn_layers"].append(13)
    c["text_config"]["dsa_config"]["dsa_layers"].append(13)
    with pytest.raises(ArchFingerprintError) as exc_sched:
        validate_k31_config(c, allow_reduced_fixture=True)
    assert exc_sched.value.reason_code == "layer_schedule_mismatch"

    # 64-expert fixture alters router/expert tensor shapes -> rejected by allow_reduced_fixture=True
    c64 = _make_reduced_config(4)
    c64["text_config"]["num_experts"] = 64
    with pytest.raises(ArchFingerprintError) as exc_exp:
        validate_k31_config(c64, allow_reduced_fixture=True)
    assert exc_exp.value.reason_code == "unsupported_moe_config"

    # Internal test-only helper can still construct a 64-expert synthetic config for unit tests
    syn = KimiK31Config._from_dict_synthetic_unit_test(c64)
    assert syn.is_full_model is False and syn.num_experts == 64


# ---------------------------------------------------------------------------
# 5. Pinned-source SHA-256 binding negative cases (--verify-pinned-source)
# ---------------------------------------------------------------------------


def test_verify_pinned_source_rejects_trailing_lf_config_and_wrong_shard_index(
    tmp_path: pathlib.Path,
) -> None:
    release_cfg = _PKG_DIR / "release_config.json"
    # release_config.json has trailing LF (7,304 bytes) != raw HF config.json (7,303 bytes)
    dummy_idx = tmp_path / "model.safetensors.index.json"
    dummy_idx.write_text('{"metadata":{"total_size":0},"weight_map":{}}\n', encoding="utf-8")
    with pytest.raises(ArchFingerprintError) as exc_cfg:
        verify_architecture_fingerprint(
            config_path=release_cfg,
            index_path=dummy_idx,
            verify_pinned_source=True,
        )
    assert exc_cfg.value.reason_code == "pinned_source_digest_mismatch"

    # Raw 7,303-byte config.json matches, but tampered index (single key pointing to wrong shard)
    # MUST fail closed on pinned_source_digest_mismatch!
    raw_cfg = tmp_path / "config.json"
    raw_cfg.write_bytes(release_cfg.read_bytes().removesuffix(b"\n"))
    with pytest.raises(ArchFingerprintError) as exc_idx:
        verify_architecture_fingerprint(
            config_path=raw_cfg,
            index_path=dummy_idx,
            verify_pinned_source=True,
        )
    assert exc_idx.value.reason_code == "pinned_source_digest_mismatch"
    assert exc_idx.value.details["file"] == "model.safetensors.index.json"

    # verify_pinned_source=True forbids reduced or text-only modes
    with pytest.raises(ArchFingerprintError) as exc_opt:
        verify_architecture_fingerprint(
            config_path=raw_cfg,
            index_path=dummy_idx,
            allow_reduced_fixture=True,
            verify_pinned_source=True,
        )
    assert exc_opt.value.reason_code == "invalid_verification_options"

    with pytest.raises(ArchFingerprintError) as exc_txt:
        verify_architecture_fingerprint(
            config_path=raw_cfg,
            index_path=dummy_idx,
            include_vision=False,
            verify_pinned_source=True,
        )
    assert exc_txt.value.reason_code == "invalid_verification_options"


# ---------------------------------------------------------------------------
# 6. Optional env-gated real-checkpoint full-release check
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    not os.environ.get("RLK_KIMI_K31_CHECKPOINT_DIR"),
    reason=(
        "Set RLK_KIMI_K31_CHECKPOINT_DIR to verify real Kimi-K3.1-Pro config & 497,340-key index"
    ),
)
def test_real_pinned_config_and_497340_key_index_and_wrong_shard_tamper(
    tmp_path: pathlib.Path,
) -> None:
    ckpt_dir = pathlib.Path(os.environ["RLK_KIMI_K31_CHECKPOINT_DIR"])
    report = verify_architecture_fingerprint(ckpt_dir, verify_pinned_source=True)
    assert report["is_full_model"] is True
    assert report["num_keys_verified"] == 497_340
    assert report["keyset_sha256"] == PINNED_FULL_KEYSET_SHA256
    assert report["pinned_source"]["commit_sha"] == "80aff651e9b2d2f5b9f70f92a0a7a77054418e16"

    # Committed validation artifact matches fresh live verification
    committed = json.loads(
        (_REPO_ROOT / "docs" / "validation" / "kimi-k31-05-arch-fingerprint.json").read_text(
            encoding="utf-8"
        )
    )
    for field in ("pinned_source", "fingerprint_digest", "keyset_sha256", "num_keys_verified"):
        assert report[field] == committed[field]

    # Pointing a single key in the real 497,340-key index to a wrong shard MUST fail closed
    real_index_bytes = (ckpt_dir / "model.safetensors.index.json").read_bytes()
    tampered_bytes = real_index_bytes.replace(
        b'"model-00095-of-000096.safetensors"',
        b'"model-00094-of-000096.safetensors"',
        1,
    )
    assert tampered_bytes != real_index_bytes
    tampered_index = tmp_path / "tampered_index.json"
    tampered_index.write_bytes(tampered_bytes)
    with pytest.raises(ArchFingerprintError) as exc_tamper:
        verify_architecture_fingerprint(
            config_path=ckpt_dir / "config.json",
            index_path=tampered_index,
            verify_pinned_source=True,
        )
    assert exc_tamper.value.reason_code == "pinned_source_digest_mismatch"
    assert exc_tamper.value.details["file"] == "model.safetensors.index.json"
