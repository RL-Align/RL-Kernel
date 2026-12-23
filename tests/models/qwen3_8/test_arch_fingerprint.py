# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""CPU-only tests for the Qwen3.8-27B architecture fingerprint."""

from __future__ import annotations

import copy
import hashlib
import json
import os
from pathlib import Path

import pytest

import rl_engine.models.qwen3_8 as qwen3_8_pkg
from rl_engine.models.qwen3_8.arch_fingerprint import (
    EXPECTED_KEYSET_SHA256,
    EXPECTED_LAYER_TYPES,
    EXPECTED_TENSOR_COUNT,
    EXPECTED_TRANSFORMERS_VERSION,
    ArchFingerprint,
    ArchFingerprintError,
    default_release_config_path,
    keyset_sha256,
    load_arch_fingerprint,
    load_release_config,
    render_model_identity_table,
    validate_release_config,
)
from rl_engine.models.qwen3_8.checkpoint_identity import load_checkpoint_manifest


def _release_config():
    return copy.deepcopy(dict(load_release_config()))


def _write_fingerprint(tmp_path, mutate):
    raw = json.loads(json.dumps(load_arch_fingerprint().raw))
    mutate(raw)
    path = tmp_path / "arch_fingerprint.json"
    path.write_text(json.dumps(raw), encoding="utf-8")
    return path


def test_committed_fingerprint_matches_release_config():
    fingerprint = load_arch_fingerprint()
    fingerprint.verify_release_config()
    assert fingerprint.model_id == "Qwen/Qwen3.8-27B"
    assert fingerprint.revision == "37561816e66b5b9153b1b64c10968c18c1e6f4a0"
    assert fingerprint.raw["transformers_version"] == EXPECTED_TRANSFORMERS_VERSION
    assert fingerprint.text_config["num_hidden_layers"] == 64
    assert fingerprint.text_config["hidden_size"] == 5120
    assert fingerprint.text_config["vocab_size"] == 248320
    assert fingerprint.text_config["rotary_dim"] == 64
    assert fingerprint.text_config["layer_type_counts"] == {
        "linear_attention": 48,
        "full_attention": 16,
    }
    assert fingerprint.text_config["full_attention_layer_indices"] == list(range(3, 64, 4))


def test_release_config_copy_is_byte_identical():
    path = default_release_config_path()
    assert hashlib.sha256(path.read_bytes()).hexdigest() == (
        "191e0af232104ed8b65258cf3fb2b842e288008baca7633c11b82a1ac7203aab"
    )


def test_config_artifacts_are_symlink_aliases():
    package_dir = Path(qwen3_8_pkg.__file__).resolve().parent
    config_dir = Path(__file__).resolve().parents[3] / "configs/models/qwen3_8_27b"
    for name in (
        "checkpoint_manifest.json",
        "arch_fingerprint.json",
        "release_config.json",
        "weight_keys.json",
    ):
        path = config_dir / name
        if path.is_symlink():
            assert path.resolve() == (package_dir / name).resolve()
        else:
            # Checkouts without symlink support materialize the alias as a
            # plain file; it must still match the packaged copy byte for byte.
            assert path.read_bytes() == (package_dir / name).read_bytes()


def test_load_rejects_invalid_utf8_artifacts(tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_bytes(b"\xff\xfe")
    with pytest.raises(ArchFingerprintError, match="cannot read fingerprint"):
        ArchFingerprint.load(bad)
    with pytest.raises(ArchFingerprintError, match="cannot read release config"):
        load_release_config(bad)
    fingerprint = load_arch_fingerprint()
    with pytest.raises(ArchFingerprintError, match="cannot read weight index"):
        fingerprint.verify_index(bad)


def test_load_fingerprint_wraps_mirror_drift_error(monkeypatch, tmp_path):
    import rl_engine.models.qwen3_8.checkpoint_identity as identity

    package_dir = Path(identity.__file__).resolve().parent
    for name in identity.PACKAGED_ARTIFACTS:
        (tmp_path / name).write_bytes((package_dir / name).read_bytes())
    drifted = tmp_path / "arch_fingerprint.json"
    drifted.write_bytes(drifted.read_bytes() + b"\n")
    monkeypatch.setattr(identity, "_DEFAULT_MODEL_DIR", tmp_path)
    with pytest.raises(ArchFingerprintError, match="artifact mirror drift"):
        load_arch_fingerprint()


def test_load_release_config_rejects_changed_bytes(tmp_path):
    raw = json.loads(default_release_config_path().read_text(encoding="utf-8"))
    raw["image_token_id"] += 1
    changed = tmp_path / "config.json"
    changed.write_text(json.dumps(raw, indent=2), encoding="utf-8")
    with pytest.raises(ArchFingerprintError, match="config_sha256"):
        load_release_config(changed)


def test_committed_fingerprint_layer_schedule():
    text = load_arch_fingerprint().text_config
    assert tuple(text["layer_types"]) == EXPECTED_LAYER_TYPES
    assert len(text["layer_types"]) == 64
    assert text["layer_types"].count("linear_attention") == 48
    assert text["layer_types"].count("full_attention") == 16


def test_model_identity_table_regenerates_from_fingerprint():
    table = render_model_identity_table(load_arch_fingerprint())
    assert "1,199 tensors" in table
    assert "55,562,855,904 bytes" in table
    assert "48 linear_attention + 16 full_attention" in table
    assert "partial 64/256" in table
    assert "interleaved [11, 11, 10]" in table
    assert "`1+w` RMSNorm (FP32, eps 1e-6)" in table
    assert "gated GDN norm `w*norm(x)*silu(z)`" in table


def test_committed_fingerprint_weight_schema():
    schema = load_arch_fingerprint().weight_schema
    assert schema["tensor_count"] == EXPECTED_TENSOR_COUNT == 1199
    assert schema["keyset_sha256"] == EXPECTED_KEYSET_SHA256
    assert schema["shard_count"] == 18
    assert schema["text_linear_layers"] == 48
    assert schema["text_full_layers"] == 16
    assert schema["vision_blocks"] == 27
    assert schema["mtp_layers"] == 1
    assert schema["total_size_bytes"] == 55_562_855_904
    templates = {item["key"]: item for item in schema["tensor_templates"]}
    assert templates["lm_head.weight"]["shape"] == [248320, 5120]
    assert templates["model.language_model.norm.weight"]["shape"] == [5120]
    assert templates["model.language_model.layers.{i}.self_attn.q_proj.weight"]["shape"] == [
        12288,
        5120,
    ]
    assert templates["model.language_model.layers.{i}.linear_attn.in_proj_qkv.weight"]["shape"] == [
        10240,
        5120,
    ]
    assert templates["model.language_model.layers.{i}.linear_attn.A_log"]["shape"] == [48]
    assert templates["model.language_model.layers.{i}.linear_attn.conv1d.weight"]["shape"] == [
        10240,
        1,
        4,
    ]


def test_keyset_hash_known_answer_fixture():
    path = default_release_config_path().parent / "weight_keys.json"
    keys = json.loads(path.read_text(encoding="utf-8"))
    assert len(keys) == EXPECTED_TENSOR_COUNT
    assert keyset_sha256(keys) == EXPECTED_KEYSET_SHA256


def test_keyset_sha256_is_canonical():
    assert keyset_sha256(["b", "a"]) == hashlib.sha256(b"a\nb\n").hexdigest()
    assert keyset_sha256([]) == hashlib.sha256(b"\n").hexdigest()


@pytest.mark.real_checkpoint
def test_real_index_matches_fingerprint():
    checkpoint = os.environ.get("RLK_QWEN38_CHECKPOINT_DIR")
    if not checkpoint:
        message = "set RLK_QWEN38_CHECKPOINT_DIR to verify the real index"
        if os.environ.get("RLK_QWEN38_REQUIRE_REAL"):
            pytest.fail(message)
        pytest.skip(message)
    root = Path(checkpoint)
    index = root / "model.safetensors.index.json"
    if not index.is_file():
        message = f"checkpoint dir has no index: {index}"
        if os.environ.get("RLK_QWEN38_REQUIRE_REAL"):
            pytest.fail(message)
        pytest.skip(message)
    load_arch_fingerprint().verify_index(index)


def _synthetic_index_fixture(tmp_path):
    raw = json.loads(json.dumps(load_arch_fingerprint().raw))
    names = ["tensor.a", "tensor.b"]
    raw["weight_schema"].update(
        tensor_count=2,
        keyset_sha256=keyset_sha256(names),
        shard_count=2,
        total_size_bytes=7,
    )
    return ArchFingerprint(raw=raw, path=Path("synthetic"))


def test_verify_index_checks_synthetic_index(tmp_path):
    fingerprint = _synthetic_index_fixture(tmp_path)
    index = tmp_path / "model.safetensors.index.json"
    index.write_text(
        json.dumps(
            {
                "metadata": {"total_size": 7},
                "weight_map": {"tensor.a": "a.safetensors", "tensor.b": "b.safetensors"},
            }
        ),
        encoding="utf-8",
    )
    fingerprint.verify_index(index)


@pytest.mark.parametrize(
    "payload,match",
    [
        (
            {
                "metadata": {"total_size": 7},
                "weight_map": {"tensor.a": "a.safetensors", "tensor.c": "b.safetensors"},
            },
            "index keyset_sha256",
        ),
        (
            {
                "metadata": {"total_size": 7},
                "weight_map": {"tensor.a": "a.safetensors", "tensor.b": "a.safetensors"},
            },
            "index shard_count",
        ),
        (
            {
                "metadata": {"total_size": 8},
                "weight_map": {"tensor.a": "a.safetensors", "tensor.b": "b.safetensors"},
            },
            "index total_size_bytes",
        ),
    ],
)
def test_verify_index_rejects_mismatched_index(tmp_path, payload, match):
    fingerprint = _synthetic_index_fixture(tmp_path)
    index = tmp_path / "model.safetensors.index.json"
    index.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ArchFingerprintError, match=match):
        fingerprint.verify_index(index)


def test_fingerprint_semantics_are_pinned():
    semantics = load_arch_fingerprint().raw["semantics"]
    assert semantics["rms_norm"]["stored_weight"] == "zero_centered_gamma"
    assert semantics["rms_norm"]["compute"] == "output * (1.0 + weight.float())"
    assert "q_norm and k_norm" in semantics["rms_norm"]["applies_to"]
    assert semantics["gdn_norm"]["activation"] == "silu"
    assert semantics["gdn_norm"]["gate_dtype"] == "float32"
    assert semantics["attention_output_gate"]["activation"] == "sigmoid"
    assert semantics["attention_output_gate"]["activation_authoritative"] is True
    assert (
        "does not control the attention gate"
        in semantics["attention_output_gate"]["config_output_gate_type_scope"]
    )
    assert semantics["attention_output_gate"]["q_proj_out"] == 12288
    assert semantics["gdn_projection"]["split_sizes"] == [2048, 2048, 6144]
    assert semantics["gdn_projection"]["conv_channels"] == 10240
    assert semantics["gdn_gates"]["A_log_dtype"] == "BF16"
    assert semantics["gdn_gates"]["dt_bias_dtype"] == "BF16"
    assert semantics["mtp"] == "phase_b_only"
    assert semantics["vision"] == "phase_b_only"


def test_fingerprint_binds_row_01_manifest():
    fingerprint = load_arch_fingerprint()
    manifest = load_checkpoint_manifest()
    fingerprint.verify_manifest(manifest)


def test_fingerprint_rejects_manifest_revision_mismatch():
    fingerprint = load_arch_fingerprint()
    raw = dict(fingerprint.raw)
    raw["revision"] = "0" * 40
    forged = ArchFingerprint(raw=raw, path=fingerprint.path)
    with pytest.raises(ArchFingerprintError, match="revision"):
        forged.verify_manifest(load_checkpoint_manifest())


def test_fingerprint_rejects_config_hash_mismatch():
    fingerprint = load_arch_fingerprint()
    raw = dict(fingerprint.raw)
    raw["config_sha256"] = "0" * 64
    forged = ArchFingerprint(raw=raw, path=fingerprint.path)
    with pytest.raises(ArchFingerprintError, match="config_sha256"):
        forged.verify_release_config()


def test_fingerprint_accepts_uppercase_config_hash(tmp_path):
    path = _write_fingerprint(
        tmp_path,
        lambda raw: raw.__setitem__("config_sha256", raw["config_sha256"].upper()),
    )
    fingerprint = ArchFingerprint.load(path)
    fingerprint.verify_release_config()


def test_fingerprint_rejects_non_hex_config_hash(tmp_path):
    path = _write_fingerprint(tmp_path, lambda raw: raw.__setitem__("config_sha256", "z" * 64))
    with pytest.raises(ArchFingerprintError, match="64-hex"):
        ArchFingerprint.load(path)


def test_fingerprint_rejects_invalid_total_size(tmp_path):
    path = _write_fingerprint(
        tmp_path,
        lambda raw: raw["weight_schema"].__setitem__("total_size_bytes", "not-an-int"),
    )
    with pytest.raises(ArchFingerprintError, match="total_size_bytes"):
        ArchFingerprint.load(path)


def test_fingerprint_rejects_forged_token_id(tmp_path):
    committed = load_arch_fingerprint().raw["token_ids"]["image_token_id"]
    assert committed != 248058
    path = _write_fingerprint(
        tmp_path,
        lambda raw: raw["token_ids"].__setitem__("image_token_id", 248058),
    )
    with pytest.raises(ArchFingerprintError, match="token_ids"):
        ArchFingerprint.load(path)


def test_fingerprint_rejects_wrong_total_size(tmp_path):
    path = _write_fingerprint(
        tmp_path,
        lambda raw: raw["weight_schema"].__setitem__("total_size_bytes", 1),
    )
    with pytest.raises(ArchFingerprintError, match="total_size_bytes"):
        ArchFingerprint.load(path)


def test_fingerprint_rejects_forged_template_shape(tmp_path):
    committed = next(
        template
        for template in load_arch_fingerprint().raw["weight_schema"]["tensor_templates"]
        if template["key"].endswith("q_proj.weight")
    )
    assert committed["shape"] != [1, 1]

    def mutate(raw):
        for template in raw["weight_schema"]["tensor_templates"]:
            if template["key"].endswith("q_proj.weight"):
                template["shape"] = [1, 1]

    with pytest.raises(ArchFingerprintError, match="q_proj"):
        ArchFingerprint.load(_write_fingerprint(tmp_path, mutate))


def test_fingerprint_rejects_forged_template_dtype(tmp_path):
    committed = next(
        template
        for template in load_arch_fingerprint().raw["weight_schema"]["tensor_templates"]
        if template["key"].endswith("q_proj.weight")
    )
    assert committed["dtype"] != "F32"

    def mutate(raw):
        for template in raw["weight_schema"]["tensor_templates"]:
            if template["key"].endswith("q_proj.weight"):
                template["dtype"] = "F32"

    with pytest.raises(ArchFingerprintError, match="q_proj"):
        ArchFingerprint.load(_write_fingerprint(tmp_path, mutate))


def test_fingerprint_rejects_forged_layer_counter(tmp_path):
    path = _write_fingerprint(
        tmp_path,
        lambda raw: raw["weight_schema"].__setitem__("text_linear_layers", 47),
    )
    with pytest.raises(ArchFingerprintError, match="text_linear_layers"):
        ArchFingerprint.load(path)


def test_fingerprint_rejects_forged_semantics(tmp_path):
    def mutate(raw):
        raw["semantics"]["gdn_projection"]["split_sizes"] = [6144, 2048, 2048]

    with pytest.raises(ArchFingerprintError, match="semantics"):
        ArchFingerprint.load(_write_fingerprint(tmp_path, mutate))


def test_rejects_qwen3_next():
    config = _release_config()
    config["model_type"] = "qwen3_next"
    config["text_config"]["model_type"] = "qwen3_next_text"
    config["text_config"]["hidden_size"] = 2048
    config["text_config"]["linear_num_value_heads"] = 32
    with pytest.raises(ArchFingerprintError, match="Qwen3-Next"):
        validate_release_config(config)


def test_rejects_qwen36_real_config():
    # Qwen/Qwen3.6-27B shares model_type, architectures and geometry with
    # Qwen3.8; its released config differs only in transformers_version.
    config = _release_config()
    config["transformers_version"] = "4.57.1"
    with pytest.raises(ArchFingerprintError, match="transformers_version"):
        validate_release_config(config)


def test_rejects_missing_transformers_version():
    config = _release_config()
    config.pop("transformers_version")
    with pytest.raises(ArchFingerprintError, match="transformers_version"):
        validate_release_config(config)


def test_rejects_qwen4_exp():
    config = _release_config()
    config["model_type"] = "qwen4_exp"
    with pytest.raises(ArchFingerprintError, match="Qwen4"):
        validate_release_config(config)


def test_rejects_changed_gdn_geometry():
    config = _release_config()
    config["text_config"]["linear_num_value_heads"] = 32
    with pytest.raises(ArchFingerprintError, match="linear_num_value_heads"):
        validate_release_config(config)


def test_rejects_changed_attention_geometry():
    config = _release_config()
    committed = config["text_config"]["num_key_value_heads"]
    assert committed != 8
    config["text_config"]["num_key_value_heads"] = 8
    with pytest.raises(ArchFingerprintError, match="num_key_value_heads"):
        validate_release_config(config)


def test_rejects_wrong_layer_schedule():
    config = _release_config()
    config["text_config"]["layer_types"][3] = "linear_attention"
    with pytest.raises(ArchFingerprintError, match="48 linear_attention"):
        validate_release_config(config)


def test_rejects_wrong_partial_rotary():
    config = _release_config()
    config["text_config"]["partial_rotary_factor"] = 0.5
    config["text_config"]["rope_parameters"]["partial_rotary_factor"] = 0.5
    with pytest.raises(ArchFingerprintError, match="partial_rotary_factor"):
        validate_release_config(config)


def test_rejects_wrong_rope_section():
    config = _release_config()
    config["text_config"]["rope_parameters"]["mrope_section"] = [11, 11, 11]
    with pytest.raises(ArchFingerprintError, match="mrope_section"):
        validate_release_config(config)


def test_rejects_tied_embeddings():
    config = _release_config()
    config["text_config"]["tie_word_embeddings"] = True
    with pytest.raises(ArchFingerprintError, match="tie_word_embeddings"):
        validate_release_config(config)


def test_rejects_missing_mtp_layer():
    config = _release_config()
    config["text_config"]["mtp_num_hidden_layers"] = 0
    with pytest.raises(ArchFingerprintError, match="mtp_num_hidden_layers"):
        validate_release_config(config)


def test_rejects_vision_geometry():
    config = _release_config()
    config["vision_config"]["depth"] = 26
    with pytest.raises(ArchFingerprintError, match="vision_config.depth"):
        validate_release_config(config)


def test_fingerprint_raw_is_json_serializable():
    payload = json.dumps(load_arch_fingerprint().raw, sort_keys=True)
    assert '"keyset_sha256"' in payload
    assert '"layer_types"' in payload
