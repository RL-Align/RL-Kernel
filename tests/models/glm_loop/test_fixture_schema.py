# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""15-layer fixture config and tensor-schema contract tests (metadata-only, CPU)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from rl_engine.models.glm_loop import fixture, spec as glm_spec

ROOT = Path(__file__).resolve().parents[3]
GOLDEN_MANIFEST = ROOT / "rl_engine" / "models" / "glm_loop" / "fixture_manifest.json"

FULL_LAYOUT = {
    "hidden_size": 6144,
    "vocab_size": 154880,
    "intermediate_size": 12288,
    "moe_intermediate_size": 2048,
    "n_routed_experts": 16,
    "num_experts_per_tok": 8,
    "q_lora_rank": 2048,
    "kv_lora_rank": 512,
    "num_attention_heads": 64,
    "qk_nope_head_dim": 192,
    "qk_rope_head_dim": 64,
    "v_head_dim": 256,
    "index_n_heads": 32,
    "index_head_dim": 128,
    "index_topk": 2048,
    "loop_swa_window": 128,
}

EXPECTED_GROUPS = {
    "attention": 75,
    "norms": 60,
    "dense_mlp": 9,
    "routed_experts": 576,
    "shared_experts": 36,
    "indexer": 30,
    "router": 24,
    "global": 3,
    "loop_gates": 4,
}


def test_committed_golden_manifest_matches_recomputed():
    assert GOLDEN_MANIFEST.is_file()
    committed = json.loads(GOLDEN_MANIFEST.read_text())
    assert committed == fixture.golden_manifest_data()


def test_bf16_and_mxfp8_config_contract():
    bf16 = fixture.fixture_config(format="bf16")
    mxfp8 = fixture.fixture_config(format="mxfp8")
    assert bf16["architectures"] == ["GlmLoopForConditionalGeneration"]
    assert bf16["model_type"] == "glm_loop"
    assert bf16["tie_word_embeddings"] is False
    assert "quantization_config" not in bf16
    tc = bf16["text_config"]
    for key, want in FULL_LAYOUT.items():
        assert tc[key] == want, key
    assert tc["num_hidden_layers"] == 15
    assert tc["loop_prelude_layers"] == 7
    assert tc["loop_layers"] == 4
    assert tc["loop_cycles"] == 2
    assert tc["loop_coda_layers"] == 4
    assert tc["first_k_dense_replace"] == 3
    assert tc["num_nextn_predict_layers"] == 0
    assert tc["indexer_types"] == fixture.INDEXER_TYPES_15
    assert tc["mlp_layer_types"] == fixture.MLP_LAYER_TYPES_15
    assert tc["indexer_types"].count("full") == 6
    assert tc["indexer_types"][0] == "full"
    assert tc["rope_parameters"]["mrope_section"] == [8, 12, 12]

    quant = mxfp8["quantization_config"]
    assert quant["quant_method"] == "mxfp8"
    assert quant["fmt"] == "e4m3"
    assert quant["scale_fmt"] == "ue8m0"
    assert quant["weight_block_size"] == [1, 32]
    assert quant["activation_scheme"] == "dynamic"
    entries = quant["modules_to_not_convert"]
    assert len(entries) == 109
    assert len(set(entries)) == 109
    assert "model.language_model.loop_damp_gates.0" in entries
    assert "model.language_model.loop_damp_gates.0.bias" in entries
    assert "model.language_model.loop_damp_gates.1" in entries
    expanded = fixture.expand_modules_to_not_convert(mxfp8)
    assert len(expanded) == 109
    assert "model.language_model.loop_region_gate_1_0.weight" in expanded
    assert "model.language_model.loop_region_gate_1_1.bias" in expanded


def test_bf16_schema_counts_params_and_payload():
    cfg = fixture.fixture_config(format="bf16")
    schema = fixture.tensor_schema(cfg, "bf16")
    stats = fixture.schema_stats(cfg, "bf16")
    assert len(schema) == 817
    assert stats.logical_tensors == 817
    assert stats.q_weight_tensors == 708
    assert stats.unquantized_tensors == 109
    assert stats.scale_tensors == 0
    assert stats.entry_count == 817
    assert stats.params == 12_816_331_970
    assert stats.payload_bytes == 25_632_663_940
    assert stats.qweight_params == 10_910_564_352
    assert stats.unquantized_params == 1_905_767_618
    assert stats.unquantized_bytes == 3_811_535_236
    assert stats.e4m3_bytes == 0
    assert stats.to_dict()["e4m3_bytes"] == 0
    assert stats.group_counts == EXPECTED_GROUPS
    assert sum(EXPECTED_GROUPS.values()) == 817
    assert all(spec.dtype == torch.bfloat16 for spec in schema.values())
    assert not any(name.endswith("_scale_inv") for name in schema)
    assert sum(1 for s in schema.values() if s.is_qweight) == 708
    assert all(s.quantized is False for s in schema.values())
    assert all(s.scale_name is None for s in schema.values())


def test_mxfp8_schema_counts_scales_and_bytes():
    cfg = fixture.fixture_config(format="mxfp8")
    schema = fixture.tensor_schema(cfg, "mxfp8")
    stats = fixture.schema_stats(cfg, "mxfp8")
    assert len(schema) == 1525
    assert stats.logical_tensors == 817
    assert stats.q_weight_tensors == 708
    assert stats.unquantized_tensors == 109
    assert stats.scale_tensors == 708
    assert stats.entry_count == 1525
    assert stats.params == 12_816_331_970
    assert stats.payload_bytes == 15_063_054_724
    assert stats.e4m3_bytes == 10_910_564_352
    assert stats.scale_bytes == 340_955_136
    assert stats.unquantized_bytes == 3_811_535_236
    assert stats.e4m3_bytes + stats.scale_bytes + stats.unquantized_bytes == (stats.payload_bytes)
    qweights = [s for s in schema.values() if s.is_qweight]
    assert len(qweights) == 708
    for spec in qweights:
        assert spec.dtype == torch.float8_e4m3fn
        assert spec.quantized is True
        assert spec.scale_name == f"{spec.name}_scale_inv"
        scale = schema[spec.scale_name]
        assert scale.is_scale is True
        assert scale.dtype == torch.uint8
        n_out, k_in = spec.shape
        assert scale.shape == (n_out, (k_in + 31) // 32)
    unquantized = [s for s in schema.values() if not s.is_scale and not s.is_qweight]
    assert len(unquantized) == 109
    assert all(s.dtype == torch.bfloat16 for s in unquantized)
    # Documented examples from the design doc.
    p = "model.language_model.layers.0.self_attn."
    assert schema[f"{p}q_b_proj.weight_scale_inv"].shape == (16384, 64)
    assert schema[f"{p}kv_b_proj.weight_scale_inv"].shape == (28672, 16)
    assert schema[f"{p}q_a_proj.weight_scale_inv"].shape == (2048, 192)


def test_schema_shapes_and_indexer_groups():
    cfg = fixture.fixture_config(format="bf16")
    schema = fixture.tensor_schema(cfg, "bf16")
    p0 = "model.language_model.layers.0."
    p3 = "model.language_model.layers.3."
    assert schema[f"{p0}self_attn.q_a_proj.weight"].shape == (2048, 6144)
    assert schema[f"{p0}self_attn.q_b_proj.weight"].shape == (16384, 2048)
    assert schema[f"{p0}self_attn.kv_a_proj_with_mqa.weight"].shape == (576, 6144)
    assert schema[f"{p0}self_attn.kv_b_proj.weight"].shape == (28672, 512)
    assert schema[f"{p0}self_attn.o_proj.weight"].shape == (6144, 16384)
    assert schema[f"{p0}input_layernorm.weight"].shape == (6144,)
    assert schema[f"{p0}post_attention_layernorm.weight"].shape == (6144,)
    assert schema[f"{p0}self_attn.q_a_layernorm.weight"].shape == (2048,)
    assert schema[f"{p0}self_attn.kv_a_layernorm.weight"].shape == (512,)
    assert schema[f"{p0}mlp.gate_proj.weight"].shape == (12288, 6144)
    assert schema[f"{p0}mlp.up_proj.weight"].shape == (12288, 6144)
    assert schema[f"{p0}mlp.down_proj.weight"].shape == (6144, 12288)
    # Dense layers 0-2 have no router/experts; sparse layers 3-14 do.
    for layer in range(3):
        lp = f"model.language_model.layers.{layer}."
        assert f"{lp}mlp.gate_proj.weight" in schema
        assert f"{lp}mlp.gate.weight" not in schema
        assert f"{lp}mlp.experts.0.gate_proj.weight" not in schema
    for layer in range(3, 15):
        lp = f"model.language_model.layers.{layer}."
        assert f"{lp}mlp.gate_proj.weight" not in schema
        assert schema[f"{lp}mlp.gate.weight"].shape == (16, 6144)
        assert schema[f"{lp}mlp.gate.e_score_correction_bias"].shape == (16,)
        for expert in range(16):
            ep = f"{lp}mlp.experts.{expert}."
            assert schema[f"{ep}gate_proj.weight"].shape == (2048, 6144)
            assert schema[f"{ep}up_proj.weight"].shape == (2048, 6144)
            assert schema[f"{ep}down_proj.weight"].shape == (6144, 2048)
        assert schema[f"{lp}mlp.shared_experts.gate_proj.weight"].shape == (2048, 6144)
    assert schema[f"{p3}mlp.gate.weight"].shape == (16, 6144)
    # Indexer: 6 full layers x 5 tensors (2 q + 3 unquantized incl. k_norm.bias).
    full_layers = [
        i for i, kind in enumerate(cfg["text_config"]["indexer_types"]) if kind == "full"
    ]
    assert full_layers == [0, 1, 2, 6, 10, 14]
    indexer_tensors = 0
    indexer_params = 0
    for layer, kind in enumerate(cfg["text_config"]["indexer_types"]):
        ip = f"model.language_model.layers.{layer}.self_attn.indexer."
        names = [n for n in schema if n.startswith(ip)]
        if kind == "full":
            assert len(names) == 5
            assert schema[f"{ip}wq_b.weight"].shape == (4096, 2048)
            assert schema[f"{ip}wk.weight"].shape == (128, 6144)
            assert schema[f"{ip}weights_proj.weight"].shape == (32, 6144)
            assert schema[f"{ip}k_norm.weight"].shape == (128,)
            assert schema[f"{ip}k_norm.bias"].shape == (128,)
            assert schema[f"{ip}wq_b.weight"].is_qweight
            assert schema[f"{ip}wk.weight"].is_qweight
            assert not schema[f"{ip}k_norm.bias"].is_qweight
            indexer_tensors += 5
            indexer_params += sum(schema[n].params for n in names)
        else:
            assert names == []
    assert indexer_tensors == 30
    assert indexer_params == 56_231_424
    # Global tensors and loop gates.
    assert schema["model.language_model.embed_tokens.weight"].shape == (154880, 6144)
    assert schema["model.language_model.norm.weight"].shape == (6144,)
    assert schema["lm_head.weight"].shape == (154880, 6144)
    for cycle in range(2):
        gp = f"model.language_model.loop_region_gate_1_{cycle}."
        assert schema[f"{gp}weight"].shape == (1, 6144)
        assert schema[f"{gp}bias"].shape == (1,)


def test_tiny_config_keeps_topology_and_counts_adjust_for_experts():
    cfg = fixture.fixture_config(format="bf16", tiny=True)
    tc = cfg["text_config"]
    assert tc["hidden_size"] == 64
    assert tc["vocab_size"] == 128
    assert tc["intermediate_size"] == 128
    assert tc["moe_intermediate_size"] == 32
    assert tc["n_routed_experts"] == 4
    assert tc["num_experts_per_tok"] == 2
    assert tc["q_lora_rank"] == 32
    assert tc["kv_lora_rank"] == 16
    assert tc["num_attention_heads"] == 4
    assert tc["qk_nope_head_dim"] == 8
    assert tc["qk_rope_head_dim"] == 8
    assert tc["v_head_dim"] == 8
    assert tc["index_n_heads"] == 2
    assert tc["index_head_dim"] == 16
    assert tc["index_topk"] == 8
    assert tc["loop_swa_window"] == 4
    assert tc["rope_parameters"]["mrope_section"] == [1, 1, 2]
    assert tc["loop_prelude_layers"] == 7
    assert tc["loop_layers"] == 4
    assert tc["loop_cycles"] == 2
    assert tc["loop_coda_layers"] == 4
    assert tc["indexer_types"] == fixture.INDEXER_TYPES_15
    assert tc["mlp_layer_types"] == fixture.MLP_LAYER_TYPES_15
    bf16_stats = fixture.schema_stats(cfg, "bf16")
    assert bf16_stats.logical_tensors == 385
    assert bf16_stats.q_weight_tensors == 276
    assert bf16_stats.unquantized_tensors == 109
    mxfp8_cfg = fixture.fixture_config(format="mxfp8", tiny=True)
    mxfp8_stats = fixture.schema_stats(mxfp8_cfg, "mxfp8")
    assert mxfp8_stats.logical_tensors == 385
    assert mxfp8_stats.scale_tensors == 276
    assert mxfp8_stats.entry_count == 661
    assert len(mxfp8_cfg["quantization_config"]["modules_to_not_convert"]) == 109
    assert len(fixture.expand_modules_to_not_convert(mxfp8_cfg)) == 109
    # Tiny kv_b_proj has K=16 (<32): scale uses ceil(K/32) == 1.
    tiny_schema = fixture.tensor_schema(mxfp8_cfg, "mxfp8")
    kv_b = "model.language_model.layers.0.self_attn.kv_b_proj."
    assert tiny_schema[f"{kv_b}weight"].shape == (64, 16)
    assert tiny_schema[f"{kv_b}weight_scale_inv"].shape == (64, 1)


def test_tampered_configs_are_rejected():
    cfg = fixture.fixture_config(format="bf16")
    bad = json.loads(json.dumps(cfg))
    bad["text_config"]["indexer_types"][11] = "full"
    with pytest.raises(fixture.FixtureError, match="indexer_types|frozen definition"):
        fixture.validate_fixture_config(bad)
    bad = json.loads(json.dumps(cfg))
    bad["text_config"]["indexer_types"][14] = "shared"
    with pytest.raises(fixture.FixtureError, match="indexer_types|frozen definition"):
        fixture.validate_fixture_config(bad)
    bad = json.loads(json.dumps(cfg))
    bad["text_config"]["hidden_size"] = 32
    with pytest.raises(fixture.FixtureError):
        fixture.validate_fixture_config(bad)
    bad = json.loads(json.dumps(cfg))
    bad["quantization_config"] = {"quant_method": "mxfp8"}
    with pytest.raises(fixture.FixtureError):
        fixture.validate_fixture_config(bad, format="bf16")
    # Format mismatch: bf16 config cannot produce mxfp8 schema and vice versa.
    with pytest.raises(fixture.FixtureError, match="quantization_config"):
        fixture.tensor_schema(cfg, "mxfp8")
    with pytest.raises(fixture.FixtureError, match="quantization_config"):
        fixture.tensor_schema(fixture.fixture_config(format="mxfp8"), "bf16")
    # modules_to_not_convert tampering is rejected by expansion.
    mxfp8 = fixture.fixture_config(format="mxfp8")
    tampered = json.loads(json.dumps(mxfp8))
    tampered["quantization_config"]["modules_to_not_convert"].pop()
    with pytest.raises(fixture.FixtureError):
        fixture.expand_modules_to_not_convert(tampered)


@pytest.mark.parametrize("field", ["hidden_size", "vocab_size"])
@pytest.mark.parametrize("value", [None, [6144], "not-an-int"])
def test_non_integer_size_fields_raise_fixture_error(field: str, value):
    # Tiny config matches hidden_size, so both size fields reach int() parsing.
    bad = json.loads(json.dumps(fixture.fixture_config(format="bf16", tiny=True)))
    bad["text_config"][field] = value
    with pytest.raises(fixture.FixtureError, match="invalid size fields"):
        fixture.validate_fixture_config(bad)


@pytest.mark.parametrize("quantization_config", [None, [], "not-a-mapping", 123])
def test_expand_modules_to_not_convert_requires_mapping_quantization_config(quantization_config):
    bad = json.loads(json.dumps(fixture.fixture_config(format="mxfp8")))
    bad["quantization_config"] = quantization_config
    with pytest.raises(fixture.FixtureError, match="quantization_config must be a mapping"):
        fixture.expand_modules_to_not_convert(bad)


@pytest.mark.parametrize("value", [None, 123, "not-a-list", {"a": 1}])
def test_expand_modules_to_not_convert_requires_sequence_modules(value):
    bad = json.loads(json.dumps(fixture.fixture_config(format="mxfp8")))
    bad["quantization_config"]["modules_to_not_convert"] = value
    with pytest.raises(fixture.FixtureError, match="modules_to_not_convert must be a sequence"):
        fixture.expand_modules_to_not_convert(bad)


def test_public_config_helpers_raise_fixture_error_on_missing_or_malformed_config():
    with pytest.raises(fixture.FixtureError):
        fixture.is_tiny_config({})
    with pytest.raises(fixture.FixtureError):
        fixture.is_tiny_config({"text_config": {}})
    with pytest.raises(fixture.FixtureError):
        fixture.is_tiny_config({"text_config": None})
    with pytest.raises(fixture.FixtureError):
        fixture.fixture_id({})
    with pytest.raises(fixture.FixtureError):
        fixture.fixture_id({"text_config": {}})
    with pytest.raises(fixture.FixtureError) as excinfo:
        fixture.is_tiny_config({"text_config": {"hidden_size": "not-an-int"}})
    assert isinstance(excinfo.value.__cause__, ValueError)


@pytest.mark.parametrize("helper", [fixture.is_tiny_config, fixture.fixture_id])
@pytest.mark.parametrize("field", ["hidden_size", "vocab_size", "n_routed_experts"])
@pytest.mark.parametrize("value", [None, [6144], "not-an-int"])
def test_public_config_helpers_reject_non_integer_size_fields(helper, field: str, value):
    bad = json.loads(json.dumps(fixture.fixture_config(format="bf16", tiny=True)))
    bad["text_config"][field] = value
    with pytest.raises(fixture.FixtureError, match="invalid size fields"):
        helper(bad)


def test_public_config_helpers_preserve_tiny_and_full_behavior():
    tiny = fixture.fixture_config(format="bf16", tiny=True)
    full = fixture.fixture_config(format="bf16")
    assert fixture.is_tiny_config(tiny) is True
    assert fixture.is_tiny_config(full) is False
    assert fixture.fixture_id(tiny) == "glm54-15layer-e4-tiny"
    assert fixture.fixture_id(full) == "glm54-15layer-e16"


def test_schema_digest_and_config_digest_are_stable_and_distinct():
    bf16 = fixture.fixture_config(format="bf16")
    mxfp8 = fixture.fixture_config(format="mxfp8")
    assert fixture.canonical_sha256(bf16) == fixture.canonical_sha256(
        fixture.fixture_config(format="bf16")
    )
    assert fixture.canonical_sha256(bf16) != fixture.canonical_sha256(mxfp8)
    assert fixture.schema_sha256(bf16, "bf16") != fixture.schema_sha256(mxfp8, "mxfp8")
    assert fixture.schema_sha256(bf16, "bf16") == fixture.schema_sha256(
        fixture.fixture_config(format="bf16"), "bf16"
    )


def test_committed_golden_manifest_is_generator_v2_without_dispatch_lock():
    committed = json.loads(GOLDEN_MANIFEST.read_text())
    assert fixture.GENERATOR_VERSION == "glm54-fixture-generator.v2"
    assert committed["generator_version"] == fixture.GENERATOR_VERSION
    assert "generation_environment" not in committed
    assert committed == fixture.golden_manifest_data()


def test_model_package_aliases_share_canonical_validation_modules():
    import importlib

    for name in ("fixture", "capacity", "tiny_reference"):
        model_module = importlib.import_module(f"rl_engine.models.glm_loop.{name}")
        canonical = importlib.import_module(f"rl_engine.validation.fixtures.glm_loop.{name}")
        assert model_module is canonical
    entrypoint = importlib.import_module("rl_engine.entrypoints.glm54_fixture")
    assert callable(entrypoint.main)


def test_mxfp8_weight_block_size_tracks_mx_block(monkeypatch):
    monkeypatch.setattr(glm_spec, "MX_BLOCK", 64)
    cfg = glm_spec.fixture_config(format="mxfp8", tiny=True)
    assert cfg["quantization_config"]["weight_block_size"] == [1, 64]
    schema = glm_spec.tensor_schema(cfg, "mxfp8")
    # layers.0.mlp.gate_proj has K=64: ceil(64/64) == 1 (would be 2 for block 32).
    weight = "model.language_model.layers.0.mlp.gate_proj.weight"
    assert schema[f"{weight}_scale_inv"].shape == (schema[weight].shape[0], 1)


def test_expand_modules_to_not_convert_matches_and_rejects_unmatched(monkeypatch):
    cfg = fixture.fixture_config(format="mxfp8", tiny=True)
    expanded = fixture.expand_modules_to_not_convert(cfg)
    assert "model.language_model.loop_region_gate_1_0.weight" in expanded
    assert "model.language_model.loop_region_gate_1_0.bias" in expanded
    bad = json.loads(json.dumps(cfg))
    bad["quantization_config"]["modules_to_not_convert"].append(
        "model.language_model.does_not_exist"
    )
    # Bypass frozen-config equality check to exercise the per-entry lookup.
    monkeypatch.setattr(
        glm_spec, "validate_fixture_config", lambda config, *, format=None: format or "mxfp8"
    )
    with pytest.raises(
        fixture.FixtureError,
        match="modules_to_not_convert entry matches no fixture tensor",
    ):
        fixture.expand_modules_to_not_convert(bad)
