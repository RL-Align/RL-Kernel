from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest

from rl_engine.models.qwen3_5_moe import Qwen3_5MoeSpec, build_hybrid_topology
from rl_engine.validation.fixtures.qwen3_6_checkpoint import (
    DEFAULT_MANIFEST_PATH,
    DiagnosticTopologySpec,
    FixtureError,
    read_json,
)
from rl_engine.validation.fixtures.qwen3_6_layout import checkpoint_shapes
from tests.models.qwen3_5_moe._synthetic import build_synthetic_test_checkpoint


def test_official_spec_matches_task1_manifest():
    spec = Qwen3_5MoeSpec.from_manifest()
    topology = build_hybrid_topology(spec)
    assert spec.num_hidden_layers == 40
    assert spec.mrope_section == (11, 11, 10)
    assert spec.tie_word_embeddings is False
    assert spec.has_shared_expert_gate is True
    assert spec.mtp_num_hidden_layers == 1
    assert len(spec.weight_shards) == 26
    assert topology.full_attention_layer_indices == (
        3,
        7,
        11,
        15,
        19,
        23,
        27,
        31,
        35,
        39,
    )
    assert len(topology.gdn_layer_indices) == 30
    assert [(layer.group_index, layer.index_in_group) for layer in topology.layers] == [
        divmod(index, 4) for index in range(40)
    ]


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("num_hidden_layers", 4),
        ("num_experts", 128),
        ("tie_word_embeddings", True),
        ("attn_output_gate", False),
        ("mamba_ssm_dtype", "bfloat16"),
        ("partial_rotary_factor", 0.5),
        ("rope_theta", 1_000_000),
        ("mtp_num_hidden_layers", 0),
        ("linear_num_value_heads", 16),
        ("mrope_section", [10, 10, 10]),
        ("mrope_section", [10, 11, 11]),
        ("rms_norm_eps", 1e-5),
        ("router_aux_loss_coef", 0.01),
        ("has_shared_expert_gate", False),
        ("layer_types", ["linear_attention"] * 40),
    ],
)
def test_official_spec_rejects_drift(tmp_path, field, value):
    manifest = read_json(DEFAULT_MANIFEST_PATH)
    manifest["model_identity"]["config_fingerprint"][field] = value
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest))
    with pytest.raises(
        (ValueError, FixtureError),
        match="40-layer" if field == "num_hidden_layers" else field,
    ):
        Qwen3_5MoeSpec.from_manifest(path)


@pytest.mark.parametrize("layers", [4, 40])
def test_hf_inventory_matches_task8(tmp_path, layers):
    manifest = DEFAULT_MANIFEST_PATH
    if layers == 4:
        _, manifest = build_synthetic_test_checkpoint(tmp_path / "source", layers=4)
        with pytest.raises((ValueError, FixtureError), match="synthetic"):
            Qwen3_5MoeSpec.from_manifest(manifest)
    diagnostic = DiagnosticTopologySpec.from_manifest(manifest)
    spec = Qwen3_5MoeSpec.from_diagnostic_topology(diagnostic)
    assert spec == Qwen3_5MoeSpec.from_manifest(Path(manifest), allow_synthetic_scaled=layers == 4)
    topology = build_hybrid_topology(spec)
    shapes = checkpoint_shapes(
        diagnostic.config_fingerprint, diagnostic.layer_types, vision=None, mtp_layers=0
    )
    assert topology.expected_hf_shapes() == shapes
    assert len(shapes) == {4: 72, 40: 693}[layers]


def test_topology_node_inventory():
    topology = build_hybrid_topology(Qwen3_5MoeSpec.from_manifest())
    nodes = topology.node_names()
    assert len(nodes) == len(set(nodes))
    for layer in topology.layers:
        prefix = f"layers.{layer.layer_idx}"
        for kind in (
            layer.kind,
            "router",
            "routed_experts",
            "shared_expert",
            "shared_expert_gate",
        ):
            assert f"{prefix}.{kind}" in nodes
            assert topology.node_kind(f"{prefix}.{kind}") == kind
    with pytest.raises(KeyError):
        topology.node_kind("layers.40.router")


@pytest.mark.parametrize(
    ("field", "value"), [("full_attention_interval", 0), ("num_hidden_layers", 39)]
)
def test_topology_rejects_invalid_spec_geometry(field, value):
    spec = replace(Qwen3_5MoeSpec.from_manifest(), **{field: value})
    with pytest.raises(ValueError, match=field):
        build_hybrid_topology(spec)
