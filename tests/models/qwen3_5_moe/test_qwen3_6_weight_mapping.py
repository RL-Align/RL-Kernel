from __future__ import annotations

from collections import Counter
from dataclasses import replace

import pytest
import torch

from rl_engine.models.qwen3_5_moe import Qwen3_5MoeSpec, build_hybrid_topology
from rl_engine.models.qwen3_5_moe.weight_mapping import (
    attn_qkv_hf_to_megatron,
    attn_qkv_megatron_to_hf,
    build_weight_mapping,
    classify_excluded_hf_key,
    gdn_qkv_flat_to_group_major,
    gdn_qkv_group_major_to_flat,
    map_hf_to_megatron,
    map_hf_to_sglang,
    map_megatron_to_hf,
    map_sglang_to_hf,
)


@pytest.fixture(scope="module")
def topology():
    return build_hybrid_topology(Qwen3_5MoeSpec.from_manifest())


@pytest.mark.parametrize(("expert_format", "count"), [("fused", 693), ("unfused", 31333)])
def test_mapping_coverage_and_expert_slots(topology, expert_format, count):
    rules = build_weight_mapping(topology, expert_format=expert_format)
    assert len(rules) == count
    assert {rule.hf_name: rule.hf_shape for rule in rules} == topology.expected_hf_shapes(
        expert_format=expert_format
    )
    assert len({rule.logical_id for rule in rules}) == count
    if expert_format == "unfused":
        slots = Counter(
            (rule.layer_idx, rule.expert_id) for rule in rules if rule.role == "routed_expert"
        )
        assert slots == {(index, expert): 3 for index in range(40) for expert in range(256)}
    names = Counter(rule.layer_idx for rule in rules)
    assert names[None] == 3
    extra = 766 if expert_format == "unfused" else 0
    assert all(names[i] == 18 + extra for i in topology.gdn_layer_indices)
    assert all(names[i] == 15 + extra for i in topology.full_attention_layer_indices)


def test_canonical_names_and_reverse_queries(topology):
    hf = "model.language_model.layers"
    megatron = "module.module.decoder.layers"
    sglang = "model.layers"
    for index in range(40):
        prefix = f"{hf}.{index}.mlp"
        (router,) = map_hf_to_megatron(f"{prefix}.gate.weight", topology)
        (shared_gate,) = map_hf_to_megatron(f"{prefix}.shared_expert_gate.weight", topology)
        assert router.megatron_name == f"{megatron}.{index}.mlp.router.weight"
        assert shared_gate.megatron_name == f"{megatron}.{index}.mlp.shared_experts.gate_weight"
        assert shared_gate.sglang_name != router.sglang_name
    assert set(
        map_megatron_to_hf(f"{megatron}.0.mlp.shared_experts.linear_fc1.weight", topology)
    ) == {f"{hf}.0.mlp.shared_expert.{name}.weight" for name in ("gate_proj", "up_proj")}
    assert map_megatron_to_hf(f"{megatron}.0.mlp.shared_experts.linear_fc2.weight", topology) == [
        f"{hf}.0.mlp.shared_expert.down_proj.weight"
    ]
    for target, block, components in [
        (
            f"{sglang}.3.qkv_proj.weight",
            "3.self_attn",
            {"q_proj": "q", "k_proj": "k", "v_proj": "v"},
        ),
        (
            f"{sglang}.0.linear_attn.in_proj_qkvz.weight",
            "0.linear_attn",
            {"in_proj_qkv": (0, 1, 2), "in_proj_z": 3},
        ),
        (
            f"{sglang}.0.linear_attn.in_proj_ba.weight",
            "0.linear_attn",
            {"in_proj_b": 0, "in_proj_a": 1},
        ),
    ]:
        expected = {f"{hf}.{block}.{name}.weight": shard for name, shard in components.items()}
        assert set(map_sglang_to_hf(target, topology)) == set(expected)
        for source, shard in expected.items():
            (rule,) = map_hf_to_sglang(source, topology)
            assert (rule.sglang_name, rule.sglang_shard_id) == (target, shard)


@pytest.mark.parametrize("trailing", [(3,), (1, 4)])
def test_gdn_layout_matches_head_group_rows(topology, trailing):
    dtype = torch.int64
    rows = torch.arange(8192, dtype=dtype).reshape(8192, *([1] * len(trailing)))
    weight = rows.expand(8192, *trailing)
    packed = gdn_qkv_flat_to_group_major(weight, topology.spec)
    expected = torch.cat(
        [
            torch.cat(
                (
                    weight[g * 128 : (g + 1) * 128],
                    weight[2048 + g * 128 : 2048 + (g + 1) * 128],
                    weight[4096 + g * 256 : 4096 + (g + 1) * 256],
                )
            )
            for g in range(16)
        ]
    )
    assert torch.equal(packed, expected)
    assert torch.equal(gdn_qkv_group_major_to_flat(packed, topology.spec), weight)


def test_gated_full_attention_layout_matches_miles_group_order(topology):
    spec = replace(
        topology.spec,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=2,
        hidden_size=3,
    )
    q, k, v = [
        torch.arange(start, start + n * 3).reshape(n, 3)
        for start, n in [(0, 16), (200, 4), (300, 4)]
    ]
    result = attn_qkv_hf_to_megatron(q, k, v, spec)
    expected = torch.cat(
        (
            q[0:2],
            q[4:6],
            q[2:4],
            q[6:8],
            k[:2],
            v[:2],
            q[8:10],
            q[12:14],
            q[10:12],
            q[14:16],
            k[2:],
            v[2:],
        )
    )
    assert torch.equal(result, expected)
    assert all(
        torch.equal(a, b)
        for a, b in zip(attn_qkv_megatron_to_hf(result, spec), (q, k, v), strict=True)
    )


def test_precision_norm_and_virtual_expert_metadata(topology):
    rules = build_weight_mapping(topology, expert_format="unfused", sglang_fuse_shared_expert=True)
    assert [rule.required_dtype for rule in rules if rule.hf_name.endswith(".A_log")] == [
        "float32"
    ] * 30
    norms = Counter(rule.norm_convention for rule in rules if rule.norm_convention != "none")
    assert norms == {"zero_centered_1p": 101, "standard_gated": 30}
    for rule in rules:
        if rule.role == "routed_expert":
            assert 0 <= rule.expert_id < 256
        if rule.role == "shared_expert":
            assert rule.expert_id == 256
            assert rule.sglang_name.endswith((".experts.w13_weight", ".experts.w2_weight"))
        if rule.role == "shared_expert_gate":
            assert rule.sglang_name.endswith(".mlp.shared_expert_gate.weight")


@pytest.mark.parametrize(
    ("key", "reason"),
    [
        ("model.visual.blocks.0.weight", "visual"),
        ("mtp", "mtp"),
        ("mtp.layers.0.weight", "mtp"),
        ("model.rotary_emb.inv_freq_snapshot", "derived_buffer"),
        ("model.weight_layout_version", "layout_marker"),
        ("model.layers.0.linear_attn.A_log", None),
    ],
)
def test_excluded_key_classification(key, reason):
    assert classify_excluded_hf_key(key) == reason


@pytest.mark.parametrize(
    ("index", "input_norm"),
    [
        (0, "self_attention.input_layernorm.weight"),
        (3, "self_attention.linear_qkv.layer_norm_weight"),
    ],
)
def test_megatron_layernorm_names(topology, index, input_norm):
    hf = f"model.language_model.layers.{index}"
    megatron = f"module.module.decoder.layers.{index}"
    for source, target in [
        ("input_layernorm.weight", input_norm),
        ("post_attention_layernorm.weight", "pre_mlp_layernorm.weight"),
    ]:
        (rule,) = map_hf_to_megatron(f"{hf}.{source}", topology)
        assert rule.megatron_name == f"{megatron}.{target}"
        assert map_megatron_to_hf(rule.megatron_name, topology) == [f"{hf}.{source}"]


def test_sglang_shared_expert_reverse_mapping_respects_fusion(topology):
    hf = "model.language_model.layers.0.mlp"
    sglang = "model.layers.0.mlp"
    gate = f"{hf}.shared_expert.gate_proj.weight"
    up = f"{hf}.shared_expert.up_proj.weight"
    down = f"{hf}.shared_expert.down_proj.weight"
    gate_up_target = f"{sglang}.shared_expert.gate_up_proj.weight"
    down_target = f"{sglang}.shared_expert.down_proj.weight"
    for key, target, shard in [
        (gate, gate_up_target, 0),
        (up, gate_up_target, 1),
        (down, down_target, None),
    ]:
        (rule,) = map_hf_to_sglang(key, topology)
        assert (rule.sglang_name, rule.sglang_shard_id, rule.expert_id) == (target, shard, None)
    assert set(map_sglang_to_hf(gate_up_target, topology)) == {gate, up}
    assert map_sglang_to_hf(down_target, topology) == [down]
    assert set(
        map_sglang_to_hf(f"{sglang}.experts.w13_weight", topology, sglang_fuse_shared_expert=True)
    ) == {gate, up, f"{hf}.experts.gate_up_proj"}
    assert set(
        map_sglang_to_hf(f"{sglang}.experts.w2_weight", topology, sglang_fuse_shared_expert=True)
    ) == {down, f"{hf}.experts.down_proj"}
    assert map_sglang_to_hf(gate_up_target, topology, sglang_fuse_shared_expert=True) == []


def test_sglang_fused_routed_gate_up_declares_both_shards(topology):
    prefix = "model.language_model.layers.0.mlp.experts"
    (gate_up,) = map_hf_to_sglang(f"{prefix}.gate_up_proj", topology)
    (down,) = map_hf_to_sglang(f"{prefix}.down_proj", topology)
    assert gate_up.sglang_shard_id == ("w1", "w3")
    assert down.sglang_shard_id == "w2"


@pytest.mark.parametrize("key_heads", [0, 3])
@pytest.mark.parametrize("transform", [gdn_qkv_flat_to_group_major, gdn_qkv_group_major_to_flat])
def test_gdn_layout_rejects_invalid_head_groups(topology, key_heads, transform):
    spec = replace(
        topology.spec,
        linear_num_key_heads=key_heads,
        linear_num_value_heads=4,
        linear_key_head_dim=2,
        linear_value_head_dim=2,
    )
    with pytest.raises(ValueError, match="head"):
        transform(torch.zeros(18, 3), spec)


@pytest.mark.parametrize("kv_heads", [0, 2])
@pytest.mark.parametrize("direction", ["to_megatron", "to_hf"])
def test_full_attention_layout_rejects_invalid_head_groups(topology, kv_heads, direction):
    spec = replace(
        topology.spec,
        num_attention_heads=5,
        num_key_value_heads=kv_heads,
        head_dim=2,
        hidden_size=3,
    )
    with pytest.raises(ValueError, match="head"):
        if direction == "to_megatron":
            attn_qkv_hf_to_megatron(torch.zeros(16, 3), torch.zeros(4, 3), torch.zeros(4, 3), spec)
        else:
            attn_qkv_megatron_to_hf(torch.zeros(24, 3), spec)
