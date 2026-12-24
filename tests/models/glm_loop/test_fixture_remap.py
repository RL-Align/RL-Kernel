# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Layer/expert/slot/index-source remap and slot golden tests (CPU)."""

from __future__ import annotations

import dataclasses
import json

import pytest

from rl_engine.models.glm_loop import fixture, tiny_reference

# Golden 19-slot table from the frozen design doc (§4.2.3).
GOLDEN_SLOTS = [
    # slot, layer, visit, caches, index_source, dense, gate
    (0, 0, 0, (0,), 0, True, None),
    (1, 1, 0, (1,), 1, True, None),
    (2, 2, 0, (2,), 2, True, None),
    (3, 3, 0, (3,), 2, False, None),
    (4, 4, 0, (4,), 2, False, None),
    (5, 5, 0, (5,), 2, False, None),
    (6, 6, 0, (6,), 6, False, None),
    (7, 7, 0, (7,), 6, False, None),
    (8, 8, 0, (8,), 6, False, None),
    (9, 9, 0, (9,), 6, False, None),
    (10, 10, 0, (10,), 10, False, "loop_region_gate_1_0"),
    (11, 7, 1, (7, 11), 6, False, None),
    (12, 8, 1, (8, 12), 6, False, None),
    (13, 9, 1, (9, 13), 6, False, None),
    (14, 10, 1, (10, 14), 10, False, "loop_region_gate_1_1"),
    (15, 11, 0, (15,), 10, False, None),
    (16, 12, 0, (16,), 10, False, None),
    (17, 13, 0, (17,), 10, False, None),
    (18, 14, 0, (18,), 18, False, None),
]


def _records(config):
    return fixture.reference_slot_records(config)


def test_reference_slot_table_matches_frozen_golden():
    config = fixture.fixture_config(format="bf16")
    records = _records(config)
    assert len(records) == 19
    rows = [
        (r.slot, r.layer, r.visit, tuple(r.caches), r.index_source, r.dense, r.gate)
        for r in records
    ]
    assert rows == GOLDEN_SLOTS


def test_manifest_slots_equal_golden_and_compat_mirror():
    config = fixture.fixture_config(format="bf16")
    records = _records(config)
    compat = fixture.compat_build_slot_records(config)
    assert list(compat) == list(records)
    active = fixture.build_slot_records(config)
    assert list(active) == list(records)
    rows = fixture.slot_rows(records)
    assert fixture.rows_to_slot_records(rows) == records
    assert fixture.slots_sha256(records) == fixture.slots_sha256(compat)
    manifest = fixture.golden_manifest_data()
    assert manifest["slots"] == rows
    assert manifest["slots_sha256"] == fixture.slots_sha256(records)
    # Row 03 is not imported on this base; record which implementation ran.
    assert fixture.active_slot_record_source() in {
        "fixture_compat",
        "row03_architecture_fingerprint",
    }


def test_layer_expert_and_source_slot_maps_are_frozen():
    config = fixture.fixture_config(format="bf16")
    plan = fixture.remap_plan(config)
    assert plan.layer_map == (
        0,
        1,
        2,
        3,
        4,
        5,
        6,
        27,
        28,
        29,
        30,
        55,
        56,
        57,
        58,
    )
    assert plan.expert_map == (
        0,
        16,
        32,
        48,
        64,
        80,
        96,
        112,
        128,
        144,
        160,
        176,
        192,
        208,
        224,
        240,
    )
    assert plan.source_slot_map == (
        0,
        1,
        2,
        3,
        4,
        5,
        6,
        27,
        28,
        29,
        30,
        55,
        56,
        57,
        58,
        83,
        84,
        85,
        86,
    )
    # Coda source layers (55-58) differ from source slots (83-86).
    assert plan.layer_map[11:] == (55, 56, 57, 58)
    assert plan.source_slot_map[15:] == (83, 84, 85, 86)
    fixture.validate_remap_plan(plan, config)
    manifest = fixture.golden_manifest_data()
    assert manifest["layer_map"] == list(plan.layer_map)
    assert manifest["expert_map"] == list(plan.expert_map)
    assert manifest["source_slot_map"] == list(plan.source_slot_map)


def test_expert_map_generic_and_invalid_cases():
    assert fixture.source_expert_map(16, 256) == tuple(range(0, 256, 16))
    # Generic case from the design: fixture 4 onto source 8 -> [0, 2, 4, 6].
    assert fixture.source_expert_map(4, 8) == (0, 2, 4, 6)
    mapping = fixture.source_expert_map(16, 256)
    inverse = {src: dst for dst, src in enumerate(mapping)}
    assert len(set(mapping)) == len(mapping)
    assert all(0 <= src < 256 for src in mapping)
    assert list(mapping) == sorted(mapping)
    for fixture_id, source_id in enumerate(mapping):
        assert inverse[source_id] == fixture_id
    # More fixture experts than source experts produces duplicate sources.
    with pytest.raises(fixture.FixtureError):
        fixture.source_expert_map(5, 4)
    with pytest.raises(fixture.FixtureError):
        fixture.source_expert_map(8, 4)
    with pytest.raises(fixture.FixtureError):
        fixture.source_expert_map(0, 16)
    with pytest.raises(fixture.FixtureError):
        fixture.source_expert_map(4, 0)


def test_name_level_source_fixture_roundtrip():
    config = fixture.fixture_config(format="mxfp8")
    plan = fixture.remap_plan(config)
    schema = fixture.tensor_schema(config, "mxfp8")
    for name in schema:
        source_name = fixture.fixture_to_source_name(name, plan, config)
        assert fixture.source_to_fixture_name(source_name, plan, config) == name
    # Specific mapping checks.
    layer7 = "model.language_model.layers.7.self_attn.q_a_proj.weight"
    assert fixture.fixture_to_source_name(layer7, plan, config) == (
        "model.language_model.layers.27.self_attn.q_a_proj.weight"
    )
    assert (
        fixture.source_to_fixture_name(
            "model.language_model.layers.27.self_attn.q_a_proj.weight", plan, config
        )
        == layer7
    )
    expert5 = "model.language_model.layers.9.mlp.experts.5.gate_proj.weight"
    assert fixture.fixture_to_source_name(expert5, plan, config) == (
        "model.language_model.layers.29.mlp.experts.80.gate_proj.weight"
    )
    assert (
        fixture.source_to_fixture_name(
            "model.language_model.layers.29.mlp.experts.80.gate_proj.weight", plan, config
        )
        == expert5
    )
    scale = "model.language_model.layers.7.mlp.experts.15.down_proj.weight_scale_inv"
    assert fixture.fixture_to_source_name(scale, plan, config) == (
        "model.language_model.layers.27.mlp.experts.240.down_proj.weight_scale_inv"
    )
    # Globals and shard-named gates are unchanged.
    for name in (
        "model.language_model.embed_tokens.weight",
        "model.language_model.norm.weight",
        "lm_head.weight",
        "model.language_model.loop_region_gate_1_0.weight",
        "model.language_model.loop_region_gate_1_1.bias",
    ):
        assert fixture.fixture_to_source_name(name, plan, config) == name
    # Dropped source layers/experts are not in the inverse map.
    with pytest.raises(fixture.FixtureError):
        fixture.source_to_fixture_name(
            "model.language_model.layers.12.self_attn.q_a_proj.weight", plan, config
        )
    with pytest.raises(fixture.FixtureError):
        fixture.source_to_fixture_name(
            "model.language_model.layers.0.mlp.experts.1.gate_proj.weight", plan, config
        )


def test_gate_alias_mapping_is_bidirectional():
    config = fixture.fixture_config(format="mxfp8")
    mapping = fixture.expected_gate_name_map(config)
    assert mapping["config_to_shard"] == {
        "model.language_model.loop_damp_gates.0": ("model.language_model.loop_region_gate_1_0"),
        "model.language_model.loop_damp_gates.1": ("model.language_model.loop_region_gate_1_1"),
    }
    for cfg_name, shard_name in mapping["config_to_shard"].items():
        assert mapping["shard_to_config"][shard_name] == cfg_name
        assert fixture.resolve_gate_alias(cfg_name) == shard_name
        assert fixture.resolve_gate_alias(f"{cfg_name}.bias") == f"{shard_name}.bias"
        assert fixture.resolve_gate_alias(f"{shard_name}.weight") == f"{shard_name}.weight"
    assert fixture.golden_manifest_data()["gate_name_map"] == mapping


def test_remap_plan_rejects_corrupted_maps():
    config = fixture.fixture_config(format="bf16")
    plan = fixture.remap_plan(config)
    bad_layer = dataclasses.replace(
        plan, layer_map=(0, 1, 2, 3, 4, 5, 5, 27, 28, 29, 30, 55, 56, 57, 58)
    )
    with pytest.raises(fixture.FixtureError):
        fixture.validate_remap_plan(bad_layer, config)
    bad_expert = dataclasses.replace(
        plan,
        expert_map=(0, 16, 32, 48, 64, 80, 96, 112, 128, 144, 160, 176, 192, 208, 224, 256),
    )
    with pytest.raises(fixture.FixtureError):
        fixture.validate_remap_plan(bad_expert, config)
    swapped_slots = list(plan.source_slot_map)
    swapped_slots[15], swapped_slots[18] = swapped_slots[18], swapped_slots[15]
    with pytest.raises(fixture.FixtureError):
        fixture.validate_remap_plan(
            dataclasses.replace(plan, source_slot_map=tuple(swapped_slots)), config
        )
    bad_coda_layer = dataclasses.replace(plan, layer_map=plan.layer_map[:-1] + (77,))
    with pytest.raises(fixture.FixtureError):
        fixture.validate_remap_plan(bad_coda_layer, config)


def _replace_slot(records, index, **changes):
    updated = list(records)
    updated[index] = dataclasses.replace(updated[index], **changes)
    return tuple(updated)


def test_slot_record_counterexamples_are_rejected():
    config = fixture.fixture_config(format="bf16")
    records = _records(config)
    # Loop entry (slot 7 shared) pointing at slot 0 instead of slot 6.
    bad = _replace_slot(records, 7, index_source=0)
    with pytest.raises(fixture.FixtureError, match="index_source"):
        fixture.validate_slot_records(bad, config)
    # Loop entry pointing at itself.
    bad = _replace_slot(records, 7, index_source=7)
    with pytest.raises(fixture.FixtureError, match="index_source"):
        fixture.validate_slot_records(bad, config)
    # Loop exit / full producer slot 10 pointing elsewhere.
    bad = _replace_slot(records, 10, index_source=6)
    with pytest.raises(fixture.FixtureError, match="index_source"):
        fixture.validate_slot_records(bad, config)
    # Coda entry must use first-visit slot 10, never visit-1 slot 14.
    bad = _replace_slot(records, 15, index_source=14)
    with pytest.raises(fixture.FixtureError, match="coda entry"):
        fixture.validate_slot_records(bad, config)
    # Visit1 must reuse paired first-visit source, never its own slot.
    bad = _replace_slot(records, 11, index_source=11)
    with pytest.raises(fixture.FixtureError, match="visit1"):
        fixture.validate_slot_records(bad, config)
    bad = _replace_slot(records, 14, index_source=14)
    with pytest.raises(fixture.FixtureError, match="visit1"):
        fixture.validate_slot_records(bad, config)
    bad = _replace_slot(records, 11, index_source=7)
    with pytest.raises(fixture.FixtureError, match="index_source"):
        fixture.validate_slot_records(bad, config)
    # Wrong cache keys / gate / dense flag / order.
    bad = _replace_slot(records, 11, caches=(7,))
    with pytest.raises(fixture.FixtureError):
        fixture.validate_slot_records(bad, config)
    bad = _replace_slot(records, 10, gate=None)
    with pytest.raises(fixture.FixtureError):
        fixture.validate_slot_records(bad, config)
    bad = _replace_slot(records, 3, dense=True)
    with pytest.raises(fixture.FixtureError):
        fixture.validate_slot_records(bad, config)
    with pytest.raises(fixture.FixtureError):
        fixture.validate_slot_records(records[:-1], config)


def test_corrupted_config_fails_reference_slot_builder():
    config = fixture.fixture_config(format="bf16")
    for mutate in (
        lambda c: c["text_config"]["indexer_types"].__setitem__(11, "full"),
        lambda c: c["text_config"]["indexer_types"].__setitem__(14, "shared"),
    ):
        bad = json.loads(json.dumps(config))
        mutate(bad)
        with pytest.raises(fixture.FixtureError):
            fixture.reference_slot_records(bad)


def test_tiny_expert_id_counterexamples():
    assert tiny_reference.validate_expert_ids([[0, 1]], 4) == ((0, 1),)
    assert tiny_reference.validate_expert_ids([[0, 3]], 4) == ((0, 3),)
    with pytest.raises(tiny_reference.TinyReferenceError, match="expert id 4"):
        tiny_reference.validate_expert_ids([[4]], 4)
    with pytest.raises(tiny_reference.TinyReferenceError, match="expert id 15"):
        tiny_reference.validate_expert_ids([[15]], 4)
    with pytest.raises(tiny_reference.TinyReferenceError, match="duplicate"):
        tiny_reference.validate_expert_ids([[1, 1]], 4)
    with pytest.raises(tiny_reference.TinyReferenceError):
        tiny_reference.validate_expert_ids([[-1]], 4)
    # 15-layer fixture expert range is [0, 16).
    assert tiny_reference.validate_expert_ids([[0, 15]], 16) == ((0, 15),)
    with pytest.raises(tiny_reference.TinyReferenceError, match="expert id 16"):
        tiny_reference.validate_expert_ids([[16]], 16)
    # Torch tensor input with float dtype / wrong rank is rejected.
    import torch

    with pytest.raises(tiny_reference.TinyReferenceError):
        tiny_reference.validate_expert_ids(torch.tensor([[0.0, 1.0]]), 4)
    with pytest.raises(tiny_reference.TinyReferenceError):
        tiny_reference.validate_expert_ids(torch.tensor([0, 1]), 4)
