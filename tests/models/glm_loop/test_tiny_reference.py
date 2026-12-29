# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Tiny CPU reference topology, trace, gate, and expert-ID tests (CPU)."""

from __future__ import annotations

import dataclasses
import json

import pytest
import torch

from rl_engine.models.glm_loop import fixture, tiny_reference

CONFIG = fixture.fixture_config(tiny=True, format="bf16")


@pytest.fixture(scope="module")
def trace():
    return tiny_reference.tiny_reference_forward(torch.tensor([0, 1, 2, 3]))


def test_tiny_weights_are_deterministic_and_shared_by_layer():
    w1 = tiny_reference.make_tiny_weights()
    w2 = tiny_reference.make_tiny_weights()
    w3 = tiny_reference.make_tiny_weights(seed=99)
    assert w1.validate() is None
    assert torch.equal(w1.embed, w2.embed)
    assert torch.equal(w1.lm_head, w2.lm_head)
    assert torch.equal(w1.for_layer(7)["attn"], w2.for_layer(7)["attn"])
    assert not torch.equal(w1.embed, w3.embed)
    assert w1.for_layer(7) is w1.for_layer(7)
    assert w1.for_layer(7) is not w1.for_layer(8)
    assert set(w1.layers) == set(range(15))
    assert w1.for_layer(0).keys() == {"attn", "norm", "mlp"}
    assert w1.for_layer(3).keys() == {"attn", "norm", "shared", "router", "experts"}
    assert len(w1.gates) == 2
    assert tuple(w1.gates[0]["weight"].shape) == (1, 64)
    assert tuple(w1.gates[0]["bias"].shape) == (1,)
    # Non-tiny config is rejected (tiny reference must not allocate full weights).
    full = fixture.fixture_config(format="bf16")
    with pytest.raises(tiny_reference.TinyReferenceError):
        tiny_reference.make_tiny_weights(full)


def test_trace_slots_caches_index_sources_and_gates(trace):
    records = fixture.reference_slot_records(CONFIG)
    assert len(trace.slots) == 19
    assert trace.input_ids == (0, 1, 2, 3)
    first_indexer_slots = {0, 1, 2, 6, 10, 18}
    gates = []
    cache_union = set()
    weight_keys = {}
    stream_expect = {0: set(), 1: set()}
    for slot_trace, record in zip(trace.slots, records, strict=True):
        assert slot_trace.slot == record.slot
        assert slot_trace.layer == record.layer
        assert slot_trace.visit == record.visit
        assert slot_trace.cache_keys == tuple(record.caches)
        assert slot_trace.index_source_slot == record.index_source
        assert slot_trace.gate == record.gate
        assert slot_trace.weight_key == f"layer.{record.layer}"
        assert (slot_trace.indexer_ran is True) == (record.slot in first_indexer_slots)
        cache_union.update(slot_trace.cache_keys)
        if slot_trace.gate is not None:
            gates.append((slot_trace.slot, slot_trace.gate))
        if record.layer in weight_keys:
            assert weight_keys[record.layer] == slot_trace.weight_key
        weight_keys[record.layer] = slot_trace.weight_key
        if record.dense:
            assert slot_trace.expert_ids is None
        else:
            assert slot_trace.expert_ids is not None
            assert len(slot_trace.expert_ids) == 4
            for row in slot_trace.expert_ids:
                assert len(row) == 2
                assert all(0 <= e < 4 for e in row)
                assert len(set(row)) == len(row)
            stream_expect[record.visit].add(record.layer)
            assert trace.routing_streams[record.visit][record.layer] == (slot_trace.expert_ids)
    assert cache_union == set(range(19))
    assert gates == [
        (10, "loop_region_gate_1_0"),
        (14, "loop_region_gate_1_1"),
    ]
    # Visits share the same physical layer weight key, but not cache/index stream.
    assert trace.slots[7].weight_key == trace.slots[11].weight_key == "layer.7"
    assert trace.slots[10].weight_key == trace.slots[14].weight_key == "layer.10"
    assert set(trace.routing_streams) == {0, 1}
    assert trace.routing_streams[0] is not trace.routing_streams[1]
    assert set(trace.routing_streams[0]) == stream_expect[0]
    assert set(trace.routing_streams[1]) == stream_expect[1]
    assert set(trace.routing_streams[0]) == {3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14}
    assert set(trace.routing_streams[1]) == {7, 8, 9, 10}
    # Visit1 and coda index-source specifics.
    assert [trace.slots[i].index_source_slot for i in range(11, 15)] == [6, 6, 6, 10]
    assert [trace.slots[i].index_source_slot for i in range(15, 18)] == [10, 10, 10]
    assert trace.slots[18].index_source_slot == 18
    assert trace.slots[18].indexer_ran is True
    assert all(trace.slots[i].indexer_ran is False for i in range(11, 15))
    # Producer selections are recorded once and reused by consumers.
    assert trace.slots[11].topk_selection == trace.slots[7].topk_selection
    assert trace.slots[11].topk_selection == trace.slots[6].topk_selection
    assert trace.slots[15].topk_selection == trace.slots[10].topk_selection
    for slot_trace in trace.slots:
        assert len(slot_trace.input_hash) == 64
        assert len(slot_trace.output_hash) == 64
    assert tuple(trace.logits.shape) == (4, 128)
    assert torch.isfinite(trace.logits).all()
    assert trace.output_hash == fixture.tensor_sha256(trace.logits)
    assert trace.validate() is None
    summary = trace.summary()
    json.dumps(summary)
    assert len(summary["slots"]) == 19


def test_tiny_reference_is_deterministic(trace):
    again = tiny_reference.tiny_reference_forward(torch.tensor([0, 1, 2, 3]))
    assert tiny_reference.tiny_traces_equal(trace, again)
    assert torch.equal(trace.logits, again.logits)
    assert trace.slots == again.slots
    other_seed = tiny_reference.tiny_reference_forward(torch.tensor([0, 1, 2, 3]), weights_seed=7)
    assert other_seed.output_hash != trace.output_hash
    other_input = tiny_reference.tiny_reference_forward(torch.tensor([1, 2, 3, 4]))
    assert other_input.output_hash != trace.output_hash
    # Different token counts are supported.
    short = tiny_reference.tiny_reference_forward(torch.tensor([5]))
    assert len(short.input_ids) == 1
    assert tuple(short.logits.shape) == (1, 128)


def test_invalid_inputs_are_rejected():
    with pytest.raises(tiny_reference.TinyReferenceError):
        tiny_reference.tiny_reference_forward(torch.tensor([-1, 0]))
    with pytest.raises(tiny_reference.TinyReferenceError):
        tiny_reference.tiny_reference_forward(torch.tensor([0, 128]))
    with pytest.raises(tiny_reference.TinyReferenceError):
        tiny_reference.tiny_reference_forward(torch.tensor([0.0, 1.0]))
    with pytest.raises(tiny_reference.TinyReferenceError):
        tiny_reference.tiny_reference_forward(torch.zeros((2, 2), dtype=torch.long))
    with pytest.raises(tiny_reference.TinyReferenceError):
        tiny_reference.tiny_reference_forward(torch.tensor([], dtype=torch.long))
    with pytest.raises(tiny_reference.TinyReferenceError):
        tiny_reference.tiny_reference_forward(
            torch.tensor([0, 1]), config=fixture.fixture_config(format="bf16")
        )
    weights = tiny_reference.make_tiny_weights()
    other_cfg = json.loads(json.dumps(CONFIG))
    other_cfg["architectures"] = ["Other"]
    broken_weights = dataclasses.replace(weights, config=other_cfg)
    with pytest.raises((tiny_reference.TinyReferenceError, fixture.FixtureError)):
        tiny_reference.tiny_reference_forward(torch.tensor([0, 1]), broken_weights)


def test_attention_and_router_hooks_are_injected(trace):
    attention_calls = []
    router_calls = []
    weight_objects = {}

    def attention_hook(ctx, hidden, banks):
        attention_calls.append(
            (ctx.slot, ctx.layer, ctx.visit, ctx.caches, len(banks), ctx.indexer_ran)
        )
        weight_objects[ctx.slot] = ctx.weights
        assert ctx.weights is not None
        assert hidden.shape == (4, 64)
        assert all(bank.shape == (4, 64) for bank in banks)
        return torch.zeros_like(hidden)

    def router_hook(ctx, hidden, gate_weight):
        router_calls.append((ctx.slot, ctx.layer, ctx.visit))
        assert gate_weight.shape == (4, 64)
        rows = []
        for _token in range(hidden.shape[0]):
            first = ctx.visit % 4
            rows.append([first, (first + 1) % 4])
        return torch.tensor(rows, dtype=torch.long)

    hooked = tiny_reference.tiny_reference_forward(
        torch.tensor([0, 1, 2, 3]), attention=attention_hook, router=router_hook
    )
    assert len(attention_calls) == 19
    assert [call[0] for call in attention_calls] == list(range(19))
    assert attention_calls[11][2] == 1
    assert attention_calls[11][3] == (7, 11)
    assert attention_calls[11][4] == 2
    assert attention_calls[0][4] == 1
    assert [call[2] for call in attention_calls[:3]] == [0, 0, 0]
    # Same physical layer shares one weight object across visits.
    assert weight_objects[7] is weight_objects[11]
    assert weight_objects[10] is weight_objects[14]
    assert weight_objects[7] is not weight_objects[8]
    assert len(router_calls) == 16
    visit0_routers = [call for call in router_calls if call[2] == 0]
    visit1_routers = [call for call in router_calls if call[2] == 1]
    assert [call[0] for call in visit1_routers] == [11, 12, 13, 14]
    assert len(visit0_routers) == 12
    for slot_trace in hooked.slots:
        if slot_trace.expert_ids is not None:
            expected_first = slot_trace.visit % 4
            for row in slot_trace.expert_ids:
                assert row == (expected_first, (expected_first + 1) % 4)
    # Swapping visit expert-id streams is detected by trace validation.
    slots = list(hooked.slots)
    slot7 = slots[7]
    slot11 = slots[11]
    assert slot7.expert_ids != slot11.expert_ids
    slots[7] = dataclasses.replace(slot7, expert_ids=slot11.expert_ids)
    corrupted = dataclasses.replace(hooked, slots=tuple(slots))
    with pytest.raises(tiny_reference.TinyReferenceError):
        tiny_reference.validate_tiny_trace(corrupted)


def test_router_hook_expert_id_counterexamples():
    def bad_router(ids_value):
        def hook(ctx, hidden, gate_weight):
            del ctx, gate_weight
            return torch.full((hidden.shape[0], 2), ids_value, dtype=torch.long)

        return hook

    for bad_id in (4, 15):
        with pytest.raises(tiny_reference.TinyReferenceError, match=f"expert id {bad_id}"):
            tiny_reference.tiny_reference_forward(torch.tensor([0, 1]), router=bad_router(bad_id))

    def duplicate_router(ctx, hidden, gate_weight):
        del ctx, gate_weight
        return torch.full((hidden.shape[0], 2), 1, dtype=torch.long)

    with pytest.raises(tiny_reference.TinyReferenceError, match="duplicate"):
        tiny_reference.tiny_reference_forward(torch.tensor([0, 1]), router=duplicate_router)

    def wrong_shape_router(ctx, hidden, gate_weight):
        del ctx, hidden, gate_weight
        return torch.zeros((2, 1), dtype=torch.long)

    with pytest.raises(tiny_reference.TinyReferenceError, match="shape"):
        tiny_reference.tiny_reference_forward(torch.tensor([0, 1]), router=wrong_shape_router)

    def non_tensor_router(ctx, hidden, gate_weight):
        del ctx, hidden, gate_weight
        return [[0, 1]]

    with pytest.raises(tiny_reference.TinyReferenceError):
        tiny_reference.tiny_reference_forward(torch.tensor([0, 1]), router=non_tensor_router)


def test_trace_counterexamples_are_rejected(trace):
    # Swap visit0/visit1 expert ids on one slot (streams unchanged).
    slots = list(trace.slots)
    slots[7] = dataclasses.replace(slots[7], expert_ids=slots[11].expert_ids)
    with pytest.raises(tiny_reference.TinyReferenceError):
        tiny_reference.validate_tiny_trace(dataclasses.replace(trace, slots=tuple(slots)))
    # Swap whole routing streams across visits.
    swapped_streams = {
        0: trace.routing_streams[1],
        1: trace.routing_streams[0],
    }
    with pytest.raises(tiny_reference.TinyReferenceError):
        tiny_reference.validate_tiny_trace(
            dataclasses.replace(trace, routing_streams=swapped_streams)
        )
    # Missing visit1 routing stream.
    with pytest.raises(tiny_reference.TinyReferenceError):
        tiny_reference.validate_tiny_trace(
            dataclasses.replace(trace, routing_streams={0: trace.routing_streams[0]})
        )
    # Visit1 self index source / wrong first-visit source.
    slots = list(trace.slots)
    slots[11] = dataclasses.replace(slots[11], index_source_slot=11)
    with pytest.raises(tiny_reference.TinyReferenceError):
        tiny_reference.validate_tiny_trace(dataclasses.replace(trace, slots=tuple(slots)))
    # Coda entry must use slot 10 (first visit), never slot 14 (visit1).
    slots = list(trace.slots)
    slots[15] = dataclasses.replace(slots[15], index_source_slot=14)
    with pytest.raises(tiny_reference.TinyReferenceError):
        tiny_reference.validate_tiny_trace(dataclasses.replace(trace, slots=tuple(slots)))
    # Consumers must reuse the source selection.
    slots = list(trace.slots)
    selection = list(slots[11].topk_selection)
    selection[0] = (selection[0] + 1) % 4
    slots[11] = dataclasses.replace(slots[11], topk_selection=tuple(selection))
    with pytest.raises(tiny_reference.TinyReferenceError):
        tiny_reference.validate_tiny_trace(dataclasses.replace(trace, slots=tuple(slots)))
    # Missing gate / tampered cache / weight key / slot order.
    slots = list(trace.slots)
    slots[10] = dataclasses.replace(slots[10], gate=None)
    with pytest.raises(tiny_reference.TinyReferenceError):
        tiny_reference.validate_tiny_trace(dataclasses.replace(trace, slots=tuple(slots)))
    slots = list(trace.slots)
    slots[11] = dataclasses.replace(slots[11], cache_keys=(7,))
    with pytest.raises(tiny_reference.TinyReferenceError):
        tiny_reference.validate_tiny_trace(dataclasses.replace(trace, slots=tuple(slots)))
    slots = list(trace.slots)
    slots[11] = dataclasses.replace(slots[11], weight_key="layer.99")
    with pytest.raises(tiny_reference.TinyReferenceError):
        tiny_reference.validate_tiny_trace(dataclasses.replace(trace, slots=tuple(slots)))
    slots = list(trace.slots)
    slots[0], slots[1] = slots[1], slots[0]
    with pytest.raises(tiny_reference.TinyReferenceError):
        tiny_reference.validate_tiny_trace(dataclasses.replace(trace, slots=tuple(slots)))
    # Indexer must not rerun on visit1.
    slots = list(trace.slots)
    slots[14] = dataclasses.replace(slots[14], indexer_ran=True)
    with pytest.raises(tiny_reference.TinyReferenceError):
        tiny_reference.validate_tiny_trace(dataclasses.replace(trace, slots=tuple(slots)))
    # Tampered logits / output hash.
    bad_logits = trace.logits.clone()
    bad_logits[0, 0] += 1.0
    with pytest.raises(tiny_reference.TinyReferenceError):
        tiny_reference.validate_tiny_trace(dataclasses.replace(trace, logits=bad_logits))


def test_corrupted_config_fails_tiny_reference():
    bad1 = json.loads(json.dumps(CONFIG))
    bad1["text_config"]["indexer_types"][11] = "full"
    with pytest.raises((fixture.FixtureError, tiny_reference.TinyReferenceError)):
        tiny_reference.tiny_reference_forward(torch.tensor([0, 1]), config=bad1)
    bad2 = json.loads(json.dumps(CONFIG))
    bad2["text_config"]["indexer_types"][14] = "shared"
    with pytest.raises((fixture.FixtureError, tiny_reference.TinyReferenceError)):
        tiny_reference.tiny_reference_forward(torch.tensor([0, 1]), config=bad2)
    with pytest.raises((fixture.FixtureError, tiny_reference.TinyReferenceError)):
        tiny_reference.make_tiny_weights(bad1)


def test_sequence_inputs_validate_integer_ids_before_cast(trace):
    assert tiny_reference.tiny_traces_equal(
        trace, tiny_reference.tiny_reference_forward([0, 1, 2, 3])
    )
    assert tiny_reference.tiny_traces_equal(
        trace, tiny_reference.tiny_reference_forward((0, 1, 2, 3))
    )
    for bad in (
        [-0.5, 1.9],
        [True, False],
        [0.0, 1.0],
        [0, 128],
        [-1, 0],
        [],
        ["0", "1"],
        "0123",
        b"\x00\x01",
        5,
    ):
        with pytest.raises(tiny_reference.TinyReferenceError):
            tiny_reference.tiny_reference_forward(bad)


def test_routing_stream_rejects_fractional_and_boolean_ids(trace):
    visit, layer = 0, 3
    rows = trace.routing_streams[visit][layer]
    assert rows

    def corrupted_streams(row: tuple) -> dict:
        streams = {v: dict(entries) for v, entries in trace.routing_streams.items()}
        streams[visit][layer] = (row,) + tuple(rows[1:])
        return streams

    first = rows[0]
    for bad_row in (
        (first[0] + 0.5,) + first[1:],
        (True,) + first[1:],
        (4,) + first[1:],
        first[::-1] if len(set(first)) == len(first) else (first[0], first[0]),
    ):
        tampered = dataclasses.replace(trace, routing_streams=corrupted_streams(bad_row))
        with pytest.raises(tiny_reference.TinyReferenceError):
            tiny_reference.validate_tiny_trace(tampered)
    with pytest.raises(tiny_reference.TinyReferenceError):
        tiny_reference.validate_expert_ids([[0.5, 1]], 4)
    with pytest.raises(tiny_reference.TinyReferenceError):
        tiny_reference.validate_expert_ids([True, False], 4)
