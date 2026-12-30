# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""CPU checks of the text-chain contract, independent of pending operator PRs."""

from dataclasses import dataclass, replace
from functools import partial
from types import SimpleNamespace

import pytest
import torch

from rl_engine.validation.models.qwen4_ws1_forward_chain import (
    compare_forward_chains,
    forward_boundaries,
    record_activation,
)

# Isolate chain behavior from the staged schema. The integration test uses
# QW4-02's real validator on serialized traces.
compare = partial(
    compare_forward_chains, api=SimpleNamespace(assert_strict_provenance=lambda t: None)
)


# Only the fields the chain reads. QW4-02 owns serialization and hash framing.
@dataclass(frozen=True)
class Header:
    weight_hash: str = "weights"
    checkpoint_revision: str = "revision"
    requested_backend: str = "cpu"
    actual_backend: str = "cpu"
    fallback_state: bool = False
    kernel_schedule_id: str = "eager"
    topology: str = "fsdp"
    ple_placement: str = "device"
    split_policy: str = "fixed"
    quant_scale_rounding_id: str = "per16"
    gdn_state_dtype: str = "float32"
    qsa_indexer_dtype: str = "bfloat16"


@dataclass(frozen=True)
class VersionedHeader(Header):
    # The earlier QW4-02 schema lacks these fields.
    num_layers: int = 4
    weight_version: int = 1


@dataclass(frozen=True)
class Row:
    layer_id: int
    layer_type: str
    sublayer: str
    tensor_role: str = "output"
    hc_stream: int | None = None
    tensor_hash: str = "value"
    weight_hash: str = "weights"
    requested_backend: str = "cpu"
    actual_backend: str = "cpu"
    fallback_used: bool = False
    kernel_id: str = "original"
    schedule_id: str = "eager"
    accumulation_dtype: str = "float32"
    split_policy: str = "fixed"
    gdn_state_hash: str | None = None
    ple_conv_state_hash: str | None = None
    route_replay_hash: str | None = None
    kv_fp4_scale_hash: str | None = None
    qsa_selected_block_hash: str | None = None

    @property
    def key(self):
        return self.layer_id, self.layer_type, self.sublayer, self.hc_stream, self.tensor_role


def trace(depth=4):
    rows = [Row(0, "embedding", "token_embedding")]
    for i in range(depth):
        if i == 1:
            rows.append(Row(2, "ple", "ple_conv", ple_conv_state_hash="history"))
        kind = "qsa" if i % 4 == 3 else "gdn"
        rows.extend(
            [
                Row(i, kind, "hc_combine"),
                Row(i, kind, f"{kind}_out_proj"),
                Row(i, kind, "hc_combine"),
                Row(i, kind, "moe_combine"),
            ]
        )
    rows.append(Row(depth - 1, "output", "lm_head"))
    return SimpleNamespace(header=Header(), records=tuple(rows))


@pytest.mark.parametrize("depth", [4, 40])
def test_change_hidden_by_final_logits(depth):
    a, b = trace(depth), trace(depth)
    assert compare(a, b, depth=depth) is None
    assert len(a.records) == 4 * depth + 3
    rows = list(b.records)
    rows[2] = replace(rows[2], tensor_hash="changed")
    rows[-2] = replace(rows[-2], tensor_hash="changed")
    b.records = tuple(rows)
    assert a.records[-1] == b.records[-1]
    diff = compare(a, b, depth=depth)
    assert (diff.category, diff.index, diff.key) == ("tensor", 2, rows[2].key)
    rows[2] = a.records[2]
    b.records = tuple(rows)
    diff = compare(a, b, depth=depth)
    assert diff.key[:3] == (depth - 1, "qsa", "moe_combine")


def test_both_hc_calls_count_even_when_their_keys_are_identical():
    a, b = trace(), trace()
    assert a.records[1].key == a.records[3].key
    rows = list(b.records)
    rows[3] = replace(rows[3], tensor_hash="changed")
    b.records = tuple(rows)
    assert compare(a, b, depth=4).index == 3


@pytest.mark.parametrize("depth", [0, 3, 5, 39, 40.0])
def test_depth_is_explicit(depth):
    with pytest.raises(ValueError, match="4-layer"):
        forward_boundaries(depth)


def test_identical_short_traces_cannot_certify_full_depth():
    diff = compare(trace(), trace(), depth=40)
    assert diff.category == "interface"
    assert diff.expected == (4, "gdn", "hc_combine")


@pytest.mark.parametrize("depth,wrong_layer", [(4, 39), (40, 3)])
def test_terminal_output_must_match_requested_depth(depth, wrong_layer):
    a = trace(depth)
    a.records = (*a.records[:-1], replace(a.records[-1], layer_id=wrong_layer))
    diff = compare(a, a, depth=depth)
    assert diff.category == "interface"
    assert diff.expected == (depth - 1, "output", "lm_head")


@pytest.mark.parametrize("index", [0, 1, 2, 3, 4, 5, 15, 18])
def test_shared_gap_is_detected(index):
    a = trace()
    a.records = a.records[:index] + a.records[index + 1 :]
    diff = compare(a, a, depth=4)
    assert (diff.category, diff.index) == ("interface", index)


def test_config_id_does_not_move_ple_into_the_third_layer():
    a = trace()
    rows = list(a.records)
    rows.insert(9, rows.pop(5))
    a.records = tuple(rows)
    diff = compare(a, a, depth=4)
    assert diff.expected == (2, "ple", "ple_conv")
    assert diff.actual == (1, "gdn", "hc_combine")


@pytest.mark.parametrize(
    "index,changes,category",
    [
        (2, {"tensor_role": "new_layout"}, "interface"),
        (2, {"weight_hash": "wrong"}, "provenance"),
        (2, {"accumulation_dtype": "bfloat16"}, "provenance"),
        (5, {"ple_conv_state_hash": "stale"}, "state"),
        (5, {"ple_conv_state_hash": None}, "interface"),
        (15, {"tensor_hash": "changed"}, "tensor"),
    ],
)
def test_change_classification(index, changes, category):
    a, b = trace(), trace()
    rows = list(b.records)
    rows[index] = replace(rows[index], **changes)
    b.records = tuple(rows)
    diff = compare(a, b, depth=4)
    assert (diff.category, diff.index) == (category, index)


@pytest.mark.parametrize("depth", [4, 40])
def test_deployment_annotations_do_not_hide_a_difference_in_the_second_hc(depth):
    a, b = trace(depth), trace(depth)
    b.header = replace(
        b.header,
        requested_backend="rollout",
        actual_backend="rollout",
        topology="tp",
        ple_placement="streamed",
        kernel_schedule_id="chunked",
        split_policy="partitioned",
    )
    b.records = tuple(
        replace(
            row,
            requested_backend="rollout",
            actual_backend="rollout",
            kernel_id="other",
            schedule_id="chunked",
            split_policy="partitioned",
        )
        for row in b.records
    )
    assert compare(a, b, depth=depth) is None
    changed = replace(b.records[3], tensor_hash="different")
    b.records = (*b.records[:3], changed, *b.records[4:])
    diff = compare(a, b, depth=depth)
    assert (diff.category, diff.index, diff.key) == ("tensor", 3, a.records[1].key)


@pytest.mark.parametrize(
    "field,value",
    [
        ("weight_hash", "other"),
        ("quant_scale_rounding_id", "other"),
        ("gdn_state_dtype", "bfloat16"),
        ("qsa_indexer_dtype", "fp8"),
        ("weight_version", 2),
    ],
)
def test_profile_and_version_precede_tensor_comparison(field, value):
    a, b = trace(), trace()
    a.header = VersionedHeader()
    b.header = replace(a.header, **{field: value})
    b.records = (replace(b.records[0], tensor_hash="different"), *b.records[1:])
    diff = compare(a, b, depth=4)
    assert (diff.category, diff.field, diff.index) == ("provenance", field, None)


def test_mixed_header_revisions_cannot_silently_drop_version():
    old, new = trace(), trace()
    new.header = VersionedHeader()
    for a, b in ((old, new), (new, old)):
        with pytest.raises(ValueError, match="schema"):
            compare(a, b, depth=4)


@pytest.mark.parametrize("depth,declared", [(4, 40), (40, 4), (4, 4.0)])
def test_same_wrong_depth_on_both_sides_is_invalid(depth, declared):
    a = trace(depth)
    a.header = VersionedHeader(num_layers=declared)
    with pytest.raises(ValueError, match="num_layers"):
        compare(a, a, depth=depth)


def test_new_kernel_name_does_not_mask_a_later_state_change():
    a, b = trace(), trace()
    b.header = replace(b.header, kernel_schedule_id="updated")
    scan = Row(0, "gdn", "gdn_scan", gdn_state_hash="state")
    a.records = (*a.records[:2], scan, *a.records[2:])
    b.records = (
        b.records[0],
        replace(b.records[1], kernel_id="new"),
        replace(scan, gdn_state_hash="other"),
        *b.records[2:],
    )
    diff = compare(a, b, depth=4)
    assert (diff.category, diff.field, diff.index) == ("state", "gdn_state_hash", 2)


def test_different_checkpoint_is_not_activation_drift():
    a, b = trace(), trace()
    b.header = replace(b.header, checkpoint_revision="another")
    diff = compare(a, b, depth=4)
    assert (diff.category, diff.field, diff.index) == ("provenance", "checkpoint_revision", None)


@pytest.mark.parametrize("role", ["input", "input_ids"])
def test_different_prompt_is_not_operator_drift(role):
    a, b = trace(), trace()
    ids = replace(a.records[0], tensor_role=role)
    a.records = (ids, *a.records)
    b.records = (replace(ids, tensor_hash="other_tokens"), *b.records)
    diff = compare(a, b, depth=4)
    assert (diff.category, diff.index, diff.key) == ("input", 0, ids.key)


@pytest.mark.parametrize("side", ["reference", "candidate", "both"])
def test_strict_policy_precedes_drift_even_for_identical_traces(side):
    a, b = trace(), trace()
    b.header = replace(b.header, weight_hash="different")
    rejected = a if side == "reference" else b
    if side == "both":
        a = b

    def validate(observation):
        if observation is rejected:
            raise ValueError("upstream policy violation")

    api = SimpleNamespace(assert_strict_provenance=validate)
    with pytest.raises(ValueError, match="upstream policy violation"):
        compare_forward_chains(a, b, depth=4, api=api)


def test_snapshot_uses_provider_hash_and_the_physical_ple_position():
    api = SimpleNamespace(
        hash_tensor=lambda t: t.view(torch.uint8).numpy().tobytes().hex(),
        OperatorTraceRecord=Row,
    )
    x = torch.tensor([1.0], dtype=torch.bfloat16)

    def observe(index):
        return record_activation(
            api,
            x,
            layer_index=index,
            layer_type="ple",
            sublayer="ple_conv",
            ple_conv_state_hash="history",
        )

    first = observe(1)
    assert first.layer_id == 2
    x.zero_()
    assert first.tensor_hash != observe(1).tensor_hash
    with pytest.raises(ValueError, match="unexpected PLE"):
        observe(2)
    x.fill_(float("nan"))
    with pytest.raises(ValueError, match="non-finite"):
        observe(1)


def test_extra_inputs_are_compared_but_cannot_stand_in_for_outputs():
    a, b = trace(), trace()
    head_input = replace(a.records[-1], tensor_role="input")
    a.records = (*a.records[:-1], head_input)
    assert compare(a, a, depth=4).category == "interface"
    a.records += (b.records[-1],)
    assert compare(a, a, depth=4) is None
    b.records = (*b.records[:-1], replace(head_input, tensor_hash="changed"), b.records[-1])
    diff = compare(a, b, depth=4)
    assert (diff.category, diff.key) == ("tensor", head_input.key)


def test_late_truncation_does_not_hide_an_earlier_drift():
    a, b = trace(), trace()
    b.records = (*b.records[:2], replace(b.records[2], tensor_hash="changed"), *b.records[3:-1])
    diff = compare(a, b, depth=4)
    assert (diff.index, diff.category) == (2, "tensor")


@pytest.mark.parametrize(
    "stage,field",
    [
        ("qsa_kv_fp4", "kv_fp4_scale_hash"),
        ("qsa_block_select", "qsa_selected_block_hash"),
        ("moe_router", "route_replay_hash"),
    ],
)
def test_detailed_state_drift(stage, field):
    a, b = trace(), trace()
    i = 17 if stage == "moe_router" else 15
    left = Row(3, "qsa", stage, **{field: "before"})
    right = replace(left, **{field: "after"})
    a.records = (*a.records[:i], left, *a.records[i:])
    b.records = (*b.records[:i], right, *b.records[i:])
    diff = compare(a, b, depth=4)
    assert (diff.category, diff.field, diff.index) == ("state", field, i)


@pytest.mark.parametrize("depth", [4, 40])
@pytest.mark.parametrize("ple_id", [1, 2])
def test_ple_coordinates_follow_the_provider_even_for_identical_traces(depth, ple_id):
    def validate(index, kind, op, stream):
        assert (kind, op, stream) == ("ple", "ple_conv", None)
        if index != ple_id:
            raise ValueError("wrong PLE coordinate")

    api = SimpleNamespace(
        validate_layer_site=validate,
        LayerType=SimpleNamespace(PLE="ple"),
        OpName=SimpleNamespace(PLE_CONV="ple_conv"),
        assert_strict_provenance=lambda t: None,
        hash_tensor=lambda t: "value",
        OperatorTraceRecord=Row,
    )
    expected = (ple_id, "ple", "ple_conv")
    assert forward_boundaries(depth, api=api)[5] == expected
    row = record_activation(
        api,
        torch.ones(1),
        layer_index=1,
        layer_type="ple",
        sublayer="ple_conv",
        ple_conv_state_hash="history",
    )
    assert row.key[:3] == expected
    sample = trace(depth)
    sample.records = (*sample.records[:5], row, *sample.records[6:])
    assert compare_forward_chains(sample, sample, depth=depth, api=api) is None
    wrong = replace(row, layer_id=3 - ple_id)
    sample.records = (*sample.records[:5], wrong, *sample.records[6:])
    gap = compare_forward_chains(sample, sample, depth=depth, api=api)
    assert (gap.category, gap.index, gap.expected) == ("interface", 5, expected)
