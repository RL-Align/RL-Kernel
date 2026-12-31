# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""RFC #954 row 17: Qwen3.8 GDN projection row layout and TP index vectors."""

import pytest
import torch

from rl_engine.contracts.operators.gdn import (
    GDNContract,
    GDNProjectionLayout,
    GDNProjectionRowLayout,
)

QWEN38 = GDNContract(16, 48, 128, 128, scale=128**-0.5)
QWEN38_ROWS = {
    "in_proj_qkv": 10240,
    "in_proj_z": 6144,
    "in_proj_b": 48,
    "in_proj_a": 48,
}


def _layout():
    return GDNProjectionLayout(QWEN38, "flat_qkv")


def _bits(tensor):
    return tensor.contiguous().view(torch.int16)


def _bf16_bit_pattern(rows, cols):
    # Keep arbitrary BF16 bit patterns, including NaNs and signed zeros, so an
    # equality check cannot hide a copy through arithmetic or a cast.
    pattern = (torch.arange(rows * cols, dtype=torch.int32) * 37 % 65536) - 32768
    return pattern.to(torch.int16).view(torch.bfloat16).reshape(rows, cols)


def test_qwen38_projection_widths_and_declared_layout():
    layout = _layout()
    assert layout.layout is GDNProjectionRowLayout.FLAT_QKV
    assert layout.key_width == 2048
    assert layout.value_width == 6144
    assert layout.qkv_width == 10240
    assert layout.weight_rows == QWEN38_ROWS
    layout.validate_weight_rows(QWEN38_ROWS)
    assert GDNProjectionLayout(QWEN38, GDNProjectionRowLayout.FLAT_QKV) == layout


@pytest.mark.parametrize("layout", ["", "flat", "group_major", "flat_qkvz", "tiled", None, 0, 1])
def test_undeclared_layouts_are_rejected(layout):
    with pytest.raises(ValueError, match="undeclared GDN projection layout"):
        GDNProjectionLayout(QWEN38, layout)


def test_layout_must_be_declared_explicitly_and_use_a_contract():
    with pytest.raises(TypeError):
        GDNProjectionLayout(QWEN38)
    with pytest.raises(ValueError, match="contract must be a GDNContract"):
        GDNProjectionLayout("flat_qkv", "flat_qkv")


@pytest.mark.parametrize(
    "rows,message",
    [
        ({k: v for k, v in QWEN38_ROWS.items() if k != "in_proj_a"}, "names mismatch"),
        ({**QWEN38_ROWS, "in_proj_extra": 1}, "names mismatch"),
        ({**QWEN38_ROWS, "in_proj_qkv": 10240 - 128}, "in_proj_qkv"),
        ({**QWEN38_ROWS, "in_proj_z": 6144 + 128}, "in_proj_z"),
        ({**QWEN38_ROWS, "in_proj_b": 48 - 1}, "in_proj_b"),
        ({**QWEN38_ROWS, "in_proj_a": True}, "in_proj_a"),
        ({**QWEN38_ROWS, "in_proj_a": 48.0}, "in_proj_a"),
        ({**QWEN38_ROWS, "in_proj_a": None}, "in_proj_a"),
        (torch.zeros(48, 48), "must be a mapping"),
    ],
)
def test_weight_row_validation_rejects_missing_extra_and_mis_sized_rows(rows, message):
    with pytest.raises(ValueError, match=message):
        _layout().validate_weight_rows(rows)


@pytest.mark.parametrize("tp_size", [1, 2, 4, 8, 16])
def test_tp_index_partitions_every_projection_and_preserves_gqa_groups(tp_size):
    layout = _layout()
    local_k = 16 // tp_size
    local_v = 48 // tp_size
    seen = {name: [] for name in ("q", "k", "v", "qkv", "z", "b", "a")}
    for rank in range(tp_size):
        index = layout.tp_index(rank, tp_size)
        for tensor in (index.q, index.k, index.v, index.qkv, index.z, index.b, index.a):
            assert tensor.ndim == 1 and tensor.dtype == torch.int64
        assert torch.equal(
            index.q,
            torch.arange(
                rank * local_k * 128,
                (rank + 1) * local_k * 128,
                dtype=torch.int64,
            ),
        )
        assert torch.equal(
            index.k,
            torch.arange(
                2048 + rank * local_k * 128,
                2048 + (rank + 1) * local_k * 128,
                dtype=torch.int64,
            ),
        )
        assert torch.equal(
            index.v,
            torch.arange(
                4096 + rank * local_v * 128,
                4096 + (rank + 1) * local_v * 128,
                dtype=torch.int64,
            ),
        )
        assert torch.equal(index.qkv, torch.cat((index.q, index.k, index.v)))
        assert torch.equal(
            index.z,
            torch.arange(
                rank * local_v * 128,
                (rank + 1) * local_v * 128,
                dtype=torch.int64,
            ),
        )
        assert torch.equal(
            index.b,
            torch.arange(rank * local_v, (rank + 1) * local_v, dtype=torch.int64),
        )
        assert torch.equal(index.a, index.b)

        q_heads = index.q.reshape(local_k, 128)
        v_heads = index.v.reshape(local_v, 128)
        for local_v_head in range(local_v):
            local_k_head = local_v_head // (48 // 16)
            global_k_head = rank * local_k + local_k_head
            assert q_heads[local_k_head, 0] == global_k_head * 128
            assert v_heads[local_v_head, 0] == 4096 + (rank * local_v + local_v_head) * 128
        for name in seen:
            seen[name].append(getattr(index, name))

    expected_ranges = {
        "q": (0, 2048),
        "k": (2048, 4096),
        "v": (4096, 10240),
        "qkv": (0, 10240),
        "z": (0, 6144),
        "b": (0, 48),
        "a": (0, 48),
    }
    for name, chunks in seen.items():
        combined = torch.cat(chunks)
        assert combined.unique().numel() == combined.numel()
        start, end = expected_ranges[name]
        assert torch.equal(
            combined.sort().values,
            torch.arange(start, end, dtype=torch.int64),
        )


@pytest.mark.parametrize("name", ["in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a"])
def test_projection_weight_rows_round_trip_bit_exactly(name):
    layout = _layout()
    width = QWEN38_ROWS[name]
    weight = _bf16_bit_pattern(width, 4)
    tp_size = 4
    shards = [
        weight.index_select(0, getattr(layout.tp_index(rank, tp_size), _index_name(name)))
        for rank in range(tp_size)
    ]
    rebuilt = torch.empty_like(weight)
    for rank, shard in enumerate(shards):
        index = getattr(layout.tp_index(rank, tp_size), _index_name(name))
        rebuilt.index_copy_(0, index, shard)
    assert torch.equal(_bits(rebuilt), _bits(weight))

    if name == "in_proj_qkv":
        q = torch.cat([shard[:512] for shard in shards], dim=0)
        k = torch.cat([shard[512:1024] for shard in shards], dim=0)
        v = torch.cat([shard[1024:] for shard in shards], dim=0)
        assert torch.equal(_bits(torch.cat((q, k, v), dim=0)), _bits(weight))


def _index_name(weight_name):
    return {
        "in_proj_qkv": "qkv",
        "in_proj_z": "z",
        "in_proj_b": "b",
        "in_proj_a": "a",
    }[weight_name]


def test_tp_channel_map_matches_local_contract_and_round_trips_activations():
    layout = _layout()
    tp_size, rank = 4, 1
    index = layout.tp_index(rank, tp_size)
    local_contract = GDNContract(16 // tp_size, 48 // tp_size, 128, 128, scale=128**-0.5)
    activation = _bf16_bit_pattern(5, 10240)
    local = activation.index_select(1, index.qkv)
    assert local.shape == (5, local_contract.qkv_width)
    local_contract.validate(
        local,
        torch.zeros(5, 12, dtype=torch.bfloat16),
        torch.zeros(5, 12, dtype=torch.bfloat16),
        torch.zeros(12),
        torch.zeros(12),
        torch.zeros(1, 12, 128, 128),
        torch.tensor([0]),
        torch.tensor([0, 5]),
    )
    rebuilt = torch.empty_like(activation)
    for tp_rank in range(tp_size):
        rank_index = layout.tp_index(tp_rank, tp_size)
        rebuilt.index_copy_(
            1,
            rank_index.qkv,
            activation.index_select(1, rank_index.qkv),
        )
    assert torch.equal(_bits(rebuilt), _bits(activation))


@pytest.mark.parametrize("tp_size", [0, -1, True, 1.5, 3, 5, 48])
def test_tp_index_rejects_undeclared_or_non_divisible_tp_sizes(tp_size):
    with pytest.raises(ValueError, match="tp_size|evenly split"):
        _layout().tp_index(0, tp_size)


@pytest.mark.parametrize("tp_rank", [-1, 4, True, 1.0])
def test_tp_index_rejects_invalid_ranks(tp_rank):
    with pytest.raises(ValueError, match="tp_rank"):
        _layout().tp_index(tp_rank, 4)
