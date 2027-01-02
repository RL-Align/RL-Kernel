# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""RFC #642 Task 21: GDN projection channel layouts (CPU, exact permutations)."""

from types import SimpleNamespace

import pytest
import torch

from rl_engine.ops.linear_attn import (
    GDNProjectionGeometry,
    flat_qkv_tp_index,
    flat_to_group_major_index,
    group_major_to_flat_index,
    reorder_qkv_channels,
    split_group_major_qkvz,
)

QWEN3_6 = GDNProjectionGeometry(16, 32, 128, 128)
GEOMETRIES = [QWEN3_6, GDNProjectionGeometry(2, 4, 3, 2), GDNProjectionGeometry(3, 3, 2, 5)]


def _group_major_by_loop(geom):
    """Independent construction: walk key heads and list their flat channel ids."""
    order = []
    for g in range(geom.num_k_heads):
        order += [g * geom.head_k_dim + i for i in range(geom.head_k_dim)]
        order += [geom.key_dim + g * geom.head_k_dim + i for i in range(geom.head_k_dim)]
        for r in range(geom.v_per_k):
            head = g * geom.v_per_k + r
            order += [2 * geom.key_dim + head * geom.head_v_dim + i for i in range(geom.head_v_dim)]
    return torch.tensor(order)


@pytest.mark.parametrize("geom", GEOMETRIES)
def test_group_major_matches_independent_walk_and_round_trips(geom):
    expected = _group_major_by_loop(geom)
    assert torch.equal(flat_to_group_major_index(geom), expected)
    assert torch.equal(
        flat_to_group_major_index(geom)[group_major_to_flat_index(geom)], torch.arange(geom.qkv_dim)
    )
    weight = torch.randn(geom.qkv_dim, 7, dtype=torch.bfloat16)
    gm = reorder_qkv_channels(weight, geom, src="flat", dst="group_major", dim=0)
    assert torch.equal(gm, weight[expected])
    assert torch.equal(reorder_qkv_channels(gm, geom, src="group_major", dst="flat", dim=0), weight)


def test_reorder_applies_to_any_axis_and_preserves_bits():
    geom = GDNProjectionGeometry(2, 4, 3, 2)
    state = torch.tensor([0.0, -0.0, float("nan"), 1e-40] * 7)[: geom.qkv_dim]
    state = state.repeat(5, 1).T.reshape(1, geom.qkv_dim, 5).contiguous()  # [blocks, C, W-1]
    moved = reorder_qkv_channels(state, geom, src="flat", dst="group_major", dim=1)
    back = reorder_qkv_channels(moved, geom, src="group_major", dst="flat", dim=1)
    assert torch.equal(back.view(torch.int32), state.view(torch.int32))


def test_qwen3_6_geometry_widths():
    assert (QWEN3_6.key_dim, QWEN3_6.value_dim, QWEN3_6.qkv_dim, QWEN3_6.v_per_k) == (
        2048,
        4096,
        8192,
        2,
    )
    cfg = {
        "text_config": {
            "linear_num_key_heads": 16,
            "linear_num_value_heads": 32,
            "linear_key_head_dim": 128,
            "linear_value_head_dim": 128,
        }
    }
    assert GDNProjectionGeometry.from_hf_config(cfg) == QWEN3_6
    # An unset nested section means the fields sit on the config itself.
    flat = {**cfg["text_config"], "text_config": None}
    assert GDNProjectionGeometry.from_hf_config(flat) == QWEN3_6
    assert GDNProjectionGeometry.from_hf_config(SimpleNamespace(**flat)) == QWEN3_6


@pytest.mark.parametrize("tp", [1, 2, 4, 8, 16])
def test_tp_shard_equals_flat_view_of_group_major_chunk(tp):
    geom = QWEN3_6
    local = geom.local(tp)
    gm = flat_to_group_major_index(geom)  # global flat ids in group-major order
    chunk = gm.numel() // tp
    for rank in range(tp):
        mine = gm[rank * chunk : (rank + 1) * chunk]
        local_flat = mine[group_major_to_flat_index(local)]
        assert torch.equal(flat_qkv_tp_index(geom, rank, tp), local_flat)
    owned = torch.cat([flat_qkv_tp_index(geom, r, tp) for r in range(tp)])
    assert torch.equal(owned.sort().values, torch.arange(geom.qkv_dim))


def test_qwen3_next_fused_qkvz_split():
    geom = GDNProjectionGeometry(2, 4, 3, 2)
    group = 2 * 3 + 2 * 2 * 2
    rows = torch.arange(geom.num_k_heads * group, dtype=torch.float32)
    qkv, z = split_group_major_qkvz(rows, geom)
    expected_qkv, expected_z = [], []
    for g in range(2):
        base = g * group
        expected_qkv.append(rows[base : base + 10])
        expected_z.append(rows[base + 10 : base + 14])
    gm = torch.cat(expected_qkv)
    assert torch.equal(qkv, reorder_qkv_channels(gm, geom, src="group_major", dst="flat", dim=0))
    assert torch.equal(z, torch.cat(expected_z))
    empty_qkv, empty_z = split_group_major_qkvz(rows.new_zeros(0, 28), geom, dim=1)
    assert empty_qkv.shape == (0, geom.qkv_dim) and empty_z.shape == (0, geom.value_dim)


@pytest.mark.parametrize(
    "args",
    [(0, 1, 1, 1), (2, 3, 1, 1), (1, 1, True, 1)],
)
def test_bad_geometry_rejected(args):
    with pytest.raises(ValueError):
        GDNProjectionGeometry(*args)


def test_bad_tp_and_axes_rejected():
    with pytest.raises(ValueError):
        QWEN3_6.local(3)
    with pytest.raises(ValueError):
        flat_qkv_tp_index(QWEN3_6, 4, 4)
    with pytest.raises(ValueError):
        reorder_qkv_channels(torch.zeros(5), QWEN3_6, src="flat", dst="group_major", dim=0)
    with pytest.raises(ValueError):
        reorder_qkv_channels(torch.zeros(8192), QWEN3_6, src="flat", dst="tiled", dim=0)
