# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Kimi-K3.1 vision geometry, placeholder expansion, positions and masks (item 59). CPU only.

Hand-computed cases derive from the public HF files: ``navit_resize_image`` (media_utils.py),
``tpool_patch_merger`` / ``PatchMergerMLPV2`` and
``_merge_input_ids_with_image_features`` (modeling_kimi_k3.py).
"""

from __future__ import annotations

import pytest
import torch

from rl_engine.contracts.operators.k31_vision_merge import (
    K31VisionMergeContract,
    K31VisionMergeError,
)
from rl_engine.ops.multimodal.k31_vision_merge import (
    dense_attention_mask,
    expand_placeholders,
    hf_merge_layout,
    pack_batch,
    packed_position_ids,
    soft_token_counts,
    varlen_layout,
)

C = K31VisionMergeContract()
P = C.placeholder_token_id
PAD = C.pad_token_id


# ----------------------------------------------------------------------------------- geometry
@pytest.mark.parametrize(
    "w,h,grid,tokens",
    [
        (224, 224, (1, 16, 16), 64),  # no resize, no pad
        (100, 50, (1, 4, 8), 8),  # pad 100->112, 50->56 (factor 28)
        (1, 1, (1, 2, 2), 1),  # pad up to one 28x28 block
        (29, 29, (1, 4, 4), 4),  # floor(29/28)^2 = 1 would be off by 3
        (28, 84, (1, 6, 2), 3),
        (4000, 3000, (1, 216, 286), 15444),  # scale 1; pad 4000->4004, 3000->3024
        (7168, 14, (1, 2, 512), 256),  # max one-side patch limit, pad h 14->28
        (8000, 8000, (1, 258, 258), 16641),  # s1 < 1: int(8000 * 0.44833..) = 3586 -> pad 3612
    ],
)
def test_grid_and_soft_token_count(w, h, grid, tokens):
    assert C.grid_thw(w, h) == grid
    assert C.soft_token_count(grid) == tokens == grid[1] // 2 * (grid[2] // 2)
    assert C.tokens_for_image(w, h) == tokens


def test_resize_truncation_not_rounding():
    cfg = C.resize_config(8000, 8000)
    assert cfg["new_width"] == cfg["new_height"] == 3586  # round() would give 3587
    assert cfg["pad_width"] == 26


def test_temporal_pooling_does_not_change_count():
    # tpool_patch_merger averages t frames: (h/2)*(w/2) rows for any t
    assert C.soft_token_count((4, 8, 8)) == C.soft_token_count((1, 8, 8)) == 16


@pytest.mark.parametrize("grid", [(0, 4, 4), (1, 3, 4), (1, 4, 0), (1, -2, 4)])
def test_bad_grids_fail_closed(grid):
    with pytest.raises(K31VisionMergeError):
        C.soft_token_count(grid)


def test_bad_sizes_fail_closed():
    with pytest.raises(K31VisionMergeError):
        C.grid_thw(0, 10)
    with pytest.raises(K31VisionMergeError):
        K31VisionMergeContract(hidden_size=7)


def test_fixed_output_tokens_overrides():
    assert K31VisionMergeContract(fixed_output_tokens=9).soft_token_count((1, 4, 4)) == 9


# --------------------------------------------------------------------------------- expansion
def test_expand_single_placeholder_hand_case():
    ids = torch.tensor([1, 2, P, 3])
    e = expand_placeholders(ids, [(1, 4, 8)])  # 8 soft tokens
    assert e.input_ids.tolist() == [1, 2] + [P] * 8 + [3]
    assert e.image_ids.tolist() == [-1, -1] + [0] * 8 + [-1]
    assert e.feature_idx.tolist() == [-1, -1] + list(range(8)) + [-1]
    assert e.num_features == 8


def test_expand_consecutive_images_and_offset():
    ids = torch.tensor([P, P, 7])
    e = expand_placeholders(ids, [(1, 2, 2), (1, 2, 4)], feature_offset=10)  # 1 and 2 tokens
    assert e.input_ids.tolist() == [P, P, P, 7]
    assert e.image_ids.tolist() == [0, 1, 1, -1]
    assert e.feature_idx.tolist() == [10, 11, 12, -1]


def test_expand_already_expanded_roundtrip():
    ids = torch.tensor([1, P, 2, P, 3])
    a = expand_placeholders(ids, [(1, 4, 4), (1, 2, 2)])
    b = expand_placeholders(a.input_ids, [(1, 4, 4), (1, 2, 2)], already_expanded=True)
    assert torch.equal(a.input_ids, b.input_ids)
    assert torch.equal(a.feature_idx, b.feature_idx) and torch.equal(a.image_ids, b.image_ids)


@pytest.mark.parametrize(
    "ids,grids,expanded",
    [
        ([1, P, 2], [], False),  # placeholder without image
        ([1, 2], [(1, 2, 2)], False),  # image without placeholder
        ([P, P], [(1, 2, 2)], False),
        ([P, P, P], [(1, 2, 4)], True),  # 3 slots for 2 soft tokens
        ([P, 1, P], [(1, 2, 4)], True),  # run not contiguous
    ],
)
def test_expand_fails_closed(ids, grids, expanded):
    with pytest.raises(K31VisionMergeError):
        expand_placeholders(torch.tensor(ids), grids, already_expanded=expanded)


def test_off_by_one_rounding_changes_the_expansion():
    right = soft_token_counts([C.grid_thw(100, 50)])[0]
    wrong = (100 // 28) * (50 // 28)
    assert (right, wrong) == (8, 3)


def test_pack_batch_global_feature_order_and_positions():
    reqs = [torch.tensor([5, P, 6]), torch.tensor([P, 9]), torch.tensor([4])]
    grids = [[(1, 2, 4)], [(1, 2, 2)], []]  # 2, 1 soft tokens
    b = pack_batch(reqs, grids)
    assert b.input_ids.tolist() == [5, P, P, 6, P, 9, 4]
    assert b.cu_seqlens.tolist() == [0, 4, 6, 7]
    assert b.feature_idx.tolist() == [-1, 0, 1, -1, 2, -1, -1]  # features in request order
    assert b.image_ids.tolist() == [-1, 0, 0, -1, 1, -1, -1]
    assert b.position_ids.tolist() == [0, 1, 2, 3, 0, 1, 0]  # sequential per request
    assert b.src_map.tolist() == [0, 7 + 0, 7 + 1, 3, 7 + 2, 5, 6]  # identity or T + feature
    assert b.num_features == 3 and b.num_images == 2


def test_position_rule_restart_is_a_distinct_control():
    b = pack_batch([torch.tensor([5, P, 6])], [[(1, 4, 4)]])  # 4 soft tokens
    assert b.position_ids.tolist() == [0, 1, 2, 3, 4, 5]
    r = packed_position_ids(b.cu_seqlens, b.image_ids, "restart_per_image")
    assert r.tolist() == [0, 0, 1, 2, 3, 5]
    with pytest.raises(K31VisionMergeError):
        packed_position_ids(b.cu_seqlens, b.image_ids, "bogus")


def test_varlen_layout_and_dense_mask():
    cu, seq, mx = varlen_layout([2, 3])
    assert cu.tolist() == [0, 2, 5] and seq.tolist() == [0, 0, 1, 1, 1] and mx == 3
    m = dense_attention_mask(cu)
    expect = torch.zeros(5, 5, dtype=torch.bool)
    expect[:2, :2] = torch.tril(torch.ones(2, 2, dtype=torch.bool))
    expect[2:, 2:] = torch.tril(torch.ones(3, 3, dtype=torch.bool))
    assert torch.equal(m, expect)  # no cross-request attention, soft tokens causal


# ------------------------------------------------------------------------- HF padded layout
def test_hf_layout_left_padding_hand_case():
    # modeling_kimi_k3.py l.958: no row ends with [PAD] -> left_padding; row 1 shifted by 1
    ids = torch.tensor([[PAD, 5, P, 6], [7, 8, 9, 10]])
    mask = torch.tensor([[0, 1, 1, 1], [1, 1, 1, 1]])
    lay = hf_merge_layout(ids, mask, [2])
    assert lay.left_padding and lay.max_embed_dim == 5 and lay.n_text == 8 and lay.n_features == 2
    # source rows: text row = b * S + s, features start at 8, -1 = zero (padding)
    assert lay.src_map.tolist() == [-1, 1, 8, 9, 3, -1, 4, 5, 6, 7]
    assert lay.attention_mask.tolist() == [[0, 1, 1, 1, 1], [0, 1, 1, 1, 1]]
    assert lay.position_ids.tolist() == [[1, 0, 1, 2, 3], [1, 0, 1, 2, 3]]


def test_hf_layout_labels_and_ignore_index():
    ids = torch.tensor([[5, P, 6]])
    mask = torch.ones(1, 3, dtype=torch.long)
    labels = torch.tensor([[11, 12, 13]])
    lay = hf_merge_layout(ids, mask, [2], labels)
    assert lay.labels.tolist() == [[11, -100, -100, 13]]  # soft tokens ignored
    assert lay.position_ids.tolist() == [[0, 1, 2, 3]]  # no restart, no pooling


def test_hf_layout_fails_closed_on_count_mismatch():
    ids = torch.tensor([[5, P, 6]])
    mask = torch.ones(1, 3, dtype=torch.long)
    with pytest.raises(K31VisionMergeError):
        hf_merge_layout(ids, mask, [1, 1])  # 1 placeholder, 2 image groups
    with pytest.raises(K31VisionMergeError):
        hf_merge_layout(torch.tensor([[5, 6]]), torch.ones(1, 2, dtype=torch.long), [3])


def test_hf_layout_matches_packed_layout_positions():
    ids = torch.tensor([[3, P, 4, P]])
    mask = torch.ones(1, 4, dtype=torch.long)
    lay = hf_merge_layout(ids, mask, [4, 1])
    b = pack_batch([ids[0]], [[(1, 4, 4), (1, 2, 2)]])
    assert lay.position_ids[0].to(torch.int32).tolist() == b.position_ids.tolist()
