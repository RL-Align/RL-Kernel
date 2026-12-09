# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from rl_engine.validation.ablation.qwen4_kv import (
    fp8_roundtrip,
    kv_variants,
    packed_rows,
    read_paged_rows,
    selected_gqa,
)

pytestmark = pytest.mark.unit


def test_one_sided_quantization_changes_only_the_selected_operand():
    key = torch.tensor([1.0625], dtype=torch.bfloat16)
    value = torch.tensor([2.125], dtype=torch.bfloat16)
    modes = kv_variants(key, value, torch.zeros_like, k_scale=0.25, v_scale=0.5)
    assert modes["nvfp4_k"][1] is value
    assert modes["nvfp4_v"][0] is key
    assert modes["nvfp4_k"][0].item() == modes["nvfp4_v"][1].item() == 0
    assert modes["fp8_kv"][0].item() == 1
    assert modes["fp8_kv"][1].item() == 2


@pytest.mark.parametrize("scale", [0.0, -1.0, float("nan"), float("inf")])
def test_invalid_fp8_cache_scale_fails(scale):
    with pytest.raises(ValueError, match="positive and finite"):
        fp8_roundtrip(torch.zeros(1), scale)


def test_selected_attention_preserves_gqa_head_mapping_and_masks_partial_blocks():
    query = torch.zeros((3, 4, 4), dtype=torch.bfloat16)
    key = torch.zeros((9, 2, 4), dtype=torch.bfloat16)
    value = torch.arange(key.numel()).view_as(key).bfloat16()
    selection = torch.tensor([[3, 0, 4, -1], [5, 6, -1, -1], [-1, -1, -1, -1]])
    output, lse = selected_gqa(query, key, value, selection)
    expected = torch.stack((value[[3, 0, 4]].float().mean(0), value[[5, 6]].float().mean(0)))
    torch.testing.assert_close(output[:2], expected.repeat_interleave(2, dim=1))
    torch.testing.assert_close(lse[:2], torch.tensor([[3.0] * 4, [2.0] * 4]).log())
    assert torch.count_nonzero(output[2]) == 0
    assert torch.isneginf(lse[2]).all()

    empty_kv = key[:0]
    empty_out, empty_lse = selected_gqa(query[:1], empty_kv, empty_kv, selection[2:])
    assert torch.count_nonzero(empty_out) == 0
    assert torch.isneginf(empty_lse).all()
    with pytest.raises(IndexError, match="empty KV cache"):
        selected_gqa(query[:1], empty_kv, empty_kv, selection[:1])
    with pytest.raises(ValueError, match="key and value shapes"):
        selected_gqa(query, key, value[:1], selection)


def test_page_comparison_flattening_and_raw_fp8_scale_bytes():
    # A non-contiguous K view of a page with K and V inline in each cache row.
    backing = torch.full((3, 4, 2, 6), 255, dtype=torch.uint8)
    cache = backing[..., :3]
    codes = torch.tensor([[[0x08, 0x29], [1, 2]], [[3, 4], [5, 6]]], dtype=torch.uint8)
    scale_bytes = torch.tensor([[[0x7F], [0x38]], [[0x01], [0x08]]], dtype=torch.uint8)
    rows = packed_rows(codes, scale_bytes.view(torch.float8_e4m3fn))
    slots = torch.tensor([4, 3])
    cache[slots // 4, slots % 4] = rows
    assert torch.equal(read_paged_rows(cache, slots.flip(0)), rows.flip(0))
    assert torch.equal(rows[..., -1:], scale_bytes)
    assert torch.all(backing[..., 3:] == 255)
    with pytest.raises(ValueError, match="nonnegative"):
        read_paged_rows(cache, torch.tensor([4, -1]))
    with pytest.raises(ValueError, match="uint8"):
        packed_rows(codes.int(), scale_bytes.view(torch.float8_e4m3fn))
