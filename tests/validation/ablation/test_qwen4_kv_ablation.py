# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from rl_engine.validation.ablation.qwen4_kv import (
    E4M3_NAN_BYTE,
    SCALE_MAX,
    SCALE_MIN,
    fp8_roundtrip,
    kv_variants,
    nvfp4_dequantize,
    nvfp4_quantize,
    nvfp4_roundtrip,
    packed_rows,
    read_paged_rows,
    selected_gqa,
)

pytestmark = pytest.mark.unit


def test_one_sided_quantization_changes_only_the_selected_operand():
    # Non-2x FP8 scales and non-tie BF16 inputs detect swapped k_scale/v_scale:
    # 1.28125 / 0.25 = 5.125 -> 5.0 * 0.25 = 1.25 (swapped 0.375 -> 3.5 * 0.375 = 1.3125)
    # 2.5625 / 0.375 = 6.833... -> 7.0 * 0.375 = 2.625 (swapped 0.25 -> 10.0 * 0.25 = 2.5)
    key = torch.tensor([1.28125], dtype=torch.bfloat16)
    value = torch.tensor([2.5625], dtype=torch.bfloat16)
    modes = kv_variants(key, value, torch.zeros_like, k_scale=0.25, v_scale=0.375)
    assert modes["nvfp4_k"][1] is value
    assert modes["nvfp4_v"][0] is key
    assert modes["nvfp4_k"][0].item() == modes["nvfp4_v"][1].item() == 0
    assert modes["fp8_kv"][0].item() == 1.25
    assert modes["fp8_kv"][1].item() == 2.625


@pytest.mark.parametrize("scale", [0.0, -1.0, float("nan"), float("inf")])
def test_invalid_fp8_cache_scale_fails(scale):
    with pytest.raises(ValueError, match="positive and finite"):
        fp8_roundtrip(torch.zeros(1), scale)


def test_nvfp4_reference_preserves_signed_zero_ties_and_scale_clamps():
    # Group 0 has amax = 6.0 -> unit E4M3 scale (1.0), exercising exact E2M1 RNE midpoints.
    row = torch.zeros((3, 16), dtype=torch.float32)
    row[0, :8] = torch.tensor([-0.0, 0.25, -0.75, 1.25, 1.75, 2.5, 3.5, 6.0])
    row[1, 0] = 2.0**-20
    row[2, 0] = 6.0 * 1024.0
    codes, scales = nvfp4_quantize(row)
    restored = nvfp4_dequantize(codes, scales, out_dtype=torch.float32)
    assert (codes[0, 0].item() & 0x0F) == 0x08  # -0.0 preserves sign bit
    assert restored[0, :8].tolist() == [0.0, 0.0, -1.0, 1.0, 2.0, 2.0, 4.0, 6.0]
    # Python treats -0.0 == 0.0, so verify the dequantized sign bits explicitly.
    assert torch.signbit(restored[0, 0]).item() is True
    assert torch.signbit(restored[0, 1]).item() is False
    assert scales[1, 0].float().item() == SCALE_MIN
    assert scales[2, 0].float().item() == SCALE_MAX
    assert torch.equal(
        nvfp4_roundtrip(row.bfloat16()).view(torch.int16),
        nvfp4_dequantize(codes, scales).view(torch.int16),
    )

    # Non-contiguous FP32 input and non-contiguous uint8 scale slice from packed_rows.
    strided_fp32 = row.t().contiguous().t()
    assert not strided_fp32.is_contiguous()
    strided_codes, strided_scales = nvfp4_quantize(strided_fp32)
    assert torch.equal(strided_codes, codes)
    packed = packed_rows(codes, scales)
    sliced_scales = packed[..., -1:]
    assert not sliced_scales.is_contiguous()
    assert torch.equal(
        nvfp4_dequantize(packed[..., :-1], sliced_scales, out_dtype=torch.float32),
        restored,
    )

    non_finite = torch.zeros((1, 16), dtype=torch.bfloat16)
    non_finite[0, 3] = float("nan")
    _, bad_scales = nvfp4_quantize(non_finite)
    assert bad_scales.view(torch.uint8).item() == E4M3_NAN_BYTE


def test_selected_attention_preserves_gqa_head_mapping_and_masks_partial_blocks():
    query = torch.zeros((3, 4, 4), dtype=torch.bfloat16)
    key = torch.zeros((9, 2, 4), dtype=torch.bfloat16)
    value = torch.arange(key.numel()).view_as(key).bfloat16()
    selection = torch.tensor([[3, 0, 4, -1], [5, 6, -1, -1], [-1, -1, -1, -1]])
    output, lse = selected_gqa(query, key, value, selection)
    row0_per_kv_head = value[[3, 0, 4]].float().mean(dim=0)
    row1_per_kv_head = value[[5, 6]].float().mean(dim=0)
    expected_rows = torch.stack(
        (
            row0_per_kv_head.repeat_interleave(2, dim=0),
            row1_per_kv_head.repeat_interleave(2, dim=0),
        ),
        dim=0,
    )
    torch.testing.assert_close(output[:2], expected_rows)
    torch.testing.assert_close(lse[:2], torch.tensor([[3.0] * 4, [2.0] * 4]).log())
    assert torch.count_nonzero(output[2]) == 0
    assert torch.isneginf(lse[2]).all()

    # Non-zero Q/K check: KV head 0 peaks on token 0, KV head 1 peaks on token 1.
    routed_q = torch.ones((1, 4, 4), dtype=torch.bfloat16)
    routed_k = torch.zeros((2, 2, 4), dtype=torch.bfloat16)
    routed_k[0, 0] = 64.0
    routed_k[1, 1] = 64.0
    routed_v = torch.tensor(
        [[[10.0] * 4, [20.0] * 4], [[30.0] * 4, [40.0] * 4]], dtype=torch.bfloat16
    )
    routed_out, _ = selected_gqa(routed_q, routed_k, routed_v, torch.tensor([[0, 1]]))
    torch.testing.assert_close(routed_out[0, :2], routed_v[0, 0].float().expand(2, -1))
    torch.testing.assert_close(routed_out[0, 2:], routed_v[1, 1].float().expand(2, -1))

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
