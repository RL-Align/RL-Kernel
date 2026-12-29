# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Tests for MAGI-2 Preview packed-layout contract and inverse mapping (RFC #1114 row 06)."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
import torch

from rl_engine.models.magi2.official_fixtures import FixtureRequest
from rl_engine.models.magi2.packed_layout import (
    Modality,
    PackedLayoutError,
    branch_permuted_positions,
    build_official_t2va_layout,
    build_packed_layout,
    compute_modality_permutation,
    dispatch_modality_mapping,
    extract_branch_tensor,
    layout_evidence_records,
    pack_segments,
    permute_tokens,
    unpack_segments,
    unpermute_tokens,
    validate_official_fixture_request,
    validate_zero_padding,
)


def _bit_equal(a: torch.Tensor, b: torch.Tensor) -> bool:
    if a.shape != b.shape or a.dtype != b.dtype:
        return False
    if a.element_size() == 2:
        return bool(torch.equal(a.contiguous().view(torch.int16), b.contiguous().view(torch.int16)))
    if a.element_size() == 4:
        return bool(torch.equal(a.contiguous().view(torch.int32), b.contiguous().view(torch.int32)))
    return bool(torch.equal(a, b))


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_unequal_cfg_segments_round_trip_and_padding_isolation(device: str) -> None:
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("needs CUDA")

    gen = torch.Generator(device="cpu").manual_seed(601)
    seg_pos = torch.randn((11, 8), generator=gen, dtype=torch.bfloat16).to(device)
    seg_neg = torch.randn((19, 8), generator=gen, dtype=torch.bfloat16).to(device)
    mm_pos = torch.tensor(
        [Modality.VIDEO] * 5 + [Modality.AUDIO] * 2 + [Modality.TEXT] * 2 + [Modality.TIME] * 2,
        device=device,
        dtype=torch.int32,
    )
    mm_neg = torch.tensor(
        [Modality.VIDEO] * 7 + [Modality.AUDIO] * 3 + [Modality.TEXT] * 6 + [Modality.TIME] * 3,
        device=device,
        dtype=torch.int32,
    )
    coords_pos = torch.randn((11, 9), generator=gen, dtype=torch.float32).to(device)
    coords_neg = torch.randn((19, 9), generator=gen, dtype=torch.float32).to(device)
    time_pos = torch.arange(11, device=device, dtype=torch.int64) + 1
    time_neg = torch.arange(19, device=device, dtype=torch.int64) + 101

    # Without padding.
    batch = pack_segments(
        [seg_pos, seg_neg],
        modality_mappings=[mm_pos, mm_neg],
        coords_mappings=[coords_pos, coords_neg],
        time_token_sequences=[time_pos, time_neg],
    )
    assert batch.layout.num_segments == 2
    assert batch.layout.segment_names == ("segment_0", "segment_1")
    assert batch.layout.cu_seqlens.dtype == torch.int32
    assert batch.layout.modality_mapping.dtype == torch.int32
    assert batch.layout.total_valid_tokens == 30
    assert batch.layout.pad_tokens == 0
    assert batch.layout.permutation.modality_counts == (12, 5, 13)
    assert batch.layout.permutation.modality_offsets == (0, 12, 17, 30)
    assert batch.coords_mapping is not None
    assert _bit_equal(batch.coords_mapping, torch.cat([coords_pos, coords_neg], dim=0))
    assert batch.time_token_sequence is not None
    assert _bit_equal(batch.time_token_sequence, torch.cat([time_pos, time_neg], dim=0))

    got_pos, got_neg = unpack_segments(batch.tokens, batch.layout)
    assert _bit_equal(got_pos, seg_pos)
    assert _bit_equal(got_neg, seg_neg)

    # Permute -> unpermute exact bit-for-bit round-trip (TIME folded into TEXT stably).
    valid_tokens = batch.tokens[: batch.layout.total_valid_tokens]
    permuted = permute_tokens(valid_tokens, batch.layout.permutation)
    restored = unpermute_tokens(permuted, batch.layout.permutation)
    assert _bit_equal(restored, valid_tokens)

    # Branch extraction matches orig and perm orders identically.
    assert _bit_equal(extract_branch_tensor(valid_tokens, batch.layout, 0, order="orig"), seg_pos)
    assert _bit_equal(extract_branch_tensor(permuted, batch.layout, 0, order="perm"), seg_pos)
    assert _bit_equal(
        extract_branch_tensor(permuted.transpose(0, 1), batch.layout, 1, order="perm_axis1"),
        seg_neg.transpose(0, 1),
    )

    # With right-padding: padding rows remain zero and never leak into unpacked output.
    padded = pack_segments(
        [seg_pos, seg_neg],
        modality_mappings=[mm_pos, mm_neg],
        pad_to=40,
        segment_names=("positive", "negative"),
        coords_mappings=[coords_pos, coords_neg],
        time_token_sequences=[time_pos, time_neg],
    )
    assert padded.layout.segment_names == ("positive", "negative")
    assert padded.layout.pad_tokens == 10
    assert padded.tokens.shape[0] == 40
    assert torch.count_nonzero(padded.tokens[30:]).item() == 0
    assert padded.coords_mapping is not None
    assert _bit_equal(padded.coords_mapping[:30], torch.cat([coords_pos, coords_neg], dim=0))
    assert torch.count_nonzero(padded.coords_mapping[30:]).item() == 0
    assert padded.time_token_sequence is not None
    assert _bit_equal(padded.time_token_sequence[:30], torch.cat([time_pos, time_neg], dim=0))
    assert torch.count_nonzero(padded.time_token_sequence[30:]).item() == 0
    p_pos, p_neg = unpack_segments(padded.tokens, padded.layout)
    assert _bit_equal(p_pos, seg_pos)
    assert _bit_equal(p_neg, seg_neg)
    assert padded.layout.valid_mask[:30].all().item()
    assert not padded.layout.valid_mask[30:].any().item()

    # Nonzero and NaN padding rows are rejected by default.
    bad_ones = padded.tokens.clone()
    bad_ones[35] = 1.0
    with pytest.raises(PackedLayoutError, match="padding"):
        validate_zero_padding(bad_ones, padded.layout)
    with pytest.raises(PackedLayoutError, match="padding"):
        unpack_segments(bad_ones, padded.layout)
    ok_pos, ok_neg = unpack_segments(bad_ones, padded.layout, check_padding=False)
    assert _bit_equal(ok_pos, seg_pos) and _bit_equal(ok_neg, seg_neg)

    bad_nan = padded.tokens.float().clone()
    bad_nan[32, 0] = float("nan")
    with pytest.raises(PackedLayoutError, match="padding"):
        unpack_segments(bad_nan, padded.layout)

    # Row 04 evidence records serialize cleanly with int32 official dtypes.
    records = layout_evidence_records(padded.layout)
    assert set(records) == {
        "packed_layout.cu_seqlens",
        "packed_layout.modality_mapping",
        "packed_layout.permute_mapping",
        "packed_layout.inv_permute_mapping",
    }
    assert records["packed_layout.cu_seqlens"].shape == (3,)
    assert records["packed_layout.cu_seqlens"].dtype == "int32"
    assert records["packed_layout.modality_mapping"].shape == (30,)
    assert records["packed_layout.modality_mapping"].dtype == "int32"


def test_moving_sample_preserves_canonical_output_bitwise() -> None:
    gen = torch.Generator(device="cpu").manual_seed(602)
    sample_a = torch.randn((13, 16), generator=gen, dtype=torch.bfloat16)
    mm_a = torch.tensor(
        [Modality.TEXT, Modality.VIDEO, Modality.TIME, Modality.AUDIO] * 3 + [Modality.VIDEO],
        dtype=torch.int32,
    )
    sample_b1 = torch.randn((7, 16), generator=gen, dtype=torch.bfloat16)
    mm_b1 = torch.tensor([Modality.VIDEO] * 4 + [Modality.TEXT] * 3, dtype=torch.int32)
    sample_b2 = torch.randn((23, 16), generator=gen, dtype=torch.bfloat16)
    mm_b2 = torch.tensor(
        [Modality.AUDIO] * 9 + [Modality.VIDEO] * 10 + [Modality.TIME] * 4, dtype=torch.int32
    )

    packed_first = pack_segments([sample_a, sample_b1], modality_mappings=[mm_a, mm_b1])
    packed_moved = pack_segments(
        [sample_b2, sample_a],
        modality_mappings=[mm_b2, mm_a],
        pad_to=48,
        segment_names=("other", "target"),
    )

    perm_first = permute_tokens(packed_first.tokens, packed_first.layout.permutation)
    perm_moved = permute_tokens(
        packed_moved.tokens[: packed_moved.layout.total_valid_tokens],
        packed_moved.layout.permutation,
    )

    out_first = extract_branch_tensor(perm_first, packed_first.layout, 0, order="perm")
    out_moved = extract_branch_tensor(perm_moved, packed_moved.layout, 1, order="perm")
    assert _bit_equal(out_first, sample_a)
    assert _bit_equal(out_moved, sample_a)


def test_negative_cases_reject_inconsistent_offsets_tags_padding_and_inverse() -> None:
    mm_ok = torch.tensor([Modality.VIDEO, Modality.AUDIO, Modality.TEXT], dtype=torch.int32)
    cu_ok = torch.tensor([0, 2, 3], dtype=torch.int32)

    # Non-zero start offset.
    with pytest.raises(PackedLayoutError, match="start at 0"):
        build_packed_layout(torch.tensor([1, 2, 3], dtype=torch.int32), mm_ok)

    # Decreasing offsets.
    with pytest.raises(PackedLayoutError, match="non-decreasing"):
        build_packed_layout(torch.tensor([0, 3, 2], dtype=torch.int32), mm_ok)

    # Offset exceeds total_tokens / modality_mapping.
    with pytest.raises(PackedLayoutError, match="total_tokens"):
        build_packed_layout(torch.tensor([0, 2, 4], dtype=torch.int32), mm_ok, total_tokens=3)

    # Invalid modality tags (-1 and 4).
    with pytest.raises(PackedLayoutError, match="invalid tag"):
        build_packed_layout(cu_ok, torch.tensor([-1, 0, 1], dtype=torch.int32))
    with pytest.raises(PackedLayoutError, match="invalid tag"):
        build_packed_layout(cu_ok, torch.tensor([0, 1, 4], dtype=torch.int32))

    # Mismatched modality_mapping length.
    with pytest.raises(PackedLayoutError, match="length"):
        build_packed_layout(cu_ok, torch.tensor([0, 1], dtype=torch.int32))

    # Bad padding tag when pad_modality_id enforced.
    with pytest.raises(PackedLayoutError, match="pad_modality_id"):
        build_packed_layout(
            cu_ok,
            torch.tensor([0, 1, 2, 0], dtype=torch.int32),
            total_tokens=4,
            pad_modality_id=3,
        )

    # Offset ending before modality_mapping length is rejected when total_tokens is omitted,
    # and allowed only when total_tokens is passed explicitly.
    with pytest.raises(PackedLayoutError, match="total_tokens is omitted"):
        build_packed_layout(torch.tensor([0, 2], dtype=torch.int32), mm_ok)
    padded_ok = build_packed_layout(torch.tensor([0, 2], dtype=torch.int32), mm_ok, total_tokens=3)
    assert padded_ok.total_valid_tokens == 2 and padded_ok.pad_tokens == 1

    # Non-bijective inverse mapping.
    with pytest.raises(PackedLayoutError, match="inverse"):
        build_packed_layout(
            cu_ok,
            mm_ok,
            inv_permute_mapping=torch.tensor([0, 0, 2], dtype=torch.int64),
        )

    # Valid bijective inverse for a *different* row ordering must still be rejected.
    mm_unsorted = torch.tensor([Modality.TEXT, Modality.VIDEO, Modality.AUDIO], dtype=torch.int32)
    with pytest.raises(PackedLayoutError, match="not the inverse of permute_mapping"):
        build_packed_layout(
            cu_ok,
            mm_unsorted,
            inv_permute_mapping=torch.tensor([0, 1, 2], dtype=torch.int64),
        )

    # Too-small pad_to and mismatched segment modality lengths.
    x = torch.zeros((2, 4), dtype=torch.float32)
    with pytest.raises(PackedLayoutError, match="smaller"):
        pack_segments([x, x], modality_mappings=[mm_ok[:2], mm_ok[:2]], pad_to=3)
    with pytest.raises(PackedLayoutError, match="length"):
        pack_segments([x], modality_mappings=[mm_ok[:3]])
    with pytest.raises(PackedLayoutError, match="coords_mappings"):
        pack_segments(
            [x],
            modality_mappings=[mm_ok[:2]],
            coords_mappings=[torch.zeros((3, 9), dtype=torch.float32)],
        )

    # Empty segments are supported cleanly.
    empty = torch.zeros((0, 4), dtype=torch.float32)
    empty_mm = torch.zeros((0,), dtype=torch.int32)
    b_empty = pack_segments([empty, x], modality_mappings=[empty_mm, mm_ok[:2]])
    g0, g1 = unpack_segments(b_empty.tokens, b_empty.layout)
    assert g0.shape == (0, 4) and _bit_equal(g1, x)
    assert dispatch_modality_mapping(torch.tensor([3, 2, 1, 0], dtype=torch.int32)).tolist() == [
        2,
        2,
        1,
        0,
    ]


def test_matches_captured_row03_official_t2va_layout_seed17_and_seed42() -> None:
    """Matches exact RFC #1114 row 03 captured shapes, counts, and contiguous gather runs."""
    # Pinned from luoyueyuguang/RL-Kernel-magi2-row03-official-fixtures @ 1b863543:
    # video_noise [1, 48, 32, 32, 56] -> 57,344; audio_noise [1, 250, 64] -> 250;
    # seed17 positive_text=19, negative_text=429 -> [0, 57613, 115636].
    layout17 = build_official_t2va_layout(
        video_tokens=32 * 32 * 56,
        audio_tokens=250,
        text_tokens_by_branch=(19, 429),
    )
    assert layout17.cu_seqlens.tolist() == [0, 57613, 115636]
    assert layout17.permutation.modality_counts == (114688, 500, 448)

    pos_idx = branch_permuted_positions(layout17, 0)
    neg_idx = branch_permuted_positions(layout17, 1)
    assert pos_idx.shape == (57613,)
    assert neg_idx.shape == (58023,)
    expected_pos = torch.cat(
        [
            torch.arange(0, 57344, dtype=torch.int64),
            torch.arange(114688, 114938, dtype=torch.int64),
            torch.arange(115188, 115207, dtype=torch.int64),
        ]
    )
    expected_neg = torch.cat(
        [
            torch.arange(57344, 114688, dtype=torch.int64),
            torch.arange(114938, 115188, dtype=torch.int64),
            torch.arange(115207, 115636, dtype=torch.int64),
        ]
    )
    assert torch.equal(pos_idx, expected_pos)
    assert torch.equal(neg_idx, expected_neg)

    # Held-out seed42: positive_text=18, negative_text=429 -> [0, 57612, 115635].
    layout42 = build_official_t2va_layout(
        video_tokens=32 * 32 * 56,
        audio_tokens=250,
        text_tokens_by_branch=(18, 429),
    )
    assert layout42.cu_seqlens.tolist() == [0, 57612, 115635]
    assert layout42.permutation.modality_counts == (114688, 500, 447)

    # Verify permute_mapping and inv_permute_mapping remain exact inverses.
    perm_check = compute_modality_permutation(layout17.modality_mapping)
    assert torch.equal(perm_check.inv_permute_mapping, layout17.permutation.inv_permute_mapping)


def test_validate_official_fixture_request_rejects_corrupt_digests_and_gather() -> None:
    from dataclasses import replace

    from rl_engine.models.magi2.evidence import TensorRecord
    from rl_engine.models.magi2.official_fixtures import TensorRef

    layout = build_official_t2va_layout(
        video_tokens=2, audio_tokens=1, text_tokens_by_branch=(1, 2)
    )
    records = layout_evidence_records(layout)

    def _ref(name: str, tensor: torch.Tensor, rec: TensorRecord | None = None) -> TensorRef:
        record = (
            replace(rec, key=name)
            if rec is not None
            else TensorRecord.from_tensor(tensor, key=name, modality="shared")
        )
        return TensorRef(name=name, artifact="requests/seed99.pt", subtensor=name, record=record)

    sealed = {
        "positive_text": _ref("positive_text", torch.zeros((1, 1, 1), dtype=torch.bfloat16)),
        "negative_text": _ref("negative_text", torch.zeros((1, 2, 1), dtype=torch.bfloat16)),
        "video_noise": _ref("video_noise", torch.zeros((1, 1, 1, 1, 2), dtype=torch.bfloat16)),
        "audio_noise": _ref("audio_noise", torch.zeros((1, 1, 1), dtype=torch.bfloat16)),
        "token_sequence": _ref("token_sequence", torch.zeros((9, 1), dtype=torch.bfloat16)),
        "coords_mapping": _ref("coords_mapping", torch.zeros((9, 9), dtype=torch.float32)),
        "time_token_sequence": _ref("time_token_sequence", torch.zeros((9,), dtype=torch.int64)),
        "cu_seqlens": _ref("cu_seqlens", layout.cu_seqlens, records["packed_layout.cu_seqlens"]),
        "modality_mapping": _ref(
            "modality_mapping", layout.modality_mapping, records["packed_layout.modality_mapping"]
        ),
    }
    good_req = FixtureRequest(
        seed=99,
        role="calibration",
        prompt="p",
        negative_prompt="n",
        timestep=0.5,
        packed_metadata={
            "branches": ["positive", "negative"],
            "video_latent_shape": [1, 1, 1, 1, 2],
            "audio_latent_shape": [1, 1, 1],
        },
        sealed_tensors=sealed,
    )
    good_gather = {
        "positive": branch_permuted_positions(layout, 0),
        "negative": branch_permuted_positions(layout, 1),
    }
    validate_official_fixture_request(
        good_req,
        modality_mapping=layout.modality_mapping,
        cu_seqlens=layout.cu_seqlens,
        gather_indices=good_gather,
    )

    # Corrupted gather index must fail.
    bad_gather = {"positive": good_gather["positive"].clone(), "negative": good_gather["negative"]}
    bad_gather["positive"][0] = bad_gather["positive"][0] + 1
    with pytest.raises(PackedLayoutError, match="gather indices"):
        validate_official_fixture_request(good_req, gather_indices=bad_gather)

    # Corrupted cu_seqlens must fail.
    bad_cu = torch.tensor([0, 3, 9], dtype=torch.int32)
    with pytest.raises(PackedLayoutError, match="cu_seqlens"):
        validate_official_fixture_request(
            good_req, modality_mapping=layout.modality_mapping, cu_seqlens=bad_cu
        )

    # Mismatched cu_seqlens manifest SHA-256 digest must fail even with matching shapes.
    bad_cu_sealed = dict(sealed)
    bad_cu_sealed["cu_seqlens"] = _ref(
        "cu_seqlens",
        layout.cu_seqlens,
        replace(records["packed_layout.cu_seqlens"], sha256="f" * 64),
    )
    bad_cu_req = replace(good_req, sealed_tensors=bad_cu_sealed)
    with pytest.raises(PackedLayoutError, match="cu_seqlens SHA-256 mismatch"):
        validate_official_fixture_request(bad_cu_req)

    # Mismatched modality_mapping manifest SHA-256 digest must fail even with matching shapes.
    bad_sealed = dict(sealed)
    bad_sealed["modality_mapping"] = _ref(
        "modality_mapping",
        layout.modality_mapping,
        replace(records["packed_layout.modality_mapping"], sha256="0" * 64),
    )
    bad_req = replace(good_req, sealed_tensors=bad_sealed)
    with pytest.raises(PackedLayoutError, match="modality_mapping SHA-256 mismatch"):
        validate_official_fixture_request(bad_req)


def test_neutral_default_segment_names_for_two_unrelated_segments() -> None:
    cu = torch.tensor([0, 3, 5], dtype=torch.int32)
    mm = torch.tensor(
        [Modality.VIDEO, Modality.TEXT, Modality.AUDIO, Modality.TEXT, Modality.TIME],
        dtype=torch.int32,
    )
    layout = build_packed_layout(cu, mm)
    assert layout.segment_names == ("segment_0", "segment_1")
    assert layout.segment_names != ("positive", "negative")
    assert "positive" not in layout.segment_names
    assert "negative" not in layout.segment_names

    s0 = torch.randn((3, 4), dtype=torch.float32)
    s1 = torch.randn((2, 4), dtype=torch.float32)
    packed = pack_segments([s0, s1], modality_mappings=[mm[:3], mm[3:]])
    assert packed.layout.segment_names == ("segment_0", "segment_1")

    explicit = build_packed_layout(cu, mm, segment_names=("sample_a", "sample_b"))
    assert explicit.segment_names == ("sample_a", "sample_b")

    official_two = build_official_t2va_layout(
        video_tokens=1, audio_tokens=1, text_tokens_by_branch=(1, 1)
    )
    assert official_two.segment_names == ("positive", "negative")

    official_three = build_official_t2va_layout(
        video_tokens=1, audio_tokens=1, text_tokens_by_branch=(1, 1, 1)
    )
    assert official_three.segment_names == ("segment_0", "segment_1", "segment_2")


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("pad_to", [None, 0, 5])
def test_all_empty_backward_contract(device: str, pad_to: int | None) -> None:
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("needs CUDA")

    # Multiple empty segments (and optional right-padding) remain autograd-connected.
    s0 = torch.empty((0, 4), device=device, dtype=torch.float32, requires_grad=True)
    s1 = torch.empty((0, 4), device=device, dtype=torch.float32, requires_grad=True)
    c0 = torch.empty((0, 3), device=device, dtype=torch.float32, requires_grad=True)
    c1 = torch.empty((0, 3), device=device, dtype=torch.float32, requires_grad=True)
    mm_empty = torch.empty((0,), device=device, dtype=torch.int32)

    batch = pack_segments(
        [s0, s1],
        modality_mappings=[mm_empty, mm_empty],
        pad_to=pad_to,
        coords_mappings=[c0, c1],
    )
    expected_rows = 0 if pad_to is None else pad_to
    assert batch.tokens.shape == (expected_rows, 4)
    assert batch.tokens.requires_grad
    assert batch.coords_mapping is not None
    assert batch.coords_mapping.shape == (expected_rows, 3)
    assert batch.coords_mapping.requires_grad
    if expected_rows > 0:
        assert torch.count_nonzero(batch.tokens).item() == 0
        assert torch.count_nonzero(batch.coords_mapping).item() == 0

    # Forward unpack + empty permute/unpermute round-trip remain connected.
    unpacked = unpack_segments(batch.tokens, batch.layout)
    assert all(u.shape == (0, 4) and u.requires_grad for u in unpacked)
    valid = batch.tokens[: batch.layout.total_valid_tokens]
    restored = unpermute_tokens(
        permute_tokens(valid, batch.layout.permutation),
        batch.layout.permutation,
    )
    assert restored.shape == (0, 4)
    assert restored.requires_grad

    grad_out = torch.randn_like(batch.tokens)
    grad_coords = torch.randn_like(batch.coords_mapping)
    g0, g1, gc0, gc1 = torch.autograd.grad(
        (batch.tokens, batch.coords_mapping),
        (s0, s1, c0, c1),
        grad_outputs=(grad_out, grad_coords),
    )
    assert g0.shape == (0, 4) and g1.shape == (0, 4)
    assert gc0.shape == (0, 3) and gc1.shape == (0, 3)

    # Single empty segment via .sum().backward() also yields a matching zero-shape grad.
    solo = torch.empty((0, 4), device=device, dtype=torch.float32, requires_grad=True)
    solo_batch = pack_segments([solo], modality_mappings=[mm_empty], pad_to=pad_to)
    solo_batch.tokens.sum().backward()
    assert solo.grad is not None and solo.grad.shape == (0, 4)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("pad_to", [None, 12])
def test_mixed_empty_segments_and_strided_inputs_backward(device: str, pad_to: int | None) -> None:
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("needs CUDA")

    gen = torch.Generator(device="cpu").manual_seed(607)
    # Build strided (non-contiguous) leaf-derived segments along both dim 0 and dim 1.
    raw_a = torch.randn((8, 12), generator=gen, dtype=torch.float32).to(device).requires_grad_(True)
    raw_b = torch.randn((6, 12), generator=gen, dtype=torch.float32).to(device).requires_grad_(True)
    seg_a = raw_a[::2, ::2]  # (4, 6), non-contiguous
    seg_b = raw_b.transpose(0, 1)[::6, :6]  # (2, 6), transposed + strided
    assert not seg_a.is_contiguous()
    assert not seg_b.is_contiguous()

    empty_head = torch.empty((0, 6), device=device, dtype=torch.float32, requires_grad=True)
    empty_mid = torch.empty((0, 6), device=device, dtype=torch.float32, requires_grad=True)
    empty_tail = torch.empty((0, 6), device=device, dtype=torch.float32, requires_grad=True)

    mm_empty = torch.empty((0,), device=device, dtype=torch.int32)
    mm_a = torch.tensor(
        [Modality.TEXT, Modality.VIDEO, Modality.TIME, Modality.AUDIO],
        device=device,
        dtype=torch.int32,
    )
    mm_b = torch.tensor([Modality.AUDIO, Modality.VIDEO], device=device, dtype=torch.int32)

    batch = pack_segments(
        [empty_head, seg_a, empty_mid, seg_b, empty_tail],
        modality_mappings=[mm_empty, mm_a, mm_empty, mm_b, mm_empty],
        pad_to=pad_to,
    )
    assert batch.tokens.is_contiguous()

    # Exact forward round-trip through permute -> unpermute -> unpack.
    valid = batch.tokens[: batch.layout.total_valid_tokens]
    permuted = permute_tokens(valid, batch.layout.permutation)
    restored = unpermute_tokens(permuted, batch.layout.permutation)
    assert _bit_equal(restored, valid)
    u0, u1, u2, u3, u4 = unpack_segments(batch.tokens, batch.layout)
    assert u0.shape == (0, 6) and u2.shape == (0, 6) and u4.shape == (0, 6)
    assert _bit_equal(u1, seg_a)
    assert _bit_equal(u3, seg_b)

    # Exact backward check through pack -> permute -> unpermute -> unpack (with padding tail).
    grad_seg_a = torch.randn((4, 6), generator=gen, dtype=torch.float32).to(device)
    grad_seg_b = torch.randn((2, 6), generator=gen, dtype=torch.float32).to(device)
    grad_pad = torch.randn((batch.layout.pad_tokens, 6), generator=gen, dtype=torch.float32).to(
        device
    )

    repacked_valid = unpermute_tokens(
        permute_tokens(batch.tokens[: batch.layout.total_valid_tokens], batch.layout.permutation),
        batch.layout.permutation,
    )
    full_out = (
        repacked_valid
        if batch.layout.pad_tokens == 0
        else torch.cat([repacked_valid, batch.tokens[batch.layout.total_valid_tokens :]], dim=0)
    )
    upstream = (
        torch.cat([grad_seg_a, grad_seg_b], dim=0)
        if batch.layout.pad_tokens == 0
        else torch.cat([grad_seg_a, grad_seg_b, grad_pad], dim=0)
    )
    grads = torch.autograd.grad(
        full_out,
        (empty_head, seg_a, empty_mid, seg_b, empty_tail),
        grad_outputs=upstream,
        retain_graph=True,
    )
    g_head, g_a, g_mid, g_b, g_tail = grads
    assert g_head.shape == (0, 6)
    assert g_mid.shape == (0, 6)
    assert g_tail.shape == (0, 6)
    assert torch.equal(g_a, grad_seg_a)
    assert torch.equal(g_b, grad_seg_b)

    # Also check exact backward through unpack_segments (including check_padding=True).
    unpacked_grad_check = unpack_segments(full_out, batch.layout)
    u_grads = torch.autograd.grad(
        unpacked_grad_check,
        (empty_head, seg_a, empty_mid, seg_b, empty_tail),
        grad_outputs=(
            torch.empty((0, 6), device=device, dtype=torch.float32),
            grad_seg_a,
            torch.empty((0, 6), device=device, dtype=torch.float32),
            grad_seg_b,
            torch.empty((0, 6), device=device, dtype=torch.float32),
        ),
        retain_graph=True,
    )
    assert u_grads[0].shape == (0, 6)
    assert u_grads[2].shape == (0, 6)
    assert u_grads[4].shape == (0, 6)
    assert torch.equal(u_grads[1], grad_seg_a)
    assert torch.equal(u_grads[3], grad_seg_b)

    # Also verify gradients propagate correctly back into the underlying strided leaf storages.
    loss = (full_out * upstream).sum()
    loss.backward()
    assert raw_a.grad is not None and raw_b.grad is not None
    expected_raw_a = torch.zeros_like(raw_a)
    expected_raw_a[::2, ::2] = grad_seg_a
    expected_raw_b = torch.zeros_like(raw_b)
    expected_raw_b.transpose(0, 1)[::6, :6] = grad_seg_b
    assert torch.equal(raw_a.grad, expected_raw_a)
    assert torch.equal(raw_b.grad, expected_raw_b)


def test_cumulative_int32_length_limits() -> None:
    int32_max = int(torch.iinfo(torch.int32).max)
    empty_mm = torch.empty((0,), dtype=torch.int32)

    # cu_seqlens overflow via int64 input.
    with pytest.raises(PackedLayoutError, match="int32"):
        build_packed_layout(torch.tensor([0, int32_max + 1], dtype=torch.int64), empty_mm)

    # total_tokens overflow.
    with pytest.raises(PackedLayoutError, match="int32"):
        build_packed_layout(
            torch.tensor([0, 0], dtype=torch.int32), empty_mm, total_tokens=int32_max + 1
        )

    # pad_to overflow in pack_segments.
    with pytest.raises(PackedLayoutError, match="int32"):
        pack_segments(
            [torch.empty((0, 4), dtype=torch.float32)],
            modality_mappings=[empty_mm],
            pad_to=int32_max + 1,
        )

    # Cumulative segment length overflow in pack_segments (zero-memory expanded views).
    half_plus = (int32_max // 2) + 1
    big_seg = torch.zeros((1, 4), dtype=torch.float32).expand(half_plus, 4)
    big_mm = torch.zeros((1,), dtype=torch.int32).expand(half_plus)
    with pytest.raises(PackedLayoutError, match="cumulative packed token count.*int32"):
        pack_segments([big_seg, big_seg], modality_mappings=[big_mm, big_mm])

    # Official T2VA layout cumulative overflow (caught before allocating modality tags).
    with pytest.raises(PackedLayoutError, match="cumulative official T2VA token count.*int32"):
        build_official_t2va_layout(
            video_tokens=int32_max, audio_tokens=1, text_tokens_by_branch=(0,)
        )
    with pytest.raises(PackedLayoutError, match="cumulative official T2VA token count.*int32"):
        build_official_t2va_layout(
            video_tokens=half_plus, audio_tokens=0, text_tokens_by_branch=(0, 0)
        )
    with pytest.raises(PackedLayoutError, match="cumulative official T2VA token count.*int32"):
        build_official_t2va_layout(
            video_tokens=4, audio_tokens=2, text_tokens_by_branch=(half_plus, half_plus)
        )


def test_live_row03_official_manifest_and_gather_indices() -> None:
    fixtures_env = os.environ.get("MAGI2_ROW03_FIXTURES_DIR")
    if not fixtures_env:
        pytest.skip("set MAGI2_ROW03_FIXTURES_DIR to run live row 03 layout check")

    root = Path(fixtures_env)
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    requests = manifest["requests"]
    assert len(requests) >= 1

    for req_dict in requests:
        req = FixtureRequest.from_dict(req_dict)
        seed = int(req.seed)
        pos_path = root / f"requests/seed{seed}/positive_gather_indices.pt"
        neg_path = root / f"requests/seed{seed}/negative_gather_indices.pt"
        gather = None
        if pos_path.is_file() and neg_path.is_file():
            gather = {
                "positive": torch.load(pos_path, map_location="cpu", weights_only=True)["tensors"][
                    "indices"
                ],
                "negative": torch.load(neg_path, map_location="cpu", weights_only=True)["tensors"][
                    "indices"
                ],
            }

        req_pt = root / f"requests/seed{seed}.pt"
        raw_mm = None
        raw_cu = None
        if req_pt.is_file():
            sealed = torch.load(req_pt, map_location="cpu", weights_only=True)["tensors"]
            raw_mm = sealed["modality_mapping"]
            raw_cu = sealed["cu_seqlens"]

        layout = validate_official_fixture_request(
            req,
            modality_mapping=raw_mm,
            cu_seqlens=raw_cu,
            gather_indices=gather,
        )
        assert layout.cu_seqlens.dtype == torch.int32
        assert layout.modality_mapping.dtype == torch.int32
