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

    # Without padding.
    batch = pack_segments(
        [seg_pos, seg_neg],
        modality_mappings=[mm_pos, mm_neg],
        coords_mappings=[coords_pos, coords_neg],
    )
    assert batch.layout.num_segments == 2
    assert batch.layout.segment_names == ("positive", "negative")
    assert batch.layout.total_valid_tokens == 30
    assert batch.layout.pad_tokens == 0
    assert batch.layout.permutation.modality_counts == (12, 5, 13)
    assert batch.layout.permutation.modality_offsets == (0, 12, 17, 30)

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
        coords_mappings=[coords_pos, coords_neg],
    )
    assert padded.layout.pad_tokens == 10
    assert padded.tokens.shape[0] == 40
    assert torch.count_nonzero(padded.tokens[30:]).item() == 0
    p_pos, p_neg = unpack_segments(padded.tokens, padded.layout)
    assert _bit_equal(p_pos, seg_pos)
    assert _bit_equal(p_neg, seg_neg)
    assert padded.layout.valid_mask[:30].all().item()
    assert not padded.layout.valid_mask[30:].any().item()

    # Row 04 evidence records serialize cleanly with finite digests.
    records = layout_evidence_records(padded.layout)
    assert set(records) == {
        "packed_layout.cu_seqlens",
        "packed_layout.modality_mapping",
        "packed_layout.permute_mapping",
        "packed_layout.inv_permute_mapping",
    }
    assert records["packed_layout.cu_seqlens"].shape == (3,)
    assert records["packed_layout.modality_mapping"].shape == (30,)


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

    # Non-bijective inverse mapping.
    with pytest.raises(PackedLayoutError, match="inverse"):
        build_packed_layout(
            cu_ok,
            mm_ok,
            inv_permute_mapping=torch.tensor([0, 0, 2], dtype=torch.int64),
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


def test_live_row03_official_manifest_and_gather_indices() -> None:
    fixtures_env = os.environ.get("MAGI2_ROW03_FIXTURES_DIR")
    if not fixtures_env:
        pytest.skip("set MAGI2_ROW03_FIXTURES_DIR to run live row 03 layout check")

    root = Path(fixtures_env)
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    req17_dict = next(r for r in manifest["requests"] if int(r["seed"]) == 17)
    req17 = FixtureRequest.from_dict(req17_dict)

    gather = {
        "positive": torch.load(
            root / "requests/seed17/positive_gather_indices.pt",
            map_location="cpu",
            weights_only=True,
        )["tensors"]["indices"],
        "negative": torch.load(
            root / "requests/seed17/negative_gather_indices.pt",
            map_location="cpu",
            weights_only=True,
        )["tensors"]["indices"],
    }

    raw_mm = None
    raw_cu = None
    req_pt = root / "requests/seed17.pt"
    if req_pt.is_file():
        sealed = torch.load(req_pt, map_location="cpu", weights_only=True)["tensors"]
        raw_mm = sealed["modality_mapping"]
        raw_cu = sealed["cu_seqlens"]

    layout = validate_official_fixture_request(
        req17,
        modality_mapping=raw_mm,
        cu_seqlens=raw_cu,
        gather_indices=gather,
    )
    assert layout.cu_seqlens.tolist() == [0, 57613, 115636]
    assert layout.permutation.modality_counts == (114688, 500, 448)
