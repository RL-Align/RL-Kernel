# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Tests for MAGI-2 Preview modality positions and RoPE phases (RFC #1114 row 07)."""

from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from rl_engine.models.magi2.evidence import tensor_digest
from rl_engine.models.magi2.modality_positions_rope import (
    BranchPositionSpec,
    ModalityPositionsError,
    RefImagePositionSpec,
    build_modality_positions,
    build_modality_positions_and_rope,
    build_position_tables_482b,
    build_rope_phase_inputs,
    elementwise_fourier_embed,
    get_coords,
    permute_position_tensors,
    validate_positions_against_layout,
)

# Published row 03 request metadata (rev 1b863543) and captured tensor digests.
_VIDEO_GRID = (32, 32, 56)
_AUDIO_LEN = 250
_ROW03_REQUESTS = {
    17: {
        "positive_text_len": 19,
        "negative_text_len": 429,
        "coords": "78b8c33b5f3fca04c25acfd6d2cc5f73d6fd606c8b0f1cf84002ad226aff1f94",
        "modality": "14fd309275c145777da679aa496ad31ce2038e7cd57326543f7b1aa1222310f7",
        "cu_seqlens": "b0f3184ec1cfc943801b6ae8a4c1b62adc8dbb45a9412372c2effb586fe480ae",
        "cu": [0, 57613, 115636],
    },
    18: {
        "positive_text_len": 19,
        "negative_text_len": 429,
        "coords": "78b8c33b5f3fca04c25acfd6d2cc5f73d6fd606c8b0f1cf84002ad226aff1f94",
        "modality": "14fd309275c145777da679aa496ad31ce2038e7cd57326543f7b1aa1222310f7",
        "cu_seqlens": "b0f3184ec1cfc943801b6ae8a4c1b62adc8dbb45a9412372c2effb586fe480ae",
        "cu": [0, 57613, 115636],
    },
    19: {
        "positive_text_len": 19,
        "negative_text_len": 429,
        "coords": "78b8c33b5f3fca04c25acfd6d2cc5f73d6fd606c8b0f1cf84002ad226aff1f94",
        "modality": "14fd309275c145777da679aa496ad31ce2038e7cd57326543f7b1aa1222310f7",
        "cu_seqlens": "b0f3184ec1cfc943801b6ae8a4c1b62adc8dbb45a9412372c2effb586fe480ae",
        "cu": [0, 57613, 115636],
    },
    42: {
        "positive_text_len": 18,
        "negative_text_len": 429,
        "coords": "871e01b62908f37b6e7c21f6b22031cf229b9cde771553faf7d592968660acc7",
        "modality": "5c65f15e528de86e5aaeab7b19d9082c1a0bee90dd0bf3142d236f982c15e6e4",
        "cu_seqlens": "563f37ff7486f59eeb22e38d78db754f28dec05bb058340b0b720b87fe7acf52",
        "cu": [0, 57612, 115635],
    },
}


def _row03_specs(seed: int) -> tuple[BranchPositionSpec, BranchPositionSpec]:
    meta = _ROW03_REQUESTS[seed]
    return (
        BranchPositionSpec(_VIDEO_GRID, _AUDIO_LEN, meta["positive_text_len"]),
        BranchPositionSpec(_VIDEO_GRID, _AUDIO_LEN, meta["negative_text_len"]),
    )


@pytest.mark.parametrize("seed", sorted(_ROW03_REQUESTS))
def test_row03_captured_request_positions_match_published_digests(seed: int) -> None:
    meta = _ROW03_REQUESTS[seed]
    positions = build_modality_positions(_row03_specs(seed))
    assert positions.cu_seqlens.tolist() == meta["cu"]
    assert positions.coords.dtype == torch.float32
    assert positions.modality_mapping.dtype == torch.int32
    assert positions.cu_seqlens.dtype == torch.int32
    assert tensor_digest(positions.coords) == meta["coords"]
    assert tensor_digest(positions.modality_mapping) == meta["modality"]
    assert tensor_digest(positions.cu_seqlens) == meta["cu_seqlens"]


@pytest.mark.parametrize("seed", sorted(_ROW03_REQUESTS))
def test_row03_captured_request_rope_phases_match_official_formula(seed: int) -> None:
    positions = build_modality_positions(_row03_specs(seed))
    rope = build_rope_phase_inputs(positions.coords, head_dim=128)
    assert rope.shape == (positions.total_tokens, 96)
    assert rope.dtype == torch.float32
    # Independent official ElementWiseFourierEmbed formula over captured coords.
    coords = positions.coords
    sizes = coords[:, 3:6]
    refs = coords[:, 6:9]
    scales = (refs - 1.0) / (sizes - 1.0)
    scales[(refs == 1.0) & (sizes == 1.0)] = 1.0
    centers = (sizes - 1.0) / 2.0
    centers[:, 0] = 0.0
    bands = 1.0 / (10000.0 ** (torch.arange(16, dtype=torch.float32) / 16))
    proj = (coords[:, :3] - centers).unsqueeze(-1) * scales.unsqueeze(-1) * bands
    expected = torch.cat((proj.sin(), proj.cos()), dim=1).flatten(1)
    torch.testing.assert_close(rope, expected, atol=0.0, rtol=0.0)


def test_row03_live_requests_when_fixture_dir_is_configured() -> None:
    fixture_env = os.environ.get("MAGI2_ROW03_FIXTURES_DIR")
    if not fixture_env:
        pytest.skip("set MAGI2_ROW03_FIXTURES_DIR to verify against row 03 request files")
    root = Path(fixture_env)
    for seed, meta in _ROW03_REQUESTS.items():
        path = root / "requests" / f"seed{seed}.pt"
        if not path.is_file():
            pytest.skip(f"missing row 03 request artifact {path}")
        tensors = torch.load(path, map_location="cpu", weights_only=True)["tensors"]
        positions = build_modality_positions(_row03_specs(seed))
        assert torch.equal(positions.coords, tensors["coords_mapping"])
        assert torch.equal(positions.modality_mapping, tensors["modality_mapping"])
        assert torch.equal(positions.cu_seqlens, tensors["cu_seqlens"])
        assert tensor_digest(positions.coords) == meta["coords"]


def test_get_coords_matches_official_layout_columns() -> None:
    coords = get_coords((2, 2, 3), (2, 2, 3), offset_thw=(1.0, -1.0, 2.0))
    assert coords.shape == (12, 9)
    assert coords.dtype == torch.float32
    # t/h/w order, then (T, H, W, ref_T, ref_H, ref_W) metadata.
    assert coords[0].tolist() == [1.0, -1.0, 2.0, 2.0, 2.0, 3.0, 2.0, 2.0, 3.0]
    assert coords[1].tolist() == [1.0, -1.0, 3.0, 2.0, 2.0, 3.0, 2.0, 2.0, 3.0]
    assert coords[3].tolist() == [1.0, 0.0, 2.0, 2.0, 2.0, 3.0, 2.0, 2.0, 3.0]
    assert coords[6].tolist() == [2.0, -1.0, 2.0, 2.0, 2.0, 3.0, 2.0, 2.0, 3.0]


def test_spatial_rope_interpolation_switches_video_reference_grid() -> None:
    extra = BranchPositionSpec((2, 3, 5), 4, 2, spatial_rope_interpolation="extra")
    inter = BranchPositionSpec((2, 3, 5), 4, 2, spatial_rope_interpolation="inter")
    coords_extra = build_modality_positions([extra]).coords
    coords_inter = build_modality_positions([inter]).coords
    # First 2*3*5 rows are video; ref_T/ref_h/ref_w occupy columns 6:9.
    assert coords_extra[0, 6:9].tolist() == [2.0, 3.0, 5.0]
    assert coords_inter[0, 6:9].tolist() == [2.0, 32.0, 32.0]
    assert not torch.equal(coords_extra, coords_inter)
    with pytest.raises(ModalityPositionsError, match="spatial_rope_interpolation"):
        BranchPositionSpec((2, 3, 5), 4, 2, spatial_rope_interpolation="nearest")


def test_ref_images_and_time_token_ordering_and_modalities() -> None:
    spec = BranchPositionSpec(
        (2, 2, 2),
        3,
        2,
        ref_images=(RefImagePositionSpec(token_count=3, feat_shape=(2, 2)),),
        add_time_token=True,
    )
    positions = build_modality_positions([spec])
    # video 8 + audio 3 + text 2 + special 1 + image 3 + time 1
    assert positions.total_tokens == 18
    assert positions.modality_mapping.tolist() == (
        [0] * 8 + [1] * 3 + [2] * 2 + [2] + [0] * 3 + [3]
    )
    special_row = positions.coords[13]
    assert special_row.tolist() == [4.0, -1.0, -1.0, 1.0, 2.0, 2.0, 1.0, 2.0, 2.0]
    assert positions.coords[14].tolist()[:3] == [4.0, 0.0, 0.0]
    assert positions.coords[-1].tolist() == [0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]


def test_audio_and_text_position_scaling() -> None:
    spec = BranchPositionSpec((1, 1, 1), 25, 5)
    coords = build_modality_positions([spec]).coords
    video = coords[0]
    assert video.tolist() == [0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]
    audio = coords[1:26]
    # ceil(25 / 8) = 4
    assert audio[0, 3:9].tolist() == [25.0, 1.0, 1.0, 4.0, 1.0, 1.0]
    assert audio[-1, 0].item() == 24.0
    text = coords[26:]
    assert text[:, 0].tolist() == [-5.0, -4.0, -3.0, -2.0, -1.0]
    assert text[0, 3:9].tolist() == [5.0, 1.0, 1.0, 1.0, 1.0, 1.0]


def test_rope_phase_embedding_layout_and_declared_cast() -> None:
    coords = torch.tensor(
        [
            [0.0, 1.0, 1.0, 3.0, 3.0, 3.0, 3.0, 3.0, 3.0],
            [0.0, 1.0, 2.0, 3.0, 3.0, 3.0, 3.0, 3.0, 3.0],
        ],
        dtype=torch.float32,
    )
    rope = elementwise_fourier_embed(coords, 128)
    assert rope.shape == (2, 96)
    assert rope.dtype == torch.float32
    # Time axis is not centered; h/w are centered and scaled.
    bands = 1.0 / (10000.0 ** (torch.arange(16, dtype=torch.float32) / 16))
    zero = torch.zeros(16)
    zeros = torch.sin(zero * bands)
    ones = torch.cos(zero * bands)
    row0 = torch.cat([zeros, zeros, zeros, ones, ones, ones])
    torch.testing.assert_close(rope[0], row0, atol=0.0, rtol=0.0)
    # Wrong coordinate is detected at the RoPE input of that row only.
    changed = coords.clone()
    changed[0, 1] = 2.0
    rope_changed = elementwise_fourier_embed(changed, 128)
    assert not torch.equal(rope[0], rope_changed[0])
    assert torch.equal(rope[1], rope_changed[1])


def test_rope_negative_controls_for_declared_casts_and_coordinates() -> None:
    coords = get_coords((1, 1, 1), (1, 1, 1))
    with pytest.raises(ModalityPositionsError, match="float32"):
        elementwise_fourier_embed(coords.double(), 128)
    with pytest.raises(ModalityPositionsError, match="float32 output"):
        elementwise_fourier_embed(coords, 128, out_dtype=torch.bfloat16)
    with pytest.raises(ModalityPositionsError, match="in_pixels"):
        elementwise_fourier_embed(coords, 128, in_pixels=True)
    with pytest.raises(ModalityPositionsError, match="NaN/Inf"):
        bad = torch.tensor([[0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 2.0, 1.0, 1.0]])
        elementwise_fourier_embed(bad, 128)
    with pytest.raises(ModalityPositionsError, match="float32"):
        get_coords((1, 1, 1), (1, 1, 1), dtype=torch.bfloat16)


def test_permutation_follows_position_map_and_restores_canonical_rows() -> None:
    specs = (
        BranchPositionSpec((1, 2, 2), 3, 2),
        BranchPositionSpec((1, 2, 2), 2, 1),
    )
    positions, rope = build_modality_positions_and_rope(specs, head_dim=128)
    mapped = torch.where(
        positions.modality_mapping == 3,
        torch.tensor(2, dtype=positions.modality_mapping.dtype),
        positions.modality_mapping,
    ).long()
    permute_mapping = torch.argsort(mapped, stable=True)
    inverse = torch.empty_like(permute_mapping)
    inverse.scatter_(0, permute_mapping, torch.arange(permute_mapping.numel()))
    permutation = SimpleNamespace(permute_mapping=permute_mapping, inv_permute_mapping=inverse)
    perm_coords, perm_rope = permute_position_tensors(positions.coords, rope, permutation)
    assert torch.equal(perm_coords, positions.coords.index_select(0, permute_mapping))
    assert torch.equal(perm_rope, rope.index_select(0, permute_mapping))
    restored_coords, restored_rope = permute_position_tensors(
        perm_coords, perm_rope, permutation, inverse=True
    )
    assert torch.equal(restored_coords, positions.coords)
    assert torch.equal(restored_rope, rope)
    # Modality-grouped order is preserved by the permutation.
    grouped = mapped.index_select(0, permute_mapping)
    assert torch.equal(grouped, torch.sort(grouped).values)


def test_validate_positions_against_layout() -> None:
    positions = build_modality_positions([BranchPositionSpec((1, 2, 2), 2, 1)])
    layout = SimpleNamespace(
        cu_seqlens=positions.cu_seqlens,
        modality_mapping=positions.modality_mapping,
        total_tokens=positions.total_tokens,
    )
    validate_positions_against_layout(positions, layout)
    bad = SimpleNamespace(
        cu_seqlens=positions.cu_seqlens,
        modality_mapping=positions.modality_mapping.clone(),
        total_tokens=positions.total_tokens,
    )
    bad.modality_mapping[0] = 2
    with pytest.raises(ModalityPositionsError, match="modality_mapping"):
        validate_positions_against_layout(positions, bad)
    bad_total = SimpleNamespace(
        cu_seqlens=positions.cu_seqlens,
        modality_mapping=positions.modality_mapping,
        total_tokens=positions.total_tokens + 1,
    )
    with pytest.raises(ModalityPositionsError, match="token count"):
        validate_positions_against_layout(positions, bad_total)


def test_ref_image_spec_validation() -> None:
    with pytest.raises(ModalityPositionsError, match="exceeds"):
        RefImagePositionSpec(token_count=5, feat_shape=(2, 2))
    with pytest.raises(ModalityPositionsError, match="positive"):
        RefImagePositionSpec(token_count=0)


def test_482b_position_table_interface_is_reserved_for_row06() -> None:
    coords = get_coords((1, 1, 1), (1, 1, 1))
    with pytest.raises(NotImplementedError, match="row 06"):
        elementwise_fourier_embed(coords, 128, position_layout="magi2_482b")
    with pytest.raises(NotImplementedError, match="row 06"):
        build_position_tables_482b(
            {
                "coords": coords,
                "modality": torch.zeros(1, dtype=torch.int64),
                "valid": 1,
            }
        )


def test_validate_against_row06_packed_layout_when_available() -> None:
    try:
        from rl_engine.models.magi2.packed_layout import build_packed_layout
    except ImportError:
        pytest.skip("row 06 packed_layout is not merged into this checkout yet")
    specs = (
        BranchPositionSpec((1, 2, 2), 3, 2),
        BranchPositionSpec((1, 2, 2), 2, 1),
    )
    positions, rope = build_modality_positions_and_rope(specs, head_dim=128)
    layout = build_packed_layout(positions.cu_seqlens, positions.modality_mapping)
    validate_positions_against_layout(positions, layout)
    perm_coords, perm_rope = permute_position_tensors(positions.coords, rope, layout.permutation)
    assert torch.equal(
        perm_coords, positions.coords.index_select(0, layout.permutation.permute_mapping)
    )
    assert torch.equal(perm_rope, rope.index_select(0, layout.permutation.permute_mapping))
