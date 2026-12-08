# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""QW4-57: Qwen4-35B-A3B 27-layer ViT contracts."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from rl_engine.models.qwen4.spec import (
    HF_REVISION,
    VISION_PROFILE,
    Qwen4VisionSpec,
)
from rl_engine.models.qwen4.vision_geometry import (
    vision_cu_seqlens,
    vision_interpolation_indices_and_weights,
    vision_position_ids,
)
from rl_engine.models.qwen4.vision_vit import (
    Qwen4VisionViT,
    expected_token_count,
    head_dim_note,
    make_synthetic_pixel_values,
)
from rl_engine.models.qwen4.vision_weights import (
    load_qwen4_vision_vit,
    visual_weight_map,
)

FIXTURES = Path(__file__).resolve().parent / "fixtures"
UPSTREAM = Path(__file__).resolve().parents[3] / ".tmp_qwen4_upstream"
HAS_WEIGHTS = (UPSTREAM / "model-00033-of-00033.safetensors").is_file()


def test_vision_profile_matches_released_fixture() -> None:
    config = json.loads((FIXTURES / "config.json").read_text())
    spec = Qwen4VisionSpec.from_config_dict(config)
    assert spec.depth == 27
    assert spec.hidden_size == 1152
    assert spec.head_dim == 72
    assert spec.out_hidden_size == 2048
    assert spec.num_grid_per_side == 48
    assert spec.hidden_act == "gelu_pytorch_tanh"
    spec.validate_against(config["vision_config"])
    assert VISION_PROFILE["depth"] == 27
    assert "849378c8" in HF_REVISION


def test_head_dim_note_mentions_cuda_gap() -> None:
    note = head_dim_note()
    assert "72" in note
    assert "128" in note


def test_geometry_cu_seqlens_and_positions() -> None:
    grid = torch.tensor([[1, 4, 4], [2, 2, 2]], dtype=torch.int32)
    cu = vision_cu_seqlens(grid)
    assert cu.tolist() == [0, 16, 20, 24]
    pos = vision_position_ids(grid, spatial_merge_size=2)
    assert pos.shape == (24, 2)
    # First image 4x4 merge2 → 4 blocks of 4 tokens in block-major order.
    assert pos[:4].tolist() == [[0, 0], [0, 1], [1, 0], [1, 1]]


def test_pos_embed_interpolation_weights_sum_to_one() -> None:
    grid = torch.tensor([[1, 8, 8]], dtype=torch.int32)
    indices, weights = vision_interpolation_indices_and_weights(
        grid, num_grid_per_side=48, align_corners=True, spatial_merge_size=2
    )
    assert indices.shape == (64, 4)
    assert torch.allclose(weights.sum(dim=-1), torch.ones(64), atol=1e-5)


def test_freeze_policy_explicit() -> None:
    vit = Qwen4VisionViT(depth=1, frozen=True)
    assert vit.frozen_policy is True
    assert vit.training is False
    assert all(not p.requires_grad for p in vit.parameters())

    vit.apply_freeze_policy(False)
    assert vit.frozen_policy is False
    assert vit.training is True
    assert all(p.requires_grad for p in vit.parameters())


def test_single_block_forward_backward_shapes() -> None:
    torch.manual_seed(0)
    vit = Qwen4VisionViT(depth=1, frozen=False)
    grid = torch.tensor([[1, 4, 4]], dtype=torch.int32)
    pixels = make_synthetic_pixel_values(grid, dtype=torch.float32)
    out = vit(pixels, grid)
    assert out.last_hidden_state.shape == (16, 1152)
    loss = out.last_hidden_state.float().pow(2).mean()
    loss.backward()
    grads = [p.grad for p in vit.parameters() if p.requires_grad]
    assert grads and all(g is not None for g in grads)


def test_packing_invariance_two_images() -> None:
    """Packed [A|B] features equal running A and B alone (Axis-A)."""
    torch.manual_seed(1)
    vit = Qwen4VisionViT(depth=2, frozen=True)
    vit.eval()
    ga = torch.tensor([[1, 4, 4]], dtype=torch.int32)
    gb = torch.tensor([[1, 2, 2]], dtype=torch.int32)
    pa = make_synthetic_pixel_values(ga, dtype=torch.float32)
    pb = make_synthetic_pixel_values(gb, dtype=torch.float32)
    packed_grid = torch.cat([ga, gb], dim=0)
    packed_pixels = torch.cat([pa, pb], dim=0)

    with torch.no_grad():
        out_a = vit(pa, ga).last_hidden_state
        out_b = vit(pb, gb).last_hidden_state
        out_p = vit(packed_pixels, packed_grid).last_hidden_state

    assert out_p.shape[0] == out_a.shape[0] + out_b.shape[0]
    assert torch.equal(out_p[: out_a.shape[0]], out_a)
    assert torch.equal(out_p[out_a.shape[0] :], out_b)


@pytest.mark.skipif(not HAS_WEIGHTS, reason="Qwen4 vision safetensors not present under .tmp_qwen4_upstream")
def test_load_released_weights_and_forward() -> None:
    assert len(visual_weight_map(UPSTREAM)) == 333
    vit = load_qwen4_vision_vit(UPSTREAM, frozen=True, device="cpu", dtype=torch.bfloat16)
    assert vit.spec.depth == 27
    grid = torch.tensor([[1, 4, 4]], dtype=torch.int32)
    pixels = make_synthetic_pixel_values(grid, dtype=torch.bfloat16)
    with torch.no_grad():
        out = vit(pixels, grid)
    assert out.last_hidden_state.shape == (expected_token_count(grid), 1152)
    assert out.last_hidden_state.dtype == torch.bfloat16
    assert torch.isfinite(out.last_hidden_state.float()).all()


@pytest.mark.skipif(not HAS_WEIGHTS, reason="Qwen4 vision safetensors not present under .tmp_qwen4_upstream")
def test_per_layer_forward_finite_on_real_weights() -> None:
    vit = load_qwen4_vision_vit(UPSTREAM, frozen=True, device="cpu", dtype=torch.float32)
    grid = torch.tensor([[1, 4, 4]], dtype=torch.int32)
    pixels = make_synthetic_pixel_values(grid, dtype=torch.float32)
    embedded = vit.embed_patches(pixels, grid)
    prev = embedded
    with torch.no_grad():
        for layer in range(1, 4):  # first few layers; full 27 is covered by end-to-end test
            out = vit.forward_layers(embedded, grid, up_to_layer=layer).last_hidden_state
            assert out.shape == prev.shape
            assert torch.isfinite(out).all()
            assert not torch.equal(out, prev)
            prev = out
