# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""QW4-58 parity against official ``transformers>=5.26`` vision merger / tower."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from rl_engine.models.qwen4.spec import VISION_PROFILE
from rl_engine.models.qwen4.vision_merger import Qwen4VisionPatchMerger, Qwen4VisionTower
from rl_engine.models.qwen4.vision_vit import make_synthetic_pixel_values
from rl_engine.models.qwen4.vision_weights import (
    load_qwen4_vision_merger,
    load_qwen4_vision_tower,
    tower_state_dict_to_hf,
)
from rl_engine.reference.vision.qwen4_hf_merger import Qwen4HfVisionPatchMerger
from tests.models.qwen4.hf526_env import ensure_transformers_526

UPSTREAM = Path(__file__).resolve().parents[3] / ".tmp_qwen4_upstream"
HAS_WEIGHTS = (UPSTREAM / "model-00033-of-00033.safetensors").is_file()


def _official_vision_model(depth: int | None = None, dtype: torch.dtype = torch.float32):
    ensure_transformers_526()
    from transformers import Qwen4MoeVisionConfig, Qwen4MoeVisionModel

    profile = dict(VISION_PROFILE)
    if depth is not None:
        profile["depth"] = depth
    cfg = Qwen4MoeVisionConfig(
        depth=int(profile["depth"]),
        hidden_size=int(profile["hidden_size"]),
        intermediate_size=int(profile["intermediate_size"]),
        num_heads=int(profile["num_heads"]),
        in_channels=int(profile["in_channels"]),
        patch_size=int(profile["patch_size"]),
        temporal_patch_size=int(profile["temporal_patch_size"]),
        spatial_merge_size=int(profile["spatial_merge_size"]),
        out_hidden_size=int(profile["out_hidden_size"]),
        num_position_embeddings=int(profile["num_position_embeddings"]),
        hidden_act=str(profile["hidden_act"]),
        deepstack_visual_indexes=list(profile.get("deepstack_visual_indexes") or []),
        attn_implementation="eager",
    )
    model = Qwen4MoeVisionModel(cfg).to(dtype=dtype)
    model.eval()
    return model


def test_merger_random_weights_bitwise_vs_hf() -> None:
    torch.manual_seed(11)
    ours = Qwen4VisionPatchMerger(frozen=True, linear_backend="pytorch").eval()
    hf = _official_vision_model(depth=1, dtype=torch.float32)
    missing, unexpected = hf.merger.load_state_dict(ours.state_dict(), strict=True)
    assert not missing and not unexpected

    x = torch.randn(16, 1152, dtype=torch.float32)
    with torch.no_grad():
        assert torch.equal(ours(x), hf.merger(x))


def test_tower_random_weights_pooler_bitwise_vs_hf() -> None:
    torch.manual_seed(12)
    ours = Qwen4VisionTower(depth=2, frozen=True, linear_backend="pytorch").eval()
    hf = _official_vision_model(depth=2, dtype=torch.float32)
    hf.load_state_dict(tower_state_dict_to_hf(ours.state_dict()), strict=True)

    grid = torch.tensor([[1, 4, 4]], dtype=torch.int64)
    pixels = make_synthetic_pixel_values(grid, dtype=torch.float32)
    with torch.no_grad():
        out = ours(pixels, grid)
        hf_out = hf(hidden_states=pixels, grid_thw=grid)
    assert torch.equal(out.last_hidden_state, hf_out.last_hidden_state)
    assert torch.equal(out.pooler_output, hf_out.pooler_output)


@pytest.mark.skipif(not HAS_WEIGHTS, reason="Qwen4 vision safetensors missing")
def test_tower_real_weights_pooler_float32_bitwise() -> None:
    ours = load_qwen4_vision_tower(UPSTREAM, frozen=True, device="cpu", dtype=torch.float32, linear_backend="pytorch")
    hf = _official_vision_model(dtype=torch.float32)
    hf.load_state_dict(tower_state_dict_to_hf(ours.state_dict()), strict=True)

    grid = torch.tensor([[1, 8, 8]], dtype=torch.int64)
    pixels = make_synthetic_pixel_values(grid, dtype=torch.float32)
    with torch.no_grad():
        out = ours(pixels, grid)
        hf_out = hf(hidden_states=pixels, grid_thw=grid)
    assert torch.equal(out.last_hidden_state, hf_out.last_hidden_state)
    assert torch.equal(out.pooler_output, hf_out.pooler_output)
    assert out.pooler_output.shape == (16, 2048)  # 64 patches / 4


@pytest.mark.skipif(not HAS_WEIGHTS, reason="Qwen4 vision safetensors missing")
def test_merger_only_real_weights_bitwise_vs_hf() -> None:
    """QW4-58 claim core: merger-only module vs official HF.merger, real weights."""
    ours = load_qwen4_vision_merger(UPSTREAM, frozen=True, device="cpu", dtype=torch.float32, linear_backend="pytorch")
    hf = _official_vision_model(dtype=torch.float32)
    missing, unexpected = hf.merger.load_state_dict(ours.state_dict(), strict=True)
    assert not missing and not unexpected
    x = torch.randn(64, 1152, dtype=torch.float32)
    with torch.no_grad():
        assert torch.equal(ours(x), hf.merger(x))


def test_local_hf_reference_merger_matches_production() -> None:
    """Independent ``nn.Linear`` HF-faithful reference vs production merger."""
    torch.manual_seed(13)
    ours = Qwen4VisionPatchMerger(frozen=True, linear_backend="pytorch").eval()
    ref = Qwen4HfVisionPatchMerger().eval()
    ref.load_state_dict(
        {
            "norm.weight": ours.norm.weight.detach().clone(),
            "norm.bias": ours.norm.bias.detach().clone(),
            "linear_fc1.weight": ours.linear_fc1.weight.detach().clone(),
            "linear_fc1.bias": ours.linear_fc1.bias.detach().clone(),
            "linear_fc2.weight": ours.linear_fc2.weight.detach().clone(),
            "linear_fc2.bias": ours.linear_fc2.bias.detach().clone(),
        },
        strict=True,
    )
    x = torch.randn(16, 1152, dtype=torch.float32)
    with torch.no_grad():
        assert torch.equal(ours(x), ref(x))


def test_multi_image_packed_tower_close_vs_hf() -> None:
    """Multi-segment pack vs HF: inherited ViT attention ULP, tight allclose.

    Single-image packs stay bitwise (other tests). Packed multi-image attention
    can introduce <=1 ULP across segment boundaries (same contract as QW4-57
    ``test_hf_golden_video_grid_close_random_weights``); merger itself stays
    bitwise given identical features.
    """
    torch.manual_seed(14)
    ours = Qwen4VisionTower(depth=1, frozen=True, linear_backend="pytorch").eval()
    hf = _official_vision_model(depth=1, dtype=torch.float32)
    hf.load_state_dict(tower_state_dict_to_hf(ours.state_dict()), strict=True)
    ga = torch.tensor([[1, 4, 4]], dtype=torch.int64)
    gb = torch.tensor([[1, 2, 2]], dtype=torch.int64)
    pa = make_synthetic_pixel_values(ga, dtype=torch.float32)
    pb = make_synthetic_pixel_values(gb, dtype=torch.float32)
    pixels = torch.cat([pa, pb], dim=0)
    grid = torch.cat([ga, gb], dim=0)
    with torch.no_grad():
        out = ours(pixels, grid)
        hf_out = hf(hidden_states=pixels, grid_thw=grid)
    assert torch.allclose(out.last_hidden_state, hf_out.last_hidden_state, rtol=0.0, atol=1e-6)
    assert torch.allclose(out.pooler_output, hf_out.pooler_output, rtol=0.0, atol=1e-6)
    # Identical features → merger stays bitwise (ULP is from ViT attention packing).
    feats = out.last_hidden_state.detach()
    with torch.no_grad():
        assert torch.equal(ours.merger(feats), hf.merger(feats))


@pytest.mark.skipif(not HAS_WEIGHTS, reason="Qwen4 vision safetensors missing")
def test_merger_only_real_weights_backward_vs_hf() -> None:
    """Trainable merger-only grads match official HF.merger (real weights)."""
    ours = load_qwen4_vision_merger(UPSTREAM, frozen=False, device="cpu", dtype=torch.float32, linear_backend="pytorch")
    ours.train()
    hf = _official_vision_model(dtype=torch.float32).train()
    hf.merger.load_state_dict(ours.state_dict(), strict=True)
    for p in hf.parameters():
        if not any(p is mp for mp in hf.merger.parameters()):
            p.requires_grad_(False)

    x = torch.randn(16, 1152, dtype=torch.float32)
    out_ours = ours(x)
    out_hf = hf.merger(x)
    assert torch.equal(out_ours, out_hf)
    out_ours.pow(2).mean().backward()
    out_hf.pow(2).mean().backward()

    ours_grads = {n: p.grad for n, p in ours.named_parameters() if p.grad is not None}
    hf_grads = {n: p.grad for n, p in hf.merger.named_parameters() if p.grad is not None}
    assert ours_grads and hf_grads
    assert set(ours_grads) == set(hf_grads)
    for name in ours_grads:
        assert torch.equal(ours_grads[name], hf_grads[name]), name


@pytest.mark.parametrize("depth", [1, 2])
def test_merger_backward_grads_match_hf(depth: int) -> None:
    """Trainable merger (+ shallow ViT) grads match official HF eager."""
    torch.manual_seed(20 + depth)
    ours = Qwen4VisionTower(depth=depth, frozen=False, linear_backend="pytorch").train()
    hf = _official_vision_model(depth=depth, dtype=torch.float32).train()
    hf.load_state_dict(tower_state_dict_to_hf(ours.state_dict()), strict=True)

    grid = torch.tensor([[1, 4, 4]], dtype=torch.int64)
    pixels = make_synthetic_pixel_values(grid, dtype=torch.float32)

    out_ours = ours(pixels, grid).pooler_output
    out_hf = hf(hidden_states=pixels, grid_thw=grid).pooler_output
    assert torch.equal(out_ours, out_hf)

    out_ours.pow(2).mean().backward()
    out_hf.pow(2).mean().backward()

    ours_grads = {
        n: p.grad for n, p in ours.named_parameters() if p.grad is not None
    }
    # Compare in tower key space via reverse map from HF names.
    hf_grads = {}
    for n, p in hf.named_parameters():
        if p.grad is None:
            continue
        key = f"vit.{n}" if not n.startswith("merger.") else n
        hf_grads[key] = p.grad

    assert ours_grads and hf_grads
    assert set(ours_grads) == set(hf_grads)
    for name in ours_grads:
        assert torch.equal(ours_grads[name], hf_grads[name]), name


@pytest.mark.skipif(not HAS_WEIGHTS, reason="Qwen4 vision safetensors missing")
def test_full_depth_frozen_vit_trainable_merger_bwd_vs_hf() -> None:
    """Depth-27: freeze ViT, train merger only; grads match HF.merger.

    Avoids full 27-layer ViT backward cost while still exercising the released
    depth with real weights into the QW4-58 projector.
    """
    ours = load_qwen4_vision_tower(UPSTREAM, frozen=True, device="cpu", dtype=torch.float32, linear_backend="pytorch")
    ours.apply_freeze_policy(vit_frozen=True, merger_frozen=False)
    ours.train()
    hf = _official_vision_model(dtype=torch.float32)
    hf.load_state_dict(tower_state_dict_to_hf(ours.state_dict()), strict=True)
    hf.train()
    for name, param in hf.named_parameters():
        param.requires_grad_(name.startswith("merger."))

    grid = torch.tensor([[1, 4, 4]], dtype=torch.int64)
    pixels = make_synthetic_pixel_values(grid, dtype=torch.float32)
    out_ours = ours(pixels, grid).pooler_output
    out_hf = hf(hidden_states=pixels, grid_thw=grid).pooler_output
    assert torch.equal(out_ours, out_hf)

    out_ours.pow(2).mean().backward()
    out_hf.pow(2).mean().backward()

    ours_grads = {
        n: p.grad for n, p in ours.merger.named_parameters() if p.grad is not None
    }
    hf_grads = {
        n: p.grad for n, p in hf.merger.named_parameters() if p.grad is not None
    }
    assert ours_grads and hf_grads
    assert set(ours_grads) == set(hf_grads)
    for name in ours_grads:
        assert torch.equal(ours_grads[name], hf_grads[name]), name
