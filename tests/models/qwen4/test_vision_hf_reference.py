# SPDX-License-Identifier: Apache-2.0
"""Independent input arithmetic for the Qwen4 Transformers reference."""

import pytest
import torch
from torch.nn import functional as F

from rl_engine.models.qwen4.vision_geometry import vision_interpolation_indices_and_weights
from rl_engine.models.qwen4.vision_vit import Qwen4VisionViT
from rl_engine.reference.vision.qwen4_hf_vision import Qwen4HfVisionViT
from tests.models.qwen4.vision_reference_utils import SPEC, assert_bits


@pytest.fixture
def vit():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(18)
        return Qwen4HfVisionViT(SPEC).bfloat16()


def test_reference_rounds_positions_after_weighted_sum(vit):
    grid = torch.tensor([[1, 4, 6], [2, 2, 14]])
    indices, weights = vision_interpolation_indices_and_weights(
        grid,
        SPEC.num_grid_per_side,
        mode=SPEC.interpolation_mode,
        align_corners=SPEC.interpolation_align_corners,
        spatial_merge_size=SPEC.spatial_merge_size,
    )
    x = torch.zeros(80, 1536, dtype=torch.bfloat16)
    with torch.no_grad():
        vit.patch_embed.proj.bias.zero_()
    emb = vit.pos_embed(indices)
    early = (emb * weights.bfloat16().unsqueeze(-1)).sum(1)
    late = (emb.float() * weights.unsqueeze(-1)).sum(1).bfloat16()
    assert not torch.equal(early, late)
    assert_bits(vit.embed_patches(x, grid), late)


@pytest.mark.parametrize("seed", [18, 57])
def test_mixed_projection_gradients(vit, seed):
    x = torch.randn(80, 1536, generator=torch.Generator().manual_seed(seed)).bfloat16()
    x.requires_grad_()
    patch = vit.patch_embed
    w, b = patch.proj.weight, patch.proj.bias
    u = torch.randn(80, 72, generator=torch.Generator().manual_seed(seed)).bfloat16()
    y = patch(x)
    expected = F.conv3d(x.view(-1, 3, 2, 16, 16), w, b, stride=(2, 16, 16)).flatten(1)
    assert_bits(y, expected)
    for got, ref in zip(
        torch.autograd.grad(y, (x, w, b), u),
        torch.autograd.grad(expected, (x, w, b), u),
        strict=True,
    ):
        assert_bits(got, ref)
        assert got.count_nonzero()


def test_reference_rotary_cast_and_checkpoint_compatibility(vit):
    production = Qwen4VisionViT(SPEC, linear_backend="pytorch").bfloat16()
    vit.load_state_dict(production.state_dict(), strict=True)
    assert type(vit.patch_embed) is not type(production.patch_embed)
    assert type(vit.rotary_emb) is not type(production.rotary_emb)
    assert "rotary_emb.inv_freq" not in vit.state_dict()
    assert production.rotary_emb.inv_freq.dtype == torch.float32
    assert vit.rotary_emb.inv_freq.dtype == torch.bfloat16
    ids = torch.tensor([[0, 1], [13, 19], [31, 47]])
    half = SPEC.head_dim // 2
    base = 1.0 / (SPEC.rope_theta ** (torch.arange(0, half, 2).float() / half))
    angles = (ids[..., None].float() * base.bfloat16().float()).flatten(1)
    cos, sin = vit.rotary_emb(ids)
    assert torch.equal(cos, angles.cos().repeat(1, 2))
    assert torch.equal(sin, angles.sin().repeat(1, 2))


def test_production_pytorch_embedding_contract():
    """Check the production inputs separately from the aligned block comparisons."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(18)
        model = Qwen4VisionViT(SPEC, linear_backend="pytorch").bfloat16()
        x = torch.randn(80, 1536).bfloat16()
    grid = torch.tensor([[1, 4, 6], [2, 2, 14]])
    indices, weights = vision_interpolation_indices_and_weights(
        grid,
        SPEC.num_grid_per_side,
        mode=SPEC.interpolation_mode,
        align_corners=SPEC.interpolation_align_corners,
        spatial_merge_size=SPEC.spatial_merge_size,
    )
    proj = model.patch_embed.proj
    parts = [F.linear(part, proj.weight.flatten(1), proj.bias) for part in x.split([24, 56])]
    pos = (model.pos_embed(indices) * weights.bfloat16().unsqueeze(-1)).sum(1)
    assert_bits(model.embed_patches(x, grid), torch.cat(parts) + pos)
