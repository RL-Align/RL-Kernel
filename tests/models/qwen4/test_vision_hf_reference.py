# SPDX-License-Identifier: Apache-2.0
"""Opt-in reference arithmetic for packed Qwen4 vision inputs."""

from __future__ import annotations

import pytest
import torch
from torch.nn import functional as F

from rl_engine.models.qwen4.vision_geometry import vision_interpolation_indices_and_weights
from rl_engine.models.qwen4.vision_merger import Qwen4VisionTower
from rl_engine.models.qwen4.vision_weights import tower_state_dict_to_hf
from tests.models.qwen4.hf526_env import ensure_transformers_526
from tests.models.qwen4.vision_reference_utils import PROFILE, SPEC, assert_bits


def _pixels(seed: int) -> torch.Tensor:
    return (torch.rand(80, 1536, generator=torch.Generator().manual_seed(seed)) * 2 - 1).bfloat16()


@pytest.fixture
def tower() -> Qwen4VisionTower:
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(18)
        return Qwen4VisionTower(SPEC, linear_backend="pytorch").bfloat16()


def test_strict_rejects_reference() -> None:
    model = Qwen4VisionTower(SPEC)
    assert model.linear_backend == model.vit.linear_backend == "det_gemm"
    with pytest.raises(ValueError, match="requires linear_backend"):
        model(_pixels(18), torch.tensor([[1, 8, 10]]), hf_reference=True)
    with pytest.raises(ValueError, match="requires linear_backend"):
        model.vit.patch_embed(_pixels(18), hf_reference=True)


def test_reference_is_call_local(tower: Qwen4VisionTower) -> None:
    x = _pixels(18)
    g = torch.tensor([[1, 4, 6], [2, 2, 14]])
    v = tower.vit
    freq = v.rotary_emb.inv_freq.clone()
    before = tower(x, g)
    idx, weights = vision_interpolation_indices_and_weights(
        g,
        SPEC.num_grid_per_side,
        mode=SPEC.interpolation_mode,
        align_corners=SPEC.interpolation_align_corners,
        spatial_merge_size=SPEC.spatial_merge_size,
    )
    emb = v.pos_embed(idx)
    p = v.patch_embed.proj
    linear = torch.cat([F.linear(part, p.weight.flatten(1), p.bias) for part in x.split([24, 56])])
    early = (emb * weights.bfloat16().unsqueeze(-1)).sum(1)
    late = (emb * weights.unsqueeze(-1)).sum(1).bfloat16()
    assert not torch.equal(early, late)
    assert_bits(v.embed_patches(x, g), linear + early)
    conv = torch.cat([p(part.view(-1, 3, 2, 16, 16)).flatten(1) for part in x.split([24, 56])])
    hidden = v.embed_patches(x, g, hf_reference=True)
    assert_bits(hidden, conv + late)
    out = tower(x, g, hf_reference=True)
    assert_bits(
        out.last_hidden_state,
        v.forward_layers(hidden, g, hf_reference=True).last_hidden_state,
    )
    assert torch.equal(v.rotary_emb.inv_freq, freq) and freq.dtype == torch.float32
    assert not torch.equal(before.last_hidden_state, out.last_hidden_state)
    assert_bits(before.pooler_output, tower(x, g).pooler_output)
    assert not tower.training and all(not p.requires_grad for p in tower.parameters())


@pytest.mark.parametrize("seed", [18, 57])
def test_mixed_projection_gradients(tower: Qwen4VisionTower, seed: int) -> None:
    patch = tower.vit.patch_embed.requires_grad_(True)
    x = _pixels(seed).requires_grad_()
    w, b = patch.proj.weight, patch.proj.bias
    u = torch.randn(80, 72, generator=torch.Generator().manual_seed(seed)).bfloat16()
    # Match the reduction grouping for shared parameters. A joint reduction can
    # legitimately differ from two accumulated BF16 weight or bias gradients.
    parts = x.split([24, 56])
    y = torch.cat([patch(part, hf_reference=True) for part in parts])
    expected = torch.cat(
        [
            F.conv3d(part.view(-1, 3, 2, 16, 16), w, b, stride=(2, 16, 16)).flatten(1)
            for part in parts
        ]
    )
    assert_bits(y, expected)
    for got, ref in zip(
        torch.autograd.grad(y, (x, w, b), u),
        torch.autograd.grad(expected, (x, w, b), u),
        strict=True,
    ):
        assert_bits(got, ref)
        assert got.count_nonzero()


@pytest.mark.parametrize("seed,second", [(18, [1, 4, 14]), (57, [2, 2, 14])])
def test_mixed_tower_vs_transformers(tower: Qwen4VisionTower, seed: int, second: list[int]) -> None:
    ensure_transformers_526()
    from transformers import Qwen4MoeVisionConfig, Qwen4MoeVisionModel

    cfg = Qwen4MoeVisionConfig.from_dict(dict(PROFILE), attn_implementation="eager")
    with torch.random.fork_rng(devices=[]):
        hf = Qwen4MoeVisionModel(cfg).bfloat16().eval()
    hf.load_state_dict(tower_state_dict_to_hf(tower.state_dict()), strict=True)
    x = _pixels(seed)
    g = torch.tensor([[1, 4, 6], second])
    with torch.no_grad():
        packed = tower(x, g, hf_reference=True)
        stock = hf(hidden_states=x, grid_thw=g)
        solo = [
            tower(part, row[None], hf_reference=True)
            for part, row in zip(x.split([24, 56]), g, strict=True)
        ]
    for attr in ("last_hidden_state", "pooler_output"):
        assert_bits(getattr(packed, attr), getattr(stock, attr))
        assert_bits(getattr(packed, attr), torch.cat([getattr(s, attr) for s in solo]))


def test_reference_rotary_rounds_only_for_reference(tower: Qwen4VisionTower) -> None:
    rotary = tower.vit.rotary_emb
    ids = torch.tensor([[0, 1], [13, 19], [31, 47]])
    freq = rotary.inv_freq.clone()
    before = rotary(ids)
    got = rotary(ids, reference_dtype=torch.bfloat16)
    angles = (ids[..., None].float() * freq.bfloat16().float()).flatten(1)
    for actual, expected in zip(got, (angles.cos(), angles.sin()), strict=True):
        assert torch.equal(actual, expected.repeat(1, 2))
    assert not torch.equal(before[0], got[0])
    assert torch.equal(rotary(ids)[0], before[0])


def test_reference_packed_backward(tower: Qwen4VisionTower) -> None:
    tower.apply_freeze_policy(False)
    x = _pixels(57).requires_grad_()
    g = torch.tensor([[1, 4, 6], [2, 2, 14]])
    pooled = tower(x, g, hf_reference=True).pooler_output
    grad = torch.linspace(-1, 1, pooled.numel()).reshape_as(pooled).bfloat16()
    pooled.backward(grad)
    for t in (
        x,
        tower.vit.pos_embed.weight,
        tower.vit.patch_embed.proj.weight,
        tower.vit.blocks[0].attn.qkv.weight,
        tower.merger.linear_fc2.weight,
    ):
        assert t.grad is not None and torch.isfinite(t.grad).all() and t.grad.count_nonzero()
    solo = [
        tower(part, row[None], hf_reference=True).pooler_output
        for part, row in zip(x.split([24, 56]), g, strict=True)
    ]
    (solo_dx,) = torch.autograd.grad(torch.cat(solo), x, grad)
    assert_bits(x.grad, solo_dx)
