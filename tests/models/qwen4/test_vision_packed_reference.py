# SPDX-License-Identifier: Apache-2.0
"""Packed eager reference. CPU fixtures use no downloads or checkpoint files."""

from __future__ import annotations

from collections import defaultdict
from contextlib import ExitStack
from dataclasses import replace

import pytest
import torch

from rl_engine.models.qwen4.spec import Qwen4VisionSpec
from rl_engine.models.qwen4.vision_weights import tower_state_dict_to_hf
from tests.models.qwen4.hf526_env import ensure_transformers_526
from tests.models.qwen4.vision_reference_utils import PROFILE, SPEC, ReferenceTower, assert_bits


@pytest.fixture
def model():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(93)
        return ReferenceTower(replace(SPEC, depth=2)).bfloat16()


def pixels(g, seed):
    n = int(g.prod(1).sum())
    return (torch.rand(n, 1536, generator=torch.Generator().manual_seed(seed)) * 2 - 1).bfloat16()


@pytest.mark.parametrize(
    "seed,grid,separate",
    [
        (18, [[1, 4, 6], [1, 4, 14]], False),
        (57, [[1, 4, 6], [2, 2, 14]], False),
        (18, [[1, 4, 6], [1, 4, 14]], True),
        (57, [[1, 4, 6], [2, 2, 14]], True),
        (72, [[2, 2, 4], [1, 6, 2], [1, 2, 2]], False),
        (12, [[1, 2, 2]], False),
    ],
)
def test_packed_eager_all_gradients(model, seed, grid, separate):
    ensure_transformers_526()
    from transformers import Qwen4MoeVisionConfig, Qwen4MoeVisionModel

    cfg = Qwen4MoeVisionConfig.from_dict(dict(PROFILE, depth=2), attn_implementation="eager")
    with torch.random.fork_rng(devices=[]):
        hf = Qwen4MoeVisionModel(cfg).eval().bfloat16()
    hf.load_state_dict(tower_state_dict_to_hf(model.state_dict()), strict=True)
    model.eval()
    g = torch.tensor(grid)
    x = pixels(g, seed).requires_grad_()
    other = x.detach().clone().requires_grad_()

    def evaluate(forward, inputs):
        # Keep each video together. Concatenate before backward so shared
        # parameter gradients accumulate across the separate calls.
        parts = (
            zip(inputs.split(g.prod(1).tolist()), g.split(1), strict=True)
            if separate
            else [(inputs, g)]
        )
        outputs = [forward(part, row) for part, row in parts]
        return (
            torch.cat([o.last_hidden_state for o in outputs]),
            torch.cat([o.pooler_output for o in outputs]),
        )

    vit, actual = evaluate(model, x)
    ref_vit, ref = evaluate(lambda p, grid: hf(hidden_states=p, grid_thw=grid), other)
    assert_bits(vit, ref_vit)
    assert_bits(actual, ref)
    u = torch.randn(ref.shape, generator=torch.Generator().manual_seed(seed)).bfloat16()
    actual.backward(u)
    ref.backward(u)
    assert_bits(x.grad, other.grad)
    assert x.grad.count_nonzero()
    grads = tower_state_dict_to_hf({k: v.grad for k, v in model.named_parameters()})
    assert grads.keys() == dict(hf.named_parameters()).keys()
    for name, param in hf.named_parameters():
        assert_bits(grads[name], param.grad)


def test_joint_projections(model):
    grid = torch.tensor([[1, 4, 6], [2, 2, 14]])
    calls = defaultdict(list)
    with ExitStack() as stack:
        for name, layer in model.named_modules():
            if name.endswith((".proj", ".qkv", ".linear_fc1", ".linear_fc2")):
                stack.enter_context(
                    layer.register_forward_pre_hook(
                        lambda m, args, k=name: calls[k].append(len(args[0]))
                    )
                )
        model(pixels(grid, 57), grid)
    assert calls["vit.patch_embed.proj"] == [80]
    for i in range(2):
        for layer in ("attn.qkv", "attn.proj", "mlp.linear_fc1", "mlp.linear_fc2"):
            assert calls[f"vit.blocks.{i}.{layer}"] == [80]
    assert calls["merger.linear_fc1"] == calls["merger.linear_fc2"] == [20]


def test_frame_isolation(model):
    g = torch.tensor([[1, 4, 6], [2, 2, 14]])
    x = pixels(g, 57).requires_grad_()
    y = model(x, g)
    for start, end in [(0, 24), (24, 52), (52, 80)]:
        pooled = y.pooler_output[start // 4 : end // 4]
        (dx,) = torch.autograd.grad(pooled.sum(), x, retain_graph=True)
        assert dx[start:end].count_nonzero()
        assert not dx[:start].count_nonzero() and not dx[end:].count_nonzero()
        changed = x.detach().clone()
        changed[start:end].neg_()
        other = model(changed, g).pooler_output
        assert_bits(y.pooler_output[: start // 4], other[: start // 4])
        assert_bits(y.pooler_output[end // 4 :], other[end // 4 :])
        assert not torch.equal(pooled, other[start // 4 : end // 4])


def test_invalid_grid(model):
    g = torch.tensor([[1, 2, 2]])
    x = pixels(g, 18)
    with pytest.raises(ValueError, match="expects"):
        model(x[:1], g)
    with pytest.raises(ValueError):
        model(x, torch.tensor([[1, 1, 4]]))


def test_packed_frozen_encoder_trainable_merger(model):
    model.vit.eval().requires_grad_(False)
    g = torch.tensor([[1, 4, 6], [2, 2, 14]])
    out = model(pixels(g, 57), g)
    assert not out.last_hidden_state.requires_grad
    out.pooler_output.float().square().mean().backward()
    assert not model.vit.training and model.merger.training
    assert all(not p.requires_grad and p.grad is None for p in model.vit.parameters())
    for p in model.merger.parameters():
        assert p.requires_grad and p.grad is not None
        assert torch.isfinite(p.grad).all() and p.grad.count_nonzero()


@torch.no_grad()
def test_packed_two_image_float32_merger():
    """A 16 + 4 patch pack must project all five merged rows together."""
    ensure_transformers_526()
    from transformers import Qwen4MoeVisionConfig, Qwen4MoeVisionModel

    profile = dict(PROFILE, hidden_size=144, num_heads=2, intermediate_size=288)
    config = Qwen4MoeVisionConfig.from_dict(profile.copy(), attn_implementation="eager")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(14)
        tower = ReferenceTower(
            Qwen4VisionSpec.from_profile(profile),
        ).eval()
        hf = Qwen4MoeVisionModel(config).eval()
        x = torch.randn(20, 1536)
    hf.load_state_dict(tower_state_dict_to_hf(tower.state_dict()), strict=True)
    grid = torch.tensor([[1, 4, 4], [1, 2, 2]])
    expected = hf(hidden_states=x, grid_thw=grid)
    actual = tower(x, grid)
    assert torch.equal(actual.last_hidden_state, expected.last_hidden_state)
    assert torch.equal(actual.pooler_output, expected.pooler_output)
