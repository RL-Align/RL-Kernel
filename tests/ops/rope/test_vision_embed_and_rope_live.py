# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Patch layer, positions and 2D rotation against the vision tower of Transformers 4.57.3."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest
import torch

from rl_engine.contracts.numerical import load_contract, resolve_tolerance
from rl_engine.ops.embedding.patch_position_embed import grid_position_embed, patch_position_embed
from rl_engine.ops.rope.grid_rotary import (
    bf16_inverse_frequencies,
    grid_rotary_table,
    rotate_split_half,
)

BF16 = torch.bfloat16
_SOURCE_SHA256 = "685b10cbc48556343df4e159199c5884d02db9ad227640f0f4fbe75ddf0b2a99"
_needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


@pytest.fixture(scope="module")
def modeling():
    pytest.importorskip("transformers")
    modeling = pytest.importorskip("transformers.models.qwen3_vl.modeling_qwen3_vl")
    digest = hashlib.sha256(Path(modeling.__file__).read_bytes()).hexdigest()
    if digest != _SOURCE_SHA256:
        pytest.skip("needs the modeling_qwen3_vl.py of Transformers 4.57.3")
    return modeling


def _tower(modeling, device):
    config = modeling.Qwen3VLVisionConfig(
        depth=1,
        hidden_size=1024,
        intermediate_size=64,
        num_heads=16,
        out_hidden_size=64,
        patch_size=16,
        temporal_patch_size=2,
        spatial_merge_size=2,
        num_position_embeddings=2304,
        deepstack_visual_indexes=[],
    )
    config._attn_implementation = "eager"
    torch.manual_seed(0)
    tower = modeling.Qwen3VLVisionModel._from_config(config)
    torch.nn.init.normal_(tower.patch_embed.proj.weight, 0, 2 / 1536**0.5)
    torch.nn.init.normal_(tower.patch_embed.proj.bias, 0, 0.3)
    torch.nn.init.normal_(tower.pos_embed.weight, 0, 0.2)
    return tower.to(dtype=BF16).to(device)


@torch.no_grad()
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=_needs_cuda)])
@pytest.mark.parametrize("grid", [(16, 16), (8, 100)])
def test_live_tower(modeling, device, grid):
    tower = _tower(modeling, device)
    images, count = 3, grid[0] * grid[1]
    grid_thw = torch.tensor([[1, *grid]] * images, device=device)
    generator = torch.Generator().manual_seed(1)
    patches = torch.randn(images, count, 1536, generator=generator).mul(0.5).to(device, BF16)
    seen = {}

    def first_layer(_, args, kwargs):
        seen["hidden"], (seen["cos"], seen["sin"]) = args[0], kwargs["position_embeddings"]

    tower.blocks[0].register_forward_pre_hook(first_layer, with_kwargs=True)
    tower(patches.flatten(0, 1), grid_thw)

    table = tower.pos_embed.weight
    positions = grid_position_embed(table, grid)
    assert torch.equal(positions.repeat(images, 1), tower.fast_pos_embed_interpolate(grid_thw))

    frequencies = bf16_inverse_frequencies(32).to(device)
    assert torch.equal(frequencies, tower.rotary_pos_emb.inv_freq)
    cos, sin = grid_rotary_table(frequencies, grid)
    assert torch.equal(cos.repeat(images, 1), seen["cos"])
    assert torch.equal(sin.repeat(images, 1), seen["sin"])

    q, k = torch.randn(2, images * count, 16, 64, generator=generator).to(device, BF16)
    live = modeling.apply_rotary_pos_emb_vision(q, k, seen["cos"], seen["sin"])
    for x, expected in zip((q, k), live):
        rotated = rotate_split_half(x.unflatten(0, (images, count)), cos, sin)
        assert torch.equal(rotated.flatten(0, 1), expected)

    tower.rotary_pos_emb = modeling.Qwen3VLVisionRotaryEmbedding(32).to(device)
    tower(patches.flatten(0, 1), grid_thw)
    assert seen["cos"].dtype == torch.float32
    assert not torch.equal(cos.repeat(images, 1), seen["cos"].to(BF16)), "FP32 table"
    assert not torch.equal(sin.repeat(images, 1), seen["sin"].to(BF16)), "FP32 table"

    if device == "cuda":
        weight, bias = tower.patch_embed.proj.weight, tower.patch_embed.proj.bias
        tier = resolve_tolerance(
            load_contract(), judgment="forward_accuracy", op_class="reduction", dtype=BF16
        )

        def within_tier(actual):
            reference = seen["hidden"].double()
            error = (actual.flatten(0, 1).double() - reference).abs()
            return bool((error <= tier.atol + tier.rtol * reference.abs()).all())

        hidden = patch_position_embed(patches, weight, bias, table, grid)
        assert within_tier(hidden)
        no_bias = patch_position_embed(patches, weight, bias * 0, table, grid)
        for wrong in (hidden * 0, hidden * 0.5, hidden * 1.1, no_bias):
            assert not within_tier(wrong)
