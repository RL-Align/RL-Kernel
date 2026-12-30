# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Positions, table and rotation against the text model of Transformers 4.57.3."""

from __future__ import annotations

import hashlib
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from rl_engine.ops.rope.interleaved_mrope import (
    interleaved_mrope_table,
    mrope_next_positions,
    mrope_prefix_positions,
    rotate_interleaved_mrope,
)

BF16 = torch.bfloat16
_SOURCE_SHA256 = "685b10cbc48556343df4e159199c5884d02db9ad227640f0f4fbe75ddf0b2a99"
_needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
_TABLE = {"theta": 5_000_000.0, "sections": (24, 20, 20)}
_IMAGE, _VIDEO, _START, _TEXT = 151655, 151656, 151652, 100
# torch 2.13.0+cpu can give inaccurate cosines when its first call runs on several threads.
torch.zeros(1).cos()


@pytest.fixture(scope="module")
def modeling():
    pytest.importorskip("transformers")
    modeling = pytest.importorskip("transformers.models.qwen3_vl.modeling_qwen3_vl")
    digest = hashlib.sha256(Path(modeling.__file__).read_bytes()).hexdigest()
    if digest != _SOURCE_SHA256:
        pytest.skip("needs the modeling_qwen3_vl.py of Transformers 4.57.3")
    return modeling


def _rotary(modeling, device):
    config = modeling.Qwen3VLTextConfig(
        hidden_size=4096,
        num_attention_heads=32,
        head_dim=128,
        rope_theta=5_000_000.0,
        rope_scaling={
            "rope_type": "default",
            "mrope_section": [24, 20, 20],
            "mrope_interleaved": True,
        },
    )
    return modeling.Qwen3VLTextRotaryEmbedding(config).to(device)


def _upstream_positions(modeling, valid, images, device):
    """``get_rope_index`` as the fork calls it: merged grids of the valid images only."""
    batch, total = valid.shape
    ids = torch.full((total,), _TEXT)
    for start, height, width in images:
        ids[start - 1] = _START
        ids[start : start + height * width] = _IMAGE
    ids = ids.expand(batch, -1).to(device)
    grids = [
        [1, 2 * height, 2 * width]
        for sample in valid
        for start, height, width in images
        if sample[start]
    ]
    grids = torch.tensor(grids or [[1, 2 * images[0][1], 2 * images[0][2]]], device=device)
    model = SimpleNamespace(
        config=SimpleNamespace(
            vision_config=SimpleNamespace(spatial_merge_size=2),
            image_token_id=_IMAGE,
            video_token_id=_VIDEO,
            vision_start_token_id=_START,
        )
    )
    return modeling.Qwen3VLModel.get_rope_index(model, ids, grids, None, valid.long().to(device))[0]


def _upstream_suffix(prefix, valid, tokens):
    """``_build_full_position_ids`` of ``modeling_lingbot_vla_v2.py`` at ``c1a56c5968d3``."""
    suffix = torch.ones(valid.shape[0], tokens, dtype=torch.bool, device=valid.device)
    prefix_offsets = prefix.masked_fill(~valid.unsqueeze(0), 0).amax(dim=(0, 2)) + 1
    suffix_1d = prefix_offsets[:, None] + torch.cumsum(suffix.long(), dim=1) - 1
    return suffix_1d.masked_fill(~suffix, 1).unsqueeze(0).expand(3, -1, -1)


def _masks(images, total, batch, seed):
    """Random cameras and random other tokens; the last 16 tokens are valid."""
    generator = torch.Generator().manual_seed(seed)
    valid = torch.rand(batch, total, generator=generator) < 0.7
    lengths = torch.randint(0, total, (batch // 2, 1), generator=generator)
    valid[: batch // 2] = torch.arange(total) >= lengths  # left padding
    valid[:, -16:] = True
    for start, height, width in images:
        camera = torch.rand(batch, 1, generator=generator) < 0.6
        valid[:, start - 1 : start + height * width + 1] = camera  # with its two boundary tokens
    valid[0, : total - 16] = False
    valid[1] = True
    return valid


@pytest.mark.parametrize(
    "images, total",
    [(((1, 8, 8), (67, 8, 8), (133, 8, 8)), 286), (((1, 4, 6), (27, 6, 2)), 60)],
    ids=["square", "not square"],
)
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=_needs_cuda)])
def test_live_positions_table_and_rotation(modeling, device, images, total):
    valid = _masks(images, total, 100, 0).to(device)
    expected_prefix = _upstream_positions(modeling, valid, images, device)
    prefix, following = mrope_prefix_positions(valid, images)
    assert torch.equal(prefix, expected_prefix)
    suffix = mrope_next_positions(following, 51)
    assert torch.equal(suffix, _upstream_suffix(expected_prefix, valid, 51))
    positions = torch.cat([prefix, suffix], -1)

    rotary = _rotary(modeling, device).to(BF16)  # the cast of the whole model
    probe = torch.empty(0, device=device, dtype=torch.float32)
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("high")  # as the policy of the fork sets it
    try:
        live_cos, live_sin = rotary(probe, positions)
        live_fp32 = _rotary(modeling, device)(probe, positions)[0]
    finally:
        torch.set_float32_matmul_precision(previous)
    cos, sin = interleaved_mrope_table(positions, **_TABLE)
    assert torch.equal(cos, live_cos) and torch.equal(sin, live_sin)
    assert not torch.equal(cos, live_fp32), "FP32 frequencies"
    switched = interleaved_mrope_table(positions, **_TABLE, frequency_dtype=torch.float32)
    assert torch.equal(switched[0], live_fp32)

    generator = torch.Generator().manual_seed(1)
    cos, sin, live_cos, live_sin = (t[:4] for t in (cos, sin, live_cos, live_sin))
    for heads in (32, 8):
        # The fork rotates [B, S, H, D]; we take the transposed view.
        shape = (4, positions.shape[-1], heads, 128)
        x, cotangent = (torch.randn(shape, generator=generator).to(device) for _ in range(2))
        leaf, live_leaf = x.clone().requires_grad_(), x.clone().requires_grad_()
        output = rotate_interleaved_mrope(leaf.transpose(1, 2), cos, sin).transpose(1, 2)
        live = modeling.apply_rotary_pos_emb(
            live_leaf, live_leaf, live_cos, live_sin, unsqueeze_dim=2
        )[0]
        assert torch.equal(output, live)
        (gradient,) = torch.autograd.grad(output, leaf, cotangent)
        (live_gradient,) = torch.autograd.grad(live, live_leaf, cotangent)
        assert torch.equal(gradient, live_gradient)
