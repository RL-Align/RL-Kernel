# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

import pytest
import torch
from torch.nn import functional as F

from rl_engine.models.longcat_video_avatar.base_weight_loader import native_key
from rl_engine.models.longcat_video_avatar.lora_target_map import (
    TRAINING_TARGETS,
    build_training_lora,
)


@torch.random.fork_rng(devices=[])
def test_training_inventory_and_zero_delta():
    torch.random.default_generator.manual_seed(17)
    # Generate the row 09 weight names independently, including frozen FFN and norms.
    # Reduced (out, in) shapes. Only audio KV consumes the narrower audio features.
    shapes = {
        "attn.qkv": (18, 6),
        "attn.proj": (6, 6),
        "cross_attn.q_linear": (6, 6),
        "cross_attn.kv_linear": (12, 6),
        "cross_attn.proj": (6, 6),
        "audio_cross_attn.q_linear": (6, 6),
        "audio_cross_attn.kv_linear": (12, 3),
        "audio_cross_attn.proj": (6, 6),
    }
    base = {
        native_key("dit", f"blocks.{i}.{key}.weight"): torch.randn(shape, requires_grad=True)
        for i in range(48)
        for key, shape in shapes.items()
    }
    expected = {name.removesuffix(".weight") for name in base}
    base["dit.blocks.0.ffn.w1.weight"] = torch.randn(8, 6, requires_grad=True)
    base["dit.blocks.0.attn.q_norm.weight"] = torch.ones(4, requires_grad=True)
    adapters = build_training_lora(base)
    assert len(adapters) == 384 and adapters.keys() == expected
    assert not any(w.requires_grad for w in base.values())
    x = torch.randn(2, 6, dtype=torch.bfloat16)
    for name, delta in adapters.items():
        out_features, in_features = base[name + ".weight"].shape
        assert delta.rank == delta.alpha == 32
        assert delta.a.shape == (32, in_features)
        assert delta.b.shape == (out_features, 32)
        assert all(p.requires_grad and p.dtype == torch.float32 for p in delta.parameters())
        assert not delta(x[:, :in_features]).any()

    # A nonzero B exposes the scale, cast order and gradient path to both factors.
    delta = adapters["dit.blocks.0.audio_cross_attn.kv_linear"]
    torch.nn.init.normal_(delta.b)
    x = x[:, :3]
    y = delta(x)
    assert y.dtype == x.dtype
    assert torch.equal(y, F.linear(F.linear(x, delta.a.bfloat16()), delta.b.bfloat16()))
    for grad in torch.autograd.grad(y.sum(), (delta.a, delta.b)):
        assert grad.dtype == torch.float32 and grad.isfinite().all() and grad.any()

    del base["dit.blocks.0.audio_cross_attn.kv_linear.weight"]
    with pytest.raises(KeyError, match="audio_cross_attn.kv_linear"):
        build_training_lora(base)


def test_wrong_target_map():
    wrong = (*TRAINING_TARGETS[:-1], "dit.blocks.47.ffn.w1")
    duplicate = (*TRAINING_TARGETS, TRAINING_TARGETS[0])
    for targets in (wrong, duplicate):
        with pytest.raises(ValueError, match="targets"):
            build_training_lora({}, targets)
