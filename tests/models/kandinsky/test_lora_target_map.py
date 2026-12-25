# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

import pytest
import torch
from torch import nn

from rl_engine.models.kandinsky.checkpoint import load_lite_manifest
from rl_engine.models.kandinsky.lora_target_map import add_lora, target_names

pytestmark = pytest.mark.unit


def test_target_names():
    """Six attention modules in each of the 32 paired blocks, four projections in each module."""
    modules = [f"{s}_dec_block.{kind}" for s in ("video", "audio") for kind in ("self", "cross")]
    modules += ["av_cross", "va_cross"]
    assert sorted(target_names()) == sorted(
        f"visual_transformer_blocks.{i}.{module}_attention.{leaf}"
        for i in range(32)
        for module in modules
        for leaf in ("to_query", "to_key", "to_value", "out_layer")
    )


def test_full_graph():
    """Of all 2,399 tensors and the factors, only the factors are trainable."""
    files = load_lite_manifest().component("transformer").files.values()
    shapes = {name: shape for pinned in files for name, (_, shape) in pinned.tensors.items()}
    graph = nn.Module()
    for name, shape in shapes.items():
        *path, leaf = name.split(".")
        parent = graph
        for part in path:
            if not hasattr(parent, part):
                parent.add_module(part, nn.Module())
            parent = getattr(parent, part)
        parent.register_parameter(leaf, nn.Parameter(torch.empty(shape, device="meta")))
    targets, factors = target_names(), {}
    add_lora(graph, targets)
    for name in targets:
        out, width = shapes[f"{name}.weight"]
        factors |= {f"{name}.lora_a.weight": (32, width), f"{name}.lora_b.weight": (out, 32)}
    parameters = dict(graph.named_parameters())
    assert len(parameters) == 2399 + 2 * 768 and all(p.is_meta for p in parameters.values())
    assert {n: p.shape for n, p in parameters.items() if p.requires_grad} == factors


@pytest.fixture(params=[torch.bfloat16, torch.float32], ids=["bf16", "fp32"])
def model(request):
    """Two projections and a norm, built and used with the compute dtype as the default dtype."""
    torch.manual_seed(0)
    torch.set_default_dtype(request.param)
    yield nn.Sequential(nn.Sequential(nn.Linear(64, 32), nn.LayerNorm(32)), nn.Linear(32, 8))
    torch.set_default_dtype(torch.float32)


def test_zero_delta(model):
    tokens = torch.randn(2, 8, 64)
    expected = model(tokens)
    add_lora(model, ["0.0", "1"])
    assert torch.equal(model(tokens), expected)
    assert model[0][0].scale == 1


def test_nonzero_delta(model):
    """The factors are rounded to the compute dtype. Only they get gradients, in FP32."""
    add_lora(model, ["0.0"], rank=3, alpha=2.5)
    layer = model[0][0]
    nn.init.normal_(layer.lora_b.weight)
    tokens = torch.randn(2, 8, 64)
    with torch.autocast("cpu", torch.bfloat16, enabled=tokens.dtype == torch.bfloat16):
        expected = layer.base(tokens) + layer.lora_b(layer.lora_a(tokens)) * (2.5 / 3)
    assert torch.equal(layer(tokens), expected)
    model(tokens).sum().backward()
    gradients = {name: p.grad for name, p in model.named_parameters() if p.grad is not None}
    assert gradients.keys() == {"0.0.lora_a.weight", "0.0.lora_b.weight"}
    assert all(g.dtype == torch.float32 and g.any() for g in gradients.values())


def test_missing_name():
    with pytest.raises(AttributeError, match="to_query"):
        add_lora(nn.Module(), ["to_query"])
