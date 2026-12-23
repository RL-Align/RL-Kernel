# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

import hashlib
import json

import pytest
import torch
from torch import nn

from rl_engine.models.sana_video25.base_weight_loader import base_shapes
from rl_engine.models.sana_video25.lora_target_map import add_lora, target_names

pytestmark = pytest.mark.unit


def test_full_graph():
    """All 5,034 parameters have the name, shape, device and trainable flag that upstream's
    ``add_lora`` gives. The 2,540 of the adapter are trainable."""
    graph = nn.Module()
    for name, shape in base_shapes().items():
        *path, leaf = name.split(".")
        parent = graph
        for part in path:
            if not hasattr(parent, part):
                parent.add_module(part, nn.Module())
            parent = getattr(parent, part)
        parent.register_parameter(leaf, nn.Parameter(torch.empty(shape, device="meta")))
    add_lora(graph, target_names(), rank=32, alpha=32.0)
    rows = {name: [*p.shape, p.is_meta, p.requires_grad] for name, p in graph.named_parameters()}
    assert hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest() == (
        "cefb9ee5eb98ea3726570a3a2adce18311cf0ecb36bc38919452230e1d6833e1"
    )


@pytest.fixture(params=[torch.bfloat16, torch.float32])
def model(request):
    """Two projections and a norm, built and used with the compute dtype as the default dtype."""
    torch.manual_seed(0)
    torch.set_default_dtype(request.param)
    yield nn.Sequential(nn.Sequential(nn.Linear(64, 32), nn.LayerNorm(32)), nn.Linear(32, 8))
    torch.set_default_dtype(torch.float32)


def test_zero_delta(model):
    tokens = torch.randn(2, 1, 8, 64)
    expected = model(tokens)
    add_lora(model, ["0.0", "1"], rank=3, alpha=2.5)
    assert torch.equal(model(tokens), expected)


def test_nonzero_delta(model):
    """Output and gradients equal upstream's. Of all parameters, only the FP32 factors get one."""
    add_lora(model, ["0.0"], rank=3, alpha=2.5)
    layer = model[0][0]
    nn.init.normal_(layer.lora_b.weight)
    tokens = torch.randn(2, 8, 64, requires_grad=True)
    with torch.autocast("cpu", torch.bfloat16, enabled=tokens.dtype == torch.bfloat16):
        expected = layer.base(tokens) + layer.lora_b(layer.lora_a(tokens)) * (2.5 / 3)
    inputs = [tokens, layer.lora_a.weight, layer.lora_b.weight]
    cotangent = torch.randn_like(expected)
    # Only with a second use of the input does its gradient depend on the order of the calls.
    results = [
        (y, *torch.autograd.grad(y + tokens[..., :32], inputs, cotangent))
        for y in (layer(tokens), expected)
    ]
    assert all(map(torch.equal, *results))
    model(tokens).sum().backward()
    gradients = {name: p.grad for name, p in model.named_parameters() if p.grad is not None}
    shapes = {"0.0.lora_a.weight": (3, 64), "0.0.lora_b.weight": (32, 3)}
    assert {name: g.shape for name, g in gradients.items()} == shapes
    assert all(g.dtype == torch.float32 and g.any() for g in gradients.values())


def test_missing_name():
    with pytest.raises(AttributeError, match="q_proj"):
        add_lora(nn.Module(), ["q_proj"], rank=3, alpha=2.5)
