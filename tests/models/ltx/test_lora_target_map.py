# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Row 24 tests. Only the one with the pinned trainer needs ``LTX2_REF``, as for row 25's tests."""

import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from rl_engine.models.ltx.lora_target_map import LoRALinear, add_lora, target_names
from rl_engine.models.ltx.weight_loader import INVENTORY, component_tensors
from tests.models.ltx.test_latent_flow_objective import ltx_ref, trainer_path  # noqa: F401

pytestmark = pytest.mark.unit


def test_target_names():
    """PEFT compares only the ends of the names, which 64 text connector projections share."""
    ends = (".to_q.weight", ".to_k.weight", ".to_v.weight", ".to_out.0.weight")
    matches = {
        component: [name for name in component_tensors(component) if name.endswith(ends)]
        for component in INVENTORY
    }
    counts = {component: len(names) for component, names in matches.items() if names}
    assert counts == {"transformer": 1152, "text_connectors": 64}
    assert [f"{name}.weight" for name in target_names()] == matches["transformer"]


def test_pinned_trainer(trainer_path):  # noqa: F811
    """The pinned trainer selects the same modules, in a transformer without the connectors."""
    import yaml
    from ltx_core.model.transformer.model import LTXModel
    from ltx_trainer.training_strategies.flexible.strategy import FlexibleStrategy
    from ltx_trainer.training_strategies.shared_config import LoraConfig

    path = Path(os.environ["LTX2_REF"], "packages/ltx-trainer/configs/t2v_lora.yaml")
    lora = LoraConfig(**yaml.safe_load(path.read_text())["training_strategy"]["lora"])
    strategy = SimpleNamespace(config=SimpleNamespace(lora=lora))
    with torch.device("meta"):
        model = FlexibleStrategy._setup_lora(strategy, LTXModel())
    assert sorted(model.targeted_module_names) == sorted(target_names())
    assert (lora.rank, lora.alpha, lora.dropout) == (32, 32, 0)


@pytest.fixture(params=[torch.bfloat16, torch.float32], ids=["bf16", "fp32"])
def model(request):
    """Two projections and a norm, built and used with the compute dtype as the default dtype."""
    torch.manual_seed(0)
    torch.set_default_dtype(request.param)
    yield nn.Sequential(nn.Sequential(nn.Linear(64, 48), nn.LayerNorm(48)), nn.Linear(48, 8))
    torch.set_default_dtype(torch.float32)


def test_zero_delta(model):
    """Only FP32 factors of rank 32 are trainable. At first they do not change the output."""
    tokens = torch.randn(2, 8, 64)
    expected = model(tokens)
    add_lora(model, ["0.0", "1"])
    assert torch.equal(model(tokens), expected)
    trainable = {name: p for name, p in model.named_parameters() if p.requires_grad}
    assert {name: p.shape for name, p in trainable.items()} == {
        "0.0.lora_a.weight": (32, 64),
        "0.0.lora_b.weight": (48, 32),
        "1.lora_a.weight": (32, 48),
        "1.lora_b.weight": (8, 32),
    }
    assert all(p.dtype == torch.float32 for p in trainable.values())
    assert model[1].scale == 1


def test_nonzero_delta(model):
    """Output and gradients are those of PEFT's formula with plain layers."""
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
        (y, *torch.autograd.grad(y + tokens[..., :48], inputs, cotangent))
        for y in (layer(tokens), expected)
    ]
    assert all(map(torch.equal, *results)) and all(result.any() for result in results[0])


def test_factor_device():
    """The factors are made where the base is, here on the device without storage."""
    layer = LoRALinear(nn.Linear(4, 4, device="meta"), rank=2, alpha=2)
    assert all(p.is_meta for p in layer.parameters())


def test_missing_name():
    with pytest.raises(AttributeError, match="to_q"):
        add_lora(nn.Module(), ["to_q"])
