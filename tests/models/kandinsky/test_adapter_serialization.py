# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Saving, loading and merging a small adapter (RFC #1209 row 29)."""

import json

import pytest
import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from torch import nn

from rl_engine.models.kandinsky.adapter_serialization import load_lora, merge_lora, save_lora
from rl_engine.models.kandinsky.lora_target_map import LoRALinear, add_lora

pytestmark = pytest.mark.unit
BASE = "a" * 64
TARGETS = ["2.to_query", "10.to_query"]
FACTORS = [f"{name}.{x}.weight" for name in sorted(TARGETS) for x in ("lora_a", "lora_b")]


def fill(model, bits):
    """Set the trainable parameters to multiples of ``2**-bits`` between -1 and 1."""
    rng = torch.Generator().manual_seed(0)
    for p in model.parameters():
        if p.requires_grad:
            p.data.copy_(torch.randint(1 - 2**bits, 2**bits, p.shape, generator=rng) / 2**bits)


def make_base(bits=10):
    """Two targets and another layer, whose name shares ``.l``, ``or`` and ``a_`` with a factor."""
    layers = {"2": "to_query", "10": "to_query", "va_transformer_blocks": "linear"}
    model = nn.ModuleDict()
    for block, layer in layers.items():
        model[block] = nn.ModuleDict({layer: nn.Linear(8, 4, dtype=torch.bfloat16)})
    fill(model, bits)
    return model


def make_model(bits=10):
    """The base with an adapter. BF16 does not hold a factor with 10 bits."""
    model = make_base(bits)
    add_lora(model, TARGETS, rank=2, alpha=3)
    fill(model, bits)
    return model


def merged_weights(model):
    """The base weight plus 1.5 BA in FP64."""
    state = model.state_dict()
    return {
        name: state[f"{name}.base.weight"].double()
        + 1.5 * state[f"{name}.lora_b.weight"].double() @ state[f"{name}.lora_a.weight"].double()
        for name in TARGETS
    }


@pytest.fixture
def path(tmp_path):
    path = tmp_path / "lora.safetensors"
    save_lora(make_model().state_dict(), path, 2, 3, BASE)
    return path


def read_file(path):
    with safe_open(path, "pt") as file:
        return load_file(path), json.loads(file.metadata()["adapter"])


def test_reload(path):
    """A fresh model gets every factor back. Its own file has the same bytes."""
    model, second = make_base(), path.with_name("second.safetensors")
    adapter = load_lora(model, TARGETS, path, BASE)
    assert save_lora(model.state_dict(), second, adapter.rank, adapter.alpha, BASE) == adapter
    assert second.read_bytes() == path.read_bytes()
    torch.testing.assert_close(model.state_dict(), make_model().state_dict(), rtol=0, atol=0)
    assert model.get_submodule(TARGETS[0]).scale == 1.5


def test_file_format(path):
    """The digest is pinned, because a file with another one cannot be loaded any more."""
    state, (factors, settings) = make_model().state_dict(), read_file(path)
    torch.testing.assert_close(factors, {name: state[name] for name in FACTORS}, rtol=0, atol=0)
    assert settings == {
        "kind": "lora",
        "base_digest": BASE,
        "adapter_digest": "7c5e788ba54bb7c0ebe1305556f3faecb0c5b99800aa65d675236f6da64dd2d9",
        "rank": 2,
        "alpha": 3.0,
        "scale": 1.5,
        "merge_mode": "unmerged",
        "target_modules": sorted(TARGETS),
    }


def test_digest(tmp_path):
    """It covers the base, rank, alpha, the names and every factor, but not their order."""
    path, state = tmp_path / "lora.safetensors", make_model().state_dict()
    renamed = {name.replace("10.", "head."): tensor for name, tensor in state.items()}
    changed = [state | {name: state[name].nextafter(torch.tensor(2.0))} for name in FACTORS]
    adapters = [
        save_lora(state, path, 2, 3, BASE),
        save_lora(dict(reversed(state.items())), path, 2, 3, BASE),
        save_lora(state, path, 2, 3, "0" * 64),
        save_lora(state, path, 1, 3, BASE),
        save_lora(state, path, 2, 4, BASE),
        *(save_lora(other, path, 2, 3, BASE) for other in (renamed, *changed)),
    ]
    assert len({adapter.adapter_digest for adapter in adapters}) == len(adapters) - 1


@pytest.mark.parametrize("other", ["0" * 64, "f" * 64])
def test_other_base(path, other):
    """A05: an adapter of another base is refused before it changes the model."""
    model = make_base()
    with pytest.raises(ValueError) as error:
        load_lora(model, TARGETS, path, other)
    assert str(error.value) == f"lora.safetensors was trained on {BASE}, not {other}"
    assert not any(isinstance(layer, LoRALinear) for layer in model.modules())


@pytest.mark.parametrize(
    "names",
    [
        FACTORS[:1],
        FACTORS[-1:],
        FACTORS,
        [FACTORS[0], "head.lora_a.weight"],
        ["2.to_query.base.weight"],
    ],
)
def test_other_factors(path, names):
    """Missing factors, one missing and one extra, and a base weight are refused."""
    factors, settings = read_file(path)
    for name in names:
        if factors.pop(name, None) is None:
            factors[name] = torch.zeros(4, 8)
    save_file(factors, path, {"adapter": json.dumps(settings)})
    with pytest.raises(ValueError) as error:
        load_lora(make_base(), TARGETS, path, BASE)
    assert str(error.value) == f"lora.safetensors has missing or extra factors: {names[:3]}"


def test_other_targets(path):
    """The caller decides which layers get an adapter, not the file."""
    with pytest.raises(ValueError, match="has missing or extra factors"):
        load_lora(make_base(), TARGETS[:1], path, BASE)


@pytest.mark.parametrize(
    "key, value, message",
    [
        ("rank", 3, "size mismatch for 2.to_query.lora_a.weight"),
        ("alpha", 4, "^lora.safetensors differs from the export$"),
        ("scale", 2, "^lora.safetensors differs from the export$"),
        *((name, None, "^lora.safetensors differs from the export$") for name in FACTORS),
    ],
)
def test_changed_file(path, key, value, message):
    factors, settings = read_file(path)
    if value is None:
        factors[key].view(-1)[-1] += 1
    else:
        settings[key] = value
    save_file(factors, path, {"adapter": json.dumps(settings)})
    with pytest.raises((ValueError, RuntimeError), match=message):
        load_lora(make_base(), TARGETS, path, BASE)


def test_bf16_factors(tmp_path):
    """Factors that were cast to BF16 before the export are refused."""
    path = tmp_path / "lora.safetensors"
    save_lora(make_model(bits=1).bfloat16().state_dict(), path, 2, 3, BASE)
    with pytest.raises(ValueError, match="differs from the export"):
        load_lora(make_base(), TARGETS, path, BASE)


def test_merged_weight():
    """The sum is rounded once. FP32 holds it, so every machine gets the same bits."""
    model, expected = make_model(), make_base().state_dict()
    for name, weight in merged_weights(model).items():
        expected[f"{name}.weight"] = weight.bfloat16()
    merge_lora(model)
    torch.testing.assert_close(model.state_dict(), expected, rtol=0, atol=0)
    assert not any(p.requires_grad for p in model.parameters())


def test_merged_output():
    """BF16 holds all numbers here, so both modes give the result of FP64."""
    model = make_model(bits=1)
    weights = merged_weights(model)
    tokens = torch.randint(-1, 2, (16, 8), generator=torch.Generator().manual_seed(0)).bfloat16()
    unmerged = {name: model.get_submodule(name)(tokens) for name in TARGETS}
    merge_lora(model)
    for name, weight in weights.items():
        layer = model.get_submodule(name)
        expected = F.linear(tokens.double(), weight, layer.bias.double())
        assert torch.equal(unmerged[name], expected)
        assert torch.equal(layer(tokens), expected)


@pytest.mark.parametrize("update, merged_update", [(2**-7, 2**-7), (2**-9, 0)])
def test_small_update(update, merged_update):
    """BF16 has steps of ``2**-7`` above 1. Only the unmerged output keeps a smaller update."""
    model = nn.ModuleDict({"to_query": nn.Linear(2, 1, bias=False, dtype=torch.bfloat16)})
    add_lora(model, ["to_query"], rank=1, alpha=1)
    for p, values in zip(model.parameters(), ([1, 1], [1, 0], [update])):  # base, A and B
        p.data.copy_(torch.tensor(values))
    tokens = torch.tensor([1, -1], dtype=torch.bfloat16)  # the base output is 0
    assert model["to_query"](tokens) == update
    merge_lora(model)
    assert model["to_query"](tokens) == merged_update
