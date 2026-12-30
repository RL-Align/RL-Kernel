# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
# Adapted from Kandinsky row 29 by abinzzz (c097ae0e).

import json

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file
from torch.nn import functional as F

from rl_engine.models.longcat_video_avatar.adapter_serialization import (
    load_lora,
    merge_lora,
    save_lora,
)
from rl_engine.models.longcat_video_avatar.distill_adapter_loader import (
    FACTOR_DIGESTS,
    DistillFactors,
)
from rl_engine.models.longcat_video_avatar.lora_target_map import (
    TRAINING_TARGETS,
    TrainingLoRA,
    build_training_lora,
)
from rl_engine.models.longcat_video_avatar.schedule_phase_plan import PHASES

BASE = "a" * 64
PROJ = "dit.blocks.0.attn.proj"


@pytest.fixture
def adapters():
    base = {name + ".weight": torch.ones(2, 2, dtype=torch.bfloat16) for name in TRAINING_TARGETS}
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(17)
        layers = build_training_lora(base)
        for layer in layers.values():
            torch.nn.init.normal_(layer.b, std=0.02)
        return layers


@torch.no_grad()
def test_round_trip(adapters, tmp_path):
    path, second = tmp_path / "train.safetensors", tmp_path / "second.safetensors"
    digest = save_lora(adapters, path, BASE, FACTOR_DIGESTS)
    params = {f"{k}.{n}": p for k, layer in adapters.items() for n, p in layer.named_parameters()}
    with safe_open(path, framework="pt") as file:
        settings = json.loads(file.metadata()["adapter"])
        assert settings["base_digest"] == BASE and settings["distill_digests"] == FACTOR_DIGESTS
        assert settings["rank"] == settings["alpha"] == 32 and settings["scale"] == 1
        assert settings["targets"] == list(TRAINING_TARGETS)
        assert set(file.keys()) == params.keys()
        for key, p in params.items():
            saved = file.get_tensor(key)
            assert saved.dtype == torch.float32 and torch.equal(saved, p)
            p.zero_()
    assert load_lora(adapters, path, BASE, FACTOR_DIGESTS) == digest
    assert save_lora(adapters, second, BASE, FACTOR_DIGESTS) == digest
    assert path.read_bytes() == second.read_bytes()


def test_invalid_training_factors(adapters, tmp_path):
    args = (tmp_path / "train.safetensors", BASE, FACTOR_DIGESTS)
    digest = save_lora(adapters, *args)
    layer = adapters[PROJ]
    meta = TrainingLoRA(torch.empty(2, 2, device="meta"))
    with pytest.raises(ValueError, match="meta"):
        load_lora(adapters | {PROJ: meta}, *args)
    size = layer.a.numel()
    flat = torch.empty(size + layer.b.numel())
    layer.a = torch.nn.Parameter(flat[:size].view_as(layer.a))
    layer.b = torch.nn.Parameter(flat[size - 1 : -1].view_as(layer.b))
    with pytest.raises(ValueError, match="shared"):
        load_lora(adapters, *args)
    layer.b = torch.nn.Parameter(flat[size:].view_as(layer.b))
    assert load_lora(adapters, *args) == digest
    layer.b = torch.nn.Parameter(layer.b[:, :-1].clone())
    with pytest.raises(ValueError, match="rank"):
        save_lora(adapters, *args)


@torch.no_grad()
def test_reject_before_copy(adapters, tmp_path):
    path = tmp_path / "train.safetensors"
    save_lora(adapters, path, BASE, FACTOR_DIGESTS)
    first = adapters[TRAINING_TARGETS[0]].a
    first.zero_()
    with pytest.raises(ValueError, match="identity"):
        load_lora(adapters, path, "b" * 64, FACTOR_DIGESTS)
    swapped = {"opsd": FACTOR_DIGESTS["dmd"], "dmd": FACTOR_DIGESTS["opsd"]}
    with pytest.raises(ValueError, match="identity"):
        load_lora(adapters, path, BASE, swapped)

    with safe_open(path, framework="pt") as file:
        tensors = {k: file.get_tensor(k).clone() for k in file.keys()}
        metadata = file.metadata()
    key = TRAINING_TARGETS[-1] + ".b"
    b = tensors[key]
    for bad, reason in ((b[:1], "shape"), (b.bfloat16(), "dtype"), (b + 1, "digest")):
        save_file(tensors | {key: bad}, path, metadata)
        with pytest.raises(ValueError, match=reason):
            load_lora(adapters, path, BASE, FACTOR_DIGESTS)
    tensors.pop(key)
    save_file(tensors, path, metadata)
    with pytest.raises(ValueError, match="missing"):
        load_lora(adapters, path, BASE, FACTOR_DIGESTS)
    assert not first.any()


@torch.no_grad()
def test_merge_keeps_phase_switch(adapters):
    layer = adapters[PROJ]
    layer.a.zero_()[[0, -1], 0] = 1
    layer.b.zero_()[:, 0] = 2**-7
    weight = torch.ones(2, 2, dtype=torch.bfloat16)
    x = torch.tensor([1, -1], dtype=torch.bfloat16)
    before = merge_lora(weight, layer)
    old = layer(x)
    # Above one, only the first of these two changes survives BF16 rounding.
    layer.b[:, -1] = torch.tensor([2**-7, 2**-9])
    merged = merge_lora(weight, layer)
    assert merged.dtype == weight.dtype and (weight == 1).all()
    assert torch.equal(merged - before, torch.tensor([[2**-7, 0], [0, 0]]))
    assert torch.equal(layer(x) - old, torch.tensor([2**-7, 2**-9]))
    down = torch.zeros(128, 2, dtype=x.dtype)
    down[0, 0] = 1
    up = torch.zeros(2, 128, dtype=x.dtype)
    up[:, 0] = 1 / 16
    phases = {"dmd": DistillFactors(down, (up,)), "opsd": DistillFactors(down, (-up,))}
    for step, offset in ((3, 1 / 32), (4, -1 / 32)):
        frozen = phases[PHASES[step]].delta(x)
        unmerged = F.linear(x, weight) + frozen + layer(x)
        fused = F.linear(x, merged) + frozen
        assert torch.equal(unmerged, torch.tensor([2**-6, 5 * 2**-9]) + offset)
        assert torch.equal(fused, torch.tensor([2**-6, 2**-7]) + offset)

    # Rounding BA before the addition would turn this into a tie at one.
    layer.b[0, -1] = 2**-8 + 2**-18
    layer.b[0, 0] = 0
    with torch.autocast("cpu", dtype=torch.bfloat16):
        assert merge_lora(weight, layer)[0, 0] == 1 + 2**-7
