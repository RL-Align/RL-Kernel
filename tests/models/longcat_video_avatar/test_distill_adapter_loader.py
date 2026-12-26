# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

import shutil

import pytest
import torch
from safetensors.torch import save_file
from torch import nn
from torch.nn import functional as F

from rl_engine.models.longcat_video_avatar import distill_adapter_loader as loader
from rl_engine.models.longcat_video_avatar.checkpoint_identity import (
    ADAPTER_PATHS,
    CHECKPOINT,
    _file_sha256,
    _layout_sha256,
)


def pin(root, monkeypatch, role, state):
    name = ADAPTER_PATHS[role]
    path = root / name
    path.parent.mkdir(exist_ok=True)
    save_file(state, path)
    entry = {"sha256": _file_sha256(path), "layout_sha256": _layout_sha256(path)}
    monkeypatch.setitem(CHECKPOINT["avatar"]["files"], name, entry)


@pytest.fixture
def block(tmp_path, monkeypatch):
    def linear(parts=1):
        return nn.Linear(4, 4 * parts, bias=False)

    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(17)
        layer = nn.Module()
        layer.attn = nn.ModuleDict(dict(qkv=linear(3), proj=linear()))
        layer.cross_attn = nn.ModuleDict(dict(q_linear=linear(), kv_linear=linear(2)))
        layer.ffn = nn.ModuleDict(dict(w1=linear(), w2=linear(), w3=linear()))
        model = nn.Module()
        model.blocks = nn.ModuleList([layer])
        base = {f"dit.{k}": w for k, w in model.state_dict().items()}
        state = {}
        for key, w in model.state_dict().items():
            prefix = ("lora." + key.removesuffix(".weight")).replace(".", "___lorahyphen___")
            n = w.size(0) // 4
            state[f"{prefix}.alpha_scale"] = torch.tensor(0.5)
            state[f"{prefix}.lora_down.weight"] = torch.randn(128 * n, 4)
            for i in range(n):
                suffix = "" if n == 1 else f".blocks.{i}"
                state[f"{prefix}.lora_up{suffix}.weight"] = torch.randn(4, 128)
    assert len(loader.DISTILL_TARGETS) == 48 * 7
    targets = {k: v for k, v in loader.DISTILL_TARGETS.items() if k.startswith("dit.blocks.0.")}
    monkeypatch.setattr(loader, "DISTILL_TARGETS", targets)
    # The roles share a layout but produce opposite deltas.
    opsd = {k: -v if k.endswith("lora_down.weight") else v for k, v in state.items()}
    pin(tmp_path, monkeypatch, "dmd", state)
    pin(tmp_path, monkeypatch, "opsd", opsd)
    return model, base, state, opsd


def test_split_factors_and_frozen_base(block, tmp_path):
    _, base, state, _ = block
    before = {k: w.clone() for k, w in base.items()}
    factors = loader.load_distill_adapter(tmp_path, "dmd", base)
    opsd = loader.load_distill_adapter(tmp_path, "opsd", base)
    assert factors.keys() == opsd.keys() == {k.removesuffix(".weight") for k in base}
    x = torch.arange(8, dtype=torch.bfloat16).view(2, 4)
    for name, f in factors.items():
        assert (f.rank, f.alpha) == (128, 64)
        assert all(t.dtype == x.dtype and not t.requires_grad for t in (f.down, *f.up))
        assert torch.equal(before[name + ".weight"], base[name + ".weight"])
        prefix = name.replace("dit.", "lora.").replace(".", "___lorahyphen___")
        down = state[prefix + ".lora_down.weight"].bfloat16()
        up = [state[k].bfloat16() for k in sorted(state) if k.startswith(prefix + ".lora_up")]
        parts = [F.linear(F.linear(x, d), u) for d, u in zip(down.split(128), up, strict=True)]
        expected = torch.cat(parts, -1) * 0.5
        assert torch.equal(f.delta(x), expected)
        assert torch.equal(opsd[name].delta(x), -expected)
    digest = loader.factor_digest(factors)
    assert digest == loader.factor_digest(dict(reversed(factors.items())))
    assert digest != loader.factor_digest(opsd)  # Only the down factors differ.
    factors["dit.blocks.0.attn.qkv"].up[2].zero_()
    assert digest != loader.factor_digest(factors)
    del factors["dit.blocks.0.ffn.w1"]
    with pytest.raises(ValueError, match="complete"):
        loader.factor_digest(factors)


@torch.random.fork_rng(devices=[])
def test_vendor_outputs(block, tmp_path):
    vendor = pytest.importorskip("longcat_video.modules.lora_utils")
    model, base, _, state = block
    factors = loader.load_distill_adapter(tmp_path, "opsd", base)
    net = vendor.create_lora_network(model, state, 1.0, 128, 64)
    net.load_state_dict(state, strict=True)
    net.bfloat16()
    assert len(net.loras) == len(factors) == 7
    x = torch.arange(8, dtype=torch.bfloat16).view(2, 4)
    for layer in net.loras:
        name = layer.lora_name.replace(net.LORA_HYPHEN, ".").replace("lora.", "dit.")
        ref = layer.lora_up(layer.lora_down(x)) * layer.alpha_scale
        assert torch.equal(factors[name].delta(x), ref)


def test_reject_swapped_and_missing(block, tmp_path, monkeypatch):
    _, base, state, _ = block
    shutil.copyfile(tmp_path / ADAPTER_PATHS["dmd"], tmp_path / ADAPTER_PATHS["opsd"])
    with pytest.raises(ValueError, match="SHA-256"):
        loader.load_distill_adapter(tmp_path, "opsd", base)
    missing = "dit.blocks.0.ffn.w3.weight"
    with pytest.raises(ValueError, match="missing base target"):
        loader.load_distill_adapter(
            tmp_path, "dmd", {k: v for k, v in base.items() if k != missing}
        )
    scale = next(k for k in state if k.endswith("alpha_scale"))
    pin(tmp_path, monkeypatch, "dmd", {**state, scale: torch.tensor(1.0)})
    with pytest.raises(ValueError, match="wrong alpha"):
        loader.load_distill_adapter(tmp_path, "dmd", base)
    del state[next(k for k in state if k.endswith("blocks.2.weight"))]
    pin(tmp_path, monkeypatch, "dmd", state)
    with pytest.raises(ValueError, match="lora_up.blocks.2"):
        loader.load_distill_adapter(tmp_path, "dmd", base)
