# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

import hashlib

import pytest
import torch
from safetensors.torch import save

from rl_engine.models.longcat_video_avatar import base_weight_loader as loader
from rl_engine.models.longcat_video_avatar.checkpoint_identity import (
    CHECKPOINT,
    _layout_sha256,
    verify_component,
)


def pin(root, monkeypatch, snapshot, name, tensors):
    path = root / name
    path.parent.mkdir(exist_ok=True)
    data = save(tensors)
    path.write_bytes(data)
    entry = {
        "sha256": hashlib.sha256(data).hexdigest(),
        "layout_sha256": _layout_sha256(path),
    }
    monkeypatch.setitem(CHECKPOINT[snapshot]["files"], name, entry)
    return path


@pytest.fixture
def dit(tmp_path, monkeypatch):
    monkeypatch.setitem(CHECKPOINT["avatar"], "files", {})
    keys = ["x_embedder", "t_embedder", "y_embedder", "final_layer", "audio_proj"]
    layers = {f"{key}.weight": torch.tensor([float(i)]) for i, key in enumerate(keys)}
    pin(tmp_path, monkeypatch, "avatar", "base_model/a.safetensors", layers)
    blocks = {f"blocks.{i}.attn.qkv.weight": torch.full((3, 1), float(i)) for i in range(48)}
    return pin(tmp_path, monkeypatch, "avatar", "base_model/b.safetensors", blocks), blocks


def test_load_dit_shards_without_adapters(dit, tmp_path):
    weights = loader.load_base_weights(tmp_path, "dit")
    assert len(weights) == 53
    assert weights["dit.blocks.47.attn.qkv.weight"].tolist() == [[47.0]] * 3
    assert weights["dit.t_embedder.weight"].item() == 1
    assert weights["dit.y_embedder.weight"].item() == 2
    assert weights["dit.final_layer.weight"].item() == 3
    assert all(t.dtype == torch.bfloat16 for t in weights.values())
    with pytest.raises(ValueError, match="not a base"):
        loader.load_base_weights(tmp_path, "dmd")


@pytest.mark.parametrize("change", ["missing", "extra", "shape", "value"])
def test_verify_last_shard_before_loading_any_weight(dit, tmp_path, monkeypatch, change):
    path, blocks = dit
    key = "blocks.47.attn.qkv.weight"
    if change == "missing":
        del blocks[key]
    elif change == "extra":
        blocks["unexpected"] = torch.zeros(1)
    elif change == "shape":
        blocks[key] = blocks[key].T.contiguous()
    else:
        blocks[key].zero_()
    path.write_bytes(save(blocks))
    monkeypatch.setattr(
        loader, "_read_shard", lambda *args: pytest.fail("read before verification")
    )
    with pytest.raises(ValueError, match="SHA-256" if change == "value" else "layout"):
        loader.load_base_weights(tmp_path, "dit")


@pytest.mark.parametrize(
    "component, key",
    [("vae", "quant_conv.weight"), ("text_encoder", "shared.weight")],
)
def test_video_component(component, key, tmp_path, monkeypatch):
    monkeypatch.setitem(CHECKPOINT["video"], "files", {})
    pin(tmp_path, monkeypatch, "video", f"{component}/a.safetensors", {key: torch.ones(2)})
    weights = loader.load_base_weights(tmp_path, component)
    assert list(weights) == [f"{component}.{key}"]


def test_whisper_encoder_and_extractor(tmp_path, monkeypatch):
    files = CHECKPOINT["avatar"]["files"]
    folder = "whisper-large-v3"
    assert f"{folder}/preprocessor_config.json" in files
    monkeypatch.setitem(CHECKPOINT["avatar"], "files", {})
    tensors = {
        "model.encoder.conv1.weight": torch.ones(2).half(),
        "model.decoder.x": torch.zeros(1),
    }
    path = pin(tmp_path, monkeypatch, "avatar", f"{folder}/model.safetensors", tensors)
    assert verify_component(tmp_path, "whisper") == (path,)
    weights = loader.load_base_weights(tmp_path, "whisper")
    assert list(weights) == ["whisper.encoder.conv1.weight"]
    assert weights["whisper.encoder.conv1.weight"].dtype == torch.float32
