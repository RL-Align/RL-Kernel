# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

import hashlib

import pytest
import torch
from safetensors.torch import save

from rl_engine.models.longcat_video_avatar.checkpoint_identity import (
    ADAPTER_PATHS,
    CHECKPOINT,
    verify_checkpoint,
)


def test_release_inventory():
    assert CHECKPOINT["avatar"]["files"].keys() == {
        *(f"base_model/diffusion_pytorch_model-{i:05}-of-00006.safetensors" for i in range(1, 7)),
        "base_model/diffusion_pytorch_model.safetensors.index.json",
        "base_model/config.json",
        *ADAPTER_PATHS.values(),
        "scheduler/scheduler_config.json",
        "whisper-large-v3/config.json",
        "whisper-large-v3/model.safetensors",
        "whisper-large-v3/preprocessor_config.json",
    }
    assert CHECKPOINT["video"]["files"].keys() == {
        *(f"text_encoder/model-{i:05}-of-00005.safetensors" for i in range(1, 6)),
        "text_encoder/model.safetensors.index.json",
        "text_encoder/config.json",
        "tokenizer/special_tokens_map.json",
        "tokenizer/spiece.model",
        "tokenizer/tokenizer.json",
        "tokenizer/tokenizer_config.json",
        "vae/config.json",
        "vae/diffusion_pytorch_model.safetensors",
    }


def test_release_binds_distinct_adapters_with_the_same_tensor_layout():
    files = CHECKPOINT["avatar"]["files"]
    dmd = files[ADAPTER_PATHS["dmd"]]
    opsd = files[ADAPTER_PATHS["opsd"]]
    assert dmd["sha256"].startswith("6e0d1ce0d8b3")
    assert opsd["sha256"].startswith("5efc11d8eaa2")
    assert dmd["layout_sha256"] == opsd["layout_sha256"]


@pytest.fixture
def snapshot(tmp_path, monkeypatch):
    avatar, video = tmp_path / "avatar", tmp_path / "video"
    files = {}
    for index, name in enumerate(ADAPTER_PATHS.values()):
        path = avatar / name
        path.parent.mkdir(parents=True)
        data = save({"proj": torch.full((2, 3), float(index))})
        path.write_bytes(data)
        files[name] = {
            "sha256": hashlib.sha256(data).hexdigest(),
            "layout_sha256": hashlib.sha256(b'{"proj":["F32",[2,3]]}').hexdigest(),
        }
    video.mkdir()
    (video / "config.json").write_bytes(b"{}")
    config = {"config.json": {"sha256": hashlib.sha256(b"{}").hexdigest()}}
    monkeypatch.setitem(CHECKPOINT["avatar"], "files", files)
    monkeypatch.setitem(CHECKPOINT["video"], "files", config)
    return avatar, video


def test_verify_both_snapshots_and_reject_missing_file(snapshot):
    avatar, video = snapshot
    verify_checkpoint(avatar, video)
    (video / "config.json").unlink()
    with pytest.raises(FileNotFoundError, match="config.json"):
        verify_checkpoint(avatar, video)


def test_swapped_adapters_fail_by_content(snapshot):
    avatar, video = snapshot
    a, b = (avatar / path for path in ADAPTER_PATHS.values())
    first, second = a.read_bytes(), b.read_bytes()
    a.write_bytes(second)
    b.write_bytes(first)
    with pytest.raises(ValueError, match="loraA/.*SHA-256"):
        verify_checkpoint(avatar, video)


@pytest.mark.parametrize("key, shape", [("other", (2, 3)), ("proj", (3, 2))])
def test_tensor_layout_includes_keys_and_shapes(snapshot, key, shape):
    avatar, video = snapshot
    (avatar / ADAPTER_PATHS["opsd"]).write_bytes(save({key: torch.zeros(shape)}))
    with pytest.raises(ValueError, match="loraB/.*tensor layout"):
        verify_checkpoint(avatar, video)
