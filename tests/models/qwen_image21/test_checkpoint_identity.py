# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Row 01 tests. Set ``QWEN_IMAGE_21`` to a downloaded pinned snapshot to check it too."""

import hashlib
import json
import os
from pathlib import Path
from typing import Any

import pytest
import torch
from safetensors.torch import load_file, save_file

from rl_engine.models.qwen_image21.checkpoint_identity import (
    QI21,
    RELEASE,
    parameter_dtype,
    schedule_for,
    tensor_shapes,
    verify_headers,
    verify_snapshot,
    verify_weights,
    weights_digest,
)

pytestmark = pytest.mark.unit

SMALL: dict[str, Any] = {
    "_class_name": "QwenImage21Transformer2DModel",
    "_diffusers_version": "0.37.0.dev0",
    "attention_head_dim": 4,
    "axes_dims_rope": [16, 56, 56],
    "context_in_dim": 6,
    "in_channels": 4,
    "num_attention_heads": 2,
    "num_layers": 1,
    "out_channels": 4,
    "patch_size": 1,
    "mlp_ratio": 3,
    "eps": 1e-6,
    "causal_condition": True,
}
SCHEDULER: dict[str, Any] = {
    "_class_name": "FlowMatchEulerDiscreteScheduler",
    "_diffusers_version": "0.37.0.dev0",
    "base_image_seq_len": 256,
    "base_shift": 0.5,
    "invert_sigmas": False,
    "max_image_seq_len": 8192,
    "max_shift": 0.9,
    "num_train_timesteps": 1000,
    "shift": 1.0,
    "shift_terminal": 0.02,
    "stochastic_sampling": False,
    "time_shift_type": "exponential",
    "use_beta_sigmas": False,
    "use_dynamic_shifting": True,
    "use_exponential_sigmas": False,
    "use_karras_sigmas": False,
}
MODEL_INDEX: dict[str, Any] = {
    "_class_name": "QwenImage21Pipeline",
    "_diffusers_version": "0.37.0.dev0",
    "processor": ["transformers", "Qwen3VLProcessor"],
    "scheduler": ["diffusers", "FlowMatchEulerDiscreteScheduler"],
    "text_encoder": ["transformers", "Qwen3VLForConditionalGeneration"],
    "transformer": ["diffusers", "QwenImage21Transformer2DModel"],
    "vae": ["diffusers", "AutoencoderKLQwenImage21"],
}


def json_digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def test_release_pins():
    """The pinned snapshot, configs and fixtures are those of the Hub files."""
    assert (
        json_digest(RELEASE) == "effda999b8c7219bae9f61581be95dd1a0c748fc3bd4e909923b1eb133f3cbf3"
    )
    assert json_digest(QI21) == "e292791056ec5c678eff78a849f5bf138243cef19b9da56d5e951058caf3ff39"


def test_tensor_shapes():
    """The transformer has 297 BF16 tensors, every one listed in ``bf16_tensors``."""
    shapes = tensor_shapes(RELEASE["architecture"]["transformer"])
    assert len(shapes) == 297
    assert sorted(shapes) == RELEASE["bf16_tensors"]
    assert all(parameter_dtype(name) == torch.bfloat16 for name in shapes)


def test_schedule_and_fixture():
    """The ten-step schedule matches the Diffusers FlowMatchEuler scheduler."""
    for name, pixels in (("qi21-recipe", 512), ("qi21-1024", 1024)):
        fixture = QI21[name]
        sigmas, timesteps = schedule_for(pixels, pixels, RELEASE["architecture"]["scheduler"])
        assert sigmas.numel() == 11 and timesteps.numel() == 10
        assert sigmas.tolist() == fixture["schedule"]["sigmas"]
        assert timesteps.tolist() == fixture["schedule"]["timesteps"]
        assert fixture["latent_grid"] == [pixels // 16, pixels // 16, 64]
        assert fixture["latent_channels"] == 64
        assert fixture["image_tokens"] == (pixels // 16) ** 2
        assert fixture["vae_scale_factor"] == 16
        assert len(fixture["cases"]) == 4
        assert all(case["prompt_ids"][0] == 151644 for case in fixture["cases"])
        assert all(
            case["prompt_ids"][-5:] == [151645, 198, 151644, 77091, 198]
            for case in fixture["cases"]
        )
        assert fixture["sde_step_indices"] == [3, 4]
        assert fixture["sde_window_range"] == [3, 5]


def test_wrong_sample_geometry():
    """A 512 fixture is 32 x 32 latent tokens, not 16 x 32."""
    assert QI21["qi21-recipe"]["height"] == 512
    assert QI21["qi21-recipe"]["image_tokens"] == 1024


@pytest.fixture
def root(tmp_path, monkeypatch):
    """A small release with both transformer shards and all root configs."""
    config = SMALL
    architecture = {
        "model_index": MODEL_INDEX,
        "transformer": config,
        "scheduler": SCHEDULER,
    }
    weights = {
        name: torch.zeros(shape, dtype=torch.bfloat16)
        for name, shape in tensor_shapes(config).items()
    }
    shard1 = tmp_path / "transformer/diffusion_pytorch_model-00001-of-00002.safetensors"
    shard2 = tmp_path / "transformer/diffusion_pytorch_model-00002-of-00002.safetensors"
    shard1.parent.mkdir()
    block_keys = sorted(weights)
    save_file({k: weights[k] for k in block_keys[:2]}, shard1)
    save_file({k: weights[k] for k in block_keys[2:]}, shard2)
    import math

    total = sum(2 * math.prod(shape) for shape in tensor_shapes(config).values())
    index = {
        "metadata": {"total_size": total},
        "weight_map": {k: shard1.name if k in block_keys[:2] else shard2.name for k in block_keys},
    }
    contents = {
        "model_index.json": json.dumps(MODEL_INDEX).encode(),
        "transformer/config.json": json.dumps(config).encode(),
        "scheduler/scheduler_config.json": json.dumps(SCHEDULER).encode(),
        "transformer/diffusion_pytorch_model.safetensors.index.json": json.dumps(index).encode(),
        "transformer/diffusion_pytorch_model-00001-of-00002.safetensors": shard1.read_bytes(),
        "transformer/diffusion_pytorch_model-00002-of-00002.safetensors": shard2.read_bytes(),
        "vocab.json": b"{}",
    }
    files = {}
    for path, content in contents.items():
        target = tmp_path / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content)
        files[path] = {"size": len(content), "sha256": hashlib.sha256(content).hexdigest()}
    monkeypatch.setitem(RELEASE, "architecture", architecture)
    monkeypatch.setitem(RELEASE, "files", files)
    monkeypatch.setitem(RELEASE, "bf16_tensors", sorted(weights))
    verify_snapshot(tmp_path)
    return tmp_path


def test_small_snapshot(root):
    verify_snapshot(root)


def test_original_qwen_image_rejected(root):
    """A config from the original Qwen-Image architecture is rejected."""
    path = root / "transformer/config.json"
    config = json.loads(path.read_bytes())
    config["_class_name"] = "QwenImageTransformer2DModel"
    path.write_text(json.dumps(config))
    with pytest.raises(ValueError, match=r"^transformer/config.json: config fields _class_name"):
        verify_headers(root)


def test_wrong_transformer_config(root):
    path = root / "transformer/config.json"
    config = json.loads(path.read_bytes())
    config["num_layers"] += 1
    path.write_text(json.dumps(config))
    with pytest.raises(ValueError, match=r"^transformer/config.json: config fields num_layers"):
        verify_headers(root)


def test_wrong_scheduler_config(root):
    path = root / "scheduler/scheduler_config.json"
    config = json.loads(path.read_bytes())
    config["max_shift"] += 1
    path.write_text(json.dumps(config))
    with pytest.raises(
        ValueError, match=r"^scheduler/scheduler_config.json: config fields max_shift"
    ):
        verify_headers(root)


def test_wrong_weights(root, monkeypatch):
    weight = load_file(root / "transformer/diffusion_pytorch_model-00001-of-00002.safetensors")
    weight = dict(weight)
    weight[next(iter(weight))] = torch.ones_like(weight[next(iter(weight))])
    digest = weights_digest(weight)
    monkeypatch.setitem(RELEASE, "weights_sha256", digest)
    verify_weights(weight)
    weight[next(iter(weight))] = torch.full_like(weight[next(iter(weight))], 2)
    with pytest.raises(ValueError, match=r"^transformer: weights SHA-256"):
        verify_weights(weight)


def test_wrong_file(root):
    path = root / "vocab.json"
    path.write_bytes(b"xy")
    with pytest.raises(ValueError, match=r"^vocab.json: SHA-256"):
        verify_snapshot(root)


@pytest.mark.skipif("QWEN_IMAGE_21" not in os.environ, reason="QWEN_IMAGE_21 is not set")
def test_pinned_release():
    """Optional test against a real transformer snapshot when QWEN_IMAGE_21 is set."""
    root = Path(os.environ["QWEN_IMAGE_21"])
    verify_headers(root)
    from safetensors.torch import load_file

    weights = {}
    for path in sorted(root.glob("transformer/*.safetensors")):
        weights |= load_file(path)
    verify_weights(weights)
    assert sorted(weights) == RELEASE["bf16_tensors"]


def test_schedule_is_dtype_independent_and_square_only():
    """Non-square images are rejected, and both schedulers match the stored table."""
    scheduler = RELEASE["architecture"]["scheduler"]
    with pytest.raises(ValueError, match="square images only"):
        schedule_for(512, 1024, scheduler)
    for pixels in (512, 1024):
        sigmas, timesteps = schedule_for(pixels, pixels, scheduler)
        stored = QI21["qi21-recipe" if pixels == 512 else "qi21-1024"]["schedule"]
        assert sigmas.tolist() == stored["sigmas"]
        assert timesteps.tolist() == stored["timesteps"]
        assert stored["sigmas"][-1] == 0.0
        assert all(isinstance(x, float) for x in stored["sigmas"])
        assert "NumPy 1.24.3" in QI21["qi21-recipe"]["schedule_source"]
        assert "do not recompute" in QI21["qi21-recipe"]["schedule_storage"]
