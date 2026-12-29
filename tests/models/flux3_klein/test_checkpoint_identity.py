# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Row 01 tests. No access to the gated weights is needed; imports are synthetic."""

import hashlib
import json
import os
from pathlib import Path
from typing import Any

import pytest
import torch
from safetensors.torch import load_file, save_file

from rl_engine.models.flux3_klein.checkpoint_identity import (
    F3K,
    RELEASE,
    condition_tensors,
    parameter_dtype,
    schedule,
    t2i_weights,
    tensor_shapes,
    verify_headers,
    verify_snapshot,
    verify_weights,
    weights_digest,
)

pytestmark = pytest.mark.unit

SMALL: dict[str, Any] = {
    "hidden": 8,
    "heads": 2,
    "depth": 1,
    "depth_single": 1,
    "mlp_ratio": 3.0,
    "axes_dim": [8, 8, 8, 8],
    "theta": 10000,
    "in_channels": {"image": 2, "image_cond": 2, "text": 4},
    "out_modes": ["image"],
    "vec_in_dim": None,
    "image_rope_scale": 0.5,
}


def json_digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def test_release_pins():
    """The pinned JSON files and fixtures have stable digests."""
    assert (
        json_digest(RELEASE) == "b26457ad8b2230f753204739d5349dad32b016cb05f5bd3bcab5558b84de5575"
    )
    assert (
        json_digest(F3K) == "616066874b8eb232ab52c87ef83a104c5ffa315623d1382119e0b15a03eaf1bc"
    )


def test_tensor_shapes():
    """The transformer has 357 BF16 tensors, split into 314 text-to-image and 43 condition."""
    shapes = tensor_shapes(RELEASE["config"]["root"]["dit"])
    assert len(shapes) == 357
    assert len(RELEASE["tensor_shapes"]) == 357
    assert sorted(shapes) == RELEASE["bf16_tensors"]
    assert condition_tensors(shapes) == RELEASE["condition_image_tensors"]
    assert len(RELEASE["text_to_image_tensors"]) == 314
    assert len(RELEASE["condition_image_tensors"]) == 43
    assert all(parameter_dtype(name) == torch.bfloat16 for name in shapes)


def test_fixtures():
    """The FLUX fixtures use 4D RoPE, CFG 3.5 and distinct positive and negative prompts."""
    for name, pixels in (("f3k-recipe", 1024), ("f3k-384", 384)):
        fixture = F3K[name]
        assert fixture["height"] == pixels
        assert fixture["width"] == pixels
        assert fixture["image_tokens"] == (pixels // 16) ** 2
        assert fixture["latent_grid"] == [pixels // 16, pixels // 16, 128]
        assert fixture["num_inference_steps"] == 10
        assert fixture["guidance_scale"] == 3.5
        assert fixture["noise_level"] == 0.7
        assert fixture["sde_num_steps"] == 1
        assert fixture["sde_candidate_steps"] == [1, 2]
        assert fixture["sde_step_indices"] == [1]
        assert len(fixture["schedule"]["sigmas"]) == 11
        assert len(fixture["schedule"]["timesteps"]) == 10
        assert len(fixture["cases"]) == 4
        assert all(case["prompt"] and case["negative_prompt"] for case in fixture["cases"])
        assert all(
            set(case)
            == {
                "seed",
                "prompt",
                "prompt_ids",
                "negative_prompt",
                "negative_prompt_ids",
                "prompt_padded_length",
                "negative_prompt_padded_length",
            }
            for case in fixture["cases"]
        )
        assert all(case["prompt_ids"] != case["negative_prompt_ids"] for case in fixture["cases"])
        assert all(case["prompt_ids"][-3:] == [151644, 77091, 198] for case in fixture["cases"])
        assert all(case["prompt_padded_length"] % 80 == 0 for case in fixture["cases"])
        assert all(case["negative_prompt_padded_length"] % 80 == 0 for case in fixture["cases"])
        assert schedule(fixture["schedule"]["alpha"]) == fixture["schedule"]["sigmas"]


@pytest.fixture
def root(tmp_path, monkeypatch):
    """A synthetic ungated package with one small tensor model."""
    config = SMALL
    shapes = tensor_shapes(config)
    weights = {name: torch.zeros(shape, dtype=torch.bfloat16) for name, shape in shapes.items()}
    model = tmp_path / "model.safetensors"
    save_file(weights, model)
    root_config = json.loads(json.dumps(RELEASE["config"]["root"]))
    root_config["dit"] = config
    contents = {
        "config.json": json.dumps(root_config).encode(),
        "transformer/config.json": json.dumps(RELEASE["config"]["transformer"]).encode(),
        "model.safetensors": model.read_bytes(),
    }
    files = {
        path: {"size": len(content), "sha256": hashlib.sha256(content).hexdigest()}
        for path, content in contents.items()
    }
    for path, content in contents.items():
        target = tmp_path / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content)
    monkeypatch.setitem(RELEASE, "config", {**RELEASE["config"], "root": root_config})
    monkeypatch.setitem(RELEASE, "files", files)
    monkeypatch.setitem(
        RELEASE,
        "tensor_shapes",
        {name: list(shape) for name, shape in shapes.items()},
    )
    monkeypatch.setitem(RELEASE, "condition_image_tensors", condition_tensors(shapes))
    verify_snapshot(tmp_path)
    return tmp_path


def test_t2i_weight_partition(root):
    weights = load_file(root / "model.safetensors")
    cluster = t2i_weights(weights)
    assert set(weights) - set(cluster) == set(RELEASE["condition_image_tensors"])
    assert len(cluster) == len(weights) - len(RELEASE["condition_image_tensors"])


def test_small_snapshot(root):
    verify_snapshot(root)


def test_wrong_config(root):
    path = root / "config.json"
    config = json.loads(path.read_bytes())
    config["dit"]["hidden"] += 8
    path.write_text(json.dumps(config))
    with pytest.raises(ValueError, match="dit config differs"):
        verify_headers(root)


def test_step_distilled_config_rejected(root):
    """The step-distilled Klein package carries flow_map=true and is rejected."""
    path = root / "config.json"
    config = json.loads(path.read_bytes())
    config["dit"]["flow_map"] = True
    path.write_text(json.dumps(config))
    with pytest.raises(ValueError, match="config.json: root config differs"):
        verify_headers(root)


def test_wrong_transformer_config(root):
    """The diffusers transformer config is pinned as well."""
    path = root / "transformer/config.json"
    config = json.loads(path.read_bytes())
    config["flow_map"] = True
    path.write_text(json.dumps(config))
    with pytest.raises(ValueError, match="transformer/config.json: config differs"):
        verify_headers(root)


def test_wrong_weight(root, monkeypatch):
    weights = load_file(root / "model.safetensors")
    digest = weights_digest(weights)
    identity = dict(weights)
    names = sorted(weights)
    condition = condition_tensors(weights)
    t2i = {name: value for name, value in weights.items() if name not in set(condition)}
    if set(names) == set(RELEASE["bf16_tensors"]):
        monkeypatch.setitem(
            RELEASE,
            "weights_sha256",
            {
                "full": digest,
                "text_to_image": weights_digest(t2i),
                "condition_image": weights_digest(
                    {name: weights[name] for name in condition}
                ),
            },
        )
        verify_weights(weights)
        verify_weights(t2i)
        changed = dict(identity)
        changed[names[0]] = torch.ones_like(changed[names[0]])
        with pytest.raises(ValueError, match="weights SHA-256"):
            verify_weights(changed)
    else:
        monkeypatch.setitem(
            RELEASE,
            "weights_sha256",
            {
                "full": digest,
                "text_to_image": weights_digest(t2i),
                "condition_image": weights_digest(
                    {name: weights[name] for name in condition}
                ),
            },
        )
        monkeypatch.setitem(RELEASE, "bf16_tensors", names)
        monkeypatch.setitem(RELEASE, "text_to_image_tensors", sorted(t2i))
        verify_weights(weights)
        changed = dict(weights)
        changed[names[0]] = torch.ones_like(changed[names[0]])
        with pytest.raises(ValueError, match="weights SHA-256"):
            verify_weights(changed)


def test_wrong_file(root):
    path = root / "config.json"
    path.write_bytes(path.read_bytes().replace(b" ", b"\t", 1))
    with pytest.raises(ValueError, match="config.json: SHA-256"):
        verify_snapshot(root)


@pytest.mark.skipif("FLUX3_KLEIN" not in os.environ, reason="FLUX3_KLEIN is not set")
def test_pinned_release():
    """Optional test against a real root package when FLUX3_KLEIN is set."""
    root = Path(os.environ["FLUX3_KLEIN"])
    verify_headers(root)
    weights = load_file(root / "model.safetensors")
    full = weights_digest(weights)
    t2i = weights_digest(t2i_weights(weights))
    condition = weights_digest(
        {
            name: value
            for name, value in weights.items()
            if name in RELEASE["condition_image_tensors"]
        }
    )
    assert full == RELEASE["weights_sha256"]["full"]
    assert t2i == RELEASE["weights_sha256"]["text_to_image"]
    assert condition == RELEASE["weights_sha256"]["condition_image"]
