# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""CPU tests for the pinned Kandinsky Lite safetensors weight loader."""

from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from pathlib import Path
from typing import Any, Mapping

import pytest
import torch
from safetensors.torch import load_file, save_file

from rl_engine.models.kandinsky import lite_loader
from rl_engine.models.kandinsky.checkpoint import (
    CheckpointIdentityError,
    CheckpointManifest,
    load_lite_manifest,
    safetensors_tensor_inventory,
)
from rl_engine.models.kandinsky.lite_loader import WeightLoaderError, load_lite_component
from rl_engine.models.kandinsky.profiles import LITE_PROFILE_SPEC

SYNTHETIC_PROFILE = replace(LITE_PROFILE_SPEC, manifest_fingerprint=None)
TRANSFORMER_PATH = "transformer/diffusion_pytorch_model.safetensors"


def _file_entry(path: Path) -> dict[str, Any]:
    return {
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "size_bytes": path.stat().st_size,
    }


def _write_synthetic_checkpoint(
    tmp_path: Path,
    component_files: Mapping[str, Mapping[str, Mapping[str, torch.Tensor]]],
    *,
    manifest_inventory: (
        Mapping[
            str,
            Mapping[str, Mapping[str, tuple[str, tuple[int, ...]]]],
        ]
        | None
    ) = None,
) -> CheckpointManifest:
    data = json.loads(load_lite_manifest().to_json())
    for name, component in data["components"].items():
        config_path = component["config_file"]
        config_file = tmp_path / config_path
        config_file.parent.mkdir(parents=True, exist_ok=True)
        config_file.write_text(
            json.dumps(component["config_expect"], sort_keys=True),
            encoding="utf-8",
        )
        files = {config_path: _file_entry(config_file)}
        for relative_path, tensors in component_files.get(name, {}).items():
            file_path = tmp_path / relative_path
            file_path.parent.mkdir(parents=True, exist_ok=True)
            save_file(tensors, str(file_path))
            entry = _file_entry(file_path)
            inventory = safetensors_tensor_inventory(file_path)
            if manifest_inventory is not None:
                override = manifest_inventory.get(name, {}).get(relative_path)
                if override is not None:
                    inventory = override
            entry["tensors"] = {
                tensor_name: [dtype, list(shape)]
                for tensor_name, (dtype, shape) in sorted(inventory.items())
            }
            files[relative_path] = entry
        component["files"] = files
    return CheckpointManifest.from_dict(data, profile=SYNTHETIC_PROFILE)


def _base_tensors() -> dict[str, torch.Tensor]:
    return {
        "weight": torch.arange(6, dtype=torch.float32).reshape(2, 3),
        "bias": torch.tensor([1.0, 2.0, 3.0], dtype=torch.bfloat16),
    }


def test_reduced_export_matches_reference_loader(tmp_path):
    tensors = _base_tensors()
    manifest = _write_synthetic_checkpoint(
        tmp_path,
        {"transformer": {TRANSFORMER_PATH: tensors}},
    )
    key_map = {
        "weight": "model.weight",
        "bias": "model.bias",
    }
    loaded = load_lite_component(
        tmp_path,
        "transformer",
        key_map,
        manifest=manifest,
        profile=SYNTHETIC_PROFILE,
    )

    reference = load_file(str(tmp_path / TRANSFORMER_PATH), device="cpu")
    expected = {
        "model.weight": reference["weight"],
        "model.bias": reference["bias"],
    }
    assert list(loaded) == sorted(expected)
    assert set(loaded) == set(expected)
    for target_key, reference_tensor in expected.items():
        actual = loaded[target_key]
        assert actual.device.type == "cpu"
        assert actual.dtype == reference_tensor.dtype
        assert actual.shape == reference_tensor.shape
        assert torch.equal(actual, reference_tensor)


def test_loads_multi_shard_component_through_explicit_key_map(tmp_path):
    shard1 = "text_encoder/model-00001-of-00002.safetensors"
    shard2 = "text_encoder/model-00002-of-00002.safetensors"
    tensors1 = {"first.weight": torch.ones(2, 2, dtype=torch.float32)}
    tensors2 = {"second.weight": torch.full((3,), 7.0, dtype=torch.bfloat16)}
    manifest = _write_synthetic_checkpoint(
        tmp_path,
        {
            "text_encoder": {
                shard1: tensors1,
                shard2: tensors2,
            }
        },
    )
    key_map = {
        "first.weight": "encoder.first",
        "second.weight": "encoder.second",
    }
    loaded = load_lite_component(
        tmp_path,
        "text_encoder",
        key_map,
        manifest=manifest,
        profile=SYNTHETIC_PROFILE,
    )
    assert set(loaded) == {"encoder.first", "encoder.second"}
    assert torch.equal(loaded["encoder.first"], tensors1["first.weight"])
    assert torch.equal(loaded["encoder.second"], tensors2["second.weight"])


@pytest.mark.parametrize(
    ("case", "match"),
    [
        ("missing", "missing tensor\\(s\\): bias"),
        ("extra", "unexpected tensor\\(s\\): extra"),
        ("wrong_shape", "tensor 'weight' changed"),
    ],
)
def test_corrupted_checkpoint_is_rejected_before_loading(
    tmp_path,
    monkeypatch,
    case,
    match,
):
    expected_tensors = _base_tensors()
    actual_tensors = {name: tensor.clone() for name, tensor in expected_tensors.items()}
    expected_inventory = {
        name: (dtype, shape)
        for name, (dtype, shape) in {
            "weight": ("F32", (2, 3)),
            "bias": ("BF16", (3,)),
        }.items()
    }
    if case == "missing":
        del actual_tensors["bias"]
    elif case == "extra":
        actual_tensors["extra"] = torch.zeros(1, dtype=torch.float32)
    elif case == "wrong_shape":
        actual_tensors["weight"] = torch.arange(8, dtype=torch.float32).reshape(2, 4)
    manifest = _write_synthetic_checkpoint(
        tmp_path,
        {"transformer": {TRANSFORMER_PATH: actual_tensors}},
        manifest_inventory={
            "transformer": {TRANSFORMER_PATH: expected_inventory},
        },
    )

    def fail_if_opened(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("safetensors file opened before identity verification")

    monkeypatch.setattr(lite_loader, "safe_open", fail_if_opened)
    with pytest.raises(CheckpointIdentityError, match=match):
        load_lite_component(
            tmp_path,
            "transformer",
            {"weight": "model.weight", "bias": "model.bias"},
            manifest=manifest,
            profile=SYNTHETIC_PROFILE,
        )


def test_file_replacement_between_verify_and_load_is_rejected(tmp_path, monkeypatch):
    manifest = _write_synthetic_checkpoint(
        tmp_path,
        {"transformer": {TRANSFORMER_PATH: _base_tensors()}},
    )
    original_verify = lite_loader.verify_checkpoint

    def verify_then_replace(root: Path, manifest_arg: Any = None, **kwargs: Any) -> Any:
        result = original_verify(root, manifest_arg, **kwargs)
        save_file(
            {
                "weight": torch.full((2, 3), 99.0, dtype=torch.float32),
                "bias": torch.tensor([7.0, 8.0, 9.0], dtype=torch.bfloat16),
            },
            str(tmp_path / TRANSFORMER_PATH),
        )
        return result

    monkeypatch.setattr(lite_loader, "verify_checkpoint", verify_then_replace)
    with pytest.raises(WeightLoaderError, match="sha256 changed before load"):
        load_lite_component(
            tmp_path,
            "transformer",
            {"weight": "model.weight", "bias": "model.bias"},
            manifest=manifest,
            profile=SYNTHETIC_PROFILE,
        )


def test_key_map_missing_extra_and_duplicate_targets_are_rejected(tmp_path):
    manifest = _write_synthetic_checkpoint(
        tmp_path,
        {"transformer": {TRANSFORMER_PATH: _base_tensors()}},
    )
    with pytest.raises(WeightLoaderError, match="missing key_map entries"):
        load_lite_component(
            tmp_path,
            "transformer",
            {"weight": "model.weight"},
            manifest=manifest,
            profile=SYNTHETIC_PROFILE,
        )
    with pytest.raises(WeightLoaderError, match="unexpected key_map entries"):
        load_lite_component(
            tmp_path,
            "transformer",
            {
                "weight": "model.weight",
                "bias": "model.bias",
                "unexpected": "model.extra",
            },
            manifest=manifest,
            profile=SYNTHETIC_PROFILE,
        )
    with pytest.raises(WeightLoaderError, match="maps both"):
        load_lite_component(
            tmp_path,
            "transformer",
            {"weight": "model.value", "bias": "model.value"},
            manifest=manifest,
            profile=SYNTHETIC_PROFILE,
        )


def test_invalid_loader_inputs_are_rejected(tmp_path):
    manifest = _write_synthetic_checkpoint(
        tmp_path,
        {"transformer": {TRANSFORMER_PATH: _base_tensors()}},
    )
    with pytest.raises(WeightLoaderError, match="component_name"):
        load_lite_component(
            tmp_path,
            "",
            {"weight": "model.weight", "bias": "model.bias"},
            manifest=manifest,
            profile=SYNTHETIC_PROFILE,
        )
    with pytest.raises(WeightLoaderError, match="key_map must be a mapping"):
        load_lite_component(
            tmp_path,
            "transformer",
            [],
            manifest=manifest,
            profile=SYNTHETIC_PROFILE,
        )
    with pytest.raises(WeightLoaderError, match="key_map must not be empty"):
        load_lite_component(
            tmp_path,
            "transformer",
            {},
            manifest=manifest,
            profile=SYNTHETIC_PROFILE,
        )
    with pytest.raises(WeightLoaderError, match="key_map target"):
        load_lite_component(
            tmp_path,
            "transformer",
            {"weight": "", "bias": "model.bias"},
            manifest=manifest,
            profile=SYNTHETIC_PROFILE,
        )
    with pytest.raises(CheckpointIdentityError, match="missing component"):
        load_lite_component(
            tmp_path,
            "missing_component",
            {"weight": "model.weight", "bias": "model.bias"},
            manifest=manifest,
            profile=SYNTHETIC_PROFILE,
        )
