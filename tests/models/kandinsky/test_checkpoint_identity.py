# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""CPU manifest tests for the Kandinsky 6.0 Lite checkpoint identity gate."""

from __future__ import annotations

import copy
import hashlib
import json
import struct
from dataclasses import replace
from pathlib import Path

import pytest

from rl_engine.models.kandinsky.checkpoint import (
    MANIFEST_SCHEMA_VERSION,
    CheckpointIdentityError,
    CheckpointManifest,
    CheckpointProfile,
    load_lite_manifest,
    read_safetensors_header,
    verify_checkpoint,
)
from rl_engine.models.kandinsky.profiles import (
    AUDIO_SAMPLE_RATE,
    AUDIO_VAE_SCALING_FACTOR,
    LITE_MANIFEST_FINGERPRINT,
    LITE_PROFILE,
    LITE_PROFILE_SPEC,
    LITE_REPO_ID,
    LITE_REVISION,
    REQUIRED_COMPONENTS,
    SCHEDULER_NUM_TRAIN_TIMESTEPS,
    SCHEDULER_SHIFT,
    VIDEO_VAE_SCALING_FACTOR,
)

SYNTHETIC_PROFILE = replace(LITE_PROFILE_SPEC, manifest_fingerprint=None)


def _write_file(path: Path, data: bytes) -> dict:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return {"sha256": hashlib.sha256(data).hexdigest(), "size_bytes": len(data)}


def _safetensors_bytes(header: dict) -> bytes:
    payload = json.dumps(header, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return struct.pack("<Q", len(payload)) + payload + b"\x00" * 24


def _synthetic_checkpoint(tmp_path: Path) -> tuple[CheckpointManifest, dict]:
    data = json.loads(load_lite_manifest().to_json())
    header = {
        "weight": {"dtype": "F32", "shape": [2, 3], "data_offsets": [0, 24]},
        "bias": {"dtype": "F32", "shape": [3], "data_offsets": [24, 36]},
    }
    tensor_entry = {
        "weight": ["F32", [2, 3]],
        "bias": ["F32", [3]],
    }
    for name, component in data["components"].items():
        config_path = component["config_file"]
        files = {
            config_path: _write_file(
                tmp_path / config_path,
                json.dumps(component["config_expect"], sort_keys=True).encode("utf-8"),
            )
        }
        if name in {"transformer", "vae"}:
            tensor_path = f"{name}/model.safetensors"
            entry = _write_file(tmp_path / tensor_path, _safetensors_bytes(header))
            entry["tensors"] = copy.deepcopy(tensor_entry)
            files[tensor_path] = entry
        component["files"] = files
    manifest = CheckpointManifest.from_dict(data, profile=SYNTHETIC_PROFILE)
    return manifest, data


def test_pinned_lite_manifest_identity_and_inventory():
    manifest = load_lite_manifest()
    manifest.validate(profile=LITE_PROFILE_SPEC)
    assert manifest.fingerprint() == LITE_MANIFEST_FINGERPRINT
    assert manifest.schema_version == MANIFEST_SCHEMA_VERSION
    assert manifest.profile == LITE_PROFILE
    assert manifest.repo_id == LITE_REPO_ID
    assert manifest.revision == LITE_REVISION
    assert set(manifest.components) == set(REQUIRED_COMPONENTS)
    roles = {component.role for component in manifest.components.values()}
    assert roles == {
        "pipeline",
        "dit",
        "qwen_text_encoder",
        "qwen_tokenizer",
        "clip_text_encoder",
        "clip_tokenizer",
        "video_vae",
        "audio_vae",
        "vocoder",
        "scheduler",
    }

    video_vae = manifest.component("vae")
    audio_vae = manifest.component("audio_vae")
    scheduler = manifest.component("scheduler")
    assert video_vae.scaling_factor == VIDEO_VAE_SCALING_FACTOR
    assert audio_vae.scaling_factor == AUDIO_VAE_SCALING_FACTOR
    assert audio_vae.config_expect["sample_rate"] == AUDIO_SAMPLE_RATE
    assert scheduler.config_expect["shift"] == SCHEDULER_SHIFT
    assert scheduler.config_expect["num_train_timesteps"] == SCHEDULER_NUM_TRAIN_TIMESTEPS

    for component in manifest.components.values():
        for pinned in component.files.values():
            assert len(pinned.sha256) == 64
            assert pinned.sha256 == pinned.sha256.lower()
            assert all(ch in "0123456789abcdef" for ch in pinned.sha256)
            if pinned.path.endswith(".safetensors"):
                assert pinned.tensors
                for dtype, shape in pinned.tensors.values():
                    assert dtype
                    assert all(isinstance(dim, int) and dim >= 0 for dim in shape)
            else:
                assert not pinned.tensors

    transformer = manifest.component("transformer").files[
        "transformer/diffusion_pytorch_model.safetensors"
    ]
    assert transformer.tensors["audio_embeddings.in_layer.weight"] == ("F32", (896, 40))
    assert transformer.tensors["audio_out_layer.modulation.out_layer.bias"] == (
        "F32",
        (1792,),
    )


def test_manifest_round_trip_and_fingerprint():
    manifest = load_lite_manifest()
    assert (
        CheckpointManifest.from_json_text(
            manifest.to_json(), profile=LITE_PROFILE_SPEC
        ).fingerprint()
        == manifest.fingerprint()
    )
    assert (
        CheckpointManifest.from_dict(manifest.to_dict(), profile=LITE_PROFILE_SPEC).fingerprint()
        == manifest.fingerprint()
    )


def test_load_lite_manifest_returns_detached_objects():
    first = load_lite_manifest()
    first.component("text_encoder").config_expect["hidden_size"] = 1
    second = load_lite_manifest()
    assert second.component("text_encoder").config_expect["hidden_size"] == 3584


def test_profile_rejects_manifest_content_drift():
    base = json.loads(load_lite_manifest().to_json())
    slim = copy.deepcopy(base)
    for component in slim["components"].values():
        config_path = component["config_file"]
        component["files"] = {config_path: component["files"][config_path]}
    assert CheckpointManifest.from_dict(slim).profile == LITE_PROFILE
    with pytest.raises(CheckpointIdentityError, match="fingerprint"):
        CheckpointManifest.from_dict(slim, profile=LITE_PROFILE_SPEC)


def test_manifest_rejects_changed_revision_and_missing_components():
    base = json.loads(load_lite_manifest().to_json())

    changed_revision = copy.deepcopy(base)
    changed_revision["revision"] = "0" * 40
    with pytest.raises(CheckpointIdentityError, match="revision"):
        CheckpointManifest.from_dict(changed_revision, profile=LITE_PROFILE_SPEC)

    missing = copy.deepcopy(base)
    del missing["components"]["scheduler"]
    with pytest.raises(CheckpointIdentityError, match="missing required component"):
        CheckpointManifest.from_dict(missing, profile=LITE_PROFILE_SPEC)

    extra = copy.deepcopy(base)
    extra["components"]["speculative"] = copy.deepcopy(extra["components"]["scheduler"])
    with pytest.raises(CheckpointIdentityError, match="unexpected component"):
        CheckpointManifest.from_dict(extra, profile=LITE_PROFILE_SPEC)

    missing_field = copy.deepcopy(base)
    del missing_field["components"]["audio_vae"]["files"]
    with pytest.raises(CheckpointIdentityError, match="missing field"):
        CheckpointManifest.from_dict(missing_field, profile=LITE_PROFILE_SPEC)

    unknown_field = copy.deepcopy(base)
    unknown_field["unexpected"] = True
    with pytest.raises(CheckpointIdentityError, match="unknown field"):
        CheckpointManifest.from_dict(unknown_field, profile=LITE_PROFILE_SPEC)

    swapped_roles = copy.deepcopy(base)
    swapped_roles["components"]["vae"]["role"] = "audio_vae"
    swapped_roles["components"]["audio_vae"]["role"] = "video_vae"
    with pytest.raises(CheckpointIdentityError, match="role changed"):
        CheckpointManifest.from_dict(swapped_roles, profile=LITE_PROFILE_SPEC)


@pytest.mark.parametrize(
    ("component", "expected_constant"),
    [
        ("vae", VIDEO_VAE_SCALING_FACTOR),
        ("audio_vae", AUDIO_VAE_SCALING_FACTOR),
    ],
)
def test_manifest_rejects_changed_scaling_factor(component: str, expected_constant: float):
    base = json.loads(load_lite_manifest().to_json())
    tampered = copy.deepcopy(base)
    tampered["components"][component]["scaling_factor"] = expected_constant + 0.01
    tampered["components"][component]["config_expect"]["scaling_factor"] = expected_constant + 0.01
    with pytest.raises(CheckpointIdentityError, match="scaling_factor"):
        CheckpointManifest.from_dict(tampered, profile=LITE_PROFILE_SPEC)


def test_manifest_validation_is_profile_driven():
    base = json.loads(load_lite_manifest().to_json())
    custom_data = copy.deepcopy(base)
    custom_data["profile"] = "kandinsky-6.0-pro-5s"
    custom_data["repo_id"] = "kandinskylab/Kandinsky-6.0-Pro-5s-Diffusers"
    custom_data["revision"] = "f" * 40
    custom_data["components"] = {"pipeline": custom_data["components"]["pipeline"]}
    custom_profile = CheckpointProfile(
        profile="kandinsky-6.0-pro-5s",
        repo_id="kandinskylab/Kandinsky-6.0-Pro-5s-Diffusers",
        revision="f" * 40,
        component_roles={"pipeline": "pipeline"},
        config_contract={},
    )
    custom = CheckpointManifest.from_dict(custom_data, profile=custom_profile)
    assert custom.profile == "kandinsky-6.0-pro-5s"
    assert CheckpointManifest.from_dict(custom_data).profile == "kandinsky-6.0-pro-5s"
    with pytest.raises(CheckpointIdentityError, match="profile"):
        CheckpointManifest.from_dict(custom_data, profile=LITE_PROFILE_SPEC)


def test_verify_checkpoint_accepts_matching_synthetic_artifacts(tmp_path: Path):
    manifest, _ = _synthetic_checkpoint(tmp_path)
    assert verify_checkpoint(tmp_path, manifest, profile=SYNTHETIC_PROFILE) is manifest


def test_verify_checkpoint_requires_profile_with_manifest(tmp_path: Path):
    manifest, _ = _synthetic_checkpoint(tmp_path)
    with pytest.raises(CheckpointIdentityError, match="requires a profile"):
        verify_checkpoint(tmp_path, manifest)
    with pytest.raises(CheckpointIdentityError, match="requires a manifest"):
        verify_checkpoint(tmp_path, profile=SYNTHETIC_PROFILE)


def test_verify_checkpoint_rejects_corrupted_file(tmp_path: Path):
    manifest, _ = _synthetic_checkpoint(tmp_path)
    target = tmp_path / "transformer" / "model.safetensors"
    payload = bytearray(target.read_bytes())
    payload[-1] ^= 0xFF
    target.write_bytes(bytes(payload))
    with pytest.raises(CheckpointIdentityError, match="sha256 mismatch"):
        verify_checkpoint(tmp_path, manifest, profile=SYNTHETIC_PROFILE)


def test_verify_checkpoint_rejects_missing_component(tmp_path: Path):
    manifest, data = _synthetic_checkpoint(tmp_path)
    (tmp_path / "scheduler" / "scheduler_config.json").unlink()
    with pytest.raises(CheckpointIdentityError, match="missing component 'scheduler'"):
        verify_checkpoint(tmp_path, manifest, profile=SYNTHETIC_PROFILE)

    missing_component = copy.deepcopy(data)
    del missing_component["components"]["vocoder"]
    with pytest.raises(CheckpointIdentityError, match="missing required component"):
        CheckpointManifest.from_dict(missing_component, profile=SYNTHETIC_PROFILE)


def test_verify_checkpoint_rejects_tensor_name_and_shape_changes(tmp_path: Path):
    manifest, data = _synthetic_checkpoint(tmp_path)

    renamed = copy.deepcopy(data)
    tensor_path = "transformer/model.safetensors"
    renamed["components"]["transformer"]["files"][tensor_path]["tensors"]["renamed"] = renamed[
        "components"
    ]["transformer"]["files"][tensor_path]["tensors"].pop("weight")
    with pytest.raises(CheckpointIdentityError, match="missing tensor"):
        verify_checkpoint(
            tmp_path,
            CheckpointManifest.from_dict(renamed, profile=SYNTHETIC_PROFILE),
            profile=SYNTHETIC_PROFILE,
            verify_configs=False,
        )

    reshaped = copy.deepcopy(data)
    reshaped["components"]["transformer"]["files"][tensor_path]["tensors"]["weight"][1] = [3, 2]
    with pytest.raises(CheckpointIdentityError, match="tensor 'weight' changed"):
        verify_checkpoint(
            tmp_path,
            CheckpointManifest.from_dict(reshaped, profile=SYNTHETIC_PROFILE),
            profile=SYNTHETIC_PROFILE,
            verify_configs=False,
        )


def test_verify_checkpoint_rejects_config_drift(tmp_path: Path):
    manifest, data = _synthetic_checkpoint(tmp_path)
    drifted = copy.deepcopy(data)
    drifted["components"]["text_encoder"]["config_expect"]["hidden_size"] = 1
    with pytest.raises(CheckpointIdentityError, match="text_encoder.hidden_size changed"):
        verify_checkpoint(
            tmp_path,
            CheckpointManifest.from_dict(drifted, profile=SYNTHETIC_PROFILE),
            profile=SYNTHETIC_PROFILE,
        )


def test_verify_checkpoint_rejects_wrong_manifest_hash(tmp_path: Path):
    manifest, data = _synthetic_checkpoint(tmp_path)
    bad = copy.deepcopy(data)
    bad["components"]["pipeline"]["files"]["model_index.json"]["sha256"] = "a" * 64
    tampered_manifest = CheckpointManifest.from_dict(bad, profile=SYNTHETIC_PROFILE)
    with pytest.raises(CheckpointIdentityError, match="sha256 mismatch"):
        verify_checkpoint(tmp_path, tampered_manifest, profile=SYNTHETIC_PROFILE)


@pytest.mark.parametrize(
    "header",
    [
        {"weight": {"dtype": "F32", "shape": [2.0, 3]}},
        {"weight": {"dtype": "F32", "shape": [True, 3]}},
        {"weight": {"dtype": "F32", "shape": "23"}},
        {"weight": {"dtype": None, "shape": [2, 3]}},
    ],
)
def test_read_safetensors_header_rejects_malformed_tensor_metadata(tmp_path: Path, header: dict):
    path = tmp_path / "bad.safetensors"
    path.write_bytes(_safetensors_bytes(header))
    with pytest.raises(CheckpointIdentityError, match="invalid (dtype|shape)"):
        read_safetensors_header(path)
