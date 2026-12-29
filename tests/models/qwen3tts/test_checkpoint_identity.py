# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Row 01 tests. Set ``QWEN3_TTS`` to a download of the pinned revision to check it as well."""

import hashlib
import json
import os
from pathlib import Path
from typing import Any

import pytest
import torch
from safetensors.torch import load_file, save_file

from rl_engine.models.qwen3tts.checkpoint_identity import (
    FIXTURES,
    RELEASE,
    config_fingerprint,
    fixture,
    make_speaker_embedding,
    parameter_dtype,
    safetensors_header_digest,
    tensor_shapes,
    trained_tensors,
    validate_config,
    verify_headers,
    verify_snapshot,
    verify_weights,
    weights_digest,
)

pytestmark = pytest.mark.unit


def json_digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def make_config(architecture: dict[str, Any]) -> dict[str, Any]:
    talker = architecture["talker"]
    predictor = talker["code_predictor"]
    speaker = architecture["speaker_encoder"]
    return {
        "tts_model_size": architecture["tts_model_size"],
        "tts_model_type": "base",
        "talker_config": {
            key: value
            for key, value in talker.items()
            if key != "code_predictor"
        }
        | {"code_predictor_config": predictor},
        "speaker_encoder_config": {
            "enc_dim": speaker["enc_dim"],
            "sample_rate": speaker["sample_rate"],
        },
    }


SMALL: dict[str, Any] = {
    "tts_model_size": "0b6",
    "talker": {
        "hidden_size": 6,
        "intermediate_size": 7,
        "num_hidden_layers": 1,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "head_dim": 3,
        "text_hidden_size": 4,
        "text_vocab_size": 11,
        "vocab_size": 10,
        "num_code_groups": 3,
        "code_predictor": {
            "num_hidden_layers": 1,
            "hidden_size": 5,
            "intermediate_size": 8,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 2,
            "vocab_size": 9,
        },
    },
    "speaker_encoder": {
        "enc_dim": 10,
        "sample_rate": 24000,
        "mel_dim": 4,
        "enc_channels": [6, 6, 8],
        "enc_kernel_sizes": [3, 3, 1],
        "enc_dilations": [1, 2, 1],
        "enc_attention_channels": 3,
        "enc_res2net_scale": 2,
        "enc_se_channels": 2,
    },
}


def test_release_pins():
    """Both JSON files and the architecture shape digest are pinned."""
    assert (
        json_digest(RELEASE) == "e748fdbdf8272b7ddb137ffcf2295019fb07d323a4320e5dc2d87e1ec6076f35"
    )
    assert (
        json_digest(FIXTURES) == "1dd99ba2a7696d4311e275cb69328a5b3c4089c6d248d0634fc624c9ba7165c2"
    )
    shapes = tensor_shapes(RELEASE["architecture"])
    assert json_digest(shapes) == "4636c223bf72e0f651e38b9fc02a7309f16f9beb3b758fdc31a34f1bc85c756b"


def test_reference_metadata():
    """The pinned repository revision and licence are the 0.6B Base release."""
    assert RELEASE["repository"] == "Qwen/Qwen3-TTS-12Hz-0.6B-Base"
    assert RELEASE["revision"] == "5d83992436eae1d760afd27aff78a71d676296fc"
    assert RELEASE["license"] == "apache-2.0"
    assert RELEASE["architecture"]["tts_model_size"] == "0b6"
    assert len(RELEASE["files"]) == 13
    assert len(RELEASE["trained"]) == 312
    assert list(RELEASE["trained"]) == list(trained_tensors(tensor_shapes(RELEASE["architecture"])))


def test_speaker_embedding():
    """The synthetic embedding is generated from the fixed seed, not a recording."""
    spec = FIXTURES["speaker"]
    assert spec["kind"] == "synthetic"
    assert spec["seed"] == 20261229
    assert spec["shape"] == [1024]
    assert spec["dtype"] == "torch.float32"
    embedding = make_speaker_embedding()
    assert embedding.dtype == torch.float32
    assert embedding.shape == (1024,)
    assert embedding.norm().item() == pytest.approx(31.857831954956055, rel=1e-6)


def test_fixtures():
    """The two P0 fixtures use different text lengths, eight seeds each and min_tokens=2."""
    for name, texts in (
        ("tts-recipe", 4),
        ("tts-short", 3),
    ):
        spec = fixture(name)
        assert spec["max_response_tokens"] == 360
        assert spec["min_tokens"] == 2
        assert spec["temperature"] == 1.0
        assert spec["top_p"] == 1.0
        assert spec["top_k"] == -1
        assert spec["samples_per_text"] == 8
        assert len(spec["cases"]) == texts
        lengths = set()
        for case in spec["cases"]:
            assert case["text_ids"][-1] == 13
            assert len(case["seeds"]) == 8
            assert all(seed >= 0 for seed in case["seeds"])
            lengths.add(len(case["text_ids"]))
        if name == "tts-recipe":
            assert len(lengths) > 1
    assert "end_at_first_allowed_frame" not in fixture("tts-recipe")
    assert fixture("tts-short")["end_at_first_allowed_frame"] is True
    with pytest.raises(KeyError):
        fixture("tts-1p7b")


def test_config_rejects_1p7b():
    """The 1.7B config has 2,048-wide talker and speaker encoders and is rejected."""
    config = json.loads(json.dumps(make_config(RELEASE["architecture"])))
    validate_config(config)
    config["tts_model_size"] = "1b7"
    config["talker_config"]["hidden_size"] = 2048
    config["talker_config"]["intermediate_size"] = 6144
    config["speaker_encoder_config"]["enc_dim"] = 2048
    with pytest.raises(ValueError, match="1b7"):
        validate_config(config)
    other = json.loads(json.dumps(make_config(RELEASE["architecture"])))
    other["tts_model_size"] = "1b7"
    with pytest.raises(ValueError, match="only the 0.6B model is allowed"):
        validate_config(other)


def test_parameter_dtype():
    """All 478 tensors of the pinned checkpoint are BF16."""
    for name in tensor_shapes(RELEASE["architecture"]):
        assert parameter_dtype(name) == torch.bfloat16


def test_weights_digest():
    """The digest covers name, dtype, shape and bits, and not the order of the tensors."""
    weights = {"b": torch.tensor([[1.0, 0.0]]), "a": torch.tensor([2.0], dtype=torch.bfloat16)}
    digest_a = hashlib.sha256(b"\x00\x40").hexdigest()
    digest_b = hashlib.sha256(b"\x00\x00\x80\x3f" + bytes(4)).hexdigest()
    lines = f"a torch.bfloat16[1] {digest_a}\nb torch.float32[1, 2] {digest_b}\n"
    assert weights_digest(weights) == hashlib.sha256(lines.encode()).hexdigest()


@pytest.fixture
def root(tmp_path, monkeypatch):
    """A small snapshot with both safetensors files and a text file."""
    config = make_config(SMALL)
    architecture = config_fingerprint(config)
    weights = {
        name: torch.zeros(shape, dtype=torch.bfloat16)
        for name, shape in tensor_shapes(architecture).items()
    }
    model = tmp_path / "model.safetensors"
    save_file(weights, model)
    speech = tmp_path / "speech_tokenizer" / "model.safetensors"
    speech.parent.mkdir()
    save_file({"encoder.fc.weight": torch.zeros(4, 2, dtype=torch.float32)}, speech)
    contents = {
        "config.json": json.dumps(config).encode(),
        "model.safetensors": model.read_bytes(),
        "speech_tokenizer/model.safetensors": speech.read_bytes(),
        "vocab.json": b"{}",
    }
    files = {}
    for path, content in contents.items():
        (tmp_path / path).write_bytes(content)
        files[path] = {"size": len(content), "sha256": hashlib.sha256(content).hexdigest()}
    monkeypatch.setitem(RELEASE, "architecture", architecture)
    monkeypatch.setitem(RELEASE, "files", files)
    monkeypatch.setitem(RELEASE, "trained", list(trained_tensors(tensor_shapes(architecture))))
    monkeypatch.setitem(
        RELEASE,
        "speech_tokenizer_header_sha256",
        safetensors_header_digest(speech),
    )
    verify_snapshot(tmp_path)
    return tmp_path


def test_small_snapshot(root):
    """The synthetic snapshot passes header and file checks."""
    verify_snapshot(root)
    assert safetensors_header_digest(root / "speech_tokenizer/model.safetensors") == (
        RELEASE["speech_tokenizer_header_sha256"]
    )


def test_wrong_config(root):
    """Changing any architecture field changes the header fingerprint."""
    config = json.loads((root / "config.json").read_bytes())
    config["talker_config"]["code_predictor_config"]["num_hidden_layers"] += 1
    (root / "config.json").write_text(json.dumps(config))
    with pytest.raises(ValueError, match="^config.json: architecture"):
        verify_headers(root)


@pytest.mark.parametrize(
    "tensors, missing, unexpected",
    [
        (
            {"talker.model.layers.0.input_layernorm.weight": None},
            [("talker.model.layers.0.input_layernorm.weight", ("BF16", (6,)))],
            [],
        ),
        (
            {"talker.model.norm.weight": torch.zeros(6, dtype=torch.float32)},
            [("talker.model.norm.weight", ("BF16", (6,)))],
            [("talker.model.norm.weight", ("F32", (6,)))],
        ),
        (
            {"talker.unexpected.weight": torch.zeros(6, dtype=torch.bfloat16)},
            [],
            [("talker.unexpected.weight", ("BF16", (6,)))],
        ),
    ],
    ids=["missing", "dtype", "extra"],
)
def test_wrong_header(root, tensors, missing, unexpected):
    """The header check names up to three missing or unexpected tensors."""
    model = root / "model.safetensors"
    loaded = load_file(model)
    for name, value in tensors.items():
        if value is None:
            loaded.pop(name, None)
        else:
            loaded[name] = value
    save_file(loaded, model)
    with pytest.raises(ValueError) as error:
        verify_headers(root)
    assert str(error.value) == f"model.safetensors: missing {missing}, unexpected {unexpected}"


def test_wrong_speech_header(root):
    """The speech tokenizer header digest is checked independently."""
    path = root / "speech_tokenizer/model.safetensors"
    save_file({"encoder.fc.weight": torch.zeros(3, 2, dtype=torch.float32)}, path)
    with pytest.raises(ValueError, match="^speech_tokenizer/model.safetensors: header SHA-256"):
        verify_headers(root)


@pytest.mark.parametrize("path, offset", [("model.safetensors", 1), ("vocab.json", -1)])
def test_wrong_file(root, path, offset):
    """Every pinned file is checked by size and content."""
    content, pin = (root / path).read_bytes(), RELEASE["files"][path]
    changed = content[:-1] + b"5"
    (root / path).write_bytes(changed)
    with pytest.raises(ValueError) as error:
        verify_snapshot(root)
    digest = hashlib.sha256(changed).hexdigest()
    assert str(error.value) == f"{path}: SHA-256 {digest}, pinned {pin['sha256']}"
    RELEASE["files"][path] = pin | {"size": len(content) + offset}
    with pytest.raises(ValueError) as error:
        verify_snapshot(root)
    assert str(error.value) == f"{path}: {len(content)} bytes, pinned {len(content) + offset}"


def test_verify_weights(root, monkeypatch):
    """The weights digest rejects a different tensor set and accepts the pinned one."""
    weights = load_file(root / "model.safetensors")
    digest = weights_digest(weights)
    monkeypatch.setitem(RELEASE, "weights_sha256", digest)
    verify_weights(weights)
    weights["talker.model.norm.weight"] = torch.ones_like(weights["talker.model.norm.weight"])
    with pytest.raises(ValueError) as error:
        verify_weights(weights)
    assert str(error.value) == (
        f"model.safetensors: weights SHA-256 {weights_digest(weights)}, pinned {digest}"
    )


@pytest.mark.skipif("QWEN3_TTS" not in os.environ, reason="QWEN3_TTS is not set")
def test_pinned_release():
    """Optional check against a local download of the pinned revision."""
    snapshot = Path(os.environ["QWEN3_TTS"])
    verify_snapshot(snapshot)
    config = json.loads((snapshot / "config.json").read_bytes())
    assert config_fingerprint(config) == RELEASE["architecture"]
    weights = load_file(snapshot / "model.safetensors")
    verify_weights(weights)
    assert set(weights) == set(tensor_shapes(RELEASE["architecture"]))
    assert list(trained_tensors(weights)) == list(RELEASE["trained"])
    embedding = make_speaker_embedding()
    assert embedding.shape == tuple(FIXTURES["speaker"]["shape"])
    for name in ("tts-recipe", "tts-short"):
        assert fixture(name)["min_tokens"] == 2
