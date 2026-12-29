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
    token_ids = architecture["token_ids"]
    return {
        "architectures": architecture["architectures"],
        "model_type": architecture["model_type"],
        "tokenizer_type": architecture["tokenizer_type"],
        "tts_model_type": architecture["tts_model_type"],
        "tts_model_size": architecture["tts_model_size"],
        "assistant_token_id": token_ids["assistant"],
        "im_start_token_id": token_ids["im_start"],
        "im_end_token_id": token_ids["im_end"],
        "tts_pad_token_id": token_ids["tts_pad"],
        "tts_bos_token_id": token_ids["tts_bos"],
        "tts_eos_token_id": token_ids["tts_eos"],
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
    "architectures": ["Qwen3TTSForConditionalGeneration"],
    "model_type": "qwen3_tts",
    "tokenizer_type": "qwen3_tts_tokenizer_12hz",
    "tts_model_type": "base",
    "tts_model_size": "0b6",
    "token_ids": {
        "assistant": 7,
        "im_start": 1,
        "im_end": 2,
        "tts_pad": 3,
        "tts_bos": 4,
        "tts_eos": 5,
    },
    "talker": {
        "model_type": "qwen3_tts_talker",
        "hidden_size": 6,
        "intermediate_size": 7,
        "num_hidden_layers": 1,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "head_dim": 3,
        "hidden_act": "silu",
        "attention_bias": False,
        "attention_dropout": 0,
        "initializer_range": 0.02,
        "rms_norm_eps": 1e-06,
        "rope_theta": 1000000,
        "rope_scaling": {
            "interleaved": True,
            "mrope_section": [24, 20, 20],
            "rope_type": "default",
            "type": "default",
        },
        "max_position_embeddings": 32768,
        "sliding_window": None,
        "use_sliding_window": False,
        "use_cache": True,
        "position_id_per_seconds": 13,
        "text_hidden_size": 4,
        "text_vocab_size": 11,
        "vocab_size": 10,
        "num_code_groups": 3,
        "codec_pad_id": 8,
        "codec_bos_id": 9,
        "codec_eos_token_id": 10,
        "codec_nothink_id": 11,
        "codec_think_id": 12,
        "codec_think_bos_id": 13,
        "codec_think_eos_id": 14,
        "codec_language_id": {"english": 15},
        "spk_id": {},
        "spk_is_dialect": {},
        "code_predictor": {
            "model_type": "qwen3_tts_talker_code_predictor",
            "num_hidden_layers": 1,
            "hidden_size": 5,
            "intermediate_size": 8,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 2,
            "hidden_act": "silu",
            "attention_bias": False,
            "attention_dropout": 0,
            "initializer_range": 0.02,
            "rms_norm_eps": 1e-06,
            "rope_theta": 1000000,
            "max_position_embeddings": 65536,
            "vocab_size": 9,
            "num_code_groups": 3,
            "layer_types": ["full_attention"],
            "tie_word_embeddings": False,
            "use_cache": True,
            "use_sliding_window": False,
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
        json_digest(RELEASE) == "fd6813b5cb41db7b8f270d617e0baebb00a08404c48db9cbaea059a65c58583f"
    )
    assert (
        json_digest(FIXTURES) == "5cab47c6919cafbe27f73927b3b99ef661519cb9b933bf04452c017bcf44172a"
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
    assert fixture("tts-recipe")["end_at_first_allowed_frame"] is False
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


SHAPE_FIELDS = (
    ("architectures",),
    ("model_type",),
    ("tokenizer_type",),
    ("tts_model_type",),
    ("token_ids", "assistant"),
    ("token_ids", "im_start"),
    ("token_ids", "im_end"),
    ("token_ids", "tts_pad"),
    ("token_ids", "tts_bos"),
    ("token_ids", "tts_eos"),
    ("talker", "model_type"),
    ("talker", "hidden_size"),
    ("talker", "intermediate_size"),
    ("talker", "num_hidden_layers"),
    ("talker", "num_attention_heads"),
    ("talker", "num_key_value_heads"),
    ("talker", "head_dim"),
    ("talker", "hidden_act"),
    ("talker", "attention_bias"),
    ("talker", "attention_dropout"),
    ("talker", "initializer_range"),
    ("talker", "rms_norm_eps"),
    ("talker", "rope_theta"),
    ("talker", "rope_scaling"),
    ("talker", "max_position_embeddings"),
    ("talker", "sliding_window"),
    ("talker", "use_sliding_window"),
    ("talker", "use_cache"),
    ("talker", "position_id_per_seconds"),
    ("talker", "text_hidden_size"),
    ("talker", "text_vocab_size"),
    ("talker", "vocab_size"),
    ("talker", "num_code_groups"),
    ("talker", "codec_pad_id"),
    ("talker", "codec_bos_id"),
    ("talker", "codec_eos_token_id"),
    ("talker", "codec_nothink_id"),
    ("talker", "codec_think_id"),
    ("talker", "codec_think_bos_id"),
    ("talker", "codec_think_eos_id"),
    ("talker", "codec_language_id"),
    ("talker", "spk_id"),
    ("talker", "spk_is_dialect"),
    ("talker", "code_predictor", "model_type"),
    ("talker", "code_predictor", "hidden_size"),
    ("talker", "code_predictor", "intermediate_size"),
    ("talker", "code_predictor", "num_hidden_layers"),
    ("talker", "code_predictor", "num_attention_heads"),
    ("talker", "code_predictor", "num_key_value_heads"),
    ("talker", "code_predictor", "head_dim"),
    ("talker", "code_predictor", "hidden_act"),
    ("talker", "code_predictor", "attention_bias"),
    ("talker", "code_predictor", "attention_dropout"),
    ("talker", "code_predictor", "initializer_range"),
    ("talker", "code_predictor", "rms_norm_eps"),
    ("talker", "code_predictor", "rope_theta"),
    ("talker", "code_predictor", "max_position_embeddings"),
    ("talker", "code_predictor", "vocab_size"),
    ("talker", "code_predictor", "num_code_groups"),
    ("talker", "code_predictor", "layer_types"),
    ("talker", "code_predictor", "tie_word_embeddings"),
    ("talker", "code_predictor", "use_cache"),
    ("talker", "code_predictor", "use_sliding_window"),
    ("speaker_encoder", "enc_dim"),
    ("speaker_encoder", "sample_rate"),
)


def flatten(value: Any, prefix: tuple[str, ...] = ()) -> dict[tuple[str, ...], Any]:
    if isinstance(value, dict):
        result = {}
        for key, item in value.items():
            result.update(flatten(item, prefix + (key,)))
        return result
    return {prefix: value}


TOKEN_IDS = {
    "assistant": "assistant_token_id",
    "im_start": "im_start_token_id",
    "im_end": "im_end_token_id",
    "tts_pad": "tts_pad_token_id",
    "tts_bos": "tts_bos_token_id",
    "tts_eos": "tts_eos_token_id",
}


def raw_config_path(path):
    if path[0] == "token_ids":
        return (TOKEN_IDS[path[1]],)
    if path[0] == "talker":
        rest = path[1:]
        if rest[0] == "code_predictor":
            return ("talker_config", "code_predictor_config", *rest[1:])
        return ("talker_config", *rest)
    if path[0] == "speaker_encoder":
        return ("speaker_encoder_config", *path[1:])
    return path


def config_value(path):
    value = config_fingerprint(make_config(RELEASE["architecture"]))
    for key in path:
        value = value[key]
    return value


@pytest.mark.parametrize("path", SHAPE_FIELDS)
def test_wrong_config(root, path):
    """Changing any pinned field is rejected and the error names the path."""
    config = json.loads((root / "config.json").read_bytes())
    value = config_value(path)
    if isinstance(value, list):
        changed = value + ["extra"]
    elif isinstance(value, dict):
        changed = dict(value)
        changed["unexpected"] = 1
    elif isinstance(value, bool):
        changed = not value
    elif isinstance(value, (int, float)):
        changed = value + 1
    elif value is None:
        changed = 1
    else:
        changed = value + "_x"
    target = config
    raw_path = raw_config_path(path)
    for key in raw_path[:-1]:
        target = target[key]
    target[raw_path[-1]] = changed
    (root / "config.json").write_text(json.dumps(config))
    with pytest.raises(ValueError, match="^config.json: fields "):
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
