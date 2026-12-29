# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Qwen3-TTS 12 Hz 0.6B Base, RFC #1478 row 01.

``checkpoint.json`` pins the Hugging Face snapshot, its architecture and the
``weights_sha256`` digest.  ``fixtures.json`` pins the speaker embedding and
both P0 fixtures.  The speaker embedding is synthetic: it comes from a fixed
seed and never from a real recording.
"""

import hashlib
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open

from rl_engine.moe.contract import tensor_sha256

RELEASE = json.loads(Path(__file__).with_name("checkpoint.json").read_bytes())
FIXTURES = json.loads(Path(__file__).with_name("fixtures.json").read_bytes())


def tensor_shapes(architecture: Mapping[str, Any]) -> dict[str, tuple[int, ...]]:
    """Name and shape of every tensor in ``model.safetensors`` for this architecture."""
    talker = architecture["talker"]
    predictor = talker["code_predictor"]
    speaker = architecture["speaker_encoder"]
    width = talker["hidden_size"]
    q_width = talker["num_attention_heads"] * talker["head_dim"]
    kv_width = talker["num_key_value_heads"] * talker["head_dim"]
    ffn = talker["intermediate_size"]

    shapes: dict[str, tuple[int, ...]] = {
        "talker.model.text_embedding.weight": (
            talker["text_vocab_size"],
            talker["text_hidden_size"],
        ),
        "talker.model.codec_embedding.weight": (talker["vocab_size"], width),
        "talker.model.norm.weight": (width,),
    }
    layer: dict[str, tuple[int, ...]] = {
        "input_layernorm.weight": (width,),
        "post_attention_layernorm.weight": (width,),
        "self_attn.q_proj.weight": (q_width, width),
        "self_attn.k_proj.weight": (kv_width, width),
        "self_attn.v_proj.weight": (kv_width, width),
        "self_attn.o_proj.weight": (width, q_width),
        "self_attn.q_norm.weight": (talker["head_dim"],),
        "self_attn.k_norm.weight": (talker["head_dim"],),
        "mlp.gate_proj.weight": (ffn, width),
        "mlp.up_proj.weight": (ffn, width),
        "mlp.down_proj.weight": (width, ffn),
    }
    for index in range(talker["num_hidden_layers"]):
        for name, shape in layer.items():
            shapes[f"talker.model.layers.{index}.{name}"] = shape

    text_width = talker["text_hidden_size"]
    shapes |= {
        "talker.text_projection.linear_fc1.weight": (text_width, text_width),
        "talker.text_projection.linear_fc1.bias": (text_width,),
        "talker.text_projection.linear_fc2.weight": (width, text_width),
        "talker.text_projection.linear_fc2.bias": (width,),
        "talker.codec_head.weight": (talker["vocab_size"], width),
        "talker.code_predictor.model.norm.weight": (predictor["hidden_size"],),
    }

    p_width = predictor["hidden_size"]
    p_q_width = predictor["num_attention_heads"] * predictor["head_dim"]
    p_kv_width = predictor["num_key_value_heads"] * predictor["head_dim"]
    p_ffn = predictor["intermediate_size"]
    predictor_layer: dict[str, tuple[int, ...]] = {
        "input_layernorm.weight": (p_width,),
        "post_attention_layernorm.weight": (p_width,),
        "self_attn.q_proj.weight": (p_q_width, p_width),
        "self_attn.k_proj.weight": (p_kv_width, p_width),
        "self_attn.v_proj.weight": (p_kv_width, p_width),
        "self_attn.o_proj.weight": (p_width, p_q_width),
        "self_attn.q_norm.weight": (predictor["head_dim"],),
        "self_attn.k_norm.weight": (predictor["head_dim"],),
        "mlp.gate_proj.weight": (p_ffn, p_width),
        "mlp.up_proj.weight": (p_ffn, p_width),
        "mlp.down_proj.weight": (p_width, p_ffn),
    }
    for index in range(predictor["num_hidden_layers"]):
        for name, shape in predictor_layer.items():
            shapes[f"talker.code_predictor.model.layers.{index}.{name}"] = shape
    for index in range(talker["num_code_groups"] - 1):
        shapes[f"talker.code_predictor.model.codec_embedding.{index}.weight"] = (
            predictor["vocab_size"],
            width,
        )
        shapes[f"talker.code_predictor.lm_head.{index}.weight"] = (
            predictor["vocab_size"],
            p_width,
        )

    mel = speaker["mel_dim"]
    channels = speaker["enc_channels"]
    kernels = speaker["enc_kernel_sizes"]
    scale = speaker["enc_res2net_scale"]
    se_channels = speaker["enc_se_channels"]
    attention = speaker["enc_attention_channels"]
    shapes["speaker_encoder.blocks.0.conv.weight"] = (channels[0], mel, kernels[0])
    shapes["speaker_encoder.blocks.0.conv.bias"] = (channels[0],)
    for index in range(1, len(channels) - 1):
        out_channels = channels[index]
        in_channels = channels[index - 1]
        prefix = f"speaker_encoder.blocks.{index}"
        shapes[f"{prefix}.tdnn1.conv.weight"] = (out_channels, in_channels, 1)
        shapes[f"{prefix}.tdnn1.conv.bias"] = (out_channels,)
        for sub_index in range(scale - 1):
            shapes[f"{prefix}.res2net_block.blocks.{sub_index}.conv.weight"] = (
                out_channels // scale,
                out_channels // scale,
                kernels[index],
            )
            shapes[f"{prefix}.res2net_block.blocks.{sub_index}.conv.bias"] = (
                out_channels // scale,
            )
        shapes[f"{prefix}.tdnn2.conv.weight"] = (out_channels, out_channels, 1)
        shapes[f"{prefix}.tdnn2.conv.bias"] = (out_channels,)
        shapes[f"{prefix}.se_block.conv1.weight"] = (se_channels, out_channels, 1)
        shapes[f"{prefix}.se_block.conv1.bias"] = (se_channels,)
        shapes[f"{prefix}.se_block.conv2.weight"] = (out_channels, se_channels, 1)
        shapes[f"{prefix}.se_block.conv2.bias"] = (out_channels,)
    last = channels[-1]
    shapes["speaker_encoder.mfa.conv.weight"] = (last, last, kernels[-1])
    shapes["speaker_encoder.mfa.conv.bias"] = (last,)
    shapes["speaker_encoder.asp.tdnn.conv.weight"] = (attention, last * 3, 1)
    shapes["speaker_encoder.asp.tdnn.conv.bias"] = (attention,)
    shapes["speaker_encoder.asp.conv.weight"] = (last, attention, 1)
    shapes["speaker_encoder.asp.conv.bias"] = (last,)
    shapes["speaker_encoder.fc.weight"] = (speaker["enc_dim"], last * 2, 1)
    shapes["speaker_encoder.fc.bias"] = (speaker["enc_dim"],)
    return shapes


def trained_tensors(shapes: Mapping[str, Any]) -> tuple[str, ...]:
    """Names that the GRPO recipe trains: ``talker.model.*`` and the output head."""
    return tuple(
        sorted(name for name in shapes if name.startswith(("talker.model.", "talker.codec_head.")))
    )


def _pick(source: Mapping[str, Any], keys: tuple[str, ...]) -> dict[str, Any]:
    return {key: source[key] for key in keys}


def config_fingerprint(config: Mapping[str, Any]) -> dict[str, Any]:
    """Architecture fields that determine the pinned tensor headers and numerics."""
    talker = config["talker_config"]
    predictor = talker["code_predictor_config"]
    speaker = config["speaker_encoder_config"]
    return {
        "architectures": config["architectures"],
        "model_type": config["model_type"],
        "tokenizer_type": config["tokenizer_type"],
        "tts_model_type": config["tts_model_type"],
        "tts_model_size": config["tts_model_size"],
        "token_ids": {
            "assistant": config["assistant_token_id"],
            "im_start": config["im_start_token_id"],
            "im_end": config["im_end_token_id"],
            "tts_pad": config["tts_pad_token_id"],
            "tts_bos": config["tts_bos_token_id"],
            "tts_eos": config["tts_eos_token_id"],
        },
        "talker": {
            **_pick(
                talker,
                (
                    "model_type",
                    "hidden_size",
                    "intermediate_size",
                    "num_hidden_layers",
                    "num_attention_heads",
                    "num_key_value_heads",
                    "head_dim",
                    "hidden_act",
                    "attention_bias",
                    "attention_dropout",
                    "initializer_range",
                    "rms_norm_eps",
                    "rope_theta",
                    "rope_scaling",
                    "max_position_embeddings",
                    "sliding_window",
                    "use_sliding_window",
                    "use_cache",
                    "position_id_per_seconds",
                    "text_hidden_size",
                    "text_vocab_size",
                    "vocab_size",
                    "num_code_groups",
                    "codec_pad_id",
                    "codec_bos_id",
                    "codec_eos_token_id",
                    "codec_nothink_id",
                    "codec_think_id",
                    "codec_think_bos_id",
                    "codec_think_eos_id",
                    "codec_language_id",
                    "spk_id",
                    "spk_is_dialect",
                ),
            ),
            "code_predictor": _pick(
                predictor,
                (
                    "model_type",
                    "hidden_size",
                    "intermediate_size",
                    "num_hidden_layers",
                    "num_attention_heads",
                    "num_key_value_heads",
                    "head_dim",
                    "hidden_act",
                    "attention_bias",
                    "attention_dropout",
                    "initializer_range",
                    "rms_norm_eps",
                    "rope_theta",
                    "max_position_embeddings",
                    "vocab_size",
                    "num_code_groups",
                    "layer_types",
                    "tie_word_embeddings",
                    "use_cache",
                    "use_sliding_window",
                ),
            ),
        },
        "speaker_encoder": {
            "enc_dim": speaker["enc_dim"],
            "sample_rate": speaker["sample_rate"],
            "mel_dim": 128,
            "enc_channels": [512, 512, 512, 512, 1536],
            "enc_kernel_sizes": [5, 3, 3, 3, 1],
            "enc_dilations": [1, 2, 3, 4, 1],
            "enc_attention_channels": 128,
            "enc_res2net_scale": 8,
            "enc_se_channels": 128,
        },
    }


def _diff_paths(
    actual: Mapping[str, Any], expected: Mapping[str, Any], prefix: str = ""
) -> list[str]:
    paths: list[str] = []
    for key in sorted(set(actual) | set(expected)):
        path = f"{prefix}.{key}" if prefix else key
        if key not in actual:
            paths.append(f"{path} (pinned)")
        elif key not in expected:
            paths.append(f"{path} (unexpected)")
        elif isinstance(actual[key], Mapping) and isinstance(expected[key], Mapping):
            paths.extend(_diff_paths(actual[key], expected[key], path))
        elif actual[key] != expected[key]:
            paths.append(path)
    return paths


def validate_config(config: Mapping[str, Any]) -> None:
    """Accept only the pinned 0.6B architecture; the 1.7B config is rejected."""
    actual = config_fingerprint(config)
    expected = RELEASE["architecture"]
    if actual["tts_model_size"] != expected["tts_model_size"]:
        raise ValueError(
            f"config.json: tts_model_size {actual['tts_model_size']!r} is not "
            f"{expected['tts_model_size']!r}; only the 0.6B model is allowed"
        )
    if actual != expected:
        fields = ", ".join(_diff_paths(actual, expected))
        raise ValueError(f"config.json: fields {fields} are not pinned")


def safetensors_header_digest(path: Path) -> str:
    """Canonical digest of a safetensors header: name, dtype and shape of every tensor."""
    with path.open("rb") as stream:
        size = int.from_bytes(stream.read(8), "little")
        header = json.loads(stream.read(size))
    entries = {
        name: [value["dtype"], value["shape"]]
        for name, value in header.items()
        if name != "__metadata__"
    }
    payload = json.dumps(entries, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()


def verify_headers(root: Path) -> None:
    """Compare the config and both safetensors headers with the pinned values."""
    config = json.loads((root / "config.json").read_bytes())
    validate_config(config)
    expected = {
        name: ("BF16", shape)
        for name, shape in tensor_shapes(config_fingerprint(config)).items()
    }
    found = {}
    with safe_open(root / "model.safetensors", "pt") as file:
        for name in file.keys():
            tensor = file.get_slice(name)
            found[name] = (tensor.get_dtype(), tuple(tensor.get_shape()))
    if found != expected:
        missing = sorted(expected.items() - found.items())[:3]
        unexpected = sorted(found.items() - expected.items())[:3]
        raise ValueError(f"model.safetensors: missing {missing}, unexpected {unexpected}")

    speech = safetensors_header_digest(root / "speech_tokenizer/model.safetensors")
    pinned = RELEASE["speech_tokenizer_header_sha256"]
    if speech != pinned:
        raise ValueError(
            f"speech_tokenizer/model.safetensors: header SHA-256 {speech}, pinned {pinned}"
        )


def verify_snapshot(root: Path) -> None:
    """Check the headers, then size and SHA-256 of every pinned file."""
    verify_headers(root)
    for path, pin in RELEASE["files"].items():
        if (size := (root / path).stat().st_size) != pin["size"]:
            raise ValueError(f"{path}: {size} bytes, pinned {pin['size']}")
        digest = hashlib.sha256()
        with (root / path).open("rb") as stream:
            while chunk := stream.read(1 << 20):
                digest.update(chunk)
        if (sha256 := digest.hexdigest()) != pin["sha256"]:
            raise ValueError(f"{path}: SHA-256 {sha256}, pinned {pin['sha256']}")


def parameter_dtype(name: str) -> torch.dtype:
    """Every tensor in the pinned checkpoint is BF16."""
    del name
    return torch.bfloat16


def weights_digest(weights: Mapping[str, torch.Tensor]) -> str:
    """Digest of name, dtype, shape and bits of every tensor."""
    lines = (f"{name} {x.dtype}{list(x.shape)} {tensor_sha256(x)}\n" for name, x in weights.items())
    return hashlib.sha256("".join(sorted(lines)).encode()).hexdigest()


def verify_weights(weights: Mapping[str, torch.Tensor]) -> None:
    """Accept only the pinned model weights with their pinned dtypes."""
    if (sha256 := weights_digest(weights)) != RELEASE["weights_sha256"]:
        raise ValueError(
            f"model.safetensors: weights SHA-256 {sha256}, pinned {RELEASE['weights_sha256']}"
        )


def make_speaker_embedding() -> torch.Tensor:
    """The fixed synthetic speaker embedding of the P0 fixtures.

    The normal values are drawn in FP64 so the bits do not depend on the CPU
    vector width, then rounded once to the FP32 value used by the recipe.
    """
    spec = FIXTURES["speaker"]
    generator = torch.Generator().manual_seed(spec["seed"])
    embedding = torch.empty(tuple(spec["shape"]), dtype=torch.float64)
    embedding.normal_(0, 1, generator=generator)
    embedding = embedding.float()
    if (sha256 := tensor_sha256(embedding)) != spec["digest"]:
        raise ValueError(f"speaker embedding: SHA-256 {sha256}, pinned {spec['digest']}")
    return embedding


def fixture(name: str) -> Mapping[str, Any]:
    """One P0 fixture (``tts-recipe`` or ``tts-short``) from ``fixtures.json``."""
    if name not in ("tts-recipe", "tts-short"):
        raise KeyError(f"unknown fixture {name!r}")
    return FIXTURES[name]
