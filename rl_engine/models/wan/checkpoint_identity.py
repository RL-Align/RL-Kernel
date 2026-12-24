# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Wan checkpoint identity and metadata verification (RFC #1352 row 01).

This module is deliberately pure standard-library Python so metadata, header
and fixture checks work on CPU-only hosts even when torch is unavailable.
"""

from __future__ import annotations

import fnmatch
import hashlib
import json
import math
import os
import re
import struct
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

MANIFEST_PATH = Path(__file__).parent / "checkpoint.json"

SCHEMA_VERSION = "wan-checkpoint-identity-v1"
BF16_DIGEST_SPEC = "rlk-wan-bf16-tensors-v1"
PRECISION_MAP_ID = "verl-omni-wan-all-parameters-bf16-v1"
BF16_SCOPE = (
    "all 825 transformer tensors, including time_embedder, scale_shift_table, "
    "norm2, norm_q, norm_k"
)

MAX_HEADER_BYTES = 64 * 1024 * 1024
_STREAM_CHUNK = 1024 * 1024
_HEX64 = re.compile(r"^[0-9a-f]{64}$")

_DTYPE_BYTES = {
    "F64": 8,
    "F32": 4,
    "F16": 2,
    "BF16": 2,
    "I64": 8,
    "I32": 4,
    "I16": 2,
    "I8": 1,
    "U8": 1,
    "BOOL": 1,
    "F8_E4M3": 1,
    "F8_E5M2": 1,
}

_PROFILE_SPEC = {
    "wan2.1-t2v-1.3b": {
        "hf_repo": "Wan-AI/Wan2.1-T2V-1.3B-Diffusers",
        "revision": "0fad780a534b6463e45facd96134c9f345acfa5b",
        "license": "Apache-2.0",
        "file_count": 20,
        "transformer_shards": 2,
        "text_encoder_shards": 5,
        "text_encoder_dtype": "F32",
        "text_encoder_torch_dtype": "float32",
        "vae_keys": 11,
        "scheduler_keys": 26,
    },
    "wan2.2-ti2v-5b": {
        "hf_repo": "Wan-AI/Wan2.2-TI2V-5B-Diffusers",
        "revision": "b8fff7315c768468a5333511427288870b2e9635",
        "license": "Apache-2.0",
        "file_count": 21,
        "transformer_shards": 5,
        "text_encoder_shards": 3,
        "text_encoder_dtype": "BF16",
        "text_encoder_torch_dtype": "bfloat16",
        "vae_keys": 19,
        "scheduler_keys": 28,
    },
}

_PIPELINE_KEYS = frozenset(
    {
        "_class_name",
        "_diffusers_version",
        "scheduler",
        "text_encoder",
        "tokenizer",
        "transformer",
        "vae",
        "expand_timesteps",
        "boundary_ratio",
        "transformer_2",
    }
)
_TRANSFORMER_KEYS = frozenset(
    {
        "_class_name",
        "_diffusers_version",
        "added_kv_proj_dim",
        "attention_head_dim",
        "cross_attn_norm",
        "eps",
        "ffn_dim",
        "freq_dim",
        "image_dim",
        "in_channels",
        "num_attention_heads",
        "num_layers",
        "out_channels",
        "patch_size",
        "pos_embed_seq_len",
        "qk_norm",
        "rope_max_seq_len",
        "text_dim",
    }
)
_VAE_KEYS_1_3B = frozenset(
    {
        "_class_name",
        "_diffusers_version",
        "attn_scales",
        "base_dim",
        "dim_mult",
        "dropout",
        "latents_mean",
        "latents_std",
        "num_res_blocks",
        "temperal_downsample",
        "z_dim",
    }
)
_VAE_KEYS_5B = _VAE_KEYS_1_3B | frozenset(
    {
        "clip_output",
        "decoder_base_dim",
        "in_channels",
        "is_residual",
        "out_channels",
        "patch_size",
        "scale_factor_spatial",
        "scale_factor_temporal",
    }
)
_SCHEDULER_KEYS_1_3B = frozenset(
    {
        "_class_name",
        "_diffusers_version",
        "beta_end",
        "beta_schedule",
        "beta_start",
        "disable_corrector",
        "dynamic_thresholding_ratio",
        "final_sigmas_type",
        "flow_shift",
        "lower_order_final",
        "num_train_timesteps",
        "predict_x0",
        "prediction_type",
        "rescale_betas_zero_snr",
        "sample_max_value",
        "solver_order",
        "solver_p",
        "solver_type",
        "steps_offset",
        "thresholding",
        "timestep_spacing",
        "trained_betas",
        "use_beta_sigmas",
        "use_exponential_sigmas",
        "use_flow_sigmas",
        "use_karras_sigmas",
    }
)
_SCHEDULER_KEYS_5B = _SCHEDULER_KEYS_1_3B | frozenset(
    {"time_shift_type", "use_dynamic_shifting"}
)
_TEXT_ENCODER_KEYS = frozenset(
    {
        "_name_or_path",
        "architectures",
        "classifier_dropout",
        "d_ff",
        "d_kv",
        "d_model",
        "decoder_start_token_id",
        "dense_act_fn",
        "dropout_rate",
        "eos_token_id",
        "feed_forward_proj",
        "initializer_factor",
        "is_encoder_decoder",
        "is_gated_act",
        "layer_norm_epsilon",
        "model_type",
        "num_decoder_layers",
        "num_heads",
        "num_layers",
        "output_past",
        "pad_token_id",
        "relative_attention_max_distance",
        "relative_attention_num_buckets",
        "scalable_attention",
        "tie_word_embeddings",
        "tokenizer_class",
        "torch_dtype",
        "transformers_version",
        "use_cache",
        "vocab_size",
    }
)

_COMPONENT_NAMES = frozenset(
    {"root", "pipeline", "transformer", "vae", "text_encoder", "tokenizer", "scheduler"}
)
_SHA256_SOURCES = frozenset({"hf_lfs_oid", "computed_at_revision"})
_PROFILE_KEYS = frozenset(
    {
        "checkpoint_id",
        "hf_repo",
        "revision",
        "license",
        "license_source",
        "components",
        "config_fingerprint",
        "files",
        "transformer",
        "precision_map",
    }
)
_CONFIG_NAMES = ("pipeline", "transformer", "vae", "scheduler", "text_encoder")


class CheckpointIdentityError(ValueError):
    """Raised when a Wan checkpoint/fixture contract is invalid or mismatched."""

    def __init__(self, message: str, *, report: "VerificationReport | None" = None) -> None:
        super().__init__(message)
        self.report = report


@dataclass(frozen=True)
class TensorSpec:
    dtype: str
    shape: tuple[int, ...]


@dataclass(frozen=True)
class PinnedFile:
    path: str
    size_bytes: int
    sha256: str
    sha256_source: str
    role: str
    header_bytes: int | None = None
    header_sha256: str | None = None
    tensor_count: int | None = None
    tensor_layout_sha256: str | None = None
    dtypes: tuple[str, ...] = ()


@dataclass(frozen=True)
class CheckpointProfile:
    checkpoint_id: str
    hf_repo: str
    revision: str
    license: str
    config_fingerprint: Mapping[str, Any]
    files: Mapping[str, PinnedFile]
    transformer_tensors: Mapping[str, TensorSpec]
    precision_map: Mapping[str, Any]


@dataclass(frozen=True)
class HeaderInfo:
    shard_path: str
    header_bytes: int
    header_sha256: str
    tensors: Mapping[str, TensorSpec]
    file_size: int


@dataclass(frozen=True)
class CheckResult:
    name: str
    status: str
    expected: Any
    actual: Any
    detail: str = ""


@dataclass(frozen=True)
class VerificationReport:
    checkpoint_id: str
    scope: str
    mode: str
    ok: bool
    checks: tuple[CheckResult, ...]
    digests: Mapping[str, str] = field(default_factory=dict)


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _require_hex64(value: Any, *, label: str) -> str:
    if not isinstance(value, str) or not _HEX64.fullmatch(value):
        raise CheckpointIdentityError(
            f"{label}: expected 64 lowercase hex characters, got {value!r}"
        )
    return value


def canonical_json_bytes(value: Any) -> bytes:
    """Canonical JSON used for every fingerprint/schema hash in row 01."""

    try:
        text = json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
            allow_nan=False,
        )
    except (TypeError, ValueError) as exc:
        raise CheckpointIdentityError(f"value is not canonical JSON: {exc}") from exc
    return text.encode("utf-8")


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _pairs_no_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise CheckpointIdentityError(f"duplicate JSON key {key!r}")
        result[key] = value
    return result


def _reject_json_constant(token: str) -> Any:
    raise CheckpointIdentityError(f"non-finite JSON constant {token!r} is not allowed")


def loads_strict_json(text: str, *, label: str = "JSON") -> Any:
    try:
        return json.loads(
            text,
            object_pairs_hook=_pairs_no_duplicates,
            parse_constant=_reject_json_constant,
        )
    except CheckpointIdentityError as exc:
        raise CheckpointIdentityError(f"{label}: {exc}") from exc
    except (json.JSONDecodeError, UnicodeDecodeError, ValueError) as exc:
        raise CheckpointIdentityError(f"{label}: invalid JSON: {exc}") from exc


def parse_strict_json_bytes(data: bytes, *, label: str = "JSON") -> Any:
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise CheckpointIdentityError(f"{label}: invalid UTF-8: {exc}") from exc
    return loads_strict_json(text, label=label)


def _load_json_file(path: Path, *, label: str) -> Any:
    try:
        data = path.read_bytes()
    except OSError as exc:
        raise CheckpointIdentityError(f"{label}: failed to read {path}: {exc}") from exc
    return parse_strict_json_bytes(data, label=label)


def _json_type_name(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "bool"
    if isinstance(value, int):
        return "int"
    if isinstance(value, float):
        return "float"
    if isinstance(value, str):
        return "str"
    if isinstance(value, list):
        return "list"
    if isinstance(value, dict):
        return "dict"
    return type(value).__name__


def _json_equal(expected: Any, actual: Any) -> bool:
    """Type-strict JSON equality (rejects bool-as-int and int/float aliasing)."""

    if isinstance(expected, bool) or isinstance(actual, bool):
        return type(expected) is type(actual) and expected == actual
    if expected is None or actual is None:
        return expected is None and actual is None
    if isinstance(expected, (int, float)) and isinstance(actual, (int, float)):
        return type(expected) is type(actual) and expected == actual
    if isinstance(expected, str) and isinstance(actual, str):
        return expected == actual
    if isinstance(expected, list) and isinstance(actual, list):
        return len(expected) == len(actual) and all(
            _json_equal(a, b) for a, b in zip(expected, actual, strict=False)
        )
    if isinstance(expected, dict) and isinstance(actual, dict):
        if set(expected) != set(actual):
            return False
        return all(_json_equal(expected[k], actual[k]) for k in expected)
    return False


def _require_mapping(value: Any, *, label: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise CheckpointIdentityError(
            f"{label}: expected JSON object, got {_json_type_name(value)}"
        )
    for key in value:
        if not isinstance(key, str):
            raise CheckpointIdentityError(f"{label}: object key {key!r} is not a string")
    return value


def _require_exact_keys(
    mapping: Mapping[str, Any], expected_keys: frozenset[str] | set[str], *, label: str
) -> None:
    keys = set(mapping)
    expected = set(expected_keys)
    if keys == expected:
        return
    missing = sorted(expected - keys, key=lambda k: k.encode("utf-8"))
    extra = sorted(keys - expected, key=lambda k: k.encode("utf-8"))
    parts = []
    if missing:
        parts.append(f"missing keys {missing}")
    if extra:
        parts.append(f"unexpected keys {extra}")
    raise CheckpointIdentityError(f"{label}: {'; '.join(parts)}")


def _require_keys_present(
    mapping: Mapping[str, Any], required: Sequence[str], *, label: str
) -> None:
    missing = [key for key in required if key not in mapping]
    if missing:
        raise CheckpointIdentityError(f"{label}: missing keys {missing}")


def _relative_posix_path(path: Any, *, label: str) -> str:
    if not isinstance(path, str) or not path:
        raise CheckpointIdentityError(f"{label}: path must be a non-empty string, got {path!r}")
    if "\\" in path or path.startswith("/") or path.endswith("/"):
        raise CheckpointIdentityError(f"{label}: path {path!r} is not a relative POSIX path")
    parts = path.split("/")
    if any(part in ("", ".", "..") for part in parts):
        raise CheckpointIdentityError(f"{label}: path {path!r} contains an invalid segment")
    return path


def _normalize_pipeline_config(raw: Mapping[str, Any]) -> dict[str, Any]:
    raw = _require_mapping(raw, label="model_index.json")
    normalized = dict(raw)
    normalized.setdefault("expand_timesteps", False)
    normalized.setdefault("boundary_ratio", None)
    normalized.setdefault("transformer_2", [None, None])
    _require_exact_keys(normalized, _PIPELINE_KEYS, label="model_index.json")
    if normalized["_class_name"] != "WanPipeline":
        raise CheckpointIdentityError(
            f"model_index.json: _class_name expected 'WanPipeline', got "
            f"{normalized['_class_name']!r}"
        )
    if not isinstance(normalized["_diffusers_version"], str):
        raise CheckpointIdentityError("model_index.json: _diffusers_version must be a string")
    if not isinstance(normalized["expand_timesteps"], bool):
        raise CheckpointIdentityError("model_index.json: expand_timesteps must be bool")
    if normalized["boundary_ratio"] is not None and not _is_number(
        normalized["boundary_ratio"]
    ):
        raise CheckpointIdentityError(
            "model_index.json: boundary_ratio must be null or a finite number"
        )
    if not isinstance(normalized["transformer_2"], list) or len(normalized["transformer_2"]) != 2:
        raise CheckpointIdentityError("model_index.json: transformer_2 must be a 2-item list")
    expected_components = {
        "scheduler": ["diffusers", "UniPCMultistepScheduler"],
        "text_encoder": ["transformers", "UMT5EncoderModel"],
        "tokenizer": ["transformers", "T5TokenizerFast"],
        "transformer": ["diffusers", "WanTransformer3DModel"],
        "vae": ["diffusers", "AutoencoderKLWan"],
    }
    for key, expected in expected_components.items():
        if not _json_equal(normalized[key], expected):
            raise CheckpointIdentityError(
                f"model_index.json: {key} expected {expected!r}, got {normalized[key]!r}"
            )
    return normalized


def _normalize_transformer_config(raw: Mapping[str, Any]) -> dict[str, Any]:
    raw = _require_mapping(raw, label="transformer/config.json")
    normalized = dict(raw)
    normalized.setdefault("pos_embed_seq_len", None)
    _require_exact_keys(normalized, _TRANSFORMER_KEYS, label="transformer/config.json")
    if normalized["_class_name"] != "WanTransformer3DModel":
        raise CheckpointIdentityError(
            f"transformer/config.json: _class_name expected 'WanTransformer3DModel', got "
            f"{normalized['_class_name']!r}"
        )
    if not isinstance(normalized["_diffusers_version"], str):
        raise CheckpointIdentityError(
            "transformer/config.json: _diffusers_version must be a string"
        )
    for key in (
        "attention_head_dim",
        "ffn_dim",
        "freq_dim",
        "in_channels",
        "num_attention_heads",
        "num_layers",
        "out_channels",
        "rope_max_seq_len",
        "text_dim",
    ):
        if not _is_int(normalized[key]) or normalized[key] <= 0:
            raise CheckpointIdentityError(
                f"transformer/config.json: {key} must be a positive int, got {normalized[key]!r}"
            )
    if normalized["image_dim"] is not None:
        raise CheckpointIdentityError(
            f"transformer/config.json: image_dim must be null for Phase A, got "
            f"{normalized['image_dim']!r}"
        )
    if normalized["added_kv_proj_dim"] is not None:
        raise CheckpointIdentityError(
            f"transformer/config.json: added_kv_proj_dim must be null for Phase A, got "
            f"{normalized['added_kv_proj_dim']!r}"
        )
    if normalized["pos_embed_seq_len"] is not None:
        raise CheckpointIdentityError(
            f"transformer/config.json: pos_embed_seq_len must be null for Phase A, got "
            f"{normalized['pos_embed_seq_len']!r}"
        )
    if not isinstance(normalized["cross_attn_norm"], bool):
        raise CheckpointIdentityError("transformer/config.json: cross_attn_norm must be bool")
    if normalized["qk_norm"] != "rms_norm_across_heads":
        raise CheckpointIdentityError(
            f"transformer/config.json: unsupported qk_norm {normalized['qk_norm']!r}"
        )
    if not _is_number(normalized["eps"]) or normalized["eps"] <= 0:
        raise CheckpointIdentityError(
            f"transformer/config.json: eps must be a positive number, got {normalized['eps']!r}"
        )
    patch_size = normalized["patch_size"]
    if (
        not isinstance(patch_size, list)
        or len(patch_size) != 3
        or any(not _is_int(dim) or dim <= 0 for dim in patch_size)
    ):
        raise CheckpointIdentityError(
            f"transformer/config.json: patch_size must be 3 positive ints, got {patch_size!r}"
        )
    if patch_size != [1, 2, 2]:
        raise CheckpointIdentityError(
            f"transformer/config.json: patch_size must be [1, 2, 2] for Phase A, got "
            f"{patch_size!r}"
        )
    return normalized


def _normalize_vae_config(
    raw: Mapping[str, Any],
    *,
    expected_keys: frozenset[str] | None = None,
    summary_values: bool = False,
) -> dict[str, Any]:
    raw = _require_mapping(raw, label="vae/config.json")
    normalized = dict(raw)
    z_dim = normalized.get("z_dim")
    if not _is_int(z_dim) or z_dim <= 0:
        raise CheckpointIdentityError(
            f"vae/config.json: z_dim must be a positive int, got {z_dim!r}"
        )
    for key in ("latents_mean", "latents_std"):
        value = normalized.get(key)
        if summary_values:
            if not isinstance(value, Mapping):
                raise CheckpointIdentityError(
                    f"vae/config.json: {key} summary must be an object, got {value!r}"
                )
            _require_exact_keys(
                value, frozenset({"type", "length"}), label=f"vae/config.json {key}"
            )
            if value["type"] != "float_list" or not _is_int(value["length"]):
                raise CheckpointIdentityError(
                    f"vae/config.json: {key} summary must be {{'type': 'float_list', "
                    f"'length': int}}, got {value!r}"
                )
            if value["length"] != z_dim:
                raise CheckpointIdentityError(
                    f"vae/config.json: {key} length expected {z_dim} (z_dim), got "
                    f"{value['length']!r}"
                )
            normalized[key] = {"type": "float_list", "length": value["length"]}
            continue
        if not isinstance(value, list) or not value:
            raise CheckpointIdentityError(
                f"vae/config.json: {key} must be a non-empty float list, got {value!r}"
            )
        for item in value:
            if not _is_number(item):
                raise CheckpointIdentityError(
                    f"vae/config.json: {key} contains non-numeric value {item!r}"
                )
        if len(value) != z_dim:
            raise CheckpointIdentityError(
                f"vae/config.json: {key} length expected {z_dim} (z_dim), got {len(value)}"
            )
        normalized[key] = {"type": "float_list", "length": len(value)}
    if expected_keys is not None:
        _require_exact_keys(normalized, expected_keys, label="vae/config.json")
    elif set(normalized) not in (_VAE_KEYS_1_3B, _VAE_KEYS_5B):
        _require_exact_keys(normalized, _VAE_KEYS_1_3B, label="vae/config.json")
    if normalized["_class_name"] != "AutoencoderKLWan":
        raise CheckpointIdentityError(
            f"vae/config.json: _class_name expected 'AutoencoderKLWan', got "
            f"{normalized['_class_name']!r}"
        )
    return normalized


def _normalize_scheduler_config(
    raw: Mapping[str, Any], *, expected_keys: frozenset[str]
) -> dict[str, Any]:
    raw = _require_mapping(raw, label="scheduler/scheduler_config.json")
    normalized = dict(raw)
    _require_exact_keys(normalized, expected_keys, label="scheduler/scheduler_config.json")
    if normalized["_class_name"] != "UniPCMultistepScheduler":
        raise CheckpointIdentityError(
            f"scheduler/scheduler_config.json: _class_name expected "
            f"'UniPCMultistepScheduler', got {normalized['_class_name']!r}"
        )
    if not _is_number(normalized["flow_shift"]) or normalized["flow_shift"] <= 0:
        raise CheckpointIdentityError(
            "scheduler/scheduler_config.json: flow_shift must be a positive number"
        )
    return normalized


def _normalize_text_encoder_config(
    raw: Mapping[str, Any], *, expected_torch_dtype: str
) -> dict[str, Any]:
    raw = _require_mapping(raw, label="text_encoder/config.json")
    normalized = dict(raw)
    _require_exact_keys(normalized, _TEXT_ENCODER_KEYS, label="text_encoder/config.json")
    semantic = {
        "architectures": ["UMT5EncoderModel"],
        "model_type": "umt5",
        "d_model": 4096,
        "num_layers": 24,
        "vocab_size": 256384,
        "torch_dtype": expected_torch_dtype,
    }
    for key, expected in semantic.items():
        if not _json_equal(normalized[key], expected):
            raise CheckpointIdentityError(
                f"text_encoder/config.json: {key} expected {expected!r}, got "
                f"{normalized[key]!r}"
            )
    return normalized


def _first_field_mismatch(
    expected: Mapping[str, Any],
    actual: Mapping[str, Any],
    *,
    label: str,
    order: Sequence[str] | None = None,
) -> None:
    expected_keys = set(expected)
    actual_keys = set(actual)
    if expected_keys != actual_keys:
        missing = sorted(expected_keys - actual_keys, key=lambda k: k.encode("utf-8"))
        extra = sorted(actual_keys - expected_keys, key=lambda k: k.encode("utf-8"))
        parts = []
        if missing:
            parts.append(f"missing keys {missing}")
        if extra:
            parts.append(f"unexpected keys {extra}")
        raise CheckpointIdentityError(f"{label}: {'; '.join(parts)}")
    if order is not None:
        keys = list(order)
    else:
        keys = sorted(expected_keys, key=lambda k: k.encode("utf-8"))
    for key in keys:
        if not _json_equal(expected[key], actual[key]):
            raise CheckpointIdentityError(
                f"{label} mismatch at {key!r}: expected {expected[key]!r}, got {actual[key]!r}"
            )


def _tensor_payload_bytes(tensors: Mapping[str, TensorSpec]) -> int:
    total = 0
    for spec in tensors.values():
        if spec.dtype not in _DTYPE_BYTES:
            raise CheckpointIdentityError(f"unknown tensor dtype {spec.dtype!r}")
        elements = math.prod(spec.shape) if spec.shape else 1
        total += elements * _DTYPE_BYTES[spec.dtype]
    return total


def expected_transformer_schema(
    config: Mapping[str, Any], *, model_index: Mapping[str, Any] | None = None
) -> dict[str, TensorSpec]:
    """Derive the exact 825-tensor transformer schema from a config mapping."""

    cfg = _normalize_transformer_config(config)
    if model_index is not None:
        pipeline = _normalize_pipeline_config(model_index)
        if not _json_equal(pipeline["transformer"], ["diffusers", "WanTransformer3DModel"]):
            raise CheckpointIdentityError(
                "model_index.json: transformer is not ['diffusers', 'WanTransformer3DModel']"
            )
    inner_dim = cfg["num_attention_heads"] * cfg["attention_head_dim"]
    ffn_dim = cfg["ffn_dim"]
    in_channels = cfg["in_channels"]
    out_channels = cfg["out_channels"]
    freq_dim = cfg["freq_dim"]
    text_dim = cfg["text_dim"]
    patch_size = cfg["patch_size"]
    hidden = inner_dim

    schema: dict[str, TensorSpec] = {}

    def add(name: str, shape: Sequence[int]) -> None:
        schema[name] = TensorSpec("F32", tuple(int(dim) for dim in shape))

    add("patch_embedding.weight", [hidden, in_channels, *patch_size])
    add("patch_embedding.bias", [hidden])
    add("condition_embedder.time_embedder.linear_1.weight", [hidden, freq_dim])
    add("condition_embedder.time_embedder.linear_1.bias", [hidden])
    add("condition_embedder.time_embedder.linear_2.weight", [hidden, hidden])
    add("condition_embedder.time_embedder.linear_2.bias", [hidden])
    add("condition_embedder.time_proj.weight", [6 * hidden, hidden])
    add("condition_embedder.time_proj.bias", [6 * hidden])
    add("condition_embedder.text_embedder.linear_1.weight", [hidden, text_dim])
    add("condition_embedder.text_embedder.linear_1.bias", [hidden])
    add("condition_embedder.text_embedder.linear_2.weight", [hidden, hidden])
    add("condition_embedder.text_embedder.linear_2.bias", [hidden])

    for block in range(cfg["num_layers"]):
        prefix = f"blocks.{block}"
        for attn in ("attn1", "attn2"):
            base = f"{prefix}.{attn}"
            for proj in ("to_q", "to_k", "to_v"):
                add(f"{base}.{proj}.weight", [hidden, hidden])
                add(f"{base}.{proj}.bias", [hidden])
            add(f"{base}.to_out.0.weight", [hidden, hidden])
            add(f"{base}.to_out.0.bias", [hidden])
            add(f"{base}.norm_q.weight", [hidden])
            add(f"{base}.norm_k.weight", [hidden])
        add(f"{prefix}.ffn.net.0.proj.weight", [ffn_dim, hidden])
        add(f"{prefix}.ffn.net.0.proj.bias", [ffn_dim])
        add(f"{prefix}.ffn.net.2.weight", [hidden, ffn_dim])
        add(f"{prefix}.ffn.net.2.bias", [hidden])
        if cfg["cross_attn_norm"]:
            add(f"{prefix}.norm2.weight", [hidden])
            add(f"{prefix}.norm2.bias", [hidden])
        add(f"{prefix}.scale_shift_table", [1, 6, hidden])
    add("proj_out.weight", [out_channels * math.prod(patch_size), hidden])
    add("proj_out.bias", [out_channels * math.prod(patch_size)])
    add("scale_shift_table", [1, 2, hidden])
    return schema


def _schema_sort_order(keys: set[str]) -> list[str]:
    first = [key for key in ("patch_embedding.weight", "proj_out.weight") if key in keys]
    first_set = set(first)
    rest = sorted((key for key in keys if key not in first_set), key=lambda k: k.encode("utf-8"))
    return first + rest


def _first_schema_mismatch(
    expected: Mapping[str, TensorSpec], actual: Mapping[str, TensorSpec], *, context: str
) -> None:
    keys = set(expected) | set(actual)
    for key in _schema_sort_order(keys):
        if key not in expected:
            raise CheckpointIdentityError(
                f"{context}: unexpected tensor {key!r} with {actual[key].dtype} "
                f"shape {list(actual[key].shape)}"
            )
        if key not in actual:
            raise CheckpointIdentityError(
                f"{context}: missing tensor {key!r} (expected {expected[key].dtype} "
                f"shape {list(expected[key].shape)})"
            )
        exp = expected[key]
        got = actual[key]
        if exp.dtype != got.dtype:
            raise CheckpointIdentityError(
                f"{context}: tensor {key!r} dtype mismatch: expected {exp.dtype}, got {got.dtype}"
            )
        if exp.shape != got.shape:
            raise CheckpointIdentityError(
                f"{context}: tensor {key!r} shape mismatch: expected {list(exp.shape)}, "
                f"got {list(got.shape)}"
            )


def _parse_safetensors_header_bytes(
    prefix: bytes, header_bytes: bytes, *, label: str, file_size: int
) -> HeaderInfo:
    header_len = len(header_bytes)
    if header_len == 0 or header_len > MAX_HEADER_BYTES:
        raise CheckpointIdentityError(
            f"{label}: invalid safetensors header length {header_len} "
            f"(must be 1..{MAX_HEADER_BYTES})"
        )
    if 8 + header_len > file_size:
        raise CheckpointIdentityError(
            f"{label}: header length {header_len} does not fit in file size {file_size}"
        )
    data_size = file_size - 8 - header_len
    header = parse_strict_json_bytes(header_bytes, label=f"{label} header")
    if not isinstance(header, dict):
        raise CheckpointIdentityError(f"{label}: header JSON must be an object")
    if "__metadata__" not in header:
        raise CheckpointIdentityError(f"{label}: header JSON missing __metadata__")
    metadata = header["__metadata__"]
    if not _json_equal(metadata, {"format": "pt"}):
        raise CheckpointIdentityError(
            f"{label}: __metadata__ must be exactly {{'format': 'pt'}}, got {metadata!r}"
        )
    tensors: dict[str, TensorSpec] = {}
    intervals: list[tuple[int, int, str]] = []
    for name, entry in header.items():
        if name == "__metadata__":
            continue
        if not isinstance(name, str) or not name:
            raise CheckpointIdentityError(f"{label}: tensor name must be a non-empty string")
        if not isinstance(entry, dict):
            raise CheckpointIdentityError(f"{label}: tensor {name!r} entry must be an object")
        _require_exact_keys(
            entry, frozenset({"dtype", "shape", "data_offsets"}), label=f"{label} tensor {name!r}"
        )
        dtype = entry["dtype"]
        if not isinstance(dtype, str) or dtype not in _DTYPE_BYTES:
            raise CheckpointIdentityError(
                f"{label}: tensor {name!r} has unknown dtype {dtype!r}"
            )
        shape = entry["shape"]
        if not isinstance(shape, list):
            raise CheckpointIdentityError(
                f"{label}: tensor {name!r} shape must be a list, got {shape!r}"
            )
        for dim in shape:
            if not _is_int(dim) or dim < 0:
                raise CheckpointIdentityError(
                    f"{label}: tensor {name!r} shape contains invalid dim {dim!r}"
                )
        offsets = entry["data_offsets"]
        if not isinstance(offsets, list) or len(offsets) != 2:
            raise CheckpointIdentityError(
                f"{label}: tensor {name!r} data_offsets must be a 2-item list, got {offsets!r}"
            )
        begin, end = offsets
        if not _is_int(begin) or not _is_int(end):
            raise CheckpointIdentityError(
                f"{label}: tensor {name!r} data_offsets must be ints, got {offsets!r}"
            )
        if begin < 0 or end < begin:
            raise CheckpointIdentityError(
                f"{label}: tensor {name!r} has invalid data_offsets [{begin}, {end}]"
            )
        if end > data_size:
            raise CheckpointIdentityError(
                f"{label}: tensor {name!r} data_offsets end {end} exceeds data size {data_size}"
            )
        expected_bytes = (math.prod(shape) if shape else 1) * _DTYPE_BYTES[dtype]
        if end - begin != expected_bytes:
            raise CheckpointIdentityError(
                f"{label}: tensor {name!r} data_offsets [{begin}, {end}] size "
                f"{end - begin} != expected {expected_bytes} for {dtype}{shape}"
            )
        tensors[name] = TensorSpec(dtype, tuple(shape))
        intervals.append((begin, end, name))
    intervals.sort(key=lambda item: (item[0], item[1]))
    cursor = 0
    for begin, end, name in intervals:
        if begin != cursor:
            raise CheckpointIdentityError(
                f"{label}: tensor {name!r} data_offsets start {begin} is not contiguous "
                f"with previous end {cursor}"
            )
        cursor = end
    if cursor != data_size:
        raise CheckpointIdentityError(
            f"{label}: tensor data ends at {cursor}, file size implies data size {data_size}"
        )
    return HeaderInfo(
        shard_path=label,
        header_bytes=header_len,
        header_sha256=sha256_hex(prefix + header_bytes),
        tensors=tensors,
        file_size=file_size,
    )


def read_safetensors_header(
    blob_or_path: Any,
    *,
    label: str = "safetensors",
    expected_file_size: int | None = None,
) -> HeaderInfo:
    """Read and validate one safetensors 8-byte prefix + JSON header."""

    if expected_file_size is not None and (
        not _is_int(expected_file_size) or expected_file_size < 0
    ):
        raise CheckpointIdentityError(
            f"{label}: expected_file_size must be a non-negative int, got {expected_file_size!r}"
        )
    if isinstance(blob_or_path, (str, os.PathLike)):
        path = Path(blob_or_path)
        try:
            file_size = path.stat().st_size
        except OSError as exc:
            raise CheckpointIdentityError(f"{label}: failed to stat {path}: {exc}") from exc
        if expected_file_size is not None and file_size != expected_file_size:
            raise CheckpointIdentityError(
                f"{label}: file size mismatch: expected {expected_file_size}, got {file_size}"
            )
        try:
            with path.open("rb") as handle:
                prefix = handle.read(8)
                if len(prefix) != 8:
                    raise CheckpointIdentityError(
                        f"{label}: file too short for 8-byte header prefix ({len(prefix)} bytes)"
                    )
                header_len = struct.unpack("<Q", prefix)[0]
                if header_len == 0 or header_len > MAX_HEADER_BYTES:
                    raise CheckpointIdentityError(
                        f"{label}: invalid safetensors header length {header_len} "
                        f"(must be 1..{MAX_HEADER_BYTES})"
                    )
                if 8 + header_len > file_size:
                    raise CheckpointIdentityError(
                        f"{label}: header length {header_len} does not fit in file size {file_size}"
                    )
                header_bytes = handle.read(header_len)
        except OSError as exc:
            raise CheckpointIdentityError(f"{label}: failed to read {path}: {exc}") from exc
        if len(header_bytes) != header_len:
            raise CheckpointIdentityError(
                f"{label}: truncated header: expected {header_len} bytes, got {len(header_bytes)}"
            )
        return _parse_safetensors_header_bytes(
            prefix, header_bytes, label=label, file_size=file_size
        )
    if isinstance(blob_or_path, (bytes, bytearray, memoryview)):
        blob = bytes(blob_or_path)
        if len(blob) < 8:
            raise CheckpointIdentityError(
                f"{label}: blob too short for 8-byte header prefix ({len(blob)} bytes)"
            )
        prefix = blob[:8]
        header_len = struct.unpack("<Q", prefix)[0]
        if header_len == 0 or header_len > MAX_HEADER_BYTES:
            raise CheckpointIdentityError(
                f"{label}: invalid safetensors header length {header_len} "
                f"(must be 1..{MAX_HEADER_BYTES})"
            )
        if 8 + header_len > len(blob):
            raise CheckpointIdentityError(
                f"{label}: truncated header: need {8 + header_len} bytes, got {len(blob)}"
            )
        header_bytes = blob[8 : 8 + header_len]
        file_size = expected_file_size if expected_file_size is not None else len(blob)
        if 8 + header_len > file_size:
            raise CheckpointIdentityError(
                f"{label}: header length {header_len} does not fit in file size {file_size}"
            )
        return _parse_safetensors_header_bytes(
            prefix, header_bytes, label=label, file_size=file_size
        )
    raise CheckpointIdentityError(
        f"{label}: expected a path or bytes-like header blob, got {type(blob_or_path).__name__}"
    )


def _validate_tensor_spec_value(spec: TensorSpec, *, label: str) -> None:
    if not isinstance(spec, TensorSpec):
        raise CheckpointIdentityError(f"{label}: expected TensorSpec, got {type(spec).__name__}")
    if not isinstance(spec.dtype, str) or spec.dtype not in _DTYPE_BYTES:
        raise CheckpointIdentityError(f"{label}: unknown dtype {spec.dtype!r}")
    if not isinstance(spec.shape, tuple) or any(
        not _is_int(dim) or dim < 0 for dim in spec.shape
    ):
        raise CheckpointIdentityError(
            f"{label}: shape must be a tuple of non-negative ints, got {spec.shape!r}"
        )


def tensor_layout_sha256(tensors: Mapping[str, TensorSpec]) -> str:
    layout = {name: [spec.dtype, list(spec.shape)] for name, spec in tensors.items()}
    return sha256_hex(canonical_json_bytes(layout))


def validate_safetensors_header(
    header: HeaderInfo,
    *,
    expected: Mapping[str, TensorSpec] | None = None,
    layout_sha256: str | None = None,
    allowed_dtypes: set[str] | Sequence[str],
    shard_path: str,
    file_size: int,
    expected_shard_keys: set[str] | None = None,
) -> None:
    """Validate one parsed header against schema, layout, dtypes and key assignment."""

    if not isinstance(header, HeaderInfo):
        raise CheckpointIdentityError(f"{shard_path}: expected HeaderInfo")
    if header.file_size != file_size:
        raise CheckpointIdentityError(
            f"{shard_path}: header file_size mismatch: expected {file_size}, got {header.file_size}"
        )
    for name, spec in header.tensors.items():
        _validate_tensor_spec_value(spec, label=f"{shard_path} tensor {name!r}")
    if expected is not None:
        _first_schema_mismatch(expected, header.tensors, context=shard_path)
    if expected_shard_keys is not None:
        expected_keys = set(expected_shard_keys)
        actual_keys = set(header.tensors)
        if expected_keys != actual_keys:
            missing = sorted(expected_keys - actual_keys, key=lambda k: k.encode("utf-8"))
            extra = sorted(actual_keys - expected_keys, key=lambda k: k.encode("utf-8"))
            parts = []
            if missing:
                parts.append(f"missing keys {missing[:5]} (total {len(missing)})")
            if extra:
                parts.append(f"unexpected keys {extra[:5]} (total {len(extra)})")
            raise CheckpointIdentityError(
                f"{shard_path}: shard key set mismatch: {'; '.join(parts)}"
            )
    actual_layout = tensor_layout_sha256(header.tensors)
    if layout_sha256 is not None and actual_layout != layout_sha256:
        raise CheckpointIdentityError(
            f"{shard_path}: tensor_layout_sha256 mismatch: expected {layout_sha256}, "
            f"got {actual_layout}"
        )
    actual_dtypes = tuple(sorted({spec.dtype for spec in header.tensors.values()}))
    expected_dtypes = tuple(sorted(set(allowed_dtypes)))
    if actual_dtypes != expected_dtypes:
        raise CheckpointIdentityError(
            f"{shard_path}: dtypes mismatch: expected {list(expected_dtypes)}, "
            f"got {list(actual_dtypes)}"
        )


def _profile_spec(checkpoint_id: str) -> Mapping[str, Any]:
    spec = _PROFILE_SPEC.get(checkpoint_id)
    if spec is None:
        raise CheckpointIdentityError(f"unknown Wan checkpoint profile {checkpoint_id!r}")
    return spec


def verify_transformer_config(
    profile: CheckpointProfile, transformer_config: Mapping[str, Any]
) -> dict[str, Any]:
    normalized = _normalize_transformer_config(transformer_config)
    expected = profile.config_fingerprint["transformer"]["raw_fields"]
    _first_field_mismatch(
        expected, normalized, label=f"{profile.checkpoint_id} transformer_config"
    )
    expected_transformer_schema(transformer_config)
    return normalized


def verify_pipeline_config(profile: CheckpointProfile, model_index: Mapping[str, Any]) -> None:
    normalized = _normalize_pipeline_config(model_index)
    expected = profile.config_fingerprint["pipeline"]["raw_fields"]
    _first_field_mismatch(expected, normalized, label=f"{profile.checkpoint_id} model_index")


def verify_vae_config(
    profile: CheckpointProfile, vae_config: Mapping[str, Any]
) -> Mapping[str, Any]:
    expected_raw = profile.config_fingerprint["vae"]["raw_fields"]
    normalized = _normalize_vae_config(vae_config, expected_keys=frozenset(expected_raw))
    _first_field_mismatch(
        expected_raw, normalized, label=f"{profile.checkpoint_id} vae_config"
    )
    from rl_engine.models.wan.fixtures import derive_vae_geometry

    geometry = derive_vae_geometry(vae_config)
    derived = profile.config_fingerprint["vae"]["derived"]
    expected_geom = {
        "z_dim": expected_raw["z_dim"],
        "latent_spatial_stride": derived["latent_spatial_stride"],
        "latent_temporal_stride": derived["latent_temporal_stride"],
    }
    actual_geom = {
        "z_dim": geometry.z_dim,
        "latent_spatial_stride": geometry.latent_spatial_stride,
        "latent_temporal_stride": geometry.latent_temporal_stride,
    }
    _first_field_mismatch(
        expected_geom, actual_geom, label=f"{profile.checkpoint_id} vae geometry"
    )
    return normalized


def verify_scheduler_config(
    profile: CheckpointProfile, scheduler_config: Mapping[str, Any]
) -> None:
    expected = profile.config_fingerprint["scheduler"]["raw_fields"]
    normalized = _normalize_scheduler_config(
        scheduler_config, expected_keys=frozenset(expected)
    )
    _first_field_mismatch(
        expected, normalized, label=f"{profile.checkpoint_id} scheduler_config"
    )


def verify_text_encoder_config(
    profile: CheckpointProfile, text_encoder_config: Mapping[str, Any]
) -> None:
    spec = _profile_spec(profile.checkpoint_id)
    normalized = _normalize_text_encoder_config(
        text_encoder_config, expected_torch_dtype=spec["text_encoder_torch_dtype"]
    )
    expected = profile.config_fingerprint["text_encoder"]["raw_fields"]
    _first_field_mismatch(
        expected, normalized, label=f"{profile.checkpoint_id} text_encoder_config"
    )


def _parse_license_frontmatter(readme_bytes: bytes, *, label: str = "README.md") -> str:
    try:
        text = readme_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise CheckpointIdentityError(f"{label}: invalid UTF-8: {exc}") from exc
    lines = text.splitlines()
    if not lines or lines[0] != "---":
        raise CheckpointIdentityError(f"{label}: missing YAML frontmatter")
    end_index = None
    for index in range(1, len(lines)):
        if lines[index] == "---":
            end_index = index
            break
    if end_index is None:
        raise CheckpointIdentityError(f"{label}: unterminated YAML frontmatter")
    license_value = None
    for line in lines[1:end_index]:
        if line.startswith("license:"):
            license_value = line.split(":", 1)[1].strip()
            break
    if license_value is None:
        raise CheckpointIdentityError(f"{label}: frontmatter missing license field")
    if len(license_value) >= 2 and license_value[0] == license_value[-1] and license_value[0] in (
        "'",
        '"',
    ):
        license_value = license_value[1:-1]
    if license_value.lower() == "apache-2.0":
        return "Apache-2.0"
    return license_value


def verify_license_document(profile: CheckpointProfile, readme_bytes: bytes) -> None:
    license_source = profile.files["README.md"]
    if len(readme_bytes) != license_source.size_bytes:
        raise CheckpointIdentityError(
            f"{profile.checkpoint_id} README.md size mismatch: expected "
            f"{license_source.size_bytes}, got {len(readme_bytes)}"
        )
    actual_sha = sha256_hex(readme_bytes)
    if actual_sha != license_source.sha256:
        raise CheckpointIdentityError(
            f"{profile.checkpoint_id} README.md sha256 mismatch: expected "
            f"{license_source.sha256}, got {actual_sha}"
        )
    parsed = _parse_license_frontmatter(readme_bytes, label=f"{profile.checkpoint_id} README.md")
    if parsed != profile.license:
        raise CheckpointIdentityError(
            f"{profile.checkpoint_id} README.md license mismatch: expected "
            f"{profile.license!r}, got {parsed!r}"
        )


def verify_config_binding(
    profile: CheckpointProfile,
    *,
    transformer_config: Mapping[str, Any],
    model_index: Mapping[str, Any] | None = None,
    vae_config: Mapping[str, Any] | None = None,
) -> None:
    normalized_transformer = verify_transformer_config(profile, transformer_config)
    if model_index is not None:
        verify_pipeline_config(profile, model_index)
    if vae_config is not None:
        verify_vae_config(profile, vae_config)
        from rl_engine.models.wan.fixtures import derive_vae_geometry

        geometry = derive_vae_geometry(vae_config)
        z_dim = geometry.z_dim
        if normalized_transformer["in_channels"] != z_dim:
            raise CheckpointIdentityError(
                f"{profile.checkpoint_id}: transformer_config.in_channels expected {z_dim} "
                f"(VAE z_dim), got {normalized_transformer['in_channels']}"
            )
        patch_shape = profile.transformer_tensors["patch_embedding.weight"].shape
        if not patch_shape or patch_shape[1] != z_dim:
            raise CheckpointIdentityError(
                f"{profile.checkpoint_id}: patch_embedding.weight channels expected {z_dim}, "
                f"got {patch_shape[1] if len(patch_shape) > 1 else None}"
            )


def _validate_index(
    profile: CheckpointProfile, index: Mapping[str, Any]
) -> dict[str, set[str]]:
    index = _require_mapping(index, label="transformer index")
    _require_exact_keys(
        index, frozenset({"metadata", "weight_map"}), label="transformer index"
    )
    metadata = _require_mapping(index["metadata"], label="transformer index metadata")
    _require_exact_keys(
        metadata, frozenset({"total_size"}), label="transformer index metadata"
    )
    weight_map = _require_mapping(index["weight_map"], label="transformer index weight_map")
    expected_keys = set(profile.transformer_tensors)
    actual_keys = set(weight_map)
    if actual_keys != expected_keys:
        missing = sorted(expected_keys - actual_keys, key=lambda k: k.encode("utf-8"))
        extra = sorted(actual_keys - expected_keys, key=lambda k: k.encode("utf-8"))
        parts = []
        if missing:
            parts.append(f"missing keys {missing[:5]} (total {len(missing)})")
        if extra:
            parts.append(f"unexpected keys {extra[:5]} (total {len(extra)})")
        raise CheckpointIdentityError(
            f"{profile.checkpoint_id} transformer index weight_map: {'; '.join(parts)}"
        )
    pinned_shards = sorted(
        path for path, pinned in profile.files.items() if pinned.role == "transformer_weight"
    )
    pinned_shard_set = set(pinned_shards)
    assignment: dict[str, set[str]] = {shard: set() for shard in pinned_shards}
    for tensor_name in sorted(weight_map, key=lambda k: k.encode("utf-8")):
        shard_value = weight_map[tensor_name]
        if not isinstance(shard_value, str) or not shard_value:
            raise CheckpointIdentityError(
                f"{profile.checkpoint_id} transformer index weight_map[{tensor_name!r}]: "
                f"expected shard basename string, got {shard_value!r}"
            )
        if (
            "/" in shard_value
            or "\\" in shard_value
            or shard_value in (".", "..")
            or ".." in shard_value
            or os.path.isabs(shard_value)
        ):
            raise CheckpointIdentityError(
                f"{profile.checkpoint_id} transformer index weight_map[{tensor_name!r}]: "
                f"invalid shard basename {shard_value!r}"
            )
        shard_path = f"transformer/{shard_value}"
        if shard_path not in pinned_shard_set:
            raise CheckpointIdentityError(
                f"{profile.checkpoint_id} transformer index weight_map[{tensor_name!r}]: "
                f"shard {shard_path!r} is not a pinned transformer shard"
            )
        assignment[shard_path].add(tensor_name)
    for shard_path in pinned_shards:
        if not assignment[shard_path]:
            raise CheckpointIdentityError(
                f"{profile.checkpoint_id} transformer index: pinned shard {shard_path!r} "
                "has no assigned tensors"
            )
    total_size = metadata["total_size"]
    if not _is_int(total_size) or total_size < 0:
        raise CheckpointIdentityError(
            f"{profile.checkpoint_id} transformer index metadata.total_size: "
            f"expected non-negative int, got {total_size!r}"
        )
    expected_total = _tensor_payload_bytes(profile.transformer_tensors)
    if total_size != expected_total:
        raise CheckpointIdentityError(
            f"{profile.checkpoint_id} transformer index metadata.total_size mismatch: "
            f"expected {expected_total}, got {total_size}"
        )
    return assignment


def _choose_profile_pin_header_checks(
    profile: CheckpointProfile,
    shard_path: str,
    header: HeaderInfo,
) -> None:
    pinned = profile.files.get(shard_path)
    if pinned is None:
        raise CheckpointIdentityError(
            f"{profile.checkpoint_id}: no pinned file entry for shard {shard_path!r}"
        )
    if pinned.header_bytes is None or pinned.header_sha256 is None:
        raise CheckpointIdentityError(
            f"{profile.checkpoint_id}: shard {shard_path!r} missing header pin"
        )
    if header.header_bytes != pinned.header_bytes:
        raise CheckpointIdentityError(
            f"{shard_path}: header_bytes mismatch: expected {pinned.header_bytes}, "
            f"got {header.header_bytes}"
        )
    if header.header_sha256 != pinned.header_sha256:
        raise CheckpointIdentityError(
            f"{shard_path}: header_sha256 mismatch: expected {pinned.header_sha256}, "
            f"got {header.header_sha256}"
        )
    if len(header.tensors) != pinned.tensor_count:
        raise CheckpointIdentityError(
            f"{shard_path}: tensor_count mismatch: expected {pinned.tensor_count}, "
            f"got {len(header.tensors)}"
        )
    if header.file_size != pinned.size_bytes:
        raise CheckpointIdentityError(
            f"{shard_path}: file_size mismatch: expected {pinned.size_bytes}, "
            f"got {header.file_size}"
        )


def verify_pinned_shard_header(
    profile: CheckpointProfile, shard_path: str, header: HeaderInfo
) -> None:
    pinned = profile.files.get(shard_path)
    if pinned is None:
        raise CheckpointIdentityError(
            f"{profile.checkpoint_id}: unpinned aux shard {shard_path!r}"
        )
    _choose_profile_pin_header_checks(profile, shard_path, header)
    if pinned.tensor_layout_sha256 is None:
        raise CheckpointIdentityError(
            f"{profile.checkpoint_id}: shard {shard_path!r} missing tensor_layout_sha256 pin"
        )
    validate_safetensors_header(
        header,
        expected=None,
        layout_sha256=pinned.tensor_layout_sha256,
        allowed_dtypes=pinned.dtypes,
        shard_path=shard_path,
        file_size=pinned.size_bytes,
        expected_shard_keys=None,
    )


def verify_aux_shard(
    profile: CheckpointProfile, shard_path: str, header: HeaderInfo
) -> None:
    verify_pinned_shard_header(profile, shard_path, header)


def verify_index_and_headers(
    profile: CheckpointProfile,
    *,
    transformer_config: Mapping[str, Any],
    weight_headers: Mapping[str, HeaderInfo],
    index: Mapping[str, Any] | None = None,
) -> None:
    if not isinstance(weight_headers, Mapping) or not weight_headers:
        raise CheckpointIdentityError(
            f"{profile.checkpoint_id}: weight_headers must be a non-empty mapping"
        )
    assignment: dict[str, set[str]] | None = None
    if index is not None:
        assignment = _validate_index(profile, index)
    expected_schema = expected_transformer_schema(transformer_config)

    combined: dict[str, TensorSpec] = {}
    for shard_path in sorted(weight_headers, key=lambda k: str(k).encode("utf-8")):
        header = weight_headers[shard_path]
        if not isinstance(header, HeaderInfo):
            raise CheckpointIdentityError(
                f"{profile.checkpoint_id}: weight_headers[{shard_path!r}] is not HeaderInfo"
            )
        for name, spec in header.tensors.items():
            if name in combined:
                raise CheckpointIdentityError(
                    f"{profile.checkpoint_id}: tensor {name!r} appears in multiple shards "
                    f"(including {shard_path!r})"
                )
            combined[name] = spec

    _first_schema_mismatch(
        expected_schema,
        combined,
        context=f"{profile.checkpoint_id} transformer config-derived schema",
    )
    _first_schema_mismatch(
        profile.transformer_tensors,
        combined,
        context=f"{profile.checkpoint_id} profile transformer tensors",
    )

    pinned_shards = sorted(
        path for path, pinned in profile.files.items() if pinned.role == "transformer_weight"
    )
    pinned_shard_set = set(pinned_shards)
    supplied_shards = set(weight_headers)
    extra = sorted(supplied_shards - pinned_shard_set, key=lambda k: k.encode("utf-8"))
    missing = sorted(pinned_shard_set - supplied_shards, key=lambda k: k.encode("utf-8"))
    if extra:
        raise CheckpointIdentityError(
            f"{profile.checkpoint_id}: unpinned transformer shard headers {extra}"
        )
    if missing:
        raise CheckpointIdentityError(
            f"{profile.checkpoint_id}: missing transformer shard headers {missing}"
        )

    for shard_path in pinned_shards:
        header = weight_headers[shard_path]
        pinned = profile.files[shard_path]
        _choose_profile_pin_header_checks(profile, shard_path, header)
        if pinned.tensor_layout_sha256 is None:
            raise CheckpointIdentityError(
                f"{profile.checkpoint_id}: shard {shard_path!r} missing tensor_layout_sha256 pin"
            )
        expected_shard_keys = assignment[shard_path] if assignment is not None else None
        validate_safetensors_header(
            header,
            expected=None,
            layout_sha256=pinned.tensor_layout_sha256,
            allowed_dtypes=pinned.dtypes,
            shard_path=shard_path,
            file_size=pinned.size_bytes,
            expected_shard_keys=expected_shard_keys,
        )
        if expected_shard_keys is None:
            missing_profile = sorted(
                (name for name in header.tensors if name not in profile.transformer_tensors),
                key=lambda k: k.encode("utf-8"),
            )
            if missing_profile:
                raise CheckpointIdentityError(
                    f"{shard_path}: tensor {missing_profile[0]!r} is not in profile schema"
                )


def verify_config_and_weights(
    profile: CheckpointProfile,
    *,
    transformer_config: Mapping[str, Any],
    weight_headers: Mapping[str, HeaderInfo],
    model_index: Mapping[str, Any] | None = None,
    vae_config: Mapping[str, Any] | None = None,
    index: Mapping[str, Any] | None = None,
) -> None:
    if not isinstance(weight_headers, Mapping) or not weight_headers:
        raise CheckpointIdentityError(
            f"{profile.checkpoint_id}: weight_headers must be a non-empty mapping"
        )
    verify_config_binding(
        profile,
        transformer_config=transformer_config,
        model_index=model_index,
        vae_config=vae_config,
    )
    verify_index_and_headers(
        profile,
        transformer_config=transformer_config,
        weight_headers=weight_headers,
        index=index,
    )


def _validate_profile_document(checkpoint_id: str, raw: Any) -> CheckpointProfile:
    spec = _profile_spec(checkpoint_id)
    profile = _require_mapping(raw, label=f"manifest checkpoints[{checkpoint_id!r}]")
    _require_exact_keys(profile, _PROFILE_KEYS, label=f"manifest {checkpoint_id}")
    if profile["checkpoint_id"] != checkpoint_id:
        raise CheckpointIdentityError(
            f"manifest key {checkpoint_id!r} does not match checkpoint_id "
            f"{profile['checkpoint_id']!r}"
        )
    hf_repo = profile["hf_repo"]
    revision = profile["revision"]
    license_value = profile["license"]
    if hf_repo != spec["hf_repo"]:
        raise CheckpointIdentityError(
            f"{checkpoint_id}: hf_repo mismatch: expected {spec['hf_repo']!r}, got {hf_repo!r}"
        )
    if revision != spec["revision"]:
        raise CheckpointIdentityError(
            f"{checkpoint_id}: revision mismatch: expected {spec['revision']!r}, got "
            f"{revision!r}"
        )
    if license_value != spec["license"]:
        raise CheckpointIdentityError(
            f"{checkpoint_id}: license mismatch: expected {spec['license']!r}, got "
            f"{license_value!r}"
        )

    components = _require_mapping(profile["components"], label=f"{checkpoint_id} components")
    _require_exact_keys(components, _COMPONENT_NAMES, label=f"{checkpoint_id} components")
    patterns: list[str] = []
    for name, component_patterns in components.items():
        if not isinstance(component_patterns, list) or not component_patterns:
            raise CheckpointIdentityError(
                f"{checkpoint_id}: components[{name!r}] must be a non-empty list"
            )
        for pattern in component_patterns:
            if not isinstance(pattern, str) or not pattern:
                raise CheckpointIdentityError(
                    f"{checkpoint_id}: components[{name!r}] entry must be a non-empty string"
                )
        patterns.extend(component_patterns)
    if "README.md" not in components["root"]:
        raise CheckpointIdentityError(
            f"{checkpoint_id}: components.root must include 'README.md'"
        )

    files_raw = _require_mapping(profile["files"], label=f"{checkpoint_id} files")
    if len(files_raw) != spec["file_count"]:
        raise CheckpointIdentityError(
            f"{checkpoint_id}: expected {spec['file_count']} pinned files, got {len(files_raw)}"
        )
    files: dict[str, PinnedFile] = {}
    expected_shard_dtypes = {
        "transformer_weight": ["F32"],
        "vae_weight": ["F32"],
        "text_encoder_weight": [spec["text_encoder_dtype"]],
    }
    for raw_path, raw_entry in files_raw.items():
        path = _relative_posix_path(raw_path, label=f"{checkpoint_id} files")
        if not any(fnmatch.fnmatchcase(path, pattern) for pattern in patterns):
            raise CheckpointIdentityError(
                f"{checkpoint_id}: pinned file {path!r} is not covered by components"
            )
        entry = _require_mapping(raw_entry, label=f"{checkpoint_id} files[{path!r}]")
        base_keys = {"size_bytes", "sha256", "sha256_source", "role"}
        header_keys = {
            "header_bytes",
            "header_sha256",
            "tensor_count",
            "tensor_layout_sha256",
            "dtypes",
        }
        if path.endswith(".safetensors"):
            _require_exact_keys(
                entry, frozenset(base_keys | header_keys), label=f"files[{path!r}]"
            )
        else:
            _require_exact_keys(entry, frozenset(base_keys), label=f"files[{path!r}]")
        size_bytes = entry["size_bytes"]
        if not _is_int(size_bytes) or size_bytes <= 0:
            raise CheckpointIdentityError(
                f"{checkpoint_id} files[{path!r}]: invalid size_bytes {size_bytes!r}"
            )
        sha256 = _require_hex64(entry["sha256"], label=f"{checkpoint_id} files[{path!r}].sha256")
        sha256_source = entry["sha256_source"]
        if sha256_source not in _SHA256_SOURCES:
            raise CheckpointIdentityError(
                f"{checkpoint_id} files[{path!r}]: invalid sha256_source {sha256_source!r}"
            )
        role = entry["role"]
        if not isinstance(role, str) or not role:
            raise CheckpointIdentityError(
                f"{checkpoint_id} files[{path!r}]: role must be a non-empty string"
            )
        pinned = PinnedFile(
            path=path,
            size_bytes=size_bytes,
            sha256=sha256,
            sha256_source=sha256_source,
            role=role,
        )
        if path.endswith(".safetensors"):
            header_bytes = entry["header_bytes"]
            if (
                not _is_int(header_bytes)
                or header_bytes <= 0
                or header_bytes > MAX_HEADER_BYTES
                or 8 + header_bytes > size_bytes
            ):
                raise CheckpointIdentityError(
                    f"{checkpoint_id} files[{path!r}]: invalid header_bytes {header_bytes!r}"
                )
            header_sha256 = _require_hex64(
                entry["header_sha256"], label=f"{checkpoint_id} files[{path!r}].header_sha256"
            )
            tensor_count = entry["tensor_count"]
            if not _is_int(tensor_count) or tensor_count < 0:
                raise CheckpointIdentityError(
                    f"{checkpoint_id} files[{path!r}]: invalid tensor_count {tensor_count!r}"
                )
            layout_sha = _require_hex64(
                entry["tensor_layout_sha256"],
                label=f"{checkpoint_id} files[{path!r}].tensor_layout_sha256",
            )
            dtypes = entry["dtypes"]
            if (
                not isinstance(dtypes, list)
                or not dtypes
                or any(not isinstance(dtype, str) or dtype not in _DTYPE_BYTES for dtype in dtypes)
                or dtypes != sorted(set(dtypes))
            ):
                raise CheckpointIdentityError(
                    f"{checkpoint_id} files[{path!r}]: invalid dtypes {dtypes!r}"
                )
            if role in expected_shard_dtypes:
                if dtypes != expected_shard_dtypes[role]:
                    raise CheckpointIdentityError(
                        f"{checkpoint_id} files[{path!r}]: dtypes expected "
                        f"{expected_shard_dtypes[role]}, got {dtypes}"
                    )
            else:
                raise CheckpointIdentityError(
                    f"{checkpoint_id} files[{path!r}]: safetensors role {role!r} "
                    "is not a weight role"
                )
            pinned = PinnedFile(
                path=path,
                size_bytes=size_bytes,
                sha256=sha256,
                sha256_source=sha256_source,
                role=role,
                header_bytes=header_bytes,
                header_sha256=header_sha256,
                tensor_count=tensor_count,
                tensor_layout_sha256=layout_sha,
                dtypes=tuple(dtypes),
            )
        files[path] = pinned

    if "README.md" not in files or files["README.md"].role != "license_evidence":
        raise CheckpointIdentityError(
            f"{checkpoint_id}: files must contain README.md with role license_evidence"
        )
    license_source = _require_mapping(
        profile["license_source"], label=f"{checkpoint_id} license_source"
    )
    _require_exact_keys(
        license_source,
        frozenset({"path", "size_bytes", "sha256"}),
        label=f"{checkpoint_id} license_source",
    )
    if license_source["path"] != "README.md":
        raise CheckpointIdentityError(
            f"{checkpoint_id}: license_source.path expected 'README.md', got "
            f"{license_source['path']!r}"
        )
    if license_source["size_bytes"] != files["README.md"].size_bytes:
        raise CheckpointIdentityError(
            f"{checkpoint_id}: license_source.size_bytes does not match files['README.md']"
        )
    if license_source["sha256"] != files["README.md"].sha256:
        raise CheckpointIdentityError(
            f"{checkpoint_id}: license_source.sha256 does not match files['README.md']"
        )
    _require_hex64(license_source["sha256"], label=f"{checkpoint_id} license_source.sha256")

    file_roles: dict[str, list[str]] = {}
    for path, pinned in files.items():
        file_roles.setdefault(pinned.role, []).append(path)
    transformer_shard_paths = sorted(file_roles.get("transformer_weight", []))
    vae_shards = file_roles.get("vae_weight", [])
    text_encoder_shards = sorted(file_roles.get("text_encoder_weight", []))
    tokenizer_files = file_roles.get("tokenizer_file", [])
    if len(transformer_shard_paths) != spec["transformer_shards"]:
        raise CheckpointIdentityError(
            f"{checkpoint_id}: expected {spec['transformer_shards']} transformer shards, got "
            f"{len(transformer_shard_paths)}"
        )
    if len(vae_shards) != 1:
        raise CheckpointIdentityError(
            f"{checkpoint_id}: expected 1 vae shard, got {len(vae_shards)}"
        )
    if len(text_encoder_shards) != spec["text_encoder_shards"]:
        raise CheckpointIdentityError(
            f"{checkpoint_id}: expected {spec['text_encoder_shards']} text_encoder shards, "
            f"got {len(text_encoder_shards)}"
        )
    if len(tokenizer_files) != 4:
        raise CheckpointIdentityError(
            f"{checkpoint_id}: expected 4 tokenizer files, got {len(tokenizer_files)}"
        )
    for required_role in (
        "pipeline_config",
        "scheduler_config",
        "transformer_config",
        "transformer_index",
        "vae_config",
        "text_encoder_config",
        "text_encoder_index",
    ):
        if len(file_roles.get(required_role, [])) != 1:
            raise CheckpointIdentityError(
                f"{checkpoint_id}: expected one file with role {required_role!r}, got "
                f"{file_roles.get(required_role, [])}"
            )

    config_fingerprint = _require_mapping(
        profile["config_fingerprint"], label=f"{checkpoint_id} config_fingerprint"
    )
    _require_exact_keys(
        config_fingerprint, frozenset(_CONFIG_NAMES), label=f"{checkpoint_id} config_fingerprint"
    )
    config_views: dict[str, dict[str, Any]] = {}
    for config_name in _CONFIG_NAMES:
        view = _require_mapping(
            config_fingerprint[config_name],
            label=f"{checkpoint_id} config_fingerprint.{config_name}",
        )
        _require_exact_keys(
            view,
            frozenset({"raw_fields", "derived"}),
            label=f"{checkpoint_id} config_fingerprint.{config_name}",
        )
        raw_fields = _require_mapping(
            view["raw_fields"],
            label=f"{checkpoint_id} config_fingerprint.{config_name}.raw_fields",
        )
        derived = _require_mapping(
            view["derived"],
            label=f"{checkpoint_id} config_fingerprint.{config_name}.derived",
        )
        config_views[config_name] = {"raw_fields": raw_fields, "derived": derived}

    pipeline_view = config_views["pipeline"]
    pipeline_normalized = _normalize_pipeline_config(pipeline_view["raw_fields"])
    _first_field_mismatch(
        pipeline_view["raw_fields"],
        pipeline_normalized,
        label=f"{checkpoint_id} manifest pipeline.raw_fields",
    )
    if pipeline_view["derived"]:
        raise CheckpointIdentityError(
            f"{checkpoint_id}: manifest pipeline.derived must be empty"
        )

    transformer_view = config_views["transformer"]
    transformer_normalized = _normalize_transformer_config(transformer_view["raw_fields"])
    _first_field_mismatch(
        transformer_view["raw_fields"],
        transformer_normalized,
        label=f"{checkpoint_id} manifest transformer.raw_fields",
    )
    _require_exact_keys(
        transformer_view["derived"],
        frozenset({"inner_dim"}),
        label=f"{checkpoint_id} manifest transformer.derived",
    )
    inner_dim = transformer_normalized["num_attention_heads"] * transformer_normalized[
        "attention_head_dim"
    ]
    if (
        not _is_int(transformer_view["derived"]["inner_dim"])
        or transformer_view["derived"]["inner_dim"] != inner_dim
    ):
        raise CheckpointIdentityError(
            f"{checkpoint_id}: manifest transformer.derived.inner_dim expected {inner_dim}, got "
            f"{transformer_view['derived']['inner_dim']!r}"
        )
    derived_schema = expected_transformer_schema(
        transformer_view["raw_fields"], model_index=pipeline_view["raw_fields"]
    )

    vae_view = config_views["vae"]
    expected_vae_keys = (
        _VAE_KEYS_1_3B if checkpoint_id == "wan2.1-t2v-1.3b" else _VAE_KEYS_5B
    )
    _require_exact_keys(
        vae_view["raw_fields"],
        expected_vae_keys,
        label=f"{checkpoint_id} manifest vae.raw_fields",
    )
    if len(vae_view["raw_fields"]) != spec["vae_keys"]:
        raise CheckpointIdentityError(
            f"{checkpoint_id}: manifest vae.raw_fields expected {spec['vae_keys']} keys, got "
            f"{len(vae_view['raw_fields'])}"
        )
    vae_normalized = _normalize_vae_config(
        vae_view["raw_fields"],
        expected_keys=expected_vae_keys,
        summary_values=True,
    )
    _first_field_mismatch(
        vae_view["raw_fields"],
        vae_normalized,
        label=f"{checkpoint_id} manifest vae.raw_fields",
    )
    _require_exact_keys(
        vae_view["derived"],
        frozenset({"latent_spatial_stride", "latent_temporal_stride"}),
        label=f"{checkpoint_id} manifest vae.derived",
    )
    from rl_engine.models.wan.fixtures import derive_vae_geometry

    manifest_geometry = derive_vae_geometry(vae_view["raw_fields"])
    if (
        not _is_int(vae_view["derived"]["latent_spatial_stride"])
        or vae_view["derived"]["latent_spatial_stride"] != manifest_geometry.latent_spatial_stride
        or not _is_int(vae_view["derived"]["latent_temporal_stride"])
        or vae_view["derived"]["latent_temporal_stride"] != manifest_geometry.latent_temporal_stride
    ):
        raise CheckpointIdentityError(
            f"{checkpoint_id}: manifest vae.derived does not match dim_mult/temperal_downsample"
        )

    scheduler_view = config_views["scheduler"]
    expected_scheduler_keys = (
        _SCHEDULER_KEYS_1_3B if checkpoint_id == "wan2.1-t2v-1.3b" else _SCHEDULER_KEYS_5B
    )
    _require_exact_keys(
        scheduler_view["raw_fields"],
        expected_scheduler_keys,
        label=f"{checkpoint_id} manifest scheduler.raw_fields",
    )
    if len(scheduler_view["raw_fields"]) != spec["scheduler_keys"]:
        raise CheckpointIdentityError(
            f"{checkpoint_id}: manifest scheduler.raw_fields expected {spec['scheduler_keys']} "
            f"keys, got {len(scheduler_view['raw_fields'])}"
        )
    scheduler_normalized = _normalize_scheduler_config(
        scheduler_view["raw_fields"], expected_keys=expected_scheduler_keys
    )
    _first_field_mismatch(
        scheduler_view["raw_fields"],
        scheduler_normalized,
        label=f"{checkpoint_id} manifest scheduler.raw_fields",
    )
    if scheduler_view["derived"]:
        raise CheckpointIdentityError(
            f"{checkpoint_id}: manifest scheduler.derived must be empty"
        )

    text_view = config_views["text_encoder"]
    _require_exact_keys(
        text_view["raw_fields"], _TEXT_ENCODER_KEYS, label=f"{checkpoint_id} text_encoder"
    )
    text_normalized = _normalize_text_encoder_config(
        text_view["raw_fields"], expected_torch_dtype=spec["text_encoder_torch_dtype"]
    )
    _first_field_mismatch(
        text_view["raw_fields"],
        text_normalized,
        label=f"{checkpoint_id} manifest text_encoder.raw_fields",
    )
    if text_view["derived"]:
        raise CheckpointIdentityError(
            f"{checkpoint_id}: manifest text_encoder.derived must be empty"
        )
    if transformer_normalized["in_channels"] != manifest_geometry.z_dim:
        raise CheckpointIdentityError(
            f"{checkpoint_id}: transformer in_channels {transformer_normalized['in_channels']} "
            f"does not match VAE z_dim {manifest_geometry.z_dim}"
        )

    transformer_raw = _require_mapping(
        profile["transformer"], label=f"{checkpoint_id} transformer"
    )
    _require_exact_keys(
        transformer_raw,
        frozenset(
            {
                "config_path",
                "index_path",
                "shards",
                "tensor_count",
                "tensor_payload_bytes",
                "source_dtype",
                "tensor_schema_sha256",
                "tensors",
            }
        ),
        label=f"{checkpoint_id} transformer",
    )
    transformer_config_paths = file_roles.get("transformer_config", [])
    transformer_index_paths = file_roles.get("transformer_index", [])
    if transformer_raw["config_path"] != "transformer/config.json" or (
        transformer_config_paths and transformer_config_paths[0] != "transformer/config.json"
    ):
        raise CheckpointIdentityError(
            f"{checkpoint_id}: transformer.config_path expected 'transformer/config.json'"
        )
    if transformer_raw["index_path"] != (
        "transformer/diffusion_pytorch_model.safetensors.index.json"
    ) or (
        transformer_index_paths
        and transformer_index_paths[0]
        != "transformer/diffusion_pytorch_model.safetensors.index.json"
    ):
        raise CheckpointIdentityError(
            f"{checkpoint_id}: transformer.index_path does not match pinned transformer index"
        )
    shards = transformer_raw["shards"]
    if (
        not isinstance(shards, list)
        or any(not isinstance(shard, str) for shard in shards)
        or shards != transformer_shard_paths
    ):
        raise CheckpointIdentityError(
            f"{checkpoint_id}: transformer.shards must equal pinned transformer weight files"
        )
    if transformer_raw["tensor_count"] != 825:
        raise CheckpointIdentityError(
            f"{checkpoint_id}: transformer.tensor_count expected 825, got "
            f"{transformer_raw['tensor_count']!r}"
        )
    if transformer_raw["source_dtype"] != "F32":
        raise CheckpointIdentityError(
            f"{checkpoint_id}: transformer.source_dtype expected 'F32'"
        )
    tensors_raw = _require_mapping(
        transformer_raw["tensors"], label=f"{checkpoint_id} transformer.tensors"
    )
    if len(tensors_raw) != 825:
        raise CheckpointIdentityError(
            f"{checkpoint_id}: transformer.tensors expected 825 entries, got {len(tensors_raw)}"
        )
    tensors: dict[str, TensorSpec] = {}
    blocks: set[int] = set()
    for name, raw_spec in tensors_raw.items():
        if not isinstance(name, str) or not name:
            raise CheckpointIdentityError(f"{checkpoint_id}: invalid tensor name {name!r}")
        if not isinstance(raw_spec, list) or len(raw_spec) != 2:
            raise CheckpointIdentityError(
                f"{checkpoint_id}: tensor {name!r} spec must be [dtype, shape]"
            )
        dtype, shape = raw_spec
        if dtype != "F32":
            raise CheckpointIdentityError(
                f"{checkpoint_id}: transformer tensor {name!r} dtype expected F32, got {dtype!r}"
            )
        if not isinstance(shape, list):
            raise CheckpointIdentityError(
                f"{checkpoint_id}: transformer tensor {name!r} shape must be a list"
            )
        for dim in shape:
            if not _is_int(dim) or dim < 0:
                raise CheckpointIdentityError(
                    f"{checkpoint_id}: transformer tensor {name!r} has invalid dim {dim!r}"
                )
        spec_obj = TensorSpec("F32", tuple(shape))
        _validate_tensor_spec_value(spec_obj, label=f"{checkpoint_id} tensor {name!r}")
        tensors[name] = spec_obj
        if name.startswith("blocks."):
            parts = name.split(".")
            if len(parts) < 3 or not parts[1].isdigit():
                raise CheckpointIdentityError(
                    f"{checkpoint_id}: invalid transformer block key {name!r}"
                )
            blocks.add(int(parts[1]))
        else:
            if name not in {
                "patch_embedding.weight",
                "patch_embedding.bias",
                "condition_embedder.time_embedder.linear_1.weight",
                "condition_embedder.time_embedder.linear_1.bias",
                "condition_embedder.time_embedder.linear_2.weight",
                "condition_embedder.time_embedder.linear_2.bias",
                "condition_embedder.time_proj.weight",
                "condition_embedder.time_proj.bias",
                "condition_embedder.text_embedder.linear_1.weight",
                "condition_embedder.text_embedder.linear_1.bias",
                "condition_embedder.text_embedder.linear_2.weight",
                "condition_embedder.text_embedder.linear_2.bias",
                "proj_out.weight",
                "proj_out.bias",
                "scale_shift_table",
            }:
                raise CheckpointIdentityError(
                    f"{checkpoint_id}: unexpected top-level transformer tensor {name!r}"
                )
    if blocks != set(range(transformer_normalized["num_layers"])):
        raise CheckpointIdentityError(
            f"{checkpoint_id}: transformer blocks expected 0.."
            f"{transformer_normalized['num_layers'] - 1}, got {sorted(blocks)[:5]}..."
        )
    _first_schema_mismatch(
        derived_schema, tensors, context=f"{checkpoint_id} manifest transformer schema"
    )
    expected_schema_sha = sha256_hex(
        canonical_json_bytes(
            {name: [spec.dtype, list(spec.shape)] for name, spec in tensors.items()}
        )
    )
    if transformer_raw["tensor_schema_sha256"] != expected_schema_sha:
        raise CheckpointIdentityError(
            f"{checkpoint_id}: tensor_schema_sha256 mismatch: expected {expected_schema_sha}, "
            f"got {transformer_raw['tensor_schema_sha256']!r}"
        )
    payload_bytes = _tensor_payload_bytes(tensors)
    declared_payload = transformer_raw["tensor_payload_bytes"]
    if declared_payload != payload_bytes:
        raise CheckpointIdentityError(
            f"{checkpoint_id}: tensor_payload_bytes expected {payload_bytes}, got "
            f"{declared_payload!r}"
        )
    shard_payload = sum(
        files[shard].size_bytes - 8 - (files[shard].header_bytes or 0)
        for shard in transformer_shard_paths
    )
    if shard_payload != payload_bytes:
        raise CheckpointIdentityError(
            f"{checkpoint_id}: transformer shard sizes imply payload {shard_payload}, "
            f"manifest tensors imply {payload_bytes}"
        )

    precision = _require_mapping(
        profile["precision_map"], label=f"{checkpoint_id} precision_map"
    )
    _require_exact_keys(
        precision,
        frozenset(
            {
                "precision_map_id",
                "source_dtype",
                "target_dtype",
                "rounding",
                "scope",
                "tensor_count",
                "bf16_payload_bytes",
                "bf16_digest_spec",
                "bf16_tensor_digest",
            }
        ),
        label=f"{checkpoint_id} precision_map",
    )
    if precision["precision_map_id"] != PRECISION_MAP_ID:
        raise CheckpointIdentityError(
            f"{checkpoint_id}: precision_map_id expected {PRECISION_MAP_ID!r}, got "
            f"{precision['precision_map_id']!r}"
        )
    if precision["source_dtype"] != "F32" or precision["target_dtype"] != "BF16":
        raise CheckpointIdentityError(
            f"{checkpoint_id}: precision_map source/target must be F32 -> BF16"
        )
    if precision["rounding"] != "round-to-nearest-even":
        raise CheckpointIdentityError(
            f"{checkpoint_id}: precision_map rounding must be 'round-to-nearest-even'"
        )
    if precision["scope"] != BF16_SCOPE:
        raise CheckpointIdentityError(
            f"{checkpoint_id}: precision_map scope must be {BF16_SCOPE!r}"
        )
    if precision["tensor_count"] != 825:
        raise CheckpointIdentityError(
            f"{checkpoint_id}: precision_map.tensor_count expected 825, got "
            f"{precision['tensor_count']!r}"
        )
    if precision["bf16_payload_bytes"] != payload_bytes // 2 or payload_bytes % 2:
        raise CheckpointIdentityError(
            f"{checkpoint_id}: precision_map.bf16_payload_bytes expected {payload_bytes // 2}, "
            f"got {precision['bf16_payload_bytes']!r}"
        )
    if precision["bf16_digest_spec"] != BF16_DIGEST_SPEC:
        raise CheckpointIdentityError(
            f"{checkpoint_id}: precision_map.bf16_digest_spec expected {BF16_DIGEST_SPEC!r}, "
            f"got {precision['bf16_digest_spec']!r}"
        )
    digest = precision["bf16_tensor_digest"]
    # ``null`` is the explicit unresolved gate until the full transformer
    # weights have been streamed with ``--download-transformer``. It is never
    # treated as a valid digest by the digest verification paths.
    if digest is not None:
        _require_hex64(digest, label=f"{checkpoint_id} precision_map.bf16_tensor_digest")

    return CheckpointProfile(
        checkpoint_id=checkpoint_id,
        hf_repo=hf_repo,
        revision=revision,
        license=license_value,
        config_fingerprint=config_fingerprint,
        files=files,
        transformer_tensors=tensors,
        precision_map=precision,
    )


def load_checkpoint_profile(checkpoint_id: str) -> CheckpointProfile:
    if not isinstance(checkpoint_id, str) or not checkpoint_id:
        raise CheckpointIdentityError(
            f"checkpoint_id must be a non-empty string, got {checkpoint_id!r}"
        )
    doc = _load_json_file(MANIFEST_PATH, label="Wan checkpoint manifest")
    doc = _require_mapping(doc, label="Wan checkpoint manifest")
    _require_exact_keys(
        doc, frozenset({"schema_version", "checkpoints"}), label="Wan checkpoint manifest"
    )
    if doc["schema_version"] != SCHEMA_VERSION:
        raise CheckpointIdentityError(
            f"Wan checkpoint manifest schema_version expected {SCHEMA_VERSION!r}, got "
            f"{doc['schema_version']!r}"
        )
    checkpoints = _require_mapping(
        doc["checkpoints"], label="Wan checkpoint manifest checkpoints"
    )
    expected_ids = set(_PROFILE_SPEC)
    if set(checkpoints) != expected_ids:
        raise CheckpointIdentityError(
            f"Wan checkpoint manifest must contain checkpoints {sorted(expected_ids)}, got "
            f"{sorted(checkpoints)}"
        )
    if checkpoint_id not in checkpoints:
        raise CheckpointIdentityError(f"unknown Wan checkpoint profile {checkpoint_id!r}")
    return _validate_profile_document(checkpoint_id, checkpoints[checkpoint_id])


def _check(
    name: str,
    condition: bool,
    *,
    expected: Any = True,
    actual: Any = None,
    detail: str = "",
) -> CheckResult:
    status = "passed" if condition else "failed"
    return CheckResult(
        name=name,
        status=status,
        expected=expected,
        actual=actual if actual is not None else condition,
        detail=detail,
    )


def _failed_from_exception(name: str, exc: Exception) -> CheckResult:
    return CheckResult(
        name=name,
        status="failed",
        expected="valid",
        actual=str(exc),
        detail="contract mismatch",
    )


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(_STREAM_CHUNK)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _check_inventory(
    root: Path,
    profile: CheckpointProfile,
    *,
    scope: str,
    verify_content: bool,
    include_auxiliary_weights: bool,
) -> tuple[list[CheckResult], bool]:
    checks: list[CheckResult] = []
    required_roles = {
        "transformer_config",
        "transformer_index",
        "transformer_weight",
    }
    if scope == "full-repo":
        required_paths = set(profile.files)
    else:
        required_paths = {
            path
            for path, pinned in profile.files.items()
            if pinned.role in required_roles
        }
    required_ok = True
    for path in sorted(profile.files, key=lambda p: p.encode("utf-8")):
        pinned = profile.files[path]
        full_path = root / path
        is_required = path in required_paths
        if not full_path.exists():
            if is_required:
                checks.append(
                    CheckResult(
                        f"file.{path}.exists",
                        "failed",
                        True,
                        False,
                        "required file missing",
                    )
                )
                required_ok = False
            else:
                checks.append(
                    CheckResult(
                        f"file.{path}.exists",
                        "skipped",
                        True,
                        False,
                        "optional in transformer scope",
                    )
                )
            continue
        if not full_path.is_file():
            checks.append(
                CheckResult(
                    f"file.{path}.exists",
                    "failed",
                    "regular file",
                    "not a file",
                )
            )
            required_ok = False
            continue
        checks.append(CheckResult(f"file.{path}.exists", "passed", True, True))
        try:
            actual_size = full_path.stat().st_size
        except OSError as exc:
            checks.append(
                CheckResult(
                    f"file.{path}.size",
                    "failed",
                    pinned.size_bytes,
                    str(exc),
                    "stat failed",
                )
            )
            required_ok = False
            continue
        size_ok = actual_size == pinned.size_bytes
        checks.append(
            CheckResult(
                f"file.{path}.size",
                "passed" if size_ok else "failed",
                pinned.size_bytes,
                actual_size,
            )
        )
        if not size_ok:
            required_ok = False

    transformer_dir = root / "transformer"
    if transformer_dir.is_dir():
        pinned_transformer = {
            path
            for path, pinned in profile.files.items()
            if pinned.role
            in {"transformer_config", "transformer_index", "transformer_weight"}
        }
        unexpected = []
        for child in transformer_dir.rglob("*"):
            if child.is_file():
                rel = child.relative_to(root).as_posix()
                if rel not in pinned_transformer:
                    unexpected.append(rel)
        if unexpected:
            checks.append(
                CheckResult(
                    "inventory.unpinned_transformer",
                    "failed",
                    "no unpinned files under transformer/",
                    sorted(unexpected),
                )
            )
            required_ok = False
        else:
            checks.append(
                CheckResult(
                    "inventory.unpinned_transformer", "passed", "none", []
                )
            )

    if verify_content and include_auxiliary_weights and scope != "full-repo":
        raise CheckpointIdentityError(
            "include_auxiliary_weights requires scope='full-repo'"
        )
    return checks, required_ok


def _check_small_files(
    root: Path,
    profile: CheckpointProfile,
    *,
    scope: str,
) -> tuple[list[CheckResult], bool]:
    checks: list[CheckResult] = []
    ok = True
    required_small = scope == "full-repo"
    path_by_role: dict[str, list[str]] = {}
    for path, pinned in profile.files.items():
        path_by_role.setdefault(pinned.role, []).append(path)
    small_roles = {
        "license_evidence",
        "pipeline_config",
        "scheduler_config",
        "transformer_config",
        "transformer_index",
        "vae_config",
        "text_encoder_config",
        "text_encoder_index",
        "tokenizer_file",
    }
    for path, pinned in sorted(profile.files.items(), key=lambda kv: kv[0].encode("utf-8")):
        if pinned.role not in small_roles:
            continue
        if pinned.sha256_source == "hf_lfs_oid":
            # LFS tokenizer payloads are metadata-only in remote mode and
            # opt-in hashed in payload checks; never downloaded implicitly here.
            continue
        full = root / path
        if not full.exists():
            if required_small:
                checks.append(
                    CheckResult(
                        f"file.{path}.sha256",
                        "failed",
                        pinned.sha256,
                        None,
                        "required file missing",
                    )
                )
                ok = False
            else:
                checks.append(
                    CheckResult(
                        f"file.{path}.sha256",
                        "skipped",
                        pinned.sha256,
                        None,
                        "optional in transformer scope",
                    )
                )
            continue
        try:
            data = full.read_bytes()
        except OSError as exc:
            checks.append(
                CheckResult(f"file.{path}.sha256", "failed", pinned.sha256, str(exc))
            )
            ok = False
            continue
        actual_sha = sha256_hex(data)
        sha_ok = actual_sha == pinned.sha256
        checks.append(
            CheckResult(
                f"file.{path}.sha256",
                "passed" if sha_ok else "failed",
                pinned.sha256,
                actual_sha,
            )
        )
        if not sha_ok:
            ok = False
            continue
        parsed_json = None
        if pinned.role in {
            "pipeline_config",
            "transformer_config",
            "vae_config",
            "scheduler_config",
            "text_encoder_config",
            "transformer_index",
            "text_encoder_index",
        }:
            # Malformed config/index JSON is a structural input error and raises.
            parsed_json = parse_strict_json_bytes(data, label=path)
            if pinned.role in ("transformer_index", "text_encoder_index"):
                if not isinstance(parsed_json, Mapping):
                    raise CheckpointIdentityError(f"{path}: expected a JSON object")
        try:
            if pinned.role == "license_evidence":
                verify_license_document(profile, data)
                checks.append(
                    CheckResult(f"license.{path}", "passed", profile.license, profile.license)
                )
            elif pinned.role == "pipeline_config":
                verify_pipeline_config(profile, parsed_json)
                checks.append(
                    CheckResult(f"config.{path}", "passed", "pipeline profile", "matched")
                )
            elif pinned.role == "transformer_config":
                verify_transformer_config(profile, parsed_json)
                checks.append(
                    CheckResult(
                        f"config.{path}", "passed", "transformer profile", "matched"
                    )
                )
            elif pinned.role == "vae_config":
                verify_vae_config(profile, parsed_json)
                checks.append(
                    CheckResult(f"config.{path}", "passed", "vae profile", "matched")
                )
            elif pinned.role == "scheduler_config":
                verify_scheduler_config(profile, parsed_json)
                checks.append(
                    CheckResult(
                        f"config.{path}", "passed", "scheduler profile", "matched"
                    )
                )
            elif pinned.role == "text_encoder_config":
                verify_text_encoder_config(profile, parsed_json)
                checks.append(
                    CheckResult(
                        f"config.{path}", "passed", "text_encoder profile", "matched"
                    )
                )
            elif pinned.role in ("transformer_index", "text_encoder_index"):
                checks.append(
                    CheckResult(
                        f"config.{path}",
                        "passed",
                        "valid JSON object",
                        "parsed",
                    )
                )
        except CheckpointIdentityError as exc:
            checks.append(_failed_from_exception(f"semantics.{path}", exc))
            ok = False
    if not required_small:
        missing_optional = [
            path
            for path, pinned in profile.files.items()
            if pinned.role in small_roles and not (root / path).exists()
        ]
        if missing_optional:
            checks.append(
                CheckResult(
                    "inventory.optional_missing",
                    "skipped",
                    "optional files present",
                    sorted(missing_optional),
                    "transformer scope allows missing optional files",
                )
            )
    return checks, ok


def _read_headers(
    root: Path,
    profile: CheckpointProfile,
    *,
    scope: str,
    transformer_config: Mapping[str, Any] | None,
    index: Mapping[str, Any] | None,
) -> tuple[list[CheckResult], bool]:
    checks: list[CheckResult] = []
    ok = True
    transformer_shards = sorted(
        path for path, pinned in profile.files.items() if pinned.role == "transformer_weight"
    )
    transformer_headers: dict[str, HeaderInfo] = {}
    for shard_path in transformer_shards:
        pinned = profile.files[shard_path]
        full = root / shard_path
        header = read_safetensors_header(
            full, label=shard_path, expected_file_size=pinned.size_bytes
        )
        transformer_headers[shard_path] = header
        pin_matched = (
            header.header_bytes == pinned.header_bytes
            and header.header_sha256 == pinned.header_sha256
            and len(header.tensors) == pinned.tensor_count
            and header.file_size == pinned.size_bytes
        )
        checks.append(
            CheckResult(
                f"header.{shard_path}",
                "passed" if pin_matched else "failed",
                {
                    "header_bytes": pinned.header_bytes,
                    "header_sha256": pinned.header_sha256,
                    "tensor_count": pinned.tensor_count,
                    "file_size": pinned.size_bytes,
                },
                {
                    "header_bytes": header.header_bytes,
                    "header_sha256": header.header_sha256,
                    "tensor_count": len(header.tensors),
                    "file_size": header.file_size,
                },
            )
        )
        if not pin_matched:
            ok = False
    if ok and transformer_config is not None:
        try:
            verify_config_and_weights(
                profile,
                transformer_config=transformer_config,
                weight_headers=transformer_headers,
                index=index,
            )
            checks.append(
                CheckResult(
                    "weights.transformer_binding",
                    "passed",
                    "config-derived schema + index + header pins",
                    "matched",
                )
            )
        except CheckpointIdentityError as exc:
            checks.append(_failed_from_exception("weights.transformer_binding", exc))
            ok = False
    elif transformer_config is None:
        checks.append(
            CheckResult(
                "weights.transformer_binding",
                "failed",
                "transformer config",
                None,
                "transformer config unavailable",
            )
        )
        ok = False

    aux_shards = sorted(
        path
        for path, pinned in profile.files.items()
        if pinned.role in {"vae_weight", "text_encoder_weight"}
    )
    for shard_path in aux_shards:
        pinned = profile.files[shard_path]
        full = root / shard_path
        if not full.exists():
            if scope == "full-repo":
                checks.append(
                    CheckResult(
                        f"header.{shard_path}",
                        "failed",
                        pinned.header_sha256,
                        None,
                        "required aux shard missing",
                    )
                )
                ok = False
            else:
                checks.append(
                    CheckResult(
                        f"header.{shard_path}",
                        "skipped",
                        pinned.header_sha256,
                        None,
                        "optional in transformer scope",
                    )
                )
            continue
        header = read_safetensors_header(
            full, label=shard_path, expected_file_size=pinned.size_bytes
        )
        try:
            verify_aux_shard(profile, shard_path, header)
            checks.append(
                CheckResult(
                    f"header.{shard_path}",
                    "passed",
                    pinned.header_sha256,
                    header.header_sha256,
                )
            )
        except CheckpointIdentityError as exc:
            checks.append(_failed_from_exception(f"header.{shard_path}", exc))
            ok = False
    return checks, ok


def _check_payload(
    root: Path,
    profile: CheckpointProfile,
    *,
    scope: str,
    verify_content: bool,
    include_auxiliary_weights: bool,
) -> tuple[list[CheckResult], bool]:
    checks: list[CheckResult] = []
    ok = True
    transformer_shards = sorted(
        path for path, pinned in profile.files.items() if pinned.role == "transformer_weight"
    )
    aux_roles = {"vae_weight", "text_encoder_weight", "tokenizer_file"}
    for path in sorted(profile.files, key=lambda p: p.encode("utf-8")):
        pinned = profile.files[path]
        is_transformer = pinned.role == "transformer_weight"
        is_aux_lfs = pinned.role in aux_roles and pinned.sha256_source == "hf_lfs_oid"
        if is_transformer:
            if not verify_content:
                checks.append(
                    CheckResult(
                        f"payload.{path}.sha256",
                        "skipped",
                        pinned.sha256,
                        None,
                        "metadata-only mode",
                    )
                )
                continue
        elif is_aux_lfs:
            if scope != "full-repo":
                continue
            if not verify_content or not include_auxiliary_weights:
                checks.append(
                    CheckResult(
                        f"payload.{path}.sha256",
                        "skipped",
                        pinned.sha256,
                        None,
                        "auxiliary payload hashing is opt-in",
                    )
                )
                continue
        else:
            continue
        actual = sha256_file(root / path)
        match = actual == pinned.sha256
        checks.append(
            CheckResult(
                f"payload.{path}.sha256",
                "passed" if match else "failed",
                pinned.sha256,
                actual,
            )
        )
        if not match:
            ok = False
    del transformer_shards
    return checks, ok


def _check_digest(
    root: Path,
    profile: CheckpointProfile,
    *,
    verify_digest: bool,
) -> tuple[list[CheckResult], dict[str, str]]:
    checks: list[CheckResult] = []
    digests: dict[str, str] = {}
    pinned_digest = profile.precision_map.get("bf16_tensor_digest")
    if not verify_digest:
        checks.append(
            CheckResult(
                "digest.bf16_tensor_digest",
                "skipped",
                pinned_digest,
                None,
                "digest verification not requested",
            )
        )
        return checks, digests
    if pinned_digest is None:
        checks.append(
            CheckResult(
                "digest.bf16_tensor_digest",
                "failed",
                "64-hex digest pin",
                None,
                "bf16_tensor_digest is unresolved; run --download-transformer "
                "--print-bf16-digest and pin it",
            )
        )
        return checks, digests
    try:
        from rl_engine.models.wan.bf16_digest import bf16_tensor_digest_from_shards

        shards = [
            root / path
            for path in sorted(
                path
                for path, pinned in profile.files.items()
                if pinned.role == "transformer_weight"
            )
        ]
        computed = bf16_tensor_digest_from_shards(profile, shards)
        digests["bf16_tensor_digest"] = computed
        matched = computed == pinned_digest
        checks.append(
            CheckResult(
                "digest.bf16_tensor_digest",
                "passed" if matched else "failed",
                pinned_digest,
                computed,
            )
        )
    except CheckpointIdentityError as exc:
        checks.append(_failed_from_exception("digest.bf16_tensor_digest", exc))
    return checks, digests


def _check_fixtures(
    profile: CheckpointProfile,
    *,
    vae_config: Mapping[str, Any] | None,
    scope: str,
) -> list[CheckResult]:
    from rl_engine.models.wan.fixtures import fixture_checks

    require_vae_config = scope == "full-repo"
    return list(
        fixture_checks(
            profile,
            vae_config=vae_config,
            require_vae_config=require_vae_config,
        )
    )


def verify_snapshot(
    root: Path,
    *,
    checkpoint_id: str,
    scope: str = "transformer",
    verify_content: bool = True,
    include_auxiliary_weights: bool = False,
    verify_digest: bool = False,
    verify_fixtures: bool = True,
    raise_on_failure: bool = False,
) -> VerificationReport:
    if scope not in {"transformer", "full-repo"}:
        raise CheckpointIdentityError(
            f"unknown scope {scope!r}; expected 'transformer' or 'full-repo'"
        )
    if include_auxiliary_weights and scope != "full-repo":
        raise CheckpointIdentityError(
            "include_auxiliary_weights is only valid with scope='full-repo'"
        )
    if verify_digest and not verify_content:
        raise CheckpointIdentityError(
            "verify_digest=True requires verify_content=True (metadata-only is incompatible)"
        )
    root = Path(root)
    if not root.is_dir():
        raise CheckpointIdentityError(f"snapshot root {root} is not a directory")
    profile = load_checkpoint_profile(checkpoint_id)
    mode = "full" if verify_content else "metadata-only"
    checks: list[CheckResult] = []
    digests: dict[str, str] = {}
    manifest_digest_pin = profile.precision_map.get("bf16_tensor_digest")
    if manifest_digest_pin is None:
        checks.append(
            CheckResult(
                "manifest.bf16_digest_pin",
                "skipped",
                "64-hex digest pin",
                None,
                "unresolved gate: bf16_tensor_digest must be pinned from full-weight "
                "streaming verification before implementation PR merge",
            )
        )
    else:
        checks.append(
            CheckResult(
                "manifest.bf16_digest_pin",
                "passed",
                manifest_digest_pin,
                manifest_digest_pin,
            )
        )

    inventory_checks, inventory_ok = _check_inventory(
        root,
        profile,
        scope=scope,
        verify_content=verify_content,
        include_auxiliary_weights=include_auxiliary_weights,
    )
    checks.extend(inventory_checks)

    if not inventory_ok:
        checks.append(
            CheckResult(
                "inventory.stage",
                "failed",
                "all required files present with pinned sizes",
                "inventory or size mismatch",
            )
        )
    else:
        checks.append(CheckResult("inventory.stage", "passed", True, True))

    parsed_ok = inventory_ok
    config_checks: list[CheckResult] = []
    config_ok = False
    transformer_config: Mapping[str, Any] | None = None
    vae_config: Mapping[str, Any] | None = None
    index: Mapping[str, Any] | None = None
    if inventory_ok:
        config_checks, config_ok = _check_small_files(root, profile, scope=scope)
        checks.extend(config_checks)
        if config_ok:
            transformer_config_path = root / "transformer/config.json"
            transformer_config = parse_strict_json_bytes(
                transformer_config_path.read_bytes(), label="transformer/config.json"
            )
            index_path = root / "transformer/diffusion_pytorch_model.safetensors.index.json"
            if index_path.exists():
                index = parse_strict_json_bytes(
                    index_path.read_bytes(), label="transformer index"
                )
            vae_path = root / "vae/config.json"
            if vae_path.exists():
                vae_config = parse_strict_json_bytes(
                    vae_path.read_bytes(), label="vae/config.json"
                )
        if not config_ok:
            parsed_ok = False

    binding_ok = False
    if parsed_ok:
        header_checks, headers_ok = _read_headers(
            root,
            profile,
            scope=scope,
            transformer_config=transformer_config,
            index=index,
        )
        checks.extend(header_checks)
        if headers_ok:
            try:
                verify_config_binding(
                    profile,
                    transformer_config=transformer_config or {},
                    model_index=(
                        parse_strict_json_bytes(
                            (root / "model_index.json").read_bytes(),
                            label="model_index.json",
                        )
                        if (root / "model_index.json").exists()
                        else None
                    ),
                    vae_config=vae_config,
                )
                checks.append(
                    CheckResult(
                        "config.binding", "passed", "profile binding", "matched"
                    )
                )
                binding_ok = True
            except CheckpointIdentityError as exc:
                checks.append(_failed_from_exception("config.binding", exc))
        else:
            checks.append(
                CheckResult(
                    "config.binding",
                    "skipped",
                    "profile binding",
                    None,
                    "skipped because header/binding stage failed",
                )
            )
    else:
        if not inventory_ok:
            checks.append(
                CheckResult(
                    "config.binding",
                    "skipped",
                    "profile binding",
                    None,
                    "skipped because inventory/size stage failed",
                )
            )
        else:
            checks.append(
                CheckResult(
                    "config.binding",
                    "skipped",
                    "profile binding",
                    None,
                    "skipped because config semantics stage failed",
                )
            )

    if binding_ok:
        payload_checks, payload_ok = _check_payload(
            root,
            profile,
            scope=scope,
            verify_content=verify_content,
            include_auxiliary_weights=include_auxiliary_weights,
        )
        checks.extend(payload_checks)
        if verify_digest and not payload_ok:
            checks.append(
                CheckResult(
                    "digest.bf16_tensor_digest",
                    "skipped",
                    manifest_digest_pin,
                    None,
                    "skipped because payload SHA-256 failed",
                )
            )
        else:
            digest_checks, digest_values = _check_digest(
                root, profile, verify_digest=verify_digest and payload_ok
            )
            checks.extend(digest_checks)
            digests.update(digest_values)
    else:
        checks.append(
            CheckResult(
                "payload.stage",
                "skipped",
                "payload hashes",
                None,
                "skipped because earlier binding checks failed",
            )
        )
        checks.append(
            CheckResult(
                "digest.bf16_tensor_digest",
                "skipped",
                manifest_digest_pin,
                None,
                "skipped because earlier binding checks failed",
            )
        )

    if verify_fixtures:
        fixture_checks_result = _check_fixtures(
            profile, vae_config=vae_config, scope=scope
        )
        checks.extend(fixture_checks_result)
    else:
        checks.append(
            CheckResult(
                "fixtures.disabled",
                "skipped",
                "fixtures validated",
                None,
                "verify_fixtures=False",
            )
        )

    ok = all(check.status != "failed" for check in checks)
    report = VerificationReport(
        checkpoint_id=checkpoint_id,
        scope=scope,
        mode=mode,
        ok=ok,
        checks=tuple(checks),
        digests=digests,
    )
    if raise_on_failure and not ok:
        failed = [check.name for check in checks if check.status == "failed"]
        raise CheckpointIdentityError(
            f"{checkpoint_id}: snapshot verification failed ({', '.join(failed)})",
            report=report,
        )
    return report


def preload_guard(
    profile: CheckpointProfile,
    *,
    root: Path | None = None,
    transformer_config: Mapping[str, Any] | None = None,
    weight_headers: Mapping[str, HeaderInfo] | None = None,
    model_index: Mapping[str, Any] | None = None,
    vae_config: Mapping[str, Any] | None = None,
    index: Mapping[str, Any] | None = None,
    verify_content: bool = False,
) -> None:
    explicit_provided = any(
        value is not None
        for value in (transformer_config, weight_headers, model_index, vae_config, index)
    )
    if root is not None:
        if explicit_provided:
            raise CheckpointIdentityError(
                f"{profile.checkpoint_id}: preload_guard cannot combine root with explicit "
                "transformer_config/weight_headers/model_index/vae_config/index"
            )
        verify_snapshot(
            root=root,
            checkpoint_id=profile.checkpoint_id,
            scope="transformer",
            verify_content=verify_content,
            verify_digest=False,
            verify_fixtures=True,
            raise_on_failure=True,
        )
        return
    if transformer_config is None:
        raise CheckpointIdentityError(
            f"{profile.checkpoint_id}: preload_guard requires root or transformer_config"
        )
    if not isinstance(weight_headers, Mapping) or not weight_headers:
        raise CheckpointIdentityError(
            f"{profile.checkpoint_id}: preload_guard requires non-empty weight_headers"
        )
    if verify_content:
        raise CheckpointIdentityError(
            f"{profile.checkpoint_id}: preload_guard verify_content=True requires root=..."
        )
    verify_config_and_weights(
        profile,
        transformer_config=transformer_config,
        weight_headers=weight_headers,
        model_index=model_index,
        vae_config=vae_config,
        index=index,
    )
