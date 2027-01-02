# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Machine-checkable Qwen3.8-27B architecture fingerprint.

This is the single source of truth consumed by the operator trace (row 04) and
by every WS1 row. It rejects the similar Qwen3-Next, Qwen3.6 and qwen4_exp
configs instead of silently accepting a different GDN/attention geometry.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from rl_engine.models.qwen3_8.checkpoint_identity import (
    MODEL_ID,
    REVISION,
    CheckpointIdentityError,
    CheckpointManifest,
    default_model_dir,
    sha256_file,
)

SCHEMA = "qwen3_8_27b.arch_fingerprint.v1"
FINGERPRINT_FILENAME = "arch_fingerprint.json"
RELEASE_CONFIG_FILENAME = "release_config.json"

EXPECTED_TEXT = {
    "num_hidden_layers": 64,
    "hidden_size": 5120,
    "intermediate_size": 17408,
    "num_attention_heads": 24,
    "num_key_value_heads": 4,
    "head_dim": 256,
    "vocab_size": 248320,
    "max_position_embeddings": 262144,
    "rms_norm_eps": 1e-6,
    "hidden_act": "silu",
    "attn_output_gate": True,
    "output_gate_type": "swish",
    "linear_num_key_heads": 16,
    "linear_num_value_heads": 48,
    "linear_key_head_dim": 128,
    "linear_value_head_dim": 128,
    "linear_conv_kernel_dim": 4,
    "tie_word_embeddings": False,
    "mtp_num_hidden_layers": 1,
    "mtp_use_dedicated_embeddings": False,
    "partial_rotary_factor": 0.25,
    "dtype": "bfloat16",
}

EXPECTED_ROPE = {
    "mrope_interleaved": True,
    "mrope_section": [11, 11, 10],
    "partial_rotary_factor": 0.25,
    "rope_theta": 10000000,
    "rope_type": "default",
}

EXPECTED_VISION = {
    "depth": 27,
    "hidden_size": 1152,
    "intermediate_size": 4304,
    "num_heads": 16,
    "num_position_embeddings": 2304,
    "out_hidden_size": 5120,
    "patch_size": 16,
    "spatial_merge_size": 2,
    "temporal_patch_size": 2,
    "hidden_act": "gelu_pytorch_tanh",
    "in_channels": 3,
}

EXPECTED_TRANSFORMERS_VERSION = "5.8.0.dev0"
EXPECTED_CONFIG_SHA256 = "191e0af232104ed8b65258cf3fb2b842e288008baca7633c11b82a1ac7203aab"

EXPECTED_LAYER_TYPES = tuple(
    ["linear_attention", "linear_attention", "linear_attention", "full_attention"] * 16
)
EXPECTED_TENSOR_COUNT = 1199
EXPECTED_KEYSET_SHA256 = "9b7ff830c287587cc6e63580e11c1658da33dabccc9b704052beaf947d3e6cf0"
EXPECTED_SHARD_COUNT = 18
EXPECTED_TOTAL_SIZE_BYTES = 55_562_855_904
EXPECTED_TOKEN_IDS = {
    "image_token_id": 248056,
    "video_token_id": 248057,
    "vision_end_token_id": 248054,
    "vision_start_token_id": 248053,
}
EXPECTED_SEMANTICS = {
    "rms_norm": {
        "stored_weight": "zero_centered_gamma",
        "compute": "output * (1.0 + weight.float())",
        "applies_to": "all RMSNorm weights, including self_attn q_norm and k_norm",
        "eps": 0.000001,
        "cast": "normalized value and (1+w) in FP32, result cast to input dtype",
    },
    "gdn_norm": {
        "weight": "plain",
        "activation": "silu",
        "gate_dtype": "float32",
        "eps": 0.000001,
    },
    "attention_output_gate": {
        "packing": "q_proj output is [query, gate] per head",
        "activation": "sigmoid",
        "activation_authoritative": True,
        "q_proj_out": 12288,
        "config_output_gate_type": "swish",
        "config_output_gate_type_scope": (
            "pinned config value only; the reference Qwen3_5Attention path "
            "hardcodes torch.sigmoid(gate), so output_gate_type does not "
            "control the attention gate"
        ),
    },
    "gdn_projection": {
        "in_proj_qkv_out": 10240,
        "split_order": ["q", "k", "v"],
        "split_sizes": [2048, 2048, 6144],
        "conv_channels": 10240,
        "conv_kernel": 4,
        "conv_activation": "silu",
    },
    "gdn_gates": {
        "beta": "sigmoid(in_proj_b(x))",
        "decay": "-exp(A_log.float()) * softplus(in_proj_a(x).float() + dt_bias)",
        "A_log_dtype": "BF16",
        "dt_bias_dtype": "BF16",
        "widen_to": "FP32",
    },
    "mtp": "phase_b_only",
    "vision": "phase_b_only",
}

_REJECTED_MODEL_TYPES = {
    "qwen3_next": "Qwen3-Next is not the pinned Qwen3.8-27B architecture",
    "qwen4_exp": "Qwen4 is not the pinned Qwen3.8-27B architecture",
}


class ArchFingerprintError(RuntimeError):
    """Raised when a config or fingerprint is not Qwen3.8-27B."""


def default_fingerprint_path() -> Path:
    return default_model_dir() / FINGERPRINT_FILENAME


def default_release_config_path() -> Path:
    return default_model_dir() / RELEASE_CONFIG_FILENAME


def _require_equal(actual: Any, expected: Any, *, field: str) -> None:
    if actual != expected:
        raise ArchFingerprintError(f"{field}={actual!r} != pinned {expected!r}")


def _validate_layer_types(layer_types: Sequence[Any], *, field: str) -> None:
    got = tuple(str(item) for item in layer_types)
    if got != EXPECTED_LAYER_TYPES:
        raise ArchFingerprintError(
            f"{field}: expected 48 linear_attention + 16 full_attention in a "
            "3+1 repeating schedule"
        )


def validate_release_config(config: Mapping[str, Any]) -> None:
    """Structural checks for a Qwen3.8-27B config mapping.

    Content identity (the exact bytes) is pinned by ``load_release_config``
    and ``verify_release_config``; this function alone does not hash a file.
    """

    if not isinstance(config, Mapping):
        raise ArchFingerprintError("release config must be a JSON object")
    model_type = str(config.get("model_type", ""))
    if model_type in _REJECTED_MODEL_TYPES:
        raise ArchFingerprintError(
            f"rejected {model_type!r}: {_REJECTED_MODEL_TYPES[model_type]}; "
            "this fingerprint is Qwen3.8-27B only"
        )
    _require_equal(model_type, "qwen3_5", field="model_type")
    _require_equal(
        config.get("architectures"),
        ["Qwen3_5ForConditionalGeneration"],
        field="architectures",
    )
    _require_equal(config.get("tie_word_embeddings"), False, field="tie_word_embeddings")
    # Released Qwen3.6-27B shares model_type/architecture/geometry with Qwen3.8;
    # its config differs only in transformers_version. The manifest config hash
    # is the primary identity pin; this field is the structural discriminator.
    _require_equal(
        config.get("transformers_version"),
        EXPECTED_TRANSFORMERS_VERSION,
        field="transformers_version",
    )

    text = config.get("text_config")
    if not isinstance(text, Mapping):
        raise ArchFingerprintError("text_config must be a JSON object")
    _require_equal(text.get("model_type"), "qwen3_5_text", field="text_config.model_type")
    for key, expected in EXPECTED_TEXT.items():
        _require_equal(text.get(key), expected, field=f"text_config.{key}")

    rope = text.get("rope_parameters")
    if not isinstance(rope, Mapping):
        raise ArchFingerprintError("text_config.rope_parameters must be a JSON object")
    for key, expected in EXPECTED_ROPE.items():
        _require_equal(rope.get(key), expected, field=f"rope_parameters.{key}")

    _validate_layer_types(text.get("layer_types", []), field="text_config.layer_types")

    _require_equal(
        int(text["head_dim"] * text["partial_rotary_factor"]),
        64,
        field="rotary_dim",
    )

    vision = config.get("vision_config")
    if not isinstance(vision, Mapping):
        raise ArchFingerprintError("vision_config must be a JSON object")
    for key, expected in EXPECTED_VISION.items():
        _require_equal(vision.get(key), expected, field=f"vision_config.{key}")

    _require_equal(config.get("image_token_id"), 248056, field="image_token_id")
    _require_equal(config.get("video_token_id"), 248057, field="video_token_id")
    _require_equal(config.get("vision_start_token_id"), 248053, field="vision_start_token_id")
    _require_equal(config.get("vision_end_token_id"), 248054, field="vision_end_token_id")


def load_release_config(path: str | Path | None = None) -> Mapping[str, Any]:
    if path is None:
        try:
            config_path = default_release_config_path()
        except CheckpointIdentityError as exc:
            raise ArchFingerprintError(str(exc)) from exc
    else:
        config_path = Path(path)
    if not config_path.is_file():
        raise ArchFingerprintError(f"release config not found: {config_path}")
    try:
        raw = json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ArchFingerprintError(f"cannot read release config: {config_path}") from exc
    _require_equal(sha256_file(config_path), EXPECTED_CONFIG_SHA256, field="config_sha256")
    validate_release_config(raw)
    return raw


@dataclass(frozen=True)
class ArchFingerprint:
    """Validated view of the committed Qwen3.8-27B fingerprint."""

    raw: Mapping[str, Any]
    path: Path

    @property
    def model_id(self) -> str:
        return str(self.raw["model_id"])

    @property
    def revision(self) -> str:
        return str(self.raw["revision"])

    @property
    def config_sha256(self) -> str:
        return str(self.raw["config_sha256"]).lower()

    @property
    def text_config(self) -> Mapping[str, Any]:
        return dict(self.raw["text_config"])

    @property
    def vision_config(self) -> Mapping[str, Any]:
        return dict(self.raw["vision_config"])

    @property
    def weight_schema(self) -> Mapping[str, Any]:
        return dict(self.raw["weight_schema"])

    @classmethod
    def load(cls, path: str | Path | None = None) -> ArchFingerprint:
        if path is None:
            try:
                fingerprint_path = default_fingerprint_path()
            except CheckpointIdentityError as exc:
                raise ArchFingerprintError(str(exc)) from exc
        else:
            fingerprint_path = Path(path)
        if not fingerprint_path.is_file():
            raise ArchFingerprintError(f"fingerprint not found: {fingerprint_path}")
        try:
            raw = json.loads(fingerprint_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ArchFingerprintError(f"cannot read fingerprint: {fingerprint_path}") from exc
        if not isinstance(raw, dict):
            raise ArchFingerprintError("fingerprint root must be a JSON object")
        _validate_fingerprint(raw)
        return cls(raw=raw, path=fingerprint_path)

    def verify_release_config(self, path: str | Path | None = None) -> None:
        """Check the stored config file hash and every pinned architecture value."""

        if path is None:
            try:
                config_path = default_release_config_path()
            except CheckpointIdentityError as exc:
                raise ArchFingerprintError(str(exc)) from exc
        else:
            config_path = Path(path)
        config = load_release_config(config_path)
        digest = sha256_file(config_path)
        _require_equal(digest, self.config_sha256, field="config_sha256")
        self.verify_config(config)

    def verify_config(self, config: Mapping[str, Any]) -> None:
        validate_release_config(config)
        text = config["text_config"]
        _require_equal(
            text.get("layer_types"),
            list(EXPECTED_LAYER_TYPES),
            field="text_config.layer_types",
        )
        _require_equal(
            int(text["head_dim"] * text["partial_rotary_factor"]),
            int(self.text_config["rotary_dim"]),
            field="rotary_dim",
        )

    def verify_manifest(self, manifest: CheckpointManifest) -> None:
        """Bind the fingerprint to row 01's pinned revision and config hash."""

        _require_equal(self.model_id, manifest.model_id, field="model_id")
        _require_equal(self.revision, manifest.revision, field="revision")
        config_records = [record for record in manifest.files if record.path == "config.json"]
        if len(config_records) != 1:
            raise ArchFingerprintError("manifest must pin exactly one config.json")
        _require_equal(
            self.config_sha256,
            config_records[0].sha256,
            field="config_sha256 vs manifest",
        )

    def verify_index(self, index_path: str | Path) -> None:
        """Bind the fingerprint's keyset, tensor count and size to an index."""

        path = Path(index_path)
        if not path.is_file():
            raise ArchFingerprintError(f"weight index not found: {path}")
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ArchFingerprintError(f"cannot read weight index: {path}") from exc
        weight_map = raw.get("weight_map") if isinstance(raw, Mapping) else None
        metadata = raw.get("metadata") if isinstance(raw, Mapping) else None
        if not isinstance(weight_map, dict):
            raise ArchFingerprintError("weight index has no weight_map object")
        if not isinstance(metadata, dict):
            raise ArchFingerprintError("weight index has no metadata object")
        schema = self.weight_schema
        _require_equal(len(weight_map), schema["tensor_count"], field="index tensor_count")
        _require_equal(
            keyset_sha256(weight_map.keys()),
            schema["keyset_sha256"],
            field="index keyset_sha256",
        )
        _require_equal(
            len(set(weight_map.values())),
            schema["shard_count"],
            field="index shard_count",
        )
        try:
            total_size = int(metadata["total_size"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ArchFingerprintError("weight index metadata.total_size is invalid") from exc
        _require_equal(
            total_size,
            schema["total_size_bytes"],
            field="index total_size_bytes",
        )


def _norms_table_value() -> str:
    rms = EXPECTED_SEMANTICS["rms_norm"]
    gdn = EXPECTED_SEMANTICS["gdn_norm"]
    stored = rms["stored_weight"]
    rms_label = "`1+w` RMSNorm" if stored == "zero_centered_gamma" else f"`{stored}` RMSNorm"
    precision = "FP32" if "FP32" in rms["cast"] else "input dtype"
    eps = f"{rms['eps']:.0e}".replace("e-0", "e-")
    gdn_weight = "w*norm(x)" if gdn["weight"] == "plain" else f"{gdn['weight']}*norm(x)"
    return (
        f"{rms_label} ({precision}, eps {eps}); "
        f"gated GDN norm `{gdn_weight}*{gdn['activation']}(z)`"
    )


def render_model_identity_table(fingerprint: ArchFingerprint) -> str:
    """Render the RFC §2 model-identity table from the fingerprint."""

    text = fingerprint.text_config
    weights = fingerprint.weight_schema
    rows = [
        ("Checkpoint", f"`{fingerprint.model_id}`, revision `{fingerprint.revision}`"),
        (
            "Shards",
            f"{weights['shard_count']}; {weights['tensor_count']:,} tensors; "
            f"{weights['total_size_bytes']:,} bytes",
        ),
        (
            "Architecture",
            f"`{fingerprint.raw['architectures'][0]}` (`{fingerprint.raw['model_type']}`)",
        ),
        (
            "Decoder layers",
            f"{text['num_hidden_layers']}: {text['layer_type_counts']['linear_attention']} "
            f"linear_attention + {text['layer_type_counts']['full_attention']} full_attention",
        ),
        ("Hidden / FFN", f"{text['hidden_size']} / {text['intermediate_size']}, SwiGLU"),
        (
            "Gated attention",
            f"{text['num_attention_heads']} Q / {text['num_key_value_heads']} KV, "
            f"D{text['head_dim']}, output gate",
        ),
        (
            "RoPE",
            f"partial {text['rotary_dim']}/{text['head_dim']}, "
            f"theta {int(text['rope_parameters']['rope_theta'])}, "
            f"interleaved {text['rope_parameters']['mrope_section']}",
        ),
        (
            "GDN",
            f"{text['linear_num_key_heads']} QK / {text['linear_num_value_heads']} V, "
            f"D{text['linear_key_head_dim']}, conv k{text['linear_conv_kernel_dim']}",
        ),
        ("Norms", _norms_table_value()),
        ("Vocabulary", f"{text['vocab_size']}, untied"),
        ("Max positions", f"{text['max_position_embeddings']}"),
        ("MTP", f"{text['mtp_num_hidden_layers']} layer (Phase B)"),
        ("Vision", f"{fingerprint.vision_config['depth']} blocks (Phase B)"),
    ]
    lines = ["| Item | Value |", "| --- | --- |"]
    lines.extend(f"| {name} | {value} |" for name, value in rows)
    return "\n".join(lines)


def keyset_sha256(names: Iterable[str]) -> str:
    """Canonical key-set hash: sorted names, newline-joined, trailing newline."""

    return hashlib.sha256(("\n".join(sorted(names)) + "\n").encode("utf-8")).hexdigest()


def _expected_tensor_templates(
    text: Mapping[str, Any],
) -> dict[str, tuple[str, tuple[int, ...]]]:
    hidden = int(text["hidden_size"])
    vocab = int(text["vocab_size"])
    intermediate = int(text["intermediate_size"])
    key_heads = int(text["linear_num_key_heads"])
    value_heads = int(text["linear_num_value_heads"])
    key_dim = int(text["linear_key_head_dim"])
    value_dim = int(text["linear_value_head_dim"])
    conv_kernel = int(text["linear_conv_kernel_dim"])
    q_heads = int(text["num_attention_heads"])
    kv_heads = int(text["num_key_value_heads"])
    head_dim = int(text["head_dim"])
    key_width = key_heads * key_dim
    value_width = value_heads * value_dim
    conv_width = key_width * 2 + value_width
    q_width = q_heads * head_dim * 2
    kv_width = kv_heads * head_dim
    templates = {
        "model.language_model.embed_tokens.weight": (vocab, hidden),
        "lm_head.weight": (vocab, hidden),
        "model.language_model.norm.weight": (hidden,),
        "model.language_model.layers.{i}.input_layernorm.weight": (hidden,),
        "model.language_model.layers.{i}.post_attention_layernorm.weight": (hidden,),
        "model.language_model.layers.{i}.mlp.gate_proj.weight": (intermediate, hidden),
        "model.language_model.layers.{i}.mlp.up_proj.weight": (intermediate, hidden),
        "model.language_model.layers.{i}.mlp.down_proj.weight": (hidden, intermediate),
        "model.language_model.layers.{i}.linear_attn.in_proj_qkv.weight": (
            conv_width,
            hidden,
        ),
        "model.language_model.layers.{i}.linear_attn.in_proj_z.weight": (
            value_width,
            hidden,
        ),
        "model.language_model.layers.{i}.linear_attn.in_proj_b.weight": (value_heads, hidden),
        "model.language_model.layers.{i}.linear_attn.in_proj_a.weight": (value_heads, hidden),
        "model.language_model.layers.{i}.linear_attn.A_log": (value_heads,),
        "model.language_model.layers.{i}.linear_attn.dt_bias": (value_heads,),
        "model.language_model.layers.{i}.linear_attn.conv1d.weight": (
            conv_width,
            1,
            conv_kernel,
        ),
        "model.language_model.layers.{i}.linear_attn.norm.weight": (value_dim,),
        "model.language_model.layers.{i}.linear_attn.out_proj.weight": (hidden, value_width),
        "model.language_model.layers.{i}.self_attn.q_proj.weight": (q_width, hidden),
        "model.language_model.layers.{i}.self_attn.k_proj.weight": (kv_width, hidden),
        "model.language_model.layers.{i}.self_attn.v_proj.weight": (kv_width, hidden),
        "model.language_model.layers.{i}.self_attn.o_proj.weight": (hidden, q_heads * head_dim),
        "model.language_model.layers.{i}.self_attn.q_norm.weight": (head_dim,),
        "model.language_model.layers.{i}.self_attn.k_norm.weight": (head_dim,),
    }
    # The pinned checkpoint stores every text template in BF16, including
    # A_log and dt_bias; the GDN forward widens those two to FP32.
    return {key: ("BF16", shape) for key, shape in templates.items()}


def _validate_tensor_templates(weights: Mapping[str, Any], text: Mapping[str, Any]) -> None:
    raw = weights.get("tensor_templates")
    if not isinstance(raw, list):
        raise ArchFingerprintError("weight_schema.tensor_templates must be a list")
    by_key: dict[str, tuple[str, tuple[int, ...]]] = {}
    for item in raw:
        if not isinstance(item, Mapping):
            raise ArchFingerprintError("tensor_templates entries must be objects")
        key = item.get("key")
        dtype = item.get("dtype")
        shape = item.get("shape")
        if not isinstance(key, str) or not key:
            raise ArchFingerprintError("tensor_templates entries need a non-empty key")
        if key in by_key:
            raise ArchFingerprintError(f"duplicate tensor template {key!r}")
        if not isinstance(dtype, str) or not dtype:
            raise ArchFingerprintError(f"{key}: tensor template dtype must be a string")
        if not isinstance(shape, list) or not all(
            isinstance(dim, int) and dim > 0 for dim in shape
        ):
            raise ArchFingerprintError(f"{key}: tensor template shape must be positive ints")
        by_key[key] = (dtype, tuple(shape))

    expected = _expected_tensor_templates(text)
    missing = sorted(set(expected) - set(by_key))
    extra = sorted(set(by_key) - set(expected))
    if missing or extra:
        raise ArchFingerprintError(
            f"tensor templates mismatch: missing={missing[:3]} extra={extra[:3]}"
        )
    for key, expected_value in expected.items():
        if by_key[key] != expected_value:
            raise ArchFingerprintError(
                f"{key}: tensor template {by_key[key]} != pinned {expected_value}"
            )


def _validate_fingerprint(raw: Mapping[str, Any]) -> None:
    _require_equal(raw.get("schema"), SCHEMA, field="schema")
    _require_equal(raw.get("model_id"), MODEL_ID, field="model_id")
    _require_equal(raw.get("revision"), REVISION, field="revision")
    _require_equal(raw.get("model_type"), "qwen3_5", field="model_type")
    _require_equal(
        raw.get("architectures"),
        ["Qwen3_5ForConditionalGeneration"],
        field="architectures",
    )
    _require_equal(
        raw.get("transformers_version"),
        EXPECTED_TRANSFORMERS_VERSION,
        field="transformers_version",
    )
    digest = str(raw.get("config_sha256", "")).lower()
    if len(digest) != 64:
        raise ArchFingerprintError("config_sha256 must be a 64-hex digest")
    try:
        int(digest, 16)
    except ValueError as exc:
        raise ArchFingerprintError("config_sha256 must be a 64-hex digest") from exc
    _require_equal(digest, EXPECTED_CONFIG_SHA256, field="config_sha256")

    text = raw.get("text_config")
    if not isinstance(text, Mapping):
        raise ArchFingerprintError("text_config must be a JSON object")
    for key, expected in EXPECTED_TEXT.items():
        _require_equal(text.get(key), expected, field=f"text_config.{key}")
    _validate_layer_types(text.get("layer_types", []), field="text_config.layer_types")
    _require_equal(text.get("rotary_dim"), 64, field="text_config.rotary_dim")
    _require_equal(
        text.get("layer_type_counts"),
        {"linear_attention": 48, "full_attention": 16},
        field="text_config.layer_type_counts",
    )
    _require_equal(
        text.get("full_attention_layer_indices"),
        list(range(3, 64, 4)),
        field="text_config.full_attention_layer_indices",
    )
    rope = text.get("rope_parameters")
    if not isinstance(rope, Mapping):
        raise ArchFingerprintError("text_config.rope_parameters must be a JSON object")
    for key, expected in EXPECTED_ROPE.items():
        _require_equal(rope.get(key), expected, field=f"text_config.rope_parameters.{key}")

    vision = raw.get("vision_config")
    if not isinstance(vision, Mapping):
        raise ArchFingerprintError("vision_config must be a JSON object")
    for key, expected in EXPECTED_VISION.items():
        _require_equal(vision.get(key), expected, field=f"vision_config.{key}")
    _require_equal(raw.get("token_ids"), EXPECTED_TOKEN_IDS, field="token_ids")
    _require_equal(raw.get("semantics"), EXPECTED_SEMANTICS, field="semantics")

    weights = raw.get("weight_schema")
    if not isinstance(weights, Mapping):
        raise ArchFingerprintError("weight_schema must be a JSON object")
    _require_equal(
        weights.get("tensor_count"), EXPECTED_TENSOR_COUNT, field="weight_schema.tensor_count"
    )
    _require_equal(
        weights.get("keyset_sha256"),
        EXPECTED_KEYSET_SHA256,
        field="weight_schema.keyset_sha256",
    )
    _require_equal(
        weights.get("shard_count"), EXPECTED_SHARD_COUNT, field="weight_schema.shard_count"
    )
    _require_equal(
        weights.get("text_linear_layers"),
        text["layer_type_counts"]["linear_attention"],
        field="weight_schema.text_linear_layers",
    )
    _require_equal(
        weights.get("text_full_layers"),
        text["layer_type_counts"]["full_attention"],
        field="weight_schema.text_full_layers",
    )
    _require_equal(
        weights.get("vision_blocks"),
        vision["depth"],
        field="weight_schema.vision_blocks",
    )
    _require_equal(
        weights.get("mtp_layers"),
        text["mtp_num_hidden_layers"],
        field="weight_schema.mtp_layers",
    )
    total_size = weights.get("total_size_bytes")
    if not isinstance(total_size, int) or isinstance(total_size, bool) or total_size <= 0:
        raise ArchFingerprintError("weight_schema.total_size_bytes must be a positive integer")
    _require_equal(
        total_size,
        EXPECTED_TOTAL_SIZE_BYTES,
        field="weight_schema.total_size_bytes",
    )
    _validate_tensor_templates(weights, text)


def load_arch_fingerprint(path: str | Path | None = None) -> ArchFingerprint:
    return ArchFingerprint.load(path)


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Validate the Qwen3.8-27B architecture fingerprint"
    )
    parser.add_argument("--fingerprint", default=None, help="fingerprint JSON path")
    parser.add_argument("--config", default=None, help="release config.json path")
    parser.add_argument("--manifest", default=None, help="row 01 manifest path")
    parser.add_argument(
        "--index",
        default=None,
        help="optional model.safetensors.index.json to bind the keyset hash",
    )
    parser.add_argument(
        "--table",
        action="store_true",
        help="print the RFC §2 model-identity table regenerated from the fingerprint",
    )
    parser.add_argument("--json", action="store_true", help="print the result as JSON")
    args = parser.parse_args(list(argv) if argv is not None else None)

    fingerprint = load_arch_fingerprint(args.fingerprint)
    fingerprint.verify_release_config(args.config)
    if args.manifest is not None:
        fingerprint.verify_manifest(CheckpointManifest.load(args.manifest))
    if args.index is not None:
        fingerprint.verify_index(args.index)
    if args.table:
        print(render_model_identity_table(fingerprint))
        return 0

    result = {
        "ok": True,
        "model_id": fingerprint.model_id,
        "revision": fingerprint.revision,
        "config_sha256": fingerprint.config_sha256,
        "tensor_count": int(fingerprint.weight_schema["tensor_count"]),
        "keyset_sha256": str(fingerprint.weight_schema["keyset_sha256"]),
    }
    if args.json:
        print(json.dumps(result, indent=2, sort_keys=True))
    else:
        print(
            "OK {model_id}@{revision}: config {config_sha256}, "
            "{tensor_count} tensors, keyset {keyset_sha256}".format(**result)
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
