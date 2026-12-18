# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Pinned Qwen3.6 checkpoint verification shared by acceptance gates and fixtures.

``reject_if_diagnostic_fixture`` guards full-model acceptance against directories
produced by the diagnostic fixture builder, and the topology/tensor-inventory
checks here are the single implementation behind that boundary.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import defaultdict
from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from rl_engine.validation.fixtures.qwen3_6_layout import Shape, checkpoint_shapes

DIAGNOSTIC_LAYER_TYPES = ("linear_attention",) * 3 + ("full_attention",)
DEFAULT_MANIFEST_PATH = Path(__file__).resolve().parents[3] / "configs/models/qwen3_6_35b_a3b.json"
RECORD = "fixture.json"
_OFFICIAL_MODEL = "Qwen/Qwen3.6-35B-A3B"
ARCHITECTURE = "Qwen3_5MoeForConditionalGeneration"
WEIGHTS_FILE = "model.safetensors"
_SAFETENSORS_DTYPES = {
    "bfloat16": "BF16",
    "float16": "F16",
    "float32": "F32",
}
_VALID_SAFETENSORS_DTYPES = frozenset(_SAFETENSORS_DTYPES.values())
ROPE_FIELDS = {
    "rope_theta",
    "rope_type",
    "partial_rotary_factor",
    "mrope_interleaved",
    "mrope_section",
}
_OFFICIAL_DIMS = {
    "hidden_size": 2048,
    "vocab_size": 248320,
    "linear_num_key_heads": 16,
    "linear_num_value_heads": 32,
    "linear_key_head_dim": 128,
    "linear_value_head_dim": 128,
    "num_attention_heads": 16,
    "num_key_value_heads": 2,
    "head_dim": 256,
    "num_experts": 256,
    "num_experts_per_tok": 8,
    "moe_intermediate_size": 512,
    "shared_expert_intermediate_size": 512,
}
_OFFICIAL_VISION = {
    "deepstack_visual_indexes": [],
    "depth": 27,
    "hidden_act": "gelu_pytorch_tanh",
    "hidden_size": 1152,
    "in_channels": 3,
    "initializer_range": 0.02,
    "intermediate_size": 4304,
    "model_type": "qwen3_5_moe",
    "num_heads": 16,
    "num_position_embeddings": 2304,
    "out_hidden_size": 2048,
    "patch_size": 16,
    "spatial_merge_size": 2,
    "temporal_patch_size": 2,
}
_HYBRID_FIELDS = {
    "model_type": "qwen3_5_moe_text",
    "full_attention_interval": 4,
    "tie_word_embeddings": False,
    "linear_conv_kernel_dim": 4,
    "mamba_ssm_dtype": "float32",
    "attn_output_gate": True,
    "attention_bias": False,
    "partial_rotary_factor": 0.25,
    "rope_theta": 10_000_000,
    "rope_type": "default",
    "mrope_interleaved": True,
    "mtp_num_hidden_layers": 1,
    "mtp_use_dedicated_embeddings": False,
}


class FixtureError(RuntimeError):
    """An invalid checkpoint, manifest, or diagnostic result."""


def require_object(value: Any, name: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise FixtureError(f"{name} must be a JSON object")
    return value


def nonempty_text(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value:
        raise FixtureError(f"{name} must be a nonempty string")
    return value


def read_json(path: Path) -> dict[str, Any]:
    try:
        return require_object(json.loads(path.read_bytes()), str(path))
    except (OSError, ValueError) as error:
        raise FixtureError(f"Cannot read {path}: {error}") from error


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _matches_field(observed: Any, expected: Any) -> bool:
    if _is_int(expected):
        return _is_int(observed) and observed == expected
    if isinstance(expected, bool):
        return observed is expected
    if isinstance(expected, list):
        return (
            isinstance(observed, list)
            and len(observed) == len(expected)
            and all(
                _matches_field(left, right) for left, right in zip(observed, expected, strict=False)
            )
        )
    return observed == expected


def check_fields(actual: Mapping[str, Any], expected: Mapping[str, Any], name: str) -> None:
    mismatches = []
    for key, value in expected.items():
        observed = actual.get(key)
        if key not in actual or not _matches_field(observed, value):
            mismatches.append(f"{key}={observed!r}; expected {value!r}")
    if mismatches:
        raise FixtureError(f"{name}: " + ", ".join(mismatches))


def positive_int(value: Any, name: str) -> int:
    if not _is_int(value) or value < 1:
        raise FixtureError(f"{name} must be a positive integer")
    return value


@dataclass(frozen=True)
class DiagnosticTopologySpec:
    """Source identity, pinned topology, and checkpoint snapshot."""

    manifest_id: str
    model_id: str
    revision: str
    config_fingerprint: Mapping[str, Any]
    weight_snapshot: Mapping[str, Any]
    tokenizer_snapshot: Mapping[str, Any]
    synthetic_scaled: bool
    layer_types: tuple[str, ...] = field(init=False)
    vision_fingerprint: Mapping[str, Any] = field(init=False)

    def __post_init__(self) -> None:
        fp = self.config_fingerprint
        count = positive_int(fp.get("num_hidden_layers"), "num_hidden_layers")
        vision = require_object(fp.get("vision_config", {}), "config_fingerprint.vision_config")
        if type(self.synthetic_scaled) is not bool:
            raise FixtureError("synthetic_scaled must be a boolean")
        if self.model_id == _OFFICIAL_MODEL:
            if self.synthetic_scaled or count != 40:
                raise FixtureError(
                    "The official model identity requires the complete 40-layer topology"
                )
            check_fields(fp, _OFFICIAL_DIMS, "config_fingerprint")
            vision = {**_OFFICIAL_VISION, **vision}
            check_fields(vision, _OFFICIAL_VISION, "config_fingerprint.vision_config")
        elif not self.synthetic_scaled:
            raise FixtureError("Invalid model identity for a full-size checkpoint")
        if count % len(DIAGNOSTIC_LAYER_TYPES):
            raise FixtureError("num_hidden_layers must contain complete groups of four layers")
        check_fields(
            fp,
            {**_HYBRID_FIELDS, "layer_types_summary": layer_summary(count)},
            "config_fingerprint",
        )
        for key in _OFFICIAL_DIMS:
            positive_int(fp.get(key), key)
        if (
            fp["num_attention_heads"] % fp["num_key_value_heads"]
            or fp["linear_num_value_heads"] % fp["linear_num_key_heads"]
            or fp["num_experts_per_tok"] > fp["num_experts"]
        ):
            raise FixtureError(
                "Inconsistent attention heads or expert counts in config_fingerprint"
            )
        section = fp.get("mrope_section")
        if (
            not isinstance(section, list)
            or len(section) != 3
            or any(not _is_int(size) or size < 0 for size in section)
            or 2 * sum(section) != fp["head_dim"] * fp["partial_rotary_factor"]
        ):
            raise FixtureError("Invalid mrope_section in config_fingerprint")
        object.__setattr__(
            self, "layer_types", DIAGNOSTIC_LAYER_TYPES * (count // len(DIAGNOSTIC_LAYER_TYPES))
        )
        object.__setattr__(self, "vision_fingerprint", vision)

    @property
    def num_hidden_layers(self) -> int:
        return len(self.layer_types)

    @classmethod
    def from_manifest(
        cls, manifest_path: Path | str = DEFAULT_MANIFEST_PATH
    ) -> DiagnosticTopologySpec:
        manifest = read_json(Path(manifest_path))
        identity = require_object(manifest.get("model_identity"), "model_identity")
        model_id = nonempty_text(identity.get("model_id"), "model_id")
        check_fields(
            identity,
            {
                "hf_repo": model_id,
                "architecture": ARCHITECTURE,
                "model_type": "qwen3_5_moe",
                "text_model_type": "qwen3_5_moe_text",
                "density": "hybrid_moe_gdn",
            },
            "model_identity",
        )
        scope = require_object(manifest.get("initial_scope"), "initial_scope")
        excluded = scope.get("excluded")
        if not isinstance(excluded, list) or not all(
            item in excluded for item in ("mtp_training", "speculative_decoding")
        ):
            raise FixtureError("initial_scope must exclude MTP training and speculative decoding")
        return cls(
            manifest_id=nonempty_text(manifest.get("manifest_id"), "manifest_id"),
            model_id=model_id,
            revision=nonempty_text(identity.get("revision"), "revision"),
            config_fingerprint=require_object(
                identity.get("config_fingerprint"), "config_fingerprint"
            ),
            weight_snapshot=require_object(identity.get("weight_snapshot", {}), "weight_snapshot"),
            tokenizer_snapshot=require_object(
                identity.get("tokenizer_snapshot", {}), "tokenizer_snapshot"
            ),
            synthetic_scaled=manifest.get("synthetic_scaled", False),
        )

    def _verify_config(self, config: Mapping[str, Any], layers: int, *, mtp_layers: int) -> None:
        check_fields(
            config,
            {
                "architectures": [ARCHITECTURE],
                "model_type": "qwen3_5_moe",
                "tie_word_embeddings": False,
            },
            "checkpoint config",
        )
        if config.get("synthetic_scaled", False) is not self.synthetic_scaled:
            raise FixtureError("checkpoint config synthetic_scaled differs from the fingerprint")
        text = require_object(config.get("text_config"), "checkpoint config text_config")
        rope = require_object(text.get("rope_parameters"), "checkpoint config rope_parameters")
        expected = {
            key: value
            for key, value in self.config_fingerprint.items()
            if key not in {"layer_types_summary", "vision_config"}
        }
        expected.update(
            num_hidden_layers=layers,
            layer_types=list(self.layer_types[:layers]),
            mtp_num_hidden_layers=mtp_layers,
        )
        check_fields(
            text,
            {key: value for key, value in expected.items() if key not in ROPE_FIELDS},
            "checkpoint config",
        )
        check_fields(rope, {key: expected[key] for key in ROPE_FIELDS}, "checkpoint RoPE")
        check_fields(
            text, {key: expected[key] for key in ROPE_FIELDS & text.keys()}, "checkpoint config"
        )
        if self.vision_fingerprint:
            vision = require_object(config.get("vision_config"), "vision_config")
            check_fields(vision, self.vision_fingerprint, "vision_config")

    def verify_source_config(self, config: Mapping[str, Any]) -> None:
        self._verify_config(
            config,
            self.num_hidden_layers,
            mtp_layers=self.config_fingerprint["mtp_num_hidden_layers"],
        )

    def verify_sliced_config(self, config: Mapping[str, Any], layers: int) -> None:
        if not _is_int(layers) or not 1 <= layers <= self.num_hidden_layers:
            raise FixtureError(f"layers must be between 1 and {self.num_hidden_layers}")
        self._verify_config(config, layers, mtp_layers=0)

    def slice_config(self, config: Mapping[str, Any], *, layers: int = 4) -> dict[str, Any]:
        self.verify_source_config(config)
        if not _is_int(layers) or not 1 <= layers <= self.num_hidden_layers:
            raise FixtureError(f"layers must be between 1 and {self.num_hidden_layers}")
        sliced = deepcopy(dict(config))
        sliced["text_config"].update(
            num_hidden_layers=layers,
            layer_types=list(self.layer_types[:layers]),
            mtp_num_hidden_layers=0,
        )
        return sliced


def layer_summary(count: int) -> str:
    group_size = len(DIAGNOSTIC_LAYER_TYPES)
    return (
        f"3x linear_attention + 1x full_attention per group of {group_size}, "
        f"{count // group_size} groups"
    )


def has_record(model_dir: Path) -> bool:
    marker = model_dir / RECORD
    return marker.exists() or marker.is_symlink()


def sha256_file(path: Path | str) -> str:
    digest = hashlib.sha256()
    try:
        with Path(path).open("rb") as handle:
            for block in iter(lambda: handle.read(1 << 20), b""):
                digest.update(block)
    except OSError as error:
        raise FixtureError(f"Cannot hash {path}: {error}") from error
    return digest.hexdigest()


def check_bool(value: bool, name: str) -> None:
    if type(value) is not bool:
        raise FixtureError(f"{name} must be a boolean")


def require_file_name(value: Any) -> str:
    if not isinstance(value, str) or value in {"", ".", ".."} or Path(value).name != value:
        raise FixtureError(f"Expected a checkpoint file name, got {value!r}")
    return value


def require_digest(value: Any, field: str) -> str:
    if not isinstance(value, str) or re.fullmatch(r"[a-f0-9]{64}", value) is None:
        raise FixtureError(f"{field} must be a SHA-256 digest")
    return value


def expected_shapes(
    config: Mapping[str, Any],
    layer_types: Sequence[str],
    *,
    include_visual: bool,
    mtp_layers: int = 0,
) -> dict[str, Shape]:
    vision = None
    if include_visual:
        vision_config = require_object(config.get("vision_config"), "vision_config")
        vision = {
            key: positive_int(vision_config.get(key), f"vision_config.{key}")
            for key in (
                "hidden_size",
                "intermediate_size",
                "patch_size",
                "spatial_merge_size",
                "in_channels",
                "temporal_patch_size",
                "num_position_embeddings",
                "out_hidden_size",
                "depth",
                "num_heads",
            )
        }
        if (
            vision["hidden_size"] % vision["num_heads"]
            or vision["out_hidden_size"] != config["text_config"]["hidden_size"]
        ):
            raise FixtureError("Inconsistent vision_config dimensions")
    return checkpoint_shapes(
        config["text_config"], layer_types, vision=vision, mtp_layers=mtp_layers
    )


def _check_tensor_names(names: set[str], expected: Mapping[str, Shape], location: Path) -> None:
    missing = sorted(expected.keys() - names)
    unexpected = sorted(names - expected.keys())
    if missing or unexpected:
        raise FixtureError(
            f"{location}: tensor inventory differs from the configured layers and include_visual "
            f"policy (missing {len(missing)}: {missing[:5]}; "
            f"unexpected {len(unexpected)}: {unexpected[:5]})"
        )


def check_shape(name: str, actual: Shape, expected: Shape, location: Path) -> None:
    if actual != expected:
        raise FixtureError(f"{location}: tensor {name} shape {actual}; expected {expected}")


def _require_valid_safetensors_dtype(expected_dtype: str) -> None:
    if not isinstance(expected_dtype, str) or expected_dtype not in _VALID_SAFETENSORS_DTYPES:
        raise FixtureError(
            f"Unsupported expected safetensors dtype: {expected_dtype!r}; "
            f"expected one of {sorted(_VALID_SAFETENSORS_DTYPES)}"
        )


def expected_safetensors_dtype(config: Mapping[str, Any]) -> str:
    text = require_object(config.get("text_config"), "checkpoint config text_config")
    dtype = text.get("dtype")
    if not isinstance(dtype, str) or dtype not in _SAFETENSORS_DTYPES:
        raise FixtureError(
            f"Unsupported or missing checkpoint text_config.dtype: {dtype!r}; "
            f"expected one of {sorted(_SAFETENSORS_DTYPES)}"
        )
    return _SAFETENSORS_DTYPES[dtype]


def check_dtype(name: str, actual: str, expected: str, location: Path) -> None:
    _require_valid_safetensors_dtype(expected)
    if actual != expected:
        raise FixtureError(f"{location}: tensor {name} dtype {actual}; expected {expected}")


def verify_header(path: Path, expected: Mapping[str, Shape], expected_dtype: str = "BF16") -> None:
    from safetensors import SafetensorError, safe_open

    _require_valid_safetensors_dtype(expected_dtype)
    try:
        with safe_open(path, framework="pt", device="cpu") as handle:
            _check_tensor_names(set(handle.keys()), expected, path)
            for name, shape in expected.items():
                tensor_slice = handle.get_slice(name)
                check_shape(name, tuple(tensor_slice.get_shape()), shape, path)
                check_dtype(name, tensor_slice.get_dtype(), expected_dtype, path)
    except (OSError, SafetensorError) as error:
        raise FixtureError(f"Cannot read weight header {path}: {error}") from error


def reject_if_diagnostic_fixture(
    model_dir: Path | str,
    *,
    manifest_path: Path | str = DEFAULT_MANIFEST_PATH,
    required_layers: int = 40,
    verify_weights: bool = True,
) -> None:
    """Require the manifest's complete topology and validate pinned weights by default."""
    model_dir = Path(model_dir)
    if has_record(model_dir):
        raise FixtureError(f"{model_dir}: a diagnostic fixture cannot be used for acceptance")
    check_bool(verify_weights, "verify_weights")
    spec = DiagnosticTopologySpec.from_manifest(manifest_path)
    if positive_int(required_layers, "required_layers") != spec.num_hidden_layers:
        raise FixtureError(f"Manifest num_hidden_layers differs from required {required_layers}")
    config = read_json(model_dir / "config.json")
    spec.verify_source_config(config)
    expected = expected_shapes(
        config,
        spec.layer_types,
        include_visual=True,
        mtp_layers=spec.config_fingerprint["mtp_num_hidden_layers"],
    )
    expected_dtype = expected_safetensors_dtype(config)

    snapshot = spec.weight_snapshot
    pinned = pinned_shards(snapshot) if verify_weights else None
    index = model_dir / "model.safetensors.index.json"
    weights = model_dir / WEIGHTS_FILE
    if index.exists() or index.is_symlink():
        if verify_weights and sha256_file(index) != require_digest(
            snapshot.get("index_sha256"), "index_sha256"
        ):
            raise FixtureError(f"{index}: index sha256 differs from the manifest")
        weight_map = require_object(read_json(index).get("weight_map"), "index weight_map")
        _check_tensor_names(set(weight_map), expected, index)
        shards: dict[str, dict[str, Shape]] = defaultdict(dict)
        for name, filename in weight_map.items():
            shards[require_file_name(filename)][name] = expected[name]
        for filename, tensors in shards.items():
            verify_header(model_dir / filename, tensors, expected_dtype=expected_dtype)
        if pinned is not None:
            if shards.keys() != pinned.keys():
                raise FixtureError(f"{index}: shard inventory differs from the manifest")
            for filename, digest in pinned.items():
                check_shard_digest(model_dir / filename, digest)
        if not weights.exists() and not weights.is_symlink():
            return
    verify_header(weights, expected, expected_dtype=expected_dtype)
    if pinned is not None:
        if pinned.keys() != {WEIGHTS_FILE}:
            raise FixtureError(f"{weights}: single-file weights differ from the sharded manifest")
        check_shard_digest(weights, pinned[WEIGHTS_FILE])


def pinned_shards(snapshot: Mapping[str, Any]) -> dict[str, str]:
    shards = snapshot.get("shards")
    if not isinstance(shards, list) or not shards:
        raise FixtureError("weight_snapshot.shards must be a non-empty list")
    pinned = {}
    for entry in shards:
        shard = require_object(entry, "weight_snapshot.shards entry")
        filename = require_file_name(shard.get("filename"))
        if filename in pinned:
            raise FixtureError(f"{filename}: duplicate manifest shard")
        pinned[filename] = require_digest(shard.get("sha256"), filename)
    return pinned


def check_shard_digest(path: Path, expected: str) -> str:
    actual = sha256_file(path)
    if actual != expected:
        raise FixtureError(f"{path}: shard sha256 differs from the manifest (got {actual})")
    return actual


__all__ = [
    "ARCHITECTURE",
    "DEFAULT_MANIFEST_PATH",
    "DIAGNOSTIC_LAYER_TYPES",
    "DiagnosticTopologySpec",
    "FixtureError",
    "RECORD",
    "reject_if_diagnostic_fixture",
    "sha256_file",
]
