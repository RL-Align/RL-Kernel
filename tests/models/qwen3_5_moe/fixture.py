# SPDX-License-Identifier: Apache-2.0
"""Build and verify a Qwen3.6 hybrid checkpoint for forward diagnostics."""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
from collections import defaultdict
from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from tempfile import TemporaryDirectory, TemporaryFile
from typing import Any

from tests.models.qwen3_5_moe._tensor_layout import (
    LAYER_PREFIX,
    SHARED_TENSORS,
    VISUAL_PREFIX,
    Shape,
    checkpoint_shapes,
)

DIAGNOSTIC_LAYER_TYPES = ("linear_attention",) * 3 + ("full_attention",)
DEFAULT_MANIFEST_PATH = Path(__file__).resolve().parents[3] / "configs/models/qwen3_6_35b_a3b.json"
SOURCE = "qwen3_6-diagnostic-fixture"
RECORD = "fixture.json"
_FORWARD_MODULE = "tests.models.qwen3_5_moe._forward"
_FORWARD_TIMEOUT_ENV = "RLK_QWEN3_6_FIXTURE_FORWARD_TIMEOUT"

_OFFICIAL_MODEL = "Qwen/Qwen3.6-35B-A3B"
_ARCHITECTURE = "Qwen3_5MoeForConditionalGeneration"
_WEIGHTS = "model.safetensors"
EXTRA_FILES = (
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
    "merges.txt",
    "chat_template.jinja",
    "generation_config.json",
    "preprocessor_config.json",
    "video_preprocessor_config.json",
)
_ROPE_FIELDS = {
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


def _object(value: Any, name: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise FixtureError(f"{name} must be a JSON object")
    return value


def _nonempty_text(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value:
        raise FixtureError(f"{name} must be a nonempty string")
    return value


def _read_json(path: Path) -> dict[str, Any]:
    try:
        return _object(json.loads(path.read_bytes()), str(path))
    except (OSError, ValueError) as error:
        raise FixtureError(f"Cannot read {path}: {error}") from error


def _write_json(path: Path, value: Mapping[str, Any]) -> None:
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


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
            and all(_matches_field(left, right) for left, right in zip(observed, expected))
        )
    return observed == expected


def _check_fields(actual: Mapping[str, Any], expected: Mapping[str, Any], name: str) -> None:
    mismatches = []
    for key, value in expected.items():
        observed = actual.get(key)
        if key not in actual or not _matches_field(observed, value):
            mismatches.append(f"{key}={observed!r}; expected {value!r}")
    if mismatches:
        raise FixtureError(f"{name}: " + ", ".join(mismatches))


def _positive_int(value: Any, name: str) -> int:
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
        count = _positive_int(fp.get("num_hidden_layers"), "num_hidden_layers")
        vision = _object(fp.get("vision_config", {}), "config_fingerprint.vision_config")
        if type(self.synthetic_scaled) is not bool:
            raise FixtureError("synthetic_scaled must be a boolean")
        if self.model_id == _OFFICIAL_MODEL:
            if self.synthetic_scaled or count != 40:
                raise FixtureError(
                    "The official model identity requires the complete 40-layer topology"
                )
            _check_fields(fp, _OFFICIAL_DIMS, "config_fingerprint")
            vision = {**_OFFICIAL_VISION, **vision}
            _check_fields(vision, _OFFICIAL_VISION, "config_fingerprint.vision_config")
        elif not self.synthetic_scaled:
            raise FixtureError("Invalid model identity for a full-size checkpoint")
        if count % len(DIAGNOSTIC_LAYER_TYPES):
            raise FixtureError("num_hidden_layers must contain complete groups of four layers")
        _check_fields(
            fp,
            {**_HYBRID_FIELDS, "layer_types_summary": _layer_summary(count)},
            "config_fingerprint",
        )
        for key in _OFFICIAL_DIMS:
            _positive_int(fp.get(key), key)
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
        object.__setattr__(self, "layer_types", DIAGNOSTIC_LAYER_TYPES * (count // 4))
        object.__setattr__(self, "vision_fingerprint", vision)

    @property
    def num_hidden_layers(self) -> int:
        return len(self.layer_types)

    @classmethod
    def from_manifest(
        cls, manifest_path: Path | str = DEFAULT_MANIFEST_PATH
    ) -> DiagnosticTopologySpec:
        manifest = _read_json(Path(manifest_path))
        identity = _object(manifest.get("model_identity"), "model_identity")
        model_id = _nonempty_text(identity.get("model_id"), "model_id")
        _check_fields(
            identity,
            {
                "hf_repo": model_id,
                "architecture": _ARCHITECTURE,
                "model_type": "qwen3_5_moe",
                "text_model_type": "qwen3_5_moe_text",
                "density": "hybrid_moe_gdn",
            },
            "model_identity",
        )
        scope = _object(manifest.get("initial_scope"), "initial_scope")
        excluded = scope.get("excluded")
        if not isinstance(excluded, list) or not all(
            item in excluded for item in ("mtp_training", "speculative_decoding")
        ):
            raise FixtureError("initial_scope must exclude MTP training and speculative decoding")
        return cls(
            manifest_id=_nonempty_text(manifest.get("manifest_id"), "manifest_id"),
            model_id=model_id,
            revision=_nonempty_text(identity.get("revision"), "revision"),
            config_fingerprint=_object(identity.get("config_fingerprint"), "config_fingerprint"),
            weight_snapshot=_object(identity.get("weight_snapshot", {}), "weight_snapshot"),
            tokenizer_snapshot=_object(
                identity.get("tokenizer_snapshot", {}), "tokenizer_snapshot"
            ),
            synthetic_scaled=manifest.get("synthetic_scaled", False),
        )

    def _verify_config(self, config: Mapping[str, Any], layers: int, *, mtp_layers: int) -> None:
        _check_fields(
            config,
            {
                "architectures": [_ARCHITECTURE],
                "model_type": "qwen3_5_moe",
                "tie_word_embeddings": False,
            },
            "checkpoint config",
        )
        if config.get("synthetic_scaled", False) is not self.synthetic_scaled:
            raise FixtureError("checkpoint config synthetic_scaled differs from the fingerprint")
        text = _object(config.get("text_config"), "checkpoint config text_config")
        rope = _object(text.get("rope_parameters"), "checkpoint config rope_parameters")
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
        _check_fields(
            text,
            {key: value for key, value in expected.items() if key not in _ROPE_FIELDS},
            "checkpoint config",
        )
        _check_fields(rope, {key: expected[key] for key in _ROPE_FIELDS}, "checkpoint RoPE")
        _check_fields(
            text, {key: expected[key] for key in _ROPE_FIELDS & text.keys()}, "checkpoint config"
        )
        if self.vision_fingerprint:
            vision = _object(config.get("vision_config"), "vision_config")
            _check_fields(vision, self.vision_fingerprint, "vision_config")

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


def _layer_summary(count: int) -> str:
    return f"3x linear_attention + 1x full_attention per group of 4, {count // 4} groups"


def _has_record(model_dir: Path) -> bool:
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


def _layer_index(name: str) -> int | None:
    if name.startswith(LAYER_PREFIX):
        index, _, suffix = name[len(LAYER_PREFIX) :].partition(".")
        canonical = index == "0" or (
            index.isascii() and index.isdigit() and not index.startswith("0")
        )
        if canonical and len(index) <= 19 and suffix and all(suffix.split(".")):
            return int(index)
    return None


def _check_bool(value: bool, name: str) -> None:
    if type(value) is not bool:
        raise FixtureError(f"{name} must be a boolean")


def keep_tensor(name: str, layers: int = 4, *, include_visual: bool = True) -> bool:
    _check_bool(include_visual, "include_visual")
    if name in SHARED_TENSORS:
        return True
    if name.startswith(VISUAL_PREFIX):
        suffix = name[len(VISUAL_PREFIX) :]
        return include_visual and bool(suffix) and all(suffix.split("."))
    index = _layer_index(name)
    return index is not None and index < layers


def _file_name(value: Any) -> str:
    if not isinstance(value, str) or value in {"", ".", ".."} or Path(value).name != value:
        raise FixtureError(f"Expected a checkpoint file name, got {value!r}")
    return value


def _digest(value: Any, field: str) -> str:
    if not isinstance(value, str) or re.fullmatch(r"[a-f0-9]{64}", value) is None:
        raise FixtureError(f"{field} must be a SHA-256 digest")
    return value


def _tensor_names_sha256(names: Sequence[str]) -> str:
    return hashlib.sha256("\n".join(sorted(names)).encode()).hexdigest()


def _expected_shapes(
    config: Mapping[str, Any],
    layer_types: Sequence[str],
    *,
    include_visual: bool,
    mtp_layers: int = 0,
) -> dict[str, Shape]:
    vision = None
    if include_visual:
        vision_config = _object(config.get("vision_config"), "vision_config")
        vision = {
            key: _positive_int(vision_config.get(key), f"vision_config.{key}")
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


def _check_shape(name: str, actual: Shape, expected: Shape, location: Path) -> None:
    if actual != expected:
        raise FixtureError(f"{location}: tensor {name} shape {actual}; expected {expected}")


def _verify_header(path: Path, expected: Mapping[str, Shape]) -> None:
    from safetensors import SafetensorError, safe_open

    try:
        with safe_open(path, framework="pt", device="cpu") as handle:
            _check_tensor_names(set(handle.keys()), expected, path)
            for name, shape in expected.items():
                _check_shape(name, tuple(handle.get_slice(name).get_shape()), shape, path)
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
    if _has_record(model_dir):
        raise FixtureError(f"{model_dir}: a diagnostic fixture cannot be used for acceptance")
    _check_bool(verify_weights, "verify_weights")
    spec = DiagnosticTopologySpec.from_manifest(manifest_path)
    if _positive_int(required_layers, "required_layers") != spec.num_hidden_layers:
        raise FixtureError(f"Manifest num_hidden_layers differs from required {required_layers}")
    config = _read_json(model_dir / "config.json")
    spec.verify_source_config(config)
    expected = _expected_shapes(
        config,
        spec.layer_types,
        include_visual=True,
        mtp_layers=spec.config_fingerprint["mtp_num_hidden_layers"],
    )

    snapshot = spec.weight_snapshot
    pinned = _pinned_shards(snapshot) if verify_weights and "shards" in snapshot else None
    index = model_dir / "model.safetensors.index.json"
    weights = model_dir / _WEIGHTS
    if index.exists() or index.is_symlink():
        if snapshot and sha256_file(index) != _digest(snapshot.get("index_sha256"), "index_sha256"):
            raise FixtureError(f"{index}: index sha256 differs from the manifest")
        weight_map = _object(_read_json(index).get("weight_map"), "index weight_map")
        _check_tensor_names(set(weight_map), expected, index)
        shards: dict[str, dict[str, Shape]] = defaultdict(dict)
        for name, filename in weight_map.items():
            shards[_file_name(filename)][name] = expected[name]
        for filename, tensors in shards.items():
            _verify_header(model_dir / filename, tensors)
        if pinned is not None:
            if shards.keys() != pinned.keys():
                raise FixtureError(f"{index}: shard inventory differs from the manifest")
            for filename, digest in pinned.items():
                _check_shard_digest(model_dir / filename, digest)
        if not weights.exists() and not weights.is_symlink():
            return
    _verify_header(weights, expected)
    if pinned is not None:
        if pinned.keys() != {_WEIGHTS}:
            raise FixtureError(f"{weights}: single-file weights differ from the sharded manifest")
        _check_shard_digest(weights, pinned[_WEIGHTS])


def _pinned_shards(snapshot: Mapping[str, Any]) -> dict[str, str]:
    pinned_shards = snapshot.get("shards")
    if not isinstance(pinned_shards, list):
        raise FixtureError("weight_snapshot.shards must be a list")
    pinned = {}
    for entry in pinned_shards:
        shard = _object(entry, "weight_snapshot.shards entry")
        filename = _file_name(shard.get("filename"))
        if filename in pinned:
            raise FixtureError(f"{filename}: duplicate manifest shard")
        pinned[filename] = _digest(shard.get("sha256"), filename)
    return pinned


def _check_shard_digest(path: Path, expected: str) -> str:
    actual = sha256_file(path)
    if actual != expected:
        raise FixtureError(f"{path}: shard sha256 differs from the manifest (got {actual})")
    return actual


def _select_shards(
    root: Path,
    snapshot: Mapping[str, Any],
    expected: Mapping[str, Shape],
    verify_source_sha256: bool,
) -> tuple[dict[str, list[str]], dict[str, str | None]]:
    index = root / _file_name(snapshot.get("index_file"))
    expected_index = _digest(snapshot.get("index_sha256"), "index_sha256")
    if verify_source_sha256 and sha256_file(index) != expected_index:
        raise FixtureError(f"{index}: index sha256 differs from the manifest")
    weight_map = _object(_read_json(index).get("weight_map"), "index weight_map")
    by_shard = defaultdict(list)
    missing = sorted(expected.keys() - weight_map.keys())
    if missing:
        raise FixtureError(f"{index}: missing slice tensors: {missing[:5]}")
    for name in sorted(expected):
        by_shard[_file_name(weight_map[name])].append(name)

    pinned = _pinned_shards(snapshot)
    source: dict[str, str | None] = {}
    for filename in sorted(by_shard):
        if filename not in pinned:
            raise FixtureError(f"{filename}: missing from the manifest")
        source[filename] = (
            _check_shard_digest(root / filename, pinned[filename]) if verify_source_sha256 else None
        )
    return by_shard, source


def _check_destination(out: Path) -> None:
    if out.is_symlink() or (out.exists() and (not out.is_dir() or any(out.iterdir()))):
        raise FixtureError(f"{out}: checkpoint destination must be absent or empty")


def _copy_extras(
    root: Path, stage: Path, pins: Mapping[str, Any], *, strict_tokenizer: bool
) -> tuple[dict[str, str], dict[str, dict[str, str | None]]]:
    pinned = {_file_name(name): _digest(value, name) for name, value in pins.items()}
    copied_files = {}
    mismatches: dict[str, dict[str, str | None]] = {}
    for name in sorted(set(EXTRA_FILES) | pinned.keys()):
        source = root / name
        if not source.is_file():
            if name in pinned:
                if strict_tokenizer:
                    raise FixtureError(f"{source}: missing pinned tokenizer file")
                mismatches[name] = {"expected": pinned[name], "actual": None, "status": "missing"}
            continue
        target = stage / name
        shutil.copyfile(source, target)
        actual = sha256_file(target)
        copied_files[name] = actual
        if name in pinned and actual != pinned[name]:
            mismatches[name] = {"expected": pinned[name], "actual": actual, "status": "mismatch"}
    if strict_tokenizer and mismatches:
        raise FixtureError(f"Tokenizer sha256 differs from the manifest: {mismatches}")
    return copied_files, mismatches


@dataclass(frozen=True)
class FixtureRecord:
    fixture: str
    source: str
    model_id: str
    revision: str
    manifest_id: str
    layers: int
    layer_types: tuple[str, ...]
    include_visual: bool
    diagnostic_only: bool
    full_model_acceptance_eligible: bool
    source_shards: dict[str, str | None]
    tensors: int
    tensor_names_sha256: str
    model_safetensors_sha256: str
    config_sha256: str
    config_changes: dict[str, Any]
    dropped: str
    copied_files: dict[str, str]
    tokenizer_mismatches: dict[str, dict[str, str | None]]
    config_fingerprint: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {**asdict(self), "layer_types": list(self.layer_types)}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> FixtureRecord:
        layers = _positive_int(data.get("layers"), "layers")
        kinds = data.get("layer_types")
        if (
            not isinstance(kinds, list)
            or len(kinds) != layers
            or any(kind != DIAGNOSTIC_LAYER_TYPES[i % 4] for i, kind in enumerate(kinds))
        ):
            raise FixtureError("Invalid layer_types in fixture record")
        include_visual = data.get("include_visual")
        if type(include_visual) is not bool:
            raise FixtureError("include_visual must be a boolean")
        _check_fields(
            data,
            {"source": SOURCE, "diagnostic_only": True, "full_model_acceptance_eligible": False},
            "fixture record",
        )
        changes = _object(data.get("config_changes"), "config_changes")
        _check_fields(changes, _config_changes(layers), "fixture config_changes")
        source_shards = _object(data.get("source_shards"), "source_shards")
        if not source_shards:
            raise FixtureError("Empty source_shards in fixture record")
        for name, digest in source_shards.items():
            _file_name(name)
            if digest is not None:
                _digest(digest, name)
        copied_files = _object(data.get("copied_files"), "copied_files")
        for name, digest in copied_files.items():
            _digest(digest, _file_name(name))
        mismatches = _object(data.get("tokenizer_mismatches"), "tokenizer_mismatches")
        for name, mismatch in mismatches.items():
            entry = _object(mismatch, _file_name(name))
            expected = _digest(entry.get("expected"), name)
            status = entry.get("status", "mismatch")
            if status == "missing" and "actual" in entry and entry["actual"] is None:
                if name not in copied_files:
                    continue
            elif status == "mismatch":
                actual = _digest(entry.get("actual"), name)
                if actual != expected and actual == copied_files.get(name):
                    continue
            raise FixtureError(f"Inconsistent tokenizer mismatch for {name}")
        return cls(
            fixture=_nonempty_text(data.get("fixture"), "fixture"),
            source=SOURCE,
            model_id=_nonempty_text(data.get("model_id"), "model_id"),
            revision=_nonempty_text(data.get("revision"), "revision"),
            manifest_id=_nonempty_text(data.get("manifest_id"), "manifest_id"),
            layers=layers,
            layer_types=tuple(kinds),
            include_visual=include_visual,
            diagnostic_only=True,
            full_model_acceptance_eligible=False,
            source_shards=source_shards,
            tensors=_positive_int(data.get("tensors"), "tensors"),
            tensor_names_sha256=_digest(data.get("tensor_names_sha256"), "tensor_names_sha256"),
            model_safetensors_sha256=_digest(
                data.get("model_safetensors_sha256"), "model_safetensors_sha256"
            ),
            config_sha256=_digest(data.get("config_sha256"), "config_sha256"),
            config_changes=changes,
            dropped=_nonempty_text(data.get("dropped"), "dropped"),
            copied_files=copied_files,
            tokenizer_mismatches=mismatches,
            config_fingerprint=_object(data.get("config_fingerprint"), "config_fingerprint"),
        )

    def topology(self) -> DiagnosticTopologySpec:
        official = DiagnosticTopologySpec.from_manifest()
        if self.manifest_id == official.manifest_id or self.model_id == official.model_id:
            _check_fields(
                self.to_dict(),
                {
                    "model_id": official.model_id,
                    "manifest_id": official.manifest_id,
                    "revision": official.revision,
                },
                "official fixture identity",
            )
            _check_fields(
                self.config_fingerprint, official.config_fingerprint, "fixture fingerprint"
            )
            return replace(official, config_fingerprint=self.config_fingerprint)
        if self.include_visual and not self.config_fingerprint.get("vision_config"):
            raise FixtureError("Visual fixture requires a vision_config fingerprint")
        return DiagnosticTopologySpec(
            manifest_id=self.manifest_id,
            model_id=self.model_id,
            revision=self.revision,
            config_fingerprint=self.config_fingerprint,
            weight_snapshot={},
            tokenizer_snapshot={},
            synthetic_scaled=True,
        )


def build(
    shards: Path | str,
    out: Path | str,
    manifest: Path | str = DEFAULT_MANIFEST_PATH,
    layers: int = 4,
    *,
    include_visual: bool = True,
    verify_source_sha256: bool = True,
    strict_tokenizer: bool = False,
) -> dict[str, Any]:
    """Copy the selected tensors unchanged and publish a complete fixture directory."""
    from safetensors import SafetensorError, safe_open
    from safetensors.torch import save_file

    _check_bool(include_visual, "include_visual")
    _check_bool(strict_tokenizer, "strict_tokenizer")
    _check_bool(verify_source_sha256, "verify_source_sha256")
    root, out = Path(shards), Path(out)
    _check_destination(out)
    spec = DiagnosticTopologySpec.from_manifest(manifest)
    config = spec.slice_config(_read_json(root / "config.json"), layers=layers)
    layer_types = spec.layer_types[:layers]
    expected = _expected_shapes(config, layer_types, include_visual=include_visual)
    config_fingerprint = dict(spec.config_fingerprint)
    if include_visual:
        config_fingerprint["vision_config"] = config["vision_config"]
    by_shard, source = _select_shards(root, spec.weight_snapshot, expected, verify_source_sha256)
    tokenizer_pins = _object(spec.tokenizer_snapshot.get("files", {}), "tokenizer_snapshot.files")
    try:
        out.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=".qwen-fixture-", dir=out.parent) as temp:
            stage = Path(temp)
            copied, mismatches = _copy_extras(
                root, stage, tokenizer_pins, strict_tokenizer=strict_tokenizer
            )
            tensors = {}
            for filename, names in by_shard.items():
                path = root / filename
                with safe_open(path, framework="pt", device="cpu") as handle:
                    available = set(handle.keys())
                    for name in names:
                        if name not in available:
                            raise FixtureError(
                                f"{filename}: index references missing tensor {name}"
                            )
                        _check_shape(
                            name, tuple(handle.get_slice(name).get_shape()), expected[name], path
                        )
                        tensors[name] = handle.get_tensor(name)
            save_file(tensors, stage / _WEIGHTS, metadata={"format": "pt"})
            _write_json(stage / "config.json", config)
            record = FixtureRecord(
                fixture=f"qwen3_6_35b_a3b_first{layers}_layers",
                source=SOURCE,
                model_id=spec.model_id,
                revision=spec.revision,
                manifest_id=spec.manifest_id,
                layers=layers,
                layer_types=layer_types,
                include_visual=include_visual,
                diagnostic_only=True,
                full_model_acceptance_eligible=False,
                source_shards=source,
                tensors=len(tensors),
                tensor_names_sha256=_tensor_names_sha256(list(tensors)),
                model_safetensors_sha256=sha256_file(stage / _WEIGHTS),
                config_sha256=sha256_file(stage / "config.json"),
                config_changes=_config_changes(layers),
                dropped=(
                    "MTP tensors (vision tower kept, unused by text requests)"
                    if include_visual
                    else "MTP and vision tensors"
                ),
                copied_files=copied,
                tokenizer_mismatches=mismatches,
                config_fingerprint=config_fingerprint,
            ).to_dict()
            _write_json(stage / RECORD, record)
            stage.rename(out)
    except (OSError, SafetensorError) as error:
        raise FixtureError(f"Cannot build fixture at {out}: {error}") from error
    return record


def _config_changes(layers: int) -> dict[str, Any]:
    return {
        "text_config.num_hidden_layers": layers,
        "text_config.layer_types": f"first {layers}",
        "text_config.mtp_num_hidden_layers": 0,
    }


def load(model_dir: Path | str, *, verify_weights: bool = False) -> dict[str, Any]:
    """Validate a recorded slice and return its diagnostic status."""
    _check_bool(verify_weights, "verify_weights")
    model_dir = Path(model_dir)
    if not _has_record(model_dir):
        raise FixtureError(f"{model_dir}: no {RECORD}; not a recorded fixture")
    record = FixtureRecord.from_dict(_read_json(model_dir / RECORD))
    config_path = model_dir / "config.json"
    if sha256_file(config_path) != record.config_sha256:
        raise FixtureError(f"{config_path}: config.json sha256 differs from {RECORD}")
    config = _read_json(config_path)
    record.topology().verify_sliced_config(config, record.layers)

    weights = model_dir / _WEIGHTS
    expected = _expected_shapes(config, record.layer_types, include_visual=record.include_visual)
    _verify_header(weights, expected)
    if len(expected) != record.tensors:
        raise FixtureError(f"{weights}: tensor count differs from {RECORD}")
    if _tensor_names_sha256(list(expected)) != record.tensor_names_sha256:
        raise FixtureError(f"{weights}: tensor_names_sha256 differs from {RECORD}")
    if verify_weights and sha256_file(weights) != record.model_safetensors_sha256:
        raise FixtureError(f"{weights}: model.safetensors sha256 differs from {RECORD}")
    return {
        **record.to_dict(),
        "diagnostic_topology": record.layer_types == DIAGNOSTIC_LAYER_TYPES,
        "weights_verified": verify_weights,
    }


def describe(model_dir: Path | str, *, verify_weights: bool = False) -> dict[str, Any] | None:
    """Return the description of a recorded fixture, or None for an unrecorded directory."""
    return load(model_dir, verify_weights=verify_weights) if _has_record(Path(model_dir)) else None


def _run_isolated(
    model_dir: Path, backend: str, device: str, include_visual: bool
) -> dict[str, Any]:
    try:
        timeout = int(os.environ.get(_FORWARD_TIMEOUT_ENV, "900"))
    except ValueError as error:
        raise FixtureError(f"{_FORWARD_TIMEOUT_ENV} must be a positive integer") from error
    if timeout <= 0:
        raise FixtureError(f"{_FORWARD_TIMEOUT_ENV} must be a positive integer")

    command = [
        sys.executable,
        "-m",
        _FORWARD_MODULE,
        str(model_dir),
        backend,
        device,
        str(int(include_visual)),
    ]
    env = os.environ.copy()
    if device == "cpu":
        env.update(CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1")
    with TemporaryFile() as output, TemporaryFile() as logs:
        with subprocess.Popen(
            command,
            cwd=DEFAULT_MANIFEST_PATH.parents[2],
            env=env,
            stdout=output,
            stderr=logs,
            start_new_session=True,
        ) as child:
            try:
                status = child.wait(timeout=timeout)
            except subprocess.TimeoutExpired as error:
                raise FixtureError(f"{backend} diagnostic timed out after {timeout}s") from error
            finally:
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(child.pid, signal.SIGKILL)
        if status:
            logs.seek(max(0, logs.tell() - 12000))
            stderr = logs.read(12000).decode(errors="replace")
            raise FixtureError(f"{backend} diagnostic exited with status {status}\n{stderr}")
        output.seek(0)
        try:
            return _object(json.load(output), f"{backend} diagnostic result")
        except ValueError as error:
            raise FixtureError(f"{backend} diagnostic did not return JSON") from error


def run_forward_diagnostic(
    model_dir: Path | str,
    *,
    backend: str = "transformers",
    device: str = "cuda",
    verify_weights: bool = True,
) -> dict[str, Any]:
    """Run a short token-only forward through a recorded four-layer checkpoint."""
    model_dir = Path(model_dir).resolve()
    record = load(model_dir, verify_weights=verify_weights)
    if not record["diagnostic_topology"]:
        raise FixtureError("Forward diagnostic requires the four-layer hybrid topology")
    if backend not in {"transformers", "sglang"}:
        raise FixtureError(f"Unknown diagnostic backend: {backend}")
    return {
        "fixture": record,
        **_run_isolated(model_dir, backend, device, record["include_visual"]),
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    slice_cmd = commands.add_parser("slice", help="Build a fixture from pinned source shards")
    slice_cmd.add_argument("--shards", type=Path, required=True)
    slice_cmd.add_argument("--out", type=Path, required=True)
    slice_cmd.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST_PATH)
    slice_cmd.add_argument("--layers", type=int, default=4)
    slice_cmd.add_argument("--include-visual", action=argparse.BooleanOptionalAction, default=True)
    slice_cmd.add_argument("--skip-source-sha256", action="store_true")
    slice_cmd.add_argument("--strict-tokenizer", action="store_true")
    verify_cmd = commands.add_parser("verify", help="Validate a fixture and print its record")
    verify_cmd.add_argument("model_dir", type=Path)
    verify_cmd.add_argument("--verify-weights", action="store_true")
    smoke_cmd = commands.add_parser("smoke", help="Run the hybrid forward diagnostic")
    smoke_cmd.add_argument("model_dir", type=Path)
    smoke_cmd.add_argument("--backend", choices=("transformers", "sglang"), default="transformers")
    smoke_cmd.add_argument("--device", default="cuda")
    smoke_cmd.add_argument("--skip-weight-verification", action="store_true")

    args = parser.parse_args(argv)
    try:
        if args.command == "slice":
            result = build(
                args.shards,
                args.out,
                args.manifest,
                args.layers,
                include_visual=args.include_visual,
                verify_source_sha256=not args.skip_source_sha256,
                strict_tokenizer=args.strict_tokenizer,
            )
        elif args.command == "verify":
            result = load(args.model_dir, verify_weights=args.verify_weights)
        else:
            result = run_forward_diagnostic(
                args.model_dir,
                backend=args.backend,
                device=args.device,
                verify_weights=not args.skip_weight_verification,
            )
    except FixtureError as error:
        print(str(error), file=sys.stderr)
        return 1
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
