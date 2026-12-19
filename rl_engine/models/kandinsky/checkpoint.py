# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Pinned Kandinsky 6.0 Lite checkpoint identity and CPU verification gate."""

from __future__ import annotations

import copy
import hashlib
import json
import struct
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path, PurePosixPath
from types import MappingProxyType
from typing import Any, Mapping

MANIFEST_SCHEMA_VERSION = "kandinsky6-checkpoint-manifest-v1"
LITE_PROFILE = "kandinsky-6.0-lite-5s"
LITE_REPO_ID = "kandinskylab/Kandinsky-6.0-Lite-5s-Diffusers"
LITE_REVISION = "8ec017692475fd8e7908d8e75442bba0737649af"

VIDEO_VAE_SCALING_FACTOR = 0.476986
AUDIO_VAE_SCALING_FACTOR = 0.5302
AUDIO_SAMPLE_RATE = 44100
AUDIO_DOWNSAMPLE_FACTOR = 1024
SCHEDULER_SHIFT = 5.0
SCHEDULER_NUM_TRAIN_TIMESTEPS = 1000
TRANSFORMER_PATCH_SIZE = (1, 2, 2)
AUDIO_FREQS_SCALING = 0.144

REQUIRED_COMPONENTS = (
    "pipeline",
    "transformer",
    "text_encoder",
    "tokenizer",
    "text_encoder_2",
    "tokenizer_2",
    "vae",
    "audio_vae",
    "vocoder",
    "scheduler",
)
_REQUIRED_COMPONENT_SET = frozenset(REQUIRED_COMPONENTS)
_REQUIRED_ROLE_BY_COMPONENT = {
    "pipeline": "pipeline",
    "transformer": "dit",
    "text_encoder": "qwen_text_encoder",
    "tokenizer": "qwen_tokenizer",
    "text_encoder_2": "clip_text_encoder",
    "tokenizer_2": "clip_tokenizer",
    "vae": "video_vae",
    "audio_vae": "audio_vae",
    "vocoder": "vocoder",
    "scheduler": "scheduler",
}
_HEX_DIGITS = frozenset("0123456789abcdef")
_DEFAULT_MANIFEST_PATH = Path(__file__).with_name("pinned_lite_5s.json")


class CheckpointIdentityError(ValueError):
    """Raised when a checkpoint manifest or artifact fails identity checks."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise CheckpointIdentityError(message)


def _is_sha256(value: Any) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in _HEX_DIGITS for character in value)
    )


def _validate_relative_path(value: Any, *, context: str) -> str:
    _require(isinstance(value, str) and bool(value), f"{context} must be a non-empty path")
    path = PurePosixPath(value)
    _require(not path.is_absolute(), f"{context} must be relative, got {value!r}")
    _require(".." not in path.parts, f"{context} must not contain '..': {value!r}")
    _require(path.parts != (".",), f"{context} must name a file: {value!r}")
    return value


def _check_field_names(
    mapping: Mapping[str, Any],
    *,
    required: tuple[str, ...],
    optional: tuple[str, ...] = (),
    context: str,
) -> None:
    missing = sorted(set(required) - set(mapping))
    if missing:
        raise CheckpointIdentityError(f"{context} missing field(s): {', '.join(missing)}")
    allowed = set(required) | set(optional)
    extra = sorted(set(mapping) - allowed)
    if extra:
        raise CheckpointIdentityError(f"{context} has unknown field(s): {', '.join(extra)}")


@dataclass(frozen=True)
class PinnedFile:
    """One pinned checkpoint file with its SHA-256 and optional tensor inventory."""

    path: str
    sha256: str
    size_bytes: int
    tensors: Mapping[str, tuple[str, tuple[int, ...]]] = field(
        default_factory=lambda: MappingProxyType({})
    )

    def validate(self) -> None:
        _validate_relative_path(self.path, context="file path")
        _require(_is_sha256(self.sha256), f"{self.path}: invalid sha256 {self.sha256!r}")
        _require(
            isinstance(self.size_bytes, int)
            and not isinstance(self.size_bytes, bool)
            and self.size_bytes >= 0,
            f"{self.path}: size_bytes must be a non-negative integer",
        )
        if self.path.endswith(".safetensors"):
            _require(bool(self.tensors), f"{self.path}: safetensors entry needs tensor inventory")
        else:
            _require(
                not self.tensors, f"{self.path}: tensor inventory is only valid for safetensors"
            )
        for name, value in self.tensors.items():
            _require(isinstance(name, str) and bool(name), f"{self.path}: invalid tensor name")
            _require(
                isinstance(value, tuple) and len(value) == 2,
                f"{self.path}: tensor {name!r} must be (dtype, shape)",
            )
            dtype, shape = value
            _require(
                isinstance(dtype, str) and bool(dtype),
                f"{self.path}: tensor {name!r} dtype must be a non-empty string",
            )
            _require(
                isinstance(shape, tuple)
                and all(
                    isinstance(dim, int) and not isinstance(dim, bool) and dim >= 0 for dim in shape
                ),
                f"{self.path}: tensor {name!r} shape must contain non-negative integers",
            )

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "sha256": self.sha256,
            "size_bytes": self.size_bytes,
        }
        if self.tensors:
            payload["tensors"] = {
                name: [dtype, list(shape)] for name, (dtype, shape) in sorted(self.tensors.items())
            }
        return payload

    @classmethod
    def from_dict(cls, path: str, data: Mapping[str, Any]) -> "PinnedFile":
        _require(isinstance(data, Mapping), f"file {path!r} entry must be a mapping")
        _check_field_names(
            data,
            required=("sha256", "size_bytes"),
            optional=("tensors",),
            context=f"file {path!r}",
        )
        raw_tensors = data.get("tensors", {})
        _require(isinstance(raw_tensors, Mapping), f"file {path!r}: tensors must be a mapping")
        tensors: dict[str, tuple[str, tuple[int, ...]]] = {}
        for name, value in raw_tensors.items():
            _require(
                isinstance(value, (list, tuple)) and len(value) == 2,
                f"file {path!r}: tensor {name!r} must be [dtype, shape]",
            )
            dtype, shape = value
            _require(
                isinstance(shape, (list, tuple)), f"file {path!r}: tensor {name!r} invalid shape"
            )
            tensors[str(name)] = (dtype, tuple(shape))
        file_entry = cls(
            path=path,
            sha256=data["sha256"],
            size_bytes=data["size_bytes"],
            tensors=MappingProxyType(tensors),
        )
        file_entry.validate()
        return file_entry


@dataclass(frozen=True)
class PinnedComponent:
    """One checkpoint component pinned by role, config expectations and files."""

    name: str
    role: str
    kind: str
    config_file: str
    config_expect: Mapping[str, Any]
    scaling_factor: float | None
    files: Mapping[str, PinnedFile]

    def validate(self) -> None:
        _require(isinstance(self.name, str) and bool(self.name), "component name must be set")
        _require(isinstance(self.role, str) and bool(self.role), f"{self.name}: role must be set")
        _require(isinstance(self.kind, str) and bool(self.kind), f"{self.name}: kind must be set")
        _require(
            isinstance(self.config_expect, Mapping), f"{self.name}: config_expect must be a mapping"
        )
        _require(bool(self.files), f"{self.name}: component has no pinned files")
        _validate_relative_path(self.config_file, context=f"{self.name} config_file")
        _require(
            self.config_file in self.files,
            f"{self.name}: config_file {self.config_file!r} is not in pinned files",
        )
        for path, pinned in self.files.items():
            _require(isinstance(pinned, PinnedFile), f"{self.name}: invalid entry for {path!r}")
            _require(path == pinned.path, f"{self.name}: file key {path!r} does not match path")
            pinned.validate()
        expected_scaling = self.config_expect.get("scaling_factor")
        if self.scaling_factor is None:
            _require(
                expected_scaling is None,
                f"{self.name}: scaling_factor missing from component metadata",
            )
        else:
            _require(
                isinstance(self.scaling_factor, (int, float))
                and not isinstance(self.scaling_factor, bool),
                f"{self.name}: scaling_factor must be numeric",
            )
            _require(
                expected_scaling == self.scaling_factor,
                f"{self.name}: config scaling_factor {expected_scaling!r} "
                f"!= {self.scaling_factor!r}",
            )

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "role": self.role,
            "kind": self.kind,
            "config_file": self.config_file,
            "config_expect": copy.deepcopy(self.config_expect),
            "files": {path: pinned.to_dict() for path, pinned in sorted(self.files.items())},
        }
        if self.scaling_factor is not None:
            payload["scaling_factor"] = self.scaling_factor
        return payload

    @classmethod
    def from_dict(cls, name: str, data: Mapping[str, Any]) -> "PinnedComponent":
        _require(isinstance(data, Mapping), f"component {name!r} must be a mapping")
        _check_field_names(
            data,
            required=("role", "kind", "config_file", "config_expect", "files"),
            optional=("scaling_factor",),
            context=f"component {name!r}",
        )
        _require(
            isinstance(data["config_expect"], Mapping), f"{name}: config_expect must be a mapping"
        )
        raw_files = data["files"]
        _require(isinstance(raw_files, Mapping), f"{name}: files must be a mapping")
        files = {
            str(path): PinnedFile.from_dict(str(path), entry) for path, entry in raw_files.items()
        }
        component = cls(
            name=name,
            role=data["role"],
            kind=data["kind"],
            config_file=data["config_file"],
            config_expect=copy.deepcopy(data["config_expect"]),
            scaling_factor=data.get("scaling_factor"),
            files=MappingProxyType(files),
        )
        component.validate()
        return component


@dataclass(frozen=True)
class CheckpointManifest:
    """Validated pinned identity for one Kandinsky checkpoint profile."""

    schema_version: str
    profile: str
    repo_id: str
    revision: str
    components: Mapping[str, PinnedComponent]

    def validate(self) -> None:
        _require(
            self.schema_version == MANIFEST_SCHEMA_VERSION,
            f"unsupported manifest schema_version {self.schema_version!r}, "
            f"expected {MANIFEST_SCHEMA_VERSION!r}",
        )
        _require(
            self.profile == LITE_PROFILE,
            f"unsupported checkpoint profile {self.profile!r}, expected {LITE_PROFILE!r}",
        )
        _require(
            self.revision == LITE_REVISION,
            f"changed checkpoint revision {self.revision!r}, expected {LITE_REVISION!r}",
        )
        _require(
            self.repo_id == LITE_REPO_ID,
            f"changed checkpoint repo_id {self.repo_id!r}, expected {LITE_REPO_ID!r}",
        )
        keys = set(self.components)
        missing = sorted(_REQUIRED_COMPONENT_SET - keys)
        if missing:
            raise CheckpointIdentityError(f"missing required component(s): {', '.join(missing)}")
        extra = sorted(keys - _REQUIRED_COMPONENT_SET)
        if extra:
            raise CheckpointIdentityError(f"unexpected component(s): {', '.join(extra)}")
        for name, component in self.components.items():
            _require(
                isinstance(component, PinnedComponent),
                f"component {name!r} has invalid type",
            )
            _require(component.name == name, f"component key {name!r} != {component.name!r}")
            component.validate()
            expected_role = _REQUIRED_ROLE_BY_COMPONENT[name]
            _require(
                component.role == expected_role,
                f"component {name!r} role changed: expected {expected_role!r}, "
                f"got {component.role!r}",
            )

        transformer = self.components["transformer"].config_expect
        _require(
            list(transformer.get("patch_size", ())) == list(TRANSFORMER_PATCH_SIZE),
            f"transformer patch_size changed: {transformer.get('patch_size')!r}",
        )
        _require(
            transformer.get("audio_freqs_scaling") == AUDIO_FREQS_SCALING,
            f"transformer audio_freqs_scaling changed: {transformer.get('audio_freqs_scaling')!r}",
        )
        _require(
            self.components["vae"].scaling_factor == VIDEO_VAE_SCALING_FACTOR,
            f"video VAE scaling_factor changed: {self.components['vae'].scaling_factor!r}",
        )
        audio_vae = self.components["audio_vae"]
        _require(
            audio_vae.scaling_factor == AUDIO_VAE_SCALING_FACTOR,
            f"audio VAE scaling_factor changed: {audio_vae.scaling_factor!r}",
        )
        _require(
            audio_vae.config_expect.get("sample_rate") == AUDIO_SAMPLE_RATE,
            f"audio VAE sample_rate changed: {audio_vae.config_expect.get('sample_rate')!r}",
        )
        _require(
            audio_vae.config_expect.get("downsample_factor") == AUDIO_DOWNSAMPLE_FACTOR,
            "audio VAE downsample_factor changed: "
            f"{audio_vae.config_expect.get('downsample_factor')!r}",
        )
        scheduler = self.components["scheduler"].config_expect
        _require(
            scheduler.get("shift") == SCHEDULER_SHIFT,
            f"scheduler shift changed: {scheduler.get('shift')!r}",
        )
        _require(
            scheduler.get("num_train_timesteps") == SCHEDULER_NUM_TRAIN_TIMESTEPS,
            f"scheduler num_train_timesteps changed: {scheduler.get('num_train_timesteps')!r}",
        )

    def component(self, name: str) -> PinnedComponent:
        try:
            return self.components[name]
        except KeyError as exc:
            raise CheckpointIdentityError(f"missing component {name!r}") from exc

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "profile": self.profile,
            "repo_id": self.repo_id,
            "revision": self.revision,
            "components": {
                name: component.to_dict() for name, component in sorted(self.components.items())
            },
        }

    def to_json(self, *, indent: int | None = None) -> str:
        return json.dumps(self.to_dict(), indent=indent, sort_keys=True)

    def fingerprint(self) -> str:
        blob = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(blob).hexdigest()

    @classmethod
    def from_dict(cls, data: Mapping[str, Any], *, validate: bool = True) -> "CheckpointManifest":
        _require(isinstance(data, Mapping), "manifest root must be a mapping")
        _check_field_names(
            data,
            required=("schema_version", "profile", "repo_id", "revision", "components"),
            context="manifest",
        )
        _require(isinstance(data["components"], Mapping), "manifest components must be a mapping")
        components = {
            str(name): PinnedComponent.from_dict(str(name), component)
            for name, component in data["components"].items()
        }
        manifest = cls(
            schema_version=data["schema_version"],
            profile=data["profile"],
            repo_id=data["repo_id"],
            revision=data["revision"],
            components=MappingProxyType(components),
        )
        if validate:
            manifest.validate()
        return manifest

    @classmethod
    def from_json_text(cls, text: str, *, validate: bool = True) -> "CheckpointManifest":
        try:
            data = json.loads(text)
        except json.JSONDecodeError as exc:
            raise CheckpointIdentityError(f"invalid manifest JSON: {exc}") from exc
        return cls.from_dict(data, validate=validate)

    @classmethod
    def from_json_file(cls, path: str | Path, *, validate: bool = True) -> "CheckpointManifest":
        manifest_path = Path(path)
        try:
            text = manifest_path.read_text(encoding="utf-8")
        except OSError as exc:
            raise CheckpointIdentityError(f"cannot read manifest {manifest_path}: {exc}") from exc
        return cls.from_json_text(text, validate=validate)


@lru_cache(maxsize=4)
def _load_manifest_cached(path: str) -> CheckpointManifest:
    return CheckpointManifest.from_json_file(path)


def load_lite_manifest(path: str | Path | None = None) -> CheckpointManifest:
    """Load and validate the pinned Lite manifest."""
    manifest_path = _DEFAULT_MANIFEST_PATH if path is None else Path(path)
    return _load_manifest_cached(str(manifest_path.resolve()))


def file_sha256(path: str | Path, *, chunk_size: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def read_safetensors_header(path: str | Path) -> dict[str, dict[str, Any]]:
    """Read and validate the JSON header of a safetensors file."""
    file_path = Path(path)
    try:
        size_bytes = file_path.stat().st_size
        with file_path.open("rb") as handle:
            prefix = handle.read(8)
            if len(prefix) != 8:
                raise CheckpointIdentityError(f"{file_path}: truncated safetensors length prefix")
            header_length = struct.unpack("<Q", prefix)[0]
            if header_length > size_bytes - 8:
                raise CheckpointIdentityError(
                    f"{file_path}: safetensors header length {header_length} exceeds file size"
                )
            header_bytes = handle.read(header_length)
    except OSError as exc:
        raise CheckpointIdentityError(f"cannot read safetensors header {file_path}: {exc}") from exc
    try:
        header = json.loads(header_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise CheckpointIdentityError(f"{file_path}: invalid safetensors header: {exc}") from exc
    if not isinstance(header, dict):
        raise CheckpointIdentityError(f"{file_path}: safetensors header must be an object")
    header.pop("__metadata__", None)
    for name, entry in header.items():
        if not isinstance(name, str) or not name:
            raise CheckpointIdentityError(f"{file_path}: invalid tensor name {name!r}")
        if not isinstance(entry, dict) or "dtype" not in entry or "shape" not in entry:
            raise CheckpointIdentityError(f"{file_path}: malformed tensor entry {name!r}")
        dtype = entry["dtype"]
        shape = entry["shape"]
        if not isinstance(dtype, str) or not dtype:
            raise CheckpointIdentityError(f"{file_path}: tensor {name!r} has invalid dtype")
        if not isinstance(shape, list) or any(
            not isinstance(dim, int) or isinstance(dim, bool) or dim < 0 for dim in shape
        ):
            raise CheckpointIdentityError(f"{file_path}: tensor {name!r} has invalid shape")
    return header


def safetensors_tensor_inventory(path: str | Path) -> dict[str, tuple[str, tuple[int, ...]]]:
    header = read_safetensors_header(path)
    return {
        str(name): (str(entry["dtype"]), tuple(entry["shape"]))
        for name, entry in sorted(header.items())
    }


def _check_config_subset(expected: Any, actual: Any, *, context: str) -> None:
    if isinstance(expected, Mapping):
        _require(
            isinstance(actual, Mapping),
            f"{context} must be an object, got {type(actual).__name__}",
        )
        for key, value in expected.items():
            _require(key in actual, f"{context} missing key {key!r}")
            _check_config_subset(value, actual[key], context=f"{context}.{key}")
        return
    if isinstance(expected, list):
        _require(
            isinstance(actual, list) and len(actual) == len(expected),
            f"{context} changed: expected {expected!r}, got {actual!r}",
        )
        for index, (left, right) in enumerate(zip(expected, actual, strict=True)):
            _check_config_subset(left, right, context=f"{context}[{index}]")
        return
    if isinstance(expected, bool):
        _require(
            isinstance(actual, bool) and actual == expected,
            f"{context} changed: expected {expected!r}, got {actual!r}",
        )
        return
    _require(
        actual == expected and type(actual) is not bool,
        f"{context} changed: expected {expected!r}, got {actual!r}",
    )


def verify_config(component: PinnedComponent, root: str | Path) -> None:
    """Verify the pinned config keys of one component under ``root``."""
    config_path = Path(root).joinpath(*PurePosixPath(component.config_file).parts)
    if not config_path.is_file():
        raise CheckpointIdentityError(
            f"missing component {component.name!r}: missing config {component.config_file}"
        )
    try:
        actual = json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise CheckpointIdentityError(
            f"cannot read config for component {component.name!r}: {exc}"
        ) from exc
    _check_config_subset(component.config_expect, actual, context=component.name)


def verify_file(path: str | Path, pinned: PinnedFile, *, verify_tensors: bool = True) -> None:
    file_path = Path(path)
    if not file_path.is_file():
        raise CheckpointIdentityError(f"missing pinned file {pinned.path}")
    actual_size = file_path.stat().st_size
    if actual_size != pinned.size_bytes:
        raise CheckpointIdentityError(
            f"{pinned.path}: size mismatch, expected {pinned.size_bytes}, got {actual_size}"
        )
    actual_sha256 = file_sha256(file_path)
    if actual_sha256 != pinned.sha256:
        raise CheckpointIdentityError(
            f"{pinned.path}: sha256 mismatch, expected {pinned.sha256}, got {actual_sha256}"
        )
    if verify_tensors and pinned.tensors:
        inventory = safetensors_tensor_inventory(file_path)
        expected_names = set(pinned.tensors)
        actual_names = set(inventory)
        missing = sorted(expected_names - actual_names)
        if missing:
            raise CheckpointIdentityError(
                f"{pinned.path}: missing tensor(s): {', '.join(missing[:5])}"
            )
        extra = sorted(actual_names - expected_names)
        if extra:
            raise CheckpointIdentityError(
                f"{pinned.path}: unexpected tensor(s): {', '.join(extra[:5])}"
            )
        for name, (expected_dtype, expected_shape) in pinned.tensors.items():
            actual_dtype, actual_shape = inventory[name]
            if actual_dtype != expected_dtype or actual_shape != expected_shape:
                raise CheckpointIdentityError(
                    f"{pinned.path}: tensor {name!r} changed, expected "
                    f"({expected_dtype}, {expected_shape}), got ({actual_dtype}, {actual_shape})"
                )


def verify_checkpoint(
    root: str | Path,
    manifest: CheckpointManifest | None = None,
    *,
    verify_tensors: bool = True,
    verify_configs: bool = True,
) -> CheckpointManifest:
    """Verify all pinned components of a local checkpoint directory."""
    manifest = load_lite_manifest() if manifest is None else manifest
    manifest.validate()
    root_path = Path(root)
    for name in REQUIRED_COMPONENTS:
        component = manifest.components[name]
        for pinned_file in component.files.values():
            relative = PurePosixPath(pinned_file.path)
            file_path = root_path.joinpath(*relative.parts)
            if not file_path.is_file():
                raise CheckpointIdentityError(
                    f"missing component {name!r}: missing file {pinned_file.path}"
                )
            verify_file(
                file_path,
                pinned_file,
                verify_tensors=verify_tensors,
            )
        if verify_configs:
            verify_config(component, root_path)
    return manifest
