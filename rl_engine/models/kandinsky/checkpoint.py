# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Pinned checkpoint identity and CPU verification gate."""

from __future__ import annotations

import copy
import hashlib
import json
import struct
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from types import MappingProxyType
from typing import Any, Mapping

MANIFEST_SCHEMA_VERSION = "kandinsky6-checkpoint-manifest-v1"
_HEX_DIGITS = frozenset("0123456789abcdef")


class CheckpointIdentityError(ValueError):
    """Raised when a checkpoint manifest or artifact fails identity checks."""


@dataclass(frozen=True)
class CheckpointProfile:
    """Declarative identity constraints for one pinned checkpoint profile."""

    profile: str
    repo_id: str
    revision: str
    component_roles: Mapping[str, str]
    config_contract: Mapping[str, Mapping[str, Any]] = field(
        default_factory=lambda: MappingProxyType({})
    )
    manifest_fingerprint: str | None = None

    def __post_init__(self) -> None:
        for name in ("profile", "repo_id", "revision"):
            value = getattr(self, name)
            _require(
                isinstance(value, str) and bool(value),
                f"profile {name} must be a non-empty string",
            )
        if self.manifest_fingerprint is not None:
            _require(
                _is_sha256(self.manifest_fingerprint),
                "profile manifest_fingerprint must be a lowercase sha256",
            )
        _require(
            isinstance(self.component_roles, Mapping) and bool(self.component_roles),
            "profile component_roles must be a non-empty mapping",
        )
        for component, role in self.component_roles.items():
            _require(
                isinstance(component, str) and bool(component),
                "profile component_roles keys must be non-empty strings",
            )
            _require(
                isinstance(role, str) and bool(role),
                f"profile role for {component!r} must be a non-empty string",
            )
        roles = list(self.component_roles.values())
        _require(len(set(roles)) == len(roles), "profile component_roles must be unique")
        _require(
            isinstance(self.config_contract, Mapping),
            "profile config_contract must be a mapping",
        )
        for component, contract in self.config_contract.items():
            _require(
                component in self.component_roles,
                f"profile config_contract component {component!r} is unknown",
            )
            _require(
                isinstance(contract, Mapping),
                f"profile config_contract[{component!r}] must be a mapping",
            )
        object.__setattr__(
            self,
            "component_roles",
            MappingProxyType(dict(self.component_roles)),
        )
        object.__setattr__(
            self,
            "config_contract",
            MappingProxyType(
                {
                    component: copy.deepcopy(dict(contract))
                    for component, contract in self.config_contract.items()
                }
            ),
        )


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

    def validate(self, *, profile: CheckpointProfile | None = None) -> None:
        _require(
            self.schema_version == MANIFEST_SCHEMA_VERSION,
            f"unsupported manifest schema_version {self.schema_version!r}, "
            f"expected {MANIFEST_SCHEMA_VERSION!r}",
        )
        for name in ("profile", "repo_id", "revision"):
            value = getattr(self, name)
            _require(
                isinstance(value, str) and bool(value),
                f"manifest {name} must be a non-empty string",
            )
        _require(
            isinstance(self.components, Mapping) and bool(self.components),
            "manifest components must be a non-empty mapping",
        )
        for name, component in self.components.items():
            _require(
                isinstance(component, PinnedComponent),
                f"component {name!r} has invalid type",
            )
            _require(component.name == name, f"component key {name!r} != {component.name!r}")
            component.validate()
        if profile is not None:
            _require(
                isinstance(profile, CheckpointProfile),
                "profile must be a CheckpointProfile",
            )
            self._validate_profile(profile)
        roles = [component.role for component in self.components.values()]
        _require(
            len(set(roles)) == len(roles),
            f"component roles must be unique, got {sorted(roles)}",
        )

    def _validate_profile(self, profile: CheckpointProfile) -> None:
        _require(
            self.profile == profile.profile,
            f"unsupported checkpoint profile {self.profile!r}, expected {profile.profile!r}",
        )
        _require(
            self.revision == profile.revision,
            f"changed checkpoint revision {self.revision!r}, expected {profile.revision!r}",
        )
        _require(
            self.repo_id == profile.repo_id,
            f"changed checkpoint repo_id {self.repo_id!r}, expected {profile.repo_id!r}",
        )
        expected_components = set(profile.component_roles)
        keys = set(self.components)
        missing = sorted(expected_components - keys)
        if missing:
            raise CheckpointIdentityError(f"missing required component(s): {', '.join(missing)}")
        extra = sorted(keys - expected_components)
        if extra:
            raise CheckpointIdentityError(f"unexpected component(s): {', '.join(extra)}")
        for name, expected_role in profile.component_roles.items():
            actual_role = self.components[name].role
            _require(
                actual_role == expected_role,
                f"component {name!r} role changed: expected {expected_role!r}, "
                f"got {actual_role!r}",
            )
        for name, contract in profile.config_contract.items():
            _check_config_subset(
                contract,
                self.components[name].config_expect,
                context=name,
            )
        if profile.manifest_fingerprint is not None:
            actual_fingerprint = self.fingerprint()
            _require(
                actual_fingerprint == profile.manifest_fingerprint,
                f"checkpoint manifest fingerprint changed: expected "
                f"{profile.manifest_fingerprint}, got {actual_fingerprint}",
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
    def from_dict(
        cls,
        data: Mapping[str, Any],
        *,
        validate: bool = True,
        profile: CheckpointProfile | None = None,
    ) -> "CheckpointManifest":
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
            manifest.validate(profile=profile)
        return manifest

    @classmethod
    def from_json_text(
        cls,
        text: str,
        *,
        validate: bool = True,
        profile: CheckpointProfile | None = None,
    ) -> "CheckpointManifest":
        try:
            data = json.loads(text)
        except json.JSONDecodeError as exc:
            raise CheckpointIdentityError(f"invalid manifest JSON: {exc}") from exc
        return cls.from_dict(data, validate=validate, profile=profile)

    @classmethod
    def from_json_file(
        cls,
        path: str | Path,
        *,
        validate: bool = True,
        profile: CheckpointProfile | None = None,
    ) -> "CheckpointManifest":
        manifest_path = Path(path)
        try:
            text = manifest_path.read_text(encoding="utf-8")
        except OSError as exc:
            raise CheckpointIdentityError(f"cannot read manifest {manifest_path}: {exc}") from exc
        return cls.from_json_text(text, validate=validate, profile=profile)


def load_manifest(
    path: str | Path,
    *,
    profile: CheckpointProfile | None = None,
) -> CheckpointManifest:
    """Load and validate a fresh checkpoint manifest."""
    return CheckpointManifest.from_json_file(path, profile=profile)


def load_lite_manifest(path: str | Path | None = None) -> CheckpointManifest:
    """Load and validate a fresh copy of the pinned Lite manifest."""
    from rl_engine.models.kandinsky.profiles import LITE_MANIFEST_PATH, LITE_PROFILE_SPEC

    manifest_path = LITE_MANIFEST_PATH if path is None else Path(path)
    return load_manifest(manifest_path, profile=LITE_PROFILE_SPEC)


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
    profile: CheckpointProfile | None = None,
    verify_tensors: bool = True,
    verify_configs: bool = True,
) -> CheckpointManifest:
    """Verify all pinned components of a local checkpoint directory.

    When ``manifest`` is supplied, ``profile`` is required so identity checks
    cannot be bypassed; omitting both uses the pinned Lite manifest.
    """
    if manifest is None:
        if profile is not None:
            raise CheckpointIdentityError(
                "verify_checkpoint requires a manifest when a profile is supplied"
            )
        manifest = load_lite_manifest()
    else:
        if profile is None:
            raise CheckpointIdentityError(
                "verify_checkpoint requires a profile when a manifest is supplied"
            )
        manifest.validate(profile=profile)
    root_path = Path(root)
    for name in sorted(manifest.components):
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
