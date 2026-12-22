# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Pinned Kandinsky Lite safetensors loader with explicit key maps."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path, PurePosixPath
from types import MappingProxyType
from typing import Any, Mapping

import torch
from safetensors import safe_open

from rl_engine.models.kandinsky.checkpoint import (
    CheckpointManifest,
    CheckpointProfile,
    PinnedComponent,
    PinnedFile,
    verify_checkpoint,
)

_SAFETENSORS_DTYPE_TO_TORCH = {
    "BOOL": torch.bool,
    "U8": torch.uint8,
    "I8": torch.int8,
    "I16": torch.int16,
    "U16": getattr(torch, "uint16", None),
    "I32": torch.int32,
    "U32": getattr(torch, "uint32", None),
    "I64": torch.int64,
    "U64": getattr(torch, "uint64", None),
    "F16": torch.float16,
    "BF16": torch.bfloat16,
    "F32": torch.float32,
    "F64": torch.float64,
    "F8_E4M3": getattr(torch, "float8_e4m3fn", None),
    "F8_E5M2": getattr(torch, "float8_e5m2", None),
}


class WeightLoaderError(ValueError):
    """Raised when a pinned Lite component cannot be loaded safely."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise WeightLoaderError(message)


def _require_label(value: Any, name: str) -> str:
    _require(isinstance(value, str) and bool(value), f"{name} must be a non-empty string")
    return value


def _validate_key_map(
    key_map: Mapping[str, str],
) -> Mapping[str, str]:
    _require(isinstance(key_map, Mapping), "key_map must be a mapping")
    _require(bool(key_map), "key_map must not be empty")
    normalized: dict[str, str] = {}
    targets: dict[str, str] = {}
    for source, target in key_map.items():
        _require_label(source, "key_map source")
        _require_label(target, "key_map target")
        _require(
            target not in targets,
            f"key_map maps both {targets.get(target)!r} and {source!r} to target {target!r}",
        )
        targets[target] = source
        normalized[source] = target
    return MappingProxyType(normalized)


def _component_inventory(
    component: PinnedComponent,
) -> dict[str, tuple[str, str, tuple[int, ...]]]:
    inventory: dict[str, tuple[str, str, tuple[int, ...]]] = {}
    for relative_path, pinned in sorted(component.files.items()):
        if not relative_path.endswith(".safetensors"):
            continue
        for tensor_name, (dtype, shape) in pinned.tensors.items():
            _require(
                tensor_name not in inventory,
                f"component {component.name!r} defines tensor {tensor_name!r} in multiple files",
            )
            inventory[tensor_name] = (relative_path, dtype, shape)
    _require(
        bool(inventory),
        f"component {component.name!r} has no pinned safetensors tensors",
    )
    return inventory


def _validate_key_map_coverage(
    inventory: Mapping[str, tuple[str, str, tuple[int, ...]]],
    key_map: Mapping[str, str],
) -> None:
    missing = sorted(set(inventory) - set(key_map))
    if missing:
        raise WeightLoaderError(
            f"missing key_map entries for component tensor(s): {', '.join(missing[:5])}"
        )
    extra = sorted(set(key_map) - set(inventory))
    if extra:
        raise WeightLoaderError(
            f"unexpected key_map entries not present in component: {', '.join(extra[:5])}"
        )


def _validate_loaded_tensor(
    tensor: torch.Tensor,
    *,
    source_key: str,
    component_name: str,
    expected_dtype: str,
    expected_shape: tuple[int, ...],
) -> None:
    actual_shape = tuple(int(dim) for dim in tensor.shape)
    if actual_shape != expected_shape:
        raise WeightLoaderError(
            f"{component_name}: tensor {source_key!r} shape mismatch, "
            f"expected {expected_shape}, got {actual_shape}"
        )
    expected_torch_dtype = _SAFETENSORS_DTYPE_TO_TORCH.get(expected_dtype)
    if expected_torch_dtype is not None and tensor.dtype != expected_torch_dtype:
        raise WeightLoaderError(
            f"{component_name}: tensor {source_key!r} dtype mismatch, "
            f"expected {expected_dtype}/{expected_torch_dtype}, got {tensor.dtype}"
        )


def _device_string(device: str | torch.device) -> str:
    resolved = torch.device(device)
    if resolved.type == "cpu":
        return "cpu"
    if resolved.index is None:
        return resolved.type
    return f"{resolved.type}:{resolved.index}"


def _verified_fd_sha256(fd: int, *, expected: PinnedFile, relative_path: str) -> None:
    size = os.fstat(fd).st_size
    if size != expected.size_bytes:
        raise WeightLoaderError(
            f"{relative_path}: size changed before load, expected {expected.size_bytes}, got {size}"
        )
    digest = hashlib.sha256()
    offset = 0
    while True:
        chunk = os.pread(fd, 1 << 20, offset)
        if not chunk:
            break
        digest.update(chunk)
        offset += len(chunk)
    actual = digest.hexdigest()
    if actual != expected.sha256:
        raise WeightLoaderError(
            f"{relative_path}: sha256 changed before load, expected {expected.sha256}, got {actual}"
        )


def _fd_safe_open_path(fd: int, relative_path: str) -> str:
    proc_path = f"/proc/self/fd/{fd}"
    if not os.path.exists("/proc/self/fd"):
        raise WeightLoaderError(
            f"{relative_path}: verified file-descriptor loading requires /proc/self/fd"
        )
    return proc_path


def load_lite_component(
    root: str | Path,
    component_name: str,
    key_map: Mapping[str, str],
    *,
    manifest: CheckpointManifest | None = None,
    profile: CheckpointProfile | None = None,
    device: str | torch.device = "cpu",
) -> dict[str, torch.Tensor]:
    """Verify a pinned checkpoint, then load one component through an explicit key map.

    ``key_map`` maps safetensors source names to target names and must cover the
    complete pinned tensor inventory of the requested component. Identity is
    always verified with :func:`verify_checkpoint` before any safetensors file
    is opened.
    """
    _require_label(component_name, "component_name")
    validated_map = _validate_key_map(key_map)
    device_str = _device_string(device)

    verified = verify_checkpoint(root, manifest, profile=profile)
    component = verified.component(component_name)
    inventory = _component_inventory(component)
    _validate_key_map_coverage(inventory, validated_map)

    root_path = Path(root)
    grouped: dict[str, list[str]] = {}
    for source_key in sorted(validated_map):
        relative_path = inventory[source_key][0]
        grouped.setdefault(relative_path, []).append(source_key)

    loaded: dict[str, torch.Tensor] = {}
    for relative_path in sorted(grouped):
        file_path = root_path.joinpath(*PurePosixPath(relative_path).parts)
        pinned_file = component.files[relative_path]
        try:
            fd = os.open(file_path, os.O_RDONLY)
        except OSError as exc:
            raise WeightLoaderError(
                f"{component_name}: failed to open safetensors file {relative_path}: {exc}"
            ) from exc
        try:
            _verified_fd_sha256(fd, expected=pinned_file, relative_path=relative_path)
            handle_path = _fd_safe_open_path(fd, relative_path)
            with safe_open(handle_path, framework="pt", device=device_str) as handle:
                for source_key in grouped[relative_path]:
                    _, expected_dtype, expected_shape = inventory[source_key]
                    try:
                        tensor = handle.get_tensor(source_key)
                    except Exception as exc:
                        raise WeightLoaderError(
                            f"{component_name}: failed to load tensor {source_key!r} "
                            f"from {relative_path}: {exc}"
                        ) from exc
                    _validate_loaded_tensor(
                        tensor,
                        source_key=source_key,
                        component_name=component_name,
                        expected_dtype=expected_dtype,
                        expected_shape=expected_shape,
                    )
                    tensor = tensor.detach()
                    target_key = validated_map[source_key]
                    loaded[target_key] = tensor
        except WeightLoaderError:
            raise
        except Exception as exc:
            raise WeightLoaderError(
                f"{component_name}: failed to load safetensors file {relative_path}: {exc}"
            ) from exc
        finally:
            os.close(fd)

    return {target_key: loaded[target_key] for target_key in sorted(loaded)}
