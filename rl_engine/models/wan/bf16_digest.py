# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Canonical streaming BF16 tensor digest for Wan transformer weights.

torch is imported lazily so metadata-only and header-only paths remain usable
on hosts without torch installed.
"""

from __future__ import annotations

import hashlib
import struct
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from rl_engine.models.wan.checkpoint_identity import (
    BF16_DIGEST_SPEC,
    PRECISION_MAP_ID,
    CheckpointIdentityError,
    CheckpointProfile,
)

_BF16_BYTES = 2


def _torch():
    try:
        import torch
    except ImportError as exc:  # pragma: no cover - exercised without torch
        raise CheckpointIdentityError(
            "torch is required for BF16 digest computation and conversion"
        ) from exc
    return torch


def _record_digest(name: str, shape: tuple[int, ...], raw: bytes) -> bytes:
    name_bytes = name.encode("utf-8")
    digest = hashlib.sha256()
    digest.update(struct.pack("<I", len(name_bytes)))
    digest.update(name_bytes)
    if len(shape) > 255:
        raise CheckpointIdentityError(f"tensor {name!r} has too many dimensions ({len(shape)})")
    digest.update(struct.pack("<B", len(shape)))
    for dim in shape:
        if dim < 0 or dim >= 1 << 64:
            raise CheckpointIdentityError(f"tensor {name!r} has invalid dimension {dim}")
        digest.update(struct.pack("<Q", dim))
    digest.update(b"BF16")
    digest.update(struct.pack("<Q", len(raw)))
    digest.update(raw)
    return digest.digest()


def _little_endian_bf16_bytes(tensor: Any, *, name: str) -> bytes:
    if sys.byteorder != "little":
        raise CheckpointIdentityError(
            "BF16 digest canonical bytes require a little-endian host "
            f"(sys.byteorder={sys.byteorder!r})"
        )
    cpu = tensor.detach().to(device="cpu").contiguous()
    flat = cpu.reshape(-1).contiguous()
    if flat.numel() == 0:
        return b""
    raw = flat.view(_torch().uint8).numpy().tobytes()
    expected = flat.numel() * _BF16_BYTES
    if len(raw) != expected:
        raise CheckpointIdentityError(
            f"tensor {name!r}: got {len(raw)} BF16 bytes, expected {expected}"
        )
    return raw


class Bf16TensorDigest:
    """Streaming canonical BF16 digest; stores one 32-byte record digest per tensor."""

    def __init__(
        self, profile: CheckpointProfile, *, digest_spec: str | None = None
    ) -> None:
        if not isinstance(profile, CheckpointProfile):
            raise CheckpointIdentityError("profile must be CheckpointProfile")
        precision = profile.precision_map
        profile_spec = precision.get("bf16_digest_spec")
        if profile_spec != BF16_DIGEST_SPEC:
            raise CheckpointIdentityError(
                f"profile precision_map.bf16_digest_spec expected {BF16_DIGEST_SPEC!r}, "
                f"got {profile_spec!r}"
            )
        if digest_spec is not None and digest_spec != profile_spec:
            raise CheckpointIdentityError(
                "digest_spec must match profile precision_map.bf16_digest_spec: "
                f"expected {profile_spec!r}, got {digest_spec!r}"
            )
        if precision.get("precision_map_id") != PRECISION_MAP_ID:
            raise CheckpointIdentityError(
                f"profile precision_map_id expected {PRECISION_MAP_ID!r}, got "
                f"{precision.get('precision_map_id')!r}"
            )
        if (
            precision.get("source_dtype") != "F32"
            or precision.get("target_dtype") != "BF16"
            or precision.get("rounding") != "round-to-nearest-even"
        ):
            raise CheckpointIdentityError(
                "profile precision_map must declare F32 -> BF16 round-to-nearest-even"
            )
        expected = {
            name: tuple(spec.shape)
            for name, spec in profile.transformer_tensors.items()
        }
        if not expected:
            raise CheckpointIdentityError("profile transformer_tensors must not be empty")
        if precision.get("tensor_count") != len(expected):
            raise CheckpointIdentityError(
                f"profile precision_map.tensor_count {precision.get('tensor_count')!r} "
                f"does not match transformer_tensors count {len(expected)}"
            )
        for name, spec in profile.transformer_tensors.items():
            if spec.dtype != "F32":
                raise CheckpointIdentityError(
                    f"profile transformer tensor {name!r} expected source dtype F32, got "
                    f"{spec.dtype!r}"
                )
        self._profile = profile
        self._digest_spec = profile_spec
        self._expected_shapes = expected
        self._records: dict[str, bytes] = {}

    @property
    def digest_spec(self) -> str:
        return self._digest_spec

    def _validate_key_and_shape(self, name: str, shape: tuple[int, ...]) -> None:
        if not isinstance(name, str) or name not in self._expected_shapes:
            raise CheckpointIdentityError(f"unexpected transformer tensor {name!r}")
        if name in self._records:
            raise CheckpointIdentityError(f"duplicate tensor update for {name!r}")
        expected_shape = self._expected_shapes[name]
        if tuple(shape) != expected_shape:
            raise CheckpointIdentityError(
                f"tensor {name!r} shape mismatch: expected {list(expected_shape)}, "
                f"got {list(shape)}"
            )

    def _require_finite(self, tensor: Any, *, name: str, stage: str) -> None:
        torch = _torch()
        if not bool(torch.isfinite(tensor).all().item()):
            raise CheckpointIdentityError(f"tensor {name!r} contains non-finite values ({stage})")

    def add_source_tensor(self, name: str, tensor: Any) -> None:
        torch = _torch()
        if not isinstance(tensor, torch.Tensor):
            raise CheckpointIdentityError(
                f"tensor {name!r} must be a torch.Tensor, got {type(tensor).__name__}"
            )
        if tensor.dtype != torch.float32:
            raise CheckpointIdentityError(
                f"tensor {name!r} source dtype must be torch.float32, got {tensor.dtype}"
            )
        self._validate_key_and_shape(name, tuple(tensor.shape))
        self._require_finite(tensor, name=name, stage="source F32")
        converted = tensor.detach().to(device="cpu", dtype=torch.bfloat16).contiguous()
        self._require_finite(converted, name=name, stage="post-cast BF16")
        raw = _little_endian_bf16_bytes(converted, name=name)
        self._records[name] = _record_digest(name, self._expected_shapes[name], raw)

    def add_bf16_tensor(self, name: str, tensor: Any) -> None:
        torch = _torch()
        if not isinstance(tensor, torch.Tensor):
            raise CheckpointIdentityError(
                f"tensor {name!r} must be a torch.Tensor, got {type(tensor).__name__}"
            )
        if tensor.dtype != torch.bfloat16:
            raise CheckpointIdentityError(
                f"tensor {name!r} must already be torch.bfloat16, got {tensor.dtype}"
            )
        self._validate_key_and_shape(name, tuple(tensor.shape))
        self._require_finite(tensor, name=name, stage="input BF16")
        cpu = tensor.detach().to(device="cpu").contiguous()
        raw = _little_endian_bf16_bytes(cpu, name=name)
        self._records[name] = _record_digest(name, self._expected_shapes[name], raw)

    def hexdigest(self) -> str:
        expected_keys = set(self._expected_shapes)
        actual_keys = set(self._records)
        if actual_keys != expected_keys:
            missing = sorted(expected_keys - actual_keys, key=lambda k: k.encode("utf-8"))
            extra = sorted(actual_keys - expected_keys, key=lambda k: k.encode("utf-8"))
            raise CheckpointIdentityError(
                f"BF16 digest key set mismatch: {len(missing)} missing "
                f"(first {missing[:5]}), {len(extra)} extra (first {extra[:5]})"
            )
        digest = hashlib.sha256()
        digest.update(self._digest_spec.encode("utf-8") + b"\x00")
        precision_map_id = str(self._profile.precision_map["precision_map_id"])
        checkpoint_id = self._profile.checkpoint_id
        pm_id_bytes = precision_map_id.encode("utf-8")
        ckpt_bytes = checkpoint_id.encode("utf-8")
        digest.update(struct.pack("<I", len(pm_id_bytes)))
        digest.update(pm_id_bytes)
        digest.update(struct.pack("<I", len(ckpt_bytes)))
        digest.update(ckpt_bytes)
        digest.update(struct.pack("<Q", len(expected_keys)))
        for name in sorted(expected_keys, key=lambda k: k.encode("utf-8")):
            name_bytes = name.encode("utf-8")
            digest.update(struct.pack("<I", len(name_bytes)))
            digest.update(name_bytes)
            digest.update(self._records[name])
        return digest.hexdigest()


def bf16_tensor_digest_from_state_dict(
    profile: CheckpointProfile,
    tensors: Mapping[str, Any],
    *,
    input_dtype: str,
) -> str:
    if not isinstance(tensors, Mapping):
        raise CheckpointIdentityError("tensors must be a mapping")
    if input_dtype not in {"F32", "BF16"}:
        raise CheckpointIdentityError(
            f"input_dtype must be 'F32' or 'BF16', got {input_dtype!r}"
        )
    expected_keys = set(profile.transformer_tensors)
    actual_keys = set(tensors)
    if actual_keys != expected_keys:
        missing = sorted(expected_keys - actual_keys, key=lambda k: k.encode("utf-8"))
        extra = sorted(actual_keys - expected_keys, key=lambda k: k.encode("utf-8"))
        raise CheckpointIdentityError(
            f"state_dict key set mismatch: {len(missing)} missing (first {missing[:5]}), "
            f"{len(extra)} extra (first {extra[:5]})"
        )
    hasher = Bf16TensorDigest(profile)
    for name in sorted(expected_keys, key=lambda k: k.encode("utf-8")):
        if input_dtype == "F32":
            hasher.add_source_tensor(name, tensors[name])
        else:
            hasher.add_bf16_tensor(name, tensors[name])
    return hasher.hexdigest()


def convert_transformer_to_bf16(
    profile: CheckpointProfile, tensors: Mapping[str, Any]
) -> dict[str, Any]:
    torch = _torch()
    if not isinstance(tensors, Mapping):
        raise CheckpointIdentityError("tensors must be a mapping")
    expected_keys = set(profile.transformer_tensors)
    actual_keys = set(tensors)
    if actual_keys != expected_keys:
        missing = sorted(expected_keys - actual_keys, key=lambda k: k.encode("utf-8"))
        extra = sorted(actual_keys - expected_keys, key=lambda k: k.encode("utf-8"))
        raise CheckpointIdentityError(
            f"state_dict key set mismatch: {len(missing)} missing (first {missing[:5]}), "
            f"{len(extra)} extra (first {extra[:5]})"
        )
    converted: dict[str, Any] = {}
    for name in sorted(expected_keys, key=lambda k: k.encode("utf-8")):
        tensor = tensors[name]
        if not isinstance(tensor, torch.Tensor):
            raise CheckpointIdentityError(f"tensor {name!r} must be a torch.Tensor")
        if tensor.dtype != torch.float32:
            raise CheckpointIdentityError(
                f"tensor {name!r} source dtype must be torch.float32, got {tensor.dtype}"
            )
        expected_shape = tuple(profile.transformer_tensors[name].shape)
        if tuple(tensor.shape) != expected_shape:
            raise CheckpointIdentityError(
                f"tensor {name!r} shape mismatch: expected {list(expected_shape)}, "
                f"got {list(tensor.shape)}"
            )
        if not bool(torch.isfinite(tensor).all().item()):
            raise CheckpointIdentityError(f"tensor {name!r} contains non-finite F32 values")
        out = tensor.detach().to(device="cpu", dtype=torch.bfloat16).contiguous()
        if not bool(torch.isfinite(out).all().item()):
            raise CheckpointIdentityError(
                f"tensor {name!r} overflows to non-finite BF16 after conversion"
            )
        converted[name] = out
    return converted


def add_shard_tensors_to_digest(hasher: Bf16TensorDigest, shard_path: Path | str) -> None:
    try:
        from safetensors import safe_open
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise CheckpointIdentityError(
            "safetensors is required to read transformer shard tensors"
        ) from exc

    path = Path(shard_path)
    try:
        handle = safe_open(str(path), framework="pt", device="cpu")
    except Exception as exc:
        raise CheckpointIdentityError(f"failed to open safetensors shard {path}: {exc}") from exc
    with handle as shard:
        for name in sorted(shard.keys(), key=lambda k: k.encode("utf-8")):
            hasher.add_source_tensor(name, shard.get_tensor(name))


def bf16_tensor_digest_from_shards(
    profile: CheckpointProfile, shard_paths: list[Path] | tuple[Path, ...]
) -> str:
    hasher = Bf16TensorDigest(profile)
    for shard_path in shard_paths:
        add_shard_tensors_to_digest(hasher, shard_path)
    return hasher.hexdigest()
