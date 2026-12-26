# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Strict manifest, tensor-bundle, and anti-copy tooling for captures."""

from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Mapping

import torch

from rl_engine.validation.capture.schema import (
    CAPTURE_BUNDLE_SCHEMA_VERSION,
    INTEGER_CAPTURE_DTYPE_NAMES,
    ArtifactRef,
    CaptureBundle,
    CaptureError,
    CaptureManifest,
    CaptureSchemaError,
    CaptureSide,
    RouteTag,
    ShardSpec,
    TensorSpec,
    TopologySpec,
    normalize_capture_dtype,
    validate_shard_coverage,
)

MANIFEST_FILENAME = "manifest.json"
TENSOR_BUNDLE_FILENAME = "tensors.pt"
_BUNDLE_HEADER_KEYS = (
    "schema_version",
    "capture_id",
    "side",
    "route_tag",
    "origins",
    "tensors",
)
_RAW_BIT_FLOAT_VIEWS = {
    torch.bfloat16: torch.int16,
    torch.float16: torch.int16,
    torch.float32: torch.int32,
    torch.float64: torch.int64,
}
_RAW_BIT_INTEGER_DTYPES = tuple(getattr(torch, name) for name in INTEGER_CAPTURE_DTYPE_NAMES)


class CaptureArtifactError(CaptureError):
    """Capture artifact verification or reconstruction failed."""


@dataclass(frozen=True)
class LoadedCapture:
    directory: Path
    manifest: CaptureManifest
    bundle: CaptureBundle
    artifact_path: Path

    @property
    def tensors(self) -> Mapping[str, torch.Tensor]:
        return self.bundle.tensors


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise CaptureArtifactError(f"duplicate JSON key {key!r}")
        result[key] = value
    return result


def _reject_json_constant(value: str) -> Any:
    raise CaptureArtifactError(f"non-finite JSON constant {value!r} is forbidden")


def _parse_finite_float(value: str) -> float:
    result = float(value)
    if not math.isfinite(result):
        raise CaptureArtifactError(f"non-finite JSON number {value!r} is forbidden")
    return result


def strict_json_loads(text: str) -> Any:
    """Decode strict JSON while rejecting duplicate keys and non-finite numbers."""

    try:
        return json.loads(
            text,
            object_pairs_hook=_unique_object,
            parse_constant=_reject_json_constant,
            parse_float=_parse_finite_float,
        )
    except json.JSONDecodeError as exc:
        raise CaptureArtifactError(f"malformed JSON: {exc}") from exc


def strict_json_dumps(value: Any) -> str:
    """Encode deterministic strict JSON with sorted keys."""

    try:
        return json.dumps(value, allow_nan=False, sort_keys=True, ensure_ascii=False)
    except (TypeError, ValueError) as exc:
        raise CaptureArtifactError(f"value is not strict JSON: {exc}") from exc


def read_strict_json(path: str | Path) -> Any:
    file_path = Path(path)
    try:
        text = file_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise CaptureArtifactError(f"failed to read JSON artifact {file_path}: {exc}") from exc
    try:
        return strict_json_loads(text)
    except CaptureArtifactError as exc:
        raise CaptureArtifactError(f"malformed strict JSON in {file_path}: {exc}") from exc


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise


def write_strict_json(path: str | Path, value: Any) -> Path:
    file_path = Path(path)
    _atomic_write_text(file_path, strict_json_dumps(value) + "\n")
    return file_path


def read_manifest(path: str | Path) -> CaptureManifest:
    payload = read_strict_json(path)
    try:
        return CaptureManifest.from_dict(payload)
    except CaptureSchemaError as exc:
        raise CaptureArtifactError(f"invalid capture manifest {path}: {exc}") from exc


def write_manifest(path: str | Path, manifest: CaptureManifest) -> Path:
    if manifest.artifact is None:
        raise CaptureArtifactError("manifest.artifact is required before writing")
    return write_strict_json(path, manifest.to_dict())


def _stream_file_digest(path: Path) -> tuple[str, int]:
    digest = hashlib.sha256()
    size_bytes = 0
    try:
        with path.open("rb") as handle:
            while True:
                chunk = handle.read(1024 * 1024)
                if not chunk:
                    break
                digest.update(chunk)
                size_bytes += len(chunk)
    except OSError as exc:
        raise CaptureArtifactError(f"failed to read artifact {path}: {exc}") from exc
    return digest.hexdigest(), size_bytes


def _verify_artifact_file(path: Path, expected: ArtifactRef) -> None:
    if not path.is_file():
        raise CaptureArtifactError(f"missing tensor artifact: {path}")
    digest, size_bytes = _stream_file_digest(path)
    if size_bytes != expected.size_bytes:
        raise CaptureArtifactError(
            f"tensor artifact size mismatch for {path}: "
            f"expected {expected.size_bytes}, got {size_bytes}"
        )
    if digest != expected.sha256:
        raise CaptureArtifactError(
            f"tensor artifact sha256 mismatch for {path}: "
            f"expected {expected.sha256}, got {digest}"
        )


def _validate_tensor_payload(
    tensor_spec: TensorSpec,
    shard: ShardSpec,
    payload: Any,
) -> torch.Tensor:
    if not isinstance(payload, torch.Tensor):
        raise CaptureArtifactError(f"bundle payload {shard.payload_key!r} is not a torch.Tensor")
    if payload.layout != torch.strided or payload.is_quantized:
        raise CaptureArtifactError(
            f"bundle payload {shard.payload_key!r} must be a dense strided tensor"
        )
    if payload.device.type != "cpu":
        raise CaptureArtifactError(f"bundle payload {shard.payload_key!r} is not on CPU")
    try:
        payload_dtype = normalize_capture_dtype(payload.dtype)
    except CaptureError as exc:
        raise CaptureArtifactError(
            f"bundle payload {shard.payload_key!r} has unsupported dtype {payload.dtype!r}"
        ) from exc
    if payload_dtype != tensor_spec.dtype:
        raise CaptureArtifactError(
            f"bundle payload {shard.payload_key!r} dtype mismatch: "
            f"expected {tensor_spec.dtype}, got {payload_dtype}"
        )
    expected_shape = tensor_spec.expected_shard_shape(shard)
    if tuple(payload.shape) != expected_shape:
        raise CaptureArtifactError(
            f"bundle payload {shard.payload_key!r} shape mismatch: "
            f"expected {list(expected_shape)}, got {list(payload.shape)}"
        )
    return payload


def _declared_shards(manifest: CaptureManifest) -> dict[str, tuple[TensorSpec, ShardSpec]]:
    declared: dict[str, tuple[TensorSpec, ShardSpec]] = {}
    for tensor_spec in manifest.tensors:
        for shard in tensor_spec.shards:
            if shard.payload_key in declared:
                raise CaptureArtifactError(
                    f"duplicate payload key {shard.payload_key!r} in manifest"
                )
            declared[shard.payload_key] = (tensor_spec, shard)
    return declared


def _load_verified_bundle(directory: Path, manifest: CaptureManifest) -> CaptureBundle:
    artifact = manifest.artifact
    if artifact is None:
        raise CaptureArtifactError("manifest.artifact is missing")
    if artifact.path != TENSOR_BUNDLE_FILENAME:
        raise CaptureArtifactError(
            f"manifest.artifact.path must be {TENSOR_BUNDLE_FILENAME!r}, got {artifact.path!r}"
        )
    bundle_path = directory / artifact.path
    _verify_artifact_file(bundle_path, artifact)
    try:
        payload = torch.load(bundle_path, map_location="cpu", weights_only=True)
    except Exception as exc:
        raise CaptureArtifactError(f"failed to load tensor bundle {bundle_path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise CaptureArtifactError("tensor bundle payload must be a mapping")
    actual_keys = set(payload)
    expected_keys = set(_BUNDLE_HEADER_KEYS)
    if actual_keys != expected_keys:
        raise CaptureArtifactError(
            "tensor bundle header keys mismatch: "
            f"missing={sorted(expected_keys - actual_keys)}, "
            f"extra={sorted(actual_keys - expected_keys)}"
        )
    if payload["schema_version"] != CAPTURE_BUNDLE_SCHEMA_VERSION:
        raise CaptureArtifactError(
            f"tensor bundle schema_version must be {CAPTURE_BUNDLE_SCHEMA_VERSION!r}"
        )
    if payload["capture_id"] != manifest.capture_id:
        raise CaptureArtifactError("tensor bundle capture_id does not match manifest")
    try:
        bundle_side = CaptureSide(payload["side"])
    except (TypeError, ValueError) as exc:
        raise CaptureArtifactError("tensor bundle has invalid side") from exc
    if bundle_side is not manifest.side:
        raise CaptureArtifactError("tensor bundle side does not match manifest")
    try:
        bundle_route_tag = RouteTag(payload["route_tag"])
    except (TypeError, ValueError) as exc:
        raise CaptureArtifactError("tensor bundle has invalid route_tag") from exc
    if bundle_route_tag is not manifest.route_tag:
        raise CaptureArtifactError("tensor bundle route_tag does not match manifest")

    origins = payload["origins"]
    tensors = payload["tensors"]
    if not isinstance(origins, Mapping) or not isinstance(tensors, Mapping):
        raise CaptureArtifactError("tensor bundle origins and tensors must be mappings")
    if set(origins) != set(tensors):
        raise CaptureArtifactError("tensor bundle origins keys must match tensor payload keys")
    for payload_key, origin in origins.items():
        if not isinstance(payload_key, str) or not isinstance(origin, str):
            raise CaptureArtifactError("tensor bundle origins must map strings to strings")
        if origin != manifest.capture_id:
            raise CaptureArtifactError(
                f"tensor bundle origin for {payload_key!r} does not match capture_id"
            )

    declared = _declared_shards(manifest)
    if set(tensors) != set(declared):
        missing = sorted(set(declared) - set(tensors))
        extra = sorted(set(tensors) - set(declared))
        raise CaptureArtifactError(
            f"tensor bundle payload keys mismatch manifest: missing={missing}, extra={extra}"
        )
    validated_tensors: dict[str, torch.Tensor] = {}
    for payload_key in sorted(declared):
        tensor_spec, shard = declared[payload_key]
        validated_tensors[payload_key] = _validate_tensor_payload(
            tensor_spec,
            shard,
            tensors[payload_key],
        )
    try:
        return CaptureBundle(
            schema_version=payload["schema_version"],
            capture_id=payload["capture_id"],
            side=bundle_side,
            route_tag=bundle_route_tag,
            origins=dict(origins),
            tensors=validated_tensors,
        )
    except CaptureSchemaError as exc:
        raise CaptureArtifactError(f"invalid capture bundle: {exc}") from exc


def load_capture_dir(directory: str | Path) -> LoadedCapture:
    capture_dir = Path(directory)
    if not capture_dir.is_dir():
        raise CaptureArtifactError(f"capture directory does not exist: {capture_dir}")
    manifest_path = capture_dir / MANIFEST_FILENAME
    if not manifest_path.is_file():
        raise CaptureArtifactError(f"missing capture manifest: {manifest_path}")
    manifest = read_manifest(manifest_path)
    bundle = _load_verified_bundle(capture_dir, manifest)
    return LoadedCapture(
        directory=capture_dir.resolve(),
        manifest=manifest,
        bundle=bundle,
        artifact_path=(capture_dir / TENSOR_BUNDLE_FILENAME).resolve(),
    )


def validate_capture_dir(directory: str | Path) -> CaptureManifest:
    loaded = load_capture_dir(directory)
    reconstruct_all_tensors(loaded)
    return loaded.manifest


def _raw_bits_view(tensor: torch.Tensor) -> torch.Tensor:
    dtype = tensor.dtype
    flattened = tensor.detach().to(device="cpu").contiguous().reshape(-1)
    if dtype in _RAW_BIT_FLOAT_VIEWS:
        return flattened.view(_RAW_BIT_FLOAT_VIEWS[dtype])
    if dtype is torch.bool or dtype in _RAW_BIT_INTEGER_DTYPES:
        return flattened
    try:
        return flattened.view(torch.uint8)
    except RuntimeError as exc:
        raise CaptureArtifactError(f"unsupported dtype for replicated equality: {dtype}") from exc


def _raw_bits_equal(lhs: torch.Tensor, rhs: torch.Tensor) -> bool:
    if lhs.dtype != rhs.dtype or lhs.shape != rhs.shape:
        return False
    return bool(torch.equal(_raw_bits_view(lhs), _raw_bits_view(rhs)))


def reconstruct_tensor(
    tensor_spec: TensorSpec,
    topology: TopologySpec,
    tensors: Mapping[str, torch.Tensor],
) -> torch.Tensor:
    validate_shard_coverage(tensor_spec, topology, error_type=CaptureArtifactError)
    declared = {shard.payload_key: shard for shard in tensor_spec.shards}
    missing = sorted(key for key in declared if key not in tensors)
    if missing:
        raise CaptureArtifactError(
            f"tensor {tensor_spec.name!r} is missing payload keys: {missing}"
        )
    validated: list[tuple[ShardSpec, torch.Tensor]] = []
    for payload_key, shard in declared.items():
        validated.append(
            (
                shard,
                _validate_tensor_payload(tensor_spec, shard, tensors[payload_key]),
            )
        )
    if tensor_spec.replicated:
        owner_rank = tensor_spec.effective_owner_rank
        owner_payload = next(
            (payload for shard, payload in validated if shard.rank == owner_rank),
            None,
        )
        if owner_payload is None:
            raise CaptureArtifactError(
                f"replicated tensor {tensor_spec.name!r} is missing owner rank {owner_rank}"
            )
        for shard, payload in validated:
            if shard.rank == owner_rank:
                continue
            if not _raw_bits_equal(owner_payload, payload):
                raise CaptureArtifactError(
                    f"replicated tensor {tensor_spec.name!r} rank {shard.rank} "
                    f"differs from owner rank {owner_rank}"
                )
        return owner_payload.detach().to(device="cpu").contiguous().clone()
    ordered = sorted(validated, key=lambda item: item[0].start)
    parts = [payload.contiguous() for _, payload in ordered]
    if len(parts) == 1:
        return parts[0].clone()
    return torch.cat(parts, dim=0).contiguous()


def reconstruct_all_tensors(loaded: LoadedCapture) -> dict[str, torch.Tensor]:
    return {
        tensor_spec.name: reconstruct_tensor(
            tensor_spec,
            loaded.manifest.topology,
            loaded.bundle.tensors,
        )
        for tensor_spec in loaded.manifest.tensors
    }


def _atomic_torch_save(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    os.close(descriptor)
    temporary = Path(temporary_name)
    try:
        torch.save(dict(payload), temporary)
        with temporary.open("rb") as handle:
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise


def write_capture_bundle(
    target_dir: str | Path,
    manifest: CaptureManifest,
    raw_tensors: Mapping[str, torch.Tensor],
) -> CaptureManifest:
    """Write a valid manifest.json + tensors.pt pair and return the sealed manifest."""

    if not isinstance(manifest, CaptureManifest):
        raise CaptureArtifactError("manifest must be a CaptureManifest")
    if not isinstance(raw_tensors, Mapping):
        raise CaptureArtifactError("raw_tensors must be a mapping")
    target = Path(target_dir)
    target.mkdir(parents=True, exist_ok=True)
    tensor_path = target / TENSOR_BUNDLE_FILENAME
    manifest_path = target / MANIFEST_FILENAME
    if tensor_path.exists() or manifest_path.exists():
        raise CaptureArtifactError(f"refusing to overwrite existing capture bundle in {target}")

    declared = _declared_shards(manifest)
    raw_keys = set(raw_tensors)
    if raw_keys != set(declared):
        missing = sorted(set(declared) - raw_keys)
        extra = sorted(raw_keys - set(declared))
        raise CaptureArtifactError(
            f"raw_tensors keys mismatch manifest: missing={missing}, extra={extra}"
        )
    cleaned: dict[str, torch.Tensor] = {}
    for payload_key in sorted(declared):
        tensor_spec, shard = declared[payload_key]
        value = raw_tensors[payload_key]
        if not isinstance(value, torch.Tensor):
            raise CaptureArtifactError(f"raw tensor {payload_key!r} is not a torch.Tensor")
        cleaned[payload_key] = (
            _validate_tensor_payload(tensor_spec, shard, value)
            .detach()
            .to(device="cpu")
            .contiguous()
            .clone()
        )
    origins = {payload_key: manifest.capture_id for payload_key in sorted(cleaned)}
    payload = {
        "schema_version": CAPTURE_BUNDLE_SCHEMA_VERSION,
        "capture_id": manifest.capture_id,
        "side": manifest.side.value,
        "route_tag": manifest.route_tag.value,
        "origins": origins,
        "tensors": {key: cleaned[key] for key in sorted(cleaned)},
    }
    try:
        _atomic_torch_save(tensor_path, payload)
        digest, size_bytes = _stream_file_digest(tensor_path)
        artifact = ArtifactRef(
            path=TENSOR_BUNDLE_FILENAME,
            sha256=digest,
            size_bytes=size_bytes,
        )
        sealed = replace(manifest, artifact=artifact)
        write_manifest(manifest_path, sealed)
    except Exception:
        tensor_path.unlink(missing_ok=True)
        manifest_path.unlink(missing_ok=True)
        raise
    return sealed


def _normalized_path(raw: str) -> Path:
    expanded = os.path.expanduser(raw)
    absolute = os.path.abspath(expanded)
    return Path(os.path.normcase(os.path.realpath(absolute)))


def _samefile(first: str | Path, second: str | Path) -> bool:
    try:
        return os.path.samefile(first, second)
    except OSError:
        return False


def anti_copy_errors(
    rollout: LoadedCapture,
    train: LoadedCapture,
) -> tuple[str, ...]:
    """Reject captures that share identity, source, path, or bundle bytes."""

    errors: list[str] = []
    rollout_manifest = rollout.manifest
    train_manifest = train.manifest
    if rollout_manifest.capture_id == train_manifest.capture_id:
        errors.append(f"identical capture_id: {rollout_manifest.capture_id}")
    rollout_source = _normalized_path(rollout_manifest.producer.source_path)
    train_source = _normalized_path(train_manifest.producer.source_path)
    if rollout_source == train_source:
        errors.append(f"identical producer.source_path: {rollout_source}")
    elif _samefile(
        rollout_manifest.producer.source_path,
        train_manifest.producer.source_path,
    ):
        errors.append("producer.source_path refers to the same file via os.path.samefile")
    rollout_dir = Path(os.path.realpath(str(rollout.directory)))
    train_dir = Path(os.path.realpath(str(train.directory)))
    if rollout_dir == train_dir:
        errors.append(f"same capture directory: {rollout_dir}")
    elif _samefile(rollout_dir, train_dir):
        errors.append("capture directories refer to the same path via os.path.samefile")
    rollout_artifact = Path(os.path.realpath(str(rollout.artifact_path)))
    train_artifact = Path(os.path.realpath(str(train.artifact_path)))
    if rollout_artifact == train_artifact:
        errors.append(f"same tensors.pt artifact path: {rollout_artifact}")
    elif _samefile(rollout_artifact, train_artifact):
        errors.append("tensors.pt artifacts refer to the same file via os.path.samefile")
    rollout_ref = rollout_manifest.artifact
    train_ref = train_manifest.artifact
    if (
        rollout_ref is not None
        and train_ref is not None
        and rollout_ref.sha256 == train_ref.sha256
        and rollout_ref.size_bytes == train_ref.size_bytes
    ):
        errors.append(f"byte-identical tensors.pt artifact: sha256={rollout_ref.sha256}")
    return tuple(dict.fromkeys(errors))


def _capture_summary(loaded: LoadedCapture) -> dict[str, Any]:
    manifest = loaded.manifest
    artifact = manifest.artifact
    return {
        "capture_id": manifest.capture_id,
        "source_path": manifest.producer.source_path,
        "normalized_source_path": str(_normalized_path(manifest.producer.source_path)),
        "directory": str(Path(os.path.realpath(str(loaded.directory)))),
        "artifact_path": str(Path(os.path.realpath(str(loaded.artifact_path)))),
        "artifact_sha256": artifact.sha256 if artifact is not None else None,
        "artifact_size_bytes": artifact.size_bytes if artifact is not None else None,
    }


def anti_copy_report(rollout: LoadedCapture, train: LoadedCapture) -> dict[str, Any]:
    errors = list(anti_copy_errors(rollout, train))
    return {
        "ok": not errors,
        "errors": errors,
        "rollout": _capture_summary(rollout),
        "train": _capture_summary(train),
    }


__all__ = [
    "MANIFEST_FILENAME",
    "TENSOR_BUNDLE_FILENAME",
    "CaptureArtifactError",
    "LoadedCapture",
    "anti_copy_errors",
    "anti_copy_report",
    "load_capture_dir",
    "read_manifest",
    "read_strict_json",
    "reconstruct_all_tensors",
    "reconstruct_tensor",
    "strict_json_dumps",
    "strict_json_loads",
    "validate_capture_dir",
    "write_capture_bundle",
    "write_manifest",
    "write_strict_json",
]
