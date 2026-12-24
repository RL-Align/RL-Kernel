# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Deterministic FP32 LoRA adapter serialization for MAGI-2 Preview.

Implements RFC #1114 row 50 (``adapter_serialization``):
- Canonical single-file safetensors container with zero external dependencies
  beyond PyTorch and Python stdlib (``struct``, ``json``, ``hashlib``).
- Embeds ordered tensor names and shapes, FP32 (``F32``) factor contract,
  ``rank``, ``alpha``, ``base_checkpoint_digest``, ``adapter_version``,
  per-tensor SHA-256 digests, and a canonical ``manifest_digest``.
- Deterministic header ordering (alphabetical by tensor name, so e.g. ``layer10``
  precedes ``layer2``) and contiguous little-endian FP32 payload guarantee
  byte-identical round trips on reduced ``nn.Module`` instances and across ranks.
- Per-tensor SHA-256 digests cover the raw little-endian ``F32`` payload bytes
  (distinct from ``evidence.tensor_digest``, which also folds dtype and shape;
  here dtype and shape are bound separately inside ``manifest_digest``).
- Callers should pass Row 01's pinned/verified weights digest as
  ``base_checkpoint_digest``.
- Strict fail-closed validation rejects missing/extra/reordered tensors,
  shape/dtype mismatches, ``rank`` mismatches against ``lora_A``/``lora_B``
  shapes, unpaired ``lora_A``/``lora_B`` keys, duplicate/non-canonical header
  JSON, non-finite values, corrupted hashes/offsets/EOF, wrong
  ``base_checkpoint_digest``, and stale/mismatched ``adapter_version``.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import struct
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch
from torch import Tensor, nn

from rl_engine.models.magi2.checkpoint_identity import MODEL_ID

SCHEMA_VERSION = "magi2-preview-lora-adapter-v1"
EXPECTED_DTYPE = "F32"
_HEX_DIGITS = frozenset("0123456789abcdef")
_MAX_HEADER_BYTES = 16 * 1024 * 1024


class AdapterSerializationError(ValueError):
    """Raised when a MAGI-2 LoRA adapter artifact fails validation."""


@dataclass(frozen=True)
class AdapterTensorSpec:
    """Expected contract for one FP32 LoRA factor tensor."""

    name: str
    shape: tuple[int, ...]
    dtype: str = EXPECTED_DTYPE
    sha256: str | None = None
    nbytes: int | None = None


@dataclass(frozen=True)
class AdapterManifest:
    """Immutable metadata header bound to a MAGI-2 LoRA adapter artifact."""

    schema_version: str
    model_id: str
    base_checkpoint_digest: str
    adapter_version: str
    rank: int
    alpha: float
    tensors: tuple[AdapterTensorSpec, ...]
    manifest_digest: str


@dataclass(frozen=True)
class AdapterArtifact:
    """Loaded or saved LoRA adapter manifest, tensors, and whole-file SHA-256."""

    manifest: AdapterManifest
    tensors: Mapping[str, Tensor]
    file_sha256: str


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise AdapterSerializationError(message)


def _require_sha256(value: Any, name: str) -> str:
    _require(
        isinstance(value, str) and len(value) == 64 and all(c in _HEX_DIGITS for c in value),
        f"{name} must be a 64-character lowercase hex sha256",
    )
    return value


def _require_nonempty_str(value: Any, name: str) -> str:
    _require(isinstance(value, str) and bool(value.strip()), f"{name} must be a non-empty string")
    return value


def _require_positive_int(value: Any, name: str) -> int:
    _require(
        isinstance(value, int) and not isinstance(value, bool) and value > 0,
        f"{name} must be an integer > 0",
    )
    return value


def _require_positive_finite_float(value: Any, name: str) -> float:
    _require(
        isinstance(value, (int, float)) and not isinstance(value, bool),
        f"{name} must be a finite float > 0",
    )
    val = float(value)
    _require(math.isfinite(val) and val > 0.0, f"{name} must be a finite float > 0")
    return val


def _canonical_json(payload: Any) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _json_no_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    obj: dict[str, Any] = {}
    for key, value in pairs:
        _require(key not in obj, f"duplicate JSON key {key!r} in safetensors header")
        obj[key] = value
    return obj


def _lora_pair_info(name: str) -> tuple[str, str]:
    """Return ``(pair_key, 'A'|'B')`` for LoRA A/B keys, rejecting unknown names.

    Matches ``lora_A`` / ``lora_B`` as a whole dot-separated path segment so both
    plain names (``attn.q.lora_A``) and PEFT names (``q.lora_A.default.weight``)
    are paired and rank-checked.
    """
    parts = name.split(".")
    matches = [
        (idx, "A" if part == "lora_A" else "B")
        for idx, part in enumerate(parts)
        if part in ("lora_A", "lora_B")
    ]
    _require(
        len(matches) == 1,
        f"unrecognized LoRA factor name {name!r}: expected exactly one "
        "'lora_A' or 'lora_B' path segment",
    )
    idx, side = matches[0]
    key_parts = parts[:idx] + ["<LORA>"] + parts[idx + 1 :]
    return (".".join(key_parts), side)


def _validate_rank_and_pairs(specs: Sequence[AdapterTensorSpec], rank: int) -> None:
    """Require every tensor is a valid LoRA A/B factor paired with matching ``rank``."""
    pairs: dict[str, dict[str, tuple[int, ...]]] = {}
    for spec in specs:
        prefix, side = _lora_pair_info(spec.name)
        _require(
            side not in pairs.get(prefix, {}),
            f"duplicate LoRA {side} factor for {prefix or '<root>'}",
        )
        pairs.setdefault(prefix, {})[side] = spec.shape
    for prefix, sides in sorted(pairs.items()):
        label = prefix or "<root>"
        _require(
            "A" in sides and "B" in sides,
            f"unpaired LoRA factor for {label}: found {sorted(sides.keys())}, expected ['A', 'B']",
        )
        shape_a = sides["A"]
        shape_b = sides["B"]
        _require(
            len(shape_a) >= 2 and shape_a[-2] == rank,
            f"LoRA A shape {shape_a} for {label} does not match rank={rank} "
            "(expected shape[-2] == rank)",
        )
        _require(
            len(shape_b) >= 2 and shape_b[-1] == rank,
            f"LoRA B shape {shape_b} for {label} does not match rank={rank} "
            "(expected shape[-1] == rank)",
        )


def _tensor_to_le_f32_bytes(tensor: Tensor, name: str) -> bytes:
    _require(isinstance(tensor, Tensor), f"tensor {name!r} must be a torch.Tensor")
    _require(
        tensor.dtype == torch.float32,
        f"tensor {name!r} must be float32, got {tensor.dtype}",
    )
    _require(tensor.ndim >= 1 and tensor.numel() > 0, f"tensor {name!r} must be non-empty >= 1D")
    cpu = tensor.detach().to(device="cpu", dtype=torch.float32).contiguous()
    _require(bool(torch.isfinite(cpu).all().item()), f"tensor {name!r} contains non-finite values")
    return cpu.numpy().astype("<f4", copy=False).tobytes(order="C")


def _compute_manifest_digest(
    *,
    schema_version: str,
    model_id: str,
    base_checkpoint_digest: str,
    adapter_version: str,
    rank: int,
    alpha: float,
    tensors: Sequence[AdapterTensorSpec],
) -> str:
    body = {
        "schema_version": schema_version,
        "model_id": model_id,
        "base_checkpoint_digest": base_checkpoint_digest,
        "adapter_version": adapter_version,
        "rank": rank,
        "alpha": alpha,
        "tensors": [
            {
                "name": spec.name,
                "shape": list(spec.shape),
                "dtype": spec.dtype,
                "nbytes": spec.nbytes,
                "sha256": spec.sha256,
            }
            for spec in tensors
        ],
    }
    return _sha256_bytes(_canonical_json(body).encode("utf-8"))


def serialize_adapter_bytes(
    tensors: Mapping[str, Tensor],
    *,
    base_checkpoint_digest: str,
    adapter_version: str,
    rank: int,
    alpha: float,
    model_id: str = MODEL_ID,
) -> tuple[bytes, AdapterArtifact]:
    """Serialize FP32 LoRA factors into a deterministic single-file safetensors byte blob."""
    _require_sha256(base_checkpoint_digest, "base_checkpoint_digest")
    _require_nonempty_str(adapter_version, "adapter_version")
    _require_nonempty_str(model_id, "model_id")
    rank_val = _require_positive_int(rank, "rank")
    alpha_val = _require_positive_finite_float(alpha, "alpha")
    _require(isinstance(tensors, Mapping) and len(tensors) > 0, "tensors must be a non-empty map")

    ordered_names = sorted(tensors.keys())
    for name in ordered_names:
        _require_nonempty_str(name, "tensor name")

    header: dict[str, Any] = {}
    tensor_specs: list[AdapterTensorSpec] = []
    frozen_tensors: dict[str, Tensor] = {}
    payload_chunks: list[bytes] = []
    offset = 0

    for name in ordered_names:
        raw_tensor = tensors[name]
        raw_bytes = _tensor_to_le_f32_bytes(raw_tensor, name)
        nbytes = len(raw_bytes)
        digest = _sha256_bytes(raw_bytes)
        shape = tuple(int(dim) for dim in raw_tensor.shape)
        tensor_specs.append(
            AdapterTensorSpec(
                name=name,
                shape=shape,
                dtype=EXPECTED_DTYPE,
                sha256=digest,
                nbytes=nbytes,
            )
        )
        frozen_tensors[name] = raw_tensor.detach().to(device="cpu", dtype=torch.float32).clone()
        payload_chunks.append(raw_bytes)
        offset_end = offset + nbytes
        header[name] = {
            "dtype": EXPECTED_DTYPE,
            "shape": list(shape),
            "data_offsets": [offset, offset_end],
        }
        offset = offset_end

    _validate_rank_and_pairs(tensor_specs, rank_val)

    manifest_digest = _compute_manifest_digest(
        schema_version=SCHEMA_VERSION,
        model_id=model_id,
        base_checkpoint_digest=base_checkpoint_digest,
        adapter_version=adapter_version,
        rank=rank_val,
        alpha=alpha_val,
        tensors=tensor_specs,
    )
    metadata = {
        "schema_version": SCHEMA_VERSION,
        "model_id": model_id,
        "base_checkpoint_digest": base_checkpoint_digest,
        "adapter_version": adapter_version,
        "rank": str(rank_val),
        "alpha": repr(alpha_val),
        "tensor_manifest_json": _canonical_json(
            [
                {
                    "name": spec.name,
                    "shape": list(spec.shape),
                    "dtype": spec.dtype,
                    "nbytes": spec.nbytes,
                    "sha256": spec.sha256,
                }
                for spec in tensor_specs
            ]
        ),
        "manifest_digest": manifest_digest,
    }

    # Build deterministic header with __metadata__ first, then sorted tensor entries.
    ordered_header: dict[str, Any] = {"__metadata__": metadata}
    for name in ordered_names:
        ordered_header[name] = header[name]

    header_bytes = json.dumps(ordered_header, separators=(",", ":"), allow_nan=False).encode(
        "utf-8"
    )
    _require(len(header_bytes) <= _MAX_HEADER_BYTES, "safetensors header exceeds max limit")
    blob = struct.pack("<Q", len(header_bytes)) + header_bytes + b"".join(payload_chunks)

    manifest = AdapterManifest(
        schema_version=SCHEMA_VERSION,
        model_id=model_id,
        base_checkpoint_digest=base_checkpoint_digest,
        adapter_version=adapter_version,
        rank=rank_val,
        alpha=alpha_val,
        tensors=tuple(tensor_specs),
        manifest_digest=manifest_digest,
    )
    return blob, AdapterArtifact(
        manifest=manifest,
        tensors=frozen_tensors,
        file_sha256=_sha256_bytes(blob),
    )


def save_adapter(
    path: str | Path,
    tensors: Mapping[str, Tensor],
    *,
    base_checkpoint_digest: str,
    adapter_version: str,
    rank: int,
    alpha: float,
    model_id: str = MODEL_ID,
) -> AdapterArtifact:
    """Atomically write a deterministic MAGI-2 LoRA adapter safetensors file."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    blob, artifact = serialize_adapter_bytes(
        tensors,
        base_checkpoint_digest=base_checkpoint_digest,
        adapter_version=adapter_version,
        rank=rank,
        alpha=alpha,
        model_id=model_id,
    )
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", dir=str(target.parent))
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(blob)
            handle.flush()
            os.fsync(handle.fileno())
        current_umask = os.umask(0o022)
        os.umask(current_umask)
        os.chmod(tmp_name, 0o666 & ~current_umask)
        os.replace(tmp_name, target)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise
    return artifact


def _parse_metadata(metadata: Any) -> tuple[str, str, str, str, int, float, list[dict], str]:
    _require(isinstance(metadata, Mapping), "missing or invalid __metadata__ in adapter header")
    required = (
        "schema_version",
        "model_id",
        "base_checkpoint_digest",
        "adapter_version",
        "rank",
        "alpha",
        "tensor_manifest_json",
        "manifest_digest",
    )
    missing = [key for key in required if key not in metadata]
    _require(not missing, f"adapter metadata missing required field(s): {', '.join(missing)}")
    extra = sorted(set(metadata.keys()) - set(required))
    _require(not extra, f"adapter metadata has unknown field(s): {', '.join(extra)}")

    schema_version = _require_nonempty_str(metadata["schema_version"], "schema_version")
    model_id = _require_nonempty_str(metadata["model_id"], "model_id")
    base_digest = _require_sha256(metadata["base_checkpoint_digest"], "base_checkpoint_digest")
    adapter_version = _require_nonempty_str(metadata["adapter_version"], "adapter_version")
    manifest_digest = _require_sha256(metadata["manifest_digest"], "manifest_digest")

    try:
        rank_raw = metadata["rank"]
        _require(isinstance(rank_raw, str) and rank_raw.isdigit(), "rank must be a positive int")
        rank = _require_positive_int(int(rank_raw), "rank")
        alpha_raw = metadata["alpha"]
        _require(isinstance(alpha_raw, str), "alpha must be encoded as a string")
        alpha = _require_positive_finite_float(float(alpha_raw), "alpha")
    except AdapterSerializationError:
        raise
    except (TypeError, ValueError) as exc:
        raise AdapterSerializationError(f"invalid rank/alpha metadata: {exc}") from exc

    try:
        manifest_list = json.loads(metadata["tensor_manifest_json"])
    except (TypeError, ValueError) as exc:
        raise AdapterSerializationError(f"corrupted tensor_manifest_json: {exc}") from exc
    _require(isinstance(manifest_list, list) and len(manifest_list) > 0, "empty tensor manifest")
    return (
        schema_version,
        model_id,
        base_digest,
        adapter_version,
        rank,
        alpha,
        manifest_list,
        manifest_digest,
    )


def deserialize_adapter_bytes(
    blob: bytes,
    *,
    expected_base_digest: str,
    expected_adapter_version: str | None = None,
    expected_specs: Sequence[AdapterTensorSpec] | None = None,
    expected_model_id: str = MODEL_ID,
    device: str | torch.device = "cpu",
) -> AdapterArtifact:
    """Strictly validate and load a MAGI-2 LoRA adapter from bytes."""
    _require(isinstance(blob, (bytes, bytearray)), "adapter payload must be bytes")
    raw = bytes(blob)
    _require_sha256(expected_base_digest, "expected_base_digest")
    _require(len(raw) >= 8, "truncated adapter file: shorter than 8-byte header length")

    (header_len,) = struct.unpack_from("<Q", raw, 0)
    _require(
        0 < header_len <= _MAX_HEADER_BYTES and 8 + header_len <= len(raw),
        f"invalid safetensors header length {header_len}",
    )
    header_bytes = raw[8 : 8 + header_len]
    data_section = raw[8 + header_len :]

    try:
        header = json.loads(header_bytes.decode("utf-8"), object_pairs_hook=_json_no_duplicates)
    except AdapterSerializationError:
        raise
    except (UnicodeDecodeError, ValueError) as exc:
        raise AdapterSerializationError(f"corrupted safetensors header JSON: {exc}") from exc
    _require(isinstance(header, dict), "safetensors header must be a JSON object")
    canonical_header_bytes = json.dumps(header, separators=(",", ":"), allow_nan=False).encode(
        "utf-8"
    )
    _require(
        header_bytes == canonical_header_bytes,
        "non-canonical safetensors header JSON formatting",
    )

    (
        schema_version,
        model_id,
        base_digest,
        adapter_version,
        rank,
        alpha,
        manifest_list,
        manifest_digest,
    ) = _parse_metadata(header.get("__metadata__"))

    _require(
        schema_version == SCHEMA_VERSION,
        f"unsupported adapter schema_version: {schema_version!r} (expected {SCHEMA_VERSION!r})",
    )
    _require(
        model_id == expected_model_id,
        f"adapter model_id mismatch: {model_id!r} != {expected_model_id!r}",
    )
    _require(
        base_digest == expected_base_digest,
        f"base checkpoint digest mismatch: {base_digest} != {expected_base_digest}",
    )
    if expected_adapter_version is not None:
        _require_nonempty_str(expected_adapter_version, "expected_adapter_version")
        _require(
            adapter_version == expected_adapter_version,
            f"stale or mismatched adapter_version: {adapter_version!r} != "
            f"{expected_adapter_version!r}",
        )

    header_tensor_names = [key for key in header.keys() if key != "__metadata__"]
    manifest_specs: list[AdapterTensorSpec] = []
    for idx, entry in enumerate(manifest_list):
        _require(isinstance(entry, Mapping), f"manifest entry {idx} must be a mapping")
        for key in ("name", "shape", "dtype", "nbytes", "sha256"):
            _require(key in entry, f"manifest entry {idx} missing {key!r}")
        name = _require_nonempty_str(entry["name"], f"manifest[{idx}].name")
        shape_raw = entry["shape"]
        _require(
            isinstance(shape_raw, list)
            and len(shape_raw) >= 1
            and all(isinstance(d, int) and not isinstance(d, bool) and d > 0 for d in shape_raw),
            f"manifest[{idx}].shape must be a list of positive ints",
        )
        shape = tuple(shape_raw)
        dtype = entry["dtype"]
        _require(dtype == EXPECTED_DTYPE, f"tensor {name!r} dtype must be F32, got {dtype!r}")
        nbytes = _require_positive_int(entry["nbytes"], f"manifest[{idx}].nbytes")
        sha = _require_sha256(entry["sha256"], f"manifest[{idx}].sha256")
        manifest_specs.append(
            AdapterTensorSpec(name=name, shape=shape, dtype=dtype, sha256=sha, nbytes=nbytes)
        )

    manifest_names = [spec.name for spec in manifest_specs]
    _require(
        len(set(manifest_names)) == len(manifest_names),
        "duplicate tensor names in adapter manifest",
    )
    _require(
        header_tensor_names == manifest_names,
        f"header tensor order/set mismatch: {header_tensor_names} != {manifest_names}",
    )
    _validate_rank_and_pairs(manifest_specs, rank)

    recomputed_digest = _compute_manifest_digest(
        schema_version=schema_version,
        model_id=model_id,
        base_checkpoint_digest=base_digest,
        adapter_version=adapter_version,
        rank=rank,
        alpha=alpha,
        tensors=manifest_specs,
    )
    _require(
        recomputed_digest == manifest_digest,
        f"adapter manifest_digest mismatch: {recomputed_digest} != {manifest_digest}",
    )

    if expected_specs is not None:
        exp_names = [spec.name for spec in expected_specs]
        missing = sorted(set(exp_names) - set(manifest_names))
        extra = sorted(set(manifest_names) - set(exp_names))
        _require(not missing, f"missing expected tensor(s): {', '.join(missing)}")
        _require(not extra, f"unexpected extra tensor(s): {', '.join(extra)}")
        _require(
            manifest_names == exp_names,
            f"tensor order mismatch: {manifest_names} != {exp_names}",
        )
        for actual, exp in zip(manifest_specs, expected_specs, strict=True):
            _require(
                actual.shape == tuple(exp.shape),
                f"tensor {actual.name!r} shape mismatch: {actual.shape} != {tuple(exp.shape)}",
            )
            _require(
                actual.dtype == exp.dtype,
                f"tensor {actual.name!r} dtype mismatch: {actual.dtype} != {exp.dtype}",
            )

    loaded_tensors: dict[str, Tensor] = {}
    expected_offset = 0
    for spec in manifest_specs:
        entry = header[spec.name]
        _require(isinstance(entry, Mapping), f"header entry for {spec.name!r} must be a mapping")
        _require(
            entry.get("dtype") == EXPECTED_DTYPE,
            f"header dtype for {spec.name!r} must be F32, got {entry.get('dtype')!r}",
        )
        raw_header_shape = entry.get("shape")
        _require(
            isinstance(raw_header_shape, list)
            and all(
                isinstance(d, int) and not isinstance(d, bool) and d > 0 for d in raw_header_shape
            ),
            f"header shape for {spec.name!r} must be a list of positive ints",
        )
        _require(
            tuple(raw_header_shape) == spec.shape,
            f"header shape mismatch for {spec.name!r}: {raw_header_shape} != {list(spec.shape)}",
        )
        offsets = entry.get("data_offsets")
        _require(
            isinstance(offsets, list)
            and len(offsets) == 2
            and all(isinstance(v, int) and not isinstance(v, bool) for v in offsets),
            f"invalid data_offsets for {spec.name!r}",
        )
        start, end = offsets
        _require(
            start == expected_offset and end > start and end <= len(data_section),
            f"invalid/non-contiguous data_offsets {[start, end]} for {spec.name!r}",
        )
        expected_bytes = math.prod(spec.shape) * 4
        _require(
            end - start == expected_bytes and end - start == spec.nbytes,
            f"byte size mismatch for {spec.name!r}: {end - start} != {expected_bytes}",
        )
        slice_bytes = data_section[start:end]
        actual_sha = _sha256_bytes(slice_bytes)
        _require(
            actual_sha == spec.sha256,
            f"tensor {spec.name!r} sha256 mismatch: {actual_sha} != {spec.sha256}",
        )
        tensor = (
            torch.frombuffer(bytearray(slice_bytes), dtype=torch.float32)
            .reshape(spec.shape)
            .clone()
        )
        _require(
            bool(torch.isfinite(tensor).all().item()),
            f"tensor {spec.name!r} contains non-finite values",
        )
        loaded_tensors[spec.name] = tensor.to(device=device)
        expected_offset = end

    _require(
        expected_offset == len(data_section),
        (
            f"trailing bytes after last tensor: expected EOF at {expected_offset}, "
            f"got {len(data_section)}"
        ),
    )

    manifest = AdapterManifest(
        schema_version=schema_version,
        model_id=model_id,
        base_checkpoint_digest=base_digest,
        adapter_version=adapter_version,
        rank=rank,
        alpha=alpha,
        tensors=tuple(manifest_specs),
        manifest_digest=manifest_digest,
    )
    return AdapterArtifact(
        manifest=manifest,
        tensors=loaded_tensors,
        file_sha256=_sha256_bytes(raw),
    )


def load_adapter(
    path: str | Path,
    *,
    expected_base_digest: str,
    expected_adapter_version: str | None = None,
    expected_specs: Sequence[AdapterTensorSpec] | None = None,
    expected_model_id: str = MODEL_ID,
    device: str | torch.device = "cpu",
) -> AdapterArtifact:
    """Read, strictly validate, and load a MAGI-2 LoRA adapter safetensors file."""
    target = Path(path)
    _require(target.is_file(), f"adapter file not found: {target}")
    return deserialize_adapter_bytes(
        target.read_bytes(),
        expected_base_digest=expected_base_digest,
        expected_adapter_version=expected_adapter_version,
        expected_specs=expected_specs,
        expected_model_id=expected_model_id,
        device=device,
    )


def extract_lora_factors(module: nn.Module) -> dict[str, Tensor]:
    """Extract ordered FP32 LoRA factor parameters (names containing ``lora_``) from a module.

    Rejects any non-FP32 parameter instead of silently widening already-rounded values.
    """
    factors: dict[str, Tensor] = {}
    for name, param in module.named_parameters():
        if "lora_" not in name:
            continue
        _require(
            param.dtype == torch.float32,
            f"LoRA factor parameter {name!r} must be float32, got {param.dtype}",
        )
        factors[name] = param.detach().to(device="cpu").clone()
    _require(bool(factors), "module exposes no LoRA factor parameters matching 'lora_'")
    return dict(sorted(factors.items()))


def apply_lora_factors(module: nn.Module, tensors: Mapping[str, Tensor]) -> None:
    """Strictly load FP32 LoRA factor tensors into ``module`` matching names and shapes.

    Validates all factors before mutating any parameter so a failure leaves ``module``
    unchanged.
    """
    expected = {name: param for name, param in module.named_parameters() if "lora_" in name}
    missing = sorted(set(expected) - set(tensors))
    extra = sorted(set(tensors) - set(expected))
    _require(not missing, f"missing LoRA factor(s) for module: {', '.join(missing)}")
    _require(not extra, f"extra LoRA factor(s) for module: {', '.join(extra)}")
    for name, param in expected.items():
        src = tensors[name]
        _require(
            isinstance(src, Tensor) and src.dtype == torch.float32,
            f"factor {name!r} must be float32, got {getattr(src, 'dtype', type(src).__name__)}",
        )
        _require(
            tuple(src.shape) == tuple(param.shape),
            f"factor {name!r} shape mismatch: {tuple(src.shape)} != {tuple(param.shape)}",
        )
    with torch.no_grad():
        for name, param in expected.items():
            param.copy_(tensors[name].to(device=param.device, dtype=param.dtype))
