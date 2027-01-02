# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Versioned evidence schema and strict comparison primitives for MAGI-2 Preview.

Implements RFC #1114 row 04 (``evidence_schema``):
- Self-contained schema with zero model or reference-capture imports.
- Versioned ``manifest.json`` + ``trajectory.jsonl`` (and single-JSON) round-trip
  serialization with strict digest chaining.
- Strict trace validation rejecting malformed schemas, non-finite summaries,
  corrupted digests, truncated trajectories, and missing, duplicate, or out-of-order steps.
- Strict comparison primitives (:func:`compare_traces`, :func:`assert_traces_equal`)
  validating both traces by default, detecting model/profile identity mismatches,
  missing/duplicate steps, changed tensor hashes, and metadata drift, and reporting
  the first mismatching step and tensor key in execution order (with
  layer/operator/modality attribution; ``global_row`` and ``head`` are reserved schema
  fields for downstream per-row/per-head comparison rows).
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field, replace
from types import MappingProxyType
from typing import Any, Mapping, Sequence

import torch

SCHEMA_VERSION = "magi2-preview-evidence-v1"
DEFAULT_MODEL_ID = "magi2-preview-114b"
TRACE_CHAIN_SEED = SCHEMA_VERSION

SUPPORTED_MODALITIES = frozenset({"video", "audio", "text", "shared"})
SUPPORTED_DTYPES = frozenset(
    {
        "bool",
        "uint8",
        "int8",
        "int16",
        "int32",
        "int64",
        "float16",
        "bfloat16",
        "float32",
        "float64",
    }
)
_ZERO_DIGEST = "0" * 64
_HEX_DIGITS = frozenset("0123456789abcdef")


class EvidenceError(ValueError):
    """Raised when a MAGI-2 evidence manifest or trajectory trace is malformed."""


class TraceMismatchError(AssertionError):
    """Raised by :func:`assert_traces_equal` when two traces diverge."""

    def __init__(self, report: "MismatchReport") -> None:
        self.report = report
        super().__init__(report.message)


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise EvidenceError(message)


def _is_sha256(value: Any) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(c in _HEX_DIGITS for c in value)


def _require_sha256(value: Any, name: str) -> str:
    _require(_is_sha256(value), f"{name} must be a 64-character lowercase hex sha256")
    return value


def _require_nonempty_str(value: Any, name: str) -> str:
    _require(isinstance(value, str) and bool(value.strip()), f"{name} must be a non-empty string")
    return value


def _require_int(value: Any, name: str, *, minimum: int = 0) -> int:
    _require(
        isinstance(value, int) and not isinstance(value, bool) and value >= minimum,
        f"{name} must be an integer >= {minimum}",
    )
    return value


def _require_finite_float(value: Any, name: str) -> float:
    _require(
        isinstance(value, (int, float)) and not isinstance(value, bool),
        f"{name} must be a finite number",
    )
    try:
        val = float(value)
    except OverflowError as exc:
        raise EvidenceError(f"{name} must be finite, got {value!r}") from exc
    _require(math.isfinite(val), f"{name} must be finite, got {value!r}")
    return val


def _plain_json(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(k): _plain_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain_json(v) for v in value]
    return value


def _validate_json_mapping(value: Any, name: str) -> Mapping[str, Any]:
    _require(isinstance(value, Mapping), f"{name} must be a mapping")

    def _walk(node: Any) -> None:
        if isinstance(node, Mapping):
            for k, v in node.items():
                _require(isinstance(k, str), f"{name} keys must be strings")
                _walk(v)
        elif isinstance(node, (list, tuple)):
            for item in node:
                _walk(item)

    _walk(value)
    try:
        json.dumps(_plain_json(value), sort_keys=True, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise EvidenceError(f"{name} must be strictly JSON-serializable: {exc}") from exc
    return value


def _freeze_json(value: Any) -> Any:
    if isinstance(value, Mapping):
        return MappingProxyType({k: _freeze_json(v) for k, v in value.items()})
    if isinstance(value, (list, tuple)):
        return tuple(_freeze_json(v) for v in value)
    return value


def _freeze_mapping(value: Any, name: str) -> Mapping[str, Any]:
    _validate_json_mapping(value, name)
    return _freeze_json(value)


def _check_fields(data: Mapping[str, Any], *, fields: tuple[str, ...], context: str) -> None:
    _require(isinstance(data, Mapping), f"{context} must be a mapping")
    missing = sorted(set(fields) - set(data))
    if missing:
        raise EvidenceError(f"{context} missing required field(s): {', '.join(missing)}")
    extra = sorted(set(data) - set(fields))
    if extra:
        raise EvidenceError(f"{context} has unknown field(s): {', '.join(extra)}")


def _canonical_json(payload: Mapping[str, Any]) -> str:
    return json.dumps(_plain_json(payload), sort_keys=True, separators=(",", ":"), allow_nan=False)


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def tensor_digest(tensor: torch.Tensor, *, layout: str = "contiguous") -> str:
    """Compute a deterministic SHA256 digest over tensor dtype, shape, layout, and raw bytes."""
    _require(isinstance(tensor, torch.Tensor), "tensor_digest expects a torch.Tensor")
    _require_nonempty_str(layout, "layout")
    cpu = tensor.detach().to("cpu").contiguous()
    dtype_name = str(cpu.dtype).replace("torch.", "")
    _require(dtype_name in SUPPORTED_DTYPES, f"unsupported tensor dtype {dtype_name!r}")
    shape = tuple(int(dim) for dim in cpu.shape)
    header = f"{dtype_name}|{shape}|{layout}|".encode("utf-8")
    hasher = hashlib.sha256(header)
    hasher.update(cpu.reshape(-1).view(torch.uint8).numpy())
    return hasher.hexdigest()


@dataclass(frozen=True)
class TensorSummary:
    """Finite numerical summary for a traced tensor."""

    min_val: float
    max_val: float
    mean_val: float
    l2_norm: float
    nonfinite_count: int = 0

    def __post_init__(self) -> None:
        nonfinite = _require_int(self.nonfinite_count, "summary.nonfinite_count", minimum=0)
        _require(
            nonfinite == 0,
            f"non-finite summary detected: nonfinite_count={nonfinite}",
        )
        min_v = _require_finite_float(self.min_val, "summary.min_val")
        max_v = _require_finite_float(self.max_val, "summary.max_val")
        mean_v = _require_finite_float(self.mean_val, "summary.mean_val")
        l2_v = _require_finite_float(self.l2_norm, "summary.l2_norm")
        _require(l2_v >= 0.0, f"summary.l2_norm must be >= 0, got {l2_v}")
        _require(
            min_v <= max_v,
            f"summary.min_val ({min_v}) must be <= summary.max_val ({max_v})",
        )
        object.__setattr__(self, "min_val", min_v)
        object.__setattr__(self, "max_val", max_v)
        object.__setattr__(self, "mean_val", mean_v)
        object.__setattr__(self, "l2_norm", l2_v)

    @classmethod
    def from_tensor(cls, tensor: torch.Tensor) -> "TensorSummary":
        _require(isinstance(tensor, torch.Tensor), "TensorSummary.from_tensor expects torch.Tensor")
        cpu = tensor.detach().to("cpu").contiguous()
        dtype_name = str(cpu.dtype).replace("torch.", "")
        _require(dtype_name in SUPPORTED_DTYPES, f"unsupported tensor dtype {dtype_name!r}")
        if cpu.numel() == 0:
            return cls(min_val=0.0, max_val=0.0, mean_val=0.0, l2_norm=0.0, nonfinite_count=0)
        if cpu.is_floating_point():
            nonfinite_count = int((~torch.isfinite(cpu)).sum().item())
            _require(
                nonfinite_count == 0,
                f"tensor contains {nonfinite_count} non-finite value(s)",
            )
            f64 = cpu.to(torch.float64)
        else:
            nonfinite_count = 0
            f64 = cpu.to(torch.float64)
        return cls(
            min_val=float(f64.min().item()),
            max_val=float(f64.max().item()),
            mean_val=float(f64.mean().item()),
            l2_norm=float(torch.linalg.vector_norm(f64).item()),
            nonfinite_count=nonfinite_count,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "min_val": self.min_val,
            "max_val": self.max_val,
            "mean_val": self.mean_val,
            "l2_norm": self.l2_norm,
            "nonfinite_count": self.nonfinite_count,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any], *, context: str = "summary") -> "TensorSummary":
        _check_fields(
            data,
            fields=("min_val", "max_val", "mean_val", "l2_norm", "nonfinite_count"),
            context=context,
        )
        return cls(
            min_val=data["min_val"],
            max_val=data["max_val"],
            mean_val=data["mean_val"],
            l2_norm=data["l2_norm"],
            nonfinite_count=data["nonfinite_count"],
        )


@dataclass(frozen=True)
class TensorRecord:
    """Identity, metadata, SHA256 digest, and finite summary for one traced tensor."""

    key: str
    modality: str
    dtype: str
    shape: tuple[int, ...]
    layout: str
    sha256: str
    device: str
    summary: TensorSummary
    layer: int | None = None
    operator: str | None = None

    def __post_init__(self) -> None:
        _require_nonempty_str(self.key, "tensor.key")
        _require(
            isinstance(self.modality, str) and self.modality in SUPPORTED_MODALITIES,
            f"tensor {self.key!r} modality must be one of {sorted(SUPPORTED_MODALITIES)}, "
            f"got {self.modality!r}",
        )
        _require(
            isinstance(self.dtype, str) and self.dtype in SUPPORTED_DTYPES,
            f"tensor {self.key!r} has unsupported dtype {self.dtype!r}",
        )
        _require(
            isinstance(self.shape, tuple)
            and all(isinstance(d, int) and not isinstance(d, bool) and d >= 0 for d in self.shape),
            f"tensor {self.key!r} shape must be a tuple of non-negative integers",
        )
        _require_nonempty_str(self.layout, f"tensor {self.key!r} layout")
        _require_sha256(self.sha256, f"tensor {self.key!r} sha256")
        _require_nonempty_str(self.device, f"tensor {self.key!r} device")
        _require(
            isinstance(self.summary, TensorSummary),
            f"tensor {self.key!r} summary must be a TensorSummary",
        )
        if self.layer is not None:
            _require_int(self.layer, f"tensor {self.key!r} layer", minimum=0)
        if self.operator is not None:
            _require_nonempty_str(self.operator, f"tensor {self.key!r} operator")

    @classmethod
    def from_tensor(
        cls,
        tensor: torch.Tensor,
        *,
        key: str,
        modality: str,
        layout: str = "contiguous",
        device: str | None = None,
        layer: int | None = None,
        operator: str | None = None,
    ) -> "TensorRecord":
        _require(isinstance(tensor, torch.Tensor), "TensorRecord.from_tensor expects torch.Tensor")
        cpu = tensor.detach().to("cpu").contiguous()
        dtype_name = str(cpu.dtype).replace("torch.", "")
        return cls(
            key=key,
            modality=modality,
            dtype=dtype_name,
            shape=tuple(int(d) for d in cpu.shape),
            layout=layout,
            sha256=tensor_digest(cpu, layout=layout),
            device=device if device is not None else str(tensor.device),
            summary=TensorSummary.from_tensor(cpu),
            layer=layer,
            operator=operator,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "key": self.key,
            "modality": self.modality,
            "dtype": self.dtype,
            "shape": list(self.shape),
            "layout": self.layout,
            "sha256": self.sha256,
            "device": self.device,
            "summary": self.summary.to_dict(),
            "layer": self.layer,
            "operator": self.operator,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any], *, context: str = "tensor") -> "TensorRecord":
        _check_fields(
            data,
            fields=(
                "key",
                "modality",
                "dtype",
                "shape",
                "layout",
                "sha256",
                "device",
                "summary",
                "layer",
                "operator",
            ),
            context=context,
        )
        shape = data["shape"]
        _require(
            isinstance(shape, (list, tuple))
            and all(isinstance(d, int) and not isinstance(d, bool) and d >= 0 for d in shape),
            f"{context}.shape must contain non-negative integers",
        )
        summary_data = data["summary"]
        _require(isinstance(summary_data, Mapping), f"{context}.summary must be a mapping")
        return cls(
            key=data["key"],
            modality=data["modality"],
            dtype=data["dtype"],
            shape=tuple(shape),
            layout=data["layout"],
            sha256=data["sha256"],
            device=data["device"],
            summary=TensorSummary.from_dict(summary_data, context=f"{context}.summary"),
            layer=data["layer"],
            operator=data["operator"],
        )


@dataclass(frozen=True)
class EvidenceManifest:
    """Versioned ``manifest.json`` pinning model, profile, revisions, adapter, and runtime."""

    schema_version: str
    model_id: str
    profile: str
    code_revision: str
    weights_revision: str
    adapter_version: str
    runtime: Mapping[str, Any]
    scheduler_config: Mapping[str, Any]
    expected_steps: int | None = None
    manifest_digest: str = _ZERO_DIGEST

    def __post_init__(self) -> None:
        _require(
            self.schema_version == SCHEMA_VERSION,
            f"unsupported schema_version {self.schema_version!r}, expected {SCHEMA_VERSION!r}",
        )
        _require_nonempty_str(self.model_id, "manifest.model_id")
        _require_nonempty_str(self.profile, "manifest.profile")
        _require_nonempty_str(self.code_revision, "manifest.code_revision")
        _require_nonempty_str(self.weights_revision, "manifest.weights_revision")
        _require_nonempty_str(self.adapter_version, "manifest.adapter_version")
        object.__setattr__(self, "runtime", _freeze_mapping(self.runtime, "manifest.runtime"))
        object.__setattr__(
            self,
            "scheduler_config",
            _freeze_mapping(self.scheduler_config, "manifest.scheduler_config"),
        )
        if self.expected_steps is not None:
            _require_int(self.expected_steps, "manifest.expected_steps", minimum=1)
        _require_sha256(self.manifest_digest, "manifest.manifest_digest")

    def _payload_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "model_id": self.model_id,
            "profile": self.profile,
            "code_revision": self.code_revision,
            "weights_revision": self.weights_revision,
            "adapter_version": self.adapter_version,
            "runtime": _plain_json(self.runtime),
            "scheduler_config": _plain_json(self.scheduler_config),
            "expected_steps": self.expected_steps,
        }

    def compute_digest(self) -> str:
        return _sha256_text(_canonical_json(self._payload_dict()))

    def validate(self) -> None:
        expected = self.compute_digest()
        if self.manifest_digest != expected:
            raise EvidenceError(
                f"corrupted manifest_digest: expected {expected}, got {self.manifest_digest}"
            )

    @classmethod
    def create(
        cls,
        *,
        model_id: str = DEFAULT_MODEL_ID,
        profile: str,
        code_revision: str,
        weights_revision: str,
        adapter_version: str,
        runtime: Mapping[str, Any],
        scheduler_config: Mapping[str, Any],
        expected_steps: int | None = None,
    ) -> "EvidenceManifest":
        manifest = cls(
            schema_version=SCHEMA_VERSION,
            model_id=model_id,
            profile=profile,
            code_revision=code_revision,
            weights_revision=weights_revision,
            adapter_version=adapter_version,
            runtime=runtime,
            scheduler_config=scheduler_config,
            expected_steps=expected_steps,
            manifest_digest=_ZERO_DIGEST,
        )
        return replace(manifest, manifest_digest=manifest.compute_digest())

    def to_dict(self) -> dict[str, Any]:
        payload = self._payload_dict()
        payload["manifest_digest"] = self.manifest_digest
        return payload

    def to_json(self) -> str:
        return _canonical_json(self.to_dict())

    @classmethod
    def from_dict(cls, data: Mapping[str, Any], *, validate: bool = True) -> "EvidenceManifest":
        _check_fields(
            data,
            fields=(
                "schema_version",
                "model_id",
                "profile",
                "code_revision",
                "weights_revision",
                "adapter_version",
                "runtime",
                "scheduler_config",
                "expected_steps",
                "manifest_digest",
            ),
            context="manifest",
        )
        manifest = cls(
            schema_version=data["schema_version"],
            model_id=data["model_id"],
            profile=data["profile"],
            code_revision=data["code_revision"],
            weights_revision=data["weights_revision"],
            adapter_version=data["adapter_version"],
            runtime=data["runtime"],
            scheduler_config=data["scheduler_config"],
            expected_steps=data["expected_steps"],
            manifest_digest=data["manifest_digest"],
        )
        if validate:
            manifest.validate()
        return manifest

    @classmethod
    def from_json(cls, text: str, *, validate: bool = True) -> "EvidenceManifest":
        try:
            data = json.loads(text)
        except json.JSONDecodeError as exc:
            raise EvidenceError(f"invalid manifest JSON: {exc}") from exc
        return cls.from_dict(data, validate=validate)


@dataclass(frozen=True)
class StepRecord:
    """One line of ``trajectory.jsonl`` recording per-step tensor and scheduler digests.

    ``tensors`` preserves tensor execution/insertion order. Serialized JSON stores
    ``tensors`` as an ordered list so execution order survives JSON round-trips
    even under canonical ``sort_keys=True`` hashing.
    """

    step: int
    timestep: int
    tensors: Mapping[str, TensorRecord] | Sequence[TensorRecord]
    scheduler_state: Mapping[str, Any] = field(default_factory=dict)
    step_digest: str = _ZERO_DIGEST

    def __post_init__(self) -> None:
        _require_int(self.step, "step", minimum=0)
        _require_int(self.timestep, "timestep", minimum=0)
        normalized: dict[str, TensorRecord] = {}
        if isinstance(self.tensors, Mapping):
            _require(bool(self.tensors), f"step {self.step} tensors must be non-empty")
            for key, record in self.tensors.items():
                _require(
                    isinstance(key, str) and bool(key),
                    f"step {self.step} tensor key invalid",
                )
                _require(
                    isinstance(record, TensorRecord),
                    f"step {self.step} tensor {key!r} must be a TensorRecord",
                )
                _require(
                    record.key == key,
                    f"step {self.step} tensor key {key!r} does not match record.key {record.key!r}",
                )
                normalized[key] = record
        elif isinstance(self.tensors, Sequence) and not isinstance(self.tensors, (str, bytes)):
            _require(bool(self.tensors), f"step {self.step} tensors must be non-empty")
            for idx, record in enumerate(self.tensors):
                _require(
                    isinstance(record, TensorRecord),
                    f"step {self.step} tensors[{idx}] must be a TensorRecord",
                )
                _require(
                    record.key not in normalized,
                    f"step {self.step} has duplicate tensor key {record.key!r}",
                )
                normalized[record.key] = record
        else:
            raise EvidenceError(
                f"step {self.step} tensors must be a non-empty mapping or sequence of TensorRecord"
            )
        object.__setattr__(self, "tensors", MappingProxyType(normalized))
        object.__setattr__(
            self,
            "scheduler_state",
            _freeze_mapping(self.scheduler_state, f"step {self.step} scheduler_state"),
        )
        _require_sha256(self.step_digest, f"step {self.step} step_digest")

    def _payload_dict(self) -> dict[str, Any]:
        return {
            "step": self.step,
            "timestep": self.timestep,
            "tensors": [record.to_dict() for record in self.tensors.values()],
            "scheduler_state": _plain_json(self.scheduler_state),
        }

    def compute_chained_digest(self, previous_digest: str) -> str:
        return _sha256_text(f"{previous_digest}\n{_canonical_json(self._payload_dict())}")

    def to_dict(self) -> dict[str, Any]:
        payload = self._payload_dict()
        payload["step_digest"] = self.step_digest
        return payload

    @classmethod
    def from_dict(cls, data: Mapping[str, Any], *, context: str = "step") -> "StepRecord":
        _check_fields(
            data,
            fields=("step", "timestep", "tensors", "scheduler_state", "step_digest"),
            context=context,
        )
        tensors_raw = data["tensors"]
        _require(
            isinstance(tensors_raw, list),
            f"{context}.tensors must be an ordered list of tensor records",
        )
        records = [
            TensorRecord.from_dict(val, context=f"{context}.tensors[{i}]")
            for i, val in enumerate(tensors_raw)
        ]
        return cls(
            step=data["step"],
            timestep=data["timestep"],
            tensors=records,
            scheduler_state=data["scheduler_state"],
            step_digest=data["step_digest"],
        )


@dataclass(frozen=True)
class EvidenceTrace:
    """Complete sealed MAGI-2 Preview evidence trace (manifest + step chain)."""

    manifest: EvidenceManifest
    steps: tuple[StepRecord, ...]
    trace_digest: str = _ZERO_DIGEST

    def __post_init__(self) -> None:
        _require(isinstance(self.manifest, EvidenceManifest), "trace.manifest must be a Manifest")
        _require(
            isinstance(self.steps, tuple) and all(isinstance(s, StepRecord) for s in self.steps),
            "trace.steps must be a tuple of StepRecord instances",
        )
        _require_sha256(self.trace_digest, "trace.trace_digest")

    def compute_trace_digest(self) -> str:
        payload = {
            "manifest_digest": self.manifest.manifest_digest,
            "step_digests": [step.step_digest for step in self.steps],
        }
        return _sha256_text(_canonical_json(payload))

    @staticmethod
    def _chain_seed(manifest_digest: str) -> str:
        """Bind the step digest chain cryptographically to its manifest."""
        return f"{TRACE_CHAIN_SEED}:{manifest_digest}"

    def validate(self, *, require_contiguous_steps: bool = True) -> None:
        """Validate manifest, step count, step uniqueness/contiguity, and digest chain."""
        self.manifest.validate()
        _require(len(self.steps) > 0, "trace must contain at least one step")
        _require(
            self.manifest.expected_steps is not None,
            "manifest.expected_steps must be set on a sealed trace",
        )
        if len(self.steps) != self.manifest.expected_steps:
            raise EvidenceError(
                f"incomplete or truncated trace: manifest expects "
                f"{self.manifest.expected_steps} step(s), got {len(self.steps)}"
            )

        seen: set[int] = set()
        previous = self._chain_seed(self.manifest.manifest_digest)
        for idx, step in enumerate(self.steps):
            if step.step in seen:
                raise EvidenceError(f"duplicate step index detected: step={step.step}")
            seen.add(step.step)
            if require_contiguous_steps and step.step != idx:
                raise EvidenceError(
                    f"missing or out-of-order step at position {idx}: "
                    f"expected step={idx}, got step={step.step}"
                )
            expected_step_digest = step.compute_chained_digest(previous)
            if step.step_digest != expected_step_digest:
                raise EvidenceError(
                    f"corrupted step_digest at step={step.step}: "
                    f"expected {expected_step_digest}, got {step.step_digest}"
                )
            previous = step.step_digest

        expected_trace = self.compute_trace_digest()
        if self.trace_digest != expected_trace:
            raise EvidenceError(
                f"corrupted trace_digest: expected {expected_trace}, got {self.trace_digest}"
            )

    @classmethod
    def create(
        cls,
        *,
        manifest: EvidenceManifest,
        steps: Sequence[StepRecord],
        require_contiguous_steps: bool = True,
    ) -> "EvidenceTrace":
        manifest.validate()
        _require(len(steps) > 0, "trace must contain at least one step")
        if manifest.expected_steps is None:
            sealed_manifest = replace(manifest, expected_steps=len(steps))
            manifest = replace(sealed_manifest, manifest_digest=sealed_manifest.compute_digest())
        elif manifest.expected_steps != len(steps):
            raise EvidenceError(
                f"manifest.expected_steps ({manifest.expected_steps}) does not match "
                f"provided step count ({len(steps)})"
            )
        sealed_steps: list[StepRecord] = []
        previous = cls._chain_seed(manifest.manifest_digest)
        for step in steps:
            _require(isinstance(step, StepRecord), "steps must contain StepRecord instances")
            digest = step.compute_chained_digest(previous)
            sealed = replace(step, step_digest=digest)
            sealed_steps.append(sealed)
            previous = digest
        trace = cls(manifest=manifest, steps=tuple(sealed_steps), trace_digest=_ZERO_DIGEST)
        trace = replace(trace, trace_digest=trace.compute_trace_digest())
        trace.validate(require_contiguous_steps=require_contiguous_steps)
        return trace

    def to_dict(self) -> dict[str, Any]:
        return {
            "manifest": self.manifest.to_dict(),
            "steps": [step.to_dict() for step in self.steps],
            "trace_digest": self.trace_digest,
        }

    def to_json(self) -> str:
        return _canonical_json(self.to_dict())

    def to_manifest_json(self) -> str:
        return self.manifest.to_json()

    def to_trajectory_jsonl(self) -> str:
        return "\n".join(_canonical_json(step.to_dict()) for step in self.steps) + "\n"

    @classmethod
    def from_dict(
        cls,
        data: Mapping[str, Any],
        *,
        validate: bool = True,
        require_contiguous_steps: bool = True,
    ) -> "EvidenceTrace":
        _check_fields(data, fields=("manifest", "steps", "trace_digest"), context="trace")
        _require(isinstance(data["manifest"], Mapping), "trace.manifest must be a mapping")
        _require(isinstance(data["steps"], list), "trace.steps must be a list")
        manifest = EvidenceManifest.from_dict(data["manifest"], validate=validate)
        steps = tuple(
            StepRecord.from_dict(entry, context=f"trace.steps[{i}]")
            for i, entry in enumerate(data["steps"])
        )
        trace = cls(manifest=manifest, steps=steps, trace_digest=data["trace_digest"])
        if validate:
            trace.validate(require_contiguous_steps=require_contiguous_steps)
        return trace

    @classmethod
    def from_json(
        cls,
        text: str,
        *,
        validate: bool = True,
        require_contiguous_steps: bool = True,
    ) -> "EvidenceTrace":
        try:
            data = json.loads(text)
        except json.JSONDecodeError as exc:
            raise EvidenceError(f"invalid trace JSON: {exc}") from exc
        return cls.from_dict(
            data,
            validate=validate,
            require_contiguous_steps=require_contiguous_steps,
        )

    @classmethod
    def from_manifest_and_jsonl(
        cls,
        manifest_text: str,
        trajectory_jsonl: str,
        *,
        validate: bool = True,
        require_contiguous_steps: bool = True,
    ) -> "EvidenceTrace":
        manifest = EvidenceManifest.from_json(manifest_text, validate=validate)
        steps: list[StepRecord] = []
        for line_no, raw_line in enumerate(trajectory_jsonl.splitlines(), start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                entry = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise EvidenceError(f"invalid trajectory JSONL at line {line_no}: {exc}") from exc
            steps.append(StepRecord.from_dict(entry, context=f"trajectory.jsonl:{line_no}"))
        trace = cls(manifest=manifest, steps=tuple(steps), trace_digest=_ZERO_DIGEST)
        trace = replace(trace, trace_digest=trace.compute_trace_digest())
        if validate:
            trace.validate(require_contiguous_steps=require_contiguous_steps)
        return trace


@dataclass(frozen=True)
class MismatchReport:
    """Structured result of strictly comparing two MAGI-2 Preview evidence traces.

    ``global_row`` and ``head`` are reserved optional attribution fields populated by
    downstream per-row / per-head localization rows; schema-level comparison leaves them
    as ``None``.
    """

    matched: bool
    kind: str
    message: str
    step: int | None = None
    tensor_key: str | None = None
    modality: str | None = None
    layer: int | None = None
    operator: str | None = None
    global_row: int | None = None
    head: int | None = None
    expected: Any = None
    actual: Any = None


def _compare_identities(
    expected: EvidenceManifest,
    actual: EvidenceManifest,
    *,
    require_same_runtime: bool,
) -> MismatchReport | None:
    if expected.schema_version != actual.schema_version:
        return MismatchReport(
            matched=False,
            kind="schema_mismatch",
            message=(
                f"schema_version mismatch: expected {expected.schema_version!r}, "
                f"got {actual.schema_version!r}"
            ),
            expected=expected.schema_version,
            actual=actual.schema_version,
        )
    identity_fields = (
        ("model_id", expected.model_id, actual.model_id),
        ("profile", expected.profile, actual.profile),
        ("code_revision", expected.code_revision, actual.code_revision),
        ("weights_revision", expected.weights_revision, actual.weights_revision),
        ("adapter_version", expected.adapter_version, actual.adapter_version),
    )
    for field_name, exp_val, act_val in identity_fields:
        if exp_val != act_val:
            return MismatchReport(
                matched=False,
                kind="identity_mismatch",
                message=f"manifest.{field_name} mismatch: expected {exp_val!r}, got {act_val!r}",
                expected=exp_val,
                actual=act_val,
            )
    if _plain_json(expected.scheduler_config) != _plain_json(actual.scheduler_config):
        return MismatchReport(
            matched=False,
            kind="identity_mismatch",
            message="manifest.scheduler_config mismatch",
            expected=_plain_json(expected.scheduler_config),
            actual=_plain_json(actual.scheduler_config),
        )
    if require_same_runtime and _plain_json(expected.runtime) != _plain_json(actual.runtime):
        return MismatchReport(
            matched=False,
            kind="identity_mismatch",
            message="manifest.runtime mismatch under require_same_runtime=True",
            expected=_plain_json(expected.runtime),
            actual=_plain_json(actual.runtime),
        )
    return None


def _first_step_sequence_mismatch(
    expected_steps: tuple[StepRecord, ...],
    actual_steps: tuple[StepRecord, ...],
) -> MismatchReport | None:
    # Detect duplicate step indices in actual before alignment.
    seen_actual: set[int] = set()
    for step_rec in actual_steps:
        if step_rec.step in seen_actual:
            return MismatchReport(
                matched=False,
                kind="step_sequence_mismatch",
                step=step_rec.step,
                message=f"duplicate step {step_rec.step} in actual trace",
                expected="unique step indices",
                actual=step_rec.step,
            )
        seen_actual.add(step_rec.step)

    min_len = min(len(expected_steps), len(actual_steps))
    for i in range(min_len):
        exp_s = expected_steps[i].step
        act_s = actual_steps[i].step
        if exp_s != act_s:
            return MismatchReport(
                matched=False,
                kind="step_sequence_mismatch",
                step=min(exp_s, act_s),
                message=f"step sequence diverged at index {i}: expected step {exp_s}, got {act_s}",
                expected=exp_s,
                actual=act_s,
            )
    if len(expected_steps) != len(actual_steps):
        first_missing = (
            expected_steps[min_len].step
            if len(expected_steps) > len(actual_steps)
            else actual_steps[min_len].step
        )
        return MismatchReport(
            matched=False,
            kind="step_sequence_mismatch",
            step=first_missing,
            message=(
                f"step count mismatch starting at step {first_missing}: "
                f"expected {len(expected_steps)} step(s), got {len(actual_steps)}"
            ),
            expected=len(expected_steps),
            actual=len(actual_steps),
        )
    return None


def compare_traces(
    expected: EvidenceTrace,
    actual: EvidenceTrace,
    *,
    require_same_runtime: bool = False,
    validate: bool = True,
    require_contiguous_steps: bool = True,
) -> MismatchReport:
    """Strictly compare two traces and report the first mismatching step and tensor key.

    By default ``validate=True`` validates both traces (manifest digest, expected step
    count, step digest chain, and trace digest) before comparison so tampered summaries
    or truncated/unsealed traces are rejected up front. Pass ``validate=False`` to opt
    out for structural-only inspection. Tensor equality is decided by ``sha256`` and
    structural metadata (excluding ``summary``, since CPU ``mean_val`` reduction order
    can vary across thread counts for byte-identical tensors), and tensor keys within a
    step are checked in recorded execution order.
    """
    if validate:
        expected.validate(require_contiguous_steps=require_contiguous_steps)
        actual.validate(require_contiguous_steps=require_contiguous_steps)
    id_mismatch = _compare_identities(
        expected.manifest,
        actual.manifest,
        require_same_runtime=require_same_runtime,
    )
    if id_mismatch is not None:
        return id_mismatch

    seq_mismatch = _first_step_sequence_mismatch(expected.steps, actual.steps)
    if seq_mismatch is not None:
        return seq_mismatch

    for exp_step, act_step in zip(expected.steps, actual.steps, strict=True):
        if exp_step.timestep != act_step.timestep:
            return MismatchReport(
                matched=False,
                kind="scheduler_state_mismatch",
                step=exp_step.step,
                message=(
                    f"step {exp_step.step} timestep mismatch: "
                    f"expected {exp_step.timestep}, got {act_step.timestep}"
                ),
                expected=exp_step.timestep,
                actual=act_step.timestep,
            )

        ordered_keys = list(dict.fromkeys((*exp_step.tensors.keys(), *act_step.tensors.keys())))
        for key in ordered_keys:
            if key not in act_step.tensors:
                rec = exp_step.tensors[key]
                return MismatchReport(
                    matched=False,
                    kind="missing_tensor_key",
                    step=exp_step.step,
                    tensor_key=key,
                    modality=rec.modality,
                    layer=rec.layer,
                    operator=rec.operator,
                    message=f"step {exp_step.step} missing tensor key {key!r}",
                    expected=key,
                    actual=None,
                )
            if key not in exp_step.tensors:
                rec = act_step.tensors[key]
                return MismatchReport(
                    matched=False,
                    kind="extra_tensor_key",
                    step=exp_step.step,
                    tensor_key=key,
                    modality=rec.modality,
                    layer=rec.layer,
                    operator=rec.operator,
                    message=f"step {exp_step.step} has unexpected tensor key {key!r}",
                    expected=None,
                    actual=key,
                )

            exp_t = exp_step.tensors[key]
            act_t = act_step.tensors[key]
            for meta_field in ("modality", "dtype", "shape", "layout", "layer", "operator"):
                ev = getattr(exp_t, meta_field)
                av = getattr(act_t, meta_field)
                if ev != av:
                    return MismatchReport(
                        matched=False,
                        kind="tensor_metadata_mismatch",
                        step=exp_step.step,
                        tensor_key=key,
                        modality=exp_t.modality,
                        layer=exp_t.layer,
                        operator=exp_t.operator,
                        message=(
                            f"step {exp_step.step} tensor {key!r} {meta_field} mismatch: "
                            f"expected {ev!r}, got {av!r}"
                        ),
                        expected=ev,
                        actual=av,
                    )
            if exp_t.sha256 != act_t.sha256:
                return MismatchReport(
                    matched=False,
                    kind="tensor_digest_mismatch",
                    step=exp_step.step,
                    tensor_key=key,
                    modality=exp_t.modality,
                    layer=exp_t.layer,
                    operator=exp_t.operator,
                    message=(
                        f"step {exp_step.step} tensor {key!r} sha256 mismatch: "
                        f"expected {exp_t.sha256}, got {act_t.sha256}"
                    ),
                    expected=exp_t.sha256,
                    actual=act_t.sha256,
                )

        if _plain_json(exp_step.scheduler_state) != _plain_json(act_step.scheduler_state):
            return MismatchReport(
                matched=False,
                kind="scheduler_state_mismatch",
                step=exp_step.step,
                message=f"step {exp_step.step} scheduler_state mismatch",
                expected=_plain_json(exp_step.scheduler_state),
                actual=_plain_json(act_step.scheduler_state),
            )

    return MismatchReport(matched=True, kind="ok", message="traces match exactly")


def assert_traces_equal(
    expected: EvidenceTrace,
    actual: EvidenceTrace,
    *,
    require_same_runtime: bool = False,
    validate: bool = True,
    require_contiguous_steps: bool = True,
) -> None:
    """Assert two evidence traces match strictly, raising :class:`TraceMismatchError` otherwise."""
    report = compare_traces(
        expected,
        actual,
        require_same_runtime=require_same_runtime,
        validate=validate,
        require_contiguous_steps=require_contiguous_steps,
    )
    if not report.matched:
        raise TraceMismatchError(report)


@dataclass(frozen=True)
class StreamTrajectory:
    """One unbatched engine stream, including the final latent after the last step."""

    latents: torch.Tensor
    velocities: torch.Tensor
    timesteps: torch.Tensor
    step_sizes: torch.Tensor
    seed: int

    def validate(self, stream: str) -> None:
        _require_int(self.seed, f"{stream}.seed")
        for t in (self.latents, self.velocities, self.timesteps, self.step_sizes):
            _require(
                isinstance(t, torch.Tensor) and t.dtype == torch.float32,
                f"{stream} requires FP32 tensors",
            )
        n = self.timesteps.numel()
        _require(
            n > 0 and self.timesteps.shape == self.step_sizes.shape == (n,),
            f"{stream} needs one timestep and step size per step",
        )
        shape = self.latents.shape
        valid = (
            len(shape) == 5 and shape[1] == 48
            if stream == "video"
            else len(shape) == 3 and shape[2] == 64
        )
        _require(
            valid
            and min(shape) > 0
            and shape[0] == n + 1
            and self.velocities.shape == (n, *shape[1:]),
            f"Invalid {stream} latents or velocities",
        )


@dataclass(frozen=True)
class BaseTrajectory:
    """Raw 482B response tensors kept outside the JSON evidence.

    Use the per-request SGLang pos_cond_kwargs, after the response builder
    removes the batch axis. Seal before publishing. Retain the tensors to
    localize a replay mismatch without storing per-token hashes.
    """

    pos_cond_kwargs: Mapping[str, Any]
    video: StreamTrajectory
    audio: StreamTrajectory
    manifest: EvidenceManifest

    def _packed(self):
        self.video.validate("video")
        self.audio.validate("audio")
        _require(len(self.video.timesteps) == len(self.audio.timesteps), "Different stream lengths")
        _require(isinstance(self.pos_cond_kwargs, Mapping), "Missing MAGI-2 conditioning")
        packed = self.pos_cond_kwargs.get("magi2_packed_sequence")
        _require(isinstance(packed, Mapping), "Missing magi2_packed_sequence")
        keys = ("coords", "modality", "time_ids", "static_rows", "text")
        _require(
            all(isinstance(packed.get(k), torch.Tensor) for k in keys),
            "Incomplete magi2_packed_sequence",
        )
        v = self.video.latents[0, 0].numel()
        a = self.audio.latents.shape[1]
        _require(
            packed["coords"].dtype == packed["static_rows"].dtype == torch.float32
            and packed["text"].is_floating_point(),
            "Invalid packed tensor dtype",
        )
        m = packed["modality"]
        n = m.numel()
        valid = _require_int(packed.get("valid"), "valid")
        _require(
            v + a <= valid <= n and m.shape == packed["time_ids"].shape == (n,),
            "Invalid packed length",
        )
        _require(
            packed["coords"].shape == (n, 10) and packed["static_rows"].shape == (n - v - a, 64),
            "Invalid coordinates or static rows",
        )
        _require(
            m.dtype == packed["time_ids"].dtype == torch.int64
            and ((m >= 0) & (m <= 2)).all().item(),
            "Invalid modality ids",
        )
        _require(
            (m[:v] == 0).all().item()
            and (m[v : v + a] == 1).all().item()
            and (m[valid:] == 2).all().item(),
            "Invalid packed targets or padding",
        )
        # SGLang assigns clean time before it tags reference audio/video
        # (base_denoising.py at 9fb295044974). Only padding must be text.
        _require(
            torch.equal(m[: v + a], packed["time_ids"][: v + a])
            and (packed["time_ids"][v + a :] == 2).all().item(),
            "Invalid target or static time ids",
        )
        _require(packed["text"].shape == ((m == 2).sum().item(), 5120), "Invalid packed text")
        return {k: packed[k] for k in keys}, valid

    def _rows(self, i, packed):
        if i == 0:
            for name, tensor in packed.items():
                yield "shared", name, tensor
        # Both velocities depend on both streams' inputs.
        streams = (("video", self.video), ("audio", self.audio))
        for name, stream in streams:
            yield name, "timestep", stream.timesteps[i : i + 1]
            yield name, "step_size", stream.step_sizes[i : i + 1]
            yield name, "latent", stream.latents[i]
        for name, stream in streams:
            yield name, "velocity", stream.velocities[i]
        if i == len(self.video.timesteps) - 1:
            for name, stream in streams:
                yield name, "final_latent", stream.latents[-1]

    def seal(self) -> EvidenceTrace:
        packed, valid = self._packed()
        self.manifest.validate()
        _require(self.manifest.model_id == "magi2-482b", "Expected a 482B manifest")
        _require_nonempty_str(self.manifest.runtime.get("quality"), "quality")
        for key in ("sp_size", "ep_size"):
            _require_int(self.manifest.runtime.get(key), key, minimum=1)
        steps = []
        for i in range(len(self.video.timesteps)):
            records = [
                TensorRecord.from_tensor(t, key=f"{stream}.{field}", modality=stream)
                for stream, field, t in self._rows(i, packed)
            ]
            # The Preview schema has one integer timestep slot. Use the ordinal
            # here and retain both FP32 times above, without quantizing either.
            steps.append(
                StepRecord(
                    step=i,
                    timestep=i,
                    tensors=records,
                    scheduler_state={
                        "valid": valid,
                        "video_seed": self.video.seed,
                        "audio_seed": self.audio.seed,
                    },
                )
            )
        return EvidenceTrace.create(manifest=self.manifest, steps=steps)

    def compare(self, other: BaseTrajectory) -> MismatchReport:
        """Locate the first changed token within its stream, or the packed field."""
        result = compare_traces(self.seal(), other.seal(), require_same_runtime=True)
        if (
            result.kind != "tensor_digest_mismatch"
            or result.step is None
            or result.tensor_key is None
        ):
            return result
        stream, field = result.tensor_key.split(".", 1)
        if field in ("step_size", "timestep"):
            return result

        def tokens(traj):
            for name, key, t in traj._rows(
                result.step, traj.pos_cond_kwargs["magi2_packed_sequence"]
            ):
                if (name, key) == (stream, field):
                    if name == "video":
                        t = t.flatten(1).T
                    t = t.detach().cpu().contiguous()
                    return t.reshape(len(t), 1 if t.ndim == 1 else t.shape[1]).view(torch.uint8)
            raise EvidenceError("Missing tensor for mismatch localization")

        a, b = tokens(self), tokens(other)
        if a.shape != b.shape:
            return result
        indices = (a != b).any(dim=1).nonzero()
        return replace(result, global_row=int(indices[0, 0])) if len(indices) else result


__all__ = [
    "BaseTrajectory",
    "StreamTrajectory",
    "DEFAULT_MODEL_ID",
    "EvidenceError",
    "EvidenceManifest",
    "EvidenceTrace",
    "MismatchReport",
    "SCHEMA_VERSION",
    "SUPPORTED_DTYPES",
    "SUPPORTED_MODALITIES",
    "StepRecord",
    "TRACE_CHAIN_SEED",
    "TensorRecord",
    "TensorSummary",
    "TraceMismatchError",
    "assert_traces_equal",
    "compare_traces",
    "tensor_digest",
]
