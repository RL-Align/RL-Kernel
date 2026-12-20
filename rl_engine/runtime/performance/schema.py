# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Schemas for warmed-up operator and end-to-end performance records."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Mapping

from rl_engine.runtime.semantic_registry import (
    JsonRecord,
    canonical_fingerprint,
    freeze_json,
    normalize_device,
    normalize_dtype,
)


class ExecutionPhase(str, Enum):
    TRAIN = "train"
    PREFILL = "prefill"
    DECODE = "decode"
    VERIFY = "verify"


class MeasurementScope(str, Enum):
    OPERATOR = "operator"
    END_TO_END = "end_to_end"


OPERATOR_RECORD_SCHEMA_VERSION = "rlkernel.runtime.performance.operator_record.v2"
E2E_RECORD_SCHEMA_VERSION = "rlkernel.runtime.performance.e2e_record.v1"


def _is_nonneg_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _is_pos_int(value: Any) -> bool:
    return _is_nonneg_int(value) and value >= 1


@dataclass(frozen=True)
class DeviceSoftwareIdentity(JsonRecord):
    """Reproducible hardware and software version identity for a measurement."""

    device_type: str
    device_model: str
    software_version: str
    driver_version: str = "unknown"
    torch_version: str = "unknown"

    def __post_init__(self) -> None:
        device_type = normalize_device(self.device_type)
        if not device_type or not self.device_model or not self.software_version:
            raise ValueError("device_type, device_model, and software_version must not be empty")
        object.__setattr__(self, "device_type", device_type)

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> DeviceSoftwareIdentity:
        return cls(**payload)


@dataclass(frozen=True)
class OperatorWorkloadKey(JsonRecord):
    """Lookup key binding an operator measurement to its exact configuration."""

    semantic_op: str
    phase: ExecutionPhase
    device_type: str
    device_model: str
    software_version: str
    dtype: str
    layout: str
    shape: tuple[int, ...]
    numerical_contract_id: str
    topology: Mapping[str, Any] = field(default_factory=dict)
    expert_token_counts: tuple[int, ...] | None = None
    speculative_draft_len: int | None = None

    def __post_init__(self) -> None:
        dims = tuple(self.shape)
        if not dims or any(not _is_nonneg_int(d) for d in dims):
            raise ValueError("shape must be a non-empty tuple of non-negative ints")
        device_type = normalize_device(self.device_type)
        dtype = normalize_dtype(self.dtype)
        if not all(
            (
                self.semantic_op,
                device_type,
                self.device_model,
                self.software_version,
                dtype,
                self.layout,
                self.numerical_contract_id,
            )
        ):
            raise ValueError(
                "semantic_op, device_type, device_model, software_version, dtype, "
                "layout, and numerical_contract_id must not be empty"
            )
        object.__setattr__(self, "phase", ExecutionPhase(self.phase))
        object.__setattr__(self, "device_type", device_type)
        object.__setattr__(self, "dtype", dtype)
        object.__setattr__(self, "shape", dims)
        object.__setattr__(self, "topology", freeze_json(self.topology))
        if self.expert_token_counts is not None:
            counts = tuple(self.expert_token_counts)
            if any(not _is_nonneg_int(count) for count in counts):
                raise ValueError("expert token counts must be nonnegative ints")
            object.__setattr__(self, "expert_token_counts", counts)
        if self.speculative_draft_len is not None and not _is_nonneg_int(
            self.speculative_draft_len
        ):
            raise ValueError("speculative draft length must be a nonnegative int")

    def to_dict(self) -> dict[str, Any]:
        data = super().to_dict()
        for key in ("expert_token_counts", "speculative_draft_len"):
            if data[key] is None:
                del data[key]
        return data

    @property
    def key_fingerprint(self) -> str:
        return canonical_fingerprint(self.to_dict())

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> OperatorWorkloadKey:
        data = dict(payload)
        data["shape"] = tuple(data["shape"])
        return cls(**data)


@dataclass(frozen=True)
class OperatorPerformanceRecord(JsonRecord):
    """Warmed-up operator latency and peak workspace measurement record."""

    workload: OperatorWorkloadKey
    backend_id: str
    descriptor_fingerprint: str
    implementation_fingerprint: str
    warmup_iterations: int
    measured_iterations: int
    synchronized: bool
    kernel_latency_ms: float
    peak_workspace_bytes: int | None = None
    peak_allocated_bytes: int | None = None
    scope: MeasurementScope = MeasurementScope.OPERATOR
    schema_version: str = OPERATOR_RECORD_SCHEMA_VERSION
    elapsed_latency_ms: float | None = None
    factory_options_fingerprint: str = ""

    def __post_init__(self) -> None:
        if self.schema_version != OPERATOR_RECORD_SCHEMA_VERSION:
            raise ValueError(
                f"unsupported operator performance record version {self.schema_version!r}"
            )
        if not isinstance(self.synchronized, bool):
            raise ValueError("synchronized must be a boolean")
        if self.workload.device_type != "cpu" and not self.synchronized:
            raise ValueError("accelerator measurements must be synchronized")
        if not (
            self.backend_id and self.descriptor_fingerprint and self.implementation_fingerprint
        ):
            raise ValueError(
                "backend_id, descriptor_fingerprint, and implementation_fingerprint "
                "must not be empty"
            )
        if not _is_pos_int(self.warmup_iterations) or not _is_pos_int(self.measured_iterations):
            raise ValueError("warmup_iterations and measured_iterations must be ints >= 1")
        if (
            not isinstance(self.kernel_latency_ms, (int, float))
            or isinstance(self.kernel_latency_ms, bool)
            or not math.isfinite(self.kernel_latency_ms)
            or self.kernel_latency_ms < 0
        ):
            raise ValueError("kernel_latency_ms must be finite and nonnegative")
        if self.elapsed_latency_ms is not None and (
            not math.isfinite(self.elapsed_latency_ms) or self.elapsed_latency_ms <= 0
        ):
            raise ValueError("elapsed_latency_ms must be finite and positive")
        workspace, allocated = self.peak_workspace_bytes, self.peak_allocated_bytes
        if any(size is not None and not _is_nonneg_int(size) for size in (workspace, allocated)):
            raise ValueError("observed memory sizes must be nonnegative ints")
        if MeasurementScope(self.scope) is not MeasurementScope.OPERATOR:
            raise ValueError("operator performance records must use MeasurementScope.OPERATOR")
        object.__setattr__(self, "scope", MeasurementScope.OPERATOR)

    @property
    def total_latency_ms(self) -> float:
        """Use wall time for ranking when the event timer cannot resolve the kernel."""
        if self.kernel_latency_ms == 0 and self.elapsed_latency_ms is not None:
            return self.elapsed_latency_ms
        return self.kernel_latency_ms

    @property
    def record_fingerprint(self) -> str:
        return canonical_fingerprint(self.to_dict(include_record_fingerprint=False))

    def to_dict(self, *, include_record_fingerprint: bool = True) -> dict[str, Any]:
        result = super().to_dict()
        result["total_latency_ms"] = self.total_latency_ms
        if include_record_fingerprint:
            result["record_fingerprint"] = self.record_fingerprint
        return result

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> OperatorPerformanceRecord:
        data = dict(payload)
        recorded_fp = data.pop("record_fingerprint", None)
        data.pop("total_latency_ms", None)
        data["workload"] = OperatorWorkloadKey.from_dict(data["workload"])
        record = cls(**data)
        if recorded_fp is not None and recorded_fp != record.record_fingerprint:
            raise ValueError("operator performance record fingerprint mismatch")
        return record


@dataclass(frozen=True)
class EndToEndPerformanceRecord(JsonRecord):
    """End-to-end step/rollout performance record kept separate from operator data."""

    workload_id: str
    model_id: str
    phase: ExecutionPhase
    device: DeviceSoftwareIdentity
    plan_fingerprint: str
    warmup_steps: int
    measured_steps: int
    step_latency_ms: float
    peak_allocated_bytes: int
    peak_reserved_bytes: int
    topology: Mapping[str, Any] = field(default_factory=dict)
    scope: MeasurementScope = MeasurementScope.END_TO_END
    schema_version: str = E2E_RECORD_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != E2E_RECORD_SCHEMA_VERSION:
            raise ValueError(
                f"unsupported end-to-end performance record version {self.schema_version!r}"
            )
        if (
            not _is_pos_int(self.warmup_steps)
            or not _is_pos_int(self.measured_steps)
            or not math.isfinite(self.step_latency_ms)
            or self.step_latency_ms <= 0
        ):
            raise ValueError("warmup_steps >= 1, measured_steps >= 1, finite step_latency_ms > 0")
        if (
            not _is_nonneg_int(self.peak_allocated_bytes)
            or not _is_nonneg_int(self.peak_reserved_bytes)
            or self.peak_reserved_bytes < self.peak_allocated_bytes
        ):
            raise ValueError("0 <= peak_allocated_bytes <= peak_reserved_bytes is required")
        if not (self.workload_id and self.model_id and self.plan_fingerprint):
            raise ValueError("workload_id, model_id, and plan_fingerprint must not be empty")
        if MeasurementScope(self.scope) is not MeasurementScope.END_TO_END:
            raise ValueError("end-to-end performance records must use MeasurementScope.END_TO_END")
        object.__setattr__(self, "phase", ExecutionPhase(self.phase))
        object.__setattr__(self, "scope", MeasurementScope.END_TO_END)
        object.__setattr__(self, "topology", freeze_json(self.topology))

    @property
    def record_fingerprint(self) -> str:
        return canonical_fingerprint(self.to_dict(include_record_fingerprint=False))

    def to_dict(self, *, include_record_fingerprint: bool = True) -> dict[str, Any]:
        result = super().to_dict()
        if include_record_fingerprint:
            result["record_fingerprint"] = self.record_fingerprint
        return result

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> EndToEndPerformanceRecord:
        data = dict(payload)
        recorded_fp = data.pop("record_fingerprint", None)
        data["device"] = DeviceSoftwareIdentity.from_dict(data["device"])
        record = cls(**data)
        if recorded_fp is not None and recorded_fp != record.record_fingerprint:
            raise ValueError("end-to-end performance record fingerprint mismatch")
        return record


__all__ = [
    "DeviceSoftwareIdentity",
    "E2E_RECORD_SCHEMA_VERSION",
    "EndToEndPerformanceRecord",
    "ExecutionPhase",
    "MeasurementScope",
    "OPERATOR_RECORD_SCHEMA_VERSION",
    "OperatorPerformanceRecord",
    "OperatorWorkloadKey",
]
