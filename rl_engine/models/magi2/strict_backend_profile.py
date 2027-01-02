# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Strict backend profile and runtime readback contract for MAGI-2 Preview.

Implements RFC #1114 row 05 (``strict_backend_profile``):
- Defines versioned CUDA and ROCm strict backend profiles for MAGI-2 Preview
  without claiming cross-vendor byte identity.
- Validates requested vs actual backend IDs, dtypes, topologies (including rank
  order), operator/layer shapes, runtime determinism switches, and fallback state
  through an injectable :class:`RuntimeReadbackProvider` contract.
- Fails closed **before** evidence comparison whenever an unknown shape, unknown
  topology, mismatched platform/profile, determinism drift, backend/dtype drift,
  silent fallback, or unapproved fallback is observed.
- Produces JSON-serializable :class:`StrictReadbackReport` records that attach
  directly to Row 04 :class:`~rl_engine.models.magi2.evidence.EvidenceManifest`
  ``runtime`` metadata and gate :func:`compare_traces_under_strict_profile`.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Protocol, runtime_checkable

import torch

from rl_engine.models.magi2.checkpoint_identity import (
    MODEL_ID,
    PREVIEW_HEAD_DIM,
    PREVIEW_HIDDEN_SIZE,
    PREVIEW_MHC_NUM_STREAMS,
    PREVIEW_MOE_NUM_EXPERTS,
    PREVIEW_MOE_NUM_HEADS,
    PREVIEW_MOE_TOP_K,
    PREVIEW_NUM_QUERY_GROUPS,
    PREVIEW_PARAMS_DTYPE,
    SANDAI_CODE_REVISION,
    SANDAI_WEIGHTS_REVISION,
)
from rl_engine.models.magi2.evidence import (
    SUPPORTED_DTYPES,
    EvidenceManifest,
    EvidenceTrace,
    MismatchReport,
    assert_traces_equal,
    compare_traces,
)

PROFILE_SCHEMA_VERSION = "magi2-preview-backend-profile-v1"
CUDA_STRICT_PROFILE_ID = "magi2-preview-cuda-bf16-strict-v1"
ROCM_STRICT_PROFILE_ID = "magi2-preview-rocm-bf16-strict-v1"
SUPPORTED_PLATFORMS = frozenset({"cuda", "rocm"})

DETERMINISTIC_CUBLAS_WORKSPACE_CONFIG = ":4096:8"
VALID_CUBLAS_WORKSPACE_CONFIGS = frozenset({":4096:8", ":16:8"})

# Canonical WS1/WS2 operator names governed by the MAGI-2 strict profile.
MAGI2_OPERATORS: tuple[str, ...] = (
    "det_gemm",
    "modal_dense_swiglu7",
    "mhc_sinkhorn",
    "attention_io_transforms",
    "varlen_sink_attention",
    "mh_moe_router",
    "routed_expert_swiglu7",
    "slot_accumulation",
    "fp32_io_adapters",
)

# Approved (world_size, cp_size, ep_size) topologies for MAGI-2 Preview gates:
# - (1, 1, 1): single-device WS1 / reduced chain
# - (2, 2, 1), (2, 1, 2), (2, 2, 2): 2-GPU isolated CP/EP and combined gates
# - (4, 4, 1), (4, 1, 4), (4, 4, 4): 4-GPU isolated CP/EP and combined gates
# - (8, 8, 8): full 8-GPU CP8/EP8 node target
APPROVED_MAGI2_TOPOLOGIES: tuple[tuple[int, int, int], ...] = (
    (1, 1, 1),
    (2, 2, 1),
    (2, 1, 2),
    (2, 2, 2),
    (4, 4, 1),
    (4, 1, 4),
    (4, 4, 4),
    (8, 8, 8),
)

_DTYPE_ALIASES = MappingProxyType(
    {
        "bf16": "bfloat16",
        "fp32": "float32",
        "fp16": "float16",
        "fp64": "float64",
    }
)


class StrictBackendProfileError(ValueError):
    """Raised fail-closed when a strict profile, readback, or pre-compare check fails."""

    def __init__(self, message: str, *, violations: tuple[str, ...] = ()) -> None:
        self.violations = tuple(violations) if violations else (message,)
        super().__init__(message)


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise StrictBackendProfileError(message)


def _require_nonempty_str(value: Any, name: str) -> str:
    _require(
        isinstance(value, str) and bool(value.strip()),
        f"{name} must be a non-empty string",
    )
    return value.strip()


def _require_int(value: Any, name: str, *, minimum: int = 1) -> int:
    _require(
        isinstance(value, int) and not isinstance(value, bool) and value >= minimum,
        f"{name} must be an integer >= {minimum}",
    )
    return value


def _require_bool(value: Any, name: str) -> bool:
    _require(isinstance(value, bool), f"{name} must be a boolean")
    return value


def normalize_dtype_name(dtype: str | torch.dtype) -> str:
    """Normalize a ``torch.dtype`` or dtype alias into canonical evidence dtype spelling."""
    if isinstance(dtype, torch.dtype):
        name = str(dtype).removeprefix("torch.")
    else:
        raw = _require_nonempty_str(dtype, "dtype").lower()
        name = _DTYPE_ALIASES.get(raw, raw)
    _require(
        name in SUPPORTED_DTYPES,
        f"unsupported dtype {dtype!r}; supported: {sorted(SUPPORTED_DTYPES)}",
    )
    return name


def _canonical_json(payload: Mapping[str, Any]) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _sha256_payload(payload: Mapping[str, Any]) -> str:
    return hashlib.sha256(_canonical_json(payload).encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# Topology & Shape Contracts
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Magi2Topology:
    """Declared execution topology and canonical rank order for a MAGI-2 run."""

    world_size: int
    cp_size: int
    ep_size: int
    rank_order: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        ws = _require_int(self.world_size, "topology.world_size", minimum=1)
        cp = _require_int(self.cp_size, "topology.cp_size", minimum=1)
        ep = _require_int(self.ep_size, "topology.ep_size", minimum=1)
        _require(cp <= ws, f"topology.cp_size ({cp}) cannot exceed world_size ({ws})")
        _require(ep <= ws, f"topology.ep_size ({ep}) cannot exceed world_size ({ws})")
        _require(ws % cp == 0, f"topology.world_size ({ws}) must be divisible by cp_size ({cp})")
        _require(ws % ep == 0, f"topology.world_size ({ws}) must be divisible by ep_size ({ep})")

        if not self.rank_order:
            object.__setattr__(self, "rank_order", tuple(range(ws)))
        else:
            _require(
                isinstance(self.rank_order, tuple),
                "topology.rank_order must be a tuple of ints",
            )
            for idx, r in enumerate(self.rank_order):
                _require_int(r, f"topology.rank_order[{idx}]", minimum=0)
            _require(
                len(self.rank_order) == ws and set(self.rank_order) == set(range(ws)),
                f"topology.rank_order must be a permutation of 0..{ws - 1}, got {self.rank_order}",
            )

    @property
    def triple(self) -> tuple[int, int, int]:
        return (self.world_size, self.cp_size, self.ep_size)

    def to_dict(self) -> dict[str, Any]:
        return {
            "world_size": self.world_size,
            "cp_size": self.cp_size,
            "ep_size": self.ep_size,
            "rank_order": list(self.rank_order),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Magi2Topology:
        _require(isinstance(data, Mapping), "topology must be a mapping")
        expected_keys = {"world_size", "cp_size", "ep_size", "rank_order"}
        extra = sorted(set(data.keys()) - expected_keys)
        missing = sorted(expected_keys - set(data.keys()))
        _require(not missing, f"topology missing required keys: {missing}")
        _require(not extra, f"topology contains unexpected keys: {extra}")
        raw_order = data["rank_order"]
        _require(isinstance(raw_order, (list, tuple)), "topology.rank_order must be a sequence")
        return cls(
            world_size=data["world_size"],
            cp_size=data["cp_size"],
            ep_size=data["ep_size"],
            rank_order=tuple(raw_order),
        )


@dataclass(frozen=True)
class Magi2ShapeSpec:
    """Qualified MAGI-2 structural shape envelope checked before execution/comparison."""

    shape_id: str
    hidden_size: int
    num_streams: int
    num_attention_heads: int
    head_dim: int
    moe_num_heads: int
    moe_num_experts: int
    moe_top_k: int
    max_seq_len: int
    max_batch_size: int
    dtype: str = "bfloat16"

    def __post_init__(self) -> None:
        _require_nonempty_str(self.shape_id, "shape.shape_id")
        hidden = _require_int(self.hidden_size, "shape.hidden_size", minimum=1)
        _require_int(self.num_streams, "shape.num_streams", minimum=1)
        num_attn = _require_int(self.num_attention_heads, "shape.num_attention_heads", minimum=1)
        head_dim = _require_int(self.head_dim, "shape.head_dim", minimum=1)
        moe_heads = _require_int(self.moe_num_heads, "shape.moe_num_heads", minimum=1)
        moe_experts = _require_int(self.moe_num_experts, "shape.moe_num_experts", minimum=1)
        moe_top_k = _require_int(self.moe_top_k, "shape.moe_top_k", minimum=1)
        _require_int(self.max_seq_len, "shape.max_seq_len", minimum=1)
        _require_int(self.max_batch_size, "shape.max_batch_size", minimum=1)
        _require(
            num_attn * head_dim == hidden,
            f"shape.num_attention_heads * head_dim ({num_attn}*{head_dim}) "
            f"!= hidden_size ({hidden})",
        )
        _require(
            hidden % moe_heads == 0,
            f"shape.hidden_size ({hidden}) must be divisible by moe_num_heads ({moe_heads})",
        )
        _require(
            moe_top_k <= moe_experts,
            f"shape.moe_top_k ({moe_top_k}) cannot exceed moe_num_experts ({moe_experts})",
        )
        object.__setattr__(self, "dtype", normalize_dtype_name(self.dtype))

    def matches_request(self, request: Magi2ShapeRequest) -> bool:
        """Return whether a runtime shape request fits strictly within this qualified envelope."""
        return (
            request.hidden_size == self.hidden_size
            and request.num_streams == self.num_streams
            and request.num_attention_heads == self.num_attention_heads
            and request.head_dim == self.head_dim
            and request.moe_num_heads == self.moe_num_heads
            and request.moe_num_experts == self.moe_num_experts
            and request.moe_top_k == self.moe_top_k
            and request.dtype == self.dtype
            and 1 <= request.seq_len <= self.max_seq_len
            and 1 <= request.batch_size <= self.max_batch_size
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "shape_id": self.shape_id,
            "hidden_size": self.hidden_size,
            "num_streams": self.num_streams,
            "num_attention_heads": self.num_attention_heads,
            "head_dim": self.head_dim,
            "moe_num_heads": self.moe_num_heads,
            "moe_num_experts": self.moe_num_experts,
            "moe_top_k": self.moe_top_k,
            "max_seq_len": self.max_seq_len,
            "max_batch_size": self.max_batch_size,
            "dtype": self.dtype,
        }


@dataclass(frozen=True)
class Magi2ShapeRequest:
    """Concrete tensor/layer shape requested by a MAGI-2 operator or gate run."""

    hidden_size: int
    num_streams: int
    num_attention_heads: int
    head_dim: int
    moe_num_heads: int
    moe_num_experts: int
    moe_top_k: int
    seq_len: int
    batch_size: int
    dtype: str = "bfloat16"

    def __post_init__(self) -> None:
        hidden = _require_int(self.hidden_size, "shape_request.hidden_size", minimum=1)
        _require_int(self.num_streams, "shape_request.num_streams", minimum=1)
        num_attn = _require_int(
            self.num_attention_heads, "shape_request.num_attention_heads", minimum=1
        )
        head_dim = _require_int(self.head_dim, "shape_request.head_dim", minimum=1)
        moe_heads = _require_int(self.moe_num_heads, "shape_request.moe_num_heads", minimum=1)
        moe_experts = _require_int(self.moe_num_experts, "shape_request.moe_num_experts", minimum=1)
        moe_top_k = _require_int(self.moe_top_k, "shape_request.moe_top_k", minimum=1)
        _require_int(self.seq_len, "shape_request.seq_len", minimum=1)
        _require_int(self.batch_size, "shape_request.batch_size", minimum=1)
        _require(
            num_attn * head_dim == hidden,
            f"shape_request.num_attention_heads * head_dim ({num_attn}*{head_dim}) "
            f"!= hidden_size ({hidden})",
        )
        _require(
            hidden % moe_heads == 0,
            f"shape_request.hidden_size ({hidden}) must be divisible "
            f"by moe_num_heads ({moe_heads})",
        )
        _require(
            moe_top_k <= moe_experts,
            f"shape_request.moe_top_k ({moe_top_k}) cannot exceed moe_num_experts ({moe_experts})",
        )
        object.__setattr__(self, "dtype", normalize_dtype_name(self.dtype))

    def to_dict(self) -> dict[str, Any]:
        return {
            "hidden_size": self.hidden_size,
            "num_streams": self.num_streams,
            "num_attention_heads": self.num_attention_heads,
            "head_dim": self.head_dim,
            "moe_num_heads": self.moe_num_heads,
            "moe_num_experts": self.moe_num_experts,
            "moe_top_k": self.moe_top_k,
            "seq_len": self.seq_len,
            "batch_size": self.batch_size,
            "dtype": self.dtype,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Magi2ShapeRequest:
        _require(isinstance(data, Mapping), "shape_request must be a mapping")
        expected = {
            "hidden_size",
            "num_streams",
            "num_attention_heads",
            "head_dim",
            "moe_num_heads",
            "moe_num_experts",
            "moe_top_k",
            "seq_len",
            "batch_size",
            "dtype",
        }
        missing = sorted(expected - set(data.keys()))
        extra = sorted(set(data.keys()) - expected)
        _require(not missing, f"shape_request missing required keys: {missing}")
        _require(not extra, f"shape_request contains unexpected keys: {extra}")
        return cls(**{k: data[k] for k in expected})


# Canonical qualified shapes for MAGI-2 Preview (full 114B + reduced WS1/WS2 gate)
MAGI2_PREVIEW_FULL_SHAPE = Magi2ShapeSpec(
    shape_id="magi2-preview-114b-bf16",
    hidden_size=PREVIEW_HIDDEN_SIZE,
    num_streams=PREVIEW_MHC_NUM_STREAMS,
    num_attention_heads=PREVIEW_NUM_QUERY_GROUPS,
    head_dim=PREVIEW_HEAD_DIM,
    moe_num_heads=PREVIEW_MOE_NUM_HEADS,
    moe_num_experts=PREVIEW_MOE_NUM_EXPERTS,
    moe_top_k=PREVIEW_MOE_TOP_K,
    max_seq_len=131072,
    max_batch_size=8,
    dtype=PREVIEW_PARAMS_DTYPE,
)

MAGI2_PREVIEW_REDUCED_SHAPE = Magi2ShapeSpec(
    shape_id="magi2-preview-reduced-bf16",
    hidden_size=384,
    num_streams=4,
    num_attention_heads=6,
    head_dim=64,
    moe_num_heads=12,
    moe_num_experts=16,
    moe_top_k=6,
    max_seq_len=4096,
    max_batch_size=8,
    dtype="bfloat16",
)

# Reduced shapes for RFC #1114 row 22 dummy-slot fixtures (3 heads @ EP2, 6 heads @ EP4).
MAGI2_PREVIEW_REDUCED_3HEAD_SHAPE = Magi2ShapeSpec(
    shape_id="magi2-preview-reduced-3head-bf16",
    hidden_size=384,
    num_streams=4,
    num_attention_heads=6,
    head_dim=64,
    moe_num_heads=3,
    moe_num_experts=16,
    moe_top_k=6,
    max_seq_len=4096,
    max_batch_size=8,
    dtype="bfloat16",
)

MAGI2_PREVIEW_REDUCED_6HEAD_SHAPE = Magi2ShapeSpec(
    shape_id="magi2-preview-reduced-6head-bf16",
    hidden_size=384,
    num_streams=4,
    num_attention_heads=6,
    head_dim=64,
    moe_num_heads=6,
    moe_num_experts=16,
    moe_top_k=6,
    max_seq_len=4096,
    max_batch_size=8,
    dtype="bfloat16",
)

APPROVED_MAGI2_SHAPES: tuple[Magi2ShapeSpec, ...] = (
    MAGI2_PREVIEW_FULL_SHAPE,
    MAGI2_PREVIEW_REDUCED_SHAPE,
    MAGI2_PREVIEW_REDUCED_3HEAD_SHAPE,
    MAGI2_PREVIEW_REDUCED_6HEAD_SHAPE,
)


# ---------------------------------------------------------------------------
# Operator Readback & Determinism Contracts
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class OperatorRequest:
    """Requested backend ID, dtype(s), and optional layer for one MAGI-2 operator."""

    operator: str
    requested_backend_id: str
    requested_dtype: str = "bfloat16"
    input_dtype: str | None = None
    compute_dtype: str | None = None
    layer: int | None = None

    def __post_init__(self) -> None:
        _require_nonempty_str(self.operator, "operator_request.operator")
        _require_nonempty_str(
            self.requested_backend_id,
            f"operator_request[{self.operator}].requested_backend_id",
        )
        object.__setattr__(
            self,
            "requested_dtype",
            normalize_dtype_name(self.requested_dtype),
        )
        if self.input_dtype is not None:
            object.__setattr__(self, "input_dtype", normalize_dtype_name(self.input_dtype))
        if self.compute_dtype is not None:
            object.__setattr__(self, "compute_dtype", normalize_dtype_name(self.compute_dtype))
        if self.layer is not None:
            _require_int(self.layer, f"operator_request[{self.operator}].layer", minimum=0)

    @property
    def key(self) -> tuple[str, int | None]:
        """Return unique identity key ``(operator, layer)``."""
        return (self.operator, self.layer)


@dataclass(frozen=True)
class OperatorReadback:
    """Observed runtime execution readback for one MAGI-2 operator (optionally per layer)."""

    operator: str
    requested_backend_id: str
    actual_backend_id: str
    requested_dtype: str
    actual_dtype: str
    fallback_triggered: bool = False
    fallback_approved: bool = False
    fallback_reason: str | None = None
    input_dtype: str | None = None
    compute_dtype: str | None = None
    layer: int | None = None

    def __post_init__(self) -> None:
        _require_nonempty_str(self.operator, "readback.operator")
        _require_nonempty_str(
            self.requested_backend_id, f"readback[{self.operator}].requested_backend_id"
        )
        _require_nonempty_str(
            self.actual_backend_id, f"readback[{self.operator}].actual_backend_id"
        )
        object.__setattr__(self, "requested_dtype", normalize_dtype_name(self.requested_dtype))
        object.__setattr__(self, "actual_dtype", normalize_dtype_name(self.actual_dtype))
        _require_bool(self.fallback_triggered, f"readback[{self.operator}].fallback_triggered")
        _require_bool(self.fallback_approved, f"readback[{self.operator}].fallback_approved")
        if self.fallback_reason is not None:
            _require_nonempty_str(
                self.fallback_reason, f"readback[{self.operator}].fallback_reason"
            )
        if self.input_dtype is not None:
            object.__setattr__(self, "input_dtype", normalize_dtype_name(self.input_dtype))
        if self.compute_dtype is not None:
            object.__setattr__(self, "compute_dtype", normalize_dtype_name(self.compute_dtype))
        if self.layer is not None:
            _require_int(self.layer, f"readback[{self.operator}].layer", minimum=0)

    @property
    def key(self) -> tuple[str, int | None]:
        """Return unique identity key ``(operator, layer)``."""
        return (self.operator, self.layer)

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "operator": self.operator,
            "requested_backend_id": self.requested_backend_id,
            "actual_backend_id": self.actual_backend_id,
            "requested_dtype": self.requested_dtype,
            "actual_dtype": self.actual_dtype,
            "fallback_triggered": self.fallback_triggered,
            "fallback_approved": self.fallback_approved,
            "fallback_reason": self.fallback_reason,
        }
        if self.input_dtype is not None:
            payload["input_dtype"] = self.input_dtype
        if self.compute_dtype is not None:
            payload["compute_dtype"] = self.compute_dtype
        if self.layer is not None:
            payload["layer"] = self.layer
        return payload

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> OperatorReadback:
        _require(isinstance(data, Mapping), "operator readback must be a mapping")
        required = {
            "operator",
            "requested_backend_id",
            "actual_backend_id",
            "requested_dtype",
            "actual_dtype",
            "fallback_triggered",
            "fallback_approved",
            "fallback_reason",
        }
        optional = {"input_dtype", "compute_dtype", "layer"}
        missing = sorted(required - set(data.keys()))
        extra = sorted(set(data.keys()) - (required | optional))
        _require(not missing, f"operator readback missing keys: {missing}")
        _require(not extra, f"operator readback has unexpected keys: {extra}")
        kwargs: dict[str, Any] = {k: data[k] for k in required}
        for opt_key in optional:
            if opt_key in data:
                kwargs[opt_key] = data[opt_key]
        return cls(**kwargs)


@dataclass(frozen=True)
class RuntimeDeterminismReadback:
    """Platform runtime environment and determinism switches observed at execution time."""

    platform: str
    device_name: str
    runtime_version: str
    torch_version: str
    tf32_matmul_enabled: bool
    tf32_cudnn_enabled: bool
    deterministic_algorithms_enabled: bool
    deterministic_warn_only: bool
    cudnn_deterministic: bool
    cudnn_benchmark: bool
    workspace_config: str
    bf16_reduced_precision_reduction_enabled: bool = False

    def __post_init__(self) -> None:
        plat = _require_nonempty_str(self.platform, "runtime.platform").lower()
        _require(
            plat in SUPPORTED_PLATFORMS,
            f"runtime.platform must be one of {sorted(SUPPORTED_PLATFORMS)}, got {self.platform!r}",
        )
        object.__setattr__(self, "platform", plat)
        _require_nonempty_str(self.device_name, "runtime.device_name")
        _require_nonempty_str(self.runtime_version, "runtime.runtime_version")
        _require_nonempty_str(self.torch_version, "runtime.torch_version")
        for field_name in (
            "tf32_matmul_enabled",
            "tf32_cudnn_enabled",
            "bf16_reduced_precision_reduction_enabled",
            "deterministic_algorithms_enabled",
            "deterministic_warn_only",
            "cudnn_deterministic",
            "cudnn_benchmark",
        ):
            _require_bool(getattr(self, field_name), f"runtime.{field_name}")
        _require(
            isinstance(self.workspace_config, str),
            "runtime.workspace_config must be a string",
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "platform": self.platform,
            "device_name": self.device_name,
            "runtime_version": self.runtime_version,
            "torch_version": self.torch_version,
            "tf32_matmul_enabled": self.tf32_matmul_enabled,
            "tf32_cudnn_enabled": self.tf32_cudnn_enabled,
            "bf16_reduced_precision_reduction_enabled": (
                self.bf16_reduced_precision_reduction_enabled
            ),
            "deterministic_algorithms_enabled": self.deterministic_algorithms_enabled,
            "deterministic_warn_only": self.deterministic_warn_only,
            "cudnn_deterministic": self.cudnn_deterministic,
            "cudnn_benchmark": self.cudnn_benchmark,
            "workspace_config": self.workspace_config,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> RuntimeDeterminismReadback:
        _require(isinstance(data, Mapping), "runtime readback must be a mapping")
        expected = {
            "platform",
            "device_name",
            "runtime_version",
            "torch_version",
            "tf32_matmul_enabled",
            "tf32_cudnn_enabled",
            "bf16_reduced_precision_reduction_enabled",
            "deterministic_algorithms_enabled",
            "deterministic_warn_only",
            "cudnn_deterministic",
            "cudnn_benchmark",
            "workspace_config",
        }
        missing = sorted(expected - set(data.keys()))
        extra = sorted(set(data.keys()) - expected)
        _require(not missing, f"runtime readback missing keys: {missing}")
        _require(not extra, f"runtime readback has unexpected keys: {extra}")
        return cls(**{k: data[k] for k in expected})


# ---------------------------------------------------------------------------
# Strict Backend Profile Definition (CUDA + ROCm)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class StrictBackendProfile:
    """Approved MAGI-2 Preview backend, dtype, shape, topology, and fallback policy."""

    profile_id: str
    platform: str
    model_id: str = MODEL_ID
    code_revision: str = SANDAI_CODE_REVISION
    weights_revision: str = SANDAI_WEIGHTS_REVISION
    approved_dtypes: tuple[str, ...] = ("bfloat16",)
    approved_operator_dtypes: Mapping[str, tuple[str, ...]] = MappingProxyType({})
    approved_compute_dtypes: Mapping[str, tuple[str, ...]] = MappingProxyType({})
    approved_backends: Mapping[str, tuple[str, ...]] = MappingProxyType({})
    approved_topologies: tuple[tuple[int, int, int], ...] = APPROVED_MAGI2_TOPOLOGIES
    approved_shapes: tuple[Magi2ShapeSpec, ...] = APPROVED_MAGI2_SHAPES
    allow_approved_fallbacks: bool = False
    approved_fallbacks: tuple[tuple[str, str, str], ...] = ()
    require_tf32_disabled: bool = True
    require_bf16_reduced_precision_reduction_disabled: bool = True
    require_deterministic_algorithms: bool = True
    require_cudnn_deterministic: bool = True
    require_cudnn_benchmark_disabled: bool = True
    require_cublas_workspace_config: bool = True

    def __post_init__(self) -> None:
        _require_nonempty_str(self.profile_id, "profile.profile_id")
        plat = _require_nonempty_str(self.platform, "profile.platform").lower()
        _require(
            plat in SUPPORTED_PLATFORMS,
            f"profile.platform must be one of {sorted(SUPPORTED_PLATFORMS)}, got {self.platform!r}",
        )
        object.__setattr__(self, "platform", plat)
        _require_nonempty_str(self.model_id, "profile.model_id")
        _require_nonempty_str(self.code_revision, "profile.code_revision")
        _require_nonempty_str(self.weights_revision, "profile.weights_revision")

        _require(
            isinstance(self.approved_dtypes, tuple) and bool(self.approved_dtypes),
            "profile.approved_dtypes must be a non-empty tuple",
        )
        normalized_dtypes = tuple(normalize_dtype_name(d) for d in self.approved_dtypes)
        object.__setattr__(self, "approved_dtypes", normalized_dtypes)

        _require(
            isinstance(self.approved_operator_dtypes, Mapping),
            "profile.approved_operator_dtypes must be a mapping",
        )
        frozen_op_dtypes: dict[str, tuple[str, ...]] = {}
        for op_name, dtypes in self.approved_operator_dtypes.items():
            op = _require_nonempty_str(op_name, "profile.approved_operator_dtypes key")
            _require(
                isinstance(dtypes, tuple) and bool(dtypes),
                f"profile.approved_operator_dtypes[{op!r}] must be a non-empty tuple",
            )
            frozen_op_dtypes[op] = tuple(normalize_dtype_name(d) for d in dtypes)
        object.__setattr__(self, "approved_operator_dtypes", MappingProxyType(frozen_op_dtypes))

        _require(
            isinstance(self.approved_compute_dtypes, Mapping),
            "profile.approved_compute_dtypes must be a mapping",
        )
        frozen_compute_dtypes: dict[str, tuple[str, ...]] = {}
        for op_name, dtypes in self.approved_compute_dtypes.items():
            op = _require_nonempty_str(op_name, "profile.approved_compute_dtypes key")
            _require(
                isinstance(dtypes, tuple) and bool(dtypes),
                f"profile.approved_compute_dtypes[{op!r}] must be a non-empty tuple",
            )
            frozen_compute_dtypes[op] = tuple(normalize_dtype_name(d) for d in dtypes)
        object.__setattr__(self, "approved_compute_dtypes", MappingProxyType(frozen_compute_dtypes))

        _require(
            isinstance(self.approved_backends, Mapping) and bool(self.approved_backends),
            "profile.approved_backends must be a non-empty mapping",
        )
        frozen_backends: dict[str, tuple[str, ...]] = {}
        for op_name, backend_ids in self.approved_backends.items():
            op = _require_nonempty_str(op_name, "profile.approved_backends key")
            _require(
                isinstance(backend_ids, tuple) and bool(backend_ids),
                f"profile.approved_backends[{op!r}] must be a non-empty tuple",
            )
            frozen_backends[op] = tuple(
                _require_nonempty_str(bid, f"profile.approved_backends[{op!r}] entry")
                for bid in backend_ids
            )
        object.__setattr__(self, "approved_backends", MappingProxyType(frozen_backends))

        _require(
            isinstance(self.approved_topologies, tuple) and bool(self.approved_topologies),
            "profile.approved_topologies must be a non-empty tuple",
        )
        for topo in self.approved_topologies:
            _require(
                isinstance(topo, tuple) and len(topo) == 3,
                f"approved topology entry must be a 3-tuple, got {topo!r}",
            )
            Magi2Topology(*topo)

        _require(
            isinstance(self.approved_shapes, tuple) and bool(self.approved_shapes),
            "profile.approved_shapes must be a non-empty tuple",
        )
        for spec in self.approved_shapes:
            _require(
                isinstance(spec, Magi2ShapeSpec),
                f"approved_shapes entry must be Magi2ShapeSpec, got {type(spec).__name__}",
            )

        _require_bool(self.allow_approved_fallbacks, "profile.allow_approved_fallbacks")
        _require(
            isinstance(self.approved_fallbacks, tuple),
            "profile.approved_fallbacks must be a tuple",
        )
        for entry in self.approved_fallbacks:
            _require(
                isinstance(entry, tuple) and len(entry) == 3,
                f"approved_fallbacks entry must be (operator, requested, actual), got {entry!r}",
            )
            op_name, req_id, act_id = entry
            _require(
                op_name in frozen_backends,
                f"approved_fallbacks operator {op_name!r} is not declared in approved_backends",
            )
            _require_nonempty_str(req_id, f"approved_fallbacks[{op_name}].requested")
            _require_nonempty_str(act_id, f"approved_fallbacks[{op_name}].actual")
            _require(
                req_id != act_id,
                f"approved_fallbacks[{op_name}] must specify distinct requested vs actual IDs",
            )

        for flag in (
            "require_tf32_disabled",
            "require_bf16_reduced_precision_reduction_disabled",
            "require_deterministic_algorithms",
            "require_cudnn_deterministic",
            "require_cudnn_benchmark_disabled",
            "require_cublas_workspace_config",
        ):
            _require_bool(getattr(self, flag), f"profile.{flag}")

    def approved_dtypes_for(self, operator: str) -> tuple[str, ...]:
        """Return approved dtypes for ``operator``, falling back to ``approved_dtypes``."""
        return self.approved_operator_dtypes.get(operator, self.approved_dtypes)

    def approved_compute_dtypes_for(self, operator: str) -> tuple[str, ...]:
        """Return approved compute dtypes for ``operator``."""
        if operator in self.approved_compute_dtypes:
            return self.approved_compute_dtypes[operator]
        return self.approved_dtypes_for(operator)

    def requires_compute_dtype(self, operator: str) -> bool:
        """Return True iff readback must explicitly declare ``compute_dtype`` for ``operator``."""
        return operator in self.approved_compute_dtypes

    def match_shape(self, request: Magi2ShapeRequest) -> Magi2ShapeSpec | None:
        """Return the matching qualified :class:`Magi2ShapeSpec`, or ``None`` if unknown."""
        for spec in self.approved_shapes:
            if spec.matches_request(request):
                return spec
        return None

    def default_requests(self, *, dtype: str | None = None) -> tuple[OperatorRequest, ...]:
        """Return canonical operator requests honoring per-operator dtype/compute contracts."""
        explicit_dtype = None if dtype is None else normalize_dtype_name(dtype)
        requests: list[OperatorRequest] = []
        for op_name in self.approved_backends:
            allowed = self.approved_dtypes_for(op_name)
            if explicit_dtype is not None:
                chosen_dtype = explicit_dtype
            elif op_name in self.approved_compute_dtypes:
                chosen_dtype = self.approved_compute_dtypes[op_name][0]
            else:
                chosen_dtype = allowed[0]
            input_dtype = None
            compute_dtype = None
            if op_name in self.approved_compute_dtypes:
                compute_dtype = self.approved_compute_dtypes[op_name][0]
                if "bfloat16" in allowed and compute_dtype == "float32":
                    input_dtype = "bfloat16"
                else:
                    input_dtype = allowed[0]
            requests.append(
                OperatorRequest(
                    operator=op_name,
                    requested_backend_id=self.approved_backends[op_name][0],
                    requested_dtype=chosen_dtype,
                    input_dtype=input_dtype,
                    compute_dtype=compute_dtype,
                )
            )
        return tuple(requests)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": PROFILE_SCHEMA_VERSION,
            "profile_id": self.profile_id,
            "platform": self.platform,
            "model_id": self.model_id,
            "code_revision": self.code_revision,
            "weights_revision": self.weights_revision,
            "approved_dtypes": list(self.approved_dtypes),
            "approved_operator_dtypes": {
                k: list(v) for k, v in self.approved_operator_dtypes.items()
            },
            "approved_compute_dtypes": {
                k: list(v) for k, v in self.approved_compute_dtypes.items()
            },
            "approved_backends": {k: list(v) for k, v in self.approved_backends.items()},
            "approved_topologies": [list(t) for t in self.approved_topologies],
            "approved_shapes": [s.to_dict() for s in self.approved_shapes],
            "allow_approved_fallbacks": self.allow_approved_fallbacks,
            "approved_fallbacks": [list(f) for f in self.approved_fallbacks],
            "require_tf32_disabled": self.require_tf32_disabled,
            "require_bf16_reduced_precision_reduction_disabled": (
                self.require_bf16_reduced_precision_reduction_disabled
            ),
            "require_deterministic_algorithms": self.require_deterministic_algorithms,
            "require_cudnn_deterministic": self.require_cudnn_deterministic,
            "require_cudnn_benchmark_disabled": self.require_cudnn_benchmark_disabled,
            "require_cublas_workspace_config": self.require_cublas_workspace_config,
        }


# Canonical det_gemm IDs match rl_engine.ops.gemm.det_gemm.det_gemm_backend_id()
# (and rl_engine/backends/rocm/gemm/mfma_gemm.py for MFMA).
# Row 14 confirms cuda.magi2.mh_moe_router and triton.magi2.mh_moe_router; the
# remaining *.magi2.* IDs below are provisional placeholders to be confirmed by
# operator rows 10-16.
CUDA_APPROVED_BACKENDS: Mapping[str, tuple[str, ...]] = MappingProxyType(
    {
        "det_gemm": ("rlkernel.det_gemm.sm90.v1", "rlkernel.det_gemm.cublaslt_nosplitk.v1"),
        "modal_dense_swiglu7": ("cuda.magi2.modal_dense_swiglu7",),
        "mhc_sinkhorn": ("cuda.magi2.mhc_sinkhorn", "cuda.magi2.mhc_sinkhorn.triton"),
        "attention_io_transforms": ("cuda.magi2.attention_io_transforms",),
        "varlen_sink_attention": ("cuda.magi2.varlen_sink_attention",),
        "mh_moe_router": ("cuda.magi2.mh_moe_router", "triton.magi2.mh_moe_router"),
        "routed_expert_swiglu7": ("cuda.magi2.routed_expert_swiglu7",),
        "slot_accumulation": ("cuda.magi2.slot_accumulation",),
        "fp32_io_adapters": ("cuda.magi2.fp32_io_adapters",),
    }
)

ROCM_APPROVED_BACKENDS: Mapping[str, tuple[str, ...]] = MappingProxyType(
    {
        "det_gemm": (
            "rlkernel.det_gemm.triton_mfma_rocm.v1",
            "rlkernel.det_gemm.triton_tree_rocm.v1",
        ),
        "modal_dense_swiglu7": ("rocm.magi2.modal_dense_swiglu7",),
        "mhc_sinkhorn": ("rocm.magi2.mhc_sinkhorn", "rocm.magi2.mhc_sinkhorn.triton"),
        "attention_io_transforms": ("rocm.magi2.attention_io_transforms",),
        "varlen_sink_attention": ("rocm.magi2.varlen_sink_attention.ck_aiter",),
        "mh_moe_router": ("rocm.magi2.mh_moe_router",),
        "routed_expert_swiglu7": ("rocm.magi2.routed_expert_swiglu7",),
        "slot_accumulation": ("rocm.magi2.slot_accumulation",),
        "fp32_io_adapters": ("rocm.magi2.fp32_io_adapters",),
    }
)

# Per-operator approved I/O/output dtypes and separate compute dtypes:
# RFC #1114 §2 requires FP32 compute for both SwiGLU7 operators and FP32-only
# execution for pre/post adapters (row 48).
MAGI2_APPROVED_OPERATOR_DTYPES: Mapping[str, tuple[str, ...]] = MappingProxyType(
    {
        "det_gemm": ("bfloat16",),
        "modal_dense_swiglu7": ("bfloat16", "float32"),
        "mhc_sinkhorn": ("bfloat16", "float32"),
        "attention_io_transforms": ("bfloat16", "float32"),
        "varlen_sink_attention": ("bfloat16",),
        # Row 14 confirms the router consumes FP32 logits/bias and emits FP32 weights;
        # BF16 inputs belong to the row-16 gate projection / BF16 adapters, not here.
        "mh_moe_router": ("float32",),
        "routed_expert_swiglu7": ("bfloat16", "float32"),
        "slot_accumulation": ("bfloat16", "float32"),
        "fp32_io_adapters": ("float32",),
    }
)

MAGI2_APPROVED_COMPUTE_DTYPES: Mapping[str, tuple[str, ...]] = MappingProxyType(
    {
        "modal_dense_swiglu7": ("float32",),
        "routed_expert_swiglu7": ("float32",),
        "fp32_io_adapters": ("float32",),
    }
)

MAGI2_CUDA_STRICT_PROFILE = StrictBackendProfile(
    profile_id=CUDA_STRICT_PROFILE_ID,
    platform="cuda",
    approved_dtypes=("bfloat16",),
    approved_operator_dtypes=MAGI2_APPROVED_OPERATOR_DTYPES,
    approved_compute_dtypes=MAGI2_APPROVED_COMPUTE_DTYPES,
    approved_backends=CUDA_APPROVED_BACKENDS,
    approved_topologies=APPROVED_MAGI2_TOPOLOGIES,
    approved_shapes=APPROVED_MAGI2_SHAPES,
    allow_approved_fallbacks=False,
    require_cublas_workspace_config=True,
)

MAGI2_ROCM_STRICT_PROFILE = StrictBackendProfile(
    profile_id=ROCM_STRICT_PROFILE_ID,
    platform="rocm",
    approved_dtypes=("bfloat16",),
    approved_operator_dtypes=MAGI2_APPROVED_OPERATOR_DTYPES,
    approved_compute_dtypes=MAGI2_APPROVED_COMPUTE_DTYPES,
    approved_backends=ROCM_APPROVED_BACKENDS,
    approved_topologies=APPROVED_MAGI2_TOPOLOGIES,
    approved_shapes=APPROVED_MAGI2_SHAPES,
    allow_approved_fallbacks=False,
    require_cublas_workspace_config=False,
)

BUILTIN_STRICT_PROFILES: Mapping[str, StrictBackendProfile] = MappingProxyType(
    {
        "cuda": MAGI2_CUDA_STRICT_PROFILE,
        CUDA_STRICT_PROFILE_ID: MAGI2_CUDA_STRICT_PROFILE,
        "rocm": MAGI2_ROCM_STRICT_PROFILE,
        ROCM_STRICT_PROFILE_ID: MAGI2_ROCM_STRICT_PROFILE,
    }
)


def get_strict_backend_profile(platform_or_id: str) -> StrictBackendProfile:
    """Look up a built-in MAGI-2 strict backend profile by platform or profile ID."""
    key = _require_nonempty_str(platform_or_id, "platform_or_id")
    profile = BUILTIN_STRICT_PROFILES.get(key) or BUILTIN_STRICT_PROFILES.get(key.lower())
    if profile is None:
        raise StrictBackendProfileError(
            f"unknown MAGI-2 strict backend profile {platform_or_id!r}; "
            f"supported: {sorted({CUDA_STRICT_PROFILE_ID, ROCM_STRICT_PROFILE_ID})}"
        )
    return profile


# ---------------------------------------------------------------------------
# Injectable Runtime Readback Providers
# ---------------------------------------------------------------------------


@runtime_checkable
class RuntimeReadbackProvider(Protocol):
    """Injectable provider returning runtime determinism, topology, and operator readbacks."""

    def read_runtime_environment(self) -> RuntimeDeterminismReadback:
        """Return observed platform runtime and determinism flag state."""

    def read_topology(self) -> Magi2Topology:
        """Return observed execution topology and rank ordering."""

    def read_operator_readbacks(
        self,
        requests: Sequence[OperatorRequest],
    ) -> Sequence[OperatorReadback]:
        """Return actual observed backend/dtype/fallback state for requested operators."""


class StaticTestReadbackProvider:
    """Deterministic injected provider for testing strict readback validation on CPU/GPU."""

    def __init__(
        self,
        *,
        runtime: RuntimeDeterminismReadback,
        topology: Magi2Topology,
        overrides: Mapping[str, OperatorReadback] | None = None,
        extra_readbacks: Sequence[OperatorReadback] = (),
        omit_operators: Sequence[str] = (),
    ) -> None:
        self._runtime = runtime
        self._topology = topology
        self._overrides = dict(overrides or {})
        self._extra_readbacks = tuple(extra_readbacks)
        self._omit_operators = frozenset(omit_operators)

    def read_runtime_environment(self) -> RuntimeDeterminismReadback:
        return self._runtime

    def read_topology(self) -> Magi2Topology:
        return self._topology

    def read_operator_readbacks(
        self,
        requests: Sequence[OperatorRequest],
    ) -> tuple[OperatorReadback, ...]:
        results: list[OperatorReadback] = []
        for req in requests:
            if req.operator in self._omit_operators:
                continue
            override = self._overrides.get(req.operator)
            if override is not None:
                results.append(override)
            else:
                results.append(
                    OperatorReadback(
                        operator=req.operator,
                        requested_backend_id=req.requested_backend_id,
                        actual_backend_id=req.requested_backend_id,
                        requested_dtype=req.requested_dtype,
                        actual_dtype=req.requested_dtype,
                        fallback_triggered=False,
                        fallback_approved=False,
                        fallback_reason=None,
                        input_dtype=req.input_dtype,
                        compute_dtype=req.compute_dtype,
                        layer=req.layer,
                    )
                )
        results.extend(self._extra_readbacks)
        return tuple(results)


class TorchRuntimeReadbackProvider:
    """Live PyTorch CUDA/ROCm readback provider for real GPU strict execution."""

    def __init__(
        self,
        *,
        topology: Magi2Topology,
        operator_readbacks: Mapping[str, OperatorReadback],
        device: int | torch.device | None = None,
        environ: Mapping[str, str] | None = None,
    ) -> None:
        self._topology = topology
        self._operator_readbacks = dict(operator_readbacks)
        self._device = device
        self._environ = os.environ if environ is None else environ

    def read_runtime_environment(self) -> RuntimeDeterminismReadback:
        _require(
            torch.cuda.is_available(),
            "TorchRuntimeReadbackProvider requires an active CUDA or ROCm GPU runtime",
        )
        is_rocm = bool(getattr(torch.version, "hip", None))
        platform = "rocm" if is_rocm else "cuda"
        dev_idx = (
            torch.cuda.current_device()
            if self._device is None
            else torch.device(self._device).index
        )
        if dev_idx is None:
            dev_idx = torch.cuda.current_device()
        device_name = torch.cuda.get_device_name(dev_idx)
        runtime_version = (
            str(torch.version.hip) if is_rocm else str(torch.version.cuda or "unknown")
        )
        workspace_env = "HIPBLASLT_WORKSPACE_CONFIG" if is_rocm else "CUBLAS_WORKSPACE_CONFIG"
        return RuntimeDeterminismReadback(
            platform=platform,
            device_name=device_name,
            runtime_version=runtime_version,
            torch_version=str(torch.__version__),
            tf32_matmul_enabled=bool(torch.backends.cuda.matmul.allow_tf32),
            tf32_cudnn_enabled=bool(torch.backends.cudnn.allow_tf32),
            bf16_reduced_precision_reduction_enabled=bool(
                torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
            ),
            deterministic_algorithms_enabled=bool(torch.are_deterministic_algorithms_enabled()),
            deterministic_warn_only=bool(torch.is_deterministic_algorithms_warn_only_enabled()),
            cudnn_deterministic=bool(torch.backends.cudnn.deterministic),
            cudnn_benchmark=bool(torch.backends.cudnn.benchmark),
            workspace_config=str(self._environ.get(workspace_env, "")).strip(),
        )

    def read_topology(self) -> Magi2Topology:
        """Validate declared ``world_size`` against ``torch.distributed``.

        Note: ``rank_order``, ``cp_size``, and ``ep_size`` remain caller-declared
        until row 20 records the live collective layout.
        """
        dist = torch.distributed
        if dist.is_available() and dist.is_initialized():
            actual_ws = int(dist.get_world_size())
            if self._topology.world_size != actual_ws:
                raise StrictBackendProfileError(
                    f"declared topology.world_size ({self._topology.world_size}) "
                    f"!= torch.distributed world_size ({actual_ws})"
                )
        elif self._topology.world_size != 1:
            raise StrictBackendProfileError(
                f"declared topology.world_size ({self._topology.world_size}) requires an "
                "initialized torch.distributed process group (only world_size=1 is valid "
                "without a process group)"
            )
        return self._topology

    def read_operator_readbacks(
        self,
        requests: Sequence[OperatorRequest],
    ) -> tuple[OperatorReadback, ...]:
        results: list[OperatorReadback] = []
        matched_keys: set[Any] = set()
        for req in requests:
            if req.key in self._operator_readbacks:
                matched_keys.add(req.key)
                results.append(self._operator_readbacks[req.key])
            elif req.operator in self._operator_readbacks:
                matched_keys.add(req.operator)
                results.append(self._operator_readbacks[req.operator])
        remaining = set(self._operator_readbacks.keys()) - matched_keys
        for k in sorted(
            remaining,
            key=lambda item: (
                (item[0], -1 if item[1] is None else item[1])
                if isinstance(item, tuple)
                else (str(item), -1)
            ),
        ):
            results.append(self._operator_readbacks[k])
        return tuple(results)


# ---------------------------------------------------------------------------
# Strict Environment Context Manager
# ---------------------------------------------------------------------------


@contextlib.contextmanager
def strict_backend_environment(
    profile: StrictBackendProfile,
    *,
    device: int | torch.device | None = None,
) -> Iterator[None]:
    """Enforce strict TF32 / deterministic / cuDNN settings and restore prior flags on exit."""
    prev_matmul_tf32 = bool(torch.backends.cuda.matmul.allow_tf32)
    prev_cudnn_tf32 = bool(torch.backends.cudnn.allow_tf32)
    prev_bf16_rpr = bool(torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction)
    prev_det = bool(torch.are_deterministic_algorithms_enabled())
    prev_det_warn = bool(torch.is_deterministic_algorithms_warn_only_enabled())
    prev_cudnn_det = bool(torch.backends.cudnn.deterministic)
    prev_cudnn_bench = bool(torch.backends.cudnn.benchmark)
    prev_cublas_ws = os.environ.get("CUBLAS_WORKSPACE_CONFIG")

    dev_ctx = (
        torch.cuda.device(device)
        if device is not None and torch.cuda.is_available()
        else contextlib.nullcontext()
    )

    try:
        if profile.require_tf32_disabled:
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
        if profile.require_bf16_reduced_precision_reduction_disabled:
            torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
        if profile.require_deterministic_algorithms:
            torch.use_deterministic_algorithms(True, warn_only=False)
        if profile.require_cudnn_deterministic:
            torch.backends.cudnn.deterministic = True
        if profile.require_cudnn_benchmark_disabled:
            torch.backends.cudnn.benchmark = False
        if profile.platform == "cuda" and profile.require_cublas_workspace_config:
            current_ws = os.environ.get("CUBLAS_WORKSPACE_CONFIG", "").strip()
            if current_ws not in VALID_CUBLAS_WORKSPACE_CONFIGS:
                os.environ["CUBLAS_WORKSPACE_CONFIG"] = DETERMINISTIC_CUBLAS_WORKSPACE_CONFIG

        with dev_ctx:
            yield
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_matmul_tf32
        torch.backends.cudnn.allow_tf32 = prev_cudnn_tf32
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = prev_bf16_rpr
        torch.use_deterministic_algorithms(prev_det, warn_only=prev_det_warn)
        torch.backends.cudnn.deterministic = prev_cudnn_det
        torch.backends.cudnn.benchmark = prev_cudnn_bench
        if prev_cublas_ws is None:
            os.environ.pop("CUBLAS_WORKSPACE_CONFIG", None)
        else:
            os.environ["CUBLAS_WORKSPACE_CONFIG"] = prev_cublas_ws


# ---------------------------------------------------------------------------
# Verified Readback Report & Pre-Comparison Gate
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class StrictReadbackReport:
    """Verified, immutable runtime readback record attached to MAGI-2 evidence."""

    schema_version: str
    profile_id: str
    model_id: str
    platform: str
    matched_shape_id: str
    shape_request: Magi2ShapeRequest
    topology: Magi2Topology
    runtime: RuntimeDeterminismReadback
    operators: tuple[OperatorReadback, ...]
    readback_digest: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "profile_id": self.profile_id,
            "model_id": self.model_id,
            "platform": self.platform,
            "matched_shape_id": self.matched_shape_id,
            "shape_request": self.shape_request.to_dict(),
            "topology": self.topology.to_dict(),
            "runtime": self.runtime.to_dict(),
            "operators": [op.to_dict() for op in self.operators],
            "readback_digest": self.readback_digest,
        }

    def to_manifest_runtime(self) -> dict[str, Any]:
        """Return a JSON-only runtime payload suitable for ``EvidenceManifest.runtime``."""
        return self.to_dict()

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> StrictReadbackReport:
        _require(isinstance(data, Mapping), "readback report must be a mapping")
        expected = {
            "schema_version",
            "profile_id",
            "model_id",
            "platform",
            "matched_shape_id",
            "shape_request",
            "topology",
            "runtime",
            "operators",
            "readback_digest",
        }
        missing = sorted(expected - set(data.keys()))
        extra = sorted(set(data.keys()) - expected)
        _require(not missing, f"readback report missing keys: {missing}")
        _require(not extra, f"readback report has unexpected keys: {extra}")
        _require(
            data["schema_version"] == PROFILE_SCHEMA_VERSION,
            f"unsupported readback schema_version {data['schema_version']!r}",
        )
        raw_ops = data["operators"]
        _require(isinstance(raw_ops, (list, tuple)), "readback report operators must be a sequence")
        ops = tuple(OperatorReadback.from_dict(item) for item in raw_ops)
        _require(bool(ops), "readback report operators must be non-empty")
        shape_req = Magi2ShapeRequest.from_dict(data["shape_request"])
        topo = Magi2Topology.from_dict(data["topology"])
        rt = RuntimeDeterminismReadback.from_dict(data["runtime"])
        body = {
            "schema_version": data["schema_version"],
            "profile_id": _require_nonempty_str(data["profile_id"], "report.profile_id"),
            "model_id": _require_nonempty_str(data["model_id"], "report.model_id"),
            "platform": _require_nonempty_str(data["platform"], "report.platform").lower(),
            "matched_shape_id": _require_nonempty_str(
                data["matched_shape_id"], "report.matched_shape_id"
            ),
            "shape_request": shape_req.to_dict(),
            "topology": topo.to_dict(),
            "runtime": rt.to_dict(),
            "operators": [op.to_dict() for op in ops],
        }
        expected_digest = _sha256_payload(body)
        actual_digest = _require_nonempty_str(data["readback_digest"], "report.readback_digest")
        _require(
            actual_digest == expected_digest,
            f"readback_digest mismatch: expected {expected_digest}, got {actual_digest}",
        )
        return cls(
            schema_version=body["schema_version"],
            profile_id=body["profile_id"],
            model_id=body["model_id"],
            platform=body["platform"],
            matched_shape_id=body["matched_shape_id"],
            shape_request=shape_req,
            topology=topo,
            runtime=rt,
            operators=ops,
            readback_digest=actual_digest,
        )


def _check_runtime_determinism(
    profile: StrictBackendProfile,
    runtime: RuntimeDeterminismReadback,
) -> list[str]:
    violations: list[str] = []
    if runtime.platform != profile.platform:
        violations.append(
            f"platform mismatch: profile requires {profile.platform!r}, "
            f"runtime reported {runtime.platform!r} (cross-vendor identity is not allowed)"
        )
    if profile.require_tf32_disabled:
        if runtime.tf32_matmul_enabled:
            violations.append("TF32 matmul must be disabled under strict profile")
        if runtime.tf32_cudnn_enabled:
            violations.append("TF32 cuDNN must be disabled under strict profile")
    if (
        profile.require_bf16_reduced_precision_reduction_disabled
        and runtime.bf16_reduced_precision_reduction_enabled
    ):
        violations.append("BF16 reduced-precision reduction must be disabled under strict profile")
    if profile.require_deterministic_algorithms:
        if not runtime.deterministic_algorithms_enabled:
            violations.append("torch deterministic algorithms must be enabled under strict profile")
        if runtime.deterministic_warn_only:
            violations.append(
                "torch deterministic algorithms warn_only must be False under strict profile"
            )
    if profile.require_cudnn_deterministic and not runtime.cudnn_deterministic:
        violations.append("cuDNN deterministic mode must be enabled under strict profile")
    if profile.require_cudnn_benchmark_disabled and runtime.cudnn_benchmark:
        violations.append("cuDNN benchmark must be disabled under strict profile")
    if (
        profile.platform == "cuda"
        and profile.require_cublas_workspace_config
        and runtime.workspace_config not in VALID_CUBLAS_WORKSPACE_CONFIGS
    ):
        violations.append(
            f"CUBLAS_WORKSPACE_CONFIG={runtime.workspace_config!r} is not deterministic; "
            f"expected one of {sorted(VALID_CUBLAS_WORKSPACE_CONFIGS)}"
        )
    return violations


def _check_operator_readbacks(
    profile: StrictBackendProfile,
    requests: Sequence[OperatorRequest],
    readbacks: Sequence[OperatorReadback],
) -> list[str]:
    violations: list[str] = []
    if not requests:
        violations.append("at least one OperatorRequest is required")
        return violations

    def _key_sort(k: tuple[str, int | None]) -> tuple[str, int]:
        return (k[0], -1 if k[1] is None else k[1])

    req_by_key: dict[tuple[str, int | None], OperatorRequest] = {}
    for req in requests:
        if req.key in req_by_key:
            violations.append(f"duplicate OperatorRequest for operator key {req.key!r}")
        req_by_key[req.key] = req

    rb_by_key: dict[tuple[str, int | None], OperatorReadback] = {}
    for rb in readbacks:
        if rb.key in rb_by_key:
            violations.append(f"duplicate OperatorReadback for operator key {rb.key!r}")
        rb_by_key[rb.key] = rb

    missing = sorted(set(req_by_key.keys()) - set(rb_by_key.keys()), key=_key_sort)
    extra = sorted(set(rb_by_key.keys()) - set(req_by_key.keys()), key=_key_sort)
    if missing:
        violations.append(f"missing runtime readback for requested operator(s): {missing}")
    if extra:
        violations.append(f"unexpected runtime readback for unrequested operator(s): {extra}")

    for op_key in sorted(req_by_key.keys(), key=_key_sort):
        req = req_by_key[op_key]
        op_name = req.operator
        label = op_name if req.layer is None else f"{op_name}[layer={req.layer}]"
        allowed_backends = profile.approved_backends.get(op_name)
        if allowed_backends is None:
            violations.append(
                f"unknown operator {op_name!r} is not declared in profile {profile.profile_id!r}"
            )
            continue

        allowed_dtypes = profile.approved_dtypes_for(op_name)
        allowed_compute_dtypes = profile.approved_compute_dtypes_for(op_name)
        if req.requested_backend_id not in allowed_backends:
            violations.append(
                f"operator {label!r}: requested backend {req.requested_backend_id!r} "
                f"is not in approved backends {allowed_backends}"
            )
        if req.requested_dtype not in allowed_dtypes:
            violations.append(
                f"operator {label!r}: requested dtype {req.requested_dtype!r} "
                f"is not in approved dtypes {allowed_dtypes}"
            )
        if req.input_dtype is not None and req.input_dtype not in allowed_dtypes:
            violations.append(
                f"operator {label!r}: input_dtype {req.input_dtype!r} "
                f"is not in approved dtypes {allowed_dtypes}"
            )
        if req.compute_dtype is not None and req.compute_dtype not in allowed_compute_dtypes:
            violations.append(
                f"operator {label!r}: compute_dtype {req.compute_dtype!r} "
                f"is not in approved compute dtypes {allowed_compute_dtypes}"
            )

        rb = rb_by_key.get(op_key)
        if rb is None:
            continue

        if rb.requested_backend_id != req.requested_backend_id:
            violations.append(
                f"operator {label!r}: readback echoed requested backend "
                f"{rb.requested_backend_id!r}, expected {req.requested_backend_id!r}"
            )
        if rb.requested_dtype != req.requested_dtype:
            violations.append(
                f"operator {label!r}: readback echoed requested dtype "
                f"{rb.requested_dtype!r}, expected {req.requested_dtype!r}"
            )
        if rb.actual_dtype not in allowed_dtypes:
            violations.append(
                f"operator {label!r}: actual dtype {rb.actual_dtype!r} "
                f"is not in approved dtypes {allowed_dtypes}"
            )
        if rb.actual_dtype != req.requested_dtype:
            violations.append(
                f"operator {label!r}: dtype drift requested={req.requested_dtype!r} "
                f"actual={rb.actual_dtype!r}"
            )
        if rb.input_dtype is not None and rb.input_dtype not in allowed_dtypes:
            violations.append(
                f"operator {label!r}: readback input_dtype {rb.input_dtype!r} "
                f"is not in approved dtypes {allowed_dtypes}"
            )
        if profile.requires_compute_dtype(op_name) and rb.compute_dtype is None:
            violations.append(
                f"operator {label!r}: readback must declare compute_dtype "
                f"(approved compute dtypes: {allowed_compute_dtypes})"
            )
        elif rb.compute_dtype is not None and rb.compute_dtype not in allowed_compute_dtypes:
            violations.append(
                f"operator {label!r}: readback compute_dtype {rb.compute_dtype!r} "
                f"is not in approved compute dtypes {allowed_compute_dtypes}"
            )
        if req.input_dtype is not None and rb.input_dtype != req.input_dtype:
            violations.append(
                f"operator {label!r}: input_dtype drift requested={req.input_dtype!r} "
                f"actual={rb.input_dtype!r}"
            )
        if req.compute_dtype is not None and rb.compute_dtype != req.compute_dtype:
            violations.append(
                f"operator {label!r}: compute_dtype drift requested={req.compute_dtype!r} "
                f"actual={rb.compute_dtype!r}"
            )
        if rb.actual_backend_id not in allowed_backends:
            violations.append(
                f"operator {label!r}: actual backend {rb.actual_backend_id!r} "
                f"is not in approved backends {allowed_backends}"
            )

        backend_changed = rb.actual_backend_id != req.requested_backend_id
        if backend_changed and not rb.fallback_triggered:
            violations.append(
                f"operator {label!r}: silent backend switch detected "
                f"(requested={req.requested_backend_id!r}, actual={rb.actual_backend_id!r}, "
                "fallback_triggered=False)"
            )
        elif rb.fallback_triggered:
            fallback_tuple = (op_name, req.requested_backend_id, rb.actual_backend_id)
            if not backend_changed:
                violations.append(
                    f"operator {label!r}: fallback_triggered=True but requested and actual "
                    f"backend IDs are identical ({rb.actual_backend_id!r})"
                )
            elif not profile.allow_approved_fallbacks:
                violations.append(
                    f"operator {label!r}: unapproved fallback from "
                    f"{req.requested_backend_id!r} to {rb.actual_backend_id!r} "
                    f"(profile {profile.profile_id!r} forbids fallbacks)"
                )
            elif fallback_tuple not in profile.approved_fallbacks or not rb.fallback_approved:
                violations.append(
                    f"operator {label!r}: unapproved fallback from "
                    f"{req.requested_backend_id!r} to {rb.actual_backend_id!r} "
                    f"(fallback_approved={rb.fallback_approved}, reason={rb.fallback_reason!r})"
                )
        elif rb.fallback_approved:
            violations.append(
                f"operator {label!r}: fallback_approved=True while fallback_triggered=False"
            )

    return violations


def verify_strict_readback(
    profile: StrictBackendProfile,
    *,
    provider: RuntimeReadbackProvider,
    requests: Sequence[OperatorRequest],
    shape: Magi2ShapeRequest,
    expected_topology: Magi2Topology | None = None,
) -> StrictReadbackReport:
    """Validate runtime, topology, shape, and operator readbacks fail-closed."""
    _require(isinstance(profile, StrictBackendProfile), "profile must be a StrictBackendProfile")
    _require(
        isinstance(provider, RuntimeReadbackProvider),
        "provider must implement RuntimeReadbackProvider",
    )
    _require(isinstance(shape, Magi2ShapeRequest), "shape must be a Magi2ShapeRequest")
    if expected_topology is not None:
        _require(
            isinstance(expected_topology, Magi2Topology),
            "expected_topology must be a Magi2Topology",
        )

    runtime = provider.read_runtime_environment()
    topology = provider.read_topology()
    readbacks = tuple(provider.read_operator_readbacks(requests))

    violations: list[str] = []
    violations.extend(_check_runtime_determinism(profile, runtime))

    if topology.triple not in profile.approved_topologies:
        violations.append(
            f"unknown topology {topology.triple}; approved: {profile.approved_topologies}"
        )
    if expected_topology is not None and topology != expected_topology:
        violations.append(
            f"topology mismatch: expected {expected_topology.to_dict()}, got {topology.to_dict()}"
        )

    if shape.dtype not in profile.approved_dtypes:
        violations.append(
            f"shape dtype {shape.dtype!r} is not in approved dtypes {profile.approved_dtypes}"
        )
    matched_shape = profile.match_shape(shape)
    if matched_shape is None:
        violations.append(
            f"unknown shape {shape.to_dict()}; approved shapes: "
            f"{[s.shape_id for s in profile.approved_shapes]}"
        )

    violations.extend(_check_operator_readbacks(profile, requests, readbacks))

    if violations:
        summary = "; ".join(violations)
        raise StrictBackendProfileError(
            f"strict backend profile check failed for {profile.profile_id!r}: {summary}",
            violations=tuple(violations),
        )

    assert matched_shape is not None
    ordered_ops = tuple(
        sorted(readbacks, key=lambda r: (r.operator, -1 if r.layer is None else r.layer))
    )
    body = {
        "schema_version": PROFILE_SCHEMA_VERSION,
        "profile_id": profile.profile_id,
        "model_id": profile.model_id,
        "platform": profile.platform,
        "matched_shape_id": matched_shape.shape_id,
        "shape_request": shape.to_dict(),
        "topology": topology.to_dict(),
        "runtime": runtime.to_dict(),
        "operators": [op.to_dict() for op in ordered_ops],
    }
    return StrictReadbackReport(
        schema_version=PROFILE_SCHEMA_VERSION,
        profile_id=profile.profile_id,
        model_id=profile.model_id,
        platform=profile.platform,
        matched_shape_id=matched_shape.shape_id,
        shape_request=shape,
        topology=topology,
        runtime=runtime,
        operators=ordered_ops,
        readback_digest=_sha256_payload(body),
    )


def verify_readback_report(
    profile: StrictBackendProfile,
    report: StrictReadbackReport,
    *,
    expected_topology: Magi2Topology | None = None,
    expected_requests: Sequence[OperatorRequest] | None = None,
) -> StrictReadbackReport:
    """Re-verify a serialized/attached :class:`StrictReadbackReport` against ``profile``."""
    _require(isinstance(report, StrictReadbackReport), "report must be a StrictReadbackReport")
    # Re-parse via from_dict to verify digest integrity before checking policy.
    parsed = StrictReadbackReport.from_dict(report.to_dict())
    if parsed.profile_id != profile.profile_id:
        raise StrictBackendProfileError(
            f"readback profile_id {parsed.profile_id!r} != expected {profile.profile_id!r}"
        )
    if parsed.model_id != profile.model_id:
        raise StrictBackendProfileError(
            f"readback model_id {parsed.model_id!r} != expected {profile.model_id!r}"
        )
    seen_keys: set[tuple[str, int | None]] = set()
    dup_keys: list[tuple[str, int | None]] = []
    for op in parsed.operators:
        if op.key in seen_keys:
            dup_keys.append(op.key)
        seen_keys.add(op.key)
    if dup_keys:
        raise StrictBackendProfileError(
            f"duplicate OperatorReadback for operator key(s) in report: "
            f"{sorted(set(dup_keys), key=lambda k: (k[0], -1 if k[1] is None else k[1]))}"
        )
    requests = (
        tuple(expected_requests)
        if expected_requests is not None
        else tuple(
            OperatorRequest(
                operator=op.operator,
                requested_backend_id=op.requested_backend_id,
                requested_dtype=op.requested_dtype,
                input_dtype=op.input_dtype,
                compute_dtype=op.compute_dtype,
                layer=op.layer,
            )
            for op in parsed.operators
        )
    )

    class _ReportProvider:
        def read_runtime_environment(self) -> RuntimeDeterminismReadback:
            return parsed.runtime

        def read_topology(self) -> Magi2Topology:
            return parsed.topology

        def read_operator_readbacks(
            self, _requests: Sequence[OperatorRequest]
        ) -> tuple[OperatorReadback, ...]:
            return parsed.operators

    return verify_strict_readback(
        profile,
        provider=_ReportProvider(),
        requests=requests,
        shape=parsed.shape_request,
        expected_topology=expected_topology,
    )


def attach_readback_to_manifest(
    manifest: EvidenceManifest,
    report: StrictReadbackReport,
) -> EvidenceManifest:
    """Return a copy of ``manifest`` pinned to ``report.profile_id`` and ``report`` runtime."""
    _require(isinstance(manifest, EvidenceManifest), "manifest must be an EvidenceManifest")
    _require(isinstance(report, StrictReadbackReport), "report must be a StrictReadbackReport")
    _require(
        manifest.model_id == report.model_id,
        f"manifest.model_id ({manifest.model_id!r}) != report.model_id ({report.model_id!r})",
    )
    _require(
        manifest.profile == report.profile_id,
        f"manifest.profile ({manifest.profile!r}) != report.profile_id ({report.profile_id!r})",
    )
    return EvidenceManifest.create(
        model_id=manifest.model_id,
        profile=manifest.profile,
        code_revision=manifest.code_revision,
        weights_revision=manifest.weights_revision,
        adapter_version=manifest.adapter_version,
        runtime=report.to_manifest_runtime(),
        scheduler_config=manifest.scheduler_config,
        expected_steps=manifest.expected_steps,
    )


def _extract_manifest_readback(
    manifest: EvidenceManifest,
    *,
    label: str,
) -> StrictReadbackReport:
    if not manifest.runtime:
        raise StrictBackendProfileError(
            f"{label} manifest.runtime is empty; "
            "strict readback report is required before comparison"
        )
    return StrictReadbackReport.from_dict(manifest.runtime)


def compare_traces_under_strict_profile(
    expected: EvidenceTrace,
    actual: EvidenceTrace,
    *,
    profile: StrictBackendProfile,
    expected_readback: StrictReadbackReport | None = None,
    actual_readback: StrictReadbackReport | None = None,
    expected_requests: Sequence[OperatorRequest] | None = None,
    require_same_topology: bool = True,
    require_same_shape: bool = True,
    require_same_runtime_env: bool = True,
    raise_on_mismatch: bool = False,
) -> MismatchReport | None:
    """Verify strict profile and runtime readbacks **before** comparing two evidence traces.

    By default both traces must cover every operator declared in ``profile`` (or match
    ``expected_requests`` exactly when supplied) and share the same device, runtime
    version, PyTorch version, topology, shape, and actual backend/dtype mapping.
    """
    _require(isinstance(profile, StrictBackendProfile), "profile must be a StrictBackendProfile")
    _require(isinstance(expected, EvidenceTrace), "expected must be an EvidenceTrace")
    _require(isinstance(actual, EvidenceTrace), "actual must be an EvidenceTrace")

    exp_rb = (
        expected_readback
        if expected_readback is not None
        else _extract_manifest_readback(expected.manifest, label="expected")
    )
    act_rb = (
        actual_readback
        if actual_readback is not None
        else _extract_manifest_readback(actual.manifest, label="actual")
    )

    verified_exp = verify_readback_report(
        profile,
        exp_rb,
        expected_requests=expected_requests,
    )
    verified_act = verify_readback_report(
        profile,
        act_rb,
        expected_topology=verified_exp.topology if require_same_topology else None,
        expected_requests=expected_requests,
    )

    if expected_requests is None:
        required_ops = set(profile.approved_backends.keys())
        exp_op_names = {op.operator for op in verified_exp.operators}
        act_op_names = {op.operator for op in verified_act.operators}
        missing_exp = sorted(required_ops - exp_op_names)
        missing_act = sorted(required_ops - act_op_names)
        if missing_exp:
            raise StrictBackendProfileError(
                f"expected trace missing runtime readback for profile operator(s): {missing_exp}"
            )
        if missing_act:
            raise StrictBackendProfileError(
                f"actual trace missing runtime readback for profile operator(s): {missing_act}"
            )

    if require_same_runtime_env:
        for attr in ("device_name", "runtime_version", "torch_version"):
            exp_val = getattr(verified_exp.runtime, attr)
            act_val = getattr(verified_act.runtime, attr)
            if exp_val != act_val:
                raise StrictBackendProfileError(
                    f"runtime environment mismatch on {attr}: "
                    f"expected {exp_val!r}, actual {act_val!r}"
                )

    for label, manifest in (("expected", expected.manifest), ("actual", actual.manifest)):
        if manifest.profile != profile.profile_id:
            raise StrictBackendProfileError(
                f"{label} trace manifest.profile={manifest.profile!r} "
                f"!= profile.profile_id={profile.profile_id!r}"
            )
        if manifest.model_id != profile.model_id:
            raise StrictBackendProfileError(
                f"{label} trace manifest.model_id={manifest.model_id!r} "
                f"!= profile.model_id={profile.model_id!r}"
            )
        if manifest.code_revision != profile.code_revision:
            raise StrictBackendProfileError(
                f"{label} trace manifest.code_revision={manifest.code_revision!r} "
                f"!= profile.code_revision={profile.code_revision!r}"
            )
        if manifest.weights_revision != profile.weights_revision:
            raise StrictBackendProfileError(
                f"{label} trace manifest.weights_revision={manifest.weights_revision!r} "
                f"!= profile.weights_revision={profile.weights_revision!r}"
            )

    if verified_exp.matched_shape_id != verified_act.matched_shape_id:
        raise StrictBackendProfileError(
            f"shape envelope mismatch: expected {verified_exp.matched_shape_id!r}, "
            f"actual {verified_act.matched_shape_id!r}"
        )
    if require_same_shape and verified_exp.shape_request != verified_act.shape_request:
        raise StrictBackendProfileError(
            f"shape mismatch: expected {verified_exp.shape_request.to_dict()}, "
            f"actual {verified_act.shape_request.to_dict()}"
        )

    exp_ops = {
        op.key: (op.actual_backend_id, op.actual_dtype, op.input_dtype, op.compute_dtype)
        for op in verified_exp.operators
    }
    act_ops = {
        op.key: (op.actual_backend_id, op.actual_dtype, op.input_dtype, op.compute_dtype)
        for op in verified_act.operators
    }
    if exp_ops != act_ops:

        def _op_sort(item: tuple[tuple[str, int | None], Any]) -> tuple[str, int]:
            return (item[0][0], -1 if item[0][1] is None else item[0][1])

        raise StrictBackendProfileError(
            f"operator readback mismatch between expected and actual traces: "
            f"expected={sorted(exp_ops.items(), key=_op_sort)}, "
            f"actual={sorted(act_ops.items(), key=_op_sort)}"
        )
    if expected.manifest.runtime:
        manifest_exp = StrictReadbackReport.from_dict(expected.manifest.runtime)
        if manifest_exp.readback_digest != verified_exp.readback_digest:
            raise StrictBackendProfileError(
                "expected trace manifest.runtime digest does not match supplied expected_readback"
            )
    if actual.manifest.runtime:
        manifest_act = StrictReadbackReport.from_dict(actual.manifest.runtime)
        if manifest_act.readback_digest != verified_act.readback_digest:
            raise StrictBackendProfileError(
                "actual trace manifest.runtime digest does not match supplied actual_readback"
            )

    if raise_on_mismatch:
        assert_traces_equal(expected, actual)
        return None
    return compare_traces(expected, actual)


__all__ = [
    "APPROVED_MAGI2_SHAPES",
    "APPROVED_MAGI2_TOPOLOGIES",
    "BUILTIN_STRICT_PROFILES",
    "CUDA_APPROVED_BACKENDS",
    "CUDA_STRICT_PROFILE_ID",
    "DETERMINISTIC_CUBLAS_WORKSPACE_CONFIG",
    "MAGI2_APPROVED_COMPUTE_DTYPES",
    "MAGI2_APPROVED_OPERATOR_DTYPES",
    "MAGI2_CUDA_STRICT_PROFILE",
    "MAGI2_OPERATORS",
    "MAGI2_PREVIEW_FULL_SHAPE",
    "MAGI2_PREVIEW_REDUCED_3HEAD_SHAPE",
    "MAGI2_PREVIEW_REDUCED_6HEAD_SHAPE",
    "MAGI2_PREVIEW_REDUCED_SHAPE",
    "MAGI2_ROCM_STRICT_PROFILE",
    "PROFILE_SCHEMA_VERSION",
    "ROCM_APPROVED_BACKENDS",
    "ROCM_STRICT_PROFILE_ID",
    "SUPPORTED_PLATFORMS",
    "VALID_CUBLAS_WORKSPACE_CONFIGS",
    "Magi2ShapeRequest",
    "Magi2ShapeSpec",
    "Magi2Topology",
    "OperatorReadback",
    "OperatorRequest",
    "RuntimeDeterminismReadback",
    "RuntimeReadbackProvider",
    "StaticTestReadbackProvider",
    "StrictBackendProfile",
    "StrictBackendProfileError",
    "StrictReadbackReport",
    "TorchRuntimeReadbackProvider",
    "attach_readback_to_manifest",
    "compare_traces_under_strict_profile",
    "get_strict_backend_profile",
    "normalize_dtype_name",
    "strict_backend_environment",
    "verify_readback_report",
    "verify_strict_readback",
]
