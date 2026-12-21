# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Versioned schema for Task 68 train/rollout capture manifests."""

from __future__ import annotations

from dataclasses import dataclass, fields
from enum import Enum
from types import MappingProxyType
from typing import Any, Mapping, cast

import torch

from rl_engine.contracts.numerical import ContractResolveError, normalize_dtype_name
from rl_engine.runtime.plan import Implementation
from rl_engine.runtime.semantic_registry import OperatorInstanceProvenance

CAPTURE_MANIFEST_SCHEMA_VERSION = "rlkernel.capture.manifest.v1"
CAPTURE_BUNDLE_SCHEMA_VERSION = "rlkernel.capture.bundle.v1"
CAPTURE_COMPARE_SCHEMA_VERSION = "rlkernel.capture.compare.v1"
CAPTURE_VALIDATE_SCHEMA_VERSION = "rlkernel.capture.validate.v1"
CAPTURE_REPORT_KIND = "train_infer_logprob_parity"
SYNTHETIC_DISCLAIMER = (
    "Task 68 PR1 CPU synthetic tooling only; no real 40-layer weights were executed."
)


class CaptureError(ValueError):
    """Base error for capture validation failures."""


class CaptureSchemaError(CaptureError):
    """Manifest schema validation failed."""


class CaptureSide(str, Enum):
    ROLLOUT = "rollout"
    TRAIN = "train"


class RouteTag(str, Enum):
    PRODUCTION_PRODUCTION = "production/production"
    PRODUCTION_RL_KERNEL = "production/rl_kernel"
    RL_KERNEL_PRODUCTION = "rl_kernel/production"
    RL_KERNEL_RL_KERNEL = "rl_kernel/rl_kernel"

    @classmethod
    def _missing_(cls, value: Any) -> "RouteTag | None":
        if isinstance(value, str):
            aliases = {
                "P/P": "production/production",
                "P/R": "production/rl_kernel",
                "R/P": "rl_kernel/production",
                "R/R": "rl_kernel/rl_kernel",
            }
            normalized = value.strip()
            if normalized in aliases:
                return cls(aliases[normalized])
        return None


class StateKind(str, Enum):
    ACTIVATION = "activation"
    WEIGHT = "weight"
    GRADIENT = "gradient"
    OTHER = "other"
    GDN_RECURRENT_STATE = "gdn_recurrent_state"
    GDN_CONV_STATE = "gdn_conv_state"
    KV_CACHE = "kv_cache"
    MOE_ROUTER = "moe_router"
    MOE_EXPERT = "moe_expert"
    MOE_COMBINE = "moe_combine"
    POLICY_LOGPROB = "policy_logprob"
    INTERMEDIATE = "intermediate"
    LOGITS = "logits"


class Axis(str, Enum):
    LAYER = "layer"
    TOKEN = "token"
    EXPERT = "expert"
    SLOT = "slot"


class CompareStatus(str, Enum):
    PASS = "pass"
    MISMATCH = "mismatch"
    INVALID = "invalid"


ROUTE_TAG_TABLE: Mapping[RouteTag, tuple[Implementation, Implementation]] = MappingProxyType(
    {
        RouteTag.PRODUCTION_PRODUCTION: (
            Implementation.PRODUCTION,
            Implementation.PRODUCTION,
        ),
        RouteTag.PRODUCTION_RL_KERNEL: (
            Implementation.PRODUCTION,
            Implementation.RL_KERNEL,
        ),
        RouteTag.RL_KERNEL_PRODUCTION: (
            Implementation.RL_KERNEL,
            Implementation.PRODUCTION,
        ),
        RouteTag.RL_KERNEL_RL_KERNEL: (
            Implementation.RL_KERNEL,
            Implementation.RL_KERNEL,
        ),
    }
)


def route_tag_for(train: Implementation, rollout: Implementation) -> RouteTag:
    """Return the canonical ``<train>/<rollout>`` tag."""

    normalized_train = _coerce_implementation(train, "train")
    normalized_rollout = _coerce_implementation(rollout, "rollout")
    for tag, (expected_train, expected_rollout) in ROUTE_TAG_TABLE.items():
        if (normalized_train, normalized_rollout) == (expected_train, expected_rollout):
            return tag
    raise CaptureSchemaError("unknown train/rollout implementation pair")


def expected_implementation(tag: RouteTag, side: CaptureSide) -> Implementation:
    """Return the implementation that must have produced one side of a route tag."""

    normalized_tag = _coerce_enum(tag, RouteTag)
    normalized_side = _coerce_enum(side, CaptureSide)
    train_impl, rollout_impl = ROUTE_TAG_TABLE[normalized_tag]
    return train_impl if normalized_side is CaptureSide.TRAIN else rollout_impl


_EXTRA_DTYPE_ALIASES = {
    "fp64": "float64",
    "double": "float64",
    "long": "int64",
}
INTEGER_CAPTURE_DTYPE_NAMES: tuple[str, ...] = tuple(
    name
    for name in ("int8", "uint8", "int16", "uint16", "int32", "uint32", "int64", "uint64")
    if getattr(torch, name, None) is not None
)
FLOATING_CAPTURE_DTYPE_NAMES = frozenset({"float16", "bfloat16", "float32", "float64"})
CPU_CAPTURE_DTYPE_NAMES = (
    FLOATING_CAPTURE_DTYPE_NAMES | frozenset({"bool"}) | frozenset(INTEGER_CAPTURE_DTYPE_NAMES)
)
CAPTURE_DTYPE_NAMES = CPU_CAPTURE_DTYPE_NAMES | frozenset({"float8"})


def normalize_capture_dtype(dtype: str | Any) -> str:
    """Normalize contract dtypes and the extra CPU dtypes used by raw-bit tooling."""

    candidate = dtype.strip().lower() if isinstance(dtype, str) else dtype
    try:
        contract_name = normalize_dtype_name(candidate)
    except ContractResolveError:
        contract_name = None
    if contract_name is not None:
        if contract_name not in CAPTURE_DTYPE_NAMES:
            raise CaptureSchemaError(f"unsupported capture dtype {dtype!r}")
        return contract_name
    if isinstance(dtype, str):
        name = dtype.strip().lower().removeprefix("torch.")
        name = _EXTRA_DTYPE_ALIASES.get(name, name)
    else:
        name = str(dtype).strip().lower().removeprefix("torch.")
        name = _EXTRA_DTYPE_ALIASES.get(name, name)
    if name in CAPTURE_DTYPE_NAMES:
        return name
    raise CaptureSchemaError(f"unsupported capture dtype {dtype!r}")


def _serialize_value(value: Any) -> Any:
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, OperatorInstanceProvenance):
        return value.to_dict()
    if isinstance(value, CaptureModel):
        return value.to_dict()
    if isinstance(value, Mapping):
        return {str(key): _serialize_value(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_serialize_value(item) for item in value]
    return value


class CaptureModel:
    """Mixin providing strict JSON-compatible dictionaries."""

    def to_dict(self) -> dict[str, Any]:
        return {
            item.name: _serialize_value(getattr(self, item.name))
            for item in fields(cast(Any, self))
        }


def _exact_keys(payload: Any, expected: tuple[str, ...], context: str) -> Mapping[str, Any]:
    if not isinstance(payload, Mapping):
        raise CaptureSchemaError(f"{context} must be a JSON object")
    actual = set(payload)
    expected_set = set(expected)
    if actual != expected_set:
        missing = sorted(expected_set - actual)
        extra = sorted(actual - expected_set)
        raise CaptureSchemaError(f"{context} keys mismatch: missing={missing}, extra={extra}")
    return payload


def _require_str(value: Any, context: str) -> str:
    if not isinstance(value, str) or not value:
        raise CaptureSchemaError(f"{context} must be a non-empty string")
    return value


def _require_int(value: Any, context: str, *, minimum: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise CaptureSchemaError(f"{context} must be an integer")
    if minimum is not None and value < minimum:
        raise CaptureSchemaError(f"{context} must be >= {minimum}")
    return value


def _require_bool(value: Any, context: str) -> bool:
    if not isinstance(value, bool):
        raise CaptureSchemaError(f"{context} must be a boolean")
    return value


def _require_optional_nonnegative_int(value: Any, context: str) -> int | None:
    if value is None:
        return None
    return _require_int(value, context, minimum=0)


def _coerce_enum(value: Any, enum_type: type[Enum], context: str | None = None) -> Any:
    if isinstance(value, enum_type):
        return value
    try:
        return enum_type(value)
    except (TypeError, ValueError) as exc:
        label = context or enum_type.__name__
        raise CaptureSchemaError(f"{label} has invalid value {value!r}") from exc


def _coerce_implementation(value: Any, context: str) -> Implementation:
    if isinstance(value, Implementation):
        return value
    try:
        return Implementation(value)
    except (TypeError, ValueError) as exc:
        raise CaptureSchemaError(f"{context} has invalid implementation {value!r}") from exc


def _parse_int_tuple(value: Any, context: str, *, positive: bool = False) -> tuple[int, ...]:
    if not isinstance(value, (tuple, list)):
        raise CaptureSchemaError(f"{context} must be a list of integers")
    result = []
    for index, item in enumerate(value):
        minimum = 1 if positive else 0
        result.append(_require_int(item, f"{context}[{index}]", minimum=minimum))
    return tuple(result)


def _parse_sequence(value: Any, context: str) -> list[Any]:
    if not isinstance(value, (tuple, list)):
        raise CaptureSchemaError(f"{context} must be a list")
    return list(value)


@dataclass(frozen=True)
class ArtifactRef(CaptureModel):
    path: str
    sha256: str
    size_bytes: int

    def __post_init__(self) -> None:
        _require_str(self.path, "artifact.path")
        if self.path in {".", ".."} or "/" in self.path or "\\" in self.path:
            raise CaptureSchemaError("artifact.path must be a single path component")
        if not isinstance(self.sha256, str) or len(self.sha256) != 64:
            raise CaptureSchemaError("artifact.sha256 must be 64 lowercase hexadecimal characters")
        if any(char not in "0123456789abcdef" for char in self.sha256):
            raise CaptureSchemaError("artifact.sha256 must be 64 lowercase hexadecimal characters")
        _require_int(self.size_bytes, "artifact.size_bytes", minimum=0)

    @classmethod
    def from_dict(cls, payload: Any) -> "ArtifactRef":
        data = _exact_keys(payload, ("path", "sha256", "size_bytes"), "artifact")
        return cls(
            path=data["path"],
            sha256=data["sha256"],
            size_bytes=data["size_bytes"],
        )


@dataclass(frozen=True)
class ModelIdentity(CaptureModel):
    model_name: str
    revision: str
    dtype: str

    def __post_init__(self) -> None:
        _require_str(self.model_name, "model.model_name")
        _require_str(self.revision, "model.revision")
        object.__setattr__(self, "dtype", normalize_capture_dtype(self.dtype))

    @classmethod
    def from_dict(cls, payload: Any) -> "ModelIdentity":
        data = _exact_keys(payload, ("model_name", "revision", "dtype"), "model")
        return cls(
            model_name=data["model_name"],
            revision=data["revision"],
            dtype=data["dtype"],
        )


@dataclass(frozen=True)
class WorkloadIdentity(CaptureModel):
    workload_id: str
    active_token_keys: tuple[tuple[int, int], ...]

    def __post_init__(self) -> None:
        _require_str(self.workload_id, "workload.workload_id")
        raw_keys = _parse_sequence(self.active_token_keys, "workload.active_token_keys")
        if not raw_keys:
            raise CaptureSchemaError("workload.active_token_keys must not be empty")
        keys: list[tuple[int, int]] = []
        seen: set[tuple[int, int]] = set()
        for index, item in enumerate(raw_keys):
            if not isinstance(item, (tuple, list)) or len(item) != 2:
                raise CaptureSchemaError(
                    f"workload.active_token_keys[{index}] must be [sample, pos]"
                )
            sample_id = _require_int(item[0], f"workload.active_token_keys[{index}][0]", minimum=0)
            position = _require_int(item[1], f"workload.active_token_keys[{index}][1]", minimum=0)
            key = (sample_id, position)
            if key in seen:
                raise CaptureSchemaError(f"duplicate active token key {key!r}")
            seen.add(key)
            keys.append(key)
        object.__setattr__(self, "active_token_keys", tuple(keys))

    @property
    def active_token_count(self) -> int:
        return len(self.active_token_keys)

    @property
    def token_keys(self) -> tuple[tuple[int, int], ...]:
        return self.active_token_keys

    @classmethod
    def from_dict(cls, payload: Any) -> "WorkloadIdentity":
        data = _exact_keys(payload, ("workload_id", "active_token_keys"), "workload")
        return cls(
            workload_id=data["workload_id"],
            active_token_keys=data["active_token_keys"],
        )


@dataclass(frozen=True)
class ProducerIdentity(CaptureModel):
    source_path: str
    implementation: Implementation

    def __post_init__(self) -> None:
        _require_str(self.source_path, "producer.source_path")
        object.__setattr__(
            self,
            "implementation",
            _coerce_implementation(self.implementation, "producer.implementation"),
        )

    @classmethod
    def from_dict(cls, payload: Any) -> "ProducerIdentity":
        data = _exact_keys(payload, ("source_path", "implementation"), "producer")
        return cls(
            source_path=data["source_path"],
            implementation=data["implementation"],
        )


@dataclass(frozen=True)
class TopologySpec(CaptureModel):
    world_size: int

    def __post_init__(self) -> None:
        _require_int(self.world_size, "topology.world_size", minimum=1)

    @property
    def ranks(self) -> tuple[int, ...]:
        return tuple(range(self.world_size))

    @classmethod
    def from_dict(cls, payload: Any) -> "TopologySpec":
        data = _exact_keys(payload, ("world_size",), "topology")
        return cls(world_size=data["world_size"])


@dataclass(frozen=True)
class ShardSpec(CaptureModel):
    rank: int
    start: int
    length: int
    payload_key: str

    def __post_init__(self) -> None:
        _require_int(self.rank, "shard.rank", minimum=0)
        _require_int(self.start, "shard.start", minimum=0)
        _require_int(self.length, "shard.length", minimum=1)
        _require_str(self.payload_key, "shard.payload_key")

    @classmethod
    def from_dict(cls, payload: Any) -> "ShardSpec":
        data = _exact_keys(payload, ("rank", "start", "length", "payload_key"), "shard")
        return cls(
            rank=data["rank"],
            start=data["start"],
            length=data["length"],
            payload_key=data["payload_key"],
        )


_INSTANCE_PROVENANCE_KEYS = (
    "semantic_op",
    "backend_id",
    "target",
    "factory_reference",
    "concrete_implementation",
    "descriptor_fingerprint",
    "implementation_fingerprint",
    "instance_fingerprint",
    "factory_options",
    "factory_options_fingerprint",
    "schema_version",
)


def _instance_provenance_from_dict(payload: Any) -> OperatorInstanceProvenance:
    data = _exact_keys(payload, _INSTANCE_PROVENANCE_KEYS, "operator.instance")
    for field_name in _INSTANCE_PROVENANCE_KEYS:
        if field_name == "factory_options":
            if not isinstance(data[field_name], Mapping):
                raise CaptureSchemaError("operator.instance.factory_options must be an object")
            continue
        _require_str(data[field_name], f"operator.instance.{field_name}")
    return OperatorInstanceProvenance(
        semantic_op=data["semantic_op"],
        backend_id=data["backend_id"],
        target=data["target"],
        factory_reference=data["factory_reference"],
        concrete_implementation=data["concrete_implementation"],
        descriptor_fingerprint=data["descriptor_fingerprint"],
        implementation_fingerprint=data["implementation_fingerprint"],
        instance_fingerprint=data["instance_fingerprint"],
        factory_options=dict(data["factory_options"]),
        factory_options_fingerprint=data["factory_options_fingerprint"],
        schema_version=data["schema_version"],
    )


@dataclass(frozen=True)
class OperatorProvenance(CaptureModel):
    name: str
    semantic_op: str
    instance: OperatorInstanceProvenance
    fallback: bool = False
    fallback_reason: str | None = None

    def __post_init__(self) -> None:
        _require_str(self.name, "operator.name")
        _require_str(self.semantic_op, "operator.semantic_op")
        if not isinstance(self.instance, OperatorInstanceProvenance):
            raise CaptureSchemaError("operator.instance must be an OperatorInstanceProvenance")
        if self.instance.semantic_op != self.semantic_op:
            raise CaptureSchemaError(
                "operator.semantic_op must match operator.instance.semantic_op"
            )
        _require_bool(self.fallback, "operator.fallback")
        if self.fallback:
            _require_str(self.fallback_reason, "operator.fallback_reason")
        elif self.fallback_reason is not None:
            raise CaptureSchemaError("fallback_reason must be null when fallback is false")

    @classmethod
    def from_dict(cls, payload: Any) -> "OperatorProvenance":
        data = _exact_keys(
            payload,
            ("name", "semantic_op", "instance", "fallback", "fallback_reason"),
            "operator",
        )
        return cls(
            name=data["name"],
            semantic_op=data["semantic_op"],
            instance=_instance_provenance_from_dict(data["instance"]),
            fallback=data["fallback"],
            fallback_reason=data["fallback_reason"],
        )


@dataclass(frozen=True)
class TensorSpec(CaptureModel):
    name: str
    operator: str
    state_kind: StateKind
    dtype: str
    shape: tuple[int, ...]
    axis: Axis
    shards: tuple[ShardSpec, ...]
    replicated: bool = False
    owner_rank: int | None = None
    layer: int | None = None
    token: int | None = None
    expert: int | None = None
    slot: int | None = None

    def __post_init__(self) -> None:
        _require_str(self.name, "tensor.name")
        _require_str(self.operator, "tensor.operator")
        object.__setattr__(
            self, "state_kind", _coerce_enum(self.state_kind, StateKind, "tensor.state_kind")
        )
        object.__setattr__(self, "dtype", normalize_capture_dtype(self.dtype))
        shape = _parse_int_tuple(self.shape, "tensor.shape", positive=True)
        if not shape:
            raise CaptureSchemaError("tensor.shape must have at least one dimension")
        object.__setattr__(self, "shape", shape)
        object.__setattr__(self, "axis", _coerce_enum(self.axis, Axis, "tensor.axis"))
        object.__setattr__(self, "replicated", _require_bool(self.replicated, "tensor.replicated"))
        object.__setattr__(
            self,
            "owner_rank",
            _require_optional_nonnegative_int(self.owner_rank, "tensor.owner_rank"),
        )
        for field_name in ("layer", "token", "expert", "slot"):
            object.__setattr__(
                self,
                field_name,
                _require_optional_nonnegative_int(
                    getattr(self, field_name), f"tensor.{field_name}"
                ),
            )
        if getattr(self, self.axis.value) is not None:
            raise CaptureSchemaError(
                f"tensor.{self.axis.value} must be null because tensor.axis is "
                f"{self.axis.value!r}"
            )
        raw_shards = _parse_sequence(self.shards, "tensor.shards")
        if not raw_shards:
            raise CaptureSchemaError("tensor.shards must not be empty")
        shards = tuple(raw_shards)
        if not all(isinstance(shard, ShardSpec) for shard in shards):
            raise CaptureSchemaError("tensor.shards must contain ShardSpec values")
        ranks = [shard.rank for shard in shards]
        if len(set(ranks)) != len(ranks):
            raise CaptureSchemaError(f"tensor {self.name!r} has duplicate shard ranks")
        payload_keys = [shard.payload_key for shard in shards]
        if len(set(payload_keys)) != len(payload_keys):
            raise CaptureSchemaError(f"tensor {self.name!r} has duplicate payload keys")
        object.__setattr__(self, "shards", shards)
        if self.replicated:
            if self.owner_rank is not None and self.owner_rank not in ranks:
                raise CaptureSchemaError("replicated tensor owner_rank is not present in shards")
            for shard in shards:
                if shard.start != 0 or shard.length != self.shape[0]:
                    raise CaptureSchemaError(
                        f"replicated tensor {self.name!r} shards must span the logical shape"
                    )
        else:
            if self.owner_rank is not None:
                raise CaptureSchemaError("owner_rank is only valid for replicated tensors")
            for shard in shards:
                if shard.start + shard.length > self.shape[0]:
                    raise CaptureSchemaError(
                        f"tensor {self.name!r} shard extends beyond the logical shape"
                    )

    @property
    def effective_owner_rank(self) -> int:
        if self.owner_rank is not None:
            return self.owner_rank
        return min(shard.rank for shard in self.shards)

    def expected_shard_shape(self, shard: ShardSpec) -> tuple[int, ...]:
        if self.replicated:
            return self.shape
        return (shard.length, *self.shape[1:])

    def owner_rank_for_axis_index(self, index: int) -> int:
        if index < 0 or index >= self.shape[0]:
            raise CaptureSchemaError(
                f"axis coordinate {index} out of range for tensor {self.name!r}"
            )
        if self.replicated:
            return self.effective_owner_rank
        for shard in self.shards:
            if shard.start <= index < shard.start + shard.length:
                return shard.rank
        raise CaptureSchemaError(
            f"no shard covers axis coordinate {index} for tensor {self.name!r}"
        )

    @classmethod
    def from_dict(cls, payload: Any) -> "TensorSpec":
        data = _exact_keys(
            payload,
            (
                "name",
                "operator",
                "state_kind",
                "dtype",
                "shape",
                "axis",
                "shards",
                "replicated",
                "owner_rank",
                "layer",
                "token",
                "expert",
                "slot",
            ),
            "tensor",
        )
        return cls(
            name=data["name"],
            operator=data["operator"],
            state_kind=data["state_kind"],
            dtype=data["dtype"],
            shape=data["shape"],
            axis=data["axis"],
            shards=tuple(
                ShardSpec.from_dict(item)
                for item in _parse_sequence(data["shards"], "tensor.shards")
            ),
            replicated=data["replicated"],
            owner_rank=data["owner_rank"],
            layer=data["layer"],
            token=data["token"],
            expert=data["expert"],
            slot=data["slot"],
        )


def validate_shard_coverage(
    tensor_spec: TensorSpec,
    topology: TopologySpec,
    *,
    error_type: type[CaptureError] = CaptureSchemaError,
) -> None:
    """Validate single-axis shard ranks and exact coverage for one tensor."""

    known_ranks = set(topology.ranks)
    present_ranks = {shard.rank for shard in tensor_spec.shards}
    if present_ranks != known_ranks:
        missing = sorted(known_ranks - present_ranks)
        extra = sorted(present_ranks - known_ranks)
        raise error_type(
            f"tensor {tensor_spec.name!r} shard ranks mismatch: "
            f"missing={missing}, extra={extra}"
        )
    if tensor_spec.replicated:
        for shard in tensor_spec.shards:
            if shard.start != 0 or shard.length != tensor_spec.shape[0]:
                raise error_type(
                    f"replicated tensor {tensor_spec.name!r} shards must cover the logical shape"
                )
        return
    cursor = 0
    for shard in sorted(tensor_spec.shards, key=lambda item: item.start):
        if shard.start < cursor:
            raise error_type(f"tensor {tensor_spec.name!r} has overlapping shard ranks")
        if shard.start > cursor:
            raise error_type(f"tensor {tensor_spec.name!r} has a shard gap")
        cursor += shard.length
    if cursor != tensor_spec.shape[0]:
        if cursor < tensor_spec.shape[0]:
            raise error_type(f"tensor {tensor_spec.name!r} has a shard gap")
        raise error_type(f"tensor {tensor_spec.name!r} has overlapping shard ranges")


@dataclass(frozen=True)
class CaptureManifest(CaptureModel):
    schema_version: str
    capture_id: str
    side: CaptureSide
    route_tag: RouteTag
    model: ModelIdentity
    workload: WorkloadIdentity
    producer: ProducerIdentity
    topology: TopologySpec
    operators: tuple[OperatorProvenance, ...]
    tensors: tuple[TensorSpec, ...]
    artifact: ArtifactRef | None = None

    def __post_init__(self) -> None:
        if self.schema_version != CAPTURE_MANIFEST_SCHEMA_VERSION:
            raise CaptureSchemaError(
                f"manifest.schema_version must be {CAPTURE_MANIFEST_SCHEMA_VERSION!r}"
            )
        _require_str(self.capture_id, "manifest.capture_id")
        object.__setattr__(self, "side", _coerce_enum(self.side, CaptureSide, "manifest.side"))
        object.__setattr__(
            self, "route_tag", _coerce_enum(self.route_tag, RouteTag, "manifest.route_tag")
        )
        if not isinstance(self.model, ModelIdentity):
            raise CaptureSchemaError("manifest.model must be a ModelIdentity")
        if not isinstance(self.workload, WorkloadIdentity):
            raise CaptureSchemaError("manifest.workload must be a WorkloadIdentity")
        if not isinstance(self.producer, ProducerIdentity):
            raise CaptureSchemaError("manifest.producer must be a ProducerIdentity")
        if not isinstance(self.topology, TopologySpec):
            raise CaptureSchemaError("manifest.topology must be a TopologySpec")
        if self.artifact is not None and not isinstance(self.artifact, ArtifactRef):
            raise CaptureSchemaError("manifest.artifact must be an ArtifactRef")
        expected_impl = expected_implementation(self.route_tag, self.side)
        if self.producer.implementation is not expected_impl:
            raise CaptureSchemaError(
                f"producer implementation {self.producer.implementation.value!r} does not match "
                f"route_tag {self.route_tag.value!r} for side {self.side.value!r}; "
                f"expected {expected_impl.value!r}"
            )
        operators = tuple(self.operators)
        if not operators or not all(isinstance(item, OperatorProvenance) for item in operators):
            raise CaptureSchemaError("manifest.operators must contain OperatorProvenance values")
        operator_names = [operator.name for operator in operators]
        if len(set(operator_names)) != len(operator_names):
            raise CaptureSchemaError("manifest.operators has duplicate names")
        object.__setattr__(self, "operators", operators)
        tensors = tuple(self.tensors)
        if not tensors or not all(isinstance(item, TensorSpec) for item in tensors):
            raise CaptureSchemaError("manifest.tensors must contain TensorSpec values")
        tensor_names = [tensor.name for tensor in tensors]
        if len(set(tensor_names)) != len(tensor_names):
            raise CaptureSchemaError("manifest.tensors has duplicate names")
        payload_keys: list[str] = []
        token_key_count = self.workload.active_token_count
        for tensor in tensors:
            if tensor.operator not in set(operator_names):
                raise CaptureSchemaError(
                    f"tensor {tensor.name!r} references unknown operator {tensor.operator!r}"
                )
            validate_shard_coverage(tensor, self.topology)
            if tensor.axis is Axis.TOKEN:
                if tensor.shape[0] != token_key_count:
                    raise CaptureSchemaError(
                        f"tensor {tensor.name!r} token axis must match unpadded active token keys"
                    )
            if tensor.token is not None and tensor.token >= token_key_count:
                raise CaptureSchemaError(
                    f"tensor {tensor.name!r} token coordinate is outside active token keys"
                )
            payload_keys.extend(shard.payload_key for shard in tensor.shards)
        if len(set(payload_keys)) != len(payload_keys):
            raise CaptureSchemaError("manifest has duplicate shard payload keys across tensors")
        object.__setattr__(self, "tensors", tensors)

    @property
    def payload_keys(self) -> tuple[str, ...]:
        return tuple(shard.payload_key for tensor in self.tensors for shard in tensor.shards)

    def tensor_by_name(self) -> dict[str, TensorSpec]:
        return {tensor.name: tensor for tensor in self.tensors}

    def operator_by_name(self) -> dict[str, OperatorProvenance]:
        return {operator.name: operator for operator in self.operators}

    @classmethod
    def from_dict(cls, payload: Any) -> "CaptureManifest":
        data = _exact_keys(
            payload,
            (
                "schema_version",
                "capture_id",
                "side",
                "route_tag",
                "model",
                "workload",
                "producer",
                "topology",
                "operators",
                "tensors",
                "artifact",
            ),
            "manifest",
        )
        artifact_payload = data["artifact"]
        if artifact_payload is None:
            raise CaptureSchemaError("manifest.artifact must not be null")
        return cls(
            schema_version=data["schema_version"],
            capture_id=data["capture_id"],
            side=data["side"],
            route_tag=data["route_tag"],
            model=ModelIdentity.from_dict(data["model"]),
            workload=WorkloadIdentity.from_dict(data["workload"]),
            producer=ProducerIdentity.from_dict(data["producer"]),
            topology=TopologySpec.from_dict(data["topology"]),
            operators=tuple(
                OperatorProvenance.from_dict(item)
                for item in _parse_sequence(data["operators"], "manifest.operators")
            ),
            tensors=tuple(
                TensorSpec.from_dict(item)
                for item in _parse_sequence(data["tensors"], "manifest.tensors")
            ),
            artifact=ArtifactRef.from_dict(artifact_payload),
        )


@dataclass(frozen=True)
class CaptureBundle:
    schema_version: str
    capture_id: str
    side: CaptureSide
    route_tag: RouteTag
    origins: Mapping[str, str]
    tensors: Mapping[str, torch.Tensor]

    def __post_init__(self) -> None:
        if self.schema_version != CAPTURE_BUNDLE_SCHEMA_VERSION:
            raise CaptureSchemaError(
                f"bundle.schema_version must be {CAPTURE_BUNDLE_SCHEMA_VERSION!r}"
            )
        _require_str(self.capture_id, "bundle.capture_id")
        object.__setattr__(self, "side", _coerce_enum(self.side, CaptureSide, "bundle.side"))
        object.__setattr__(
            self, "route_tag", _coerce_enum(self.route_tag, RouteTag, "bundle.route_tag")
        )
        if not isinstance(self.origins, Mapping):
            raise CaptureSchemaError("bundle.origins must be an object")
        if not isinstance(self.tensors, Mapping):
            raise CaptureSchemaError("bundle.tensors must be an object")
        if set(self.origins) != set(self.tensors):
            raise CaptureSchemaError("bundle.origins keys must match bundle.tensors keys")
        for payload_key, origin in self.origins.items():
            _require_str(payload_key, "bundle payload_key")
            if origin != self.capture_id:
                raise CaptureSchemaError(
                    f"bundle origin for {payload_key!r} must equal capture_id {self.capture_id!r}"
                )
        for payload_key, value in self.tensors.items():
            if not isinstance(value, torch.Tensor):
                raise CaptureSchemaError(f"bundle tensor {payload_key!r} is not a torch.Tensor")
        object.__setattr__(self, "origins", MappingProxyType(dict(self.origins)))
        object.__setattr__(self, "tensors", MappingProxyType(dict(self.tensors)))


__all__ = [
    "CAPTURE_BUNDLE_SCHEMA_VERSION",
    "CAPTURE_COMPARE_SCHEMA_VERSION",
    "CAPTURE_MANIFEST_SCHEMA_VERSION",
    "CAPTURE_REPORT_KIND",
    "CAPTURE_VALIDATE_SCHEMA_VERSION",
    "CAPTURE_DTYPE_NAMES",
    "CPU_CAPTURE_DTYPE_NAMES",
    "FLOATING_CAPTURE_DTYPE_NAMES",
    "INTEGER_CAPTURE_DTYPE_NAMES",
    "ROUTE_TAG_TABLE",
    "SYNTHETIC_DISCLAIMER",
    "ArtifactRef",
    "Axis",
    "CaptureBundle",
    "CaptureError",
    "CaptureManifest",
    "CaptureModel",
    "CaptureSchemaError",
    "CaptureSide",
    "CompareStatus",
    "ModelIdentity",
    "OperatorProvenance",
    "ProducerIdentity",
    "RouteTag",
    "ShardSpec",
    "StateKind",
    "TensorSpec",
    "TopologySpec",
    "WorkloadIdentity",
    "expected_implementation",
    "normalize_capture_dtype",
    "route_tag_for",
    "validate_shard_coverage",
]
