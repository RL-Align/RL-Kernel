# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Deterministic, bounded, bucket-validated selection cache for operator tuning."""

from __future__ import annotations

import hashlib
import json
import threading
from collections import OrderedDict, deque
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import InitVar, dataclass, replace
from enum import Enum
from types import MappingProxyType
from typing import Any

from rl_engine.runtime.performance.schema import (
    ExecutionPhase,
    OperatorWorkloadKey,
    _is_nonneg_int,
    _is_pos_int,
)
from rl_engine.runtime.performance.store import PerformanceStore
from rl_engine.runtime.selector.policy import (
    OperatorSelector,
    SelectionDecision,
    SelectionPolicy,
    check_direction_compatibility,
)
from rl_engine.runtime.semantic_registry import (
    JsonRecord,
    OperatorBackendDescriptor,
    OperatorRequirements,
    SemanticOperatorCatalog,
    canonical_fingerprint,
    normalize_dtype,
)

SELECTION_CACHE_KEY_SCHEMA_VERSION = "rlkernel.runtime.selector.cache_key.v1"
CACHE_LOOKUP_RESULT_SCHEMA_VERSION = "rlkernel.runtime.selector.cache_lookup.v1"
SHAPE_BUCKET_SCHEMA_VERSION = "rlkernel.runtime.selector.shape_bucket.v1"
CACHE_AUDIT_RECORD_SCHEMA_VERSION = "rlkernel.runtime.selector.cache_audit.v1"

_TOPOLOGY_FIELDS = ("world_size", "tp_size", "cp_size", "ep_size", "dp_size", "pp_size")
_TOPOLOGY_ALIASES: Mapping[str, str] = {
    "world_size": "world_size",
    **{k: f"{p}_size" for p, full in (
        ("tp", "tensor_parallel_size"), ("cp", "context_parallel_size"),
        ("ep", "expert_parallel_size"), ("dp", "data_parallel_size"),
        ("pp", "pipeline_parallel_size"),
    ) for k in (p, f"{p}_size", full)},
}


class SelectionCacheError(RuntimeError):
    """Base fail-closed error for selection cache key, bucket, or consistency failures."""


class UnsupportedBucketError(SelectionCacheError):
    """Raised when a shape or bucket_id is not explicitly validated."""

    def __init__(
        self,
        message: str,
        *,
        shape: tuple[int, ...] | None = None,
        bucket_id: str | None = None,
        validated_buckets: Sequence[str] = (),
    ) -> None:
        super().__init__(message)
        self.shape = shape
        self.bucket_id = bucket_id
        self.validated_buckets = tuple(validated_buckets)


class ExecutionDirection(str, Enum):
    FORWARD = "forward"
    BACKWARD = "backward"


def _set(obj: Any, **kwargs: Any) -> None:
    for name, value in kwargs.items():
        object.__setattr__(obj, name, value)


def _require_nonempty_str(value: Any, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a non-empty string")
    return value.strip()


def _normalize_shape(shape: Any, field_name: str = "shape") -> tuple[int, ...]:
    if isinstance(shape, (str, bytes)) or not isinstance(shape, Sequence):
        raise ValueError(f"{field_name} must be a non-empty sequence of non-negative ints")
    dims = tuple(shape)
    if not dims or any(not _is_nonneg_int(d) for d in dims):
        raise ValueError(f"{field_name} must be a non-empty tuple of non-negative ints")
    return dims


def _normalize_optional_counts(counts: Any) -> tuple[int, ...] | None:
    if counts is None:
        return None
    if isinstance(counts, (str, bytes)) or not isinstance(counts, Sequence):
        raise ValueError("expert_token_counts must be a sequence of non-negative ints or None")
    normalized = tuple(counts)
    if any(not _is_nonneg_int(c) for c in normalized):
        raise ValueError("expert_token_counts entries must be non-negative ints")
    return normalized


def _normalize_software_versions(versions: Mapping[str, str]) -> Mapping[str, str]:
    if not isinstance(versions, Mapping) or not versions:
        raise ValueError("software_versions must be a non-empty mapping of strings")
    normalized: dict[str, str] = {}
    for raw_key, raw_value in versions.items():
        key = _require_nonempty_str(raw_key, "software_versions key").lower()
        value = _require_nonempty_str(raw_value, f"software_versions[{key!r}]")
        if key in normalized:
            raise ValueError(f"duplicate normalized software_versions key {key!r}")
        normalized[key] = value
    return MappingProxyType(dict(sorted(normalized.items())))


def extract_capabilities_digest(capabilities: Any) -> str | None:
    """Extract a canonical SHA-256 digest from a duck-typed capabilities object."""
    if capabilities is None:
        return None
    for attr in ("cache_key", "fingerprint"):
        if hasattr(capabilities, attr):
            candidate = getattr(capabilities, attr)
            raw = candidate() if callable(candidate) else candidate
            if raw is None:
                raise ValueError(f"capabilities.{attr} must not return None")
            if isinstance(raw, str):
                raw = _require_nonempty_str(raw, "capabilities digest")
            elif isinstance(raw, (Mapping, Sequence)) and not raw:
                raise ValueError(f"capabilities.{attr} must not be empty")
            return canonical_fingerprint(raw)
    raise TypeError("capabilities must provide a cache_key() or fingerprint() method/attribute")


def compute_policy_fingerprint(policy: SelectionPolicy) -> str:
    """Compute a deterministic fingerprint covering all SelectionPolicy fields."""
    if not isinstance(policy, SelectionPolicy):
        raise TypeError("policy must be a SelectionPolicy")
    return canonical_fingerprint(policy.to_dict())


def compute_requirements_fingerprint(requirements: OperatorRequirements) -> str:
    """Compute a deterministic fingerprint covering all OperatorRequirements fields."""
    if not isinstance(requirements, OperatorRequirements):
        raise TypeError("requirements must be an OperatorRequirements")
    return canonical_fingerprint(requirements.to_dict())


def compute_candidate_backends_fingerprint(
    candidates: OperatorSelector | SemanticOperatorCatalog,
    *,
    semantic_op: str,
    candidate_backends: Sequence[str] | None = None,
) -> str:
    """Compute a deterministic fingerprint for the effective candidate backend set."""
    catalog = candidates.catalog if isinstance(candidates, OperatorSelector) else candidates
    if not isinstance(catalog, SemanticOperatorCatalog):
        raise TypeError("candidates must be an OperatorSelector or SemanticOperatorCatalog")
    op = _require_nonempty_str(semantic_op, "semantic_op")
    if candidate_backends is None:
        resolved = [
            (d.backend_id, d.descriptor_fingerprint) for d in catalog.backend_descriptors(op)
        ]
        return canonical_fingerprint({"explicit": False, "candidates": resolved})
    if (
        isinstance(candidate_backends, (str, bytes))
        or not isinstance(candidate_backends, Sequence)
        or not all(isinstance(b, str) for b in candidate_backends)
    ):
        raise TypeError("candidate_backends must be a sequence of backend ID strings or None")
    ids = dict.fromkeys(b.strip() for b in candidate_backends if b.strip())
    resolved = [
        (bid, d.descriptor_fingerprint if (d := catalog.backend_descriptor(op, bid)) else None)
        for bid in ids
    ]
    return canonical_fingerprint({"explicit": True, "candidates": resolved})


def _workload_slice(source: OperatorWorkloadKey | SelectionCacheKey) -> tuple[Any, ...]:
    if isinstance(source, OperatorWorkloadKey):
        return (
            source.semantic_op, f"{source.device_type}:{source.device_model}",
            source.phase, source.dtype, source.layout, source.shape,
            source.numerical_contract_id, source.expert_token_counts,
            source.speculative_draft_len,
        )
    return (
        source.operator, source.chip, source.phase, source.dtype, source.layout,
        source.shape, source.numerical_rules, source.expert_token_counts, source.draft_length,
    )


def compute_store_fingerprint(
    source: OperatorSelector | PerformanceStore,
    *,
    workload: OperatorWorkloadKey | None = None,
    key: SelectionCacheKey | None = None,
) -> str:
    """Compute a deterministic fingerprint over relevant PerformanceStore records."""
    store = source.store if isinstance(source, OperatorSelector) else source
    if not isinstance(store, PerformanceStore):
        raise TypeError("source must be an OperatorSelector or PerformanceStore")
    if workload is not None and key is not None:
        raise ValueError("provide at most one of workload or key")
    target: tuple[Any, ...] | None = None
    if workload is not None:
        if not isinstance(workload, OperatorWorkloadKey):
            raise TypeError("workload must be an OperatorWorkloadKey")
        target = _workload_slice(workload)
    elif key is not None:
        if not isinstance(key, SelectionCacheKey):
            raise TypeError("key must be a SelectionCacheKey")
        target = _workload_slice(key)
    records = [
        r
        for r in store.operator_records()
        if target is None or _workload_slice(r.workload) == target
    ]
    return canonical_fingerprint(
        [
            (
                r.workload.key_fingerprint, r.backend_id, r.descriptor_fingerprint,
                r.implementation_fingerprint, r.factory_options_fingerprint, r.record_fingerprint,
            )
            for r in records
        ]
    )


def compute_implementation_fingerprint(
    candidates: SemanticOperatorCatalog | Sequence[OperatorBackendDescriptor] | Mapping[str, str],
    *,
    semantic_op: str | None = None,
    candidate_backends: Sequence[str] | None = None,
) -> str:
    """Compute a deterministic fingerprint for the registered candidate implementation set."""
    if isinstance(candidates, Mapping):
        return canonical_fingerprint(
            {
                _require_nonempty_str(k, "backend_id"): _require_nonempty_str(v, f"fp[{k!r}]")
                for k, v in candidates.items()
            }
        )
    if isinstance(candidates, SemanticOperatorCatalog):
        if semantic_op is None:
            raise ValueError("semantic_op is required when fingerprinting a catalog")
        descs = list(candidates.backend_descriptors(semantic_op))
        if candidate_backends is not None:
            allowed = {b.strip() for b in candidate_backends if b.strip()}
            descs = [d for d in descs if d.backend_id in allowed]
    else:
        descs = list(candidates)
        if not all(isinstance(d, OperatorBackendDescriptor) for d in descs):
            raise TypeError("candidates must be a catalog, mapping, or sequence of descriptors")
    return canonical_fingerprint(
        [
            {
                "semantic_op": d.semantic_op,
                "backend_id": d.backend_id,
                "descriptor_fingerprint": d.descriptor_fingerprint,
                "version_or_build_fingerprint": d.version_or_build_fingerprint,
            }
            for d in sorted(descs, key=lambda d: (d.semantic_op, d.backend_id))
        ]
    )


@dataclass(frozen=True)
class TopologyKey(JsonRecord):
    """Canonical parallel topology dimensions for cache keying."""

    world_size: int = 1
    tp_size: int = 1
    cp_size: int = 1
    ep_size: int = 1
    dp_size: int = 1
    pp_size: int = 1

    def __post_init__(self) -> None:
        for attr in _TOPOLOGY_FIELDS:
            if not _is_pos_int(getattr(self, attr)):
                raise ValueError(f"topology.{attr} must be an int >= 1 (bool rejected)")

    @classmethod
    def from_mapping(
        cls, topology: TopologyKey | Mapping[str, Any], *, strict: bool = True
    ) -> TopologyKey:
        if isinstance(topology, TopologyKey):
            return topology
        if not isinstance(topology, Mapping):
            raise TypeError("topology must be a TopologyKey or Mapping")
        resolved: dict[str, int] = {}
        for raw_key, value in topology.items():
            canonical = _TOPOLOGY_ALIASES.get(
                _require_nonempty_str(raw_key, "topology key").lower()
            )
            if canonical is None:
                if strict:
                    raise ValueError(f"unsupported topology key {raw_key!r}")
                continue
            if not _is_pos_int(value):
                raise ValueError(f"topology.{canonical} must be an int >= 1 (bool rejected)")
            if canonical in resolved and resolved[canonical] != value:
                raise ValueError(f"conflicting topology values for {canonical!r}")
            resolved[canonical] = value
        return cls(**resolved)


@dataclass(frozen=True)
class ShapeBucketSpec(JsonRecord):
    """Explicit specification for one validated (or unvalidated) shape bucket."""

    bucket_id: str
    shape: tuple[int, ...]
    validated: bool = True
    operator: str | None = None
    phase: ExecutionPhase | None = None
    dtype: str | None = None
    layout: str | None = None
    validation_evidence: str = ""
    schema_version: str = SHAPE_BUCKET_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != SHAPE_BUCKET_SCHEMA_VERSION:
            raise ValueError(f"unsupported shape bucket schema version {self.schema_version!r}")
        if not isinstance(self.validated, bool) or not isinstance(self.validation_evidence, str):
            raise ValueError("validated must be bool and validation_evidence must be str")
        opt = lambda v, n: _require_nonempty_str(v, n) if v is not None else None  # noqa: E731
        _set(
            self,
            bucket_id=_require_nonempty_str(self.bucket_id, "bucket_id"),
            shape=_normalize_shape(self.shape, "shape"),
            operator=opt(self.operator, "operator"),
            phase=ExecutionPhase(self.phase) if self.phase is not None else None,
            dtype=normalize_dtype(opt(self.dtype, "dtype")) if self.dtype is not None else None,
            layout=opt(self.layout, "layout"),
        )

    def matches(
        self,
        shape: Sequence[int],
        *,
        operator: str | None = None,
        phase: ExecutionPhase | str | None = None,
        dtype: str | None = None,
        layout: str | None = None,
    ) -> bool:
        """Exact shape and optional scope match; never extrapolates across shapes."""
        return (
            _normalize_shape(shape) == self.shape
            and (self.operator is None or operator is None or operator.strip() == self.operator)
            and (self.phase is None or phase is None or ExecutionPhase(phase) is self.phase)
            and (self.dtype is None or dtype is None or normalize_dtype(dtype) == self.dtype)
            and (self.layout is None or layout is None or layout.strip() == self.layout)
        )

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> ShapeBucketSpec:
        data = dict(payload)
        data["shape"] = tuple(data["shape"])
        return cls(**data)


def validate_bucket(
    shape: Sequence[int],
    buckets: Iterable[ShapeBucketSpec],
    *,
    bucket_id: str | None = None,
    operator: str | None = None,
    phase: ExecutionPhase | str | None = None,
    dtype: str | None = None,
    layout: str | None = None,
) -> ShapeBucketSpec:
    """Validate exact membership in a validated ShapeBucketSpec; fails closed otherwise."""
    norm_shape = _normalize_shape(shape)
    by_id: dict[str, ShapeBucketSpec] = {}
    for spec in buckets:
        if not isinstance(spec, ShapeBucketSpec):
            raise TypeError("buckets must contain ShapeBucketSpec instances")
        if spec.bucket_id in by_id and by_id[spec.bucket_id] != spec:
            raise SelectionCacheError(f"conflicting bucket specs for bucket_id {spec.bucket_id!r}")
        by_id[spec.bucket_id] = spec

    valid_ids = tuple(sorted(bid for bid, s in by_id.items() if s.validated))
    scope = dict(operator=operator, phase=phase, dtype=dtype, layout=layout)

    def _fail(msg: str, bid: str | None = None) -> UnsupportedBucketError:
        return UnsupportedBucketError(
            msg, shape=norm_shape, bucket_id=bid, validated_buckets=valid_ids
        )

    if bucket_id is not None:
        bid = _require_nonempty_str(bucket_id, "bucket_id")
        spec = by_id.get(bid)
        if spec is None:
            raise _fail(f"bucket_id {bid!r} is not registered in validated buckets", bid)
        if not spec.validated:
            raise _fail(f"bucket_id {bid!r} for shape {spec.shape} is not validated", bid)
        if not spec.matches(norm_shape, **scope):
            raise _fail(
                f"shape {norm_shape} does not match validated bucket {bid!r} "
                f"(expected {spec.shape})",
                bid,
            )
        return spec

    matching = [s for s in by_id.values() if s.matches(norm_shape, **scope)]
    valid_matches = [s for s in matching if s.validated]
    if not valid_matches:
        detail = (
            "matched only unvalidated bucket(s)"
            if matching
            else "does not match any validated bucket"
        )
        raise _fail(f"shape {norm_shape} {detail}")
    if len(valid_matches) > 1:
        ids = ", ".join(sorted(s.bucket_id for s in valid_matches))
        raise _fail(f"shape {norm_shape} ambiguously matches validated buckets: {ids}")
    return valid_matches[0]


@dataclass(frozen=True)
class SelectionCacheKey(JsonRecord):
    """Immutable, canonical cache key covering all Task 34 invalidation dimensions."""

    operator: str
    chip: str
    software_versions: Mapping[str, str]
    implementation_fingerprint: str
    numerical_rules: str
    dtype: str
    layout: str
    shape: tuple[int, ...]
    bucket_id: str
    phase: ExecutionPhase
    direction: ExecutionDirection
    topology: TopologyKey
    policy_fingerprint: str
    expert_token_counts: tuple[int, ...] | None = None
    draft_length: int | None = None
    capabilities_digest: str | None = None
    requirements_fingerprint: str | None = None
    candidate_backends_fingerprint: str | None = None
    store_fingerprint: str | None = None
    schema_version: str = SELECTION_CACHE_KEY_SCHEMA_VERSION
    capabilities: InitVar[Any] = None

    def __post_init__(self, capabilities: Any) -> None:
        if self.schema_version != SELECTION_CACHE_KEY_SCHEMA_VERSION:
            raise ValueError(f"unsupported cache key schema version {self.schema_version!r}")
        if self.draft_length is not None and not _is_nonneg_int(self.draft_length):
            raise ValueError("draft_length must be a non-negative int (bool rejected) or None")
        cap: str | None
        if capabilities is not None:
            cap = extract_capabilities_digest(capabilities)
            if self.capabilities_digest is not None:
                existing_cap = _require_nonempty_str(
                    self.capabilities_digest, "capabilities_digest"
                )
                if existing_cap != cap:
                    raise ValueError("capabilities_digest disagrees with provided capabilities")
        elif self.capabilities_digest is not None:
            cap = _require_nonempty_str(self.capabilities_digest, "capabilities_digest")
        else:
            cap = None
        opt = lambda v, n: _require_nonempty_str(v, n) if v is not None else None  # noqa: E731
        _set(
            self,
            operator=_require_nonempty_str(self.operator, "operator"),
            chip=_require_nonempty_str(self.chip, "chip"),
            software_versions=_normalize_software_versions(self.software_versions),
            implementation_fingerprint=_require_nonempty_str(
                self.implementation_fingerprint, "implementation_fingerprint"
            ),
            numerical_rules=_require_nonempty_str(self.numerical_rules, "numerical_rules"),
            dtype=normalize_dtype(_require_nonempty_str(self.dtype, "dtype")),
            layout=_require_nonempty_str(self.layout, "layout"),
            shape=_normalize_shape(self.shape, "shape"),
            bucket_id=_require_nonempty_str(self.bucket_id, "bucket_id"),
            phase=ExecutionPhase(self.phase),
            direction=ExecutionDirection(self.direction),
            topology=TopologyKey.from_mapping(self.topology, strict=True),
            policy_fingerprint=_require_nonempty_str(self.policy_fingerprint, "policy_fingerprint"),
            expert_token_counts=_normalize_optional_counts(self.expert_token_counts),
            capabilities_digest=cap,
            requirements_fingerprint=opt(self.requirements_fingerprint, "requirements_fingerprint"),
            candidate_backends_fingerprint=opt(
                self.candidate_backends_fingerprint, "candidate_backends_fingerprint"
            ),
            store_fingerprint=opt(self.store_fingerprint, "store_fingerprint"),
        )
        encoded = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))
        _set(self, _cjson=encoded, _digest=hashlib.sha256(encoded.encode("utf-8")).hexdigest())

    def canonical_json(self) -> str:
        return self.__dict__["_cjson"]

    def digest(self) -> str:
        return self.__dict__["_digest"]

    def __hash__(self) -> int:
        return hash(self.digest())

    def diff_dimensions(self, other: SelectionCacheKey) -> tuple[str, ...]:
        """Return ordered dimension names that differ between ``self`` and ``other``."""
        if not isinstance(other, SelectionCacheKey):
            raise TypeError("other must be a SelectionCacheKey")
        head = (
            "operator", "chip", "capabilities_digest", "software_versions",
            "implementation_fingerprint", "numerical_rules", "dtype", "layout",
            "shape", "bucket_id", "phase", "direction",
        )
        changed = [n for n in head if getattr(self, n) != getattr(other, n)]
        changed.extend(
            f"topology.{f}"
            for f in _TOPOLOGY_FIELDS
            if getattr(self.topology, f) != getattr(other.topology, f)
        )
        changed.extend(
            n
            for n in ("expert_token_counts", "draft_length", "policy_fingerprint")
            if getattr(self, n) != getattr(other, n)
        )
        if self.requirements_fingerprint != other.requirements_fingerprint:
            changed.append("requirements")
        if self.candidate_backends_fingerprint != other.candidate_backends_fingerprint:
            changed.append("candidate_backends")
        if self.store_fingerprint != other.store_fingerprint:
            changed.append("performance_store")
        return tuple(changed)

    def to_dict(self) -> dict[str, Any]:
        payload = super().to_dict()
        for opt in (
            "expert_token_counts",
            "draft_length",
            "capabilities_digest",
            "requirements_fingerprint",
            "candidate_backends_fingerprint",
            "store_fingerprint",
        ):
            if payload[opt] is None:
                del payload[opt]
        return payload

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> SelectionCacheKey:
        data = dict(payload)
        data["shape"] = tuple(data["shape"])
        if data.get("expert_token_counts") is not None:
            data["expert_token_counts"] = tuple(data["expert_token_counts"])
        data["topology"] = TopologyKey.from_mapping(data["topology"], strict=True)
        return cls(**data)

    @classmethod
    def from_workload(
        cls,
        workload: OperatorWorkloadKey,
        *,
        bucket_id: str,
        implementation_fingerprint: str,
        policy: SelectionPolicy | None = None,
        policy_fingerprint: str | None = None,
        direction: ExecutionDirection | str = ExecutionDirection.FORWARD,
        chip: str | None = None,
        software_versions: Mapping[str, str] | None = None,
        topology: TopologyKey | Mapping[str, Any] | None = None,
        numerical_rules: str | None = None,
        capabilities: Any = None,
        capabilities_digest: str | None = None,
        requirements: OperatorRequirements | None = None,
        requirements_fingerprint: str | None = None,
        selector: OperatorSelector | None = None,
        candidate_backends: Sequence[str] | None = None,
        candidate_backends_fingerprint: str | None = None,
        store_fingerprint: str | None = None,
        validated_buckets: Iterable[ShapeBucketSpec] | None = None,
    ) -> SelectionCacheKey:
        """Build a canonical SelectionCacheKey validated against a Task 32 OperatorWorkloadKey."""
        if not isinstance(workload, OperatorWorkloadKey):
            raise TypeError("workload must be an OperatorWorkloadKey")
        if candidate_backends is not None and selector is None:
            raise ValueError("selector is required when candidate_backends is passed")
        resolved_fp = policy_fingerprint
        if policy is not None:
            if workload.phase is not policy.phase:
                raise SelectionCacheError(
                    f"policy phase {policy.phase!r} disagrees with workload phase "
                    f"{workload.phase!r}"
                )
            computed = compute_policy_fingerprint(policy)
            if resolved_fp is not None and resolved_fp != computed:
                raise ValueError("policy_fingerprint disagrees with provided policy")
            resolved_fp = computed
        if resolved_fp is None:
            raise ValueError("either policy or policy_fingerprint must be provided")
        resolved_dir = ExecutionDirection(direction)
        resolved_req_fp = requirements_fingerprint
        if requirements is not None:
            if requirements.workload is not None:
                check_direction_compatibility(
                    resolved_dir, requirements.workload.effective_direction
                )
            computed_req = compute_requirements_fingerprint(requirements)
            if resolved_req_fp is not None and resolved_req_fp != computed_req:
                raise ValueError("requirements_fingerprint disagrees with provided requirements")
            resolved_req_fp = computed_req
        resolved_cand_fp = candidate_backends_fingerprint
        resolved_store_fp = store_fingerprint
        if selector is not None:
            if not isinstance(selector, OperatorSelector):
                raise TypeError("selector must be an OperatorSelector")
            computed_cand = compute_candidate_backends_fingerprint(
                selector, semantic_op=workload.semantic_op, candidate_backends=candidate_backends
            )
            if resolved_cand_fp is not None and resolved_cand_fp != computed_cand:
                raise ValueError(
                    "candidate_backends_fingerprint disagrees with provided selector/candidates"
                )
            resolved_cand_fp = computed_cand
            computed_store = compute_store_fingerprint(selector, workload=workload)
            if resolved_store_fp is not None and resolved_store_fp != computed_store:
                raise ValueError("store_fingerprint disagrees with selector.store")
            resolved_store_fp = computed_store
        if validated_buckets is not None:
            validate_bucket(
                workload.shape, validated_buckets, bucket_id=bucket_id,
                operator=workload.semantic_op, phase=workload.phase,
                dtype=workload.dtype, layout=workload.layout,
            )
        expected_chip = f"{workload.device_type}:{workload.device_model}"
        if chip is not None and _require_nonempty_str(chip, "chip") != expected_chip:
            raise SelectionCacheError(
                f"chip {chip!r} disagrees with workload device identity {expected_chip!r}"
            )
        if software_versions is not None:
            norm_sw = _normalize_software_versions(software_versions)
            if norm_sw.get("runtime") != workload.software_version:
                raise SelectionCacheError(
                    f"software_versions['runtime'] ({norm_sw.get('runtime')!r}) disagrees with "
                    f"workload software_version {workload.software_version!r}"
                )
        else:
            norm_sw = {"runtime": workload.software_version}
        expected_topo = TopologyKey.from_mapping(workload.topology, strict=True)
        if topology is not None:
            resolved_topo = TopologyKey.from_mapping(topology, strict=True)
            if resolved_topo != expected_topo:
                raise SelectionCacheError(
                    f"topology {resolved_topo!r} disagrees with workload topology "
                    f"{expected_topo!r}"
                )
        else:
            resolved_topo = expected_topo
        if (
            numerical_rules is not None
            and _require_nonempty_str(numerical_rules, "numerical_rules")
            != workload.numerical_contract_id
        ):
            raise SelectionCacheError(
                f"numerical_rules {numerical_rules!r} disagrees with workload contract "
                f"{workload.numerical_contract_id!r}"
            )
        resolved_cap = _resolve_expected_capabilities_digest(
            workload, capabilities, selector, explicit_digest=capabilities_digest
        )
        return cls(
            operator=workload.semantic_op,
            chip=expected_chip,
            software_versions=norm_sw,
            implementation_fingerprint=implementation_fingerprint,
            numerical_rules=workload.numerical_contract_id,
            dtype=workload.dtype,
            layout=workload.layout,
            shape=workload.shape,
            bucket_id=bucket_id,
            phase=workload.phase,
            direction=ExecutionDirection(direction),
            topology=resolved_topo,
            policy_fingerprint=resolved_fp,
            expert_token_counts=workload.expert_token_counts,
            draft_length=workload.speculative_draft_len,
            capabilities_digest=resolved_cap,
            requirements_fingerprint=resolved_req_fp,
            candidate_backends_fingerprint=resolved_cand_fp,
            store_fingerprint=resolved_store_fp,
        )


@dataclass(frozen=True)
class CacheLookupResult(JsonRecord):
    """Auditable outcome of a selection cache lookup or miss-triggered selection."""

    decision: SelectionDecision
    cache_key: SelectionCacheKey
    cache_digest: str
    hit: bool
    reason: str
    invalidated_fields: tuple[str, ...] = ()
    site_id: str | None = None
    previous_digest: str | None = None
    schema_version: str = CACHE_LOOKUP_RESULT_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != CACHE_LOOKUP_RESULT_SCHEMA_VERSION:
            raise ValueError(f"unsupported lookup result schema version {self.schema_version!r}")
        if not isinstance(self.hit, bool):
            raise ValueError("hit must be a boolean")
        _set(
            self,
            cache_digest=_require_nonempty_str(self.cache_digest, "cache_digest"),
            reason=_require_nonempty_str(self.reason, "reason"),
            invalidated_fields=tuple(self.invalidated_fields),
        )


@dataclass(frozen=True)
class CacheAuditRecord(JsonRecord):
    """Structured audit log entry for cache hits, misses, invalidations, and evictions."""

    event: str
    site_id: str | None
    cache_digest: str | None
    hit: bool
    reason: str
    invalidated_fields: tuple[str, ...] = ()
    previous_digest: str | None = None
    selected_backend_id: str | None = None
    selection_status: str | None = None
    schema_version: str = CACHE_AUDIT_RECORD_SCHEMA_VERSION


@dataclass(frozen=True)
class _CacheEntry:
    key: SelectionCacheKey
    decision: SelectionDecision
    site_id: str | None
    request_fps: tuple[str, str, str, str, str]


def _with_request_fps(
    key: SelectionCacheKey,
    req_fp: str | None,
    cand_fp: str | None,
    store_fp: str | None,
) -> SelectionCacheKey:
    if (
        key.requirements_fingerprint == req_fp
        and key.candidate_backends_fingerprint == cand_fp
        and key.store_fingerprint == store_fp
    ):
        return key
    return replace(
        key,
        requirements_fingerprint=req_fp,
        candidate_backends_fingerprint=cand_fp,
        store_fingerprint=store_fp,
    )


def _resolve_expected_capabilities_digest(
    workload: OperatorWorkloadKey | None,
    capabilities: Any,
    selector: OperatorSelector | None = None,
    *,
    explicit_digest: str | None = None,
) -> str | None:
    digests: set[str] = set()
    if explicit_digest is not None:
        digests.add(_require_nonempty_str(explicit_digest, "capabilities_digest"))
    for cap_obj in (
        capabilities,
        getattr(workload, "capabilities", None) if workload is not None else None,
        getattr(selector, "capabilities", None) if selector is not None else None,
    ):
        if cap_obj is not None and (d := extract_capabilities_digest(cap_obj)) is not None:
            digests.add(d)
    if workload is not None and (wd := getattr(workload, "capabilities_digest", None)) is not None:
        digests.add(_require_nonempty_str(wd, "workload.capabilities_digest"))
    if len(digests) > 1:
        raise SelectionCacheError("conflicting capabilities across request inputs")
    return next(iter(digests), None)


def _check_fp_match(key_fp: str | None, expected_fp: str, field_name: str, source: str) -> None:
    if key_fp is not None and key_fp != expected_fp:
        raise SelectionCacheError(f"cache key {field_name} disagrees with {source}")


def _verify_key_workload_consistency(
    key: SelectionCacheKey,
    workload: OperatorWorkloadKey,
    *,
    capabilities: Any = None,
    selector: OperatorSelector | None = None,
) -> None:
    expected_chip = f"{workload.device_type}:{workload.device_model}"
    try:
        expected_topo = TopologyKey.from_mapping(workload.topology, strict=True)
    except (TypeError, ValueError) as exc:
        raise SelectionCacheError(f"invalid workload topology: {exc}") from exc
    for name, key_val, wl_val in (
        ("operator", key.operator, workload.semantic_op),
        ("chip", key.chip, expected_chip),
        (
            "software_versions['runtime']",
            key.software_versions.get("runtime"),
            workload.software_version,
        ),
        ("topology", key.topology, expected_topo),
        ("phase", key.phase, workload.phase),
        ("dtype", key.dtype, workload.dtype),
        ("layout", key.layout, workload.layout),
        ("shape", key.shape, workload.shape),
        ("expert_token_counts", key.expert_token_counts, workload.expert_token_counts),
        ("draft_length", key.draft_length, workload.speculative_draft_len),
        ("numerical_rules", key.numerical_rules, workload.numerical_contract_id),
    ):
        if key_val != wl_val:
            raise SelectionCacheError(f"cache key {name} {key_val!r} != workload {name} {wl_val!r}")
    expected_cap = _resolve_expected_capabilities_digest(workload, capabilities, selector)
    if expected_cap is not None and key.capabilities_digest != expected_cap:
        raise SelectionCacheError(
            "cache key capabilities_digest disagrees with workload/capabilities"
        )


def _verify_key_request_consistency(
    key: SelectionCacheKey,
    workload: OperatorWorkloadKey,
    policy: SelectionPolicy,
    *,
    req_fp: str,
    cand_fp: str,
    store_fp: str,
    capabilities: Any = None,
    selector: OperatorSelector | None = None,
) -> None:
    _verify_key_workload_consistency(key, workload, capabilities=capabilities, selector=selector)
    if key.policy_fingerprint != compute_policy_fingerprint(policy):
        raise SelectionCacheError("cache key policy_fingerprint disagrees with SelectionPolicy")
    _check_fp_match(
        key.requirements_fingerprint, req_fp, "requirements_fingerprint", "OperatorRequirements"
    )
    _check_fp_match(
        key.candidate_backends_fingerprint,
        cand_fp,
        "candidate_backends_fingerprint",
        "candidate_backends",
    )
    _check_fp_match(key.store_fingerprint, store_fp, "store_fingerprint", "PerformanceStore")


class SelectionCache:
    """Thread-safe, bounded LRU cache for OperatorSelector decisions."""

    def __init__(
        self,
        *,
        max_entries: int = 1024,
        validated_buckets: Iterable[ShapeBucketSpec] = (),
        strict_buckets: bool = True,
        max_audit_records: int = 2048,
    ) -> None:
        if not _is_pos_int(max_entries) or not _is_pos_int(max_audit_records):
            raise ValueError("max_entries and max_audit_records must be ints >= 1 (bool rejected)")
        if not isinstance(strict_buckets, bool):
            raise ValueError("strict_buckets must be a boolean")
        self._lock = threading.RLock()
        self._max_entries = max_entries
        self._strict_buckets = strict_buckets
        self._entries: OrderedDict[tuple[str | None, str], _CacheEntry] = OrderedDict()
        self._buckets: dict[str, ShapeBucketSpec] = {}
        self._last_by_site: OrderedDict[str, SelectionCacheKey] = OrderedDict()
        self._last_by_site_bucket: OrderedDict[tuple[str, str], SelectionCacheKey] = OrderedDict()
        self._audit: deque[CacheAuditRecord] = deque(maxlen=max_audit_records)
        self._counts = dict.fromkeys(
            (
                "hits", "misses", "invalidations",
                "evictions", "manual_invalidations", "bucket_rejections",
            ),
            0,
        )
        self.register_buckets(validated_buckets)

    @property
    def max_entries(self) -> int:
        return self._max_entries

    @property
    def strict_buckets(self) -> bool:
        return self._strict_buckets

    def register_bucket(self, spec: ShapeBucketSpec) -> None:
        self.register_buckets((spec,))

    def register_buckets(self, specs: Iterable[ShapeBucketSpec]) -> None:
        spec_list = list(specs)
        if not all(isinstance(s, ShapeBucketSpec) for s in spec_list):
            raise TypeError("specs must contain ShapeBucketSpec instances")
        with self._lock:
            staged = dict(self._buckets)
            for spec in spec_list:
                existing = staged.get(spec.bucket_id)
                if existing is not None and existing != spec:
                    raise SelectionCacheError(f"conflicting bucket {spec.bucket_id!r}")
                staged[spec.bucket_id] = spec
            self._buckets = staged

    def validated_buckets(self) -> tuple[ShapeBucketSpec, ...]:
        with self._lock:
            return tuple(s for _, s in sorted(self._buckets.items()) if s.validated)

    def _log(self, *args: Any, **kwargs: Any) -> None:
        self._audit.append(CacheAuditRecord(*args, **kwargs))

    def _check_bucket(
        self,
        key: SelectionCacheKey,
        site_id: str | None,
        validated_buckets: Sequence[ShapeBucketSpec] | None,
    ) -> None:
        if validated_buckets is not None:
            buckets = tuple(validated_buckets)
        elif self._strict_buckets or key.bucket_id in self._buckets:
            buckets = tuple(self._buckets.values())
        else:
            return
        try:
            validate_bucket(
                key.shape, buckets, bucket_id=key.bucket_id, operator=key.operator,
                phase=key.phase, dtype=key.dtype, layout=key.layout,
            )
        except UnsupportedBucketError as exc:
            self._counts["bucket_rejections"] += 1
            self._log("bucket_rejected", site_id, key.digest(), False, str(exc))
            raise

    def _logical_site(self, key: SelectionCacheKey, site_id: str | None) -> str:
        return _require_nonempty_str(site_id, "site_id") if site_id is not None else key.operator

    def _record_last_key_locked(self, logical_site: str, key: SelectionCacheKey) -> None:
        self._last_by_site[logical_site] = key
        self._last_by_site.move_to_end(logical_site)
        while len(self._last_by_site) > self._max_entries:
            self._last_by_site.popitem(last=False)
        sb_key = (logical_site, key.bucket_id)
        self._last_by_site_bucket[sb_key] = key
        self._last_by_site_bucket.move_to_end(sb_key)
        while len(self._last_by_site_bucket) > self._max_entries:
            self._last_by_site_bucket.popitem(last=False)

    def _hit_locked(
        self,
        entry_key: tuple[str | None, str],
        key: SelectionCacheKey,
        site_id: str | None,
        digest: str,
        expected_fps: tuple[str | None, str | None, str | None, str | None, str | None] = (
            None, None, None, None, None,
        ),
    ) -> CacheLookupResult | None:
        entry = self._entries.get(entry_key)
        if entry is None or entry.key != key or any(
            e is not None and e != g for e, g in zip(expected_fps, entry.request_fps, strict=True)
        ):
            return None
        self._entries.move_to_end(entry_key)
        lsite = self._logical_site(entry.key, entry.site_id)
        self._record_last_key_locked(lsite, entry.key)
        self._counts["hits"] += 1
        self._log(
            "lookup_hit", site_id, digest, True, "cache_hit",
            selected_backend_id=entry.decision.selected_backend_id,
            selection_status=entry.decision.status.value,
        )
        return CacheLookupResult(entry.decision, key, digest, True, "cache_hit", site_id=site_id)

    def _put_entry_locked(
        self,
        entry_key: tuple[str | None, str],
        key: SelectionCacheKey,
        decision: SelectionDecision,
        site_id: str | None,
        logical_site: str,
        request_fps: tuple[str, str, str, str, str],
    ) -> None:
        self._entries[entry_key] = _CacheEntry(key, decision, site_id, request_fps)
        self._entries.move_to_end(entry_key)
        while len(self._entries) > self._max_entries:
            (_, ev_digest), ev = self._entries.popitem(last=False)
            self._counts["evictions"] += 1
            self._log(
                "evicted", ev.site_id, ev_digest, False, "lru_eviction",
                selected_backend_id=ev.decision.selected_backend_id,
                selection_status=ev.decision.status.value,
            )
        self._record_last_key_locked(logical_site, key)

    def lookup(
        self,
        key: SelectionCacheKey,
        *,
        site_id: str | None = None,
        validated_buckets: Sequence[ShapeBucketSpec] | None = None,
        workload: OperatorWorkloadKey | None = None,
        policy: SelectionPolicy | None = None,
        requirements: OperatorRequirements | None = None,
        selector: OperatorSelector | None = None,
        candidate_backends: Sequence[str] | None = None,
        capabilities: Any = None,
    ) -> CacheLookupResult | None:
        """Look up a cached decision by canonical key; returns None on miss.

        Callers must pass either a complete canonical key (from ``CacheLookupResult.cache_key``
        or ``SelectionCacheKey.from_workload(..., requirements=..., selector=...)``), or supply
        ``requirements`` and ``selector`` so missing request fingerprints can be resolved.
        Any conflict between key fingerprints and supplied request inputs fails closed with
        ``SelectionCacheError``.
        """
        if not isinstance(key, SelectionCacheKey):
            raise TypeError("key must be a SelectionCacheKey")
        if candidate_backends is not None and selector is None:
            raise ValueError("selector is required when candidate_backends is passed to lookup")
        wl_fp: str | None = None
        if workload is not None:
            if not isinstance(workload, OperatorWorkloadKey):
                raise TypeError("workload must be an OperatorWorkloadKey")
            _verify_key_workload_consistency(
                key, workload, capabilities=capabilities, selector=selector
            )
            wl_fp = workload.key_fingerprint
        else:
            expected_cap = _resolve_expected_capabilities_digest(None, capabilities, selector)
            if expected_cap is not None and key.capabilities_digest != expected_cap:
                raise SelectionCacheError(
                    "cache key capabilities_digest disagrees with capabilities"
                )
        pol_fp: str | None = None
        if policy is not None:
            if workload is not None and workload.phase is not policy.phase:
                raise SelectionCacheError(
                    f"policy phase {policy.phase!r} disagrees with workload phase "
                    f"{workload.phase!r}"
                )
            pol_fp = compute_policy_fingerprint(policy)
            if key.policy_fingerprint != pol_fp:
                raise SelectionCacheError(
                    "cache key policy_fingerprint disagrees with SelectionPolicy"
                )
        if requirements is not None:
            if requirements.workload is not None:
                check_direction_compatibility(
                    key.direction, requirements.workload.effective_direction
                )
            req_fp: str | None = compute_requirements_fingerprint(requirements)
            _check_fp_match(
                key.requirements_fingerprint,
                req_fp,
                "requirements_fingerprint",
                "OperatorRequirements",
            )
        else:
            req_fp = key.requirements_fingerprint
        if selector is not None:
            if not isinstance(selector, OperatorSelector):
                raise TypeError("selector must be an OperatorSelector")
            cand_fp: str | None = compute_candidate_backends_fingerprint(
                selector, semantic_op=key.operator, candidate_backends=candidate_backends
            )
            _check_fp_match(
                key.candidate_backends_fingerprint,
                cand_fp,
                "candidate_backends_fingerprint",
                "candidate_backends",
            )
            store_fp: str | None = (
                compute_store_fingerprint(selector, workload=workload)
                if workload is not None
                else compute_store_fingerprint(selector, key=key)
            )
            _check_fp_match(
                key.store_fingerprint, store_fp, "store_fingerprint", "PerformanceStore"
            )
        else:
            cand_fp = key.candidate_backends_fingerprint
            store_fp = key.store_fingerprint
        eff = _with_request_fps(key, req_fp, cand_fp, store_fp)
        norm_site = _require_nonempty_str(site_id, "site_id") if site_id is not None else None
        digest = eff.digest()
        with self._lock:
            self._check_bucket(eff, norm_site, validated_buckets)
            return self._hit_locked(
                (norm_site, digest),
                eff,
                norm_site,
                digest,
                (wl_fp, req_fp, pol_fp, cand_fp, store_fp),
            )

    def get_or_select(
        self,
        key: SelectionCacheKey,
        selector: OperatorSelector,
        *,
        workload: OperatorWorkloadKey,
        requirements: OperatorRequirements,
        policy: SelectionPolicy,
        candidate_backends: Sequence[str] | None = None,
        site_id: str | None = None,
        validated_buckets: Sequence[ShapeBucketSpec] | None = None,
        capabilities: Any = None,
    ) -> CacheLookupResult:
        """Return a cached decision on hit or invoke selector and cache on miss."""
        if not isinstance(key, SelectionCacheKey):
            raise TypeError("key must be a SelectionCacheKey")
        if not isinstance(selector, OperatorSelector):
            raise TypeError("selector must be an OperatorSelector")
        if not isinstance(workload, OperatorWorkloadKey):
            raise TypeError("workload must be an OperatorWorkloadKey")
        if requirements.workload is not None:
            check_direction_compatibility(key.direction, requirements.workload.effective_direction)
        req_fp = compute_requirements_fingerprint(requirements)
        cand_fp = compute_candidate_backends_fingerprint(
            selector, semantic_op=workload.semantic_op, candidate_backends=candidate_backends
        )
        store_fp = compute_store_fingerprint(selector, workload=workload)
        pol_fp = compute_policy_fingerprint(policy)
        request_fps = (workload.key_fingerprint, req_fp, pol_fp, cand_fp, store_fp)
        _verify_key_request_consistency(
            key,
            workload,
            policy,
            req_fp=req_fp,
            cand_fp=cand_fp,
            store_fp=store_fp,
            capabilities=capabilities,
            selector=selector,
        )
        effective_key = _with_request_fps(key, req_fp, cand_fp, store_fp)
        norm_site = _require_nonempty_str(site_id, "site_id") if site_id is not None else None
        logical_site = self._logical_site(effective_key, norm_site)
        digest = effective_key.digest()
        entry_key = (norm_site, digest)

        with self._lock:
            self._check_bucket(effective_key, norm_site, validated_buckets)
            hit_result = self._hit_locked(entry_key, effective_key, norm_site, digest, request_fps)
            if hit_result is not None:
                return hit_result

            prev_key = self._last_by_site_bucket.get(
                (logical_site, effective_key.bucket_id), self._last_by_site.get(logical_site)
            )
            inv_fields = (
                prev_key.diff_dimensions(effective_key)
                if prev_key is not None and prev_key.digest() != digest
                else ()
            )
            prev_digest = prev_key.digest() if inv_fields and prev_key is not None else None

            sel_direction = (
                requirements.workload.effective_direction
                if requirements.workload is not None
                and requirements.workload.effective_direction is not None
                else None
            )
            decision = selector.select(
                workload=workload, requirements=requirements,
                policy=policy, candidate_backends=candidate_backends,
                direction=sel_direction,
            )
            if inv_fields:
                reason = "invalidated:" + ",".join(inv_fields)
                self._counts["invalidations"] += 1
            elif policy.pinned_backend_id is not None:
                reason = "pinned_override"
            elif not policy.enable_tuning:
                reason = "tuning_disabled"
            else:
                reason = "cache_miss"

            self._counts["misses"] += 1
            self._put_entry_locked(
                entry_key, effective_key, decision, norm_site, logical_site, request_fps
            )
            self._log(
                "invalidated" if inv_fields else "cache_miss",
                norm_site, digest, False, reason, inv_fields, prev_digest,
                decision.selected_backend_id, decision.status.value,
            )
            return CacheLookupResult(
                decision, effective_key, digest, False, reason, inv_fields, norm_site, prev_digest
            )

    def invalidate(
        self,
        *,
        site_id: str | None = None,
        predicate: Callable[[SelectionCacheKey, SelectionDecision], bool] | None = None,
    ) -> int:
        """Invalidate cached entries matching ``site_id`` and/or ``predicate``."""
        if site_id is None and predicate is None:
            raise ValueError("specify site_id or predicate (or call clear() to remove all)")
        norm_site = _require_nonempty_str(site_id, "site_id") if site_id is not None else None
        with self._lock:
            removed = [
                ek
                for ek, e in self._entries.items()
                if (norm_site is None or e.site_id == norm_site)
                and (predicate is None or predicate(e.key, e.decision))
            ]
            for ek in removed:
                entry = self._entries.pop(ek)
                lsite = self._logical_site(entry.key, entry.site_id)
                if self._last_by_site_bucket.get((lsite, entry.key.bucket_id)) == entry.key:
                    self._last_by_site_bucket.pop((lsite, entry.key.bucket_id), None)
                if self._last_by_site.get(lsite) == entry.key:
                    self._last_by_site.pop(lsite, None)
            if norm_site is not None and predicate is None:
                self._last_by_site.pop(norm_site, None)
                for sb_key in [k for k in self._last_by_site_bucket if k[0] == norm_site]:
                    self._last_by_site_bucket.pop(sb_key, None)
            if removed:
                self._counts["manual_invalidations"] += len(removed)
                self._log(
                    "manual_invalidation", norm_site, None, False,
                    f"invalidated {len(removed)} entry(s)",
                )
            return len(removed)

    def clear(self) -> int:
        """Remove all cached decisions and site history; returns count removed."""
        with self._lock:
            count = len(self._entries)
            self._entries.clear()
            self._last_by_site.clear()
            self._last_by_site_bucket.clear()
            if count:
                self._counts["manual_invalidations"] += count
                self._log("clear", None, None, False, f"cleared {count} entry(s)")
            return count

    def __len__(self) -> int:
        with self._lock:
            return len(self._entries)

    def stats(self) -> dict[str, Any]:
        """Return JSON-serializable cache statistics."""
        with self._lock:
            return {
                "entries": len(self._entries),
                "max_entries": self._max_entries,
                **self._counts,
                "strict_buckets": self._strict_buckets,
                "registered_buckets": len(self._buckets),
            }

    def audit_records(self) -> list[dict[str, Any]]:
        """Return JSON-serializable audit records in chronological order."""
        with self._lock:
            return [r.to_dict() for r in self._audit]


__all__ = [
    "CACHE_AUDIT_RECORD_SCHEMA_VERSION",
    "CACHE_LOOKUP_RESULT_SCHEMA_VERSION",
    "CacheAuditRecord",
    "CacheLookupResult",
    "ExecutionDirection",
    "SELECTION_CACHE_KEY_SCHEMA_VERSION",
    "SHAPE_BUCKET_SCHEMA_VERSION",
    "SelectionCache",
    "SelectionCacheError",
    "SelectionCacheKey",
    "ShapeBucketSpec",
    "TopologyKey",
    "UnsupportedBucketError",
    "compute_candidate_backends_fingerprint",
    "compute_implementation_fingerprint",
    "compute_policy_fingerprint",
    "compute_requirements_fingerprint",
    "compute_store_fingerprint",
    "extract_capabilities_digest",
    "validate_bucket",
]
