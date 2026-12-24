# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Exact semantic-operator catalog with case-local instantiation state."""

from __future__ import annotations

import hashlib
import importlib
import inspect
import json
import threading
import weakref
from dataclasses import dataclass, field, fields, replace
from enum import Enum
from pathlib import Path
from types import CodeType, MappingProxyType
from typing import Any, Callable, Iterable, Mapping, Optional, Sequence, TypeGuard, cast


class OperatorLifecycle(str, Enum):
    REQUEST = "request"
    ENGINE_CONSTRUCTION = "engine_construction"
    DISTRIBUTED_CONTEXT = "distributed_context"
    PROCESS = "process"


class OperatorFallbackPolicy(str, Enum):
    ERROR = "error"
    DECLARED = "declared"
    RUNTIME_MANAGED = "runtime_managed"


@dataclass(frozen=True)
class OperatorResolutionPolicy:
    strict: bool = True
    allow_test_backends: bool = False


_Policy = Optional[OperatorResolutionPolicy]


class _JsonRecord:
    def to_dict(self) -> dict[str, Any]:
        return {
            item.name: _json_value(getattr(self, item.name)) for item in fields(cast(Any, self))
        }


def _is_size(value: object) -> TypeGuard[int]:
    # Python treats True and 1.0 as equal to 1, even inside tuples.
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _is_size_vector(dims: Any) -> bool:
    return isinstance(dims, (tuple, list)) and bool(dims) and all(map(_is_size, dims))


def _is_concrete(value: object) -> bool:
    return isinstance(value, str) and value.strip().lower() not in {"", "*", "any"}


_VALID_PHASES = frozenset({"train", "prefill", "decode", "verify"})
_VALID_DIRECTIONS = frozenset({"forward", "forward_backward", "backward"})
_DTYPE_PLATFORM_CAPABILITY: Mapping[str, str] = MappingProxyType(
    {
        "float32": "fp32",
        "float16": "fp16",
        "bfloat16": "bf16",
        "float8": "fp8",
        "float8_e4m3fn": "fp8",
        "float8_e5m2": "fp8",
    }
)


def _normalize_choice(value: object, valid: frozenset[str], name: str) -> str:
    if isinstance(value, Enum):
        value = value.value
    if not isinstance(value, str):
        raise ValueError(f"{name} must be a string in {sorted(valid)}")
    normalized = value.strip().lower()
    if normalized not in valid:
        raise ValueError(f"unsupported {name} {value!r}; expected one of {sorted(valid)}")
    return normalized


@dataclass(frozen=True)
class WorkloadRequirements(_JsonRecord):
    """Concrete input constraints for an exact backend lookup."""

    shape: tuple[int, ...]
    layout: str
    expert_token_counts: Optional[tuple[int, ...]] = None
    speculative_draft_len: Optional[int] = None
    max_workspace_bytes: Optional[int] = None
    phase: Optional[str] = field(default=None, kw_only=True)
    direction: Optional[str] = field(default=None, kw_only=True)
    requires_grad: Optional[bool] = field(default=None, kw_only=True)

    def __post_init__(self) -> None:
        if not _is_concrete(self.layout):
            raise ValueError("layout must be concrete")
        if not _is_size_vector(self.shape):
            raise ValueError("shape must be a non-empty sequence of nonnegative integers")
        object.__setattr__(self, "shape", tuple(self.shape))
        counts = self.expert_token_counts
        if counts is not None:
            if not _is_size_vector(counts):
                raise ValueError("expert_token_counts must contain nonnegative integers")
            object.__setattr__(self, "expert_token_counts", tuple(counts))
        if self.speculative_draft_len is not None and not _is_size(self.speculative_draft_len):
            raise ValueError("speculative_draft_len must be a nonnegative integer")
        if self.max_workspace_bytes is not None and not _is_size(self.max_workspace_bytes):
            raise ValueError("max_workspace_bytes must be a nonnegative integer")
        if self.phase is not None:
            object.__setattr__(self, "phase", _normalize_choice(self.phase, _VALID_PHASES, "phase"))
        if self.requires_grad is not None and not isinstance(self.requires_grad, bool):
            raise ValueError("requires_grad must be a boolean or None")
        if self.direction is not None:
            norm_dir = _normalize_choice(self.direction, _VALID_DIRECTIONS, "direction")
            object.__setattr__(self, "direction", norm_dir)
            if self.requires_grad is True and norm_dir == "forward":
                raise ValueError("requires_grad=True conflicts with direction='forward'")
            if self.requires_grad is False and norm_dir in {"forward_backward", "backward"}:
                raise ValueError(f"requires_grad=False conflicts with direction={norm_dir!r}")

    @property
    def effective_direction(self) -> Optional[str]:
        if self.direction is not None:
            return self.direction
        if self.requires_grad is True:
            return "forward_backward"
        if self.requires_grad is False:
            return "forward"
        return None

    def to_dict(self) -> dict[str, Any]:
        # Keep the serialized identity of existing callers when optional filters are omitted.
        result = super().to_dict()
        for key in ("phase", "direction", "requires_grad"):
            if result[key] is None:
                del result[key]
        return result


@dataclass(frozen=True)
class OperatorRequirements(_JsonRecord):
    device: str
    dtype: str
    topology: Mapping[str, Any] = field(default_factory=dict)
    workload: Optional[WorkloadRequirements] = field(default=None, kw_only=True)
    platform_capabilities: Optional[Any] = field(default=None, kw_only=True)
    alignment_properties: Mapping[str, Any] = field(default_factory=dict)
    schema_version: str = "rlkernel.semantic_operator.requirements.v1"

    def __post_init__(self) -> None:
        caps = self.platform_capabilities
        if caps is not None:
            required_attrs = ("device", "supports", "check", "fingerprint")
            if not all(hasattr(caps, attr) for attr in required_attrs):
                raise TypeError(
                    "platform_capabilities must provide device, supports, check, and fingerprint"
                )
        normalized = (
            ("device", _normalize_device(self.device)),
            ("dtype", _normalize_dtype(self.dtype)),
            ("topology", _freeze(self.topology)),
            ("alignment_properties", _freeze(self.alignment_properties)),
        )
        for name, value in normalized:
            object.__setattr__(self, name, value)

    def to_dict(self) -> dict[str, Any]:
        # Keep the serialized identity of existing, unconstrained requests.
        result = super().to_dict()
        if self.workload is None:
            del result["workload"]
        if self.platform_capabilities is None:
            del result["platform_capabilities"]
        else:
            result["platform_capabilities"] = self.platform_capabilities.fingerprint()
        return result


def _workload_domains(domains: Mapping[str, Any]) -> Mapping[str, Any]:
    """Normalize aliases once, before computing the descriptor fingerprint."""
    by_device = {}
    for name, domain in domains.items():
        device = _normalize_device(name)
        if device in by_device:
            raise ValueError(f"duplicate validated_workloads device {device!r}")
        for key, valid in (
            ("shapes", _is_size_vector),
            ("expert_token_counts", _is_size_vector),
            ("speculative_draft_len", _is_size),
        ):
            choices = domain.get(key, ())
            if choices in ("*", "any"):
                continue
            if any(value is not None and not valid(value) for value in choices):
                raise ValueError(f"invalid {key} for {device!r}")
        normalized_domain = dict(domain)
        for key, valid_set in (("phases", _VALID_PHASES), ("directions", _VALID_DIRECTIONS)):
            choices = domain.get(key)
            if choices is None or choices in ("*", "any"):
                continue
            if isinstance(choices, (tuple, list, set, frozenset)):
                norm_items = []
                for value in choices:
                    if value is None:
                        norm_items.append(None)
                        continue
                    if not isinstance(value, str) or value.strip().lower() not in valid_set:
                        raise ValueError(f"invalid {key} for {device!r}")
                    norm_items.append(value.strip().lower())
                normalized_domain[key] = (
                    frozenset(norm_items)
                    if isinstance(choices, (set, frozenset))
                    else tuple(norm_items)
                )
        by_device[device] = MappingProxyType(normalized_domain)
    return MappingProxyType(by_device)


@dataclass(frozen=True)
class OperatorBackendDescriptor(_JsonRecord):
    semantic_op: str
    backend_id: str
    supported_targets: frozenset[str]
    supported_devices: frozenset[str]
    supported_dtypes: frozenset[str]
    supported_topologies: Mapping[str, Any]
    determinism_or_alignment_properties: Mapping[str, Any]
    lifecycle: OperatorLifecycle
    implementation_class_or_factory: Optional[str | Callable[..., Any]]
    fallback_policy: OperatorFallbackPolicy
    version_or_build_fingerprint: str
    is_smoke_only: bool = False
    schema_version: str = "rlkernel.semantic_operator.backend_descriptor.v1"

    def __post_init__(self) -> None:
        values: dict[str, Any] = {
            "semantic_op": self.semantic_op.strip(),
            "backend_id": self.backend_id.strip(),
            "supported_targets": _normalized_values(self.supported_targets, str),
            "supported_devices": _normalized_values(self.supported_devices, _normalize_device),
            "supported_dtypes": _normalized_values(self.supported_dtypes, _normalize_dtype),
        }
        for name, value in values.items():
            if not value:
                raise ValueError(f"{name} must not be empty")
        if not self.version_or_build_fingerprint.strip():
            raise ValueError("version_or_build_fingerprint must not be empty")
        values.update(
            supported_topologies=_freeze(self.supported_topologies),
            determinism_or_alignment_properties=_freeze(self.determinism_or_alignment_properties),
            lifecycle=OperatorLifecycle(self.lifecycle),
            fallback_policy=OperatorFallbackPolicy(self.fallback_policy),
        )
        props = values["determinism_or_alignment_properties"]
        if "validated_workloads" in props:
            domains = _workload_domains(props["validated_workloads"])
            values["determinism_or_alignment_properties"] = MappingProxyType(
                dict(props, validated_workloads=domains)
            )
        for name, value in values.items():
            object.__setattr__(self, name, value)

    @property
    def implementation_reference(self) -> Optional[str]:
        return _reference(self.implementation_class_or_factory)

    @property
    def is_strictly_observable(self) -> bool:
        return bool(
            self.determinism_or_alignment_properties.get(
                "strict_observable", self.implementation_class_or_factory is not None
            )
        )

    @property
    def descriptor_fingerprint(self) -> str:
        return _fingerprint(self.to_dict(include_descriptor_fingerprint=False))

    def to_dict(self, *, include_descriptor_fingerprint: bool = True) -> dict[str, Any]:
        result = super().to_dict()
        result["implementation_class_or_factory"] = self.implementation_reference
        if include_descriptor_fingerprint:
            result["descriptor_fingerprint"] = self.descriptor_fingerprint
        return result


@dataclass(frozen=True)
class OperatorCapabilityDecision(_JsonRecord):
    capability: str
    requested: Any
    supported: Any
    passed: bool
    reason: str


@dataclass(frozen=True)
class OperatorResolutionTrace(_JsonRecord):
    semantic_op: str
    requested_backend: str
    target: str
    strict: bool
    status: str
    concrete_backend: Optional[str]
    implementation_reference: Optional[str]
    descriptor_fingerprint: Optional[str]
    capability_decisions: tuple[OperatorCapabilityDecision, ...]
    fallback_attempts: tuple[str, ...] = ()
    schema_version: str = "rlkernel.semantic_operator.resolution_trace.v1"


@dataclass(frozen=True)
class OperatorResolution(_JsonRecord):
    descriptor: OperatorBackendDescriptor
    requirements: OperatorRequirements
    target: str
    strict: bool
    trace: OperatorResolutionTrace
    schema_version: str = "rlkernel.semantic_operator.resolution.v1"


@dataclass(frozen=True)
class OperatorInstanceProvenance(_JsonRecord):
    semantic_op: str
    backend_id: str
    target: str
    factory_reference: str
    concrete_implementation: str
    descriptor_fingerprint: str
    implementation_fingerprint: str
    instance_fingerprint: str
    factory_options: Mapping[str, Any] = field(default_factory=dict)
    factory_options_fingerprint: str = ""
    schema_version: str = "rlkernel.semantic_operator.instance_provenance.v1"

    def __post_init__(self) -> None:
        object.__setattr__(self, "factory_options", _freeze(self.factory_options))


@dataclass(frozen=True)
class _InstanceRecord:
    instance: Any
    descriptor_fingerprint: str
    target: str
    factory: Callable[..., Any]
    factory_options: Mapping[str, Any]


@dataclass(frozen=True)
class CandidateEvaluation(_JsonRecord):
    """Per-candidate inclusion or exclusion audit entry from capability filtering."""

    backend_id: str
    qualified: bool
    resolution: Optional[OperatorResolution]
    trace: OperatorResolutionTrace
    reasons: tuple[str, ...]
    schema_version: str = "rlkernel.semantic_operator.candidate_evaluation.v1"


@dataclass(frozen=True)
class CandidateFilterReport(_JsonRecord):
    """Complete candidate partition with inclusion and exclusion explanations."""

    semantic_op: str
    target: str
    strict: bool
    qualified: tuple[OperatorResolution, ...]
    excluded: tuple[CandidateEvaluation, ...]
    evaluations: tuple[CandidateEvaluation, ...]
    schema_version: str = "rlkernel.semantic_operator.candidate_filter_report.v1"


@dataclass(frozen=True)
class OperatorExecutionInspection(_JsonRecord):
    """Runtime execution audit verifying actual backend identity and zero silent fallback."""

    semantic_op: str
    resolved_backend_id: str
    concrete_implementation: str
    method: str
    strict: bool
    observed_kernel: Optional[str]
    fallback_detected: bool
    deviation_reasons: tuple[str, ...]
    passed: bool
    schema_version: str = "rlkernel.semantic_operator.execution_inspection.v1"


class OperatorRegistrationError(ValueError):
    pass


class OperatorResolutionError(RuntimeError):
    def __init__(self, message: str, trace: OperatorResolutionTrace):
        super().__init__(message)
        self.trace = trace


class OperatorInstantiationError(RuntimeError):
    pass


class OperatorExecutionError(RuntimeError):
    """Raised in strict mode when runtime execution deviates or triggers undeclared fallback."""

    def __init__(self, message: str, inspection: OperatorExecutionInspection):
        super().__init__(message)
        self.inspection = inspection


class SemanticOperatorCatalog:
    def __init__(self, descriptors: Iterable[OperatorBackendDescriptor] = ()):
        self._descriptors: dict[tuple[str, str], OperatorBackendDescriptor] = {}
        for descriptor in descriptors:
            self.register_backend(descriptor)

    def register_backend(
        self,
        descriptor: OperatorBackendDescriptor,
        *,
        replace: bool = False,
    ) -> None:
        if not isinstance(descriptor, OperatorBackendDescriptor):
            raise TypeError("descriptor must be an OperatorBackendDescriptor")
        key = (descriptor.semantic_op, descriptor.backend_id)
        if key in self._descriptors and not replace:
            raise OperatorRegistrationError(f"operator backend is already registered: {key!r}")
        self._descriptors[key] = descriptor

    def backend_descriptor(
        self,
        semantic_op: str,
        backend_id: str,
    ) -> Optional[OperatorBackendDescriptor]:
        return self._descriptors.get((semantic_op.strip(), backend_id.strip()))

    def backend_descriptors(
        self,
        semantic_op: Optional[str] = None,
    ) -> tuple[OperatorBackendDescriptor, ...]:
        values: Iterable[OperatorBackendDescriptor] = self._descriptors.values()
        if semantic_op is not None:
            normalized = semantic_op.strip()
            values = (value for value in values if value.semantic_op == normalized)
        return tuple(sorted(values, key=lambda value: (value.semantic_op, value.backend_id)))

    def session(self, policy: _Policy = None) -> OperatorSession:
        return OperatorSession(self, policy=policy)

    def _resolve(
        self,
        *,
        semantic_op: str,
        requested_backend: str,
        target: str,
        requirements: OperatorRequirements,
        policy: OperatorResolutionPolicy,
    ) -> OperatorResolution:
        semantic_op = semantic_op.strip()
        requested_backend = requested_backend.strip()
        target = target.strip().lower()
        if not semantic_op or not requested_backend or not target:
            raise ValueError("semantic_op, requested_backend, and target must not be empty")
        if not isinstance(requirements, OperatorRequirements):
            raise TypeError("requirements must be an OperatorRequirements")

        descriptor = self.backend_descriptor(semantic_op, requested_backend)
        if descriptor is None:
            decision = _decision(
                "registration",
                requested_backend,
                [item.backend_id for item in self.backend_descriptors(semantic_op)],
                passed=False,
            )
            trace = _trace(
                semantic_op,
                requested_backend,
                target,
                policy,
                "unsupported",
                (decision,),
            )
            raise OperatorResolutionError(
                f"exact operator backend {requested_backend!r} is not registered; "
                "no fallback was attempted",
                trace,
            )

        topology_capabilities = _target_topology_capabilities(
            descriptor.supported_topologies,
            target,
        )
        topology_ok = topology_capabilities is not None and _supports_complete_mapping(
            topology_capabilities,
            requirements.topology,
        )
        decisions = (
            _decision("target", target, descriptor.supported_targets),
            _decision(
                "smoke_opt_in",
                descriptor.is_smoke_only,
                policy.allow_test_backends,
                not descriptor.is_smoke_only or policy.allow_test_backends,
            ),
            _decision("device", requirements.device, descriptor.supported_devices),
            _decision("dtype", requirements.dtype, descriptor.supported_dtypes),
            _decision(
                "topology",
                requirements.topology,
                topology_capabilities,
                topology_ok,
            ),
            _decision(
                "alignment_properties",
                requirements.alignment_properties,
                descriptor.determinism_or_alignment_properties,
            ),
            *_platform_capability_decisions(requirements, descriptor),
            *_workload_decisions(requirements, descriptor),
            _decision(
                "strict_observability",
                policy.strict,
                descriptor.is_strictly_observable,
                not policy.strict or descriptor.is_strictly_observable,
            ),
            _decision(
                "fallback_policy",
                "error" if policy.strict else "declared",
                descriptor.fallback_policy.value,
                not policy.strict or descriptor.fallback_policy is OperatorFallbackPolicy.ERROR,
            ),
        )
        failed = tuple(item for item in decisions if not item.passed)
        observable = descriptor.is_strictly_observable
        status = "unsupported" if failed else ("resolved" if observable else "unobservable")
        trace = _trace(
            semantic_op,
            requested_backend,
            target,
            policy,
            status,
            decisions,
            descriptor,
        )
        if failed:
            raise OperatorResolutionError(
                f"exact operator backend {requested_backend!r} is unsupported: "
                + "; ".join(item.reason for item in failed),
                trace,
            )
        return OperatorResolution(descriptor, requirements, target, policy.strict, trace)

    def filter_candidates(
        self,
        *,
        semantic_op: str,
        target: str,
        requirements: OperatorRequirements,
        candidate_backends: Optional[Sequence[str]] = None,
        policy: _Policy = None,
        strict: Optional[bool] = None,
    ) -> CandidateFilterReport:
        """Evaluate every candidate backend and return explicit inclusion/exclusion reasons."""
        resolved_policy = _resolve_policy(policy, strict)
        normalized_op = semantic_op.strip()
        normalized_target = target.strip().lower()
        if not normalized_op or not normalized_target:
            raise ValueError("semantic_op and target must not be empty")
        if not isinstance(requirements, OperatorRequirements):
            raise TypeError("requirements must be an OperatorRequirements")

        if candidate_backends is not None:
            backend_ids = tuple(
                dict.fromkeys(
                    b.strip() for b in candidate_backends if isinstance(b, str) and b.strip()
                )
            )
        else:
            backend_ids = tuple(
                desc.backend_id for desc in self.backend_descriptors(normalized_op)
            )

        qualified: list[OperatorResolution] = []
        excluded: list[CandidateEvaluation] = []
        evaluations: list[CandidateEvaluation] = []
        for backend_id in backend_ids:
            try:
                res = self._resolve(
                    semantic_op=normalized_op,
                    requested_backend=backend_id,
                    target=normalized_target,
                    requirements=requirements,
                    policy=resolved_policy,
                )
            except OperatorResolutionError as exc:
                reasons = tuple(
                    f"{d.capability}: {d.reason}"
                    for d in exc.trace.capability_decisions
                    if not d.passed
                ) or (str(exc),)
                ev = CandidateEvaluation(backend_id, False, None, exc.trace, reasons)
                excluded.append(ev)
                evaluations.append(ev)
                continue
            if resolved_policy.strict and res.trace.status != "resolved":
                ev = CandidateEvaluation(
                    backend_id,
                    False,
                    None,
                    res.trace,
                    (f"strict_observability: status={res.trace.status!r}",),
                )
                excluded.append(ev)
                evaluations.append(ev)
                continue
            passed = tuple(
                f"{d.capability}: {d.reason}"
                for d in res.trace.capability_decisions
                if d.passed
            )
            ev = CandidateEvaluation(backend_id, True, res, res.trace, passed)
            qualified.append(res)
            evaluations.append(ev)

        return CandidateFilterReport(
            normalized_op,
            normalized_target,
            resolved_policy.strict,
            tuple(qualified),
            tuple(excluded),
            tuple(evaluations),
        )

    def resolve_best(
        self,
        *,
        semantic_op: str,
        target: str,
        requirements: OperatorRequirements,
        candidate_backends: Optional[Sequence[str]] = None,
        policy: _Policy = None,
        strict: Optional[bool] = None,
    ) -> OperatorResolution:
        """Select the first qualified candidate or fail closed with full exclusion reasons."""
        resolved_policy = _resolve_policy(policy, strict)
        report = self.filter_candidates(
            semantic_op=semantic_op,
            target=target,
            requirements=requirements,
            candidate_backends=candidate_backends,
            policy=resolved_policy,
        )
        if report.qualified:
            return report.qualified[0]
        if not report.evaluations:
            decisions = (_decision("registration", semantic_op.strip(), (), passed=False),)
            detail = f"no candidates registered for {semantic_op.strip()!r}"
        else:
            decisions = tuple(
                OperatorCapabilityDecision(
                    f"candidate:{ev.backend_id}",
                    requirements.device,
                    tuple(ev.reasons),
                    False,
                    f"{ev.backend_id}: " + "; ".join(ev.reasons),
                )
                for ev in report.excluded
            )
            detail = "; ".join(d.reason for d in decisions)
        trace = _trace(
            report.semantic_op,
            "<candidate_filter>",
            report.target,
            resolved_policy,
            "unsupported",
            decisions,
        )
        raise OperatorResolutionError(
            f"no qualified candidate for {report.semantic_op!r} on target {report.target!r}: "
            f"{detail}",
            trace,
        )


class OperatorSession:
    def __init__(self, catalog: SemanticOperatorCatalog, policy: _Policy = None):
        if not isinstance(catalog, SemanticOperatorCatalog):
            raise TypeError("catalog must be a SemanticOperatorCatalog")
        self.catalog = catalog
        self.policy = policy or OperatorResolutionPolicy()
        self._cache: dict[str, Any] = {}
        self._records: dict[int, _InstanceRecord] = {}

    def resolve(
        self,
        *,
        semantic_op: str,
        requested_backend: str,
        target: str,
        requirements: OperatorRequirements,
        policy: _Policy = None,
        strict: Optional[bool] = None,
    ) -> OperatorResolution:
        return self.catalog._resolve(
            semantic_op=semantic_op,
            requested_backend=requested_backend,
            target=target,
            requirements=requirements,
            policy=_resolve_policy(policy or self.policy, strict),
        )

    def filter_candidates(
        self,
        *,
        semantic_op: str,
        target: str,
        requirements: OperatorRequirements,
        candidate_backends: Optional[Sequence[str]] = None,
        policy: _Policy = None,
        strict: Optional[bool] = None,
    ) -> CandidateFilterReport:
        return self.catalog.filter_candidates(
            semantic_op=semantic_op,
            target=target,
            requirements=requirements,
            candidate_backends=candidate_backends,
            policy=_resolve_policy(policy or self.policy, strict),
        )

    def resolve_best(
        self,
        *,
        semantic_op: str,
        target: str,
        requirements: OperatorRequirements,
        candidate_backends: Optional[Sequence[str]] = None,
        policy: _Policy = None,
        strict: Optional[bool] = None,
    ) -> OperatorResolution:
        return self.catalog.resolve_best(
            semantic_op=semantic_op,
            target=target,
            requirements=requirements,
            candidate_backends=candidate_backends,
            policy=_resolve_policy(policy or self.policy, strict),
        )

    def execute_verified(
        self,
        resolution: OperatorResolution,
        instance: Any,
        *args: Any,
        method: str = "__call__",
        expected_kernels: Optional[Sequence[str]] = None,
        **kwargs: Any,
    ) -> tuple[Any, OperatorExecutionInspection]:
        """Execute a resolved operator and fail closed on backend deviation or silent fallback."""
        if not isinstance(resolution, OperatorResolution):
            raise TypeError("resolution must be an OperatorResolution")
        descriptor = resolution.descriptor
        concrete = _reference(type(instance)) or repr(type(instance))
        record = self._records.get(id(instance))
        session_ok = (
            record is not None
            and record.instance is instance
            and record.descriptor_fingerprint == descriptor.descriptor_fingerprint
            and record.target == resolution.target
        )

        def _fail_pre(reasons: Sequence[str], detail: str) -> None:
            inspection = OperatorExecutionInspection(
                descriptor.semantic_op,
                descriptor.backend_id,
                concrete,
                method,
                resolution.strict,
                None,
                False,
                tuple(reasons),
                False,
            )
            raise OperatorExecutionError(detail, inspection)

        if not session_ok and resolution.strict:
            _fail_pre(
                ("operator instance was not instantiated for this resolution",),
                f"strict execution rejected unverified instance {concrete!r} for "
                f"{descriptor.backend_id!r}",
            )

        fn, method_reasons = _resolve_verified_method(descriptor, instance, method)
        if fn is None:
            if method_reasons and resolution.strict:
                _fail_pre(
                    method_reasons,
                    f"strict execution rejected method {method!r} on {descriptor.backend_id!r}: "
                    + "; ".join(method_reasons),
                )
            raise OperatorInstantiationError(
                f"operator instance {concrete!r} has no callable method {method!r}"
            )
        if method_reasons and resolution.strict:
            _fail_pre(
                method_reasons,
                f"strict execution rejected method {method!r} on {descriptor.backend_id!r}: "
                + "; ".join(method_reasons),
            )

        input_reasons = _validate_runtime_inputs(resolution, args, kwargs)
        if input_reasons and resolution.strict:
            _fail_pre(
                input_reasons,
                f"strict execution input validation failed for {descriptor.backend_id!r}: "
                + "; ".join(input_reasons),
            )

        with _instance_lock(instance):
            telemetry_reset = _reset_instance_telemetry(instance)
            try:
                output = fn(*args, **kwargs)
            except Exception as exc:
                exc_reason = f"execution raised {type(exc).__name__}: {exc}"
                inspection = inspect_operator_execution(
                    resolution,
                    instance,
                    method=method,
                    expected_kernels=expected_kernels,
                    session_verified=session_ok,
                    telemetry_reset=telemetry_reset,
                    check_fresh_telemetry=False,
                    extra_reasons=(*method_reasons, *input_reasons, exc_reason),
                )
                if resolution.strict:
                    raise OperatorExecutionError(
                        f"strict execution failed with {type(exc).__name__} for "
                        f"{descriptor.backend_id!r}: " + "; ".join(inspection.deviation_reasons),
                        inspection,
                    ) from exc
                raise

            inspection = inspect_operator_execution(
                resolution,
                instance,
                method=method,
                expected_kernels=expected_kernels,
                session_verified=session_ok,
                telemetry_reset=telemetry_reset,
                check_fresh_telemetry=True,
                output=output,
                args=args,
                kwargs=kwargs,
                extra_reasons=(*method_reasons, *input_reasons),
            )
            if not inspection.passed and resolution.strict:
                raise OperatorExecutionError(
                    f"strict execution failed for {descriptor.backend_id!r}: "
                    + "; ".join(inspection.deviation_reasons),
                    inspection,
                )
            return output, inspection

    def instantiate(
        self,
        resolution: OperatorResolution,
        *,
        factory_kwargs: Optional[Mapping[str, Any]] = None,
        cache: bool = False,
    ) -> Any:
        if not isinstance(resolution, OperatorResolution):
            raise TypeError("resolution must be an OperatorResolution")
        descriptor = resolution.descriptor
        implementation = descriptor.implementation_class_or_factory
        if resolution.trace.status != "resolved" or implementation is None:
            raise OperatorInstantiationError(
                f"backend {descriptor.backend_id!r} has no exact implementation"
            )
        options = dict(factory_kwargs or {})
        cache_key = _fingerprint(
            {
                "descriptor": descriptor.descriptor_fingerprint,
                "target": resolution.target,
                "requirements": resolution.requirements.to_dict(),
                "options": options,
            }
        )
        if cache and cache_key in self._cache:
            return self._cache[cache_key]
        factory = _load_factory(implementation)
        try:
            instance = factory(**options)
        except Exception as exc:
            raise OperatorInstantiationError(
                f"failed to instantiate backend {descriptor.backend_id!r}: {exc}"
            ) from exc
        if instance is None:
            raise OperatorInstantiationError("operator factory returned None")
        self._records[id(instance)] = _InstanceRecord(
            instance,
            descriptor.descriptor_fingerprint,
            resolution.target,
            factory,
            _freeze(options),
        )
        if cache:
            self._cache[cache_key] = instance
        return instance

    def instance_provenance(
        self,
        resolution: OperatorResolution,
        instance: Any,
    ) -> OperatorInstanceProvenance:
        descriptor = resolution.descriptor
        record = self._records.get(id(instance))
        if (
            record is None
            or record.instance is not instance
            or record.descriptor_fingerprint != descriptor.descriptor_fingerprint
            or record.target != resolution.target
        ):
            raise OperatorInstantiationError(
                "operator instance does not match this session resolution"
            )
        factory_reference = descriptor.implementation_reference
        concrete = _reference(type(instance))
        if factory_reference is None or concrete is None:
            raise OperatorInstantiationError("operator implementation is not observable")
        options_fingerprint = _fingerprint(record.factory_options)
        implementation_fingerprint = operator_implementation_fingerprint(
            record.factory,
            instance,
        )
        instance_fingerprint = operator_instance_fingerprint(
            descriptor_fingerprint=descriptor.descriptor_fingerprint,
            factory_reference=factory_reference,
            concrete_implementation=concrete,
            implementation_fingerprint=implementation_fingerprint,
            factory_options_fingerprint=options_fingerprint,
        )
        return OperatorInstanceProvenance(
            descriptor.semantic_op,
            descriptor.backend_id,
            resolution.target,
            factory_reference,
            concrete,
            descriptor.descriptor_fingerprint,
            implementation_fingerprint,
            instance_fingerprint,
            record.factory_options,
            options_fingerprint,
        )

    def clear_instance_cache(self) -> None:
        self._cache.clear()


def operator_implementation_fingerprint(
    implementation: str | Callable[..., Any],
    instance: Any,
) -> str:
    return implementation_fingerprint(
        implementation,
        instance=instance,
        entrypoints=("apply_fp32", "__call__"),
    )


def implementation_fingerprint(
    implementation: str | Callable[..., Any],
    *,
    instance: Any = None,
    entrypoints: Sequence[str] = (),
) -> str:
    """Fingerprint executable code, not only its import reference.

    The identity includes source or bytecode for the resolved factory, its
    concrete class, the defining modules, and explicitly named runtime entry
    points. Module content covers helper functions called by an entry point;
    callable identities additionally make in-process replacements observable.
    """

    factory = _load_factory(implementation)
    concrete_type = type(instance) if instance is not None else None
    runtime_entrypoints = {}
    if instance is not None:
        for name in sorted(set(entrypoints)):
            value = getattr(instance, name, None)
            if callable(value):
                runtime_entrypoints[name] = _callable_identity(value)
    return _fingerprint(
        {
            "factory": _implementation_identity(factory),
            "concrete_type": (
                _implementation_identity(concrete_type) if concrete_type is not None else None
            ),
            "runtime_entrypoints": runtime_entrypoints,
        }
    )


def operator_instance_fingerprint(**identity: str) -> str:
    return _fingerprint(identity)


def _trace(
    semantic_op: str,
    backend: str,
    target: str,
    policy: OperatorResolutionPolicy,
    status: str,
    decisions: tuple[OperatorCapabilityDecision, ...],
    descriptor: Optional[OperatorBackendDescriptor] = None,
) -> OperatorResolutionTrace:
    observable = descriptor is not None and descriptor.is_strictly_observable
    return OperatorResolutionTrace(
        semantic_op,
        backend,
        target,
        policy.strict,
        status,
        (
            descriptor.backend_id
            if descriptor is not None and observable and status != "unsupported"
            else None
        ),
        descriptor.implementation_reference if descriptor else None,
        descriptor.descriptor_fingerprint if descriptor else None,
        decisions,
    )


_LOCK_TABLE_GUARD = threading.Lock()
_INSTANCE_LOCKS: weakref.WeakKeyDictionary[Any, threading.RLock] = weakref.WeakKeyDictionary()
_FALLBACK_LOCK_STRIPES = tuple(threading.RLock() for _ in range(64))


def _instance_lock(instance: Any) -> threading.RLock:
    with _LOCK_TABLE_GUARD:
        try:
            lock = _INSTANCE_LOCKS.get(instance)
            if lock is None:
                lock = threading.RLock()
                _INSTANCE_LOCKS[instance] = lock
            return lock
        except TypeError:
            return _FALLBACK_LOCK_STRIPES[id(instance) % len(_FALLBACK_LOCK_STRIPES)]


def _reset_instance_telemetry(instance: Any) -> bool:
    """Reset per-invocation telemetry before calling an operator under lock."""
    reset_fn = getattr(instance, "_reset_last_run", None)
    if callable(reset_fn):
        reset_fn()
        return True
    runs = getattr(instance, "_runs", None)
    if runs is not None and isinstance(runs, threading.local):
        runs.latest = {}
        return True
    inst_dict = getattr(instance, "__dict__", None)
    if isinstance(inst_dict, dict) and isinstance(inst_dict.get("last_run"), Mapping):
        inst_dict["last_run"] = {}
        return True
    return False


def _resolve_verified_method(
    descriptor: OperatorBackendDescriptor, instance: Any, method: str
) -> tuple[Optional[Callable[..., Any]], tuple[str, ...]]:
    """Verify that ``method`` is an allowlisted class-owned callable bound to ``instance``."""
    reasons: list[str] = []
    cls = type(instance)
    if not isinstance(method, str) or not method.strip():
        return None, ("method name must be a non-empty string",)

    raw_allowed = descriptor.determinism_or_alignment_properties.get("allowed_methods")
    allowed = (
        tuple(str(m) for m in raw_allowed)
        if isinstance(raw_allowed, (tuple, list, set, frozenset)) and raw_allowed
        else ("__call__",)
    )
    if method not in allowed:
        reasons.append(f"method {method!r} is not in allowed_methods {allowed!r}")

    inst_dict = getattr(instance, "__dict__", None)
    if isinstance(inst_dict, dict) and method in inst_dict:
        reasons.append(f"method {method!r} is shadowed by an instance attribute")

    class_attr = inspect.getattr_static(cls, method, None)
    if class_attr is None:
        reasons.append(f"method {method!r} is not defined on class {_reference(cls)!r}")

    fn = getattr(instance, method, None)
    if not callable(fn):
        return None, tuple(reasons)

    bound_self = getattr(fn, "__self__", None)
    if bound_self is not None and bound_self is not instance and bound_self is not cls:
        reasons.append(
            f"method {method!r} is bound to foreign object {_reference(type(bound_self))!r}"
        )
    return fn, tuple(reasons)


def _is_tensor_like(value: Any) -> bool:
    try:
        return (
            hasattr(value, "device")
            and hasattr(value, "dtype")
            and hasattr(value, "shape")
            and hasattr(value, "is_floating_point")
        )
    except Exception:
        return False


def _iter_tensors(value: Any) -> Iterable[Any]:
    if _is_tensor_like(value):
        yield value
        return
    if isinstance(value, (tuple, list)):
        for item in value:
            yield from _iter_tensors(item)
    elif isinstance(value, Mapping):
        for item in value.values():
            yield from _iter_tensors(item)


def _validate_runtime_inputs(
    resolution: OperatorResolution, args: tuple[Any, ...], kwargs: Mapping[str, Any]
) -> tuple[str, ...]:
    """Fail-closed validation of runtime tensor device, dtype, shape, and layout."""
    reqs = resolution.requirements
    props = resolution.descriptor.determinism_or_alignment_properties
    reasons: list[str] = []
    expected_device = reqs.device
    expected_dtype = reqs.dtype
    aux_dtypes = frozenset(
        _normalize_dtype(d)
        for d in props.get("auxiliary_float_dtypes", ())
        if isinstance(d, str)
    )
    contract_kind = str(props.get("output_contract", "same_as_input"))
    workload = reqs.workload
    require_contiguous = workload is not None and workload.layout == "contiguous"
    tensors = [*_iter_tensors(args), *_iter_tensors(kwargs)]
    primary_float = None

    for idx, tensor in enumerate(tensors):
        actual_dev = _normalize_device(getattr(tensor.device, "type", tensor.device))
        if expected_device != "*" and actual_dev != expected_device:
            reasons.append(
                f"input tensor[{idx}] device {actual_dev!r} != resolved device {expected_device!r}"
            )
        if tensor.is_floating_point():
            actual_dt = _normalize_dtype(tensor.dtype)
            if primary_float is None:
                primary_float = tensor
                if expected_dtype != "*" and actual_dt != expected_dtype:
                    reasons.append(
                        f"primary floating input dtype {actual_dt!r} != resolved dtype "
                        f"{expected_dtype!r}"
                    )
                if require_contiguous and not tensor.is_contiguous():
                    reasons.append("primary floating input is not contiguous")
            elif (
                expected_dtype != "*"
                and actual_dt != expected_dtype
                and actual_dt not in aux_dtypes
            ):
                reasons.append(
                    f"floating input tensor[{idx}] dtype {actual_dt!r} != resolved dtype "
                    f"{expected_dtype!r}"
                )

    if workload is not None:
        expected_shape = workload.shape
        if contract_kind == "embedding":
            if len(tensors) < 2:
                reasons.append("embedding requires (token_ids, weight) tensor inputs")
            else:
                id_shape = tuple(tensors[0].shape)
                w_shape = tuple(tensors[1].shape)
                if id_shape != expected_shape[:-1] or len(w_shape) != 2 or (
                    w_shape[-1] != expected_shape[-1]
                ):
                    reasons.append(
                        f"embedding input shapes {id_shape}/{w_shape} != workload shape "
                        f"{expected_shape}"
                    )
        else:
            shape_tensor = primary_float if primary_float is not None else (
                tensors[0] if tensors else None
            )
            if shape_tensor is None:
                reasons.append(f"missing tensor input for declared workload shape {expected_shape}")
            elif tuple(shape_tensor.shape) != expected_shape:
                reasons.append(
                    f"input shape {tuple(shape_tensor.shape)} != declared workload shape "
                    f"{expected_shape}"
                )
    return tuple(reasons)


def _validate_runtime_output(
    resolution: OperatorResolution,
    output: Any,
    args: tuple[Any, ...],
    kwargs: Mapping[str, Any],
    *,
    method: str = "__call__",
) -> tuple[str, ...]:
    """Verify returned output tensor structure, device, dtype, layout, and shape."""
    reqs = resolution.requirements
    props = resolution.descriptor.determinism_or_alignment_properties
    reasons: list[str] = []
    expected_device = reqs.device
    expected_dtype = reqs.dtype
    workload = reqs.workload
    require_contiguous = workload is not None and workload.layout == "contiguous"
    contract_kind = str(props.get("output_contract", "same_as_input"))
    declared_out_dtypes = props.get("output_dtypes")
    allowed_out_dtypes = (
        frozenset(_normalize_dtype(d) for d in declared_out_dtypes)
        if isinstance(declared_out_dtypes, (tuple, list, set, frozenset)) and declared_out_dtypes
        else (frozenset({expected_dtype}) if expected_dtype != "*" else frozenset())
    )

    in_tensors = [*_iter_tensors(args), *_iter_tensors(kwargs)]
    primary_float = next((t for t in in_tensors if t.is_floating_point()), None)
    base_shape = (
        workload.shape
        if workload is not None
        else (tuple(primary_float.shape) if primary_float is not None else None)
    )

    def _read_field(obj: Any, attr: str, label: str) -> tuple[bool, Any]:
        try:
            val = getattr(obj, attr)
        except AttributeError:
            reasons.append(f"{label} missing required field {attr!r}")
            return False, None
        except Exception as exc:
            reasons.append(
                f"{label} field {attr!r} accessor raised {type(exc).__name__}: {exc}"
            )
            return False, None
        if val is None:
            reasons.append(f"{label} required field {attr!r} is None")
            return False, None
        return True, val

    def _check_tensor(
        tensor: Any,
        label: str,
        *,
        exp_shape: Optional[tuple[int, ...]] = None,
        exp_dtypes: Optional[frozenset[str]] = None,
        check_contig: bool = False,
    ) -> None:
        if not _is_tensor_like(tensor):
            reasons.append(f"{label} must be a tensor, got {type(tensor).__name__}")
            if exp_dtypes:
                for idx, sub in enumerate(_iter_tensors(tensor)):
                    try:
                        dt = _normalize_dtype(sub.dtype)
                    except Exception as exc:
                        reasons.append(
                            f"{label}[{idx}] dtype accessor raised {type(exc).__name__}: {exc}"
                        )
                        continue
                    if dt not in exp_dtypes:
                        reasons.append(
                            f"{label}[{idx}] dtype {dt!r} not in expected {sorted(exp_dtypes)!r}"
                        )
            return
        try:
            dev = _normalize_device(getattr(tensor.device, "type", tensor.device))
            dt = _normalize_dtype(tensor.dtype)
            shp = tuple(tensor.shape)
            contig = bool(tensor.is_contiguous()) if check_contig else True
        except Exception as exc:
            reasons.append(f"{label} metadata accessor raised {type(exc).__name__}: {exc}")
            return
        if expected_device != "*" and dev != expected_device:
            reasons.append(f"{label} device {dev!r} != resolved device {expected_device!r}")
        if exp_dtypes and dt not in exp_dtypes:
            reasons.append(f"{label} dtype {dt!r} not in expected {sorted(exp_dtypes)!r}")
        if exp_shape is not None and shp != exp_shape:
            reasons.append(f"{label} shape {shp} != expected shape {exp_shape}")
        if check_contig and not contig:
            reasons.append(f"{label} is not contiguous")

    if contract_kind == "structured_sampling":
        if _is_tensor_like(output) and method in {"sample", "__call__"}:
            _check_tensor(
                output,
                "output",
                exp_shape=base_shape[:-1] if base_shape else None,
                exp_dtypes=frozenset({"int64", "int32"}),
            )
            return tuple(reasons)
        if type(output) is dict:
            reasons.append("unexpected sampling output type dict")
            return tuple(reasons)
        if method == "apply_policy":
            fields_spec = (
                ("masked_logits", base_shape, frozenset({"float32"})),
                ("keep_mask", base_shape, frozenset({"bool"})),
                ("log_probs", base_shape, frozenset({"float32"})),
                ("probs", base_shape, frozenset({"float32"})),
            )
        else:
            lead_shape = base_shape[:-1] if base_shape else None
            fields_spec = (
                ("token_ids", lead_shape, frozenset({"int64", "int32"})),
                ("token_logprobs", lead_shape, frozenset({"float32"})),
                ("log_probs", base_shape, frozenset({"float32"})),
                ("probs", base_shape, frozenset({"float32"})),
                ("keep_mask", base_shape, frozenset({"bool"})),
            )
        for attr, exp_s, exp_dt in fields_spec:
            ok, val = _read_field(output, attr, "structured_sampling")
            if ok:
                _check_tensor(val, f"output.{attr}", exp_shape=exp_s, exp_dtypes=exp_dt)
        return tuple(reasons)

    if contract_kind == "structured_loss":
        for attr, exp_s in (
            ("loss", ()),
            ("policy", ()),
            ("kl", ()),
            ("entropy", ()),
            ("logp", base_shape[:-1] if base_shape else None),
        ):
            ok, val = _read_field(output, attr, "structured_loss")
            if ok:
                _check_tensor(
                    val, f"output.{attr}", exp_shape=exp_s, exp_dtypes=frozenset({"float32"})
                )
        return tuple(reasons)

    exp_shape: Optional[tuple[int, ...]] = None
    if contract_kind == "same_as_input":
        exp_shape = base_shape
    elif contract_kind == "reduce_last_dim":
        exp_shape = base_shape[:-1] if base_shape is not None else None
    elif contract_kind == "matmul":
        if len(in_tensors) >= 2 and base_shape is not None:
            exp_shape = base_shape[:-1] + (int(in_tensors[1].shape[-1]),)
    elif contract_kind == "linear":
        if len(in_tensors) >= 2 and base_shape is not None:
            exp_shape = base_shape[:-1] + (int(in_tensors[1].shape[0]),)
    elif contract_kind == "embedding":
        exp_shape = base_shape
        if exp_shape is None and len(in_tensors) >= 2:
            exp_shape = tuple(in_tensors[0].shape) + (int(in_tensors[1].shape[-1]),)

    _check_tensor(
        output,
        "output",
        exp_shape=exp_shape,
        exp_dtypes=allowed_out_dtypes,
        check_contig=require_contiguous,
    )
    return tuple(reasons)


_MISSING_OUTPUT = object()


def inspect_operator_execution(
    resolution: OperatorResolution,
    instance: Any,
    *,
    method: str = "__call__",
    expected_kernels: Optional[Sequence[str]] = None,
    session_verified: bool = True,
    telemetry_reset: bool = False,
    check_fresh_telemetry: bool = False,
    output: Any = _MISSING_OUTPUT,
    args: tuple[Any, ...] = (),
    kwargs: Mapping[str, Any] = MappingProxyType({}),
    extra_reasons: Sequence[str] = (),
) -> OperatorExecutionInspection:
    """Inspect runtime execution state and output provenance for deviation or fallback."""
    desc = resolution.descriptor
    props = desc.determinism_or_alignment_properties
    concrete = _reference(type(instance)) or repr(type(instance))
    reasons: list[str] = list(extra_reasons)
    fallback_detected = False
    observed_kernel: Optional[str] = None

    if not session_verified:
        reasons.append("operator instance was not instantiated for this resolution")
    impl = desc.implementation_class_or_factory
    if impl is not None:
        try:
            expected_factory = _load_factory(impl)
        except OperatorInstantiationError:
            expected_factory = None
        if inspect.isclass(expected_factory) and not isinstance(instance, expected_factory):
            reasons.append(
                f"instance type {concrete!r} deviates from resolved class "
                f"{_reference(expected_factory)!r}"
            )
    inst_bid = getattr(instance, "backend_id", None)
    if isinstance(inst_bid, str) and inst_bid.strip() and inst_bid.strip() != desc.backend_id:
        reasons.append(f"instance backend_id {inst_bid!r} != resolved {desc.backend_id!r}")
    for flag in ("used_fallback", "fallback_triggered"):
        if getattr(instance, flag, False) is True:
            fallback_detected = True
            reasons.append(f"instance reported {flag}=True")
    for attr in ("last_fallback_reason", "fallback_reason"):
        val = getattr(instance, attr, None)
        if isinstance(val, str) and val.strip():
            fallback_detected = True
            reasons.append(f"instance reported {attr}={val!r}")

    last_run = getattr(instance, "last_run", None)
    has_fresh_telemetry = False
    if isinstance(last_run, Mapping) and len(last_run) > 0:
        has_fresh_telemetry = True
        fb_reason = last_run.get("fallback_reason")
        if last_run.get("fallback") is True:
            fallback_detected = True
            reasons.append(
                "last_run reported undeclared fallback" + (f": {fb_reason}" if fb_reason else "")
            )
        elif isinstance(fb_reason, str) and fb_reason.strip():
            fallback_detected = True
            reasons.append(f"last_run reported fallback_reason={fb_reason!r}")
        actual_backend = last_run.get("actual_backend")
        if (
            isinstance(actual_backend, str)
            and actual_backend.strip().lower() == "native"
            and desc.backend_id != "native"
        ):
            fallback_detected = True
            reasons.append(
                f"last_run actual_backend={actual_backend!r} deviates from {desc.backend_id!r}"
            )
        for key in ("actual_kernel", "forward_kernel", "backward_kernel"):
            kval = last_run.get(key)
            if isinstance(kval, str) and kval.strip():
                observed_kernel = observed_kernel or kval.strip()
                if "fallback" in kval.lower():
                    fallback_detected = True
                    reasons.append(f"last_run[{key!r}]={kval!r} indicates fallback")

    allowed = expected_kernels
    if allowed is None and isinstance(
        (declared := props.get("expected_kernels")), (tuple, list, frozenset, set)
    ):
        allowed = tuple(str(k) for k in declared)
    require_telemetry = (
        props.get("execution_audit") != "fail_closed_native" or bool(allowed) or telemetry_reset
    )
    if check_fresh_telemetry and require_telemetry and not has_fresh_telemetry:
        reasons.append("missing fresh per-invocation telemetry record in last_run")
    if allowed and observed_kernel is not None and observed_kernel not in allowed:
        reasons.append(
            f"observed kernel {observed_kernel!r} not in expected_kernels {tuple(allowed)!r}"
        )
    if output is not _MISSING_OUTPUT:
        reasons.extend(_validate_runtime_output(resolution, output, args, kwargs, method=method))
    return OperatorExecutionInspection(
        desc.semantic_op,
        desc.backend_id,
        concrete,
        method,
        resolution.strict,
        observed_kernel,
        fallback_detected,
        tuple(reasons),
        not reasons and not fallback_detected,
    )


def workload_domain_matches(allowed: Any, value: Any) -> bool:
    """Return True iff ``value`` matches a validated workload domain entry."""
    if isinstance(allowed, str):
        return allowed in {"*", "any"}
    if not isinstance(allowed, (set, frozenset, tuple, list)):
        return False
    return value in allowed


def evaluate_workload_decisions(
    *,
    device: str,
    descriptor: OperatorBackendDescriptor,
    shape: tuple[int, ...],
    layout: str,
    phase: Optional[str] = None,
    direction: Optional[str] = None,
    expert_token_counts: Optional[tuple[int, ...]] = None,
    speculative_draft_len: Optional[int] = None,
    max_workspace_bytes: Optional[int] = None,
    expected_contract_id: Optional[str] = None,
) -> tuple[OperatorCapabilityDecision, ...]:
    """Single canonical workload & workspace check shared by registry and selector policy."""
    decisions: list[OperatorCapabilityDecision] = []
    props = descriptor.determinism_or_alignment_properties
    raw_domains = props.get("validated_workloads", {})
    if not isinstance(raw_domains, Mapping):
        decisions.append(_decision("validated_workloads", device, (), False))
        return tuple(decisions)

    normalized_device = _normalize_device(device)
    domain = raw_domains.get(normalized_device, raw_domains.get("*"))
    if not isinstance(domain, Mapping):
        decisions.append(
            _decision("validated_workloads", normalized_device, tuple(raw_domains), False)
        )
        return tuple(decisions)

    contract = props.get("numerical_contract_id")
    if not _is_concrete(contract) or (
        expected_contract_id is not None and contract != expected_contract_id
    ):
        decisions.append(_decision("numerical_contract_id", expected_contract_id, contract, False))

    if phase is not None:
        phase_choices = domain.get("phases", ())
        decisions.append(
            _decision("phase", phase, phase_choices, workload_domain_matches(phase_choices, phase))
        )

    if direction is not None:
        dir_choices = domain.get("directions", ())
        decisions.append(
            _decision(
                "direction",
                direction,
                dir_choices,
                workload_domain_matches(dir_choices, direction),
            )
        )

    # Match each vector as a single ordered value. An omitted optional axis
    # still has to match if the backend restricts it.
    for name, key, value in (
        ("shape", "shapes", shape),
        ("layout", "layouts", layout),
        ("expert_token_counts", "expert_token_counts", expert_token_counts),
        ("speculative_draft_len", "speculative_draft_len", speculative_draft_len),
    ):
        if value is None and key not in domain:
            continue
        choices = domain.get(key, ())
        decisions.append(_decision(name, value, choices, workload_domain_matches(choices, value)))

    if max_workspace_bytes is not None:
        bound = props.get("workspace_bytes")
        fits = _is_size(bound) and bound <= max_workspace_bytes
        decisions.append(_decision("workspace_bytes", max_workspace_bytes, bound, fits))

    return tuple(decisions)


def _platform_capability_decisions(
    requirements: OperatorRequirements,
    descriptor: OperatorBackendDescriptor,
) -> Iterable[OperatorCapabilityDecision]:
    caps = requirements.platform_capabilities
    if caps is None:
        return
    actual_kind = _normalize_device(caps.device.device_kind)
    if actual_kind != requirements.device:
        yield _decision("platform_device_kind", requirements.device, actual_kind, False)

    dtype_flag = _DTYPE_PLATFORM_CAPABILITY.get(requirements.dtype)
    if dtype_flag is not None and not caps.supports(dtype_flag):
        yield OperatorCapabilityDecision(
            f"platform_capability:{dtype_flag}",
            True,
            False,
            False,
            f"platform capability {dtype_flag!r} is unsupported on "
            f"{caps.device.soc_model} ({caps.device.architecture})",
        )

    raw_spec = descriptor.determinism_or_alignment_properties.get("platform_capabilities")
    if raw_spec is None:
        return
    from rl_engine.platforms.capabilities import CapabilityRequirements

    cap_reqs = (
        raw_spec
        if isinstance(raw_spec, CapabilityRequirements)
        else CapabilityRequirements(**dict(raw_spec))
    )
    result = caps.check(cap_reqs)
    if result.supported:
        yield _decision("platform_capabilities", raw_spec, caps.cache_key(), True)
        return
    for exc in result.exclusions:
        yield OperatorCapabilityDecision(
            f"platform_capability:{exc.capability}",
            exc.required,
            exc.actual,
            False,
            exc.reason,
        )


def _workload_decisions(
    requirements: OperatorRequirements, descriptor: OperatorBackendDescriptor
) -> Iterable[OperatorCapabilityDecision]:
    workload = requirements.workload
    if workload is None:
        return ()
    return evaluate_workload_decisions(
        device=requirements.device,
        descriptor=descriptor,
        shape=workload.shape,
        layout=workload.layout,
        phase=workload.phase,
        direction=workload.effective_direction,
        expert_token_counts=workload.expert_token_counts,
        speculative_draft_len=workload.speculative_draft_len,
        max_workspace_bytes=workload.max_workspace_bytes,
        expected_contract_id=requirements.alignment_properties.get("numerical_contract_id"),
    )


def _decision(
    capability: str,
    requested: Any,
    supported: Any,
    passed: Optional[bool] = None,
) -> OperatorCapabilityDecision:
    passed = _supports(supported, requested) if passed is None else passed
    actionable = {
        "workspace_bytes": "workspace_bytes is unknown or exceeds budget",
        "smoke_opt_in": "smoke backend use requires explicit opt-in",
        "strict_observability": "runtime-native implementation is not exactly observable",
        "fallback_policy": "strict resolution forbids declared or runtime fallback",
    }
    return OperatorCapabilityDecision(
        capability,
        requested,
        supported,
        passed,
        (
            f"{capability} is supported"
            if passed
            else actionable.get(capability, f"{capability} is unsupported")
        ),
    )


def _supports(supported: Any, requested: Any) -> bool:
    if isinstance(supported, str) and supported in {"*", "any"}:
        return True
    if isinstance(supported, Mapping):
        if not isinstance(requested, Mapping):
            return False
        wildcard = supported.get("*")
        return all(
            _supports(supported.get(key, wildcard), value)
            for key, value in requested.items()
            if key in supported or wildcard is not None
        ) and all(key in supported or wildcard is not None for key in requested)
    if isinstance(supported, (set, frozenset, tuple, list)):
        if isinstance(requested, (set, frozenset, tuple, list)):
            return all(any(_supports(item, value) for item in supported) for value in requested)
        return any(_supports(item, requested) for item in supported)
    return supported == requested


def _target_topology_capabilities(supported: Any, target: str) -> Any:
    if not isinstance(supported, Mapping):
        return supported
    targeted = any(key in supported for key in ("rollout", "training"))
    if not targeted:
        return supported
    return supported.get(target, supported.get("*"))


def _supports_complete_mapping(supported: Any, requested: Any) -> bool:
    if isinstance(supported, Mapping) and "*" not in supported:
        if not isinstance(requested, Mapping) or any(key not in requested for key in supported):
            return False
    return _supports(supported, requested)


def _resolve_policy(policy: _Policy, strict: Optional[bool]) -> OperatorResolutionPolicy:
    policy = policy or OperatorResolutionPolicy()
    return policy if strict is None else replace(policy, strict=strict)


def _load_factory(value: str | Callable[..., Any]) -> Callable[..., Any]:
    if callable(value):
        return value
    try:
        module_name, attribute = value.rsplit(".", 1)
        factory = getattr(importlib.import_module(module_name), attribute)
    except (ValueError, ImportError, AttributeError, ModuleNotFoundError) as exc:
        raise OperatorInstantiationError(f"operator factory {value!r} is unavailable") from exc
    if not callable(factory):
        raise OperatorInstantiationError(f"operator factory {value!r} is not callable")
    return factory


def _reference(value: Any) -> Optional[str]:
    if value is None or isinstance(value, str):
        return value
    module = getattr(value, "__module__", type(value).__module__)
    qualname = getattr(value, "__qualname__", type(value).__qualname__)
    return f"{module}.{qualname}"


def _normalize_device(value: Any) -> str:
    value = str(value).strip().lower()
    if value.startswith("torch.device("):
        value = value.removeprefix("torch.device(").removesuffix(")").strip("'\"")
    if value.startswith("cuda:"):
        return "cuda"
    if value.startswith(("npu:", "ascend:")):
        return "npu"
    return {"gpu": "cuda", "hip": "rocm", "ascend": "npu"}.get(value, value)


def _normalize_dtype(value: Any) -> str:
    value = str(value).strip().lower().replace("torch.", "")
    return {
        "fp32": "float32",
        "float": "float32",
        "bf16": "bfloat16",
        "fp16": "float16",
        "half": "float16",
    }.get(value, value)


def _normalized_values(values: Iterable[Any], normalize: Callable[[Any], str]) -> frozenset[str]:
    return frozenset(value for item in values if (value := normalize(item).strip().lower()))


def _freeze(value: Any) -> Any:
    if isinstance(value, Mapping):
        return MappingProxyType({str(key): _freeze(item) for key, item in value.items()})
    if isinstance(value, (tuple, list)):
        return tuple(_freeze(item) for item in value)
    if isinstance(value, (set, frozenset)):
        return frozenset(_freeze(item) for item in value)
    return value


def _json_value(value: Any) -> Any:
    if isinstance(value, _JsonRecord):
        return value.to_dict()
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, Mapping):
        return {str(key): _json_value(item) for key, item in sorted(value.items())}
    if isinstance(value, (set, frozenset)):
        return sorted((_json_value(item) for item in value), key=repr)
    if isinstance(value, (tuple, list)):
        return [_json_value(item) for item in value]
    if callable(value):
        return _reference(value)
    return value


def _implementation_identity(value: Any) -> Mapping[str, Any]:
    reference = _reference(value)
    identity: dict[str, Any] = {
        "reference": reference,
        "kind": "class" if inspect.isclass(value) else "callable",
        "callable": _callable_identity(value),
        "module": _module_identity(getattr(value, "__module__", None)),
    }
    if inspect.isclass(value):
        identity["members"] = {
            name: _callable_identity(member)
            for name, raw_member in sorted(vars(value).items())
            if (member := _descriptor_callable(raw_member)) is not None
        }
    return identity


def _descriptor_callable(value: Any) -> Optional[Callable[..., Any]]:
    if isinstance(value, (classmethod, staticmethod)):
        value = value.__func__
    elif isinstance(value, property):
        return None
    return value if callable(value) else None


def _callable_identity(value: Any) -> Mapping[str, Any]:
    if inspect.ismethod(value):
        value = value.__func__
    try:
        unwrapped = inspect.unwrap(value)
    except (TypeError, ValueError):
        unwrapped = value
    code = getattr(unwrapped, "__code__", None)
    try:
        source = inspect.getsource(unwrapped)
    except (OSError, TypeError):
        source = None
    identity: dict[str, Any] = {
        "reference": _reference(unwrapped),
        "source_sha256": (
            hashlib.sha256(source.encode("utf-8")).hexdigest() if source is not None else None
        ),
        "code_sha256": _code_fingerprint(code) if isinstance(code, CodeType) else None,
    }
    if isinstance(code, CodeType):
        identity["defaults"] = _code_value(getattr(unwrapped, "__defaults__", None))
        identity["keyword_defaults"] = _code_value(getattr(unwrapped, "__kwdefaults__", None))
    return identity


def _code_fingerprint(code: CodeType) -> str:
    return _fingerprint(
        {
            "bytecode": code.co_code.hex(),
            "constants": tuple(_code_value(value) for value in code.co_consts),
            "names": code.co_names,
            "variables": code.co_varnames,
            "free_variables": code.co_freevars,
            "cell_variables": code.co_cellvars,
            "positional_arguments": code.co_argcount,
            "positional_only_arguments": code.co_posonlyargcount,
            "keyword_only_arguments": code.co_kwonlyargcount,
            "flags": code.co_flags,
        }
    )


def _code_value(value: Any) -> Any:
    if isinstance(value, CodeType):
        return {"nested_code_sha256": _code_fingerprint(value)}
    if isinstance(value, bytes):
        return {"bytes_sha256": hashlib.sha256(value).hexdigest()}
    if isinstance(value, Mapping):
        return {
            str(key): _code_value(item)
            for key, item in sorted(value.items(), key=lambda pair: repr(pair[0]))
        }
    if isinstance(value, (tuple, list)):
        return [_code_value(item) for item in value]
    if isinstance(value, (set, frozenset)):
        return sorted((_code_value(item) for item in value), key=repr)
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    return {"type": _reference(type(value)), "repr": repr(value)}


def _module_identity(module_name: Optional[str]) -> Optional[Mapping[str, Any]]:
    if not module_name:
        return None
    try:
        module = importlib.import_module(module_name)
    except (ImportError, ModuleNotFoundError):
        return {"name": module_name, "content_sha256": None}
    module_file = getattr(module, "__file__", None)
    if not module_file:
        return {"name": module_name, "content_sha256": None}
    path = Path(module_file)
    try:
        digest = hashlib.sha256()
        with path.open("rb") as source:
            for chunk in iter(lambda: source.read(1024 * 1024), b""):
                digest.update(chunk)
    except OSError:
        return {"name": module_name, "content_sha256": None}
    return {
        "name": module_name,
        "content_sha256": digest.hexdigest(),
    }


def _fingerprint(value: Any) -> str:
    encoded = json.dumps(_json_value(value), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


# Public record API shared by the registry and persisted performance data.
JsonRecord = _JsonRecord
canonical_fingerprint = _fingerprint
normalize_device = _normalize_device
normalize_dtype = _normalize_dtype


def freeze_json(value: Any) -> Any:
    """Freeze the canonical JSON representation so sets survive a round trip as sequences."""
    return _freeze(_json_value(value))
