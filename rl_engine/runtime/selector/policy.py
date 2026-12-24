# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Selection among numerically eligible operators under a memory budget."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any, Mapping, NamedTuple, Sequence

from rl_engine.runtime.performance.schema import (
    ExecutionPhase,
    OperatorPerformanceRecord,
    OperatorWorkloadKey,
    _is_nonneg_int,
)
from rl_engine.runtime.performance.store import PerformanceStore
from rl_engine.runtime.semantic_registry import (
    OperatorBackendDescriptor,
    OperatorRequirements,
    OperatorResolution,
    OperatorResolutionError,
    OperatorResolutionPolicy,
    SemanticOperatorCatalog,
    _freeze,
    _json_value,
    _JsonRecord,
    evaluate_workload_decisions,
)

SELECTION_DECISION_SCHEMA_VERSION = "rlkernel.runtime.selector.decision.v1"

_CONTRACT_ID_KEY = "numerical_contract_id"
_WORKSPACE_BYTES_KEY = "workspace_bytes"

_TARGET_BY_PHASE: dict[ExecutionPhase, str] = {
    ExecutionPhase.TRAIN: "training",
    ExecutionPhase.PREFILL: "rollout",
    ExecutionPhase.DECODE: "rollout",
    ExecutionPhase.VERIFY: "rollout",
}


class SelectionObjective(str, Enum):
    MIN_LATENCY = "min_latency"
    MIN_WORKSPACE = "min_workspace"


class SelectionStatus(str, Enum):
    TUNED = "tuned"
    UNTUNED = "untuned"
    PINNED = "pinned"


@dataclass(frozen=True)
class CandidateRejection(_JsonRecord):
    """Audit record explaining why a candidate was excluded."""

    backend_id: str
    stage: str
    reason: str


def _normalize_fingerprint_map(mapping: Mapping[str, str], field_name: str) -> Mapping[str, str]:
    normalized: dict[str, str] = {}
    for key, value in mapping.items():
        if not isinstance(key, str) or not isinstance(value, str):
            raise ValueError(f"{field_name} keys and values must be strings")
        k, v = key.strip(), value.strip()
        if not k or not v:
            raise ValueError(f"{field_name} keys and values must not be empty")
        if k in normalized:
            raise ValueError(f"duplicate normalized key {k!r} in {field_name}")
        normalized[k] = v
    return _freeze(normalized)


@dataclass(frozen=True)
class SelectionPolicy(_JsonRecord):
    """Constraints and objective governing operator selection for one request."""

    phase: ExecutionPhase
    objective: SelectionObjective = SelectionObjective.MIN_LATENCY
    max_workspace_bytes: int | None = None
    pinned_backend_id: str | None = None
    enable_tuning: bool = True
    default_backend_id: str | None = None
    resolution_policy: OperatorResolutionPolicy = field(default_factory=OperatorResolutionPolicy)
    implementation_fingerprints: Mapping[str, str] = field(default_factory=dict)
    factory_options_fingerprints: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.max_workspace_bytes is not None and not _is_nonneg_int(self.max_workspace_bytes):
            raise ValueError("max_workspace_bytes must be a nonnegative int or None")
        object.__setattr__(self, "phase", ExecutionPhase(self.phase))
        object.__setattr__(self, "objective", SelectionObjective(self.objective))
        for attr in ("pinned_backend_id", "default_backend_id"):
            val = getattr(self, attr)
            if val is not None:
                stripped = val.strip()
                if not stripped:
                    raise ValueError(f"{attr} must not be empty")
                object.__setattr__(self, attr, stripped)
        for attr in ("implementation_fingerprints", "factory_options_fingerprints"):
            object.__setattr__(self, attr, _normalize_fingerprint_map(getattr(self, attr), attr))

    def to_dict(self) -> dict[str, Any]:
        result = super().to_dict()
        result["resolution_policy"] = asdict(self.resolution_policy)
        return result


@dataclass(frozen=True)
class SelectionDecision(_JsonRecord):
    """Auditable selection result tying the chosen backend to its evidence."""

    workload: OperatorWorkloadKey
    selected_backend_id: str
    resolution: OperatorResolution
    status: SelectionStatus
    reason: str
    objective: SelectionObjective
    max_workspace_bytes: int | None
    measurement: OperatorPerformanceRecord | None = None
    eligible_backends: tuple[str, ...] = ()
    rejected_candidates: tuple[CandidateRejection, ...] = ()
    schema_version: str = SELECTION_DECISION_SCHEMA_VERSION
    implementation_fingerprint: str | None = None

    def __post_init__(self) -> None:
        if self.schema_version != SELECTION_DECISION_SCHEMA_VERSION:
            raise ValueError(
                f"unsupported selection decision schema version {self.schema_version!r}"
            )
        object.__setattr__(self, "status", SelectionStatus(self.status))
        object.__setattr__(self, "objective", SelectionObjective(self.objective))
        object.__setattr__(self, "eligible_backends", tuple(self.eligible_backends))
        object.__setattr__(self, "rejected_candidates", tuple(self.rejected_candidates))

    @property
    def is_untuned(self) -> bool:
        return self.status is SelectionStatus.UNTUNED


class OperatorSelectionError(RuntimeError):
    """Raised when no numerically validated candidate satisfies constraints."""

    def __init__(
        self,
        message: str,
        *,
        workload: OperatorWorkloadKey,
        rejected_candidates: Sequence[CandidateRejection] = (),
    ) -> None:
        super().__init__(message)
        self.workload = workload
        self.rejected_candidates = tuple(rejected_candidates)


class _Choice(NamedTuple):
    backend_id: str
    status: SelectionStatus
    reason: str


def _normalize_optional_direction(direction: str | Enum | None) -> str | None:
    if direction is None:
        return None
    val = direction.value if isinstance(direction, Enum) else direction
    if not isinstance(val, str) or val.strip().lower() not in {
        "forward",
        "forward_backward",
        "backward",
    }:
        raise ValueError(f"unsupported direction {direction!r}")
    return val.strip().lower()


def check_direction_compatibility(
    cache_direction: str | Enum | None, workload_direction: str | Enum | None
) -> str | None:
    """Reconcile a selector/cache direction with requirements.workload.effective_direction."""
    c_dir = _normalize_optional_direction(cache_direction)
    w_dir = _normalize_optional_direction(workload_direction)
    if c_dir is None:
        return w_dir
    if w_dir is None:
        return c_dir
    if (c_dir == "backward" and w_dir == "forward") or (
        c_dir == "forward" and w_dir == "backward"
    ):
        raise ValueError(
            f"direction {c_dir!r} conflicts with requirements.workload direction {w_dir!r}"
        )
    return w_dir


def _workload_rejection(
    workload: OperatorWorkloadKey,
    descriptor: OperatorBackendDescriptor,
    *,
    direction: str | None = None,
) -> str | None:
    decisions = evaluate_workload_decisions(
        device=workload.device_type,
        descriptor=descriptor,
        shape=workload.shape,
        layout=workload.layout,
        phase=workload.phase.value,
        direction=direction,
        expert_token_counts=workload.expert_token_counts,
        speculative_draft_len=workload.speculative_draft_len,
        expected_contract_id=workload.numerical_contract_id,
    )
    for decision in decisions:
        if not decision.passed:
            return f"{decision.capability}: {decision.requested!r} ({decision.reason})"
    return None


def _workspace_bytes(
    descriptor: OperatorBackendDescriptor, measurement: OperatorPerformanceRecord | None
) -> int | None:
    if measurement is not None and measurement.peak_workspace_bytes is not None:
        return measurement.peak_workspace_bytes
    declared = descriptor.determinism_or_alignment_properties.get(_WORKSPACE_BYTES_KEY)
    return declared if _is_nonneg_int(declared) else None


def _check_budget(
    budget: int | None,
    descriptor: OperatorBackendDescriptor,
    measurement: OperatorPerformanceRecord | None,
) -> str | None:
    if budget is None:
        return None
    workspace = _workspace_bytes(descriptor, measurement)
    if workspace is None:
        return f"candidate has no known workspace bound under budget ({budget})"
    if workspace > budget:
        return f"workspace ({workspace}) > budget ({budget})"
    return None


def _resolution_rejection_stage(exc: OperatorResolutionError) -> str:
    failed = [d.capability for d in exc.trace.capability_decisions if not d.passed]
    assert failed, "a resolution error always carries at least one failed capability"
    return failed[0]


def _checked_target(
    workload: OperatorWorkloadKey,
    requirements: OperatorRequirements,
    policy: SelectionPolicy,
    *,
    direction: str | Enum | None = None,
) -> tuple[str, str | None]:
    """Reject internally inconsistent requests before any candidate is resolved."""
    if workload.phase is not policy.phase:
        raise ValueError(f"workload phase {workload.phase} != policy phase {policy.phase}")
    req_contract = requirements.alignment_properties.get(_CONTRACT_ID_KEY)
    if (workload.device_type, workload.dtype, workload.topology) != (
        requirements.device,
        requirements.dtype,
        _freeze(_json_value(requirements.topology)),
    ) or (req_contract is not None and req_contract != workload.numerical_contract_id):
        raise ValueError(
            "workload and requirements must agree on device, dtype, topology, and contract"
        )
    req_wl = requirements.workload
    resolved_dir = check_direction_compatibility(
        direction, req_wl.effective_direction if req_wl is not None else None
    )
    if req_wl is not None:
        if (
            req_wl.shape != workload.shape
            or req_wl.layout != workload.layout
            or req_wl.expert_token_counts != workload.expert_token_counts
            or req_wl.speculative_draft_len != workload.speculative_draft_len
            or (req_wl.phase is not None and req_wl.phase != workload.phase.value)
        ):
            raise ValueError(
                "requirements.workload must agree with OperatorWorkloadKey on shape, layout, "
                "phase, expert_token_counts, and speculative_draft_len"
            )
        if (
            req_wl.max_workspace_bytes is not None
            and policy.max_workspace_bytes is not None
            and req_wl.max_workspace_bytes != policy.max_workspace_bytes
        ):
            raise ValueError(
                "requirements.workload.max_workspace_bytes must match policy.max_workspace_bytes"
            )
    target = _TARGET_BY_PHASE.get(policy.phase)
    if target is None:
        raise ValueError(f"unsupported execution phase {policy.phase!r}")
    return target, resolved_dir


def _workspace_score(
    backend_id: str,
    eligible: Mapping[str, OperatorResolution],
    measurements: Mapping[str, OperatorPerformanceRecord],
) -> tuple[float, float, str]:
    record = measurements.get(backend_id)
    workspace = _workspace_bytes(eligible[backend_id].descriptor, record)
    assert workspace is not None
    latency = record.total_latency_ms if record is not None else float("inf")
    return float(workspace), latency, backend_id


def _latency_score(
    backend_id: str,
    eligible: Mapping[str, OperatorResolution],
    measurements: Mapping[str, OperatorPerformanceRecord],
) -> tuple[float, float, str]:
    record = measurements[backend_id]
    workspace = _workspace_bytes(eligible[backend_id].descriptor, record)
    return (
        record.total_latency_ms,
        float("inf") if workspace is None else float(workspace),
        backend_id,
    )


def _rank(
    eligible: Mapping[str, OperatorResolution],
    measurements: Mapping[str, OperatorPerformanceRecord],
    policy: SelectionPolicy,
) -> _Choice:
    """Choose within the eligible set; configuration beats incomplete evidence."""
    if policy.pinned_backend_id is not None:
        pinned_reason = "pinned candidate passed numerical and memory checks"
        return _Choice(policy.pinned_backend_id, SelectionStatus.PINNED, pinned_reason)

    is_evidence_complete = policy.enable_tuning and len(measurements) == len(eligible)
    if policy.default_backend_id is not None and not is_evidence_complete:
        default_reason = (
            "configured default with tuning disabled"
            if not policy.enable_tuning
            else "configured default under incomplete measurements"
        )
        return _Choice(policy.default_backend_id, SelectionStatus.UNTUNED, default_reason)
    if not policy.enable_tuning:
        return _Choice(next(iter(eligible)), SelectionStatus.UNTUNED, "tuning disabled")

    if policy.objective is SelectionObjective.MIN_WORKSPACE:
        bounded = [
            backend_id
            for backend_id, resolution in eligible.items()
            if _workspace_bytes(resolution.descriptor, measurements.get(backend_id)) is not None
        ]
        if not bounded:
            unranked_reason = "no candidate declares a workspace bound"
            return _Choice(next(iter(eligible)), SelectionStatus.UNTUNED, unranked_reason)
        chosen = min(bounded, key=lambda bid: _workspace_score(bid, eligible, measurements))
        chosen_record = measurements.get(chosen)
        is_measured = chosen_record is not None and chosen_record.peak_workspace_bytes is not None
        status = SelectionStatus.TUNED if is_measured else SelectionStatus.UNTUNED
        return _Choice(chosen, status, f"selected by {policy.objective.value}")

    if not measurements:
        return _Choice(next(iter(eligible)), SelectionStatus.UNTUNED, "no matching measurements")

    chosen = min(measurements, key=lambda bid: _latency_score(bid, eligible, measurements))
    is_partial = len(measurements) != len(eligible)
    reason = f"selected by {policy.objective.value}"
    return _Choice(
        chosen,
        SelectionStatus.TUNED,
        reason + (" (partial measurements)" if is_partial else ""),
    )


class OperatorSelector:
    """Select an operator implementation within numerical and memory constraints."""

    def __init__(
        self, catalog: SemanticOperatorCatalog, store: PerformanceStore | None = None
    ) -> None:
        self.catalog = catalog
        self.store = store if store is not None else PerformanceStore()

    def _candidates(
        self, workload: OperatorWorkloadKey, requested: Sequence[str] | None
    ) -> tuple[tuple[str, OperatorBackendDescriptor | None], ...]:
        if requested is not None:
            backend_ids = dict.fromkeys(backend.strip() for backend in requested if backend.strip())
            return tuple(
                (backend_id, self.catalog.backend_descriptor(workload.semantic_op, backend_id))
                for backend_id in backend_ids
            )
        return tuple(
            (descriptor.backend_id, descriptor)
            for descriptor in self.catalog.backend_descriptors(workload.semantic_op)
        )

    def _eligible(
        self,
        workload: OperatorWorkloadKey,
        requirements: OperatorRequirements,
        policy: SelectionPolicy,
        target: str,
        requested: Sequence[str] | None,
        *,
        direction: str | None = None,
    ) -> tuple[
        dict[str, OperatorResolution],
        dict[str, OperatorPerformanceRecord],
        list[CandidateRejection],
    ]:
        """Resolve every candidate and keep only those passing capability, workload and budget."""
        session = self.catalog.session(policy.resolution_policy)
        eligible: dict[str, OperatorResolution] = {}
        measurements: dict[str, OperatorPerformanceRecord] = {}
        rejected: list[CandidateRejection] = []
        for backend_id, descriptor in self._candidates(workload, requested):
            if descriptor is None:
                rejection = CandidateRejection(backend_id, "registration", "backend not registered")
                rejected.append(rejection)
                continue
            try:
                resolution = session.resolve(
                    semantic_op=workload.semantic_op,
                    requested_backend=backend_id,
                    target=target,
                    requirements=requirements,
                )
            except OperatorResolutionError as exc:
                rejected.append(
                    CandidateRejection(backend_id, _resolution_rejection_stage(exc), str(exc))
                )
                continue
            if resolution.trace.status != "resolved":
                rejected.append(
                    CandidateRejection(backend_id, "resolution", resolution.trace.status)
                )
                continue

            reason = _workload_rejection(workload, descriptor, direction=direction)
            if reason is not None:
                rejected.append(CandidateRejection(backend_id, "workload", reason))
                continue

            measurement = None
            fingerprint = policy.implementation_fingerprints.get(backend_id)
            if fingerprint:
                measurement = self.store.lookup_operator_record(
                    workload,
                    backend_id=backend_id,
                    descriptor_fingerprint=descriptor.descriptor_fingerprint,
                    implementation_fingerprint=fingerprint,
                    factory_options_fingerprint=policy.factory_options_fingerprints.get(
                        backend_id, ""
                    ),
                )
            reason = _check_budget(policy.max_workspace_bytes, descriptor, measurement)
            if reason is not None:
                rejected.append(CandidateRejection(backend_id, "memory_budget", reason))
                continue
            eligible[backend_id] = resolution
            if measurement is not None:
                measurements[backend_id] = measurement
        return eligible, measurements, rejected

    def select(
        self,
        *,
        workload: OperatorWorkloadKey,
        requirements: OperatorRequirements,
        policy: SelectionPolicy,
        candidate_backends: Sequence[str] | None = None,
        direction: str | Enum | None = None,
    ) -> SelectionDecision:
        target, resolved_dir = _checked_target(
            workload, requirements, policy, direction=direction
        )
        eligible, measurements, rejected = self._eligible(
            workload, requirements, policy, target, candidate_backends, direction=resolved_dir
        )
        if not eligible:
            raise OperatorSelectionError(
                f"no eligible backend for {workload.semantic_op!r}",
                workload=workload,
                rejected_candidates=rejected,
            )

        choice = _rank(eligible, measurements, policy)
        if choice.backend_id not in eligible:
            raise OperatorSelectionError(
                f"{choice.status.value} backend {choice.backend_id!r} is ineligible or over budget",
                workload=workload,
                rejected_candidates=rejected,
            )

        chosen_measurement = (
            measurements.get(choice.backend_id)
            if choice.status is not SelectionStatus.UNTUNED
            else None
        )
        return SelectionDecision(
            workload=workload,
            selected_backend_id=choice.backend_id,
            resolution=eligible[choice.backend_id],
            status=choice.status,
            reason=choice.reason,
            objective=policy.objective,
            max_workspace_bytes=policy.max_workspace_bytes,
            measurement=chosen_measurement,
            eligible_backends=tuple(eligible),
            rejected_candidates=tuple(rejected),
            implementation_fingerprint=(
                chosen_measurement.implementation_fingerprint
                if chosen_measurement is not None
                else policy.implementation_fingerprints.get(choice.backend_id)
            ),
        )


__all__ = [
    "CandidateRejection",
    "OperatorSelectionError",
    "OperatorSelector",
    "SELECTION_DECISION_SCHEMA_VERSION",
    "SelectionDecision",
    "SelectionObjective",
    "SelectionPolicy",
    "SelectionStatus",
]
