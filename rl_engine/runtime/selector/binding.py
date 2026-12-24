# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Fail-closed execution plan and operator call binding with provenance verification."""

from __future__ import annotations

import threading
import weakref
from collections import deque
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

from rl_engine.runtime.performance.schema import ExecutionPhase, OperatorWorkloadKey, _is_pos_int
from rl_engine.runtime.plan import Implementation, IntegrationPlan
from rl_engine.runtime.provenance.identity import stable_operator_path
from rl_engine.runtime.selector.cache import (
    CacheLookupResult,
    ExecutionDirection,
    SelectionCache,
    SelectionCacheKey,
    ShapeBucketSpec,
    UnsupportedBucketError,
    _require_nonempty_str,
    _set,
    validate_bucket,
)
from rl_engine.runtime.selector.policy import OperatorSelector, SelectionPolicy, SelectionStatus
from rl_engine.runtime.semantic_registry import (
    JsonRecord,
    OperatorInstanceProvenance,
    OperatorRequirements,
    OperatorResolution,
    canonical_fingerprint,
)

BINDING_EXECUTION_RECORD_SCHEMA_VERSION = "rlkernel.runtime.selector.binding_execution.v1"
EXECUTION_PLAN_SUMMARY_SCHEMA_VERSION = "rlkernel.runtime.selector.execution_plan.v1"

_TARGET_BY_PHASE: Mapping[ExecutionPhase, str] = {
    ExecutionPhase.TRAIN: "training",
    ExecutionPhase.PREFILL: "rollout",
    ExecutionPhase.DECODE: "rollout",
    ExecutionPhase.VERIFY: "rollout",
}

_INTEGRATION_MODULE_BY_OP: Mapping[str, str] = {
    **dict.fromkeys(("attention", "cp_attention", "kv_cache_attention"), "attention"),
    **dict.fromkeys(
        (
            "ffn", "gemm", "det_gemm", "matmul", "swiglu", "silu",
            "moe_router", "moe_combine", "moe_grouped_gemm",
        ),
        "ffn",
    ),
    **dict.fromkeys(
        ("logprob", "selected_logprob", "vocab_parallel_logprob", "sampling", "speculative_verify"),
        "logp",
    ),
}


class PlanBindingError(RuntimeError):
    """Fail-closed error when binding or looking up a planned operator call."""


class PlanBindingMismatchError(PlanBindingError):
    """Raised when actual executed implementation diverges from the bound implementation."""

    def __init__(
        self,
        message: str,
        *,
        site_id: str,
        bound_implementation: str,
        executed_implementation: str | None,
        cache_digest: str,
        record: BindingExecutionRecord,
    ) -> None:
        super().__init__(message)
        self.site_id = site_id
        self.bound_implementation = bound_implementation
        self.executed_implementation = executed_implementation
        self.cache_digest = cache_digest
        self.record = record


@dataclass(frozen=True)
class ExecutionObservation:
    """Explicit return envelope pairing an operator output with its executed implementation ID."""

    output: Any
    executed_implementation: str

    def __post_init__(self) -> None:
        _set(
            self,
            executed_implementation=_require_nonempty_str(
                self.executed_implementation, "executed_implementation"
            ),
        )


@dataclass(frozen=True)
class BindingExecutionRecord(JsonRecord):
    """Structured JSON provenance emitted on every bound operator call execution."""

    site_id: str
    operator: str
    cache_digest: str
    cache_hit: bool
    cache_reason: str
    invalidated_fields: tuple[str, ...]
    selection_status: SelectionStatus
    bound_implementation: str
    executed_implementation: str | None
    verified: bool
    bucket_id: str
    shape: tuple[int, ...]
    phase: ExecutionPhase
    direction: ExecutionDirection
    expert_token_counts: tuple[int, ...] | None = None
    draft_length: int | None = None
    integration_module: str | None = None
    integration_implementation: str | None = None
    error: str | None = None
    schema_version: str = BINDING_EXECUTION_RECORD_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != BINDING_EXECUTION_RECORD_SCHEMA_VERSION:
            raise ValueError(f"unsupported binding record schema version {self.schema_version!r}")
        if not isinstance(self.cache_hit, bool) or not isinstance(self.verified, bool):
            raise ValueError("cache_hit and verified must be booleans")
        _set(
            self,
            selection_status=SelectionStatus(self.selection_status),
            phase=ExecutionPhase(self.phase),
            direction=ExecutionDirection(self.direction),
            invalidated_fields=tuple(self.invalidated_fields),
            shape=tuple(self.shape),
        )

    def to_dict(self) -> dict[str, Any]:
        payload = super().to_dict()
        for key in (
            "expert_token_counts", "draft_length",
            "integration_module", "integration_implementation", "error",
        ):
            if payload[key] is None:
                del payload[key]
        return payload


@dataclass(frozen=True)
class BoundExecutionResult:
    """Return value of ``BoundOperatorCall.execute(...)`` pairing output and provenance."""

    output: Any
    provenance: BindingExecutionRecord

    @property
    def record(self) -> BindingExecutionRecord:
        return self.provenance


class _ExecutionAuditSink:
    """Thread-safe bounded provenance recorder shared across bound calls."""

    def __init__(self, max_records: int = 2048) -> None:
        if not _is_pos_int(max_records):
            raise ValueError("max_records must be an int >= 1 (bool rejected)")
        self._lock = threading.RLock()
        self._records: deque[BindingExecutionRecord] = deque(maxlen=max_records)

    def append(self, record: BindingExecutionRecord) -> None:
        with self._lock:
            self._records.append(record)

    def snapshot(self, *, site_id: str | None = None) -> tuple[BindingExecutionRecord, ...]:
        with self._lock:
            if site_id is None:
                return tuple(self._records)
            return tuple(r for r in self._records if r.site_id == site_id)


_OBSERVATION_ATTRS: tuple[str, ...] = ("last_executed_implementation", "executed_backend")
_INSTANCE_LOCKS_GUARD = threading.Lock()
_INSTANCE_LOCKS: dict[int, tuple[weakref.ref[Any], threading.RLock]] = {}
_STRIPED_FALLBACK_LOCKS: tuple[threading.RLock, ...] = tuple(threading.RLock() for _ in range(64))


def _observation_owner(target: Any) -> Any:
    """Resolve the owning instance of a bound method (or the callable itself)."""
    owner = getattr(target, "__self__", None)
    return owner if owner is not None else target


def _lock_for_instance(instance: Any) -> threading.RLock:
    """Return a shared RLock bound to object identity without leaking memory."""
    key_obj = _observation_owner(instance)
    obj_id = id(key_obj)
    with _INSTANCE_LOCKS_GUARD:
        existing = _INSTANCE_LOCKS.get(obj_id)
        if existing is not None and existing[0]() is key_obj:
            return existing[1]
        try:
            def _cleanup(ref: weakref.ref[Any], _id: int = obj_id) -> None:
                with _INSTANCE_LOCKS_GUARD:
                    cur = _INSTANCE_LOCKS.get(_id)
                    if cur is not None and cur[0] is ref:
                        _INSTANCE_LOCKS.pop(_id, None)

            ref = weakref.ref(key_obj, _cleanup)
        except TypeError:
            return _STRIPED_FALLBACK_LOCKS[obj_id % len(_STRIPED_FALLBACK_LOCKS)]
        lock = threading.RLock()
        _INSTANCE_LOCKS[obj_id] = (ref, lock)
        return lock


def _prepare_fresh_sources(target: Any) -> tuple[list[str], bool]:
    inst_dict = getattr(target, "__dict__", None)
    fresh_attrs: list[str] = []
    for attr in _OBSERVATION_ATTRS:
        cls_attr = getattr(type(target), attr, None)
        if isinstance(cls_attr, str) or callable(cls_attr):
            continue
        has_attr = (
            (attr in inst_dict or hasattr(type(target), attr))
            if isinstance(inst_dict, dict)
            else hasattr(target, attr)
        )
        if not has_attr:
            if getattr(target, attr, None) is None:
                fresh_attrs.append(attr)
            continue
        try:
            setattr(target, attr, None)
        except Exception:
            continue
        if getattr(target, attr, None) is None:
            fresh_attrs.append(attr)
    method_fresh = False
    reset_fn = getattr(target, "reset_execution_observation", None)
    obs_fn = getattr(target, "executed_implementation", None)
    if callable(reset_fn) and callable(obs_fn):
        try:
            reset_fn()
            method_fresh = obs_fn() is None
        except Exception:
            method_fresh = False
    return fresh_attrs, method_fresh


def _read_target_observations(
    target: Any, fresh_attrs: Sequence[str], method_fresh: bool
) -> tuple[tuple[tuple[str, str], ...], tuple[tuple[str, str], ...]]:
    inst_dict = getattr(target, "__dict__", None)
    fresh_set = set(fresh_attrs)
    fresh: list[tuple[str, str]] = []
    unverified: list[tuple[str, str]] = []
    for attr in _OBSERVATION_ATTRS:
        val = (
            inst_dict[attr]
            if isinstance(inst_dict, dict) and attr in inst_dict
            else getattr(target, attr, None)
        )
        if isinstance(val, str) and val.strip():
            entry = (f"instance.{attr}", val.strip())
            (fresh if attr in fresh_set else unverified).append(entry)
    obs_fn = getattr(target, "executed_implementation", None)
    if callable(obs_fn):
        try:
            obs = obs_fn()
        except Exception:
            obs = None
        if isinstance(obs, str) and obs.strip():
            entry = ("instance.executed_implementation", obs.strip())
            (fresh if method_fresh else unverified).append(entry)
    return tuple(fresh), tuple(unverified)


def _invoke_observed_callable(
    target: Callable[..., Any], args: tuple[Any, ...], kwargs: Mapping[str, Any]
) -> tuple[Any, tuple[tuple[str, str], ...], tuple[tuple[str, str], ...]]:
    owner = _observation_owner(target)
    with _lock_for_instance(owner):
        fresh_attrs, method_fresh = _prepare_fresh_sources(owner)
        raw_result = target(*args, **kwargs)
        fresh, unverified = _read_target_observations(owner, fresh_attrs, method_fresh)
        return raw_result, fresh, unverified


@dataclass(frozen=True)
class _IdentityMutationResult:
    output: Any
    mutated_id: str


class _VerifiedInstanceExecutor:
    """Wraps a catalog-instantiated operator with shared-instance serialized observation."""

    def __init__(self, instance: Any, provenance: OperatorInstanceProvenance) -> None:
        self._instance = instance
        self._owner = _observation_owner(instance)
        self._provenance = provenance
        self._expected_type = type(instance)
        self._expected_path = stable_operator_path(instance)
        self._lock = _lock_for_instance(self._owner)
        self._tls = threading.local()

    @property
    def last_executed_implementation(self) -> str | None:
        obs = self.last_observations
        return obs[0][1] if obs else None

    @property
    def last_observations(self) -> tuple[tuple[str, str], ...]:
        return getattr(self._tls, "observations", ())

    @property
    def last_unverified_observations(self) -> tuple[tuple[str, str], ...]:
        return getattr(self._tls, "unverified_observations", ())

    def _identity_mutated(self) -> bool:
        return (
            type(self._instance) is not self._expected_type
            or stable_operator_path(self._instance) != self._expected_path
        )

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        self._tls.observations = ()
        self._tls.unverified_observations = ()
        with self._lock:
            if self._identity_mutated():
                return _IdentityMutationResult(
                    None, f"mutated:{stable_operator_path(self._instance)}"
                )
            fresh_attrs, method_fresh = _prepare_fresh_sources(self._owner)
            raw_result = self._instance(*args, **kwargs)
            if self._identity_mutated():
                return _IdentityMutationResult(
                    raw_result, f"mutated:{stable_operator_path(self._instance)}"
                )
            fresh, unverified = _read_target_observations(
                self._owner, fresh_attrs, method_fresh
            )
            self._tls.observations = fresh
            self._tls.unverified_observations = unverified
            return raw_result


def _executor_instance_lock(executor: Callable[..., Any]) -> threading.RLock:
    """Return the shared per-instance RLock governing an executor and its verifier."""
    if isinstance(executor, _VerifiedInstanceExecutor):
        return executor._lock
    return _lock_for_instance(executor)


def _extract_executed_implementation(
    raw_result: Any,
    *,
    fresh_obs: Sequence[tuple[str, str]],
    unverified_obs: Sequence[tuple[str, str]],
    verifier: Callable[[Any], str | None] | None,
    bound_implementation: str,
) -> tuple[Any, str | None, str | None]:
    if isinstance(raw_result, _IdentityMutationResult):
        return raw_result.output, raw_result.mutated_id, None

    output, trusted = raw_result, []
    if isinstance(raw_result, ExecutionObservation):
        output = raw_result.output
        trusted.append(("result_envelope", raw_result.executed_implementation))
    else:
        attr_impl = getattr(raw_result, "executed_implementation", None)
        has_attr = isinstance(attr_impl, str) and bool(attr_impl.strip())
        if has_attr:
            trusted.append(("result_attr", attr_impl.strip()))
        map_raw = (
            raw_result.get("executed_implementation") if isinstance(raw_result, Mapping) else None
        )
        has_map = isinstance(map_raw, str) and bool(map_raw.strip())
        if has_map:
            trusted.append(("result_mapping", map_raw.strip()))
        if has_map and "output" in raw_result:
            output = raw_result["output"]
        elif has_attr:
            output = getattr(raw_result, "output", raw_result)

    trusted.extend(fresh_obs)

    verifier_missing = False
    if verifier is not None:
        observed = verifier(raw_result)
        v_impl = observed.strip() if isinstance(observed, str) and observed.strip() else None
        if v_impl is None:
            verifier_missing = True
        else:
            trusted.append(("verifier", v_impl))

    all_obs = [*trusted, *unverified_obs]
    unique_all = list(dict.fromkeys(impl for _, impl in all_obs))
    if len(unique_all) > 1:
        conflict_impl = next((u for u in unique_all if u != bound_implementation), unique_all[0])
        detail = ", ".join(f"{src}={impl!r}" for src, impl in all_obs)
        return (
            output,
            conflict_impl,
            f"conflicting execution observations ({detail}); bound {bound_implementation!r}",
        )
    unique_trusted = list(dict.fromkeys(impl for _, impl in trusted))
    if verifier_missing:
        return output, next((u for u in unique_all if u != bound_implementation), None), None
    return output, (unique_trusted[0] if unique_trusted else None), None


@dataclass(frozen=True)
class BoundOperatorCall:
    """Immutable handle binding a site, cache key, selection decision, and verified callable."""

    site_id: str
    cache_key: SelectionCacheKey
    lookup_result: CacheLookupResult
    bound_implementation: str
    executor: Callable[..., Any]
    verifier: Callable[[Any], str | None] | None = None
    integration_module: str | None = None
    integration_implementation: str | None = None
    instance_provenance: OperatorInstanceProvenance | None = None
    _audit_sink: _ExecutionAuditSink | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.cache_key, SelectionCacheKey):
            raise TypeError("cache_key must be a SelectionCacheKey")
        if not isinstance(self.lookup_result, CacheLookupResult):
            raise TypeError("lookup_result must be a CacheLookupResult")
        if self.lookup_result.cache_digest != self.cache_key.digest():
            raise PlanBindingError("lookup_result cache_digest does not match cache_key")
        bound_impl = _require_nonempty_str(self.bound_implementation, "bound_implementation")
        if bound_impl != self.lookup_result.decision.selected_backend_id:
            raise PlanBindingError(
                f"bound_implementation {bound_impl!r} != "
                f"selected_backend_id {self.lookup_result.decision.selected_backend_id!r}"
            )
        if not callable(self.executor):
            raise TypeError("executor must be callable")
        if self.verifier is not None and not callable(self.verifier):
            raise TypeError("verifier must be callable or None")
        _set(
            self,
            site_id=_require_nonempty_str(self.site_id, "site_id"),
            bound_implementation=bound_impl,
            _audit_sink=self._audit_sink or _ExecutionAuditSink(),
        )

    @property
    def decision(self):
        return self.lookup_result.decision

    def execute(self, *args: Any, **kwargs: Any) -> BoundExecutionResult:
        """Execute the bound callable and fail closed if actual implementation diverges."""
        with _executor_instance_lock(self.executor):
            if isinstance(self.executor, _VerifiedInstanceExecutor):
                raw_result = self.executor(*args, **kwargs)
                fresh_obs = self.executor.last_observations
                unverified_obs = self.executor.last_unverified_observations
            else:
                raw_result, fresh_obs, unverified_obs = _invoke_observed_callable(
                    self.executor, args, kwargs
                )
            output, observed_impl, conflict_err = _extract_executed_implementation(
                raw_result,
                fresh_obs=fresh_obs,
                unverified_obs=unverified_obs,
                verifier=self.verifier,
                bound_implementation=self.bound_implementation,
            )
        observed = (
            observed_impl.strip()
            if isinstance(observed_impl, str) and observed_impl.strip()
            else None
        )
        verified = conflict_err is None and observed == self.bound_implementation
        error_msg: str | None = None
        if conflict_err is not None:
            error_msg = f"site {self.site_id!r}: {conflict_err}"
        elif observed is None:
            error_msg = (
                f"site {self.site_id!r}: executed implementation could not be verified "
                f"(bound {self.bound_implementation!r}); silent fallback cannot be ruled out"
            )
        elif not verified:
            error_msg = (
                f"site {self.site_id!r}: executed implementation {observed!r} "
                f"does not match bound implementation {self.bound_implementation!r}"
            )

        record = BindingExecutionRecord(
            site_id=self.site_id,
            operator=self.cache_key.operator,
            cache_digest=self.lookup_result.cache_digest,
            cache_hit=self.lookup_result.hit,
            cache_reason=self.lookup_result.reason,
            invalidated_fields=self.lookup_result.invalidated_fields,
            selection_status=self.lookup_result.decision.status,
            bound_implementation=self.bound_implementation,
            executed_implementation=observed,
            verified=verified,
            bucket_id=self.cache_key.bucket_id,
            shape=self.cache_key.shape,
            phase=self.cache_key.phase,
            direction=self.cache_key.direction,
            expert_token_counts=self.cache_key.expert_token_counts,
            draft_length=self.cache_key.draft_length,
            integration_module=self.integration_module,
            integration_implementation=self.integration_implementation,
            error=error_msg,
        )
        assert self._audit_sink is not None
        self._audit_sink.append(record)
        if not verified:
            raise PlanBindingMismatchError(
                error_msg or "bound implementation mismatch",
                site_id=self.site_id,
                bound_implementation=self.bound_implementation,
                executed_implementation=observed,
                cache_digest=self.lookup_result.cache_digest,
                record=record,
            )
        return BoundExecutionResult(output=output, provenance=record)

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self.execute(*args, **kwargs).output

    def execution_records(self) -> list[dict[str, Any]]:
        assert self._audit_sink is not None
        return [r.to_dict() for r in self._audit_sink.snapshot(site_id=self.site_id)]

    def to_dict(self) -> dict[str, Any]:
        lr = self.lookup_result
        payload: dict[str, Any] = {
            "site_id": self.site_id,
            "operator": self.cache_key.operator,
            "bucket_id": self.cache_key.bucket_id,
            "shape": list(self.cache_key.shape),
            "phase": self.cache_key.phase.value,
            "direction": self.cache_key.direction.value,
            "cache_digest": lr.cache_digest,
            "cache_hit": lr.hit,
            "cache_reason": lr.reason,
            "invalidated_fields": list(lr.invalidated_fields),
            "selection_status": lr.decision.status.value,
            "selection_reason": lr.decision.reason,
            "bound_implementation": self.bound_implementation,
            "descriptor_fingerprint": lr.decision.resolution.descriptor.descriptor_fingerprint,
        }
        counts = self.cache_key.expert_token_counts
        prov = self.instance_provenance
        optional = (
            ("expert_token_counts", list(counts) if counts is not None else None),
            ("draft_length", self.cache_key.draft_length),
            ("integration_module", self.integration_module),
            ("integration_implementation", self.integration_implementation),
            ("instance_provenance", prov.to_dict() if prov is not None else None),
        )
        for key, value in optional:
            if value is not None:
                payload[key] = value
        return payload


def _resolve_integration_route(
    integration_plan: IntegrationPlan | None,
    *,
    operator: str,
    phase: ExecutionPhase,
    integration_module: str | None,
    resolution: OperatorResolution,
    enforce: bool,
) -> tuple[str | None, str | None]:
    if integration_plan is None:
        if enforce:
            raise PlanBindingError(
                "enforce_integration_plan=True requires an IntegrationPlan"
            )
        return integration_module, None
    module = (
        integration_module.strip().lower() or None
        if integration_module is not None
        else _INTEGRATION_MODULE_BY_OP.get(operator.strip().lower())
    )
    if module is None:
        if enforce:
            raise PlanBindingError(
                f"enforce_integration_plan=True cannot verify unmapped operator "
                f"{operator!r}: specify integration_module explicitly"
            )
        return None, None
    target = _TARGET_BY_PHASE[phase]
    impl = integration_plan.implementation_for(module, target)
    if enforce:
        props = resolution.descriptor.determinism_or_alignment_properties
        raw_family = props.get("implementation_family")
        raw_selection = props.get("selection")
        family_impl: Implementation | None = None
        if raw_family is not None:
            if not isinstance(raw_family, str) or not raw_family.strip():
                raise PlanBindingError(
                    f"integration plan requires {impl.value!r} for {module}/{target}, "
                    f"but selected backend {resolution.descriptor.backend_id!r} has invalid "
                    f"implementation_family {raw_family!r}"
                )
            try:
                family_impl = Implementation(raw_family.strip().lower())
            except ValueError as exc:
                raise PlanBindingError(
                    f"integration plan requires {impl.value!r} for {module}/{target}, "
                    f"but selected backend {resolution.descriptor.backend_id!r} has unknown "
                    f"implementation_family {raw_family!r}"
                ) from exc
        selection_impl: Implementation | None = None
        if isinstance(raw_selection, str) and raw_selection.strip().lower() == "runtime_native":
            selection_impl = Implementation.PRODUCTION
        if (
            family_impl is not None
            and selection_impl is not None
            and family_impl is not selection_impl
        ):
            raise PlanBindingError(
                f"integration plan requires {impl.value!r} for {module}/{target}, "
                f"but selected backend {resolution.descriptor.backend_id!r} has conflicting "
                f"implementation provenance (implementation_family={family_impl.value!r}, "
                f"selection={raw_selection!r})"
            )
        observed_impl = family_impl or selection_impl
        if observed_impl is None:
            raise PlanBindingError(
                f"integration plan requires {impl.value!r} for {module}/{target}, "
                f"but selected backend {resolution.descriptor.backend_id!r} omits "
                f"implementation provenance (cannot verify implementation family)"
            )
        if observed_impl is not impl:
            raise PlanBindingError(
                f"integration plan requires {impl.value!r} for {module}/{target}, "
                f"but selected backend {resolution.descriptor.backend_id!r} has "
                f"implementation family {observed_impl.value!r}"
            )
    return module, impl.value


class ExecutionPlanBinder:
    """Binds operator call sites to cached, validated selections with fail-closed execution."""

    def __init__(
        self,
        selector: OperatorSelector,
        *,
        cache: SelectionCache | None = None,
        strict_buckets: bool | None = None,
        integration_plan: IntegrationPlan | None = None,
        enforce_integration_plan: bool = False,
        max_execution_records: int = 2048,
    ) -> None:
        if not isinstance(selector, OperatorSelector):
            raise TypeError("selector must be an OperatorSelector")
        if strict_buckets is not None and not isinstance(strict_buckets, bool):
            raise ValueError("strict_buckets must be a boolean or None")
        if cache is not None:
            if not isinstance(cache, SelectionCache):
                raise TypeError("cache must be a SelectionCache or None")
            if strict_buckets is True and not cache.strict_buckets:
                raise ValueError(
                    "strict_buckets=True conflicts with the supplied non-strict cache"
                )
            if strict_buckets is False and cache.strict_buckets:
                raise ValueError(
                    "strict_buckets=False conflicts with the supplied strict cache"
                )
            resolved_cache = cache
        else:
            resolved_cache = SelectionCache(
                strict_buckets=True if strict_buckets is None else strict_buckets
            )
        if integration_plan is not None and not isinstance(integration_plan, IntegrationPlan):
            raise TypeError("integration_plan must be an IntegrationPlan or None")
        self.selector = selector
        self.cache = resolved_cache
        self.integration_plan = integration_plan
        self.enforce_integration_plan = enforce_integration_plan
        self._lock = threading.RLock()
        self._bindings: dict[tuple[str, str], BoundOperatorCall] = {}
        self._audit_sink = _ExecutionAuditSink(max_records=max_execution_records)

    def _instantiate_verified_executor(
        self,
        resolution: OperatorResolution,
        policy: SelectionPolicy,
        factory_kwargs: Mapping[str, Any] | None,
    ) -> tuple[Callable[..., Any], OperatorInstanceProvenance]:
        session = self.selector.catalog.session(policy.resolution_policy)
        instance = session.instantiate(resolution, factory_kwargs=factory_kwargs)
        provenance = session.instance_provenance(resolution, instance)
        if provenance.backend_id != resolution.descriptor.backend_id:
            raise PlanBindingError(
                f"instantiated provenance backend {provenance.backend_id!r} != "
                f"resolved backend {resolution.descriptor.backend_id!r}"
            )
        if not callable(instance):
            raise PlanBindingError(
                f"instantiated backend {resolution.descriptor.backend_id!r} is not callable"
            )
        return _VerifiedInstanceExecutor(instance, provenance), provenance

    def _build_bound_call(
        self,
        *,
        site_id: str,
        cache_key: SelectionCacheKey,
        workload: OperatorWorkloadKey,
        requirements: OperatorRequirements,
        policy: SelectionPolicy,
        candidate_backends: Sequence[str] | None = None,
        executor: Callable[..., Any] | None = None,
        executor_factory: Callable[[CacheLookupResult], Callable[..., Any]] | None = None,
        verifier: Callable[[Any], str | None] | None = None,
        factory_kwargs: Mapping[str, Any] | None = None,
        validated_buckets: Sequence[ShapeBucketSpec] | None = None,
        integration_module: str | None = None,
        capabilities: Any = None,
    ) -> BoundOperatorCall:
        norm_site = _require_nonempty_str(site_id, "site_id")
        if executor is not None and executor_factory is not None:
            raise ValueError("provide at most one of executor or executor_factory")

        lookup = self.cache.get_or_select(
            cache_key,
            self.selector,
            workload=workload,
            requirements=requirements,
            policy=policy,
            candidate_backends=candidate_backends,
            site_id=norm_site,
            validated_buckets=validated_buckets,
            capabilities=capabilities,
        )
        decision = lookup.decision
        resolved_module, resolved_impl = _resolve_integration_route(
            self.integration_plan,
            operator=cache_key.operator,
            phase=cache_key.phase,
            integration_module=integration_module,
            resolution=decision.resolution,
            enforce=self.enforce_integration_plan,
        )

        provenance: OperatorInstanceProvenance | None = None
        if executor is not None:
            bound_executor = executor
        elif executor_factory is not None:
            bound_executor = executor_factory(lookup)
        else:
            bound_executor, provenance = self._instantiate_verified_executor(
                decision.resolution, policy, factory_kwargs
            )

        return BoundOperatorCall(
            site_id=norm_site,
            cache_key=lookup.cache_key,
            lookup_result=lookup,
            bound_implementation=decision.selected_backend_id,
            executor=bound_executor,
            verifier=verifier,
            integration_module=resolved_module,
            integration_implementation=resolved_impl,
            instance_provenance=provenance,
            _audit_sink=self._audit_sink,
        )

    def bind_site(
        self,
        *,
        site_id: str,
        cache_key: SelectionCacheKey,
        workload: OperatorWorkloadKey,
        requirements: OperatorRequirements,
        policy: SelectionPolicy,
        candidate_backends: Sequence[str] | None = None,
        executor: Callable[..., Any] | None = None,
        executor_factory: Callable[[CacheLookupResult], Callable[..., Any]] | None = None,
        verifier: Callable[[Any], str | None] | None = None,
        factory_kwargs: Mapping[str, Any] | None = None,
        validated_buckets: Sequence[ShapeBucketSpec] | None = None,
        integration_module: str | None = None,
        capabilities: Any = None,
    ) -> BoundOperatorCall:
        """Resolve, cache, and bind one operator call site to an immutable BoundOperatorCall."""
        bound = self._build_bound_call(
            site_id=site_id,
            cache_key=cache_key,
            workload=workload,
            requirements=requirements,
            policy=policy,
            candidate_backends=candidate_backends,
            executor=executor,
            executor_factory=executor_factory,
            verifier=verifier,
            factory_kwargs=factory_kwargs,
            validated_buckets=validated_buckets,
            integration_module=integration_module,
            capabilities=capabilities,
        )
        with self._lock:
            self._bindings[(bound.site_id, bound.cache_key.bucket_id)] = bound
        return bound

    def bind_buckets(
        self,
        *,
        site_id: str,
        buckets: Iterable[ShapeBucketSpec],
        base_cache_key: SelectionCacheKey,
        base_workload: OperatorWorkloadKey,
        requirements: OperatorRequirements,
        policy: SelectionPolicy,
        candidate_backends: Sequence[str] | None = None,
        executor: Callable[..., Any] | None = None,
        executor_factory: Callable[[ShapeBucketSpec, CacheLookupResult], Callable[..., Any]]
        | None = None,
        verifier: Callable[[Any], str | None] | None = None,
        factory_kwargs: Mapping[str, Any] | None = None,
        integration_module: str | None = None,
        capabilities: Any = None,
    ) -> dict[str, BoundOperatorCall]:
        """Validate every declared bucket shape individually and atomically bind the site."""
        norm_site = _require_nonempty_str(site_id, "site_id")
        if executor is not None and executor_factory is not None:
            raise ValueError("provide at most one of executor or executor_factory")
        bucket_list = tuple(buckets)
        if not bucket_list:
            raise UnsupportedBucketError("buckets must not be empty")

        validated_specs = [
            validate_bucket(
                spec.shape, bucket_list, bucket_id=spec.bucket_id,
                operator=base_workload.semantic_op, phase=base_workload.phase,
                dtype=base_workload.dtype, layout=base_workload.layout,
            )
            for spec in bucket_list
        ]
        staged: dict[str, BoundOperatorCall] = {}
        for spec in sorted(validated_specs, key=lambda item: item.bucket_id):
            staged[spec.bucket_id] = self._build_bound_call(
                site_id=norm_site,
                cache_key=replace(base_cache_key, shape=spec.shape, bucket_id=spec.bucket_id),
                workload=replace(base_workload, shape=spec.shape),
                requirements=requirements,
                policy=policy,
                candidate_backends=candidate_backends,
                executor=executor,
                executor_factory=(
                    (lambda lookup, _s=spec: executor_factory(_s, lookup))
                    if executor_factory is not None
                    else None
                ),
                verifier=verifier,
                factory_kwargs=factory_kwargs,
                validated_buckets=bucket_list,
                integration_module=integration_module,
                capabilities=capabilities,
            )
        with self._lock:
            for bid, bound in staged.items():
                self._bindings[(norm_site, bid)] = bound
        return staged

    def get_binding(self, site_id: str, *, bucket_id: str | None = None) -> BoundOperatorCall:
        """Retrieve a bound operator call; fails closed when missing or ambiguous."""
        norm_site = _require_nonempty_str(site_id, "site_id")
        with self._lock:
            if bucket_id is not None:
                norm_bid = _require_nonempty_str(bucket_id, "bucket_id")
                bound = self._bindings.get((norm_site, norm_bid))
                if bound is None:
                    raise PlanBindingError(
                        f"no bound operator call for site {norm_site!r}, bucket {norm_bid!r}"
                    )
                return bound
            matches = [c for (s, _), c in sorted(self._bindings.items()) if s == norm_site]
        if not matches:
            raise PlanBindingError(f"no bound operator call for site {norm_site!r}")
        if len(matches) > 1:
            ids = ", ".join(c.cache_key.bucket_id for c in matches)
            raise PlanBindingError(
                f"site {norm_site!r} has multiple bound buckets ({ids}); specify bucket_id"
            )
        return matches[0]

    def bindings(self) -> tuple[BoundOperatorCall, ...]:
        with self._lock:
            return tuple(c for _, c in sorted(self._bindings.items()))

    def execution_records(self, *, site_id: str | None = None) -> list[dict[str, Any]]:
        return [r.to_dict() for r in self._audit_sink.snapshot(site_id=site_id)]

    def to_dict(self) -> dict[str, Any]:
        """Export a complete, deterministic, JSON-serializable execution plan summary."""
        core = {
            "schema_version": EXECUTION_PLAN_SUMMARY_SCHEMA_VERSION,
            "integration_plan": (
                self.integration_plan.to_dict() if self.integration_plan is not None else None
            ),
            "bindings": [c.to_dict() for c in self.bindings()],
        }
        return {
            **core,
            "plan_digest": canonical_fingerprint(core),
            "cache_stats": self.cache.stats(),
            "execution_records": self.execution_records(),
        }


__all__ = [
    "BINDING_EXECUTION_RECORD_SCHEMA_VERSION",
    "BindingExecutionRecord",
    "BoundExecutionResult",
    "BoundOperatorCall",
    "EXECUTION_PLAN_SUMMARY_SCHEMA_VERSION",
    "ExecutionObservation",
    "ExecutionPlanBinder",
    "PlanBindingError",
    "PlanBindingMismatchError",
]
