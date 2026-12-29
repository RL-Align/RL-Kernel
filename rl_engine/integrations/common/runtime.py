# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Fail-closed operator routing shared by framework integrations."""

from __future__ import annotations

import atexit
import json
import os
from collections import Counter, defaultdict
from collections.abc import Callable, Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass, field
from itertools import count
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import RLock
from typing import Any
from uuid import uuid4
from weakref import WeakValueDictionary

import torch

from rl_engine.integrations.common.layout import recorded_layout
from rl_engine.integrations.common.readiness import deterministic_projection_verified
from rl_engine.runtime.groups import MODEL_GROUPS, OperatorGroup
from rl_engine.runtime.plan import Implementation, IntegrationPlan
from rl_engine.runtime.provenance.dispatch import (
    SettledProvenance,
    fallback_reasons,
    read_evidence,
    resolve_backend_evidence,
    resolve_observed_phase,
)

_MODULE_GROUPS = {
    "attention": (OperatorGroup.G3, "attention_core"),
    "ffn": (OperatorGroup.G2, "ffn"),
    "logp": (OperatorGroup.G4, "selected_logp"),
}
_GROUP_MODULES = {route: module for module, route in _MODULE_GROUPS.items()}
_TP_ONLY_COLLECTIVES = {"o_proj_collective", "logp_collective"}
_REQUIRED_SUBPATHS = {
    OperatorGroup.G1: ("rmsnorm", "rope"),
    OperatorGroup.G2: ("qkv_proj", "o_proj", "ffn"),
    OperatorGroup.G3: ("attention_core",),
    OperatorGroup.G4: ("lm_head", "selected_logp"),
}


def _local_collective(subpath: str, tp_world: int, cp_world: int) -> bool:
    # A TP-only projection can be local while FFN/attention still communicate over CP.
    return tp_world == 1 and (cp_world == 1 or (cp_world > 1 and subpath in _TP_ONLY_COLLECTIVES))


class UnsupportedGroupPath(RuntimeError):
    """An unsupported route detected before side effects or with a reusable result."""


def _resolve_group_preflight(
    reason: str | None, process_group: Any, share_reason: bool
) -> str | None:
    backend_config = torch.distributed.get_backend_config(process_group)
    devices = [entry.split(":", 1)[0] for entry in backend_config.split(",")]
    device = "cpu" if "cpu" in devices else devices[0]
    if device != "cpu" and torch.cuda.is_initialized() and torch.cuda.is_current_stream_capturing():
        return reason
    rejected = torch.tensor(reason is not None, dtype=torch.int32, device=device)
    torch.distributed.all_reduce(rejected, op=torch.distributed.ReduceOp.MAX, group=process_group)
    if not rejected.item():
        return None
    if share_reason:
        reasons: list[str | None] = [None] * torch.distributed.get_world_size(process_group)
        torch.distributed.all_gather_object(reasons, reason, group=process_group)
        return next(item for item in reasons if item is not None)
    return reason or "another TP rank rejected the operator contract"


@torch._dynamo.assume_constant_result
def _compile_group_preflight(
    reason: str | None, group_name: str | None, share_reason: bool
) -> str | None:
    from torch.distributed.distributed_c10d import _resolve_process_group

    group = None if group_name is None else _resolve_process_group(group_name)
    return _resolve_group_preflight(reason, group, share_reason)


def resolve_group_preflight(
    reason: str | None, process_group: Any, world_size: int, *, share_reason: bool = True
) -> str | None:
    """Agree on a rejection before any operator collective or RNG draw."""
    if world_size <= 1:
        return reason
    if torch._dynamo.is_compiling():
        # Dynamo represents ProcessGroup arguments as fake objects. Resolve
        # the real group by name while tracing, with no collective in the graph.
        group_name = None if process_group is None else process_group.group_name
        return _compile_group_preflight(reason, group_name, share_reason)
    return _resolve_group_preflight(reason, process_group, share_reason)


def agree_group_preflight(
    reason: str | None, process_group: Any, world_size: int, *, share_reason: bool = False
) -> None:
    reason = resolve_group_preflight(reason, process_group, world_size, share_reason=share_reason)
    if reason is not None:
        raise UnsupportedGroupPath(reason)


_COMPILED_INTEGRATIONS: WeakValueDictionary[str, FrameworkOperatorIntegration] = (
    WeakValueDictionary()
)
_COMPILED_INTEGRATION_IDS = count()


@torch.library.custom_op("rl_kernel::compiled_execution", mutates_args={"token"})
def _compiled_execution(
    token: torch.Tensor,
    dependency: torch.Tensor | None,
    integration_id: str,
    route: str,
    subpath: str,
    backend: str,
    tp_world: int,
    cp_world: int,
    phase: str,
) -> None:
    # The token keeps the callback in the graph. The result dependency orders it after the op.
    integration = _COMPILED_INTEGRATIONS[integration_id]
    if tp_world:
        integration.record_collective_execution(
            subpath, tp_world=tp_world, cp_world=cp_world, backend=backend
        )
    else:
        integration.record_group_execution(
            OperatorGroup(route), subpath, backend, provenance={"phase": phase} if phase else {}
        )
    token.fill_(0)


@_compiled_execution.register_fake
def _compiled_execution_fake(
    token, dependency, integration_id, route, subpath, backend, tp, cp, phase
):
    return None


@torch.library.custom_op("rl_kernel::compiled_fallback", mutates_args={"token"})
def _compiled_fallback(
    token: torch.Tensor,
    dependency: torch.Tensor | None,
    integration_id: str,
    route: str,
    subpath: str,
    reason: str,
    coupled_collective: str,
    error: str,
) -> None:
    integration = _COMPILED_INTEGRATIONS[integration_id]
    if error:
        if route:
            integration._record_group_rejection(OperatorGroup(route), subpath, reason)
        else:
            integration.record_fallback(subpath, f"operator provenance selected {reason}")
        raise RuntimeError(error)
    integration._record_group_fallback(OperatorGroup(route), subpath, reason, coupled_collective)
    token.fill_(0)


@_compiled_fallback.register_fake
def _compiled_fallback_fake(
    token, dependency, integration_id, route, subpath, reason, coupled_collective, error
):
    if error and route and dependency is None:
        integration = _COMPILED_INTEGRATIONS[integration_id]
        integration._record_group_rejection(
            OperatorGroup(route), subpath, reason, allow_while_compiling=True
        )
        raise RuntimeError(error)
    return None


def _output_dependency(result: Any) -> torch.Tensor | None:
    first = result[0] if isinstance(result, (tuple, list)) and result else result
    return first if isinstance(first, torch.Tensor) else None


@dataclass(frozen=True)
class GroupExecution:
    """Host-side evidence for one route, also replayable after graph capture."""

    group: OperatorGroup
    subpath: str
    backend: str
    call_count: int
    fallback_reason: str | None = None
    provenance: Mapping[str, Any] = field(default_factory=dict)
    topology: dict[str, int] = field(default_factory=dict)


@dataclass
class _SubpathReadback:
    installed_hooks: set[str] = field(default_factory=set)
    actual_backend: str = "unobserved"
    call_count: int = 0
    fallback_reason: str | None = None
    topology: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "installed_hooks": sorted(self.installed_hooks),
            "actual_backend": self.actual_backend,
            "call_count": self.call_count,
            "fallback": self.fallback_reason is not None,
            "fallback_reason": self.fallback_reason,
            **self.topology,
        }


@dataclass(frozen=True)
class OperatorReadback:
    framework: str
    target: str
    module: str
    case_id: str
    implementation: str
    backend_id: str
    call_count: int
    execution_mode: str = "eager"
    provenance: Mapping[str, Any] = field(default_factory=dict)
    observed_backend: str | None = None

    def to_dict(self) -> dict[str, Any]:
        payload = self.__dict__.copy()
        payload["provenance"] = dict(self.provenance)
        return payload


class FrameworkOperatorIntegration:
    """Route framework calls without importing or modifying framework packages."""

    def __init__(
        self,
        *,
        framework: str,
        target: str,
        plan: IntegrationPlan,
        rl_kernel_operators: Mapping[str, Callable[..., Any]],
        defer_persist: bool = False,
    ) -> None:
        self.framework = framework
        self.target = target
        self.plan = plan
        self._rl_kernel_operators = dict(rl_kernel_operators)
        self._counts: Counter[str] = Counter()
        self._profile_counts: Counter[str] = Counter()
        self._readbacks: dict[str, OperatorReadback] = {}
        self._observed_backends: dict[str, dict[tuple[str, str | None], None]] = defaultdict(dict)
        self._ambiguous_modules: set[str] = set()
        self._installed_hooks: dict[str, str] = {}
        self._subpaths: dict[OperatorGroup, dict[str, _SubpathReadback]] = {}
        self.group_execution_filter: Callable[[GroupExecution], bool] | None = None
        self._deviated_from_preset = False
        self._fallbacks: list[dict[str, str]] = []
        self._observed_fallbacks: dict[tuple[str, str | None], None] = {}
        self._reported_routes: set[str] = set()
        self._persisted_route_fingerprints: dict[str, tuple[Any, ...]] = {}
        self._lock = RLock()
        self._readback_id = uuid4().hex
        self._defer_persist = defer_persist
        self._persistence_pid: int | None = None
        self._disarmed = False
        # Dynamo can generalize integer attributes across traces of different integrations.
        self._compiled_id = str(next(_COMPILED_INTEGRATION_IDS))
        self._compiled_token = torch.zeros((), dtype=torch.int64, device="cpu")
        _COMPILED_INTEGRATIONS[self._compiled_id] = self
        if not defer_persist and os.getenv("RL_KERNEL_READBACK_DIR", "").strip():
            atexit.register(self._persist_readback)

    def activate_persistence(self) -> None:
        """Enable deferred readback in the calling process and publish the current record."""
        pid = os.getpid()
        with self._lock:
            if self._disarmed or not self._defer_persist or self._persistence_pid == pid:
                return
            self._persistence_pid = pid
        try:
            atexit.register(self._persist_readback)
            self._persist_readback()
        except BaseException:
            atexit.unregister(self._persist_readback)
            with self._lock:
                self._persistence_pid = None
            raise

    def disarm(self) -> None:
        self._disarmed = True
        atexit.unregister(self._persist_readback)

    @property
    def fail_on_fallback(self) -> bool:
        return self.plan.group_plan is None or self.plan.group_plan.fail_on_fallback

    def _subpath(self, group: OperatorGroup, subpath: str) -> _SubpathReadback:
        return self._subpaths.setdefault(group, {}).setdefault(subpath, _SubpathReadback())

    def record_group_hook(self, group: OperatorGroup, subpath: str, hook_id: str) -> None:
        if not self.plan.uses_group_routing:
            return
        with self._lock:
            self._subpath(group, subpath).installed_hooks.add(hook_id)
        self._persist_readback()

    def record_group_execution(
        self,
        group: OperatorGroup,
        subpath: str,
        backend: str,
        *,
        fallback_reason: str | None = None,
        executed: bool = True,
        call_count: int = 1,
        execution_mode: str = "eager",
        provenance: Mapping[str, Any] | None = None,
        allow_while_compiling: bool = False,
        dependency: torch.Tensor | None = None,
    ) -> None:
        if not self.plan.uses_group_routing:
            return
        if not allow_while_compiling and torch._dynamo.is_compiling():
            if executed and fallback_reason is None:
                # The host callback observes the execution context, not the trace context.
                _compiled_execution(
                    self._compiled_token,
                    dependency,
                    self._compiled_id,
                    group.value,
                    subpath,
                    backend,
                    0,
                    0,
                    resolve_observed_phase(self.target, provenance) or "",
                )
            return
        event = GroupExecution(
            group,
            subpath,
            backend,
            call_count if executed else 0,
            fallback_reason,
            provenance or {},
        )
        self.publish_group_execution(event, execution_mode=execution_mode)

    def publish_group_execution(self, event: GroupExecution, *, execution_mode: str) -> None:
        """Commit group and manifest evidence together, outside Dynamo tracing."""
        if self.group_execution_filter is not None and not self.group_execution_filter(event):
            return
        group, subpath, backend = event.group, event.subpath, event.backend
        module = _GROUP_MODULES.get((group, subpath))
        with self._lock:
            evidence = self._subpath(group, subpath)
            if (
                module is not None
                and event.fallback_reason is None
                and self._count_repeat(module, event.provenance, execution_mode, event.call_count)
            ):
                evidence.call_count += event.call_count
                return
            changed = evidence.call_count == 0
            if event.topology and not evidence.call_count:
                changed = evidence.topology != event.topology
                evidence.actual_backend = "none"
                evidence.topology = event.topology
            if event.call_count:
                evidence.call_count += event.call_count
                if ".production." not in evidence.actual_backend or event.fallback_reason:
                    changed |= evidence.actual_backend != backend
                    evidence.actual_backend = backend
                if module is not None:
                    operator = self._rl_kernel_operators.get(module)
                    declared = getattr(operator, "backend_id", None)
                    changed |= self._update_operator_readback(
                        module,
                        self.plan.implementation_for(module, self.target),
                        declared if isinstance(declared, str) and declared.strip() else backend,
                        backend,
                        execution_mode,
                        event.provenance,
                        event.call_count,
                    )
            if event.fallback_reason is not None:
                changed |= evidence.fallback_reason != event.fallback_reason
                evidence.fallback_reason = event.fallback_reason
                self._deviated_from_preset |= bool(event.call_count) and not self.fail_on_fallback
                key = (module or f"{group.value}.{subpath}", event.fallback_reason)
                changed |= key not in self._observed_fallbacks
                self._observed_fallbacks[key] = None
        if changed:
            self._persist_readback()

    def record_collective_execution(
        self,
        subpath: str,
        *,
        tp_world: int,
        cp_world: int,
        backend: str,
        dependency: torch.Tensor | None = None,
    ) -> None:
        if not self.plan.uses_group_routing or not self.plan.group_enabled(OperatorGroup.G5):
            return
        if torch._dynamo.is_compiling():
            _compiled_execution(
                self._compiled_token,
                dependency,
                self._compiled_id,
                OperatorGroup.G5.value,
                subpath,
                backend,
                tp_world,
                cp_world,
                "",
            )
            return
        if _local_collective(subpath, tp_world, cp_world):
            self.publish_group_execution(
                GroupExecution(
                    OperatorGroup.G5,
                    subpath,
                    "none",
                    0,
                    topology={"tp_world": tp_world, "cp_world": cp_world},
                ),
                execution_mode="eager",
            )
        elif backend != "none":
            self.record_group_execution(OperatorGroup.G5, subpath, backend)

    def execute_group(
        self,
        group: OperatorGroup,
        subpath: str,
        operator: Callable[[], Any],
        native: Callable[[], Any] | None,
        *,
        backend: str,
        coupled_collective: str | None = None,
        provenance_source: Callable[..., Any] | None = None,
        profile_only: bool = False,
    ) -> Any:
        if not self.plan.group_enabled(group):
            if native is None:
                raise RuntimeError(
                    f"{self.framework} {group.value}.{subpath} has no native callback"
                )
            return native()
        try:
            result = operator()
        except UnsupportedGroupPath as exc:
            if profile_only and not self.fail_on_fallback and native is not None:
                return native()
            # Dynamo 2.10 cannot trace str(Exception) under fullgraph.
            reason = (
                exc.args[0] if exc.args and isinstance(exc.args[0], str) else "UnsupportedGroupPath"
            )
            return self._fallback_group(group, subpath, native, reason, coupled_collective)
        compiling = torch._dynamo.is_compiling()
        provenance = _execution_provenance(
            selected=provenance_source or operator,
            args=(),
            kwargs={},
            result=result,
            infer_platform=not compiling,
        )
        if profile_only or read_evidence(_contains_profile_only, provenance):
            return result
        self._record_group_result(
            group, subpath, backend, provenance, coupled_collective, result=result
        )
        return result

    def _record_group_result(
        self,
        group: OperatorGroup,
        subpath: str,
        backend: str | None,
        provenance: Mapping[str, Any],
        coupled_collective: str | None,
        *,
        result: Any = None,
        execution_mode: str = "eager",
        call_count: int = 1,
    ) -> None:
        # Retain explicit production IDs even when the manifest resolver would
        # otherwise treat them as placeholders.
        observed, ambiguous = read_evidence(
            resolve_backend_evidence, provenance, None, None, subpath
        )
        actual = observed or (backend.strip() if isinstance(backend, str) else "")
        reasons = read_evidence(fallback_reasons, provenance)
        if ambiguous:
            reason = "operator reported conflicting backend evidence"
        elif reasons or ".production." in actual or actual.startswith("native."):
            reason = (
                reasons[0]
                if reasons and reasons[0]
                else f"operator reported fallback to {observed or 'native'}"
            )
        elif (
            not actual
            or actual.endswith(".unidentified")
            or actual in ("none", "unobserved", "unidentified", "unknown")
        ):
            raise RuntimeError(f"{group.value}.{subpath} has no backend ID for readback")
        elif not actual.startswith("rlkernel."):
            raise RuntimeError(f"{group.value}.{subpath} unexpected backend {actual}")
        else:
            self.record_group_execution(
                group,
                subpath,
                actual,
                dependency=_output_dependency(result),
                provenance=provenance,
                execution_mode=execution_mode,
                call_count=call_count,
            )
            return
        # A completed operator cannot be retried safely, even in relaxed mode.
        self._fallback_group(group, subpath, None, reason, coupled_collective, result=result)

    def _fallback_group(
        self,
        group: OperatorGroup,
        subpath: str,
        native: Callable[[], Any] | None,
        reason: str,
        coupled_collective: str | None,
        *,
        result: Any = None,
    ) -> Any:
        reason = reason or "UnsupportedGroupPath"
        if self.fail_on_fallback or native is None:
            guard = "strict route" if self.fail_on_fallback else "missing native callback"
            error = f"{self.framework} {group.value}.{subpath} {guard}: {reason}"
            if torch._dynamo.is_compiling():
                self._compiled_fallback(
                    group.value, subpath, reason, error=error, dependency=_output_dependency(result)
                )
                return result
            self._record_group_rejection(group, subpath, reason)
            raise RuntimeError(error)
        result = native()
        if torch._dynamo.is_compiling():
            self._compiled_fallback(
                group.value,
                subpath,
                reason,
                coupled_collective,
                dependency=_output_dependency(result),
            )
        else:
            self._record_group_fallback(group, subpath, reason, coupled_collective)
        return result

    def _compiled_fallback(
        self,
        route: str,
        subpath: str,
        reason: str,
        coupled_collective: str | None = None,
        *,
        error: str = "",
        dependency: torch.Tensor | None = None,
    ) -> None:
        # An input mutation keeps the callback in the full graph even when
        # the caller discards the operator result. The dependency orders it
        # after the native tensor computation without a device synchronization.
        _compiled_fallback(
            self._compiled_token,
            dependency,
            self._compiled_id,
            route,
            subpath,
            reason,
            coupled_collective or "",
            error,
        )

    def _record_group_rejection(
        self,
        group: OperatorGroup,
        subpath: str,
        reason: str,
        *,
        allow_while_compiling: bool = False,
    ) -> None:
        self.record_group_execution(
            group,
            subpath,
            f"{self.framework}.production.{subpath}",
            fallback_reason=reason,
            executed=False,
            allow_while_compiling=allow_while_compiling,
        )

    def _record_group_fallback(
        self, group: OperatorGroup, subpath: str, reason: str, coupled_collective: str | None
    ) -> None:
        self.record_group_execution(
            group, subpath, f"{self.framework}.production.{subpath}", fallback_reason=reason
        )
        if coupled_collective and self.plan.group_enabled(OperatorGroup.G5):
            self.record_group_execution(
                OperatorGroup.G5,
                coupled_collective,
                f"{self.framework}.production.{coupled_collective}",
                fallback_reason=f"{group.value}.{subpath}: {reason}",
            )

    def install_operator(self, module: str, operator: Callable[..., Any]) -> None:
        normalized = module.strip().lower()
        if normalized not in self.plan.cases:
            raise ValueError(f"unknown integration module {module!r}")
        if not callable(operator):
            raise TypeError("operator must be callable")
        with self._lock:
            self._rl_kernel_operators[normalized] = operator

    def record_installed_hook(
        self,
        module: str,
        hook_id: str,
        *,
        on_rollback: Callable[[Callable[[], None]], None] | None = None,
    ) -> None:
        """Record one installed hook and persist the readback when configured.

        ``on_rollback`` lets a transaction updating an already-published
        integration (or inside a nested savepoint) restore the previous hook and
        readback if a later step in the transaction fails.
        """
        normalized = module.strip().lower()
        if normalized not in self.plan.cases:
            raise ValueError(f"unknown integration module {module!r}")
        if not isinstance(hook_id, str) or not hook_id.strip():
            raise ValueError("hook_id must be a non-empty string")
        with self._lock:
            previous = self._installed_hooks.get(normalized)
            current = hook_id.strip()
            if previous == current:
                return

            # Publish the module and its group evidence in one readback. A
            # failed install must restore both, including a newly created path.
            group, subpath = _MODULE_GROUPS[normalized]
            paths = self._subpaths.get(group, {})
            previous_path = paths.get(subpath)
            had_hook = previous_path is not None and current in previous_path.installed_hooks

            def restore() -> None:
                if self.plan.uses_group_routing and not had_hook:
                    evidence = self._subpaths[group][subpath]
                    evidence.installed_hooks.discard(current)
                    if previous_path is None and evidence == _SubpathReadback():
                        del self._subpaths[group][subpath]
                if previous is None:
                    self._installed_hooks.pop(normalized, None)
                else:
                    self._installed_hooks[normalized] = previous

            def rollback() -> None:
                with self._lock:
                    restore()
                    self._persist_readback()

            self._installed_hooks[normalized] = current
            if self.plan.uses_group_routing:
                self._subpath(group, subpath).installed_hooks.add(current)
            try:
                self._persist_readback()
            except BaseException:
                # The readback never saw this record; keep memory consistent.
                restore()
                raise
            if on_rollback is not None:
                on_rollback(rollback)

    def record_fallback(self, module: str, reason: str) -> None:
        normalized = module.strip().lower()
        if normalized not in self.plan.cases:
            raise ValueError(f"unknown integration module {module!r}")
        with self._lock:
            added = self._add_fallback(normalized, str(reason))
        if added:
            self._persist_readback()

    def _add_fallback(self, module: str, reason: str) -> bool:
        entry = {"module": module, "reason": reason}
        if entry in self._fallbacks:
            return False
        self._fallbacks.append(entry)
        return True

    def execute(
        self,
        module: str,
        native: Callable[..., Any] | None,
        *args: Any,
        profile_only: bool = False,
        **kwargs: Any,
    ) -> Any:
        normalized = module.strip().lower()
        if self.plan.uses_group_routing:
            operator = self._rl_kernel_operators.get(normalized)
            group, subpath = _MODULE_GROUPS[normalized]

            def run_operator() -> Any:
                if operator is None:
                    raise RuntimeError(
                        f"{self.framework} {group.value}.{subpath} has no installed operator"
                    )
                return operator(*args, **kwargs)

            result = self.execute_group(
                group,
                subpath,
                run_operator,
                None if native is None else lambda: native(*args, **kwargs),
                backend=getattr(operator, "backend_id", ""),
                coupled_collective="ffn_collective" if normalized == "ffn" else None,
                provenance_source=operator,
                profile_only=profile_only,
            )
            if profile_only and not torch._dynamo.is_compiling():
                self.record_profile_call(normalized)
            return result
        if not callable(native):
            raise TypeError("native operator must be callable")
        implementation = self.plan.implementation_for(normalized, self.target)
        selected: Callable[..., Any]
        if implementation is Implementation.PRODUCTION:
            selected = native
        else:
            rl_kernel_operator = self._rl_kernel_operators.get(normalized)
            if rl_kernel_operator is None:
                raise RuntimeError(
                    f"{self.framework} {normalized} selected RL-Kernel "
                    "but no operator was installed"
                )
            selected = rl_kernel_operator
        result = selected(*args, **kwargs)
        # vLLM's model forward is captured with a Dynamo fullgraph. Readback
        # bookkeeping performs Python locking and JSON I/O, so defer it until
        # the non-compiled execution path while keeping the selected operator
        # inside the captured graph.
        if torch._dynamo.is_compiling():
            if implementation is Implementation.RL_KERNEL:
                provenance = _execution_provenance(
                    selected=selected, args=args, kwargs=kwargs, result=result, infer_platform=False
                )
                if not _contains_profile_only(provenance) and fallback_reasons(provenance):
                    observed, _ = resolve_backend_evidence(provenance, None, None, normalized)
                    actual = observed or "native"
                    self._compiled_fallback(
                        "",
                        normalized,
                        actual,
                        error=f"{self.framework} {normalized} strict RL-Kernel route reported "
                        f"fallback to {actual}",
                        dependency=_output_dependency(result),
                    )
            return result
        raw_provenance = _operator_provenance(selected)
        if profile_only or read_evidence(_contains_profile_only, raw_provenance):
            self.record_profile_call(normalized)
        else:
            self.record_execution(
                normalized,
                selected,
                execution_provenance=_execution_provenance(
                    selected=selected,
                    args=args,
                    kwargs=kwargs,
                    result=result,
                ),
            )
        return result

    def record_profile_call(self, module: str) -> None:
        """Record framework shape/profile work without treating it as execution."""

        normalized = module.strip().lower()
        if normalized not in self.plan.cases:
            raise ValueError(f"unknown integration module {module!r}")
        with self._lock:
            self._profile_counts[normalized] += 1
            first_call = self._profile_counts[normalized] == 1
        if first_call:
            self._persist_readback()

    def record_execution(
        self,
        module: str,
        selected: Callable[..., Any],
        *,
        execution_mode: str = "eager",
        execution_provenance: Mapping[str, Any] | None = None,
        call_count: int = 1,
    ) -> None:
        """Record completed operator calls outside Dynamo tracing."""
        if type(call_count) is not int or call_count < 1:
            raise ValueError("operator execution call_count must be positive")

        normalized = module.strip().lower()
        implementation = self.plan.implementation_for(normalized, self.target)
        if implementation is Implementation.RL_KERNEL and (
            selected is not self._rl_kernel_operators.get(normalized)
        ):
            raise RuntimeError(
                f"{self.framework} {normalized} execution evidence did not use "
                "the installed RL-Kernel operator"
            )
        if execution_mode not in {
            "eager",
            "compiled_cuda_graph",
            "compiled_hip_graph",
            "compiled_npu_op",
        }:
            raise ValueError(f"unknown execution mode {execution_mode!r}")
        backend_id = getattr(selected, "backend_id", None)
        if self.plan.uses_group_routing:
            group, subpath = _MODULE_GROUPS[normalized]
            if not self.plan.group_enabled(group):
                raise RuntimeError(f"{group.value}.{subpath} is disabled")
            provenance = _execution_provenance(selected=selected, args=(), kwargs={}, result=None)
            if execution_provenance is not None:
                # Keep the two sources separate so an override cannot erase fallback evidence.
                supplied = dict(execution_provenance)
                if provenance:
                    supplied["operator_provenance"] = provenance
                provenance = supplied
            if read_evidence(_contains_profile_only, provenance):
                self.record_profile_call(normalized)
                return
            self._record_group_result(
                group,
                subpath,
                backend_id,
                provenance,
                "ffn_collective" if normalized == "ffn" else None,
                execution_mode=execution_mode,
                call_count=call_count,
            )
            return
        if not isinstance(backend_id, str) or not backend_id.strip():
            backend_id = (
                f"{self.framework}.production.{normalized}"
                if implementation is Implementation.PRODUCTION
                else f"rlkernel.{normalized}.unidentified"
            )
        if execution_provenance is None:
            raw_provenance = getattr(selected, "provenance", {})
            provenance = dict(raw_provenance) if isinstance(raw_provenance, Mapping) else {}
        elif isinstance(execution_provenance, SettledProvenance):
            provenance = execution_provenance
        else:
            provenance = dict(execution_provenance)
        observed_backend, ambiguous = read_evidence(
            resolve_backend_evidence, provenance, backend_id, self.framework, normalized
        )
        reasons = read_evidence(fallback_reasons, provenance)
        actual_backend = observed_backend or backend_id
        strict = implementation is Implementation.RL_KERNEL
        should_report = False
        with self._lock:
            if not reasons and self._count_repeat(
                normalized, provenance, execution_mode, call_count
            ):
                return
            route_changed = self._update_operator_readback(
                normalized,
                implementation,
                backend_id,
                observed_backend,
                execution_mode,
                provenance,
                call_count,
            )
            if ambiguous and normalized not in self._ambiguous_modules:
                self._ambiguous_modules.add(normalized)
                route_changed = True
            for reason in reasons:
                if (normalized, reason) not in self._observed_fallbacks:
                    self._observed_fallbacks[normalized, reason] = None
                    route_changed = True
            if strict and reasons:
                # Publish the strict failure in the same snapshot as its evidence.
                reason = f"operator provenance selected {actual_backend}"
                route_changed |= self._add_fallback(normalized, reason)
            if normalized not in self._reported_routes:
                self._reported_routes.add(normalized)
                should_report = _route_report_enabled()
        if route_changed:
            self._persist_readback()
        if should_report:
            print(
                "[RL-Kernel][route] "
                f"framework={self.framework} target={self.target} module={normalized} "
                f"requested={implementation.value} actual={actual_backend} "
                f"fallback={str(bool(reasons)).lower()}",
                flush=True,
            )
        if strict and reasons:
            raise RuntimeError(
                f"{self.framework} {normalized} strict RL-Kernel route reported fallback"
            )

    def _count_repeat(
        self, module: str, provenance: Mapping[str, Any], execution_mode: str, call_count: int
    ) -> bool:
        """Count calls whose settled provenance is the one on record: nothing else can change."""
        last = self._readbacks.get(module)
        if (
            last is None
            or last.provenance is not provenance
            or last.execution_mode != execution_mode
            or not isinstance(provenance, SettledProvenance)
        ):
            return False
        self._counts[module] += call_count
        return True

    def _update_operator_readback(
        self,
        normalized: str,
        implementation: Implementation,
        backend_id: str,
        observed_backend: str | None,
        execution_mode: str,
        provenance: Mapping[str, Any],
        call_count: int,
    ) -> bool:
        """Update Task 9 evidence under the same lock as the group counters."""
        phase = read_evidence(_observed_phase, provenance, self.target)
        # Repeated phase switches add no evidence, but a change in strict
        # readiness must still reach disk even on an already observed route.
        route_fingerprint: tuple[Any, ...] = ()
        if implementation is Implementation.RL_KERNEL:
            route_fingerprint = (
                backend_id,
                execution_mode,
                read_evidence(_runtime_platform, provenance),
                read_evidence(deterministic_projection_verified, provenance),
                read_evidence(_contains_triton, provenance),
            )
        self._counts[normalized] += call_count
        case = self.plan.cases[normalized]
        self._readbacks[normalized] = OperatorReadback(
            framework=self.framework,
            target=self.target,
            module=normalized,
            case_id=case.case_id,
            implementation=implementation.value,
            backend_id=backend_id,
            call_count=self._counts[normalized],
            execution_mode=execution_mode,
            provenance=provenance,
            observed_backend=observed_backend,
        )
        route_changed = self._persisted_route_fingerprints.get(normalized) != route_fingerprint
        self._persisted_route_fingerprints[normalized] = route_fingerprint
        history = self._observed_backends[normalized]
        if observed_backend and (observed_backend, phase) not in history:
            history[observed_backend, phase] = None
            route_changed = True
        return route_changed

    def readback(self) -> dict[str, Any]:
        with self._lock:
            payload: dict[str, Any] = {
                "framework": self.framework,
                "target": self.target,
                "plan": self.plan.to_dict(),
                # Which tree this process actually reduces with. Two sides of one
                # strict run must record the same value; a side that records
                # nothing cannot be shown to share a tree with its counterpart.
                "canonical_layout": recorded_layout(),
                "installed_hooks": dict(self._installed_hooks),
                "fallbacks": list(self._fallbacks),
                "observed_fallbacks": [
                    {"module": module, "reason": reason}
                    for module, reason in self._observed_fallbacks
                ],
                "profile_calls": dict(self._profile_counts),
                "operators": {
                    module: self._live_operator_readback(module, readback)
                    for module, readback in self._readbacks.items()
                },
            }
            if self.plan.group_plan is not None:
                payload["deviated_from_preset"] = self._deviated_from_preset
                payload["groups"] = {
                    group.value: self._group_readback(group)
                    for group in sorted(MODEL_GROUPS[self.plan.group_plan.model_family])
                }
            return payload

    def _group_readback(self, group: OperatorGroup) -> dict[str, Any]:
        enabled = self.plan.group_enabled(group)
        paths = self._subpaths.get(group, {})
        subpaths = {name: evidence.to_dict() for name, evidence in paths.items()}
        calls = sum(path.call_count for path in paths.values())
        fallback = next(
            (path.fallback_reason for path in paths.values() if path.fallback_reason),
            None,
        )
        topology = next((path.topology for path in paths.values() if path.topology), {})
        if calls:
            native_executed = any(".production." in path.actual_backend for path in paths.values())
            backend = (
                f"{self.framework}.production.{group.value.lower()}"
                if native_executed
                else f"rlkernel.{group.value.lower()}"
            )
        else:
            backend = "none" if topology else "unobserved"
        return {
            "enabled": enabled,
            "requested": "rl_kernel" if enabled else "production",
            "installed_hooks": sorted(
                {hook for path in paths.values() for hook in path.installed_hooks}
            ),
            "actual_backend": backend,
            "call_count": calls,
            "fallback": fallback is not None,
            "fallback_reason": fallback,
            "subpaths": subpaths,
            **(topology if backend == "none" else {}),
        }

    def assert_groups_ready(
        self, required_subpaths: Mapping[OperatorGroup, Sequence[str]] | None = None
    ) -> None:
        if self.plan.group_plan is None:
            raise RuntimeError("group readiness requires an active group plan")
        payload = self.readback()
        required = _REQUIRED_SUBPATHS if required_subpaths is None else required_subpaths
        failures = []
        for group in sorted(self.plan.group_plan.enabled_groups):
            aggregate = payload["groups"][group.value]
            paths = aggregate["subpaths"]
            checks = dict.fromkeys(required.get(group, ()))
            if group is OperatorGroup.G5 and required_subpaths is None:
                checks = dict.fromkeys(paths)
            for path, evidence in [("", aggregate)] + [
                (path, paths.get(path, {})) for path in checks
            ]:
                name = f"{group.value}.{path}" if path else group.value
                if not evidence.get("installed_hooks"):
                    failures.append(f"{name} missing hook")
                backend = evidence.get("actual_backend", "unobserved")
                noop = (
                    group is OperatorGroup.G5
                    and backend == "none"
                    and _local_collective(
                        path, evidence.get("tp_world", 0), evidence.get("cp_world", 0)
                    )
                    and not evidence.get("fallback")
                )
                if noop:
                    continue
                if not evidence.get("call_count"):
                    failures.append(f"{name} unobserved")
                elif evidence.get("fallback"):
                    if (
                        self.fail_on_fallback
                        or not evidence.get("fallback_reason")
                        or not payload["deviated_from_preset"]
                        or ".production." not in backend
                    ):
                        failures.append(f"{name} fallback: {evidence.get('fallback_reason')}")
                elif not backend.startswith("rlkernel."):
                    failures.append(f"{name} unexpected backend {backend}")
        if failures:
            raise RuntimeError(
                f"{self.framework} {self.target} group readiness: " + ", ".join(failures)
            )

    def _live_operator_readback(self, module: str, readback: OperatorReadback) -> dict[str, Any]:
        payload = readback.to_dict()
        payload["call_count"] = self._counts[module]
        payload["has_ambiguous_execution"] = module in self._ambiguous_modules
        payload["observed_backends"] = [
            {"backend": backend, "phase": phase}
            for backend, phase in self._observed_backends[module]
        ]
        operator = self._rl_kernel_operators.get(module)
        refresh = getattr(operator, "live_provenance", None)
        if callable(refresh) and isinstance(payload.get("provenance"), Mapping):
            refreshed = refresh(payload["provenance"])
            if isinstance(refreshed, dict):
                payload["provenance"] = refreshed
        return payload

    def assert_strict_ready(self) -> None:
        """Fail unless every selected RL-Kernel route was installed and executed.

        The rules live in :mod:`rl_engine.integrations.common.readiness` so the
        same verdict can be applied to a persisted readback after the process is
        gone; the import is local to keep this module free of a cycle.
        """

        if self.plan.uses_group_routing:
            if not self.fail_on_fallback:
                raise RuntimeError("strict readiness requires strict mode")
            self.assert_groups_ready()
            return

        from rl_engine.integrations.common.readiness import strict_readiness_issues

        issues = strict_readiness_issues(self.readback())
        if issues:
            raise RuntimeError(
                f"{self.framework} {self.target} integration is not strict-ready: "
                + "; ".join(issues)
            )

    def _persist_readback(self) -> None:
        from rl_engine.integrations.common.state import get_active_integration

        if self._defer_persist and self._persistence_pid != os.getpid():
            return
        directory = os.getenv("RL_KERNEL_READBACK_DIR", "").strip()
        if not directory or self._disarmed:
            return
        active = get_active_integration(self.framework)
        if active is not None and active is not self:
            return
        # Serialize snapshots through publication, including reentrant hook rollback.
        with self._lock:
            self._write_readback(Path(directory))

    def _write_readback(self, target: Path) -> None:
        path = target / f"{self.framework}-{self.target}-{self._readback_id}-{os.getpid()}.json"
        payload = json.dumps(self.readback(), indent=2, sort_keys=True)
        missing: list[Path] = []
        parent = target
        while not parent.exists() and parent != parent.parent:
            missing.append(parent)
            parent = parent.parent
        created: list[Path] = []
        try:
            for parent in reversed(missing):
                try:
                    parent.mkdir()
                except FileExistsError:
                    if not parent.is_dir():
                        raise
                else:
                    created.append(parent)
            stream = NamedTemporaryFile(mode="w", encoding="utf-8", dir=target, delete=False)
            temporary = Path(stream.name)
            try:
                with stream:
                    stream.write(payload)
                temporary.replace(path)
            finally:
                temporary.unlink(missing_ok=True)
        except BaseException:
            for parent in reversed(created):
                with suppress(OSError):
                    parent.rmdir()
            raise


def _contains_triton(value: Any) -> bool:
    if isinstance(value, str):
        return "triton" in value.lower()
    if isinstance(value, Mapping):
        for key, item in value.items():
            normalized_key = str(key).strip().lower()
            if normalized_key in {"triton_used", "uses_triton"}:
                if item is True:
                    return True
                continue
            if _contains_triton(item):
                return True
        return False
    if isinstance(value, (list, tuple)):
        return any(_contains_triton(item) for item in value)
    return False


def _contains_profile_only(value: Any) -> bool:
    if not isinstance(value, Mapping):
        return False
    if value.get("profile_only") is True:
        return True
    return any(_contains_profile_only(item) for item in value.values())


def _route_report_enabled() -> bool:
    enabled = os.getenv("RL_KERNEL_ROUTE_REPORT", "1").strip().lower()
    if enabled in {"0", "false", "no", "off"}:
        return False
    all_ranks = os.getenv("RL_KERNEL_ROUTE_REPORT_ALL_RANKS", "0").strip().lower()
    if all_ranks in {"1", "true", "yes", "on"}:
        return True
    for name in ("RANK", "LOCAL_RANK"):
        value = os.getenv(name, "").strip()
        if value:
            try:
                return int(value) == 0
            except ValueError:
                continue
    return True


def _runtime_platform(value: Any) -> str | None:
    if not isinstance(value, Mapping):
        return None
    direct = value.get("runtime_platform")
    if isinstance(direct, str):
        return direct
    for item in value.values():
        nested = _runtime_platform(item)
        if nested is not None:
            return nested
    return None


def _operator_provenance(selected: Callable[..., Any]) -> Any:
    """Prefer the record an operator keeps while only its live counters change."""

    if not torch._dynamo.is_compiling():
        settled = getattr(selected, "settled_provenance", None)
        if isinstance(settled, SettledProvenance):
            return settled
    return getattr(selected, "provenance", {})


def _observed_phase(provenance: object, target: str) -> str | None:
    return resolve_observed_phase(target, provenance)


def _execution_provenance(
    *,
    selected: Callable[..., Any],
    args: tuple[Any, ...],
    kwargs: Mapping[str, Any],
    result: Any,
    infer_platform: bool = True,
) -> dict[str, Any]:
    """Capture backend evidence from the callable, result, and real tensors."""

    raw = _operator_provenance(selected)
    result_provenance = getattr(result, "provenance", None)
    if isinstance(raw, SettledProvenance) and not result_provenance:
        if not infer_platform or read_evidence(_runtime_platform, raw) is not None:
            return raw
    provenance = dict(raw) if isinstance(raw, Mapping) else {}
    if isinstance(result_provenance, Mapping) and result_provenance:
        if not provenance:
            provenance.update(result_provenance)
        else:
            provenance.setdefault("result", dict(result_provenance))
    if infer_platform and _runtime_platform(provenance) is None:
        inferred = _infer_runtime_platform((args, kwargs, result))
        if inferred is not None:
            provenance["runtime_platform"] = inferred
    return provenance


def _infer_runtime_platform(value: Any) -> str | None:
    """Infer the device from bounded traversal of execution inputs and outputs."""

    platforms: set[str] = set()
    seen: set[int] = set()
    structural_fields = (
        "context",
        "hidden",
        "hidden_states",
        "logits",
        "target_ids",
        "logp",
        "entropy",
    )

    def visit(item: Any, depth: int) -> None:
        if depth > 4 or len(seen) > 256:
            return
        if isinstance(item, torch.Tensor):
            platforms.add(item.device.type)
            return
        item_id = id(item)
        if item_id in seen:
            return
        seen.add(item_id)
        if isinstance(item, Mapping):
            for nested in item.values():
                visit(nested, depth + 1)
            return
        if isinstance(item, (list, tuple)):
            for nested in item:
                visit(nested, depth + 1)
            return
        for field_name in structural_fields:
            try:
                nested = getattr(item, field_name)
            except (AttributeError, RuntimeError):
                continue
            visit(nested, depth + 1)

    visit(value, 0)
    if "cuda" in platforms:
        return "cuda"
    if len(platforms) == 1:
        return next(iter(platforms))
    return None


__all__ = ["FrameworkOperatorIntegration", "OperatorReadback"]
