# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Fail-closed operator routing shared by framework integrations."""

from __future__ import annotations

import atexit
import json
import os
from collections import Counter, defaultdict
from collections.abc import Callable, Mapping
from contextlib import suppress
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import RLock
from typing import Any
from uuid import uuid4

import torch

from rl_engine.integrations.common.layout import recorded_layout
from rl_engine.integrations.common.readiness import deterministic_projection_verified
from rl_engine.runtime.plan import Implementation, IntegrationPlan
from rl_engine.runtime.provenance.dispatch import (
    fallback_reasons,
    resolve_backend_evidence,
    resolve_observed_phase,
)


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
        self._fallbacks: list[dict[str, str]] = []
        self._observed_fallbacks: dict[tuple[str, str | None], None] = {}
        self._reported_routes: set[str] = set()
        self._persisted_route_fingerprints: dict[str, tuple[Any, ...]] = {}
        self._lock = RLock()
        self._readback_id = uuid4().hex
        self._defer_persist = defer_persist
        self._persistence_pid: int | None = None
        if not defer_persist and os.getenv("RL_KERNEL_READBACK_DIR", "").strip():
            atexit.register(self._persist_readback)

    def activate_persistence(self) -> None:
        """Enable deferred readback in the calling process and publish the current record."""
        pid = os.getpid()
        with self._lock:
            if not self._defer_persist or self._persistence_pid == pid:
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

            def restore() -> None:
                if previous is None:
                    self._installed_hooks.pop(normalized, None)
                else:
                    self._installed_hooks[normalized] = previous

            def rollback() -> None:
                with self._lock:
                    restore()
                    self._persist_readback()

            self._installed_hooks[normalized] = current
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
        native: Callable[..., Any],
        *args: Any,
        profile_only: bool = False,
        **kwargs: Any,
    ) -> Any:
        normalized = module.strip().lower()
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
            return result
        raw_provenance = getattr(selected, "provenance", {})
        if profile_only or _contains_profile_only(raw_provenance):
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
        if call_count < 1:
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
        if execution_mode not in {"eager", "compiled_cuda_graph", "compiled_hip_graph"}:
            raise ValueError(f"unknown execution mode {execution_mode!r}")
        backend_id = getattr(selected, "backend_id", None)
        if not isinstance(backend_id, str) or not backend_id.strip():
            backend_id = (
                f"{self.framework}.production.{normalized}"
                if implementation is Implementation.PRODUCTION
                else f"rlkernel.{normalized}.unidentified"
            )
        if execution_provenance is None:
            raw_provenance = getattr(selected, "provenance", {})
            provenance = dict(raw_provenance) if isinstance(raw_provenance, Mapping) else {}
        else:
            provenance = dict(execution_provenance)
        observed_backend, ambiguous = resolve_backend_evidence(
            provenance, backend_id, self.framework, normalized
        )
        phase = resolve_observed_phase(self.target, provenance)
        reasons = fallback_reasons(provenance)
        actual_backend = observed_backend or backend_id
        strict = implementation is Implementation.RL_KERNEL
        should_report = False
        # Repeated phase switches add no evidence, but a change in strict
        # readiness must still reach disk even on an already observed route.
        route_fingerprint: tuple[Any, ...] = ()
        if strict:
            route_fingerprint = (
                backend_id,
                _runtime_platform(provenance),
                deterministic_projection_verified(provenance),
                _contains_triton(provenance),
            )
        with self._lock:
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

    def readback(self) -> dict[str, Any]:
        with self._lock:
            return {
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

    def _live_operator_readback(self, module: str, readback: OperatorReadback) -> dict[str, Any]:
        payload = readback.to_dict()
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

        from rl_engine.integrations.common.readiness import strict_readiness_issues

        issues = strict_readiness_issues(self.readback())
        if issues:
            raise RuntimeError(
                f"{self.framework} {self.target} integration is not strict-ready: "
                + "; ".join(issues)
            )

    def _persist_readback(self) -> None:
        if self._defer_persist and self._persistence_pid != os.getpid():
            return
        directory = os.getenv("RL_KERNEL_READBACK_DIR", "").strip()
        if not directory:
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


def _execution_provenance(
    *,
    selected: Callable[..., Any],
    args: tuple[Any, ...],
    kwargs: Mapping[str, Any],
    result: Any,
) -> dict[str, Any]:
    """Capture backend evidence from the callable, result, and real tensors."""

    raw = getattr(selected, "provenance", {})
    provenance = dict(raw) if isinstance(raw, Mapping) else {}
    result_provenance = getattr(result, "provenance", {})
    if isinstance(result_provenance, Mapping) and result_provenance:
        if not provenance:
            provenance.update(result_provenance)
        else:
            provenance.setdefault("result", dict(result_provenance))
    if _runtime_platform(provenance) is None:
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
