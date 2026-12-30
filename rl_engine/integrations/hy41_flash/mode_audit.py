# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""``RL_KERNEL_MODE`` propagation and native-path fallback audit (RFC #1408 row 26, I4).

Wires Hy4.1-flash actor and rollout workers onto :mod:`rl_engine.runtime.policy`:
- ``Off``: native-only execution; verifies native parity and rejects unexpected RL-Kernel
  overrides (both declared dispatches and observed ``backward_runtime`` events).
- ``Audit``: ``R/R`` contract with ``report_only=True``; allows execution while recording
  every fallback event for structured auditing.
- ``Strict``: ``R/R`` contract with ``fail_on_fallback=True``; rejects any forced fallback
  fail-closed with :class:`StrictModeFallbackError`.
- ``Auto``: ``P/P`` auto-selection policy; records executed backends.

Scope note: in the I4 native-path smoke (before Row 21 Strict operator binding),
:meth:`Hy41ModeAuditor.record_dispatch` records component-level backend/fallback
declarations to validate cross-component ``RL_KERNEL_MODE`` propagation and fail-closed
fallback policy rather than claiming per-operator Strict RL-Kernel dispatch interception.
:meth:`Hy41ModeAuditor.observe_backward_runtime` additionally snapshots observed runtime
events from :mod:`rl_engine.ops.autograd.backward_runtime`.
"""

from __future__ import annotations

import contextlib
import math
import os
from collections.abc import Iterator, Mapping
from dataclasses import asdict, dataclass
from typing import Any

import torch

from rl_engine.ops.autograd.backward_runtime import snapshot_backward_runtime
from rl_engine.runtime.policy import RLKernelMode, RLKernelModePolicy, rl_kernel_mode_policy

CONTRACT = "hy41-i4-mode-audit-v1"
AUDIT_SCOPE_NATIVE_SMOKE = "native_path_mode_propagation_smoke"
DISPATCH_SOURCE_DECLARATION = "component_level_declaration"


class StrictModeFallbackError(RuntimeError):
    """Fail-closed error raised when a fallback occurs under ``RL_KERNEL_MODE=strict``."""


class ModePropagationError(RuntimeError):
    """Raised on split-brain mode drift or invalid mode behavior across actor/rollout."""


@dataclass(frozen=True)
class KernelDispatchRecord:
    """One recorded kernel/backend dispatch on either the actor or rollout worker."""

    component: str
    op_name: str
    requested_backend: str
    executed_backend: str
    is_fallback: bool
    fallback_reason: str
    mode: str


def propagate_rl_kernel_mode(
    mode: str | RLKernelMode | None = None,
    *,
    env: dict[str, str] | None = None,
) -> tuple[RLKernelModePolicy, dict[str, str]]:
    """Resolve and propagate ``RL_KERNEL_MODE`` into an actor/rollout worker env dict."""
    policy = rl_kernel_mode_policy(mode)
    target_env = dict(os.environ if env is None else env)
    target_env["RL_KERNEL_MODE"] = policy.mode.value
    return policy, target_env


@contextlib.contextmanager
def scoped_rl_kernel_mode(
    mode: str | RLKernelMode | None = None,
) -> Iterator[RLKernelModePolicy]:
    """Set ``os.environ['RL_KERNEL_MODE']`` for child/worker spawns and restore on exit."""
    policy = rl_kernel_mode_policy(mode)
    prev = os.environ.get("RL_KERNEL_MODE")
    os.environ["RL_KERNEL_MODE"] = policy.mode.value
    try:
        yield policy
    finally:
        if prev is None:
            os.environ.pop("RL_KERNEL_MODE", None)
        else:
            os.environ["RL_KERNEL_MODE"] = prev


def verify_cross_component_mode_propagation(
    actor_env: Mapping[str, str],
    rollout_env: Mapping[str, str],
) -> RLKernelModePolicy:
    """Fail closed if actor and rollout workers disagree on ``RL_KERNEL_MODE``."""
    actor_raw = actor_env.get("RL_KERNEL_MODE")
    rollout_raw = rollout_env.get("RL_KERNEL_MODE")
    if actor_raw is None or rollout_raw is None:
        raise ModePropagationError(
            f"RL_KERNEL_MODE must be propagated to both actor ({actor_raw!r}) "
            f"and rollout ({rollout_raw!r})."
        )
    try:
        actor_policy = rl_kernel_mode_policy(actor_raw)
        rollout_policy = rl_kernel_mode_policy(rollout_raw)
    except (RuntimeError, ValueError) as exc:
        raise ModePropagationError(
            f"Invalid RL_KERNEL_MODE value across actor ({actor_raw!r}) / "
            f"rollout ({rollout_raw!r}): {exc}"
        ) from exc
    if actor_policy.mode != rollout_policy.mode:
        raise ModePropagationError(
            f"Split-brain RL_KERNEL_MODE drift: actor={actor_policy.mode.value!r} "
            f"!= rollout={rollout_policy.mode.value!r}."
        )
    return actor_policy


class Hy41ModeAuditor:
    """Tracks component-level mode/fallback declarations and observed backward runtime.

    In I4 native-path smokes, :meth:`record_dispatch` validates cross-component
    ``RL_KERNEL_MODE`` propagation and fail-closed fallback policy using caller-supplied
    component declarations, while :meth:`observe_backward_runtime` inspects actual
    recorded kernel events from :mod:`rl_engine.ops.autograd.backward_runtime`.
    """

    def __init__(self, mode: str | RLKernelMode | None = None) -> None:
        self.policy: RLKernelModePolicy = rl_kernel_mode_policy(mode)
        self._records: list[KernelDispatchRecord] = []
        self._off_parity_max_diff: float | None = None
        self._observed_backward_kernels: dict[str, dict[str, Any]] = {}

    @property
    def mode(self) -> RLKernelMode:
        return self.policy.mode

    @property
    def records(self) -> tuple[KernelDispatchRecord, ...]:
        return tuple(self._records)

    @property
    def fallbacks(self) -> tuple[KernelDispatchRecord, ...]:
        return tuple(r for r in self._records if r.is_fallback)

    def record_dispatch(
        self,
        component: str,
        op_name: str,
        *,
        requested_backend: str,
        executed_backend: str,
        is_fallback: bool = False,
        fallback_reason: str = "",
        used_rl_kernel: bool = False,
    ) -> KernelDispatchRecord:
        """Record an executed op and enforce fail-closed rules for ``Strict`` and ``Off``."""
        if component not in ("actor", "rollout"):
            raise ModePropagationError(f"Unknown component {component!r}; expected actor/rollout.")

        if self.policy.mode == RLKernelMode.OFF and used_rl_kernel:
            raise ModePropagationError(
                f"RL_KERNEL_MODE=off forbids RL-Kernel dispatch on {component}.{op_name} "
                f"(executed_backend={executed_backend!r})."
            )

        rec = KernelDispatchRecord(
            component=component,
            op_name=op_name,
            requested_backend=str(requested_backend),
            executed_backend=str(executed_backend),
            is_fallback=bool(is_fallback),
            fallback_reason=str(fallback_reason),
            mode=self.policy.mode.value,
        )
        self._records.append(rec)

        if rec.is_fallback and self.policy.fail_on_fallback:
            raise StrictModeFallbackError(
                f"RL_KERNEL_MODE=strict rejected fallback on {component}.{op_name}: "
                f"requested={requested_backend!r}, executed={executed_backend!r}, "
                f"reason={fallback_reason!r}."
            )
        return rec

    def verify_off_mode_native_parity(
        self,
        off_tensor: torch.Tensor,
        native_baseline: torch.Tensor,
        *,
        atol: float = 0.0,
    ) -> float:
        """Verify ``RL_KERNEL_MODE=off`` output matches pure native baseline within ``atol``."""
        if self.policy.mode != RLKernelMode.OFF:
            raise ModePropagationError(
                f"verify_off_mode_native_parity requires RL_KERNEL_MODE=off, "
                f"got {self.policy.mode.value!r}."
            )
        if (
            isinstance(atol, bool)
            or not isinstance(atol, (int, float))
            or not math.isfinite(float(atol))
            or float(atol) < 0.0
        ):
            raise ModePropagationError(f"atol must be finite >= 0, got {atol!r}.")
        if off_tensor.shape != native_baseline.shape:
            raise ModePropagationError(
                f"Off-mode parity shape mismatch: {tuple(off_tensor.shape)} "
                f"vs {tuple(native_baseline.shape)}."
            )
        if off_tensor.numel() == 0:
            raise ModePropagationError("Off-mode parity refuses empty tensors (numel() == 0).")
        off_f = off_tensor.detach().cpu().float()
        base_f = native_baseline.detach().cpu().float()
        if not bool(torch.isfinite(off_f).all().item()) or not bool(
            torch.isfinite(base_f).all().item()
        ):
            raise ModePropagationError(
                "RL_KERNEL_MODE=off parity failed: non-finite values (NaN/Inf) detected."
            )
        max_diff = float((off_f - base_f).abs().max().item())
        if not math.isfinite(max_diff):
            raise ModePropagationError(
                f"RL_KERNEL_MODE=off parity produced non-finite diff: {max_diff!r}."
            )
        self._off_parity_max_diff = max_diff
        if max_diff > float(atol):
            raise ModePropagationError(
                f"RL_KERNEL_MODE=off diverged from native baseline: "
                f"max_abs_diff={max_diff:.3e} > atol={float(atol):.3e}."
            )
        return max_diff

    def observe_backward_runtime(self) -> dict[str, dict[str, Any]]:
        """Snapshot observed RL-Kernel backward dispatches from ``backward_runtime``.

        In ``RL_KERNEL_MODE=off``, any observed RL-Kernel backward dispatch fails closed
        with :class:`ModePropagationError`.
        """
        observed = snapshot_backward_runtime()
        self._observed_backward_kernels = observed
        if self.policy.mode == RLKernelMode.OFF and observed:
            kinds = sorted(observed.keys())
            raise ModePropagationError(
                f"RL_KERNEL_MODE=off observed unexpected RL-Kernel backward dispatch(es): {kinds}."
            )
        return observed

    def summary(self) -> dict[str, Any]:
        """Return structured JSON-serializable audit telemetry."""
        return {
            "contract": CONTRACT,
            "audit_scope": AUDIT_SCOPE_NATIVE_SMOKE,
            "dispatch_source": DISPATCH_SOURCE_DECLARATION,
            "mode": self.policy.mode.value,
            "enabled": self.policy.enabled,
            "case_id": self.policy.case_id,
            "provider_mode": self.policy.provider_mode,
            "fail_on_fallback": self.policy.fail_on_fallback,
            "report_only": self.policy.report_only,
            "total_dispatches": len(self._records),
            "fallback_count": len(self.fallbacks),
            "fallbacks": [asdict(r) for r in self.fallbacks],
            "observed_backward_kernels": dict(self._observed_backward_kernels),
            "off_parity_max_diff": self._off_parity_max_diff,
            "components_observed": sorted({r.component for r in self._records}),
        }


__all__ = [
    "AUDIT_SCOPE_NATIVE_SMOKE",
    "CONTRACT",
    "DISPATCH_SOURCE_DECLARATION",
    "Hy41ModeAuditor",
    "KernelDispatchRecord",
    "ModePropagationError",
    "RLKernelMode",
    "RLKernelModePolicy",
    "StrictModeFallbackError",
    "propagate_rl_kernel_mode",
    "scoped_rl_kernel_mode",
    "verify_cross_component_mode_propagation",
]
