# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""User-facing consistency modes and operator-group selection.

This module turns one user choice (``off``, ``observe``, ``strict`` or ``relaxed``,
plus an optional preset and group overrides) into a validated selection of
consistency groups. The selection maps onto the existing
:class:`~rl_engine.runtime.plan.IntegrationPlan`, so the Megatron and vLLM
runtimes keep reading the same per-module cases.

Rules:

* Strict and relaxed use the same RL-Kernel operators and numerical contract.
  They differ only in how many groups are enabled.
* Strict enables every group. It accepts no preset or override and fails closed.
* Relaxed starts from a preset and/or explicit overrides. At least one group
  must stay native and at least one must use RL-Kernel. Overrides make the
  selection unvalidated.
* Training and rollout always switch a group together, so modes only produce
  the symmetric ``R/R`` and ``P/P`` cases. One-sided cases stay ablation-only.
* A selection states what a run requires. Whether a run actually was bitwise
  consistent is a verification result recorded elsewhere (the run manifest).

Exported state has one source per field, with no duplication:

* ``RL_KERNEL_MODE`` carries the mode. Each consistency mode exports the value
  of the same name, so :func:`~rl_engine.runtime.policy.rl_kernel_mode_policy`
  reports the right fallback policy in workers.
* ``RL_KERNEL_*_CASE`` carries the groups, through the existing integration plan.
* ``RL_KERNEL_CONSISTENCY`` carries only what the other two cannot: preset,
  overrides, validated flag and the preset's error bounds.

Workers rebuild the selection with :func:`consistency_selection_from_environment`.

See ``docs/integrations/orchestrators/areal/consistency-modes.md``.
"""

from __future__ import annotations

import json
import math
import os
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from enum import Enum
from types import MappingProxyType
from typing import Any

from rl_engine.runtime.groups import GROUP_PRESETS as _GROUP_SWITCH_PRESETS
from rl_engine.runtime.groups import MODEL_GROUPS as _GROUP_MODEL_GROUPS
from rl_engine.runtime.plan import (
    Implementation,
    IntegrationPlan,
    configure_integration_environment,
    integration_plan_from_environment,
)
from rl_engine.runtime.policy import RLKernelMode

SCHEMA_VERSION = 1
CONSISTENCY_ENV = "RL_KERNEL_CONSISTENCY"


class ConsistencyMode(str, Enum):
    OFF = "off"
    OBSERVE = "observe"
    STRICT = "strict"
    RELAXED = "relaxed"


@dataclass(frozen=True)
class ConsistencyGroup:
    """One independently switchable unit in the current runtime."""

    name: str
    plan_module: str
    roadmap_groups: tuple[str, ...]
    description: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "plan_module": self.plan_module,
            "roadmap_groups": list(self.roadmap_groups),
            "description": self.description,
        }


# The runtime currently switches three units. Each unit installs several roadmap
# groups (G1-G7) together; task 2 splits them further.
CONSISTENCY_GROUPS: Mapping[str, ConsistencyGroup] = MappingProxyType(
    {
        group.name: group
        for group in (
            ConsistencyGroup(
                name="attention",
                plan_module="attention",
                roadmap_groups=("G1", "G2", "G3", "G5"),
                description=(
                    "Core attention with QKV/output projections, RoPE and the "
                    "output-projection fixed-order TP reduction."
                ),
            ),
            ConsistencyGroup(
                name="ffn",
                plan_module="ffn",
                roadmap_groups=("G2", "G5"),
                description="Dense FFN projections and their TP reduction.",
            ),
            ConsistencyGroup(
                name="logp",
                plan_module="logp",
                roadmap_groups=("G4", "G5"),
                description=(
                    "LM head, selected-token logp and vocabulary reduction, "
                    "including the deterministic TP output projection."
                ),
            ),
        )
    }
)

# Groups that must switch together. Empty today: every runtime unit can be
# switched on its own. Task 2 adds entries when units are split.
COUPLED_GROUPS: tuple[frozenset[str], ...] = ()


def _normalize_error_bounds(bounds: Mapping[str, float] | None) -> dict[str, float]:
    """Validate predeclared error bounds: metric name -> finite, non-negative limit."""

    normalized: dict[str, float] = {}
    for raw_name, raw_value in (bounds or {}).items():
        name = str(raw_name).strip()
        if not name:
            raise ValueError("error bound names must be non-empty")
        if isinstance(raw_value, bool) or not isinstance(raw_value, (int, float)):
            raise ValueError(f"error bound {name!r} must be a number; got {raw_value!r}")
        value = float(raw_value)
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"error bound {name!r} must be finite and non-negative; got {value}")
        normalized[name] = value
    return normalized


@dataclass(frozen=True)
class ConsistencyPreset:
    """A named relaxed selection.

    ``error_bounds`` maps a deviation metric (for example the p99 absolute logp
    error) to its predeclared limit. A validated preset must declare them, since
    relaxed runs are accepted against these bounds.
    """

    name: str
    rl_kernel_groups: frozenset[str]
    validated: bool
    description: str = ""
    error_bounds: Mapping[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        bounds = _normalize_error_bounds(self.error_bounds)
        if self.validated and not bounds:
            raise ValueError(f"validated preset {self.name!r} must declare error_bounds")
        object.__setattr__(self, "rl_kernel_groups", frozenset(self.rl_kernel_groups))
        object.__setattr__(self, "error_bounds", MappingProxyType(bounds))

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "rl_kernel_groups": sorted(self.rl_kernel_groups),
            "validated": self.validated,
            "description": self.description,
            "error_bounds": dict(self.error_bounds),
        }


# Official presets for the 3-unit consistency API remain empty. Per-group
# G1-G5 presets (including provisional ``relaxed-dense-v0``) live in
# ``rl_engine.runtime.groups`` and resolve via ``GroupSwitchPlan.resolve`` /
# ``IntegrationPlan.from_mode``.
OFFICIAL_PRESETS: Mapping[str, ConsistencyPreset] = MappingProxyType({})

_OVERRIDE_VALUES = {
    "rl_kernel": Implementation.RL_KERNEL,
    "native": Implementation.PRODUCTION,
}
_IMPLEMENTATION_LABELS = {impl: label for label, impl in _OVERRIDE_VALUES.items()}
# Case variables read by integration_plan_from_environment, per plan module.
_CASE_ENV = {
    "attention": "RL_KERNEL_ATTENTION_CASE",
    "ffn": "RL_KERNEL_FFN_CASE",
    "logp": "RL_KERNEL_LOGP_CASE",
}
_RUNTIME_MODES = {
    ConsistencyMode.OFF: RLKernelMode.OFF,
    ConsistencyMode.OBSERVE: RLKernelMode.OBSERVE,
    ConsistencyMode.STRICT: RLKernelMode.STRICT,
    ConsistencyMode.RELAXED: RLKernelMode.RELAXED,
}


@dataclass(frozen=True)
class ConsistencySelection:
    """The validated outcome of one mode, preset and override choice."""

    mode: ConsistencyMode
    groups: Mapping[str, Implementation]
    preset: str | None = None
    overrides: Mapping[str, str] = field(default_factory=dict)
    validated: bool = True
    error_bounds: Mapping[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        mode = consistency_mode(self.mode)
        groups = dict(self.groups)
        overrides = dict(self.overrides)
        bounds = _normalize_error_bounds(self.error_bounds)
        _validate_selection(mode, groups, self.preset, overrides, self.validated, bounds)
        object.__setattr__(self, "mode", mode)
        object.__setattr__(self, "groups", MappingProxyType(groups))
        object.__setattr__(self, "overrides", MappingProxyType(overrides))
        object.__setattr__(self, "error_bounds", MappingProxyType(bounds))

    @property
    def rl_kernel_groups(self) -> tuple[str, ...]:
        return tuple(name for name, impl in self.groups.items() if impl is Implementation.RL_KERNEL)

    @property
    def native_groups(self) -> tuple[str, ...]:
        return tuple(
            name for name, impl in self.groups.items() if impl is Implementation.PRODUCTION
        )

    @property
    def diagnostics(self) -> bool:
        """Whether consistency diagnostics should be collected."""

        return self.mode is not ConsistencyMode.OFF

    @property
    def fail_on_fallback(self) -> bool:
        """Strict fails closed; relaxed records fallbacks instead."""

        return self.mode is ConsistencyMode.STRICT

    @property
    def requires_bitwise_consistency(self) -> bool:
        """Whether the run must reach zero same-version logp bit mismatches.

        This is a requirement, not a result. Only strict carries it.
        """

        return self.mode is ConsistencyMode.STRICT

    @property
    def runtime_mode(self) -> RLKernelMode:
        """Value for ``RL_KERNEL_MODE``; one runtime mode per consistency mode."""

        return _RUNTIME_MODES[self.mode]

    def integration_plan(self) -> IntegrationPlan:
        case_ids = {
            CONSISTENCY_GROUPS[name].plan_module: (
                "R/R" if impl is Implementation.RL_KERNEL else "P/P"
            )
            for name, impl in self.groups.items()
        }
        return IntegrationPlan.from_case_ids(**case_ids)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "mode": self.mode.value,
            "preset": self.preset,
            "overrides": dict(self.overrides),
            "groups": {name: _IMPLEMENTATION_LABELS[impl] for name, impl in self.groups.items()},
            "validated": self.validated,
            "error_bounds": dict(self.error_bounds),
            "requires_bitwise_consistency": self.requires_bitwise_consistency,
            "bitwise_verification": "unverified",
            "fail_on_fallback": self.fail_on_fallback,
            "diagnostics": self.diagnostics,
            "runtime_mode": self.runtime_mode.value,
            "integration_plan": self.integration_plan().to_dict(),
        }

    def to_environment_value(self) -> str:
        """JSON for ``RL_KERNEL_CONSISTENCY``.

        Mode and groups are omitted: they travel in ``RL_KERNEL_MODE`` and the
        ``RL_KERNEL_*_CASE`` plan.
        """

        return json.dumps(
            {
                "schema_version": SCHEMA_VERSION,
                "preset": self.preset,
                "overrides": dict(self.overrides),
                "validated": self.validated,
                "error_bounds": dict(self.error_bounds),
            },
            sort_keys=True,
        )


def _validate_selection(
    mode: ConsistencyMode,
    groups: Mapping[str, Implementation],
    preset: str | None,
    overrides: Mapping[str, str],
    validated: bool,
    error_bounds: Mapping[str, float],
) -> None:
    if set(groups) != set(CONSISTENCY_GROUPS):
        expected = ", ".join(CONSISTENCY_GROUPS)
        raise ValueError(f"selection must define every group ({expected}); got {sorted(groups)}")
    if any(not isinstance(impl, Implementation) for impl in groups.values()):
        raise ValueError("selection group values must be Implementation members")
    implementations = set(groups.values())
    if mode is ConsistencyMode.STRICT and implementations != {Implementation.RL_KERNEL}:
        raise ValueError("strict selection must enable every group")
    if mode in (ConsistencyMode.OFF, ConsistencyMode.OBSERVE) and implementations != {
        Implementation.PRODUCTION
    }:
        raise ValueError(f"{mode.value} selection must keep every group native")
    if mode is ConsistencyMode.RELAXED and len(implementations) != 2:
        raise ValueError("relaxed selection must enable some groups and keep some native")
    if mode is not ConsistencyMode.RELAXED:
        if preset is not None or overrides:
            raise ValueError(f"{mode.value} selection cannot carry a preset or overrides")
        if not validated:
            raise ValueError(f"{mode.value} selection is always validated")
    elif preset is None and not overrides:
        raise ValueError("relaxed selection requires a preset or overrides")
    for name, value in overrides.items():
        if name not in groups or value not in _OVERRIDE_VALUES:
            raise ValueError(f"invalid override {name!r}={value!r}")
        if groups[name] is not _OVERRIDE_VALUES[value]:
            raise ValueError(f"override {name!r}={value!r} disagrees with the selected groups")
    if overrides and validated:
        raise ValueError("a selection with overrides cannot be validated")
    if mode is ConsistencyMode.RELAXED and validated and (preset is None or not error_bounds):
        raise ValueError("a validated relaxed selection requires a preset with error_bounds")
    if error_bounds and preset is None:
        raise ValueError("error_bounds come from a preset; a selection without one has none")
    _check_coupling(groups, COUPLED_GROUPS)


def consistency_mode(value: str | ConsistencyMode) -> ConsistencyMode:
    if isinstance(value, ConsistencyMode):
        return value
    normalized = str(value).strip().lower()
    try:
        return ConsistencyMode(normalized)
    except ValueError as exc:
        choices = ", ".join(mode.value for mode in ConsistencyMode)
        raise ValueError(f"consistency mode must be one of {choices}; got {value!r}") from exc


def _uniform(implementation: Implementation) -> dict[str, Implementation]:
    return {name: implementation for name in CONSISTENCY_GROUPS}


def _normalize_overrides(overrides: Mapping[str, str] | None) -> dict[str, str]:
    normalized: dict[str, str] = {}
    for raw_name, raw_value in (overrides or {}).items():
        name = str(raw_name).strip().lower()
        value = str(raw_value).strip().lower()
        if name not in CONSISTENCY_GROUPS:
            choices = ", ".join(CONSISTENCY_GROUPS)
            raise ValueError(f"unknown consistency group {raw_name!r}; expected one of {choices}")
        if value not in _OVERRIDE_VALUES:
            choices = ", ".join(_OVERRIDE_VALUES)
            raise ValueError(f"group {name!r} override must be one of {choices}; got {raw_value!r}")
        normalized[name] = value
    return normalized


def _check_coupling(
    groups: Mapping[str, Implementation], coupled_groups: Iterable[frozenset[str]]
) -> None:
    for coupled in coupled_groups:
        implementations = {groups[name] for name in coupled}
        if len(implementations) > 1:
            names = ", ".join(sorted(coupled))
            raise ValueError(f"groups {names} must be switched together")


def resolve_consistency(
    mode: str | ConsistencyMode,
    *,
    preset: str | None = None,
    overrides: Mapping[str, str] | None = None,
    presets: Mapping[str, ConsistencyPreset] = OFFICIAL_PRESETS,
    coupled_groups: Iterable[frozenset[str]] = COUPLED_GROUPS,
) -> ConsistencySelection:
    """Validate one consistency choice and return the group selection."""

    resolved_mode = consistency_mode(mode)
    normalized_overrides = _normalize_overrides(overrides)

    if resolved_mode is not ConsistencyMode.RELAXED:
        if preset is not None or normalized_overrides:
            raise ValueError(
                f"{resolved_mode.value} mode does not accept a preset or group overrides; "
                "use relaxed for per-group selection"
            )
        implementation = (
            Implementation.RL_KERNEL
            if resolved_mode is ConsistencyMode.STRICT
            else Implementation.PRODUCTION
        )
        return ConsistencySelection(mode=resolved_mode, groups=_uniform(implementation))

    if preset is None and not normalized_overrides:
        raise ValueError("relaxed mode requires a preset or group overrides")

    groups = _uniform(Implementation.PRODUCTION)
    validated = True
    error_bounds: Mapping[str, float] = {}
    if preset is not None:
        try:
            selected = presets[preset]
        except KeyError as exc:
            if presets is OFFICIAL_PRESETS and preset in _GROUP_SWITCH_PRESETS:
                family, rl_groups = _GROUP_SWITCH_PRESETS[preset]
                native_groups = _GROUP_MODEL_GROUPS[family] - rl_groups
                raise ValueError(
                    f"consistency preset {preset!r} is a G1-G5 group preset "
                    f"(rl_kernel={sorted(group.value for group in rl_groups)}, "
                    f"native={sorted(group.value for group in native_groups)}) and cannot be "
                    f"resolved on the 3-unit consistency API ({', '.join(CONSISTENCY_GROUPS)}) "
                    "without lossy approximation; use IntegrationPlan.from_mode('relaxed', "
                    f"preset={preset!r}) or GroupSwitchPlan.resolve('relaxed', preset={preset!r})"
                ) from exc
            available = ", ".join(sorted(presets)) or "none"
            raise ValueError(
                f"unknown consistency preset {preset!r}; available: {available}"
            ) from exc
        unknown = selected.rl_kernel_groups - set(CONSISTENCY_GROUPS)
        if unknown:
            raise ValueError(f"preset {preset!r} names unknown groups: {sorted(unknown)}")
        for name in selected.rl_kernel_groups:
            groups[name] = Implementation.RL_KERNEL
        validated = selected.validated
        error_bounds = selected.error_bounds
    for name, value in normalized_overrides.items():
        groups[name] = _OVERRIDE_VALUES[value]
    if normalized_overrides:
        validated = False

    enabled = {impl for impl in groups.values()}
    if enabled == {Implementation.RL_KERNEL}:
        raise ValueError("relaxed selection enables every group; use strict instead")
    if enabled == {Implementation.PRODUCTION}:
        raise ValueError("relaxed selection enables no group; use off or observe instead")
    _check_coupling(groups, coupled_groups)

    return ConsistencySelection(
        mode=resolved_mode,
        groups=groups,
        preset=preset,
        overrides=normalized_overrides,
        validated=validated,
        error_bounds=error_bounds,
    )


def configure_consistency_environment(
    selection: ConsistencySelection,
    *,
    readback_dir: str | None = None,
) -> None:
    """Export the selection for Megatron actors and vLLM subprocesses."""

    configure_integration_environment(selection.integration_plan(), readback_dir=readback_dir)
    os.environ["RL_KERNEL_MODE"] = selection.runtime_mode.value
    os.environ[CONSISTENCY_ENV] = selection.to_environment_value()


def consistency_selection_from_environment() -> ConsistencySelection | None:
    """Rebuild the exported selection in a worker process.

    The mode comes from ``RL_KERNEL_MODE``, the groups from the
    ``RL_KERNEL_*_CASE`` plan, and preset, overrides, validated flag and error
    bounds from ``RL_KERNEL_CONSISTENCY``. Returns ``None`` when no selection
    was exported. Raises if the three sources do not form a valid selection.
    """

    raw = os.getenv(CONSISTENCY_ENV, "").strip()
    if not raw:
        return None
    try:
        payload = json.loads(raw)
        if not isinstance(payload, dict):
            raise ValueError(f"expected a JSON object; got {type(payload).__name__}")
        if payload.get("schema_version") != SCHEMA_VERSION:
            raise ValueError(f"unsupported schema_version {payload.get('schema_version')!r}")
        preset = payload["preset"]
        overrides = payload["overrides"]
        validated = payload["validated"]
        error_bounds = payload["error_bounds"]
        if preset is not None and not isinstance(preset, str):
            raise ValueError(f"preset must be a string or null; got {preset!r}")
        if not isinstance(overrides, dict) or not isinstance(error_bounds, dict):
            raise ValueError("overrides and error_bounds must be JSON objects")
        if not isinstance(validated, bool):
            raise ValueError(f"validated must be a boolean; got {validated!r}")
    except (KeyError, TypeError, ValueError) as exc:
        raise RuntimeError(f"invalid {CONSISTENCY_ENV}: {exc}") from exc

    # The case plan defaults a missing variable to P/P. With a selection exported,
    # a missing case would silently disable a group, so every case must be explicit.
    missing = [name for name in _CASE_ENV.values() if not os.getenv(name, "").strip()]
    if missing:
        raise RuntimeError(
            f"{CONSISTENCY_ENV} is set but {', '.join(missing)} is missing; "
            "export the selection with configure_consistency_environment"
        )

    try:
        mode = consistency_mode(os.getenv("RL_KERNEL_MODE", ""))
        plan = integration_plan_from_environment()
        groups: dict[str, Implementation] = {}
        for name, group in CONSISTENCY_GROUPS.items():
            case = plan.cases[group.plan_module]
            if case.training is not case.rollout:
                raise ValueError(
                    f"group {name!r} uses the one-sided case {case.case_id}; "
                    "consistency modes switch training and rollout together"
                )
            groups[name] = case.training
        return ConsistencySelection(
            mode=mode,
            groups=groups,
            preset=preset,
            overrides=overrides,
            validated=validated,
            error_bounds=error_bounds,
        )
    except ValueError as exc:
        raise RuntimeError(
            f"RL_KERNEL_MODE, RL_KERNEL_*_CASE and {CONSISTENCY_ENV} "
            f"do not form a valid selection: {exc}"
        ) from exc


__all__ = [
    "CONSISTENCY_GROUPS",
    "CONSISTENCY_ENV",
    "COUPLED_GROUPS",
    "OFFICIAL_PRESETS",
    "SCHEMA_VERSION",
    "ConsistencyGroup",
    "ConsistencyMode",
    "ConsistencyPreset",
    "ConsistencySelection",
    "configure_consistency_environment",
    "consistency_mode",
    "consistency_selection_from_environment",
    "resolve_consistency",
]
