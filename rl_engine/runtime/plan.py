# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Executable production/RL-Kernel routes for the module debug matrix."""

from __future__ import annotations

import os
from collections.abc import Iterable, MutableMapping
from dataclasses import dataclass
from enum import Enum
from types import MappingProxyType
from typing import Any, Mapping

from rl_engine.contracts.diagnostics.modules import module_debug_matrix
from rl_engine.runtime.groups import (
    GroupSwitchPlan,
    ModelFamily,
    OperatorGroup,
    validate_group_selection,
)
from rl_engine.runtime.policy import RLKernelMode, rl_kernel_mode_policy

_GROUP_ENV = (
    "RL_KERNEL_GROUPS",
    "RL_KERNEL_GROUP_MODE",
    "RL_KERNEL_MODEL_FAMILY",
    "RL_KERNEL_PRESET",
    "RL_KERNEL_GROUPS_VALIDATED",
)


class Implementation(str, Enum):
    PRODUCTION = "production"
    RL_KERNEL = "rl_kernel"


@dataclass(frozen=True)
class OperatorAblationCase:
    module: str
    case_id: str
    training: Implementation
    rollout: Implementation
    purpose: str
    diagnostic_axes: tuple[str, ...]

    def implementation_for(self, target: str) -> Implementation:
        normalized = target.strip().lower()
        if normalized == "training":
            return self.training
        if normalized == "rollout":
            return self.rollout
        raise ValueError("target must be 'training' or 'rollout'")

    def to_dict(self) -> dict[str, Any]:
        return {
            "module": self.module,
            "case_id": self.case_id,
            "training_implementation": self.training.value,
            "rollout_implementation": self.rollout.value,
            "purpose": self.purpose,
            "diagnostic_axes": list(self.diagnostic_axes),
        }


_CASE_DEFINITIONS = (
    ("P/P", Implementation.PRODUCTION, Implementation.PRODUCTION, "native baseline"),
    ("R/R", Implementation.RL_KERNEL, Implementation.RL_KERNEL, "RL-Kernel control"),
    (
        "P/R",
        Implementation.PRODUCTION,
        Implementation.RL_KERNEL,
        "rollout-only mismatch",
    ),
    (
        "R/P",
        Implementation.RL_KERNEL,
        Implementation.PRODUCTION,
        "training-only mismatch",
    ),
)


def operator_ablation_cases(module: str) -> tuple[OperatorAblationCase, ...]:
    normalized = module.strip().lower()
    matrix = module_debug_matrix()
    try:
        axes = tuple(str(axis["id"]) for axis in matrix["modules"][normalized]["axes"])
    except KeyError as exc:
        raise ValueError(f"unknown ablation module {module!r}") from exc
    return tuple(
        OperatorAblationCase(normalized, case_id, training, rollout, purpose, axes)
        for case_id, training, rollout, purpose in _CASE_DEFINITIONS
    )


def operator_ablation_case(module: str, case_id: str) -> OperatorAblationCase:
    normalized = case_id.strip().upper()
    for case in operator_ablation_cases(module):
        if case.case_id == normalized:
            return case
    raise ValueError(f"unknown ablation case {case_id!r}")


@dataclass(frozen=True)
class IntegrationPlan:
    """One independently selectable P/R case for Attention, FFN, and Logp."""

    cases: Mapping[str, OperatorAblationCase]
    group_plan: GroupSwitchPlan | None = None

    def __post_init__(self) -> None:
        normalized = dict(self.cases)
        if set(normalized) != {"attention", "ffn", "logp"}:
            raise ValueError("integration plan must define attention, ffn, and logp")
        for module, case in normalized.items():
            if not isinstance(case, OperatorAblationCase) or case.module != module:
                raise ValueError(f"invalid integration case for {module!r}")
        object.__setattr__(self, "cases", MappingProxyType(normalized))

    @classmethod
    def from_case_ids(
        cls,
        *,
        attention: str = "P/P",
        ffn: str = "P/P",
        logp: str = "P/P",
    ) -> "IntegrationPlan":
        return cls(
            {
                "attention": operator_ablation_case("attention", attention),
                "ffn": operator_ablation_case("ffn", ffn),
                "logp": operator_ablation_case("logp", logp),
            }
        )

    def implementation_for(self, module: str, target: str) -> Implementation:
        try:
            case = self.cases[module.strip().lower()]
        except KeyError as exc:
            raise ValueError(f"unknown integration module {module!r}") from exc
        return case.implementation_for(target)

    @classmethod
    def _from_group_plan(cls, group_plan: GroupSwitchPlan) -> IntegrationPlan:
        selected = group_plan.enabled_groups
        summary = {
            "attention": OperatorGroup.G3,
            "ffn": OperatorGroup.G2,
            "logp": OperatorGroup.G4,
        }
        return cls(
            {
                module: operator_ablation_case(module, "R/R" if group in selected else "P/P")
                for module, group in summary.items()
            },
            group_plan,
        )

    @classmethod
    def from_mode(
        cls,
        mode: str | RLKernelMode,
        *,
        model_family: str | ModelFamily = ModelFamily.DENSE,
        groups_override: Iterable[str | OperatorGroup] | str | None = None,
        preset: str | None = None,
    ) -> IntegrationPlan:
        mode = RLKernelMode(mode)
        if mode in {RLKernelMode.AUDIT, RLKernelMode.AUTO}:
            if groups_override is not None or preset is not None:
                raise ValueError(f"{mode.value} does not accept group selection")
            case = rl_kernel_mode_policy(mode).case_id
            return cls.from_case_ids(attention=case, ffn=case, logp=case)
        return cls._from_group_plan(
            GroupSwitchPlan.resolve(
                mode,
                model_family=model_family,
                groups_override=groups_override,
                preset=preset,
            )
        )

    @classmethod
    def from_groups(
        cls,
        groups: Iterable[str | OperatorGroup] | str,
        *,
        mode: str | RLKernelMode = RLKernelMode.RELAXED,
        model_family: str | ModelFamily = ModelFamily.DENSE,
    ) -> IntegrationPlan:
        mode = RLKernelMode(mode)
        family = ModelFamily(model_family)
        selected = validate_group_selection(groups, mode, family)
        return cls._from_group_plan(GroupSwitchPlan(mode, family, selected))

    @property
    def uses_group_routing(self) -> bool:
        return self.group_plan is not None

    def group_enabled(self, group: str | OperatorGroup) -> bool:
        if self.group_plan is None:
            raise ValueError("group routing requires a group plan")
        return OperatorGroup.parse(group) in self.group_plan.enabled_groups

    def uses_rl_kernel(self, group: OperatorGroup, *, module: str, target: str) -> bool:
        if self.uses_group_routing:
            return self.group_enabled(group)
        return self.implementation_for(module, target) is Implementation.RL_KERNEL

    def to_dict(self) -> dict[str, Any]:
        matrix = module_debug_matrix()
        payload = {
            "schema_version": matrix["schema_version"],
            "cases": {module: case.to_dict() for module, case in self.cases.items()},
        }
        if self.group_plan is not None:
            payload["group_plan"] = self.group_plan.to_dict()
        return payload


def integration_plan_from_environment() -> IntegrationPlan:
    """Materialize the one plan inherited by framework worker processes."""

    groups, mode, family, preset, validated = (os.getenv(name) for name in _GROUP_ENV)
    if groups is not None or mode is not None:
        if mode is None:
            raise ValueError("RL_KERNEL_GROUP_MODE is required with RL_KERNEL_GROUPS")
        preset = preset or None
        resolved_mode = RLKernelMode(mode.strip().lower())
        model_family = ModelFamily("dense" if family is None else family)
        if groups is None:
            group_plan = GroupSwitchPlan.resolve(
                resolved_mode, model_family=model_family, preset=preset
            )
        else:
            selected = validate_group_selection(groups, resolved_mode, model_family)
            group_plan = GroupSwitchPlan(resolved_mode, model_family, selected, preset)
        if validated is not None and validated != str(group_plan.validated).lower():
            raise ValueError("RL_KERNEL_GROUPS_VALIDATED conflicts with the group selection")
        return IntegrationPlan._from_group_plan(group_plan)

    return IntegrationPlan.from_case_ids(
        attention=os.getenv("RL_KERNEL_ATTENTION_CASE", "P/P"),
        ffn=os.getenv("RL_KERNEL_FFN_CASE", "P/P"),
        logp=os.getenv("RL_KERNEL_LOGP_CASE", "P/P"),
    )


def integration_environment_updates(
    plan: IntegrationPlan | None,
    *,
    readback_dir: str | None = None,
) -> dict[str, str | None]:
    """Return the route environment, with None marking a variable to remove.

    ``readback_dir=None`` leaves any configured ``RL_KERNEL_READBACK_DIR``
    untouched: shared exporters (vLLM rollout, consistency modes) pass no
    directory, so handling the variable here would wipe a value they never
    owned.  Installers that own the variable clear it in their own updates.
    """
    updates = {
        variable: None if plan is None else plan.cases[module].case_id
        for module, variable in (
            ("attention", "RL_KERNEL_ATTENTION_CASE"),
            ("ffn", "RL_KERNEL_FFN_CASE"),
            ("logp", "RL_KERNEL_LOGP_CASE"),
        )
    }
    group_plan = plan.group_plan if plan is not None else None
    if group_plan is None:
        updates.update(dict.fromkeys(_GROUP_ENV))
    else:
        values = (
            ",".join(sorted(group.value for group in group_plan.enabled_groups)) or "none",
            group_plan.mode.value,
            group_plan.model_family.value,
            group_plan.preset,
            str(group_plan.validated).lower(),
        )
        updates.update(zip(_GROUP_ENV, values, strict=True))
    if readback_dir is not None:
        updates["RL_KERNEL_READBACK_DIR"] = readback_dir or None
    return updates


def apply_environment_updates(
    environment: MutableMapping[str, str],
    updates: Mapping[str, str | None],
) -> None:
    for name, value in updates.items():
        if value is None:
            environment.pop(name, None)
        else:
            environment[name] = value


def configure_integration_environment(
    plan: IntegrationPlan,
    *,
    readback_dir: str | None = None,
) -> None:
    """Export one plan for Megatron actors and vLLM subprocesses."""
    # Retire a group plan's stale readback directory when returning to legacy
    # routing. Shared exporters refreshing a legacy plan leave it untouched.
    if (
        readback_dir is None
        and not plan.uses_group_routing
        and "RL_KERNEL_GROUP_MODE" in os.environ
    ):
        readback_dir = ""
    apply_environment_updates(
        os.environ, integration_environment_updates(plan, readback_dir=readback_dir)
    )


__all__ = [
    "Implementation",
    "IntegrationPlan",
    "OperatorAblationCase",
    "apply_environment_updates",
    "configure_integration_environment",
    "integration_environment_updates",
    "integration_plan_from_environment",
    "operator_ablation_case",
    "operator_ablation_cases",
]
