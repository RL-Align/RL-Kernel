# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Symmetric operator-group selection for training and rollout."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from enum import Enum
from types import MappingProxyType
from typing import Any

from rl_engine.runtime.policy import RLKernelMode


class OperatorGroup(str, Enum):
    G1 = "G1"  # RMSNorm / RoPE
    G2 = "G2"  # GEMM / FFN / projection
    G3 = "G3"  # Attention / KV reduction
    G4 = "G4"  # LM head / selected-token logp / vocabulary merge order
    G5 = "G5"  # TP/CP collectives
    G6 = "G6"  # Router / Top-K (reserved)
    G7 = "G7"  # Expert GEMM / quantization / EP combine (reserved)

    @classmethod
    def parse(cls, group: str | OperatorGroup) -> OperatorGroup:
        return group if isinstance(group, cls) else cls(group.strip().upper())


class ModelFamily(str, Enum):
    DENSE = "dense"
    MOE = "moe"


G1, G2, G3, G4, G5, G6, G7 = OperatorGroup
DENSE_GROUPS = frozenset({G1, G2, G3, G4, G5})
MOE_GROUPS = DENSE_GROUPS | {G6, G7}
MODEL_GROUPS = MappingProxyType(
    {ModelFamily.DENSE: DENSE_GROUPS, ModelFamily.MOE: MOE_GROUPS}
)
GROUP_DEPENDENCIES = MappingProxyType({G5: frozenset({G2})})
GROUP_PRESETS: Mapping[str, tuple[ModelFamily, frozenset[OperatorGroup]]] = (
    MappingProxyType({"dense-no-g5": (ModelFamily.DENSE, DENSE_GROUPS - {G5})})
)


def _parse_groups(
    groups: Iterable[str | OperatorGroup] | str,
) -> frozenset[OperatorGroup]:
    if isinstance(groups, OperatorGroup):
        return frozenset({groups})
    if isinstance(groups, str):
        if groups.strip().lower() == "none":
            return frozenset()
        groups = groups.split(",")
    parsed = tuple(OperatorGroup.parse(group) for group in groups)
    if len(set(parsed)) != len(parsed):
        raise ValueError("operator groups must not contain duplicates")
    return frozenset(parsed)


def validate_group_selection(
    groups: Iterable[str | OperatorGroup] | str,
    mode: str | RLKernelMode,
    model_family: str | ModelFamily = ModelFamily.DENSE,
) -> frozenset[OperatorGroup]:
    selected = _parse_groups(groups)
    family = ModelFamily(model_family)
    mode = RLKernelMode(mode)
    allowed = MODEL_GROUPS[family]
    outside = selected - allowed
    if outside:
        raise ValueError(
            f"{family.value} does not support {', '.join(sorted(outside))}"
        )
    for group, prerequisites in GROUP_DEPENDENCIES.items():
        for required in sorted(prerequisites - selected):
            if group in selected:
                raise ValueError(f"{group.value} requires {required.value}")
    if mode is RLKernelMode.STRICT:
        if selected != allowed:
            raise ValueError("strict requires all model groups enabled")
    elif mode in {RLKernelMode.OFF, RLKernelMode.OBSERVE}:
        if selected:
            raise ValueError(f"{mode.value} requires all groups disabled")
    elif mode is RLKernelMode.RELAXED:
        if not selected:
            raise ValueError(
                "relaxed requires enabled groups; use off for the empty set"
            )
        if selected == allowed:
            raise ValueError(
                "relaxed requires a proper subset; use strict for all groups"
            )
    else:
        raise ValueError(
            f"{mode.value} is a legacy mode and does not select operator groups"
        )
    return selected


@dataclass(frozen=True)
class GroupSwitchPlan:
    mode: RLKernelMode
    model_family: ModelFamily
    enabled_groups: frozenset[OperatorGroup]
    preset: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "mode", RLKernelMode(self.mode))
        object.__setattr__(self, "model_family", ModelFamily(self.model_family))
        object.__setattr__(
            self,
            "enabled_groups",
            validate_group_selection(self.enabled_groups, self.mode, self.model_family),
        )
        if self.preset is not None and (
            self.mode is not RLKernelMode.RELAXED
            or GROUP_PRESETS.get(self.preset)
            != (self.model_family, self.enabled_groups)
        ):
            raise ValueError(f"invalid group selection for preset {self.preset!r}")

    @classmethod
    def resolve(
        cls,
        mode: str | RLKernelMode,
        *,
        model_family: str | ModelFamily = ModelFamily.DENSE,
        groups_override: Iterable[str | OperatorGroup] | str | None = None,
        preset: str | None = None,
    ) -> GroupSwitchPlan:
        mode = RLKernelMode(mode)
        family = ModelFamily(model_family)
        if groups_override is not None:
            if mode is RLKernelMode.STRICT or preset is not None:
                raise ValueError(
                    "groups_override is incompatible with strict or a named preset"
                )
            selected = _parse_groups(groups_override)
        elif preset is not None:
            if preset not in GROUP_PRESETS:
                raise ValueError(f"unknown group preset {preset!r}")
            selected = GROUP_PRESETS[preset][1]
        elif mode is RLKernelMode.STRICT:
            selected = MODEL_GROUPS[family]
        elif mode is RLKernelMode.RELAXED:
            raise ValueError("relaxed requires a preset or groups_override")
        else:
            selected = frozenset()
        return cls(mode, family, selected, preset)

    @property
    def fail_on_fallback(self) -> bool:
        return self.mode is RLKernelMode.STRICT

    @property
    def validated(self) -> bool:
        return self.mode is not RLKernelMode.RELAXED or self.preset is not None

    @property
    def bitwise_consistent_eligible(self) -> bool:
        return self.mode is RLKernelMode.STRICT

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode.value,
            "model_family": self.model_family.value,
            "enabled_groups": sorted(group.value for group in self.enabled_groups),
            "preset": self.preset,
            "validated": self.validated,
            "fail_on_fallback": self.fail_on_fallback,
            "bitwise_consistent_eligible": self.bitwise_consistent_eligible,
        }
