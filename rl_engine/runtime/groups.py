# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Symmetric operator-group selection for training and rollout."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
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
MODEL_GROUPS = MappingProxyType({ModelFamily.DENSE: DENSE_GROUPS, ModelFamily.MOE: MOE_GROUPS})
GROUP_DEPENDENCIES = MappingProxyType({G5: frozenset({G2})})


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
        raise ValueError(f"{family.value} does not support {', '.join(sorted(outside))}")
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
            raise ValueError("relaxed requires enabled groups; use off for the empty set")
        if selected == allowed:
            raise ValueError("relaxed requires a proper subset; use strict for all groups")
    else:
        raise ValueError(f"{mode.value} is a legacy mode and does not select operator groups")
    return selected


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
class ProvisionalGroupPreset:
    """Provisional relaxed preset metadata backed by :class:`OperatorGroup` switches.

    Uses :func:`validate_group_selection` as the single source of truth for
    model-family membership, relaxed proper-subset checks, and group
    dependencies (``G5 => G2``). Provisional presets always have
    ``validated=False``, empty or non-final ``error_bounds``, and are never
    reported as bitwise-consistent.
    """

    name: str
    version: str
    model_family: ModelFamily
    rl_kernel_groups: frozenset[OperatorGroup]
    validated: bool = False
    provisional: bool = True
    error_bounds: Mapping[str, float] = field(default_factory=dict)
    source_candidate: str = ""
    source_reference: str = ""
    description: str = ""
    blockers: tuple[str, ...] = ()
    tbd_fields: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        name = str(self.name).strip()
        version = str(self.version).strip()
        if not name:
            raise ValueError("provisional preset name must be non-empty")
        if not version:
            raise ValueError("provisional preset version must be non-empty")
        family = ModelFamily(self.model_family)
        selected = validate_group_selection(self.rl_kernel_groups, RLKernelMode.RELAXED, family)
        bounds = _normalize_error_bounds(self.error_bounds)
        if self.provisional and self.validated:
            raise ValueError(
                f"provisional preset {name!r} must have validated=False until finalized"
            )
        if self.validated and not bounds:
            raise ValueError(f"validated preset {name!r} must declare error_bounds")
        object.__setattr__(self, "name", name)
        object.__setattr__(self, "version", version)
        object.__setattr__(self, "model_family", family)
        object.__setattr__(self, "rl_kernel_groups", selected)
        object.__setattr__(self, "error_bounds", MappingProxyType(bounds))
        object.__setattr__(self, "blockers", tuple(self.blockers))
        object.__setattr__(self, "tbd_fields", tuple(self.tbd_fields))

    @property
    def native_groups(self) -> frozenset[OperatorGroup]:
        return MODEL_GROUPS[self.model_family] - self.rl_kernel_groups

    @property
    def requires_bitwise_consistency(self) -> bool:
        return False

    @property
    def bitwise_claim(self) -> bool:
        return False

    @property
    def group_states(self) -> dict[str, str]:
        ordered = sorted(MODEL_GROUPS[self.model_family], key=lambda group: group.value)
        return {
            group.value: ("rl_kernel" if group in self.rl_kernel_groups else "native")
            for group in ordered
        }

    @property
    def sha256(self) -> str:
        """Canonical SHA-256 fingerprint of the preset identity."""

        canonical = json.dumps(
            {
                "name": self.name,
                "version": self.version,
                "model_family": self.model_family.value,
                "rl_kernel_groups": sorted(group.value for group in self.rl_kernel_groups),
                "native_groups": sorted(group.value for group in self.native_groups),
                "validated": self.validated,
                "error_bounds": dict(self.error_bounds),
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def to_group_switch_plan(self) -> GroupSwitchPlan:
        """Resolve this preset into an executable :class:`GroupSwitchPlan`."""

        return GroupSwitchPlan.resolve(
            RLKernelMode.RELAXED,
            model_family=self.model_family,
            preset=self.name,
        )

    def to_preset_selection_record(self) -> dict[str, Any]:
        """Task 19 B2 ``preset_selection.json`` handoff record."""

        return {
            "schema_version": 1,
            "mode": RLKernelMode.RELAXED.value,
            "preset": {
                "name": self.name,
                "version": self.version,
                "sha256": self.sha256,
                "validated": self.validated,
                "provisional": self.provisional,
                "error_bounds": dict(self.error_bounds),
            },
            "model_family": self.model_family.value,
            "rl_kernel_groups": sorted(group.value for group in self.rl_kernel_groups),
            "native_groups": sorted(group.value for group in self.native_groups),
            "groups": self.group_states,
            "validated": self.validated,
            "requires_bitwise_consistency": self.requires_bitwise_consistency,
            "bitwise_claim": self.bitwise_claim,
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "version": self.version,
            "sha256": self.sha256,
            "model_family": self.model_family.value,
            "rl_kernel_groups": sorted(group.value for group in self.rl_kernel_groups),
            "native_groups": sorted(group.value for group in self.native_groups),
            "groups": self.group_states,
            "validated": self.validated,
            "provisional": self.provisional,
            "error_bounds": dict(self.error_bounds),
            "requires_bitwise_consistency": self.requires_bitwise_consistency,
            "bitwise_claim": self.bitwise_claim,
            "source_candidate": self.source_candidate,
            "source_reference": self.source_reference,
            "description": self.description,
            "blockers": list(self.blockers),
            "tbd_fields": list(self.tbd_fields),
        }


PROVISIONAL_GROUP_PRESETS: Mapping[str, ProvisionalGroupPreset] = MappingProxyType(
    {
        "relaxed-dense-v0": ProvisionalGroupPreset(
            name="relaxed-dense-v0",
            version="0.1.0-provisional",
            model_family=ModelFamily.DENSE,
            rl_kernel_groups=frozenset({G1, G3, G4}),
            validated=False,
            provisional=True,
            error_bounds={},
            source_candidate="no-G5-no-G2",
            source_reference=(
                "RL-Align/RL-Kernel#872 comment 8020761974 (Task 12 H100 r7 preliminary)"
            ),
            description=(
                "Provisional Dense relaxed preset from Task 12 H100 r7 candidate "
                "no-G5-no-G2 (G1/G3/G4 on RL-Kernel, G2/G5 native). Executable via "
                "GroupSwitchPlan / IntegrationPlan.from_mode, but unvalidated with "
                "empty error_bounds until PR #1396, formal Task 12 rerun, and TP4 "
                "verification finalize it."
            ),
            blockers=(
                "PR #1396 (G4 fix) and removal of the 3 local Python-only r7 fixes",
                (
                    "Formal same-revision Task 12 rerun (r7 reused the r5 native "
                    "baseline on 1xH100) to confirm no-G5-no-G2 and establish final "
                    "error_bounds"
                ),
                (
                    "Multi-GPU TP4 (2x4 H100) verification of G5 native behavior "
                    "and step-time overhead"
                ),
                (
                    "Task 19 B2 relaxed launcher wiring (preset_selection.json and "
                    "preset_evidence.json emission, plus arms.py B2 enablement)"
                ),
            ),
            tbd_fields=(
                "error_bounds",
                "validated",
                "step_time_vs_native",
                "multi_gpu_g5_verification",
            ),
        )
    }
)

GROUP_PRESETS: Mapping[str, tuple[ModelFamily, frozenset[OperatorGroup]]] = MappingProxyType(
    {
        "dense-no-g5": (ModelFamily.DENSE, DENSE_GROUPS - {G5}),
        **{
            name: (preset.model_family, preset.rl_kernel_groups)
            for name, preset in PROVISIONAL_GROUP_PRESETS.items()
        },
    }
)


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
            or GROUP_PRESETS.get(self.preset) != (self.model_family, self.enabled_groups)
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
                raise ValueError("groups_override is incompatible with strict or a named preset")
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
        # None of the relaxed group presets declare Task 1 error bounds.
        return self.mode is not RLKernelMode.RELAXED

    @property
    def bitwise_consistent_eligible(self) -> bool:
        return self.mode is RLKernelMode.STRICT

    def to_preset_selection_record(self) -> dict[str, Any]:
        """Build Task 19 B2 ``preset_selection.json`` record for a registered preset."""

        if self.preset is None or self.preset not in PROVISIONAL_GROUP_PRESETS:
            raise ValueError(
                "preset_selection.json metadata is only defined for registered presets; "
                f"got preset={self.preset!r}"
            )
        return PROVISIONAL_GROUP_PRESETS[self.preset].to_preset_selection_record()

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
