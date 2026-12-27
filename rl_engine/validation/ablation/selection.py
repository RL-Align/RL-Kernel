# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Operator-group selection and the default ablation matrix."""

from __future__ import annotations

import hashlib
import importlib
import os
from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import Enum
from types import MappingProxyType
from typing import Any, Iterable, Mapping

from rl_engine.runtime.groups import GROUP_PRESETS as _RUNTIME_GROUP_PRESETS
from rl_engine.runtime.groups import ModelFamily as _RuntimeModelFamily
from rl_engine.validation.ablation._common import canonical_model_sha256, freeze_str_mapping
from rl_engine.validation.cross_config.schema import SerializableModel

__all__ = [
    "ABLATION_CASE_SCHEMA_VERSION",
    "AblationCase",
    "CASE_ENV_VARS",
    "GROUP_DEPENDENCIES",
    "GROUP_ENV_VARS",
    "GROUP_IDS",
    "GROUP_PRESETS",
    "GROUP_SELECTION_SCHEMA_VERSION",
    "GROUP_TO_SUMMARY_UNIT",
    "Granularity",
    "GroupGranularity",
    "GroupSelection",
    "GroupSelectionError",
    "IMPLEMENTATION_VALUES",
    "PROVIDER_STRICT_ENV",
    "RUNTIME_MODE_ENV",
    "UNIT_IDS",
    "UnitGranularity",
    "ablation_case_fingerprint",
    "ablation_case_from_dict",
    "ablation_matrix_fingerprint",
    "build_default_matrix",
    "get_granularity",
    "group_selection_from_dict",
    "selection_case_env",
    "selection_fingerprint",
    "selection_from_environment",
    "selection_runtime_env",
]

GROUP_SELECTION_SCHEMA_VERSION = "ablation.group_selection.v1"
ABLATION_CASE_SCHEMA_VERSION = "ablation.ablation_case.v1"

GROUP_IDS = ("G1", "G2", "G3", "G4", "G5")
UNIT_IDS = ("attention", "ffn", "logp")
IMPLEMENTATION_VALUES = ("rl_kernel", "native")
_MODEL_FAMILIES = ("dense",)

GROUP_DEPENDENCIES = MappingProxyType({"G5": frozenset({"G2"})})
GROUP_TO_SUMMARY_UNIT = MappingProxyType({"attention": "G3", "ffn": "G2", "logp": "G4"})
GROUP_PRESETS = MappingProxyType(
    {
        name: frozenset(group.value for group in groups)
        for name, (family, groups) in _RUNTIME_GROUP_PRESETS.items()
        if family is _RuntimeModelFamily.DENSE
    }
)

CASE_ENV_VARS = MappingProxyType(
    {
        "attention": "RL_KERNEL_ATTENTION_CASE",
        "ffn": "RL_KERNEL_FFN_CASE",
        "logp": "RL_KERNEL_LOGP_CASE",
    }
)
GROUP_ENV_VARS = MappingProxyType(
    {
        "groups": "RL_KERNEL_GROUPS",
        "mode": "RL_KERNEL_GROUP_MODE",
        "model_family": "RL_KERNEL_MODEL_FAMILY",
        "preset": "RL_KERNEL_PRESET",
        "validated": "RL_KERNEL_GROUPS_VALIDATED",
    }
)
RUNTIME_MODE_ENV = "RL_KERNEL_MODE"
PROVIDER_STRICT_ENV = "VIME_RL_KERNEL_STRICT"

_CATEGORY_VALUES = (
    "native-baseline",
    "strict",
    "single-group",
    "leave-one-out",
    "custom",
)

_UPSTREAM_IMPLEMENTATION_MAP = MappingProxyType(
    {
        "production": "native",
        "native": "native",
        "rl_kernel": "rl_kernel",
    }
)

_CONSISTENCY_MODES = frozenset({"off", "observe", "strict", "relaxed"})


class GroupSelectionError(ValueError):
    """A group selection is malformed or violates coupling constraints."""


class Granularity(ABC):
    """Polymorphic interface for group-level and unit-level ablation granularities."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Canonical granularity name."""

    @property
    @abstractmethod
    def keys(self) -> tuple[str, ...]:
        """Ordered unit or operator-group keys for this granularity."""

    @abstractmethod
    def validate(self, states: Mapping[str, str], *, preset: str | None = None) -> None:
        """Validate states and preset constraints for this granularity."""

    @abstractmethod
    def to_unit_states(self, states: Mapping[str, str]) -> dict[str, str]:
        """Project states onto the three summary unit keys (attention, ffn, logp)."""

    @abstractmethod
    def runtime_env(
        self,
        selection: GroupSelection,
        *,
        observe_when_native: bool = False,
    ) -> dict[str, str]:
        """Build the full runtime environment mapping for a selection."""

    @abstractmethod
    def decode_env(self, env: Mapping[str, str]) -> GroupSelection:
        """Reconstruct a GroupSelection from environment variables."""

    @abstractmethod
    def default_matrix(self, *, include_g5: bool = True) -> tuple[AblationCase, ...]:
        """Build the default ablation matrix for this granularity."""

    def is_no_op_unit(self, key: str, entry: Mapping[str, Any]) -> bool:
        """Return whether a readback entry represents an explicit single-GPU no-op."""

        del key, entry
        return False

    def _validate_base_states(self, states: Mapping[str, str]) -> set[str]:
        if not isinstance(states, Mapping):
            raise GroupSelectionError("units must be a mapping")
        if set(states) != set(self.keys):
            raise GroupSelectionError(
                f"a {self.name}-granularity selection must define exactly "
                + ", ".join(self.keys)
                + f"; got {sorted(states)}"
            )
        enabled: set[str] = set()
        for key in self.keys:
            value = states[key]
            if not isinstance(value, str) or value not in IMPLEMENTATION_VALUES:
                raise GroupSelectionError(
                    f"{self.name} {key!r} must be one of "
                    + ", ".join(IMPLEMENTATION_VALUES)
                    + f"; got {value!r}"
                )
            if value == "rl_kernel":
                enabled.add(key)
        return enabled

    def _base_runtime_env(
        self,
        selection: GroupSelection,
        *,
        observe_when_native: bool = False,
    ) -> dict[str, str]:
        mode = selection.mode_name(observe_when_native=observe_when_native)
        env = selection_case_env(selection)
        env[RUNTIME_MODE_ENV] = mode
        env[PROVIDER_STRICT_ENV] = "1" if selection.is_strict() else "0"
        return env


class GroupGranularity(Granularity):
    """Dense G1-G5 operator-group granularity with coupling and preset rules."""

    @property
    def name(self) -> str:
        return "group"

    @property
    def keys(self) -> tuple[str, ...]:
        return GROUP_IDS

    def validate(self, states: Mapping[str, str], *, preset: str | None = None) -> None:
        enabled = self._validate_base_states(states)
        for dependent, required in GROUP_DEPENDENCIES.items():
            if dependent in enabled:
                missing = sorted(required - enabled)
                if missing:
                    raise GroupSelectionError(f"{dependent} requires {', '.join(missing)}")
        if preset is not None:
            if preset not in GROUP_PRESETS:
                raise GroupSelectionError(f"unknown group preset {preset!r}")
            expected = GROUP_PRESETS[preset]
            if frozenset(enabled) != expected:
                raise GroupSelectionError(
                    f"preset {preset!r} requires relaxed group set {sorted(expected)}; "
                    f"got {sorted(enabled)}"
                )

    def to_unit_states(self, states: Mapping[str, str]) -> dict[str, str]:
        self._validate_base_states(states)
        return {unit: states[group_key] for unit, group_key in GROUP_TO_SUMMARY_UNIT.items()}

    def runtime_env(
        self,
        selection: GroupSelection,
        *,
        observe_when_native: bool = False,
    ) -> dict[str, str]:
        env = self._base_runtime_env(selection, observe_when_native=observe_when_native)
        enabled = selection.enabled_groups()
        env.update(
            {
                GROUP_ENV_VARS["groups"]: ",".join(enabled) if enabled else "none",
                GROUP_ENV_VARS["mode"]: env[RUNTIME_MODE_ENV],
                GROUP_ENV_VARS["model_family"]: selection.model_family,
                GROUP_ENV_VARS["validated"]: "true" if selection.validated else "false",
            }
        )
        # Always pin the preset var so applying this plan over a host environment
        # clears any stale RL_KERNEL_PRESET left there; the empty value decodes
        # back to preset=None, so the leak cannot flip the decoded selection.
        env[GROUP_ENV_VARS["preset"]] = selection.preset if selection.preset is not None else ""
        return env

    def decode_env(self, env: Mapping[str, Any]) -> GroupSelection:
        mode_key = GROUP_ENV_VARS["mode"]
        raw_mode = _require_non_empty_env_str(env, mode_key)
        mode = raw_mode.strip().lower()
        if mode not in _CONSISTENCY_MODES:
            raise GroupSelectionError(f"unsupported {mode_key} {raw_mode!r}")

        groups_key = GROUP_ENV_VARS["groups"]
        raw_groups = _require_non_empty_env_str(env, groups_key)
        stripped_groups = raw_groups.strip()
        if stripped_groups.lower() == "none":
            enabled_groups: tuple[str, ...] = ()
        else:
            tokens = [token.strip() for token in stripped_groups.split(",")]
            if any(not token for token in tokens):
                raise GroupSelectionError(
                    f"{groups_key} contains empty group entry: {raw_groups!r}"
                )
            enabled_groups = tuple(tokens)

        model_family = (
            _require_env_str(env, GROUP_ENV_VARS["model_family"], default="dense").strip().lower()
        )
        preset_key = GROUP_ENV_VARS["preset"]
        if preset_key in env:
            raw_preset = _require_env_str(env, preset_key, default="")
            preset: str | None = raw_preset.strip() or None
        else:
            preset = None

        selection = GroupSelection.from_groups(
            enabled_groups,
            preset=preset,
            model_family=model_family,
        )
        allowed_modes = {"off", "observe"} if selection.is_native() else {selection.mode_name()}
        if mode not in allowed_modes:
            raise GroupSelectionError(
                f"{mode_key}={mode!r} conflicts with groups {selection.enabled_groups()}"
            )

        validated_key = GROUP_ENV_VARS["validated"]
        if validated_key in env:
            raw_validated = _require_env_str(env, validated_key, default="").strip().lower()
            if raw_validated not in {"true", "false"}:
                raise GroupSelectionError(
                    f"{validated_key} must be 'true' or 'false'; got {raw_validated!r}"
                )
            if (raw_validated == "true") != selection.validated:
                raise GroupSelectionError(
                    f"{validated_key}={raw_validated!r} conflicts with selection "
                    f"validated={selection.validated}"
                )
        return selection

    def default_matrix(self, *, include_g5: bool = True) -> tuple[AblationCase, ...]:
        if include_g5:
            cases = [
                _group_case(
                    "native",
                    (),
                    "native-baseline",
                    "every operator group native on both sides; the reference row",
                ),
                _group_case(
                    "strict",
                    GROUP_IDS,
                    "strict",
                    "every operator group on RL-Kernel; the strict zero row",
                ),
                *[
                    _group_case(
                        f"only-{group}",
                        (group,),
                        "single-group",
                        f"only {group} on RL-Kernel against native baseline",
                    )
                    for group in ("G1", "G2", "G3", "G4")
                ],
                _group_case(
                    "strict-no-G1",
                    ("G2", "G3", "G4", "G5"),
                    "leave-one-out",
                    "strict with G1 left native",
                ),
                _group_case(
                    "strict-no-G3",
                    ("G1", "G2", "G4", "G5"),
                    "leave-one-out",
                    "strict with G3 left native",
                ),
                _group_case(
                    "strict-no-G4",
                    ("G1", "G2", "G3", "G5"),
                    "leave-one-out",
                    "strict with G4 left native",
                ),
                _group_case(
                    "strict-no-G5",
                    ("G1", "G2", "G3", "G4"),
                    "leave-one-out",
                    "strict with G5 left native (dense-no-g5)",
                    preset="dense-no-g5",
                ),
                _group_case(
                    "no-G5-no-G2",
                    ("G1", "G3", "G4"),
                    "leave-one-out",
                    "dense-no-g5 with G2 left native (isolates G2 without violating G5 => G2)",
                ),
            ]
        else:
            no_g5 = ("G1", "G2", "G3", "G4")
            cases = [
                _group_case(
                    "native",
                    (),
                    "native-baseline",
                    "every operator group native on both sides; the reference row",
                ),
                _group_case(
                    "dense-no-g5",
                    no_g5,
                    "custom",
                    "single-GPU dense preset with G1-G4 enabled and G5 native",
                    preset="dense-no-g5",
                ),
                *[
                    _group_case(
                        f"only-{group}",
                        (group,),
                        "single-group",
                        f"only {group} on RL-Kernel against native baseline",
                    )
                    for group in no_g5
                ],
                *[
                    _group_case(
                        f"no-G5-no-{group}",
                        tuple(item for item in no_g5 if item != group),
                        "leave-one-out",
                        f"dense-no-g5 with {group} left native",
                    )
                    for group in no_g5
                ],
            ]
        _require_unique_case_ids(cases)
        return tuple(cases)

    def is_no_op_unit(self, key: str, entry: Mapping[str, Any]) -> bool:
        if key != "G5" or not isinstance(entry, Mapping):
            return False
        call_count = entry.get("call_count")
        tp_world = entry.get("tp_world")
        cp_world = entry.get("cp_world")
        return (
            entry.get("actual_backend") == "none"
            and isinstance(call_count, int)
            and not isinstance(call_count, bool)
            and call_count == 0
            and not entry.get("fallback")
            and isinstance(tp_world, int)
            and not isinstance(tp_world, bool)
            and tp_world == 1
            and isinstance(cp_world, int)
            and not isinstance(cp_world, bool)
            and cp_world == 1
        )


class UnitGranularity(Granularity):
    """Legacy 3-unit granularity (attention, ffn, logp)."""

    @property
    def name(self) -> str:
        return "unit"

    @property
    def keys(self) -> tuple[str, ...]:
        return UNIT_IDS

    def validate(self, states: Mapping[str, str], *, preset: str | None = None) -> None:
        self._validate_base_states(states)
        if preset is not None:
            raise GroupSelectionError(f"preset is not supported for {self.name!r} granularity")

    def to_unit_states(self, states: Mapping[str, str]) -> dict[str, str]:
        self._validate_base_states(states)
        return {unit: states[unit] for unit in UNIT_IDS}

    def runtime_env(
        self,
        selection: GroupSelection,
        *,
        observe_when_native: bool = False,
    ) -> dict[str, str]:
        return self._base_runtime_env(selection, observe_when_native=observe_when_native)

    def decode_env(self, env: Mapping[str, Any]) -> GroupSelection:
        units: dict[str, str] = {}
        for unit in UNIT_IDS:
            case_key = CASE_ENV_VARS[unit]
            case_id = _require_env_str(env, case_key, default="P/P").strip().upper()
            if case_id not in {"R/R", "P/P"}:
                raise GroupSelectionError(
                    f"{case_key} must be R/R or P/P for a symmetric selection; got {case_id!r}"
                )
            units[unit] = "rl_kernel" if case_id == "R/R" else "native"
        return GroupSelection.from_units(units)

    def default_matrix(self, *, include_g5: bool = True) -> tuple[AblationCase, ...]:
        del include_g5
        native = dict.fromkeys(UNIT_IDS, "native")
        strict = dict.fromkeys(UNIT_IDS, "rl_kernel")
        cases = [
            AblationCase(
                case_id="native",
                selection=GroupSelection.from_units(native),
                category="native-baseline",
                description="every unit native on both sides; the reference row",
            ),
            AblationCase(
                case_id="strict",
                selection=GroupSelection.from_units(strict),
                category="strict",
                description="every unit on the RL-Kernel implementation; the zero row",
            ),
        ]
        for unit in UNIT_IDS:
            single = dict(native)
            single[unit] = "rl_kernel"
            cases.append(
                AblationCase(
                    case_id=f"only-{unit}",
                    selection=GroupSelection.from_units(single),
                    category="single-group",
                    description=f"only {unit} on the RL-Kernel implementation",
                )
            )
        for unit in UNIT_IDS:
            without = dict(strict)
            without[unit] = "native"
            cases.append(
                AblationCase(
                    case_id=f"strict-no-{unit}",
                    selection=GroupSelection.from_units(without),
                    category="leave-one-out",
                    description=f"strict with {unit} left native",
                )
            )
        _require_unique_case_ids(cases)
        return tuple(cases)


_GRANULARITIES: Mapping[str, Granularity] = MappingProxyType(
    {
        "group": GroupGranularity(),
        "unit": UnitGranularity(),
    }
)


def get_granularity(name: str) -> Granularity:
    """Return the singleton Granularity instance for 'group' or 'unit'."""

    try:
        return _GRANULARITIES[name]
    except KeyError as exc:
        raise GroupSelectionError("granularity must be 'unit' or 'group'") from exc


@dataclass(frozen=True)
class GroupSelection(SerializableModel):
    """Symmetric per-group or per-unit implementation selection for one ablation case."""

    units: Mapping[str, str]
    granularity: str = "unit"
    model_family: str = "dense"
    preset: str | None = None
    schema_version: str = GROUP_SELECTION_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != GROUP_SELECTION_SCHEMA_VERSION:
            raise GroupSelectionError("unsupported GroupSelection schema_version")
        if self.model_family not in _MODEL_FAMILIES:
            raise GroupSelectionError(
                f"model_family must be one of {_MODEL_FAMILIES}; got {self.model_family!r}"
            )
        granularity = get_granularity(self.granularity)
        granularity.validate(self.units, preset=self.preset)
        frozen_units = freeze_str_mapping({key: self.units[key] for key in granularity.keys})
        object.__setattr__(self, "units", frozen_units)

    @property
    def _granularity(self) -> Granularity:
        return get_granularity(self.granularity)

    @classmethod
    def from_groups(
        cls,
        enabled_groups: Iterable[str],
        *,
        preset: str | None = None,
        model_family: str = "dense",
    ) -> GroupSelection:
        if isinstance(enabled_groups, (str, bytes)):
            raise GroupSelectionError("enabled_groups must be an iterable of group ids, not str")
        enabled: set[str] = set()
        for item in enabled_groups:
            if not isinstance(item, str):
                raise GroupSelectionError(f"group id must be str; got {item!r}")
            normalized = item.strip().upper()
            if normalized not in GROUP_IDS:
                raise GroupSelectionError(f"unknown group {item!r}; expected one of {GROUP_IDS}")
            if normalized in enabled:
                raise GroupSelectionError(f"duplicate group {normalized!r}")
            enabled.add(normalized)
        units = {group: ("rl_kernel" if group in enabled else "native") for group in GROUP_IDS}
        return cls(
            units=units,
            granularity="group",
            model_family=model_family,
            preset=preset,
        )

    @classmethod
    def from_units(cls, units: Mapping[str, str]) -> GroupSelection:
        if not isinstance(units, Mapping):
            raise GroupSelectionError("units must be a mapping")
        return cls(units=dict(units), granularity="unit")

    @classmethod
    def from_group_switch_plan(cls, plan: Any) -> GroupSelection:
        raw_groups = getattr(plan, "enabled_groups", None)
        if callable(raw_groups):
            raw_groups = raw_groups()
        if raw_groups is None:
            raise GroupSelectionError("group switch plan must expose enabled_groups")
        groups = [_unwrap_enum_str(item) for item in raw_groups]
        preset, model_family = _unwrap_plan_meta(plan)
        return cls.from_groups(groups, preset=preset, model_family=model_family)

    @classmethod
    def from_consistency_selection(cls, plan: Any) -> GroupSelection:
        raw_groups = getattr(plan, "groups", None)
        if not isinstance(raw_groups, Mapping):
            raise GroupSelectionError("consistency selection must expose a groups mapping")
        translated: dict[str, str] = {}
        for raw_key, raw_val in raw_groups.items():
            key = _unwrap_enum_str(raw_key).strip()
            impl_raw = _unwrap_enum_str(raw_val).strip()
            impl = _UPSTREAM_IMPLEMENTATION_MAP.get(impl_raw)
            if impl is None:
                raise GroupSelectionError(
                    f"unsupported consistency implementation {impl_raw!r} for {key!r}"
                )
            translated[key] = impl

        preset, model_family = _unwrap_plan_meta(plan)
        upper_keys = {key.upper(): val for key, val in translated.items()}
        lower_keys = {key.lower(): val for key, val in translated.items()}
        if len(upper_keys) == len(translated) and set(upper_keys) == set(GROUP_IDS):
            result = cls(
                units=upper_keys,
                granularity="group",
                model_family=model_family,
                preset=preset,
            )
        elif len(lower_keys) == len(translated) and set(lower_keys) == set(UNIT_IDS):
            result = cls(
                units=lower_keys,
                granularity="unit",
                model_family=model_family,
                preset=preset,
            )
        else:
            raise GroupSelectionError(
                f"consistency selection keys {sorted(translated)} match neither "
                f"{GROUP_IDS} nor {UNIT_IDS}"
            )

        raw_mode = getattr(plan, "mode", None)
        if raw_mode is not None:
            mode = _unwrap_enum_str(raw_mode).strip().lower()
            if mode not in _CONSISTENCY_MODES:
                raise GroupSelectionError(f"unsupported consistency mode {raw_mode!r}")
            allowed_modes = {"off", "observe"} if result.is_native() else {result.mode_name()}
            if mode not in allowed_modes:
                raise GroupSelectionError(
                    f"consistency mode {mode!r} conflicts with groups {result.enabled_groups()}"
                )
        return result

    def implementation_for(self, key: str) -> str:
        try:
            return self.units[key]
        except KeyError as exc:
            raise GroupSelectionError(f"unknown {self.granularity} key {key!r}") from exc

    def is_strict(self) -> bool:
        return all(value == "rl_kernel" for value in self.units.values())

    def is_native(self) -> bool:
        return all(value == "native" for value in self.units.values())

    def mode_name(self, *, observe_when_native: bool = False) -> str:
        if self.is_strict():
            return "strict"
        if self.is_native():
            return "observe" if observe_when_native else "off"
        return "relaxed"

    @property
    def validated(self) -> bool:
        # A named selection alone carries no numerical error bounds.
        return self.is_strict() or self.is_native()

    def enabled_groups(self) -> tuple[str, ...]:
        return tuple(
            key for key in self._granularity.keys if self.implementation_for(key) == "rl_kernel"
        )

    def native_groups(self) -> tuple[str, ...]:
        return tuple(
            key for key in self._granularity.keys if self.implementation_for(key) == "native"
        )

    def summary_unit_selection(self) -> GroupSelection:
        if self.granularity == "unit":
            return self
        return GroupSelection(
            units=self._granularity.to_unit_states(self.units),
            granularity="unit",
            model_family=self.model_family,
        )

    def unit_case(self, unit: str) -> str:
        if unit in self.units:
            return _encode_unit_case(self.units[unit])
        unit_states = self._granularity.to_unit_states(self.units)
        if unit in unit_states:
            return _encode_unit_case(unit_states[unit])
        raise GroupSelectionError(f"unknown {self.granularity} key {unit!r}")

    def to_group_switch_plan(self, plan_cls: Any = None) -> Any:
        if self.granularity != "group":
            raise GroupSelectionError("to_group_switch_plan requires group granularity")
        if plan_cls is None:
            try:
                groups_mod = importlib.import_module("rl_engine.runtime.groups")
            except ImportError as exc:
                raise ImportError("rl_engine.runtime.groups is not available in this tree") from exc
            plan_cls = getattr(groups_mod, "GroupSwitchPlan", None)
            if plan_cls is None or getattr(plan_cls, "resolve", None) is None:
                raise ImportError(
                    "rl_engine.runtime.groups.GroupSwitchPlan.resolve is not available"
                )
        resolve_fn = getattr(plan_cls, "resolve", None)
        if not callable(resolve_fn):
            raise GroupSelectionError("plan_cls must expose a callable resolve method")

        mode = self.mode_name()
        kwargs: dict[str, Any] = {"model_family": self.model_family}
        if self.preset is not None:
            kwargs["preset"] = self.preset
        elif mode == "relaxed":
            kwargs["groups_override"] = self.enabled_groups()
        return resolve_fn(mode, **kwargs)


@dataclass(frozen=True)
class AblationCase(SerializableModel):
    """One row of the ablation matrix: a selection plus why it exists."""

    case_id: str
    selection: GroupSelection
    category: str
    description: str = ""
    schema_version: str = ABLATION_CASE_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != ABLATION_CASE_SCHEMA_VERSION:
            raise GroupSelectionError("unsupported AblationCase schema_version")
        if not self.case_id or "/" in self.case_id or self.case_id in {".", ".."}:
            raise GroupSelectionError("case_id must be a single non-empty path component")
        if self.category not in _CATEGORY_VALUES:
            raise GroupSelectionError("category must be one of " + ", ".join(_CATEGORY_VALUES))
        if not isinstance(self.selection, GroupSelection):
            raise GroupSelectionError("selection must be a GroupSelection")


def _unwrap_enum_str(value: Any) -> str:
    if isinstance(value, Enum):
        value = value.value
    if not isinstance(value, str):
        raise GroupSelectionError(f"expected str or str Enum; got {value!r}")
    return value


def _unwrap_plan_meta(plan: Any) -> tuple[str | None, str]:
    raw_preset = getattr(plan, "preset", None)
    preset = _unwrap_enum_str(raw_preset).strip() if raw_preset is not None else None
    if preset == "":
        preset = None
    raw_family = getattr(plan, "model_family", "dense")
    model_family = (
        _unwrap_enum_str(raw_family).strip().lower() if raw_family is not None else "dense"
    )
    return preset, model_family


def _encode_unit_case(implementation: str) -> str:
    return "R/R" if implementation == "rl_kernel" else "P/P"


def _group_case(
    case_id: str,
    enabled: Iterable[str],
    category: str,
    description: str,
    *,
    preset: str | None = None,
) -> AblationCase:
    return AblationCase(
        case_id=case_id,
        selection=GroupSelection.from_groups(enabled, preset=preset),
        category=category,
        description=description,
    )


def _require_unique_case_ids(cases: Iterable[AblationCase]) -> None:
    seen: set[str] = set()
    for case in cases:
        if case.case_id in seen:
            raise GroupSelectionError(f"duplicate case_id {case.case_id!r}")
        seen.add(case.case_id)


def selection_fingerprint(selection: GroupSelection) -> str:
    """Content digest of a selection, independent of the case that carries it."""

    return canonical_model_sha256(selection)


def ablation_case_fingerprint(case: AblationCase) -> str:
    """Content digest of a case, covering the selection and its category."""

    return canonical_model_sha256(case)


def ablation_matrix_fingerprint(cases: Iterable[AblationCase]) -> str:
    """Content digest of a whole matrix, in the order cases will run."""

    fingerprints = [ablation_case_fingerprint(case) for case in cases]
    return hashlib.sha256("\n".join(fingerprints).encode("utf-8")).hexdigest()


def selection_case_env(selection: GroupSelection) -> dict[str, str]:
    """The three summary RL_KERNEL_*_CASE variables for this selection."""

    unit_states = selection._granularity.to_unit_states(selection.units)
    return {CASE_ENV_VARS[unit]: _encode_unit_case(unit_states[unit]) for unit in UNIT_IDS}


def selection_runtime_env(
    selection: GroupSelection,
    *,
    observe_when_native: bool = False,
) -> dict[str, str]:
    """Full runtime environment for a scored process across both granularities."""

    return selection._granularity.runtime_env(
        selection,
        observe_when_native=observe_when_native,
    )


def _require_env_str(env: Mapping[str, Any], key: str, *, default: str) -> str:
    if key not in env:
        return default
    value = env[key]
    if not isinstance(value, str):
        raise GroupSelectionError(f"{key} must be a string; got {type(value).__name__}")
    return value


def _require_non_empty_env_str(env: Mapping[str, Any], key: str) -> str:
    if key not in env:
        raise GroupSelectionError(f"{key} must be set and non-empty when group env is active")
    value = env[key]
    if not isinstance(value, str):
        raise GroupSelectionError(f"{key} must be a string; got {type(value).__name__}")
    if not value.strip():
        raise GroupSelectionError(f"{key} must be set and non-empty when group env is active")
    return value


def selection_from_environment(
    environment: Mapping[str, Any] | None = None,
) -> GroupSelection:
    """Rebuild the selection a process saw, prioritizing group env vars."""

    if environment is not None and not isinstance(environment, Mapping):
        raise GroupSelectionError(
            f"environment must be a mapping; got {type(environment).__name__}"
        )
    source: Mapping[str, Any] = os.environ if environment is None else dict(environment)
    is_group = any(key in source for key in (GROUP_ENV_VARS["groups"], GROUP_ENV_VARS["mode"]))
    return get_granularity("group" if is_group else "unit").decode_env(source)


def group_selection_from_dict(payload: Mapping[str, Any]) -> GroupSelection:
    if not isinstance(payload, Mapping):
        raise GroupSelectionError("group selection must be a JSON object")
    try:
        units = payload["units"]
        if not isinstance(units, Mapping):
            raise GroupSelectionError("group selection units must be a JSON object")
        return GroupSelection(
            units=dict(units),
            granularity=payload.get("granularity", "unit"),
            model_family=payload.get("model_family", "dense"),
            preset=payload.get("preset", None),
            schema_version=payload.get("schema_version", ""),
        )
    except KeyError as exc:
        raise GroupSelectionError(f"group selection is missing key {exc.args[0]!r}") from exc
    except (TypeError, ValueError) as exc:
        raise GroupSelectionError(f"group selection is malformed: {exc}") from exc


def ablation_case_from_dict(payload: Mapping[str, Any]) -> AblationCase:
    if not isinstance(payload, Mapping):
        raise GroupSelectionError("ablation case must be a JSON object")
    try:
        return AblationCase(
            case_id=payload["case_id"],
            selection=group_selection_from_dict(payload["selection"]),
            category=payload["category"],
            description=payload.get("description", ""),
            schema_version=payload.get("schema_version", ""),
        )
    except KeyError as exc:
        raise GroupSelectionError(f"ablation case is missing key {exc.args[0]!r}") from exc
    except (TypeError, ValueError) as exc:
        raise GroupSelectionError(f"ablation case is malformed: {exc}") from exc


def build_default_matrix(
    *,
    granularity: str = "group",
    include_g5: bool = True,
) -> tuple[AblationCase, ...]:
    """Return the default ablation matrix for group (G1-G5) or legacy unit granularity."""

    return get_granularity(granularity).default_matrix(include_g5=include_g5)
