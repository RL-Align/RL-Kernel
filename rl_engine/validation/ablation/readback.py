# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Readback evidence aggregation and strict validation for fixed-input ablation."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, Callable, Mapping, Optional, Sequence

from rl_engine.validation.ablation._common import (
    freeze_json_value,
    read_json_object,
)
from rl_engine.validation.ablation.selection import (
    GROUP_TO_SUMMARY_UNIT,
    GroupSelection,
    get_granularity,
)
from rl_engine.validation.cross_config.schema import ScoreSide, SerializableModel

__all__ = [
    "EXPECTED_PROMPT_LOGP_ROUTE",
    "READBACK_EVIDENCE_SCHEMA_VERSION",
    "REQUIRED_GROUP_SUBPATHS",
    "ReadbackCollector",
    "ReadbackEvidence",
    "ReadbackPolicy",
    "ReadbackVerificationError",
    "STRICT_BACKEND_PREFIXES",
]

READBACK_EVIDENCE_SCHEMA_VERSION = "ablation.readback_evidence.v1"
STRICT_BACKEND_PREFIXES = ("rlkernel.", "pytorch-vocab-parallel-logp")
EXPECTED_PROMPT_LOGP_ROUTE = "rlkernel.prompt_selected_logp"

REQUIRED_GROUP_SUBPATHS: Mapping[str, tuple[str, ...]] = MappingProxyType(
    {
        "G1": ("rmsnorm", "rope"),
        "G2": ("qkv_proj", "o_proj", "ffn"),
        "G3": ("attention_core",),
        "G4": ("lm_head", "selected_logp"),
    }
)

_FALLBACK_TRUTHY_KEYS = frozenset(
    {"fallback", "fallback_used", "used_fallback", "split_kv_fallback"}
)
_TRITON_TRUTHY_KEYS = frozenset({"triton_used", "uses_triton"})
_TRITON_FIELD_KEYS = frozenset(
    {"actual_backend", "backend", "backend_id", "installed_hooks", "provider", "kernel"}
)
_TRITON_CONTAINER_KEYS = frozenset({"subpaths", "provenance"})


class ReadbackVerificationError(RuntimeError):
    """Strict readback verification failed."""


def _is_truthy_flag(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return value != 0
    if isinstance(value, str):
        return value.strip().lower() not in ("", "0", "false", "no", "none")
    return value is not None


def _contains_triton_in_field(value: Any) -> bool:
    if isinstance(value, str):
        return "triton" in value.lower()
    if isinstance(value, Mapping):
        return any(_contains_triton_in_field(item) for item in value.values())
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        return any(_contains_triton_in_field(item) for item in value)
    return False


def _contains_triton(mapping: Mapping[str, Any]) -> bool:
    for key, item in mapping.items():
        normalized = str(key).strip().lower()
        if normalized in _TRITON_TRUTHY_KEYS:
            if _is_truthy_flag(item):
                return True
            continue
        if normalized in _TRITON_FIELD_KEYS:
            if _contains_triton_in_field(item):
                return True
            continue
        if normalized in _TRITON_CONTAINER_KEYS and isinstance(item, Mapping):
            if normalized == "subpaths":
                for sub_entry in item.values():
                    if isinstance(sub_entry, Mapping) and _contains_triton(sub_entry):
                        return True
            elif _contains_triton(item):
                return True
    return False


def _contains_fallback(value: Any) -> bool:
    if isinstance(value, Mapping):
        for key, item in value.items():
            normalized = str(key).strip().lower()
            if normalized in _FALLBACK_TRUTHY_KEYS and _is_truthy_flag(item):
                return True
            if _contains_fallback(item):
                return True
        return False
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        return any(_contains_fallback(item) for item in value)
    return False


def _coerce_int(value: Any, default: int) -> int:
    if value is None or isinstance(value, bool):
        return default
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _extract_backend(entry: Mapping[str, Any], *, prefer: str) -> str:
    if prefer == "groups":
        raw = entry.get("actual_backend") or entry.get("backend_id") or entry.get("backend") or ""
    else:
        raw = entry.get("backend_id") or entry.get("actual_backend") or entry.get("backend") or ""
    return str(raw).strip()


def _is_init_only_entry(
    entry: Mapping[str, Any],
    *,
    backend: str,
    call_count: int,
    entry_fallback: bool,
    entry_triton: bool,
) -> bool:
    if call_count != 0 or backend not in ("unobserved", "") or entry_fallback or entry_triton:
        return False
    if str(entry.get("fallback_reason") or "").strip():
        return False
    subpaths = entry.get("subpaths")
    if isinstance(subpaths, Mapping):
        for sub_entry in subpaths.values():
            if not isinstance(sub_entry, Mapping):
                return False
            sub_backend = _extract_backend(sub_entry, prefer="groups")
            sub_count = _coerce_int(sub_entry.get("call_count"), 0)
            sub_fb = _contains_fallback(sub_entry) or bool(
                str(sub_entry.get("fallback_reason") or "").strip()
            )
            sub_triton = _contains_triton(sub_entry)
            if not _is_init_only_entry(
                sub_entry,
                backend=sub_backend,
                call_count=sub_count,
                entry_fallback=sub_fb,
                entry_triton=sub_triton,
            ):
                return False
    return True


@dataclass(frozen=True)
class ReadbackPolicy:
    """Injectable strictness policy for readback aggregation and verification."""

    strict_backend_prefixes: tuple[str, ...] = STRICT_BACKEND_PREFIXES
    no_op_predicate: Optional[Callable[[str, Mapping[str, Any]], bool]] = None
    required_group_subpaths: Mapping[str, tuple[str, ...]] = REQUIRED_GROUP_SUBPATHS
    expected_prompt_logp_route: str = EXPECTED_PROMPT_LOGP_ROUTE

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "strict_backend_prefixes",
            tuple(str(prefix) for prefix in self.strict_backend_prefixes),
        )
        frozen_subpaths = MappingProxyType(
            {
                str(group): tuple(str(name) for name in subpaths)
                for group, subpaths in self.required_group_subpaths.items()
            }
        )
        object.__setattr__(self, "required_group_subpaths", frozen_subpaths)

    def resolve_no_op_predicate(
        self, selection: GroupSelection
    ) -> Callable[[str, Mapping[str, Any]], bool]:
        if self.no_op_predicate is not None:
            return self.no_op_predicate
        return get_granularity(selection.granularity).is_no_op_unit


@dataclass(frozen=True)
class _AggregatedReadback:
    files: tuple[str, ...]
    frameworks: tuple[str, ...]
    runtime_granularity: str
    group_readback_degraded: bool
    deviated_from_preset: bool
    fallbacks: tuple[Mapping[str, Any], ...]
    fallback_detected: bool
    load_errors: tuple[str, ...]
    counts: Mapping[str, int]
    backends: Mapping[str, tuple[str, ...]]
    operator_counts: Mapping[str, int]
    operator_backends: Mapping[str, tuple[str, ...]]
    triton_units: frozenset[str]
    top_level_triton: bool
    subpath_seen: frozenset[tuple[str, str]]
    subpath_counts: Mapping[tuple[str, str], int]
    subpath_backends: Mapping[tuple[str, str], tuple[str, ...]]
    triton_subpaths: frozenset[tuple[str, str]]
    g5_noop_seen: bool
    g5_noop_disqualified: bool


@dataclass(frozen=True)
class ReadbackEvidence(SerializableModel):
    """Aggregated, validated runtime readback evidence for one scoring side."""

    side: str
    framework: str
    files: tuple[str, ...]
    runtime_granularity: str
    group_readback_degraded: bool
    per_unit_backends: Mapping[str, tuple[str, ...]]
    per_unit_call_counts: Mapping[str, int]
    fallbacks: tuple[Mapping[str, Any], ...]
    fallback_detected: bool
    deviated_from_preset: bool
    missing_requested_units: tuple[str, ...]
    errors: tuple[str, ...]
    valid: bool
    unverified_strict: bool
    prompt_logp_evidence: Optional[Mapping[str, Any]] = None
    schema_version: str = READBACK_EVIDENCE_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != READBACK_EVIDENCE_SCHEMA_VERSION:
            raise ValueError("unsupported ReadbackEvidence schema_version")
        if self.side not in (ScoreSide.ROLLOUT.value, ScoreSide.TRAINING.value):
            raise ValueError(f"side must be 'rollout' or 'training'; got {self.side!r}")
        if self.runtime_granularity not in ("group", "unit", "none", "mixed"):
            raise ValueError(f"unsupported runtime_granularity {self.runtime_granularity!r}")
        object.__setattr__(self, "files", tuple(str(name) for name in self.files))
        object.__setattr__(self, "group_readback_degraded", bool(self.group_readback_degraded))
        object.__setattr__(
            self,
            "per_unit_backends",
            MappingProxyType(
                {
                    str(unit): tuple(str(backend) for backend in backends)
                    for unit, backends in self.per_unit_backends.items()
                }
            ),
        )
        object.__setattr__(
            self,
            "per_unit_call_counts",
            MappingProxyType(
                {str(unit): int(count) for unit, count in self.per_unit_call_counts.items()}
            ),
        )
        object.__setattr__(
            self,
            "fallbacks",
            tuple(freeze_json_value(dict(item)) for item in self.fallbacks),
        )
        object.__setattr__(
            self,
            "missing_requested_units",
            tuple(str(unit) for unit in self.missing_requested_units),
        )
        object.__setattr__(self, "errors", tuple(str(err) for err in self.errors))
        object.__setattr__(self, "valid", bool(self.valid))
        object.__setattr__(self, "unverified_strict", bool(self.unverified_strict))
        if self.prompt_logp_evidence is not None:
            object.__setattr__(
                self,
                "prompt_logp_evidence",
                freeze_json_value(dict(self.prompt_logp_evidence)),
            )

    @property
    def schema_mode(self) -> str:
        if self.runtime_granularity == "group":
            return "groups"
        if self.runtime_granularity == "unit":
            return "operators"
        if self.runtime_granularity == "none":
            return "empty"
        return self.runtime_granularity

    @property
    def issues(self) -> tuple[str, ...]:
        return self.errors

    def to_dict(self) -> dict[str, Any]:
        payload = super().to_dict()
        payload["schema_mode"] = self.schema_mode
        return payload


class ReadbackCollector:
    """Readback validation single source of truth for the fixed-input ablation harness."""

    def collect(
        self,
        readback_dir: str | Path,
        *,
        side: ScoreSide,
        selection: GroupSelection,
        require_strict: bool = True,
        enforce: Optional[bool] = None,
        policy: Optional[ReadbackPolicy] = None,
        prompt_logp_evidence: Optional[Mapping[str, Any]] = None,
        expected_active_tokens: Optional[int] = None,
        tp_world: int = 1,
        cp_world: int = 1,
    ) -> ReadbackEvidence:
        resolved_side = ScoreSide(side)
        resolved_policy = ReadbackPolicy() if policy is None else policy
        should_enforce = bool(require_strict) if enforce is None else bool(enforce)

        file_records, load_errors = self._load_files(Path(readback_dir))
        aggregated = self._aggregate(
            file_records,
            selection,
            side=resolved_side,
            policy=resolved_policy,
            load_errors=load_errors,
        )
        evidence = self._enforce(
            aggregated,
            selection,
            resolved_policy,
            side=resolved_side,
            prompt_logp_evidence=prompt_logp_evidence,
            expected_active_tokens=expected_active_tokens,
            tp_world=tp_world,
            cp_world=cp_world,
        )
        if should_enforce and not evidence.valid:
            raise ReadbackVerificationError("; ".join(evidence.errors))
        return evidence

    @staticmethod
    def _load_files(readback_dir: Path) -> tuple[list[tuple[str, dict[str, Any]]], list[str]]:
        if not readback_dir.is_dir():
            return [], []
        records: list[tuple[str, dict[str, Any]]] = []
        errors: list[str] = []
        for path in sorted(readback_dir.glob("*.json")):
            try:
                raw = read_json_object(path, error_cls=ValueError)
            except ValueError as exc:
                errors.append(f"malformed readback JSON {path.name}: {exc}")
                continue
            records.append((path.name, raw))
        return records, errors

    def _aggregate(
        self,
        file_records: Sequence[tuple[str, Mapping[str, Any]]],
        selection: GroupSelection,
        *,
        side: ScoreSide,
        policy: ReadbackPolicy,
        load_errors: Sequence[str] = (),
    ) -> _AggregatedReadback:
        no_op_predicate = policy.resolve_no_op_predicate(selection)
        files: list[str] = []
        frameworks: set[str] = set()
        deviated_from_preset = False
        all_fallbacks: list[dict[str, Any]] = []
        fallback_detected = False
        counts: dict[str, int] = {}
        backends: dict[str, set[str]] = {}
        operator_counts: dict[str, int] = {}
        operator_backends: dict[str, set[str]] = {}
        triton_units: set[str] = set()
        top_level_triton = False
        subpath_seen: set[tuple[str, str]] = set()
        subpath_counts: dict[tuple[str, str], int] = {}
        subpath_backends: dict[tuple[str, str], set[str]] = {}
        triton_subpaths: set[tuple[str, str]] = set()
        g5_noop_seen = False
        g5_noop_disqualified = False

        saw_groups_pid = False
        saw_unit_only_pid = False
        saw_any_operators_mapping = False

        for filename, payload in file_records:
            if payload.get("target") != side.value:
                continue
            files.append(filename)

            framework_name = str(payload.get("framework") or "").strip()
            if framework_name:
                frameworks.add(framework_name)
            if bool(payload.get("deviated_from_preset", False)):
                deviated_from_preset = True

            if _is_truthy_flag(payload.get("fallback")) or _is_truthy_flag(
                payload.get("fallback_detected")
            ):
                fallback_detected = True
                all_fallbacks.append({"file": filename, "reason": "top-level fallback flag set"})

            raw_fallbacks = payload.get("fallbacks")
            if isinstance(raw_fallbacks, Sequence) and not isinstance(raw_fallbacks, (str, bytes)):
                for item in raw_fallbacks:
                    if isinstance(item, Mapping):
                        all_fallbacks.append(dict(item))
                        fallback_detected = True
                    elif item:
                        all_fallbacks.append({"detail": str(item)})
                        fallback_detected = True

            if _contains_triton(payload):
                top_level_triton = True

            raw_groups = payload.get("groups")
            raw_operators = payload.get("operators")
            has_groups_entries = isinstance(raw_groups, Mapping) and len(raw_groups) > 0
            has_operators_entries = isinstance(raw_operators, Mapping) and len(raw_operators) > 0
            if isinstance(raw_operators, Mapping):
                saw_any_operators_mapping = True

            if has_groups_entries:
                saw_groups_pid = True
            elif has_operators_entries:
                saw_unit_only_pid = True

            if isinstance(raw_groups, Mapping):
                for raw_key, entry in raw_groups.items():
                    if not isinstance(entry, Mapping):
                        continue
                    unit_key = str(raw_key)
                    backend = _extract_backend(entry, prefer="groups")
                    call_count = _coerce_int(entry.get("call_count"), 0)
                    entry_fallback = _contains_fallback(entry) or bool(
                        str(entry.get("fallback_reason") or "").strip()
                    )
                    entry_triton = _contains_triton(entry)

                    if _is_init_only_entry(
                        entry,
                        backend=backend,
                        call_count=call_count,
                        entry_fallback=entry_fallback,
                        entry_triton=entry_triton,
                    ):
                        continue

                    counts[unit_key] = counts.get(unit_key, 0) + call_count
                    if backend:
                        backends.setdefault(unit_key, set()).add(backend)
                    if entry_triton:
                        triton_units.add(unit_key)
                    if entry_fallback:
                        fallback_detected = True
                        all_fallbacks.append(
                            {
                                "file": filename,
                                "unit": unit_key,
                                "backend": backend,
                                "reason": str(entry.get("fallback_reason") or "fallback reported"),
                            }
                        )
                    if unit_key == "G5":
                        if no_op_predicate("G5", entry):
                            g5_noop_seen = True
                        else:
                            g5_noop_disqualified = True

                    subpaths = entry.get("subpaths")
                    if isinstance(subpaths, Mapping):
                        for raw_sub, sub_entry in subpaths.items():
                            if not isinstance(sub_entry, Mapping):
                                continue
                            sub_name = str(raw_sub)
                            sub_key = (unit_key, sub_name)
                            sub_backend = _extract_backend(sub_entry, prefer="groups")
                            sub_count = _coerce_int(sub_entry.get("call_count"), 0)
                            sub_fb = _contains_fallback(sub_entry) or bool(
                                str(sub_entry.get("fallback_reason") or "").strip()
                            )
                            sub_triton = _contains_triton(sub_entry)
                            if _is_init_only_entry(
                                sub_entry,
                                backend=sub_backend,
                                call_count=sub_count,
                                entry_fallback=sub_fb,
                                entry_triton=sub_triton,
                            ):
                                continue
                            subpath_seen.add(sub_key)
                            subpath_counts[sub_key] = subpath_counts.get(sub_key, 0) + sub_count
                            if sub_backend:
                                subpath_backends.setdefault(sub_key, set()).add(sub_backend)
                            if sub_triton:
                                triton_subpaths.add(sub_key)
                            if sub_fb:
                                fallback_detected = True
                                all_fallbacks.append(
                                    {
                                        "file": filename,
                                        "unit": f"{unit_key}.{sub_name}",
                                        "backend": sub_backend,
                                        "reason": str(
                                            sub_entry.get("fallback_reason") or "fallback reported"
                                        ),
                                    }
                                )

            if isinstance(raw_operators, Mapping):
                for raw_key, entry in raw_operators.items():
                    if not isinstance(entry, Mapping):
                        continue
                    unit_key = str(raw_key)
                    backend = _extract_backend(entry, prefer="operators")
                    call_count = _coerce_int(entry.get("call_count"), 0)
                    entry_fallback = _contains_fallback(entry) or bool(
                        str(entry.get("fallback_reason") or "").strip()
                    )
                    entry_triton = _contains_triton(entry)
                    if _is_init_only_entry(
                        entry,
                        backend=backend,
                        call_count=call_count,
                        entry_fallback=entry_fallback,
                        entry_triton=entry_triton,
                    ):
                        continue

                    operator_counts[unit_key] = operator_counts.get(unit_key, 0) + call_count
                    if backend:
                        operator_backends.setdefault(unit_key, set()).add(backend)
                    if not has_groups_entries:
                        counts[unit_key] = counts.get(unit_key, 0) + call_count
                        if backend:
                            backends.setdefault(unit_key, set()).add(backend)
                    if entry_triton:
                        triton_units.add(unit_key)
                    if entry_fallback:
                        fallback_detected = True
                        all_fallbacks.append(
                            {
                                "file": filename,
                                "unit": unit_key,
                                "backend": backend,
                                "reason": str(entry.get("fallback_reason") or "fallback reported"),
                            }
                        )

        if saw_groups_pid and saw_unit_only_pid:
            runtime_granularity = "mixed"
        elif saw_groups_pid:
            runtime_granularity = "group"
        elif saw_unit_only_pid or saw_any_operators_mapping:
            runtime_granularity = "unit"
        elif any(
            isinstance(payload.get("groups"), Mapping)
            for _, payload in file_records
            if payload.get("target") == side.value
        ):
            runtime_granularity = "group"
        else:
            runtime_granularity = "none"

        group_readback_degraded = (
            selection.granularity == "group"
            and bool(selection.enabled_groups())
            and (saw_unit_only_pid or runtime_granularity in ("unit", "mixed"))
        )

        return _AggregatedReadback(
            files=tuple(files),
            frameworks=tuple(sorted(frameworks)),
            runtime_granularity=runtime_granularity,
            group_readback_degraded=group_readback_degraded,
            deviated_from_preset=deviated_from_preset,
            fallbacks=tuple(freeze_json_value(item) for item in all_fallbacks),
            fallback_detected=fallback_detected,
            load_errors=tuple(load_errors),
            counts=MappingProxyType(counts),
            backends=MappingProxyType({k: tuple(sorted(v)) for k, v in sorted(backends.items())}),
            operator_counts=MappingProxyType(operator_counts),
            operator_backends=MappingProxyType(
                {k: tuple(sorted(v)) for k, v in sorted(operator_backends.items())}
            ),
            triton_units=frozenset(triton_units),
            top_level_triton=top_level_triton,
            subpath_seen=frozenset(subpath_seen),
            subpath_counts=MappingProxyType(subpath_counts),
            subpath_backends=MappingProxyType(
                {k: tuple(sorted(v)) for k, v in sorted(subpath_backends.items())}
            ),
            triton_subpaths=frozenset(triton_subpaths),
            g5_noop_seen=g5_noop_seen,
            g5_noop_disqualified=g5_noop_disqualified,
        )

    def _enforce(
        self,
        aggregated: _AggregatedReadback,
        selection: GroupSelection,
        policy: ReadbackPolicy,
        *,
        side: ScoreSide,
        prompt_logp_evidence: Optional[Mapping[str, Any]],
        expected_active_tokens: Optional[int],
        tp_world: int,
        cp_world: int,
    ) -> ReadbackEvidence:
        errors = list(aggregated.load_errors)
        requested_units = selection.enabled_groups()
        strict_requested = bool(requested_units)

        if aggregated.fallback_detected:
            errors.append("fallback detected in readback")

        g5_valid_noop = (
            aggregated.g5_noop_seen
            and not aggregated.g5_noop_disqualified
            and tp_world == 1
            and cp_world == 1
        )

        missing_requested: list[str] = []
        for unit in requested_units:
            if selection.granularity == "group" and unit == "G5" and g5_valid_noop:
                continue
            if aggregated.counts.get(unit, 0) <= 0:
                missing_requested.append(unit)

        if strict_requested:
            if not aggregated.files:
                errors.append("no matching readback files found")
            if aggregated.group_readback_degraded:
                errors.append(
                    "group granularity requested but readback degraded to legacy unit operators"
                )
            if missing_requested:
                errors.append(
                    "missing execution for requested rl_kernel units: "
                    + ", ".join(missing_requested)
                )
            if aggregated.top_level_triton:
                errors.append("triton execution disallowed in strict mode (top-level hooks)")

            for unit in requested_units:
                if unit in missing_requested:
                    continue
                unit_backends = aggregated.backends.get(unit, ())
                if selection.granularity == "group" and unit == "G5" and g5_valid_noop:
                    disallowed = [
                        backend
                        for backend in unit_backends
                        if backend != "none"
                        and not backend.startswith(policy.strict_backend_prefixes)
                    ]
                    if disallowed:
                        errors.append(f"disallowed backend for {unit}: {', '.join(disallowed)}")
                elif not unit_backends:
                    errors.append(f"missing backend identifier for {unit}")
                else:
                    disallowed = [
                        backend
                        for backend in unit_backends
                        if not backend.startswith(policy.strict_backend_prefixes)
                    ]
                    if disallowed:
                        errors.append(f"disallowed backend for {unit}: {', '.join(disallowed)}")
                if unit in aggregated.triton_units:
                    errors.append(f"triton execution disallowed in strict mode for {unit}")

                if (
                    selection.granularity == "group"
                    and not aggregated.group_readback_degraded
                    and unit in policy.required_group_subpaths
                ):
                    self._check_group_subpaths(
                        unit=unit,
                        required_subpaths=policy.required_group_subpaths[unit],
                        aggregated=aggregated,
                        policy=policy,
                        errors=errors,
                    )

            # Check operator-level entries corresponding to enabled groups even in mixed PID runs.
            if selection.granularity == "group" and aggregated.operator_backends:
                summary_units = selection.summary_unit_selection()
                for op_name, summary_group in GROUP_TO_SUMMARY_UNIT.items():
                    if summary_units.implementation_for(op_name) != "rl_kernel":
                        continue
                    op_backends = aggregated.operator_backends.get(op_name, ())
                    disallowed_ops = [
                        backend
                        for backend in op_backends
                        if not backend.startswith(policy.strict_backend_prefixes)
                    ]
                    if disallowed_ops:
                        errors.append(
                            f"disallowed operator backend for {op_name} ({summary_group}): "
                            + ", ".join(disallowed_ops)
                        )
                    if op_name in aggregated.triton_units:
                        errors.append(f"triton execution disallowed in strict mode for {op_name}")

            summary_selection = selection.summary_unit_selection()
            if (
                side is ScoreSide.ROLLOUT
                and summary_selection.implementation_for("logp") == "rl_kernel"
            ):
                self._check_prompt_logp_evidence(
                    prompt_logp_evidence=prompt_logp_evidence,
                    expected_active_tokens=expected_active_tokens,
                    policy=policy,
                    errors=errors,
                )

        valid = len(errors) == 0
        unverified_strict = bool(strict_requested and not valid)
        return ReadbackEvidence(
            side=side.value,
            framework=",".join(aggregated.frameworks),
            files=aggregated.files,
            runtime_granularity=aggregated.runtime_granularity,
            group_readback_degraded=aggregated.group_readback_degraded,
            per_unit_backends=aggregated.backends,
            per_unit_call_counts=aggregated.counts,
            fallbacks=aggregated.fallbacks,
            fallback_detected=aggregated.fallback_detected,
            deviated_from_preset=aggregated.deviated_from_preset,
            missing_requested_units=tuple(missing_requested),
            errors=tuple(errors),
            valid=valid,
            unverified_strict=unverified_strict,
            prompt_logp_evidence=prompt_logp_evidence,
        )

    @staticmethod
    def _check_group_subpaths(
        *,
        unit: str,
        required_subpaths: tuple[str, ...],
        aggregated: _AggregatedReadback,
        policy: ReadbackPolicy,
        errors: list[str],
    ) -> None:
        for subpath in required_subpaths:
            sub_key = (unit, subpath)
            if sub_key not in aggregated.subpath_seen:
                errors.append(f"missing required subpath {unit}.{subpath} in group readback")
                continue
            if aggregated.subpath_counts.get(sub_key, 0) <= 0:
                errors.append(f"zero calls for required subpath {unit}.{subpath}")
                continue
            sub_backends = aggregated.subpath_backends.get(sub_key, ())
            if not sub_backends:
                errors.append(f"missing backend identifier for required subpath {unit}.{subpath}")
            else:
                disallowed = [
                    backend
                    for backend in sub_backends
                    if not backend.startswith(policy.strict_backend_prefixes)
                ]
                if disallowed:
                    errors.append(
                        f"disallowed backend for {unit}.{subpath}: {', '.join(disallowed)}"
                    )
            if sub_key in aggregated.triton_subpaths:
                errors.append(f"triton execution disallowed in strict mode for {unit}.{subpath}")

    @staticmethod
    def _check_prompt_logp_evidence(
        *,
        prompt_logp_evidence: Optional[Mapping[str, Any]],
        expected_active_tokens: Optional[int],
        policy: ReadbackPolicy,
        errors: list[str],
    ) -> None:
        if not prompt_logp_evidence:
            errors.append(
                "missing prompt_logp_evidence for rollout rl_kernel logp; "
                "cannot verify prompt tokens were scored by RL-Kernel"
            )
            return
        route = str(prompt_logp_evidence.get("prompt_logp_route") or "").strip()
        if route != policy.expected_prompt_logp_route:
            errors.append(
                f"rollout prompt_logp_route must be {policy.expected_prompt_logp_route!r}; "
                f"got {route!r}"
            )
        tokens_scored = _coerce_int(prompt_logp_evidence.get("prompt_tokens_scored"), 0)
        if tokens_scored <= 0:
            errors.append(f"prompt_tokens_scored must be > 0; got {tokens_scored}")
        elif expected_active_tokens is not None and tokens_scored < expected_active_tokens:
            errors.append(
                f"prompt_tokens_scored ({tokens_scored}) < expected_active_tokens "
                f"({expected_active_tokens})"
            )
        calls = _coerce_int(prompt_logp_evidence.get("prompt_logp_calls"), 0)
        if calls <= 0:
            errors.append(f"prompt_logp_calls must be > 0; got {calls}")
        if _is_truthy_flag(prompt_logp_evidence.get("prompt_logp_fallback")):
            errors.append("prompt_logp_fallback reported True")
