# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Qwen4 split-policy parsing, split-plan evidence extraction, and split validation."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from typing import Any

from rl_engine.runtime.provenance import qwen4_common
from rl_engine.runtime.provenance.qwen4_common import (
    _HEX64_RE,
    OPERATOR_FALLBACK,
    OPERATOR_PLATFORM_MISMATCH,
    OPERATOR_SPLIT_AUTO,
    OPERATOR_SPLIT_BOUNDARIES,
    OPERATOR_SPLIT_DOWNCAST,
    OPERATOR_SPLIT_KIND_MISMATCH,
    OPERATOR_SPLIT_MISMATCH,
    OPERATOR_SPLIT_REQUESTED_MISSING,
    PROFILE_UNSUPPORTED_V1,
    _add_issue,
    _allowed_split_kinds,
    _has_normalized_aux_key,
    _key_tokens,
    _normalized_aux_matches,
    _normalized_aux_value,
)
from rl_engine.runtime.provenance.qwen4_schema import (
    Qwen4OperatorEntry,
)
from rl_engine.runtime.provenance.readback import (
    DOWNCAST_POINTS,
    MAX_EVIDENCE_INT_DIGITS,
    SPLIT_MODES,
    RuntimeProvenanceIssue,
    RuntimeTopologyReadback,
    SplitPolicyReadback,
    canonical_json,
    has_malformed_field_segments,
    has_reference_token,
    is_operator_id,
    is_placeholder_or_reference,
    normalize_accumulator_dtype,
    normalize_field_key,
    normalize_field_segments,
    parse_evidence_int,
    platform_token_mismatch,
    sha256_hex,
)


def _split_source_valid(source: Any) -> bool:
    if not isinstance(source, str) or not source:
        return False
    if is_placeholder_or_reference(source) or has_reference_token(source):
        return False
    return source == "contract_exact" or re.fullmatch(r"runtime_[a-z0-9_.-]+", source) is not None


def _split_plan_backend_forbidden(value: str) -> bool:
    if not isinstance(value, str) or not value:
        return True
    tokens = _key_tokens(value)
    if "fallback" in tokens:
        return True
    normalized = re.sub(r"[^a-z0-9]+", "_", value.lower()).strip("_")
    if normalized in {
        "requested_only",
        "deterministic_cp_fallback",
        "contract_reference",
    }:
        return True
    for index in range(len(tokens)):
        if tokens[index : index + 2] == ["requested", "only"]:
            return True
        if tokens[index : index + 3] == ["deterministic", "cp", "fallback"]:
            return True
    if any(
        token in {"reference", "unverified", "native", "torch", "pytorch", "atomics"}
        for token in tokens
    ):
        return True
    if is_placeholder_or_reference(value) or not is_operator_id(value):
        return True
    return False


_SPLIT_PLAN_FIELD_MAP: dict[str, str] = {
    "requested_split_kv_policy": "requested_mode",
    "requested_split_kv_size": "requested_split_size",
    "actual_split_kv_policy": "actual_mode",
    "actual_split_kv_size": "actual_split_size",
    "actual_split_kv_count": "splits",
    "actual_split_boundaries": "boundaries",
    "split_kv_merge_order": "merge_order",
    "split_kv_accum_dtype": "acc_dtype",
    "split_kv_downcast_at": "downcast_at",
    "split_kv_backend": "backend",
    "split_kv_plan_source": "source",
    "split_kv_fallback": "fallback",
    "split_kv_fallback_reason": "fallback_reason",
}

_SPLIT_PLAN_REQUESTED_KEYS = frozenset({"requested_split_kv_policy", "requested_split_kv_size"})

_ACTUAL_SPLIT_PLAN_KEYS = frozenset(
    key for key in _SPLIT_PLAN_FIELD_MAP if key not in _SPLIT_PLAN_REQUESTED_KEYS
)

_SPLIT_PLAN_LIST_KEYS = frozenset({"actual_split_kv_plans", "strict_core_row_plans"})

_SPLIT_PLAN_SET_KEYS = frozenset(
    {"actual_split_kv_plan_set", "split_kv_runtime_plan_set", "split_kv_plan_set"}
)

_AUX_SPLIT_PLAN_LIST_TAILS = frozenset(
    {
        "actual_split_kv_plans",
        "actual_split_kv_plans_sha256",
        "strict_core_row_plans",
        "strict_core_row_plans_sha256",
    }
)

_SPLIT_PLAN_DIGEST_KEYS = frozenset(
    {"actual_split_kv_plans_sha256", "strict_core_row_plans_sha256"}
)

_SPLIT_BOUNDARY_INT_LIMIT = 10**MAX_EVIDENCE_INT_DIGITS


def _parse_split_plan_field(source_key: str, raw: Any, path: str) -> Any:
    canonical = _SPLIT_PLAN_FIELD_MAP[source_key]
    if source_key == "actual_split_boundaries":
        if not isinstance(raw, (list, tuple)):
            raise ValueError(f"{path}.{source_key} must be a list of boundaries")
        boundaries: list[tuple[int, int]] = []
        previous_end: int | None = None
        for interval in raw:
            if not isinstance(interval, (list, tuple)) or len(interval) != 2:
                raise ValueError(f"{path}.{source_key} entries must be two-int pairs")
            start, end = interval
            if (
                isinstance(start, bool)
                or isinstance(end, bool)
                or not isinstance(start, int)
                or not isinstance(end, int)
                or start < 0
                or end <= start
                or end >= _SPLIT_BOUNDARY_INT_LIMIT
            ):
                raise ValueError(f"{path}.{source_key} requires 0 <= start < end")
            if previous_end is not None and start != previous_end:
                raise ValueError(f"{path}.{source_key} must be contiguous in order")
            previous_end = end
            boundaries.append((start, end))
        return tuple(boundaries)
    if canonical in {"requested_mode", "actual_mode"}:
        if not isinstance(raw, str) or raw not in SPLIT_MODES:
            raise ValueError(f"{path}.{source_key} has invalid split mode {raw!r}")
        return raw
    if canonical in {"requested_split_size", "actual_split_size", "splits"}:
        if raw is None:
            if canonical == "splits":
                raise ValueError(f"{path}.{source_key} must be a positive int")
            return None
        if (
            isinstance(raw, bool)
            or not isinstance(raw, int)
            or raw <= 0
            or raw >= _SPLIT_BOUNDARY_INT_LIMIT
        ):
            raise ValueError(f"{path}.{source_key} must be a positive int")
        return raw
    if canonical == "acc_dtype":
        acc = normalize_accumulator_dtype(raw)
        if acc != "float32":
            raise ValueError(f"{path}.{source_key} must be float32")
        return acc
    if canonical == "fallback":
        if not isinstance(raw, bool):
            raise ValueError(f"{path}.{source_key} must be bool")
        return raw
    if canonical == "fallback_reason":
        if raw is None:
            return None
        if isinstance(raw, str) and raw.strip():
            return raw
        raise ValueError(f"{path}.{source_key} must be non-empty string or None")
    if raw is None:
        if canonical in {"merge_order", "backend", "source"}:
            raise ValueError(f"{path}.{source_key} must be a non-empty string")
        return None
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError(f"{path}.{source_key} must be a non-empty string")
    return raw


def _parse_split_plan_fields(mapping: Mapping[str, Any], path: str) -> dict[str, Any]:
    plan: dict[str, Any] = {}
    for source_key, canonical in _SPLIT_PLAN_FIELD_MAP.items():
        if source_key not in mapping:
            continue
        plan[canonical] = _parse_split_plan_field(source_key, mapping[source_key], path)
    return plan


def _validate_normalized_split_plan(
    plan: dict[str, Any], path: str, *, has_boundary_evidence: bool | None = None
) -> None:
    actual_mode = plan.get("actual_mode")
    if actual_mode is None:
        raise ValueError(f"{path} split plan evidence is missing actual_mode")
    if actual_mode == "fixed":
        if plan.get("actual_split_size") is None:
            raise ValueError(f"{path} fixed split plan requires actual_split_size")
    elif plan.get("actual_split_size") is not None:
        raise ValueError(f"{path} actual_split_size requires fixed actual mode")
    requested_mode = plan.get("requested_mode")
    if requested_mode == "fixed":
        if plan.get("requested_split_size") is None:
            raise ValueError(f"{path} requested fixed split plan requires split size")
    elif "requested_mode" in plan and plan.get("requested_split_size") is not None:
        raise ValueError(f"{path} requested_split_size requires fixed requested mode")
    fallback = plan.get("fallback")
    if "requested_mode" in plan:
        if requested_mode != actual_mode and not fallback:
            raise ValueError(f"{path} requested/actual split modes differ without fallback")
        if plan.get("requested_split_size") != plan.get("actual_split_size") and not fallback:
            raise ValueError(f"{path} requested/actual split sizes differ without fallback")
    boundaries = plan.get("boundaries")
    if boundaries is not None:
        if actual_mode != "disabled" and len(boundaries) == 0:
            raise ValueError(f"{path} active split plan requires non-empty boundaries")
        if actual_mode == "disabled" and len(boundaries) != 1:
            raise ValueError(f"{path} disabled split plan requires exactly one boundary")
        if actual_mode == "fixed":
            split_size = plan.get("actual_split_size")
            if isinstance(split_size, int):
                for index, (start, end) in enumerate(boundaries):
                    width = end - start
                    if index < len(boundaries) - 1 and width != split_size:
                        raise ValueError(f"{path} fixed split widths must match actual_split_size")
                    if index == len(boundaries) - 1 and width > split_size:
                        raise ValueError(
                            f"{path} final fixed split width exceeds actual_split_size"
                        )
    if "splits" in plan and boundaries is not None and plan["splits"] != len(boundaries):
        raise ValueError(f"{path} split count disagrees with boundaries")
    if plan.get("fallback") is True:
        if not plan.get("fallback_reason"):
            raise ValueError(f"{path} fallback split plan requires fallback_reason")
    elif plan.get("fallback_reason") is not None:
        raise ValueError(f"{path} non-fallback split plan must have fallback_reason None")
    if plan.get("downcast_at") not in (None, "final_write"):
        raise ValueError(f"{path} split plan downcast_at must be final_write")
    if has_boundary_evidence is None:
        has_boundary_evidence = boundaries is not None
    if actual_mode != "disabled" and not has_boundary_evidence:
        raise ValueError(f"{path} active split plan evidence requires boundaries")


def _split_plan_key_tail(raw_key: str) -> str:
    segments = normalize_field_segments(raw_key)
    return segments[-1] if segments else ""


def _split_plan_raw_field_key(raw_key: str) -> str | None:
    tail = _split_plan_key_tail(raw_key)
    if tail in _SPLIT_PLAN_FIELD_MAP:
        return tail
    return None


def _extract_source_split_plans(provenance: Mapping[str, Any]) -> list[dict[str, Any]]:
    plans: list[dict[str, Any]] = []
    seen: set[str] = set()
    boundary_digests: list[tuple[str, Any]] = []
    requested_observations: list[tuple[str, str, Any]] = []
    # Incomplete actual-field fragments (for example a sibling
    # ``split_kv={"split_kv_accum_dtype": ...}`` map beside a plan list) are
    # parsed immediately and reconciled against extracted plans below instead of
    # being silently omitted and stripped from flattened auxiliary evidence.
    fragments: list[tuple[str, dict[str, Any], bool]] = []

    def add_plan(plan: dict[str, Any]) -> None:
        key = canonical_json(plan)
        if key not in seen:
            seen.add(key)
            plans.append(plan)

    def normalized_fields(mapping: Mapping[str, Any], path: str) -> dict[str, Any]:
        fields: dict[str, Any] = {}
        for raw_key, raw_value in mapping.items():
            if not isinstance(raw_key, str):
                continue
            field_key = _split_plan_raw_field_key(raw_key)
            if field_key is None:
                continue
            # Validate and canonicalize every occurrence before equality/conflict
            # checks so bool/int or bool/float Python equality cannot mask invalid
            # or conflicting alias values regardless of insertion order.
            value = _parse_split_plan_field(field_key, raw_value, path)
            if field_key in fields and fields[field_key] != value:
                raise ValueError(f"conflicting split plan summary at {path}.{raw_key}")
            fields[field_key] = value
        return fields

    def visit(
        value: Any,
        path: str,
        *,
        inherited: Mapping[str, Any] | None = None,
        list_entry: bool = False,
    ) -> None:
        if isinstance(value, Mapping):
            for raw_key in list(value):
                if not isinstance(raw_key, str):
                    continue
                if has_malformed_field_segments(raw_key):
                    raise ValueError(f"malformed dotted split evidence key at {path}.{raw_key}")
                raw_parts = normalize_field_segments(raw_key)
                for key_set, label in (
                    (_SPLIT_PLAN_FIELD_MAP, "split plan field evidence"),
                    (_SPLIT_PLAN_LIST_KEYS, "split plan list evidence"),
                    (_SPLIT_PLAN_SET_KEYS, "split plan set evidence"),
                    (_SPLIT_PLAN_DIGEST_KEYS, "split plan digest evidence"),
                ):
                    if any(part in key_set for part in raw_parts[:-1]):
                        raise ValueError(
                            f"{label} at {path}.{raw_key} has an unsupported dotted suffix"
                        )
                if any(part == "actual_split_boundaries_sha256" for part in raw_parts[:-1]):
                    raise ValueError(
                        f"split boundary digest evidence at {path}.{raw_key} has an "
                        "unsupported dotted suffix"
                    )
                if value[raw_key] is not None:
                    if any(part in _SPLIT_PLAN_SET_KEYS for part in raw_parts):
                        raise ValueError(
                            f"split plan set evidence at {path}.{raw_key} is unsupported "
                            "in strict mode"
                        )
                    if any(part in _SPLIT_PLAN_DIGEST_KEYS for part in raw_parts):
                        raise ValueError(
                            f"unverified split plan digest evidence at {path}.{raw_key} "
                            "is unsupported in strict mode"
                        )
                    if raw_parts and raw_parts[-1] == "actual_split_boundaries_sha256":
                        boundary_digests.append((f"{path}.{raw_key}", value[raw_key]))
            list_matches: list[tuple[str, list[Any] | tuple[Any, ...]]] = []
            for raw_key, raw_list in value.items():
                if not isinstance(raw_key, str) or raw_list is None:
                    continue
                if _split_plan_key_tail(raw_key) not in _SPLIT_PLAN_LIST_KEYS:
                    continue
                if not isinstance(raw_list, (list, tuple)):
                    raise ValueError(f"{path}.{raw_key} must be a list or tuple")
                if len(raw_list) > 1:
                    raise ValueError(
                        f"multiple split execution plans at {path}.{raw_key} are "
                        "unsupported in strict mode"
                    )
                if any(not isinstance(item, Mapping) for item in raw_list):
                    raise ValueError(f"{path}.{raw_key} entries must be mappings")
                list_matches.append((raw_key, raw_list))
            if len(list_matches) > 1:
                raise ValueError(
                    f"multiple split plan list evidence at {path} is unsupported in strict mode"
                )
            active_list_key: str | None = None
            active_list: list[Any] | tuple[Any, ...] | None = None
            if list_matches:
                active_list_key, active_list = list_matches[0]
            local_fields = normalized_fields(value, path)
            for key, item in local_fields.items():
                if key in _SPLIT_PLAN_REQUESTED_KEYS:
                    requested_observations.append((path, key, item))
            combined = dict(inherited) if inherited else {}
            for key, item in local_fields.items():
                if key in combined and combined[key] != item:
                    raise ValueError(f"conflicting split plan summary at {path}.{key}")
                combined[key] = item
            inherited_children = combined if combined else None
            if active_list is not None and len(active_list) == 1:
                visit(
                    active_list[0],
                    f"{path}.{active_list_key}[0]",
                    inherited=inherited_children,
                    list_entry=True,
                )
                for raw_key in sorted(value):
                    if raw_key == active_list_key:
                        continue
                    visit(
                        value[raw_key],
                        f"{path}.{raw_key}",
                        inherited=inherited_children,
                    )
                return
            if (
                (local_fields or list_entry)
                and combined
                and any(key in _ACTUAL_SPLIT_PLAN_KEYS for key in combined)
            ):
                parsed = _parse_split_plan_fields(combined, path)
                has_boundaries = "actual_split_boundaries" in combined
                if "actual_mode" in parsed:
                    _validate_normalized_split_plan(
                        parsed,
                        path,
                        has_boundary_evidence=has_boundaries,
                    )
                    add_plan(parsed)
                else:
                    fragments.append((path, parsed, has_boundaries))
            for raw_key in sorted(value):
                visit(
                    value[raw_key],
                    f"{path}.{raw_key}",
                    inherited=inherited_children,
                )
        elif isinstance(value, (list, tuple)):
            for index, item in enumerate(value):
                visit(item, f"{path}[{index}]", inherited=inherited, list_entry=list_entry)

    visit(provenance, "provenance")
    requested_canonicals = _AUX_REQUESTED_SPLIT_CANONICALS
    for fragment_path, fragment, has_boundaries in fragments:
        if not plans:
            # No complete plan exists to corroborate the fragment; validate it as
            # actual plan evidence so incomplete evidence fails closed.
            _validate_normalized_split_plan(
                fragment,
                fragment_path,
                has_boundary_evidence=has_boundaries,
            )
            continue
        for canonical, value in fragment.items():
            if canonical in requested_canonicals:
                # Sibling requested-only summary fields are applied and checked
                # globally against every plan below.
                continue
            matching_fields = [plan[canonical] for plan in plans if canonical in plan]
            if not matching_fields:
                raise ValueError(f"unmatched split plan field {canonical!r} at {fragment_path}")
            if any(existing != value for existing in matching_fields):
                raise ValueError(f"conflicting split plan field {canonical!r} at {fragment_path}")
    if boundary_digests:
        valid_hashes = {
            sha256_hex([[start, end] for start, end in plan["boundaries"]])
            for plan in plans
            if plan.get("boundaries") is not None
        }
        for digest_path, digest in boundary_digests:
            if (
                not isinstance(digest, str)
                or _HEX64_RE.fullmatch(digest) is None
                or digest not in valid_hashes
            ):
                raise ValueError(
                    f"unverified split boundary digest evidence at {digest_path} "
                    "is unsupported in strict mode"
                )
    if plans and requested_observations:
        requested: dict[str, Any] = {}
        for obs_path, key, value in requested_observations:
            if key in requested and requested[key] != value:
                raise ValueError(
                    f"conflicting requested split summary evidence at {obs_path}.{key}"
                )
            requested[key] = value
        if "requested_split_kv_policy" in requested:
            mode = requested["requested_split_kv_policy"]
            if not isinstance(mode, str) or mode not in SPLIT_MODES:
                raise ValueError(f"invalid requested split plan mode {mode!r}")
        if "requested_split_kv_size" in requested:
            size = requested["requested_split_kv_size"]
            if size is not None and (
                isinstance(size, bool) or not isinstance(size, int) or size <= 0
            ):
                raise ValueError(f"invalid requested split plan size {size!r}")
        for plan in plans:
            changed = False
            if "requested_split_kv_policy" in requested:
                if "requested_mode" in plan:
                    if plan["requested_mode"] != requested["requested_split_kv_policy"]:
                        raise ValueError(
                            "conflicting requested split summary evidence at plan "
                            f"requested_mode={plan['requested_mode']!r}"
                        )
                else:
                    plan["requested_mode"] = requested["requested_split_kv_policy"]
                    changed = True
            if "requested_split_kv_size" in requested:
                if "requested_split_size" in plan:
                    if plan["requested_split_size"] != requested["requested_split_kv_size"]:
                        raise ValueError(
                            "conflicting requested split summary evidence at plan "
                            f"requested_split_size={plan['requested_split_size']!r}"
                        )
                else:
                    plan["requested_split_size"] = requested["requested_split_kv_size"]
                    changed = True
            if changed:
                _validate_normalized_split_plan(plan, "provenance")
    return plans


def _append_split_fallback_reason_conflict(
    plan: Mapping[str, Any],
    split_policy: SplitPolicyReadback,
    conflicts: list[tuple[str, str]],
) -> None:
    if plan.get("fallback") and plan.get("fallback_reason"):
        if plan["fallback_reason"] not in split_policy.fallback_reasons:
            conflicts.append(
                (
                    OPERATOR_SPLIT_MISMATCH,
                    "source split fallback reason is missing from " "split_policy.fallback_reasons",
                )
            )


def _split_plan_conflicts(
    plan: Mapping[str, Any],
    split_policy: SplitPolicyReadback,
    *,
    expected_backend: str | None = None,
    boundary_hash: str | None = None,
) -> list[tuple[str, str]]:
    conflicts: list[tuple[str, str]] = []
    kind = split_policy.split_kind
    plan_active = plan.get("actual_mode") != "disabled"
    policy_active = kind != "none"
    if plan_active != policy_active:
        conflicts.append(
            (
                OPERATOR_SPLIT_KIND_MISMATCH,
                f"source split plan active={plan_active} "
                f"(actual_mode={plan.get('actual_mode')!r}) conflicts with "
                f"split_kind={kind!r}",
            )
        )
        conflicts.append(
            (
                OPERATOR_SPLIT_MISMATCH,
                "source split execution evidence conflicts with explicit split_policy",
            )
        )
        return conflicts

    def compare(field: str, expected: Any, label: str | None = None) -> None:
        if field in plan and plan[field] != expected:
            conflicts.append(
                (
                    OPERATOR_SPLIT_MISMATCH,
                    f"source split plan {label or field}={plan[field]!r} conflicts with "
                    f"split_policy {expected!r}",
                )
            )

    if boundary_hash is not None:
        if plan.get("boundaries") is not None:
            plan_expected_hash = sha256_hex([[start, end] for start, end in plan["boundaries"]])
            if boundary_hash != plan_expected_hash:
                conflicts.append(
                    (
                        OPERATOR_SPLIT_BOUNDARIES,
                        "source split plan boundary digest conflicts with plan boundaries",
                    )
                )
                conflicts.append(
                    (
                        OPERATOR_SPLIT_MISMATCH,
                        "source split plan boundary digest conflicts with plan boundaries",
                    )
                )
        elif split_policy.boundaries is None:
            conflicts.append(
                (
                    OPERATOR_SPLIT_BOUNDARIES,
                    "source split plan boundary digest cannot be verified without boundaries",
                )
            )
            conflicts.append(
                (
                    OPERATOR_SPLIT_MISMATCH,
                    "source split plan boundary digest cannot be verified without boundaries",
                )
            )
        else:
            expected_hash = sha256_hex([[start, end] for start, end in split_policy.boundaries])
            if boundary_hash != expected_hash:
                conflicts.append(
                    (
                        OPERATOR_SPLIT_BOUNDARIES,
                        "source split plan boundary digest conflicts with split_policy boundaries",
                    )
                )
                conflicts.append(
                    (
                        OPERATOR_SPLIT_MISMATCH,
                        "source split plan boundary digest conflicts with split_policy",
                    )
                )
    compare("requested_mode", split_policy.requested_mode)
    compare("requested_split_size", split_policy.requested_split_size)
    compare("actual_mode", split_policy.actual_mode)
    compare("actual_split_size", split_policy.actual_split_size)
    plan_count = plan.get("splits")
    if plan_count is None and "boundaries" in plan:
        plan_count = len(plan["boundaries"])
    if plan_count is not None and plan_count != split_policy.splits:
        conflicts.append(
            (
                OPERATOR_SPLIT_MISMATCH,
                f"source split plan count={plan_count!r} conflicts with "
                f"split_policy splits={split_policy.splits!r}",
            )
        )
    if plan_active:
        has_plan_boundaries = "boundaries" in plan
        if not has_plan_boundaries and boundary_hash is None:
            conflicts.append(
                (
                    OPERATOR_SPLIT_BOUNDARIES,
                    "active split plan evidence is missing boundary evidence",
                )
            )
            conflicts.append(
                (
                    OPERATOR_SPLIT_MISMATCH,
                    "active split plan evidence is missing boundary evidence",
                )
            )
        if has_plan_boundaries:
            if split_policy.boundaries is None or tuple(plan["boundaries"]) != tuple(
                split_policy.boundaries
            ):
                conflicts.append(
                    (
                        OPERATOR_SPLIT_BOUNDARIES,
                        "source split plan boundaries conflict with split_policy boundaries",
                    )
                )
                conflicts.append(
                    (
                        OPERATOR_SPLIT_MISMATCH,
                        "source split plan boundaries conflict with split_policy",
                    )
                )
        for required in (
            "merge_order",
            "downcast_at",
            "backend",
            "source",
            "fallback",
        ):
            if required not in plan:
                conflicts.append(
                    (
                        OPERATOR_SPLIT_MISMATCH,
                        f"active split plan evidence is missing required field {required!r}",
                    )
                )
        compare("merge_order", split_policy.merge_order)
        compare("downcast_at", split_policy.downcast_at)
        compare("source", split_policy.source)
        compare("fallback", split_policy.fallback)
        plan_backend = plan.get("backend")
        if plan_backend is not None:
            if expected_backend is not None and plan_backend != expected_backend:
                conflicts.append(
                    (
                        OPERATOR_SPLIT_MISMATCH,
                        f"source split plan backend={plan_backend!r} conflicts with "
                        f"split.plan_backend={expected_backend!r}",
                    )
                )
            if not split_policy.fallback:
                if not _split_source_valid(plan.get("source")):
                    conflicts.append(
                        (
                            OPERATOR_SPLIT_MISMATCH,
                            "source split plan source is reference/placeholder or malformed",
                        )
                    )
                if _split_plan_backend_forbidden(plan_backend):
                    conflicts.append(
                        (
                            OPERATOR_SPLIT_MISMATCH,
                            "source split plan backend is forbidden/reference/not canonical",
                        )
                    )
        _append_split_fallback_reason_conflict(plan, split_policy, conflicts)
    else:
        if "fallback" in plan:
            compare("fallback", split_policy.fallback)
            _append_split_fallback_reason_conflict(plan, split_policy, conflicts)
    return conflicts


def _parse_aux_int(value: str, key: str) -> int:
    if value.strip().lower() in {"none", "null"}:
        raise ValueError(f"auxiliary split evidence {key} must be an int")
    parsed = parse_evidence_int(value)
    if parsed is None:
        raise ValueError(f"auxiliary split evidence {key} must be an int")
    if parsed <= 0 or parsed >= _SPLIT_BOUNDARY_INT_LIMIT:
        raise ValueError(f"auxiliary split evidence {key} must be a positive int")
    return parsed


_AUX_REQUESTED_SPLIT_CANONICALS = frozenset({"requested_mode", "requested_split_size"})


def _extract_aux_split_plan_evidence(
    aux: Mapping[str, str],
) -> tuple[dict[str, Any] | None, str | None, list[str]]:
    problems: list[str] = []
    plan: dict[str, Any] = {}
    requested_only_plan: dict[str, Any] = {}
    boundary_hashes: list[str] = []
    has_actual_evidence = False
    for key in aux:
        segments = normalize_field_segments(key)
        tail = segments[-1] if segments else ""
        if tail == "actual_split_boundaries_sha256":
            has_actual_evidence = True
        elif tail in _SPLIT_PLAN_FIELD_MAP:
            canonical = _SPLIT_PLAN_FIELD_MAP[tail]
            if canonical not in _AUX_REQUESTED_SPLIT_CANONICALS:
                has_actual_evidence = True
    for key, value in sorted(aux.items()):
        key_parts = normalize_field_segments(key)
        tail = key_parts[-1] if key_parts else ""
        if (
            any(part in _SPLIT_PLAN_DIGEST_KEYS for part in key_parts[:-1])
            or any(part in _SPLIT_PLAN_LIST_KEYS for part in key_parts[:-1])
            or any(part in _SPLIT_PLAN_FIELD_MAP for part in key_parts[:-1])
            or any(part == "actual_split_boundaries_sha256" for part in key_parts[:-1])
            or any(part in _SPLIT_PLAN_SET_KEYS for part in key_parts[:-1])
        ):
            problems.append(
                f"auxiliary split evidence path at {key} has an unsupported dotted suffix"
            )
            continue
        if tail in _SPLIT_PLAN_FIELD_MAP:
            canonical = _SPLIT_PLAN_FIELD_MAP[tail]
            requested_only = (
                not has_actual_evidence and canonical in _AUX_REQUESTED_SPLIT_CANONICALS
            )
            try:
                if canonical in {"requested_mode", "actual_mode"}:
                    if value not in SPLIT_MODES:
                        raise ValueError(f"invalid split mode {value!r}")
                    parsed: Any = value
                elif canonical in {"requested_split_size", "actual_split_size", "splits"}:
                    parsed = _parse_aux_int(value, key)
                elif canonical == "boundaries":
                    payload = json.loads(value)
                    if not isinstance(payload, list):
                        raise ValueError("boundaries must be a JSON list")
                    normalized_boundaries: list[tuple[int, int]] = []
                    previous_end: int | None = None
                    for interval in payload:
                        if not isinstance(interval, list) or len(interval) != 2:
                            raise ValueError("boundaries entries must be two-int pairs")
                        start, end = interval
                        if (
                            isinstance(start, bool)
                            or isinstance(end, bool)
                            or not isinstance(start, int)
                            or not isinstance(end, int)
                            or start < 0
                            or end <= start
                            or end >= _SPLIT_BOUNDARY_INT_LIMIT
                        ):
                            raise ValueError("boundaries require 0 <= start < end")
                        if previous_end is not None and start != previous_end:
                            raise ValueError("boundaries must be contiguous in order")
                        previous_end = end
                        normalized_boundaries.append((start, end))
                    parsed = tuple(normalized_boundaries)
                elif canonical == "acc_dtype":
                    parsed = normalize_accumulator_dtype(value)
                    if parsed != "float32":
                        raise ValueError("split plan accumulator must be float32")
                elif canonical == "fallback":
                    if value.strip().lower() not in {"true", "false"}:
                        raise ValueError("split plan fallback must be true/false")
                    parsed = value.strip().lower() == "true"
                elif canonical == "fallback_reason":
                    parsed = value
                else:
                    if not value.strip():
                        raise ValueError("split plan field must be non-empty")
                    parsed = value
            except ValueError as exc:
                problems.append(f"{key}: {exc}")
                continue
            if requested_only:
                if canonical in requested_only_plan and requested_only_plan[canonical] != parsed:
                    problems.append(f"conflicting auxiliary requested split evidence at {key}")
                else:
                    requested_only_plan[canonical] = parsed
                continue
            if canonical in plan and plan[canonical] != parsed:
                problems.append(f"conflicting auxiliary split plan evidence at {key}")
                continue
            plan[canonical] = parsed
        elif tail == "actual_split_boundaries_sha256":
            boundary_hashes.append(value)
        elif tail in _AUX_SPLIT_PLAN_LIST_TAILS:
            problems.append(
                f"auxiliary split plan list evidence at {key} is unsupported/unverified in strict"
            )
        elif (
            "actual_split_kv_plan_set" in key.strip().lower()
            or "split_kv_plan_set" in key.strip().lower()
            or "split_kv_runtime_plan_set" in key.strip().lower()
        ):
            problems.append(f"auxiliary split plan set evidence at {key} is unsupported in strict")
    if len(set(boundary_hashes)) > 1:
        problems.append("conflicting auxiliary split boundary digests")
    boundary_hash = boundary_hashes[0] if boundary_hashes else None
    if boundary_hash is not None and (
        not isinstance(boundary_hash, str) or _HEX64_RE.fullmatch(boundary_hash) is None
    ):
        problems.append("auxiliary split boundary digest must be 64 lowercase hex characters")
    if not has_actual_evidence:
        if problems:
            return None, None, problems
        return None, None, []
    if plan:
        try:
            _validate_normalized_split_plan(
                plan,
                "auxiliary_evidence",
                has_boundary_evidence=boundary_hash is not None or "boundaries" in plan,
            )
        except ValueError as exc:
            problems.append(str(exc))
    elif boundary_hash is not None:
        problems.append("split boundary digest present without split plan mode evidence")
    if not plan and not boundary_hash and not problems:
        return None, None, []
    return (plan if plan else None), boundary_hash, problems


def _validate_aux_split_plan_evidence(
    entry: Qwen4OperatorEntry,
    *,
    op_path: str,
    issues: list[RuntimeProvenanceIssue],
) -> None:
    aux = entry.auxiliary_evidence
    plan, boundary_hash, problems = _extract_aux_split_plan_evidence(aux)
    for message in problems:
        _add_issue(
            issues,
            OPERATOR_SPLIT_MISMATCH,
            f"{op_path}.split_policy",
            message,
        )
    if plan is None:
        return
    expected_backend = _normalized_aux_value(aux, "split.plan_backend")
    for code, message in _split_plan_conflicts(
        plan,
        entry.split_policy,
        expected_backend=expected_backend,
        boundary_hash=boundary_hash,
    ):
        _add_issue(issues, code, f"{op_path}.split_policy", message)


def _validate_split_fallback_checks(
    entry: Qwen4OperatorEntry,
    sp: SplitPolicyReadback,
    base: str,
    issues: list[RuntimeProvenanceIssue],
) -> None:
    if sp.fallback:
        _add_issue(
            issues,
            OPERATOR_FALLBACK,
            f"{base}.fallback",
            "split plan fallback is rejected in strict mode",
        )
        if not sp.fallback_reasons:
            _add_issue(
                issues,
                OPERATOR_SPLIT_MISMATCH,
                f"{base}.fallback_reasons",
                "fallback split requires non-empty fallback_reasons",
            )
        if not entry.fallback or not set(sp.fallback_reasons).issubset(set(entry.fallback_reasons)):
            _add_issue(
                issues,
                OPERATOR_SPLIT_MISMATCH,
                f"{base}.fallback",
                "split fallback must propagate to entry fallback/reasons",
            )
    else:
        if sp.fallback_reasons:
            _add_issue(
                issues,
                OPERATOR_SPLIT_MISMATCH,
                f"{base}.fallback_reasons",
                "fallback_reasons must be empty when split fallback is false",
            )


def _validate_split_policy(
    entry: Qwen4OperatorEntry,
    *,
    role: str,
    topology: RuntimeTopologyReadback,
    op_path: str,
    issues: list[RuntimeProvenanceIssue],
) -> None:
    sp = entry.split_policy
    aux = entry.auxiliary_evidence
    base = f"{op_path}.split_policy"
    kind = sp.split_kind
    disabled_ok = False
    aux_plan = _normalized_aux_value(aux, "split.plan_backend")
    if kind not in _allowed_split_kinds(role):
        _add_issue(
            issues,
            OPERATOR_SPLIT_KIND_MISMATCH,
            f"{base}.split_kind",
            f"split_kind {kind!r} is not allowed for role {role!r}",
        )
    if sp.requested_mode is None:
        _add_issue(
            issues,
            OPERATOR_SPLIT_REQUESTED_MISSING,
            f"{base}.requested_mode",
            "requested_mode must be observed",
        )
    if sp.requested_mode == "auto" or sp.actual_mode == "auto":
        _add_issue(
            issues,
            OPERATOR_SPLIT_AUTO,
            f"{base}.actual_mode",
            "auto split mode is rejected in strict mode",
        )
    for aux_key in sorted(aux):
        normalized_aux_key = (
            "" if has_malformed_field_segments(aux_key) else normalize_field_key(aux_key)
        )
        if normalized_aux_key.startswith("split.") and normalized_aux_key != "split.plan_backend":
            _add_issue(
                issues,
                OPERATOR_SPLIT_MISMATCH,
                f"{op_path}.auxiliary_evidence.{aux_key}",
                "only split.plan_backend auxiliary key is allowed; use split_policy.source",
            )
    if kind == "none":
        disabled_ok = (
            sp.requested_mode == "disabled"
            and sp.actual_mode == "disabled"
            and sp.requested_split_size is None
            and sp.actual_split_size is None
            and sp.splits == 1
            and sp.boundaries is None
            and sp.total_units is None
            and sp.source is None
            and sp.merge_order is None
            and sp.downcast_at is None
        )
        if not disabled_ok:
            _add_issue(
                issues,
                OPERATOR_SPLIT_KIND_MISMATCH,
                f"{base}.split_kind",
                "kind 'none' requires disabled modes and disabled split fields",
            )
        if _has_normalized_aux_key(aux, "split.plan_backend"):
            _add_issue(
                issues,
                OPERATOR_SPLIT_KIND_MISMATCH,
                f"{op_path}.auxiliary_evidence.split.plan_backend",
                "kind 'none' must omit split.plan_backend",
            )
        _validate_split_fallback_checks(entry, sp, base, issues)
    else:
        if sp.actual_mode is None:
            _add_issue(
                issues,
                OPERATOR_SPLIT_MISMATCH,
                f"{base}.actual_mode",
                "non-none split kind requires actual_mode",
            )
        if sp.requested_mode == "disabled" and sp.actual_mode == "disabled":
            _add_issue(
                issues,
                OPERATOR_SPLIT_KIND_MISMATCH,
                f"{base}.split_kind",
                "non-none split kind cannot have both modes disabled",
            )
        for mode_name, size_name in (
            ("requested_mode", "requested_split_size"),
            ("actual_mode", "actual_split_size"),
        ):
            mode = getattr(sp, mode_name)
            size = getattr(sp, size_name)
            if mode == "fixed":
                if not isinstance(size, int) or isinstance(size, bool) or size <= 0:
                    _add_issue(
                        issues,
                        OPERATOR_SPLIT_MISMATCH,
                        f"{base}.{size_name}",
                        "fixed mode requires positive split size",
                    )
            elif size is not None:
                _add_issue(
                    issues,
                    OPERATOR_SPLIT_MISMATCH,
                    f"{base}.{size_name}",
                    "split size must be None unless mode is fixed",
                )
        if sp.splits is None or isinstance(sp.splits, bool) or sp.splits <= 0:
            _add_issue(
                issues,
                OPERATOR_SPLIT_MISMATCH,
                f"{base}.splits",
                "splits must be a positive integer",
            )
        elif sp.actual_mode == "disabled" and sp.splits != 1:
            _add_issue(
                issues,
                OPERATOR_SPLIT_MISMATCH,
                f"{base}.splits",
                "disabled split execution requires splits=1",
            )
        bounds = sp.boundaries
        if bounds is None or len(bounds) == 0:
            _add_issue(
                issues,
                OPERATOR_SPLIT_BOUNDARIES,
                f"{base}.boundaries",
                "non-none split kind requires non-empty boundaries",
            )
        else:
            if sp.splits is not None and len(bounds) != sp.splits:
                _add_issue(
                    issues,
                    OPERATOR_SPLIT_BOUNDARIES,
                    f"{base}.boundaries",
                    "boundaries length must equal splits",
                )
            if sp.actual_mode == "disabled" and len(bounds) != 1:
                _add_issue(
                    issues,
                    OPERATOR_SPLIT_BOUNDARIES,
                    f"{base}.boundaries",
                    "disabled split execution requires exactly one boundary",
                )
            prev_end: int | None = None
            for idx, (start, end) in enumerate(bounds):
                if start < 0 or end <= start:
                    _add_issue(
                        issues,
                        OPERATOR_SPLIT_BOUNDARIES,
                        f"{base}.boundaries",
                        "boundaries must satisfy 0 <= start < end",
                    )
                if idx > 0 and start != prev_end:
                    _add_issue(
                        issues,
                        OPERATOR_SPLIT_BOUNDARIES,
                        f"{base}.boundaries",
                        "boundaries must be contiguous in order",
                    )
                if (
                    sp.actual_mode == "fixed"
                    and isinstance(sp.actual_split_size, int)
                    and not isinstance(sp.actual_split_size, bool)
                    and sp.actual_split_size > 0
                ):
                    width = end - start
                    if idx < len(bounds) - 1 and width != sp.actual_split_size:
                        _add_issue(
                            issues,
                            OPERATOR_SPLIT_BOUNDARIES,
                            f"{base}.boundaries",
                            "fixed widths require every non-final width == actual_split_size",
                        )
                    if idx == len(bounds) - 1 and width > sp.actual_split_size:
                        _add_issue(
                            issues,
                            OPERATOR_SPLIT_BOUNDARIES,
                            f"{base}.boundaries",
                            "fixed widths require final width <= actual_split_size",
                        )
                prev_end = end
        if kind in ("reduction_k", "vocab_shards", "kv_tokens"):
            if sp.total_units is None or isinstance(sp.total_units, bool) or sp.total_units <= 0:
                _add_issue(
                    issues,
                    OPERATOR_SPLIT_BOUNDARIES,
                    f"{base}.total_units",
                    "total_units must be a positive int",
                )
            elif bounds:
                if bounds[0][0] != 0 or bounds[-1][1] != sp.total_units:
                    _add_issue(
                        issues,
                        OPERATOR_SPLIT_BOUNDARIES,
                        f"{base}.total_units",
                        "boundaries must cover [0, total_units]",
                    )
        allowed_merge = {
            "kv_tokens": (None, "global_block_index"),
            "reduction_k": (None, "k_ascending"),
            "vocab_shards": (None, "global_vocab_shard_index"),
            "none": (None,),
        }.get(kind, (None,))
        if sp.merge_order not in allowed_merge:
            _add_issue(
                issues,
                OPERATOR_SPLIT_MISMATCH,
                f"{base}.merge_order",
                "merge_order is outside allowed vocabulary for split_kind",
            )
        elif sp.splits is not None and sp.splits > 1 and kind != "none" and sp.merge_order is None:
            _add_issue(
                issues,
                OPERATOR_SPLIT_MISMATCH,
                f"{base}.merge_order",
                "merge_order is required when splits > 1",
            )
        if not sp.fallback:
            if not _split_source_valid(sp.source):
                _add_issue(
                    issues,
                    OPERATOR_SPLIT_MISMATCH,
                    f"{base}.source",
                    "source must be contract_exact or runtime_<id> without reference/placeholder",
                )
            if sp.requested_mode != sp.actual_mode:
                _add_issue(
                    issues,
                    OPERATOR_SPLIT_MISMATCH,
                    f"{base}.requested_mode",
                    "requested/actual split mode mismatch without split fallback",
                )
            if sp.requested_split_size != sp.actual_split_size:
                _add_issue(
                    issues,
                    OPERATOR_SPLIT_MISMATCH,
                    f"{base}.actual_split_size",
                    "requested/actual split size mismatch without split fallback",
                )
        else:
            if not isinstance(sp.source, str) or not sp.source:
                _add_issue(
                    issues,
                    OPERATOR_SPLIT_MISMATCH,
                    f"{base}.source",
                    "non-none fallback plan requires a source string",
                )
        if sp.downcast_at is not None and sp.downcast_at not in DOWNCAST_POINTS:
            _add_issue(
                issues,
                OPERATOR_SPLIT_DOWNCAST,
                f"{base}.downcast_at",
                "downcast_at must be final_write or None",
            )
        if (
            (sp.splits is not None and sp.splits > 1) or sp.actual_mode == "fixed"
        ) and sp.downcast_at != "final_write":
            _add_issue(
                issues,
                OPERATOR_SPLIT_DOWNCAST,
                f"{base}.downcast_at",
                "split reductions require downcast_at final_write",
            )
        _validate_split_fallback_checks(entry, sp, base, issues)
        if kind != "none" and not sp.fallback:
            if not isinstance(aux_plan, str) or not aux_plan:
                _add_issue(
                    issues,
                    OPERATOR_SPLIT_MISMATCH,
                    f"{op_path}.auxiliary_evidence.split.plan_backend",
                    "non-none non-fallback split requires split.plan_backend aux",
                )
            else:
                if platform_token_mismatch(aux_plan, topology.platform):
                    _add_issue(
                        issues,
                        OPERATOR_PLATFORM_MISMATCH,
                        f"{op_path}.auxiliary_evidence.split.plan_backend",
                        "split.plan_backend contains wrong-platform token",
                    )
                if _split_plan_backend_forbidden(aux_plan):
                    _add_issue(
                        issues,
                        OPERATOR_SPLIT_MISMATCH,
                        f"{op_path}.auxiliary_evidence.split.plan_backend",
                        "split.plan_backend is forbidden/reference/not canonical",
                    )
                else:
                    allow = qwen4_common.QWEN4_QUALIFIED_SPLIT_PLAN_BACKENDS
                    values = allow.get(topology.platform, ()) if isinstance(allow, Mapping) else ()
                    if not values:
                        _add_issue(
                            issues,
                            PROFILE_UNSUPPORTED_V1,
                            f"{op_path}.auxiliary_evidence.split.plan_backend",
                            "no qualified split plan backends published for platform",
                        )
                    elif aux_plan not in values:
                        _add_issue(
                            issues,
                            OPERATOR_SPLIT_MISMATCH,
                            f"{op_path}.auxiliary_evidence.split.plan_backend",
                            "split.plan_backend is not in qualified platform allowlist",
                        )
    if role in {"qsa.attention.prefill", "qsa.attention.decode"}:
        if topology.groups["cp"].size > 1 or topology.groups["sp"].size > 1:
            if (
                kind == "kv_tokens"
                or _has_normalized_aux_key(aux, "split.plan_backend")
                or (kind == "none" and not disabled_ok)
            ):
                _add_issue(
                    issues,
                    PROFILE_UNSUPPORTED_V1,
                    f"{base}.split_kind",
                    "active kv_tokens split evidence at CP>1/SP>1 is unsupported in v1",
                )
    _validate_aux_split_plan_evidence(entry, op_path=op_path, issues=issues)


def _strip_validated_split_plan_flat(
    flat: dict[str, str],
    *,
    prefix: str,
    plans: Sequence[Mapping[str, Any]],
) -> None:
    for key in list(flat):
        tail = _split_plan_key_tail(key)
        if (
            tail in _AUX_SPLIT_PLAN_LIST_TAILS
            or tail in _SPLIT_PLAN_FIELD_MAP
            or tail == "actual_split_boundaries_sha256"
        ):
            del flat[key]
    if not plans:
        return
    plan = plans[0]
    base = f"{prefix}.split_kv"
    field_outputs = (
        ("requested_mode", "requested_split_kv_policy"),
        ("requested_split_size", "requested_split_kv_size"),
        ("actual_split_size", "actual_split_kv_size"),
        ("splits", "actual_split_kv_count"),
        ("merge_order", "split_kv_merge_order"),
        ("downcast_at", "split_kv_downcast_at"),
        ("backend", "split_kv_backend"),
        ("source", "split_kv_plan_source"),
    )
    flat[f"{base}.actual_split_kv_policy"] = str(plan["actual_mode"])
    for canonical, tail in field_outputs:
        value = plan.get(canonical)
        if value is not None:
            flat[f"{base}.{tail}"] = str(value)
    if "boundaries" in plan:
        boundaries_payload = [[start, end] for start, end in plan["boundaries"]]
        flat[f"{base}.actual_split_boundaries"] = canonical_json(boundaries_payload)
        flat[f"{base}.actual_split_boundaries_sha256"] = sha256_hex(boundaries_payload)
    if plan.get("acc_dtype") is not None:
        flat[f"{base}.split_kv_accum_dtype"] = str(plan["acc_dtype"])
    if plan.get("fallback") is not None:
        flat[f"{base}.split_kv_fallback"] = "true" if plan["fallback"] else "false"
    if plan.get("fallback_reason") is not None:
        flat[f"{base}.split_kv_fallback_reason"] = str(plan["fallback_reason"])


def _validate_adapter_split_plan_evidence(
    split_policy: SplitPolicyReadback,
    plans: Sequence[Mapping[str, Any]],
    aux: dict[str, str],
) -> None:
    if not plans:
        return
    plan_backend_matches = _normalized_aux_matches(aux, "split.plan_backend")
    if len({value for _, value in plan_backend_matches}) > 1:
        raise ValueError("conflicting split.plan_backend auxiliary evidence aliases")
    expected_backend = plan_backend_matches[0][1] if plan_backend_matches else None
    messages: list[str] = []
    for plan in plans:
        for _, message in _split_plan_conflicts(
            plan,
            split_policy,
            expected_backend=expected_backend,
        ):
            if message not in messages:
                messages.append(message)
    if messages:
        raise ValueError(
            "split_policy conflicts with source split plan evidence: " + "; ".join(messages)
        )
    if split_policy.split_kind != "none" and expected_backend is None:
        backends = {plan.get("backend") for plan in plans if plan.get("backend") is not None}
        if len(backends) == 1:
            backend_value = next(iter(backends))
            if not isinstance(backend_value, str):
                raise ValueError("source split plan backend must be a string")
            aux["split.plan_backend"] = backend_value
        elif len(backends) > 1:
            raise ValueError("source split plan evidence contains conflicting backends")
        elif not split_policy.fallback:
            raise ValueError("active source split plan evidence is missing backend")


def _validate_split_plan_backend_adapter(platform: str, backend: str, source: str) -> None:
    if not _split_source_valid(source):
        raise ValueError("split plan source is reference/placeholder or malformed")
    if not isinstance(backend, str) or not backend:
        raise ValueError("split plan backend must be a non-empty string")
    if _split_plan_backend_forbidden(backend):
        raise ValueError("split plan backend is forbidden/reference/not canonical")
    allow = qwen4_common.QWEN4_QUALIFIED_SPLIT_PLAN_BACKENDS
    values = allow.get(platform, ()) if isinstance(allow, Mapping) else ()
    if not values:
        raise ValueError("no qualified split plan backends published for platform")
    if backend not in values:
        raise ValueError("split plan backend is not in qualified platform allowlist")
