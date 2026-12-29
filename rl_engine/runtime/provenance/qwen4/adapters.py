# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""
Qwen4 provenance adapters for dispatch, operator readback, GEMM, attention plan, and semantic
instance.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Iterable, Mapping, Sequence
from enum import Enum
from typing import Any

from rl_engine.runtime.provenance.qwen4.aux import (
    _PHASE_NON_MARKER_SEGMENTS,
    _assert_phase_aux_serializable,
    _merge_nested_topology_aux,
    _phase_marker_malformed_extension,
    _sequence_topology_aux,
    _validate_packed_sequence_evidence,
)
from rl_engine.runtime.provenance.qwen4.common import (
    _HEX64_RE,
    _PHASE_ATTESTATION_MARKER_KEYS,
    _PHASE_MODE_ANCESTORS,
    CALLSITE_CATALOG,
    NULL_ACCUMULATOR_ROLES,
    PHASE_SUFFIXED_ROLES,
    ROLE_SCOPES,
    SPLIT_CAPABLE_ROLES,
    _callsite_scope_valid,
    _core_actual_backends_entries,
    _core_actual_backends_problems,
    _derive_operator_key,
    _layer_scope_valid,
    _phase_scope_valid,
    _require_mapping,
    _source_path_values,
    _source_single_value,
)
from rl_engine.runtime.provenance.qwen4.evidence import (
    _aux_has_standard_attention,
    _collect_raw_scalar_evidence,
    _detect_standard_attention,
    _evaluate_scalar_evidence,
    _is_standard_attention_id,
    _merge_qsa_descriptor_aux,
    _ScalarEvidenceFacts,
    _validate_cross_source_evidence_conflicts,
    _validate_raw_descriptor_evidence,
)
from rl_engine.runtime.provenance.qwen4.schema import (
    OperatorReadbackRecord,
    Qwen4OperatorEntry,
    _normalize_auxiliary_evidence,
)
from rl_engine.runtime.provenance.qwen4.split import (
    _extract_source_split_plans,
    _strip_validated_split_plan_flat,
    _validate_adapter_split_plan_evidence,
    _validate_split_plan_backend_adapter,
)
from rl_engine.runtime.provenance.readback import (
    BACKEND_EVIDENCE_TAILS,
    PLATFORMS,
    SPLIT_MODES,
    ActualBackendUnresolvedError,
    SplitPolicyReadback,
    extract_actual_backend,
    flatten_provenance,
    has_malformed_field_segments,
    is_false_like_value,
    is_placeholder_or_reference,
    is_reference_like,
    iter_normalized_mapping_entries,
    normalize_accumulator_dtype,
    normalize_field_key,
    normalize_field_segments,
    normalize_reason_tuple,
    placeholder_tokens_in,
    scan_fallback,
)

_LOGGER = logging.getLogger(__name__)


def _normalize_aux_optional(value: Any) -> dict[str, str]:
    if value is None:
        return {}
    return _normalize_auxiliary_evidence(value)


def _merge_aux_parts(*parts: Mapping[str, str]) -> dict[str, str]:
    merged: dict[str, str] = {}
    for part in parts:
        if not part:
            continue
        normalized = _normalize_auxiliary_evidence(part)
        for key, value in normalized.items():
            if key in merged:
                raise ValueError(f"auxiliary evidence key collision at {key!r}")
            merged[key] = value
    return dict(sorted(merged.items()))


def _finalize_adapter_aux(
    base_aux: dict[str, str],
    extra_aux: Mapping[str, str],
    role: str,
    readback_domain: str | None,
    source_producer: str | None,
    standard: bool,
) -> dict[str, str]:
    standard = standard or _aux_has_standard_attention({**base_aux, **extra_aux})
    _apply_readback_domain(
        base_aux,
        role=role,
        readback_domain=readback_domain,
        source_producer=source_producer,
        standard_detected=standard,
    )
    return _merge_aux_parts(base_aux, extra_aux)


def _build_operator_record(
    key: str,
    values: Mapping[str, Any],
    *,
    requested_backend: str,
    actual_backend: str,
    split_policy: SplitPolicyReadback,
    fallback: bool,
    fallback_reasons: tuple[str, ...],
    prior_rejections: tuple[str, ...] = (),
    check_phase_aux: bool = False,
) -> OperatorReadbackRecord:
    entry = Qwen4OperatorEntry(
        requested_backend=requested_backend,
        actual_backend=actual_backend,
        platform=values["platform"],
        kernel_id=values["kernel_id"],
        schedule_id=values["schedule_id"],
        accumulator_dtype=values["acc"],
        quant_scale_rounding_id=values["quant_scale_rounding_id"],
        split_policy=split_policy,
        fallback=fallback,
        fallback_reasons=fallback_reasons,
        prior_rejections=prior_rejections,
        production_ready=values["prod_flag"],
        reference_only=values["ref_flag"],
        layer_scope=values["layer_scope"],
        phase_scope=values["phase_scope"],
        callsite_scope=values["callsite_scope"],
        auxiliary_evidence=values["aux"],
    )
    if check_phase_aux:
        _assert_phase_aux_serializable(entry, op_path="operator")
    return OperatorReadbackRecord(key, entry)


def _disabled_split_policy() -> SplitPolicyReadback:
    return SplitPolicyReadback(
        split_kind="none",
        requested_mode="disabled",
        requested_split_size=None,
        actual_mode="disabled",
        actual_split_size=None,
        splits=1,
        boundaries=None,
        total_units=None,
        merge_order=None,
        downcast_at=None,
        source=None,
        fallback=False,
        fallback_reasons=(),
    )


def _validate_adapter_scope(
    role: str,
    layer_scope: str,
    phase_scope: str,
    callsite_scope: str,
    operator_key: str | None,
) -> str:
    if role not in ROLE_SCOPES:
        raise ValueError(f"unknown operator role: {role!r}")
    if not _layer_scope_valid(role, layer_scope):
        raise ValueError(f"invalid layer_scope {layer_scope!r} for role {role!r}")
    if not _phase_scope_valid(role, phase_scope):
        raise ValueError(f"invalid phase_scope {phase_scope!r} for role {role!r}")
    if role in PHASE_SUFFIXED_ROLES and phase_scope == "all":
        raise ValueError("phase-suffixed roles require explicit phase_scope=phase:<p>")
    if not _callsite_scope_valid(role, callsite_scope):
        raise ValueError(f"invalid callsite_scope {callsite_scope!r} for role {role!r}")
    if role not in CALLSITE_CATALOG and callsite_scope != "all":
        raise ValueError("singleton callsite roles only allow callsite_scope='all'")
    derived = _derive_operator_key(role, layer_scope, phase_scope, callsite_scope)
    if operator_key is not None and operator_key != derived:
        raise ValueError("supplied operator_key differs from derived canonical key")
    return derived


def _resolve_split_policy(
    split_policy: SplitPolicyReadback | Mapping[str, Any] | None, role: str
) -> SplitPolicyReadback:
    if split_policy is None:
        if role in SPLIT_CAPABLE_ROLES:
            raise ValueError(f"split_policy is required for role {role!r}")
        return _disabled_split_policy()
    if isinstance(split_policy, Mapping):
        split_policy = SplitPolicyReadback.from_dict(split_policy)
    if not isinstance(split_policy, SplitPolicyReadback):
        raise ValueError("split_policy must be SplitPolicyReadback")
    return split_policy


def _resolve_accumulator(value: Any, role: str) -> str | None:
    if role in NULL_ACCUMULATOR_ROLES:
        if value is not None:
            raise ValueError(f"role {role!r} has no accumulator; accumulator_dtype must be None")
        return None
    normalized = normalize_accumulator_dtype(value)
    if normalized is None:
        raise ValueError(f"role {role!r} requires explicit accumulator_dtype")
    return normalized


def _flag_false_like(value: Any) -> bool:
    return is_false_like_value(value)


def _contains_profile_only_evidence(value: Any) -> bool:
    if isinstance(value, Mapping):
        for key, item in value.items():
            if isinstance(key, str) and "profile_only" in normalize_field_segments(key):
                if not _flag_false_like(item):
                    return True
            if _contains_profile_only_evidence(item):
                return True
        return False
    if isinstance(value, (list, tuple)):
        return any(_contains_profile_only_evidence(item) for item in value)
    return False


def _extract_provenance_flags(
    provenance: Mapping[str, Any],
) -> tuple[bool | None, bool | None]:
    production_values: set[bool] = set()
    reference_values: set[bool] = set()

    def visit(value: Any) -> None:
        if isinstance(value, Mapping):
            for key, item in value.items():
                if isinstance(key, str):
                    key_parts = normalize_field_segments(key)
                    for flag_part in key_parts[:-1]:
                        if flag_part in {"production_ready", "reference_only"}:
                            raise ValueError(f"malformed source provenance flag path at {key!r}")
                    normalized = key_parts[-1]
                    if normalized in {"production_ready", "reference_only"}:
                        if not isinstance(item, bool):
                            raise ValueError(
                                f"source provenance {normalized} must be bool, got {item!r}"
                            )
                        if normalized == "production_ready":
                            production_values.add(item)
                        else:
                            reference_values.add(item)
                visit(item)
        elif isinstance(value, (list, tuple)):
            for item in value:
                visit(item)

    visit(provenance)
    if len(production_values) > 1:
        raise ValueError("conflicting source provenance production_ready evidence")
    if len(reference_values) > 1:
        raise ValueError("conflicting source provenance reference_only evidence")
    production = next(iter(production_values)) if production_values else None
    reference = next(iter(reference_values)) if reference_values else None
    return production, reference


def _resolve_flags(
    actual_backend: str,
    kernel_id: str,
    schedule_id: str,
    production_ready: bool | None,
    reference_only: bool | None,
    *,
    capability_kind: str | None = None,
    reference_fields: Iterable[str] = (),
    source_flags: tuple[bool | None, bool | None] = (None, None),
) -> tuple[bool, bool]:
    ref_fields = [actual_backend, kernel_id, schedule_id, *reference_fields]
    ref_like = any(isinstance(field, str) and is_reference_like(field) for field in ref_fields)
    if production_ready is not None and not isinstance(production_ready, bool):
        raise ValueError("production_ready must be bool or None")
    if reference_only is not None and not isinstance(reference_only, bool):
        raise ValueError("reference_only must be bool or None")
    if capability_kind is not None:
        if capability_kind not in {"production", "reference", "deterministic"}:
            raise ValueError(f"invalid capability implementation_kind: {capability_kind!r}")
        if capability_kind == "production":
            if ref_like:
                raise ValueError("production capability cannot carry reference-like identity")
            base = (True, False)
        elif capability_kind == "reference":
            base = (False, True)
        else:
            base = (False, True) if ref_like else (False, False)
        if production_ready is not None and production_ready != base[0]:
            raise ValueError("explicit production_ready contradicts capability flags")
        if reference_only is not None and reference_only != base[1]:
            raise ValueError("explicit reference_only contradicts capability flags")
        result = base
    elif ref_like:
        if production_ready is True or reference_only is False:
            raise ValueError("reference-like identity contradicts explicit production flags")
        result = (False, True)
    else:
        if production_ready is None or reference_only is None:
            raise ValueError(
                "production_ready and reference_only are required without capability evidence"
            )
        if not isinstance(production_ready, bool) or not isinstance(reference_only, bool):
            raise ValueError("production_ready and reference_only must be bool")
        result = (production_ready, reference_only)
    source_production, source_reference = source_flags
    if source_production is not None:
        if production_ready is not None and production_ready != source_production:
            raise ValueError("explicit production_ready contradicts source provenance flags")
        if result[0] != source_production:
            raise ValueError("source provenance production_ready contradicts entry flags")
    if source_reference is not None:
        if reference_only is not None and reference_only != source_reference:
            raise ValueError("explicit reference_only contradicts source provenance flags")
        if result[1] != source_reference:
            raise ValueError("source provenance reference_only contradicts entry flags")
    return result


def _apply_readback_domain(
    aux: dict[str, str],
    *,
    role: str,
    readback_domain: str | None,
    source_producer: str | None,
    standard_detected: bool,
) -> None:
    if readback_domain not in {None, "standard_softmax", "qwen4_qsa"}:
        raise ValueError(f"invalid readback_domain: {readback_domain!r}")
    if readback_domain == "qwen4_qsa" and not role.startswith("qsa."):
        raise ValueError("readback_domain='qwen4_qsa' is only valid for qsa.* roles")
    if standard_detected:
        if role.startswith("qsa."):
            raise ValueError("standard-softmax attention provenance cannot be relabelled as QSA")
        aux["attention.readback_domain"] = "standard_softmax"
        return
    if role.startswith("qsa."):
        if readback_domain != "qwen4_qsa":
            raise ValueError("qsa.* adapters require explicit readback_domain='qwen4_qsa'")
        if (
            not isinstance(source_producer, str)
            or re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", source_producer) is None
            or is_placeholder_or_reference(source_producer)
        ):
            raise ValueError("qsa.* adapters require a valid source_producer token")
        aux["qsa.readback_domain"] = "qwen4_qsa"
        aux["qsa.producer"] = source_producer
    elif readback_domain == "standard_softmax":
        aux["attention.readback_domain"] = "standard_softmax"


def _cross_check_source_fields(
    provenance: Mapping[str, Any],
    *,
    kernel_id: str,
    schedule_id: str,
    accumulator_dtype: str | None,
    role: str,
) -> None:
    occurrences, problems = _collect_raw_scalar_evidence(provenance)
    if problems:
        raise ValueError(problems[0].message)
    facts = _ScalarEvidenceFacts(
        kernel_id=kernel_id,
        schedule_id=schedule_id,
        accumulator_dtype=normalize_accumulator_dtype(accumulator_dtype),
        requested_backend=None,
        role=role,
        check_requested=False,
    )
    result = _evaluate_scalar_evidence(occurrences, facts)
    for occurrence, _problem in result["invalid"]:
        if occurrence.group in {"kernel_id", "schedule_id"}:
            raise ValueError(
                f"invalid source {occurrence.group} field {occurrence.field}: {occurrence.value!r}"
            )
        if occurrence.group == "requested_backend":
            raise ValueError(
                f"invalid source requested_backend at {occurrence.key}: {occurrence.value!r}"
            )
        raise ValueError(
            f"invalid source accumulator dtype field {occurrence.field}: {occurrence.value!r}"
        )
    for group in ("kernel_id", "schedule_id", "accumulator_dtype"):
        if group in result["conflicts"]:
            if group == "accumulator_dtype":
                raise ValueError("conflicting accumulator dtype fields in source provenance")
            raise ValueError(f"conflicting {group} fields in source provenance")
    for preferred_group in ("kernel_id", "schedule_id", "accumulator_dtype"):
        if any(group == preferred_group for _, _, group in result["mismatches"]):
            if preferred_group == "accumulator_dtype":
                raise ValueError("explicit accumulator_dtype disagrees with source provenance")
            raise ValueError(f"explicit {preferred_group} disagrees with source provenance")
    explicit_acc = normalize_accumulator_dtype(accumulator_dtype)
    if (
        not result["parsed"].get("accumulator_dtype")
        and role in NULL_ACCUMULATOR_ROLES
        and explicit_acc is not None
    ):
        raise ValueError("no-accumulation role cannot carry source accumulator evidence")


def _dispatch_platform_check(provenance: Mapping[str, Any], platform: str) -> None:
    paths = {
        ("platform",),
        ("runtime_platform",),
        ("execution", "platform"),
        ("execution", "runtime_platform"),
    }
    found = _source_path_values(provenance, paths, label="platform")
    for path, values in found.items():
        path_label = ".".join(path)
        for value in values:
            if value is None:
                continue
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"invalid source platform value at {path_label}: {value!r}")
            if value != platform:
                raise ValueError(
                    f"source platform {value!r} at {path_label} does not match {platform!r}"
                )


def _extract_dispatch_target(
    provenance: Mapping[str, Any], explicit_target: str | None
) -> str | None:
    paths = {
        ("target",),
        ("execution", "target"),
        ("execution", "provider_target"),
        ("provider", "target"),
        ("linear_logp", "target"),
        ("semantic_instance", "target"),
        ("execution", "semantic_instance", "target"),
    }
    found = _source_path_values(provenance, paths, label="target")
    values: list[str] = []
    for path, path_values in found.items():
        path_label = ".".join(path)
        for value in path_values:
            if value is None:
                continue
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"invalid source target at {path_label}: {value!r}")
            values.append(value)
    if len(set(values)) > 1:
        raise ValueError("conflicting target fields in source provenance")
    if explicit_target is not None:
        if not isinstance(explicit_target, str) or not explicit_target.strip():
            raise ValueError("explicit target must be a non-empty string")
        if values and values[0] != explicit_target:
            raise ValueError("explicit target disagrees with source provenance")
        return explicit_target
    return values[0] if values else None


def _extract_recorded_requested_backend(provenance: Mapping[str, Any]) -> str | None:
    occurrences, problems = _collect_raw_scalar_evidence(provenance)
    if problems:
        raise ValueError(problems[0].message)
    requested = [
        occurrence for occurrence in occurrences if occurrence.group == "requested_backend"
    ]
    result = _evaluate_scalar_evidence(
        requested,
        _ScalarEvidenceFacts(
            kernel_id=None,
            schedule_id=None,
            accumulator_dtype=None,
            requested_backend=None,
            check_requested=False,
        ),
    )
    for occurrence, _problem in result["invalid"]:
        raise ValueError(
            f"invalid source requested_backend at {occurrence.key}: {occurrence.value!r}"
        )
    if "requested_backend" in result["conflicts"]:
        raise ValueError("conflicting requested_backend fields in source provenance")
    entries = result["parsed"].get("requested_backend", [])
    if not entries:
        return None
    return entries[0][1]


def _extract_capability_evidence(
    provenance: Mapping[str, Any],
) -> tuple[str | None, str | None]:
    capability_matches = [
        raw
        for key, raw in provenance.items()
        if isinstance(key, str) and key.strip().lower() == "capability"
    ]
    if len(capability_matches) > 1:
        raise ValueError("duplicate capability mappings in source provenance")
    capability = capability_matches[0] if capability_matches else None
    if capability is not None and not isinstance(capability, Mapping):
        raise ValueError("capability must be a mapping")

    def capability_field(name: str) -> Any:
        matches: list[Any] = []
        if isinstance(capability, Mapping):
            matches.extend(
                raw
                for key, raw in capability.items()
                if isinstance(key, str) and key.strip().lower() == name
            )
        matches.extend(
            raw
            for key, raw in provenance.items()
            if isinstance(key, str) and normalize_field_segments(key) == ("capability", name)
        )
        if not matches:
            return None
        if len(matches) > 1:
            raise ValueError(f"duplicate capability.{name} fields in source provenance")
        return matches[0]

    raw_kind = capability_field("implementation_kind")
    if raw_kind is not None:
        if not isinstance(raw_kind, str):
            raise ValueError("capability.implementation_kind must be a string")
        raw_kind = raw_kind.strip().lower()
    cap_backend = capability_field("backend_id")
    if cap_backend is not None and (not isinstance(cap_backend, str) or not cap_backend.strip()):
        raise ValueError("capability.backend_id must be a non-empty string")
    return raw_kind, cap_backend


_CAPABILITY_KINDS = frozenset({"production", "reference", "deterministic"})


def _validate_nested_backend_evidence(provenance: Mapping[str, Any]) -> None:
    core_entries_seen: list[tuple[str, str]] = []

    def visit(value: Any, path: str, context: tuple[str, ...]) -> None:
        if isinstance(value, Mapping):
            for key, raw in value.items():
                if not isinstance(key, str):
                    continue
                child_path = f"{path}.{key}"
                if has_malformed_field_segments(key):
                    raise ValueError(f"malformed dotted provenance key at {child_path}")
                key_parts = normalize_field_segments(key)
                lowered_parts = (*context, *key_parts)
                tail = lowered_parts[-1]
                if (
                    "implementation_kind" in lowered_parts[:-1]
                    and "capability" in lowered_parts[: lowered_parts.index("implementation_kind")]
                ):
                    raise ValueError(
                        f"malformed capability implementation_kind evidence at {child_path}"
                    )
                if any(
                    part in BACKEND_EVIDENCE_TAILS or part == "core_actual_backends"
                    for part in lowered_parts[:-1]
                ):
                    raise ValueError(f"malformed dotted backend evidence path at {child_path}")
                if tail == "capability":
                    if raw is None:
                        continue
                    if not isinstance(raw, Mapping):
                        raise ValueError(f"{child_path} capability must be a mapping")
                    visit(raw, child_path, lowered_parts)
                    continue
                if tail == "implementation_kind" and "capability" in lowered_parts[:-1]:
                    if not isinstance(raw, str) or not raw.strip():
                        raise ValueError(
                            f"invalid capability implementation_kind at {child_path}: {raw!r}"
                        )
                    kind = raw.strip().lower()
                    if kind not in _CAPABILITY_KINDS:
                        raise ValueError(
                            f"invalid capability implementation_kind at {child_path}: {raw!r}"
                        )
                    is_top_level = lowered_parts == ("capability", "implementation_kind")
                    if not is_top_level and kind != "production":
                        raise ValueError(
                            f"nested capability implementation_kind at {child_path} "
                            "must be production"
                        )
                    continue
                if tail == "core_actual_backends":
                    if raw is None:
                        continue
                    problems = _core_actual_backends_problems(raw)
                    if problems:
                        raise ValueError(
                            f"{child_path}: " + "; ".join(message for _, message in problems)
                        )
                    for entry_value in _core_actual_backends_entries(raw):
                        core_entries_seen.append((entry_value, child_path))
                    continue
                if tail in BACKEND_EVIDENCE_TAILS:
                    if raw is None:
                        continue
                    if not isinstance(raw, str) or not raw.strip():
                        raise ValueError(f"invalid backend evidence at {child_path}: {raw!r}")
                    if is_reference_like(raw):
                        raise ValueError(f"backend evidence at {child_path} is reference-like")
                    if placeholder_tokens_in(raw):
                        raise ValueError(
                            f"backend evidence at {child_path} contains placeholder token"
                        )
                    continue
                visit(raw, child_path, lowered_parts)
        elif isinstance(value, (list, tuple)):
            for index, item in enumerate(value):
                visit(item, f"{path}[{index}]", context)

    visit(provenance, "provenance", ())
    if len({entry_value for entry_value, _ in core_entries_seen}) > 1:
        raise ValueError("conflicting core_actual_backends evidence across provenance")


def _extract_phase_attestation(
    provenance: Mapping[str, Any],
    *,
    phase_scope: str,
    require_phase_marker: bool = True,
) -> dict[str, str]:
    observations: dict[str, list[tuple[str, Any]]] = {}

    def walk(value: Any, path_parts: tuple[str, ...], *, in_sequence: bool) -> None:
        if isinstance(value, Mapping):
            for key, raw in value.items():
                if not isinstance(key, str):
                    continue
                key_parts = tuple(part.strip() for part in key.split("."))
                lowered_parts = tuple(part.lower() for part in key_parts)
                if any(part in _PHASE_NON_MARKER_SEGMENTS for part in lowered_parts):
                    continue
                full_path = (*path_parts, *lowered_parts)
                if _phase_marker_malformed_extension(full_path, in_sequence=in_sequence):
                    raise ValueError("malformed phase marker source path at " + ".".join(key_parts))
                tail = full_path[-1]
                ancestors = full_path[:-1]
                if tail == "sequences" and isinstance(raw, (list, tuple)):
                    for item in raw:
                        walk(item, (), in_sequence=True)
                    continue
                if tail in _PHASE_ATTESTATION_MARKER_KEYS:
                    if tail == "mode":
                        if in_sequence:
                            mode_ok = ancestors == ("operator",)
                        else:
                            mode_ok = ancestors in _PHASE_MODE_ANCESTORS
                        if not mode_ok:
                            continue
                    if raw is not None:
                        observations.setdefault(tail, []).append((".".join(full_path), raw))
                    continue
                if isinstance(raw, Mapping):
                    walk(raw, full_path, in_sequence=in_sequence)
                elif isinstance(raw, (list, tuple)):
                    for item in raw:
                        walk(item, full_path, in_sequence=in_sequence)
        elif isinstance(value, (list, tuple)):
            for item in value:
                walk(item, path_parts, in_sequence=in_sequence)

    walk(provenance, (), in_sequence=False)

    def collect(key: str) -> list[Any]:
        return [value for _, value in observations.get(key, [])]

    def collect_sources(key: str) -> list[tuple[str, Any]]:
        return list(observations.get(key, []))

    if not require_phase_marker:
        marker_keys = (
            "attention_phase",
            "attention_mode",
            "mode",
            "prefill_request_count",
            "decode_request_count",
            "chunked_prefill_attested",
            "captured_attention_phases",
        )
        has_signal = any(collect(key) for key in marker_keys)
        if not has_signal:
            has_signal = any(
                isinstance(value, str) and value == "vllm_pcp_interleaved_kv"
                for value in collect("framework_layout")
            )
        if not has_signal:
            return {}

    def phase_value(value: Any, key: str) -> str:
        if not isinstance(value, str):
            raise ValueError(f"{key} must be a string, got {value!r}")
        if value == "pcp":
            if key == "attention_mode":
                raise ValueError("unsupported attention_mode value 'pcp'")
            return "pcp"
        if value in ("prefill", "chunked_prefill", "decode"):
            return value
        raise ValueError(f"unknown/ambiguous phase marker {key}={value!r}")

    explicit_attention_phase_values = [
        phase_value(v, "attention_phase") for v in collect("attention_phase")
    ]
    explicit_attention_phase = None
    if explicit_attention_phase_values:
        if len(set(explicit_attention_phase_values)) > 1:
            raise ValueError("conflicting attention_phase markers")
        explicit_attention_phase = explicit_attention_phase_values[0]
    attention_mode_values = [phase_value(v, "attention_mode") for v in collect("attention_mode")]
    if len(set(attention_mode_values)) > 1:
        raise ValueError("conflicting attention_mode markers")
    mode_values: list[str] = []
    for v in collect("mode"):
        if not isinstance(v, str):
            raise ValueError("mode provenance marker must be a string")
        if v == "mixed":
            raise ValueError("attention mode 'mixed' cannot be attributed to a phase")
        if v in ("prefill", "decode", "chunked_prefill"):
            mode_values.append(v)
        else:
            raise ValueError(f"unknown mode provenance marker {v!r}")
    phase_candidates = set()
    if explicit_attention_phase is not None and explicit_attention_phase != "pcp":
        phase_candidates.add(explicit_attention_phase)
    for value in attention_mode_values:
        if value != "pcp":
            phase_candidates.add(value)
    phase_candidates.update(mode_values)
    if len(phase_candidates) > 1:
        raise ValueError("conflicting phase markers in source provenance")
    explicit_phase = next(iter(phase_candidates)) if phase_candidates else None
    if "mixed" in explicit_attention_phase_values or "mixed" in attention_mode_values:
        raise ValueError("mixed phase cannot be attributed")
    # framework layouts
    layout_values = collect("framework_layout")
    for value in layout_values:
        if not isinstance(value, str):
            raise ValueError("framework_layout provenance marker must be a string")
    pcp_marker = any(value == "vllm_pcp_interleaved_kv" for value in layout_values)
    if explicit_attention_phase == "pcp" or "pcp" in attention_mode_values:
        pcp_marker = True
    # captured phases
    captured_set: set[str] = set()
    captured_sources: list[tuple[str, set[str]]] = []
    captured_lists = collect_sources("captured_attention_phases")
    for source_label, value in captured_lists:
        if not isinstance(value, (list, tuple)):
            raise ValueError("captured_attention_phases must be a list or tuple")
        source_phases: set[str] = set()
        for item in value:
            if not isinstance(item, str):
                raise ValueError("captured_attention_phases entries must be strings")
            if item == "mixed":
                raise ValueError("captured_attention_phases cannot contain mixed")
            if item == "pcp":
                pcp_marker = True
            elif item in ("prefill", "chunked_prefill", "decode"):
                source_phases.add(item)
                captured_set.add(item)
            else:
                raise ValueError(f"unknown captured attention phase {item!r}")
        captured_sources.append((source_label, source_phases))
    captured_single = next(iter(captured_set)) if len(captured_set) == 1 else None
    if len(captured_set) > 1:
        if explicit_phase is None or explicit_phase not in captured_set:
            raise ValueError(
                "captured_attention_phases with multiple phases requires matching explicit phase"
            )
    if explicit_phase is not None:
        for _, source_phases in captured_sources:
            if source_phases and explicit_phase not in source_phases:
                raise ValueError(
                    "captured_attention_phases at an individual source does not include "
                    "the explicit phase"
                )

    # counts
    def int_marker(key: str) -> int | None:
        values = collect(key)
        if not values:
            return None
        ints: set[int] = set()
        for value in values:
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{key} must be a nonnegative int")
            ints.add(value)
        if len(ints) > 1:
            raise ValueError(f"conflicting {key} markers")
        return next(iter(ints))

    prefill_count = int_marker("prefill_request_count")
    decode_count = int_marker("decode_request_count")
    if prefill_count and decode_count:
        raise ValueError("prefill_request_count and decode_request_count cannot both be positive")
    chunked_values: list[str] = []
    for value in collect("chunked_prefill_attested"):
        if isinstance(value, bool):
            chunked_values.append("true" if value else "false")
        elif isinstance(value, str) and value.lower() in {"true", "false"}:
            chunked_values.append(value.lower())
        else:
            raise ValueError("chunked_prefill_attested must be bool or 'true'/'false'")
    if len(set(chunked_values)) > 1:
        raise ValueError("conflicting chunked_prefill_attested markers")
    chunked = chunked_values[0] if chunked_values else None
    if pcp_marker:
        if explicit_attention_phase not in ("decode", "prefill", "chunked_prefill"):
            raise ValueError("PCP provenance requires explicit inner attention_phase")
        inner = explicit_attention_phase
        if not phase_scope.startswith("phase:"):
            raise ValueError("PCP provenance requires phase-scoped entry")
        if phase_scope[len("phase:") :] != inner:
            raise ValueError("PCP inner attention_phase must match phase_scope")
        if inner in ("prefill", "chunked_prefill"):
            expected_chunk = "true" if inner == "chunked_prefill" else "false"
            if chunked is None:
                if require_phase_marker:
                    raise ValueError(
                        "PCP prefill/chunked requires matching chunked_prefill_attested"
                    )
            elif chunked != expected_chunk:
                raise ValueError("PCP prefill/chunked requires matching chunked_prefill_attested")
        elif chunked == "true":
            raise ValueError("PCP decode cannot attest chunked_prefill")
        if decode_count and inner != "decode":
            raise ValueError("PCP non-decode phase has decode_request_count")
        if prefill_count and inner == "decode":
            raise ValueError("PCP decode has prefill_request_count")
        cp_world = _source_single_value(
            provenance, {("execution", "cp_world_size")}, label="cp_world_size"
        )
        cp_rank = _source_single_value(provenance, {("execution", "cp_rank")}, label="cp_rank")
        if (
            isinstance(cp_world, bool)
            or not isinstance(cp_world, int)
            or cp_world <= 0
            or isinstance(cp_rank, bool)
            or not isinstance(cp_rank, int)
            or not (0 <= cp_rank < cp_world)
        ):
            raise ValueError("PCP provenance requires valid cp_world_size/cp_rank")
        if (
            _source_single_value(provenance, {("execution", "kv_storage")}, label="kv_storage")
            != "token_sharded"
        ):
            raise ValueError("PCP provenance requires kv_storage=token_sharded")
        if (
            _source_single_value(
                provenance,
                {("execution", "attention_queries")},
                label="attention_queries",
            )
            != "disjoint_cp_partitions"
        ):
            raise ValueError("PCP provenance requires attention_queries=disjoint_cp_partitions")
        if (
            _source_single_value(
                provenance,
                {("execution", "attention_merge")},
                label="attention_merge",
            )
            != "rank_ordered_output_gather_no_reduction"
        ):
            raise ValueError("PCP provenance requires deterministic rank-ordered merge metadata")
        aux = {
            "dispatch.attention_phase": inner,
            "dispatch.pcp_cp_world_size": str(cp_world),
            "dispatch.pcp_cp_rank": str(cp_rank),
            "dispatch.pcp_kv_storage": "token_sharded",
            "dispatch.pcp_attention_queries": "disjoint_cp_partitions",
            "dispatch.pcp_attention_merge": "rank_ordered_output_gather_no_reduction",
        }
        if inner in ("prefill", "chunked_prefill"):
            aux["dispatch.chunked_prefill_attested"] = (
                "true" if inner == "chunked_prefill" else "false"
            )
        return aux
    if phase_scope.startswith("phase:"):
        expected_phase = phase_scope[len("phase:") :]
        if explicit_phase is None:
            if require_phase_marker:
                raise ValueError("phase-scoped entry requires explicit attention_phase/mode marker")
        elif explicit_phase != expected_phase:
            raise ValueError("explicit phase marker does not match phase_scope")
        if captured_set and expected_phase not in captured_set:
            raise ValueError("captured_attention_phases does not include phase_scope")
        for _, source_phases in captured_sources:
            if source_phases and expected_phase not in source_phases:
                raise ValueError("captured_attention_phases does not include phase_scope")
        if expected_phase in ("prefill", "chunked_prefill"):
            expected_chunk = "true" if expected_phase == "chunked_prefill" else "false"
            if chunked is None:
                if require_phase_marker:
                    raise ValueError(
                        "prefill/chunked_prefill requires matching chunked attestation"
                    )
            elif chunked != expected_chunk:
                raise ValueError("prefill/chunked_prefill requires matching chunked attestation")
        elif chunked == "true":
            raise ValueError("decode cannot attest chunked prefill")
        if expected_phase == "decode" and prefill_count:
            raise ValueError("decode phase cannot have prefill_request_count")
        if expected_phase in ("prefill", "chunked_prefill") and decode_count:
            raise ValueError("prefill/chunked phase cannot have decode_request_count")
        aux = {"dispatch.attention_phase": expected_phase}
        if expected_phase in ("prefill", "chunked_prefill"):
            aux["dispatch.chunked_prefill_attested"] = (
                "true" if expected_phase == "chunked_prefill" else "false"
            )
        return aux
    # phase_scope == "all": phase-agnostic provenance.
    if explicit_phase is not None:
        raise ValueError("phase-agnostic entry has single-phase provenance markers")
    if captured_single is not None:
        raise ValueError("phase-agnostic entry has single-phase captured marker")
    if prefill_count or decode_count:
        raise ValueError("phase-agnostic entry has request-count phase markers")
    if chunked is not None:
        raise ValueError("phase-agnostic entry has chunked_prefill_attested marker")
    return {}


def _infer_dispatch_source(provenance: Mapping[str, Any]) -> str:
    matches: list[str] = []
    entries = list(iter_normalized_mapping_entries(provenance))
    capability_present = any(path and path[0] == "capability" for path, _ in entries)
    contract_present = any(path and path[0] == "contract" for path, _ in entries)
    actual_present = any(path == ("actual_backend",) and raw is not None for path, raw in entries)
    interface_values = [
        raw for path, raw in entries if path == ("interface",) and isinstance(raw, str)
    ]
    if capability_present and contract_present and actual_present:
        matches.append("registry")
    for interface in interface_values:
        if interface.startswith("vllm."):
            matches.append("vllm")
        if interface.startswith("megatron."):
            matches.append("megatron")
        if interface == "vime.selected_logprob_provider":
            matches.append("vime")
    provider_markers = any(
        path in {("provider", "linear_logp"), ("provider", "provider")} for path, _ in entries
    )
    if provider_markers:
        if "vime" not in matches:
            matches.append("vime")
    provider_result_markers = any(
        path
        in {
            ("request",),
            ("execution",),
            ("cp_row_ownership",),
            ("token_row_ownership",),
            ("num_vocab_tiles",),
        }
        for path, _ in entries
    )
    if capability_present and contract_present and actual_present and provider_result_markers:
        if "vime" not in matches:
            matches.append("vime")
    if len(matches) != 1:
        if not matches:
            raise ValueError("could not infer provenance_source; pass explicit provenance_source")
        raise ValueError(
            f"ambiguous provenance_source matches {matches}; pass explicit provenance_source"
        )
    return matches[0]


def operator_backend_from_dispatch_provenance(
    provenance: Mapping[str, Any],
    *,
    role: str,
    layer_scope: str,
    phase_scope: str,
    platform: str,
    kernel_id: str,
    schedule_id: str,
    accumulator_dtype: str | None,
    split_policy: SplitPolicyReadback | Mapping[str, Any] | None,
    production_ready: bool | None = None,
    reference_only: bool | None = None,
    requested_backend: str | None = None,
    fallback_reason: str | None = None,
    provenance_source: str | None = None,
    target: str | None = None,
    quant_scale_rounding_id: str | None = None,
    auxiliary_evidence: Mapping[str, Any] | None = None,
    readback_domain: str | None = None,
    callsite_scope: str = "all",
    source_producer: str | None = None,
    operator_key: str | None = None,
) -> OperatorReadbackRecord:
    prov = _require_mapping(provenance, "provenance")
    if _contains_profile_only_evidence(prov):
        raise ValueError("profile_only provenance is not real execution evidence")
    _validate_nested_backend_evidence(prov)
    _validate_raw_descriptor_evidence(prov)
    key = _validate_adapter_scope(role, layer_scope, phase_scope, callsite_scope, operator_key)
    if not isinstance(platform, str) or platform not in PLATFORMS:
        raise ValueError(f"invalid platform: {platform!r}")
    if not isinstance(kernel_id, str) or not kernel_id.strip():
        raise ValueError("kernel_id must be a non-empty string")
    if not isinstance(schedule_id, str) or not schedule_id.strip():
        raise ValueError("schedule_id must be a non-empty string")
    acc = _resolve_accumulator(accumulator_dtype, role)
    split = _resolve_split_policy(split_policy, role)
    source_split_plans = _extract_source_split_plans(prov)
    sequence_topology = _validate_packed_sequence_evidence(prov)
    if provenance_source is not None:
        if provenance_source not in {"registry", "vllm", "megatron", "vime"}:
            raise ValueError(f"invalid provenance_source: {provenance_source!r}")
        source = provenance_source
    else:
        source = _infer_dispatch_source(prov)
    recorded_requested = _extract_recorded_requested_backend(prov)
    if requested_backend is None:
        if recorded_requested is None:
            raise ValueError("requested_backend is required")
        requested = recorded_requested
    else:
        if not isinstance(requested_backend, str) or not requested_backend.strip():
            raise ValueError("requested_backend must be a non-empty string")
        if recorded_requested is not None and recorded_requested != requested_backend:
            raise ValueError("requested_backend must not overwrite recorded provenance value")
        requested = requested_backend
    extra_aux = _normalize_aux_optional(auxiliary_evidence)
    _validate_cross_source_evidence_conflicts(prov, extra_aux)
    actual, actual_source = extract_actual_backend(prov, role=role)
    _cross_check_source_fields(
        prov,
        kernel_id=kernel_id,
        schedule_id=schedule_id,
        accumulator_dtype=acc,
        role=role,
    )
    _dispatch_platform_check(prov, platform)
    cap_kind, cap_backend = _extract_capability_evidence(prov)
    if cap_backend is not None and cap_backend != actual:
        raise ValueError("capability.backend_id disagrees with actual_backend")
    prod_flag, ref_flag = _resolve_flags(
        actual,
        kernel_id,
        schedule_id,
        production_ready,
        reference_only,
        capability_kind=cap_kind,
        source_flags=_extract_provenance_flags(prov),
    )
    nested_fb, nested_reasons = scan_fallback(prov)
    prior_rejections: tuple[str, ...] = ()
    raw_prior = prov.get("prior_rejections")
    if raw_prior is not None:
        prior_rejections = normalize_reason_tuple(raw_prior, "prior_rejections")
    reasons = set(nested_reasons)
    fallback = nested_fb
    if fallback_reason is not None:
        if not isinstance(fallback_reason, str) or not fallback_reason.strip():
            raise ValueError("fallback_reason must be a non-empty string")
        fallback = True
        reasons.add(fallback_reason)
    if fallback and source == "registry" and raw_prior:
        reasons.update(prior_rejections)
    if fallback and not reasons:
        raise ValueError("fallback requires at least one fallback reason")
    resolved_target = _extract_dispatch_target(prov, target)
    phase_aux = _extract_phase_attestation(prov, phase_scope=phase_scope)
    flat = flatten_provenance(prov, source=source, prefix=source)
    _strip_validated_split_plan_flat(flat, prefix=source, plans=source_split_plans)
    _merge_nested_topology_aux(flat, prov, prefix_parts=(source,))
    _merge_qsa_descriptor_aux(flat, prov, prefix_parts=(source,))
    sequence_aux = _sequence_topology_aux(source, sequence_topology)
    for aux_key, value in sequence_aux.items():
        if aux_key in flat and flat[aux_key] != value:
            raise ValueError(f"auxiliary evidence key collision at {aux_key!r}")
    base_aux: dict[str, str] = {
        "dispatch.provenance_source": source,
        "dispatch.actual_backend_source": actual_source,
        **flat,
        **phase_aux,
        **sequence_aux,
    }
    if resolved_target is not None:
        base_aux["dispatch.target"] = resolved_target
    standard = (
        _detect_standard_attention(prov)
        or _is_standard_attention_id(actual)
        or _is_standard_attention_id(kernel_id)
        or _is_standard_attention_id(schedule_id)
        or _is_standard_attention_id(requested)
    )
    aux = _finalize_adapter_aux(
        base_aux, extra_aux, role, readback_domain, source_producer, standard
    )
    _validate_adapter_split_plan_evidence(split, source_split_plans, aux)
    return _build_operator_record(
        key,
        locals(),
        requested_backend=requested,
        actual_backend=actual,
        split_policy=split,
        fallback=fallback,
        fallback_reasons=tuple(sorted(reasons)),
        prior_rejections=prior_rejections,
        check_phase_aux=True,
    )


def _reconcile_operator_readback_platform(
    provenance: Mapping[str, Any], platform: str
) -> tuple[str, bool]:
    paths = {
        ("platform",),
        ("execution", "platform"),
        ("runtime_platform",),
        ("execution", "runtime_platform"),
    }
    found = _source_path_values(provenance, paths, label="platform")
    for path, values in found.items():
        path_label = ".".join(path)
        for value in values:
            if value is not None and (not isinstance(value, str) or not value.strip()):
                raise ValueError(f"invalid operator_readback provenance {path_label}: {value!r}")

    def single(name: tuple[str, ...], values: list[Any]) -> Any:
        if not values:
            return None
        if len(values) > 1 and any(value != values[0] for value in values[1:]):
            raise ValueError(f"conflicting operator_readback provenance {'.'.join(name)}")
        return values[0]

    top_platform = single(("platform",), found[("platform",)])
    nested_platform = single(("execution", "platform"), found[("execution", "platform")])
    top_rt = single(("runtime_platform",), found[("runtime_platform",)])
    nested_rt = single(("execution", "runtime_platform"), found[("execution", "runtime_platform")])
    authored_present = top_platform is not None or nested_platform is not None
    for value in (top_platform, nested_platform):
        if value is not None and value != platform:
            raise ValueError("authored operator_readback platform disagrees with explicit platform")
    if nested_rt is not None and nested_rt != platform:
        raise ValueError("nested execution.runtime_platform must equal explicit platform")
    helper_injected = False
    if top_rt is not None and top_rt != platform:
        if platform == "rocm" and top_rt == "cuda" and nested_rt is None:
            helper_injected = True
        else:
            raise ValueError("operator_readback runtime_platform disagrees with explicit platform")
    if authored_present:
        platform_source = "authored_platform"
    elif (top_rt is not None and not helper_injected) or nested_rt is not None:
        platform_source = "runtime_platform"
    elif helper_injected:
        platform_source = "helper_injected_runtime_platform"
    else:
        raise ValueError("operator_readback provenance has no platform marker")
    return platform_source, helper_injected


def operator_backend_from_operator_readback(
    readback: Any,
    *,
    role: str,
    layer_scope: str,
    phase_scope: str,
    platform: str,
    kernel_id: str,
    schedule_id: str,
    accumulator_dtype: str | None,
    split_policy: SplitPolicyReadback | Mapping[str, Any] | None,
    requested_backend: str,
    production_ready: bool | None = None,
    reference_only: bool | None = None,
    readback_domain: str | None = None,
    quant_scale_rounding_id: str | None = None,
    fallback_reason: str | None = None,
    auxiliary_evidence: Mapping[str, Any] | None = None,
    callsite_scope: str = "all",
    source_producer: str | None = None,
    operator_key: str | None = None,
) -> OperatorReadbackRecord:
    key = _validate_adapter_scope(role, layer_scope, phase_scope, callsite_scope, operator_key)
    if not isinstance(platform, str) or platform not in PLATFORMS:
        raise ValueError(f"invalid platform: {platform!r}")
    for attr in (
        "framework",
        "target",
        "module",
        "case_id",
        "implementation",
        "backend_id",
        "call_count",
        "execution_mode",
        "provenance",
    ):
        if not hasattr(readback, attr):
            raise ValueError(f"operator readback missing attribute {attr!r}")
    call_count = readback.call_count
    if isinstance(call_count, bool) or not isinstance(call_count, int) or call_count <= 0:
        raise ValueError("operator readback call_count must be a positive int")
    implementation = readback.implementation
    if implementation not in {"rl_kernel", "production"}:
        raise ValueError(f"unsupported operator readback implementation: {implementation!r}")
    for attr in ("framework", "target", "module", "case_id", "backend_id", "execution_mode"):
        value = getattr(readback, attr)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"operator readback {attr} must be a non-empty string")
    prov = _require_mapping(readback.provenance, "readback.provenance")
    if _contains_profile_only_evidence(prov):
        raise ValueError("profile_only provenance is not real execution evidence")
    _validate_nested_backend_evidence(prov)
    _validate_raw_descriptor_evidence(prov)
    if not isinstance(kernel_id, str) or not kernel_id.strip():
        raise ValueError("kernel_id must be a non-empty string")
    if not isinstance(schedule_id, str) or not schedule_id.strip():
        raise ValueError("schedule_id must be a non-empty string")
    if not isinstance(requested_backend, str) or not requested_backend.strip():
        raise ValueError("requested_backend must be a non-empty string")
    recorded_requested = _extract_recorded_requested_backend(prov)
    if recorded_requested is not None and recorded_requested != requested_backend:
        raise ValueError("requested_backend must not overwrite recorded provenance value")
    if is_reference_like(readback.backend_id) or placeholder_tokens_in(readback.backend_id):
        raise ValueError("operator readback backend_id is reference/placeholder")
    acc = _resolve_accumulator(accumulator_dtype, role)
    split = _resolve_split_policy(split_policy, role)
    source_split_plans = _extract_source_split_plans(prov)
    sequence_topology = _validate_packed_sequence_evidence(prov)
    extra_aux = _normalize_aux_optional(auxiliary_evidence)
    _validate_cross_source_evidence_conflicts(prov, extra_aux)
    try:
        actual, actual_source = extract_actual_backend(prov, role=role)
    except ActualBackendUnresolvedError:
        actual = readback.backend_id
        actual_source = "readback.backend_id"
    _cross_check_source_fields(
        prov,
        kernel_id=kernel_id,
        schedule_id=schedule_id,
        accumulator_dtype=acc,
        role=role,
    )
    _extract_phase_attestation(prov, phase_scope=phase_scope, require_phase_marker=False)
    platform_source, helper_injected = _reconcile_operator_readback_platform(prov, platform)
    provenance_target = _extract_dispatch_target(prov, None)
    if provenance_target is not None and provenance_target != readback.target:
        raise ValueError("operator readback target disagrees with provenance target")
    nested_fb, nested_reasons = scan_fallback(prov)
    prior_rejections: tuple[str, ...] = ()
    raw_prior = prov.get("prior_rejections")
    if raw_prior is not None:
        prior_rejections = normalize_reason_tuple(raw_prior, "prior_rejections")
    reasons = set(nested_reasons)
    fallback = nested_fb
    if fallback_reason is not None:
        if not isinstance(fallback_reason, str) or not fallback_reason.strip():
            raise ValueError("fallback_reason must be a non-empty string")
        fallback = True
        reasons.add(fallback_reason)
    if fallback and raw_prior:
        reasons.update(prior_rejections)
    if fallback and not reasons:
        raise ValueError("operator readback fallback requires a reason")
    cap_kind, cap_backend = _extract_capability_evidence(prov)
    if cap_backend is not None and cap_backend != actual:
        raise ValueError("capability.backend_id disagrees with actual_backend")
    prod_flag, ref_flag = _resolve_flags(
        actual,
        kernel_id,
        schedule_id,
        production_ready,
        reference_only,
        capability_kind=cap_kind,
        reference_fields=(),
        source_flags=_extract_provenance_flags(prov),
    )
    flat = flatten_provenance(
        prov, source="operator_readback", prefix="operator_readback.provenance"
    )
    _strip_validated_split_plan_flat(
        flat,
        prefix="operator_readback.provenance",
        plans=source_split_plans,
    )
    if helper_injected:
        for flat_key in list(flat):
            if (
                not has_malformed_field_segments(flat_key)
                and normalize_field_key(flat_key) == "operator_readback.provenance.runtime_platform"
            ):
                flat.pop(flat_key, None)
    _merge_nested_topology_aux(flat, prov, prefix_parts=("operator_readback", "provenance"))
    _merge_qsa_descriptor_aux(flat, prov, prefix_parts=("operator_readback", "provenance"))
    sequence_aux = _sequence_topology_aux("operator_readback.provenance", sequence_topology)
    for aux_key, value in sequence_aux.items():
        if aux_key in flat and flat[aux_key] != value:
            raise ValueError(f"auxiliary evidence key collision at {aux_key!r}")
    base_aux: dict[str, str] = {
        "operator_readback.actual_backend_source": actual_source,
        "operator_readback.actual_backend": actual,
        "operator_readback.backend_id": readback.backend_id,
        "operator_readback.implementation": implementation,
        "operator_readback.framework": readback.framework,
        "operator_readback.target": readback.target,
        "operator_readback.module": readback.module,
        "operator_readback.case_id": readback.case_id,
        "operator_readback.execution_mode": readback.execution_mode,
        "operator_readback.platform_source": platform_source,
        **flat,
        **sequence_aux,
    }
    standard = (
        _detect_standard_attention(readback.backend_id)
        or _detect_standard_attention(prov)
        or _is_standard_attention_id(actual)
        or _is_standard_attention_id(kernel_id)
        or _is_standard_attention_id(schedule_id)
        or _is_standard_attention_id(requested_backend)
    )
    aux = _finalize_adapter_aux(
        base_aux, extra_aux, role, readback_domain, source_producer, standard
    )
    _validate_adapter_split_plan_evidence(split, source_split_plans, aux)
    return _build_operator_record(
        key,
        locals(),
        requested_backend=requested_backend,
        actual_backend=actual,
        split_policy=split,
        fallback=fallback,
        fallback_reasons=tuple(sorted(reasons)),
        prior_rejections=prior_rejections,
        check_phase_aux=True,
    )


def _default_cublaslt_probe() -> bool:
    import os

    import torch

    return (
        os.getenv("CUBLAS_WORKSPACE_CONFIG", "").strip() == ":16:8"
        and os.getenv("CUBLASLT_WORKSPACE_SIZE", "").strip() == "1"
        and bool(torch.cuda.is_available())
        and int(torch.cuda.get_device_capability()[0]) == 9
    )


def _default_sm90_probe() -> bool:
    try:
        from rl_engine.backends import extension

        extension_c = getattr(extension, "_C", None)
        marker = getattr(extension_c, "det_gemm_sm90_compiled", None)
        ext_available = bool(getattr(extension, "_EXT_AVAILABLE", False))
        return bool(ext_available and callable(marker) and marker())
    except (ImportError, AttributeError, RuntimeError) as exc:
        _LOGGER.debug("sm90 strict GEMM probe unavailable: %s", exc)
        return False


def _default_rocm_mfma_probe() -> bool:
    import torch

    if not torch.cuda.is_available():
        return False
    try:
        from rl_engine.backends.shared.triton.gemm.det_gemm import _device_arch

        if _device_arch(torch.cuda.current_device()) != "gfx942":
            return False
    except (ImportError, AttributeError, RuntimeError) as exc:
        _LOGGER.debug("ROCm MFMA device-arch probe unavailable: %s", exc)
        return False
    try:
        from rl_engine.ops.gemm import det_gemm as gemm

        backend = getattr(gemm, "det_gemm_backend", None)
        return bool(callable(backend) and backend() == "triton_mfma")
    except (ImportError, AttributeError, RuntimeError) as exc:
        _LOGGER.debug("ROCm MFMA backend probe unavailable: %s", exc)
        return False


_MFMA_GEMM_CONTRACT_ID = "rlkernel.det_gemm.triton_mfma_rocm.v1"


def _call_probe(probe: Any, default: Any) -> bool:
    target = default if probe is None else probe
    if callable(target):
        return bool(target())
    return bool(target)


def operator_backend_from_gemm_backend(
    *,
    role: str,
    layer_scope: str,
    phase_scope: str,
    platform: str,
    kernel_id: str,
    schedule_id: str,
    accumulator_dtype: str | None,
    split_policy: SplitPolicyReadback | Mapping[str, Any] | None,
    requested_backend: str,
    fallback: bool,
    fallback_reasons: Sequence[str],
    production_ready: bool | None = None,
    reference_only: bool | None = None,
    quant_scale_rounding_id: str | None = None,
    auxiliary_evidence: Mapping[str, Any] | None = None,
    readback_domain: str | None = None,
    callsite_scope: str = "all",
    source_producer: str | None = None,
    operator_key: str | None = None,
    gemm_contract_probe: Any = None,
    gemm_sm90_probe: Any = None,
    gemm_rocm_mfma_probe: Any = None,
) -> OperatorReadbackRecord:
    key = _validate_adapter_scope(role, layer_scope, phase_scope, callsite_scope, operator_key)
    if not isinstance(platform, str) or platform not in PLATFORMS:
        raise ValueError(f"invalid platform: {platform!r}")
    for name, value in (("kernel_id", kernel_id), ("schedule_id", schedule_id)):
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{name} must be a non-empty string")
    if not isinstance(requested_backend, str) or not requested_backend.strip():
        raise ValueError("requested_backend must be a non-empty string")
    acc = _resolve_accumulator(accumulator_dtype, role)
    split = _resolve_split_policy(split_policy, role)
    if not isinstance(fallback, bool):
        raise ValueError("fallback must be bool")
    if isinstance(fallback_reasons, (str, bytes)) or not isinstance(fallback_reasons, Sequence):
        raise ValueError("fallback_reasons must be a sequence of strings")
    if any(not isinstance(item, str) for item in fallback_reasons):
        raise ValueError("fallback_reasons must be strings")
    fallback_reasons = normalize_reason_tuple(tuple(fallback_reasons), "fallback_reasons")
    from rl_engine.ops.gemm import det_gemm as gemm

    actual = gemm.det_gemm_backend_id()
    helper_reason = gemm.det_gemm_fallback_reason()
    if not isinstance(actual, str) or not actual.strip():
        raise ValueError("det_gemm_backend_id() returned an invalid backend ID")
    reasons = set(fallback_reasons)
    effective_fallback = bool(fallback or helper_reason is not None)
    if helper_reason is not None:
        if not isinstance(helper_reason, str) or not helper_reason.strip():
            raise ValueError("det_gemm_fallback_reason() returned an invalid reason")
        reasons.add(helper_reason)
    if effective_fallback and not reasons:
        raise ValueError("gemm fallback requires fallback_reasons")
    if not effective_fallback and reasons:
        raise ValueError("fallback_reasons supplied with fallback=False")
    if actual == "rlkernel.det_gemm.cublaslt_nosplitk.v1":
        if not _call_probe(gemm_contract_probe, _default_cublaslt_probe):
            raise ValueError("cublaslt_nosplitk startup contract is not configured")
    elif actual == "rlkernel.det_gemm.sm90.v1":
        if not _call_probe(gemm_sm90_probe, _default_sm90_probe):
            raise ValueError("sm90 strict GEMM extension is unavailable")
    elif actual == _MFMA_GEMM_CONTRACT_ID:
        if not _call_probe(gemm_rocm_mfma_probe, _default_rocm_mfma_probe):
            raise ValueError("ROCm MFMA strict GEMM is unavailable/unqualified")
    prod_flag, ref_flag = _resolve_flags(
        actual,
        kernel_id,
        schedule_id,
        production_ready,
        reference_only,
        reference_fields=(requested_backend,),
    )
    base_aux: dict[str, str] = {}
    standard = (
        _detect_standard_attention(actual)
        or _is_standard_attention_id(kernel_id)
        or _is_standard_attention_id(schedule_id)
        or _is_standard_attention_id(requested_backend)
    )
    extra_aux = _normalize_aux_optional(auxiliary_evidence)
    aux = _finalize_adapter_aux(
        base_aux, extra_aux, role, readback_domain, source_producer, standard
    )
    return _build_operator_record(
        key,
        locals(),
        requested_backend=requested_backend,
        actual_backend=actual,
        split_policy=split,
        fallback=effective_fallback,
        fallback_reasons=tuple(sorted(reasons)),
    )


def operator_backend_from_attention_plan(
    plan: Any,
    *,
    role: str,
    layer_scope: str,
    phase_scope: str,
    platform: str,
    kernel_id: str,
    schedule_id: str,
    actual_backend: str,
    requested_backend: str,
    production_ready: bool | None = None,
    reference_only: bool | None = None,
    accumulator_dtype: str | None = None,
    quant_scale_rounding_id: str | None = None,
    expected_fallback: bool | None = None,
    readback_domain: str | None = None,
    auxiliary_evidence: Mapping[str, Any] | None = None,
    callsite_scope: str = "all",
    source_producer: str | None = None,
    operator_key: str | None = None,
) -> OperatorReadbackRecord:
    if role not in {"qsa.attention.prefill", "qsa.attention.decode"}:
        raise ValueError("attention plan adapter accepts only qsa.attention.prefill/decode")
    key = _validate_adapter_scope(role, layer_scope, phase_scope, callsite_scope, operator_key)
    if not isinstance(platform, str) or platform not in PLATFORMS:
        raise ValueError(f"invalid platform: {platform!r}")
    for name, value in (
        ("kernel_id", kernel_id),
        ("schedule_id", schedule_id),
        ("actual_backend", actual_backend),
        ("requested_backend", requested_backend),
    ):
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{name} must be a non-empty string")
    for attr in (
        "requested_mode",
        "requested_split_size",
        "actual_mode",
        "actual_split_size",
        "boundaries",
        "merge_order",
        "acc_dtype",
        "downcast_at",
        "backend",
        "source",
        "fallback",
        "fallback_reason",
    ):
        if not hasattr(plan, attr):
            raise ValueError(f"attention plan missing attribute {attr!r}")
    requested_mode = plan.requested_mode
    requested_mode = requested_mode.value if isinstance(requested_mode, Enum) else requested_mode
    actual_mode_raw = plan.actual_mode
    if actual_mode_raw is None:
        raise ValueError("attention plan requires non-None actual_mode")
    actual_mode = actual_mode_raw.value if isinstance(actual_mode_raw, Enum) else actual_mode_raw
    if requested_mode not in SPLIT_MODES or actual_mode not in SPLIT_MODES:
        raise ValueError("attention plan has invalid split mode")
    plan_fallback = bool(plan.fallback)
    if expected_fallback is not None:
        if not isinstance(expected_fallback, bool):
            raise ValueError("expected_fallback must be bool or None")
        if expected_fallback != plan_fallback:
            raise ValueError("expected_fallback disagrees with plan.fallback")
    plan_reason = plan.fallback_reason
    if plan_fallback:
        if not isinstance(plan_reason, str) or not plan_reason.strip():
            raise ValueError("fallback plan requires fallback_reason")
    elif plan_reason is not None:
        raise ValueError("non-fallback plan must have fallback_reason None")
    merge_order = plan.merge_order
    merge_order = merge_order.value if isinstance(merge_order, Enum) else merge_order
    downcast_at = plan.downcast_at
    downcast_at = downcast_at.value if isinstance(downcast_at, Enum) else downcast_at
    plan_acc = plan.acc_dtype
    plan_acc = plan_acc.value if isinstance(plan_acc, Enum) else plan_acc
    normalized_plan_acc = normalize_accumulator_dtype(plan_acc)
    if normalized_plan_acc is None:
        raise ValueError("plan must carry an accumulator dtype")
    if accumulator_dtype is not None:
        explicit_acc = normalize_accumulator_dtype(accumulator_dtype)
        if explicit_acc != normalized_plan_acc:
            raise ValueError("explicit accumulator_dtype disagrees with plan acc_dtype")
    acc = normalized_plan_acc
    backend = plan.backend
    source = plan.source
    if not isinstance(backend, str) or not backend.strip():
        raise ValueError("plan backend must be a non-empty string")
    if not isinstance(source, str) or not source.strip():
        raise ValueError("plan source must be a non-empty string")
    boundaries = tuple(tuple(boundary) for boundary in plan.boundaries)
    if requested_mode == "disabled" and actual_mode == "disabled" and not plan_fallback:
        split = _disabled_split_policy()
        plan_aux: dict[str, str] = {}
    else:
        if not boundaries:
            raise ValueError("non-none attention plan requires boundaries")
        if boundaries[0][0] != 0:
            raise ValueError("attention plan boundaries must start at 0")
        total_units = boundaries[-1][1]
        if not plan_fallback:
            _validate_split_plan_backend_adapter(platform, backend, source)
        plan_aux = {"split.plan_backend": backend}
        split = SplitPolicyReadback(
            split_kind="kv_tokens",
            requested_mode=requested_mode,
            requested_split_size=plan.requested_split_size,
            actual_mode=actual_mode,
            actual_split_size=plan.actual_split_size,
            splits=len(boundaries),
            boundaries=boundaries,
            total_units=total_units,
            merge_order=merge_order,
            downcast_at=downcast_at,
            source=source,
            fallback=plan_fallback,
            fallback_reasons=(plan_reason,) if plan_fallback and plan_reason else (),
        )
    prod_flag, ref_flag = _resolve_flags(
        actual_backend,
        kernel_id,
        schedule_id,
        production_ready,
        reference_only,
    )
    standard = any(
        _is_standard_attention_id(value)
        for value in (
            actual_backend,
            kernel_id,
            schedule_id,
            requested_backend,
            backend,
            source,
        )
    )
    base_aux: dict[str, str] = dict(plan_aux)
    extra_aux = _normalize_aux_optional(auxiliary_evidence)
    aux = _finalize_adapter_aux(
        base_aux, extra_aux, role, readback_domain, source_producer, standard
    )
    return _build_operator_record(
        key,
        locals(),
        requested_backend=requested_backend,
        actual_backend=actual_backend,
        split_policy=split,
        fallback=plan_fallback,
        fallback_reasons=(plan_reason,) if plan_fallback and plan_reason else (),
    )


def _semantic_attr(obj: Any, name: str) -> Any:
    if not hasattr(obj, name):
        raise ValueError(f"semantic object missing attribute {name!r}")
    return getattr(obj, name)


def operator_backend_from_semantic_instance(
    resolution: Any,
    instance: Any,
    *,
    role: str,
    layer_scope: str,
    phase_scope: str,
    platform: str,
    kernel_id: str,
    schedule_id: str,
    accumulator_dtype: str | None,
    split_policy: SplitPolicyReadback | Mapping[str, Any] | None,
    requested_backend: str,
    production_ready: bool | None = None,
    reference_only: bool | None = None,
    readback_domain: str | None = None,
    quant_scale_rounding_id: str | None = None,
    auxiliary_evidence: Mapping[str, Any] | None = None,
    callsite_scope: str = "all",
    source_producer: str | None = None,
    operator_key: str | None = None,
) -> OperatorReadbackRecord:
    key = _validate_adapter_scope(role, layer_scope, phase_scope, callsite_scope, operator_key)
    if not isinstance(platform, str) or platform not in PLATFORMS:
        raise ValueError(f"invalid platform: {platform!r}")
    for name, value in (
        ("kernel_id", kernel_id),
        ("schedule_id", schedule_id),
        ("requested_backend", requested_backend),
    ):
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{name} must be a non-empty string")
    acc = _resolve_accumulator(accumulator_dtype, role)
    split = _resolve_split_policy(split_policy, role)
    descriptor = _semantic_attr(resolution, "descriptor")
    trace = _semantic_attr(resolution, "trace")
    if _semantic_attr(resolution, "strict") is not True:
        raise ValueError("semantic resolution must be strict")
    if _semantic_attr(trace, "strict") is not True:
        raise ValueError("semantic trace must be strict")
    if _semantic_attr(trace, "status") != "resolved":
        raise ValueError("semantic trace must be resolved")
    descriptor_semantic = _semantic_attr(descriptor, "semantic_op")
    descriptor_backend = _semantic_attr(descriptor, "backend_id")
    descriptor_fp = _semantic_attr(descriptor, "descriptor_fingerprint")
    descriptor_impl = _semantic_attr(descriptor, "implementation_reference")
    trace_semantic = _semantic_attr(trace, "semantic_op")
    trace_backend = _semantic_attr(trace, "concrete_backend")
    trace_descriptor_fp = _semantic_attr(trace, "descriptor_fingerprint")
    trace_impl = _semantic_attr(trace, "implementation_reference")
    trace_target = _semantic_attr(trace, "target")
    resolution_target = _semantic_attr(resolution, "target")
    instance_semantic = _semantic_attr(instance, "semantic_op")
    instance_backend = _semantic_attr(instance, "backend_id")
    instance_target = _semantic_attr(instance, "target")
    instance_factory = _semantic_attr(instance, "factory_reference")
    instance_descriptor_fp = _semantic_attr(instance, "descriptor_fingerprint")
    if trace_semantic != descriptor_semantic or instance_semantic != descriptor_semantic:
        raise ValueError("semantic_op relation mismatch")
    if (
        trace_backend != descriptor_backend
        or descriptor_backend != instance_backend
        or not isinstance(instance_backend, str)
        or not instance_backend
    ):
        raise ValueError("backend relation mismatch")
    if (
        trace_descriptor_fp != descriptor_fp
        or descriptor_fp != instance_descriptor_fp
        or not isinstance(instance_descriptor_fp, str)
        or _HEX64_RE.fullmatch(instance_descriptor_fp) is None
    ):
        raise ValueError("descriptor_fingerprint relation mismatch")
    if (
        trace_impl != descriptor_impl
        or descriptor_impl != instance_factory
        or not isinstance(instance_factory, str)
        or not instance_factory
    ):
        raise ValueError("implementation_reference relation mismatch")
    if trace_target != resolution_target or resolution_target != instance_target:
        raise ValueError("target relation mismatch")
    implementation_fingerprint = _semantic_attr(instance, "implementation_fingerprint")
    instance_fingerprint = _semantic_attr(instance, "instance_fingerprint")
    for fp_name, fp_value in (
        ("implementation_fingerprint", implementation_fingerprint),
        ("instance_fingerprint", instance_fingerprint),
    ):
        if not isinstance(fp_value, str) or _HEX64_RE.fullmatch(fp_value) is None:
            raise ValueError(f"{fp_name} must be a lowercase 64-hex sha256")
    concrete = _semantic_attr(instance, "concrete_implementation")
    if not isinstance(concrete, str) or not concrete:
        raise ValueError("concrete_implementation must be a non-empty string")
    attempts = _semantic_attr(trace, "fallback_attempts")
    if not isinstance(attempts, (list, tuple)) or any(
        not isinstance(item, str) for item in attempts
    ):
        raise ValueError("fallback_attempts must be a tuple of strings")
    trace_requested = _semantic_attr(trace, "requested_backend")
    if not isinstance(trace_requested, str) or not trace_requested:
        raise ValueError("trace.requested_backend must be a non-empty string")
    if requested_backend != trace_requested:
        raise ValueError("explicit requested_backend must match trace.requested_backend")
    fallback = bool(attempts)
    prior_rejections = tuple(sorted(set(attempts)))
    fallback_reasons = tuple(
        sorted({f"semantic_resolution_fallback:{attempt}" for attempt in attempts})
    )
    reference_fields = (concrete, str(descriptor_impl), str(instance_factory))
    prod_flag, ref_flag = _resolve_flags(
        instance_backend,
        kernel_id,
        schedule_id,
        production_ready,
        reference_only,
        reference_fields=reference_fields,
    )
    standard_payload = {
        "descriptor": {
            "backend_id": descriptor_backend,
            "semantic_op": descriptor_semantic,
            "implementation_reference": descriptor_impl,
        },
        "trace": {
            "concrete_backend": trace_backend,
            "implementation_reference": trace_impl,
        },
        "instance": {
            "backend_id": instance_backend,
            "concrete_implementation": concrete,
            "factory_reference": instance_factory,
        },
    }
    standard = (
        _detect_standard_attention(standard_payload)
        or _is_standard_attention_id(kernel_id)
        or _is_standard_attention_id(schedule_id)
        or _is_standard_attention_id(requested_backend)
    )
    base_aux: dict[str, str] = {
        "semantic.backend_id": instance_backend,
        "semantic.semantic_op": descriptor_semantic,
        "semantic.concrete_implementation": concrete,
        "semantic.implementation_reference": instance_factory,
        "semantic.descriptor_fingerprint": instance_descriptor_fp,
        "semantic.implementation_fingerprint": implementation_fingerprint,
        "semantic.instance_fingerprint": instance_fingerprint,
        "semantic.requested_backend": trace_requested,
        "semantic.target": resolution_target,
    }
    extra_aux = _normalize_aux_optional(auxiliary_evidence)
    aux = _finalize_adapter_aux(
        base_aux, extra_aux, role, readback_domain, source_producer, standard
    )
    return _build_operator_record(
        key,
        locals(),
        requested_backend=requested_backend,
        actual_backend=instance_backend,
        split_policy=split,
        fallback=fallback,
        fallback_reasons=fallback_reasons,
        prior_rejections=prior_rejections,
    )
