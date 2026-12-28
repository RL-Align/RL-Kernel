# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""
Qwen4 auxiliary-evidence validation: fallback, phase, topology, backend, descriptor, and policy
evidence.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from typing import Any

from rl_engine.runtime.provenance.qwen4_common import (
    _AUX_SCOPED_ACCUMULATOR_EVIDENCE_FIELDS,
    _OPAQUE_PROVENANCE_SEGMENTS,
    _PHASE_MODE_ANCESTORS,
    OFFICIAL_PHASES,
    OPERATOR_ACCUMULATOR_DTYPE,
    OPERATOR_DOMAIN_MISMATCH,
    OPERATOR_FALLBACK,
    OPERATOR_NOT_PRODUCTION_READY,
    OPERATOR_PHASE_MISMATCH,
    OPERATOR_PLACEHOLDER,
    OPERATOR_PLATFORM_MISMATCH,
    OPERATOR_POLICY_INVALID,
    OPERATOR_POLICY_MISMATCH,
    OPERATOR_REFERENCE_ONLY,
    TOPOLOGY_MEMBERSHIP,
    _add_issue,
    _core_actual_backends_entries,
    _core_actual_backends_problems,
    _strip_aux_source_prefix,
)
from rl_engine.runtime.provenance.qwen4_evidence import (
    _aux_standard_attention_evidence,
    _collect_aux_scalar_evidence,
    _documented_evidence_path_malformed,
    _evaluate_scalar_evidence,
    _ScalarEvidenceFacts,
    _validate_aux_descriptor_evidence,
)
from rl_engine.runtime.provenance.qwen4_schema import (
    Qwen4OperatorEntry,
)
from rl_engine.runtime.provenance.readback import (
    BACKEND_EVIDENCE_TAILS,
    GEMM_ROLES,
    RuntimeProvenanceIssue,
    RuntimeTopologyReadback,
    aux_fallback_violation,
    canonical_json,
    classify_backend_evidence_path,
    collect_dotted_path_evidence,
    has_malformed_field_segments,
    is_false_like_text,
    is_reference_like,
    normalize_accumulator_dtype,
    normalize_field_key,
    normalize_field_segments,
    parse_evidence_int,
    placeholder_tokens_in,
    register_scalar_backend_alias,
    validate_scalar_backend_aliases,
)


def _aux_has_fallback(aux: Mapping[str, str]) -> bool:
    return any(aux_fallback_violation(key, value) for key, value in aux.items())


def _validate_aux_fallback(
    aux: Mapping[str, str], op_path: str, issues: list[RuntimeProvenanceIssue]
) -> None:
    for key, value in aux.items():
        if aux_fallback_violation(key, value):
            _add_issue(
                issues,
                OPERATOR_FALLBACK,
                f"{op_path}.auxiliary_evidence.{key}",
                "fallback-like auxiliary evidence must be false",
            )


_PHASE_MARKER_TAILS = frozenset(
    {
        "attention_phase",
        "attention_mode",
        "mode",
        "prefill_request_count",
        "decode_request_count",
        "chunked_prefill_attested",
        "captured_attention_phases",
    }
)

_PHASE_SOURCE_PREFIXES = frozenset({"registry", "vllm", "megatron", "vime"})

_PHASE_EXTENSION_TAILS = frozenset(
    {
        "attention_phase",
        "attention_mode",
        "prefill_request_count",
        "decode_request_count",
        "chunked_prefill_attested",
        "captured_attention_phases",
    }
)

_PCP_AUX_HEAD_NAMES = frozenset(
    {
        "pcp_cp_world_size",
        "pcp_cp_rank",
        "pcp_kv_storage",
        "pcp_attention_queries",
        "pcp_attention_merge",
    }
)


def _phase_mode_marker_position(ancestors: tuple[str, ...], *, in_sequence: bool = False) -> bool:
    if in_sequence:
        return ancestors == ("operator",)
    if ancestors in _PHASE_MODE_ANCESTORS:
        return True
    if ancestors and ancestors[-1] == "operator":
        if len(ancestors) >= 2 and ancestors[-2] == "sequences":
            return True
        if len(ancestors) >= 3 and ancestors[-2].isdigit() and ancestors[-3] == "sequences":
            return True
    return False


def _phase_marker_malformed_extension(path: tuple[str, ...], *, in_sequence: bool = False) -> bool:
    if any(part in _PHASE_NON_MARKER_SEGMENTS for part in path):
        return False
    if len(path) < 2:
        return False
    for prefix_len in range(1, len(path)):
        prefix = path[:prefix_len]
        tail = prefix[-1]
        if tail in _PHASE_EXTENSION_TAILS:
            return True
        if tail == "mode" and _phase_mode_marker_position(prefix[:-1], in_sequence=in_sequence):
            return True
    return False


def _pcp_aux_key_malformed(segments: tuple[str, ...]) -> bool:
    for candidate in (segments, _strip_aux_source_prefix(segments)):
        if len(candidate) >= 2 and candidate[0] == "dispatch":
            if candidate[1].startswith("pcp_") and (
                len(candidate) != 2 or candidate[1] not in _PCP_AUX_HEAD_NAMES
            ):
                return True
    return False


_PHASE_NON_MARKER_SEGMENTS = frozenset(
    {
        "request",
        "requests",
        "requested",
        "config",
        "configuration",
        "contract",
        "sharding",
        "spec",
        "plan",
        "plans",
        "plan_only",
        "split",
        "split_kv",
        "capability",
        "provider",
        "linear_logp",
        "semantic_instance",
        "deterministic_projection",
    }
)


def _is_phase_marker_aux_key(aux_key: str) -> bool:
    parts = list(normalize_field_segments(aux_key))
    if not parts:
        return False
    tail = parts[-1]
    if tail not in _PHASE_MARKER_TAILS:
        return False
    if len(parts) == 1:
        return True
    if ".".join(parts) in {"dispatch.attention_phase", "dispatch.chunked_prefill_attested"}:
        return True

    def marker_tail_after_prefix(rest: list[str]) -> bool:
        if any(segment in _PHASE_NON_MARKER_SEGMENTS for segment in rest):
            return False
        if len(rest) == 1:
            return True
        if tail == "mode":
            return tuple(rest[:-1]) in {("execution",), ("execution", "operator")}
        return True

    if parts[0] in _PHASE_SOURCE_PREFIXES:
        return marker_tail_after_prefix(parts[1:])
    if parts[0] == "operator_readback" and len(parts) >= 3 and parts[1] == "provenance":
        return marker_tail_after_prefix(parts[2:])
    return False


def _validate_non_dispatch_phase_aux(
    entry: Qwen4OperatorEntry,
    *,
    op_path: str,
    issues: list[RuntimeProvenanceIssue],
) -> None:
    if not entry.phase_scope.startswith("phase:"):
        return
    expected_phase = entry.phase_scope[len("phase:") :]
    aux = entry.auxiliary_evidence
    markers: list[tuple[str, str, str]] = []
    for aux_key, aux_value in sorted(aux.items()):
        lowered_key = normalize_field_key(aux_key)
        if lowered_key.startswith("dispatch."):
            continue
        if not _is_phase_marker_aux_key(aux_key):
            continue
        segments = normalize_field_segments(aux_key)
        tail = segments[-1] if segments else ""
        markers.append((aux_key, tail, aux_value))
    if not markers:
        return
    prefill_positive = False
    decode_positive = False
    explicit_phase_markers: list[str] = []
    captured_phase_sources: list[tuple[str, set[str]]] = []
    dispatch_aux, _ = _normalized_dispatch_aux(aux)
    dispatch_phase_marker = dispatch_aux.get("dispatch.attention_phase")
    if isinstance(dispatch_phase_marker, str) and dispatch_phase_marker in OFFICIAL_PHASES:
        explicit_phase_markers.append(dispatch_phase_marker)
    for aux_key, tail, aux_value in markers:
        path = f"{op_path}.auxiliary_evidence.{aux_key}"
        lowered = aux_value.strip().lower()
        if tail in {"attention_phase", "attention_mode", "mode"}:
            if lowered == "mixed" or lowered not in OFFICIAL_PHASES:
                _add_issue(
                    issues,
                    OPERATOR_PHASE_MISMATCH,
                    path,
                    "phase marker is mixed or outside the official phase vocabulary",
                )
            else:
                explicit_phase_markers.append(lowered)
                if lowered != expected_phase:
                    _add_issue(
                        issues,
                        OPERATOR_PHASE_MISMATCH,
                        path,
                        "phase marker conflicts with phase_scope",
                    )
        elif tail in {"prefill_request_count", "decode_request_count"}:
            count = parse_evidence_int(lowered)
            if count is None or re.fullmatch(r"[0-9]+", lowered) is None:
                _add_issue(
                    issues,
                    OPERATOR_PHASE_MISMATCH,
                    path,
                    "request count phase marker must be a nonnegative int",
                )
                continue
            if count <= 0:
                continue
            if tail == "prefill_request_count":
                prefill_positive = True
                if expected_phase == "decode":
                    _add_issue(
                        issues,
                        OPERATOR_PHASE_MISMATCH,
                        path,
                        "decode phase_scope conflicts with positive prefill_request_count",
                    )
            else:
                decode_positive = True
                if expected_phase in ("prefill", "chunked_prefill"):
                    _add_issue(
                        issues,
                        OPERATOR_PHASE_MISMATCH,
                        path,
                        "prefill phase_scope conflicts with positive decode_request_count",
                    )
        elif tail == "chunked_prefill_attested":
            if lowered not in {"true", "false"}:
                _add_issue(
                    issues,
                    OPERATOR_PHASE_MISMATCH,
                    path,
                    "chunked_prefill_attested must be true/false",
                )
                continue
            chunked = lowered == "true"
            if expected_phase == "chunked_prefill" and not chunked:
                _add_issue(
                    issues,
                    OPERATOR_PHASE_MISMATCH,
                    path,
                    "chunked_prefill phase_scope requires chunked attestation true",
                )
            elif expected_phase in ("prefill", "decode") and chunked:
                _add_issue(
                    issues,
                    OPERATOR_PHASE_MISMATCH,
                    path,
                    "non-chunked phase_scope cannot attest chunked prefill",
                )
        elif tail == "captured_attention_phases":
            try:
                payload = json.loads(aux_value)
            except (TypeError, ValueError):
                _add_issue(
                    issues,
                    OPERATOR_PHASE_MISMATCH,
                    path,
                    "captured_attention_phases must be a JSON list",
                )
                continue
            if not isinstance(payload, list) or any(not isinstance(item, str) for item in payload):
                _add_issue(
                    issues,
                    OPERATOR_PHASE_MISMATCH,
                    path,
                    "captured_attention_phases must be a list of phase strings",
                )
                continue
            if "mixed" in payload:
                _add_issue(
                    issues,
                    OPERATOR_PHASE_MISMATCH,
                    path,
                    "captured_attention_phases cannot contain mixed",
                )
                continue
            pcp_captured = "pcp" in payload
            phase_payload = [item for item in payload if item != "pcp"]
            unknown = sorted(set(phase_payload) - set(OFFICIAL_PHASES))
            if unknown:
                _add_issue(
                    issues,
                    OPERATOR_PHASE_MISMATCH,
                    path,
                    "captured_attention_phases contains unknown phase values",
                )
                continue
            if pcp_captured and not any(key.startswith("dispatch.pcp_") for key in dispatch_aux):
                _add_issue(
                    issues,
                    OPERATOR_PHASE_MISMATCH,
                    path,
                    "captured_attention_phases pcp requires PCP auxiliary attestation",
                )
                continue
            if phase_payload and expected_phase not in phase_payload:
                _add_issue(
                    issues,
                    OPERATOR_PHASE_MISMATCH,
                    path,
                    "captured_attention_phases does not include phase_scope",
                )
            source_phases = set(phase_payload)
            if source_phases:
                captured_phase_sources.append((path, source_phases))
    if prefill_positive and decode_positive:
        _add_issue(
            issues,
            OPERATOR_PHASE_MISMATCH,
            op_path,
            "both prefill_request_count and decode_request_count are positive",
        )
    explicit_values = set(explicit_phase_markers)
    if len(explicit_values) > 1:
        _add_issue(
            issues,
            OPERATOR_PHASE_MISMATCH,
            op_path,
            "conflicting explicit phase markers in auxiliary evidence",
        )
    explicit_marker = next(iter(explicit_values)) if len(explicit_values) == 1 else None
    captured_union: set[str] = set()
    for _, source_phases in captured_phase_sources:
        captured_union.update(source_phases)
    if len(captured_union) > 1 and (
        explicit_marker is None or explicit_marker not in captured_union
    ):
        _add_issue(
            issues,
            OPERATOR_PHASE_MISMATCH,
            op_path,
            "captured_attention_phases with multiple phases requires matching explicit phase",
        )
    if explicit_marker is not None:
        for source_path, source_phases in captured_phase_sources:
            if source_phases and explicit_marker not in source_phases:
                _add_issue(
                    issues,
                    OPERATOR_PHASE_MISMATCH,
                    source_path,
                    "captured_attention_phases at an individual source does not include "
                    "the explicit phase",
                )


def _normalized_dispatch_aux(
    aux: Mapping[str, str],
) -> tuple[dict[str, str], list[str]]:
    normalized: dict[str, str] = {}
    conflicts: list[str] = []
    for aux_key, aux_value in aux.items():
        norm_key = normalize_field_key(aux_key)
        if not norm_key.startswith("dispatch."):
            continue
        if norm_key in normalized:
            if normalized[norm_key] != aux_value and norm_key not in conflicts:
                conflicts.append(norm_key)
            continue
        normalized[norm_key] = aux_value
    return normalized, conflicts


def _validate_entry_phase_rules(
    entry: Qwen4OperatorEntry,
    *,
    op_path: str,
    issues: list[RuntimeProvenanceIssue],
) -> None:
    aux = entry.auxiliary_evidence
    dispatch_aux, dispatch_conflicts = _normalized_dispatch_aux(aux)
    for conflict_key in dispatch_conflicts:
        _add_issue(
            issues,
            OPERATOR_PHASE_MISMATCH,
            f"{op_path}.auxiliary_evidence.{conflict_key}",
            "conflicting dispatch auxiliary evidence",
        )
    if entry.phase_scope == "all":
        for aux_key, aux_value in aux.items():
            lowered_parts = list(normalize_field_segments(aux_key))
            if not lowered_parts:
                continue
            tail = lowered_parts[-1]
            lowered_key = ".".join(lowered_parts)
            if _is_phase_marker_aux_key(aux_key) or lowered_key.startswith("dispatch.pcp_"):
                if tail in ("prefill_request_count", "decode_request_count") and aux_value == "0":
                    continue
                if tail == "captured_attention_phases" and aux_value == "[]":
                    continue
                _add_issue(
                    issues,
                    OPERATOR_PHASE_MISMATCH,
                    f"{op_path}.auxiliary_evidence.{aux_key}",
                    "phase-agnostic entry must not carry single-phase attestation aux",
                )
    dispatch_attested = any(
        key in dispatch_aux
        for key in (
            "dispatch.provenance_source",
            "dispatch.attention_phase",
            "dispatch.chunked_prefill_attested",
        )
    ) or any(key.startswith("dispatch.pcp_") for key in dispatch_aux)
    if dispatch_attested:
        if entry.phase_scope.startswith("phase:"):
            expected_phase = entry.phase_scope[len("phase:") :]
            if dispatch_aux.get("dispatch.attention_phase") != expected_phase:
                _add_issue(
                    issues,
                    OPERATOR_PHASE_MISMATCH,
                    f"{op_path}.auxiliary_evidence.dispatch.attention_phase",
                    "phase-scoped dispatch entry requires matching attention_phase aux",
                )
            if expected_phase in ("prefill", "chunked_prefill"):
                expected_chunk = "true" if expected_phase == "chunked_prefill" else "false"
                if dispatch_aux.get("dispatch.chunked_prefill_attested") != expected_chunk:
                    _add_issue(
                        issues,
                        OPERATOR_PHASE_MISMATCH,
                        f"{op_path}.auxiliary_evidence.dispatch.chunked_prefill_attested",
                        "prefill/chunked_prefill requires matching chunked attestation aux",
                    )
            else:
                chunked_value = dispatch_aux.get("dispatch.chunked_prefill_attested")
                if chunked_value is not None and chunked_value != "false":
                    _add_issue(
                        issues,
                        OPERATOR_PHASE_MISMATCH,
                        f"{op_path}.auxiliary_evidence.dispatch.chunked_prefill_attested",
                        "decode cannot attest chunked prefill",
                    )
        else:
            if (
                "dispatch.attention_phase" in dispatch_aux
                or "dispatch.chunked_prefill_attested" in dispatch_aux
            ):
                _add_issue(
                    issues,
                    OPERATOR_PHASE_MISMATCH,
                    op_path,
                    "phase-agnostic dispatch entry must not record single-phase aux",
                )
    _validate_non_dispatch_phase_aux(entry, op_path=op_path, issues=issues)
    pcp_keys = (
        "dispatch.pcp_cp_world_size",
        "dispatch.pcp_cp_rank",
        "dispatch.pcp_kv_storage",
        "dispatch.pcp_attention_queries",
        "dispatch.pcp_attention_merge",
    )
    if any(key.startswith("dispatch.pcp_") for key in dispatch_aux):
        if not all(key in dispatch_aux for key in pcp_keys):
            _add_issue(
                issues,
                OPERATOR_PHASE_MISMATCH,
                op_path,
                "PCP auxiliary attestation is incomplete",
            )
        else:
            world_raw = dispatch_aux["dispatch.pcp_cp_world_size"]
            rank_raw = dispatch_aux["dispatch.pcp_cp_rank"]
            world_value = (
                parse_evidence_int(world_raw)
                if re.fullmatch(r"[0-9]+", world_raw) is not None
                else None
            )
            rank_value = (
                parse_evidence_int(rank_raw)
                if re.fullmatch(r"[0-9]+", rank_raw) is not None
                else None
            )
            world_ok = world_value is not None and world_value > 0
            rank_ok = (
                rank_value is not None
                and world_ok
                and world_value is not None
                and 0 <= rank_value < world_value
            )
            if (
                not world_ok
                or not rank_ok
                or dispatch_aux["dispatch.pcp_kv_storage"] != "token_sharded"
                or dispatch_aux["dispatch.pcp_attention_queries"] != "disjoint_cp_partitions"
                or dispatch_aux["dispatch.pcp_attention_merge"]
                != "rank_ordered_output_gather_no_reduction"
            ):
                _add_issue(
                    issues,
                    OPERATOR_PHASE_MISMATCH,
                    op_path,
                    "PCP auxiliary attestation has invalid metadata values",
                )


def _assert_phase_aux_serializable(
    entry: Qwen4OperatorEntry,
    *,
    op_path: str,
) -> None:
    issues: list[RuntimeProvenanceIssue] = []
    _validate_entry_phase_rules(entry, op_path=op_path, issues=issues)
    if issues:
        raise ValueError(
            "source phase evidence is not consistent with serialized phase auxiliary "
            f"evidence: {issues[0].message}"
        )


_TOPOLOGY_AUX_RE = re.compile(r"^(fsdp|ep|sp|ple|tp|cp|dp)_(world_size|rank)$")

_TOPOLOGY_AUX_ALIASES: dict[str, tuple[str, str]] = {
    "tensor_parallel_size": ("tp", "world_size"),
    "context_parallel_size": ("cp", "world_size"),
    "tensor_parallel_rank": ("tp", "rank"),
    "context_parallel_rank": ("cp", "rank"),
    "data_parallel_size": ("dp", "world_size"),
    "expert_parallel_size": ("ep", "world_size"),
    "sequence_parallel_size": ("sp", "world_size"),
}

_TOPOLOGY_REQUESTED_SEGMENTS = frozenset(
    {
        "request",
        "requests",
        "requested",
        "config",
        "configuration",
        "contract",
        "sharding",
        "spec",
        "expected",
        "desired",
        "plan",
        "plans",
        "plan_only",
    }
)


def _topology_segment_is_requested(segment: str) -> bool:
    return (
        segment in _TOPOLOGY_REQUESTED_SEGMENTS
        or segment.startswith("request")
        or segment.endswith("_config")
    )


def _is_explicit_topology_field(segment: str) -> bool:
    return _TOPOLOGY_AUX_RE.fullmatch(segment) is not None or segment in _TOPOLOGY_AUX_ALIASES


def _topology_path_prefix_is_field(prefix: tuple[str, ...]) -> bool:
    if not prefix:
        return False
    tail = prefix[-1]
    if _is_explicit_topology_field(tail):
        return True
    return _topology_aux_target(tail, list(prefix[:-1])) is not None


def _topology_aux_target(tail: str, segments: list[str]) -> tuple[str | None, str] | None:
    match = _TOPOLOGY_AUX_RE.fullmatch(tail)
    if match is not None:
        return match.group(1), match.group(2)
    if tail in _TOPOLOGY_AUX_ALIASES:
        return _TOPOLOGY_AUX_ALIASES[tail]
    if tail in {"world_size", "rank"}:
        if any(segment in {"token_row_ownership", "cp_row_ownership"} for segment in segments):
            return "cp", tail
        if any(segment in {"topology", "execution"} for segment in segments):
            return None, tail
        if (
            not segments
            or (
                len(segments) == 1
                and segments[0]
                in {
                    "registry",
                    "vllm",
                    "megatron",
                    "vime",
                }
            )
            or segments == ["operator_readback", "provenance"]
        ):
            return None, tail
    return None


def _validate_aux_topology_evidence(
    entry: Qwen4OperatorEntry,
    *,
    topology: RuntimeTopologyReadback,
    op_path: str,
    issues: list[RuntimeProvenanceIssue],
) -> None:
    for aux_key, aux_value in sorted(entry.auxiliary_evidence.items()):
        normalized_parts = list(normalize_field_segments(aux_key))
        tail = normalized_parts[-1] if normalized_parts else ""
        segments = normalized_parts[:-1]
        target = _topology_aux_target(tail, segments)
        if target is None:
            continue
        if any(_topology_segment_is_requested(segment) for segment in segments):
            continue
        path = f"{op_path}.auxiliary_evidence.{aux_key}"
        if re.fullmatch(r"-?[0-9]+", aux_value.strip()) is None:
            _add_issue(
                issues,
                TOPOLOGY_MEMBERSHIP,
                path,
                "execution topology evidence must be an integer",
            )
            continue
        value = parse_evidence_int(aux_value)
        if value is None:
            _add_issue(
                issues,
                TOPOLOGY_MEMBERSHIP,
                path,
                "execution topology evidence must be an integer",
            )
            continue
        axis, kind = target
        if axis is None:
            expected = topology.world_size if kind == "world_size" else topology.rank
        else:
            item = topology.groups[axis]
            expected = item.size if kind == "world_size" else item.rank
        if value != expected:
            _add_issue(
                issues,
                TOPOLOGY_MEMBERSHIP,
                path,
                f"execution topology evidence {axis or 'global'} {kind}={value} "
                f"conflicts with topology axis value {expected}",
            )
    aux = entry.auxiliary_evidence
    dispatch_aux, _ = _normalized_dispatch_aux(aux)
    world_raw = dispatch_aux.get("dispatch.pcp_cp_world_size")
    rank_raw = dispatch_aux.get("dispatch.pcp_cp_rank")
    if (
        isinstance(world_raw, str)
        and isinstance(rank_raw, str)
        and re.fullmatch(r"[0-9]+", world_raw) is not None
        and re.fullmatch(r"[0-9]+", rank_raw) is not None
    ):
        world = parse_evidence_int(world_raw)
        rank = parse_evidence_int(rank_raw)
        cp_axis = topology.groups["cp"]
        if (
            world is not None
            and rank is not None
            and world > 0
            and 0 <= rank < world
            and (world != cp_axis.size or rank != cp_axis.rank)
        ):
            _add_issue(
                issues,
                TOPOLOGY_MEMBERSHIP,
                op_path,
                "PCP cp_world_size/cp_rank must match topology CP axis",
            )


def _walk_mapping_topology_evidence(
    value: Any,
    path_parts: tuple[str, ...],
    *,
    label: str,
    semantic_parts: tuple[str, ...] | None = None,
) -> list[tuple[tuple[str, ...], tuple[str | None, str], int]]:
    if semantic_parts is None:
        semantic_parts = path_parts
    entries: list[tuple[tuple[str, ...], tuple[str | None, str], int]] = []
    if isinstance(value, Mapping):
        for key, raw in value.items():
            if not isinstance(key, str):
                continue
            key_parts = tuple(part for part in key.split("."))
            child_parts = (*path_parts, *key_parts)
            child_semantic = (*semantic_parts, *key_parts)
            lowered_parts = tuple(part.strip().lower() for part in child_semantic)
            if any(part in _OPAQUE_PROVENANCE_SEGMENTS for part in lowered_parts):
                continue
            if any(_topology_segment_is_requested(part) for part in lowered_parts[:-1]):
                continue
            if any(
                _topology_path_prefix_is_field(lowered_parts[:prefix_len])
                for prefix_len in range(1, len(lowered_parts))
            ):
                prefix = f"{label}." if label else ""
                raise ValueError(
                    f"{prefix}{'.'.join(child_parts)} malformed execution topology evidence"
                )
            tail = lowered_parts[-1]
            target = _topology_aux_target(tail, list(lowered_parts[:-1]))
            if target is not None:
                if isinstance(raw, bool) or not isinstance(raw, int):
                    location = ".".join(child_parts)
                    prefix = f"{label}." if label else ""
                    raise ValueError(
                        f"{prefix}{location} execution topology evidence must be an integer"
                    )
                entries.append((child_parts, target, raw))
                continue
            if isinstance(raw, Mapping):
                entries.extend(
                    _walk_mapping_topology_evidence(
                        raw, child_parts, label=label, semantic_parts=child_semantic
                    )
                )
            elif isinstance(raw, (list, tuple)):
                for index, item in enumerate(raw):
                    if isinstance(item, (Mapping, list, tuple)):
                        list_parts = (*child_parts, str(index))
                        entries.extend(
                            _walk_mapping_topology_evidence(
                                item,
                                list_parts,
                                label=label,
                                semantic_parts=child_semantic,
                            )
                        )
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            if isinstance(item, (Mapping, list, tuple)):
                list_parts = (*path_parts, str(index)) if path_parts else (str(index),)
                entries.extend(
                    _walk_mapping_topology_evidence(
                        item, list_parts, label=label, semantic_parts=semantic_parts
                    )
                )
    return entries


def _mapping_topology_evidence(
    mapping: Mapping[str, Any],
    path: str,
    *,
    base_segments: tuple[str, ...] = (),
) -> dict[tuple[str | None, str], int]:
    evidence: dict[tuple[str | None, str], int] = {}
    for _, target, value in _walk_mapping_topology_evidence(
        mapping, tuple(base_segments), label=path
    ):
        if target in evidence and evidence[target] != value:
            raise ValueError("conflicting execution topology evidence in source provenance")
        evidence[target] = value
    return evidence


def _topology_aux_from_provenance(
    provenance: Mapping[str, Any], *, prefix_parts: tuple[str, ...]
) -> dict[str, str]:
    evidence: dict[tuple[str | None, str], tuple[int, str]] = {}
    aux: dict[str, str] = {}
    for key_parts, target, value in _walk_mapping_topology_evidence(
        provenance, tuple(prefix_parts), label=""
    ):
        aux_key = ".".join(part.strip() for part in key_parts)
        if target in evidence and evidence[target][0] != value:
            raise ValueError(
                "conflicting execution topology evidence between "
                f"{evidence[target][1]!r} and {aux_key!r}"
            )
        evidence[target] = (value, aux_key)
        aux[aux_key] = str(value)
    return aux


def _merge_nested_topology_aux(
    flat: dict[str, str],
    provenance: Mapping[str, Any],
    *,
    prefix_parts: tuple[str, ...],
) -> None:
    for aux_key, aux_value in _topology_aux_from_provenance(
        provenance, prefix_parts=prefix_parts
    ).items():
        if aux_key in flat:
            if flat[aux_key] != aux_value:
                raise ValueError(f"auxiliary evidence key collision at {aux_key!r}")
            continue
        flat[aux_key] = aux_value


def _sequence_operator_payloads(
    sequence: Mapping[str, Any], index: int
) -> list[tuple[str, Mapping[str, Any]]]:
    """Return normalized operator payloads for a packed sequence mapping.

    Nested ``operator`` mappings (any case/whitespace) and dotted ``operator.*``
    keys at the sequence level are presented identically to topology/evidence
    extractors so aliases cannot bypass consistency checks.
    """
    payloads: list[tuple[str, Mapping[str, Any]]] = []
    dotted: dict[str, Any] = {}
    for key, raw in sequence.items():
        if not isinstance(key, str):
            continue
        parts = normalize_field_segments(key)
        if not parts:
            continue
        if parts == ("operator",):
            if raw is None:
                continue
            if isinstance(raw, Mapping):
                payloads.append((f"execution.sequences[{index}].{key}", raw))
            continue
        if parts[0] == "operator" and len(parts) >= 2:
            remainder = key.split(".", 1)[1] if "." in key else ".".join(parts[1:])
            if remainder in dotted and dotted[remainder] != raw:
                raise ValueError(f"conflicting execution.sequences[{index}] operator dotted fields")
            dotted[remainder] = raw
    if dotted:
        payloads.append((f"execution.sequences[{index}].operator", dotted))
    return payloads


def _extract_packed_sequences(provenance: Mapping[str, Any]) -> Any:
    matches = collect_dotted_path_evidence(
        provenance,
        "execution.sequences",
        malformed_message="malformed execution.sequences evidence path",
    )
    if not matches:
        return None
    values = [raw for _, raw in matches]
    if len(values) > 1 and any(raw != values[0] for raw in values[1:]):
        raise ValueError("conflicting execution.sequences fields in provenance")
    return values[0]


def _validate_packed_sequence_evidence(
    provenance: Mapping[str, Any],
) -> dict[tuple[str | None, str], int]:
    execution = provenance.get("execution")
    sequences = _extract_packed_sequences(provenance)
    if sequences is None:
        return {}
    if not isinstance(sequences, (list, tuple)):
        return {}
    if len(sequences) == 0:
        return {}
    outer: dict[tuple[str | None, str], int] = {}
    candidates: list[tuple[Mapping[str, Any], str]] = [
        (provenance, "provenance"),
    ]
    if isinstance(execution, Mapping):
        candidates.append((execution, "execution"))
        outer_operator = execution.get("operator")
        if isinstance(outer_operator, Mapping):
            candidates.append((outer_operator, "execution.operator"))
    for mapping, label in candidates:
        for target, value in _mapping_topology_evidence(mapping, label).items():
            if target in outer and outer[target] != value:
                raise ValueError("conflicting execution topology evidence in source provenance")
            outer[target] = value
    sequence_values: dict[tuple[str | None, str], int] = {}
    for index, sequence in enumerate(sequences):
        if not isinstance(sequence, Mapping):
            raise ValueError("provenance execution.sequences entries must be mappings")
        core_matches = []
        for core_path in ("operator.core_actual_backends", "core_actual_backends"):
            core_matches.extend(
                collect_dotted_path_evidence(
                    sequence,
                    core_path,
                    malformed_message=f"malformed sequence {core_path} path",
                )
            )
        core_values = [raw for _, raw in core_matches]
        if len(core_values) > 1 and any(raw != core_values[0] for raw in core_values[1:]):
            raise ValueError(
                f"execution.sequences[{index}].operator.core_actual_backends: conflicting values"
            )
        for raw in core_values:
            problems = _core_actual_backends_problems(raw)
            if problems:
                raise ValueError(
                    f"execution.sequences[{index}].operator.core_actual_backends: "
                    + "; ".join(message for _, message in problems)
                )
        for field in ("actual_backend", "gemm_backend", "backend_id"):
            field_matches = []
            for field_path in (f"operator.{field}", field):
                field_matches.extend(
                    collect_dotted_path_evidence(
                        sequence,
                        field_path,
                        malformed_message=f"malformed sequence {field_path} path",
                    )
                )
            for _, raw in field_matches:
                if isinstance(raw, str):
                    if is_reference_like(raw):
                        raise ValueError(
                            f"execution.sequences[{index}].operator.{field} is reference-like"
                        )
                    if placeholder_tokens_in(raw):
                        raise ValueError(
                            f"execution.sequences[{index}].operator.{field} has placeholder token"
                        )
        for label, payload in _sequence_operator_payloads(sequence, index):
            for target, value in _mapping_topology_evidence(
                payload,
                label,
                base_segments=("execution",),
            ).items():
                if target in outer and outer[target] != value:
                    raise ValueError(
                        "packed sequence topology evidence conflicts with outer execution topology"
                    )
                if target in sequence_values and sequence_values[target] != value:
                    raise ValueError("conflicting packed sequence topology evidence")
                sequence_values[target] = value
    return sequence_values


def _sequence_topology_aux(
    prefix: str, values: Mapping[tuple[str | None, str], int]
) -> dict[str, str]:
    aux: dict[str, str] = {}
    for (axis, kind), value in sorted(
        values.items(), key=lambda item: (str(item[0][0]), item[0][1])
    ):
        name = f"{axis}_{kind}" if axis is not None else kind
        aux[f"{prefix}.execution.sequences_operator.{name}"] = str(value)
    return aux


def _validate_aux_scalar_backend_aliases(
    aux: Mapping[str, str],
    *,
    actual_backend: str | None = None,
    op_path: str,
    issues: list[RuntimeProvenanceIssue],
) -> None:
    """Apply the raw scalar backend alias consistency rule to aux evidence.

    Scalar aliases are always validated for blank/reference/placeholder and
    cross-alias conflicts, and compare only against same-slot
    ``operator.actual_backend``/``execution.operator.actual_backend`` evidence.
    Wrapper/provider scalar IDs (for example vLLM/Megatron ``operator``) may
    legitimately differ from nested component backends and entry actual_backend.
    """
    evidence: dict[str, list[tuple[str, str]]] = {}
    for aux_key in sorted(aux):
        if has_malformed_field_segments(aux_key):
            continue
        relative = _strip_aux_source_prefix(normalize_field_segments(aux_key))
        try:
            register_scalar_backend_alias(
                evidence,
                segments=relative,
                raw_value=aux[aux_key],
                key_label=aux_key,
            )
        except ValueError as exc:
            _add_issue(
                issues,
                OPERATOR_POLICY_INVALID,
                f"{op_path}.auxiliary_evidence.{aux_key}",
                str(exc),
            )
    try:
        validate_scalar_backend_aliases(evidence)
    except ValueError as exc:
        keys = sorted(key for occurrences in evidence.values() for key, _ in occurrences)
        path_key = keys[0] if keys else "operator"
        _add_issue(
            issues,
            OPERATOR_POLICY_INVALID,
            f"{op_path}.auxiliary_evidence.{path_key}",
            str(exc),
        )
    # Same-slot comparison against auxiliary actual_backend mappings. Do not
    # force wrapper/provider scalar aliases to equal entry.actual_backend.
    _ = actual_backend
    direct_by_relative: dict[tuple[str, ...], list[tuple[str, str]]] = {}
    for aux_key in sorted(aux):
        if has_malformed_field_segments(aux_key):
            continue
        segments = normalize_field_segments(aux_key)
        if classify_backend_evidence_path(segments, aux=True) == "direct":
            relative = _strip_aux_source_prefix(segments)
            direct_by_relative.setdefault(relative, []).append((aux_key, aux[aux_key]))
    for label, occurrences in sorted(evidence.items()):
        slot = (*normalize_field_segments(label), "actual_backend")
        direct_entries = direct_by_relative.get(slot, [])
        for key, value in occurrences:
            for direct_key, direct_value in direct_entries:
                if direct_value != value:
                    _add_issue(
                        issues,
                        OPERATOR_POLICY_MISMATCH,
                        f"{op_path}.auxiliary_evidence.{key}",
                        f"auxiliary scalar backend evidence conflicts with same-slot {direct_key}",
                    )


def _validate_aux_actual_backend_evidence(
    entry: Qwen4OperatorEntry,
    *,
    role: str,
    op_path: str,
    issues: list[RuntimeProvenanceIssue],
) -> None:
    core_entries_seen: list[tuple[str, str]] = []
    for aux_key, aux_value in sorted(entry.auxiliary_evidence.items()):
        segments = normalize_field_segments(aux_key)
        tail = segments[-1] if segments else ""
        if any(
            part in BACKEND_EVIDENCE_TAILS or part == "core_actual_backends"
            for part in segments[:-1]
        ):
            _add_issue(
                issues,
                OPERATOR_POLICY_INVALID,
                f"{op_path}.auxiliary_evidence.{aux_key}",
                "malformed backend evidence auxiliary path",
            )
            continue
        if tail == "core_actual_backends":
            path = f"{op_path}.auxiliary_evidence.{aux_key}"
            problems = _core_actual_backends_problems(aux_value)
            for code, message in problems:
                _add_issue(issues, code, path, message)
            if not problems:
                for entry_value in _core_actual_backends_entries(aux_value):
                    core_entries_seen.append((entry_value, path))
            continue
        kind = classify_backend_evidence_path(segments, aux=True)
        if kind is None:
            continue
        path = f"{op_path}.auxiliary_evidence.{aux_key}"
        if not aux_value.strip():
            if kind != "scalar":
                _add_issue(
                    issues,
                    OPERATOR_POLICY_INVALID,
                    path,
                    "auxiliary execution backend evidence must be non-empty",
                )
            continue
        if is_reference_like(aux_value):
            _add_issue(
                issues,
                OPERATOR_REFERENCE_ONLY,
                path,
                "auxiliary execution backend evidence is reference-like",
            )
            continue
        if placeholder_tokens_in(aux_value):
            _add_issue(
                issues,
                OPERATOR_PLACEHOLDER,
                path,
                "auxiliary execution backend evidence contains placeholder token",
            )
            continue
        if kind == "scalar":
            # Same-slot equality is checked by the scalar-alias validator;
            # wrapper/provider scalar IDs are not forced equal to entry evidence.
            continue
        if kind == "direct" and aux_value != entry.actual_backend:
            _add_issue(
                issues,
                OPERATOR_POLICY_MISMATCH,
                path,
                "auxiliary actual backend evidence conflicts with entry actual_backend",
            )
        elif kind == "gemm" and role in GEMM_ROLES and aux_value != entry.actual_backend:
            _add_issue(
                issues,
                OPERATOR_POLICY_MISMATCH,
                path,
                "auxiliary gemm backend evidence conflicts with entry actual_backend",
            )
    if len({entry_value for entry_value, _ in core_entries_seen}) > 1:
        _add_issue(
            issues,
            OPERATOR_POLICY_MISMATCH,
            f"{op_path}.auxiliary_evidence",
            "conflicting core_actual_backends evidence across auxiliary paths",
        )


_AUX_DTYPE_ALIAS_FIELDS = _AUX_SCOPED_ACCUMULATOR_EVIDENCE_FIELDS | {"split_kv_accum_dtype"}

_AUX_SPLIT_INT_ALIAS_FIELDS = frozenset(
    {"requested_split_kv_size", "actual_split_kv_size", "actual_split_kv_count"}
)


def _canonical_aux_alias_value(segments: tuple[str, ...], value: str) -> Any:
    """Return a field-appropriate canonical value for alias conflict checks."""
    relative = _strip_aux_source_prefix(segments)
    tail = relative[-1] if relative else (segments[-1] if segments else "")
    if tail in _AUX_DTYPE_ALIAS_FIELDS:
        try:
            return ("dtype", normalize_accumulator_dtype(value))
        except ValueError:
            return ("raw", value)
    if tail in {"production_ready", "reference_only", "fused_lm_head"}:
        return ("bool_text", value.strip().lower())
    if tail == "split_kv_fallback":
        lowered = value.strip().lower()
        return ("bool_text", lowered) if lowered in {"true", "false"} else ("raw", value)
    if tail == "profile_only":
        lowered = value.strip().lower()
        if is_false_like_text(value):
            return ("bool", False)
        if lowered in {"true", "1", "yes", "on"}:
            return ("bool", True)
        return ("raw", value)
    if tail in _AUX_SPLIT_INT_ALIAS_FIELDS:
        parsed_int = parse_evidence_int(value)
        if parsed_int is not None:
            return ("int", parsed_int)
        return ("raw", value)
    if tail == "actual_split_boundaries":
        try:
            parsed = json.loads(value)
            return ("json", canonical_json(parsed))
        except (TypeError, ValueError):
            return ("raw", value)
    return value


def _validate_aux_policy_evidence(
    entry: Qwen4OperatorEntry,
    *,
    role: str,
    expected_platform: str | None,
    op_path: str,
    issues: list[RuntimeProvenanceIssue],
) -> None:
    """Validate auxiliary-evidence key policy with the shared normalization rule.

    Raw/serialized strict validation and aggregation prechecks call this same function
    before selector-dependent aux keys may be dropped, so strict failures attached to
    such keys cannot disappear through aggregation.
    """
    aux = entry.auxiliary_evidence
    normalized_groups: dict[str, list[tuple[str, str]]] = {}
    for aux_key, aux_value in sorted(aux.items()):
        if has_malformed_field_segments(aux_key):
            _add_issue(
                issues,
                OPERATOR_POLICY_INVALID,
                f"{op_path}.auxiliary_evidence.{aux_key}",
                "malformed auxiliary evidence key path",
            )
            continue
        segments = normalize_field_segments(aux_key)
        normalized_groups.setdefault(".".join(segments), []).append(
            (aux_key, _canonical_aux_alias_value(segments, aux_value))
        )
        tail = segments[-1]
        lowered_value = aux_value.strip().lower()
        relative = _strip_aux_source_prefix(segments)
        if _documented_evidence_path_malformed(segments):
            _add_issue(
                issues,
                OPERATOR_POLICY_INVALID,
                f"{op_path}.auxiliary_evidence.{aux_key}",
                "malformed documented evidence auxiliary path",
            )
        if _phase_marker_malformed_extension(relative):
            _add_issue(
                issues,
                OPERATOR_POLICY_INVALID,
                f"{op_path}.auxiliary_evidence.{aux_key}",
                "malformed phase marker auxiliary path",
            )
        if _pcp_aux_key_malformed(segments):
            _add_issue(
                issues,
                OPERATOR_POLICY_INVALID,
                f"{op_path}.auxiliary_evidence.{aux_key}",
                "malformed PCP phase auxiliary path",
            )
        if not any(_topology_segment_is_requested(part) for part in segments) and any(
            _topology_path_prefix_is_field(tuple(segments[:prefix_len]))
            for prefix_len in range(1, len(segments))
        ):
            _add_issue(
                issues,
                OPERATOR_POLICY_INVALID,
                f"{op_path}.auxiliary_evidence.{aux_key}",
                "malformed execution topology evidence path",
            )
        if any(part in {"production_ready", "reference_only"} for part in segments[:-1]):
            _add_issue(
                issues,
                OPERATOR_POLICY_INVALID,
                f"{op_path}.auxiliary_evidence.{aux_key}",
                "nested source production/reference flag auxiliary evidence is invalid",
            )
        if (
            tail in ("platform", "runtime_platform")
            and expected_platform is not None
            and aux_value != expected_platform
        ):
            _add_issue(
                issues,
                OPERATOR_PLATFORM_MISMATCH,
                f"{op_path}.auxiliary_evidence.{aux_key}",
                "platform auxiliary evidence must equal topology platform",
            )
        capability_kind_positions = [
            index
            for index, part in enumerate(segments)
            if part == "implementation_kind" and "capability" in segments[:index]
        ]
        if capability_kind_positions and tail != "implementation_kind":
            _add_issue(
                issues,
                OPERATOR_POLICY_INVALID,
                f"{op_path}.auxiliary_evidence.{aux_key}",
                "malformed capability implementation_kind auxiliary path",
            )
        if any(part == "profile_only" for part in segments):
            if not is_false_like_text(aux_value):
                _add_issue(
                    issues,
                    OPERATOR_POLICY_MISMATCH,
                    f"{op_path}.auxiliary_evidence.{aux_key}",
                    "profile_only auxiliary evidence is not real execution evidence",
                )
        if tail in {"production_ready", "reference_only"}:
            if lowered_value not in {"true", "false"}:
                _add_issue(
                    issues,
                    OPERATOR_POLICY_INVALID,
                    f"{op_path}.auxiliary_evidence.{aux_key}",
                    "source production/reference flag auxiliary evidence must be true/false",
                )
            elif tail == "production_ready" and lowered_value == "false":
                _add_issue(
                    issues,
                    OPERATOR_NOT_PRODUCTION_READY,
                    f"{op_path}.auxiliary_evidence.{aux_key}",
                    "source provenance reports production_ready=false",
                )
            elif tail == "reference_only" and lowered_value == "true":
                _add_issue(
                    issues,
                    OPERATOR_REFERENCE_ONLY,
                    f"{op_path}.auxiliary_evidence.{aux_key}",
                    "source provenance reports reference_only=true",
                )
        elif tail == "implementation_kind":
            if len(segments) >= 2 and "capability" in segments[:-1]:
                if lowered_value not in {"production", "reference", "deterministic"}:
                    _add_issue(
                        issues,
                        OPERATOR_POLICY_INVALID,
                        f"{op_path}.auxiliary_evidence.{aux_key}",
                        "capability implementation_kind auxiliary evidence is invalid",
                    )
                elif lowered_value == "reference":
                    _add_issue(
                        issues,
                        OPERATOR_REFERENCE_ONLY,
                        f"{op_path}.auxiliary_evidence.{aux_key}",
                        "source capability reports implementation_kind=reference",
                    )
                elif lowered_value == "deterministic" and entry.production_ready:
                    _add_issue(
                        issues,
                        OPERATOR_POLICY_MISMATCH,
                        f"{op_path}.auxiliary_evidence.{aux_key}",
                        "deterministic capability conflicts with production_ready entry",
                    )
    scalar_occurrences, scalar_problems = _collect_aux_scalar_evidence(aux)
    for problem in scalar_problems:
        _add_issue(
            issues,
            problem.code,
            f"{op_path}.auxiliary_evidence.{problem.key}",
            problem.message,
        )
    scalar_result = _evaluate_scalar_evidence(
        scalar_occurrences,
        _ScalarEvidenceFacts(
            kernel_id=entry.kernel_id,
            schedule_id=entry.schedule_id,
            accumulator_dtype=entry.accumulator_dtype,
            requested_backend=entry.requested_backend,
            role=role,
        ),
    )
    for occurrence, problem in scalar_result["invalid"]:
        message = (
            "auxiliary accumulator dtype evidence is invalid"
            if occurrence.group == "accumulator_dtype"
            else f"auxiliary {occurrence.group} evidence must be a non-empty string"
        )
        _add_issue(
            issues,
            problem.code,
            f"{op_path}.auxiliary_evidence.{occurrence.key}",
            message,
        )
    for group, _values in sorted(scalar_result["conflicts"].items()):
        occurrences = scalar_result["parsed"][group]
        first_key = min(occurrence.key for occurrence, _ in occurrences)
        message = (
            "conflicting accumulator dtype evidence aliases in auxiliary evidence"
            if group == "accumulator_dtype"
            else f"conflicting {group} evidence aliases in auxiliary evidence"
        )
        _add_issue(
            issues,
            OPERATOR_POLICY_INVALID,
            f"{op_path}.auxiliary_evidence.{first_key}",
            message,
        )
    for occurrence, _value, group in scalar_result["mismatches"]:
        if group == "accumulator_dtype":
            _add_issue(
                issues,
                OPERATOR_ACCUMULATOR_DTYPE,
                f"{op_path}.auxiliary_evidence.{occurrence.key}",
                "auxiliary accumulator dtype evidence conflicts with entry accumulator_dtype",
            )
        else:
            _add_issue(
                issues,
                OPERATOR_POLICY_MISMATCH,
                f"{op_path}.auxiliary_evidence.{occurrence.key}",
                f"auxiliary {group} evidence conflicts with entry {group}",
            )
    for normalized_key, group in sorted(normalized_groups.items()):
        if len({value for _, value in group}) > 1:
            _add_issue(
                issues,
                OPERATOR_POLICY_INVALID,
                f"{op_path}.auxiliary_evidence.{group[0][0]}",
                f"conflicting case/dotted auxiliary evidence aliases for {normalized_key!r}",
            )
    _validate_aux_descriptor_evidence(aux, op_path=op_path, issues=issues)
    _validate_aux_scalar_backend_aliases(
        aux,
        actual_backend=entry.actual_backend,
        op_path=op_path,
        issues=issues,
    )
    for aux_key, _aux_value in _aux_standard_attention_evidence(aux):
        _add_issue(
            issues,
            OPERATOR_DOMAIN_MISMATCH,
            f"{op_path}.auxiliary_evidence.{aux_key}",
            (
                "standard-softmax attention evidence cannot be relabelled as QSA"
                if role.startswith("qsa.")
                else "standard-softmax attention evidence is not a QW4-39 operator role"
            ),
        )
    _validate_aux_fallback(aux, op_path, issues)
    _validate_aux_actual_backend_evidence(
        entry,
        role=role,
        op_path=op_path,
        issues=issues,
    )


_ROUTE_TARGET_RELATIVE_PATHS = frozenset(
    {
        ("target",),
        ("execution", "target"),
        ("execution", "provider_target"),
        ("provider", "target"),
        ("linear_logp", "target"),
        ("semantic_instance", "target"),
        ("execution", "semantic_instance", "target"),
    }
)

_ROUTE_TARGET_EXACT_PATHS = frozenset(
    {
        ("dispatch", "target"),
        ("semantic", "target"),
        ("operator_readback", "target"),
    }
)

_ROUTE_TARGET_PREFIXES = (
    ("operator_readback", "provenance"),
    ("registry",),
    ("vllm",),
    ("megatron",),
    ("vime",),
)


def _is_route_target_aux_key(segments: tuple[str, ...]) -> bool:
    if segments in _ROUTE_TARGET_EXACT_PATHS or segments in _ROUTE_TARGET_RELATIVE_PATHS:
        return True
    for prefix in _ROUTE_TARGET_PREFIXES:
        if (
            segments[: len(prefix)] == prefix
            and segments[len(prefix) :] in _ROUTE_TARGET_RELATIVE_PATHS
        ):
            return True
    return False
