# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""
Qwen4 backend/descriptor/standard-attention/scalar evidence classification and validation
helpers.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
from typing import Any

from rl_engine.runtime.provenance.qwen4_common import (
    _AUX_KERNEL_EVIDENCE_FIELDS,
    _AUX_REQUESTED_BACKEND_EVIDENCE_FIELDS,
    _AUX_SCHEDULE_EVIDENCE_FIELDS,
    _AUX_SCOPED_ACCUMULATOR_EVIDENCE_FIELDS,
    _REQUESTED_BACKEND_SCOPES,
    _SOURCE_FIELD_SCOPES,
    OPERATOR_ACCUMULATOR_DTYPE,
    OPERATOR_POLICY_INVALID,
    _add_issue,
    _source_path_is_recognized,
    _strip_aux_source_prefix,
)
from rl_engine.runtime.provenance.readback import (
    STANDARD_ATTENTION_IDS,
    STANDARD_ATTENTION_PREFIXES,
    STANDARD_INTERFACES,
    STANDARD_LAYOUTS,
    RuntimeProvenanceIssue,
    flatten_scalar_text,
    has_malformed_field_segments,
    iter_normalized_mapping_entries,
    normalize_accumulator_dtype,
    normalize_field_segments,
    register_scalar_backend_alias,
)


def _is_standard_attention_id(value: Any) -> bool:
    if not isinstance(value, str):
        return False
    return value in STANDARD_ATTENTION_IDS or any(
        value.startswith(prefix) for prefix in STANDARD_ATTENTION_PREFIXES
    )


_QSA_PREFIX_DESCRIPTOR_FIELDS = frozenset(
    {
        "backend_id",
        "semantic_op",
        "implementation_reference",
        "factory_reference",
        "concrete_backend",
        "concrete_implementation",
        "operator",
        "actual_backend",
        "semantic_operator",
    }
)

_STANDARD_IDENTITY_KEYS = frozenset(
    {
        "identity",
        "operator",
        "actual_backend",
        "kernel_id",
        "schedule_id",
        "strict_core_id",
        "core_id",
        "requested_backend",
        "backend_id",
        "concrete_backend",
        "implementation_reference",
        "concrete_implementation",
        "factory_reference",
        "strict_schedule",
        "attention_backend",
        "semantic_operator",
    }
)

_STANDARD_ATTENTION_INDICATOR_FIELDS = _STANDARD_IDENTITY_KEYS | frozenset(
    {"semantic_op", "interface", "framework_layout"}
)


def _descriptor_field_suffix_len(path: tuple[str, ...], field: str) -> int:
    if not path:
        return 0
    if path[-1] == field:
        return 1
    parts = tuple(field.split("_"))
    if len(parts) > 1 and len(path) >= len(parts) and path[-len(parts) :] == parts:
        return len(parts)
    return 0


def _descriptor_field_match(path: tuple[str, ...]) -> tuple[str | None, int]:
    best_field: str | None = None
    best_len = 0
    for field in sorted(_QSA_PREFIX_DESCRIPTOR_FIELDS):
        length = _descriptor_field_suffix_len(path, field)
        if length > best_len:
            best_field = field
            best_len = length
    return best_field, best_len


def _is_qsa_prefixed_value(value: str) -> bool:
    low = value.lower()
    return (
        low.startswith("qwen4.qsa.")
        or low.startswith("qsa.")
        or low == "qsa_attention"
        or low.startswith("qsa_")
    )


def _descriptor_scalar_text(path: tuple[str, ...], raw: Any) -> str | None:
    """Normalize a recognized descriptor field with flatten scalar semantics."""
    if raw is None:
        return None
    value = raw.value if isinstance(raw, Enum) else raw
    if isinstance(value, (Mapping, list, tuple)):
        raise ValueError(
            f"unsupported descriptor value type at {'.'.join(path)}: {type(value).__name__}"
        )
    return flatten_scalar_text(value)


def _is_standard_attention_indicator_field(path: tuple[str, ...]) -> bool:
    return any(
        _descriptor_field_suffix_len(path, field) for field in _STANDARD_ATTENTION_INDICATOR_FIELDS
    )


def _iter_standard_attention_entries(
    value: Any, path: tuple[str, ...] = ()
) -> Iterator[tuple[tuple[str, ...], str]]:
    if isinstance(value, Mapping):
        for key, raw in value.items():
            if not isinstance(key, str):
                continue
            child = (*path, *normalize_field_segments(key))
            field, _length = _descriptor_field_match(child)
            if field is not None:
                if field == "operator" and isinstance(raw, Mapping):
                    yield from _iter_standard_attention_entries(raw, child)
                    continue
                if isinstance(raw, (Mapping, list, tuple)):
                    raise ValueError(
                        f"unsupported descriptor value type at {'.'.join(child)}: "
                        f"{type(raw).__name__}"
                    )
                text = _descriptor_scalar_text(child, raw)
                if text is not None:
                    yield child, text
                continue
            if _is_standard_attention_indicator_field(child) and not isinstance(
                raw, (Mapping, list, tuple)
            ):
                text = _descriptor_scalar_text(child, raw)
                if text is not None:
                    yield child, text
                continue
            if isinstance(raw, str):
                yield child, raw
            elif isinstance(raw, Mapping):
                yield from _iter_standard_attention_entries(raw, child)
            elif isinstance(raw, (list, tuple)):
                for index, item in enumerate(raw):
                    if isinstance(item, (Mapping, list, tuple)):
                        yield from _iter_standard_attention_entries(item, (*child, str(index)))
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            if isinstance(item, (Mapping, list, tuple)):
                yield from _iter_standard_attention_entries(item, (*path, str(index)))


def _descriptor_scope(path: tuple[str, ...], suffix_len: int) -> tuple[str, ...]:
    scope = path[:-suffix_len] if suffix_len else path
    # Only the supported dotted field-suffix alias immediately adjacent to the
    # matched field is dropped (semantic.op / semantic.backend_id); ancestor
    # path segments remain part of the exact descriptor scope.
    if scope and scope[-1] == "semantic":
        scope = scope[:-1]
    return scope


@dataclass(frozen=True)
class _DescriptorEvidenceEntry:
    path: tuple[str, ...]
    field: str
    suffix_len: int
    scope: tuple[str, ...]
    value: str
    key: str


_DESCRIPTOR_MALFORMED_FIELDS = frozenset(
    {
        "interface",
        "framework_layout",
        "attention_backend",
        "semantic_operator",
        "identity",
        "actual_backend",
        "kernel_id",
        "schedule_id",
        "strict_core_id",
        "core_id",
        "requested_backend",
        "backend_id",
        "concrete_backend",
        "implementation_reference",
        "concrete_implementation",
        "factory_reference",
        "strict_schedule",
        "accumulator_dtype",
        "acc_dtype",
        "accum_dtype",
        "split_kv_accum_dtype",
    }
)

_OPERATOR_NAMESPACE_PATHS = frozenset({("operator",), ("execution", "operator")})


def _is_operator_namespace_path(path: tuple[str, ...]) -> bool:
    if path in _OPERATOR_NAMESPACE_PATHS:
        return True
    if len(path) >= 2 and path[-1] == "operator":
        if path[-2] == "sequences":
            return True
        if len(path) >= 3 and path[-2].isdigit() and path[-3] == "sequences":
            return True
    return False


_EVIDENCE_CHILD_FIELD_NAMES = frozenset(
    _DESCRIPTOR_MALFORMED_FIELDS
    | _QSA_PREFIX_DESCRIPTOR_FIELDS
    | {
        "semantic_op",
        "accumulator_dtype",
        "acc_dtype",
        "accum_dtype",
        "split_kv_accum_dtype",
        "gemm_backend",
        "core_actual_backends",
    }
)

_DOCUMENTED_EVIDENCE_LEAF_KEYS = frozenset(
    {
        ("qsa", "readback_domain"),
        ("qsa", "producer"),
        ("qsa", "domain"),
        ("qsa", "block_sparse"),
        ("qsa", "output_gate"),
        ("qsa", "indexer_required"),
        ("qsa", "kv_precision"),
        ("qsa", "kv_quant", "kind"),
        ("attention", "readback_domain"),
        ("logp", "fused_lm_head"),
        ("operator_readback", "actual_backend_source"),
        ("operator_readback", "provenance", "actual_backend"),
        ("operator_readback", "provenance", "backend_id"),
        ("operator_readback", "provenance", "implementation"),
        ("operator_readback", "provenance", "framework"),
        ("operator_readback", "provenance", "target"),
        ("operator_readback", "provenance", "module"),
        ("operator_readback", "provenance", "case_id"),
        ("operator_readback", "provenance", "execution_mode"),
        ("operator_readback", "provenance", "platform_source"),
        ("operator_readback", "provenance", "actual_backend_source"),
        ("operator_readback", "actual_backend"),
        ("operator_readback", "backend_id"),
        ("operator_readback", "implementation"),
        ("operator_readback", "framework"),
        ("operator_readback", "target"),
        ("operator_readback", "module"),
        ("operator_readback", "case_id"),
        ("operator_readback", "execution_mode"),
        ("operator_readback", "platform_source"),
        ("dispatch", "provenance_source"),
        ("dispatch", "actual_backend_source"),
        ("dispatch", "target"),
        ("platform",),
        ("runtime_platform",),
        ("execution", "platform"),
        ("execution", "runtime_platform"),
        ("target",),
        ("execution", "target"),
        ("execution", "provider_target"),
        ("provider", "target"),
        ("linear_logp", "target"),
        ("semantic_instance", "target"),
        ("execution", "semantic_instance", "target"),
        ("semantic", "target"),
    }
)


def _documented_evidence_path_malformed(relative: tuple[str, ...]) -> bool:
    if "profile_only" in relative[:-1]:
        return True
    for start in range(len(relative)):
        candidate = relative[start:]
        for leaf in _DOCUMENTED_EVIDENCE_LEAF_KEYS:
            if len(candidate) > len(leaf) and candidate[: len(leaf)] == leaf:
                return True
    return False


def _descriptor_malformed_prefix_field(
    path: tuple[str, ...], *, next_segment: str | None = None
) -> bool:
    field, length = _descriptor_field_match(path)
    if field is not None and length:
        if field == "operator":
            if _is_operator_namespace_path(path):
                return False
            return next_segment not in _EVIDENCE_CHILD_FIELD_NAMES
        return True
    return any(_descriptor_field_suffix_len(path, name) for name in _DESCRIPTOR_MALFORMED_FIELDS)


def _make_descriptor_entry(
    path: tuple[str, ...], value: str, key: str
) -> _DescriptorEvidenceEntry | None:
    field, length = _descriptor_field_match(path)
    if field is None:
        return None
    return _DescriptorEvidenceEntry(
        path=tuple(path),
        field=field,
        suffix_len=length,
        scope=_descriptor_scope(path, length),
        value=value,
        key=key,
    )


def _raw_descriptor_entries(
    provenance: Mapping[str, Any],
) -> list[_DescriptorEvidenceEntry]:
    entries: list[_DescriptorEvidenceEntry] = []
    for path, value in _iter_standard_attention_entries(provenance):
        entry = _make_descriptor_entry(path, value, ".".join(path))
        if entry is not None:
            entries.append(entry)
    return entries


def _aux_descriptor_entries(
    aux: Mapping[str, str],
) -> list[_DescriptorEvidenceEntry]:
    entries: list[_DescriptorEvidenceEntry] = []
    for key in sorted(aux):
        if has_malformed_field_segments(key):
            continue
        relative = _strip_aux_source_prefix(normalize_field_segments(key))
        entry = _make_descriptor_entry(relative, aux[key], key)
        if entry is not None:
            entries.append(entry)
    return entries


def _descriptor_conflict_groups(
    entries: Sequence[_DescriptorEvidenceEntry],
) -> dict[tuple[tuple[str, ...], str], list[_DescriptorEvidenceEntry]]:
    groups: dict[tuple[tuple[str, ...], str], list[_DescriptorEvidenceEntry]] = {}
    for entry in entries:
        if entry.field == "operator" and entry.scope in {(), ("execution",)}:
            # Scalar backend aliases are validated by the shared scalar-alias rule.
            continue
        groups.setdefault((entry.scope, entry.field), []).append(entry)
    return groups


def _descriptor_conflicts(
    entries: Sequence[_DescriptorEvidenceEntry],
) -> tuple[list[_EvidenceProblem], set[tuple[str, ...]]]:
    groups = _descriptor_conflict_groups(entries)
    problems: list[_EvidenceProblem] = []
    conflict_scopes: set[tuple[str, ...]] = set()
    for (scope, field), group in sorted(groups.items(), key=lambda item: (item[0][0], item[0][1])):
        values = sorted({entry.value for entry in group})
        if len(values) > 1:
            first_key = min(entry.key for entry in group)
            problems.append(
                _EvidenceProblem(
                    OPERATOR_POLICY_INVALID,
                    first_key,
                    f"conflicting {field} aliases in descriptor scope "
                    f"{'.'.join(scope) or '<root>'}: {', '.join(values)}",
                )
            )
            conflict_scopes.add(scope)
    return problems, conflict_scopes


def _validate_raw_descriptor_evidence(provenance: Mapping[str, Any]) -> None:
    entries = _raw_descriptor_entries(provenance)
    problems, _ = _descriptor_conflicts(entries)
    if problems:
        raise ValueError(problems[0].message)
    for path, _raw in iter_normalized_mapping_entries(provenance):
        joined = ".".join(path)
        if has_malformed_field_segments(joined) or len(path) < 2:
            continue
        if _documented_evidence_path_malformed(path):
            raise ValueError(f"malformed documented evidence path at {joined}")
        for prefix_len in range(1, len(path)):
            prefix = path[:prefix_len]
            next_segment = path[prefix_len] if prefix_len < len(path) else None
            if _descriptor_malformed_prefix_field(prefix, next_segment=next_segment):
                raise ValueError(f"malformed dotted semantic evidence path at {joined}")


def _validate_aux_descriptor_evidence(
    aux: Mapping[str, str], *, op_path: str, issues: list[RuntimeProvenanceIssue]
) -> None:
    entries = _aux_descriptor_entries(aux)
    problems, _ = _descriptor_conflicts(entries)
    for problem in problems:
        _add_issue(
            issues,
            problem.code,
            f"{op_path}.auxiliary_evidence.{problem.key}",
            problem.message,
        )
    for key in sorted(aux):
        if has_malformed_field_segments(key):
            continue
        relative = _strip_aux_source_prefix(normalize_field_segments(key))
        if len(relative) < 2:
            continue
        for prefix_len in range(1, len(relative)):
            prefix = relative[:prefix_len]
            next_segment = relative[prefix_len] if prefix_len < len(relative) else None
            if _descriptor_malformed_prefix_field(prefix, next_segment=next_segment):
                _add_issue(
                    issues,
                    OPERATOR_POLICY_INVALID,
                    f"{op_path}.auxiliary_evidence.{key}",
                    "malformed semantic evidence auxiliary path",
                )
                break


def _validate_cross_source_evidence_conflicts(
    provenance: Mapping[str, Any],
    auxiliary_evidence: Mapping[str, str],
) -> None:
    """Reject raw/caller-aux conflicts before flattening can hash raw evidence.

    Flattening replaces nested raw mappings (including mappings carrying opaque
    metadata such as ``meta.note``) with opaque hashes. Descriptor and scalar
    backend alias conflicts split across raw and caller auxiliary evidence must
    be checked against their normalized union before that lossy conversion.
    """
    raw_descriptor_entries = _raw_descriptor_entries(provenance)
    aux_descriptor_entries = _aux_descriptor_entries(auxiliary_evidence)
    raw_groups = _descriptor_conflict_groups(raw_descriptor_entries)
    aux_groups = _descriptor_conflict_groups(aux_descriptor_entries)
    for scope_field in sorted(
        set(raw_groups) & set(aux_groups), key=lambda item: (item[0], item[1])
    ):
        scope, field = scope_field
        raw_entries = raw_groups[scope_field]
        aux_entries = aux_groups[scope_field]
        raw_values = {entry.value for entry in raw_entries}
        aux_values = {entry.value for entry in aux_entries}
        if any(raw_value != aux_value for raw_value in raw_values for aux_value in aux_values):
            values = sorted(raw_values | aux_values)
            raise ValueError(
                f"conflicting {field} aliases in descriptor scope "
                f"{'.'.join(scope) or '<root>'}: {', '.join(values)}"
            )

    raw_scalar: dict[str, list[tuple[str, str]]] = {}
    for path, raw in iter_normalized_mapping_entries(provenance):
        key = ".".join(path)
        if has_malformed_field_segments(key):
            continue
        register_scalar_backend_alias(
            raw_scalar,
            segments=path,
            raw_value=raw,
            key_label=key,
        )
    aux_scalar: dict[str, list[tuple[str, str]]] = {}
    for aux_key in sorted(auxiliary_evidence):
        if has_malformed_field_segments(aux_key):
            continue
        relative = _strip_aux_source_prefix(normalize_field_segments(aux_key))
        try:
            register_scalar_backend_alias(
                aux_scalar,
                segments=relative,
                raw_value=auxiliary_evidence[aux_key],
                key_label=aux_key,
            )
        except ValueError:
            # Invalid auxiliary alias values are reported by strict validation.
            continue
    raw_scalar_values = {value for occurrences in raw_scalar.values() for _, value in occurrences}
    aux_scalar_values = {value for occurrences in aux_scalar.values() for _, value in occurrences}
    if (
        raw_scalar_values
        and aux_scalar_values
        and any(
            raw_value != aux_value
            for raw_value in raw_scalar_values
            for aux_value in aux_scalar_values
        )
    ):
        details = ", ".join(sorted(raw_scalar_values | aux_scalar_values))
        raise ValueError(f"conflicting scalar actual backend evidence: {details}")


def _qsa_prefixed_scopes(
    entries: Sequence[tuple[tuple[str, ...], str]],
    *,
    conflict_scopes: set[tuple[str, ...]] | frozenset[tuple[str, ...]] = frozenset(),
) -> list[tuple[str, ...]]:
    scopes: list[tuple[str, ...]] = []
    for path, value in entries:
        field, length = _descriptor_field_match(path)
        if field is None:
            continue
        scope = _descriptor_scope(path, length)
        if scope in conflict_scopes:
            continue
        if _is_qsa_prefixed_value(value):
            scopes.append(scope)
    return scopes


def _qsa_scope_exempts(
    path: tuple[str, ...],
    field: str,
    qsa_scopes: Sequence[tuple[str, ...]],
) -> bool:
    length = _descriptor_field_suffix_len(path, field)
    if not length:
        return False
    scope = _descriptor_scope(path, length)
    return scope in qsa_scopes


def _standard_attention_entry_hits(
    entries: Iterable[tuple[tuple[str, ...], str]],
) -> list[tuple[tuple[str, ...], str]]:
    entry_list = list(entries)
    descriptor_entries = [
        entry
        for path, value in entry_list
        if (entry := _make_descriptor_entry(path, value, ".")) is not None
    ]
    _problems, conflict_scopes = _descriptor_conflicts(descriptor_entries)
    qsa_scopes = _qsa_prefixed_scopes(entry_list, conflict_scopes=conflict_scopes)
    hits: list[tuple[tuple[str, ...], str]] = []
    for path, value in entry_list:
        if _descriptor_field_suffix_len(path, "interface") and value in STANDARD_INTERFACES:
            hits.append((path, value))
            continue
        if _descriptor_field_suffix_len(path, "framework_layout") and (
            value in STANDARD_LAYOUTS or value.startswith("vllm_pcp_interleaved_kv")
        ):
            hits.append((path, value))
            continue
        if _descriptor_field_suffix_len(path, "semantic_op") and value == "attention":
            if not _qsa_scope_exempts(path, "semantic_op", qsa_scopes):
                hits.append((path, value))
            continue
        if (
            _descriptor_field_suffix_len(path, "semantic_operator")
            and value == "standard_softmax_attention"
        ):
            hits.append((path, value))
            continue
        if _descriptor_field_suffix_len(path, "attention_backend") and (
            value == "flashinfer" or _is_standard_attention_id(value)
        ):
            hits.append((path, value))
            continue
        if any(
            _descriptor_field_suffix_len(path, key) for key in _STANDARD_IDENTITY_KEYS
        ) and _is_standard_attention_id(value):
            hits.append((path, value))
            continue
    return hits


def _detect_standard_attention(payload: Any) -> bool:
    if isinstance(payload, str):
        return _is_standard_attention_id(payload)
    if isinstance(payload, Mapping):
        return bool(_standard_attention_entry_hits(_iter_standard_attention_entries(payload)))
    if isinstance(payload, (list, tuple)):
        return any(_detect_standard_attention(item) for item in payload)
    return False


def _aux_standard_attention_evidence(
    aux: Mapping[str, str],
) -> list[tuple[str, str]]:
    entries: list[tuple[tuple[str, ...], str]] = []
    key_by_path: dict[tuple[str, ...], str] = {}
    for key in sorted(aux):
        if has_malformed_field_segments(key):
            continue
        path = _strip_aux_source_prefix(normalize_field_segments(key))
        entries.append((path, aux[key]))
        key_by_path.setdefault(path, key)
    return [(key_by_path[path], value) for path, value in _standard_attention_entry_hits(entries)]


def _aux_has_standard_attention(aux: Mapping[str, str]) -> bool:
    return bool(_aux_standard_attention_evidence(aux))


def _merge_qsa_descriptor_aux(
    flat: dict[str, str],
    provenance: Mapping[str, Any],
    *,
    prefix_parts: tuple[str, ...],
) -> None:
    """Preserve QSA-prefixed descriptor anchors hidden in hashed raw subtrees.

    Flattening hashes mappings such as ``semantic_instance`` (and depth >= 3
    maps), while dotted sibling keys remain visible. Lifting only QSA-prefixed
    descriptor fields keeps the normalized scope available for strict/serialized
    standard-vs-QSA verification without exposing non-QSA descriptor contents.
    """
    for path, value in _iter_standard_attention_entries(provenance):
        field, _length = _descriptor_field_match(path)
        if field is None or not _is_qsa_prefixed_value(value):
            continue
        aux_key = ".".join((*prefix_parts, *path))
        if aux_key in flat and flat[aux_key] != value:
            raise ValueError(f"auxiliary evidence key collision at {aux_key!r}")
        flat[aux_key] = value


@dataclass(frozen=True)
class _EvidenceProblem:
    code: str
    key: str
    message: str


@dataclass(frozen=True)
class _ScalarEvidenceOccurrence:
    group: str
    field: str
    key: str
    segments: tuple[str, ...]
    value: Any


@dataclass(frozen=True)
class _ScalarEvidenceFacts:
    kernel_id: str | None
    schedule_id: str | None
    accumulator_dtype: str | None
    requested_backend: str | None
    role: str | None = None
    check_requested: bool = True


_SOURCE_SCALAR_FIELD_SPECS: tuple[tuple[str, frozenset[str], tuple[tuple[str, ...], ...]], ...] = (
    ("kernel_id", _AUX_KERNEL_EVIDENCE_FIELDS, _SOURCE_FIELD_SCOPES),
    ("schedule_id", _AUX_SCHEDULE_EVIDENCE_FIELDS, _SOURCE_FIELD_SCOPES),
    ("accumulator_dtype", _AUX_SCOPED_ACCUMULATOR_EVIDENCE_FIELDS, _SOURCE_FIELD_SCOPES),
    ("requested_backend", _AUX_REQUESTED_BACKEND_EVIDENCE_FIELDS, _REQUESTED_BACKEND_SCOPES),
)


def _scalar_evidence_path_malformed(relative: tuple[str, ...]) -> str | None:
    """Fail closed when a recognized scalar evidence leaf is extended by extra segments.

    Evaluated before any leaf field is collected, so a path such as
    ``kernel_id.accumulator_dtype`` cannot be accepted merely because its final
    segment is itself a valid scalar field.
    """
    if len(relative) < 2:
        return None
    joined = ".".join(relative)
    for prefix_len in range(1, len(relative)):
        prefix = relative[:prefix_len]
        tail = prefix[-1]
        for group, fields, scopes in _SOURCE_SCALAR_FIELD_SPECS:
            if tail in fields and _source_path_is_recognized(prefix, tail, scopes):
                return f"malformed dotted {group} source path at {joined}"
        if tail == "split_kv_accum_dtype":
            return f"malformed split plan evidence path at {joined}"
    return None


def _classify_scalar_evidence_path(relative: tuple[str, ...]) -> tuple[str, str] | None:
    if not relative:
        return None
    tail = relative[-1]
    for group, fields, scopes in _SOURCE_SCALAR_FIELD_SPECS:
        if tail in fields and _source_path_is_recognized(relative, tail, scopes):
            return group, tail
    if tail == "split_kv_accum_dtype":
        return "accumulator_dtype", tail
    return None


def _collect_raw_scalar_evidence(
    provenance: Mapping[str, Any],
) -> tuple[list[_ScalarEvidenceOccurrence], list[_EvidenceProblem]]:
    occurrences: list[_ScalarEvidenceOccurrence] = []
    problems: list[_EvidenceProblem] = []
    for path, raw in iter_normalized_mapping_entries(provenance):
        joined = ".".join(path)
        if has_malformed_field_segments(joined):
            problems.append(
                _EvidenceProblem(
                    OPERATOR_POLICY_INVALID,
                    joined,
                    f"malformed dotted source path at {joined}",
                )
            )
            continue
        malformed = _scalar_evidence_path_malformed(path)
        if malformed is not None:
            problems.append(_EvidenceProblem(OPERATOR_POLICY_INVALID, joined, malformed))
            continue
        classified = _classify_scalar_evidence_path(path)
        if classified is None or raw is None:
            continue
        group, field = classified
        occurrences.append(_ScalarEvidenceOccurrence(group, field, joined, path, raw))
    return occurrences, problems


def _collect_aux_scalar_evidence(
    aux: Mapping[str, str],
) -> tuple[list[_ScalarEvidenceOccurrence], list[_EvidenceProblem]]:
    occurrences: list[_ScalarEvidenceOccurrence] = []
    problems: list[_EvidenceProblem] = []
    for aux_key in sorted(aux):
        if has_malformed_field_segments(aux_key):
            # Malformed aux keys are reported once by the outer aux-key scan.
            continue
        segments = normalize_field_segments(aux_key)
        relative = _strip_aux_source_prefix(segments)
        malformed = _scalar_evidence_path_malformed(relative)
        if malformed is not None:
            problems.append(
                _EvidenceProblem(
                    OPERATOR_POLICY_INVALID,
                    aux_key,
                    "malformed kernel/schedule/accumulator/requested auxiliary path",
                )
            )
            continue
        classified = _classify_scalar_evidence_path(relative)
        if classified is None:
            continue
        group, field = classified
        occurrences.append(_ScalarEvidenceOccurrence(group, field, aux_key, relative, aux[aux_key]))
    return occurrences, problems


def _parse_scalar_evidence_occurrence(
    occurrence: _ScalarEvidenceOccurrence,
) -> tuple[Any | None, _EvidenceProblem | None]:
    if occurrence.group in {"kernel_id", "schedule_id", "requested_backend"}:
        if not isinstance(occurrence.value, str) or not occurrence.value.strip():
            return None, _EvidenceProblem(
                OPERATOR_POLICY_INVALID,
                occurrence.key,
                f"auxiliary {occurrence.group} evidence must be a non-empty string",
            )
        return occurrence.value, None
    if occurrence.group == "accumulator_dtype":
        try:
            normalized = normalize_accumulator_dtype(occurrence.value)
        except ValueError:
            normalized = None
        if normalized is None:
            return None, _EvidenceProblem(
                OPERATOR_ACCUMULATOR_DTYPE,
                occurrence.key,
                "auxiliary accumulator dtype evidence is invalid",
            )
        return normalized, None
    raise AssertionError(f"unknown scalar evidence group {occurrence.group!r}")


def _evaluate_scalar_evidence(
    occurrences: Sequence[_ScalarEvidenceOccurrence],
    facts: _ScalarEvidenceFacts,
) -> dict[str, Any]:
    """Shared typed validation for scalar evidence fields on every path."""
    parsed: dict[str, list[tuple[_ScalarEvidenceOccurrence, Any]]] = {}
    invalid: list[tuple[_ScalarEvidenceOccurrence, _EvidenceProblem]] = []
    for occurrence in occurrences:
        canonical, problem = _parse_scalar_evidence_occurrence(occurrence)
        if problem is not None:
            invalid.append((occurrence, problem))
            continue
        parsed.setdefault(occurrence.group, []).append((occurrence, canonical))
    conflicts: dict[str, list[Any]] = {}
    mismatches: list[tuple[_ScalarEvidenceOccurrence, Any, str]] = []
    fact_by_group = {
        "kernel_id": facts.kernel_id,
        "schedule_id": facts.schedule_id,
        "accumulator_dtype": facts.accumulator_dtype,
        "requested_backend": facts.requested_backend,
    }
    for group, entries in sorted(parsed.items()):
        values = {value for _, value in entries}
        if len(values) > 1:
            conflicts[group] = sorted(values, key=lambda item: (type(item).__name__, str(item)))
        if group == "requested_backend" and not facts.check_requested:
            continue
        expected = fact_by_group[group]
        for occurrence, value in entries:
            if expected is None or value != expected:
                mismatches.append((occurrence, value, group))
    return {
        "parsed": parsed,
        "invalid": invalid,
        "conflicts": conflicts,
        "mismatches": mismatches,
    }
