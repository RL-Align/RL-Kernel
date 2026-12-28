# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Qwen4 role entry aggregation across partition cells with strict invariant preservation."""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import replace
from typing import Any

from rl_engine.runtime.provenance import qwen4_common
from rl_engine.runtime.provenance.qwen4_aux import (
    _aux_has_fallback,
    _canonical_aux_alias_value,
    _normalized_dispatch_aux,
    _validate_aux_policy_evidence,
    _validate_entry_phase_rules,
)
from rl_engine.runtime.provenance.qwen4_common import (
    CALLSITE_CATALOG,
    OFFICIAL_PHASES,
    PHASE_SUFFIXED_ROLES,
    ROLE_SCOPES,
    SCOPE_LAYERS,
    QualifiedOperatorIdentity,
    _derive_operator_key,
    _normalized_aux_value,
    _parse_operator_key,
    _role_callsites,
)
from rl_engine.runtime.provenance.qwen4_schema import (
    OperatorReadbackRecord,
    Qwen4OperatorEntry,
)
from rl_engine.runtime.provenance.qwen4_split import (
    _split_plan_backend_forbidden,
    _validate_aux_split_plan_evidence,
)
from rl_engine.runtime.provenance.qwen4_validate import (
    _entry_phase_cells,
)
from rl_engine.runtime.provenance.readback import (
    RuntimeProvenanceIssue,
    has_malformed_field_segments,
    is_placeholder_or_reference,
    is_reference_like,
    is_selector_dependent_aux_key,
    normalize_field_key,
    normalize_field_segments,
    parse_evidence_int,
    placeholder_tokens_in,
    platform_token_mismatch,
)


def _aggregate_entries(role: str, entries: Any) -> list[tuple[str, Qwen4OperatorEntry]]:
    result: list[tuple[str, Qwen4OperatorEntry]] = []
    if isinstance(entries, Mapping):
        for key, value in entries.items():
            if isinstance(value, OperatorReadbackRecord):
                value = value.entry
            if not isinstance(value, Qwen4OperatorEntry):
                raise ValueError("aggregate entries mapping values must be operator entries")
            result.append((key, value))
        return result
    if isinstance(entries, (str, bytes)) or not isinstance(entries, Iterable):
        raise ValueError("aggregate entries must be a mapping or sequence of records")
    for item in entries:
        if isinstance(item, OperatorReadbackRecord):
            result.append((item.operator_key, item.entry))
        elif isinstance(item, tuple) and len(item) == 2 and isinstance(item[0], str):
            entry = item[1]
            if not isinstance(entry, Qwen4OperatorEntry):
                raise ValueError("aggregate tuple entries must contain operator entries")
            result.append((item[0], entry))
        elif isinstance(item, Qwen4OperatorEntry):
            key = _derive_operator_key(
                role, item.layer_scope, item.phase_scope, item.callsite_scope
            )
            result.append((key, item))
        else:
            raise ValueError("aggregate entries must be OperatorReadbackRecord instances")
    return result


def _aggregate_entry_problems(role: str, entry: Qwen4OperatorEntry) -> list[str]:
    problems: list[str] = []
    aux = entry.auxiliary_evidence
    if not entry.fallback and entry.fallback_reasons:
        problems.append("fallback_reasons present while fallback is false")
    if entry.fallback and not entry.fallback_reasons:
        problems.append("fallback entry requires non-empty fallback_reasons")
    split = entry.split_policy
    if split.fallback and not split.fallback_reasons:
        problems.append("split fallback requires non-empty fallback_reasons")
    if not split.fallback and split.fallback_reasons:
        problems.append("split fallback_reasons present while split fallback is false")
    if split.fallback and (
        not entry.fallback or not set(split.fallback_reasons).issubset(set(entry.fallback_reasons))
    ):
        problems.append("split fallback invariants are not propagated to entry fallback")
    if _aux_has_fallback(aux) and not entry.fallback:
        problems.append("auxiliary fallback evidence present while entry fallback is false")
    dispatch_aux, _ = _normalized_dispatch_aux(aux)
    if any(key.startswith("dispatch.pcp_") for key in dispatch_aux):
        problems.append("PCP topology/phase evidence cannot be aggregated and dropped")
    for aux_key in sorted(aux):
        normalized_aux_key = (
            "" if has_malformed_field_segments(aux_key) else normalize_field_key(aux_key)
        )
        if normalized_aux_key.startswith("split.") and normalized_aux_key != "split.plan_backend":
            problems.append(
                f"split auxiliary evidence {aux_key!r} is not allowed; use split_policy.source"
            )
    requested = entry.requested_backend
    if requested != entry.actual_backend:
        low_requested = requested.strip().lower()
        if low_requested in {"auto", "production"}:
            if not (entry.production_ready and not entry.reference_only):
                problems.append(
                    "requested_backend policy requires production-ready reference-free entry"
                )
        elif low_requested == "rl_kernel":
            if _normalized_aux_value(aux, "operator_readback.implementation") != "rl_kernel":
                problems.append(
                    "requested_backend rl_kernel requires operator_readback.implementation"
                )
        elif (
            not requested.strip()
            or placeholder_tokens_in(requested)
            or is_reference_like(requested)
            or low_requested in {"reference", "deterministic"}
        ):
            problems.append("requested_backend is placeholder/reference/invalid")
        elif not entry.fallback:
            problems.append("requested_backend disagrees with actual_backend without fallback")
    if platform_token_mismatch(requested, entry.platform):
        problems.append("requested_backend contains wrong-platform token")
    phase_issues: list[RuntimeProvenanceIssue] = []
    _validate_entry_phase_rules(entry, op_path="aggregate", issues=phase_issues)
    problems.extend(f"{issue.code}@{issue.path}: {issue.message}" for issue in phase_issues)
    aux_issues: list[RuntimeProvenanceIssue] = []
    _validate_aux_policy_evidence(
        entry,
        role=role,
        expected_platform=entry.platform,
        op_path="aggregate",
        issues=aux_issues,
    )
    problems.extend(f"{issue.code}@{issue.path}: {issue.message}" for issue in aux_issues)
    split_issues: list[RuntimeProvenanceIssue] = []
    _validate_aux_split_plan_evidence(entry, op_path="aggregate", issues=split_issues)
    problems.extend(f"{issue.code}@{issue.path}: {issue.message}" for issue in split_issues)
    plan_backend = _normalized_aux_value(aux, "split.plan_backend")
    if split.split_kind == "none":
        if plan_backend is not None:
            problems.append("kind 'none' entry must omit split.plan_backend")
    elif not split.fallback:
        if not isinstance(plan_backend, str) or not plan_backend:
            problems.append("active non-fallback split entry requires split.plan_backend")
        elif _split_plan_backend_forbidden(plan_backend):
            problems.append("split.plan_backend is forbidden/reference/not canonical")
    if role.startswith("qsa."):
        if _normalized_aux_value(aux, "qsa.readback_domain") != "qwen4_qsa":
            problems.append("qsa role entry requires qsa.readback_domain=qwen4_qsa")
        producer = _normalized_aux_value(aux, "qsa.producer")
        if (
            not isinstance(producer, str)
            or re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", producer) is None
            or is_placeholder_or_reference(producer)
        ):
            problems.append("qsa role entry requires valid non-placeholder qsa.producer")
        if role in {"qsa.attention.prefill", "qsa.attention.decode"}:
            fixed = {
                "qsa.domain": "qsa_block_sparse",
                "qsa.block_sparse": "true",
                "qsa.output_gate": "sigmoid",
                "qsa.indexer_required": "true",
            }
            for key, expected in fixed.items():
                if _normalized_aux_value(aux, key) != expected:
                    problems.append(f"qsa attention entry missing required evidence {key}")
            kv_precision = _normalized_aux_value(aux, "qsa.kv_precision")
            if not isinstance(kv_precision, str) or not kv_precision:
                problems.append("qsa attention entry missing qsa.kv_precision evidence")
        if role == "qsa.kv_quant":
            kind = _normalized_aux_value(aux, "qsa.kv_quant.kind")
            if kind not in {"paged_cache_write", "fused_roundtrip", "quantize_dequantize"}:
                problems.append("qsa.kv_quant entry missing/invalid qsa.kv_quant.kind evidence")
    if role == "logp":
        if _normalized_aux_value(aux, "logp.fused_lm_head") not in {"true", "false"}:
            problems.append("logp entry requires logp.fused_lm_head true/false evidence")
    catalog = qwen4_common.QWEN4_QUALIFIED_OPERATOR_IDS
    if isinstance(catalog, Mapping) and role in catalog:
        identities = tuple(
            item for item in catalog[role] if isinstance(item, QualifiedOperatorIdentity)
        )
        if identities:
            base_matches = [
                identity
                for identity in identities
                if entry.actual_backend == identity.actual_backend
                and entry.kernel_id == identity.kernel_id
                and entry.schedule_id == identity.schedule_id
            ]
            if not base_matches:
                problems.append("identity does not match a qualified catalog identity")
            else:
                matched = False
                for identity in base_matches:
                    if entry.platform not in identity.platforms:
                        continue
                    if any(
                        _normalized_aux_value(aux, key) != expected
                        for key, expected in identity.required_aux.items()
                    ):
                        continue
                    if entry.accumulator_dtype != identity.accumulator_dtype:
                        continue
                    if (
                        entry.production_ready != identity.production_ready
                        or entry.reference_only != identity.reference_only
                    ):
                        continue
                    matched = True
                    break
                if not matched:
                    problems.append(
                        "identity does not match a qualified catalog identity or required "
                        "auxiliary evidence is missing/mismatched"
                    )
    return problems


def aggregate_role_readbacks(
    role: str,
    entries: Any,
    *,
    observed_phases: Sequence[str],
) -> Qwen4OperatorEntry:
    if role not in ROLE_SCOPES:
        raise ValueError(f"unknown operator role: {role!r}")
    if role in PHASE_SUFFIXED_ROLES:
        raise ValueError("phase-suffixed roles cannot be aggregated in v1")
    phases = tuple(observed_phases)
    if (
        not phases
        or any(phase not in OFFICIAL_PHASES for phase in phases)
        or tuple(sorted(set(phases))) != phases
    ):
        raise ValueError("observed_phases must be sorted unique non-empty official phases")
    normalized = _aggregate_entries(role, entries)
    if not normalized:
        raise ValueError("aggregate_role_readbacks requires non-empty entries")
    scope = ROLE_SCOPES[role]
    scope_layers = SCOPE_LAYERS[scope]
    layer_cells: list[int | None] = [None] if scope_layers is None else list(scope_layers)
    callsites = _role_callsites(role)
    expected_cells = {
        (layer_cell, phase, callsite)
        for layer_cell in layer_cells
        for phase in phases
        for callsite in callsites
    }
    counts: dict[tuple[int | None, str, str], int] = {}
    parsed_entries: list[tuple[str, Qwen4OperatorEntry]] = []
    for key, entry in normalized:
        parsed = _parse_operator_key(key)
        if parsed["role"] != role:
            raise ValueError("aggregate entry role must equal requested role")
        key_layer = parsed["layer"]
        if key_layer is None:
            if entry.layer_scope != scope:
                raise ValueError("aggregate entry layer_scope must match key selector")
        else:
            if entry.layer_scope != f"layer:{key_layer}":
                raise ValueError("aggregate entry layer_scope must match key selector")
            key_layer_id = parse_evidence_int(key_layer)
            if scope_layers is None or key_layer_id is None or key_layer_id not in scope_layers:
                raise ValueError("aggregate entry layer selector outside role scope")
        key_phase = parsed["phase"]
        if key_phase is None:
            if entry.phase_scope != "all":
                raise ValueError("aggregate entry phase_scope must match key selector")
        else:
            if entry.phase_scope != f"phase:{key_phase}":
                raise ValueError("aggregate entry phase_scope must match key selector")
            if key_phase not in phases:
                raise ValueError("aggregate entry phase selector outside observed_phases")
        key_callsite = parsed["callsite"]
        if key_callsite is None:
            if entry.callsite_scope != "all":
                raise ValueError("aggregate entry callsite_scope must match key selector")
        else:
            if role not in CALLSITE_CATALOG or entry.callsite_scope != f"callsite:{key_callsite}":
                raise ValueError("aggregate entry callsite_scope must match key selector")
            if key_callsite not in callsites:
                raise ValueError("aggregate entry callsite label outside catalog")
        cells = _entry_phase_cells(key, entry, role, phases)
        if not cells:
            raise ValueError("aggregate entry covers no cells")
        for cell in cells:
            counts[cell] = counts.get(cell, 0) + 1
        parsed_entries.append((key, entry))
    if set(counts) != expected_cells or any(count != 1 for count in counts.values()):
        raise ValueError("aggregate entries must exactly partition the full role canvas")
    for key, entry in parsed_entries:
        problems = _aggregate_entry_problems(role, entry)
        if problems:
            raise ValueError(
                f"aggregate entry {key!r} violates strict entry invariants: " + "; ".join(problems)
            )
    first = parsed_entries[0][1]
    semantic_fields = (
        "requested_backend",
        "actual_backend",
        "platform",
        "kernel_id",
        "schedule_id",
        "accumulator_dtype",
        "quant_scale_rounding_id",
        "production_ready",
        "reference_only",
    )
    split_fields = (
        "split_kind",
        "requested_mode",
        "requested_split_size",
        "actual_mode",
        "actual_split_size",
        "splits",
        "boundaries",
        "total_units",
        "merge_order",
        "downcast_at",
        "source",
    )
    merged_aux: dict[str, str] = {}
    merged_aux_canonical: dict[str, Any] = {}
    merged_normalized_aux: dict[str, tuple[str, Any]] = {}
    for _, entry in parsed_entries:
        for field_name in semantic_fields:
            if getattr(entry, field_name) != getattr(first, field_name):
                raise ValueError(f"aggregate semantic divergence in {field_name}")
        for field_name in split_fields:
            if getattr(entry.split_policy, field_name) != getattr(first.split_policy, field_name):
                raise ValueError(f"aggregate split semantic divergence in {field_name}")
        for key, value in entry.auxiliary_evidence.items():
            if is_selector_dependent_aux_key(key):
                continue
            malformed_key = has_malformed_field_segments(key)
            normalized_key = key if malformed_key else normalize_field_key(key)
            canonical_value = (
                ("raw", value)
                if malformed_key
                else _canonical_aux_alias_value(normalize_field_segments(key), value)
            )
            if normalized_key in merged_normalized_aux:
                prior_key, prior_value = merged_normalized_aux[normalized_key]
                if prior_value != canonical_value:
                    raise ValueError(
                        f"aggregate auxiliary evidence conflict at {key!r} "
                        f"(normalized alias of {prior_key!r})"
                    )
            else:
                merged_normalized_aux[normalized_key] = (key, canonical_value)
            if key in merged_aux_canonical:
                if merged_aux_canonical[key] != canonical_value:
                    raise ValueError(f"aggregate auxiliary evidence conflict at {key!r}")
            else:
                merged_aux_canonical[key] = canonical_value
                merged_aux[key] = value
    all_reasons = sorted(
        {
            reason
            for _, entry in parsed_entries
            for reason in (*entry.fallback_reasons, *entry.split_policy.fallback_reasons)
        }
    )
    split_fallback = any(entry.split_policy.fallback for _, entry in parsed_entries)
    entry_fallback = any(
        entry.fallback or entry.split_policy.fallback for _, entry in parsed_entries
    )
    prior = sorted({reason for _, entry in parsed_entries for reason in entry.prior_rejections})
    merged_split = replace(
        first.split_policy,
        fallback=split_fallback,
        fallback_reasons=tuple(all_reasons) if split_fallback else (),
    )
    result = Qwen4OperatorEntry(
        requested_backend=first.requested_backend,
        actual_backend=first.actual_backend,
        platform=first.platform,
        kernel_id=first.kernel_id,
        schedule_id=first.schedule_id,
        accumulator_dtype=first.accumulator_dtype,
        quant_scale_rounding_id=first.quant_scale_rounding_id,
        split_policy=merged_split,
        fallback=entry_fallback,
        fallback_reasons=tuple(all_reasons) if entry_fallback else (),
        prior_rejections=tuple(prior),
        production_ready=first.production_ready,
        reference_only=first.reference_only,
        layer_scope=scope,
        phase_scope="all",
        callsite_scope="all",
        auxiliary_evidence=merged_aux,
    )
    # Merging entries must not hide or introduce strict evidence failures:
    # descriptor/scalar aliases and split-plan evidence are re-validated on the
    # combined auxiliary mapping with the same shared semantic validators.
    merged_issues: list[RuntimeProvenanceIssue] = []
    _validate_aux_policy_evidence(
        result,
        role=role,
        expected_platform=result.platform,
        op_path="aggregate",
        issues=merged_issues,
    )
    _validate_aux_split_plan_evidence(result, op_path="aggregate", issues=merged_issues)
    if merged_issues:
        raise ValueError(
            "aggregate entry violates strict entry invariants: "
            + "; ".join(f"{issue.code}@{issue.path}: {issue.message}" for issue in merged_issues)
        )
    return result
