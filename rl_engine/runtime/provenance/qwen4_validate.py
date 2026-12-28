# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Qwen4 strict operator and runtime-provenance validation and assertion entrypoints."""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

from rl_engine.models.qwen4 import spec as qwen4_spec
from rl_engine.runtime.provenance import qwen4_common
from rl_engine.runtime.provenance.qwen4_aux import (
    _aux_has_fallback,
    _is_route_target_aux_key,
    _validate_aux_policy_evidence,
    _validate_aux_topology_evidence,
    _validate_entry_phase_rules,
)
from rl_engine.runtime.provenance.qwen4_common import (
    ALL_ROLES,
    CALLSITE_CATALOG,
    MODEL_IDENTITY_UNPINNED,
    NULL_ACCUMULATOR_ROLES,
    OPERATOR_ACCUMULATOR_DTYPE,
    OPERATOR_DOMAIN_MISMATCH,
    OPERATOR_FALLBACK,
    OPERATOR_LAYER_COVERAGE,
    OPERATOR_LAYER_SCOPE,
    OPERATOR_NOT_PRODUCTION_READY,
    OPERATOR_PHASE_MISMATCH,
    OPERATOR_PLACEHOLDER,
    OPERATOR_PLATFORM_MISMATCH,
    OPERATOR_POLICY_INVALID,
    OPERATOR_POLICY_MISMATCH,
    OPERATOR_QSA_EVIDENCE,
    OPERATOR_QUANT_RECIPE_MISMATCH,
    OPERATOR_QUANT_RECIPE_UNKNOWN,
    OPERATOR_REFERENCE_ONLY,
    OPERATOR_ROLE_CONFLICT,
    OPERATOR_ROLE_MISSING,
    OPERATOR_ROLE_UNEXPECTED,
    OPERATOR_ROUTE_MISMATCH,
    PHASE_SUFFIXED_ROLES,
    PROFILE_UNSUPPORTED_V1,
    ROLE_SCOPES,
    SCOPE_LAYERS,
    TENSOR_OBSERVATION_UNVERIFIED,
    QualifiedOperatorIdentity,
    _add_issue,
    _has_normalized_aux_key,
    _normalized_aux_value,
    _op_path,
    _parse_operator_key,
    _role_allowed_phases,
    _role_callsites,
)
from rl_engine.runtime.provenance.qwen4_schema import (
    QSACacheReadback,
    Qwen4OperatorEntry,
    Qwen4ProvenanceVerdict,
    Qwen4RuntimeProvenance,
)
from rl_engine.runtime.provenance.qwen4_split import (
    _validate_split_policy,
)
from rl_engine.runtime.provenance.qwen4_topology import (
    _validate_gdn_cache,
    _validate_ple_cache,
    _validate_qsa_cache,
    _validate_topology,
)
from rl_engine.runtime.provenance.readback import (
    RuntimeProvenanceIssue,
    RuntimeTopologyReadback,
    is_operator_id,
    is_placeholder_or_reference,
    is_reference_like,
    is_valid_namespaced_recipe_id,
    normalize_field_segments,
    parse_evidence_int,
    placeholder_tokens_in,
    platform_token_mismatch,
    validate_kv_recipe_id,
)


def _validate_quant_recipe(
    entry: Qwen4OperatorEntry,
    *,
    role: str,
    qsa_cache: QSACacheReadback,
    op_path: str,
    issues: list[RuntimeProvenanceIssue],
) -> None:
    path = f"{op_path}.quant_scale_rounding_id"
    value = entry.quant_scale_rounding_id
    if role in {"qsa.attention.prefill", "qsa.attention.decode", "qsa.kv_quant"}:
        if qsa_cache.kv_fp4:
            if value is None:
                _add_issue(
                    issues,
                    OPERATOR_QUANT_RECIPE_MISMATCH,
                    path,
                    "kv_fp4 role requires QSA cache recipe ID",
                )
            elif not validate_kv_recipe_id(value):
                _add_issue(
                    issues,
                    OPERATOR_QUANT_RECIPE_UNKNOWN,
                    path,
                    "malformed/placeholder/reference kv_fp4 recipe ID",
                )
            elif value != qsa_cache.quant_scale_rounding_id:
                _add_issue(
                    issues,
                    OPERATOR_QUANT_RECIPE_MISMATCH,
                    path,
                    "operator recipe ID must equal QSA cache recipe ID",
                )
        elif value is not None:
            _add_issue(
                issues,
                OPERATOR_QUANT_RECIPE_MISMATCH,
                path,
                "BF16 QSA role must carry null recipe ID",
            )
    elif role in {"qsa.indexer.prefill", "qsa.indexer.decode"}:
        if qsa_cache.indexer_cache_dtype == "fp8":
            if value is None or not is_valid_namespaced_recipe_id(value):
                _add_issue(
                    issues,
                    OPERATOR_QUANT_RECIPE_UNKNOWN,
                    path,
                    "FP8 indexer role requires valid recipe ID",
                )
            elif value != qsa_cache.indexer_quant_rounding_id:
                _add_issue(
                    issues,
                    OPERATOR_QUANT_RECIPE_MISMATCH,
                    path,
                    "indexer operator recipe ID must equal cache recipe ID",
                )
        elif value is not None:
            _add_issue(
                issues,
                OPERATOR_QUANT_RECIPE_MISMATCH,
                path,
                "BF16 indexer role must carry null recipe ID",
            )
    elif role in {"moe.experts", "moe.shared_expert"}:
        if value is not None:
            if not is_valid_namespaced_recipe_id(value):
                _add_issue(
                    issues,
                    OPERATOR_QUANT_RECIPE_UNKNOWN,
                    path,
                    "malformed/placeholder/reference low-bit expert recipe ID",
                )
            else:
                _add_issue(
                    issues,
                    PROFILE_UNSUPPORTED_V1,
                    path,
                    "low-bit expert recipe is recorded but unsupported in v1 strict",
                )
    else:
        if value is not None:
            if not is_valid_namespaced_recipe_id(value):
                _add_issue(
                    issues,
                    OPERATOR_QUANT_RECIPE_UNKNOWN,
                    path,
                    "malformed/placeholder/reference recipe ID",
                )
            else:
                _add_issue(
                    issues,
                    OPERATOR_QUANT_RECIPE_MISMATCH,
                    path,
                    "role must not carry a recipe ID in v1",
                )


def _validate_catalog_entry(
    entry: Qwen4OperatorEntry,
    *,
    role: str,
    topology: RuntimeTopologyReadback,
    op_path: str,
    issues: list[RuntimeProvenanceIssue],
) -> None:
    actual = entry.actual_backend
    kernel = entry.kernel_id
    schedule = entry.schedule_id
    aten_like = any(
        isinstance(value, str) and value.startswith("aten.") for value in (actual, kernel, schedule)
    )
    catalog = qwen4_common.QWEN4_QUALIFIED_OPERATOR_IDS
    if not isinstance(catalog, Mapping) or role not in catalog:
        if aten_like:
            _add_issue(
                issues,
                OPERATOR_POLICY_INVALID,
                f"{op_path}.actual_backend",
                "unregistered aten.* identity is not accepted",
            )
        else:
            _add_issue(
                issues,
                PROFILE_UNSUPPORTED_V1,
                f"{op_path}.catalog_key",
                f"catalog key missing for role {role}",
            )
        return
    identities = tuple(catalog[role])
    if not identities:
        if aten_like:
            _add_issue(
                issues,
                OPERATOR_POLICY_INVALID,
                f"{op_path}.actual_backend",
                "unregistered aten.* identity is not accepted",
            )
        else:
            _add_issue(
                issues,
                PROFILE_UNSUPPORTED_V1,
                f"{op_path}.catalog_entries",
                f"catalog empty for role {role}",
            )
        return
    base_matches: list[QualifiedOperatorIdentity] = []
    matched = False
    platform_mismatch = False
    aux_mismatch = False
    acc_mismatch = False
    flag_mismatch = False
    for identity in identities:
        if not isinstance(identity, QualifiedOperatorIdentity):
            continue
        if (
            entry.actual_backend != identity.actual_backend
            or entry.kernel_id != identity.kernel_id
            or entry.schedule_id != identity.schedule_id
        ):
            continue
        base_matches.append(identity)
        if entry.platform not in identity.platforms:
            platform_mismatch = True
            continue
        if any(
            _normalized_aux_value(entry.auxiliary_evidence, key) != expected
            for key, expected in identity.required_aux.items()
        ):
            aux_mismatch = True
            continue
        if entry.accumulator_dtype != identity.accumulator_dtype:
            acc_mismatch = True
            continue
        if (
            entry.production_ready != identity.production_ready
            or entry.reference_only != identity.reference_only
        ):
            flag_mismatch = True
            continue
        matched = True
        break
    if matched:
        return
    if not base_matches:
        if aten_like:
            _add_issue(
                issues,
                OPERATOR_POLICY_INVALID,
                f"{op_path}.actual_backend",
                "unregistered aten.* identity is not accepted",
            )
        elif role.startswith("qsa."):
            _add_issue(
                issues,
                OPERATOR_QSA_EVIDENCE,
                op_path,
                "identity does not match a qualified QSA identity",
            )
        else:
            _add_issue(
                issues,
                OPERATOR_POLICY_MISMATCH,
                op_path,
                "identity does not match a qualified catalog identity",
            )
        return
    if platform_mismatch and not (aux_mismatch or acc_mismatch or flag_mismatch):
        _add_issue(
            issues,
            OPERATOR_PLATFORM_MISMATCH,
            f"{op_path}.platform",
            "qualified identity is not published for this platform",
        )
    elif acc_mismatch and not (aux_mismatch or flag_mismatch):
        _add_issue(
            issues,
            OPERATOR_ACCUMULATOR_DTYPE,
            f"{op_path}.accumulator_dtype",
            "accumulator does not match qualified identity",
        )
    elif flag_mismatch and not (aux_mismatch or acc_mismatch):
        if entry.reference_only or not entry.production_ready:
            _add_issue(
                issues,
                OPERATOR_NOT_PRODUCTION_READY,
                f"{op_path}.production_ready",
                "entry flags do not match qualified identity",
            )
        else:
            _add_issue(
                issues,
                OPERATOR_POLICY_MISMATCH,
                f"{op_path}.production_ready",
                "entry flags do not match qualified identity",
            )
    elif aux_mismatch:
        if role.startswith("qsa."):
            _add_issue(
                issues,
                OPERATOR_QSA_EVIDENCE,
                op_path,
                "required qualified QSA auxiliary evidence is missing or mismatched",
            )
        else:
            _add_issue(
                issues,
                OPERATOR_POLICY_MISMATCH,
                op_path,
                "required qualified auxiliary evidence is missing or mismatched",
            )
    else:
        _add_issue(
            issues,
            OPERATOR_PLATFORM_MISMATCH if platform_mismatch else OPERATOR_POLICY_MISMATCH,
            op_path,
            "identity does not match a qualified catalog identity",
        )


def _validate_operator_entry(
    entry: Qwen4OperatorEntry,
    key: str,
    role: str,
    *,
    topology: RuntimeTopologyReadback,
    qsa_cache: QSACacheReadback,
    execution_side: str,
    observed_phases: tuple[str, ...],
    issues: list[RuntimeProvenanceIssue],
) -> bool:
    """Validate static entry rules; return whether this entry carries fallback evidence."""
    op_path = _op_path(key)
    aux = entry.auxiliary_evidence
    has_fallback = False
    # Scope selector equivalence.
    parsed = _parse_operator_key(key)
    scope = ROLE_SCOPES.get(role)
    if scope is None:
        _add_issue(
            issues,
            OPERATOR_ROLE_UNEXPECTED,
            op_path,
            f"unknown operator role {role!r}",
        )
        return False
    scope_layers = SCOPE_LAYERS[scope]
    key_layer = parsed["layer"]
    if key_layer is None:
        if entry.layer_scope != scope:
            _add_issue(
                issues,
                OPERATOR_LAYER_SCOPE,
                f"{op_path}.layer_scope",
                f"base role key requires layer_scope {scope!r}",
            )
    else:
        if entry.layer_scope != f"layer:{key_layer}":
            _add_issue(
                issues,
                OPERATOR_LAYER_SCOPE,
                f"{op_path}.layer_scope",
                "key @layer selector must match layer_scope=layer:<id>",
            )
        key_layer_id = parse_evidence_int(key_layer)
        if scope_layers is None or key_layer_id is None or key_layer_id not in scope_layers:
            _add_issue(
                issues,
                OPERATOR_LAYER_SCOPE,
                f"{op_path}.layer_scope",
                "layer selector is outside the role scope",
            )
    if entry.layer_scope.startswith("layer:"):
        layer_id = parse_evidence_int(entry.layer_scope[6:])
        if layer_id is None:
            layer_id = -1
        if scope_layers is None or layer_id not in scope_layers:
            _add_issue(
                issues,
                OPERATOR_LAYER_SCOPE,
                f"{op_path}.layer_scope",
                "layer_scope layer id is outside role scope",
            )
    elif entry.layer_scope != scope:
        _add_issue(
            issues,
            OPERATOR_LAYER_SCOPE,
            f"{op_path}.layer_scope",
            "layer_scope does not match role scope",
        )
    key_phase = parsed["phase"]
    if key_phase is None:
        if entry.phase_scope != "all":
            _add_issue(
                issues,
                OPERATOR_PHASE_MISMATCH,
                f"{op_path}.phase_scope",
                "key without @phase requires phase_scope='all'",
            )
    else:
        if entry.phase_scope != f"phase:{key_phase}":
            _add_issue(
                issues,
                OPERATOR_PHASE_MISMATCH,
                f"{op_path}.phase_scope",
                "key @phase selector must match phase_scope=phase:<p>",
            )
        if key_phase not in _role_allowed_phases(role) or key_phase not in observed_phases:
            _add_issue(
                issues,
                OPERATOR_PHASE_MISMATCH,
                f"{op_path}.phase_scope",
                "phase selector is not allowed for role/observed phases",
            )
    if entry.phase_scope.startswith("phase:"):
        entry_phase = entry.phase_scope[len("phase:") :]
        if entry_phase not in _role_allowed_phases(role) or entry_phase not in observed_phases:
            _add_issue(
                issues,
                OPERATOR_PHASE_MISMATCH,
                f"{op_path}.phase_scope",
                "phase_scope is outside role allowed/observed phases",
            )
    if role in PHASE_SUFFIXED_ROLES and entry.phase_scope == "all":
        _add_issue(
            issues,
            OPERATOR_PHASE_MISMATCH,
            f"{op_path}.phase_scope",
            "phase-suffixed role requires explicit phase_scope='phase:<p>'",
        )
    key_callsite = parsed["callsite"]
    callsites = _role_callsites(role)
    if key_callsite is None:
        if entry.callsite_scope != "all":
            _add_issue(
                issues,
                OPERATOR_LAYER_COVERAGE,
                f"{op_path}.callsite_scope",
                "key without @callsite requires callsite_scope='all'",
            )
    else:
        if entry.callsite_scope != f"callsite:{key_callsite}":
            _add_issue(
                issues,
                OPERATOR_LAYER_COVERAGE,
                f"{op_path}.callsite_scope",
                "key @callsite selector must match callsite_scope=callsite:<label>",
            )
        if key_callsite not in callsites:
            _add_issue(
                issues,
                OPERATOR_LAYER_COVERAGE,
                f"{op_path}.callsite_scope",
                "callsite label is not in catalog",
            )
    if role not in CALLSITE_CATALOG and entry.callsite_scope != "all":
        _add_issue(
            issues,
            OPERATOR_LAYER_COVERAGE,
            f"{op_path}.callsite_scope",
            "singleton callsite roles only allow callsite_scope='all'",
        )
    # Accumulator.
    if role in NULL_ACCUMULATOR_ROLES:
        if entry.accumulator_dtype is not None:
            _add_issue(
                issues,
                OPERATOR_ACCUMULATOR_DTYPE,
                f"{op_path}.accumulator_dtype",
                "no-accumulation role requires null accumulator_dtype",
            )
    elif entry.accumulator_dtype != "float32":
        _add_issue(
            issues,
            OPERATOR_ACCUMULATOR_DTYPE,
            f"{op_path}.accumulator_dtype",
            "strict mode requires accumulator_dtype float32",
        )
    # Identity fields.
    ref_any = False
    for field_name in ("actual_backend", "kernel_id", "schedule_id"):
        value = getattr(entry, field_name)
        if placeholder_tokens_in(value):
            _add_issue(
                issues,
                OPERATOR_PLACEHOLDER,
                f"{op_path}.{field_name}",
                "placeholder token in operator identity field",
            )
        elif is_reference_like(value):
            ref_any = True
            _add_issue(
                issues,
                OPERATOR_REFERENCE_ONLY,
                f"{op_path}.{field_name}",
                "reference-like operator identity is forbidden in strict mode",
            )
        elif not is_operator_id(value):
            _add_issue(
                issues,
                OPERATOR_POLICY_INVALID,
                f"{op_path}.{field_name}",
                "operator identity is not a canonical operator ID",
            )
        if platform_token_mismatch(value, topology.platform):
            _add_issue(
                issues,
                OPERATOR_PLATFORM_MISMATCH,
                f"{op_path}.{field_name}",
                "operator identity contains wrong-platform token",
            )
    # Requested backend policy.
    requested = entry.requested_backend
    if requested == entry.actual_backend:
        pass
    else:
        low = requested.strip().lower()
        if low in {"auto", "production", "rl_kernel"}:
            if low in {"auto", "production"}:
                if not (entry.production_ready and not entry.reference_only):
                    _add_issue(
                        issues,
                        OPERATOR_POLICY_MISMATCH,
                        f"{op_path}.requested_backend",
                        f"requested policy {low!r} requires production-ready reference-free entry",
                    )
            elif _normalized_aux_value(aux, "operator_readback.implementation") != "rl_kernel":
                _add_issue(
                    issues,
                    OPERATOR_POLICY_MISMATCH,
                    f"{op_path}.requested_backend",
                    "requested policy 'rl_kernel' requires rl_kernel implementation evidence",
                )
        elif (
            not requested.strip()
            or placeholder_tokens_in(requested)
            or is_reference_like(requested)
            or low in {"reference", "deterministic"}
        ):
            _add_issue(
                issues,
                OPERATOR_POLICY_INVALID,
                f"{op_path}.requested_backend",
                "requested_backend is placeholder/reference/invalid",
            )
        elif not entry.fallback:
            _add_issue(
                issues,
                OPERATOR_POLICY_MISMATCH,
                f"{op_path}.requested_backend",
                "requested_backend does not match actual backend without fallback",
            )
    if isinstance(requested, str) and platform_token_mismatch(requested, topology.platform):
        _add_issue(
            issues,
            OPERATOR_PLATFORM_MISMATCH,
            f"{op_path}.requested_backend",
            "requested_backend contains wrong-platform token",
        )
    # Flags.
    if ref_any or entry.reference_only:
        _add_issue(
            issues,
            OPERATOR_REFERENCE_ONLY,
            op_path,
            "reference/reference-only entries are rejected in strict mode",
        )
    elif not entry.production_ready:
        _add_issue(
            issues,
            OPERATOR_NOT_PRODUCTION_READY,
            f"{op_path}.production_ready",
            "strict mode requires production_ready=True",
        )
    # Platform.
    if entry.platform != topology.platform:
        _add_issue(
            issues,
            OPERATOR_PLATFORM_MISMATCH,
            f"{op_path}.platform",
            f"entry platform {entry.platform!r} != topology platform {topology.platform!r}",
        )
    _validate_aux_policy_evidence(
        entry,
        role=role,
        expected_platform=topology.platform,
        op_path=op_path,
        issues=issues,
    )
    platform_source = _normalized_aux_value(aux, "operator_readback.platform_source")
    if platform_source is not None:
        if platform_source not in {
            "authored_platform",
            "runtime_platform",
            "helper_injected_runtime_platform",
        }:
            _add_issue(
                issues,
                OPERATOR_PLATFORM_MISMATCH,
                f"{op_path}.auxiliary_evidence.operator_readback.platform_source",
                "invalid operator_readback.platform_source value",
            )
        elif platform_source == "helper_injected_runtime_platform" and topology.platform != "rocm":
            _add_issue(
                issues,
                OPERATOR_PLATFORM_MISMATCH,
                f"{op_path}.auxiliary_evidence.operator_readback.platform_source",
                "helper-injected runtime_platform is only valid on ROCm topology",
            )
    # Fallback.
    if entry.fallback:
        has_fallback = True
        _add_issue(
            issues,
            OPERATOR_FALLBACK,
            f"{op_path}.fallback",
            "entry fallback is rejected in strict mode",
        )
        if not entry.fallback_reasons:
            _add_issue(
                issues,
                OPERATOR_FALLBACK,
                f"{op_path}.fallback_reasons",
                "fallback entry requires non-empty fallback_reasons",
            )
    elif entry.fallback_reasons:
        _add_issue(
            issues,
            OPERATOR_FALLBACK,
            f"{op_path}.fallback_reasons",
            "fallback_reasons must be empty when fallback is false",
        )
    if _aux_has_fallback(aux):
        has_fallback = True
    # Domain/QSA evidence.
    if _has_normalized_aux_key(aux, "attention.readback_domain"):
        _add_issue(
            issues,
            OPERATOR_DOMAIN_MISMATCH,
            f"{op_path}.auxiliary_evidence.attention.readback_domain",
            "standard_softmax readback domain is not a QW4-39 operator role",
        )
    if role.startswith("qsa."):
        if _normalized_aux_value(aux, "qsa.readback_domain") != "qwen4_qsa":
            _add_issue(
                issues,
                OPERATOR_QSA_EVIDENCE,
                f"{op_path}.auxiliary_evidence.qsa.readback_domain",
                "QSA role requires qsa.readback_domain=qwen4_qsa",
            )
        producer = _normalized_aux_value(aux, "qsa.producer")
        if (
            not isinstance(producer, str)
            or re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", producer) is None
            or is_placeholder_or_reference(producer)
        ):
            _add_issue(
                issues,
                OPERATOR_QSA_EVIDENCE,
                f"{op_path}.auxiliary_evidence.qsa.producer",
                "QSA role requires valid non-placeholder source producer evidence",
            )
        if role in {"qsa.attention.prefill", "qsa.attention.decode"}:
            fixed = {
                "qsa.domain": "qsa_block_sparse",
                "qsa.block_sparse": "true",
                "qsa.output_gate": "sigmoid",
                "qsa.indexer_required": "true",
            }
            for aux_key, expected in fixed.items():
                if _normalized_aux_value(aux, aux_key) != expected:
                    _add_issue(
                        issues,
                        OPERATOR_QSA_EVIDENCE,
                        f"{op_path}.auxiliary_evidence.{aux_key}",
                        "QSA attention role is missing required domain evidence",
                    )
            expected_kv = qsa_cache.kv_cache_dtype
            if expected_kv is None or _normalized_aux_value(aux, "qsa.kv_precision") != expected_kv:
                _add_issue(
                    issues,
                    OPERATOR_QSA_EVIDENCE,
                    f"{op_path}.auxiliary_evidence.qsa.kv_precision",
                    "qsa.kv_precision must equal QSA cache kv_cache_dtype",
                )
    elif _has_normalized_aux_key(aux, "qsa.readback_domain"):
        _add_issue(
            issues,
            OPERATOR_DOMAIN_MISMATCH,
            f"{op_path}.auxiliary_evidence.qsa.readback_domain",
            "qsa.readback_domain is only valid for qsa.* roles",
        )
    # qsa.kv_quant evidence/conditional.
    if role == "qsa.kv_quant":
        if not qsa_cache.kv_fp4:
            _add_issue(
                issues,
                OPERATOR_ROLE_UNEXPECTED,
                op_path,
                "qsa.kv_quant is forbidden when QSA kv_fp4 is false",
            )
        else:
            kind = _normalized_aux_value(aux, "qsa.kv_quant.kind")
            layout = qsa_cache.kv_cache_layout
            if layout == "vllm_nvfp4_paged_row":
                kind_ok = kind == "paged_cache_write"
            elif layout == "training_fp4_roundtrip":
                kind_ok = kind in {"fused_roundtrip", "quantize_dequantize"}
            else:
                kind_ok = False
            if not kind_ok:
                _add_issue(
                    issues,
                    OPERATOR_QSA_EVIDENCE,
                    f"{op_path}.auxiliary_evidence.qsa.kv_quant.kind",
                    "qsa.kv_quant.kind is missing or incompatible with QSA layout",
                )
    # Route target/implementation, including closed-allowlist flattened provenance paths.
    for aux_key, target in aux.items():
        if _is_route_target_aux_key(normalize_field_segments(aux_key)):
            if execution_side == "standalone" or target != execution_side:
                _add_issue(
                    issues,
                    OPERATOR_ROUTE_MISMATCH,
                    f"{op_path}.auxiliary_evidence.{aux_key}",
                    "route target must match execution_side for training/rollout",
                )
    readback_implementation = _normalized_aux_value(aux, "operator_readback.implementation")
    if readback_implementation is not None and readback_implementation != "rl_kernel":
        _add_issue(
            issues,
            OPERATOR_ROUTE_MISMATCH,
            f"{op_path}.auxiliary_evidence.operator_readback.implementation",
            "non-rl_kernel integration route is rejected in strict mode",
        )
    # Phase rules.
    if role == "logp":
        if _normalized_aux_value(aux, "logp.fused_lm_head") not in {"true", "false"}:
            _add_issue(
                issues,
                OPERATOR_PHASE_MISMATCH,
                f"{op_path}.auxiliary_evidence.logp.fused_lm_head",
                "logp entry requires logp.fused_lm_head true/false evidence",
            )
    _validate_entry_phase_rules(entry, op_path=op_path, issues=issues)
    _validate_aux_topology_evidence(entry, topology=topology, op_path=op_path, issues=issues)
    _validate_quant_recipe(entry, role=role, qsa_cache=qsa_cache, op_path=op_path, issues=issues)
    _validate_split_policy(entry, role=role, topology=topology, op_path=op_path, issues=issues)
    if entry.split_policy.fallback:
        has_fallback = True
    _validate_catalog_entry(entry, role=role, topology=topology, op_path=op_path, issues=issues)
    return has_fallback


def _entry_phase_cells(
    key: str, entry: Qwen4OperatorEntry, role: str, observed_phases: tuple[str, ...]
) -> set[tuple[int | None, str, str]]:
    scope = ROLE_SCOPES.get(role)
    if scope is None:
        return set()
    parsed = _parse_operator_key(key)
    scope_layers = SCOPE_LAYERS[scope]
    if scope_layers is None:
        if parsed["layer"] is not None:
            layer_cells: set[int | None] = set()
        elif entry.layer_scope == scope:
            layer_cells = {None}
        else:
            layer_cells = set()
    else:
        if parsed["layer"] is not None:
            layer_id = parse_evidence_int(parsed["layer"])
            layer_cells = {layer_id} if layer_id is not None and layer_id in scope_layers else set()
        elif entry.layer_scope == scope:
            layer_cells = set(scope_layers)
        else:
            layer_cells = set()
    allowed = _role_allowed_phases(role)
    if role in PHASE_SUFFIXED_ROLES:
        expected_phases = tuple(phase for phase in observed_phases if phase in allowed)
    else:
        expected_phases = tuple(observed_phases)
    if parsed["phase"] is not None:
        phase_cells = {parsed["phase"]}
    elif entry.phase_scope == "all":
        phase_cells = set(expected_phases)
    else:
        phase_cells = (
            {entry.phase_scope[len("phase:") :]}
            if entry.phase_scope.startswith("phase:")
            else set()
        )
    callsites = _role_callsites(role)
    if parsed["callsite"] is not None:
        callsite_cells = {parsed["callsite"]} if parsed["callsite"] in callsites else set()
    elif entry.callsite_scope == "all":
        callsite_cells = set(callsites)
    else:
        callsite_cells = set()
    return {
        (layer_cell, phase_cell, callsite_cell)
        for layer_cell in layer_cells
        for phase_cell in phase_cells
        for callsite_cell in callsite_cells
    }


def _validate_operators(
    provenance: Qwen4RuntimeProvenance, issues: list[RuntimeProvenanceIssue]
) -> tuple[bool, bool]:
    """Return (coverage_ok, has_fallback)."""
    topology = provenance.topology
    qsa_cache = provenance.qsa_cache
    execution_side = provenance.execution_side
    observed = provenance.observed_phases
    has_fallback = False
    entries_by_role: dict[str, list[tuple[str, Qwen4OperatorEntry]]] = {}
    for key, entry in provenance.operators.items():
        parsed = _parse_operator_key(key)
        role = parsed["role"]
        if role not in ROLE_SCOPES:
            _add_issue(
                issues,
                OPERATOR_ROLE_UNEXPECTED,
                _op_path(key),
                f"unknown operator role {role!r}",
            )
            continue
        if _validate_operator_entry(
            entry,
            key,
            role,
            topology=topology,
            qsa_cache=qsa_cache,
            execution_side=execution_side,
            observed_phases=observed,
            issues=issues,
        ):
            has_fallback = True
        entries_by_role.setdefault(role, []).append((key, entry))
    coverage_ok = True
    # Build coverage counts per role.
    counts: dict[str, dict[tuple[int | None, str, str], int]] = {}
    covered_entries: dict[tuple[str, tuple[int | None, str, str]], list[str]] = {}
    for key, entry in provenance.operators.items():
        role = _parse_operator_key(key)["role"]
        if role not in ROLE_SCOPES:
            coverage_ok = False
            continue
        cells = _entry_phase_cells(key, entry, role, observed)
        for cell in cells:
            role_counts = counts.setdefault(role, {})
            role_counts[cell] = role_counts.get(cell, 0) + 1
            covered_entries.setdefault((role, cell), []).append(key)
    # Logp fused evidence per phase and lm_head conditional.
    logp_entries = entries_by_role.get("logp", [])
    logp_cover: dict[str, list[tuple[str, Qwen4OperatorEntry]]] = {phase: [] for phase in observed}
    for key, entry in logp_entries:
        cells = _entry_phase_cells(key, entry, "logp", observed)
        phases = {cell[1] for cell in cells}
        for phase in phases:
            if phase in logp_cover:
                logp_cover[phase].append((key, entry))
    lm_required: set[str] = set()
    lm_forbidden: set[str] = set()
    for phase in observed:
        covering = logp_cover[phase]
        if not covering:
            if not logp_entries:
                # handled as role missing below
                pass
            else:
                _add_issue(
                    issues,
                    OPERATOR_PHASE_MISMATCH,
                    _op_path("logp"),
                    f"logp entries do not cover phase {phase!r}",
                )
                coverage_ok = False
            continue
        if len(covering) > 1:
            _add_issue(
                issues,
                OPERATOR_ROLE_CONFLICT,
                _op_path("logp"),
                f"overlapping logp entries cover phase {phase!r}",
            )
            coverage_ok = False
            continue
        key, entry = covering[0]
        fused = _normalized_aux_value(entry.auxiliary_evidence, "logp.fused_lm_head")
        if fused == "false":
            lm_required.add(phase)
        elif fused == "true":
            lm_forbidden.add(phase)
        else:
            _add_issue(
                issues,
                OPERATOR_PHASE_MISMATCH,
                f"{_op_path(key)}.auxiliary_evidence.logp.fused_lm_head",
                "logp.fused_lm_head evidence is missing/invalid",
            )
            coverage_ok = False
    # Regular role coverage.
    for role in ALL_ROLES:
        if role == "lm_head":
            continue
        expected_phases = (
            tuple(phase for phase in observed if phase in _role_allowed_phases(role))
            if role in PHASE_SUFFIXED_ROLES
            else tuple(observed)
        )
        if role == "qsa.kv_quant" and not qsa_cache.kv_fp4:
            expected_phases = ()
        if not expected_phases:
            if entries_by_role.get(role):
                _add_issue(
                    issues,
                    OPERATOR_ROLE_UNEXPECTED,
                    _op_path(role),
                    f"role {role!r} is not required for observed phases/cache state",
                )
                coverage_ok = False
            continue
        scope = ROLE_SCOPES[role]
        scope_layers = SCOPE_LAYERS[scope]
        layer_cells: list[int | None] = [None] if scope_layers is None else list(scope_layers)
        callsites = _role_callsites(role)
        expected_cells = {
            (layer_cell, phase, callsite)
            for layer_cell in layer_cells
            for phase in expected_phases
            for callsite in callsites
        }
        role_entries = entries_by_role.get(role, [])
        if not role_entries:
            if role == "qsa.kv_quant":
                _add_issue(
                    issues,
                    OPERATOR_QSA_EVIDENCE,
                    "operators.qsa.kv_quant",
                    "kv_fp4 QSA requires qsa.kv_quant evidence entries",
                )
            else:
                _add_issue(
                    issues,
                    OPERATOR_ROLE_MISSING,
                    _op_path(role),
                    f"required role {role!r} is missing",
                )
            coverage_ok = False
            continue
        role_counts = counts.get(role, {})
        missing_cells = sorted(
            expected_cells - set(role_counts), key=lambda cell: (str(cell[0]), cell[1], cell[2])
        )
        extra_cells = sorted(
            set(role_counts) - expected_cells, key=lambda cell: (str(cell[0]), cell[1], cell[2])
        )
        for cell in missing_cells:
            coverage_ok = False
            code = (
                OPERATOR_PHASE_MISMATCH if role in PHASE_SUFFIXED_ROLES else OPERATOR_LAYER_COVERAGE
            )
            _add_issue(
                issues,
                code,
                _op_path(role),
                f"missing operator coverage cell {cell}",
            )
        for cell in extra_cells:
            coverage_ok = False
            _add_issue(
                issues,
                OPERATOR_LAYER_COVERAGE,
                _op_path(role),
                f"operator entry covers unexpected cell {cell}",
            )
        for cell, count in role_counts.items():
            if count > 1:
                coverage_ok = False
                _add_issue(
                    issues,
                    OPERATOR_ROLE_CONFLICT,
                    _op_path(role),
                    f"overlapping operator entries cover cell {cell}",
                )
    # lm_head conditional coverage.
    lm_counts: dict[tuple[int | None, str, str], int] = counts.get("lm_head", {})
    for phase in observed:
        cell = (None, phase, "default")
        count = lm_counts.get(cell, 0)
        if phase in lm_required:
            if count == 0:
                coverage_ok = False
                _add_issue(
                    issues,
                    OPERATOR_PHASE_MISMATCH,
                    _op_path("lm_head"),
                    f"lm_head is required for phase {phase!r} but missing",
                )
            elif count > 1:
                coverage_ok = False
                _add_issue(
                    issues,
                    OPERATOR_ROLE_CONFLICT,
                    _op_path("lm_head"),
                    f"overlapping lm_head entries cover phase {phase!r}",
                )
        else:
            # Every observed phase outside lm_required (including lm_forbidden)
            # must not carry an lm_head entry.
            if count > 0:
                coverage_ok = False
                _add_issue(
                    issues,
                    OPERATOR_PHASE_MISMATCH,
                    _op_path("lm_head"),
                    f"lm_head is forbidden for phase {phase!r}",
                )
    for cell, count in lm_counts.items():
        if cell[1] not in observed or cell[0] is not None or cell[2] != "default":
            coverage_ok = False
            _add_issue(
                issues,
                OPERATOR_LAYER_COVERAGE,
                _op_path("lm_head"),
                f"lm_head covers unexpected cell {cell}",
            )
        elif count > 1:
            coverage_ok = False
            _add_issue(
                issues,
                OPERATOR_ROLE_CONFLICT,
                _op_path("lm_head"),
                f"overlapping lm_head entries cover cell {cell}",
            )
    if lm_forbidden & {cell[1] for cell in lm_counts}:
        coverage_ok = False
    return coverage_ok, has_fallback


def validate_qwen4_runtime_provenance(
    provenance: Qwen4RuntimeProvenance | Mapping[str, Any],
    *,
    allow_metadata_only: bool = False,
) -> Qwen4ProvenanceVerdict:
    if type(allow_metadata_only) is not bool:
        raise ValueError("allow_metadata_only must be bool")
    if isinstance(provenance, Mapping):
        provenance = Qwen4RuntimeProvenance.from_dict(provenance)
    if not isinstance(provenance, Qwen4RuntimeProvenance):
        raise ValueError("provenance must be Qwen4RuntimeProvenance or mapping")
    issues: list[RuntimeProvenanceIssue] = []
    model = provenance.model
    if (
        model.checkpoint_source not in qwen4_spec.REVISIONS
        or model.checkpoint_revision != qwen4_spec.REVISIONS.get(model.checkpoint_source)
        or model.config_sha256 != qwen4_spec.CONFIG_SHA256
        or model.tokenizer_sha256 != qwen4_spec.TOKENIZER_SHA256
    ):
        _add_issue(
            issues,
            MODEL_IDENTITY_UNPINNED,
            "model.checkpoint_revision",
            "model identity is not pinned to official source/revision/config/tokenizer hashes",
        )
    weight = model.weight_sha256
    if len(set(weight)) == 1 or weight == "0" * 64:
        _add_issue(
            issues,
            MODEL_IDENTITY_UNPINNED,
            "model.weight_sha256",
            "placeholder weight_sha256 is not accepted",
        )
    evidence = model.weight_hash_evidence
    if (
        not isinstance(evidence, str)
        or re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.:/-]*", evidence) is None
        or placeholder_tokens_in(evidence)
        or is_placeholder_or_reference(evidence)
    ):
        _add_issue(
            issues,
            MODEL_IDENTITY_UNPINNED,
            "model.weight_hash_evidence",
            "weight_hash_evidence must be a source token without placeholder/reference tokens",
        )
    _validate_topology(provenance.topology, issues)
    _validate_gdn_cache(provenance.gdn_cache, provenance.topology, issues)
    _validate_qsa_cache(provenance.qsa_cache, provenance.topology, issues)
    _validate_ple_cache(provenance.ple_cache, provenance.topology, issues)
    coverage_ok, has_fallback = _validate_operators(provenance, issues)
    if allow_metadata_only:
        # Test-only flag: suppress metadata liveness issues for oversized/synthetic
        # fixtures after all other strict rules have been evaluated.
        issues = [issue for issue in issues if issue.code != TENSOR_OBSERVATION_UNVERIFIED]
    # Deduplicate exact issue triples, then canonically sort.
    unique_issues = sorted(set(issues), key=lambda issue: issue.sort_key())
    caches_complete = bool(
        provenance.gdn_cache.complete
        and provenance.qsa_cache.complete
        and provenance.ple_cache.complete
    )
    complete = bool(caches_complete and coverage_ok)
    fallback_free = bool(coverage_ok and not has_fallback)
    passed = not unique_issues
    return Qwen4ProvenanceVerdict(
        passed=passed,
        complete=complete,
        fallback_free=fallback_free,
        issues=tuple(unique_issues),
    )


def assert_qwen4_runtime_provenance(
    provenance: Qwen4RuntimeProvenance | Mapping[str, Any],
    *,
    allow_metadata_only: bool = False,
) -> Qwen4ProvenanceVerdict:
    verdict = validate_qwen4_runtime_provenance(provenance, allow_metadata_only=allow_metadata_only)
    if not (verdict.passed and verdict.complete and verdict.fallback_free):
        summary = "; ".join(
            f"{issue.code}@{issue.path}: {issue.message}" for issue in verdict.issues
        )
        raise AssertionError(
            "QW4-39 runtime provenance strict validation failed: "
            f"passed={verdict.passed} complete={verdict.complete} "
            f"fallback_free={verdict.fallback_free}; {summary}"
        )
    return verdict
