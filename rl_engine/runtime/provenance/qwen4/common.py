# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""
Common constants, issue codes, role/catalog metadata, and shared helpers for Qwen4 runtime
provenance.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from types import MappingProxyType
from typing import Any

from rl_engine.contracts.operators.gdn import GDNContract
from rl_engine.contracts.operators.qsa_block_select import (
    QSABlockSelectContract,
    qwen4_qsa_block_select_contract,
)
from rl_engine.models.qwen4 import spec as qwen4_spec
from rl_engine.models.qwen4.ple import PleHashLayout
from rl_engine.runtime.provenance.readback import (
    PLATFORMS,
    RuntimeProvenanceIssue,
    has_malformed_field_segments,
    is_reference_like,
    iter_normalized_mapping_entries,
    normalize_accumulator_dtype,
    normalize_field_segments,
    parse_evidence_int,
    placeholder_tokens_in,
    strip_aux_source_prefix,
)

QWEN4_RUNTIME_PROVENANCE_SCHEMA = "rlkernel.qwen4.runtime_provenance.v1"

QWEN4_KV_FP4_RECIPE_ID = "e4m3-per16/qwen4-qsa-nvfp4-v1"

QWEN4_OPERATOR_PROVENANCE_SCHEMA = "rlkernel.qwen4.operator_provenance.v1"

MODEL_IDENTITY_UNPINNED = "MODEL_IDENTITY_UNPINNED"

PROFILE_UNSUPPORTED_V1 = "PROFILE_UNSUPPORTED_V1"

TOPOLOGY_TRANSPORT = "TOPOLOGY_TRANSPORT"

TOPOLOGY_MEMBERSHIP = "TOPOLOGY_MEMBERSHIP"

TOPOLOGY_SP_LAYOUT = "TOPOLOGY_SP_LAYOUT"

TENSOR_OBSERVATION_UNVERIFIED = "TENSOR_OBSERVATION_UNVERIFIED"

GDN_CACHE_INCOMPLETE = "GDN_CACHE_INCOMPLETE"

QSA_CACHE_INCOMPLETE = "QSA_CACHE_INCOMPLETE"

PLE_CACHE_INCOMPLETE = "PLE_CACHE_INCOMPLETE"

PLE_NOT_FROZEN = "PLE_NOT_FROZEN"

PLE_PLACEMENT_MISMATCH = "PLE_PLACEMENT_MISMATCH"

PLE_SHARD_MISMATCH = "PLE_SHARD_MISMATCH"

OPERATOR_ROLE_MISSING = "OPERATOR_ROLE_MISSING"

OPERATOR_ROLE_UNEXPECTED = "OPERATOR_ROLE_UNEXPECTED"

OPERATOR_ROLE_CONFLICT = "OPERATOR_ROLE_CONFLICT"

OPERATOR_PHASE_MISMATCH = "OPERATOR_PHASE_MISMATCH"

OPERATOR_LAYER_SCOPE = "OPERATOR_LAYER_SCOPE"

OPERATOR_LAYER_COVERAGE = "OPERATOR_LAYER_COVERAGE"

OPERATOR_DOMAIN_MISMATCH = "OPERATOR_DOMAIN_MISMATCH"

OPERATOR_QSA_EVIDENCE = "OPERATOR_QSA_EVIDENCE"

OPERATOR_FALLBACK = "OPERATOR_FALLBACK"

OPERATOR_NOT_PRODUCTION_READY = "OPERATOR_NOT_PRODUCTION_READY"

OPERATOR_REFERENCE_ONLY = "OPERATOR_REFERENCE_ONLY"

OPERATOR_PLACEHOLDER = "OPERATOR_PLACEHOLDER"

OPERATOR_POLICY_INVALID = "OPERATOR_POLICY_INVALID"

OPERATOR_POLICY_MISMATCH = "OPERATOR_POLICY_MISMATCH"

OPERATOR_PLATFORM_MISMATCH = "OPERATOR_PLATFORM_MISMATCH"

OPERATOR_ROUTE_MISMATCH = "OPERATOR_ROUTE_MISMATCH"

OPERATOR_ACCUMULATOR_DTYPE = "OPERATOR_ACCUMULATOR_DTYPE"

OPERATOR_SPLIT_KIND_MISMATCH = "OPERATOR_SPLIT_KIND_MISMATCH"

OPERATOR_SPLIT_AUTO = "OPERATOR_SPLIT_AUTO"

OPERATOR_SPLIT_REQUESTED_MISSING = "OPERATOR_SPLIT_REQUESTED_MISSING"

OPERATOR_SPLIT_MISMATCH = "OPERATOR_SPLIT_MISMATCH"

OPERATOR_SPLIT_BOUNDARIES = "OPERATOR_SPLIT_BOUNDARIES"

OPERATOR_SPLIT_DOWNCAST = "OPERATOR_SPLIT_DOWNCAST"

OPERATOR_QUANT_RECIPE_MISMATCH = "OPERATOR_QUANT_RECIPE_MISMATCH"

OPERATOR_QUANT_RECIPE_UNKNOWN = "OPERATOR_QUANT_RECIPE_UNKNOWN"

HEAD_SHARDING_MISMATCH = "HEAD_SHARDING_MISMATCH"

CACHE_DEVICE_MISMATCH = "CACHE_DEVICE_MISMATCH"

CACHE_OCCUPANCY_MISSING = "CACHE_OCCUPANCY_MISSING"

OFFICIAL_PHASES = ("prefill", "chunked_prefill", "decode")

EXECUTION_SIDES = ("training", "rollout", "standalone")

GDN_KEY_HEADS = int(qwen4_spec.OFFICIAL_FINGERPRINT["linear_num_key_heads"])

GDN_VALUE_HEADS = int(qwen4_spec.OFFICIAL_FINGERPRINT["linear_num_value_heads"])

GDN_KEY_DIM = int(qwen4_spec.OFFICIAL_FINGERPRINT["linear_key_head_dim"])

GDN_VALUE_DIM = int(qwen4_spec.OFFICIAL_FINGERPRINT["linear_value_head_dim"])

GDN_CONV_HISTORY = int(qwen4_spec.OFFICIAL_FINGERPRINT["linear_conv_kernel_dim"]) - 1

GDN_CONV_WIDTH = 2 * GDN_KEY_HEADS * GDN_KEY_DIM + GDN_VALUE_HEADS * GDN_VALUE_DIM

_GDN_CONTRACT = GDNContract(
    num_k_heads=GDN_KEY_HEADS,
    num_v_heads=GDN_VALUE_HEADS,
    key_dim=GDN_KEY_DIM,
    value_dim=GDN_VALUE_DIM,
    scale=1.0,
)

_QSA_CONTRACT: QSABlockSelectContract = qwen4_qsa_block_select_contract(
    qwen4_spec.OFFICIAL_FINGERPRINT
)

QSA_COMPRESS_RATIO = int(_QSA_CONTRACT.compress_ratio)

QSA_BLOCK_TOPK = int(_QSA_CONTRACT.block_topk)

QSA_SELECTION_WIDTH = int(_QSA_CONTRACT.selection_width)

QSA_QUERY_HEADS = int(qwen4_spec.OFFICIAL_FINGERPRINT["num_attention_heads"])

QSA_KV_HEADS = int(qwen4_spec.OFFICIAL_FINGERPRINT["num_key_value_heads"])

QSA_HEAD_DIM = int(qwen4_spec.OFFICIAL_FINGERPRINT["head_dim"])

QSA_INDEXER_QUERY_HEADS = int(qwen4_spec.OFFICIAL_FINGERPRINT["indexer_n_heads"])

QSA_INDEXER_KV_HEADS = int(qwen4_spec.OFFICIAL_FINGERPRINT["indexer_kv_heads"])

QSA_INDEXER_HEAD_DIM = int(qwen4_spec.OFFICIAL_FINGERPRINT["indexer_head_dim"])

# NVFP4 one-head row layout derived from the pinned head dim and scale group size:
# QSA_HEAD_DIM // 2 packed bytes plus QSA_HEAD_DIM // NVFP4_SCALE_GROUP_SIZE e4m3
# scale bytes (see NVFP4_PACKED_BYTES / NVFP4_SCALE_BYTES below).
NVFP4_SCALE_GROUP_SIZE = int(qwen4_spec.TEXT_SEMANTICS["kv_scale_group_size"])

NVFP4_PACKED_BYTES = QSA_HEAD_DIM // 2

NVFP4_SCALE_BYTES = QSA_HEAD_DIM // NVFP4_SCALE_GROUP_SIZE

NVFP4_ROW_BYTES = NVFP4_PACKED_BYTES + NVFP4_SCALE_BYTES

GDN_LAYER_IDS: tuple[int, ...] = tuple(
    index for index, kind in enumerate(qwen4_spec.LAYER_TYPES) if kind == "linear_attention"
)

QSA_LAYER_IDS: tuple[int, ...] = tuple(
    index for index, kind in enumerate(qwen4_spec.LAYER_TYPES) if kind == "full_attention"
)

ALL_LAYER_IDS: tuple[int, ...] = tuple(range(len(qwen4_spec.LAYER_TYPES)))

OFFICIAL_GDN_IDS = frozenset(GDN_LAYER_IDS)

OFFICIAL_QSA_IDS = frozenset(QSA_LAYER_IDS)

PLE_LAYER_ID = int(qwen4_spec.OFFICIAL_FINGERPRINT["ple_layer_ids"][0])

# Zero-based index among the pinned PLE layers (the spec pins a single PLE layer).
PLE_LAYER_INDEX = 0

PLE_EMBED_DIM = int(qwen4_spec.OFFICIAL_FINGERPRINT["ple_embed_dim"])

# Bigram + trigram head groups (`ngram_size=3` orders) times heads per n-gram.
PLE_HEAD_COUNT = (int(qwen4_spec.OFFICIAL_FINGERPRINT["ngram_size"]) - 1) * int(
    qwen4_spec.OFFICIAL_FINGERPRINT["heads_per_ngram"]
)

PLE_ROW_DIM = PLE_EMBED_DIM // PLE_HEAD_COUNT

PLE_CONV_HISTORY = int(qwen4_spec.OFFICIAL_FINGERPRINT["ple_conv_kernel_size"]) - 1

PLE_SHARD_COUNT = int(qwen4_spec.OFFICIAL_FINGERPRINT["split_ngram_parts"])


@lru_cache(maxsize=4)
def _ple_hash_layout_cached(layer_id: int, ple_layer_index: int) -> PleHashLayout:
    if layer_id != PLE_LAYER_ID or ple_layer_index != PLE_LAYER_INDEX:
        raise ValueError("unsupported Qwen4 PLE layer geometry")
    return PleHashLayout.from_config(
        vocab_size=int(qwen4_spec.OFFICIAL_FINGERPRINT["vocab_size"]),
        eos_token_id=int(qwen4_spec.OFFICIAL_FINGERPRINT["eos_token_id"]),
        ngram_vocab_size_base=int(qwen4_spec.OFFICIAL_FINGERPRINT["ngram_vocab_size_base"]),
        ple_layer_index=ple_layer_index,
    )


@lru_cache(maxsize=1)
def ple_table_geometry() -> dict[str, int]:
    layout = _ple_hash_layout_cached(PLE_LAYER_ID, PLE_LAYER_INDEX)
    primes = [int(value) for value in layout.primes.tolist()]
    head_count = len(primes)
    if head_count != PLE_HEAD_COUNT:
        raise ValueError("unexpected Qwen4 PLE head count")
    logical_rows = sum(primes)
    rounded_logical_rows = ((logical_rows + 511) // 512) * 512
    local_rows = rounded_logical_rows // PLE_SHARD_COUNT
    stride_rows = 1_250_304
    physical_rows = local_rows * PLE_SHARD_COUNT
    if rounded_logical_rows != 160_003_584 or local_rows != 1_250_028:
        raise ValueError("Qwen4 PLE geometry constants diverged from the pinned model")
    return {
        "head_count": head_count,
        "row_dim": PLE_ROW_DIM,
        "logical_rows": logical_rows,
        "rounded_logical_rows": rounded_logical_rows,
        "shard_count": PLE_SHARD_COUNT,
        "rows_per_shard": local_rows,
        "stride_rows": stride_rows,
        "physical_logical_rows": physical_rows,
        "strided_physical_rows": stride_rows * PLE_SHARD_COUNT,
    }


ROLE_SCOPES: dict[str, str] = {
    "gdn.conv.prefill": "gdn_layers",
    "gdn.gates_norm.prefill": "gdn_layers",
    "gdn.recurrent.prefill": "gdn_layers",
    "gdn.conv.decode": "gdn_layers",
    "gdn.gates_norm.decode": "gdn_layers",
    "gdn.recurrent.decode": "gdn_layers",
    "qsa.indexer.prefill": "qsa_layers",
    "qsa.block_select.prefill": "qsa_layers",
    "qsa.attention.prefill": "qsa_layers",
    "qsa.indexer.decode": "qsa_layers",
    "qsa.block_select.decode": "qsa_layers",
    "qsa.attention.decode": "qsa_layers",
    "qsa.kv_quant": "qsa_layers",
    "qsa.qk_norm": "qsa_layers",
    "qsa.mrope": "qsa_layers",
    "ple.hash": "ple_layers",
    "ple.lookup": "ple_layers",
    "ple.gate_conv": "ple_layers",
    "hc.combine_norm": "all_layers",
    "hc.lowrank_mix": "all_layers",
    "moe.router": "all_layers",
    "moe.experts": "all_layers",
    "moe.shared_expert": "all_layers",
    "moe.combine": "all_layers",
    "gemm": "all_layers",
    "embedding": "embedding",
    "hc.reduce": "output",
    "final_norm": "output",
    "logp": "output",
    "lm_head": "output",
}

ALL_ROLES = tuple(ROLE_SCOPES)

PHASE_SUFFIXED_ROLES = frozenset(
    role for role in ALL_ROLES if role.endswith(".prefill") or role.endswith(".decode")
)

SCOPE_LAYERS: dict[str, tuple[int, ...] | None] = {
    "gdn_layers": GDN_LAYER_IDS,
    "qsa_layers": QSA_LAYER_IDS,
    "ple_layers": (PLE_LAYER_ID,),
    "all_layers": ALL_LAYER_IDS,
    "embedding": None,
    "output": None,
}

CALLSITE_CATALOG: dict[str, tuple[str, ...]] = {
    "hc.combine_norm": ("attention", "moe"),
    "hc.lowrank_mix": ("attention", "moe"),
}


def _role_callsites(role: str) -> tuple[str, ...]:
    return CALLSITE_CATALOG.get(role, ("default",))


def _role_allowed_phases(role: str) -> tuple[str, ...]:
    if role.endswith(".prefill"):
        return ("prefill", "chunked_prefill")
    if role.endswith(".decode"):
        return ("decode",)
    if role == "qsa.kv_quant" or role in {
        "qsa.qk_norm",
        "qsa.mrope",
    }:
        return OFFICIAL_PHASES
    return OFFICIAL_PHASES


NULL_ACCUMULATOR_ROLES = frozenset(
    {
        "ple.hash",
        "ple.lookup",
        "qsa.block_select.prefill",
        "qsa.block_select.decode",
        "qsa.mrope",
        "embedding",
    }
)

SPLIT_CAPABLE_ROLES = frozenset(
    {
        "qsa.attention.prefill",
        "qsa.attention.decode",
        "gemm",
        "moe.router",
        "moe.experts",
        "moe.shared_expert",
        "moe.combine",
        "ple.gate_conv",
        "hc.lowrank_mix",
        "qsa.indexer.prefill",
        "qsa.indexer.decode",
        "logp",
        "lm_head",
    }
)


def _allowed_split_kinds(role: str) -> frozenset[str]:
    if role in {"qsa.attention.prefill", "qsa.attention.decode"}:
        return frozenset({"none", "kv_tokens"})
    if role in {
        "gemm",
        "moe.router",
        "moe.experts",
        "moe.shared_expert",
        "moe.combine",
        "ple.gate_conv",
        "hc.lowrank_mix",
        "qsa.indexer.prefill",
        "qsa.indexer.decode",
    }:
        return frozenset({"none", "reduction_k"})
    if role == "logp":
        return frozenset({"none", "vocab_shards"})
    if role == "lm_head":
        return frozenset({"none", "reduction_k", "vocab_shards"})
    return frozenset({"none"})


OPERATOR_KEY_RE = re.compile(
    r"^(?P<role>[a-z0-9_]+(?:\.[a-z0-9_]+)*)"
    r"(?:@layer=(?P<layer>[0-9]+))?"
    r"(?:@phase=(?P<phase>prefill|chunked_prefill|decode))?"
    r"(?P<callsite>@callsite=[a-z0-9_]+)?$"
)


def _parse_operator_key(key: str) -> dict[str, str | None]:
    if not isinstance(key, str):
        raise ValueError("operator key must be a string")
    match = OPERATOR_KEY_RE.fullmatch(key)
    if match is None:
        raise ValueError(f"invalid operator key grammar: {key!r}")
    role = match.group("role")
    layer = match.group("layer")
    phase = match.group("phase")
    callsite_part = match.group("callsite") or ""
    callsite = callsite_part[len("@callsite=") :] if callsite_part else None
    if "@" in role:
        raise ValueError(f"invalid operator key grammar: {key!r}")
    return {"role": role, "layer": layer, "phase": phase, "callsite": callsite}


def _derive_operator_key(role: str, layer_scope: str, phase_scope: str, callsite_scope: str) -> str:
    key = role
    if layer_scope.startswith("layer:"):
        key += f"@layer={layer_scope.split(':', 1)[1]}"
    if phase_scope.startswith("phase:"):
        key += f"@phase={phase_scope.split(':', 1)[1]}"
    if callsite_scope.startswith("callsite:"):
        key += f"@callsite={callsite_scope.split(':', 1)[1]}"
    return key


def _layer_scope_valid(role: str, layer_scope: str) -> bool:
    if not isinstance(layer_scope, str):
        return False
    scope = ROLE_SCOPES.get(role)
    if scope is None:
        return False
    ids = SCOPE_LAYERS[scope]
    if layer_scope == scope:
        return True
    if ids is None:
        return False
    if layer_scope.startswith("layer:") and layer_scope[6:].isdigit():
        layer = parse_evidence_int(layer_scope[6:])
        return layer is not None and layer in ids
    return False


def _phase_scope_valid(role: str, phase_scope: str) -> bool:
    if not isinstance(phase_scope, str):
        return False
    allowed = _role_allowed_phases(role)
    if phase_scope == "all":
        return True
    if phase_scope.startswith("phase:"):
        value = phase_scope[len("phase:") :]
        return value in allowed
    return False


def _callsite_scope_valid(role: str, callsite_scope: str) -> bool:
    if not isinstance(callsite_scope, str):
        return False
    callsites = _role_callsites(role)
    if callsite_scope == "all":
        return True
    if role not in CALLSITE_CATALOG:
        return False
    if callsite_scope.startswith("callsite:"):
        return callsite_scope[len("callsite:") :] in callsites
    return False


@dataclass(frozen=True)
class QualifiedOperatorIdentity:
    actual_backend: str
    kernel_id: str
    schedule_id: str
    platforms: frozenset[str]
    required_aux: Mapping[str, str]
    production_ready: bool
    reference_only: bool
    accumulator_dtype: str | None

    def __post_init__(self) -> None:
        platforms = frozenset(self.platforms)
        if not platforms or not platforms <= set(PLATFORMS):
            raise ValueError(
                "QualifiedOperatorIdentity.platforms must be a non-empty cuda/rocm subset"
            )
        acc = normalize_accumulator_dtype(self.accumulator_dtype)
        object.__setattr__(self, "platforms", platforms)
        object.__setattr__(self, "required_aux", MappingProxyType(dict(self.required_aux)))
        object.__setattr__(self, "accumulator_dtype", acc)
        if not isinstance(self.production_ready, bool) or not isinstance(self.reference_only, bool):
            raise ValueError("QualifiedOperatorIdentity flags must be bool")


@dataclass(frozen=True)
class ATenProviderIdentity:
    actual_backend: str
    kernel_id: str
    schedule_id: str
    platform: str
    required_aux: Mapping[str, str]
    production_ready: bool
    reference_only: bool
    accumulator_dtype: str | None

    def __post_init__(self) -> None:
        object.__setattr__(self, "required_aux", MappingProxyType(dict(self.required_aux)))


def _build_aten_provider_policy() -> dict[str, tuple[ATenProviderIdentity, ...]]:
    return {
        "ple.hash": (
            ATenProviderIdentity(
                actual_backend="aten.ple_hash.cuda",
                kernel_id="aten.ple_hash.v1",
                schedule_id="aten.direct_call.v1",
                platform="cuda",
                required_aux={},
                production_ready=True,
                reference_only=False,
                accumulator_dtype=None,
            ),
            ATenProviderIdentity(
                actual_backend="aten.ple_hash.rocm",
                kernel_id="aten.ple_hash.v1",
                schedule_id="aten.direct_call.v1",
                platform="rocm",
                required_aux={},
                production_ready=True,
                reference_only=False,
                accumulator_dtype=None,
            ),
        )
    }


ATEN_PROVIDER_POLICY: Mapping[str, tuple[ATenProviderIdentity, ...]] = _build_aten_provider_policy()


def _qualified_from_aten(identity: ATenProviderIdentity) -> QualifiedOperatorIdentity:
    return QualifiedOperatorIdentity(
        actual_backend=identity.actual_backend,
        kernel_id=identity.kernel_id,
        schedule_id=identity.schedule_id,
        platforms=frozenset({identity.platform}),
        required_aux=identity.required_aux,
        production_ready=identity.production_ready,
        reference_only=identity.reference_only,
        accumulator_dtype=identity.accumulator_dtype,
    )


def _base_qualified_catalog() -> dict[str, tuple[QualifiedOperatorIdentity, ...]]:
    catalog: dict[str, tuple[QualifiedOperatorIdentity, ...]] = {role: () for role in ALL_ROLES}
    for role, identities in ATEN_PROVIDER_POLICY.items():
        catalog[role] = tuple(_qualified_from_aten(item) for item in identities)
    return catalog


QWEN4_QUALIFIED_OPERATOR_IDS: Mapping[str, tuple[QualifiedOperatorIdentity, ...]] = (
    _base_qualified_catalog()
)

QWEN4_QUALIFIED_SPLIT_PLAN_BACKENDS: Mapping[str, tuple[str, ...]] = {
    "cuda": (),
    "rocm": (),
}

_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")


def _require_str(value: Any, name: str, *, non_empty: bool = False) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{name} must be a string")
    if non_empty and not value:
        raise ValueError(f"{name} must be non-empty")
    return value


def _require_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an int")
    return value


def _require_mapping(value: Any, name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{name} must be a mapping, got {type(value).__name__}")
    for key in value:
        if not isinstance(key, str):
            raise ValueError(f"{name} keys must be str, got {type(key).__name__}")
    return value


def _add_issue(issues: list[RuntimeProvenanceIssue], code: str, path: str, message: str) -> None:
    issues.append(RuntimeProvenanceIssue(code, path, message))


def _op_path(key: str, field: str | None = None) -> str:
    base = f'operators["{key}"]'
    return base if field is None else f"{base}.{field}"


def _norm_transport(value: str) -> str:
    text = value.strip().lower()
    if ":" in text:
        text = text.split(":", 1)[0]
    return text


def _key_tokens(key: str) -> list[str]:
    return [token for token in re.split(r"[^a-z0-9]+", key.lower()) if token]


def _core_actual_backends_entries(value: Any) -> tuple[str, ...]:
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except (TypeError, ValueError):
            return ()
    if not isinstance(value, (list, tuple)):
        return ()
    if any(not isinstance(item, str) or not item.strip() for item in value):
        return ()
    return tuple(value)


def _core_actual_backends_problems(value: Any) -> list[tuple[str, str]]:
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except (TypeError, ValueError):
            return [
                (
                    OPERATOR_POLICY_INVALID,
                    "core_actual_backends must be a JSON list of strings",
                )
            ]
    if not isinstance(value, (list, tuple)):
        return [(OPERATOR_POLICY_INVALID, "core_actual_backends must be a list of strings")]
    if any(not isinstance(item, str) or not item.strip() for item in value):
        return [
            (
                OPERATOR_POLICY_INVALID,
                "core_actual_backends entries must be non-empty strings",
            )
        ]
    problems: list[tuple[str, str]] = []
    if len(set(value)) > 1:
        problems.append((OPERATOR_POLICY_MISMATCH, "conflicting core_actual_backends evidence"))
    for item in value:
        if is_reference_like(item):
            problems.append(
                (OPERATOR_REFERENCE_ONLY, "core_actual_backends contains reference identity")
            )
        elif placeholder_tokens_in(item):
            problems.append(
                (OPERATOR_PLACEHOLDER, "core_actual_backends contains placeholder token")
            )
    return problems


_OPAQUE_PROVENANCE_SEGMENTS = frozenset({"semantic_instance", "deterministic_projection"})


def _normalized_aux_matches(aux: Mapping[str, str], normalized_key: str) -> list[tuple[str, str]]:
    target = normalize_field_segments(normalized_key)
    return [
        (key, aux[key])
        for key in sorted(aux)
        if not has_malformed_field_segments(key) and normalize_field_segments(key) == target
    ]


def _normalized_aux_value(aux: Mapping[str, str], normalized_key: str) -> str | None:
    matches = _normalized_aux_matches(aux, normalized_key)
    return matches[0][1] if matches else None


def _has_normalized_aux_key(aux: Mapping[str, str], normalized_key: str) -> bool:
    return bool(_normalized_aux_matches(aux, normalized_key))


_AUX_KERNEL_EVIDENCE_FIELDS = frozenset({"strict_core_id", "core_id", "kernel_id"})

_AUX_SCHEDULE_EVIDENCE_FIELDS = frozenset({"strict_schedule", "schedule_id"})

_AUX_SCOPED_ACCUMULATOR_EVIDENCE_FIELDS = frozenset(
    {"accumulator_dtype", "acc_dtype", "accum_dtype"}
)

_AUX_REQUESTED_BACKEND_EVIDENCE_FIELDS = frozenset({"requested_backend"})


def _source_path_values(
    provenance: Mapping[str, Any],
    allowed_paths: set[tuple[str, ...]],
    *,
    label: str,
) -> dict[tuple[str, ...], list[Any]]:
    """Collect values at normalized dotted source paths, rejecting malformed suffixes."""
    found: dict[tuple[str, ...], list[Any]] = {path: [] for path in allowed_paths}
    for path, raw in iter_normalized_mapping_entries(provenance):
        if has_malformed_field_segments(".".join(path)):
            raise ValueError(f"malformed dotted {label} source path at {'.'.join(path)}")
        if path in found:
            if raw is not None:
                found[path].append(raw)
            continue
        for allowed in allowed_paths:
            if len(path) > len(allowed) and path[: len(allowed)] == allowed:
                raise ValueError(f"malformed dotted {label} source path at {'.'.join(path)}")
    return found


def _source_single_value(
    provenance: Mapping[str, Any],
    paths: set[tuple[str, ...]],
    *,
    label: str,
) -> Any:
    found = _source_path_values(provenance, paths, label=label)
    values = [value for path_values in found.values() for value in path_values]
    if not values:
        return None
    if len(values) > 1 and any(value != values[0] for value in values[1:]):
        raise ValueError(f"conflicting {label} fields in source provenance")
    return values[0]


_SOURCE_FIELD_SCOPES: tuple[tuple[str, ...], ...] = (
    (),
    ("execution",),
    ("execution", "operator"),
    ("execution", "sequences", "operator"),
    ("contract", "reduction"),
    ("execution", "contract", "reduction"),
)

_REQUESTED_BACKEND_SCOPES: tuple[tuple[str, ...], ...] = (
    (),
    ("execution",),
    ("execution", "operator"),
)


def _normalize_sequence_indices(path: tuple[str, ...]) -> tuple[str, ...]:
    normalized: list[str] = []
    previous: str | None = None
    for part in path:
        if previous == "sequences" and part.isdigit():
            continue
        normalized.append(part)
        previous = part
    return tuple(normalized)


def _source_path_is_recognized(
    path: tuple[str, ...], tail: str, scopes: Sequence[tuple[str, ...]]
) -> bool:
    normalized_path = _normalize_sequence_indices(path)
    if any(normalized_path == (*scope, tail) for scope in scopes):
        return True
    if any(part in _OPAQUE_PROVENANCE_SEGMENTS for part in path[:-1]):
        return True
    # depth >= 3 mappings are hashed during flattening; adapters must still
    # cross-check them before hashing.
    return len(path) > 3


def _strip_aux_source_prefix(segments: tuple[str, ...]) -> tuple[str, ...]:
    return strip_aux_source_prefix(segments)


_PHASE_MODE_ANCESTORS = frozenset({(), ("execution",), ("execution", "operator")})

_PHASE_ATTESTATION_MARKER_KEYS = frozenset(
    {
        "attention_phase",
        "attention_mode",
        "mode",
        "prefill_request_count",
        "decode_request_count",
        "chunked_prefill_attested",
        "captured_attention_phases",
        "framework_layout",
    }
)
