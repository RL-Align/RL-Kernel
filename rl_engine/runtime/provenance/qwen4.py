# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Qwen4 runtime provenance schema, fail-closed validator, and adapters."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from enum import Enum
from functools import lru_cache
from types import MappingProxyType
from typing import Any

from rl_engine.contracts.operators.gdn import GDNContract
from rl_engine.contracts.operators.qsa_block_select import (
    QSABlockSelectContract,
    qwen4_qsa_block_select_contract,
)
from rl_engine.contracts.profiles.precision.qwen4 import AXES as QW4_05_AXES
from rl_engine.models.qwen4 import spec as qwen4_spec
from rl_engine.models.qwen4.ple import PleHashLayout
from rl_engine.runtime.provenance.readback import (
    DOWNCAST_POINTS,
    GEMM_ROLES,
    MAX_EVIDENCE_INT_DIGITS,
    PLATFORMS,
    SPLIT_MODES,
    STANDARD_ATTENTION_IDS,
    STANDARD_ATTENTION_PREFIXES,
    STANDARD_INTERFACES,
    STANDARD_LAYOUTS,
    TOPOLOGY_AXES,
    HeadShardingReadback,
    RuntimeProvenanceIssue,
    RuntimeTopologyReadback,
    SpLayoutReadback,
    SplitPolicyReadback,
    TensorObservation,
    TopologyAxisReadback,
    canonical_json,
    canonical_sp_layout_sha256,
    collect_dotted_path_evidence,
    extract_actual_backend,
    flatten_provenance,
    flatten_scalar_text,
    has_malformed_field_segments,
    has_reference_token,
    iter_normalized_mapping_entries,
    is_operator_id,
    is_placeholder_or_reference,
    is_reference_like,
    is_selector_dependent_aux_key,
    is_valid_namespaced_recipe_id,
    normalize_accumulator_dtype,
    normalize_field_key,
    normalize_field_segments,
    parse_evidence_int,
    placeholder_tokens_in,
    platform_token_mismatch,
    register_scalar_backend_alias,
    scan_fallback,
    validate_scalar_backend_aliases,
    sha256_hex,
    validate_kv_recipe_id,
)

QWEN4_RUNTIME_PROVENANCE_SCHEMA = "rlkernel.qwen4.runtime_provenance.v1"
_PROVENANCE_HASH_UNSET = object()
QWEN4_KV_FP4_RECIPE_ID = "e4m3-per16/qwen4-qsa-nvfp4-v1"
QWEN4_OPERATOR_PROVENANCE_SCHEMA = "rlkernel.qwen4.operator_provenance.v1"

# ---------------------------------------------------------------------------
# Stable issue codes
# ---------------------------------------------------------------------------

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

# ---------------------------------------------------------------------------
# Model geometry reuse
# ---------------------------------------------------------------------------

GDN_KEY_HEADS = 16
GDN_VALUE_HEADS = 32
GDN_KEY_DIM = 128
GDN_VALUE_DIM = 128
GDN_CONV_HISTORY = 3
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

QSA_QUERY_HEADS = 16
QSA_KV_HEADS = 2
QSA_HEAD_DIM = 256
QSA_INDEXER_QUERY_HEADS = 4
QSA_INDEXER_KV_HEADS = 1
QSA_INDEXER_HEAD_DIM = 128
NVFP4_ROW_BYTES = 144

GDN_LAYER_IDS: tuple[int, ...] = tuple(
    index for index, kind in enumerate(qwen4_spec.LAYER_TYPES) if kind == "linear_attention"
)
QSA_LAYER_IDS: tuple[int, ...] = tuple(
    index for index, kind in enumerate(qwen4_spec.LAYER_TYPES) if kind == "full_attention"
)
ALL_LAYER_IDS: tuple[int, ...] = tuple(range(len(qwen4_spec.LAYER_TYPES)))
OFFICIAL_GDN_IDS = frozenset(GDN_LAYER_IDS)
OFFICIAL_QSA_IDS = frozenset(QSA_LAYER_IDS)
PLE_LAYER_ID = 2
PLE_LAYER_INDEX = 0
PLE_EMBED_DIM = 2048
PLE_HEAD_COUNT = 16
PLE_ROW_DIM = PLE_EMBED_DIM // PLE_HEAD_COUNT
PLE_CONV_HISTORY = int(qwen4_spec.OFFICIAL_FINGERPRINT["ple_conv_kernel_size"]) - 1
PLE_SHARD_COUNT = 128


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


# ---------------------------------------------------------------------------
# Roles, phases, callsites
# ---------------------------------------------------------------------------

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


# ---------------------------------------------------------------------------
# Qualified identity catalogs
# ---------------------------------------------------------------------------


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

# ---------------------------------------------------------------------------
# Model identity and cache observations
# ---------------------------------------------------------------------------

_IDENTITY_KEYS = (
    "checkpoint_source",
    "checkpoint_revision",
    "config_sha256",
    "tokenizer_sha256",
    "weight_sha256",
    "weight_hash_evidence",
)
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


@dataclass(frozen=True)
class Qwen4ModelIdentityReadback:
    checkpoint_source: str
    checkpoint_revision: str
    config_sha256: str
    tokenizer_sha256: str
    weight_sha256: str
    weight_hash_evidence: str

    def __post_init__(self) -> None:
        for name in ("checkpoint_source", "checkpoint_revision", "weight_hash_evidence"):
            _require_str(getattr(self, name), name)
        for name in ("config_sha256", "tokenizer_sha256", "weight_sha256"):
            value = getattr(self, name)
            if not isinstance(value, str) or _HEX64_RE.fullmatch(value) is None:
                raise ValueError(f"{name} must be 64 lowercase hex characters")

    @classmethod
    def from_metadata(
        cls,
        source: str,
        revision: str,
        config_bytes: bytes,
        tokenizer_bytes: bytes,
        *,
        weight_sha256: str,
        weight_hash_evidence: str,
        trust_remote_code: bool = True,
    ) -> "Qwen4ModelIdentityReadback":
        if not isinstance(config_bytes, (bytes, bytearray)) or not isinstance(
            tokenizer_bytes, (bytes, bytearray)
        ):
            raise ValueError("config_bytes and tokenizer_bytes must be bytes")
        qwen4_spec.Qwen4Spec.from_metadata(
            source,
            revision,
            bytes(config_bytes),
            bytes(tokenizer_bytes),
            trust_remote_code=trust_remote_code,
        )
        return cls(
            checkpoint_source=source,
            checkpoint_revision=revision,
            config_sha256=hashlib.sha256(bytes(config_bytes)).hexdigest(),
            tokenizer_sha256=hashlib.sha256(bytes(tokenizer_bytes)).hexdigest(),
            weight_sha256=weight_sha256,
            weight_hash_evidence=weight_hash_evidence,
        )

    def to_dict(self) -> dict[str, str]:
        return {
            "checkpoint_source": self.checkpoint_source,
            "checkpoint_revision": self.checkpoint_revision,
            "config_sha256": self.config_sha256,
            "tokenizer_sha256": self.tokenizer_sha256,
            "weight_sha256": self.weight_sha256,
            "weight_hash_evidence": self.weight_hash_evidence,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "Qwen4ModelIdentityReadback":
        if not isinstance(payload, Mapping) or set(payload) != set(_IDENTITY_KEYS):
            raise ValueError("model identity keys mismatch")
        return cls(
            checkpoint_source=payload["checkpoint_source"],
            checkpoint_revision=payload["checkpoint_revision"],
            config_sha256=payload["config_sha256"],
            tokenizer_sha256=payload["tokenizer_sha256"],
            weight_sha256=payload["weight_sha256"],
            weight_hash_evidence=payload["weight_hash_evidence"],
        )


_GDN_LAYER_KEYS = (
    "layer_id",
    "layer_type",
    "key_heads",
    "value_heads",
    "slots",
    "active_slots",
    "conv_state",
    "recurrent_state",
    "conv_layout",
    "conv_channel_order",
    "recurrent_layout",
)
GDN_CONV_CHANNEL_ORDERS = (
    "q_k_v",
    "q_v_k",
    "k_q_v",
    "k_v_q",
    "v_q_k",
    "v_k_q",
)
GDN_CONV_LAYOUTS = ("dim_first", "state_len_first")
GDN_RECURRENT_LAYOUTS = ("v_major", "k_major")


def _optional_slots_tuple(value: Any, name: str) -> tuple[int, ...] | None:
    if value is None:
        return None
    if not isinstance(value, (list, tuple)) or any(
        isinstance(item, bool) or not isinstance(item, int) for item in value
    ):
        raise ValueError(f"{name} must be a tuple of ints or None")
    return tuple(int(item) for item in value)


def _as_observation(value: Any) -> TensorObservation:
    if isinstance(value, TensorObservation):
        return value
    return TensorObservation.from_dict(value)


def _optional_observations_pair(
    value: Any, name: str
) -> tuple[TensorObservation, TensorObservation] | None:
    if value is None:
        return None
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError(f"{name} must be None or a list of exactly two observations")
    return (_as_observation(value[0]), _as_observation(value[1]))


def _observations_pair(value: Any, name: str) -> tuple[TensorObservation, TensorObservation]:
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError(f"{name} must contain exactly two observations")
    return (_as_observation(value[0]), _as_observation(value[1]))


@dataclass(frozen=True)
class GDNLayerReadback:
    layer_id: int
    layer_type: str
    key_heads: HeadShardingReadback
    value_heads: HeadShardingReadback
    slots: int
    active_slots: tuple[int, ...] | None
    conv_state: TensorObservation
    recurrent_state: TensorObservation
    conv_layout: str
    conv_channel_order: str
    recurrent_layout: str

    def __post_init__(self) -> None:
        _require_int(self.layer_id, "GDN layer_id")
        if self.layer_type != "gdn":
            raise ValueError("GDN layer_type must be 'gdn'")
        if not isinstance(self.key_heads, HeadShardingReadback) or not isinstance(
            self.value_heads, HeadShardingReadback
        ):
            raise ValueError("GDN heads must be HeadShardingReadback")
        _require_int(self.slots, "GDN slots")
        if self.slots <= 0:
            raise ValueError("GDN slots must be positive")
        object.__setattr__(
            self, "active_slots", _optional_slots_tuple(self.active_slots, "active_slots")
        )
        if not isinstance(self.conv_state, TensorObservation) or not isinstance(
            self.recurrent_state, TensorObservation
        ):
            raise ValueError("GDN states must be TensorObservation")
        if self.conv_layout not in GDN_CONV_LAYOUTS:
            raise ValueError(f"invalid GDN conv_layout: {self.conv_layout!r}")
        if self.conv_channel_order not in GDN_CONV_CHANNEL_ORDERS:
            raise ValueError(f"invalid GDN conv_channel_order: {self.conv_channel_order!r}")
        if self.recurrent_layout not in GDN_RECURRENT_LAYOUTS:
            raise ValueError(f"invalid GDN recurrent_layout: {self.recurrent_layout!r}")
        width = (
            2 * self.key_heads.local_heads * GDN_KEY_DIM
            + self.value_heads.local_heads * GDN_VALUE_DIM
        )
        if width < 0:
            raise ValueError("GDN local head counts yield negative conv width")
        expected_conv = (
            (self.slots, width, GDN_CONV_HISTORY)
            if self.conv_layout == "dim_first"
            else (self.slots, GDN_CONV_HISTORY, width)
        )
        if self.conv_state.shape != expected_conv:
            raise ValueError(
                f"GDN conv_state shape {self.conv_state.shape} != expected {expected_conv}"
            )
        if self.conv_state.dtype not in {"float32", "bfloat16"}:
            raise ValueError("GDN conv_state dtype must be float32 or bfloat16")
        expected_recurrent = (
            self.slots,
            self.value_heads.local_heads,
            GDN_VALUE_DIM,
            GDN_KEY_DIM,
        )
        if self.recurrent_state.shape != expected_recurrent:
            raise ValueError(
                f"GDN recurrent_state shape {self.recurrent_state.shape} != "
                f"expected {expected_recurrent}"
            )
        if self.recurrent_state.dtype not in {"float32", "bfloat16"}:
            raise ValueError("GDN recurrent_state dtype must be float32 or bfloat16")

    def to_dict(self) -> dict[str, Any]:
        return {
            "layer_id": self.layer_id,
            "layer_type": self.layer_type,
            "key_heads": self.key_heads.to_dict(),
            "value_heads": self.value_heads.to_dict(),
            "slots": self.slots,
            "active_slots": list(self.active_slots) if self.active_slots is not None else None,
            "conv_state": self.conv_state.to_dict(),
            "recurrent_state": self.recurrent_state.to_dict(),
            "conv_layout": self.conv_layout,
            "conv_channel_order": self.conv_channel_order,
            "recurrent_layout": self.recurrent_layout,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "GDNLayerReadback":
        if not isinstance(payload, Mapping) or set(payload) != set(_GDN_LAYER_KEYS):
            raise ValueError("GDN layer keys mismatch")
        return cls(
            layer_id=payload["layer_id"],
            layer_type=payload["layer_type"],
            key_heads=HeadShardingReadback.from_dict(payload["key_heads"]),
            value_heads=HeadShardingReadback.from_dict(payload["value_heads"]),
            slots=payload["slots"],
            active_slots=payload["active_slots"],
            conv_state=TensorObservation.from_dict(payload["conv_state"]),
            recurrent_state=TensorObservation.from_dict(payload["recurrent_state"]),
            conv_layout=payload["conv_layout"],
            conv_channel_order=payload["conv_channel_order"],
            recurrent_layout=payload["recurrent_layout"],
        )


_GDN_CACHE_KEYS = ("layers", "state_dtype", "conv_dtype", "complete", "missing_layer_ids")


def _coerce_layers(value: Any, layer_cls: type[Any], name: str) -> tuple[Any, ...]:
    if not isinstance(value, (list, tuple)):
        raise ValueError(f"{name}.layers must be a list or tuple")
    layers = []
    for item in value:
        if isinstance(item, layer_cls):
            layers.append(item)
        elif isinstance(item, Mapping):
            layers.append(layer_cls.from_dict(item))
        else:
            raise ValueError(f"{name}.layers entries must be {layer_cls.__name__}")
    return tuple(sorted(layers, key=lambda layer: layer.layer_id))


@dataclass(frozen=True)
class GDNCacheReadback:
    layers: tuple[GDNLayerReadback, ...]
    state_dtype: str | None
    conv_dtype: str | None
    complete: bool
    missing_layer_ids: tuple[int, ...]

    def __post_init__(self) -> None:
        layers = _coerce_layers(self.layers, GDNLayerReadback, "GDNCacheReadback")
        ids = [layer.layer_id for layer in layers]
        if len(set(ids)) != len(ids):
            raise ValueError("GDN cache layer IDs must be unique")
        if any(layer_id not in OFFICIAL_GDN_IDS for layer_id in ids):
            raise ValueError("GDN cache layers must use official GDN layer IDs")
        object.__setattr__(self, "layers", layers)
        if layers:
            if self.state_dtype is None or self.conv_dtype is None:
                raise ValueError("non-empty GDN cache requires state_dtype and conv_dtype")
            for layer in layers:
                if layer.recurrent_state.dtype != self.state_dtype:
                    raise ValueError("GDN cache layers must have uniform recurrent dtype")
                if layer.conv_state.dtype != self.conv_dtype:
                    raise ValueError("GDN cache layers must have uniform conv dtype")
        else:
            if self.state_dtype is not None or self.conv_dtype is not None:
                raise ValueError("empty GDN cache must have state_dtype/conv_dtype None")
        if not isinstance(self.complete, bool):
            raise ValueError("GDN cache complete must be bool")
        missing = _optional_slots_tuple(self.missing_layer_ids, "missing_layer_ids")
        if missing is None:
            raise ValueError("missing_layer_ids must be a tuple")
        missing = tuple(sorted(missing))
        expected_missing = tuple(sorted(OFFICIAL_GDN_IDS - set(ids)))
        expected_complete = set(ids) == OFFICIAL_GDN_IDS
        if missing != expected_missing or self.complete is not expected_complete:
            raise ValueError("GDN cache complete/missing_layer_ids must match present layers")
        object.__setattr__(self, "missing_layer_ids", missing)

    @classmethod
    def from_layers(cls, layers: Sequence[GDNLayerReadback]) -> "GDNCacheReadback":
        normalized = tuple(sorted(layers, key=lambda layer: layer.layer_id))
        ids = {layer.layer_id for layer in normalized}
        return cls(
            layers=normalized,
            state_dtype=normalized[0].recurrent_state.dtype if normalized else None,
            conv_dtype=normalized[0].conv_state.dtype if normalized else None,
            complete=ids == OFFICIAL_GDN_IDS,
            missing_layer_ids=tuple(sorted(OFFICIAL_GDN_IDS - ids)),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "layers": [layer.to_dict() for layer in self.layers],
            "state_dtype": self.state_dtype,
            "conv_dtype": self.conv_dtype,
            "complete": self.complete,
            "missing_layer_ids": list(self.missing_layer_ids),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "GDNCacheReadback":
        if not isinstance(payload, Mapping) or set(payload) != set(_GDN_CACHE_KEYS):
            raise ValueError("GDN cache keys mismatch")
        layers = _coerce_layers(payload["layers"], GDNLayerReadback, "GDNCacheReadback")
        missing = payload["missing_layer_ids"]
        if not isinstance(missing, (list, tuple)):
            raise ValueError("missing_layer_ids must be a list or tuple")
        return cls(
            layers=layers,
            state_dtype=payload["state_dtype"],
            conv_dtype=payload["conv_dtype"],
            complete=payload["complete"],
            missing_layer_ids=tuple(missing),
        )


_QSA_LAYER_KEYS = (
    "layer_id",
    "layer_type",
    "query_heads",
    "kv_heads",
    "indexer_query_heads",
    "indexer_kv_heads",
    "kv_cache_dtype",
    "kv_cache_layout",
    "kv_axis_order",
    "indexer_cache_dtype",
    "indexer_cache_layout",
    "indexer_quant_rounding_id",
    "indexer_scale_dtype",
    "indexer_scale_group_size",
    "quant_scale_rounding_id",
    "scale_dtype",
    "scale_group_size",
    "page_size",
    "num_pages",
    "used_pages",
    "kv_tensors",
    "kv_packed",
    "kv_scales",
    "indexer_cache",
)
QSA_KV_CACHE_DTYPES = ("nvfp4", "bfloat16")
QSA_KV_CACHE_LAYOUTS = (
    "vllm_nvfp4_paged_row",
    "paged_bf16_kv",
    "training_fp4_roundtrip",
    "training_bf16",
)
PAGED_QSA_LAYOUTS = ("vllm_nvfp4_paged_row", "paged_bf16_kv")
TRAINING_QSA_LAYOUTS = ("training_fp4_roundtrip", "training_bf16")
PAGED_BF16_AXIS_ORDERS = (
    "pages_page_kvheads_head",
    "pages_kvheads_page_head",
    "kvheads_pages_page_head",
)
TRAINING_AXIS_ORDERS = ("tokens_kvheads_head", "batch_kvheads_seq_head")
QSA_AXIS_ORDER_BY_LAYOUT = {
    "vllm_nvfp4_paged_row": ("pages_page_kvheads_row",),
    "paged_bf16_kv": PAGED_BF16_AXIS_ORDERS,
    "training_fp4_roundtrip": TRAINING_AXIS_ORDERS,
    "training_bf16": TRAINING_AXIS_ORDERS,
}
QSA_INDEXER_DTYPES = ("bfloat16", "fp8")
QSA_INDEXER_LAYOUTS = (
    "paged_compressed_block_bfloat16",
    "training_recorded",
    "none",
    "fp8_recorded",
)


@dataclass(frozen=True)
class QSALayerReadback:
    layer_id: int
    layer_type: str
    query_heads: HeadShardingReadback
    kv_heads: HeadShardingReadback
    indexer_query_heads: HeadShardingReadback
    indexer_kv_heads: HeadShardingReadback
    kv_cache_dtype: str
    kv_cache_layout: str
    kv_axis_order: str
    indexer_cache_dtype: str
    indexer_cache_layout: str
    indexer_quant_rounding_id: str | None
    indexer_scale_dtype: str | None
    indexer_scale_group_size: int | None
    quant_scale_rounding_id: str | None
    scale_dtype: str | None
    scale_group_size: int | None
    page_size: int | None
    num_pages: int | None
    used_pages: int | None
    kv_tensors: tuple[TensorObservation, TensorObservation]
    kv_packed: tuple[TensorObservation, TensorObservation] | None
    kv_scales: tuple[TensorObservation, TensorObservation] | None
    indexer_cache: TensorObservation | None

    def __post_init__(self) -> None:
        _require_int(self.layer_id, "QSA layer_id")
        if self.layer_type != "qsa":
            raise ValueError("QSA layer_type must be 'qsa'")
        for name in (
            "query_heads",
            "kv_heads",
            "indexer_query_heads",
            "indexer_kv_heads",
        ):
            if not isinstance(getattr(self, name), HeadShardingReadback):
                raise ValueError(f"QSA {name} must be HeadShardingReadback")
        if self.kv_cache_dtype not in QSA_KV_CACHE_DTYPES:
            raise ValueError(f"invalid QSA kv_cache_dtype: {self.kv_cache_dtype!r}")
        if self.kv_cache_layout not in QSA_KV_CACHE_LAYOUTS:
            raise ValueError(f"invalid QSA kv_cache_layout: {self.kv_cache_layout!r}")
        required_dtype = (
            "nvfp4"
            if self.kv_cache_layout in ("vllm_nvfp4_paged_row", "training_fp4_roundtrip")
            else "bfloat16"
        )
        if self.kv_cache_dtype != required_dtype:
            raise ValueError(
                f"QSA layout {self.kv_cache_layout!r} requires kv_cache_dtype {required_dtype!r}"
            )
        allowed_axis = QSA_AXIS_ORDER_BY_LAYOUT[self.kv_cache_layout]
        if self.kv_axis_order not in allowed_axis:
            raise ValueError(
                f"QSA layout {self.kv_cache_layout!r} does not allow axis order "
                f"{self.kv_axis_order!r}"
            )
        if self.indexer_cache_dtype not in QSA_INDEXER_DTYPES:
            raise ValueError(f"invalid QSA indexer_cache_dtype: {self.indexer_cache_dtype!r}")
        if self.indexer_cache_layout not in QSA_INDEXER_LAYOUTS:
            raise ValueError(f"invalid QSA indexer_cache_layout: {self.indexer_cache_layout!r}")
        if self.indexer_cache_dtype == "bfloat16":
            if self.indexer_cache_layout not in (
                "paged_compressed_block_bfloat16",
                "training_recorded",
                "none",
            ):
                raise ValueError("bfloat16 QSA indexer must use a bfloat16 indexer layout")
        else:
            if self.indexer_cache_layout != "fp8_recorded":
                raise ValueError("fp8 QSA indexer must use fp8_recorded")
        if self.indexer_cache_layout == "paged_compressed_block_bfloat16" and (
            self.kv_cache_layout not in PAGED_QSA_LAYOUTS
        ):
            raise ValueError("paged indexer layout requires a paged QSA KV layout")
        if self.indexer_cache_layout in ("training_recorded", "none") and (
            self.kv_cache_layout not in TRAINING_QSA_LAYOUTS
        ):
            raise ValueError("training indexer layout requires a training QSA KV layout")
        pair = _observations_pair(self.kv_tensors, "kv_tensors")
        object.__setattr__(self, "kv_tensors", pair)
        packed = _optional_observations_pair(self.kv_packed, "kv_packed")
        scales = _optional_observations_pair(self.kv_scales, "kv_scales")
        object.__setattr__(self, "kv_packed", packed)
        object.__setattr__(self, "kv_scales", scales)
        if self.kv_cache_layout != "training_fp4_roundtrip":
            if packed is not None or scales is not None:
                raise ValueError("kv_packed/kv_scales are only allowed for training_fp4_roundtrip")
        if self.indexer_cache is not None and not isinstance(self.indexer_cache, TensorObservation):
            raise ValueError("indexer_cache must be TensorObservation or None")
        # Page fields.
        if self.kv_cache_layout in PAGED_QSA_LAYOUTS:
            for name in ("page_size", "num_pages"):
                value = getattr(self, name)
                if value is None:
                    raise ValueError(f"paged QSA cache requires {name}")
                _require_int(value, name)
                if value <= 0:
                    raise ValueError(f"paged QSA cache {name} must be positive")
            assert self.page_size is not None and self.num_pages is not None
            if self.page_size % QSA_COMPRESS_RATIO != 0:
                raise ValueError("page_size must be divisible by QSA compress_ratio")
            if self.used_pages is not None:
                _require_int(self.used_pages, "used_pages")
                if not (0 <= self.used_pages <= self.num_pages):
                    raise ValueError("used_pages must be in [0, num_pages]")
        else:
            if any(
                value is not None for value in (self.page_size, self.num_pages, self.used_pages)
            ):
                raise ValueError("non-paged QSA cache requires page_size/num_pages/used_pages None")
        # Scale and recipe fields.
        if self.kv_cache_dtype == "nvfp4":
            if not isinstance(self.quant_scale_rounding_id, str):
                raise ValueError("nvfp4 QSA cache requires quant_scale_rounding_id string")
            if (
                self.scale_dtype != "e4m3fn"
                or not isinstance(self.scale_group_size, int)
                or isinstance(self.scale_group_size, bool)
                or self.scale_group_size != 16
            ):
                raise ValueError("nvfp4 QSA cache requires scale_dtype e4m3fn and group size 16")
        else:
            if any(
                value is not None
                for value in (
                    self.quant_scale_rounding_id,
                    self.scale_dtype,
                    self.scale_group_size,
                )
            ):
                raise ValueError("BF16 QSA cache requires scale/recipe fields None")
        if self.indexer_cache_dtype == "fp8":
            if not isinstance(self.indexer_quant_rounding_id, str):
                raise ValueError("FP8 indexer requires indexer_quant_rounding_id string")
            if self.indexer_scale_dtype not in {"e4m3fn", "float32"}:
                raise ValueError("invalid indexer_scale_dtype")
            if (
                not isinstance(self.indexer_scale_group_size, int)
                or isinstance(self.indexer_scale_group_size, bool)
                or self.indexer_scale_group_size <= 0
            ):
                raise ValueError("invalid indexer_scale_group_size")
        else:
            if any(
                value is not None
                for value in (
                    self.indexer_quant_rounding_id,
                    self.indexer_scale_dtype,
                    self.indexer_scale_group_size,
                )
            ):
                raise ValueError("BF16 indexer requires indexer scale/recipe fields None")
        # BF16 KV/indexer shapes (constructor-owned); FP4 KV shapes are strict-owned.
        k, v = pair
        if self.kv_cache_layout == "paged_bf16_kv":
            assert self.page_size is not None and self.num_pages is not None
            kv_local = self.kv_heads.local_heads
            if self.kv_axis_order == "pages_page_kvheads_head":
                expected = (self.num_pages, self.page_size, kv_local, QSA_HEAD_DIM)
            elif self.kv_axis_order == "pages_kvheads_page_head":
                expected = (self.num_pages, kv_local, self.page_size, QSA_HEAD_DIM)
            else:
                expected = (kv_local, self.num_pages, self.page_size, QSA_HEAD_DIM)
            if k.shape != expected or v.shape != expected or k.shape != v.shape:
                raise ValueError("paged BF16 KV tensor shape mismatch")
            if k.dtype != "bfloat16" or v.dtype != "bfloat16":
                raise ValueError("paged BF16 KV tensors must be bfloat16")
            if k.device != v.device:
                raise ValueError("paged BF16 K/V tensors must share a device")
        elif self.kv_cache_layout == "training_bf16":
            kv_local = self.kv_heads.local_heads
            if self.kv_axis_order == "tokens_kvheads_head":
                if len(k.shape) != 3 or k.shape[1] != kv_local or k.shape[2] != QSA_HEAD_DIM:
                    raise ValueError("training BF16 tokens KV shape mismatch")
            else:
                if len(k.shape) != 4 or k.shape[1] != kv_local or k.shape[3] != QSA_HEAD_DIM:
                    raise ValueError("training BF16 batch KV shape mismatch")
            if k.shape != v.shape:
                raise ValueError("training BF16 K/V shapes must match")
            if k.dtype != "bfloat16" or v.dtype != "bfloat16":
                raise ValueError("training BF16 KV tensors must be bfloat16")
            if k.device != v.device:
                raise ValueError("training BF16 K/V tensors must share a device")
        # Indexer tensor shape/dtype checks (constructor-owned).
        idx = self.indexer_cache
        if self.indexer_cache_layout == "paged_compressed_block_bfloat16":
            if idx is None:
                raise ValueError("paged_compressed_block_bfloat16 requires indexer_cache")
            assert self.page_size is not None and self.num_pages is not None
            blocks = self.page_size // QSA_COMPRESS_RATIO
            rank3 = (self.num_pages, blocks, QSA_INDEXER_HEAD_DIM)
            rank4 = (
                self.num_pages,
                blocks,
                self.indexer_kv_heads.local_heads,
                QSA_INDEXER_HEAD_DIM,
            )
            if idx.shape not in (rank3, rank4) or idx.dtype != "bfloat16":
                raise ValueError("paged BF16 indexer_cache shape/dtype mismatch")
        elif self.indexer_cache_layout == "training_recorded":
            if idx is not None:
                if (
                    len(idx.shape) < 2
                    or idx.shape[-1] != QSA_INDEXER_HEAD_DIM
                    or idx.dtype != "bfloat16"
                ):
                    raise ValueError("training_recorded indexer_cache shape/dtype mismatch")
        elif self.indexer_cache_layout == "none":
            if idx is not None:
                raise ValueError("indexer layout 'none' requires indexer_cache None")
        else:  # fp8_recorded
            if idx is None:
                raise ValueError("fp8_recorded indexer requires indexer_cache")
            if (
                len(idx.shape) < 2
                or idx.shape[-1] != QSA_INDEXER_HEAD_DIM
                or idx.dtype not in ("float8_e4m3fn", "uint8")
            ):
                raise ValueError("fp8_recorded indexer_cache shape/dtype mismatch")
            if self.kv_cache_layout in PAGED_QSA_LAYOUTS:
                assert self.num_pages is not None
                if idx.shape[0] != self.num_pages:
                    raise ValueError("paged fp8 indexer_cache shape[0] must equal num_pages")

    def to_dict(self) -> dict[str, Any]:
        return {
            "layer_id": self.layer_id,
            "layer_type": self.layer_type,
            "query_heads": self.query_heads.to_dict(),
            "kv_heads": self.kv_heads.to_dict(),
            "indexer_query_heads": self.indexer_query_heads.to_dict(),
            "indexer_kv_heads": self.indexer_kv_heads.to_dict(),
            "kv_cache_dtype": self.kv_cache_dtype,
            "kv_cache_layout": self.kv_cache_layout,
            "kv_axis_order": self.kv_axis_order,
            "indexer_cache_dtype": self.indexer_cache_dtype,
            "indexer_cache_layout": self.indexer_cache_layout,
            "indexer_quant_rounding_id": self.indexer_quant_rounding_id,
            "indexer_scale_dtype": self.indexer_scale_dtype,
            "indexer_scale_group_size": self.indexer_scale_group_size,
            "quant_scale_rounding_id": self.quant_scale_rounding_id,
            "scale_dtype": self.scale_dtype,
            "scale_group_size": self.scale_group_size,
            "page_size": self.page_size,
            "num_pages": self.num_pages,
            "used_pages": self.used_pages,
            "kv_tensors": [self.kv_tensors[0].to_dict(), self.kv_tensors[1].to_dict()],
            "kv_packed": (
                [self.kv_packed[0].to_dict(), self.kv_packed[1].to_dict()]
                if self.kv_packed is not None
                else None
            ),
            "kv_scales": (
                [self.kv_scales[0].to_dict(), self.kv_scales[1].to_dict()]
                if self.kv_scales is not None
                else None
            ),
            "indexer_cache": (
                self.indexer_cache.to_dict() if self.indexer_cache is not None else None
            ),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "QSALayerReadback":
        if not isinstance(payload, Mapping) or set(payload) != set(_QSA_LAYER_KEYS):
            raise ValueError("QSA layer keys mismatch")
        kv_tensors = _observations_pair(payload["kv_tensors"], "kv_tensors")
        raw_packed = payload["kv_packed"]
        packed = _optional_observations_pair(raw_packed, "kv_packed")
        raw_scales = payload["kv_scales"]
        scales = _optional_observations_pair(raw_scales, "kv_scales")
        raw_indexer = payload["indexer_cache"]
        indexer = None if raw_indexer is None else TensorObservation.from_dict(raw_indexer)
        return cls(
            layer_id=payload["layer_id"],
            layer_type=payload["layer_type"],
            query_heads=HeadShardingReadback.from_dict(payload["query_heads"]),
            kv_heads=HeadShardingReadback.from_dict(payload["kv_heads"]),
            indexer_query_heads=HeadShardingReadback.from_dict(payload["indexer_query_heads"]),
            indexer_kv_heads=HeadShardingReadback.from_dict(payload["indexer_kv_heads"]),
            kv_cache_dtype=payload["kv_cache_dtype"],
            kv_cache_layout=payload["kv_cache_layout"],
            kv_axis_order=payload["kv_axis_order"],
            indexer_cache_dtype=payload["indexer_cache_dtype"],
            indexer_cache_layout=payload["indexer_cache_layout"],
            indexer_quant_rounding_id=payload["indexer_quant_rounding_id"],
            indexer_scale_dtype=payload["indexer_scale_dtype"],
            indexer_scale_group_size=payload["indexer_scale_group_size"],
            quant_scale_rounding_id=payload["quant_scale_rounding_id"],
            scale_dtype=payload["scale_dtype"],
            scale_group_size=payload["scale_group_size"],
            page_size=payload["page_size"],
            num_pages=payload["num_pages"],
            used_pages=payload["used_pages"],
            kv_tensors=kv_tensors,
            kv_packed=packed,
            kv_scales=scales,
            indexer_cache=indexer,
        )


_QSA_CACHE_KEYS = (
    "layers",
    "kv_fp4",
    "kv_cache_dtype",
    "kv_cache_layout",
    "kv_axis_order",
    "quant_scale_rounding_id",
    "scale_dtype",
    "scale_group_size",
    "indexer_cache_dtype",
    "indexer_cache_layout",
    "indexer_quant_rounding_id",
    "indexer_scale_dtype",
    "indexer_scale_group_size",
    "page_size",
    "num_pages",
    "used_pages",
    "complete",
    "missing_layer_ids",
)
_QSA_SUMMARY_FIELDS = (
    "kv_cache_dtype",
    "kv_cache_layout",
    "kv_axis_order",
    "quant_scale_rounding_id",
    "scale_dtype",
    "scale_group_size",
    "indexer_cache_dtype",
    "indexer_cache_layout",
    "indexer_quant_rounding_id",
    "indexer_scale_dtype",
    "indexer_scale_group_size",
    "page_size",
    "num_pages",
    "used_pages",
)


@dataclass(frozen=True)
class QSACacheReadback:
    layers: tuple[QSALayerReadback, ...]
    kv_fp4: bool
    kv_cache_dtype: str | None
    kv_cache_layout: str | None
    kv_axis_order: str | None
    quant_scale_rounding_id: str | None
    scale_dtype: str | None
    scale_group_size: int | None
    indexer_cache_dtype: str | None
    indexer_cache_layout: str | None
    indexer_quant_rounding_id: str | None
    indexer_scale_dtype: str | None
    indexer_scale_group_size: int | None
    page_size: int | None
    num_pages: int | None
    used_pages: int | None
    complete: bool
    missing_layer_ids: tuple[int, ...]

    def __post_init__(self) -> None:
        layers = _coerce_layers(self.layers, QSALayerReadback, "QSACacheReadback")
        ids = [layer.layer_id for layer in layers]
        if len(set(ids)) != len(ids):
            raise ValueError("QSA cache layer IDs must be unique")
        if any(layer_id not in OFFICIAL_QSA_IDS for layer_id in ids):
            raise ValueError("QSA cache layers must use official QSA layer IDs")
        object.__setattr__(self, "layers", layers)
        if not isinstance(self.kv_fp4, bool):
            raise ValueError("QSA kv_fp4 must be bool")
        if layers:
            first = layers[0]
            for field_name in _QSA_SUMMARY_FIELDS:
                expected = getattr(first, field_name)
                actual = getattr(self, field_name)
                if type(actual) is not type(expected) or actual != expected:
                    raise ValueError(f"QSA summary {field_name} must equal uniform layer value")
                for layer in layers[1:]:
                    layer_value = getattr(layer, field_name)
                    if type(layer_value) is not type(expected) or layer_value != expected:
                        raise ValueError("QSA cache layers must have uniform summaries")
            if self.kv_fp4 is not (self.kv_cache_dtype == "nvfp4"):
                raise ValueError("QSA kv_fp4 must equal (kv_cache_dtype == 'nvfp4')")
        else:
            if self.kv_fp4 is not False:
                raise ValueError("empty QSA cache requires kv_fp4 False")
            if any(getattr(self, field_name) is not None for field_name in _QSA_SUMMARY_FIELDS):
                raise ValueError("empty QSA cache requires all summary fields None")
        if not isinstance(self.complete, bool):
            raise ValueError("QSA complete must be bool")
        missing = _optional_slots_tuple(self.missing_layer_ids, "missing_layer_ids")
        if missing is None:
            raise ValueError("missing_layer_ids must be a tuple")
        missing = tuple(sorted(missing))
        expected_missing = tuple(sorted(OFFICIAL_QSA_IDS - set(ids)))
        expected_complete = set(ids) == OFFICIAL_QSA_IDS
        if missing != expected_missing or self.complete is not expected_complete:
            raise ValueError("QSA cache complete/missing_layer_ids must match present layers")
        object.__setattr__(self, "missing_layer_ids", missing)

    @classmethod
    def from_layers(cls, layers: Sequence[QSALayerReadback]) -> "QSACacheReadback":
        normalized = tuple(sorted(layers, key=lambda layer: layer.layer_id))
        ids = {layer.layer_id for layer in normalized}
        first = normalized[0] if normalized else None
        kwargs: dict[str, Any] = {
            "layers": normalized,
            "kv_fp4": bool(first is not None and first.kv_cache_dtype == "nvfp4"),
            "complete": ids == OFFICIAL_QSA_IDS,
            "missing_layer_ids": tuple(sorted(OFFICIAL_QSA_IDS - ids)),
        }
        for field_name in _QSA_SUMMARY_FIELDS:
            kwargs[field_name] = getattr(first, field_name) if first is not None else None
        return cls(**kwargs)

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {"layers": [layer.to_dict() for layer in self.layers]}
        payload["kv_fp4"] = self.kv_fp4
        for field_name in _QSA_SUMMARY_FIELDS:
            payload[field_name] = getattr(self, field_name)
        payload["complete"] = self.complete
        payload["missing_layer_ids"] = list(self.missing_layer_ids)
        return payload

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "QSACacheReadback":
        if not isinstance(payload, Mapping) or set(payload) != set(_QSA_CACHE_KEYS):
            raise ValueError("QSA cache keys mismatch")
        layers = _coerce_layers(payload["layers"], QSALayerReadback, "QSACacheReadback")
        missing = payload["missing_layer_ids"]
        if not isinstance(missing, (list, tuple)):
            raise ValueError("missing_layer_ids must be a list or tuple")
        kwargs: dict[str, Any] = {
            "layers": layers,
            "kv_fp4": payload["kv_fp4"],
            "complete": payload["complete"],
            "missing_layer_ids": tuple(missing),
        }
        for field_name in _QSA_SUMMARY_FIELDS:
            kwargs[field_name] = payload[field_name]
        return cls(**kwargs)


_PLE_LAYER_KEYS = (
    "layer_id",
    "layer_type",
    "placement",
    "storage_dtype",
    "storage_quant_rounding_id",
    "storage_scale_dtype",
    "storage_scale_group_size",
    "frozen",
    "shard_count",
    "shard_index",
    "table_metadata_source",
    "table",
    "conv_state",
    "conv_layout",
    "slots",
    "active_slots",
)
PLE_PLACEMENTS = ("ple_parallel", "pinned_host", "safetensors_stream")
PLE_STORAGE_DTYPES = ("bfloat16", "fp8")
PLE_TABLE_SOURCES = ("loaded_tensor", "safetensors_header", "loader_state")
PLE_CONV_LAYOUTS = ("dim_first", "state_len_first")


@dataclass(frozen=True)
class PLELayerReadback:
    layer_id: int
    layer_type: str
    placement: str
    storage_dtype: str
    storage_quant_rounding_id: str | None
    storage_scale_dtype: str | None
    storage_scale_group_size: int | None
    frozen: bool
    shard_count: int
    shard_index: int
    table_metadata_source: str
    table: TensorObservation | None
    conv_state: TensorObservation
    conv_layout: str
    slots: int
    active_slots: tuple[int, ...] | None

    def __post_init__(self) -> None:
        _require_int(self.layer_id, "PLE layer_id")
        if self.layer_id != PLE_LAYER_ID or self.layer_type != "ple":
            raise ValueError("PLE layer must be layer_id=2 with layer_type='ple'")
        if self.placement not in PLE_PLACEMENTS:
            raise ValueError(f"invalid PLE placement: {self.placement!r}")
        if self.storage_dtype not in PLE_STORAGE_DTYPES:
            raise ValueError(f"invalid PLE storage_dtype: {self.storage_dtype!r}")
        if not isinstance(self.frozen, bool):
            raise ValueError("PLE frozen must be bool")
        _require_int(self.shard_count, "PLE shard_count")
        _require_int(self.shard_index, "PLE shard_index")
        if self.shard_count <= 0:
            raise ValueError("PLE shard_count must be positive")
        if not (0 <= self.shard_index < self.shard_count):
            raise ValueError("PLE shard_index must be in [0, shard_count)")
        if self.table_metadata_source not in PLE_TABLE_SOURCES:
            raise ValueError(f"invalid PLE table_metadata_source: {self.table_metadata_source!r}")
        if self.table is not None and not isinstance(self.table, TensorObservation):
            raise ValueError("PLE table must be TensorObservation or None")
        if not isinstance(self.conv_state, TensorObservation):
            raise ValueError("PLE conv_state must be TensorObservation")
        if self.conv_layout not in PLE_CONV_LAYOUTS:
            raise ValueError(f"invalid PLE conv_layout: {self.conv_layout!r}")
        _require_int(self.slots, "PLE slots")
        if self.slots <= 0:
            raise ValueError("PLE slots must be positive")
        object.__setattr__(
            self, "active_slots", _optional_slots_tuple(self.active_slots, "active_slots")
        )
        expected_conv = (
            (self.slots, PLE_EMBED_DIM, PLE_CONV_HISTORY)
            if self.conv_layout == "dim_first"
            else (self.slots, PLE_CONV_HISTORY, PLE_EMBED_DIM)
        )
        if self.conv_state.shape != expected_conv:
            raise ValueError(
                f"PLE conv_state shape {self.conv_state.shape} != expected {expected_conv}"
            )
        if self.conv_state.dtype not in ("bfloat16", "float32"):
            raise ValueError("PLE conv_state dtype must be bfloat16 or float32")
        if self.storage_dtype == "fp8":
            if not isinstance(self.storage_quant_rounding_id, str):
                raise ValueError("FP8 PLE requires storage_quant_rounding_id string")
            if self.storage_scale_dtype not in {"e4m3fn", "float32"}:
                raise ValueError("invalid PLE storage_scale_dtype")
            if (
                not isinstance(self.storage_scale_group_size, int)
                or isinstance(self.storage_scale_group_size, bool)
                or self.storage_scale_group_size <= 0
            ):
                raise ValueError("invalid PLE storage_scale_group_size")
        else:
            if any(
                value is not None
                for value in (
                    self.storage_quant_rounding_id,
                    self.storage_scale_dtype,
                    self.storage_scale_group_size,
                )
            ):
                raise ValueError("BF16 PLE requires storage scale/recipe fields None")
        if self.table is not None:
            geom = ple_table_geometry()
            local_shards = (
                PLE_SHARD_COUNT
                if self.placement == "pinned_host"
                else PLE_SHARD_COUNT // self.shard_count
            )
            if self.placement != "pinned_host" and PLE_SHARD_COUNT % self.shard_count != 0:
                raise ValueError("PLE shard_count must divide 128")
            if self.storage_dtype == "bfloat16":
                if self.table.dtype != "bfloat16":
                    raise ValueError("BF16 PLE table must be bfloat16")
            elif self.table.dtype not in ("float8_e4m3fn", "uint8"):
                raise ValueError("FP8 PLE table dtype must be float8_e4m3fn or uint8")
            rows = geom["rows_per_shard"]
            stride = geom["stride_rows"]
            expected_rows = {
                (local_shards * rows, PLE_ROW_DIM),
                (local_shards * stride, PLE_ROW_DIM),
            }
            expected_3d = {
                (local_shards, rows, PLE_ROW_DIM),
                (local_shards, stride, PLE_ROW_DIM),
            }
            if len(self.table.shape) == 2:
                if self.table.shape not in expected_rows:
                    raise ValueError("PLE 2-D table shape mismatch")
            elif len(self.table.shape) == 3:
                if self.table.shape not in expected_3d:
                    raise ValueError("PLE 3-D table shape mismatch")
            else:
                raise ValueError("PLE table must be 2-D or 3-D")

    def to_dict(self) -> dict[str, Any]:
        return {
            "layer_id": self.layer_id,
            "layer_type": self.layer_type,
            "placement": self.placement,
            "storage_dtype": self.storage_dtype,
            "storage_quant_rounding_id": self.storage_quant_rounding_id,
            "storage_scale_dtype": self.storage_scale_dtype,
            "storage_scale_group_size": self.storage_scale_group_size,
            "frozen": self.frozen,
            "shard_count": self.shard_count,
            "shard_index": self.shard_index,
            "table_metadata_source": self.table_metadata_source,
            "table": self.table.to_dict() if self.table is not None else None,
            "conv_state": self.conv_state.to_dict(),
            "conv_layout": self.conv_layout,
            "slots": self.slots,
            "active_slots": list(self.active_slots) if self.active_slots is not None else None,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "PLELayerReadback":
        if not isinstance(payload, Mapping) or set(payload) != set(_PLE_LAYER_KEYS):
            raise ValueError("PLE layer keys mismatch")
        raw_table = payload["table"]
        table = None if raw_table is None else TensorObservation.from_dict(raw_table)
        return cls(
            layer_id=payload["layer_id"],
            layer_type=payload["layer_type"],
            placement=payload["placement"],
            storage_dtype=payload["storage_dtype"],
            storage_quant_rounding_id=payload["storage_quant_rounding_id"],
            storage_scale_dtype=payload["storage_scale_dtype"],
            storage_scale_group_size=payload["storage_scale_group_size"],
            frozen=payload["frozen"],
            shard_count=payload["shard_count"],
            shard_index=payload["shard_index"],
            table_metadata_source=payload["table_metadata_source"],
            table=table,
            conv_state=TensorObservation.from_dict(payload["conv_state"]),
            conv_layout=payload["conv_layout"],
            slots=payload["slots"],
            active_slots=payload["active_slots"],
        )


_PLE_CACHE_KEYS = (
    "layers",
    "placement",
    "storage_dtype",
    "storage_quant_rounding_id",
    "storage_scale_dtype",
    "storage_scale_group_size",
    "frozen",
    "complete",
    "missing_layer_ids",
)


@dataclass(frozen=True)
class PLECacheReadback:
    layers: tuple[PLELayerReadback, ...]
    placement: str | None
    storage_dtype: str | None
    storage_quant_rounding_id: str | None
    storage_scale_dtype: str | None
    storage_scale_group_size: int | None
    frozen: bool | None
    complete: bool
    missing_layer_ids: tuple[int, ...]

    def __post_init__(self) -> None:
        layers = _coerce_layers(self.layers, PLELayerReadback, "PLECacheReadback")
        ids = [layer.layer_id for layer in layers]
        if len(ids) > 1 or any(layer_id != PLE_LAYER_ID for layer_id in ids):
            raise ValueError("PLE cache supports at most layer 2")
        object.__setattr__(self, "layers", layers)
        if layers:
            layer = layers[0]
            for field_name in (
                "placement",
                "storage_dtype",
                "storage_quant_rounding_id",
                "storage_scale_dtype",
                "storage_scale_group_size",
                "frozen",
            ):
                actual = getattr(self, field_name)
                expected = getattr(layer, field_name)
                if type(actual) is not type(expected) or actual != expected:
                    raise ValueError(f"PLE cache summary {field_name} must equal layer value")
        else:
            for field_name in (
                "placement",
                "storage_dtype",
                "storage_quant_rounding_id",
                "storage_scale_dtype",
                "storage_scale_group_size",
                "frozen",
            ):
                if getattr(self, field_name) is not None:
                    raise ValueError(f"empty PLE cache requires {field_name} None")
        if not isinstance(self.complete, bool):
            raise ValueError("PLE complete must be bool")
        missing = _optional_slots_tuple(self.missing_layer_ids, "missing_layer_ids")
        if missing is None:
            raise ValueError("missing_layer_ids must be a tuple")
        missing = tuple(sorted(missing))
        expected_complete = PLE_LAYER_ID in ids
        expected_missing = () if expected_complete else (PLE_LAYER_ID,)
        if self.complete is not expected_complete or missing != expected_missing:
            raise ValueError("PLE complete/missing_layer_ids mismatch")
        object.__setattr__(self, "missing_layer_ids", missing)

    @classmethod
    def from_layers(cls, layers: Sequence[PLELayerReadback]) -> "PLECacheReadback":
        normalized = tuple(sorted(layers, key=lambda layer: layer.layer_id))
        layer = normalized[0] if normalized else None
        return cls(
            layers=normalized,
            placement=layer.placement if layer is not None else None,
            storage_dtype=layer.storage_dtype if layer is not None else None,
            storage_quant_rounding_id=(
                layer.storage_quant_rounding_id if layer is not None else None
            ),
            storage_scale_dtype=layer.storage_scale_dtype if layer is not None else None,
            storage_scale_group_size=(
                layer.storage_scale_group_size if layer is not None else None
            ),
            frozen=layer.frozen if layer is not None else None,
            complete=layer is not None,
            missing_layer_ids=() if layer is not None else (PLE_LAYER_ID,),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "layers": [layer.to_dict() for layer in self.layers],
            "placement": self.placement,
            "storage_dtype": self.storage_dtype,
            "storage_quant_rounding_id": self.storage_quant_rounding_id,
            "storage_scale_dtype": self.storage_scale_dtype,
            "storage_scale_group_size": self.storage_scale_group_size,
            "frozen": self.frozen,
            "complete": self.complete,
            "missing_layer_ids": list(self.missing_layer_ids),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "PLECacheReadback":
        if not isinstance(payload, Mapping) or set(payload) != set(_PLE_CACHE_KEYS):
            raise ValueError("PLE cache keys mismatch")
        layers = _coerce_layers(payload["layers"], PLELayerReadback, "PLECacheReadback")
        missing = payload["missing_layer_ids"]
        if not isinstance(missing, (list, tuple)):
            raise ValueError("missing_layer_ids must be a list or tuple")
        return cls(
            layers=layers,
            placement=payload["placement"],
            storage_dtype=payload["storage_dtype"],
            storage_quant_rounding_id=payload["storage_quant_rounding_id"],
            storage_scale_dtype=payload["storage_scale_dtype"],
            storage_scale_group_size=payload["storage_scale_group_size"],
            frozen=payload["frozen"],
            complete=payload["complete"],
            missing_layer_ids=tuple(missing),
        )


# Qwen4PrecisionSummary and operator record marker; adapters/validator follow.
_PRECISION_KEYS = (
    "gdn_state_dtype",
    "gdn_conv_dtype",
    "qsa_kv_fp4",
    "quant_scale_rounding_id",
    "qsa_indexer_dtype",
    "qsa_indexer_quant_rounding_id",
    "ple_storage_dtype",
    "ple_quant_rounding_id",
    "ple_frozen",
    "ple_placement",
)


@dataclass(frozen=True)
class Qwen4PrecisionSummary:
    gdn_state_dtype: str | None
    gdn_conv_dtype: str | None
    qsa_kv_fp4: bool
    quant_scale_rounding_id: str | None
    qsa_indexer_dtype: str | None
    qsa_indexer_quant_rounding_id: str | None
    ple_storage_dtype: str | None
    ple_quant_rounding_id: str | None
    ple_frozen: bool | None
    ple_placement: str | None

    def __post_init__(self) -> None:
        if self.gdn_state_dtype is not None:
            if self.gdn_state_dtype not in QW4_05_AXES["gdn_state_dtype"]:
                raise ValueError("gdn_state_dtype is outside QW4-05 AXES vocabulary")
        if self.gdn_conv_dtype is not None and self.gdn_conv_dtype not in (
            "float32",
            "bfloat16",
        ):
            raise ValueError("invalid gdn_conv_dtype")
        if not isinstance(self.qsa_kv_fp4, bool):
            raise ValueError("qsa_kv_fp4 must be bool")
        if self.quant_scale_rounding_id is not None and not isinstance(
            self.quant_scale_rounding_id, str
        ):
            raise ValueError("quant_scale_rounding_id must be str or None")
        if self.qsa_indexer_dtype is not None:
            if self.qsa_indexer_dtype not in QW4_05_AXES["qsa_indexer_dtype"]:
                raise ValueError("qsa_indexer_dtype is outside QW4-05 AXES vocabulary")
        if self.qsa_indexer_quant_rounding_id is not None and not isinstance(
            self.qsa_indexer_quant_rounding_id, str
        ):
            raise ValueError("qsa_indexer_quant_rounding_id must be str or None")
        if self.ple_storage_dtype is not None:
            if self.ple_storage_dtype not in QW4_05_AXES["ple_storage_dtype"]:
                raise ValueError("ple_storage_dtype is outside QW4-05 AXES vocabulary")
        if self.ple_quant_rounding_id is not None and not isinstance(
            self.ple_quant_rounding_id, str
        ):
            raise ValueError("ple_quant_rounding_id must be str or None")
        if self.ple_frozen is not None and not isinstance(self.ple_frozen, bool):
            raise ValueError("ple_frozen must be bool or None")
        if self.ple_placement is not None and self.ple_placement not in PLE_PLACEMENTS:
            raise ValueError("invalid ple_placement")

    def to_dict(self) -> dict[str, Any]:
        return {key: getattr(self, key) for key in _PRECISION_KEYS}

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "Qwen4PrecisionSummary":
        if not isinstance(payload, Mapping) or set(payload) != set(_PRECISION_KEYS):
            raise ValueError("precision summary keys mismatch")
        return cls(**{key: payload[key] for key in _PRECISION_KEYS})


def derive_precision_summary(
    gdn_cache: GDNCacheReadback, qsa_cache: QSACacheReadback, ple_cache: PLECacheReadback
) -> Qwen4PrecisionSummary:
    gdn_nonempty = bool(gdn_cache.layers)
    qsa_nonempty = bool(qsa_cache.layers)
    ple_nonempty = bool(ple_cache.layers)
    return Qwen4PrecisionSummary(
        gdn_state_dtype=gdn_cache.state_dtype if gdn_nonempty else None,
        gdn_conv_dtype=gdn_cache.conv_dtype if gdn_nonempty else None,
        qsa_kv_fp4=qsa_cache.kv_fp4 if qsa_nonempty else False,
        quant_scale_rounding_id=(qsa_cache.quant_scale_rounding_id if qsa_nonempty else None),
        qsa_indexer_dtype=qsa_cache.indexer_cache_dtype if qsa_nonempty else None,
        qsa_indexer_quant_rounding_id=(
            qsa_cache.indexer_quant_rounding_id if qsa_nonempty else None
        ),
        ple_storage_dtype=ple_cache.storage_dtype if ple_nonempty else None,
        ple_quant_rounding_id=(ple_cache.storage_quant_rounding_id if ple_nonempty else None),
        ple_frozen=ple_cache.frozen if ple_nonempty else None,
        ple_placement=ple_cache.placement if ple_nonempty else None,
    )


_AUX_KEY_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")


def _normalize_auxiliary_evidence(value: Any) -> dict[str, str]:
    if not isinstance(value, Mapping):
        raise ValueError("auxiliary_evidence must be a mapping")
    result: dict[str, str] = {}
    for key, raw in value.items():
        if not isinstance(key, str) or _AUX_KEY_RE.fullmatch(key) is None:
            raise ValueError(f"invalid auxiliary_evidence key: {key!r}")
        if isinstance(raw, Enum):
            raw = raw.value
        if isinstance(raw, bool):
            text = "true" if raw else "false"
        elif isinstance(raw, int):
            text = str(raw)
        elif isinstance(raw, str):
            text = raw
        else:
            raise ValueError(f"auxiliary_evidence[{key!r}] must be a non-empty scalar string")
        if (
            not isinstance(text, str)
            or not text
            or any(ord(ch) < 32 or ord(ch) >= 127 for ch in text)
        ):
            raise ValueError(
                f"auxiliary_evidence[{key!r}] must be a non-empty printable ASCII string"
            )
        result[key] = text
    return dict(sorted(result.items()))


_OPERATOR_ENTRY_KEYS = (
    "requested_backend",
    "actual_backend",
    "platform",
    "kernel_id",
    "schedule_id",
    "accumulator_dtype",
    "quant_scale_rounding_id",
    "split_policy",
    "fallback",
    "fallback_reasons",
    "prior_rejections",
    "production_ready",
    "reference_only",
    "layer_scope",
    "phase_scope",
    "callsite_scope",
    "auxiliary_evidence",
)
_LAYER_SCOPE_RE = re.compile(
    r"^(?:gdn_layers|qsa_layers|ple_layers|all_layers|embedding|output|layer:[0-9]+)$"
)
_PHASE_SCOPE_RE = re.compile(r"^(?:all|phase:(?:prefill|chunked_prefill|decode))$")
_CALLSITE_SCOPE_RE = re.compile(r"^(?:all|callsite:[a-z0-9_]+)$")


def _string_tuple(value: Any, name: str) -> tuple[str, ...]:
    if not isinstance(value, (list, tuple)) or any(not isinstance(item, str) for item in value):
        raise ValueError(f"{name} must be a tuple of strings")
    return tuple(sorted(set(value)))


@dataclass(frozen=True)
class Qwen4OperatorEntry:
    requested_backend: str
    actual_backend: str
    platform: str
    kernel_id: str
    schedule_id: str
    accumulator_dtype: str | None
    quant_scale_rounding_id: str | None
    split_policy: SplitPolicyReadback
    fallback: bool
    fallback_reasons: tuple[str, ...]
    prior_rejections: tuple[str, ...]
    production_ready: bool
    reference_only: bool
    layer_scope: str
    phase_scope: str
    callsite_scope: str
    auxiliary_evidence: Mapping[str, str]

    def __post_init__(self) -> None:
        for name in ("requested_backend", "actual_backend", "kernel_id", "schedule_id"):
            _require_str(getattr(self, name), name)
        if self.platform not in PLATFORMS:
            raise ValueError(f"invalid operator platform: {self.platform!r}")
        object.__setattr__(
            self, "accumulator_dtype", normalize_accumulator_dtype(self.accumulator_dtype)
        )
        if self.quant_scale_rounding_id is not None:
            _require_str(self.quant_scale_rounding_id, "quant_scale_rounding_id")
        if isinstance(self.split_policy, Mapping):
            object.__setattr__(
                self, "split_policy", SplitPolicyReadback.from_dict(self.split_policy)
            )
        if not isinstance(self.split_policy, SplitPolicyReadback):
            raise ValueError("split_policy must be SplitPolicyReadback")
        if not isinstance(self.fallback, bool):
            raise ValueError("fallback must be bool")
        object.__setattr__(
            self, "fallback_reasons", _string_tuple(self.fallback_reasons, "fallback_reasons")
        )
        object.__setattr__(
            self, "prior_rejections", _string_tuple(self.prior_rejections, "prior_rejections")
        )
        if not isinstance(self.production_ready, bool) or not isinstance(self.reference_only, bool):
            raise ValueError("production_ready/reference_only must be bool")
        if (
            not isinstance(self.layer_scope, str)
            or _LAYER_SCOPE_RE.fullmatch(self.layer_scope) is None
        ):
            raise ValueError(f"invalid operator layer_scope: {self.layer_scope!r}")
        if (
            not isinstance(self.phase_scope, str)
            or _PHASE_SCOPE_RE.fullmatch(self.phase_scope) is None
        ):
            raise ValueError(f"invalid operator phase_scope: {self.phase_scope!r}")
        if (
            not isinstance(self.callsite_scope, str)
            or _CALLSITE_SCOPE_RE.fullmatch(self.callsite_scope) is None
        ):
            raise ValueError(f"invalid operator callsite_scope: {self.callsite_scope!r}")
        object.__setattr__(
            self,
            "auxiliary_evidence",
            MappingProxyType(_normalize_auxiliary_evidence(self.auxiliary_evidence)),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "requested_backend": self.requested_backend,
            "actual_backend": self.actual_backend,
            "platform": self.platform,
            "kernel_id": self.kernel_id,
            "schedule_id": self.schedule_id,
            "accumulator_dtype": self.accumulator_dtype,
            "quant_scale_rounding_id": self.quant_scale_rounding_id,
            "split_policy": self.split_policy.to_dict(),
            "fallback": self.fallback,
            "fallback_reasons": list(self.fallback_reasons),
            "prior_rejections": list(self.prior_rejections),
            "production_ready": self.production_ready,
            "reference_only": self.reference_only,
            "layer_scope": self.layer_scope,
            "phase_scope": self.phase_scope,
            "callsite_scope": self.callsite_scope,
            "auxiliary_evidence": dict(sorted(self.auxiliary_evidence.items())),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "Qwen4OperatorEntry":
        if not isinstance(payload, Mapping) or set(payload) != set(_OPERATOR_ENTRY_KEYS):
            raise ValueError("operator entry keys mismatch")
        aux_payload = payload["auxiliary_evidence"]
        if not isinstance(aux_payload, Mapping) or any(
            not isinstance(value, str) for value in aux_payload.values()
        ):
            raise ValueError("serialized auxiliary_evidence values must be strings")
        for tuple_field in ("fallback_reasons", "prior_rejections"):
            raw_tuple = payload[tuple_field]
            if not isinstance(raw_tuple, (list, tuple)) or any(
                not isinstance(item, str) for item in raw_tuple
            ):
                raise ValueError(f"serialized {tuple_field} must be a list of strings")
        if not isinstance(payload["split_policy"], Mapping):
            raise ValueError("serialized split_policy must be a mapping")
        return cls(
            requested_backend=payload["requested_backend"],
            actual_backend=payload["actual_backend"],
            platform=payload["platform"],
            kernel_id=payload["kernel_id"],
            schedule_id=payload["schedule_id"],
            accumulator_dtype=payload["accumulator_dtype"],
            quant_scale_rounding_id=payload["quant_scale_rounding_id"],
            split_policy=SplitPolicyReadback.from_dict(payload["split_policy"]),
            fallback=payload["fallback"],
            fallback_reasons=payload["fallback_reasons"],
            prior_rejections=payload["prior_rejections"],
            production_ready=payload["production_ready"],
            reference_only=payload["reference_only"],
            layer_scope=payload["layer_scope"],
            phase_scope=payload["phase_scope"],
            callsite_scope=payload["callsite_scope"],
            auxiliary_evidence=dict(payload["auxiliary_evidence"]),
        )


@dataclass(frozen=True)
class OperatorReadbackRecord:
    operator_key: str
    entry: Qwen4OperatorEntry

    def __post_init__(self) -> None:
        _parse_operator_key(self.operator_key)
        if isinstance(self.entry, Mapping):
            object.__setattr__(self, "entry", Qwen4OperatorEntry.from_dict(self.entry))
        if not isinstance(self.entry, Qwen4OperatorEntry):
            raise ValueError("OperatorReadbackRecord.entry must be Qwen4OperatorEntry")


_TOP_LEVEL_KEYS = (
    "schema",
    "model",
    "topology",
    "gdn_cache",
    "qsa_cache",
    "ple_cache",
    "precision",
    "execution_side",
    "observed_phases",
    "operators",
    "provenance_sha256",
)


def _provenance_body_dict(
    *,
    schema: str,
    model: Qwen4ModelIdentityReadback,
    topology: RuntimeTopologyReadback,
    gdn_cache: GDNCacheReadback,
    qsa_cache: QSACacheReadback,
    ple_cache: PLECacheReadback,
    precision: Qwen4PrecisionSummary,
    execution_side: str,
    observed_phases: tuple[str, ...],
    operators: Mapping[str, Qwen4OperatorEntry],
) -> dict[str, Any]:
    return {
        "schema": schema,
        "model": model.to_dict(),
        "topology": topology.to_dict(),
        "gdn_cache": gdn_cache.to_dict(),
        "qsa_cache": qsa_cache.to_dict(),
        "ple_cache": ple_cache.to_dict(),
        "precision": precision.to_dict(),
        "execution_side": execution_side,
        "observed_phases": list(observed_phases),
        "operators": {key: operators[key].to_dict() for key in sorted(operators)},
    }


@dataclass(frozen=True)
class Qwen4RuntimeProvenance:
    schema: str
    model: Qwen4ModelIdentityReadback
    topology: RuntimeTopologyReadback
    gdn_cache: GDNCacheReadback
    qsa_cache: QSACacheReadback
    ple_cache: PLECacheReadback
    precision: Qwen4PrecisionSummary
    execution_side: str
    observed_phases: tuple[str, ...]
    operators: Mapping[str, Qwen4OperatorEntry]
    provenance_sha256: Any = _PROVENANCE_HASH_UNSET

    def __post_init__(self) -> None:
        if self.schema != QWEN4_RUNTIME_PROVENANCE_SCHEMA:
            raise ValueError("unsupported Qwen4 runtime provenance schema")
        if not isinstance(self.model, Qwen4ModelIdentityReadback):
            raise ValueError("model must be Qwen4ModelIdentityReadback")
        if not isinstance(self.topology, RuntimeTopologyReadback):
            raise ValueError("topology must be RuntimeTopologyReadback")
        if not isinstance(self.gdn_cache, GDNCacheReadback):
            raise ValueError("gdn_cache must be GDNCacheReadback")
        if not isinstance(self.qsa_cache, QSACacheReadback):
            raise ValueError("qsa_cache must be QSACacheReadback")
        if not isinstance(self.ple_cache, PLECacheReadback):
            raise ValueError("ple_cache must be PLECacheReadback")
        if not isinstance(self.precision, Qwen4PrecisionSummary):
            raise ValueError("precision must be Qwen4PrecisionSummary")
        if self.execution_side not in EXECUTION_SIDES:
            raise ValueError(f"invalid execution_side: {self.execution_side!r}")
        phases = self.observed_phases
        if not isinstance(phases, (list, tuple)):
            raise ValueError("observed_phases must be a tuple of phases")
        phases = tuple(phases)
        if (
            not phases
            or any(phase not in OFFICIAL_PHASES for phase in phases)
            or tuple(sorted(set(phases))) != phases
        ):
            raise ValueError("observed_phases must be sorted unique non-empty official phases")
        object.__setattr__(self, "observed_phases", phases)
        raw_operators = self.operators
        if not isinstance(raw_operators, Mapping):
            raise ValueError("operators must be a mapping")
        normalized_operators: dict[str, Qwen4OperatorEntry] = {}
        for key, entry in raw_operators.items():
            _parse_operator_key(key)
            if isinstance(entry, Mapping):
                entry = Qwen4OperatorEntry.from_dict(entry)
            if not isinstance(entry, Qwen4OperatorEntry):
                raise ValueError("operators values must be Qwen4OperatorEntry")
            normalized_operators[key] = entry
        object.__setattr__(
            self,
            "operators",
            MappingProxyType(
                {key: normalized_operators[key] for key in sorted(normalized_operators)}
            ),
        )
        derived = derive_precision_summary(self.gdn_cache, self.qsa_cache, self.ple_cache)
        if self.precision != derived:
            raise ValueError("precision summary must equal the derived cache summary")
        body = _provenance_body_dict(
            schema=self.schema,
            model=self.model,
            topology=self.topology,
            gdn_cache=self.gdn_cache,
            qsa_cache=self.qsa_cache,
            ple_cache=self.ple_cache,
            precision=self.precision,
            execution_side=self.execution_side,
            observed_phases=self.observed_phases,
            operators=self.operators,
        )
        computed = sha256_hex(body)
        if self.provenance_sha256 is _PROVENANCE_HASH_UNSET:
            object.__setattr__(self, "provenance_sha256", computed)
        elif not isinstance(self.provenance_sha256, str):
            raise ValueError("provenance_sha256 must be a string")
        elif _HEX64_RE.fullmatch(self.provenance_sha256) is None:
            raise ValueError("provenance_sha256 must be 64 lowercase hex characters")
        elif self.provenance_sha256 != computed:
            raise ValueError("provenance_sha256 does not match canonical record content")

    def to_dict(self) -> dict[str, Any]:
        body = _provenance_body_dict(
            schema=self.schema,
            model=self.model,
            topology=self.topology,
            gdn_cache=self.gdn_cache,
            qsa_cache=self.qsa_cache,
            ple_cache=self.ple_cache,
            precision=self.precision,
            execution_side=self.execution_side,
            observed_phases=self.observed_phases,
            operators=self.operators,
        )
        body["provenance_sha256"] = self.provenance_sha256
        return body

    def fingerprint(self) -> str:
        assert isinstance(self.provenance_sha256, str)
        return self.provenance_sha256

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "Qwen4RuntimeProvenance":
        if not isinstance(payload, Mapping):
            raise ValueError("Qwen4RuntimeProvenance.from_dict requires a mapping")
        if set(payload) != set(_TOP_LEVEL_KEYS):
            raise ValueError("Qwen4RuntimeProvenance top-level keys mismatch")
        raw_phases = payload["observed_phases"]
        if not isinstance(raw_phases, (list, tuple)):
            raise ValueError("observed_phases must be a list or tuple")
        if (
            not raw_phases
            or any(
                not isinstance(phase, str) or phase not in OFFICIAL_PHASES for phase in raw_phases
            )
            or len(set(raw_phases)) != len(raw_phases)
        ):
            raise ValueError("observed_phases must be unique official phase names")
        phases = tuple(sorted(raw_phases))
        operators_payload = payload["operators"]
        if not isinstance(operators_payload, Mapping):
            raise ValueError("operators must be a mapping")
        operators = {
            key: Qwen4OperatorEntry.from_dict(entry) for key, entry in operators_payload.items()
        }
        hash_value = payload["provenance_sha256"]
        if not isinstance(hash_value, str) or _HEX64_RE.fullmatch(hash_value) is None:
            raise ValueError("serialized provenance_sha256 must be 64 lowercase hex characters")
        return cls(
            schema=payload["schema"],
            model=Qwen4ModelIdentityReadback.from_dict(payload["model"]),
            topology=RuntimeTopologyReadback.from_dict(payload["topology"]),
            gdn_cache=GDNCacheReadback.from_dict(payload["gdn_cache"]),
            qsa_cache=QSACacheReadback.from_dict(payload["qsa_cache"]),
            ple_cache=PLECacheReadback.from_dict(payload["ple_cache"]),
            precision=Qwen4PrecisionSummary.from_dict(payload["precision"]),
            execution_side=payload["execution_side"],
            observed_phases=phases,
            operators=operators,
            provenance_sha256=hash_value,
        )

    @classmethod
    def from_json(cls, text: str) -> "Qwen4RuntimeProvenance":
        if not isinstance(text, str):
            raise ValueError("from_json requires a JSON string")

        def _no_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
            result: dict[str, Any] = {}
            for key, value in pairs:
                if key in result:
                    raise ValueError(f"duplicate JSON key: {key!r}")
                result[key] = value
            return result

        def _reject_constant(value: str) -> Any:
            raise ValueError(f"invalid JSON constant: {value}")

        try:
            payload = json.loads(
                text,
                object_pairs_hook=_no_duplicates,
                parse_constant=_reject_constant,
            )
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid JSON: {exc}") from exc
        return cls.from_dict(payload)

    def to_json(self) -> str:
        return canonical_json(self.to_dict())


# --- PART3 ---


@dataclass(frozen=True)
class Qwen4ProvenanceVerdict:
    passed: bool
    complete: bool
    fallback_free: bool
    issues: tuple[RuntimeProvenanceIssue, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "complete": self.complete,
            "fallback_free": self.fallback_free,
            "issues": [issue.to_dict() for issue in self.issues],
        }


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


def _active_group_product(topology: RuntimeTopologyReadback) -> int:
    product = 1
    for axis in ("tp", "sp"):
        size = topology.groups[axis].size
        if size > 1:
            product *= size
    return product


def _expected_axis(topology: RuntimeTopologyReadback) -> str:
    tp_active = topology.groups["tp"].size > 1
    sp_active = topology.groups["sp"].size > 1
    if tp_active and sp_active:
        return "tp_sp"
    if tp_active:
        return "tp"
    if sp_active:
        return "sp"
    return "none"


def _validate_topology(
    topology: RuntimeTopologyReadback, issues: list[RuntimeProvenanceIssue]
) -> None:
    if topology.rank >= topology.world_size:
        _add_issue(
            issues,
            TOPOLOGY_MEMBERSHIP,
            "topology.rank",
            "rank must be smaller than world_size",
        )
    if not topology.distributed_initialized:
        if topology.world_size != 1 or topology.rank != 0:
            _add_issue(
                issues,
                TOPOLOGY_MEMBERSHIP,
                "topology.world_size",
                "uninitialized topology must record world_size=1 rank=0",
            )
        for axis in TOPOLOGY_AXES:
            item = topology.groups[axis]
            if item.transport == "none":
                if item.size != 1 or item.rank != 0 or item.members:
                    _add_issue(
                        issues,
                        TOPOLOGY_MEMBERSHIP,
                        f"topology.groups.{axis}",
                        "sentinel axis must be size=1 rank=0 members=[]",
                    )
            else:
                _add_issue(
                    issues,
                    TOPOLOGY_TRANSPORT,
                    f"topology.groups.{axis}.transport",
                    "uninitialized topology axes must use sentinel transport 'none'",
                )
                _add_issue(
                    issues,
                    TOPOLOGY_MEMBERSHIP,
                    f"topology.groups.{axis}.members",
                    "uninitialized topology axes must have empty members",
                )
        sp_size = topology.groups["sp"].size
        if sp_size > 1:
            if topology.sp_layout is None:
                _add_issue(
                    issues,
                    TOPOLOGY_SP_LAYOUT,
                    "topology.sp_layout",
                    "SP>1 requires sp_layout readback",
                )
        elif topology.sp_layout is not None:
            _add_issue(
                issues,
                TOPOLOGY_SP_LAYOUT,
                "topology.sp_layout",
                "SP==1 requires sp_layout None",
            )
        return
    if topology.world_size > 1 and all(
        topology.groups[axis].transport == "none"
        and not topology.groups[axis].members
        and topology.groups[axis].size == 1
        and topology.groups[axis].rank == 0
        for axis in TOPOLOGY_AXES
    ):
        _add_issue(
            issues,
            TOPOLOGY_MEMBERSHIP,
            "topology.groups",
            "initialized world_size>1 requires at least one explicit group",
        )
    for axis in TOPOLOGY_AXES:
        item = topology.groups[axis]
        path = f"topology.groups.{axis}"
        if item.transport == "none" or not item.members:
            if item.transport == "none":
                if item.size != 1 or item.rank != 0 or item.members:
                    _add_issue(
                        issues,
                        TOPOLOGY_MEMBERSHIP,
                        path,
                        "sentinel axis must be exact {size:1,rank:0,transport:'none',members:[]}",
                    )
                else:
                    continue
            else:
                _add_issue(
                    issues,
                    TOPOLOGY_MEMBERSHIP,
                    f"{path}.members",
                    "explicit group requires non-empty members",
                )
            if item.transport == "none":
                continue
        normalized = _norm_transport(item.transport)
        if not normalized or normalized == "none":
            _add_issue(
                issues,
                TOPOLOGY_TRANSPORT,
                f"{path}.transport",
                "explicit group requires a real non-empty backend",
            )
        else:
            if item.size < 1 or item.size > topology.world_size:
                _add_issue(
                    issues,
                    TOPOLOGY_MEMBERSHIP,
                    f"{path}.size",
                    "axis size must be in [1, world_size]",
                )
            if item.rank < 0 or item.rank >= item.size:
                _add_issue(
                    issues,
                    TOPOLOGY_MEMBERSHIP,
                    f"{path}.rank",
                    "axis rank must be in [0, size)",
                )
            if len(item.members) != item.size:
                _add_issue(
                    issues,
                    TOPOLOGY_MEMBERSHIP,
                    f"{path}.members",
                    "member count must equal axis size",
                )
            if len(set(item.members)) != len(item.members) or any(
                member < 0 or member >= topology.world_size for member in item.members
            ):
                _add_issue(
                    issues,
                    TOPOLOGY_MEMBERSHIP,
                    f"{path}.members",
                    "members must be unique global ranks in [0, world_size)",
                )
            elif 0 <= item.rank < len(item.members) and item.members[item.rank] != topology.rank:
                _add_issue(
                    issues,
                    TOPOLOGY_MEMBERSHIP,
                    f"{path}.members",
                    "members must be in group-rank order with members[rank] == global rank",
                )
            if item.size > 1:
                allowed = {"nccl"} if topology.platform == "cuda" else {"nccl", "rccl"}
                if normalized not in allowed:
                    _add_issue(
                        issues,
                        TOPOLOGY_TRANSPORT,
                        f"{path}.transport",
                        f"transport {item.transport!r} not allowed for {topology.platform} size>1",
                    )
            elif normalized in {"none"} or not normalized:
                _add_issue(
                    issues,
                    TOPOLOGY_TRANSPORT,
                    f"{path}.transport",
                    "explicit group transport must be real",
                )
    tp = topology.groups["tp"]
    sp = topology.groups["sp"]
    if tp.size > 1 and sp.size > 1:
        if topology.world_size % (tp.size * sp.size) != 0:
            _add_issue(
                issues,
                TOPOLOGY_MEMBERSHIP,
                "topology.groups",
                "world_size must be divisible by tp_size * sp_size",
            )
        if set(tp.members) & set(sp.members) != {topology.rank}:
            _add_issue(
                issues,
                TOPOLOGY_MEMBERSHIP,
                "topology.groups",
                "TP and SP groups must intersect only at the current rank",
            )
    cp = topology.groups["cp"]
    if sp.size > 1 and cp.size > 1:
        _add_issue(
            issues,
            PROFILE_UNSUPPORTED_V1,
            "topology.groups",
            "simultaneous SP>1 and CP>1 is unsupported in v1",
        )
    layout = topology.sp_layout
    if sp.size > 1:
        if layout is None:
            _add_issue(
                issues,
                TOPOLOGY_SP_LAYOUT,
                "topology.sp_layout",
                "SP>1 requires sp_layout",
            )
        else:
            if layout.sp_size != sp.size or layout.sp_rank != sp.rank:
                _add_issue(
                    issues,
                    TOPOLOGY_SP_LAYOUT,
                    "topology.sp_layout",
                    "sp_layout sp_size/sp_rank must match topology SP axis",
                )
            if layout.total_tokens <= 0:
                _add_issue(
                    issues,
                    TOPOLOGY_SP_LAYOUT,
                    "topology.sp_layout.total_tokens",
                    "total_tokens must be positive",
                )
            lengths = layout.shard_lengths
            if (
                len(lengths) != layout.sp_size
                or any(length < 0 for length in lengths)
                or sum(lengths) != layout.total_tokens
            ):
                _add_issue(
                    issues,
                    TOPOLOGY_SP_LAYOUT,
                    "topology.sp_layout.shard_lengths",
                    "shard lengths must be nonnegative, length sp_size, and sum to total_tokens",
                )
            if 0 <= layout.sp_rank < len(lengths):
                expected_start = sum(lengths[: layout.sp_rank])
                if layout.local_token_start != expected_start or layout.local_token_end != (
                    expected_start + lengths[layout.sp_rank]
                ):
                    _add_issue(
                        issues,
                        TOPOLOGY_SP_LAYOUT,
                        "topology.sp_layout",
                        "local_token_start/end must be cumulative shard range",
                    )
            digest = layout.cross_rank_sha256
            if (
                not isinstance(digest, str)
                or _HEX64_RE.fullmatch(digest) is None
                or len(set(digest)) == 1
            ):
                _add_issue(
                    issues,
                    TOPOLOGY_SP_LAYOUT,
                    "topology.sp_layout.cross_rank_sha256",
                    "cross_rank_sha256 must be a non-placeholder sha256 digest",
                )
            else:
                expected_digest = canonical_sp_layout_sha256(topology)
                if digest != expected_digest:
                    _add_issue(
                        issues,
                        TOPOLOGY_SP_LAYOUT,
                        "topology.sp_layout.cross_rank_sha256",
                        "cross_rank_sha256 must match topology ordered sp membership payload",
                    )
    elif layout is not None:
        _add_issue(
            issues,
            TOPOLOGY_SP_LAYOUT,
            "topology.sp_layout",
            "SP==1 requires sp_layout None",
        )


def _validate_head_sharding(
    head: HeadShardingReadback,
    *,
    path: str,
    official_full: int,
    topology: RuntimeTopologyReadback,
    issues: list[RuntimeProvenanceIssue],
) -> int:
    expected_axis = _expected_axis(topology)
    G = _active_group_product(topology)
    if head.full_heads != official_full:
        _add_issue(
            issues,
            HEAD_SHARDING_MISMATCH,
            f"{path}.full_heads",
            f"expected official full_heads={official_full}, got {head.full_heads}",
        )
    if head.axis != expected_axis:
        _add_issue(
            issues,
            HEAD_SHARDING_MISMATCH,
            f"{path}.axis",
            f"active topology axes require axis={expected_axis!r}, got {head.axis!r}",
        )
    R = head.replication_factor
    if R <= 0 or G % R != 0:
        _add_issue(
            issues,
            HEAD_SHARDING_MISMATCH,
            f"{path}.replication_factor",
            "replication_factor must be a positive divisor of active head shard count",
        )
        shard_index = None
        expected_local = None
    else:
        S = G // R
        if S <= 0 or head.full_heads % S != 0:
            _add_issue(
                issues,
                HEAD_SHARDING_MISMATCH,
                f"{path}.local_heads",
                "full_heads must be divisible by the non-replicated shard count",
            )
            expected_local = None
        else:
            expected_local = head.full_heads // S
            if head.local_heads != expected_local:
                _add_issue(
                    issues,
                    HEAD_SHARDING_MISMATCH,
                    f"{path}.local_heads",
                    f"expected local_heads={expected_local}, got {head.local_heads}",
                )
        if expected_axis == "tp_sp":
            linear_rank = topology.groups["tp"].rank + (
                topology.groups["tp"].size * topology.groups["sp"].rank
            )
        elif expected_axis == "tp":
            linear_rank = topology.groups["tp"].rank
        elif expected_axis == "sp":
            linear_rank = topology.groups["sp"].rank
        else:
            linear_rank = 0
        shard_index = linear_rank // R
    if shard_index is not None and expected_local is not None:
        if len(head.local_head_ids) != head.local_heads:
            _add_issue(
                issues,
                HEAD_SHARDING_MISMATCH,
                f"{path}.local_head_ids",
                "local_head_ids length must equal local_heads",
            )
        expected_ids = tuple(
            range(shard_index * expected_local, (shard_index + 1) * expected_local)
        )
        if tuple(head.local_head_ids) != expected_ids:
            _add_issue(
                issues,
                HEAD_SHARDING_MISMATCH,
                f"{path}.local_head_ids",
                f"local_head_ids must be contiguous shard slice {expected_ids}",
            )
    return G


def _validate_gdn_cache(
    cache: GDNCacheReadback, topology: RuntimeTopologyReadback, issues: list[RuntimeProvenanceIssue]
) -> None:
    expected_device = f"cuda:{topology.device_index}"
    if not cache.complete:
        _add_issue(
            issues,
            GDN_CACHE_INCOMPLETE,
            "gdn_cache",
            f"GDN cache incomplete; missing layers {list(cache.missing_layer_ids)}",
        )
    for index, layer in enumerate(cache.layers):
        base = f"gdn_cache.layers[{index}]"
        _validate_head_sharding(
            layer.key_heads,
            path=f"{base}.key_heads",
            official_full=GDN_KEY_HEADS,
            topology=topology,
            issues=issues,
        )
        _validate_head_sharding(
            layer.value_heads,
            path=f"{base}.value_heads",
            official_full=GDN_VALUE_HEADS,
            topology=topology,
            issues=issues,
        )
        if layer.value_heads.local_heads != 2 * layer.key_heads.local_heads:
            _add_issue(
                issues,
                HEAD_SHARDING_MISMATCH,
                f"{base}.value_heads.local_heads",
                "GDN local_value_heads must equal 2 * local_key_heads",
            )
        key_ids = set(layer.key_heads.local_head_ids)
        value_ids = set(layer.value_heads.local_head_ids)
        if any((value // 2) not in key_ids for value in value_ids):
            _add_issue(
                issues,
                HEAD_SHARDING_MISMATCH,
                f"{base}.value_heads.local_head_ids",
                "every local GDN value head must map to a local key head",
            )
        if any(2 * key not in value_ids or 2 * key + 1 not in value_ids for key in key_ids):
            _add_issue(
                issues,
                HEAD_SHARDING_MISMATCH,
                f"{base}.key_heads.local_head_ids",
                "every local GDN key head must have both paired value heads local",
            )
        if layer.conv_channel_order != "q_k_v":
            _add_issue(
                issues,
                PROFILE_UNSUPPORTED_V1,
                f"{base}.conv_channel_order",
                "v1 strict supports only q_k_v GDN conv channel order",
            )
        for field_name, obs in (
            ("conv_state", layer.conv_state),
            ("recurrent_state", layer.recurrent_state),
        ):
            obs_path = f"{base}.{field_name}"
            if obs.storage_kind != "live":
                _add_issue(
                    issues,
                    TENSOR_OBSERVATION_UNVERIFIED,
                    f"{obs_path}.storage_kind",
                    "metadata-only TensorObservation is not strict-valid",
                )
            if obs.device != expected_device:
                _add_issue(
                    issues,
                    CACHE_DEVICE_MISMATCH,
                    f"{obs_path}.device",
                    f"expected device {expected_device}, got {obs.device}",
                )
            if not obs.is_contiguous:
                _add_issue(
                    issues,
                    CACHE_DEVICE_MISMATCH,
                    f"{obs_path}.is_contiguous",
                    "GDN cache tensors must be contiguous",
                )
        slots = layer.active_slots
        if (
            slots is None
            or list(slots) != sorted(set(slots))
            or any(slot < 0 or slot >= layer.slots for slot in slots)
        ):
            _add_issue(
                issues,
                CACHE_OCCUPANCY_MISSING,
                f"{base}.active_slots",
                "GDN active_slots must be observed, sorted, unique, and in [0, slots)",
            )


def _validate_qsa_cache(
    cache: QSACacheReadback, topology: RuntimeTopologyReadback, issues: list[RuntimeProvenanceIssue]
) -> None:
    expected_device = f"cuda:{topology.device_index}"
    if not cache.complete:
        _add_issue(
            issues,
            QSA_CACHE_INCOMPLETE,
            "qsa_cache",
            f"QSA cache incomplete; missing layers {list(cache.missing_layer_ids)}",
        )
    for index, layer in enumerate(cache.layers):
        base = f"qsa_cache.layers[{index}]"
        G = _active_group_product(topology)
        _validate_head_sharding(
            layer.query_heads,
            path=f"{base}.query_heads",
            official_full=QSA_QUERY_HEADS,
            topology=topology,
            issues=issues,
        )
        _validate_head_sharding(
            layer.kv_heads,
            path=f"{base}.kv_heads",
            official_full=QSA_KV_HEADS,
            topology=topology,
            issues=issues,
        )
        _validate_head_sharding(
            layer.indexer_query_heads,
            path=f"{base}.indexer_query_heads",
            official_full=QSA_INDEXER_QUERY_HEADS,
            topology=topology,
            issues=issues,
        )
        _validate_head_sharding(
            layer.indexer_kv_heads,
            path=f"{base}.indexer_kv_heads",
            official_full=QSA_INDEXER_KV_HEADS,
            topology=topology,
            issues=issues,
        )
        # QSA attention Q/KV GQA alignment.
        kv_ids = set(layer.kv_heads.local_head_ids)
        required_kv = {
            q // (QSA_QUERY_HEADS // QSA_KV_HEADS) for q in layer.query_heads.local_head_ids
        }
        if any(group not in kv_ids for group in required_kv):
            _add_issue(
                issues,
                HEAD_SHARDING_MISMATCH,
                f"{base}.kv_heads.local_head_ids",
                "local QSA query heads require their GQA KV group heads local",
            )
        extra_kv = kv_ids - required_kv
        if extra_kv and layer.kv_heads.replication_factor != G:
            _add_issue(
                issues,
                HEAD_SHARDING_MISMATCH,
                f"{base}.kv_heads.local_head_ids",
                "extra replicated KV heads require full KV replication (R == G)",
            )
        if topology.groups["sp"].size > 1:
            for field_name, head in (
                ("indexer_query_heads", layer.indexer_query_heads),
                ("indexer_kv_heads", layer.indexer_kv_heads),
            ):
                if head.replication_factor != G:
                    _add_issue(
                        issues,
                        PROFILE_UNSUPPORTED_V1,
                        f"{base}.{field_name}.replication_factor",
                        "SP-sharded QSA indexer heads are unsupported in v1",
                    )
        if layer.kv_cache_dtype == "nvfp4":
            if not validate_kv_recipe_id(layer.quant_scale_rounding_id):
                _add_issue(
                    issues,
                    OPERATOR_QUANT_RECIPE_UNKNOWN,
                    f"{base}.quant_scale_rounding_id",
                    "QSA cache quant_scale_rounding_id is malformed or placeholder/reference",
                )
        if layer.indexer_cache_dtype == "fp8":
            if not is_valid_namespaced_recipe_id(layer.indexer_quant_rounding_id):
                _add_issue(
                    issues,
                    OPERATOR_QUANT_RECIPE_UNKNOWN,
                    f"{base}.indexer_quant_rounding_id",
                    "FP8 indexer recipe ID is malformed or placeholder/reference",
                )
            else:
                _add_issue(
                    issues,
                    PROFILE_UNSUPPORTED_V1,
                    f"{base}.indexer_cache_dtype",
                    "FP8 QSA indexer is recorded but unsupported in v1 strict",
                )
        if layer.kv_cache_layout == "vllm_nvfp4_paged_row":
            assert layer.page_size is not None and layer.num_pages is not None
            expected = (
                layer.num_pages,
                layer.page_size,
                layer.kv_heads.local_heads,
                NVFP4_ROW_BYTES,
            )
            for field_name, obs in (
                ("kv_tensors[0]", layer.kv_tensors[0]),
                ("kv_tensors[1]", layer.kv_tensors[1]),
            ):
                if obs.dtype != "uint8" or obs.shape != expected:
                    _add_issue(
                        issues,
                        OPERATOR_QUANT_RECIPE_MISMATCH,
                        f"{base}.{field_name}",
                        f"paged NVFP4 KV tensor must be uint8 {expected}",
                    )
            if layer.kv_tensors[0].device != layer.kv_tensors[1].device:
                _add_issue(
                    issues,
                    OPERATOR_QUANT_RECIPE_MISMATCH,
                    f"{base}.kv_tensors",
                    "paged NVFP4 K/V observations must share a device",
                )
        elif layer.kv_cache_layout == "training_fp4_roundtrip":
            k, v = layer.kv_tensors
            if k.shape != v.shape or k.device != v.device:
                _add_issue(
                    issues,
                    OPERATOR_QUANT_RECIPE_MISMATCH,
                    f"{base}.kv_tensors",
                    "training FP4 K/V must have identical shape and device",
                )
            for obs_index, obs in enumerate((k, v)):
                if obs.dtype not in ("bfloat16", "float16", "float32"):
                    _add_issue(
                        issues,
                        OPERATOR_QUANT_RECIPE_MISMATCH,
                        f"{base}.kv_tensors[{obs_index}].dtype",
                        "training FP4 dequantized dtype must be bfloat16/float16/float32",
                    )
            if len(k.shape) == 3 and layer.kv_axis_order == "tokens_kvheads_head":
                valid_shape = (
                    k.shape[1] == layer.kv_heads.local_heads and k.shape[2] == QSA_HEAD_DIM
                )
                leading = k.shape[:2]
            elif len(k.shape) == 4 and layer.kv_axis_order == "batch_kvheads_seq_head":
                valid_shape = (
                    k.shape[1] == layer.kv_heads.local_heads and k.shape[3] == QSA_HEAD_DIM
                )
                leading = k.shape[:3]
            else:
                valid_shape = False
                leading = ()
            if not valid_shape:
                _add_issue(
                    issues,
                    OPERATOR_QUANT_RECIPE_MISMATCH,
                    f"{base}.kv_tensors",
                    "training FP4 K/V shape does not match axis order/kv heads",
                )
            packed = layer.kv_packed
            scales = layer.kv_scales
            if (packed is None) != (scales is None):
                _add_issue(
                    issues,
                    OPERATOR_QUANT_RECIPE_MISMATCH,
                    f"{base}.kv_packed",
                    "kv_packed and kv_scales must be both present or both None",
                )
            elif packed is not None and scales is not None:
                for obs in packed:
                    if (
                        obs.dtype != "uint8"
                        or len(obs.shape) != len(leading) + 1
                        or obs.shape[:-1] != leading
                        or obs.shape[-1] != 128
                    ):
                        _add_issue(
                            issues,
                            OPERATOR_QUANT_RECIPE_MISMATCH,
                            f"{base}.kv_packed",
                            "packed KV must be uint8 with leading shape + [128]",
                        )
                for obs in scales:
                    if (
                        obs.dtype not in ("float8_e4m3fn", "uint8")
                        or len(obs.shape) != len(leading) + 1
                        or obs.shape[:-1] != leading
                        or obs.shape[-1] != 16
                    ):
                        _add_issue(
                            issues,
                            OPERATOR_QUANT_RECIPE_MISMATCH,
                            f"{base}.kv_scales",
                            "KV scales must be e4m3fn/uint8 with leading shape + [16]",
                        )
                if packed[0].shape != packed[1].shape or packed[0].device != packed[1].device:
                    _add_issue(
                        issues,
                        OPERATOR_QUANT_RECIPE_MISMATCH,
                        f"{base}.kv_packed",
                        "packed K/V observations must match shape and device",
                    )
                if scales[0].shape != scales[1].shape or scales[0].device != scales[1].device:
                    _add_issue(
                        issues,
                        OPERATOR_QUANT_RECIPE_MISMATCH,
                        f"{base}.kv_scales",
                        "scale K/V observations must match shape and device",
                    )
            for obs_index, obs in enumerate((k, v)):
                if obs.dtype in ("float16", "float32"):
                    _add_issue(
                        issues,
                        PROFILE_UNSUPPORTED_V1,
                        f"{base}.kv_tensors[{obs_index}].dtype",
                        "FP16/FP32 training_fp4_roundtrip dequantized tensors unsupported in v1",
                    )
        # Tensor observations metadata/device/contiguity checks.
        observations: list[tuple[str, TensorObservation]] = []
        observations.append(("kv_tensors[0]", layer.kv_tensors[0]))
        observations.append(("kv_tensors[1]", layer.kv_tensors[1]))
        if layer.kv_packed is not None:
            observations.extend(
                [("kv_packed[0]", layer.kv_packed[0]), ("kv_packed[1]", layer.kv_packed[1])]
            )
        if layer.kv_scales is not None:
            observations.extend(
                [("kv_scales[0]", layer.kv_scales[0]), ("kv_scales[1]", layer.kv_scales[1])]
            )
        if layer.indexer_cache is not None:
            observations.append(("indexer_cache", layer.indexer_cache))
        training_kv = layer.kv_cache_layout in TRAINING_QSA_LAYOUTS
        for field_name, obs in observations:
            obs_path = f"{base}.{field_name}"
            if obs.storage_kind != "live":
                _add_issue(
                    issues,
                    TENSOR_OBSERVATION_UNVERIFIED,
                    f"{obs_path}.storage_kind",
                    "metadata-only TensorObservation is not strict-valid",
                )
            if obs.device != expected_device:
                _add_issue(
                    issues,
                    CACHE_DEVICE_MISMATCH,
                    f"{obs_path}.device",
                    f"expected device {expected_device}, got {obs.device}",
                )
            needs_contiguous = training_kv or (
                field_name == "indexer_cache"
                and layer.indexer_cache_layout in ("training_recorded", "fp8_recorded")
                and training_kv
            )
            if needs_contiguous and not obs.is_contiguous:
                _add_issue(
                    issues,
                    CACHE_DEVICE_MISMATCH,
                    f"{obs_path}.is_contiguous",
                    "training QSA/indexer tensors must be contiguous",
                )
        if layer.kv_cache_layout in PAGED_QSA_LAYOUTS and layer.used_pages is None:
            _add_issue(
                issues,
                CACHE_OCCUPANCY_MISSING,
                f"{base}.used_pages",
                "paged QSA cache requires observed used_pages",
            )


def _validate_ple_cache(
    cache: PLECacheReadback, topology: RuntimeTopologyReadback, issues: list[RuntimeProvenanceIssue]
) -> None:
    expected_device = f"cuda:{topology.device_index}"
    if not cache.complete or len(cache.layers) != 1:
        _add_issue(issues, PLE_CACHE_INCOMPLETE, "ple_cache", "PLE cache must contain layer 2")
        if not cache.layers:
            return
    layer = cache.layers[0]
    base = "ple_cache.layers[0]"
    if not layer.frozen:
        _add_issue(issues, PLE_NOT_FROZEN, f"{base}.frozen", "PLE table must be frozen")
    ple_axis = topology.groups["ple"]
    if ple_axis.size > 1:
        if layer.placement != "ple_parallel":
            _add_issue(
                issues,
                PLE_PLACEMENT_MISMATCH,
                f"{base}.placement",
                "PLE group size>1 requires placement ple_parallel",
            )
        if layer.shard_count != ple_axis.size or layer.shard_index != ple_axis.rank:
            _add_issue(
                issues,
                PLE_SHARD_MISMATCH,
                f"{base}.shard_count",
                "ple_parallel shard_count/shard_index must match topology ple group",
            )
    else:
        if (
            layer.placement in ("pinned_host", "safetensors_stream")
            or layer.placement == "ple_parallel"
        ):
            if layer.shard_count != 1 or layer.shard_index != 0:
                _add_issue(
                    issues,
                    PLE_SHARD_MISMATCH,
                    f"{base}.shard_count",
                    "PLE group size 1 requires shard_count=1 shard_index=0",
                )
    if layer.placement == "pinned_host":
        if (
            layer.table is None
            or layer.table_metadata_source != "loaded_tensor"
            or layer.table.device != "cpu"
        ):
            _add_issue(
                issues,
                PLE_PLACEMENT_MISMATCH,
                f"{base}.placement",
                "pinned_host requires CPU loaded_tensor table",
            )
    elif layer.placement == "ple_parallel":
        if layer.table is None or layer.table_metadata_source != "loaded_tensor":
            _add_issue(
                issues,
                PLE_PLACEMENT_MISMATCH,
                f"{base}.placement",
                "ple_parallel requires loaded_tensor table",
            )
        elif layer.table.device != expected_device:
            _add_issue(
                issues,
                PLE_PLACEMENT_MISMATCH,
                f"{base}.table.device",
                f"ple_parallel table must live on {expected_device}",
            )
        if PLE_SHARD_COUNT % layer.shard_count != 0:
            _add_issue(
                issues,
                PLE_SHARD_MISMATCH,
                f"{base}.shard_count",
                "PLE shard_count must divide 128",
            )
    elif layer.placement == "safetensors_stream":
        if layer.table is not None or layer.table_metadata_source not in (
            "safetensors_header",
            "loader_state",
        ):
            _add_issue(
                issues,
                PLE_PLACEMENT_MISMATCH,
                f"{base}.placement",
                "safetensors_stream requires table None and header/loader_state source",
            )
    if layer.storage_dtype == "fp8":
        if not is_valid_namespaced_recipe_id(layer.storage_quant_rounding_id):
            _add_issue(
                issues,
                OPERATOR_QUANT_RECIPE_UNKNOWN,
                f"{base}.storage_quant_rounding_id",
                "FP8 PLE recipe ID is malformed or placeholder/reference",
            )
        else:
            _add_issue(
                issues,
                PROFILE_UNSUPPORTED_V1,
                f"{base}.storage_dtype",
                "FP8 PLE storage is recorded but unsupported in v1 strict",
            )
    # conv_state device/metadata/contiguity
    conv = layer.conv_state
    if conv.storage_kind != "live":
        _add_issue(
            issues,
            TENSOR_OBSERVATION_UNVERIFIED,
            f"{base}.conv_state.storage_kind",
            "metadata-only TensorObservation is not strict-valid",
        )
    if conv.device != expected_device:
        _add_issue(
            issues,
            CACHE_DEVICE_MISMATCH,
            f"{base}.conv_state.device",
            f"expected device {expected_device}, got {conv.device}",
        )
    if not conv.is_contiguous:
        _add_issue(
            issues,
            CACHE_DEVICE_MISMATCH,
            f"{base}.conv_state.is_contiguous",
            "PLE conv_state must be contiguous",
        )
    if layer.table is not None:
        table = layer.table
        if table.storage_kind != "live":
            _add_issue(
                issues,
                TENSOR_OBSERVATION_UNVERIFIED,
                f"{base}.table.storage_kind",
                "metadata-only TensorObservation is not strict-valid",
            )
        if not table.is_contiguous:
            _add_issue(
                issues,
                CACHE_DEVICE_MISMATCH,
                f"{base}.table.is_contiguous",
                "PLE table must be contiguous",
            )
    slots = layer.active_slots
    if (
        slots is None
        or list(slots) != sorted(set(slots))
        or any(slot < 0 or slot >= layer.slots for slot in slots)
    ):
        _add_issue(
            issues,
            CACHE_OCCUPANCY_MISSING,
            f"{base}.active_slots",
            "PLE active_slots must be observed, sorted, unique, and in [0, slots)",
        )


# --- PART4 ---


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
# Derived from the single field map so new split fields (for example accumulator
# dtype) can never be omitted from actual-plan extraction/conflict detection.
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


def _validate_split_plan_mapping(mapping: Mapping[str, Any], path: str) -> dict[str, Any]:
    plan = _parse_split_plan_fields(mapping, path)
    _validate_normalized_split_plan(
        plan, path, has_boundary_evidence="actual_split_boundaries" in mapping
    )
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
    if plan_active:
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
        if plan.get("fallback") and plan.get("fallback_reason"):
            if plan["fallback_reason"] not in split_policy.fallback_reasons:
                conflicts.append(
                    (
                        OPERATOR_SPLIT_MISMATCH,
                        "source split fallback reason is missing from "
                        "split_policy.fallback_reasons",
                    )
                )
    else:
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
        if "fallback" in plan:
            compare("fallback", split_policy.fallback)
            if plan.get("fallback") and plan.get("fallback_reason"):
                if plan["fallback_reason"] not in split_policy.fallback_reasons:
                    conflicts.append(
                        (
                            OPERATOR_SPLIT_MISMATCH,
                            "source split fallback reason is missing from "
                            "split_policy.fallback_reasons",
                        )
                    )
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
            if not entry.fallback or not set(sp.fallback_reasons).issubset(
                set(entry.fallback_reasons)
            ):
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
            if not entry.fallback or not set(sp.fallback_reasons).issubset(
                set(entry.fallback_reasons)
            ):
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
                    allow = QWEN4_QUALIFIED_SPLIT_PLAN_BACKENDS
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


def _aux_has_fallback(aux: Mapping[str, str]) -> bool:
    for key, value in aux.items():
        low_key = key.lower()
        toks = set(_key_tokens(key))
        fallback_like = (
            "fallback" in toks or low_key.endswith("_fallback") or low_key.endswith(".fallback")
        )
        low_value = value.strip().lower()
        if low_value in {"fallback", "fallback_used", "used_fallback"}:
            return True
        if fallback_like and low_value not in {"false", "0", "no", "off", "[]"}:
            return True
    return False


def _validate_aux_fallback(
    aux: Mapping[str, str], op_path: str, issues: list[RuntimeProvenanceIssue]
) -> None:
    for key, value in aux.items():
        low_key = key.lower()
        toks = set(_key_tokens(key))
        fallback_like = (
            "fallback" in toks or low_key.endswith("_fallback") or low_key.endswith(".fallback")
        )
        low_value = value.strip().lower()
        bad = low_value in {"fallback", "fallback_used", "used_fallback"}
        if fallback_like and low_value not in {"false", "0", "no", "off", "[]"}:
            bad = True
        if bad:
            _add_issue(
                issues,
                OPERATOR_FALLBACK,
                f"{op_path}.auxiliary_evidence.{key}",
                "fallback-like auxiliary evidence must be false",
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
    catalog = QWEN4_QUALIFIED_OPERATOR_IDS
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


def _aux_sequence_backend_direct(segments: tuple[str, ...]) -> bool:
    relative = _strip_aux_source_prefix(segments)
    if len(relative) < 3 or relative[:2] != ("execution", "sequences"):
        return False
    rest = list(relative[2:])
    while rest and rest[0].isdigit():
        rest.pop(0)
    return rest in (["actual_backend"], ["operator", "actual_backend"])


def _validate_aux_scalar_backend_aliases(
    aux: Mapping[str, str],
    *,
    op_path: str,
    issues: list[RuntimeProvenanceIssue],
) -> None:
    """Apply the raw scalar backend alias consistency rule to aux evidence."""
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
        normalized_key = ".".join(segments)
        tail = segments[-1] if segments else ""
        if any(
            part in _BACKEND_EVIDENCE_TAILS or part == "core_actual_backends"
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
        kind: str | None = None
        if normalized_key == "operator_readback.backend_id":
            kind = "component"
        elif tail == "actual_backend":
            relative = _strip_aux_source_prefix(segments)
            if relative == ("actual_backend",):
                kind = "direct"
            elif relative == ("execution", "actual_backend"):
                kind = "wrapper"
            elif relative in {
                ("operator", "actual_backend"),
                ("execution", "operator", "actual_backend"),
            }:
                kind = "direct"
            elif _aux_sequence_backend_direct(segments):
                # Packed-sequence per-row backend evidence is same-level direct evidence.
                kind = "direct"
            elif len(segments) == 2 and segments[0] in {
                "registry",
                "vllm",
                "megatron",
                "vime",
                "operator_readback",
            }:
                kind = "direct"
            elif normalized_key == "operator_readback.provenance.actual_backend":
                kind = "direct"
            else:
                kind = "component"
        elif tail == "gemm_backend":
            relative = _strip_aux_source_prefix(segments)
            kind = (
                "gemm"
                if relative in {("gemm_backend",), ("execution", "gemm_backend")}
                else "component"
            )
        elif tail == "backend_id":
            if "capability" in segments[:-1]:
                kind = "direct"
            elif len(segments) == 2 and segments[0] in {
                "registry",
                "vllm",
                "megatron",
                "vime",
            }:
                kind = "direct"
            elif normalized_key in {"backend_id", "operator_readback.provenance.backend_id"}:
                kind = "direct"
            else:
                kind = "component"
        elif tail in _BACKEND_EVIDENCE_TAILS:
            # implementation_reference / concrete_implementation / factory_reference /
            # concrete_backend must not carry reference/placeholder identities.
            kind = "component"
        if kind is None:
            continue
        path = f"{op_path}.auxiliary_evidence.{aux_key}"
        if not aux_value.strip():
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
        if lowered in {"false", "0", "no", "off"}:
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
            if lowered_value not in {"false", "0", "no", "off"}:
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
    _validate_aux_scalar_backend_aliases(aux, op_path=op_path, issues=issues)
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
    # Route target/implementation, including flattened provenance target paths.
    for aux_key, target in aux.items():
        normalized_key = normalize_field_key(aux_key)
        if normalized_key in {
            "semantic.target",
            "dispatch.target",
            "operator_readback.target",
        } or normalize_field_segments(aux_key)[-1:] == ("target",):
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
        elif phase in lm_forbidden or phase in observed:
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


# --- PART5 ---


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
    if value is None:
        return True
    if isinstance(value, bool):
        return not value
    if isinstance(value, str):
        text = value.strip().lower()
        return text == "" or text in {"false", "0", "no", "off"}
    if isinstance(value, (int, float)):
        return value == 0
    if isinstance(value, (list, tuple, Mapping)):
        return len(value) == 0
    return False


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
        values = ", ".join(sorted(raw_scalar_values | aux_scalar_values))
        raise ValueError(f"conflicting scalar actual backend evidence: {values}")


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
_AUX_SOURCE_SINGLE_PREFIXES = frozenset({"registry", "vllm", "megatron", "vime"})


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


def _strip_aux_source_prefix(segments: tuple[str, ...]) -> tuple[str, ...]:
    if len(segments) >= 2 and segments[:2] == ("operator_readback", "provenance"):
        return segments[2:]
    if segments and segments[0] in _AUX_SOURCE_SINGLE_PREFIXES:
        return segments[1:]
    return segments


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


_BACKEND_EVIDENCE_TAILS = frozenset(
    {
        "actual_backend",
        "gemm_backend",
        "backend_id",
        "implementation_reference",
        "concrete_implementation",
        "factory_reference",
        "concrete_backend",
    }
)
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
                    part in _BACKEND_EVIDENCE_TAILS or part == "core_actual_backends"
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
                if tail in _BACKEND_EVIDENCE_TAILS:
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
    prior_rejections: list[str] = []
    raw_prior = prov.get("prior_rejections")
    if raw_prior is not None:
        if not isinstance(raw_prior, (list, tuple)) or any(
            not isinstance(item, str) for item in raw_prior
        ):
            raise ValueError("prior_rejections must be a list of strings")
        prior_rejections = list(raw_prior)
    reasons = set(nested_reasons)
    fallback = nested_fb
    if fallback_reason is not None:
        if not isinstance(fallback_reason, str) or not fallback_reason.strip():
            raise ValueError("fallback_reason must be a non-empty string")
        fallback = True
        reasons.add(fallback_reason)
    if fallback and source == "registry" and raw_prior:
        reasons.update(raw_prior)
    if fallback and not reasons:
        raise ValueError("fallback requires at least one fallback reason")
    resolved_target = _extract_dispatch_target(prov, target)
    phase_aux = _extract_phase_attestation(prov, phase_scope=phase_scope)
    extra_aux = _normalize_aux_optional(auxiliary_evidence)
    _validate_cross_source_evidence_conflicts(prov, extra_aux)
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
    standard = standard or _aux_has_standard_attention({**base_aux, **extra_aux})
    _apply_readback_domain(
        base_aux,
        role=role,
        readback_domain=readback_domain,
        source_producer=source_producer,
        standard_detected=standard,
    )
    aux = _merge_aux_parts(base_aux, extra_aux)
    _validate_adapter_split_plan_evidence(split, source_split_plans, aux)
    entry = Qwen4OperatorEntry(
        requested_backend=requested,
        actual_backend=actual,
        platform=platform,
        kernel_id=kernel_id,
        schedule_id=schedule_id,
        accumulator_dtype=acc,
        quant_scale_rounding_id=quant_scale_rounding_id,
        split_policy=split,
        fallback=fallback,
        fallback_reasons=tuple(sorted(reasons)),
        prior_rejections=tuple(sorted(set(prior_rejections))),
        production_ready=prod_flag,
        reference_only=ref_flag,
        layer_scope=layer_scope,
        phase_scope=phase_scope,
        callsite_scope=callsite_scope,
        auxiliary_evidence=aux,
    )
    _assert_phase_aux_serializable(entry, op_path="operator")
    return OperatorReadbackRecord(key, entry)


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
    try:
        actual, actual_source = extract_actual_backend(prov, role=role)
    except ValueError as exc:
        if "does not contain a resolvable actual backend" not in str(exc):
            raise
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
    prior_rejections: list[str] = []
    raw_prior = prov.get("prior_rejections")
    if raw_prior is not None:
        if not isinstance(raw_prior, (list, tuple)) or any(
            not isinstance(item, str) for item in raw_prior
        ):
            raise ValueError("prior_rejections must be a list of strings")
        prior_rejections = list(raw_prior)
    reasons = set(nested_reasons)
    fallback = nested_fb
    if fallback_reason is not None:
        if not isinstance(fallback_reason, str) or not fallback_reason.strip():
            raise ValueError("fallback_reason must be a non-empty string")
        fallback = True
        reasons.add(fallback_reason)
    if fallback and raw_prior:
        reasons.update(raw_prior)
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
    extra_aux = _normalize_aux_optional(auxiliary_evidence)
    _validate_cross_source_evidence_conflicts(prov, extra_aux)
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
    standard = standard or _aux_has_standard_attention({**base_aux, **extra_aux})
    _apply_readback_domain(
        base_aux,
        role=role,
        readback_domain=readback_domain,
        source_producer=source_producer,
        standard_detected=standard,
    )
    aux = _merge_aux_parts(base_aux, extra_aux)
    _validate_adapter_split_plan_evidence(split, source_split_plans, aux)
    entry = Qwen4OperatorEntry(
        requested_backend=requested_backend,
        actual_backend=actual,
        platform=platform,
        kernel_id=kernel_id,
        schedule_id=schedule_id,
        accumulator_dtype=acc,
        quant_scale_rounding_id=quant_scale_rounding_id,
        split_policy=split,
        fallback=fallback,
        fallback_reasons=tuple(sorted(reasons)),
        prior_rejections=tuple(sorted(set(prior_rejections))),
        production_ready=prod_flag,
        reference_only=ref_flag,
        layer_scope=layer_scope,
        phase_scope=phase_scope,
        callsite_scope=callsite_scope,
        auxiliary_evidence=aux,
    )
    _assert_phase_aux_serializable(entry, op_path="operator")
    return OperatorReadbackRecord(key, entry)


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
    except Exception:
        return False


def _default_rocm_mfma_probe() -> bool:
    import torch

    if not torch.cuda.is_available():
        return False
    try:
        from rl_engine.backends.shared.triton.gemm.det_gemm import _device_arch

        if _device_arch(torch.cuda.current_device()) != "gfx942":
            return False
    except Exception:
        return False
    try:
        from rl_engine.ops.gemm import det_gemm as gemm

        backend = getattr(gemm, "det_gemm_backend", None)
        return bool(callable(backend) and backend() == "triton_mfma")
    except Exception:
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
    if isinstance(fallback_reasons, str) or not isinstance(fallback_reasons, Sequence):
        raise ValueError("fallback_reasons must be a sequence of strings")
    if any(not isinstance(item, str) for item in fallback_reasons):
        raise ValueError("fallback_reasons must be strings")
    from rl_engine.ops.gemm import det_gemm as gemm

    actual = gemm.det_gemm_backend_id()
    helper_reason = gemm.det_gemm_fallback_reason()
    if not isinstance(actual, str) or not actual.strip():
        raise ValueError("det_gemm_backend_id() returned an invalid backend ID")
    reasons = {item for item in fallback_reasons if item}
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
    standard = standard or _aux_has_standard_attention({**base_aux, **extra_aux})
    _apply_readback_domain(
        base_aux,
        role=role,
        readback_domain=readback_domain,
        source_producer=source_producer,
        standard_detected=standard,
    )
    aux = _merge_aux_parts(base_aux, extra_aux)
    entry = Qwen4OperatorEntry(
        requested_backend=requested_backend,
        actual_backend=actual,
        platform=platform,
        kernel_id=kernel_id,
        schedule_id=schedule_id,
        accumulator_dtype=acc,
        quant_scale_rounding_id=quant_scale_rounding_id,
        split_policy=split,
        fallback=effective_fallback,
        fallback_reasons=tuple(sorted(reasons)),
        prior_rejections=(),
        production_ready=prod_flag,
        reference_only=ref_flag,
        layer_scope=layer_scope,
        phase_scope=phase_scope,
        callsite_scope=callsite_scope,
        auxiliary_evidence=aux,
    )
    return OperatorReadbackRecord(key, entry)


# --- PART6 ---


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
            aux["split.plan_backend"] = next(iter(backends))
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
    allow = QWEN4_QUALIFIED_SPLIT_PLAN_BACKENDS
    values = allow.get(platform, ()) if isinstance(allow, Mapping) else ()
    if not values:
        raise ValueError("no qualified split plan backends published for platform")
    if backend not in values:
        raise ValueError("split plan backend is not in qualified platform allowlist")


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
        split = SplitPolicyReadback(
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
    standard = standard or _aux_has_standard_attention({**base_aux, **extra_aux})
    _apply_readback_domain(
        base_aux,
        role=role,
        readback_domain=readback_domain,
        source_producer=source_producer,
        standard_detected=standard,
    )
    aux = _merge_aux_parts(base_aux, extra_aux)
    entry = Qwen4OperatorEntry(
        requested_backend=requested_backend,
        actual_backend=actual_backend,
        platform=platform,
        kernel_id=kernel_id,
        schedule_id=schedule_id,
        accumulator_dtype=acc,
        quant_scale_rounding_id=quant_scale_rounding_id,
        split_policy=split,
        fallback=plan_fallback,
        fallback_reasons=(plan_reason,) if plan_fallback and plan_reason else (),
        prior_rejections=(),
        production_ready=prod_flag,
        reference_only=ref_flag,
        layer_scope=layer_scope,
        phase_scope=phase_scope,
        callsite_scope=callsite_scope,
        auxiliary_evidence=aux,
    )
    return OperatorReadbackRecord(key, entry)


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
    standard = standard or _aux_has_standard_attention({**base_aux, **extra_aux})
    _apply_readback_domain(
        base_aux,
        role=role,
        readback_domain=readback_domain,
        source_producer=source_producer,
        standard_detected=standard,
    )
    aux = _merge_aux_parts(base_aux, extra_aux)
    entry = Qwen4OperatorEntry(
        requested_backend=requested_backend,
        actual_backend=instance_backend,
        platform=platform,
        kernel_id=kernel_id,
        schedule_id=schedule_id,
        accumulator_dtype=acc,
        quant_scale_rounding_id=quant_scale_rounding_id,
        split_policy=split,
        fallback=fallback,
        fallback_reasons=fallback_reasons,
        prior_rejections=prior_rejections,
        production_ready=prod_flag,
        reference_only=ref_flag,
        layer_scope=layer_scope,
        phase_scope=phase_scope,
        callsite_scope=callsite_scope,
        auxiliary_evidence=aux,
    )
    return OperatorReadbackRecord(key, entry)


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
    catalog = QWEN4_QUALIFIED_OPERATOR_IDS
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


__all__ = [
    "ALL_LAYER_IDS",
    "SpLayoutReadback",
    "SplitPolicyReadback",
    "TensorObservation",
    "TopologyAxisReadback",
    "RuntimeTopologyReadback",
    "RuntimeProvenanceIssue",
    "HeadShardingReadback",
    "canonical_json",
    "canonical_sp_layout_sha256",
    "validate_kv_recipe_id",
    "ALL_ROLES",
    "ATEN_PROVIDER_POLICY",
    "ATenProviderIdentity",
    "CALLSITE_CATALOG",
    "GDN_CONV_CHANNEL_ORDERS",
    "GDN_CONV_LAYOUTS",
    "GDNCacheReadback",
    "GDNLayerReadback",
    "GDN_LAYER_IDS",
    "GDN_RECURRENT_LAYOUTS",
    "NULL_ACCUMULATOR_ROLES",
    "OFFICIAL_GDN_IDS",
    "OFFICIAL_PHASES",
    "OFFICIAL_QSA_IDS",
    "OperatorReadbackRecord",
    "PLE_PLACEMENTS",
    "PLE_LAYER_ID",
    "PLECacheReadback",
    "PLELayerReadback",
    "PHASE_SUFFIXED_ROLES",
    "QSA_AXIS_ORDER_BY_LAYOUT",
    "QSACacheReadback",
    "QSALayerReadback",
    "QSA_LAYER_IDS",
    "QWEN4_KV_FP4_RECIPE_ID",
    "QWEN4_OPERATOR_PROVENANCE_SCHEMA",
    "QWEN4_QUALIFIED_OPERATOR_IDS",
    "QWEN4_QUALIFIED_SPLIT_PLAN_BACKENDS",
    "QWEN4_RUNTIME_PROVENANCE_SCHEMA",
    "QualifiedOperatorIdentity",
    "Qwen4ModelIdentityReadback",
    "Qwen4OperatorEntry",
    "Qwen4PrecisionSummary",
    "Qwen4ProvenanceVerdict",
    "Qwen4RuntimeProvenance",
    "ROLE_SCOPES",
    "SCOPE_LAYERS",
    "SPLIT_CAPABLE_ROLES",
    "aggregate_role_readbacks",
    "assert_qwen4_runtime_provenance",
    "derive_precision_summary",
    "operator_backend_from_attention_plan",
    "operator_backend_from_dispatch_provenance",
    "operator_backend_from_gemm_backend",
    "operator_backend_from_operator_readback",
    "operator_backend_from_semantic_instance",
    "ple_table_geometry",
    "validate_qwen4_runtime_provenance",
]

# Export issue-code constants too.
for _issue_name in (
    "MODEL_IDENTITY_UNPINNED",
    "PROFILE_UNSUPPORTED_V1",
    "TOPOLOGY_TRANSPORT",
    "TOPOLOGY_MEMBERSHIP",
    "TOPOLOGY_SP_LAYOUT",
    "TENSOR_OBSERVATION_UNVERIFIED",
    "GDN_CACHE_INCOMPLETE",
    "QSA_CACHE_INCOMPLETE",
    "PLE_CACHE_INCOMPLETE",
    "PLE_NOT_FROZEN",
    "PLE_PLACEMENT_MISMATCH",
    "PLE_SHARD_MISMATCH",
    "OPERATOR_ROLE_MISSING",
    "OPERATOR_ROLE_UNEXPECTED",
    "OPERATOR_ROLE_CONFLICT",
    "OPERATOR_PHASE_MISMATCH",
    "OPERATOR_LAYER_SCOPE",
    "OPERATOR_LAYER_COVERAGE",
    "OPERATOR_DOMAIN_MISMATCH",
    "OPERATOR_QSA_EVIDENCE",
    "OPERATOR_FALLBACK",
    "OPERATOR_NOT_PRODUCTION_READY",
    "OPERATOR_REFERENCE_ONLY",
    "OPERATOR_PLACEHOLDER",
    "OPERATOR_POLICY_INVALID",
    "OPERATOR_POLICY_MISMATCH",
    "OPERATOR_PLATFORM_MISMATCH",
    "OPERATOR_ROUTE_MISMATCH",
    "OPERATOR_ACCUMULATOR_DTYPE",
    "OPERATOR_SPLIT_KIND_MISMATCH",
    "OPERATOR_SPLIT_AUTO",
    "OPERATOR_SPLIT_REQUESTED_MISSING",
    "OPERATOR_SPLIT_MISMATCH",
    "OPERATOR_SPLIT_BOUNDARIES",
    "OPERATOR_SPLIT_DOWNCAST",
    "OPERATOR_QUANT_RECIPE_MISMATCH",
    "OPERATOR_QUANT_RECIPE_UNKNOWN",
    "HEAD_SHARDING_MISMATCH",
    "CACHE_DEVICE_MISMATCH",
    "CACHE_OCCUPANCY_MISSING",
):
    __all__.append(_issue_name)
