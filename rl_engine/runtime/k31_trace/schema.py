# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Schema and Kimi-K3.1-Pro architectural contracts for RFC #924 item 06.

Defines the per-layer/per-token operator trace envelope covering:
  - training vs rollout implementation IDs and numeric profiles
  - tensor dtype, shape, and quantization / dequantization provenance
  - reduction / split order contracts
  - selected top-16 MoE experts and top-2048 DSA key provenance
  - KDA / DSA cache layout and hit/miss provenance
  - requested vs actual implementation and strict fail-closed fallback checks
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal, Sequence

# Pinned Kimi-K3.1-Pro architectural constants (RFC #924 Section 2).
K31_MODEL_ID = "moonshotai/Kimi-K3.1-Pro"
K31_NUM_LAYERS = 93
K31_NUM_KDA_LAYERS = 69
K31_NUM_DSA_LAYERS = 24
K31_DENSE_FIRST_LAYERS = 1
K31_HIDDEN_SIZE = 7168
K31_VOCAB_SIZE = 160000
K31_MAX_POSITION_EMBEDDINGS = 1048576
K31_NUM_ROUTED_EXPERTS = 896
K31_NUM_EXPERTS_PER_TOK = 16
K31_NUM_SHARED_EXPERTS = 2
K31_INDEX_NUM_HEADS = 32
K31_INDEX_HEAD_DIM = 128
K31_INDEX_TOPK = 2048
K31_ATTNRES_BLOCK_SIZE = 12

TRACE_SCHEMA_VERSION = "k31-operator-trace-v1"

# Canonical #872 operator groups mapped to Kimi-K3.1-Pro decoder layers.
VALID_OP_GROUPS = frozenset(
    {
        "embedding",
        "norm",
        "attention",
        "indexer_topk",
        "router",
        "moe_mlp",
        "dense_mlp",
        "lora",
        "attnres",
        "lm_head_logp",
    }
)

VALID_ROLES = frozenset({"train", "rollout"})
VALID_LAYER_KINDS = frozenset({"kda", "dsa", "global"})


class K31TraceError(RuntimeError):
    """Base error raised by Kimi-K3.1 operator trace validation."""


class StrictFallbackViolationError(K31TraceError):
    """Raised in strict mode when an operator silently falls back."""


class StaleArchitectureError(K31TraceError):
    """Raised when a trace schedule does not match Kimi-K3.1-Pro (e.g., stale K3)."""


def default_k31_layer_schedule() -> tuple[str, ...]:
    """Canonical 93-layer interleaved schedule: 69 KDA + 24 Gated DSA.

    Places one Gated DSA layer every 4 layers starting at index 3 (3, 7, ...,
    91 -> 23 layers) plus the final layer 92, yielding 24 DSA and 69 KDA
    layers. Callers with a pinned HF config may pass the exact checkpoint
    schedule to :func:`validate_k31_layer_schedule`.
    """
    schedule = ["kda"] * K31_NUM_LAYERS
    dsa_indices = list(range(3, K31_NUM_LAYERS - 1, 4)) + [K31_NUM_LAYERS - 1]
    for idx in dsa_indices:
        schedule[idx] = "dsa"
    return tuple(schedule)


def validate_k31_layer_schedule(
    layer_schedule: Sequence[str],
    *,
    allow_reduced_fixture: bool = False,
) -> tuple[str, ...]:
    """Validate layer schedule against Kimi-K3.1-Pro; fail closed on stale K3 layouts.

    A full-model schedule must have 93 layers with exactly 69 KDA and 24 DSA
    layers. A reduced fixture (for 4-layer or >=13-layer AttnRes-boundary
    validation) must contain both ``kda`` and ``dsa`` layers and no unknown
    layer kinds.
    """
    normalized = tuple(str(k).lower() for k in layer_schedule)
    if not normalized:
        raise StaleArchitectureError("Empty layer schedule is invalid for Kimi-K3.1-Pro")
    unknown = set(normalized) - {"kda", "dsa"}
    if unknown:
        raise StaleArchitectureError(
            f"Unsupported layer kinds for Kimi-K3.1-Pro (stale K3/MLA-only?): {sorted(unknown)}"
        )
    n_kda = sum(1 for k in normalized if k == "kda")
    n_dsa = sum(1 for k in normalized if k == "dsa")
    if allow_reduced_fixture:
        if n_kda == 0 or n_dsa == 0:
            raise StaleArchitectureError(
                f"Reduced K3.1 fixture must include both KDA and DSA layers "
                f"(got kda={n_kda}, dsa={n_dsa})"
            )
        return normalized
    if (
        len(normalized) != K31_NUM_LAYERS
        or n_kda != K31_NUM_KDA_LAYERS
        or n_dsa != K31_NUM_DSA_LAYERS
    ):
        raise StaleArchitectureError(
            f"Expected Kimi-K3.1-Pro 93-layer schedule (69 KDA / 24 DSA), "
            f"got {len(normalized)} layers ({n_kda} KDA / {n_dsa} DSA)"
        )
    return normalized


@dataclass(frozen=True)
class QuantProvenance:
    """Quantization / dequantization and accumulation contract at an op boundary."""

    weight_dtype: str = "bf16"
    activation_dtype: str = "bf16"
    accum_dtype: str = "fp32"
    epilogue_dtype: str = "bf16"
    scale_format: str = "none"
    group_size: int = 0
    dequant_order: str = "none"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "QuantProvenance":
        return cls(**data)


@dataclass(frozen=True)
class CacheProvenance:
    """State/KV cache layout and prefix-cache hit/miss provenance."""

    cache_kind: str = "none"
    layout: str = "none"
    hit_status: str = "na"
    prefix_hit_tokens: int = 0
    total_seq_tokens: int = 0
    num_slots: int = 0
    state_digest: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CacheProvenance":
        return cls(**data)


@dataclass(frozen=True)
class RoutingProvenance:
    """Selected expert IDs (MoE top-16/896) or DSA top-2048 key provenance."""

    selection_kind: str = "none"  # "moe_top16", "dsa_top2048", or "none"
    top_k: int = 0
    universe_size: int = 0
    tie_break_order: str = "score_desc_id_asc"
    replay_mode: str = "none"  # "none" or "r3_replay"
    indices_digest: str = ""
    weights_digest: str = ""
    per_token_indices_hash: Sequence[int] = ()

    def to_dict(self) -> dict[str, Any]:
        d = vars(self).copy()
        d["per_token_indices_hash"] = list(self.per_token_indices_hash)
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "RoutingProvenance":
        payload = dict(data)
        payload["per_token_indices_hash"] = tuple(payload.get("per_token_indices_hash", ()))
        return cls(**payload)


@dataclass(frozen=True)
class FallbackProvenance:
    """Requested vs actual implementation and fallback provenance."""

    requested_impl: str
    actual_impl: str
    fallback_occurred: bool = False
    fallback_reason: str = ""
    strict_mode: bool = True

    def validate(self) -> None:
        if self.strict_mode and (self.fallback_occurred or self.requested_impl != self.actual_impl):
            raise StrictFallbackViolationError(
                f"Strict mode forbids fallback: requested={self.requested_impl!r}, "
                f"actual={self.actual_impl!r}, reason={self.fallback_reason!r}"
            )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "FallbackProvenance":
        return cls(**data)


@dataclass(frozen=True)
class OperatorTraceEvent:
    """Single audited operator boundary in a Kimi-K3.1-Pro execution trace."""

    seq_idx: int
    layer_idx: int
    layer_kind: str
    op_group: str
    op_name: str
    role: Literal["train", "rollout"]
    impl_id: str
    numeric_profile: str
    dtype: str
    shape: tuple[int, ...]
    split_order: str
    tensor_digest: str
    row_fingerprints: Sequence[int] = ()
    quant: QuantProvenance = field(default_factory=QuantProvenance)
    cache: CacheProvenance = field(default_factory=CacheProvenance)
    routing: RoutingProvenance = field(default_factory=RoutingProvenance)
    fallback: FallbackProvenance | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "seq_idx": self.seq_idx,
            "layer_idx": self.layer_idx,
            "layer_kind": self.layer_kind,
            "op_group": self.op_group,
            "op_name": self.op_name,
            "role": self.role,
            "impl_id": self.impl_id,
            "numeric_profile": self.numeric_profile,
            "dtype": self.dtype,
            "shape": list(self.shape),
            "split_order": self.split_order,
            "tensor_digest": self.tensor_digest,
            "row_fingerprints": list(self.row_fingerprints),
            "quant": self.quant.to_dict(),
            "cache": self.cache.to_dict(),
            "routing": self.routing.to_dict(),
            "fallback": None if self.fallback is None else self.fallback.to_dict(),
            "extra": dict(self.extra),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "OperatorTraceEvent":
        fb = data.get("fallback")
        return cls(
            seq_idx=int(data["seq_idx"]),
            layer_idx=int(data["layer_idx"]),
            layer_kind=str(data["layer_kind"]),
            op_group=str(data["op_group"]),
            op_name=str(data["op_name"]),
            role=data["role"],
            impl_id=str(data["impl_id"]),
            numeric_profile=str(data["numeric_profile"]),
            dtype=str(data["dtype"]),
            shape=tuple(int(s) for s in data["shape"]),
            split_order=str(data["split_order"]),
            tensor_digest=str(data["tensor_digest"]),
            row_fingerprints=tuple(int(v) for v in data.get("row_fingerprints", ())),
            quant=QuantProvenance.from_dict(data["quant"]),
            cache=CacheProvenance.from_dict(data["cache"]),
            routing=RoutingProvenance.from_dict(data["routing"]),
            fallback=None if fb is None else FallbackProvenance.from_dict(fb),
            extra=dict(data.get("extra", {})),
        )


@dataclass
class K31TraceEnvelope:
    """Complete per-run Kimi-K3.1 operator trace envelope."""

    role: Literal["train", "rollout"]
    policy_version: str
    model_id: str = K31_MODEL_ID
    schema_version: str = TRACE_SCHEMA_VERSION
    platform: str = "cuda"
    strict_mode: bool = True
    layer_schedule: tuple[str, ...] = field(default_factory=default_k31_layer_schedule)
    events: list[OperatorTraceEvent] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "model_id": self.model_id,
            "role": self.role,
            "policy_version": self.policy_version,
            "platform": self.platform,
            "strict_mode": self.strict_mode,
            "layer_schedule": list(self.layer_schedule),
            "metadata": dict(self.metadata),
            "events": [e.to_dict() for e in self.events],
        }

    @classmethod
    def from_dict(
        cls, data: dict[str, Any], *, allow_reduced_fixture: bool = False
    ) -> "K31TraceEnvelope":
        if data.get("schema_version") != TRACE_SCHEMA_VERSION:
            raise K31TraceError("Unsupported K3.1 trace schema_version")
        if data.get("model_id") != K31_MODEL_ID:
            raise StaleArchitectureError("Unsupported K3.1 trace model_id")
        if data.get("role") not in VALID_ROLES:
            raise K31TraceError("Invalid K3.1 trace role")
        schedule = validate_k31_layer_schedule(
            data.get("layer_schedule", ()), allow_reduced_fixture=allow_reduced_fixture
        )
        return cls(
            schema_version=str(data["schema_version"]),
            model_id=str(data["model_id"]),
            role=data["role"],
            policy_version=str(data["policy_version"]),
            platform=str(data.get("platform", "cuda")),
            strict_mode=bool(data.get("strict_mode", True)),
            layer_schedule=schedule,
            metadata=dict(data.get("metadata", {})),
            events=[OperatorTraceEvent.from_dict(e) for e in data.get("events", [])],
        )
