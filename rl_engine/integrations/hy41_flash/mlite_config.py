# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Hy4.1-flash Megatron-Lite configuration & layer-plan parser (RFC #1408 row 23, I1).

Parses both flat text (``HYV4FlashForCausalLM``) and nested multimodal release
(``HYV4FlashForConditionalGeneration`` with nested ``text_config``) HuggingFace
configs into a validated :class:`Hy41FlashConfig` covering F4 (``SSWW``),
F12 (``SSWWWSWWWSWW``), and full 42-layer release layouts.

Fail-closed invariants:
- Rejects non-``hy_v4_flash`` model types (never falls back to DeepSeek-V4).
- Preserves 1-based ``engram_layer_ids`` (e.g. ``[2, 12, 22, 32]``) for hash seeding
  while mapping once to 0-based decoder layer indices ``{1, 11, 21, 31}``.
- Rejects double-decremented Engram IDs, swapped sparse/SWA ``rope_theta``,
  mismatched ``layer_types``/``mlp_layer_types`` counts, or disabled FP32 LM head.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

CONTRACT = "hy41-i1-mlite-config-v1"
HY41_MODEL_TYPE = "hy_v4_flash"
HY41_MLITE_MODEL_NAME = "hy41_flash"
HY41_MLITE_IMPL = "lite"

_SPARSE_ATTN_TYPES = frozenset({"deepseek_sparse_attention", "indexed_attention"})
_SWA_ATTN_TYPES = frozenset({"sliding_attention"})
_VALID_ATTN_TYPES = _SPARSE_ATTN_TYPES | _SWA_ATTN_TYPES
_VALID_MLP_TYPES = frozenset({"dense", "sparse"})


class Hy41ModelProtocolError(ValueError):
    """Fail-closed configuration, checkpoint, or protocol violation for Hy4.1-flash."""


@dataclass(frozen=True)
class Hy41LayerSpec:
    """Typed per-layer execution layout for one Hy4.1-flash decoder block."""

    layer_idx: int  # 0-based decoder layer index
    attention_type: str  # "indexed_attention" or "sliding_attention"
    mlp_type: str  # "dense" or "sparse"
    num_attention_heads: int
    num_key_value_heads: int
    qk_nope_head_dim: int
    qk_rope_head_dim: int
    v_head_dim: int
    rope_theta: float
    mrope_section: tuple[int, int, int]
    mrope_interleaved: bool
    has_engram: bool
    engram_layer_id_1based: int | None

    @property
    def qk_head_dim(self) -> int:
        return self.qk_nope_head_dim + self.qk_rope_head_dim

    @property
    def is_swa(self) -> bool:
        return self.attention_type == "sliding_attention"

    @property
    def is_sparse(self) -> bool:
        return self.attention_type == "indexed_attention"

    @property
    def is_dense_mlp(self) -> bool:
        return self.mlp_type == "dense"


def _canonical_attn_type(raw: str) -> str:
    if raw in _SPARSE_ATTN_TYPES:
        return "indexed_attention"
    if raw in _SWA_ATTN_TYPES:
        return "sliding_attention"
    raise Hy41ModelProtocolError(
        f"Unsupported Hy4.1-flash layer_type={raw!r}; expected one of {sorted(_VALID_ATTN_TYPES)}"
    )


def _extract_text_dict(raw: Mapping[str, Any]) -> tuple[dict[str, Any], bool]:
    """Return ``(text_config_dict, is_vl_wrapper)`` after strict ``hy_v4_flash`` validation."""
    outer_type = raw.get("model_type")
    if outer_type != HY41_MODEL_TYPE:
        raise Hy41ModelProtocolError(
            f"Expected model_type={HY41_MODEL_TYPE!r}, got {outer_type!r} "
            "(refusing fallback to DeepSeek-V4 or other architectures)"
        )
    nested = raw.get("text_config")
    if nested is not None:
        if not isinstance(nested, Mapping):
            raise Hy41ModelProtocolError("text_config must be a mapping")
        nested_type = nested.get("model_type", HY41_MODEL_TYPE)
        if nested_type != HY41_MODEL_TYPE:
            raise Hy41ModelProtocolError(
                f"Expected text_config.model_type={HY41_MODEL_TYPE!r}, got {nested_type!r}"
            )
        merged = dict(nested)
        # Preserve top-level tie_word_embeddings / architectures metadata if absent inside text.
        merged.setdefault("tie_word_embeddings", raw.get("tie_word_embeddings", False))
        merged.setdefault("architectures", raw.get("architectures", []))
        return merged, True
    return dict(raw), False


def _parse_rope_params(
    text: Mapping[str, Any],
) -> tuple[float, float, tuple[int, int, int], bool]:
    rope_params = text.get("rope_parameters") or {}
    sparse_cfg = (
        rope_params.get("deepseek_sparse_attention") or rope_params.get("indexed_attention") or {}
    )
    swa_cfg = rope_params.get("sliding_attention") or {}
    sparse_theta = float(sparse_cfg.get("rope_theta", text.get("rope_theta", 10_000_000.0)))
    swa_theta = float(swa_cfg.get("rope_theta", 10_000.0))
    if sparse_theta <= 0.0 or swa_theta <= 0.0:
        raise Hy41ModelProtocolError(
            f"rope_theta must be positive: sparse={sparse_theta}, swa={swa_theta}"
        )
    if sparse_theta < swa_theta:
        raise Hy41ModelProtocolError(
            f"Swapped sparse/SWA rope_theta detected: sparse={sparse_theta} < swa={swa_theta} "
            "(expected sparse 1e7 > SWA 1e4)"
        )
    raw_section = sparse_cfg.get("mrope_section") or swa_cfg.get("mrope_section") or [12, 10, 10]
    if (
        sparse_cfg.get("mrope_section") is not None
        and swa_cfg.get("mrope_section") is not None
        and tuple(int(v) for v in sparse_cfg["mrope_section"])
        != tuple(int(v) for v in swa_cfg["mrope_section"])
    ):
        raise Hy41ModelProtocolError(
            "Conflicting mrope_section between sparse and SWA rope_parameters"
        )
    section = tuple(int(v) for v in raw_section)
    if len(section) != 3 or any(v <= 0 for v in section):
        raise Hy41ModelProtocolError(f"Invalid mrope_section={section!r}; expected 3 positive ints")
    if (
        "mrope_interleaved" in sparse_cfg
        and "mrope_interleaved" in swa_cfg
        and bool(sparse_cfg["mrope_interleaved"]) != bool(swa_cfg["mrope_interleaved"])
    ):
        raise Hy41ModelProtocolError(
            "Conflicting mrope_interleaved between sparse and SWA rope_parameters"
        )
    interleaved = bool(sparse_cfg.get("mrope_interleaved", swa_cfg.get("mrope_interleaved", True)))
    return sparse_theta, swa_theta, (section[0], section[1], section[2]), interleaved


def _opt_int(mapping: Mapping[str, Any], *keys: str, default: int) -> int:
    for key in keys:
        val = mapping.get(key)
        if val is not None:
            return int(val)
    return int(default)


def _opt_float(mapping: Mapping[str, Any], *keys: str, default: float) -> float:
    for key in keys:
        val = mapping.get(key)
        if val is not None:
            return float(val)
    return float(default)


def _opt_bool(mapping: Mapping[str, Any], *keys: str, default: bool) -> bool:
    for key in keys:
        val = mapping.get(key)
        if val is not None:
            return bool(val)
    return bool(default)


@dataclass
class Hy41FlashConfig:
    """Validated Hy4.1-flash text decoder config for Megatron-Lite (RFC #1408 row 23)."""

    vocab_size: int
    hidden_size: int
    intermediate_size: int
    moe_intermediate_size: int
    routed_expert_hidden_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    swa_num_attention_heads: int
    q_lora_rank: int
    kv_lora_rank: int
    qk_nope_head_dim: int
    qk_rope_head_dim: int
    v_head_dim: int
    swa_qk_nope_head_dim: int
    swa_qk_rope_head_dim: int
    swa_v_head_dim: int
    layer_types: tuple[str, ...]
    mlp_layer_types: tuple[str, ...]
    n_routed_experts: int
    n_shared_experts: int
    num_experts_per_tok: int
    routed_scaling_factor: float = 3.998
    norm_topk_prob: bool = True
    n_group: int = 1
    topk_group: int = 1
    swiglu_limit: float = 10.0
    sliding_window: int = 512
    index_topk: int = 2048
    index_head_dim: int = 128
    index_n_heads: int = 16
    compressed_indexer_compress_ratio: int = 4
    compressed_indexer_group_topk: int = 512
    enable_ihc: bool = True
    hc_mult: int = 4
    hc_magnitude: float = 2.0
    hc_eps: float = 1e-6
    gated_mla: bool = True
    learnable_sink: bool = True
    sandwich_norm: bool = True
    enable_lm_head_fp32: bool = True
    engram_layer_ids: tuple[int, ...] = ()
    engram_max_ngram_size: int = 3
    engram_n_embed_per_ngram: int = 128
    engram_n_head_per_ngram: int = 8
    engram_layer_head_vocab_sizes: dict[str, tuple[tuple[int, ...], ...]] = field(
        default_factory=dict
    )
    engram_pad_id: int = 0
    engram_seed: int = 0
    engram_lookup_table_size: int | None = None
    max_position_embeddings: int = 8192
    rms_norm_eps: float = 1e-5
    tie_word_embeddings: bool = False
    sparse_rope_theta: float = 10_000_000.0
    swa_rope_theta: float = 10_000.0
    mrope_section: tuple[int, int, int] = (12, 10, 10)
    mrope_interleaved: bool = True
    is_vl_wrapper: bool = False
    fixture_note: str | None = None
    model_type: str = HY41_MODEL_TYPE

    def __post_init__(self) -> None:
        if self.model_type != HY41_MODEL_TYPE:
            raise Hy41ModelProtocolError(
                f"Hy41FlashConfig requires model_type={HY41_MODEL_TYPE!r}, got {self.model_type!r}"
            )
        if self.num_hidden_layers < 1:
            raise Hy41ModelProtocolError(
                f"num_hidden_layers must be >= 1, got {self.num_hidden_layers}"
            )
        if len(self.layer_types) != self.num_hidden_layers:
            raise Hy41ModelProtocolError(
                f"layer_types length ({len(self.layer_types)}) != "
                f"num_hidden_layers ({self.num_hidden_layers})"
            )
        if len(self.mlp_layer_types) != self.num_hidden_layers:
            raise Hy41ModelProtocolError(
                f"mlp_layer_types length ({len(self.mlp_layer_types)}) != "
                f"num_hidden_layers ({self.num_hidden_layers})"
            )
        self.layer_types = tuple(_canonical_attn_type(lt) for lt in self.layer_types)
        for mt in self.mlp_layer_types:
            if mt not in _VALID_MLP_TYPES:
                raise Hy41ModelProtocolError(f"Unsupported mlp_layer_type={mt!r}")
        if self.hc_mult < 1:
            raise Hy41ModelProtocolError(f"hc_mult must be >= 1, got {self.hc_mult}")
        if not self.enable_lm_head_fp32:
            raise Hy41ModelProtocolError(
                "Hy4.1-flash requires enable_lm_head_fp32=True for training/rollout parity"
            )
        for flag_name in ("enable_ihc", "gated_mla", "learnable_sink", "sandwich_norm"):
            if not getattr(self, flag_name):
                raise Hy41ModelProtocolError(
                    f"Hy4.1-flash native model requires {flag_name}=True; got False"
                )
        if self.n_group != 1 or self.topk_group != 1:
            raise Hy41ModelProtocolError(
                f"Hy4.1-flash native router requires n_group=1 and topk_group=1, "
                f"got n_group={self.n_group}, topk_group={self.topk_group}"
            )
        if self.sliding_window < 1:
            raise Hy41ModelProtocolError(f"sliding_window must be >= 1, got {self.sliding_window}")
        if self.swiglu_limit <= 0.0:
            raise Hy41ModelProtocolError(f"swiglu_limit must be > 0, got {self.swiglu_limit}")
        if self.rms_norm_eps <= 0.0:
            raise Hy41ModelProtocolError(f"rms_norm_eps must be > 0, got {self.rms_norm_eps}")
        if self.compressed_indexer_compress_ratio < 1:
            raise Hy41ModelProtocolError(
                f"compressed_indexer_compress_ratio must be >= 1, "
                f"got {self.compressed_indexer_compress_ratio}"
            )
        if self.index_topk < 1 or self.compressed_indexer_group_topk < 1:
            raise Hy41ModelProtocolError(
                f"index_topk ({self.index_topk}) and compressed_indexer_group_topk "
                f"({self.compressed_indexer_group_topk}) must be >= 1"
            )
        if (
            self.index_topk
            != self.compressed_indexer_group_topk * self.compressed_indexer_compress_ratio
        ):
            raise Hy41ModelProtocolError(
                f"index_topk ({self.index_topk}) must equal "
                f"compressed_indexer_group_topk ({self.compressed_indexer_group_topk}) * "
                f"compressed_indexer_compress_ratio ({self.compressed_indexer_compress_ratio})"
            )
        expected_rope = 2 * sum(self.mrope_section)
        if self.qk_rope_head_dim != expected_rope:
            raise Hy41ModelProtocolError(
                f"qk_rope_head_dim ({self.qk_rope_head_dim}) != "
                f"2 * sum(mrope_section) ({expected_rope})"
            )
        if self.swa_qk_rope_head_dim != expected_rope:
            raise Hy41ModelProtocolError(
                f"swa_qk_rope_head_dim ({self.swa_qk_rope_head_dim}) != "
                f"2 * sum(mrope_section) ({expected_rope})"
            )
        if self.num_experts_per_tok < 1 or self.num_experts_per_tok > self.n_routed_experts:
            raise Hy41ModelProtocolError(
                f"Invalid num_experts_per_tok={self.num_experts_per_tok} "
                f"for n_routed_experts={self.n_routed_experts}"
            )
        if self.engram_lookup_table_size is None:
            self.engram_lookup_table_size = self.vocab_size
        if self.engram_layer_ids:
            if self.engram_max_ngram_size < 2:
                raise Hy41ModelProtocolError(
                    f"engram_max_ngram_size must be >= 2, got {self.engram_max_ngram_size}"
                )
            if self.engram_n_head_per_ngram < 1:
                raise Hy41ModelProtocolError(
                    f"engram_n_head_per_ngram must be >= 1, got {self.engram_n_head_per_ngram}"
                )
            if (
                self.engram_n_embed_per_ngram < self.engram_n_head_per_ngram
                or self.engram_n_embed_per_ngram % self.engram_n_head_per_ngram != 0
            ):
                raise Hy41ModelProtocolError(
                    f"engram_n_embed_per_ngram ({self.engram_n_embed_per_ngram}) must be a "
                    f"positive multiple of engram_n_head_per_ngram ({self.engram_n_head_per_ngram})"
                )
            if self.engram_lookup_table_size < 1 or not (
                0 <= self.engram_pad_id < self.engram_lookup_table_size
            ):
                raise Hy41ModelProtocolError(
                    f"engram_pad_id ({self.engram_pad_id}) must lie in "
                    f"[0, engram_lookup_table_size={self.engram_lookup_table_size})"
                )
        # Validate 1-based Engram layer IDs (reject 0 / double-decremented / out-of-range).
        seen_engram: set[int] = set()
        expected_orders = self.engram_max_ngram_size - 1
        for lid in self.engram_layer_ids:
            if lid < 1 or lid > self.num_hidden_layers:
                raise Hy41ModelProtocolError(
                    f"engram_layer_ids must be 1-based in [1, {self.num_hidden_layers}], "
                    f"got {lid} (check for double-decrement bug)"
                )
            if lid in seen_engram:
                raise Hy41ModelProtocolError(f"Duplicate engram_layer_id={lid}")
            seen_engram.add(lid)
            orders = self.engram_layer_head_vocab_sizes.get(str(lid))
            if orders is None:
                raise Hy41ModelProtocolError(
                    f"Missing engram_layer_head_vocab_sizes entry for 1-based layer {lid}"
                )
            if len(orders) != expected_orders or any(
                len(order) != self.engram_n_head_per_ngram or any(p < 1 for p in order)
                for order in orders
            ):
                raise Hy41ModelProtocolError(
                    f"Invalid engram_layer_head_vocab_sizes[{lid!r}]: expected "
                    f"{expected_orders} orders of {self.engram_n_head_per_ngram} positive primes"
                )

    @property
    def engram_zero_based_indices(self) -> tuple[int, ...]:
        """Map 1-based ``engram_layer_ids`` once to 0-based decoder layer indices."""
        return tuple(lid - 1 for lid in self.engram_layer_ids)

    @property
    def layer_specs(self) -> tuple[Hy41LayerSpec, ...]:
        engram_map = {lid - 1: lid for lid in self.engram_layer_ids}
        specs: list[Hy41LayerSpec] = []
        for idx in range(self.num_hidden_layers):
            atype = self.layer_types[idx]
            is_swa = atype == "sliding_attention"
            specs.append(
                Hy41LayerSpec(
                    layer_idx=idx,
                    attention_type=atype,
                    mlp_type=self.mlp_layer_types[idx],
                    num_attention_heads=(
                        self.swa_num_attention_heads if is_swa else self.num_attention_heads
                    ),
                    num_key_value_heads=(
                        self.swa_num_attention_heads if is_swa else self.num_key_value_heads
                    ),
                    qk_nope_head_dim=(
                        self.swa_qk_nope_head_dim if is_swa else self.qk_nope_head_dim
                    ),
                    qk_rope_head_dim=(
                        self.swa_qk_rope_head_dim if is_swa else self.qk_rope_head_dim
                    ),
                    v_head_dim=self.swa_v_head_dim if is_swa else self.v_head_dim,
                    rope_theta=self.swa_rope_theta if is_swa else self.sparse_rope_theta,
                    mrope_section=self.mrope_section,
                    mrope_interleaved=self.mrope_interleaved,
                    has_engram=(idx in engram_map),
                    engram_layer_id_1based=engram_map.get(idx),
                )
            )
        return tuple(specs)

    @property
    def is_shrunk_fixture(self) -> bool:
        return self.fixture_note is not None or self.num_hidden_layers != 42

    def config_fingerprint(self) -> str:
        """Deterministic SHA-256 fingerprint of architecture-defining fields."""
        payload = {
            "model_type": self.model_type,
            "vocab_size": self.vocab_size,
            "hidden_size": self.hidden_size,
            "num_hidden_layers": self.num_hidden_layers,
            "layer_types": list(self.layer_types),
            "mlp_layer_types": list(self.mlp_layer_types),
            "heads": [self.num_attention_heads, self.swa_num_attention_heads],
            "dims": [
                self.q_lora_rank,
                self.kv_lora_rank,
                self.qk_nope_head_dim,
                self.qk_rope_head_dim,
                self.v_head_dim,
                self.routed_expert_hidden_size,
                self.intermediate_size,
                self.moe_intermediate_size,
            ],
            "moe": [self.n_routed_experts, self.n_shared_experts, self.num_experts_per_tok],
            "engram_layer_ids": list(self.engram_layer_ids),
            "hc_mult": self.hc_mult,
            "rope_thetas": [self.sparse_rope_theta, self.swa_rope_theta],
        }
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()

    @classmethod
    def from_hf_dict(cls, raw: Mapping[str, Any]) -> Hy41FlashConfig:
        text, is_vl = _extract_text_dict(raw)
        num_layers = int(text["num_hidden_layers"])
        layer_types = tuple(text["layer_types"])
        mlp_raw = text.get("mlp_layer_types")
        if mlp_raw is None:
            first_k = int(text.get("first_k_dense_replace", 1))
            mlp_types = tuple(["dense"] * first_k + ["sparse"] * (num_layers - first_k))
        else:
            mlp_types = tuple(mlp_raw)

        sparse_theta, swa_theta, mrope_section, mrope_interleaved = _parse_rope_params(text)

        # Support both release key names (`engram_*`) and Transformers #50903 names (`ple_*`).
        raw_engram_ids = text.get("engram_layer_ids")
        if raw_engram_ids is None:
            raw_engram_ids = text.get("ple_layer_ids") or []
        engram_ids = tuple(int(v) for v in raw_engram_ids)

        raw_vocab_map = (
            text.get("engram_layer_head_vocab_sizes")
            or text.get("ple_layer_head_vocab_sizes")
            or {}
        )
        vocab_map = {
            str(k): tuple(tuple(int(p) for p in order) for order in orders)
            for k, orders in raw_vocab_map.items()
        }

        routed_latent = _opt_int(
            text, "routed_expert_hidden_size", "moe_hidden_size", default=int(text["hidden_size"])
        )
        n_routed = _opt_int(text, "n_routed_experts", "num_local_experts", default=512)
        num_attn_heads = int(text["num_attention_heads"])
        qk_nope = int(text["qk_nope_head_dim"])
        qk_rope = int(text["qk_rope_head_dim"])
        v_dim = int(text["v_head_dim"])

        return cls(
            vocab_size=int(text["vocab_size"]),
            hidden_size=int(text["hidden_size"]),
            intermediate_size=int(text["intermediate_size"]),
            moe_intermediate_size=int(text["moe_intermediate_size"]),
            routed_expert_hidden_size=routed_latent,
            num_hidden_layers=num_layers,
            num_attention_heads=num_attn_heads,
            num_key_value_heads=_opt_int(text, "num_key_value_heads", default=num_attn_heads),
            swa_num_attention_heads=_opt_int(
                text, "swa_num_attention_heads", default=num_attn_heads
            ),
            q_lora_rank=int(text["q_lora_rank"]),
            kv_lora_rank=int(text["kv_lora_rank"]),
            qk_nope_head_dim=qk_nope,
            qk_rope_head_dim=qk_rope,
            v_head_dim=v_dim,
            swa_qk_nope_head_dim=_opt_int(text, "swa_qk_nope_head_dim", default=qk_nope),
            swa_qk_rope_head_dim=_opt_int(text, "swa_qk_rope_head_dim", default=qk_rope),
            swa_v_head_dim=_opt_int(text, "swa_v_head_dim", default=v_dim),
            layer_types=layer_types,
            mlp_layer_types=mlp_types,
            n_routed_experts=n_routed,
            n_shared_experts=_opt_int(text, "n_shared_experts", default=1),
            num_experts_per_tok=int(text["num_experts_per_tok"]),
            routed_scaling_factor=_opt_float(text, "routed_scaling_factor", default=3.998),
            norm_topk_prob=_opt_bool(text, "norm_topk_prob", default=True),
            n_group=_opt_int(text, "n_group", default=1),
            topk_group=_opt_int(text, "topk_group", default=1),
            swiglu_limit=_opt_float(text, "swiglu_limit", default=10.0),
            sliding_window=_opt_int(text, "sliding_window", default=512),
            index_topk=_opt_int(text, "index_topk", default=2048),
            index_head_dim=_opt_int(
                text, "index_head_dim", "compressed_indexer_head_dim", default=128
            ),
            index_n_heads=_opt_int(
                text, "index_n_heads", "compressed_indexer_num_attention_heads", default=16
            ),
            compressed_indexer_compress_ratio=_opt_int(
                text, "compressed_indexer_compress_ratio", "index_kpool", default=4
            ),
            compressed_indexer_group_topk=_opt_int(
                text, "compressed_indexer_group_topk", default=512
            ),
            enable_ihc=_opt_bool(text, "enable_ihc", default=True),
            hc_mult=_opt_int(text, "hc_mult", default=4),
            hc_magnitude=_opt_float(text, "hc_magnitude", default=2.0),
            hc_eps=_opt_float(text, "hc_eps", default=1e-6),
            gated_mla=_opt_bool(text, "gated_mla", default=True),
            learnable_sink=_opt_bool(text, "learnable_sink", default=True),
            sandwich_norm=_opt_bool(text, "sandwich_norm", default=True),
            enable_lm_head_fp32=_opt_bool(text, "enable_lm_head_fp32", default=True),
            engram_layer_ids=engram_ids,
            engram_max_ngram_size=_opt_int(text, "engram_max_ngram_size", "ngram_size", default=3),
            engram_n_embed_per_ngram=_opt_int(
                text, "engram_n_embed_per_ngram", "ple_embed_dim_per_ngram", default=128
            ),
            engram_n_head_per_ngram=_opt_int(
                text, "engram_n_head_per_ngram", "heads_per_ngram", default=8
            ),
            engram_layer_head_vocab_sizes=vocab_map,
            engram_pad_id=_opt_int(text, "engram_pad_id", "ple_pad_id", default=0),
            engram_seed=_opt_int(text, "engram_seed", "seed", default=0),
            engram_lookup_table_size=_opt_int(
                text,
                "engram_lookup_table_size",
                "ple_lookup_table_size",
                default=int(text["vocab_size"]),
            ),
            max_position_embeddings=_opt_int(text, "max_position_embeddings", default=8192),
            rms_norm_eps=_opt_float(text, "rms_norm_eps", default=1e-5),
            tie_word_embeddings=_opt_bool(text, "tie_word_embeddings", default=False),
            sparse_rope_theta=sparse_theta,
            swa_rope_theta=swa_theta,
            mrope_section=mrope_section,
            mrope_interleaved=mrope_interleaved,
            is_vl_wrapper=is_vl,
            fixture_note=raw.get("rl_kernel_fixture"),
        )

    @classmethod
    def from_hf(cls, source: str | Path | Mapping[str, Any]) -> Hy41FlashConfig:
        """Load from a checkpoint directory, ``config.json`` path, dict, or HF config object."""
        if isinstance(source, Mapping):
            return cls.from_hf_dict(source)
        if hasattr(source, "to_dict") and callable(source.to_dict):
            return cls.from_hf_dict(source.to_dict())
        path = Path(source)
        cfg_path = path / "config.json" if path.is_dir() else path
        if not cfg_path.is_file():
            raise FileNotFoundError(f"Hy4.1-flash config.json not found at {cfg_path}")
        return cls.from_hf_dict(json.loads(cfg_path.read_text(encoding="utf-8")))


__all__ = [
    "CONTRACT",
    "HY41_MLITE_IMPL",
    "HY41_MLITE_MODEL_NAME",
    "HY41_MODEL_TYPE",
    "Hy41FlashConfig",
    "Hy41LayerSpec",
    "Hy41ModelProtocolError",
]
