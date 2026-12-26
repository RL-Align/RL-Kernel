# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Kimi-K3.1-Pro model configuration and exact parameter-key schema (RFC #924 #05).

Provides :class:`KimiK31Config`, per-layer role inspection (:class:`KimiK31LayerRole`),
AttnRes block-of-12 boundaries (:class:`AttnResBlockSpec`), and exact parameter-key
generation/hashing grounded in ``moonshotai/Kimi-K3.1-Pro@80aff651`` (``release_config.json``
and the 497,340-key ``model.safetensors.index.json``).
"""

from __future__ import annotations

import functools
import hashlib
import json
import pathlib
import re
from dataclasses import dataclass
from typing import Any, Iterable, Iterator, Literal, TypeGuard

ARCH_FINGERPRINT_SCHEMA_VERSION = "kimi_k31.arch_fingerprint.v1"
PINNED_FULL_KEYSET_SHA256 = "3257558a340509e135f32e617db9c2aa7436619583c5da7b789943eac2b18d19"

OFFICIAL_NUM_HIDDEN_LAYERS = 93
OFFICIAL_DSA_LAYERS_1BASED: tuple[int, ...] = (
    4,
    8,
    12,
    16,
    20,
    24,
    28,
    32,
    36,
    40,
    44,
    48,
    52,
    56,
    60,
    64,
    68,
    72,
    76,
    80,
    84,
    88,
    92,
    93,
)
OFFICIAL_KDA_LAYERS_1BASED: tuple[int, ...] = tuple(
    i for i in range(1, OFFICIAL_NUM_HIDDEN_LAYERS + 1) if i not in OFFICIAL_DSA_LAYERS_1BASED
)

OFFICIAL_QUANT_TARGETS: tuple[str, ...] = ("Linear",)
OFFICIAL_QUANT_IGNORE: tuple[str, ...] = (
    r"re:.*self_attn.*",
    r"re:.*shared_experts.*",
    r"re:.*mlp\.(gate|up|gate_up|down)_proj.*",
    r"re:.*block_sparse_moe\.gate$",
    r"re:.*block_sparse_moe\.routed_expert_(up|down)_proj.*",
    r"re:.*lm_head.*",
    r"re:.*vision_tower.*",
    r"re:.*mm_projector.*",
)

_TOP_LEVEL_TEXT_KEYS: tuple[str, ...] = (
    "language_model.model.embed_tokens.weight",
    "language_model.model.norm.weight",
    "language_model.model.output_attn_res_norm.weight",
    "language_model.model.output_attn_res_proj.weight",
    "language_model.lm_head.weight",
)

_LAYER_NORM_ATTNRES_SUFFIXES: tuple[str, ...] = (
    "input_layernorm.weight",
    "post_attention_layernorm.weight",
    "self_attention_res_norm.weight",
    "self_attention_res_proj.weight",
    "mlp_res_norm.weight",
    "mlp_res_proj.weight",
)

_KDA_ATTN_SUFFIXES: tuple[str, ...] = (
    "self_attn.A_log",
    "self_attn.b_proj.weight",
    "self_attn.dt_bias",
    "self_attn.f_a_proj.weight",
    "self_attn.f_b_proj.weight",
    "self_attn.g_proj.weight",
    "self_attn.k_conv1d.weight",
    "self_attn.k_proj.weight",
    "self_attn.o_norm.weight",
    "self_attn.o_proj.weight",
    "self_attn.q_conv1d.weight",
    "self_attn.q_proj.weight",
    "self_attn.v_conv1d.weight",
    "self_attn.v_proj.weight",
)

_GATED_MLA_SUFFIXES: tuple[str, ...] = (
    "self_attn.g_proj.weight",
    "self_attn.kv_a_layernorm.weight",
    "self_attn.kv_a_proj_with_mqa.weight",
    "self_attn.kv_b_proj.weight",
    "self_attn.o_proj.weight",
    "self_attn.q_a_layernorm.weight",
    "self_attn.q_a_proj.weight",
    "self_attn.q_b_proj.weight",
)

_DSA_INDEXER_SUFFIXES: tuple[str, ...] = (
    "self_attn.indexer.k_norm.bias",
    "self_attn.indexer.k_norm.weight",
    "self_attn.indexer.weights_proj.weight",
    "self_attn.indexer.wk.weight",
    "self_attn.indexer.wq_b.weight",
)

_DENSE_MLP_SUFFIXES: tuple[str, ...] = (
    "mlp.down_proj.weight",
    "mlp.gate_proj.weight",
    "mlp.up_proj.weight",
)

_MOE_SHARED_AND_ROUTER_SUFFIXES: tuple[str, ...] = (
    "block_sparse_moe.gate.e_score_correction_bias",
    "block_sparse_moe.gate.weight",
    "block_sparse_moe.routed_expert_down_proj.weight",
    "block_sparse_moe.routed_expert_norm.weight",
    "block_sparse_moe.routed_expert_up_proj.weight",
    "block_sparse_moe.shared_experts.down_proj.weight",
    "block_sparse_moe.shared_experts.gate_proj.weight",
    "block_sparse_moe.shared_experts.up_proj.weight",
)

_MM_PROJECTOR_KEYS: tuple[str, ...] = (
    "mm_projector.post_norm.weight",
    "mm_projector.proj.0.weight",
    "mm_projector.proj.2.weight",
)

_VISION_TOP_KEYS: tuple[str, ...] = (
    "vision_tower.encoder.final_layernorm.weight",
    "vision_tower.patch_embed.pos_emb.weight",
    "vision_tower.patch_embed.proj.weight",
)

_VISION_BLOCK_SUFFIXES: tuple[str, ...] = (
    "mlp.fc0.weight",
    "mlp.fc1.weight",
    "norm0.weight",
    "norm1.weight",
    "wo.weight",
    "wqkv.weight",
)

_PACKAGE_DIR = pathlib.Path(__file__).resolve().parent
_RELEASE_CONFIG_PATH = _PACKAGE_DIR / "release_config.json"


class ArchFingerprintError(ValueError):
    """Fail-closed exception raised on Kimi-K3.1-Pro architecture or key-schema drift."""

    def __init__(
        self,
        reason_code: str,
        message: str,
        *,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(f"[{reason_code}] {message}")
        self.reason_code = reason_code
        self.details: dict[str, Any] = dict(details) if details is not None else {}


@dataclass(frozen=True)
class KimiK31LayerRole:
    """Resolved per-layer attention, MLP, and AttnRes block role."""

    layer_idx: int  # 0-based (0..92), matching safetensors parameter keys
    layer_number: int  # 1-based (1..93), matching config.json layer lists
    attention_type: Literal["kda", "gated_dsa"]
    mlp_type: Literal["dense", "latent_moe"]
    attn_res_block_id: int
    is_attn_res_block_end: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "layer_idx": self.layer_idx,
            "layer_number": self.layer_number,
            "attention_type": self.attention_type,
            "mlp_type": self.mlp_type,
            "attn_res_block_id": self.attn_res_block_id,
            "is_attn_res_block_end": self.is_attn_res_block_end,
        }


@dataclass(frozen=True)
class AttnResBlockSpec:
    """One block-of-12 Attention-Residual partition."""

    block_id: int
    start_layer_idx: int  # inclusive 0-based
    end_layer_idx: int  # inclusive 0-based
    num_layers: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "block_id": self.block_id,
            "start_layer_idx": self.start_layer_idx,
            "end_layer_idx": self.end_layer_idx,
            "num_layers": self.num_layers,
        }


@dataclass(frozen=True)
class QuantizationContractSpec:
    """Pinned compressed-tensors MXFP4 quantization contract for routed experts."""

    quant_method: str
    format: str
    quantization_status: str
    targets: tuple[str, ...]
    ignore: tuple[str, ...]
    group_size: int
    num_bits: int
    scale_dtype: str
    symmetric: bool
    weight_type: str
    dynamic: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "quant_method": self.quant_method,
            "format": self.format,
            "quantization_status": self.quantization_status,
            "targets": list(self.targets),
            "ignore": list(self.ignore),
            "group_size": self.group_size,
            "num_bits": self.num_bits,
            "scale_dtype": self.scale_dtype,
            "symmetric": self.symmetric,
            "weight_type": self.weight_type,
            "dynamic": self.dynamic,
        }


def _canonical_json(obj: Any) -> str:
    try:
        return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ArchFingerprintError(
            "invalid_config_json",
            f"Config value is not valid finite JSON: {exc}",
        ) from exc


@functools.lru_cache(maxsize=1)
def _load_release_config_text() -> str:
    return _RELEASE_CONFIG_PATH.read_text(encoding="utf-8")


def load_release_config_dict() -> dict[str, Any]:
    """Load a fresh copy of the pinned ``release_config.json`` from the package directory."""
    data = json.loads(_load_release_config_text())
    if not isinstance(data, dict):
        raise ArchFingerprintError(
            "invalid_config_json",
            f"Expected JSON object in {_RELEASE_CONFIG_PATH}.",
        )
    return data


@functools.lru_cache(maxsize=1)
def _pinned_quantization_canonical_json() -> str:
    release = json.loads(_load_release_config_text())
    return _canonical_json(release["text_config"]["quantization_config"])


def _is_strict_int(value: Any) -> TypeGuard[int]:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_strict_number(value: Any) -> TypeGuard[int | float]:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _require_exact_bool(obj: dict[str, Any], key: str, expected: bool, reason_code: str) -> bool:
    val = obj.get(key)
    if not isinstance(val, bool) or val is not expected:
        raise ArchFingerprintError(
            reason_code,
            f"Field '{key}' must be exact boolean {expected!r}, got {val!r}.",
            details={"field": key, "expected": expected, "actual": val},
        )
    return val


def _require_exact_int(obj: dict[str, Any], key: str, expected: int, reason_code: str) -> int:
    val = obj.get(key)
    if not _is_strict_int(val) or val != expected:
        raise ArchFingerprintError(
            reason_code,
            f"Field '{key}' must be exact integer {expected}, got {val!r}.",
            details={"field": key, "expected": expected, "actual": val},
        )
    return val


def _require_exact_str(obj: dict[str, Any], key: str, expected: str, reason_code: str) -> str:
    val = obj.get(key)
    if not isinstance(val, str) or val != expected:
        raise ArchFingerprintError(
            reason_code,
            f"Field '{key}' must be {expected!r}, got {val!r}.",
            details={"field": key, "expected": expected, "actual": val},
        )
    return val


def _require_exact_float(obj: dict[str, Any], key: str, expected: float, reason_code: str) -> float:
    val = obj.get(key)
    if not _is_strict_number(val) or float(val) != expected:
        raise ArchFingerprintError(
            reason_code,
            f"Field '{key}' must equal {expected!r}, got {val!r}.",
            details={"field": key, "expected": expected, "actual": val},
        )
    return float(val)


def _parse_int_list(obj: dict[str, Any], key: str, reason_code: str) -> tuple[int, ...]:
    raw = obj.get(key)
    if not isinstance(raw, list) or not all(_is_strict_int(v) for v in raw):
        raise ArchFingerprintError(
            reason_code,
            f"Field '{key}' must be a list of integers, got {raw!r}.",
            details={"field": key, "actual": raw},
        )
    return tuple(raw)


def _validate_quantization_subtree(text_cfg: dict[str, Any]) -> QuantizationContractSpec:
    qc = text_cfg.get("quantization_config")
    if not isinstance(qc, dict):
        raise ArchFingerprintError(
            "unsupported_quantization_config",
            "text_config.quantization_config must be a JSON object matching the pinned "
            "MXFP4 compressed-tensors contract.",
            details={"actual": qc},
        )
    actual_canonical = _canonical_json(qc)
    expected_canonical = _pinned_quantization_canonical_json()
    if actual_canonical != expected_canonical:
        raise ArchFingerprintError(
            "unsupported_quantization_config",
            "text_config.quantization_config does not match the pinned MXFP4 compressed-tensors "
            "contract (canonical JSON equality distinguishes booleans from numbers and rejects "
            "modified targets, ignore rules, extra groups, or dynamic quantization).",
            details={"actual": qc},
        )

    # Belt-and-suspenders: verify no ignore regex matches a routed expert module path.
    sample_expert_module = "language_model.model.layers.1.block_sparse_moe.experts.0.w1"
    for pattern in qc["ignore"]:
        if isinstance(pattern, str) and pattern.startswith("re:"):
            if re.search(pattern[3:], sample_expert_module) is not None:
                raise ArchFingerprintError(
                    "unsupported_quantization_config",
                    f"quantization_config.ignore pattern {pattern!r} excludes routed experts.",
                    details={"pattern": pattern, "sample_module": sample_expert_module},
                )

    g0 = qc["config_groups"]["group_0"]
    weights = g0["weights"]
    return QuantizationContractSpec(
        quant_method=str(qc["quant_method"]),
        format=str(qc["format"]),
        quantization_status=str(qc["quantization_status"]),
        targets=tuple(str(t) for t in g0["targets"]),
        ignore=tuple(str(p) for p in qc["ignore"]),
        group_size=int(weights["group_size"]),
        num_bits=int(weights["num_bits"]),
        scale_dtype=str(weights["scale_dtype"]),
        symmetric=bool(weights["symmetric"]),
        weight_type=str(weights["type"]),
        dynamic=bool(weights["dynamic"]),
    )


def compute_keyset_sha256(keys: Iterable[str]) -> str:
    """Compute SHA-256 over lexicographically sorted UTF-8 keys with one LF after each key."""
    digest = hashlib.sha256()
    for key in sorted(keys):
        digest.update((key + "\n").encode("utf-8"))
    return digest.hexdigest()


@dataclass(frozen=True)
class KimiK31Config:
    """Validated Kimi-K3.1-Pro model configuration (full 93-layer or reduced layer fixture)."""

    # Top-level
    architectures: tuple[str, ...]
    model_type: str
    tie_word_embeddings: bool
    # Text backbone
    text_architectures: tuple[str, ...]
    text_model_type: str
    vocab_size: int
    hidden_size: int
    num_hidden_layers: int
    rms_norm_eps: float
    max_position_embeddings: int
    # Hybrid attention schedule (1-based)
    kda_layers: tuple[int, ...]
    full_attn_layers: tuple[int, ...]
    dsa_layers: tuple[int, ...]
    # KDA
    kda_num_heads: int
    kda_head_dim: int
    kda_short_conv_kernel_size: int
    kda_gate_lower_bound: float
    kda_use_full_rank_gate: bool
    # Gated MLA
    num_attention_heads: int
    num_key_value_heads: int
    q_lora_rank: int
    kv_lora_rank: int
    qk_nope_head_dim: int
    qk_rope_head_dim: int
    v_head_dim: int
    mla_use_nope: bool
    mla_use_output_gate: bool
    # DSA Indexer
    index_num_heads: int
    index_head_dim: int
    index_topk: int
    index_rope_dim: int
    index_k_norm_type: str
    index_topk_freq: int
    index_skip_topk_offset: int
    # Dense first layer + Latent MoE
    first_k_dense_replace: int
    intermediate_size: int
    moe_layer_freq: int
    num_experts: int
    num_experts_per_token: int
    num_shared_experts: int
    moe_intermediate_size: int
    routed_expert_hidden_size: int
    latent_moe_use_norm: bool
    moe_router_activation_func: str
    moe_renormalize: bool
    routed_scaling_factor: float
    topk_method: str
    use_grouped_topk: bool
    num_expert_group: int
    topk_group: int
    # SiTU-GLU & AttnRes
    hidden_act: str
    activation_situ_beta: float
    activation_situ_linear_beta: float
    attn_res_block_size: int
    # Quantization
    quantization: QuantizationContractSpec
    # Vision (Phase B)
    vt_num_hidden_layers: int
    vt_hidden_size: int
    vt_num_attention_heads: int
    vt_intermediate_size: int
    patch_size: int

    @property
    def is_full_model(self) -> bool:
        return self.num_hidden_layers == OFFICIAL_NUM_HIDDEN_LAYERS and self.num_experts == 896

    @property
    def num_kda_layers(self) -> int:
        return len(self.kda_layers)

    @property
    def num_dsa_layers(self) -> int:
        return len(self.dsa_layers)

    @property
    def kda_layer_indices_0based(self) -> tuple[int, ...]:
        return tuple(n - 1 for n in self.kda_layers)

    @property
    def dsa_layer_indices_0based(self) -> tuple[int, ...]:
        return tuple(n - 1 for n in self.dsa_layers)

    @classmethod
    def from_release_config(cls) -> "KimiK31Config":
        """Build the authoritative 93-layer config from packaged ``release_config.json``."""
        return cls.from_dict(load_release_config_dict(), allow_reduced_fixture=False)

    @classmethod
    def from_dict(
        cls,
        d: dict[str, Any],
        *,
        allow_reduced_fixture: bool = False,
    ) -> "KimiK31Config":
        """Validate and construct a :class:`KimiK31Config` from a HuggingFace ``config.json`` dict.

        Fails closed on stale Kimi-K3 layouts, wrong dimensions/constants, or modified MXFP4
        quantization rules. When ``allow_reduced_fixture=True``, relaxes ONLY
        ``num_hidden_layers`` (exact prefix slice of the 93-layer schedule, 4 <= L < 93),
        preserving all original tensor shapes (including ``num_experts=896``).
        """
        return _parse_and_validate_config_dict(
            d,
            allow_reduced_fixture=allow_reduced_fixture,
            _allow_synthetic_expert_count=False,
        )

    @classmethod
    def _from_dict_synthetic_unit_test(cls, d: dict[str, Any]) -> "KimiK31Config":
        """Internal test-only constructor allowing reduced expert counts (e.g. 64 experts)."""
        return _parse_and_validate_config_dict(
            d,
            allow_reduced_fixture=True,
            _allow_synthetic_expert_count=True,
        )

    def layer_role(self, layer_idx: int) -> KimiK31LayerRole:
        """Return the resolved attention, MLP, and AttnRes block role for 0-based ``layer_idx``."""
        if not _is_strict_int(layer_idx) or layer_idx < 0 or layer_idx >= self.num_hidden_layers:
            raise ArchFingerprintError(
                "invalid_layer_index",
                f"layer_idx must be in [0, {self.num_hidden_layers}), got {layer_idx!r}.",
                details={"layer_idx": layer_idx, "num_hidden_layers": self.num_hidden_layers},
            )
        layer_number = layer_idx + 1
        attn_type: Literal["kda", "gated_dsa"] = (
            "gated_dsa" if layer_number in self.dsa_layers else "kda"
        )
        mlp_type: Literal["dense", "latent_moe"] = (
            "dense" if layer_idx < self.first_k_dense_replace else "latent_moe"
        )
        block_id = layer_idx // self.attn_res_block_size
        is_block_end = (
            layer_idx + 1
        ) % self.attn_res_block_size == 0 or layer_idx == self.num_hidden_layers - 1
        return KimiK31LayerRole(
            layer_idx=layer_idx,
            layer_number=layer_number,
            attention_type=attn_type,
            mlp_type=mlp_type,
            attn_res_block_id=block_id,
            is_attn_res_block_end=is_block_end,
        )

    def attn_res_blocks(self) -> tuple[AttnResBlockSpec, ...]:
        """Return all AttnRes block-of-12 spans covering ``0..num_hidden_layers-1``."""
        blocks: list[AttnResBlockSpec] = []
        bs = self.attn_res_block_size
        for block_id, start in enumerate(range(0, self.num_hidden_layers, bs)):
            end = min(start + bs - 1, self.num_hidden_layers - 1)
            blocks.append(
                AttnResBlockSpec(
                    block_id=block_id,
                    start_layer_idx=start,
                    end_layer_idx=end,
                    num_layers=end - start + 1,
                )
            )
        return tuple(blocks)

    def iter_expected_layer_keys(self, layer_idx: int) -> Iterator[str]:
        """Yield exact parameter keys expected for 0-based ``layer_idx``."""
        role = self.layer_role(layer_idx)
        prefix = f"language_model.model.layers.{layer_idx}."
        for suffix in _LAYER_NORM_ATTNRES_SUFFIXES:
            yield prefix + suffix
        if role.attention_type == "kda":
            for suffix in _KDA_ATTN_SUFFIXES:
                yield prefix + suffix
        else:
            for suffix in _GATED_MLA_SUFFIXES:
                yield prefix + suffix
            for suffix in _DSA_INDEXER_SUFFIXES:
                yield prefix + suffix
        if role.mlp_type == "dense":
            for suffix in _DENSE_MLP_SUFFIXES:
                yield prefix + suffix
        else:
            for suffix in _MOE_SHARED_AND_ROUTER_SUFFIXES:
                yield prefix + suffix
            for expert_id in range(self.num_experts):
                ep = f"{prefix}block_sparse_moe.experts.{expert_id}."
                yield ep + "w1.weight_packed"
                yield ep + "w1.weight_scale"
                yield ep + "w2.weight_packed"
                yield ep + "w2.weight_scale"
                yield ep + "w3.weight_packed"
                yield ep + "w3.weight_scale"

    def expected_layer_keys(self, layer_idx: int) -> frozenset[str]:
        return frozenset(self.iter_expected_layer_keys(layer_idx))

    def iter_expected_parameter_keys(self, *, include_vision: bool = True) -> Iterator[str]:
        """Yield all expected parameter keys for this validated K3.1 configuration."""
        yield from _TOP_LEVEL_TEXT_KEYS
        for layer_idx in range(self.num_hidden_layers):
            yield from self.iter_expected_layer_keys(layer_idx)
        if include_vision:
            yield from _MM_PROJECTOR_KEYS
            yield from _VISION_TOP_KEYS
            for block_idx in range(self.vt_num_hidden_layers):
                bp = f"vision_tower.encoder.blocks.{block_idx}."
                for suffix in _VISION_BLOCK_SUFFIXES:
                    yield bp + suffix

    def expected_parameter_keys(self, *, include_vision: bool = True) -> frozenset[str]:
        return frozenset(self.iter_expected_parameter_keys(include_vision=include_vision))

    def expected_key_count(self, *, include_vision: bool = True) -> int:
        num_dense = self.first_k_dense_replace
        num_kda_moe = self.num_kda_layers - num_dense
        num_dsa_moe = self.num_dsa_layers
        keys_dense = (
            len(_LAYER_NORM_ATTNRES_SUFFIXES) + len(_KDA_ATTN_SUFFIXES) + len(_DENSE_MLP_SUFFIXES)
        )
        keys_kda_moe = (
            len(_LAYER_NORM_ATTNRES_SUFFIXES)
            + len(_KDA_ATTN_SUFFIXES)
            + len(_MOE_SHARED_AND_ROUTER_SUFFIXES)
            + self.num_experts * 6
        )
        keys_dsa_moe = (
            len(_LAYER_NORM_ATTNRES_SUFFIXES)
            + len(_GATED_MLA_SUFFIXES)
            + len(_DSA_INDEXER_SUFFIXES)
            + len(_MOE_SHARED_AND_ROUTER_SUFFIXES)
            + self.num_experts * 6
        )
        vision_keys = (
            len(_MM_PROJECTOR_KEYS)
            + len(_VISION_TOP_KEYS)
            + self.vt_num_hidden_layers * len(_VISION_BLOCK_SUFFIXES)
            if include_vision
            else 0
        )
        return (
            len(_TOP_LEVEL_TEXT_KEYS)
            + num_dense * keys_dense
            + num_kda_moe * keys_kda_moe
            + num_dsa_moe * keys_dsa_moe
            + vision_keys
        )


def _parse_and_validate_config_dict(
    d: dict[str, Any],
    *,
    allow_reduced_fixture: bool,
    _allow_synthetic_expert_count: bool,
) -> KimiK31Config:
    if not isinstance(d, dict):
        raise ArchFingerprintError("invalid_config_json", "Top-level config must be a JSON object.")

    model_type = _require_exact_str(d, "model_type", "kimi_k31", "unsupported_model_type")
    raw_arch = d.get("architectures")
    if raw_arch != ["KimiK31ForConditionalGeneration"]:
        raise ArchFingerprintError(
            "unsupported_model_type",
            f"Top-level architectures must be ['KimiK31ForConditionalGeneration'], "
            f"got {raw_arch!r}.",
            details={"actual": raw_arch},
        )
    tie_word_embeddings = _require_exact_bool(
        d, "tie_word_embeddings", False, "unsupported_backbone_dimensions"
    )

    text_cfg = d.get("text_config")
    if not isinstance(text_cfg, dict):
        raise ArchFingerprintError(
            "unsupported_model_type",
            "Missing nested text_config dict in Kimi-K3.1-Pro config.",
        )
    text_model_type = _require_exact_str(
        text_cfg, "model_type", "kimi_linear", "unsupported_model_type"
    )
    raw_text_arch = text_cfg.get("architectures")
    if raw_text_arch != ["KimiLinearForCausalLM"]:
        raise ArchFingerprintError(
            "unsupported_model_type",
            f"text_config.architectures must be ['KimiLinearForCausalLM'], got {raw_text_arch!r}.",
            details={"actual": raw_text_arch},
        )
    _require_exact_bool(text_cfg, "tie_word_embeddings", False, "unsupported_backbone_dimensions")

    # Backbone dimensions
    vocab_size = _require_exact_int(
        text_cfg, "vocab_size", 163840, "unsupported_backbone_dimensions"
    )
    hidden_size = _require_exact_int(
        text_cfg, "hidden_size", 7168, "unsupported_backbone_dimensions"
    )
    rms_norm_eps = _require_exact_float(
        text_cfg, "rms_norm_eps", 1e-5, "unsupported_activation_or_residual"
    )
    max_pos = _require_exact_int(
        text_cfg, "max_position_embeddings", 1048576, "unsupported_backbone_dimensions"
    )

    # Layer count & reduced-fixture policy
    num_layers = text_cfg.get("num_hidden_layers")
    if not _is_strict_int(num_layers) or num_layers <= 0 or num_layers > OFFICIAL_NUM_HIDDEN_LAYERS:
        raise ArchFingerprintError(
            "layer_schedule_mismatch",
            f"num_hidden_layers must be in [1, {OFFICIAL_NUM_HIDDEN_LAYERS}], got {num_layers!r}.",
            details={"actual": num_layers},
        )
    if num_layers != OFFICIAL_NUM_HIDDEN_LAYERS:
        if not allow_reduced_fixture:
            raise ArchFingerprintError(
                "reduced_fixture_not_allowed",
                f"Full Kimi-K3.1-Pro model requires "
                f"num_hidden_layers={OFFICIAL_NUM_HIDDEN_LAYERS}, "
                f"got {num_layers}. Pass allow_reduced_fixture=True explicitly for reduced "
                "structural fixtures.",
                details={"num_hidden_layers": num_layers},
            )
        if num_layers < 4:
            raise ArchFingerprintError(
                "invalid_reduced_fixture",
                f"Reduced fixture must have at least 4 layers (to include dense, KDA+MoE, and "
                f"Gated DSA+MoE layers), got {num_layers}.",
                details={"num_hidden_layers": num_layers},
            )

    # Stale K3 check: dsa_config MUST be present and non-empty
    dsa_cfg = text_cfg.get("dsa_config")
    if not isinstance(dsa_cfg, dict) or not dsa_cfg.get("dsa_layers"):
        raise ArchFingerprintError(
            "stale_k3_missing_dsa_config",
            "Missing or empty text_config.dsa_config / dsa_layers (stale Kimi-K3 layout "
            "without DSA indexer is rejected fail-closed).",
            details={"dsa_config": dsa_cfg},
        )

    linear_cfg = text_cfg.get("linear_attn_config")
    if not isinstance(linear_cfg, dict):
        raise ArchFingerprintError(
            "unsupported_kda_config",
            "Missing text_config.linear_attn_config dict.",
        )

    kda_layers = _parse_int_list(linear_cfg, "kda_layers", "layer_schedule_mismatch")
    full_attn_layers = _parse_int_list(linear_cfg, "full_attn_layers", "layer_schedule_mismatch")
    dsa_layers = _parse_int_list(dsa_cfg, "dsa_layers", "layer_schedule_mismatch")

    expected_dsa = tuple(n for n in OFFICIAL_DSA_LAYERS_1BASED if n <= num_layers)
    expected_kda = tuple(n for n in OFFICIAL_KDA_LAYERS_1BASED if n <= num_layers)

    if len(set(kda_layers)) != len(kda_layers) or len(set(full_attn_layers)) != len(
        full_attn_layers
    ):
        raise ArchFingerprintError(
            "layer_schedule_mismatch",
            "Duplicate layer numbers found in kda_layers or full_attn_layers.",
        )
    if set(kda_layers) & set(full_attn_layers):
        raise ArchFingerprintError(
            "layer_schedule_mismatch",
            f"kda_layers and full_attn_layers overlap: "
            f"{sorted(set(kda_layers) & set(full_attn_layers))}.",
        )
    if set(kda_layers) | set(full_attn_layers) != set(range(1, num_layers + 1)):
        raise ArchFingerprintError(
            "layer_schedule_mismatch",
            f"kda_layers union full_attn_layers must partition 1..{num_layers}.",
        )
    if dsa_layers != full_attn_layers:
        raise ArchFingerprintError(
            "layer_schedule_mismatch",
            f"dsa_config.dsa_layers must equal linear_attn_config.full_attn_layers "
            f"(got {dsa_layers} vs {full_attn_layers}).",
            details={"dsa_layers": list(dsa_layers), "full_attn_layers": list(full_attn_layers)},
        )
    if dsa_layers != expected_dsa or kda_layers != expected_kda:
        raise ArchFingerprintError(
            "layer_schedule_mismatch",
            f"Layer schedule for {num_layers} layers must match official Kimi-K3.1-Pro prefix "
            f"(expected dsa_layers={expected_dsa}, got {dsa_layers}).",
            details={
                "expected_dsa_layers": list(expected_dsa),
                "actual_dsa_layers": list(dsa_layers),
                "expected_kda_layers": list(expected_kda),
                "actual_kda_layers": list(kda_layers),
            },
        )

    # KDA constants
    kda_num_heads = _require_exact_int(linear_cfg, "num_heads", 96, "unsupported_kda_config")
    kda_head_dim = _require_exact_int(linear_cfg, "head_dim", 128, "unsupported_kda_config")
    kda_short_conv = _require_exact_int(
        linear_cfg, "short_conv_kernel_size", 4, "unsupported_kda_config"
    )
    kda_gate_lb = _require_exact_float(
        linear_cfg, "gate_lower_bound", -5.0, "unsupported_kda_config"
    )
    kda_full_rank_gate = _require_exact_bool(
        linear_cfg, "use_full_rank_gate", True, "unsupported_kda_config"
    )

    # Gated MLA constants
    num_attn_heads = _require_exact_int(
        text_cfg, "num_attention_heads", 96, "unsupported_mla_config"
    )
    num_kv_heads = _require_exact_int(text_cfg, "num_key_value_heads", 96, "unsupported_mla_config")
    q_lora_rank = _require_exact_int(text_cfg, "q_lora_rank", 1536, "unsupported_mla_config")
    kv_lora_rank = _require_exact_int(text_cfg, "kv_lora_rank", 512, "unsupported_mla_config")
    qk_nope_dim = _require_exact_int(text_cfg, "qk_nope_head_dim", 128, "unsupported_mla_config")
    qk_rope_dim = _require_exact_int(text_cfg, "qk_rope_head_dim", 64, "unsupported_mla_config")
    v_head_dim = _require_exact_int(text_cfg, "v_head_dim", 128, "unsupported_mla_config")
    mla_use_nope = _require_exact_bool(text_cfg, "mla_use_nope", True, "unsupported_mla_config")
    mla_use_output_gate = _require_exact_bool(
        text_cfg, "mla_use_output_gate", True, "unsupported_mla_config"
    )

    # DSA Indexer constants
    index_num_heads = _require_exact_int(dsa_cfg, "index_num_heads", 32, "unsupported_dsa_config")
    index_head_dim = _require_exact_int(dsa_cfg, "index_head_dim", 128, "unsupported_dsa_config")
    index_topk = _require_exact_int(dsa_cfg, "index_topk", 2048, "unsupported_dsa_config")
    index_rope_dim = _require_exact_int(dsa_cfg, "index_rope_dim", 0, "unsupported_dsa_config")
    index_k_norm_type = _require_exact_str(
        dsa_cfg, "index_k_norm_type", "layernorm", "unsupported_dsa_config"
    )
    index_topk_freq = _require_exact_int(dsa_cfg, "index_topk_freq", 1, "unsupported_dsa_config")
    index_skip_offset = _require_exact_int(
        dsa_cfg, "index_skip_topk_offset", 1, "unsupported_dsa_config"
    )

    # Dense first layer + Latent MoE constants
    first_k_dense = _require_exact_int(
        text_cfg, "first_k_dense_replace", 1, "unsupported_moe_config"
    )
    intermediate_size = _require_exact_int(
        text_cfg, "intermediate_size", 33792, "unsupported_moe_config"
    )
    moe_layer_freq = _require_exact_int(text_cfg, "moe_layer_freq", 1, "unsupported_moe_config")
    raw_experts = text_cfg.get("num_experts")
    if _allow_synthetic_expert_count:
        if not _is_strict_int(raw_experts) or raw_experts < 16:
            raise ArchFingerprintError(
                "unsupported_moe_config",
                f"Synthetic num_experts must be an integer >= 16, got {raw_experts!r}.",
            )
        num_experts = raw_experts
    else:
        num_experts = _require_exact_int(text_cfg, "num_experts", 896, "unsupported_moe_config")
    num_experts_per_tok = _require_exact_int(
        text_cfg, "num_experts_per_token", 16, "unsupported_moe_config"
    )
    num_shared_experts = _require_exact_int(
        text_cfg, "num_shared_experts", 2, "unsupported_moe_config"
    )
    moe_inter = _require_exact_int(
        text_cfg, "moe_intermediate_size", 3072, "unsupported_moe_config"
    )
    routed_hidden = _require_exact_int(
        text_cfg, "routed_expert_hidden_size", 3584, "unsupported_moe_config"
    )
    latent_moe_use_norm = _require_exact_bool(
        text_cfg, "latent_moe_use_norm", True, "unsupported_moe_config"
    )
    router_act = _require_exact_str(
        text_cfg, "moe_router_activation_func", "sigmoid", "unsupported_moe_config"
    )
    moe_renorm = _require_exact_bool(text_cfg, "moe_renormalize", True, "unsupported_moe_config")
    routed_scale = _require_exact_float(
        text_cfg, "routed_scaling_factor", 1.0, "unsupported_moe_config"
    )
    topk_method = _require_exact_str(text_cfg, "topk_method", "noaux_tc", "unsupported_moe_config")
    use_grouped_topk = _require_exact_bool(
        text_cfg, "use_grouped_topk", True, "unsupported_moe_config"
    )
    num_expert_group = _require_exact_int(text_cfg, "num_expert_group", 1, "unsupported_moe_config")
    topk_group = _require_exact_int(text_cfg, "topk_group", 1, "unsupported_moe_config")

    # SiTU-GLU & AttnRes
    hidden_act = _require_exact_str(
        text_cfg, "hidden_act", "situ", "unsupported_activation_or_residual"
    )
    situ_beta = _require_exact_float(
        text_cfg, "activation_situ_beta", 4.0, "unsupported_activation_or_residual"
    )
    situ_linear_beta = _require_exact_float(
        text_cfg, "activation_situ_linear_beta", 25.0, "unsupported_activation_or_residual"
    )
    attn_res_block_size = _require_exact_int(
        text_cfg, "attn_res_block_size", 12, "unsupported_activation_or_residual"
    )

    # Quantization (canonical JSON subtree equality against pinned release_config.json)
    quant_spec = _validate_quantization_subtree(text_cfg)

    # Vision config (Phase B metadata pinned for completeness)
    vision_cfg = d.get("vision_config")
    if not isinstance(vision_cfg, dict):
        raise ArchFingerprintError(
            "unsupported_backbone_dimensions",
            "Missing vision_config dict in Kimi-K3.1-Pro config.",
        )
    vt_layers = _require_exact_int(
        vision_cfg, "vt_num_hidden_layers", 27, "unsupported_backbone_dimensions"
    )
    vt_hidden = _require_exact_int(
        vision_cfg, "vt_hidden_size", 1024, "unsupported_backbone_dimensions"
    )
    vt_heads = _require_exact_int(
        vision_cfg, "vt_num_attention_heads", 12, "unsupported_backbone_dimensions"
    )
    vt_inter = _require_exact_int(
        vision_cfg, "vt_intermediate_size", 4096, "unsupported_backbone_dimensions"
    )
    patch_size = _require_exact_int(vision_cfg, "patch_size", 14, "unsupported_backbone_dimensions")

    return KimiK31Config(
        architectures=("KimiK31ForConditionalGeneration",),
        model_type=model_type,
        tie_word_embeddings=tie_word_embeddings,
        text_architectures=("KimiLinearForCausalLM",),
        text_model_type=text_model_type,
        vocab_size=vocab_size,
        hidden_size=hidden_size,
        num_hidden_layers=num_layers,
        rms_norm_eps=rms_norm_eps,
        max_position_embeddings=max_pos,
        kda_layers=kda_layers,
        full_attn_layers=full_attn_layers,
        dsa_layers=dsa_layers,
        kda_num_heads=kda_num_heads,
        kda_head_dim=kda_head_dim,
        kda_short_conv_kernel_size=kda_short_conv,
        kda_gate_lower_bound=kda_gate_lb,
        kda_use_full_rank_gate=kda_full_rank_gate,
        num_attention_heads=num_attn_heads,
        num_key_value_heads=num_kv_heads,
        q_lora_rank=q_lora_rank,
        kv_lora_rank=kv_lora_rank,
        qk_nope_head_dim=qk_nope_dim,
        qk_rope_head_dim=qk_rope_dim,
        v_head_dim=v_head_dim,
        mla_use_nope=mla_use_nope,
        mla_use_output_gate=mla_use_output_gate,
        index_num_heads=index_num_heads,
        index_head_dim=index_head_dim,
        index_topk=index_topk,
        index_rope_dim=index_rope_dim,
        index_k_norm_type=index_k_norm_type,
        index_topk_freq=index_topk_freq,
        index_skip_topk_offset=index_skip_offset,
        first_k_dense_replace=first_k_dense,
        intermediate_size=intermediate_size,
        moe_layer_freq=moe_layer_freq,
        num_experts=num_experts,
        num_experts_per_token=num_experts_per_tok,
        num_shared_experts=num_shared_experts,
        moe_intermediate_size=moe_inter,
        routed_expert_hidden_size=routed_hidden,
        latent_moe_use_norm=latent_moe_use_norm,
        moe_router_activation_func=router_act,
        moe_renormalize=moe_renorm,
        routed_scaling_factor=routed_scale,
        topk_method=topk_method,
        use_grouped_topk=use_grouped_topk,
        num_expert_group=num_expert_group,
        topk_group=topk_group,
        hidden_act=hidden_act,
        activation_situ_beta=situ_beta,
        activation_situ_linear_beta=situ_linear_beta,
        attn_res_block_size=attn_res_block_size,
        quantization=quant_spec,
        vt_num_hidden_layers=vt_layers,
        vt_hidden_size=vt_hidden,
        vt_num_attention_heads=vt_heads,
        vt_intermediate_size=vt_inter,
        patch_size=patch_size,
    )
