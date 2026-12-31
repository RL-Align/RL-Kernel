# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Qwen4 runtime provenance schema dataclasses, canonical serialization, and precision summaries."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
from types import MappingProxyType
from typing import Any

from rl_engine.contracts.profiles.precision.qwen4 import AXES as QW4_05_AXES
from rl_engine.models.qwen4 import spec as qwen4_spec
from rl_engine.runtime.provenance.qwen4.common import (
    _HEX64_RE,
    EXECUTION_SIDES,
    GDN_CONV_HISTORY,
    GDN_KEY_DIM,
    GDN_VALUE_DIM,
    NVFP4_SCALE_GROUP_SIZE,
    OFFICIAL_GDN_IDS,
    OFFICIAL_PHASES,
    OFFICIAL_QSA_IDS,
    PLE_CONV_HISTORY,
    PLE_EMBED_DIM,
    PLE_LAYER_ID,
    PLE_ROW_DIM,
    PLE_SHARD_COUNT,
    QSA_COMPRESS_RATIO,
    QSA_HEAD_DIM,
    QSA_INDEXER_HEAD_DIM,
    QWEN4_RUNTIME_PROVENANCE_SCHEMA,
    _parse_operator_key,
    _require_int,
    _require_str,
    ple_table_geometry,
)
from rl_engine.runtime.provenance.readback import (
    PLATFORMS,
    HeadShardingReadback,
    RuntimeProvenanceIssue,
    RuntimeTopologyReadback,
    SplitPolicyReadback,
    TensorObservation,
    canonical_json,
    normalize_accumulator_dtype,
    normalize_reason_tuple,
    sha256_hex,
)

_PROVENANCE_HASH_UNSET = object()

_IDENTITY_KEYS = (
    "checkpoint_source",
    "checkpoint_revision",
    "config_sha256",
    "tokenizer_sha256",
    "weight_sha256",
    "weight_hash_evidence",
)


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
                or self.scale_group_size != NVFP4_SCALE_GROUP_SIZE
            ):
                raise ValueError(
                    "nvfp4 QSA cache requires scale_dtype e4m3fn and group size "
                    f"{NVFP4_SCALE_GROUP_SIZE}"
                )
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
            raise ValueError(f"PLE layer must be layer_id={PLE_LAYER_ID} with layer_type='ple'")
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
                raise ValueError(f"PLE shard_count must divide {PLE_SHARD_COUNT}")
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
            raise ValueError(f"PLE cache supports at most layer {PLE_LAYER_ID}")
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
    return normalize_reason_tuple(value, name)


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
