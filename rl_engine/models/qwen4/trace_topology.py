# SPDX-License-Identifier: Apache-2.0
"""Qwen4-35B-A3B operator trace topology derived from the pinned architecture spec."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import TypeVar

from rl_engine.contracts.profiles.precision.qwen4 import AXES as PRECISION_AXES
from rl_engine.models.qwen4.spec import (
    LAYER_TYPES,
    MTP_PROFILE,
    OFFICIAL_FINGERPRINT,
    TEXT_SEMANTICS,
    VISION_PROFILE,
)

FULL_NUM_LAYERS: int = int(OFFICIAL_FINGERPRINT["num_hidden_layers"])
FULL_ATTENTION_INTERVAL: int = int(OFFICIAL_FINGERPRINT["full_attention_interval"])
SUPPORTED_NUM_LAYERS: tuple[int, ...] = (FULL_ATTENTION_INTERVAL, FULL_NUM_LAYERS)
HC_STREAM_COUNT: int = int(OFFICIAL_FINGERPRINT["hc_count"])
_RAW_PLE_LAYER_IDS = OFFICIAL_FINGERPRINT["ple_layer_ids"]
if (
    not isinstance(_RAW_PLE_LAYER_IDS, (list, tuple))
    or not _RAW_PLE_LAYER_IDS
    or not all(type(i) is int and 1 <= i <= FULL_NUM_LAYERS for i in _RAW_PLE_LAYER_IDS)
    or len(set(_RAW_PLE_LAYER_IDS)) != len(_RAW_PLE_LAYER_IDS)
):
    raise RuntimeError(
        f"spec.OFFICIAL_FINGERPRINT.ple_layer_ids invalid 1-based IDs: {_RAW_PLE_LAYER_IDS!r}"
    )
# Checkpoint config uses 1-based PLE layer IDs (e.g. [2] -> 0-based layers.1.ple).
PLE_LAYER_IDS: tuple[int, ...] = tuple(i - 1 for i in _RAW_PLE_LAYER_IDS)
EMBEDDING_NUM_LAYERS: int = 1
MTP_NUM_LAYERS: int = int(MTP_PROFILE["num_hidden_layers"])
VIT_NUM_LAYERS: int = int(VISION_PROFILE["depth"])
GDN_STATE_DTYPES: tuple[str, ...] = tuple(PRECISION_AXES["gdn_state_dtype"])
QSA_INDEXER_DTYPES: tuple[str, ...] = tuple(PRECISION_AXES["qsa_indexer_dtype"])
PLE_DTYPES: tuple[str, ...] = tuple(PRECISION_AXES["ple_storage_dtype"])

# Fail-closed consistency check against rl_engine/models/qwen4/spec.py.
if len(LAYER_TYPES) != FULL_NUM_LAYERS:
    raise RuntimeError(
        f"spec.LAYER_TYPES length {len(LAYER_TYPES)} != num_hidden_layers {FULL_NUM_LAYERS}"
    )
if not all(
    (LAYER_TYPES[idx] == "full_attention")
    == (idx % FULL_ATTENTION_INTERVAL == FULL_ATTENTION_INTERVAL - 1)
    for idx in range(FULL_NUM_LAYERS)
):
    raise RuntimeError("spec.LAYER_TYPES disagrees with full_attention_interval")
if list(TEXT_SEMANTICS["output_pipeline"]) != ["hc_reduce", "final_rms_norm", "lm_head"]:
    raise RuntimeError("spec.TEXT_SEMANTICS.output_pipeline drifted from trace topology")


class _TraceEnum(str, Enum):
    """str-backed Enum preserving raw value under str()/f-strings on Python 3.11+."""

    def __str__(self) -> str:
        return str(self.value)


class LayerType(_TraceEnum):
    """Fixed stack/layer type enum (str subclass for flat JSON and PR #1136 compatibility)."""

    EMBEDDING = "embedding"
    GDN = "gdn"
    QSA = "qsa"
    PLE = "ple"
    OUTPUT = "output"
    MTP = "mtp"
    VIT = "vit"


class OpName(_TraceEnum):
    """Fixed operator/sublayer enum in Qwen4 causal topology."""

    TOKEN_EMBEDDING = "token_embedding"
    HC_EXPAND = "hc_expand"
    HC_COMBINE = "hc_combine"
    HC_NORM = "hc_norm"
    HC_LOWRANK_MIX = "hc_lowrank_mix"
    MOE_HC_COMBINE = "moe_hc_combine"
    MOE_HC_NORM = "moe_hc_norm"
    MOE_HC_LOWRANK_MIX = "moe_hc_lowrank_mix"
    HC_REDUCE = "hc_reduce"

    GDN_PROJ = "gdn_proj"
    GDN_CONV = "gdn_conv"
    GDN_GATES = "gdn_gates"
    GDN_SCAN = "gdn_scan"
    GDN_OUT_NORM = "gdn_out_norm"
    GDN_OUT_PROJ = "gdn_out_proj"

    QSA_QKV = "qsa_qkv"
    QSA_QK_NORM = "qsa_qk_norm"
    QSA_MROPE = "qsa_mrope"
    QSA_KV_FP4 = "qsa_kv_fp4"
    QSA_INDEXER = "qsa_indexer"
    QSA_BLOCK_SELECT = "qsa_block_select"
    QSA_SPARSE_ATTN = "qsa_sparse_attn"
    QSA_OUT_GATE = "qsa_out_gate"
    QSA_OUT_PROJ = "qsa_out_proj"

    PLE_NGRAM = "ple_ngram"
    PLE_PROJ = "ple_proj"
    PLE_CONV = "ple_conv"

    MOE_ROUTER = "moe_router"
    MOE_ROUTED_EXPERTS = "moe_routed_experts"
    MOE_SHARED_EXPERT = "moe_shared_expert"
    MOE_COMBINE = "moe_combine"

    FINAL_RMS_NORM = "final_rms_norm"
    FINAL_NORM = "final_norm"
    LM_HEAD = "lm_head"
    SELECTED_TOKEN_LOGPROB = "selected_token_logprob"

    MTP_ATTENTION = "mtp_attention"
    MTP_PROJ = "mtp_proj"

    VIT_ATTENTION = "vit_attention"
    VIT_MLP = "vit_mlp"
    VIT_NORM = "vit_norm"


class TensorRole(_TraceEnum):
    """Fixed tensor role enum covering canonical sites and PR #1121/#1136/#1272 hooks."""

    INPUT = "input"
    OUTPUT = "output"
    RESIDUAL = "residual"
    HIDDEN = "hidden"
    WEIGHTS = "weights"
    LOGITS = "logits"
    LOGPROB = "logprob"
    STATE = "state"
    KV_SCALE = "kv_scale"
    # Concrete Qwen4 integration hook roles emitted by PR #1121 / #1272.
    PLE = "ple"
    GDN = "gdn"
    QSA_BLOCKS = "qsa_blocks"
    QSA = "qsa"
    HC_HIDDEN = "hc_hidden"
    HC_INJECTION = "hc_injection"
    MOE = "moe"
    ROUTED = "routed"
    SHARED = "shared"
    SHARED_GATE = "shared_gate"


HC: tuple[OpName, ...] = (OpName.HC_COMBINE, OpName.HC_NORM, OpName.HC_LOWRANK_MIX)
MOE_HC: tuple[OpName, ...] = (
    OpName.MOE_HC_COMBINE,
    OpName.MOE_HC_NORM,
    OpName.MOE_HC_LOWRANK_MIX,
)
EMBEDDING: tuple[OpName, ...] = (OpName.TOKEN_EMBEDDING, OpName.HC_EXPAND)
MOE: tuple[OpName, ...] = (
    OpName.MOE_ROUTER,
    OpName.MOE_ROUTED_EXPERTS,
    OpName.MOE_SHARED_EXPERT,
    OpName.MOE_COMBINE,
)
GDN: tuple[OpName, ...] = (
    OpName.GDN_PROJ,
    OpName.GDN_CONV,
    OpName.GDN_GATES,
    OpName.GDN_SCAN,
    OpName.GDN_OUT_NORM,
    OpName.GDN_OUT_PROJ,
)
QSA: tuple[OpName, ...] = (
    OpName.QSA_QKV,
    OpName.QSA_QK_NORM,
    OpName.QSA_MROPE,
    OpName.QSA_KV_FP4,
    OpName.QSA_INDEXER,
    OpName.QSA_BLOCK_SELECT,
    OpName.QSA_SPARSE_ATTN,
    OpName.QSA_OUT_GATE,
    OpName.QSA_OUT_PROJ,
)
PLE: tuple[OpName, ...] = (OpName.PLE_NGRAM, OpName.PLE_PROJ, OpName.PLE_CONV)
OUTPUT: tuple[OpName, ...] = (
    OpName.HC_REDUCE,
    OpName.FINAL_RMS_NORM,
    OpName.FINAL_NORM,
    OpName.LM_HEAD,
    OpName.SELECTED_TOKEN_LOGPROB,
)
HC_STAGES: tuple[OpName, ...] = HC + MOE_HC + (OpName.HC_EXPAND, OpName.HC_REDUCE)
SUBLAYERS: dict[LayerType, tuple[OpName, ...]] = {
    LayerType.EMBEDDING: EMBEDDING,
    LayerType.GDN: HC + GDN + MOE_HC + MOE,
    LayerType.QSA: HC + QSA + MOE_HC + MOE,
    LayerType.PLE: PLE,
    LayerType.OUTPUT: OUTPUT,
    LayerType.MTP: (OpName.MTP_ATTENTION, OpName.MTP_PROJ) + MOE,
    LayerType.VIT: (OpName.VIT_ATTENTION, OpName.VIT_MLP, OpName.VIT_NORM),
}

# Strict layer-wide state hash coverage requirements (independent of intra-layer op order).
LAYER_REQUIRED_STATE_HASHES: dict[LayerType, tuple[str, ...]] = {
    LayerType.GDN: ("gdn_state_hash",),
    LayerType.QSA: ("qsa_selected_block_hash", "kv_fp4_scale_hash"),
    LayerType.PLE: ("ple_conv_state_hash",),
}

_STACK_PHASE: dict[LayerType, tuple[int, int]] = {
    LayerType.VIT: (0, 0),
    LayerType.EMBEDDING: (1, 0),
    LayerType.PLE: (2, 0),
    LayerType.GDN: (2, 1),
    LayerType.QSA: (2, 1),
    LayerType.OUTPUT: (3, 0),
    LayerType.MTP: (4, 0),
}

_OP_ORDER: dict[LayerType, dict[OpName, int]] = {
    kind: {op: idx for idx, op in enumerate(ops + (OUTPUT if kind is LayerType.QSA else ()))}
    for kind, ops in SUBLAYERS.items()
}
_POST_ATTN_HC_MAP: dict[OpName, OpName] = dict(zip(HC, MOE_HC))
_ROLE_ORDER: dict[TensorRole, int] = {role: idx for idx, role in enumerate(TensorRole)}
_E = TypeVar("_E", bound=Enum)


def _coerce_enum(enum_cls: type[_E], value: str | _E, field_name: str, label: str) -> _E:
    if isinstance(value, enum_cls):
        return value
    if isinstance(value, Enum) or not isinstance(value, str):
        raise ValueError(f"{field_name}: expected a {enum_cls.__name__} string, got {value!r}")
    try:
        return enum_cls(value)
    except ValueError as exc:
        raise ValueError(f"invalid {label}: {value!r}") from exc


def coerce_layer_type(value: str | LayerType) -> LayerType:
    return _coerce_enum(LayerType, value, "layer_type", "layer_type")


def coerce_op_name(value: str | OpName) -> OpName:
    return _coerce_enum(OpName, value, "sublayer", "sublayer/op_name")


def coerce_tensor_role(value: str | TensorRole) -> TensorRole:
    return _coerce_enum(TensorRole, value, "tensor_role", "tensor_role")


@dataclass(frozen=True)
class TraceSite:
    """Canonical site key preventing collisions across layer stacks and HC streams."""

    layer_id: int
    op_name: OpName | str
    tensor_role: TensorRole | str
    layer_type: LayerType | str | None = None
    hc_stream: int | None = None

    def __post_init__(self) -> None:
        if type(self.layer_id) is not int:
            raise ValueError(f"layer_id: expected an integer, got {self.layer_id!r}")
        op = coerce_op_name(self.op_name)
        role = coerce_tensor_role(self.tensor_role)
        kind = (
            infer_layer_type(self.layer_id, op)
            if self.layer_type is None
            else coerce_layer_type(self.layer_type)
        )
        validate_layer_site(self.layer_id, kind, op, self.hc_stream, num_layers=None)
        object.__setattr__(self, "op_name", op)
        object.__setattr__(self, "tensor_role", role)
        object.__setattr__(self, "layer_type", kind)


def infer_layer_type(layer_id: int, op_name: OpName) -> LayerType:
    """Deterministically infer the default Qwen4 LayerType for a 3-arg TraceSite."""
    if op_name in EMBEDDING:
        return LayerType.EMBEDDING
    if op_name in GDN:
        return LayerType.GDN
    if op_name in QSA:
        return LayerType.QSA
    if op_name in PLE:
        return LayerType.PLE
    if op_name in (OpName.MTP_ATTENTION, OpName.MTP_PROJ):
        return LayerType.MTP
    if op_name in (OpName.VIT_ATTENTION, OpName.VIT_MLP, OpName.VIT_NORM):
        return LayerType.VIT
    if op_name in OUTPUT:
        return LayerType.OUTPUT
    return backbone_layer_type(layer_id)


def validate_precision_dtypes(gdn_state_dtype: str, qsa_indexer_dtype: str, ple_dtype: str) -> None:
    if gdn_state_dtype not in GDN_STATE_DTYPES:
        raise ValueError(f"gdn_state_dtype must be one of {GDN_STATE_DTYPES}")
    if qsa_indexer_dtype not in QSA_INDEXER_DTYPES:
        raise ValueError(f"qsa_indexer_dtype must be one of {QSA_INDEXER_DTYPES}")
    if ple_dtype not in PLE_DTYPES:
        raise ValueError(f"ple_dtype must be one of {PLE_DTYPES}")


def validate_num_layers(num_layers: int) -> int:
    if type(num_layers) is not int or num_layers not in SUPPORTED_NUM_LAYERS:
        raise ValueError(f"num_layers: expected one of {SUPPORTED_NUM_LAYERS}, got {num_layers!r}")
    return num_layers


def backbone_layer_type(layer_id: int) -> LayerType:
    if layer_id % FULL_ATTENTION_INTERVAL == FULL_ATTENTION_INTERVAL - 1:
        return LayerType.QSA
    return LayerType.GDN


def validate_layer_site(
    layer_id: int,
    layer_type: LayerType,
    op_name: OpName,
    hc_stream: int | None,
    *,
    num_layers: int | None = None,
) -> None:
    """Validate Qwen4 layer index, stack type, operator membership, and HC stream."""
    if type(layer_id) is not int:
        raise ValueError(f"invalid layer_id/layer_type: {layer_id!r}, {layer_type!r}")
    backbone_limit = FULL_NUM_LAYERS if num_layers is None else validate_num_layers(num_layers)
    limits: dict[LayerType, int] = {
        LayerType.EMBEDDING: EMBEDDING_NUM_LAYERS,
        LayerType.GDN: backbone_limit,
        LayerType.QSA: backbone_limit,
        LayerType.PLE: backbone_limit,
        LayerType.OUTPUT: backbone_limit,
        LayerType.MTP: MTP_NUM_LAYERS,
        LayerType.VIT: VIT_NUM_LAYERS,
    }
    if not 0 <= layer_id < limits[layer_type]:
        raise ValueError(f"layer_id {layer_id} outside {layer_type.value} stack")
    if layer_type in (LayerType.GDN, LayerType.QSA) and layer_type is not backbone_layer_type(
        layer_id
    ):
        raise ValueError(
            f"layer_type {layer_type.value} conflicts with backbone layer_id {layer_id}"
        )
    if layer_type is LayerType.PLE and layer_id not in PLE_LAYER_IDS:
        raise ValueError(f"PLE requires layer_id in {PLE_LAYER_IDS}")
    terminal_layers = (
        tuple(n - 1 for n in SUPPORTED_NUM_LAYERS) if num_layers is None else (backbone_limit - 1,)
    )
    if layer_type is LayerType.OUTPUT and layer_id not in terminal_layers:
        raise ValueError(
            f"output requires terminal backbone layer_id in {terminal_layers}, got {layer_id}"
        )
    allowed = SUBLAYERS[layer_type]
    if layer_type is LayerType.QSA and layer_id in terminal_layers:
        allowed = allowed + OUTPUT
    if op_name not in allowed:
        raise ValueError(f"sublayer {op_name.value!r} outside {layer_type.value} layer {layer_id}")
    if hc_stream is not None and (
        type(hc_stream) is not int
        or not 0 <= hc_stream < HC_STREAM_COUNT
        or op_name not in HC_STAGES
    ):
        raise ValueError(
            f"hc_stream must be None or a stream index 0..{HC_STREAM_COUNT - 1} at an HC stage"
        )


def state_hash_rules(layer_type: LayerType, op_name: OpName) -> tuple[tuple[str, bool, bool], ...]:
    """Return (field_name, applicable_here, required_here) for single-record validation."""
    return (
        ("gdn_state_hash", layer_type is LayerType.GDN, op_name is OpName.GDN_SCAN),
        ("ple_conv_state_hash", layer_type is LayerType.PLE, op_name is OpName.PLE_CONV),
        (
            "route_replay_hash",
            op_name in MOE,
            op_name in (OpName.MOE_ROUTER, OpName.MOE_ROUTED_EXPERTS),
        ),
        (
            "qsa_selected_block_hash",
            layer_type is LayerType.QSA,
            op_name in (OpName.QSA_BLOCK_SELECT, OpName.QSA_SPARSE_ATTN),
        ),
        ("kv_fp4_scale_hash", layer_type is LayerType.QSA, op_name is OpName.QSA_KV_FP4),
    )


def causal_site_sort_key(
    request_id: str, logical_position: int, site: TraceSite
) -> tuple[int, int, int, int, str, int, int, int, int]:
    """Deterministic injective causal-topological sort key independent of visit order."""
    assert isinstance(site.layer_type, LayerType)
    assert isinstance(site.op_name, OpName)
    assert isinstance(site.tensor_role, TensorRole)
    phase, sub_phase = _STACK_PHASE[site.layer_type]
    raw_op_idx = _OP_ORDER[site.layer_type][site.op_name]
    ordered_op = site.op_name
    # PR #1121 / #1272 emit post-attention (pre-MoE) HC observations using
    # sublayer="hc_combine"/"hc_lowrank_mix" with tensor_role="hc_hidden"/"hc_injection".
    if (
        site.layer_type in (LayerType.GDN, LayerType.QSA)
        and ordered_op in _POST_ATTN_HC_MAP
        and site.tensor_role in (TensorRole.HC_HIDDEN, TensorRole.HC_INJECTION)
    ):
        ordered_op = _POST_ATTN_HC_MAP[ordered_op]
    op_idx = _OP_ORDER[site.layer_type][ordered_op]
    stream_idx = -1 if site.hc_stream is None else site.hc_stream
    role_idx = _ROLE_ORDER[site.tensor_role]
    return (
        phase,
        site.layer_id,
        sub_phase,
        op_idx,
        request_id,
        logical_position,
        stream_idx,
        role_idx,
        raw_op_idx,
    )
