# SPDX-License-Identifier: Apache-2.0
"""Text backbone parameter names and unsharded layout conversions."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import TYPE_CHECKING, Literal

from rl_engine.validation.fixtures.qwen3_6_layout import LAYER_PREFIX, VISUAL_PREFIX, Shape

from .spec import LayerKind, Qwen3_5MoeSpec
from .topology import ExpertFormat, HybridModelTopology

if TYPE_CHECKING:
    from torch import Tensor

EngineName = Literal["hf", "megatron", "sglang"]
NormConvention = Literal["none", "zero_centered_1p", "standard_gated"]
LayoutTransform = Literal[
    "identity",
    "gdn_qkv_flat_to_group_major",
    "attn_qkv_interleave_with_gate",
    "split_fused_3d_expert",
    "chunk_gate_up",
    "pack_qkv",
    "pack_in_proj_qkvz",
    "pack_in_proj_ba",
]
ExclusionReason = Literal["visual", "mtp", "derived_buffer", "layout_marker"]
ShardId = str | int | tuple[int, ...] | tuple[str, ...]
FUSED_GATE_UP_SHARDS = ("w1", "w3")


@dataclass(frozen=True)
class LogicalTensorSpec:
    logical_id: str
    layer_idx: int | None
    layer_kind: LayerKind | None
    role: str
    hf_name: str
    hf_shape: Shape
    megatron_name: str
    megatron_transform: LayoutTransform
    sglang_name: str
    sglang_shard_id: ShardId | None
    sglang_transform: LayoutTransform
    norm_convention: NormConvention
    required_dtype: str | None
    expert_id: int | None = None


_TOP_LEVEL = {
    "model.language_model.embed_tokens.weight": (
        "embedding.word_embeddings.weight",
        "model.embed_tokens.weight",
        "embedding",
    ),
    "model.language_model.norm.weight": (
        "decoder.final_layernorm.weight",
        "model.norm.weight",
        "norm",
    ),
    "lm_head.weight": ("output_layer.weight", "lm_head.weight", "lm_head"),
}
_FULL_ATTENTION = {
    "q_proj.weight": ("linear_qkv.weight", "qkv_proj.weight", "q"),
    "k_proj.weight": ("linear_qkv.weight", "qkv_proj.weight", "k"),
    "v_proj.weight": ("linear_qkv.weight", "qkv_proj.weight", "v"),
    "o_proj.weight": ("linear_proj.weight", "o_proj.weight", None),
    "q_norm.weight": ("q_layernorm.weight", "q_norm.weight", None),
    "k_norm.weight": ("k_layernorm.weight", "k_norm.weight", None),
}
_GDN_PACK: dict[str, tuple[str, ShardId, LayoutTransform]] = {
    "in_proj_qkv.weight": ("in_proj_qkvz.weight", (0, 1, 2), "pack_in_proj_qkvz"),
    "in_proj_z.weight": ("in_proj_qkvz.weight", 3, "pack_in_proj_qkvz"),
    "in_proj_b.weight": ("in_proj_ba.weight", 0, "pack_in_proj_ba"),
    "in_proj_a.weight": ("in_proj_ba.weight", 1, "pack_in_proj_ba"),
}
_EXPERT_PROJECTIONS = {
    "gate_proj": ("linear_fc1", "w13_weight", "w1"),
    "up_proj": ("linear_fc1", "w13_weight", "w3"),
    "down_proj": ("linear_fc2", "w2_weight", "w2"),
}


@lru_cache(maxsize=8)
def build_weight_mapping(
    topology: HybridModelTopology,
    *,
    expert_format: ExpertFormat = "fused",
    sglang_fuse_shared_expert: bool = False,
) -> tuple[LogicalTensorSpec, ...]:
    """Map HF rules to physical engine names.

    A shared expert gets expert_id=num_experts only for the fused SGLang layout.
    """
    if (
        sglang_fuse_shared_expert
        and topology.spec.shared_expert_intermediate_size != topology.spec.moe_intermediate_size
    ):
        raise ValueError("SGLang shared expert fusion requires equal shared and routed widths")

    result = []
    for name, shape in topology.expected_hf_shapes(expert_format=expert_format).items():
        if name in _TOP_LEVEL:
            mg, sg, role = _TOP_LEVEL[name]
            result.append(
                LogicalTensorSpec(
                    name,
                    None,
                    None,
                    role,
                    name,
                    shape,
                    f"module.module.{mg}",
                    "identity",
                    sg,
                    None,
                    "identity",
                    "zero_centered_1p" if role == "norm" else "none",
                    None,
                )
            )
            continue

        index, _, suffix = name.removeprefix(LAYER_PREFIX).partition(".")
        layer = topology.layers[int(index)]
        mg = sg = suffix
        mg_transform: LayoutTransform = "identity"
        sg_transform: LayoutTransform = "identity"
        norm: NormConvention = "none"
        shard: ShardId | None = None
        expert_id = None
        required_dtype = None
        if suffix.startswith("linear_attn."):
            role = "gdn"
            mg = f"self_attention.{suffix}"
            param = suffix.removeprefix("linear_attn.")
            if param in _GDN_PACK:
                packed, shard, sg_transform = _GDN_PACK[param]
                sg = f"linear_attn.{packed}"
            if param in ("conv1d.weight", "in_proj_qkv.weight"):
                mg_transform = "gdn_qkv_flat_to_group_major"
            if param == "A_log":
                required_dtype = "float32"
            if param == "norm.weight":
                norm = "standard_gated"
        elif suffix.startswith("self_attn."):
            role = "full_attn"
            param = suffix.removeprefix("self_attn.")
            packed, sg, shard = _FULL_ATTENTION[param]
            mg = f"self_attention.{packed}"
            if shard is not None:
                mg_transform = "attn_qkv_interleave_with_gate"
                sg_transform = "pack_qkv"
            if param.endswith("_norm.weight"):
                norm = "zero_centered_1p"
        elif suffix.endswith("layernorm.weight"):
            role, norm = "norm", "zero_centered_1p"
            if suffix == "post_attention_layernorm.weight":
                mg = "pre_mlp_layernorm.weight"
            elif layer.kind == "full_attention":
                mg = "self_attention.linear_qkv.layer_norm_weight"
            else:
                mg = "self_attention.input_layernorm.weight"
        elif suffix == "mlp.gate.weight":
            role, mg = "router", "mlp.router.weight"
        elif suffix == "mlp.shared_expert_gate.weight":
            role, mg = "shared_expert_gate", "mlp.shared_experts.gate_weight"
        elif suffix.startswith("mlp.shared_expert."):
            role = "shared_expert"
            projection = suffix.split(".")[2]
            fc, weight, expert_shard = _EXPERT_PROJECTIONS[projection]
            mg = f"mlp.shared_experts.{fc}.weight"
            if fc == "linear_fc1":
                mg_transform = sg_transform = "chunk_gate_up"
                sg = "mlp.shared_expert.gate_up_proj.weight"
                shard = 0 if projection == "gate_proj" else 1
            if sglang_fuse_shared_expert:
                expert_id = topology.spec.num_experts
                sg, shard = f"mlp.experts.{weight}", expert_shard
        elif suffix.startswith("mlp.experts."):
            role = "routed_expert"
            if expert_format == "fused":
                gate_up = suffix.endswith("gate_up_proj")
                mg = f"mlp.experts.linear_fc{1 if gate_up else 2}"
                sg = f"mlp.experts.{'w13_weight' if gate_up else 'w2_weight'}"
                shard = FUSED_GATE_UP_SHARDS if gate_up else "w2"
                sg_transform = "split_fused_3d_expert"
            else:
                _, _, expert, projection, _ = suffix.split(".")
                expert_id = int(expert)
                fc, weight, shard = _EXPERT_PROJECTIONS[projection]
                mg, sg = f"mlp.experts.{fc}.weight{expert}", f"mlp.experts.{weight}"
                if fc == "linear_fc1":
                    mg_transform = sg_transform = "chunk_gate_up"
        else:
            raise ValueError(f"No weight mapping for {name}")

        result.append(
            LogicalTensorSpec(
                f"layers.{index}.{suffix}",
                layer.layer_idx,
                layer.kind,
                role,
                name,
                shape,
                f"{layer.megatron_prefix}.{mg}",
                mg_transform,
                f"{layer.sglang_prefix}.{sg}",
                shard,
                sg_transform,
                norm,
                required_dtype,
                expert_id,
            )
        )
    return tuple(result)


def classify_excluded_hf_key(name: str) -> ExclusionReason | None:
    if name.startswith(VISUAL_PREFIX):
        return "visual"
    if name == "mtp" or name.startswith("mtp."):
        return "mtp"
    if "rotary_emb.inv_freq" in name:
        return "derived_buffer"
    if name.endswith("weight_layout_version"):
        return "layout_marker"
    return None


def map_hf_to_megatron(
    name: str, topology: HybridModelTopology, *, expert_format: ExpertFormat = "fused"
) -> list[LogicalTensorSpec]:
    return [
        r for r in build_weight_mapping(topology, expert_format=expert_format) if r.hf_name == name
    ]


def map_hf_to_sglang(
    name: str,
    topology: HybridModelTopology,
    *,
    expert_format: ExpertFormat = "fused",
    sglang_fuse_shared_expert: bool = False,
) -> list[LogicalTensorSpec]:
    return [
        r
        for r in build_weight_mapping(
            topology,
            expert_format=expert_format,
            sglang_fuse_shared_expert=sglang_fuse_shared_expert,
        )
        if r.hf_name == name
    ]


def map_megatron_to_hf(
    name: str, topology: HybridModelTopology, *, expert_format: ExpertFormat = "fused"
) -> list[str]:
    return [
        r.hf_name
        for r in build_weight_mapping(topology, expert_format=expert_format)
        if r.megatron_name == name
    ]


def map_sglang_to_hf(
    name: str,
    topology: HybridModelTopology,
    *,
    expert_format: ExpertFormat = "fused",
    sglang_fuse_shared_expert: bool = False,
) -> list[str]:
    return [
        r.hf_name
        for r in build_weight_mapping(
            topology,
            expert_format=expert_format,
            sglang_fuse_shared_expert=sglang_fuse_shared_expert,
        )
        if r.sglang_name == name
    ]


def _gdn_groups(weight: Tensor, spec: Qwen3_5MoeSpec) -> tuple[int, tuple[int, int, int]]:
    groups = spec.linear_num_key_heads
    if groups <= 0 or spec.linear_num_value_heads <= 0 or spec.linear_num_value_heads % groups:
        raise ValueError("GDN value heads must divide evenly across positive key head groups")
    key = spec.linear_key_head_dim
    value = spec.linear_num_value_heads // groups * spec.linear_value_head_dim
    if (
        weight.device.type != "cpu"
        or weight.ndim not in (2, 3)
        or weight.size(0) != groups * (2 * key + value)
    ):
        raise ValueError("GDN layout requires a CPU projection or convolution with matching rows")
    return groups, (key, key, value)


def gdn_qkv_flat_to_group_major(weight: Tensor, spec: Qwen3_5MoeSpec) -> Tensor:
    """Pack a full CPU GDN tensor before splitting into tensor-parallel shards."""
    import torch

    groups, widths = _gdn_groups(weight, spec)
    tail = weight.shape[1:]
    parts = weight.split([groups * width for width in widths])
    grouped = [
        part.reshape(groups, width, *tail) for width, part in zip(widths, parts, strict=True)
    ]
    return torch.cat(grouped, dim=1).flatten(0, 1)


def gdn_qkv_group_major_to_flat(weight: Tensor, spec: Qwen3_5MoeSpec) -> Tensor:
    """Unpack a full CPU GDN tensor after gathering any tensor-parallel shards."""
    import torch

    groups, widths = _gdn_groups(weight, spec)
    parts = weight.reshape(groups, sum(widths), *weight.shape[1:]).split(widths, dim=1)
    return torch.cat([part.flatten(0, 1) for part in parts])


def _attention_groups(spec: Qwen3_5MoeSpec) -> tuple[int, int]:
    groups = spec.num_key_value_heads
    if groups <= 0 or spec.num_attention_heads <= 0 or spec.num_attention_heads % groups:
        raise ValueError("Attention query heads must divide evenly across positive KV head groups")
    return groups, spec.num_attention_heads // groups


def attn_qkv_hf_to_megatron(q: Tensor, k: Tensor, v: Tensor, spec: Qwen3_5MoeSpec) -> Tensor:
    """Pack full CPU Q/K/V matrices before splitting into tensor-parallel shards."""
    import torch

    groups, queries = _attention_groups(spec)
    gates = 1 + spec.attn_output_gate
    head, hidden = spec.head_dim, spec.hidden_size
    sizes = (groups * queries * gates * head, groups * head, groups * head)
    if any(
        t.device.type != "cpu" or t.shape != (rows, hidden)
        for t, rows in zip((q, k, v), sizes, strict=True)
    ):
        raise ValueError("Full attention Q/K/V require CPU matrices with matching dimensions")
    q_grouped = q.reshape(groups, queries, gates, head, hidden).transpose(1, 2).flatten(1, 3)
    return torch.cat(
        (q_grouped, k.reshape(groups, head, hidden), v.reshape(groups, head, hidden)),
        dim=1,
    ).flatten(0, 1)


def attn_qkv_megatron_to_hf(qkv: Tensor, spec: Qwen3_5MoeSpec) -> tuple[Tensor, Tensor, Tensor]:
    """Unpack a full CPU QKV matrix after gathering any tensor-parallel shards."""
    groups, queries = _attention_groups(spec)
    gates = 1 + spec.attn_output_gate
    head, hidden = spec.head_dim, spec.hidden_size
    if qkv.device.type != "cpu" or qkv.shape != (
        groups * (queries * gates + 2) * head,
        hidden,
    ):
        raise ValueError("Full attention packed QKV requires a CPU matrix with matching dimensions")
    q, k, v = qkv.reshape(groups, -1, head, hidden).split((queries * gates, 1, 1), dim=1)
    return (
        q.reshape(groups, gates, queries, head, hidden).transpose(1, 2).reshape(-1, hidden),
        k.reshape(-1, hidden),
        v.reshape(-1, hidden),
    )
