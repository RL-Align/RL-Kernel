# SPDX-License-Identifier: Apache-2.0
"""Qwen3.6 hybrid MoE topology, weight mapping, and checkpoint acceptance."""

from .loader_guard import (
    LoadExactlyOnceGuard,
    LoadPolicy,
    LoadReport,
    WeightLoadError,
    verify_checkpoint_mapping,
)
from .spec import LayerKind, Qwen3_5MoeSpec
from .topology import ExpertFormat, HybridLayerSpec, HybridModelTopology, build_hybrid_topology
from .weight_mapping import (
    EngineName,
    LogicalTensorSpec,
    attn_qkv_hf_to_megatron,
    attn_qkv_megatron_to_hf,
    build_weight_mapping,
    classify_excluded_hf_key,
    gdn_qkv_flat_to_group_major,
    gdn_qkv_group_major_to_flat,
    map_hf_to_megatron,
    map_hf_to_sglang,
    map_megatron_to_hf,
    map_sglang_to_hf,
)

__all__ = [
    "EngineName",
    "ExpertFormat",
    "HybridLayerSpec",
    "HybridModelTopology",
    "LayerKind",
    "LoadExactlyOnceGuard",
    "LoadPolicy",
    "LoadReport",
    "LogicalTensorSpec",
    "Qwen3_5MoeSpec",
    "WeightLoadError",
    "attn_qkv_hf_to_megatron",
    "attn_qkv_megatron_to_hf",
    "build_hybrid_topology",
    "build_weight_mapping",
    "classify_excluded_hf_key",
    "gdn_qkv_flat_to_group_major",
    "gdn_qkv_group_major_to_flat",
    "map_hf_to_megatron",
    "map_hf_to_sglang",
    "map_megatron_to_hf",
    "map_sglang_to_hf",
    "verify_checkpoint_mapping",
]
