# SPDX-License-Identifier: Apache-2.0
"""Pinned Qwen3.6 hybrid MoE model specification."""

from __future__ import annotations

from dataclasses import dataclass, fields
from pathlib import Path
from typing import Literal, cast

from rl_engine.validation.fixtures.qwen3_6_checkpoint import (
    DEFAULT_MANIFEST_PATH,
    DIAGNOSTIC_LAYER_TYPES,
    DiagnosticTopologySpec,
    FixtureError,
    check_fields,
)

LayerKind = Literal["linear_attention", "full_attention"]
OFFICIAL_MODEL = "Qwen/Qwen3.6-35B-A3B"
OFFICIAL_LAYER_TYPES = DIAGNOSTIC_LAYER_TYPES * 10
OFFICIAL_FINGERPRINT = {
    "num_hidden_layers": 40,
    "full_attention_interval": 4,
    "hidden_size": 2048,
    "vocab_size": 248320,
    "tie_word_embeddings": False,
    "num_attention_heads": 16,
    "num_key_value_heads": 2,
    "head_dim": 256,
    "attn_output_gate": True,
    "attention_bias": False,
    "partial_rotary_factor": 0.25,
    "rope_theta": 10_000_000,
    "mrope_interleaved": True,
    "mrope_section": [11, 11, 10],
    "linear_num_key_heads": 16,
    "linear_num_value_heads": 32,
    "linear_key_head_dim": 128,
    "linear_value_head_dim": 128,
    "linear_conv_kernel_dim": 4,
    "mamba_ssm_dtype": "float32",
    "num_experts": 256,
    "num_experts_per_tok": 8,
    "moe_intermediate_size": 512,
    "shared_expert_intermediate_size": 512,
    "has_shared_expert_gate": True,
    "rms_norm_eps": 1e-6,
    "router_aux_loss_coef": 0.001,
    "mtp_num_hidden_layers": 1,
}
_IDENTITY = {
    "architecture": "Qwen3_5MoeForConditionalGeneration",
    "model_type": "qwen3_5_moe",
    "text_model_type": "qwen3_5_moe_text",
}
_VISION_SHAPE_FIELDS = (
    "depth",
    "hidden_size",
    "intermediate_size",
    "patch_size",
    "in_channels",
    "temporal_patch_size",
    "num_position_embeddings",
    "spatial_merge_size",
    "out_hidden_size",
)


@dataclass(frozen=True)
class Qwen3_5MoeSpec:
    manifest_id: str
    model_id: str
    architecture: str
    model_type: str
    text_model_type: str
    revision: str
    num_hidden_layers: int
    full_attention_interval: int
    layer_types: tuple[LayerKind, ...]
    hidden_size: int
    vocab_size: int
    tie_word_embeddings: bool
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    attn_output_gate: bool
    attention_bias: bool
    partial_rotary_factor: float
    rope_theta: float
    mrope_interleaved: bool
    mrope_section: tuple[int, int, int]
    linear_num_key_heads: int
    linear_num_value_heads: int
    linear_key_head_dim: int
    linear_value_head_dim: int
    linear_conv_kernel_dim: int
    mamba_ssm_dtype: str
    num_experts: int
    num_experts_per_tok: int
    moe_intermediate_size: int
    shared_expert_intermediate_size: int
    has_shared_expert_gate: bool
    rms_norm_eps: float
    router_aux_loss_coef: float
    mtp_num_hidden_layers: int
    synthetic_scaled: bool
    weight_content_hash: str
    weight_index_file: str
    weight_index_sha256: str
    weight_shards: tuple[tuple[str, str, int], ...]
    vision_shape_config: tuple[tuple[str, int], ...] = ()

    @classmethod
    def from_manifest(
        cls,
        manifest_path: Path | str = DEFAULT_MANIFEST_PATH,
        *,
        allow_synthetic_scaled: bool = False,
    ) -> Qwen3_5MoeSpec:
        diagnostic = DiagnosticTopologySpec.from_manifest(manifest_path)
        if diagnostic.synthetic_scaled and allow_synthetic_scaled is not True:
            raise FixtureError("synthetic_scaled checkpoints require explicit opt-in")
        return cls.from_diagnostic_topology(diagnostic)

    @classmethod
    def from_diagnostic_topology(cls, topo: DiagnosticTopologySpec) -> Qwen3_5MoeSpec:
        fingerprint = dict(topo.config_fingerprint)
        fingerprint.setdefault("has_shared_expert_gate", True)
        check_fields(
            fingerprint,
            {
                "has_shared_expert_gate": True,
                "num_hidden_layers": topo.num_hidden_layers,
            },
            "config_fingerprint",
        )
        if "layer_types" in fingerprint:
            check_fields(
                fingerprint,
                {"layer_types": list(topo.layer_types)},
                "config_fingerprint",
            )
        if not topo.synthetic_scaled:
            check_fields(fingerprint, OFFICIAL_FINGERPRINT, "official fingerprint")
        values = {name: fingerprint[name] for name in OFFICIAL_FINGERPRINT}
        values["mrope_section"] = tuple(values["mrope_section"])
        snapshot = topo.weight_snapshot
        vision = topo.vision_fingerprint
        return cls(
            **values,
            architecture=_IDENTITY["architecture"],
            model_type=_IDENTITY["model_type"],
            text_model_type=_IDENTITY["text_model_type"],
            manifest_id=topo.manifest_id,
            model_id=topo.model_id,
            revision=topo.revision,
            layer_types=cast(tuple[LayerKind, ...], topo.layer_types),
            synthetic_scaled=topo.synthetic_scaled,
            weight_content_hash=snapshot.get("content_hash", ""),
            weight_index_file=snapshot.get("index_file", ""),
            weight_index_sha256=snapshot.get("index_sha256", ""),
            weight_shards=tuple(
                (shard["filename"], shard["sha256"], shard["size_bytes"])
                for shard in snapshot.get("shards", ())
            ),
            vision_shape_config=(
                tuple((name, vision[name]) for name in _VISION_SHAPE_FIELDS) if vision else ()
            ),
        )

    def validate_official(self) -> None:
        if (
            self.model_id != OFFICIAL_MODEL
            or self.synthetic_scaled
            or self.layer_types != OFFICIAL_LAYER_TYPES
        ):
            raise FixtureError("The official model requires the full 40-layer fingerprint")
        actual = {name: getattr(self, name) for name in OFFICIAL_FINGERPRINT | _IDENTITY}
        actual["mrope_section"] = list(self.mrope_section)
        check_fields(actual, OFFICIAL_FINGERPRINT | _IDENTITY, "official fingerprint")

    def checkpoint_config(self) -> dict[str, object]:
        return {
            field.name: getattr(self, field.name)
            for field in fields(self)
            if field.name in OFFICIAL_FINGERPRINT
        }
