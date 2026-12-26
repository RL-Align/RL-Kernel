# SPDX-License-Identifier: Apache-2.0
"""Layer topology and full, unsharded Hugging Face tensor inventory."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from rl_engine.validation.fixtures.qwen3_6_layout import LAYER_PREFIX, Shape, checkpoint_shapes

from .spec import LayerKind, Qwen3_5MoeSpec

ExpertFormat = Literal["fused", "unfused"]
_EXPERT_PROJECTIONS = ("gate_proj", "up_proj", "down_proj")
_MOE_NODES = ("router", "routed_experts", "shared_expert", "shared_expert_gate")


@dataclass(frozen=True)
class HybridLayerSpec:
    layer_idx: int
    kind: LayerKind
    group_index: int
    index_in_group: int

    @property
    def hf_prefix(self) -> str:
        return f"{LAYER_PREFIX}{self.layer_idx}"

    @property
    def megatron_prefix(self) -> str:
        return f"module.module.decoder.layers.{self.layer_idx}"

    @property
    def sglang_prefix(self) -> str:
        return f"model.layers.{self.layer_idx}"


@dataclass(frozen=True)
class HybridModelTopology:
    spec: Qwen3_5MoeSpec
    layers: tuple[HybridLayerSpec, ...]

    @property
    def gdn_layer_indices(self) -> tuple[int, ...]:
        return tuple(layer.layer_idx for layer in self.layers if layer.kind == "linear_attention")

    @property
    def full_attention_layer_indices(self) -> tuple[int, ...]:
        return tuple(layer.layer_idx for layer in self.layers if layer.kind == "full_attention")

    def layer_kind(self, layer_idx: int) -> LayerKind:
        if not 0 <= layer_idx < len(self.layers):
            raise IndexError(layer_idx)
        return self.layers[layer_idx].kind

    def expected_hf_shapes(
        self,
        *,
        expert_format: ExpertFormat = "fused",
        include_visual: bool = False,
        include_mtp: bool = False,
    ) -> dict[str, Shape]:
        if expert_format not in ("fused", "unfused"):
            raise ValueError(f"Unknown expert format {expert_format!r}")
        vision = None
        if include_visual:
            vision = dict(self.spec.vision_shape_config)
            if not vision:
                raise ValueError("Vision shapes require a vision fingerprint")
        shapes = checkpoint_shapes(
            self.spec.checkpoint_config(),
            tuple(layer.kind for layer in self.layers),
            vision=vision,
            mtp_layers=self.spec.mtp_num_hidden_layers if include_mtp else 0,
        )
        if expert_format == "fused":
            return shapes
        for gate_up in tuple(name for name in shapes if name.endswith(".experts.gate_up_proj")):
            prefix = gate_up.removesuffix(".gate_up_proj")
            count, merged, hidden = shapes.pop(gate_up)
            down = shapes.pop(f"{prefix}.down_proj")[1:]
            for expert in range(count):
                for projection, shape in zip(
                    _EXPERT_PROJECTIONS,
                    ((merged // 2, hidden), (merged // 2, hidden), down),
                    strict=True,
                ):
                    shapes[f"{prefix}.{expert}.{projection}.weight"] = shape
        return shapes

    def node_names(self) -> tuple[str, ...]:
        nodes = tuple(
            f"layers.{layer.layer_idx}.{kind}"
            for layer in self.layers
            for kind in (layer.kind, *_MOE_NODES)
        )
        return ("embedding", *nodes, "final_layernorm", "lm_head")

    def node_kind(self, node_name: str) -> str:
        if node_name not in self.node_names():
            raise KeyError(f"Unknown node {node_name!r}")
        return node_name.rsplit(".", 1)[-1]


def build_hybrid_topology(spec: Qwen3_5MoeSpec) -> HybridModelTopology:
    if spec.full_attention_interval <= 0:
        raise ValueError("full_attention_interval must be positive")
    if len(spec.layer_types) != spec.num_hidden_layers:
        raise ValueError("num_hidden_layers must match the number of layer_types")
    return HybridModelTopology(
        spec,
        tuple(
            HybridLayerSpec(index, kind, *divmod(index, spec.full_attention_interval))
            for index, kind in enumerate(spec.layer_types)
        ),
    )
