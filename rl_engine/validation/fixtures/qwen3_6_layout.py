# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Safetensors layout of the Qwen3.6 hybrid checkpoint."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

LAYER_PREFIX = "model.language_model.layers."
VISUAL_PREFIX = "model.visual."
SHARED_TENSORS = frozenset(
    (
        "model.language_model.embed_tokens.weight",
        "model.language_model.norm.weight",
        "lm_head.weight",
    )
)
Shape = tuple[int, ...]


def _decoder_layer(config: Mapping[str, Any], kind: str) -> dict[str, Shape]:
    hidden = config["hidden_size"]
    experts = config["num_experts"]
    expert_width = config["moe_intermediate_size"]
    shared_width = config["shared_expert_intermediate_size"]
    shapes = {
        "input_layernorm.weight": (hidden,),
        "post_attention_layernorm.weight": (hidden,),
        "mlp.gate.weight": (experts, hidden),
        "mlp.experts.gate_up_proj": (experts, 2 * expert_width, hidden),
        "mlp.experts.down_proj": (experts, hidden, expert_width),
        "mlp.shared_expert.gate_proj.weight": (shared_width, hidden),
        "mlp.shared_expert.up_proj.weight": (shared_width, hidden),
        "mlp.shared_expert.down_proj.weight": (hidden, shared_width),
        "mlp.shared_expert_gate.weight": (1, hidden),
    }
    if kind == "linear_attention":
        heads = config["linear_num_value_heads"]
        value_head = config["linear_value_head_dim"]
        key = config["linear_num_key_heads"] * config["linear_key_head_dim"]
        value = heads * value_head
        qkv = 2 * key + value
        attention_shapes = {
            "A_log": (heads,),
            "dt_bias": (heads,),
            "conv1d.weight": (qkv, 1, config["linear_conv_kernel_dim"]),
            "in_proj_qkv.weight": (qkv, hidden),
            "in_proj_z.weight": (value, hidden),
            "in_proj_a.weight": (heads, hidden),
            "in_proj_b.weight": (heads, hidden),
            "norm.weight": (value_head,),
            "out_proj.weight": (hidden, value),
        }
        shapes.update({f"linear_attn.{name}": shape for name, shape in attention_shapes.items()})
    else:
        head = config["head_dim"]
        query = config["num_attention_heads"] * head
        kv = config["num_key_value_heads"] * head
        attention_shapes = {
            "q_proj.weight": (2 * query, hidden),
            "k_proj.weight": (kv, hidden),
            "v_proj.weight": (kv, hidden),
            "o_proj.weight": (hidden, query),
            "q_norm.weight": (head,),
            "k_norm.weight": (head,),
        }
        shapes.update({f"self_attn.{name}": shape for name, shape in attention_shapes.items()})
    return shapes


def _vision_tower(config: Mapping[str, int]) -> dict[str, Shape]:
    hidden = config["hidden_size"]
    intermediate = config["intermediate_size"]
    patch = config["patch_size"]
    merged = hidden * config["spatial_merge_size"] ** 2
    shapes = {
        "patch_embed.proj.weight": (
            hidden,
            config["in_channels"],
            config["temporal_patch_size"],
            patch,
            patch,
        ),
        "patch_embed.proj.bias": (hidden,),
        "pos_embed.weight": (config["num_position_embeddings"], hidden),
        "merger.norm.weight": (hidden,),
        "merger.norm.bias": (hidden,),
        "merger.linear_fc1.weight": (merged, merged),
        "merger.linear_fc1.bias": (merged,),
        "merger.linear_fc2.weight": (config["out_hidden_size"], merged),
        "merger.linear_fc2.bias": (config["out_hidden_size"],),
    }
    block = {
        "attn.qkv.weight": (3 * hidden, hidden),
        "attn.qkv.bias": (3 * hidden,),
        "attn.proj.weight": (hidden, hidden),
        "attn.proj.bias": (hidden,),
        "mlp.linear_fc1.weight": (intermediate, hidden),
        "mlp.linear_fc1.bias": (intermediate,),
        "mlp.linear_fc2.weight": (hidden, intermediate),
        "mlp.linear_fc2.bias": (hidden,),
        "norm1.weight": (hidden,),
        "norm1.bias": (hidden,),
        "norm2.weight": (hidden,),
        "norm2.bias": (hidden,),
    }
    for layer in range(config["depth"]):
        shapes.update({f"blocks.{layer}.{name}": shape for name, shape in block.items()})
    return shapes


def checkpoint_shapes(
    text: Mapping[str, Any],
    layer_types: Sequence[str],
    *,
    vision: Mapping[str, int] | None,
    mtp_layers: int,
) -> dict[str, Shape]:
    hidden = text["hidden_size"]
    embedding_shape = (text["vocab_size"], hidden)
    shapes: dict[str, Shape] = {
        name: (hidden,) if name.endswith(".norm.weight") else embedding_shape
        for name in SHARED_TENSORS
    }
    for layer, kind in enumerate(layer_types):
        shapes.update(
            {
                f"{LAYER_PREFIX}{layer}.{name}": shape
                for name, shape in _decoder_layer(text, kind).items()
            }
        )
    if vision is not None:
        shapes.update(
            {f"{VISUAL_PREFIX}{name}": shape for name, shape in _vision_tower(vision).items()}
        )
    if mtp_layers:
        shapes.update(
            {
                "mtp.fc.weight": (hidden, 2 * hidden),
                "mtp.norm.weight": (hidden,),
                "mtp.pre_fc_norm_embedding.weight": (hidden,),
                "mtp.pre_fc_norm_hidden.weight": (hidden,),
            }
        )
        for layer in range(mtp_layers):
            shapes.update(
                {
                    f"mtp.layers.{layer}.{name}": shape
                    for name, shape in _decoder_layer(text, "full_attention").items()
                }
            )
    return shapes
