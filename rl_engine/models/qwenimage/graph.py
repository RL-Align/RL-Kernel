# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Strict Qwen-Image graph: node names, owning RFC #386 rows and operator bindings.

The node order is the execution order of ``QwenImageTransformer2DModel`` in the
pinned Diffusers revision. The module needs neither torch nor a GPU.

Some rows were merged twice, as a single-GPU operator and as a TP operator, with
different reduction orders. ``BINDINGS`` names the one that the strict model uses.
Rows with parameters or a head/channel reduction use the TP or replicated form at
every world size, including one: otherwise TP could not equal one GPU. On B200 the
single-GPU ``txt_in_rmsnorm_linear``, ``timestep_embed_mlp`` and Triton
``mlp_down_gemm`` return other bytes than these forms. Rows that work on single
tokens use their WS1 kernel.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

REPO = "Qwen/Qwen-Image"
REVISION = "75e0b4be04f60ec59a75f475837eced720f823b6"
DIFFUSERS_REVISION = "20acd92832a021a50b45a06a7f108dec5a09be24"  # v0.44.0

NUM_LAYERS = 60
NUM_HEADS = 24
HEAD_DIM = 128
HIDDEN = NUM_HEADS * HEAD_DIM

IMAGE, TEXT, JOINT = "image", "text", "joint"
_STREAMS = (("img", IMAGE), ("txt", TEXT))

_CUDA = "rl_engine.backends.cuda."
_QWEN = _CUDA + "model_specific.qwenimage."


@dataclass(frozen=True)
class Binding:
    """Operators of the strict path for one row; ``pending`` rows are not merged yet."""

    entries: tuple[str, ...]  # "module:attribute", in call order
    pending: tuple[str, ...] = ()


BINDINGS: Mapping[str, Binding] = {
    "latent_proj_gemm": Binding((_QWEN + "replicated_modules:replicated_linear",)),
    "txt_in_rmsnorm_linear": Binding(
        (
            "rl_engine.ops.norm.canonical_rmsnorm:canonical_cuda_rmsnorm",
            _QWEN + "replicated_modules:replicated_linear",
        )
    ),
    "timestep_embed_mlp": Binding((_QWEN + "replicated_modules:replicated_linear",)),
    "multi_axis_rope": Binding((_CUDA + "rope.multi_axis_rope:MultiAxisRoPECudaOp",)),
    "adaln_mod_projection": Binding((_QWEN + "replicated_modules:replicated_silu_projection",)),
    "adaln_modulation": Binding((_CUDA + "norm.adaln_modulation:CudaAdaLNModulationOp",)),
    "qkv_bias_gemm": Binding((_QWEN + "tp_qkv_bias_gemm:QwenImageTPQKVBiasGemmCudaOp",)),
    "qk_rmsnorm": Binding((_QWEN + "replicated_modules:replicated_qk_rmsnorm",)),
    "joint_attention_fused": Binding(
        (), ("joint_attn_qk_gemm", "joint_attn_av_gemm", "joint_attention_fused")
    ),
    "attn_out_bias_gemm": Binding(
        (_QWEN + "tp_attn_out_bias_gemm:QwenImageTPAttnOutBiasGemmCudaOp",)
    ),
    "adaln_gate_residual": Binding((), ("adaln_gate_residual",)),
    "tp_mlp_gemm_gelu": Binding((_QWEN + "tp_mlp_gemm_gelu:QwenImageTPMlpGemmGeluCudaOp",)),
    "final_adaln_out": Binding((_QWEN + "final_adaln_out:QwenImageFinalAdaLNOutCudaOp",)),
}


@dataclass(frozen=True)
class GraphNode:
    path: str  # unique, e.g. ``transformer_blocks.7.attention``
    stage: str  # stem | transformer_blocks | output
    layer: int | None
    node: str
    stream: str
    row: str  # key of BINDINGS
    output_dtype: str  # "bf16" or "fp32"
    parameters: tuple[str, ...] = ()  # released checkpoint names


def _wb(*modules: str) -> tuple[str, ...]:
    return tuple(f"{module}.{kind}" for module in modules for kind in ("weight", "bias"))


_TIME_MLP = "time_text_embed.timestep_embedder."
# (node, stream, row, output dtype, parameters)
_Spec = tuple[str, str, str, str, tuple[str, ...]]

STEM_NODES: tuple[_Spec, ...] = (
    ("img_in", IMAGE, "latent_proj_gemm", "bf16", _wb("img_in")),
    ("txt_in", TEXT, "txt_in_rmsnorm_linear", "bf16", ("txt_norm.weight", *_wb("txt_in"))),
    (
        "time_embed",
        JOINT,
        "timestep_embed_mlp",
        "bf16",
        _wb(_TIME_MLP + "linear_1", _TIME_MLP + "linear_2"),
    ),
    ("rope_table", JOINT, "multi_axis_rope", "fp32", ()),
)
OUTPUT_NODES: tuple[_Spec, ...] = (
    ("norm_out", IMAGE, "final_adaln_out", "bf16", _wb("norm_out.linear")),
    ("proj_out", IMAGE, "latent_proj_gemm", "bf16", _wb("proj_out")),
)


def _block_nodes() -> tuple[_Spec, ...]:
    attention = {
        "img": (("attn.to_q", "attn.to_k", "attn.to_v"), "attn.norm_", "attn.to_out.0"),
        "txt": (
            ("attn.add_q_proj", "attn.add_k_proj", "attn.add_v_proj"),
            "attn.norm_added_",
            "attn.to_add_out",
        ),
    }
    nodes: list[_Spec] = []

    def add(name: str, stream: str, row: str, parameters: tuple[str, ...] = ()) -> None:
        nodes.append((name, stream, row, "bf16", parameters))

    for s, stream in _STREAMS:
        add(f"{s}_mod", stream, "adaln_mod_projection", _wb(f"{s}_mod.1"))
    for s, stream in _STREAMS:
        add(f"{s}_norm1", stream, "adaln_modulation")
    for s, stream in _STREAMS:
        add(f"{s}_qkv", stream, "qkv_bias_gemm", _wb(*attention[s][0]))
    for s, stream in _STREAMS:
        for head in ("q", "k"):
            add(f"{s}_{head}_norm", stream, "qk_rmsnorm", (f"{attention[s][1]}{head}.weight",))
    for s, stream in _STREAMS:
        for head in ("q", "k"):
            add(f"{s}_{head}_rope", stream, "multi_axis_rope")
    add("attention", JOINT, "joint_attention_fused")
    for s, stream in _STREAMS:
        add(f"{s}_attn_out", stream, "attn_out_bias_gemm", _wb(attention[s][2]))
    for s, stream in _STREAMS:
        add(f"{s}_residual1", stream, "adaln_gate_residual")
    for s, stream in _STREAMS:
        add(f"{s}_norm2", stream, "adaln_modulation")
        add(f"{s}_mlp", stream, "tp_mlp_gemm_gelu", _wb(f"{s}_mlp.net.0.proj", f"{s}_mlp.net.2"))
        add(f"{s}_residual2", stream, "adaln_gate_residual")
    return tuple(nodes)


BLOCK_NODES = _block_nodes()
BLOCK_NODE_NAMES = tuple(spec[0] for spec in BLOCK_NODES)

# The text output of the last block is discarded, so these nodes get no gradient there.
LAST_BLOCK_UNUSED = ("txt_attn_out", "txt_residual1", "txt_norm2", "txt_mlp", "txt_residual2")


def build_graph(num_layers: int = NUM_LAYERS) -> tuple[GraphNode, ...]:
    """Return every node in execution order."""
    if type(num_layers) is not int or num_layers < 1:
        raise ValueError("num_layers must be a positive integer")
    nodes = [GraphNode(s[0], "stem", None, *s) for s in STEM_NODES]
    for layer in range(num_layers):
        prefix = f"transformer_blocks.{layer}."
        for name, stream, row, dtype, parameters in BLOCK_NODES:
            names = tuple(prefix + p for p in parameters)
            nodes.append(
                GraphNode(
                    prefix + name, "transformer_blocks", layer, name, stream, row, dtype, names
                )
            )
    nodes.extend(GraphNode(s[0], "output", None, *s) for s in OUTPUT_NODES)
    return tuple(nodes)


_ROPE_TABLE = "rl_engine.ops.rope.multi_axis_rope:build_multi_axis_cos_sin"


def node_entries(node: GraphNode) -> tuple[str, ...]:
    """Operators that one forward pass calls at ``node``, in call order; empty if pending."""
    if node.node == "time_embed":
        return BINDINGS[node.row].entries * 2  # linear_1 and linear_2
    if node.node == "rope_table":
        return (_ROPE_TABLE,)  # built on the CPU; the binding of the row rotates Q and K
    return BINDINGS[node.row].entries
