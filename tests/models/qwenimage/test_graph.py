# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

import importlib

import pytest

from rl_engine.models.qwenimage import graph as g


def test_graph_covers_the_released_checkpoint():
    nodes = g.build_graph()
    paths = [node.path for node in nodes]
    parameters = [name for node in nodes for name in node.parameters]
    assert len(set(paths)) == len(paths) == 4 + 60 * len(g.BLOCK_NODES) + 2
    # The safetensors index of the pinned revision lists 1933 tensors: 32 per block and 13 others.
    assert len(set(parameters)) == len(parameters) == 60 * 32 + 13
    assert {
        "transformer_blocks.59.attn.to_add_out.bias",
        "transformer_blocks.0.attn.norm_added_q.weight",
        "transformer_blocks.7.txt_mlp.net.0.proj.weight",
        "time_text_embed.timestep_embedder.linear_2.bias",
        "txt_norm.weight",
    } <= set(parameters)


def test_block_order_follows_diffusers():
    names = g.BLOCK_NODE_NAMES
    assert len(set(names)) == len(names) == 25
    index = names.index
    assert index("img_qkv") < index("img_q_norm") < index("img_q_rope") < index("attention")
    assert index("attention") < index("img_attn_out") < index("img_residual1") < index("img_norm2")
    assert index("img_residual2") < index("txt_norm2")  # the image MLP runs before the text MLP
    assert set(g.LAST_BLOCK_UNUSED) <= set(names)


def test_every_row_has_a_binding():
    rows = {node.row for node in g.build_graph(1)}
    assert rows == set(g.BINDINGS)
    for row, binding in g.BINDINGS.items():
        assert bool(binding.entries) != bool(binding.pending), row


@pytest.mark.parametrize("row", [r for r, b in g.BINDINGS.items() if b.entries])
def test_bound_operators_exist(row):
    for entry in g.BINDINGS[row].entries:
        module, attribute = entry.split(":")
        assert callable(getattr(importlib.import_module(module), attribute))


def test_node_entries():
    entries = {node.node: g.node_entries(node) for node in g.build_graph(1)}
    assert entries["time_embed"] == g.BINDINGS["timestep_embed_mlp"].entries * 2
    assert entries["img_q_rope"] == g.BINDINGS["multi_axis_rope"].entries
    assert entries["attention"] == ()
    (table,) = entries["rope_table"]
    module, attribute = table.split(":")
    assert callable(getattr(importlib.import_module(module), attribute))


@pytest.mark.parametrize("layers", [0, -1, True, 2.0])
def test_invalid_layer_count(layers):
    with pytest.raises(ValueError):
        g.build_graph(layers)
