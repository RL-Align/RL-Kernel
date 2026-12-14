# SPDX-License-Identifier: Apache-2.0
"""Opt-in, eager-only worker diagnostics. Hash now, before scratch buffers are reused."""

from functools import partial
from itertools import zip_longest

import torch

from rl_engine.models.qwen4.spec import LAYER_TYPES
from rl_engine.moe.contract import tensor_sha256


def start_trace(model):
    """Record in execution order. Keep the deferred HC inputs separate."""
    rows = []
    handles = []

    def save(layer, role, tensor):
        rows.append(
            dict(
                layer_id=layer,
                layer_type=LAYER_TYPES[layer],
                tensor_role=role,
                dtype=str(tensor.dtype),
                shape=list(tensor.shape),
                sha256=tensor_sha256(tensor),
                weight_version=getattr(model, "rlk_weight_version", None),
            )
        )

    def observe(i, role, module, args, result):
        if role == "qsa_blocks":
            selected, _ = result
            save(i, role, selected)
        elif role == "hc":
            hidden, block, injection = result
            save(i, "hc_hidden", hidden)
            if isinstance(block, torch.Tensor):
                save(i, "moe", block)
            else:
                for name in ("routed", "shared", "shared_gate"):
                    save(i, name, getattr(block, name))
            save(i, "hc_injection", injection)
        else:
            save(i, role, result)

    modules = []
    for i, layer in enumerate(model.language_model.model.layers):
        if layer.ple is not None:
            modules.append((i, "ple", layer.ple))
        if LAYER_TYPES[i] == "linear_attention":
            modules.append((i, "gdn", layer.linear_attn))
        else:
            # The indexer reuses the same block-ID buffer across layers.
            modules.append((i, "qsa_blocks", layer.self_attn.indexer))
            modules.append((i, "qsa", layer.self_attn))
        modules.append((i, "hc", layer))
    for i, role, module in modules:
        handles.append(module.register_forward_hook(partial(observe, i, role)))
    return rows, handles


def first_drift(expected, actual):
    """Find the first difference for identical teacher-forced execution layouts."""
    for index, (left, right) in enumerate(zip_longest(expected, actual)):
        if left != right:
            return {"index": index, "expected": left, "actual": right}
    return None
