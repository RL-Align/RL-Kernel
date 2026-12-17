# SPDX-License-Identifier: Apache-2.0
"""Opt-in, eager-only worker diagnostics. Hash now, before scratch buffers are reused."""

import hashlib
import json
from functools import partial
from itertools import zip_longest

import torch

from rl_engine.models.qwen4.spec import LAYER_TYPES
from rl_engine.moe.contract import tensor_bytes

_SUBLAYERS = {
    "ple": "ple_conv",
    "gdn": "gdn_out_proj",
    "qsa_blocks": "qsa_block_select",
    "qsa": "qsa_out_proj",
    "hc_hidden": "hc_combine",
    "hc_injection": "hc_lowrank_mix",
    "moe": "moe_combine",
    "routed": "moe_routed_experts",
    "shared": "moe_shared_expert",
    "shared_gate": "moe_shared_expert",
}


def _dense_hash(tensor):
    # QW4-02 dense, little-endian CUDA framing. The provenance module is
    # not yet part of the base branch.
    header = json.dumps([str(tensor.dtype), list(tensor.shape)], separators=(",", ":"))
    digest = hashlib.sha256(header.encode() + b"\0")
    digest.update(tensor_bytes(tensor))
    return digest.hexdigest()


def start_trace(model, *, gate_hash=False):
    """Record execution order and the deferred HC inputs.

    With QW4-53 installed, gate_hash uses its tensor framing. Callers must
    supply execution metadata and state hashes to LayerTraceRecord.from_mapping.
    """
    # The pending QW4-53 gate uses a different dtype/shape framing.
    if gate_hash:
        from rl_engine.validation.models.qwen4_strict_logp_gate import tensor_sha256 as hash_tensor
    else:
        hash_tensor = _dense_hash

    rows = []
    layers = model.language_model.model.layers
    handles = []

    def save(layer, role, tensor):
        kind = "gdn" if LAYER_TYPES[layer] == "linear_attention" else "qsa"
        split = "not_applicable"
        if role == "ple":
            kind = "ple"
        elif kind == "qsa":
            impl = getattr(layers[layer].self_attn, "impl", None)
            split = getattr(impl, "rlk_split_policy", "vllm_auto")
        rows.append(
            dict(
                layer_id=layer,
                layer_type=kind,
                sublayer=_SUBLAYERS[role],
                hc_stream=None,
                split_policy=split,
                tensor_role=role,
                dtype=str(tensor.dtype),
                shape=list(tensor.shape),
                tensor_hash=hash_tensor(tensor),
                hash_scheme="QW4-53" if gate_hash else "QW4-02",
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
    for i, layer in enumerate(layers):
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
