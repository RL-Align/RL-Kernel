# SPDX-License-Identifier: Apache-2.0
"""Bridge storage to Muse logical text weights. All reshaping happens at load time."""

from __future__ import annotations

import json
from contextlib import ExitStack
from pathlib import Path

import torch
from torch import nn

from rl_engine.contracts.operators.gated_attention import NUM_KV_HEADS
from rl_engine.models.muse_glimmer.loader import check_runtime_binding, verify_checkpoint
from rl_engine.models.muse_glimmer.workload import OFFICIAL_PARALLEL_LAYOUT, text_weight_schema

PREFIX = "model.language_model."
PADDED = OFFICIAL_PARALLEL_LAYOUT["padded_vocab_size"]


def split_qkvg(weight: torch.Tensor, *, groups: int, head_dim: int = 128):
    """Invert Bridge's final per-group packing of 16 Q, 16 gate, K and V heads.

    Input is a complete projection or whole GQA groups, never a TP cut through a group.
    """
    if weight.ndim != 2 or groups not in (1, 2) or weight.size(0) != groups * 34 * head_dim:
        raise ValueError("expected whole Muse groups of 16 queries, 16 gates and K,V")
    packed = weight.view(groups, 34, head_dim, -1)
    return tuple(
        rows.reshape(-1, weight.size(1)).contiguous()
        for rows in (packed[:, :16], packed[:, 32], packed[:, 33], packed[:, 16:32])
    )


def split_fc1(weight: torch.Tensor):
    """Bridge stores the local SwiGLU gate rows followed by the local up rows."""
    if weight.ndim != 2 or not weight.size(0) or weight.size(0) % 2:
        raise ValueError("expected equally sized gate and up projections")
    return weight.chunk(2, dim=0)


def _kv_copies(tp):
    return max(1, tp // NUM_KV_HEADS)


def partition(name, shape, rank, tp):
    """Return a safetensors slice and the *physical* size, including zero padding."""
    if tp not in (1, 2, 4, 8) or not 0 <= rank < tp:
        raise ValueError("invalid Muse TP rank or size")
    if len(shape) == 1:
        return (slice(None),), shape
    size = list(shape)
    dim = int(name.endswith((".o_proj.weight", ".down_proj.weight")))
    if name in (PREFIX + "embed_tokens.weight", "lm_head.weight"):
        size[0] = PADDED
    if name.endswith((".k_proj.weight", ".v_proj.weight")):
        copies = _kv_copies(tp)
        rank, tp = rank // copies, tp // copies
    size[dim] //= tp
    selection = [slice(None), slice(None)]
    selection[dim] = slice(rank * size[dim], min((rank + 1) * size[dim], shape[dim]))
    return tuple(selection), tuple(size)


def _split_modules(module, fused, keys, shapes, *, preserve):
    # Remove the native Parameters *before* DDP buckets and optimizer groups exist.
    old = getattr(module, fused)
    if preserve:
        parts = (
            split_qkvg(old.weight, groups=shapes[1][0] // 128)
            if fused == "linear_qkv"
            else split_fc1(old.weight)
        )
    else:
        parts = [None] * len(keys)
    for key, (rows, width), part in zip(keys, shapes, parts, strict=True):
        proj = nn.Linear(width, rows, bias=False, device="meta", dtype=torch.bfloat16)
        data = old.weight.new_empty((rows, width))
        if part is not None:
            if part.shape != data.shape:
                raise ValueError("native projection does not match local logical shape")
            data.copy_(part)
        proj.weight = nn.Parameter(data, old.weight.requires_grad)
        proj.weight.tensor_model_parallel = True
        proj.weight.partition_dim = 0
        proj.weight.partition_stride = 1
        setattr(module, key, proj)
    delattr(module, fused)


@torch.no_grad()
def separate_projections(model, rank, tp, *, preserve=False):
    """Install logical parameters directly from the HF schema, before HF loading.

    Avoid building full fused tensors for TP4/8 where a native partition cuts
    through a GQA group. The HF checkpoint already stores each projection.
    Use preserve=True only for already loaded whole-group Bridge projections.
    """
    if preserve and tp > 2:
        raise ValueError("load split HF weights for TP4/8, native shards cut GQA groups")
    schema = text_weight_schema()
    for i, layer in enumerate(model.decoder.layers):
        for module, kind, fused, keys in (
            (layer.self_attention, "self_attn", "linear_qkv", ("q", "k", "v", "gate")),
            (layer.mlp, "mlp", "linear_fc1", ("gate", "up")),
        ):
            names = [f"{PREFIX}layers.{i}.{kind}.{k}_proj.weight" for k in keys]
            shapes = [partition(n, schema[n], rank, tp)[1] for n in names]
            _split_modules(module, fused, [k + "_proj" for k in keys], shapes, preserve=preserve)
        if rank % _kv_copies(tp):
            # KV backward assembles identical full gradients within each contiguous group.
            # Megatron skips shared copies in the norm and clips every optimizer parameter.
            # Keep TP shard metadata, shared_embedding and DP sync unchanged.
            layer.self_attention.k_proj.weight.shared = True
            layer.self_attention.v_proj.weight.shared = True


def logical_weights(model):
    """Expose the exact trainable tensors under the logical keys used by weight sync."""
    weights = {
        PREFIX + "embed_tokens.weight": model.embedding.word_embeddings.weight,
        PREFIX + "norm.weight": model.decoder.final_norm.weight,
        "lm_head.weight": model.output_layer.weight,
    }
    for i, layer in enumerate(model.decoder.layers):
        a, m = layer.self_attention, layer.mlp
        entries = {
            "input_layernorm": layer.input_layernorm,
            "post_attention_layernorm": a.post_layernorm,
            "pre_feedforward_layernorm": layer.pre_mlp_layernorm,
            "post_feedforward_layernorm": m.post_layernorm,
            "self_attn.q_proj": a.q_proj,
            "self_attn.k_proj": a.k_proj,
            "self_attn.v_proj": a.v_proj,
            "self_attn.gate_proj": a.gate_proj,
            "self_attn.o_proj": a.linear_proj,
            "mlp.gate_proj": m.gate_proj,
            "mlp.up_proj": m.up_proj,
            "mlp.down_proj": m.linear_fc2,
        }
        for key, module in entries.items():
            weights[f"{PREFIX}layers.{i}.{key}.weight"] = module.weight
    return weights


def _groups(module, names, fused):
    if hasattr(module, fused):
        raise ValueError(f"unexpected fused projection: {fused}")
    return [[name] for name in names if hasattr(module, name)]


@torch.no_grad()
def load_text_weights(model, root):
    """VIME's post-DDP HF load hook. Never replace a parameter after registration."""
    from safetensors import safe_open

    runtime = model._muse_runtime
    runtime.checkpoint = None
    root = Path(root)
    report = verify_checkpoint(root, verify_shard_sha256=True)
    (architecture,) = json.loads((root / "config.json").read_text())["architectures"]
    for layer in model.decoder.layers:

        check_runtime_binding(
            model_class=architecture,
            attention_projection_grouping=_groups(
                layer.self_attention, ("q_proj", "k_proj", "v_proj", "gate_proj"), "linear_qkv"
            ),
            mlp_projection_grouping=_groups(layer.mlp, ("gate_proj", "up_proj"), "linear_fc1"),
            speculative_decoding=False,
        )
    index = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
    schema = text_weight_schema()
    weights = logical_weights(model)
    trainable = {p for p in model.parameters() if p.requires_grad}
    if (
        weights.keys() != schema.keys()
        or len(set(weights.values())) != len(schema)
        or not trainable.issubset(set(weights.values()))
    ):
        raise ValueError("expected distinct parameters for all 52 Muse text layers")
    with ExitStack() as stack:
        files = {}
        for name, parameter in weights.items():
            key = index[name]
            if key not in files:
                files[key] = stack.enter_context(
                    safe_open(root / key, framework="pt", device="cpu")
                )
            selection, shape = partition(name, schema[name], runtime.rank, runtime.tp)
            if parameter.shape != shape or parameter.dtype != torch.bfloat16:
                raise ValueError(
                    f"unexpected Muse parameter {name}: {parameter.shape}, {parameter.dtype}"
                )
            shard = files[key].get_slice(name)[selection]
            if shard.shape != shape:
                if name not in (PREFIX + "embed_tokens.weight", "lm_head.weight") or (
                    runtime.rank != runtime.tp - 1 or shard.shape != (shape[0] - 704, shape[1])
                ):
                    raise ValueError(f"unexpected checkpoint slice for {name}")
                parameter[len(shard) :].zero_()
            # Includes the exact final norm. Never round-trip through BF16 w-1.
            parameter[: len(shard)].copy_(shard)
    runtime.checkpoint = report.revision
