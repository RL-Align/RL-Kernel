# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Single-sequence Gemma 4 hybrid attention and cache replay at the last text token."""

from __future__ import annotations

from typing import Any

import torch
from torch import Tensor

from rl_engine.models.gemma.gemma4_operator_trace import (
    FULL_ATTENTION,
    SLIDING_ATTENTION,
    Gemma4Spec,
)
from rl_engine.reference.attention.stateful_kv import StatefulKVCache
from rl_engine.validation.ablation.gemma4_overlay import (
    compare_gemma4_boundaries,
    gemma4_ablation_overlay,
)


def _geometry(spec: Gemma4Spec, family: str) -> tuple[int, int]:
    if family == SLIDING_ATTENTION:
        return spec.num_key_value_heads, spec.head_dim
    return spec.num_global_key_value_heads, spec.global_head_dim


def _matches_geometry(spec: Gemma4Spec, family: str, q: Tensor, k: Tensor, v: Tensor) -> bool:
    heads, dim = _geometry(spec, family)
    return (
        q.shape == (spec.num_attention_heads, dim)
        and k.shape[1:] == (heads, dim)
        and k.shape == v.shape
    )


def _check_capture(
    q: Tensor, k: Tensor, v: Tensor, layer_index: int, captured_layer_index: int | None
) -> tuple[Gemma4Spec, str]:
    spec = Gemma4Spec.from_manifest()
    if type(layer_index) is not int or not 0 <= layer_index < spec.num_hidden_layers:
        raise ValueError("layer_index must identify a layer in the Gemma 4 manifest")
    family = spec.layer_type(layer_index)
    if captured_layer_index is not None and (
        type(captured_layer_index) is not int or captured_layer_index != layer_index
    ):
        raise ValueError("A4: captured_layer_index does not match the requested layer")
    for name, value, rank in (("q", q, 2), ("k", k, 3), ("v", v, 3)):
        if (
            not isinstance(value, Tensor)
            or value.ndim != rank
            or not value.numel()
            or value.layout != torch.strided
            or value.device.type not in ("cpu", "cuda")
            or value.dtype not in (torch.float16, torch.bfloat16, torch.float32)
        ):
            raise ValueError(f"{name} must be a nonempty rank-{rank} floating tensor")
    if not _matches_geometry(spec, family, q, k, v):
        raise ValueError(f"A4: wrong_layer_geometry for {family}")
    if not (q.device == k.device == v.device and q.dtype == k.dtype == v.dtype):
        raise ValueError("Q, K and V must share a device and dtype")
    if k.size(0) > spec.max_position_embeddings:
        raise ValueError("prefix exceeds Gemma 4 context length")
    if not bool(torch.isfinite(q).all() & torch.isfinite(k).all() & torch.isfinite(v).all()):
        raise ValueError("Q, K and V must be finite")
    return spec, family


def _attention(
    q: Tensor, k: Tensor, v: Tensor, block_size: int, *, reverse: bool = False
) -> dict[str, Tensor]:
    """GQA with Gemma 4 unit scale. Merge max, mass and unnormalized output in FP32."""
    tokens, heads, dim = k.shape
    starts = range(0, tokens, block_size)
    with torch.autocast(device_type=q.device.type, enabled=False):
        query = q.float().reshape(heads, -1, dim)
        for i, start in enumerate(reversed(starts) if reverse else starts):
            block = slice(start, start + block_size)
            # Canonicalize the block strides for both direct and stateful reads.
            scores = torch.bmm(query, k[block].float().contiguous().permute(1, 2, 0))
            peak = scores.amax(-1, keepdim=True)
            weights = (scores - peak).exp()
            mass = weights.sum(-1, keepdim=True)
            weighted = torch.bmm(weights, v[block].float().contiguous().transpose(0, 1))
            if i == 0:
                maximum, total, acc = peak, mass, weighted
            else:
                new_max = torch.maximum(maximum, peak)
                old_scale, new_scale = (maximum - new_max).exp(), (peak - new_max).exp()
                total = total * old_scale + mass * new_scale
                acc = acc * old_scale + weighted * new_scale
                maximum = new_max
        return {
            "lse": (maximum + total.log()).reshape(-1),
            "output": (acc / total).reshape_as(q),
        }


@torch.no_grad()
def run_hybrid_layer_type_ablation(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    *,
    layer_index: int,
    captured_layer_index: int | None = None,
) -> dict[str, Any]:
    """Reject a foreign geometry (A4), then switch only attention visibility (A3).

    Supply post-norm, post-RoPE tail Q [32, D] and the unpadded K/V prefix
    [tokens, KV heads, D] including that token. V has no RoPE. Positions start
    at zero. Pass captured_layer_index to check even same-family provenance.
    """
    spec, family = _check_capture(q, k, v, layer_index, captured_layer_index)
    other = FULL_ATTENTION if family == SLIDING_ATTENTION else SLIDING_ATTENTION
    rejected = not _matches_geometry(spec, other, q, k, v)
    gate = next(
        p
        for p in gemma4_ablation_overlay()["gemma4"]["subprobes"]
        if p["name"] == "wrong_layer_geometry"
    )
    tokens, heads, dim = k.shape
    positions = torch.arange(tokens, device=q.device)

    # Keep the reduction extent and the QK scores identical in both arms.
    # Slicing the prefix would also move the block boundaries.
    with torch.autocast(device_type=q.device.type, enabled=False):
        query = q.float().reshape(heads, -1, dim)
        scores = torch.bmm(query, k.float().permute(1, 2, 0))
        values = v.float().transpose(0, 1)

        def capture(policy: str) -> dict[str, Tensor]:
            start = tokens - spec.sliding_window if policy == SLIDING_ATTENTION else 0
            allowed = positions >= start
            masked = scores.masked_fill(~allowed, -torch.inf)
            return {
                "allowed": allowed,
                "lse": torch.logsumexp(masked, dim=-1).reshape(-1),
                "output": torch.bmm(masked.softmax(dim=-1), values).reshape_as(q),
            }

        report = compare_gemma4_boundaries(
            "sliding_vs_full_attention", capture(family), capture(other)
        )
    return {
        "layer_index": layer_index,
        "layer_type": family,
        "injected_layer_type": other,
        "prefix_tokens": tokens,
        "arms": {
            "wrong_layer_geometry": {
                "probe": gate,
                "captured_kv_shape": list(k.shape[1:]),
                "injected_kv_shape": list(_geometry(spec, other)),
                "rejected": rejected,
            },
            "sliding_vs_full_attention": report,
        },
    }


def _decode_tail(k: Tensor, v: Tensor, chunk: int) -> tuple[Tensor, Tensor]:
    """Write prefix chunks, then append the final token as a separate decode step."""
    tokens, heads, dim = k.shape
    cache = StatefulKVCache.allocate(
        n_layers=1,
        batch=1,
        n_kv_heads=heads,
        max_seq_len=tokens,
        head_dim=dim,
        dtype=k.dtype,
        device=k.device,
    )
    keys, values = k.transpose(0, 1)[None], v.transpose(0, 1)[None]
    for i in range(0, tokens - 1, chunk):
        end = min(i + chunk, tokens - 1)
        cache.write(keys[:, :, i:end], values[:, :, i:end])
    cache.write(keys[:, :, -1:], values[:, :, -1:])
    actual_k, actual_v, length = cache.read()
    if length != tokens or not bool(cache.read_valid_mask().all()):
        raise ValueError("invalid cursor or holes in unpadded decode cache")
    return actual_k[0].transpose(0, 1), actual_v[0].transpose(0, 1)


def _layout_views(
    positions: Tensor, k: Tensor, v: Tensor, sliding: bool, window: int
) -> tuple[dict[str, Tensor], dict[str, Tensor]]:
    # Each active token has a unique writer slot. A linear reader starts at
    # slot zero. A ring reader addresses absolute positions modulo the window.
    linear = torch.arange(positions.numel(), device=k.device)
    ring = positions % window
    write, wrong_read = (ring, linear) if sliding else (linear, ring)
    aligned, swapped = {}, {}
    for name, x in (("position", positions), ("key", k), ("value", v)):
        storage = torch.empty_like(x)
        storage.index_copy_(0, write, x)
        aligned[name] = storage.index_select(0, write)
        swapped[name] = storage.index_select(0, wrong_read)
    return aligned, swapped


@torch.no_grad()
def run_hybrid_kv_cache_ablation(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    *,
    layer_index: int,
    captured_layer_index: int | None = None,
    block_size: int = 128,
    prefill_chunk_size: int | None = None,
) -> dict[str, Any]:
    """Replay a complete unpadded prefix with the same inputs as the layer probe.

    Compare a direct tail with a stateful prefill/decode handoff. Separately,
    misread the cache layout, double the attention block size, or reverse the
    merge of intact blocks. The cache here is a local diagnostic fixture.
    """
    spec, family = _check_capture(q, k, v, layer_index, captured_layer_index)
    tokens = k.size(0)
    if tokens < 2:
        raise ValueError("prefill and decode require at least two tokens")
    if type(block_size) is not int or block_size <= 0:
        raise ValueError("block_size must be a positive integer")
    chunk = tokens - 1 if prefill_chunk_size is None else prefill_chunk_size
    if type(chunk) is not int or chunk <= 0:
        raise ValueError("prefill_chunk_size must be a positive integer")

    sliding = family == SLIDING_ATTENTION
    start = max(0, tokens - spec.sliding_window) if sliding else 0
    positions = torch.arange(start, tokens, device=k.device)
    keys, values = k[start:], v[start:]
    baseline = _attention(q, keys, values, block_size)
    tail_k, tail_v = _decode_tail(k, v, chunk)
    aligned, swapped = _layout_views(
        positions, tail_k[start:], tail_v[start:], sliding, spec.sliding_window
    )
    for view in (aligned, swapped):
        view.update(_attention(q, view["key"], view["value"], block_size))
    control = compare_gemma4_boundaries(
        "cache_prefill_decode_tail",
        {"position": positions, "key": keys, "value": values, **baseline},
        aligned,
    )
    return {
        "layer_index": layer_index,
        "layer_type": family,
        "prefix_tokens": tokens,
        "active_tokens": tokens - start,
        "prefill_chunk_size": chunk,
        "layout": "ring" if sliding else "linear",
        "block_size": block_size,
        "alternate_block_size": 2 * block_size,
        "arms": {
            "cache_prefill_decode_tail": control,
            "sliding_vs_full_cache_layout": compare_gemma4_boundaries(
                "sliding_vs_full_cache_layout", aligned, swapped
            ),
            "cache_block_plan": compare_gemma4_boundaries(
                "cache_block_plan", baseline, _attention(q, keys, values, 2 * block_size)
            ),
            "cache_merge_order": compare_gemma4_boundaries(
                "cache_merge_order", baseline, _attention(q, keys, values, block_size, reverse=True)
            ),
        },
    }
