# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Single-sequence Gemma 4 hybrid attention and cache replay at the last text token."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch
from torch import Tensor

from rl_engine.models.gemma.gemma4_operator_trace import (
    FULL_ATTENTION,
    SLIDING_ATTENTION,
    Gemma4Spec,
)
from rl_engine.reference.attention.standard_attn import NativeAttentionOp
from rl_engine.reference.attention.stateful_kv import StatefulKVCache
from rl_engine.validation.ablation._gemma4_replay import (
    FLOATS,
    FP32,
    Capture,
    ControlPairs,
    Outputs,
    Schema,
    compare,
    overlaps,
    plan,
)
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


_GATE = "wrong_layer_geometry"
_SWITCH = "sliding_vs_full_attention"
_COPY = "cache_copy"
_HANDOFF = "cache_prefill_decode_tail"
_LAYOUT = "sliding_vs_full_cache_layout"
_BLOCK = "cache_block_plan"
_ORDER = "cache_merge_order"


def _tail_spec(c: Capture) -> tuple[Gemma4Spec, str, int, int, int]:
    spec = Gemma4Spec.from_manifest()
    if c["layer_index"] >= spec.num_hidden_layers or c["position"] >= spec.max_position_embeddings:
        raise ValueError("invalid layer_index or position")
    layer = spec.layer_type(c["layer_index"])
    heads, dim = _geometry(spec, layer)
    return spec, layer, heads, dim, c["position"] + 1


def _layer_schema(c: Capture) -> Schema:
    spec, _, _, dim, tokens = _tail_spec(c)
    return {
        "allowed": ((tokens,), (torch.bool,)),
        "lse": ((spec.num_attention_heads,), FP32),
        "output": ((spec.num_attention_heads, dim), FP32),
    }


def _cache_schema(c: Capture) -> Schema:
    spec, layer, heads, dim, tokens = _tail_spec(c)
    active = min(tokens, spec.sliding_window) if layer == SLIDING_ATTENTION else tokens
    return {
        "positions": ((active,), (torch.int64,)),
        "key": ((active, heads, dim), FLOATS),
        "value": ((active, heads, dim), FLOATS),
        "lse": ((spec.num_attention_heads,), FP32),
        "output": ((spec.num_attention_heads, dim), FP32),
    }


def _attention(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    block_size: int,
    *,
    reverse: bool = False,
    window: int | None = None,
) -> dict[str, Tensor]:
    """FP32 GQA with unit scale. A 3-D Q evaluates every causal prefill row."""
    tokens, heads, dim = k.shape
    multi = q.ndim == 3
    count = q.size(0) if multi else 1
    group = q.size(-2) // heads
    # Align the tail's active blocks with decode even after sliding-window eviction.
    start = max(0, tokens - window) if window is not None else 0
    offset = start % block_size
    starts = range(offset - block_size if offset else 0, tokens, block_size)
    with NativeAttentionOp._strict_fp32_math(q.device.type):
        query = (
            q.float()
            .reshape(count, heads, group, dim)
            .transpose(0, 1)
            .reshape(heads, count * group, dim)
        )
        if multi:
            positions = torch.arange(count, device=q.device).repeat_interleave(group)[:, None]
        for i, begin in enumerate(reversed(starts) if reverse else starts):
            block = slice(max(0, begin), begin + block_size)
            scores = torch.bmm(query, k[block].float().contiguous().permute(1, 2, 0))
            if multi:
                indices = torch.arange(
                    max(0, begin), min(tokens, begin + block_size), device=q.device
                )
                allowed = indices <= positions
                if window is not None:
                    allowed &= indices > positions - window
                scores.masked_fill_(~allowed, -torch.inf)
            # Empty blocks carry zero mass. Avoid (-inf)-(-inf) before the first visible key.
            peak = scores.amax(-1, keepdim=True).clamp_min(torch.finfo(torch.float32).min)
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
        lse = (maximum + total.log()).reshape(heads, count, group).transpose(0, 1)
        out = (acc / total).reshape(heads, count, group, dim).transpose(0, 1)
        return {"lse": lse.reshape(q.shape[:-1]), "output": out.reshape_as(q)}


@torch.no_grad()
def run_hybrid_layer_type_ablation(
    q: Tensor | None = None,
    k: Tensor | None = None,
    v: Tensor | None = None,
    *,
    layer_index: int | None = None,
    captured_layer_index: int | None = None,
    runtime_outputs: Outputs | None = None,
    control_pairs: ControlPairs | None = None,
    checks: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Validate source geometry and optional layer identity before any attention replay."""
    report, selected = plan(
        (q, k, v, layer_index),
        {_GATE, _SWITCH},
        _layer_schema,
        runtime_outputs,
        control_pairs,
        checks,
        layered=True,
        local_options=captured_layer_index is not None,
    )
    if not selected:
        return report
    assert q is not None and k is not None and v is not None and layer_index is not None
    spec, family = _check_capture(q, k, v, layer_index, captured_layer_index)
    tokens, heads, dim = k.shape
    report.update(layer_index=layer_index, layer_type=family, prefix_tokens=tokens)
    if _GATE in selected:
        gate = next(
            p for p in gemma4_ablation_overlay()["gemma4"]["subprobes"] if p["name"] == _GATE
        )
        report["arms"][_GATE] = dict(
            probe=gate,
            requested_layer_index=layer_index,
            captured_layer_index=captured_layer_index,
            captured_kv_shape=list(k.shape[1:]),
            expected_kv_shape=list(_geometry(spec, family)),
            captured_q_shape=list(q.shape),
            expected_q_shape=[spec.num_attention_heads, _geometry(spec, family)[1]],
        )
    if selected == {_GATE}:
        return report
    positions = torch.arange(tokens, device=q.device)
    with NativeAttentionOp._strict_fp32_math(q.device.type):
        query = q.float().reshape(heads, -1, dim)
        keys = k.float().permute(1, 2, 0)
        values = v.float().transpose(0, 1)

        def capture(scores: Tensor, policy: str) -> dict[str, Tensor]:
            start = tokens - spec.sliding_window if policy == SLIDING_ATTENTION else 0
            allowed = positions >= start
            masked = scores.masked_fill(~allowed, -torch.inf)
            return {
                "allowed": allowed,
                "lse": torch.logsumexp(masked, dim=-1).reshape(-1),
                "output": torch.bmm(masked.softmax(dim=-1), values).reshape_as(q),
            }

        # Both visibility policies see the same scores and reduction length.
        scores = torch.bmm(query, keys)
        base = capture(scores, family)
        if "repeat_control" in selected:
            report["repeat_control"] = compare(base, capture(torch.bmm(query, keys), family))
        if "runtime_outputs" in selected:
            assert runtime_outputs is not None
            report["runtime_outputs"] = compare(base, runtime_outputs)
        if _SWITCH in selected:
            other = FULL_ATTENTION if family == SLIDING_ATTENTION else SLIDING_ATTENTION
            report["injected_layer_type"] = other
            report["arms"][_SWITCH] = compare_gemma4_boundaries(
                _SWITCH, base, capture(scores, other)
            )
    return report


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
    q: Tensor | None = None,
    k: Tensor | None = None,
    v: Tensor | None = None,
    *,
    layer_index: int | None = None,
    captured_layer_index: int | None = None,
    block_size: int = 128,
    prefill_chunk_size: int | None = None,
    runtime_outputs: Outputs | None = None,
    control_pairs: ControlPairs | None = None,
    checks: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Compare a full [T,32,D] prefill tail to single-query decode through StatefulKVCache.

    A single [32,D] query supports the copy control and A5/A7, but cannot establish C2.
    Capture runtime key/value into storage separate from the original K/V prefix.
    """
    probes = {_COPY, _LAYOUT, _BLOCK, _ORDER}
    full = isinstance(q, Tensor) and q.ndim == 3
    if full:
        probes.add(_HANDOFF)
    report, selected = plan(
        (q, k, v, layer_index),
        probes,
        _cache_schema,
        runtime_outputs,
        control_pairs,
        checks,
        layered=True,
        local_c2=_HANDOFF,
        local_options=captured_layer_index is not None
        or prefill_chunk_size is not None
        or block_size != 128,
    )
    if not selected:
        return report
    assert q is not None and k is not None and v is not None and layer_index is not None
    if full:
        if not isinstance(k, Tensor) or k.ndim != 3 or q.size(0) != k.size(0) or q.size(0) < 2:
            raise ValueError("C2 requires all prefill queries matching the complete K/V prefix")
        if (
            q.layout != torch.strided
            or q.device.type not in ("cpu", "cuda")
            or q.device != k.device
            or not torch.isfinite(q).all()
        ):
            raise ValueError("prefill Q must be finite on the K/V device")
    tail = q[-1] if full else q
    spec, family = _check_capture(tail, k, v, layer_index, captured_layer_index)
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

    report.update(
        layer_index=layer_index,
        layer_type=family,
        prefix_tokens=tokens,
        active_tokens=tokens - start,
        prefill_chunk_size=chunk,
        layout="ring" if sliding else "linear",
        block_size=block_size,
        alternate_block_size=2 * block_size,
        cache_copy=None,
    )
    arms = report["arms"]

    original = {}
    if selected & {"repeat_control", "runtime_outputs", _COPY, _BLOCK, _ORDER}:
        original = _attention(tail, keys, values, block_size)
    if "repeat_control" in selected:
        report["repeat_control"] = compare(original, _attention(tail, keys, values, block_size))
    if "runtime_outputs" in selected:
        assert runtime_outputs is not None
        expected = {"positions": positions, "key": keys, "value": values, **original}
        check = compare(expected, runtime_outputs)
        # K/V are direct views of the original prefix. A detached view is not a snapshot.
        for name in ("key", "value"):
            if name in runtime_outputs and overlaps(expected[name], runtime_outputs[name]):
                raise ValueError(f"runtime {name} needs an independent snapshot at capture time")
        report["runtime_outputs"] = check
    if _BLOCK in selected:
        arms[_BLOCK] = compare_gemma4_boundaries(
            _BLOCK, original, _attention(tail, keys, values, 2 * block_size)
        )
    if _ORDER in selected:
        arms[_ORDER] = compare_gemma4_boundaries(
            _ORDER, original, _attention(tail, keys, values, block_size, reverse=True)
        )
    if not selected & {_COPY, _HANDOFF, _LAYOUT}:
        return report
    tail_k, tail_v = _decode_tail(k, v, chunk)
    read_k, read_v = tail_k[start:], tail_v[start:]
    # Only compare actual readbacks. Synthetic position tags belong to the layout probe.
    if selected & {_COPY, _HANDOFF}:
        decoded = {"key": read_k, "value": read_v, **_attention(tail, read_k, read_v, block_size)}
    if _COPY in selected:
        report["cache_copy"] = compare({"key": keys, "value": values, **original}, decoded)
    if _HANDOFF in selected:
        prefill = _attention(q, k, v, block_size, window=spec.sliding_window if sliding else None)
        control = compare_gemma4_boundaries(
            _HANDOFF,
            {
                "key": keys,
                "value": values,
                "lse": prefill["lse"][-1],
                "output": prefill["output"][-1],
            },
            decoded,
        )
        control.update(prefill_queries=tokens, decode_queries=1)
        arms[_HANDOFF] = control
    if _LAYOUT in selected:
        aligned, swapped = _layout_views(positions, read_k, read_v, sliding, spec.sliding_window)
        for view in (aligned, swapped):
            view.update(_attention(tail, view["key"], view["value"], block_size))
        arms[_LAYOUT] = compare_gemma4_boundaries(_LAYOUT, aligned, swapped)
    return report
