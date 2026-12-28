# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Gemma 4 attention probes on fixed, unpadded single-sequence captures."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import torch
from torch import Tensor

from rl_engine.models.gemma.gemma4_operator_trace import (
    FULL_ATTENTION,
    SLIDING_ATTENTION,
    Gemma4Spec,
)
from rl_engine.validation.ablation._gemma4_replay import (
    FLOATS,
    FP32,
    Capture,
    ControlPairs,
    Outputs,
    Schema,
    dimension,
    plan,
    reference,
)
from rl_engine.validation.ablation.gemma4_overlay import compare_gemma4_boundaries


def _layer(index: int) -> tuple[Gemma4Spec, str]:
    spec = Gemma4Spec.from_manifest()
    if type(index) is not int or not 0 <= index < spec.num_hidden_layers:
        raise ValueError("layer_index must identify a layer in the Gemma 4 manifest")
    return spec, spec.layer_type(index)


def _check_values(name: str, values: Tensor, rank: int) -> None:
    if (
        not isinstance(values, Tensor)
        or values.ndim != rank
        or not values.numel()
        or values.layout != torch.strided
        or values.device.type not in ("cpu", "cuda")
        or values.dtype not in (torch.float16, torch.bfloat16, torch.float32)
        or not bool(torch.isfinite(values).all())
    ):
        raise ValueError(f"{name} must be a nonempty finite rank-{rank} floating tensor")


def _indices(name: str, x: Tensor, like: Tensor, count: int, limit: int) -> Tensor:
    if (
        not isinstance(x, Tensor)
        or x.shape != (count,)
        or x.dtype not in (torch.int32, torch.int64)
        or x.layout != torch.strided
        or x.device != like.device
        or bool(((x < 0) | (x >= limit)).any())
    ):
        raise ValueError(f"{name} must contain {count} indices in [0, {limit}) on {like.device}")
    return x.long()


def _rotate(q: Tensor, k: Tensor, positions: Tensor, params: dict[str, Any]) -> dict[str, Tensor]:
    # Proportional RoPE keeps the full head width in the exponent. Unrotated
    # pairs receive zero frequency, with partners separated by half a head.
    kind = params.get("rope_type")
    if kind not in ("default", "proportional"):
        raise ValueError(f"unsupported rope_type {kind!r}")
    factor = params.get("factor", 1.0)
    if type(factor) not in (int, float) or factor != 1.0:
        raise ValueError("unsupported RoPE factor")
    theta = params.get("rope_theta")
    if (
        isinstance(theta, bool)
        or not isinstance(theta, (int, float))
        or not math.isfinite(theta)
        or theta <= 0
    ):
        raise ValueError("invalid rope_theta")
    partial = params.get("partial_rotary_factor", 1.0 if kind == "default" else None)
    if isinstance(partial, bool) or not isinstance(partial, (int, float)) or not 0 < partial <= 1:
        raise ValueError("invalid partial_rotary_factor")
    if params.keys() - {"rope_type", "factor", "rope_theta", "partial_rotary_factor"}:
        raise ValueError("unexpected RoPE parameters")
    half = q.size(-1) // 2
    rotated = int(half * partial)
    if rotated < 1:
        raise ValueError("partial_rotary_factor rotates no pairs")
    index = torch.arange(rotated, device=q.device, dtype=torch.float32)
    inverse = 1.0 / (theta ** (index / half))
    angles = positions.float()[:, None] * torch.nn.functional.pad(inverse, (0, half - rotated))
    phase = torch.cat((angles, angles), dim=-1)[:, None, :]
    cos, sin = phase.cos().to(q.dtype), phase.sin().to(q.dtype)

    def apply(x: Tensor) -> Tensor:
        left, right = x.chunk(2, dim=-1)
        return x * cos + torch.cat((-right, left), dim=-1) * sin

    return {"rope_q": apply(q), "rope_k": apply(k)}


_ROPE = "sliding_vs_proportional_rope"
_WINDOW = "sliding_window_boundary"
_VISION = "vision_bidirectional_mask"


def _rope_schema(c: Capture) -> Schema:
    spec, family = _layer(c["layer_index"])
    if c["position"] >= spec.max_position_embeddings:
        raise ValueError("RoPE position exceeds context length")
    sliding = family == SLIDING_ATTENTION
    dim = spec.head_dim if sliding else spec.global_head_dim
    heads = spec.num_key_value_heads if sliding else spec.num_global_key_value_heads
    return {
        "rope_q": ((1, spec.num_attention_heads, dim), FLOATS),
        "rope_k": ((1, heads, dim), FLOATS),
    }


def _mask_schema(c: Capture) -> Schema:
    spec, _ = _layer(c["layer_index"])
    keys = dimension(c, "allowed", 1) or dimension(c, "probabilities", 1)
    if c["position"] >= spec.max_position_embeddings or (
        keys is not None and not c["position"] < keys <= spec.max_position_embeddings
    ):
        raise ValueError("mask position outside key prefix")
    return {
        "allowed": ((1, keys), (torch.bool,)),
        "lse": ((1,), FP32),
        "probabilities": ((1, keys), FP32),
    }


def _rows(
    mask: Tensor | None,
    like: Tensor,
    report: dict[str, Any],
    selected: set[str],
    runtime: Outputs | None,
) -> tuple[Tensor | None, Outputs | None]:
    if mask is None:
        return None, runtime
    if (
        not isinstance(mask, Tensor)
        or mask.layout != torch.strided
        or mask.dtype != torch.bool
        or mask.device != like.device
        or mask.shape != like.shape[:1]
        or not mask.any()
    ):
        raise ValueError("active_mask must select at least one row on the input device")
    report["active_rows"] = mask.nonzero().flatten().tolist()
    if "runtime_outputs" in selected:
        if not isinstance(runtime, Mapping) or not all(
            isinstance(t, Tensor)
            and t.device == like.device
            and t.layout == torch.strided
            and t.shape[:1] == mask.shape
            for t in runtime.values()
        ):
            raise ValueError("runtime_outputs must match the original input rows")
        runtime = {name: t[mask] for name, t in runtime.items()}
    return mask, runtime


def _score_rows(outputs: dict[str, Tensor], mask: Tensor | None) -> dict[str, Tensor]:
    # Selecting inputs before the reduction can change the FP32 LSE of an active row.
    return outputs if mask is None else {name: x[mask] for name, x in outputs.items()}


def _original_indices(report: dict[str, Any]) -> None:
    if "active_rows" in report:
        for key in ("repeat_control", "runtime_outputs"):
            if report[key] is not None:
                for index in report[key]["first_mismatch_index"].values():
                    index[0] = report["active_rows"][index[0]]


@torch.no_grad()
def run_rope_family_ablation(
    q: Tensor | None = None,
    k: Tensor | None = None,
    positions: Tensor | None = None,
    *,
    layer_index: int | None = None,
    active_mask: Tensor | None = None,
    runtime_outputs: Outputs | None = None,
    control_pairs: ControlPairs | None = None,
    checks: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Swap only the frequency policy on fixed post-norm Q/K, or check captured rotations."""
    report, selected = plan(
        (q, k, positions, layer_index),
        {_ROPE},
        _rope_schema,
        runtime_outputs,
        control_pairs,
        checks,
        layered=True,
        local_options=active_mask is not None,
    )
    if not selected:
        return report
    assert q is not None and k is not None and positions is not None and layer_index is not None
    spec, layer = _layer(layer_index)
    _check_values("q", q, 3)
    _check_values("k", k, 3)
    sliding = layer == SLIDING_ATTENTION
    dim = spec.head_dim if sliding else spec.global_head_dim
    kv_heads = spec.num_key_value_heads if sliding else spec.num_global_key_value_heads
    if (
        q.shape[1:] != (spec.num_attention_heads, dim)
        or k.shape != (q.size(0), kv_heads, dim)
        or q.device != k.device
        or q.dtype != k.dtype
    ):
        raise ValueError(f"incomparable Q/K geometry, device or dtype for {layer}")
    pos = _indices("positions", positions, q, q.size(0), spec.max_position_embeddings)

    rows, runtime = _rows(active_mask, q, report, selected, runtime_outputs)
    report.update(layer_index=layer_index, layer_type=layer)

    def rotate(family: str) -> dict[str, Tensor]:
        return _score_rows(_rotate(q, k, pos, spec.rope_parameters[family]), rows)

    base = reference(report, selected, lambda: rotate(layer), runtime)
    if _ROPE in selected:
        other = FULL_ATTENTION if sliding else SLIDING_ATTENTION
        swapped = rotate(other)
        arm = compare_gemma4_boundaries(_ROPE, base, swapped)
        arm["signed_zero_only"] = {
            name: torch.equal(base[name], swapped[name])
            for name, count in arm["mismatches"].items()
            if count
        }
        report["arms"][_ROPE] = arm
        report.update(arm, injected_family=other)
    _original_indices(report)
    return report


def _capture_mask(scores: Tensor, allowed: Tensor) -> dict[str, Tensor]:
    masked = scores.float().masked_fill(~allowed, -torch.inf)
    return {
        "allowed": allowed,
        "lse": torch.logsumexp(masked, dim=-1),
        "probabilities": torch.softmax(masked, dim=-1),
    }


@torch.no_grad()
def run_attention_window_mask_ablation(
    scores: Tensor | None = None,
    query_positions: Tensor | None = None,
    *,
    layer_index: int | None = None,
    mm_token_type_ids: Tensor | None = None,
    active_mask: Tensor | None = None,
    runtime_outputs: Outputs | None = None,
    control_pairs: ControlPairs | None = None,
    checks: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Check a captured boolean mask, FP32 LSE or probabilities. Toggle one rule per arm."""
    probes = {_WINDOW}
    if mm_token_type_ids is not None:
        probes.add(_VISION)
    report, selected = plan(
        (scores, query_positions, layer_index),
        probes,
        _mask_schema,
        runtime_outputs,
        control_pairs,
        checks,
        layered=True,
        local_options=active_mask is not None or mm_token_type_ids is not None,
    )
    if not selected:
        return report
    assert scores is not None and query_positions is not None and layer_index is not None
    spec, layer = _layer(layer_index)
    _check_values("scores", scores, 2)
    rows, keys = scores.shape
    if keys > spec.max_position_embeddings:
        raise ValueError("key prefix exceeds Gemma 4 context length")
    pos = _indices("query_positions", query_positions, scores, rows, keys)
    selected_rows, runtime = _rows(active_mask, scores, report, selected, runtime_outputs)
    types = None
    if mm_token_type_ids is not None:
        types = _indices("mm_token_type_ids", mm_token_type_ids, scores, keys, 3)
    sliding = layer == SLIDING_ATTENTION
    key = torch.arange(keys, device=scores.device)

    def capture(use_window: bool, use_vision: bool) -> dict[str, Tensor]:
        allowed = key <= pos[:, None]
        if use_vision and types is not None:
            vision = types != 0
            # Every intervening text token separates vision groups.
            group = (~vision).long().cumsum(0)
            allowed |= vision[pos, None] & vision & (group[pos, None] == group)
        if use_window:
            allowed &= key > pos[:, None] - spec.sliding_window
        return _score_rows(_capture_mask(scores, allowed), selected_rows)

    report.update(layer_index=layer_index, layer_type=layer)
    baseline = reference(report, selected, lambda: capture(sliding, sliding), runtime)
    for probe in (_WINDOW, _VISION):
        if probe not in selected:
            continue
        candidate = (
            capture(not sliding, sliding) if probe == _WINDOW else capture(sliding, not sliding)
        )
        arm = compare_gemma4_boundaries(probe, baseline, candidate)
        mask = candidate["allowed"]
        arm["newly_visible"] = int((mask & ~baseline["allowed"]).sum().item())
        arm["newly_hidden"] = int((~mask & baseline["allowed"]).sum().item())
        report["arms"][probe] = arm
    _original_indices(report)
    return report
