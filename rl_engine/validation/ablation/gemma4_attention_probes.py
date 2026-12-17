# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Gemma 4 attention probes on fixed, unpadded single-sequence captures."""

from __future__ import annotations

from typing import Any

import torch
from torch import Tensor

from rl_engine.models.gemma.gemma4_operator_trace import (
    FULL_ATTENTION,
    SLIDING_ATTENTION,
    Gemma4Spec,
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
    half = q.size(-1) // 2
    rotated = int(half * params.get("partial_rotary_factor", 1.0))
    index = torch.arange(rotated, device=q.device, dtype=torch.float32)
    inverse = 1.0 / (params["rope_theta"] ** (index / half))
    angles = positions.float()[:, None] * torch.nn.functional.pad(inverse, (0, half - rotated))
    phase = torch.cat((angles, angles), dim=-1)[:, None, :]
    cos, sin = phase.cos().to(q.dtype), phase.sin().to(q.dtype)

    def apply(x: Tensor) -> Tensor:
        left, right = x.chunk(2, dim=-1)
        return x * cos + torch.cat((-right, left), dim=-1) * sin

    return {"rope_q": apply(q), "rope_k": apply(k)}


@torch.no_grad()
def run_rope_family_ablation(
    q: Tensor, k: Tensor, positions: Tensor, *, layer_index: int
) -> dict[str, Any]:
    """Swap only the frequency policy at the original layer geometry.

    Supply post-norm, pre-RoPE Q/K as [tokens, heads, head_dim] and absolute
    positions as [tokens]. The other family's theta and rotation fraction are
    evaluated at the original width. No heads are sliced, padded or reassigned.
    """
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
    other = FULL_ATTENTION if sliding else SLIDING_ATTENTION
    report = compare_gemma4_boundaries(
        "sliding_vs_proportional_rope",
        _rotate(q, k, pos, spec.rope_parameters[layer]),
        _rotate(q, k, pos, spec.rope_parameters[other]),
    )
    report.update(layer_index=layer_index, layer_type=layer, injected_family=other)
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
    scores: Tensor,
    query_positions: Tensor,
    *,
    layer_index: int,
    mm_token_type_ids: Tensor | None = None,
) -> dict[str, Any]:
    """Toggle window and vision rules separately on [sampled queries, keys].

    Keys cover the unpadded prefix 0..K-1. Each query must be in that prefix.
    Optional [K] modality IDs use 0 for text, 1/2 for image/video. The pinned
    Gemma 4 runtime keeps full layers causal. Sliding layers permit look-ahead
    within one contiguous vision block, subject to the lower window bound.
    """
    spec, layer = _layer(layer_index)
    _check_values("scores", scores, 2)
    rows, keys = scores.shape
    if keys > spec.max_position_embeddings:
        raise ValueError("key prefix exceeds Gemma 4 context length")
    pos = _indices("query_positions", query_positions, scores, rows, keys)
    key = torch.arange(keys, device=scores.device)
    causal = key <= pos[:, None]
    window = key > pos[:, None] - spec.sliding_window
    sliding = layer == SLIDING_ATTENTION
    with_vision = causal
    if mm_token_type_ids is not None:
        types = _indices("mm_token_type_ids", mm_token_type_ids, scores, keys, 3)
        vision = types != 0
        # Every intervening text token separates vision groups.
        group = (~vision).long().cumsum(0)
        same = vision[pos, None] & vision & (group[pos, None] == group)
        with_vision = causal | same

    visible = with_vision if sliding else causal
    baseline = _capture_mask(scores, visible & window if sliding else visible)
    candidates = {"sliding_window_boundary": visible if sliding else visible & window}
    if mm_token_type_ids is not None:
        candidates["vision_bidirectional_mask"] = causal & window if sliding else with_vision
    reports = {}
    for probe, mask in candidates.items():
        report = compare_gemma4_boundaries(probe, baseline, _capture_mask(scores, mask))
        report["newly_visible"] = int((mask & ~baseline["allowed"]).sum().item())
        report["newly_hidden"] = int((~mask & baseline["allowed"]).sum().item())
        reports[probe] = report
    return {"layer_index": layer_index, "layer_type": layer, "arms": reports}
