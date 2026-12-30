# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""The prefix of LingBot-VLA 2.0: query tokens, sequence and vision features (RFC #1539 row 18).

Ported from ``embed_prefix`` and ``_apply_deepstack`` in ``modeling_lingbot_vla_v2.py`` of
RLinf/lingbot-vla-v2 at c1a56c59, by the Robbyant team and RLinf.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import NamedTuple

import torch
import torch.nn.functional as F

from rl_engine.backends.cuda.gemm.token_linear import token_linear

IMAGE_STARTS = (1, 67, 133)  # first image token of each camera, between its boundary tokens
PREFIX_LAYERS = 36
_VISION_START, _VISION_END, _IMAGE_PAD = 151652, 151653, 151655
_QUERY_TABLES = {"current": ("depth", "current_video"), "future": ("future_depth", "future_video")}


class Prefix(NamedTuple):
    states: torch.Tensor  # BF16 [B, 214 + L, D]
    valid: torch.Tensor  # bool [B, 214 + L]


def _require(op: str, name: str, x: torch.Tensor, dtype, shape, device) -> None:
    if x.dtype != dtype or x.shape != shape or x.device != device:
        raise ValueError(
            f"{op}: {name} must be a {dtype} {list(shape)} tensor on {device}, "
            f"got {x.dtype} {list(x.shape)} on {x.device}"
        )


def _forbid_gradients(op: str, *tensors: torch.Tensor) -> None:
    if torch.is_grad_enabled() and any(x.requires_grad for x in tensors):
        raise ValueError(f"{op}: forward only, call it under torch.no_grad() or detach the inputs")


@torch.compiler.disable
def _fp32_mean(table: torch.Tensor) -> torch.Tensor:
    """FP32 [8, D] mean of each 32 rows of a [256, D] table, summed by pairwise halving."""
    # The compiler would fold a caller's cast to BF16 into .float() and drop its rounding.
    rows = table.reshape(8, 32, table.shape[1]).float()
    while rows.shape[1] > 1:
        rows = rows[:, ::2] + rows[:, 1::2]
    return rows[:, 0] / 32


def prefix_queries(weights: Mapping[str, torch.Tensor]) -> torch.Tensor:
    """Return the BF16 [16, D] query tokens, current depth first (CUDA only).

    ``weights`` holds the checkpoint's four ``*_align_embs`` [256, D] and two
    ``*_shared_task_proj`` weights [D, 2D] and biases [D], BF16, named without ``model.``.
    ``torch.compile(fullgraph=True)`` cannot trace it.
    Not checked: tables of equal shape under each other's name, NaN or Inf.
    """
    op = "prefix_queries"
    tables = [f"{t}_align_embs" for pair in _QUERY_TABLES.values() for t in pair]
    weight_names = [f"{group}_shared_task_proj.weight" for group in _QUERY_TABLES]
    bias_names = [f"{group}_shared_task_proj.bias" for group in _QUERY_TABLES]
    names = tables + weight_names + bias_names
    if missing := [name for name in names if name not in weights]:
        raise ValueError(f"{op}: weights lack {missing}")
    first = weights[tables[0]]
    width = max(first.shape[-1], 1) if first.ndim else 1
    shapes = [(256, width)] * 4 + [(width, 2 * width)] * 2 + [(width,)] * 2
    for name, shape in zip(names, shapes, strict=True):
        _require(op, name, weights[name], torch.bfloat16, shape, first.device)
    _forbid_gradients(op, *(weights[name] for name in names))

    queries = []
    for group, pair in _QUERY_TABLES.items():
        means = [_fp32_mean(weights[f"{t}_align_embs"]).to(torch.bfloat16) for t in pair]
        projection = f"{group}_shared_task_proj"
        queries.append(
            token_linear(
                torch.cat(means, dim=1),
                weights[f"{projection}.weight"],
                weights[f"{projection}.bias"],
                fixed_tile=True,
            )
        )
    return torch.cat(queries)


def embed_prefix(
    image_states: torch.Tensor,
    camera_valid: torch.Tensor,
    text_ids: torch.Tensor,
    text_valid: torch.Tensor,
    embed_weight: torch.Tensor,
    queries: torch.Tensor,
) -> Prefix:
    """Join the images with their boundary tokens, the text and the queries, in this order.

    BF16 ``image_states`` [B, 3, 64, D], ``embed_weight`` [V, D] and ``queries`` [16, D]; bool
    ``camera_valid`` [B, 3]; int64 ``text_ids`` and bool ``text_valid`` [B, L].
    A missing camera keeps its content. ``torch.compile(fullgraph=True)`` cannot trace it.
    Not checked: inverted masks, NaN or Inf.
    """
    op = "embed_prefix"
    if (
        image_states.ndim != 4
        or image_states.shape[1:3] != (3, 64)
        or image_states.dtype != torch.bfloat16
        or not image_states.numel()
    ):
        raise ValueError(
            f"{op}: image_states must be a nonempty BF16 [B, 3, 64, D] tensor, "
            f"got {image_states.dtype} {list(image_states.shape)}"
        )
    batch, _, _, width = image_states.shape
    device = image_states.device
    length = text_ids.shape[-1] if text_ids.ndim else 0
    rows = embed_weight.shape[0] if embed_weight.ndim else 0
    _require(op, "camera_valid", camera_valid, torch.bool, (batch, 3), device)
    _require(op, "text_ids", text_ids, torch.int64, (batch, max(length, 1)), device)
    _require(op, "text_valid", text_valid, torch.bool, (batch, length), device)
    vocabulary = max(rows, _VISION_END + 1)
    _require(op, "embed_weight", embed_weight, torch.bfloat16, (vocabulary, width), device)
    _require(op, "queries", queries, torch.bfloat16, (16, width), device)
    _forbid_gradients(op, image_states, embed_weight, queries)
    vision = (text_ids == _VISION_START) | (text_ids == _VISION_END) | (text_ids == _IMAGE_PAD)
    outside = (text_ids < 0) | (text_ids >= rows)
    # One read from the device for both checks.
    bad_id, bad_vision = torch.stack([outside.any(), (vision & text_valid).any()]).tolist()
    if bad_id:
        raise ValueError(f"{op}: text_ids must be in [0, {rows})")
    if bad_vision:
        raise ValueError(
            f"{op}: a valid text slot holds a vision token ID "
            f"({_VISION_START}, {_VISION_END} or {_IMAGE_PAD})"
        )

    start = embed_weight[_VISION_START].expand(batch, 3, 1, width)
    end = embed_weight[_VISION_END].expand(batch, 3, 1, width)
    images = torch.cat([start, image_states, end], dim=2)
    states = torch.cat(
        [images.flatten(1, 2), F.embedding(text_ids, embed_weight), queries.expand(batch, -1, -1)],
        dim=1,
    )
    valid = torch.cat(
        [
            camera_valid.repeat_interleave(66, dim=1),
            text_valid,
            text_valid.new_ones(batch, 16),
        ],
        dim=1,
    )
    return Prefix(states, valid)


@torch.compiler.disable
def _add_level(
    states: torch.Tensor, level: torch.Tensor, camera_valid: torch.Tensor
) -> torch.Tensor:
    # The compiler would fuse this BF16 addition with one before it and drop a rounding.
    out = states.clone()
    for camera, start in enumerate(IMAGE_STARTS):
        slots = states[:, start : start + 64]
        present = camera_valid[:, camera, None, None]
        out[:, start : start + 64] = torch.where(present, slots + level[:, camera], slots)
    return out


def add_vision_features(
    states: torch.Tensor,
    layer: int,
    levels: Sequence[torch.Tensor],
    camera_valid: torch.Tensor,
) -> torch.Tensor:
    """Add level ``layer`` to the output of that prefix layer; from layer 3 on, return ``states``.

    BF16 ``states`` [B, S >= 214, D] and three ``levels`` [B, 3, 64, D]; bool ``camera_valid``
    [B, 3]. ``torch.compile(fullgraph=True)`` cannot trace layers 0 to 2.
    Not checked: the order of ``levels``, or that ``states`` is the output of ``layer`` (row 22).
    """
    op = "add_vision_features"
    if (
        states.ndim != 3
        or states.shape[1] < IMAGE_STARTS[-1] + 64 + 1 + 16
        or states.dtype != torch.bfloat16
        or not states.numel()
    ):
        raise ValueError(
            f"{op}: states must be a nonempty BF16 [B, S >= 214, D] tensor, "
            f"got {states.dtype} {list(states.shape)}"
        )
    if type(layer) is not int or not 0 <= layer < PREFIX_LAYERS:
        raise ValueError(f"{op}: layer must be an int in [0, {PREFIX_LAYERS}), got {layer!r}")
    if len(levels) != 3:
        raise ValueError(f"{op}: levels must hold 3 tensors, got {len(levels)}")
    batch, _, width = states.shape
    for level in levels:
        _require(op, "each level", level, torch.bfloat16, (batch, 3, 64, width), states.device)
    _require(op, "camera_valid", camera_valid, torch.bool, (batch, 3), states.device)
    _forbid_gradients(op, states, *levels)
    if layer >= len(levels):
        return states
    return _add_level(states, levels[layer], camera_valid)
