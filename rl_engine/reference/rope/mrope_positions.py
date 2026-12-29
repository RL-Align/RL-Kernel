# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Pure PyTorch golden for Qwen4 mRoPE vision position ids (QW4-59).

Qwen4-35B-A3B lays out images and videos the way Qwen3-VL does. With spatial
merge ``m = 2`` and a ``(t, h, w)`` patch grid,

- an image is ``<|vision_start|>``, ``(h // m) * (w // m)`` ``<|image_pad|>``
  tokens and ``<|vision_end|>``;
- a video is ``t`` frames, each a timestamp such as ``<0.5 seconds>``,
  ``<|vision_start|>``, ``(h // m) * (w // m)`` ``<|video_pad|>`` tokens and
  ``<|vision_end|>``.

Every other token (text, delimiters, timestamps) takes the next position on all
three axes. A run of pad tokens that starts at position ``c`` and has the merged
grid ``(gh, gw) = (h // m, w // m)`` gives its ``k``-th token the position
``(c, c + k // gw, c + k % gw)`` and moves the next position to
``c + max(gh, gw)``. A token generated after a prompt of ``n`` tokens takes
``index + delta`` on all three axes, with ``delta = max(positions) + 1 - n``.

Both sides of RL training use this rule:

- rollout: vLLM ``Qwen3VLForConditionalGeneration._get_mrope_input_positions``,
  which ``Qwen4ExpForConditionalGeneration`` inherits, for the prompt, and
  ``index + mrope_position_delta`` for decoded tokens;
- training: transformers ``Qwen4MoeModel.get_rope_index`` (the same code as
  ``Qwen3VLModel.get_rope_index``). verl prefixes it with a text row to build
  its ``(4, seq_len)`` position ids once ``hf_processor`` binds it to the
  processor; verl c32d2e92 has no ``Qwen4VLProcessor`` case yet and falls back
  to 1-D positions, so trainer and vLLM positions will not match until verl
  binds ``get_rope_index`` for ``Qwen4VLProcessor`` (tracked under QW4-56 /
  QW4-60 in #923).

vLLM locates media by placeholder offset and transformers by token id. The two
agree on unpruned prompts from the Qwen4 processor, where every image and every
video frame is one full ``(h // m) * (w // m)`` pad run inside vision
delimiters. This golden reads token ids like transformers and fails closed with
``ValueError`` on a run whose length does not match its grid, as well as on
runs or grids left without a partner. vLLM EVS video pruning
(``recompute_mrope_positions``, where the retained tokens of all frames are
lumped into the first frame's pad run and later frames may have none) is not
covered yet and is rejected by this contract.
"""

from __future__ import annotations

import itertools
from collections.abc import Iterator

import torch
from torch import Tensor

# Qwen/Qwen4-35B-A3B config.json at revision 849378c8db0d4537b7c6731738147378729d8920.
QWEN4_IMAGE_TOKEN_ID = 248056
QWEN4_VIDEO_TOKEN_ID = 248057
QWEN4_SPATIAL_MERGE_SIZE = 2

_TEXT, _IMAGE, _VIDEO = 0, 1, 2
_KIND = {_IMAGE: "image", _VIDEO: "video"}
_GRID_UNIT = {_IMAGE: "images", _VIDEO: "video frames"}


def _check_index_tensor(name: str, tensor: Tensor, ndims: tuple[int, ...]) -> None:
    if not isinstance(tensor, Tensor):
        raise TypeError(f"{name} must be a torch.Tensor, got {type(tensor).__name__}")
    if tensor.is_floating_point() or tensor.is_complex() or tensor.dtype == torch.bool:
        raise TypeError(f"{name} must have an integer dtype, got {tensor.dtype}")
    if tensor.ndim not in ndims:
        raise ValueError(f"{name} must have {' or '.join(map(str, ndims))} dims, got {tensor.ndim}")


def _validate_token_ids(image_token_id: int, video_token_id: int, spatial_merge_size: int) -> None:
    if image_token_id == video_token_id:
        raise ValueError(f"image_token_id and video_token_id must differ, got {image_token_id}")
    if spatial_merge_size < 1:
        raise ValueError(f"spatial_merge_size must be positive, got {spatial_merge_size}")


def _grid_rows(name: str, grid: Tensor | None) -> list[list[int]]:
    if grid is None:
        return []
    _check_index_tensor(name, grid, (2,))
    if grid.shape[1] != 3:
        raise ValueError(f"{name} must have shape [N, 3], got {tuple(grid.shape)}")
    return grid.tolist()


def _merge_hw(name: str, row: list[int], merge: int) -> tuple[int, int]:
    _, h, w = row
    if min(h, w) < merge or h % merge or w % merge:
        raise ValueError(
            f"{name} row {tuple(row)}: h and w must be positive multiples of "
            f"spatial_merge_size={merge}"
        )
    return h // merge, w // merge


def _merged_grids(
    image_grid_thw: Tensor | None, video_grid_thw: Tensor | None, merge: int
) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
    """Return the merged ``(gh, gw)`` of every image and every video frame, in order."""
    images = []
    for row in _grid_rows("image_grid_thw", image_grid_thw):
        if row[0] != 1:
            raise ValueError(f"image_grid_thw row {tuple(row)} must have t == 1")
        images.append(_merge_hw("image_grid_thw", row, merge))
    frames = []
    for row in _grid_rows("video_grid_thw", video_grid_thw):
        if row[0] < 1:
            raise ValueError(f"video_grid_thw row {tuple(row)} must have t >= 1")
        frames.extend([_merge_hw("video_grid_thw", row, merge)] * row[0])
    return images, frames


def _sequence_positions(
    token_types: list[int], grids: dict[int, Iterator[tuple[int, int]]]
) -> tuple[list[list[int]], int]:
    """Return the T, H and W rows of one sequence and the position after it."""
    rows: list[list[int]] = [[], [], []]
    pos = 0
    for token_type, run in itertools.groupby(token_types):
        length = sum(1 for _ in run)
        if token_type == _TEXT:
            for row in rows:
                row.extend(range(pos, pos + length))
            pos += length
            continue
        grid = next(grids[token_type], None)
        if grid is None:
            raise ValueError(
                f"found more {_KIND[token_type]} pad runs than {_GRID_UNIT[token_type]}"
            )
        gh, gw = grid
        if length != gh * gw:
            raise ValueError(
                f"{_KIND[token_type]} pad run of {length} tokens does not match its merged "
                f"grid {gh} x {gw}"
            )
        rows[0].extend([pos] * length)
        rows[1].extend(pos + k // gw for k in range(length))
        rows[2].extend(pos + k % gw for k in range(length))
        pos += max(gh, gw)
    return rows, pos


def _packed_bounds(cu_seqlens: Tensor | None, num_tokens: int) -> list[int]:
    bounds = [0, num_tokens]
    if cu_seqlens is not None:
        _check_index_tensor("cu_seqlens", cu_seqlens, (1,))
        bounds = cu_seqlens.tolist()
        if len(bounds) < 2 or bounds[0] != 0 or bounds[-1] != num_tokens:
            raise ValueError(
                f"cu_seqlens must hold at least one sequence, start at 0 and end at "
                f"{num_tokens}, got {bounds}"
            )
    if any(end <= start for start, end in zip(bounds[:-1], bounds[1:], strict=True)):
        raise ValueError(f"every packed sequence needs at least one token, got bounds {bounds}")
    return bounds


def mrope_vision_positions(
    input_ids: Tensor,
    image_grid_thw: Tensor | None = None,
    video_grid_thw: Tensor | None = None,
    *,
    attention_mask: Tensor | None = None,
    cu_seqlens: Tensor | None = None,
    image_token_id: int = QWEN4_IMAGE_TOKEN_ID,
    video_token_id: int = QWEN4_VIDEO_TOKEN_ID,
    spatial_merge_size: int = QWEN4_SPATIAL_MERGE_SIZE,
) -> tuple[Tensor, Tensor]:
    """Return Qwen4 mRoPE ``(positions, deltas)`` for image, video and text tokens.

    ``input_ids`` is packed ``[T]``, one sequence or several split by
    ``cu_seqlens`` ``[B + 1]``, or padded ``[B, S]`` with an optional
    ``attention_mask`` whose zeros mark padding. ``positions`` is int64
    ``[3, T]`` or ``[3, B, S]`` (rows T, H, W; padding gets 0, as in
    transformers), the layouts ``NativeMRoPEOp`` and ``mrope_cuda`` take.
    ``deltas`` is int64 ``[B]``: a token generated at ``index`` of sequence
    ``b`` sits at ``index + deltas[b]``, where ``index`` counts the unmasked
    tokens before it, as transformers' ``attention_mask.cumsum(-1) - 1`` and
    vLLM's request-local index do. Padding, left or right, does not shift it.
    Image rows and video frames are consumed in reading order across the batch.
    """
    _check_index_tensor("input_ids", input_ids, (1, 2))
    _validate_token_ids(image_token_id, video_token_id, spatial_merge_size)
    images, frames = _merged_grids(image_grid_thw, video_grid_thw, spatial_merge_size)
    grids = {_IMAGE: iter(images), _VIDEO: iter(frames)}

    ids = input_ids.detach().cpu()
    types = (ids == image_token_id).long() * _IMAGE + (ids == video_token_id).long() * _VIDEO
    deltas: list[int] = []

    if ids.ndim == 2:
        if cu_seqlens is not None:
            raise ValueError("cu_seqlens applies to packed [T] input_ids, not [B, S]")
        valid = torch.ones_like(ids, dtype=torch.bool)
        if attention_mask is not None:
            if attention_mask.shape != ids.shape:
                raise ValueError(
                    f"attention_mask shape {tuple(attention_mask.shape)} must match "
                    f"input_ids shape {tuple(ids.shape)}"
                )
            valid = attention_mask.detach().cpu().bool()
        positions = torch.zeros((3, *ids.shape), dtype=torch.long)
        for b in range(ids.shape[0]):
            num_valid = int(valid[b].sum())
            if num_valid == 0:
                raise ValueError(f"row {b} of input_ids has no unmasked tokens")
            rows, next_pos = _sequence_positions(types[b][valid[b]].tolist(), grids)
            positions[:, b, valid[b]] = torch.tensor(rows, dtype=torch.long)
            deltas.append(next_pos - num_valid)
    else:
        if attention_mask is not None:
            raise ValueError("attention_mask applies to padded [B, S] input_ids, not packed [T]")
        bounds = _packed_bounds(cu_seqlens, ids.shape[0])
        positions = torch.empty((3, ids.shape[0]), dtype=torch.long)
        for start, end in zip(bounds[:-1], bounds[1:], strict=True):
            rows, next_pos = _sequence_positions(types[start:end].tolist(), grids)
            positions[:, start:end] = torch.tensor(rows, dtype=torch.long)
            deltas.append(next_pos - (end - start))

    for token_type, remaining in grids.items():
        if next(remaining, None) is not None:
            raise ValueError(f"some {_KIND[token_type]} grids have no pad run in input_ids")
    return (
        positions.to(device=input_ids.device),
        torch.tensor(deltas, dtype=torch.long, device=input_ids.device),
    )


__all__ = [
    "QWEN4_IMAGE_TOKEN_ID",
    "QWEN4_SPATIAL_MERGE_SIZE",
    "QWEN4_VIDEO_TOKEN_ID",
    "mrope_vision_positions",
]
