# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Interleaved multimodal rotary position embedding: positions, table and FP32 rotation.

The arithmetic is that of the text model in ``modeling_qwen3_vl.py`` of Transformers v4.57.3
(Qwen Team and Hugging Face, Apache-2.0) after a cast of the whole model to BF16. The position of
the first token after the prefix follows ``modeling_lingbot_vla_v2.py`` of RLinf/lingbot-vla-v2
``c1a56c5968d3`` (Apache-2.0). The axis index of the table follows PR #1519 (``3fe2b355e``,
abinzzz).
"""

from __future__ import annotations

import torch

from rl_engine.ops.rope.grid_rotary import _frequencies, _rotate_fp32, check_theta


def mrope_prefix_positions(
    valid: torch.Tensor, images: tuple[tuple[int, int, int], ...]
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return positions ``[3, B, P]`` of a prefix and the position that follows it, ``[B]``.

    ``images`` holds ``(start, height, width)`` of each image, after the merge. A token that is
    not valid has position 1.
    """
    name = "mrope_prefix_positions"
    if valid.dtype != torch.bool:
        raise TypeError(f"{name}: valid must be bool, got {valid.dtype}")
    if valid.ndim != 2 or not valid.numel():
        raise ValueError(f"{name}: valid must have shape [B, P], got {tuple(valid.shape)}")
    if any(
        len(image) != 3
        or any(type(value) is not int for value in image)
        or image[0] < 0
        or min(image[1:]) < 1
        for image in images
    ):
        raise ValueError(f"{name}: images must hold (start, height, width) ints, got {images}")
    total, end = valid.shape[1], 0
    for start, height, width in sorted(images):
        if start < end:
            raise ValueError(f"{name}: images overlap, got {images}")
        end = start + height * width
    if end > total:
        raise ValueError(f"{name}: images must lie inside the prefix of {total}, got {images}")

    step = torch.ones(total, dtype=torch.int64, device=valid.device)
    inner = torch.zeros(3, total, dtype=torch.int64, device=valid.device)
    partly = torch.zeros_like(valid[:, 0])
    for start, height, width in images:
        tokens = slice(start, start + height * width)
        partly |= (valid[:, tokens] != valid[:, start : start + 1]).any(1)
        step[tokens] = 0
        step[tokens.stop - 1] = max(height, width)
        inner[1, tokens] = torch.arange(height, device=valid.device).repeat_interleave(width)
        inner[2, tokens] = torch.arange(width, device=valid.device).repeat(height)
    empty = ~valid.any(1)
    if (partly | empty).any():
        if empty.any():
            raise ValueError(f"{name}: every sample needs a valid token")
        raise ValueError(f"{name}: an image must be valid as a whole or not at all")

    advance = step * valid
    after = advance.cumsum(1)
    positions = (after - advance)[None] + inner[:, None]
    return positions.masked_fill(~valid, 1), after[:, -1]


def mrope_next_positions(next_position: torch.Tensor, tokens: int) -> torch.Tensor:
    """Return positions ``[3, B, tokens]`` that count from ``next_position`` ``[B]``."""
    name = "mrope_next_positions"
    if next_position.dtype != torch.int64:
        raise TypeError(f"{name}: next_position must be int64, got {next_position.dtype}")
    if next_position.ndim != 1:
        raise ValueError(f"{name}: next_position must have shape [B]")
    if type(tokens) is not int or tokens < 1:
        raise ValueError(f"{name}: tokens must be a positive int, got {tokens}")
    offsets = torch.arange(tokens, device=next_position.device)
    return (next_position[:, None] + offsets).expand(3, -1, -1)


def _axes(sections: tuple[int, int, int]) -> list[int]:
    """Axis of each channel: height and width take every third one, time the rest."""
    axes = [0] * sum(sections)
    for axis in (1, 2):
        axes[axis : 3 * sections[axis] : 3] = [axis] * sections[axis]
    return axes


def _angles(positions: torch.Tensor, frequencies: torch.Tensor, axes: list[int]) -> torch.Tensor:
    return positions.float()[axes].permute(1, 2, 0) * frequencies.float().to(positions.device)


@torch.compiler.disable
def _table(
    positions: torch.Tensor, frequencies: torch.Tensor, axes: list[int]
) -> tuple[torch.Tensor, torch.Tensor]:
    angles = _angles(positions, frequencies, axes).repeat(1, 1, 2)
    return angles.cos(), angles.sin()


def interleaved_mrope_table(
    positions: torch.Tensor,
    *,
    theta: float,
    sections: tuple[int, int, int],
    frequency_dtype: torch.dtype = torch.bfloat16,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return FP32 cosine and sine ``[B, S, 2 * sum(sections)]`` for ``positions`` ``[3, B, S]``.

    ``frequency_dtype=torch.float32`` leaves the frequencies unrounded, for an ablation.
    """
    name = "interleaved_mrope_table"
    if positions.dtype not in (torch.int32, torch.int64):
        raise TypeError(f"{name}: positions must be int32 or int64, got {positions.dtype}")
    if positions.ndim != 3 or positions.shape[0] != 3 or not positions.numel():
        raise ValueError(f"{name}: positions must have shape [3, B, S]")
    check_theta(name, theta)
    if (
        not isinstance(sections, (tuple, list))
        or len(sections) != 3
        or any(type(size) is not int or size < 0 for size in sections)
        or not 0 < sum(sections) >= 3 * max(sections[1:])
    ):
        raise ValueError(
            f"{name}: sections must be three ints (time, height, width) with 3 * height and "
            f"3 * width at most their sum, got {sections}"
        )
    if frequency_dtype not in (torch.bfloat16, torch.float32):
        raise TypeError(f"{name}: frequency_dtype must be bfloat16 or float32")
    frequencies = _frequencies(2 * sum(sections), float(theta), frequency_dtype)
    return _table(positions, frequencies, _axes(sections))


@torch.compiler.disable
def _rotate(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    return _rotate_fp32(x.transpose(1, 2), cos, sin).transpose(1, 2)


def rotate_interleaved_mrope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Rotate queries or keys ``x`` ``[B, H, S, D]`` by ``cos`` and ``sin`` ``[B, S, D]``, in FP32.

    Element ``i`` pairs with element ``i + D / 2``. Gradients come from autograd.
    """
    name = "rotate_interleaved_mrope"
    for argument, value, ndim in (("x", x, 4), ("cos", cos, 3), ("sin", sin, 3)):
        if value.dtype != torch.float32:
            raise TypeError(f"{name}: {argument} must be float32, got {value.dtype}")
        if value.ndim != ndim:
            raise ValueError(f"{name}: {argument} must have {ndim} dimensions, got {value.ndim}")
    if x.shape[-1] % 2:
        raise ValueError(f"{name}: the last dimension must be even, got {x.shape[-1]}")
    shape = (x.shape[0], x.shape[2], x.shape[3])
    if cos.shape != shape or sin.shape != shape:
        raise ValueError(
            f"{name}: cos and sin must have shape {shape}, "
            f"got {tuple(cos.shape)} and {tuple(sin.shape)}"
        )
    if cos.device != x.device or sin.device != x.device:
        raise ValueError(f"{name}: x, cos and sin must be on one device")
    return _rotate(x, cos, sin)
