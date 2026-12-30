# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""BF16 rotary table of a 2D patch grid, and its rotation.

The arithmetic is that of the vision tower in ``modeling_qwen3_vl.py`` of Transformers v4.57.3
(Qwen Team and Hugging Face, Apache-2.0) after a cast of the whole model to BF16.
"""

from __future__ import annotations

import torch

from rl_engine.ops.embedding.patch_position_embed import check_bf16, check_grid, merge_order


@torch.compiler.disable
def _frequencies(dim: int, theta: float, dtype: torch.dtype) -> torch.Tensor:
    exponents = torch.arange(0, dim, 2, dtype=torch.float32, device="cpu") / dim
    return (1.0 / theta**exponents).to(dtype)


def check_theta(name: str, theta: float) -> None:
    limits = torch.finfo(torch.float32)
    if type(theta) not in (int, float) or not limits.tiny <= theta <= limits.max:
        raise ValueError(
            f"{name}: theta must be a positive int or float in FP32 range, got {theta}"
        )


def bf16_inverse_frequencies(dim: int, theta: float = 10000.0) -> torch.Tensor:
    """Return ``theta ** (-k / dim)`` for even ``k``, computed in FP32, as BF16 on the CPU."""
    if type(dim) is not int or dim < 2 or dim % 2:
        raise ValueError(f"bf16_inverse_frequencies: dim must be a positive even int, got {dim}")
    check_theta("bf16_inverse_frequencies", theta)
    return _frequencies(dim, float(theta), torch.bfloat16)


@torch.compiler.disable
def _table(
    inv_freq: torch.Tensor, height: int, width: int, merge_size: int
) -> tuple[torch.Tensor, torch.Tensor]:
    rows, columns = torch.meshgrid(torch.arange(height), torch.arange(width), indexing="ij")
    places = merge_order(torch.stack([rows, columns], dim=-1), merge_size).to(inv_freq)
    angles = (places[..., None] * inv_freq).flatten(1).repeat(1, 2)
    return angles.cos(), angles.sin()


def grid_rotary_table(
    inv_freq: torch.Tensor, grid: tuple[int, int], merge_size: int = 2
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return BF16 cosine and sine ``[h * w, 4 * F]`` for ``inv_freq`` ``[F]``, in ``merge_order``.

    Each half of the last dimension holds the row angles, then the column angles.
    """
    check_bf16("grid_rotary_table", inv_freq=(inv_freq, 1))
    check_grid("grid_rotary_table", grid, merge_size)
    return _table(inv_freq, *grid, merge_size)


def _rotate_fp32(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    x, cos, sin = x.float(), cos.float().unsqueeze(-2), sin.float().unsqueeze(-2)
    first, second = x.chunk(2, dim=-1)
    return x * cos + torch.cat([-second, first], dim=-1) * sin


@torch.compiler.disable
def _rotate(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    return _rotate_fp32(x, cos, sin).to(torch.bfloat16)


def rotate_split_half(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Rotate ``x`` ``[images, patches, heads, D]`` in FP32 and round once to BF16.

    Element ``i`` pairs with element ``i + D / 2``. ``cos`` and ``sin`` are ``[patches, D]``
    and hold for every image.
    """
    check_bf16("rotate_split_half", x=(x, 4), cos=(cos, 2), sin=(sin, 2))
    if x.shape[-1] % 2:
        raise ValueError(f"rotate_split_half: the last dimension must be even, got {x.shape[-1]}")
    shape = (x.shape[1], x.shape[3])
    if cos.shape != shape or sin.shape != shape:
        raise ValueError(
            f"rotate_split_half: cos and sin must have shape {shape}, "
            f"got {tuple(cos.shape)} and {tuple(sin.shape)}"
        )
    return _rotate(x, cos, sin)
