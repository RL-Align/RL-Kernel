# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""BF16 patch layer and bilinear position table of a vision tower, for one image size.

The position arithmetic is that of ``fast_pos_embed_interpolate`` in
``modeling_qwen3_vl.py`` of Transformers v4.57.3 (Qwen Team and Hugging Face, Apache-2.0).
"""

from __future__ import annotations

import math

import torch

from rl_engine.backends.cuda.gemm.token_linear import token_linear

MAX_GRID_SIDE = 256  # BF16 has every integer up to 256


def check_bf16(operator: str, **inputs: tuple[torch.Tensor, int]) -> None:
    """Raise unless every ``name=(tensor, rank)`` is non-empty BF16 on one device, forward only."""
    for name, (tensor, rank) in inputs.items():
        if not isinstance(tensor, torch.Tensor) or tensor.dtype != torch.bfloat16:
            found = getattr(tensor, "dtype", type(tensor).__name__)
            raise TypeError(f"{operator}: {name} must be bfloat16, got {found}")
        if tensor.ndim != rank or tensor.numel() == 0:
            shape = tuple(tensor.shape)
            raise ValueError(f"{operator}: {name} must have {rank} dimensions, none empty: {shape}")
        if torch.is_grad_enabled() and tensor.requires_grad:
            raise ValueError(f"{operator}: {name} requires grad, but the operator is forward only")
    if len({tensor.device for tensor, _ in inputs.values()}) > 1:
        raise ValueError(f"{operator}: {', '.join(inputs)} must be on one device")


def check_grid(operator: str, grid: tuple[int, int], merge_size: int) -> None:
    """Raise unless ``grid`` is two sides up to 256 that ``merge_size`` divides."""
    if type(merge_size) is not int or merge_size < 1:
        raise ValueError(f"{operator}: merge_size must be a positive int, got {merge_size}")
    if (
        not isinstance(grid, (tuple, list))
        or len(grid) != 2
        or not all(type(side) is int and 1 <= side <= MAX_GRID_SIDE for side in grid)
        or any(side % merge_size for side in grid)
    ):
        raise ValueError(
            f"{operator}: grid must be two multiples of {merge_size} "
            f"from 1 to {MAX_GRID_SIDE}, got {grid}"
        )


def merge_order(values: torch.Tensor, merge_size: int) -> torch.Tensor:
    """Flatten ``[h, w, ...]`` to ``[h * w, ...]``, one ``merge_size`` square after another."""
    height, width, *rest = values.shape
    blocks = values.reshape(
        height // merge_size, merge_size, width // merge_size, merge_size, *rest
    )
    return blocks.transpose(1, 2).flatten(0, 3)


@torch.compiler.disable
def _linear(patches: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
    return token_linear(patches, weight.flatten(1), bias, fixed_tile=True)


def patch_embed(patches: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
    """Return ``patches @ weight.flatten(1).T + bias`` on CUDA: FP32 sum, rounded once to BF16.

    ``patches`` is ``[images, patches, C * T * P * P]``, ``weight`` the ``[D, C, T, P, P]``
    of a ``Conv3d`` whose stride is its kernel, and ``bias`` is ``[D]``.
    """
    check_bf16("patch_embed", patches=(patches, 3), weight=(weight, 5), bias=(bias, 1))
    rows, size = len(weight), math.prod(weight.shape[1:])
    if patches.shape[2] != size or len(bias) != rows:
        raise ValueError(
            f"patch_embed: weight {tuple(weight.shape)} needs patches of {size} values and "
            f"a bias of {rows}, got {patches.shape[2]} and {len(bias)}"
        )
    if not patches.is_cuda:
        raise ValueError(f"patch_embed: the tensors must be on CUDA, got {patches.device}")
    return _linear(patches, weight, bias)


@torch.compiler.disable
def _interpolate(table: torch.Tensor, height: int, width: int, merge_size: int) -> torch.Tensor:
    side = math.isqrt(len(table))

    def neighbours(count):
        # On the CPU, so that the weights do not depend on the card.
        places = torch.linspace(0, side - 1, count, dtype=torch.float32, device="cpu")
        low = places.long()
        fraction = places - low
        return (low, 1 - fraction), ((low + 1).clamp(max=side - 1), fraction)

    total = None
    for row, row_weight in neighbours(height):
        for column, column_weight in neighbours(width):
            index = (row[:, None] * side + column).flatten().to(table.device)
            weight = (row_weight[:, None] * column_weight).flatten().to(table)
            corner = table[index] * weight[:, None]
            total = corner if total is None else total + corner
    return merge_order(total.unflatten(0, (height, width)), merge_size)


def grid_position_embed(
    table: torch.Tensor, grid: tuple[int, int], merge_size: int = 2
) -> torch.Tensor:
    """Return BF16 ``[h * w, D]``: square ``table`` ``[N, D]`` on ``grid``, in ``merge_order``."""
    check_bf16("grid_position_embed", table=(table, 2))
    check_grid("grid_position_embed", grid, merge_size)
    if math.isqrt(len(table)) ** 2 != len(table):
        raise ValueError(f"grid_position_embed: table must be square, got {len(table)} positions")
    return _interpolate(table, *grid, merge_size)


@torch.compiler.disable
def _add(embedded: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
    return embedded + positions


def patch_position_embed(
    patches: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    table: torch.Tensor,
    grid: tuple[int, int],
    merge_size: int = 2,
) -> torch.Tensor:
    """Return BF16 ``patch_embed(...) + grid_position_embed(...)``, the same positions per image.

    ``patches`` must be in ``merge_order``; this is not checked.
    """
    check_bf16(
        "patch_position_embed",
        patches=(patches, 3),
        weight=(weight, 5),
        bias=(bias, 1),
        table=(table, 2),
    )
    check_grid("patch_position_embed", grid, merge_size)
    if patches.shape[1] != math.prod(grid):
        raise ValueError(
            f"patch_position_embed: grid {grid} needs {math.prod(grid)} patches "
            f"per image, got {patches.shape[1]}"
        )
    if table.shape[1] != len(weight):
        raise ValueError(
            f"patch_position_embed: table has width {table.shape[1]}, weight has {len(weight)} rows"
        )
    positions = grid_position_embed(table, grid, merge_size)
    return _add(patch_embed(patches, weight, bias), positions)
