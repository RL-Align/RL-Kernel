# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Shape, timestep, and position contracts for the BAGEL latent bridge."""

from collections.abc import Sequence
from math import isqrt, log

import torch
from torch import Tensor

CHANNELS = 16
PATCH_SIZE = 2
PATCH_DIM = PATCH_SIZE**2 * CHANNELS
HIDDEN_SIZE = 3584
FREQ_DIM = 256
MAX_LATENT_SIZE = 64

GridShape = tuple[int, int]


def validate_tensor_contract(
    x: Tensor,
    shape: tuple[int, ...],
    device: torch.device,
    name: str,
    *,
    allowed_dtypes: tuple[torch.dtype, ...] = (torch.bfloat16,),
) -> None:
    if x.shape != shape:
        raise ValueError(f"{name} must have shape {shape}, got {tuple(x.shape)}")
    if x.dtype not in allowed_dtypes:
        if allowed_dtypes == (torch.bfloat16,):
            raise TypeError(f"{name} must have dtype torch.bfloat16")
        raise TypeError(f"{name} must have dtype in " + ", ".join(str(dt) for dt in allowed_dtypes))
    if x.device != device:
        raise ValueError(f"{name} must be on {device}")


def validate_matrix_rows(
    x: Tensor,
    width: int,
    name: str,
    *,
    allowed_dtypes: tuple[torch.dtype, ...] = (torch.bfloat16,),
) -> None:
    if x.ndim != 2 or x.shape[0] == 0:
        raise ValueError(f"{name} must be a nonempty [T, {width}] matrix")
    validate_tensor_contract(x, (x.shape[0], width), x.device, name, allowed_dtypes=allowed_dtypes)


def validate_linear_params(
    weight: Tensor,
    bias: Tensor,
    in_features: int,
    out_features: int,
    device: torch.device,
    name: str,
    *,
    allowed_dtypes: tuple[torch.dtype, ...] = (torch.bfloat16,),
) -> None:
    validate_tensor_contract(
        weight,
        (out_features, in_features),
        device,
        f"{name}_weight",
        allowed_dtypes=allowed_dtypes,
    )
    validate_tensor_contract(
        bias,
        (out_features,),
        device,
        f"{name}_bias",
        allowed_dtypes=allowed_dtypes,
    )


def validate_timesteps(timesteps: Tensor, token_count: int | None = None) -> None:
    if timesteps.dtype != torch.float32:
        raise TypeError("timesteps must have dtype torch.float32")
    if timesteps.ndim != 1 or (token_count is not None and timesteps.numel() != token_count):
        raise ValueError("timesteps must have shape [T], with one value per latent token")
    if not ((timesteps >= 0.0) & (timesteps <= 1.0)).all().item():
        raise ValueError("timesteps must be finite and in [0.0, 1.0]")


def _timestep_features(timesteps: Tensor, freq_dim: int) -> Tensor:
    half = freq_dim // 2
    indices = torch.arange(half, device=timesteps.device, dtype=torch.float32)
    frequencies = torch.exp(-log(10000.0) * indices / half)
    angles = timesteps[:, None] * frequencies
    return torch.cat((angles.cos(), angles.sin()), dim=-1)


def bagel_timestep_features(timesteps: Tensor, freq_dim: int = FREQ_DIM) -> Tensor:
    """Return the FP32 cosine-then-sine features for unscaled FP32 timesteps."""
    if type(freq_dim) is not int or freq_dim <= 0 or freq_dim % 2:
        raise ValueError("freq_dim must be a positive even integer")
    validate_timesteps(timesteps)
    return _timestep_features(timesteps, freq_dim)


def position_table_side(table: Tensor, max_latent_size: int | None) -> int:
    if table.ndim != 2:
        raise ValueError("pos_embed_table must be 2D")
    side = isqrt(table.shape[0])
    if side == 0 or side * side != table.shape[0]:
        raise ValueError("pos_embed_table must have a positive perfect-square row count")
    if max_latent_size is not None and max_latent_size != side:
        raise ValueError(f"max_latent_size={max_latent_size} disagrees with table side {side}")
    return side


def build_bagel_position_ids(
    grid_shapes: Sequence[GridShape],
    table_side: int,
    *,
    device: torch.device | str | None = None,
) -> Tensor:
    """Build row-major IDs with the table side as the stride, in image order."""
    if type(table_side) is not int or table_side <= 0:
        raise ValueError("table_side must be a positive integer")
    if not grid_shapes:
        raise ValueError("grid_shapes must contain at least one (h, w) pair")
    ids = []
    for grid in grid_shapes:
        if len(grid) != 2:
            raise ValueError("each grid shape must be an (h, w) pair")
        h, w = grid
        if (
            type(h) is not int
            or type(w) is not int
            or not (0 < h <= table_side and 0 < w <= table_side)
        ):
            raise ValueError(
                f"grid shape {grid} must fit within a {table_side} x {table_side} table"
            )
        rows = torch.arange(h, device=device, dtype=torch.int64)[:, None]
        cols = torch.arange(w, device=device, dtype=torch.int64)
        ids.append((rows * table_side + cols).flatten())
    return torch.cat(ids) if len(ids) > 1 else ids[0]


def validate_position_ids(position_ids: Tensor, table: Tensor) -> Tensor:
    if position_ids.ndim != 1:
        raise ValueError("position_ids must be 1D")
    if position_ids.dtype not in (torch.int32, torch.int64):
        raise TypeError("position_ids must have dtype torch.int32 or torch.int64")
    if position_ids.device != table.device:
        raise ValueError("position_ids and pos_embed_table must be on the same device")
    return position_ids.to(torch.int64)


def bagel_latent_pos_embed(
    pos_embed_table: Tensor, position_ids: Tensor, *, max_latent_size: int | None = None
) -> Tensor:
    """Look up frozen positions, checking bounds only.

    The caller owns stride correctness through its architecture fingerprint or
    build_bagel_position_ids. Use bagel_latent_embed_in to validate against grids.
    """
    side = position_table_side(pos_embed_table, max_latent_size)
    ids = validate_position_ids(position_ids, pos_embed_table)
    if not ((ids >= 0) & (ids < side**2)).all().item():
        raise ValueError(f"position_ids must be in [0, {side**2})")
    return pos_embed_table.detach().index_select(0, ids)
