# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Independent FP64 equations and the native PyTorch BAGEL baseline."""

import math
from collections.abc import Sequence

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from rl_engine.contracts.operators.bagel_latent_embed_io import (
    FREQ_DIM,
    HIDDEN_SIZE,
    PATCH_DIM,
    position_table_side,
    validate_linear_params,
    validate_matrix_rows,
    validate_timesteps,
)

_REF_DTYPES = (torch.bfloat16, torch.float32, torch.float64)


def pack_reference(latents: Tensor, patch_size: int = 2) -> Tensor:
    batch, channels, height, width = latents.shape
    h, w = height // patch_size, width // patch_size
    patches = latents.reshape(batch, channels, h, patch_size, w, patch_size)
    return torch.einsum("bchpwq->bhwpqc", patches).reshape(batch, h * w, patch_size**2 * channels)


def unpack_reference(tokens: Tensor, h: int, w: int, patch_size: int = 2) -> Tensor:
    batch, _, features = tokens.shape
    channels = features // patch_size**2
    patches = tokens.reshape(batch, h, w, patch_size, patch_size, channels)
    return torch.einsum("bhwpqc->bchpwq", patches).reshape(
        batch, channels, h * patch_size, w * patch_size
    )


def timestep_features_reference(
    timesteps: Tensor, freq_dim: int = 256, *, dtype: torch.dtype = torch.float64
) -> Tensor:
    half = freq_dim // 2
    # Construct the frequencies in host double precision using the scalar formula.
    frequencies = torch.tensor(
        [math.pow(10000.0, -i / half) for i in range(half)],
        device=timesteps.device,
        dtype=dtype,
    )
    angles = torch.outer(timesteps.to(dtype), frequencies)
    return torch.cat((torch.cos(angles), torch.sin(angles)), dim=-1)


def linear_reference(x: Tensor, weight: Tensor, bias: Tensor) -> Tensor:
    return F.linear(x.double(), weight.double(), bias.double())


def timestep_embed_reference(
    timesteps: Tensor, fc1_weight: Tensor, fc1_bias: Tensor, fc2_weight: Tensor, fc2_bias: Tensor
) -> Tensor:
    features = timestep_features_reference(timesteps)
    activated = F.silu(linear_reference(features, fc1_weight, fc1_bias))
    return linear_reference(activated, fc2_weight, fc2_bias)


def position_ids_reference(
    grid_shapes: Sequence[tuple[int, int]], side: int, device: torch.device
) -> Tensor:
    return torch.tensor(
        [row * side + col for h, w in grid_shapes for row in range(h) for col in range(w)],
        device=device,
        dtype=torch.int64,
    )


class BagelLatentEmbedIOReference:
    """Compute the input embedding and its autograd VJP in FP64."""

    def forward(
        self,
        packed_latent: Tensor,
        timesteps: Tensor,
        vae2llm_weight: Tensor,
        vae2llm_bias: Tensor,
        fc1_weight: Tensor,
        fc1_bias: Tensor,
        fc2_weight: Tensor,
        fc2_bias: Tensor,
        pos_embed_table: Tensor,
        *,
        grid_shapes: Sequence[tuple[int, int]],
    ) -> Tensor:
        device = packed_latent.device
        validate_matrix_rows(packed_latent, PATCH_DIM, "packed_latent", allowed_dtypes=_REF_DTYPES)
        token_count = packed_latent.shape[0]
        validate_timesteps(timesteps, token_count)
        side = position_table_side(pos_embed_table, None)
        if pos_embed_table.shape[1] != HIDDEN_SIZE:
            raise ValueError(f"pos_embed_table must have {HIDDEN_SIZE} columns")
        if pos_embed_table.dtype not in _REF_DTYPES:
            raise TypeError(
                "pos_embed_table must have dtype in " + ", ".join(str(dt) for dt in _REF_DTYPES)
            )
        if pos_embed_table.device != device or timesteps.device != device:
            raise ValueError("packed_latent, timesteps and pos_embed_table must share a device")
        validate_linear_params(
            vae2llm_weight,
            vae2llm_bias,
            PATCH_DIM,
            HIDDEN_SIZE,
            device,
            "vae2llm",
            allowed_dtypes=_REF_DTYPES,
        )
        validate_linear_params(
            fc1_weight, fc1_bias, FREQ_DIM, HIDDEN_SIZE, device, "fc1", allowed_dtypes=_REF_DTYPES
        )
        validate_linear_params(
            fc2_weight,
            fc2_bias,
            HIDDEN_SIZE,
            HIDDEN_SIZE,
            device,
            "fc2",
            allowed_dtypes=_REF_DTYPES,
        )
        if not grid_shapes:
            raise ValueError("grid_shapes must contain at least one (h, w) pair")
        for grid in grid_shapes:
            if len(grid) != 2:
                raise ValueError("each grid shape must be an (h, w) pair")
            h, w = grid
            if type(h) is not int or type(w) is not int or not (0 < h <= side and 0 < w <= side):
                raise ValueError(f"grid shape {grid} must fit within a {side} x {side} table")
        ids = position_ids_reference(grid_shapes, side, pos_embed_table.device)
        if ids.numel() != token_count:
            raise ValueError(f"grid_shapes describe {ids.numel()} tokens, expected {token_count}")
        projected = linear_reference(packed_latent, vae2llm_weight, vae2llm_bias)
        time = timestep_embed_reference(timesteps, fc1_weight, fc1_bias, fc2_weight, fc2_bias)
        return (projected + time) + pos_embed_table.detach()[ids].double()


class NativeBagelLatentEmbedIO(nn.Module):
    """Native einsum and biased nn.Linear baseline at BAGEL widths."""

    def __init__(self, *, device: torch.device, dtype: torch.dtype):
        super().__init__()
        self.vae2llm = nn.Linear(64, 3584, device=device, dtype=dtype)
        self.fc1 = nn.Linear(256, 3584, device=device, dtype=dtype)
        self.fc2 = nn.Linear(3584, 3584, device=device, dtype=dtype)
        self.llm2vae = nn.Linear(3584, 64, device=device, dtype=dtype)

    def forward(
        self, latents: Tensor, timesteps: Tensor, pos_embed_table: Tensor, position_ids: Tensor
    ) -> Tensor:
        batch, _, height, width = latents.shape
        packed = pack_reference(latents).reshape(-1, 64)
        indices = torch.arange(128, device=timesteps.device, dtype=torch.float32)
        freqs = torch.exp(-math.log(10000.0) * indices / 128)
        angles = timesteps[:, None] * freqs
        features = torch.cat((angles.cos(), angles.sin()), dim=-1).to(packed.dtype)
        time = self.fc2(F.silu(self.fc1(features)))
        embedded = (self.vae2llm(packed) + time) + pos_embed_table.index_select(0, position_ids)
        return unpack_reference(
            self.llm2vae(embedded).reshape(batch, -1, 64), height // 2, width // 2
        )
