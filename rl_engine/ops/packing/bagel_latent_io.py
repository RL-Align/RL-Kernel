# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Public BAGEL latent permutation, embedding, and output-head API."""

from collections.abc import Sequence

import torch
from torch import Tensor

from rl_engine.backends.cuda.model_specific.bagel.latent_embed_io import (
    bagel_latent_backend_id,
    bagel_latent_embed_in,
    bagel_timestep_embed,
    project_latent_out,
)
from rl_engine.contracts.operators.bagel_latent_embed_io import (
    CHANNELS,
    PATCH_SIZE,
    GridShape,
    bagel_latent_pos_embed,
    bagel_timestep_features,
    build_bagel_position_ids,
)

__all__ = [
    "bagel_latent_backend_id",
    "bagel_latent_embed_in",
    "bagel_latent_embed_out",
    "bagel_latent_pack",
    "bagel_latent_pack_varlen",
    "bagel_latent_pos_embed",
    "bagel_latent_unpack",
    "bagel_latent_unpack_varlen",
    "bagel_timestep_embed",
    "bagel_timestep_features",
    "build_bagel_position_ids",
]


def _permute(x: Tensor, h: int, w: int, patch_size: int, channels: int, *, unpack: bool) -> Tensor:
    from rl_engine.backends.shared.triton.model_specific.bagel.latent_pack_unpack import (
        permute_latents,
    )

    return permute_latents(x, h, w, patch_size, channels, unpack=unpack)


class _BagelPack(torch.autograd.Function):
    @staticmethod
    def forward(ctx, latents: Tensor, h: int, w: int, patch_size: int) -> Tensor:
        ctx.layout = h, w, patch_size, latents.shape[1]
        return _permute(latents, *ctx.layout, unpack=False)

    @staticmethod
    def backward(ctx, grad_output: Tensor) -> tuple[Tensor, None, None, None]:
        return _BagelUnpack.apply(grad_output, *ctx.layout), None, None, None


class _BagelUnpack(torch.autograd.Function):
    @staticmethod
    def forward(ctx, tokens: Tensor, h: int, w: int, patch_size: int, channels: int) -> Tensor:
        ctx.layout = h, w, patch_size, channels
        return _permute(tokens, *ctx.layout, unpack=True)

    @staticmethod
    def backward(ctx, grad_output: Tensor) -> tuple[Tensor, None, None, None, None]:
        h, w, patch_size, _ = ctx.layout
        return _BagelPack.apply(grad_output, h, w, patch_size), None, None, None, None


def _validate_permutation_tensor(x: Tensor) -> None:
    if not x.is_cuda or torch.version.hip is not None:
        raise ValueError("BAGEL latent permutation requires an NVIDIA CUDA tensor")
    if x.dtype not in (torch.bfloat16, torch.float32):
        raise TypeError("BAGEL latent permutation supports torch.bfloat16 and torch.float32")


def bagel_latent_pack(latents: Tensor, patch_size: int = PATCH_SIZE) -> Tensor:
    """Pack [B, C, H, W] as [B, h*w, p*p*C] with features ordered (p, q, c)."""
    if latents.ndim != 4 or type(patch_size) is not int or patch_size <= 0:
        raise ValueError("pack requires a 4D latent and a positive integer patch_size")
    height, width = latents.shape[-2:]
    if height % patch_size or width % patch_size:
        raise ValueError("latent height and width must be divisible by patch_size")
    _validate_permutation_tensor(latents)
    return _BagelPack.apply(latents, height // patch_size, width // patch_size, patch_size)


def bagel_latent_unpack(
    tokens: Tensor, h: int, w: int, patch_size: int = PATCH_SIZE, channels: int = CHANNELS
) -> Tensor:
    """Invert BAGEL packing using the explicit patch grid (h, w)."""
    if (
        tokens.ndim != 3
        or type(h) is not int
        or type(w) is not int
        or type(patch_size) is not int
        or type(channels) is not int
        or min(h, w, channels) < 0
        or patch_size <= 0
        or tokens.shape[1:] != (h * w, patch_size**2 * channels)
    ):
        raise ValueError("unpack requires [B, h*w, patch_size**2 * channels] and a valid grid")
    _validate_permutation_tensor(tokens)
    return _BagelUnpack.apply(tokens, h, w, patch_size, channels)


def bagel_latent_pack_varlen(latents: Sequence[Tensor]) -> Tensor:
    """Concatenate one CHW tensor per image into packed BAGEL tokens [T, 64]."""
    if not latents:
        raise ValueError("at least one image is required")
    first = latents[0]
    if any(x.ndim != 3 or x.shape[0] != CHANNELS for x in latents):
        raise ValueError(f"each latent image must have shape [{CHANNELS}, H, W]")
    if any(x.device != first.device or x.dtype != first.dtype for x in latents):
        raise ValueError("latent images must share a device and dtype")
    return torch.cat([bagel_latent_pack(x.unsqueeze(0)).squeeze(0) for x in latents])


def bagel_latent_unpack_varlen(tokens: Tensor, grid_shapes: Sequence[GridShape]) -> list[Tensor]:
    """Split packed BAGEL tokens in grid order and unpack each image to CHW."""
    if tokens.ndim != 2 or not grid_shapes:
        raise ValueError("varlen unpack requires a [T, 64] tensor and at least one grid")
    sizes = [h * w for h, w in grid_shapes]
    if sum(sizes) != tokens.shape[0]:
        raise ValueError("grid_shapes must describe every packed latent token")
    return [
        bagel_latent_unpack(part.unsqueeze(0), h, w).squeeze(0)
        for part, (h, w) in zip(tokens.split(sizes), grid_shapes, strict=True)
    ]


def bagel_latent_embed_out(
    hidden: Tensor,
    llm2vae_weight: Tensor,
    llm2vae_bias: Tensor,
    *,
    grid_shape: GridShape | None = None,
) -> Tensor:
    """Project decoder rows to [T, 64], optionally unpacking a uniform batch to BCHW."""
    if grid_shape is not None:
        h, w = grid_shape
        if type(h) is not int or type(w) is not int or min(h, w) <= 0:
            raise ValueError("grid_shape must be a positive (h, w) patch grid")
        if hidden.ndim != 2 or hidden.shape[0] % (h * w):
            raise ValueError("hidden rows must contain whole grids of shape grid_shape")
    packed = project_latent_out(hidden, llm2vae_weight, llm2vae_bias)
    if grid_shape is None:
        return packed
    return bagel_latent_unpack(packed.reshape(-1, h * w, packed.shape[-1]), h, w)
