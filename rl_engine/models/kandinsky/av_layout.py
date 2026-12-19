# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Reversible video patch packing and audio channel layout for Kandinsky 6.0 Lite."""

from __future__ import annotations

from typing import Sequence

import torch

VIDEO_LATENT_SHAPE = (1, 16, 31, 60, 108)
VIDEO_LATENT_CHANNELS = 16
VIDEO_PATCH_SIZE = (1, 2, 2)
VIDEO_PATCH_TOKENS = 50220
VIDEO_PATCH_DIM = 64

AUDIO_CHANNELS = 40
AUDIO_LENGTH = 218
AUDIO_SHAPE = (1, AUDIO_CHANNELS, AUDIO_LENGTH)
AUDIO_SAMPLE_RATE = 44100
AUDIO_HOP_SIZE = 1024


def _validate_patch_size(patch_size: Sequence[int]) -> tuple[int, int, int]:
    if not isinstance(patch_size, (tuple, list)) or len(patch_size) != 3:
        raise ValueError(f"patch_size must be a 3-tuple (pt, ph, pw), got {patch_size!r}")
    dims = tuple(patch_size)
    if any(not isinstance(dim, int) or isinstance(dim, bool) or dim <= 0 for dim in dims):
        raise ValueError(f"patch_size entries must be positive integers, got {patch_size!r}")
    return dims  # type: ignore[return-value]


def _validate_shape_dims(shape: Sequence[int], *, rank: int, name: str) -> tuple[int, ...]:
    if not isinstance(shape, (tuple, list)) or len(shape) != rank:
        raise ValueError(f"{name} must be a {rank}D shape, got {shape!r}")
    dims = tuple(shape)
    if any(not isinstance(dim, int) or isinstance(dim, bool) or dim <= 0 for dim in dims):
        raise ValueError(f"{name} entries must be positive integers, got {shape!r}")
    return dims  # type: ignore[return-value]


def validate_video_latent_shape(
    shape: Sequence[int],
    *,
    channels: int = VIDEO_LATENT_CHANNELS,
    patch_size: Sequence[int] = VIDEO_PATCH_SIZE,
) -> tuple[int, int, int, int, int]:
    """Validate a batched ``(B, C, T, H, W)`` video latent shape."""
    if not isinstance(channels, int) or isinstance(channels, bool) or channels <= 0:
        raise ValueError(f"channels must be a positive integer, got {channels!r}")
    pt, ph, pw = _validate_patch_size(patch_size)
    batch, channel_dim, time, height, width = _validate_shape_dims(
        shape, rank=5, name="video latent shape"
    )
    if channel_dim != channels:
        raise ValueError(
            f"video latent channels must be {channels}, got {channel_dim} (shape {shape!r})"
        )
    if time % pt or height % ph or width % pw:
        raise ValueError(
            f"video latent shape {shape!r} is not divisible by patch_size {(pt, ph, pw)}"
        )
    return batch, channel_dim, time, height, width


def _video_patch_pack(x: torch.Tensor, patch_size: tuple[int, int, int]) -> torch.Tensor:
    if not isinstance(x, torch.Tensor):
        raise TypeError(f"video patch packing expects a torch.Tensor, got {type(x)!r}")
    batch, channels, time, height, width = validate_video_latent_shape(
        tuple(x.shape), patch_size=patch_size
    )
    pt, ph, pw = patch_size
    time_patches = time // pt
    height_patches = height // ph
    width_patches = width // pw
    return (
        x.reshape(
            batch,
            channels,
            time_patches,
            pt,
            height_patches,
            ph,
            width_patches,
            pw,
        )
        .permute(0, 2, 4, 6, 1, 3, 5, 7)
        .reshape(batch, time_patches * height_patches * width_patches, channels * pt * ph * pw)
    )


def _video_patch_unpack(
    tokens: torch.Tensor,
    video_shape: tuple[int, int, int, int, int],
    patch_size: tuple[int, int, int],
) -> torch.Tensor:
    if not isinstance(tokens, torch.Tensor):
        raise TypeError(f"video patch unpacking expects a torch.Tensor, got {type(tokens)!r}")
    batch, channels, time, height, width = video_shape
    pt, ph, pw = patch_size
    time_patches = time // pt
    height_patches = height // ph
    width_patches = width // pw
    expected_tokens = time_patches * height_patches * width_patches
    expected_dim = channels * pt * ph * pw
    if tokens.dim() != 3:
        raise ValueError(f"packed video tokens must be 3D [B, N, P], got {tuple(tokens.shape)}")
    if tokens.shape[0] != batch:
        raise ValueError(
            f"packed video batch {tokens.shape[0]} does not match video shape batch {batch}"
        )
    if tokens.shape[1] != expected_tokens or tokens.shape[2] != expected_dim:
        raise ValueError(
            f"packed video tokens must have shape [{batch}, {expected_tokens}, {expected_dim}], "
            f"got {tuple(tokens.shape)}"
        )
    return (
        tokens.reshape(
            batch,
            time_patches,
            height_patches,
            width_patches,
            channels,
            pt,
            ph,
            pw,
        )
        .permute(0, 4, 1, 5, 2, 6, 3, 7)
        .reshape(batch, channels, time, height, width)
    )


def video_patch_pack(
    x: torch.Tensor,
    *,
    patch_size: Sequence[int] = VIDEO_PATCH_SIZE,
) -> torch.Tensor:
    """Pack ``[B, C, T, H, W]`` video latents into ``[B, N, P]`` tokens.

    Token order is time, height, width; patch feature order is channel, time,
    height, width. For the reference geometry the result is ``[1, 50220, 64]``.
    """
    return _video_patch_pack(x, _validate_patch_size(patch_size))


def video_patch_unpack(
    tokens: torch.Tensor,
    video_shape: Sequence[int],
    *,
    patch_size: Sequence[int] = VIDEO_PATCH_SIZE,
) -> torch.Tensor:
    """Inverse of :func:`video_patch_pack` for a given latent shape."""
    validated_patch = _validate_patch_size(patch_size)
    validated_shape = validate_video_latent_shape(video_shape, patch_size=validated_patch)
    return _video_patch_unpack(tokens, validated_shape, validated_patch)


def video_patch_pack_indices(
    video_shape: Sequence[int] = VIDEO_LATENT_SHAPE,
    *,
    patch_size: Sequence[int] = VIDEO_PATCH_SIZE,
) -> torch.Tensor:
    """Integer index fixture mapping packed ``[B, N, P]`` positions to flat source indices."""
    validated_patch = _validate_patch_size(patch_size)
    shape = validate_video_latent_shape(video_shape, patch_size=validated_patch)
    total = 1
    for dim in shape:
        total *= dim
    flat = torch.arange(total, dtype=torch.int64).reshape(shape)
    return _video_patch_pack(flat, validated_patch)


def validate_audio_channel_first_shape(
    shape: Sequence[int],
    *,
    channels: int = AUDIO_CHANNELS,
) -> tuple[int, int, int]:
    """Validate a batched channel-major ``(B, C, L)`` audio latent shape."""
    if not isinstance(channels, int) or isinstance(channels, bool) or channels <= 0:
        raise ValueError(f"channels must be a positive integer, got {channels!r}")
    batch, channel_dim, length = _validate_shape_dims(
        shape, rank=3, name="audio channel-first shape"
    )
    if channel_dim != channels:
        raise ValueError(f"audio channels must be {channels}, got {channel_dim} (shape {shape!r})")
    return batch, channel_dim, length


def validate_audio_channel_last_shape(
    shape: Sequence[int],
    *,
    channels: int = AUDIO_CHANNELS,
) -> tuple[int, int, int]:
    """Validate a batched channel-last ``(B, L, C)`` audio latent shape."""
    if not isinstance(channels, int) or isinstance(channels, bool) or channels <= 0:
        raise ValueError(f"channels must be a positive integer, got {channels!r}")
    batch, length, channel_dim = _validate_shape_dims(
        shape, rank=3, name="audio channel-last shape"
    )
    if channel_dim != channels:
        raise ValueError(f"audio channels must be {channels}, got {channel_dim} (shape {shape!r})")
    return batch, length, channel_dim


def audio_channel_first_to_last(
    x: torch.Tensor,
    *,
    channels: int = AUDIO_CHANNELS,
) -> torch.Tensor:
    """Convert ``[B, C, L]`` audio latents to ``[B, L, C]``."""
    if not isinstance(x, torch.Tensor):
        raise TypeError(f"audio layout conversion expects a torch.Tensor, got {type(x)!r}")
    validate_audio_channel_first_shape(tuple(x.shape), channels=channels)
    return x.transpose(1, 2).contiguous()


def audio_channel_last_to_first(
    x: torch.Tensor,
    *,
    channels: int = AUDIO_CHANNELS,
) -> torch.Tensor:
    """Convert ``[B, L, C]`` audio latents to ``[B, C, L]``."""
    if not isinstance(x, torch.Tensor):
        raise TypeError(f"audio layout conversion expects a torch.Tensor, got {type(x)!r}")
    validate_audio_channel_last_shape(tuple(x.shape), channels=channels)
    return x.transpose(1, 2).contiguous()


def audio_channel_last_indices(
    audio_shape: Sequence[int] = AUDIO_SHAPE,
    *,
    channels: int = AUDIO_CHANNELS,
) -> torch.Tensor:
    """Integer index fixture mapping ``[B, L, C]`` positions to flat ``[B, C, L]`` indices."""
    batch, channel_dim, length = validate_audio_channel_first_shape(audio_shape, channels=channels)
    flat = torch.arange(batch * channel_dim * length, dtype=torch.int64).reshape(
        batch, channel_dim, length
    )
    return flat.transpose(1, 2).contiguous()


def audio_channel_first_indices(
    audio_shape: Sequence[int] = (1, AUDIO_LENGTH, AUDIO_CHANNELS),
    *,
    channels: int = AUDIO_CHANNELS,
) -> torch.Tensor:
    """Integer index fixture mapping ``[B, C, L]`` positions to flat ``[B, L, C]`` indices."""
    batch, length, channel_dim = validate_audio_channel_last_shape(audio_shape, channels=channels)
    flat = torch.arange(batch * length * channel_dim, dtype=torch.int64).reshape(
        batch, length, channel_dim
    )
    return flat.transpose(1, 2).contiguous()
