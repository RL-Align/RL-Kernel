# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""LTX-2.5 packing of video and audio latents, and their positions (RFC #1208 row 03).

Reference: ``VideoLatentPatchifier``, ``AudioPatchifier``, ``get_pixel_coords`` and
``VideoLatentTools`` from Lightricks/LTX-2 at c3a7efb18256cba2d76cc32f5b47811d7c9ad642
(Apache-2.0 code), with patch size 1. Only the released settings are covered: causal positions
from frame 0, without the reference's ``shift``, ``is_causal=False`` or ``causal_fix=False``.

Packing and unpacking never change a value or a dtype, and may return a view of the input. A
mask or a first-frame marker is packed with the function of its stream, as a latent with one
channel.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch

# Pixel frames, pixel rows and pixel columns per latent cell.
VIDEO_STRIDES = (8, 32, 32)

VIDEO_CHANNELS = 128
VIDEO_MASK_CHANNELS = 1

AUDIO_CHANNELS_AND_MEL_BINS = (8, 16)
AUDIO_MASK_CHANNELS_AND_MEL_BINS = (1, 1)
MEL_FRAMES_PER_LATENT = 4
MEL_HOP_LENGTH = 160
SAMPLE_RATE = 16000


class LayoutError(ValueError):
    """Raised when a latent, a token tensor or a shape does not fit the LTX-2.5 layout."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise LayoutError(message)


def _check_shape(shape: Sequence[int], axes: str) -> None:
    _require(
        len(shape) == len(axes) and all(isinstance(n, int) and n > 0 for n in shape),
        f"expected positive sizes for [{', '.join(axes)}], got {tuple(shape)}",
    )


def _check_video_shape(shape: Sequence[int]) -> None:
    _check_shape(shape, "BCFHW")
    # Another axis order would also pack. This finds it only if the size that lands in the channel
    # position is not an allowed one.
    _require(
        shape[1] in (VIDEO_CHANNELS, VIDEO_MASK_CHANNELS),
        f"video must have {VIDEO_CHANNELS} channels, or {VIDEO_MASK_CHANNELS} for a mask, "
        f"got {shape[1]} in {tuple(shape)}",
    )


def _check_audio_shape(shape: Sequence[int]) -> None:
    _check_shape(shape, "BCTM")
    # Swapped sizes, 16 x 8, also pack to width 128, so no later check would find them.
    _require(
        (shape[1], shape[3]) in (AUDIO_CHANNELS_AND_MEL_BINS, AUDIO_MASK_CHANNELS_AND_MEL_BINS),
        "audio must have 8 channels and 16 mel bins, or 1 and 1 for a mask, "
        f"got {shape[1]} and {shape[3]}",
    )


def _check_tokens(tokens: torch.Tensor, expected: tuple[int, int, int]) -> None:
    _require(
        tokens.shape == expected,
        f"expected tokens of shape {expected} without padding, got {tuple(tokens.shape)}",
    )


def pack_video(latent: torch.Tensor) -> torch.Tensor:
    """Pack ``[B, C, F, H, W]`` into ``[B, F*H*W, C]``. Width changes fastest, then height.

    The caller must keep the axes in this order. Of a wrong order, this function,
    ``unpack_video`` and ``video_positions`` see only the size in the channel position. They
    accept any order that puts 128 or 1 there, and so any exchange of F, H and W.
    """
    _check_video_shape(latent.shape)
    return latent.flatten(2).transpose(1, 2)


def unpack_video(tokens: torch.Tensor, shape: Sequence[int]) -> torch.Tensor:
    """Undo ``pack_video``. ``shape`` is the unpacked ``(B, C, F, H, W)``.

    Take it from the latent that was packed. Extra tokens are rejected, but padding that
    ``shape`` already counts looks like any other cell.
    """
    _check_video_shape(shape)
    batch, channels, *grid = shape
    _check_tokens(tokens, (batch, math.prod(grid), channels))
    return tokens.transpose(1, 2).unflatten(2, grid)


def pack_audio(latent: torch.Tensor) -> torch.Tensor:
    """Pack ``[B, C, T, M]`` into ``[B, T, C*M]``. The mel bin changes fastest.

    The caller must keep the axes in this order. A wrong one is accepted if it puts 8 and 16, or
    1 and 1, in the positions of C and M, for example exchanged T and M with 16 frames.
    """
    _check_audio_shape(latent.shape)
    return latent.transpose(1, 2).flatten(2)


def unpack_audio(tokens: torch.Tensor, shape: Sequence[int]) -> torch.Tensor:
    """Undo ``pack_audio``. ``shape`` is the unpacked ``(B, C, T, M)``, as for ``unpack_video``."""
    _check_audio_shape(shape)
    batch, channels, frames, mel_bins = shape
    _check_tokens(tokens, (batch, frames, channels * mel_bins))
    return tokens.unflatten(2, (channels, mel_bins)).transpose(1, 2)


def _bounds(start: torch.Tensor, stride: int) -> torch.Tensor:
    """Return ``[start, end)`` of each latent index, in pixels, pixel frames or mel frames."""
    return torch.stack((start, start + 1), dim=-1) * stride


def _causal_bounds(start: torch.Tensor, stride: int) -> torch.Tensor:
    # The first latent frame covers one source frame, and every later one covers ``stride``.
    return (_bounds(start, stride) + 1 - stride).clamp(min=0)


def video_positions(
    shape: Sequence[int], fps: float, *, device: torch.device | str
) -> torch.Tensor:
    """Return the FP32 ``[B, 3, F*H*W, 2]`` positions of a latent of shape ``(B, C, F, H, W)``.

    Axis 1 is time in seconds, then height and width in pixels. The last axis is ``[start, end)``.
    The first latent frame covers one pixel frame, and every later one covers eight.

    The bits depend on ``device``: CUDA and CPU times can differ in the last bits. Positions are a
    recorded input of the ledger, so a replay or a training call must use the recorded tensor or
    compute it on the same kind of device. Otherwise its digest does not match.
    """
    _check_video_shape(shape)
    _require(device is not None, "device must be given, because the bits depend on it")
    # A tensor can give other bits: one on CUDA takes another division path, and an FP32 one
    # rounds the rate first. The range excludes a frame duration such as 1/24, and rates that
    # overflow or vanish in FP32.
    _require(
        isinstance(fps, (int, float)) and not isinstance(fps, bool) and 1 <= fps <= 1000,
        f"fps must be a Python number from 1 to 1000, got {fps!r}",
    )
    batch, _, *grid = shape
    frame, row, column = (torch.arange(n, device=device) for n in grid)
    time = _causal_bounds(frame, VIDEO_STRIDES[0]).float() / fps
    height = _bounds(row, VIDEO_STRIDES[1]).float()
    width = _bounds(column, VIDEO_STRIDES[2]).float()
    axes = (time[:, None, None], height[None, :, None], width[None, None, :])
    positions = torch.stack([axis.expand(*grid, 2) for axis in axes])
    return positions.flatten(1, 3).repeat(batch, 1, 1, 1)


def audio_positions(shape: Sequence[int], *, device: torch.device | str) -> torch.Tensor:
    """Return the FP32 ``[B, 1, T, 2]`` positions, in seconds, of a ``(B, C, T, M)`` latent.

    The last axis is ``[start, end)``. The first latent frame covers one mel frame of 0.01 s, and
    every later one covers four.

    The bits depend on ``device``, so the ledger rule of ``video_positions`` holds here too: use
    the recorded tensor, or compute it on the same kind of device.
    """
    _check_audio_shape(shape)
    _require(device is not None, "device must be given, because the bits depend on it")
    frame = torch.arange(shape[2], dtype=torch.float32, device=device)
    mel_frames = _causal_bounds(frame, MEL_FRAMES_PER_LATENT)
    # Two steps, as in the reference: one factor of 0.01 would round differently.
    seconds = mel_frames * MEL_HOP_LENGTH / SAMPLE_RATE
    return seconds.repeat(shape[0], 1, 1, 1)
