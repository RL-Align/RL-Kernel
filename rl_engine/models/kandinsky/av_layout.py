# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Reversible video patchify/unpatchify and audio channel layout contracts."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import torch


def _require_positive_int(value: object, name: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return value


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


@dataclass(frozen=True)
class VideoPatchSpec:
    """Channel and patch geometry for a video latent patch profile."""

    channels: int
    patch_size: tuple[int, int, int]

    def __post_init__(self) -> None:
        _require_positive_int(self.channels, "channels")
        object.__setattr__(self, "patch_size", _validate_patch_size(self.patch_size))

    @property
    def patch_dim(self) -> int:
        pt, ph, pw = self.patch_size
        return self.channels * pt * ph * pw

    def validate_shape(self, shape: Sequence[int]) -> tuple[int, int, int, int, int]:
        """Validate a batched channel-first ``(B, C, T, H, W)`` video shape."""
        batch, channel_dim, time, height, width = _validate_shape_dims(
            shape, rank=5, name="video latent shape"
        )
        if channel_dim != self.channels:
            raise ValueError(
                f"video latent channels must be {self.channels}, got {channel_dim} "
                f"(shape {shape!r})"
            )
        pt, ph, pw = self.patch_size
        if time % pt or height % ph or width % pw:
            raise ValueError(
                f"video latent shape {shape!r} is not divisible by patch_size {self.patch_size}"
            )
        return batch, channel_dim, time, height, width

    def _validate_tokens(
        self,
        tokens: torch.Tensor,
        video_shape: Sequence[int],
    ) -> tuple[int, int, int, int, int, int, int, int]:
        if not isinstance(tokens, torch.Tensor):
            raise TypeError(f"video token processing expects a torch.Tensor, got {type(tokens)!r}")
        batch, channels, time, height, width = self.validate_shape(video_shape)
        pt, ph, pw = self.patch_size
        time_patches = time // pt
        height_patches = height // ph
        width_patches = width // pw
        expected_tokens = time_patches * height_patches * width_patches
        if tokens.dim() != 3:
            raise ValueError(f"packed video tokens must be 3D [B, N, P], got {tuple(tokens.shape)}")
        if tokens.shape[0] != batch:
            raise ValueError(
                f"packed video batch {tokens.shape[0]} does not match video shape batch {batch}"
            )
        if tokens.shape[1] != expected_tokens or tokens.shape[2] != self.patch_dim:
            raise ValueError(
                f"packed video tokens must have shape "
                f"[{batch}, {expected_tokens}, {self.patch_dim}], got {tuple(tokens.shape)}"
            )
        return batch, channels, time_patches, height_patches, width_patches, pt, ph, pw

    def patchify_input(self, x: torch.Tensor) -> torch.Tensor:
        """Patchify ``[B, C, T, H, W]`` for the visual input projection.

        Patch feature order is ``(pt, ph, pw, C)``, matching Diffusers
        ``Kandinsky6VisualEmbeddings.forward``.
        """
        if not isinstance(x, torch.Tensor):
            raise TypeError(f"video patchify expects a torch.Tensor, got {type(x)!r}")
        batch, channels, time, height, width = self.validate_shape(tuple(x.shape))
        pt, ph, pw = self.patch_size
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
            .permute(0, 2, 4, 6, 3, 5, 7, 1)
            .reshape(batch, time_patches * height_patches * width_patches, self.patch_dim)
        )

    def unpatchify_input(
        self,
        tokens: torch.Tensor,
        video_shape: Sequence[int],
    ) -> torch.Tensor:
        """Inverse of :meth:`patchify_input` (feature order ``(pt, ph, pw, C)``)."""
        batch, channels, tp, hp, wp, pt, ph, pw = self._validate_tokens(tokens, video_shape)
        return (
            tokens.reshape(batch, tp, hp, wp, pt, ph, pw, channels)
            .permute(0, 7, 1, 4, 2, 5, 3, 6)
            .reshape(
                batch,
                channels,
                tp * pt,
                hp * ph,
                wp * pw,
            )
        )

    def input_patchify_indices(self, video_shape: Sequence[int]) -> torch.Tensor:
        """Map input-patchify token positions to flat channel-first latent indices."""
        shape = self.validate_shape(video_shape)
        total = 1
        for dim in shape:
            total *= dim
        flat = torch.arange(total, dtype=torch.int64).reshape(shape)
        return self.patchify_input(flat)

    def patchify_output(self, x: torch.Tensor) -> torch.Tensor:
        """Patchify ``[B, C, T, H, W]`` with output feature order ``(C, pt, ph, pw)``.

        This is the inverse of :meth:`unpatchify_output` and matches the
        token feature order consumed by Diffusers ``Kandinsky6OutLayer.forward``.
        """
        if not isinstance(x, torch.Tensor):
            raise TypeError(f"video patchify expects a torch.Tensor, got {type(x)!r}")
        batch, channels, time, height, width = self.validate_shape(tuple(x.shape))
        pt, ph, pw = self.patch_size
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
            .reshape(batch, time_patches * height_patches * width_patches, self.patch_dim)
        )

    def unpatchify_output(
        self,
        tokens: torch.Tensor,
        video_shape: Sequence[int],
    ) -> torch.Tensor:
        """Unpatchify output tokens with feature order ``(C, pt, ph, pw)``.

        Returns channel-first ``[B, C, T, H, W]`` latents and matches Diffusers
        ``Kandinsky6OutLayer.forward`` patch ordering.
        """
        batch, channels, tp, hp, wp, pt, ph, pw = self._validate_tokens(tokens, video_shape)
        return (
            tokens.reshape(batch, tp, hp, wp, channels, pt, ph, pw)
            .permute(0, 4, 1, 5, 2, 6, 3, 7)
            .reshape(
                batch,
                channels,
                tp * pt,
                hp * ph,
                wp * pw,
            )
        )

    def output_unpatchify_indices(self, video_shape: Sequence[int]) -> torch.Tensor:
        """Map output-unpatchify token positions to flat channel-first latent indices."""
        shape = self.validate_shape(video_shape)
        total = 1
        for dim in shape:
            total *= dim
        flat = torch.arange(total, dtype=torch.int64).reshape(shape)
        return self.patchify_output(flat)


@dataclass(frozen=True)
class AudioLayoutSpec:
    """Channel and audio timing metadata for an audio latent layout profile."""

    channels: int
    sample_rate: int | None = None
    hop_size: int | None = None

    def __post_init__(self) -> None:
        _require_positive_int(self.channels, "channels")
        if self.sample_rate is not None:
            _require_positive_int(self.sample_rate, "sample_rate")
        if self.hop_size is not None:
            _require_positive_int(self.hop_size, "hop_size")

    def validate_channel_first_shape(self, shape: Sequence[int]) -> tuple[int, int, int]:
        """Validate a batched channel-major ``(B, C, L)`` audio latent shape."""
        batch, channel_dim, length = _validate_shape_dims(
            shape, rank=3, name="audio channel-first shape"
        )
        if channel_dim != self.channels:
            raise ValueError(
                f"audio channels must be {self.channels}, got {channel_dim} (shape {shape!r})"
            )
        return batch, channel_dim, length

    def validate_channel_last_shape(self, shape: Sequence[int]) -> tuple[int, int, int]:
        """Validate a batched channel-last ``(B, L, C)`` audio latent shape."""
        batch, length, channel_dim = _validate_shape_dims(
            shape, rank=3, name="audio channel-last shape"
        )
        if channel_dim != self.channels:
            raise ValueError(
                f"audio channels must be {self.channels}, got {channel_dim} (shape {shape!r})"
            )
        return batch, length, channel_dim

    def to_channel_last(self, x: torch.Tensor) -> torch.Tensor:
        if not isinstance(x, torch.Tensor):
            raise TypeError(f"audio layout conversion expects a torch.Tensor, got {type(x)!r}")
        self.validate_channel_first_shape(tuple(x.shape))
        return x.transpose(1, 2).contiguous()

    def to_channel_first(self, x: torch.Tensor) -> torch.Tensor:
        if not isinstance(x, torch.Tensor):
            raise TypeError(f"audio layout conversion expects a torch.Tensor, got {type(x)!r}")
        self.validate_channel_last_shape(tuple(x.shape))
        return x.transpose(1, 2).contiguous()

    def channel_last_indices(self, audio_shape: Sequence[int]) -> torch.Tensor:
        """Map ``[B, L, C]`` positions to flat ``[B, C, L]`` indices."""
        batch, channel_dim, length = self.validate_channel_first_shape(audio_shape)
        flat = torch.arange(batch * channel_dim * length, dtype=torch.int64).reshape(
            batch, channel_dim, length
        )
        return flat.transpose(1, 2).contiguous()

    def channel_first_indices(self, audio_shape: Sequence[int]) -> torch.Tensor:
        """Map ``[B, C, L]`` positions to flat ``[B, L, C]`` indices."""
        batch, length, channel_dim = self.validate_channel_last_shape(audio_shape)
        flat = torch.arange(batch * length * channel_dim, dtype=torch.int64).reshape(
            batch, length, channel_dim
        )
        return flat.transpose(1, 2).contiguous()


KANDINSKY_LITE_VIDEO_SPEC = VideoPatchSpec(channels=16, patch_size=(1, 2, 2))
KANDINSKY_LITE_VISUAL_INPUT_SPEC = VideoPatchSpec(channels=33, patch_size=(1, 2, 2))
KANDINSKY_LITE_VIDEO_SHAPE = (1, KANDINSKY_LITE_VIDEO_SPEC.channels, 31, 60, 108)
KANDINSKY_LITE_AUDIO_SPEC = AudioLayoutSpec(
    channels=40,
    sample_rate=44100,
    hop_size=1024,
)
KANDINSKY_LITE_AUDIO_SHAPE = (1, KANDINSKY_LITE_AUDIO_SPEC.channels, 218)
KANDINSKY_LITE_AUDIO_CHANNEL_LAST_SHAPE = (
    KANDINSKY_LITE_AUDIO_SHAPE[0],
    KANDINSKY_LITE_AUDIO_SHAPE[2],
    KANDINSKY_LITE_AUDIO_SHAPE[1],
)

# Reference aliases for the Lite geometry used by row 03 fixtures.
VIDEO_LATENT_SHAPE = KANDINSKY_LITE_VIDEO_SHAPE
VIDEO_LATENT_CHANNELS = KANDINSKY_LITE_VIDEO_SPEC.channels
VIDEO_PATCH_SIZE = KANDINSKY_LITE_VIDEO_SPEC.patch_size
VIDEO_PATCH_DIM = KANDINSKY_LITE_VIDEO_SPEC.patch_dim
AUDIO_SHAPE = KANDINSKY_LITE_AUDIO_SHAPE
AUDIO_LENGTH = KANDINSKY_LITE_AUDIO_SHAPE[2]
AUDIO_CHANNELS = KANDINSKY_LITE_AUDIO_SPEC.channels
AUDIO_SAMPLE_RATE = KANDINSKY_LITE_AUDIO_SPEC.sample_rate
AUDIO_HOP_SIZE = KANDINSKY_LITE_AUDIO_SPEC.hop_size


def _video_patch_tokens(shape: Sequence[int], spec: VideoPatchSpec) -> int:
    _, _, time, height, width = spec.validate_shape(shape)
    pt, ph, pw = spec.patch_size
    return (time // pt) * (height // ph) * (width // pw)


VIDEO_PATCH_TOKENS = _video_patch_tokens(KANDINSKY_LITE_VIDEO_SHAPE, KANDINSKY_LITE_VIDEO_SPEC)
