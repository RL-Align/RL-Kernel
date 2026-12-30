# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Kandinsky image tail and the video input of the transformer (RFC #1209 row 20).

Ported from ``Kandinsky6TI2VAPipeline`` and ``Kandinsky6Transformer3DModel.forward`` of Diffusers at
``ef7ba9b21e62e9d6febe970c1c2f59be0c8f3098``. The clean latents of a reference image follow the
noisy frames as one more frame, with mask 1, token type 1 and temporal position 0.

TI2AV: ``draw_initial_latents``, ``ImageTail.append``, ``visual_model_input(latents, tail)`` once
per step, which puts the clean tail back, and ``ImageTail.strip`` after the last step. T2AV: the
same without ``ImageTail``, and ``None`` for the token types and the positions.

The caller supplies the video VAE; Diffusers is not imported here. No function writes to its input,
unlike the pinned loop, so a record of the latents needs no copy. Inputs may have any memory layout.

Not checked: autocast, which changes the values of the VAE.

Not ported: several videos per prompt, a list of generators, runs without audio, and the resize and
crop of the image, for which the pinned pipeline has its ``video_processor``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, NamedTuple, Sequence

import torch
import torch.nn.functional as F
from torch import Tensor

from rl_engine.models.kandinsky.av_layout import _validate_shape_dims
from rl_engine.models.kandinsky.profiles import TRANSFORMER_PATCH_SIZE

_, _PATCH_HEIGHT, _PATCH_WIDTH = TRANSFORMER_PATCH_SIZE


class ImageTailError(ValueError):
    """Raised when an input of the image conditioning is malformed."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ImageTailError(message)


def _check_grid(height: int, width: int) -> None:
    _require(
        height % _PATCH_HEIGHT == 0 and width % _PATCH_WIDTH == 0,
        f"the latent height and width must be divisible by {_PATCH_HEIGHT} and {_PATCH_WIDTH}, "
        f"got {height} and {width}",
    )


def _check_floating(value: Any, rank: int, name: str) -> None:
    _require(
        isinstance(value, Tensor)
        and value.is_floating_point()
        and value.dim() == rank
        and value.numel() > 0,
        f"{name} must be a floating-point tensor with {rank} dimensions and at least one value",
    )


def _check_draw(generator: Any, device: str | torch.device, dtype: Any) -> None:
    _require(
        isinstance(generator, torch.Generator),
        f"generator must be one torch.Generator, got {type(generator).__name__}",
    )
    _require(
        generator.device.type in ("cpu", torch.device(device).type),
        f"a generator on {generator.device} cannot draw for {device}",
    )
    _require(
        isinstance(dtype, torch.dtype) and dtype.is_floating_point,
        f"dtype must be a floating-point torch.dtype, got {dtype!r}",
    )


@torch.no_grad()
def encode_reference_image(
    vae: Any,
    pixels: Tensor,
    *,
    generator: torch.Generator,
    device: str | torch.device,
    dtype: torch.dtype,
) -> Tensor:
    """Draw the clean latents ``[B, h, w, C]`` of ``pixels`` ``[B, 3, H, W]``.

    ``pixels`` are resized, cropped and normalized to [-1, 1]; pixels left in [0, 1] look like a
    bright image and are not seen. The VAE encodes, draws and scales in its own dtype, and only the
    result is cast to ``dtype``, so the precision of the VAE is part of the value. The posterior is
    the first draw of ``generator``; use :func:`draw_initial_latents` if the noise follows.
    """
    _check_draw(generator, device, dtype)
    _check_floating(pixels, 4, "pixels")
    _, colors, height, width = pixels.shape
    ratio = vae.config.spatial_compression_ratio
    _require(
        colors == 3 and height % (ratio * _PATCH_HEIGHT) == 0 == width % (ratio * _PATCH_WIDTH),
        f"pixels must have shape [B, 3, H, W] with H and W divisible by {ratio * _PATCH_HEIGHT} "
        f"and {ratio * _PATCH_WIDTH}, got {list(pixels.shape)}",
    )
    # NaN fails this too.
    _require(bool((pixels.abs() <= 1).all()), "pixels must be finite and lie in [-1, 1]")
    posterior = vae.encode(pixels.to(device=device, dtype=vae.dtype).unsqueeze(2)).latent_dist
    _require(posterior.mean.shape[2] == 1, "the VAE must give one latent frame")
    latents = posterior.sample(generator) * vae.config.scaling_factor
    return latents[:, :, 0].permute(0, 2, 3, 1).to(dtype)


class InitialLatents(NamedTuple):
    """The draws of one rollout. ``noise_rng_state`` is the state between posterior and noise."""

    video: Tensor
    audio: Tensor
    clean: Tensor | None
    noise_rng_state: Tensor


def draw_initial_latents(
    video_shape: Sequence[int],
    audio_shape: Sequence[int],
    *,
    generator: torch.Generator,
    device: str | torch.device,
    dtype: torch.dtype,
    vae: Any = None,
    pixels: Tensor | None = None,
) -> InitialLatents:
    """Draw the image posterior, then the video noise, then the audio noise from one generator.

    ``video_shape`` is ``[B, T, h, w, C]`` without the tail, ``audio_shape`` ``[B, L, C]``. T2AV has
    neither ``vae`` nor ``pixels``. For Lite, ``audio_shape`` is
    ``KANDINSKY_LITE_AUDIO_CHANNEL_LAST_SHAPE``; the channel-first ``KANDINSKY_LITE_AUDIO_SHAPE`` is
    not seen here and gives other noise. Another order gives latents that look right, so this
    function owns it. All checks run before the first draw, so a call that they reject leaves the
    generator as it was. Whether it was fresh is for the caller to check: row 24 compares
    ``noise_rng_state``.

    ``generator`` is on the CPU, for any ``device``, or on ``device`` itself. The two give different
    noise. A generator on another GPU than ``device`` is not supported and not seen: only the device
    types are compared.
    """
    batch, _, height, width, channels = _validate_shape_dims(
        video_shape, rank=5, name="video_shape"
    )
    audio_batch, _, _ = _validate_shape_dims(audio_shape, rank=3, name="audio_shape")
    _require(audio_batch == batch, "video_shape and audio_shape must have the same batch size")
    _check_grid(height, width)
    _check_draw(generator, device, dtype)
    _require((vae is None) == (pixels is None), "vae and pixels must be given together")
    clean = None
    if pixels is not None:
        ratio = vae.config.spatial_compression_ratio
        _require(
            getattr(pixels, "shape", None) == (batch, 3, height * ratio, width * ratio)
            and channels == vae.config.latent_channels,
            f"video_shape {list(video_shape)} needs a VAE with {channels} latent channels and "
            f"pixels {[batch, 3, height * ratio, width * ratio]}",
        )
        clean = encode_reference_image(vae, pixels, generator=generator, device=device, dtype=dtype)
    noise_rng_state = generator.get_state()

    def noise(shape: Sequence[int]) -> Tensor:
        # A CPU generator draws on the CPU for every device, as in the pinned pipeline.
        source = generator.device
        return torch.randn(tuple(shape), generator=generator, device=source, dtype=dtype).to(device)

    video = noise(video_shape)
    audio = noise(audio_shape)
    return InitialLatents(video, audio, clean, noise_rng_state)


@dataclass(frozen=True, eq=False)
class ImageTail:
    """The clean latents ``[B, h, w, C]`` that follow ``num_frames`` noisy latent frames.

    It keeps its own copy of ``clean``. Tails of two samples in the wrong order, or the tail of
    another image, are not seen here: row 24 compares the first model input.
    """

    clean: Tensor
    num_frames: int

    def __post_init__(self) -> None:
        _check_floating(self.clean, 4, "clean")
        _check_grid(*self.clean.shape[1:3])
        _require(bool(self.clean.isfinite().all()), "clean must be finite")
        _require(self.num_frames > 0, f"num_frames must be positive, got {self.num_frames}")
        object.__setattr__(self, "clean", self.clean.detach().clone())

    def _check_video(self, video: Any, frames: int, name: str) -> None:
        batch, height, width, channels = self.clean.shape
        expected = (batch, frames, height, width, channels)
        _require(
            video.shape == expected,
            f"{name} must have shape {list(expected)}, got {list(video.shape)}",
        )
        _require(
            video.dtype == self.clean.dtype and video.device == self.clean.device,
            f"{name} must have the dtype and device of the clean latents, {self.clean.dtype} and "
            f"{self.clean.device}, got {video.dtype} and {video.device}",
        )

    @property
    def token_type_ids(self) -> Tensor:
        """``[B, T + 1]``: 0 for the frames and 1 for the tail."""
        shape = (self.clean.shape[0], self.num_frames + 1)
        ids = torch.zeros(shape, dtype=torch.long, device=self.clean.device)
        ids[:, -1] = 1
        return ids

    @property
    def positions(self) -> tuple[Tensor, Tensor, Tensor]:
        """The ``(t, h, w)`` patch positions; the tail reuses temporal position 0."""
        _, height, width, _ = self.clean.shape
        frames, rows, columns = (
            torch.arange(size, device=self.clean.device)
            for size in (self.num_frames, height // _PATCH_HEIGHT, width // _PATCH_WIDTH)
        )
        return torch.cat([frames, torch.zeros_like(frames[:1])]), rows, columns

    def append(self, video: Tensor) -> Tensor:
        """``[B, T, h, w, C]`` without a tail to ``[B, T + 1, h, w, C]`` with the clean one."""
        self._check_video(video, self.num_frames, "video without the tail")
        return torch.cat([video, self.clean[:, None]], dim=1)

    def strip(self, latents: Tensor) -> Tensor:
        """Drop the tail after the last step.

        The result is a view, as in the pinned pipeline: it shares memory with ``latents``, so
        writing to one changes the other. Clone it before writing to either one.
        """
        self._check_video(latents, self.num_frames + 1, "latents with the tail")
        return latents[:, :-1]


def visual_model_input(latents: Tensor, tail: ImageTail | None = None) -> tuple[Tensor, Tensor]:
    """The latents with a clean tail, and the transformer input ``[B, T, h, w, 2C + 1]``.

    The input holds the latents, zeros and the mask. The zeros are the pinned condition channels,
    which stay unused with an image too. Give the scheduler the returned latents. Call this once per
    step, for both guidance passes. Without ``tail`` the call is T2AV and gives ``latents`` itself:
    latents that do have a tail are then accepted as one more frame, and with ``tail`` the last
    frame is replaced also if it was never a tail. Row 24 compares the first model input.
    """
    if tail is None:
        _check_floating(latents, 5, "latents")
        _check_grid(*latents.shape[2:4])
    else:
        latents = tail.append(tail.strip(latents))
    mask = torch.zeros((*latents.shape[:-1], 1), dtype=latents.dtype, device=latents.device)
    if tail is not None:
        mask[:, -1] = 1
    return latents, torch.cat([latents, torch.zeros_like(latents), mask], dim=-1)


def add_token_types(patch_tokens: Tensor, token_type_ids: Tensor, weight: Tensor) -> Tensor:
    """Add the type embedding of each frame to its patch tokens; TI2AV only.

    ``patch_tokens`` ``[B, N, D]`` is the output of the patch projection of row 10, in the order
    time, height, width; tokens in another order are not seen here. ``token_type_ids`` is ``[B, T]``
    and ``weight`` ``[types, D]``, in the dtype of the tokens. The released weights are tiny next to
    the tokens: on the frames alone, leaving them out meets the BF16 tier. Compare the bits or the
    ids.
    """
    _check_floating(patch_tokens, 3, "patch_tokens")
    _check_floating(weight, 2, "weight")
    _require(
        isinstance(token_type_ids, Tensor)
        and token_type_ids.dtype == torch.long
        and token_type_ids.dim() == 2
        and token_type_ids.shape[1] > 0,
        "token_type_ids must be an int64 tensor [B, T] with at least one frame",
    )
    batch, count, width = patch_tokens.shape
    frames = token_type_ids.shape[1]
    _require(
        token_type_ids.shape[0] == batch and count % frames == 0,
        f"{count} tokens of {batch} samples do not fit token_type_ids "
        f"{list(token_type_ids.shape)}",
    )
    _require(
        weight.shape[1] == width and weight.dtype == patch_tokens.dtype,
        f"weight must have width {width} and dtype {patch_tokens.dtype}, got {weight.shape[1]} "
        f"and {weight.dtype}",
    )
    _require(
        bool(((token_type_ids >= 0) & (token_type_ids < weight.shape[0])).all()),
        f"token_type_ids must lie in [0, {weight.shape[0]})",
    )
    types = F.embedding(token_type_ids, weight)
    return (patch_tokens.unflatten(1, (frames, -1)) + types[:, :, None]).flatten(1, 2)


__all__ = [
    "ImageTail",
    "ImageTailError",
    "InitialLatents",
    "add_token_types",
    "draw_initial_latents",
    "encode_reference_image",
    "visual_model_input",
]
