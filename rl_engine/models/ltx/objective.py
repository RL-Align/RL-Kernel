# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""LTX-2.5 joint training objective of video and audio on a sealed batch (RFC #1208 row 25).

Reference: Lightricks/LTX-2 at c3a7efb18256cba2d76cc32f5b47811d7c9ad642 (Apache-2.0 code), in
ltx-trainer: ``ShiftedLogitNormalTimestepSampler`` and ``FlexibleStrategy`` with the settings of
the released ``t2v_lora.yaml``, where both streams are generated and share one sigma.
The tensor operations keep the reference's order and cast points, because both change bits.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import torch

from rl_engine.models.ltx.layout import pack_audio, pack_video
from rl_engine.models.ltx.schedule import token_shift

# The 0.5th and the 99.9th percentile of a standard normal. The sampler stretches them to 0 and 1.
NORMAL_PERCENTILES = (-2.5758, 3.0902)
SIGMA_EPSILON = 1e-3
UNIFORM_PROB = 0.1


class ObjectiveError(ValueError):
    """Raised when a sealed batch or a prediction does not fit the LTX-2.5 objective."""


def _require_format(
    tensor: torch.Tensor, shape: Sequence[int], dtype: torch.dtype, name: str
) -> None:
    # A broadcast or a promoted dtype would still compute, but on different values.
    if tensor.shape != shape or tensor.dtype != dtype:
        raise ObjectiveError(
            f"{name} must be {dtype} {tuple(shape)}, got {tensor.dtype} {tuple(tensor.shape)}"
        )


def training_sigma(
    normal: torch.Tensor, uniform: torch.Tensor, branch: torch.Tensor, num_tokens: int
) -> torch.Tensor:
    """Turn the sampler's three FP32 draws ``[B]``, in its order, into sigma ``[B]``.

    A sample whose ``branch`` is at most 0.1 takes ``uniform``, scaled to [0.001, 1), instead of the
    logit-normal value. The shift follows the token count of the video, also for the audio, which
    gets the same sigma.
    """
    shift = token_shift(num_tokens)
    low, high = (
        torch.sigmoid(torch.tensor(shift + p, device=normal.device)) for p in NORMAL_PERCENTILES
    )
    stretched = (torch.sigmoid(normal + shift) - low) / (high - low)
    stretched = torch.where(stretched >= SIGMA_EPSILON, stretched, 2 * SIGMA_EPSILON - stretched)
    uniform = (1 - SIGMA_EPSILON) * uniform + SIGMA_EPSILON
    return torch.where(branch > UNIFORM_PROB, stretched.clamp(0, 1), uniform)


@dataclass(frozen=True)
class SealedStream:
    """One stream of a sealed batch: ``B`` samples with ``T`` packed tokens each."""

    latent: torch.Tensor  # [B, 128, F, H, W] BF16 video or [B, 8, T, 16] FP32 audio
    noise: torch.Tensor  # [B, T, 128], in the dtype of the latent, to which the target is rounded
    denoise_mask: torch.Tensor  # [B, T, 1], FP32: 1 is noised and scored, 0 stays clean
    text_features: torch.Tensor  # [B, L, D], before the connectors

    def __post_init__(self) -> None:
        clean = self.clean_latent
        _require_format(self.noise, clean.shape, clean.dtype, "noise")
        _require_format(self.denoise_mask, (*clean.shape[:2], 1), torch.float32, "denoise_mask")

    @property
    def clean_latent(self) -> torch.Tensor:
        """The latent packed to ``[B, T, 128]``."""
        return pack_video(self.latent) if self.latent.ndim == 5 else pack_audio(self.latent)


@dataclass(frozen=True)
class SealedBatch:
    """The inputs of one training step, which the pinned trainer and a native run share.

    Latents, text and ``fps`` are what the trainer's dataset returns. Sigma and noise are what the
    trainer would draw, in the order sigma, video noise, audio noise. Every tensor holds the same
    ``B`` samples in the same order, and a sharded run gives each rank one of them. The rest of a
    model call follows from the batch: positions from the latent shape and ``fps``, the keyframes
    mask from the first latent frame.
    """

    video: SealedStream
    audio: SealedStream
    text_mask: torch.Tensor  # [B, L]
    sigma: torch.Tensor  # [B], FP32, shared by both streams
    fps: float

    def __post_init__(self) -> None:
        for stream in (self.video, self.audio):
            _require_format(self.sigma, stream.latent.shape[:1], torch.float32, "sigma")


def noised_latent(stream: SealedStream, sigma: torch.Tensor) -> torch.Tensor:
    """Return the packed FP32 model input. A token's timestep is its mask value times sigma."""
    sigma, clean, mask = sigma.view(-1, 1, 1), stream.clean_latent, stream.denoise_mask
    noised = (1 - sigma) * clean + sigma * stream.noise
    return (1 - mask) * clean + mask * noised


def stream_loss(stream: SealedStream, prediction: torch.Tensor) -> torch.Tensor:
    """Return each sample's mean squared error ``[B]`` over its denoised tokens, 0 without any.

    ``prediction`` has to be FP32. The transformer returns BF16, and Accelerate upcasts that before
    the reference scores it.
    """
    clean, mask = stream.clean_latent, stream.denoise_mask
    _require_format(prediction, clean.shape, torch.float32, "prediction")
    squared_error = (prediction - (stream.noise - clean)).pow(2)
    return (squared_error * mask).mean(dim=(1, 2)) / mask.mean(dim=(1, 2)).clamp(min=1e-8)


def joint_loss(
    batch: SealedBatch, video_prediction: torch.Tensor, audio_prediction: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return the video loss ``[B]``, the audio loss ``[B]`` and the scalar to differentiate.

    The scalar is the mean over the samples of the sum of both losses. Every sample has the same
    weight, however many of its tokens are denoised.
    """
    video = stream_loss(batch.video, video_prediction)
    audio = stream_loss(batch.audio, audio_prediction)
    return video, audio, (video + audio).mean()
