# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Standalone flow-matching velocity training objective for MAGI-2 Preview.

Implements RFC #1114 row 49 (``velocity_objective``):
- Video and audio share one scalar ``sigma`` in ``[0, 1]``.
- The noised latent is ``(1 - sigma) * clean + sigma * noise`` and the target
  velocity is ``noise - clean`` (matching the sign convention expected by the
  released MAGI-2 Preview Flow UniPC sampler).
- The loss is ``mean_video((pred_v - target_v)^2) + mean_audio((pred_a - target_a)^2)``
  computed in FP32 with each stream averaged independently over its own latent
  elements and weight ``1.0``.
- Conditional branch only: CFG, text dropout, non-unit stream weights, and
  unconditional training paths fail closed.
- The conditioning timestep is ``int(num_train_timesteps * sigma)`` truncated
  toward zero, matching ``build_flow_unipc_schedule`` in ``flow_unipc.py``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor

from rl_engine.models.magi2.flow_unipc import DEFAULT_NUM_TRAIN_TIMESTEPS

OBJECTIVE_ID = "magi2-preview-velocity-v1"


class VelocityObjectiveError(ValueError):
    """Raised when MAGI-2 velocity objective inputs or config violate contract."""


@dataclass(frozen=True)
class VelocityObjectiveConfig:
    """Contract configuration for the MAGI-2 Preview velocity objective."""

    num_train_timesteps: int = DEFAULT_NUM_TRAIN_TIMESTEPS
    video_loss_weight: float = 1.0
    audio_loss_weight: float = 1.0
    conditional_only: bool = True
    cfg_enabled: bool = False
    text_dropout_prob: float = 0.0

    def __post_init__(self) -> None:
        if (
            isinstance(self.num_train_timesteps, bool)
            or not isinstance(self.num_train_timesteps, int)
            or self.num_train_timesteps < 2
        ):
            raise VelocityObjectiveError("num_train_timesteps must be an integer >= 2")
        if (
            isinstance(self.video_loss_weight, bool)
            or not isinstance(self.video_loss_weight, (int, float))
            or float(self.video_loss_weight) != 1.0
        ):
            raise VelocityObjectiveError(
                "video_loss_weight must be 1.0 per RFC #1114 row 49, "
                f"got {self.video_loss_weight!r}"
            )
        if (
            isinstance(self.audio_loss_weight, bool)
            or not isinstance(self.audio_loss_weight, (int, float))
            or float(self.audio_loss_weight) != 1.0
        ):
            raise VelocityObjectiveError(
                "audio_loss_weight must be 1.0 per RFC #1114 row 49, "
                f"got {self.audio_loss_weight!r}"
            )
        if not isinstance(self.conditional_only, bool) or not self.conditional_only:
            raise VelocityObjectiveError("conditional_only must be True (no CFG branch)")
        if not isinstance(self.cfg_enabled, bool) or self.cfg_enabled:
            raise VelocityObjectiveError("cfg_enabled must be False (conditional branch only)")
        if (
            isinstance(self.text_dropout_prob, bool)
            or not isinstance(self.text_dropout_prob, (int, float))
            or float(self.text_dropout_prob) != 0.0
        ):
            raise VelocityObjectiveError(
                f"text_dropout_prob must be 0.0 (no text dropout), got {self.text_dropout_prob!r}"
            )
        object.__setattr__(self, "video_loss_weight", 1.0)
        object.__setattr__(self, "audio_loss_weight", 1.0)
        object.__setattr__(self, "text_dropout_prob", 0.0)


@dataclass(frozen=True)
class VelocityBatch:
    """Prepared conditional flow-matching inputs and targets sharing one sigma."""

    sigma: float
    timestep: Tensor
    noised_video: Tensor
    noised_audio: Tensor
    target_video: Tensor
    target_audio: Tensor


@dataclass(frozen=True)
class VelocityLossResult:
    """Per-stream and total FP32 velocity MSE losses."""

    total_loss: Tensor
    video_loss: Tensor
    audio_loss: Tensor
    video_numel: int
    audio_numel: int


def _validate_sigma(sigma: float | int) -> float:
    if isinstance(sigma, bool) or not isinstance(sigma, (int, float)):
        raise VelocityObjectiveError(f"sigma must be a finite float in [0, 1], got {sigma!r}")
    value = float(sigma)
    if not math.isfinite(value) or value < 0.0 or value > 1.0:
        raise VelocityObjectiveError(f"sigma must be a finite float in [0, 1], got {sigma!r}")
    return value


def _validate_floating_tensor(tensor: Tensor, name: str) -> None:
    if not isinstance(tensor, Tensor):
        raise VelocityObjectiveError(f"{name} must be a torch.Tensor")
    if not tensor.is_floating_point():
        raise VelocityObjectiveError(f"{name} must have a floating dtype, got {tensor.dtype}")
    if tensor.numel() == 0:
        raise VelocityObjectiveError(f"{name} must be non-empty")
    if not bool(torch.isfinite(tensor.detach()).all().item()):
        raise VelocityObjectiveError(f"{name} contains non-finite values")


def _validate_pair(first: Tensor, second: Tensor, first_name: str, second_name: str) -> None:
    _validate_floating_tensor(first, first_name)
    _validate_floating_tensor(second, second_name)
    if first.shape != second.shape:
        raise VelocityObjectiveError(
            f"{first_name} and {second_name} shapes must match: "
            f"{tuple(first.shape)} vs {tuple(second.shape)}"
        )
    if first.device != second.device:
        raise VelocityObjectiveError(
            f"{first_name} and {second_name} must be on the same device: "
            f"{first.device} vs {second.device}"
        )


def sigma_to_timestep(
    sigma: float | int,
    *,
    num_train_timesteps: int = DEFAULT_NUM_TRAIN_TIMESTEPS,
) -> int:
    """Convert shared ``sigma`` to the truncated INT64 timestep expected by the model."""
    if (
        isinstance(num_train_timesteps, bool)
        or not isinstance(num_train_timesteps, int)
        or num_train_timesteps < 2
    ):
        raise VelocityObjectiveError("num_train_timesteps must be an integer >= 2")
    s = _validate_sigma(sigma)
    return int(s * num_train_timesteps)


def add_flow_noise(clean: Tensor, noise: Tensor, sigma: float | int) -> Tensor:
    """Compute FP32 noised latent ``(1 - sigma) * clean + sigma * noise``."""
    s = _validate_sigma(sigma)
    _validate_pair(clean, noise, "clean", "noise")
    return (1.0 - s) * clean.to(torch.float32) + s * noise.to(torch.float32)


def velocity_target(clean: Tensor, noise: Tensor) -> Tensor:
    """Compute FP32 velocity target ``noise - clean`` matching the released sampler."""
    _validate_pair(clean, noise, "clean", "noise")
    return noise.to(torch.float32) - clean.to(torch.float32)


def prepare_velocity_batch(
    clean_video: Tensor,
    noise_video: Tensor,
    clean_audio: Tensor,
    noise_audio: Tensor,
    sigma: float | int,
    *,
    config: VelocityObjectiveConfig | None = None,
) -> VelocityBatch:
    """Build shared-sigma noised latents, targets, and conditioning timestep in FP32."""
    cfg = VelocityObjectiveConfig() if config is None else config
    s = _validate_sigma(sigma)
    _validate_pair(clean_video, noise_video, "clean_video", "noise_video")
    _validate_pair(clean_audio, noise_audio, "clean_audio", "noise_audio")
    if clean_video.device != clean_audio.device:
        raise VelocityObjectiveError(
            "video and audio latents must be on the same device: "
            f"{clean_video.device} vs {clean_audio.device}"
        )
    ts_value = sigma_to_timestep(s, num_train_timesteps=cfg.num_train_timesteps)
    timestep = torch.tensor(ts_value, dtype=torch.int64, device=clean_video.device)
    return VelocityBatch(
        sigma=s,
        timestep=timestep,
        noised_video=add_flow_noise(clean_video, noise_video, s),
        noised_audio=add_flow_noise(clean_audio, noise_audio, s),
        target_video=velocity_target(clean_video, noise_video),
        target_audio=velocity_target(clean_audio, noise_audio),
    )


def compute_velocity_loss(
    pred_video: Tensor,
    pred_audio: Tensor,
    target_video: Tensor,
    target_audio: Tensor,
    *,
    config: VelocityObjectiveConfig | None = None,
) -> VelocityLossResult:
    """Compute ``MSE(pred_v, target_v) + MSE(pred_a, target_a)`` independently in FP32."""
    cfg = VelocityObjectiveConfig() if config is None else config
    _validate_pair(pred_video, target_video, "pred_video", "target_video")
    _validate_pair(pred_audio, target_audio, "pred_audio", "target_audio")
    if pred_video.device != pred_audio.device:
        raise VelocityObjectiveError(
            "video and audio predictions must be on the same device: "
            f"{pred_video.device} vs {pred_audio.device}"
        )
    diff_v = pred_video.to(torch.float32) - target_video.to(torch.float32)
    diff_a = pred_audio.to(torch.float32) - target_audio.to(torch.float32)
    video_loss = diff_v.square().mean() * cfg.video_loss_weight
    audio_loss = diff_a.square().mean() * cfg.audio_loss_weight
    total_loss = video_loss + audio_loss
    return VelocityLossResult(
        total_loss=total_loss,
        video_loss=video_loss,
        audio_loss=audio_loss,
        video_numel=pred_video.numel(),
        audio_numel=pred_audio.numel(),
    )
