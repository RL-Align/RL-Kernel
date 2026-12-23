# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Dual-CFG Flow UniPC sampler step binding for MAGI-2 Preview (RFC #1114 row 09).

Binds the released CFG scales (video 5.0, audio 7.0) and two independent
:class:`FlowUniPCStateMachine` instances to one sampler step, matching SandAI's
pinned ``Magi2PreviewSampler.cfg_velocity`` / ``step`` path
(revision ``073c84f2102ec3c9287623113a103c14402770ad``).

Only the default CFG path is modeled; optional official transforms (CFG trick,
dynamic CFG, skimmed-CFG linear, CFG rescale) are rejected at construction.
Only FP32 predictions and latents are accepted (the released model outputs FP32
predictions and the official pipeline uses FP32 latents). Inputs and both guided
velocities are validated before either modality advances, so a rejected step
leaves both states untouched. Guided velocities match the official sampler
bit-for-bit; trajectory values follow row 08 and may differ by ~1 ULP.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch
from torch import Tensor

from .flow_unipc import FlowUniPCConfig, FlowUniPCState, FlowUniPCStateMachine, FlowUniPCStepResult

DEFAULT_VIDEO_CFG_SCALE = 5.0
DEFAULT_AUDIO_CFG_SCALE = 7.0

_LatentMeta = tuple[tuple[int, ...], torch.dtype, torch.device]


def _validate_guidance_scale(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite non-negative number, got {value!r}")
    scale = float(value)
    if not math.isfinite(scale) or scale < 0.0:
        raise ValueError(f"{name} must be a finite non-negative number, got {value!r}")
    return scale


def _validate_float_tensor(tensor: object, name: str) -> Tensor:
    if not isinstance(tensor, Tensor):
        raise TypeError(f"{name} must be a torch.Tensor, got {type(tensor).__name__}")
    if not tensor.is_floating_point():
        raise TypeError(f"{name} must be a floating-point tensor, got dtype={tensor.dtype}")
    if tensor.numel() == 0:
        raise ValueError(f"{name} must be non-empty")
    if not torch.isfinite(tensor).all():
        raise ValueError(f"{name} contains non-finite values")
    return tensor


def _require_fp32(tensor: Tensor, name: str) -> None:
    if tensor.dtype != torch.float32:
        raise ValueError(f"{name} must be float32 (the released MAGI-2 path), got {tensor.dtype}")


def _latent_meta(tensor: Tensor) -> _LatentMeta:
    return (tuple(tensor.shape), tensor.dtype, tensor.device)


@dataclass(frozen=True)
class DualCFGUniPCConfig:
    """Configuration for the dual-modality MAGI-2 Preview CFG + UniPC binding."""

    video_cfg_scale: float = DEFAULT_VIDEO_CFG_SCALE
    audio_cfg_scale: float = DEFAULT_AUDIO_CFG_SCALE
    scheduler: FlowUniPCConfig = field(default_factory=FlowUniPCConfig)

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "video_cfg_scale",
            _validate_guidance_scale(self.video_cfg_scale, "video_cfg_scale"),
        )
        object.__setattr__(
            self,
            "audio_cfg_scale",
            _validate_guidance_scale(self.audio_cfg_scale, "audio_cfg_scale"),
        )
        if not isinstance(self.scheduler, FlowUniPCConfig):
            raise ValueError(
                f"scheduler must be a FlowUniPCConfig, got {type(self.scheduler).__name__}"
            )


@dataclass(frozen=True)
class DualCFGUniPCState:
    """Immutable paired snapshot of the video and audio UniPC state machines."""

    video: FlowUniPCState
    audio: FlowUniPCState

    def __post_init__(self) -> None:
        if not isinstance(self.video, FlowUniPCState):
            raise TypeError(f"video state must be FlowUniPCState, got {type(self.video).__name__}")
        if not isinstance(self.audio, FlowUniPCState):
            raise TypeError(f"audio state must be FlowUniPCState, got {type(self.audio).__name__}")
        if self.video.step_index != self.audio.step_index:
            raise ValueError(
                f"video/audio step_index mismatch: video={self.video.step_index}, "
                f"audio={self.audio.step_index}"
            )


@dataclass(frozen=True)
class DualCFGStepResult:
    """Structured output of one dual-modality CFG + Flow UniPC step."""

    video_guided_velocity: Tensor
    audio_guided_velocity: Tensor
    video_step: FlowUniPCStepResult
    audio_step: FlowUniPCStepResult
    next_video_latent: Tensor
    next_audio_latent: Tensor
    step_index: int
    timestep: int
    is_terminal: bool


def apply_cfg_velocity(cond: Tensor, uncond: Tensor, guidance_scale: float) -> Tensor:
    """Compute ``uncond + scale * (cond - uncond)`` in the pinned operand order."""
    scale = _validate_guidance_scale(guidance_scale, "guidance_scale")
    _validate_float_tensor(cond, "cond")
    _validate_float_tensor(uncond, "uncond")
    _require_fp32(cond, "cond")
    _require_fp32(uncond, "uncond")
    if cond.shape != uncond.shape:
        raise ValueError(
            f"cond shape {tuple(cond.shape)} does not match uncond shape {tuple(uncond.shape)}"
        )
    if cond.dtype != uncond.dtype:
        raise ValueError(f"cond dtype {cond.dtype} does not match uncond dtype {uncond.dtype}")
    if cond.device != uncond.device:
        raise ValueError(f"cond device {cond.device} does not match uncond device {uncond.device}")
    # Match SandAI's video scale type from precalculate_cfg: a 1-element FP32 tensor.
    scale_tensor = torch.tensor([scale], device=cond.device, dtype=torch.float32)
    velocity = uncond + scale_tensor * (cond - uncond)
    if not torch.isfinite(velocity).all():
        raise ValueError("guided velocity contains non-finite values")
    return velocity


class DualCFGUniPCSampler:
    """Dual-modality MAGI-2 Preview CFG + Flow UniPC sampler step binding."""

    def __init__(self, config: DualCFGUniPCConfig | None = None) -> None:
        if config is None:
            config = DualCFGUniPCConfig()
        if not isinstance(config, DualCFGUniPCConfig):
            raise TypeError(f"config must be a DualCFGUniPCConfig, got {type(config).__name__}")
        self.config = config
        self._video = FlowUniPCStateMachine(config.scheduler)
        self._audio = FlowUniPCStateMachine(config.scheduler)
        self._video_meta: _LatentMeta | None = None
        self._audio_meta: _LatentMeta | None = None

    @property
    def step_index(self) -> int:
        return self._video.step_index

    @property
    def num_inference_steps(self) -> int:
        return self._video.num_inference_steps

    @property
    def is_finished(self) -> bool:
        return self._video.is_finished

    @property
    def sigmas(self) -> Tensor:
        return self._video.sigmas

    @property
    def timesteps(self) -> Tensor:
        return self._video.timesteps

    def reset(self) -> None:
        """Reset both modality state machines to their initial pre-step state."""
        self._video.reset()
        self._audio.reset()
        self._video_meta = None
        self._audio_meta = None

    def snapshot(self) -> DualCFGUniPCState:
        """Return an immutable deep copy of both modality state machines."""
        return DualCFGUniPCState(video=self._video.snapshot(), audio=self._audio.snapshot())

    def load_state(self, state: DualCFGUniPCState) -> None:
        """Atomically restore both modality state machines from a paired snapshot."""
        if not isinstance(state, DualCFGUniPCState):
            raise TypeError(f"expected DualCFGUniPCState, got {type(state).__name__}")
        current_video = self._video.snapshot()
        current_audio = self._audio.snapshot()
        try:
            self._video.load_state(state.video)
            self._audio.load_state(state.audio)
        except Exception:
            self._video.load_state(current_video)
            self._audio.load_state(current_audio)
            raise
        self._video_meta = (
            _latent_meta(state.video.last_sample) if state.video.last_sample is not None else None
        )
        self._audio_meta = (
            _latent_meta(state.audio.last_sample) if state.audio.last_sample is not None else None
        )

    @staticmethod
    def _validate_latent_step(
        latent: Tensor,
        velocity: Tensor,
        meta: _LatentMeta | None,
        modality: str,
    ) -> None:
        _validate_float_tensor(latent, f"{modality}_latent")
        _require_fp32(latent, f"{modality}_latent")
        if latent.shape != velocity.shape:
            raise ValueError(
                f"{modality}_latent shape {tuple(latent.shape)} does not match "
                f"{modality} prediction shape {tuple(velocity.shape)}"
            )
        if latent.device != velocity.device:
            raise ValueError(
                f"{modality}_latent device {latent.device} does not match "
                f"{modality} prediction device {velocity.device}"
            )
        current = _latent_meta(latent)
        if meta is not None and current != meta:
            raise ValueError(
                f"{modality}_latent shape/dtype/device changed from {meta!r} to {current!r}"
            )

    def step(
        self,
        *,
        video_cond: Tensor,
        video_uncond: Tensor,
        audio_cond: Tensor,
        audio_uncond: Tensor,
        video_latent: Tensor,
        audio_latent: Tensor,
        timestep: int | Tensor | None = None,
    ) -> DualCFGStepResult:
        """Advance both modalities by one denoising step after validating all inputs."""
        if self.is_finished:
            raise RuntimeError(
                f"DualCFGUniPCSampler already completed all {self.num_inference_steps} steps; "
                "call reset() before starting a new trajectory"
            )
        step_idx = self.step_index
        expected_t = int(self.timesteps[step_idx].item())
        if timestep is not None:
            actual_t = int(timestep.item()) if isinstance(timestep, Tensor) else int(timestep)
            if actual_t != expected_t:
                raise ValueError(
                    f"timestep mismatch at step_index={step_idx}: "
                    f"expected {expected_t}, got {actual_t}"
                )

        video_velocity = apply_cfg_velocity(video_cond, video_uncond, self.config.video_cfg_scale)
        audio_velocity = apply_cfg_velocity(audio_cond, audio_uncond, self.config.audio_cfg_scale)
        self._validate_latent_step(video_latent, video_velocity, self._video_meta, "video")
        self._validate_latent_step(audio_latent, audio_velocity, self._audio_meta, "audio")

        video_result = self._video.step(video_velocity, video_latent)
        audio_result = self._audio.step(audio_velocity, audio_latent)

        if self._video_meta is None:
            self._video_meta = _latent_meta(video_latent)
        if self._audio_meta is None:
            self._audio_meta = _latent_meta(audio_latent)

        return DualCFGStepResult(
            video_guided_velocity=video_velocity,
            audio_guided_velocity=audio_velocity,
            video_step=video_result,
            audio_step=audio_result,
            next_video_latent=video_result.prev_sample,
            next_audio_latent=audio_result.prev_sample,
            step_index=step_idx,
            timestep=expected_t,
            is_terminal=video_result.is_terminal,
        )


__all__ = [
    "DEFAULT_AUDIO_CFG_SCALE",
    "DEFAULT_VIDEO_CFG_SCALE",
    "DualCFGStepResult",
    "DualCFGUniPCConfig",
    "DualCFGUniPCSampler",
    "DualCFGUniPCState",
    "apply_cfg_velocity",
]
