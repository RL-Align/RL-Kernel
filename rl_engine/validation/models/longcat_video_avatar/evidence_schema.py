# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Versioned AI2V evidence. Tensor payloads stay outside the JSON manifest."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass

import torch

from rl_engine.models.longcat_video_avatar.schedule_phase_plan import PHASES
from rl_engine.validation.cross_config._execution import canonical_fingerprint
from rl_engine.validation.cross_config._json import strict_json_loads
from rl_engine.validation.cross_config.schema import SerializableModel

SCHEMA = "longcat-video-avatar-1.6.ai2v.v1"
INPUTS = (
    "initial_rng_state",
    "initial_latents",
    "image_mask",
    "prompt_embeds",
    "prompt_attention_mask",
    "speech_features",
    "audio_windows",
    "sigmas",
)


@dataclass(frozen=True)
class CaptureProfile(SerializableModel):
    """The checkpoint digest binds the component manifest, including both adapters."""

    checkpoint_sha256: str
    code_revision: str
    device: str
    driver: str
    torch_version: str
    dtype: str
    attention_route: str
    deterministic: bool
    tf32: bool
    scheduler_sha256: str

    def __post_init__(self) -> None:
        _check_digest(self.checkpoint_sha256)
        _check_digest(self.scheduler_sha256)
        runtime = self.device, self.driver, self.torch_version, self.dtype, self.attention_route
        if not all(isinstance(s, str) and s.strip() for s in (self.code_revision, *runtime)):
            raise ValueError("incomplete capture profile")
        if type(self.deterministic) is not bool or type(self.tf32) is not bool:
            raise ValueError("profile flags must be boolean")

    @property
    def identity(self) -> str:
        return canonical_fingerprint(self.to_dict())


def _check_digest(value: str) -> None:
    if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value):
        raise ValueError("expected a SHA-256 digest")


@dataclass(frozen=True)
class TensorRecord(SerializableModel):
    role: str
    layout: str
    dtype: str
    shape: tuple[int, ...]
    sha256: str

    def __post_init__(self) -> None:
        _check_digest(self.sha256)
        if not isinstance(self.role, str) or not self.role.strip():
            raise ValueError("expected a tensor role")
        if len(self.layout) != len(self.shape) or not self.dtype:
            raise ValueError("expected a dtype and one layout axis per dimension")
        if any(type(n) is not int or n < 1 for n in self.shape):
            raise ValueError("expected positive tensor dimensions")

    @property
    def spec(self) -> tuple[str, str, tuple[int, ...]]:
        return self.layout, self.dtype, self.shape

    @classmethod
    def capture(cls, tensor: torch.Tensor, layout: str, *, role: str) -> TensorRecord:
        """Hash dtype, axis order, shape and logical values without serializing tensor data."""
        tensor = tensor.detach().contiguous().cpu()
        if not torch.isfinite(tensor).all():
            raise ValueError(f"nonfinite values in {role}")
        if role == "audio_windows" and (tensor < 0).any():
            raise ValueError("audio_windows cannot contain negative indices")
        if role == "image_mask" and (
            tensor.ndim != 2 or not tensor[:, :1].all() or tensor[:, 1:].any()
        ):
            raise ValueError("image_mask must fix only the first latent frame")
        if role == "sigmas" and (tensor.ndim != 1 or not tensor.numel() or tensor[-1] != 0):
            raise ValueError("sigmas must end at zero")
        dtype, shape = str(tensor.dtype), tuple(tensor.shape)
        digest = hashlib.sha256(json.dumps([layout, dtype, shape]).encode())
        # A contiguous singleton slice can still have a non-unit last stride.
        values = tensor.unsqueeze(-1).view(torch.uint8)
        digest.update(memoryview(values.numpy()))
        return cls(role, layout, dtype, shape, digest.hexdigest())


@dataclass(frozen=True)
class TraceStep(SerializableModel):
    index: int
    adapter: str
    profile_id: str
    prediction: TensorRecord
    next_latents: TensorRecord

    def __post_init__(self) -> None:
        if self.prediction.role != "prediction" or self.next_latents.role != "next_latents":
            raise ValueError(f"wrong tensor role at step {self.index}")


@dataclass(frozen=True)
class AvatarTrace(SerializableModel):
    """Store full latents after each Euler update, including the fixed first frame."""

    profile: CaptureProfile
    initial_rng_state: TensorRecord
    initial_latents: TensorRecord
    image_mask: TensorRecord
    prompt_embeds: TensorRecord
    prompt_attention_mask: TensorRecord
    speech_features: TensorRecord
    audio_windows: TensorRecord
    sigmas: TensorRecord
    steps: tuple[TraceStep, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "steps", tuple(self.steps))
        if len(self.steps) != len(PHASES):
            raise ValueError("expected eight AI2V steps")
        for name in INPUTS:
            if getattr(self, name).role != name:
                raise ValueError(f"wrong tensor role for {name}")
        if self.initial_rng_state.spec[:2] != ("N", "torch.uint8"):
            raise ValueError("expected a byte vector for initial_rng_state")
        video = self.initial_latents
        if video.layout != "BCTHW" or video.dtype != "torch.float32":
            raise ValueError("expected FP32 BCTHW latents for the first segment")
        batch, _, frames, _, _ = video.shape
        if self.image_mask.spec != ("BT", "torch.bool", (batch, frames)):
            raise ValueError("image_mask must match video batch and time")
        text = self.prompt_embeds
        dtype = self.profile.dtype.removeprefix("torch.")
        if text.spec[:2] != ("BNSD", f"torch.{dtype}") or text.shape[:2] != (batch, 1):
            raise ValueError("expected prompt_embeds shaped [batch, 1, tokens, channels]")
        if self.prompt_attention_mask.spec != ("BS", "torch.int64", (batch, text.shape[2])):
            raise ValueError("prompt_attention_mask must match prompt_embeds")
        speech = self.speech_features
        if speech.spec[:2] != ("TGD", "torch.float32") or speech.shape[1] != 5:
            raise ValueError("expected five FP32 speech_features groups per audio frame")
        if self.sigmas.spec != ("S", "torch.float32", (len(PHASES) + 1,)):
            raise ValueError("expected eight FP32 sigmas plus the terminal zero")
        # The first latent covers one frame, each subsequent latent covers four.
        if self.audio_windows.spec != ("TW", "torch.int64", (1 + 4 * (frames - 1), 5)):
            raise ValueError("audio_windows must contain five indices per video frame")
        profile_id = self.profile.identity
        for i, step in enumerate(self.steps):
            if type(step.index) is not int or step.index != i or step.adapter != PHASES[i]:
                raise ValueError(f"expected step {i} with {PHASES[i]}")
            if step.profile_id != profile_id:
                raise ValueError(f"profile mismatch at step {i}")
            if step.prediction.spec != video.spec or step.next_latents.spec != video.spec:
                raise ValueError(f"video tensor mismatch at step {i}")

    def to_json(self, *, indent: int | None = None) -> str:
        payload = {"schema": SCHEMA, **self.to_dict()}
        payload["sha256"] = canonical_fingerprint(payload)
        return json.dumps(payload, sort_keys=True, indent=indent)

    @classmethod
    def from_json(cls, text: str) -> AvatarTrace:
        try:
            return cls._decode(strict_json_loads(text))
        except (KeyError, TypeError, AttributeError) as exc:
            raise ValueError(f"invalid AI2V trace structure: {exc}") from exc

    @classmethod
    def _decode(cls, payload: dict) -> AvatarTrace:
        digest = payload.pop("sha256")
        actual_digest = canonical_fingerprint(payload)
        if payload.pop("schema") != SCHEMA:
            raise ValueError("unsupported AI2V trace schema")
        for name in INPUTS:
            payload[name] = _record(payload[name])
        steps = tuple(_step(item) for item in payload.pop("steps"))
        trace = cls(profile=CaptureProfile(**payload.pop("profile")), steps=steps, **payload)
        if digest != actual_digest:
            raise ValueError("AI2V trace digest mismatch")
        return trace


def _record(item: dict) -> TensorRecord:
    return TensorRecord(shape=tuple(item.pop("shape")), **item)


def _step(item: dict) -> TraceStep:
    return TraceStep(
        prediction=_record(item.pop("prediction")),
        next_latents=_record(item.pop("next_latents")),
        **item,
    )
