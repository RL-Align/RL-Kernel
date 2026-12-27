# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Batch-first Wan rollout and training evidence for VeRL-Omni DanceGRPO."""

from __future__ import annotations

import hashlib
import math
from collections.abc import Iterator
from dataclasses import InitVar, dataclass
from pathlib import Path
from typing import NamedTuple

import torch
from torch import Tensor

_SCHEMA = "wan-trajectory-v1"


def _tensor_bytes(tensor: Tensor) -> Tensor:
    # A trailing unit-stride axis supports both BF16 and strided [B] slices.
    return tensor.detach().cpu().unsqueeze(-1).view(torch.uint8)


class TrajectoryMismatch(NamedTuple):
    """Zero-based location. Metadata and the initial latent precede step zero."""

    field: str
    step: int | None = None
    sample: int | None = None


@dataclass(frozen=True, eq=False, kw_only=True)
class WanTrajectory:
    """One batch with T transitions and T+1 FP32 latents [B, T+1, C, F, H, W].

    all_timesteps holds the scheduler values. model_timesteps records what the
    model received after any wrapper casts. Both and the sigma pair are [B, T].
    cfg_branches gives the observed order of positive and negative predictions.
    Noise and per-sample all_log_probs [B, S] span only the stochastic window.
    Set sde_start to zero for a VeRL-Omni batch containing just that window.

    Inputs are snapshotted once. Pass take_ownership=True for freshly allocated
    buffers that the caller will no longer modify. Treat recorded tensors as read-only.
    """

    profile_id: str
    adapter_version: str
    cfg_branches: tuple[str, ...]
    cfg_scale: float
    prompt_embeds: Tensor
    negative_prompt_embeds: Tensor | None
    all_latents: Tensor
    all_timesteps: Tensor
    model_timesteps: Tensor
    sigma: Tensor
    sigma_next: Tensor
    velocity: Tensor
    noise: Tensor
    all_log_probs: Tensor
    sde_start: int = 0
    take_ownership: InitVar[bool] = False

    def __post_init__(self, take_ownership: bool) -> None:
        if not self.profile_id or not self.adapter_version:
            raise ValueError("profile_id and adapter_version are required")
        if self.all_timesteps.ndim != 2 or not self.all_timesteps.numel():
            raise ValueError("all_timesteps must have nonempty shape [B, T]")
        batch, steps = self.all_timesteps.shape
        if self.all_latents.dtype != torch.float32 or self.all_latents.ndim != 6:
            raise ValueError("all_latents must be FP32 [B, T+1, C, F, H, W]")
        if self.all_latents.shape[:2] != (batch, steps + 1):
            raise ValueError("all_latents must include the initial and final latent")
        for name in ("model_timesteps", "sigma", "sigma_next"):
            if getattr(self, name).shape != (batch, steps):
                raise ValueError(f"{name} must have shape [B, T]")
        latent_shape = self.all_latents.shape[2:]
        if self.velocity.shape != (batch, steps, *latent_shape):
            raise ValueError("velocity must contain one prediction per transition")

        if self.all_log_probs.ndim != 2 or self.all_log_probs.shape[0] != batch:
            raise ValueError("all_log_probs must have shape [B, S] for S stochastic steps")
        window = self.all_log_probs.shape[1]
        if not isinstance(self.sde_start, int) or not 0 <= self.sde_start <= steps - window:
            raise ValueError("invalid SDE window for this trajectory")
        if self.noise.shape != (batch, window, *latent_shape):
            raise ValueError("noise must contain one draw per stochastic step")

        if not math.isfinite(self.cfg_scale):
            raise ValueError("cfg_scale must be finite")
        if self.cfg_scale > 1 and self.negative_prompt_embeds is None:
            raise ValueError("CFG requires negative prompt embeddings when cfg_scale > 1")
        branches = ["positive"] if self.negative_prompt_embeds is None else ["negative", "positive"]
        if sorted(self.cfg_branches) != branches:
            raise ValueError("CFG branches must match the prompt embeddings")
        for name, embeds in self._prompts().items():
            if embeds is None or embeds.ndim != 3 or embeds.shape[0] != batch:
                raise ValueError(f"{name} must have shape [B, L, D]")

        # Keep metadata immutable and readable by torch.load(weights_only=True).
        object.__setattr__(self, "profile_id", str(self.profile_id))
        object.__setattr__(self, "adapter_version", str(self.adapter_version))
        object.__setattr__(self, "cfg_branches", tuple(map(str, self.cfg_branches)))
        object.__setattr__(self, "cfg_scale", float(self.cfg_scale))
        object.__setattr__(self, "sde_start", int(self.sde_start))
        for name, tensor in vars(self).items():
            if not isinstance(tensor, Tensor):
                continue
            tensor = tensor.detach()
            # torch.save writes the entire backing storage even for contiguous slices.
            if not take_ownership or tensor.untyped_storage().nbytes() > tensor.nbytes:
                tensor = tensor.clone(memory_format=torch.contiguous_format)
            # Reduce without allocating a video-sized boolean mask.
            if tensor.numel() and not all(map(math.isfinite, torch.aminmax(tensor))):
                raise ValueError(f"{name} must contain only finite values")
            object.__setattr__(self, name, tensor)

    def _prompts(self) -> dict[str, Tensor]:
        prompts = {"prompt_embeds": self.prompt_embeds}
        if self.negative_prompt_embeds is not None:
            prompts["negative_prompt_embeds"] = self.negative_prompt_embeds
        return prompts

    @property
    def prompt_digests(self) -> dict[str, str]:
        """Identify each CFG input by dtype, shape and logical bytes, including BF16."""
        digests = {}
        for name, tensor in self._prompts().items():
            dtype = str(tensor.dtype).removeprefix("torch.")
            digest = hashlib.sha256(f"{dtype}|{tuple(tensor.shape)}|contiguous|".encode())
            digest.update(_tensor_bytes(tensor).contiguous().numpy())
            digests[name] = digest.hexdigest()
        return digests

    def save(self, path: str | Path) -> None:
        payload = dict(vars(self), schema=_SCHEMA, prompt_digests=self.prompt_digests)
        torch.save(payload, path)

    @classmethod
    def load(cls, path: str | Path) -> WanTrajectory:
        payload = torch.load(path, map_location="cpu", weights_only=True)
        if payload.pop("schema", None) != _SCHEMA:
            raise ValueError("unsupported Wan trajectory schema")
        digests = payload.pop("prompt_digests")
        record = cls(**payload, take_ownership=True)
        if record.prompt_digests != digests:
            raise ValueError("prompt embedding digest mismatch")
        return record

    def _observations(self) -> Iterator[tuple[int | None, str, Tensor]]:
        """Visit the initial state once, then each transition in execution order."""
        yield None, "all_latents", self.all_latents[:, 0]
        for step in range(self.all_timesteps.shape[1]):
            for name in ("all_timesteps", "model_timesteps", "sigma", "sigma_next", "velocity"):
                yield step, name, getattr(self, name)[:, step]
            offset = step - self.sde_start
            stochastic = 0 <= offset < self.all_log_probs.shape[1]
            if stochastic:
                yield step, "noise", self.noise[:, offset]
            yield step, "all_latents", self.all_latents[:, step + 1]
            if stochastic:
                yield step, "all_log_probs", self.all_log_probs[:, offset]


def compare_trajectories(
    expected: WanTrajectory, actual: WanTrajectory
) -> TrajectoryMismatch | None:
    """Compare identity first, then tensor bytes in denoising order."""
    for field in ("profile_id", "adapter_version", "cfg_branches", "cfg_scale", "sde_start"):
        if getattr(expected, field) != getattr(actual, field):
            return TrajectoryMismatch(field)
    actual_digests = actual.prompt_digests
    for field, digest in expected.prompt_digests.items():
        if actual_digests.get(field) != digest:
            return TrajectoryMismatch(field)
    for field in ("all_timesteps", "all_log_probs"):
        if getattr(expected, field).shape != getattr(actual, field).shape:
            return TrajectoryMismatch(field)

    pairs = zip(expected._observations(), actual._observations(), strict=True)
    for (step, field, left), (_, _, right) in pairs:
        if left.shape != right.shape or left.dtype != right.dtype:
            return TrajectoryMismatch(field, step)
        a, b = _tensor_bytes(left), _tensor_bytes(right)
        if not torch.equal(a, b):
            changed = (a != b).flatten(1).any(dim=1)
            return TrajectoryMismatch(field, step, int(changed.nonzero()[0, 0]))
    return None
