# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Portable evidence for Cosmos3-Edge text-to-image diffusion trajectories."""

from __future__ import annotations

import math
from dataclasses import dataclass, fields
from itertools import pairwise
from pathlib import Path
from typing import NamedTuple

import torch
from torch import Tensor

_SCHEMA = "cosmos3-edge-t2i-trajectory-v1"
_IDENTITY = (
    "profile_id",
    "adapter_version",
    "text_cache_digest",
    "guidance_scale",
    "guidance_interval",
)
_PROMPTS = ("cond_input_ids", "cond_attention_mask", "uncond_input_ids", "uncond_attention_mask")
_STEP_INPUTS = ("all_latents", "all_timesteps", "sigma", "sigma_next", "velocity")


class TrajectoryMismatch(NamedTuple):
    """First differing field, with zero-based positions if the field is per-step or per-sample."""

    field: str
    step: int | None = None
    sample: int | None = None


def _require_tensor(name: str, value: Tensor, shape: tuple[int, ...], *dtypes: torch.dtype) -> None:
    if type(value) is not Tensor or value.device.type != "cpu" or value.layout != torch.strided:
        raise ValueError(f"{name} must be a plain dense CPU tensor")
    if value.shape != shape or value.dtype not in dtypes:
        raise ValueError(f"{name} must have shape {shape} and dtype in {dtypes}")
    if (
        value.is_floating_point()
        and value.numel()
        and not all(map(math.isfinite, torch.aminmax(value)))
    ):
        raise ValueError(f"{name} must contain only finite values")


@dataclass(frozen=True, eq=False, kw_only=True)
class Cosmos3Trajectory:
    """A batch-first snapshot with one input and output FP32 latent per denoising step.

    The dense step tensors have leading dimensions [B, T]. Noise and log-probs
    follow sde_steps, the increasing, possibly sparse indices shared by the batch.
    Both prompt branches retain their own padding masks. Callers supply the
    observed cache digest and adapter/profile identifiers.
    """

    profile_id: str
    adapter_version: str
    text_cache_digest: str
    guidance_scale: float
    guidance_interval: tuple[float, float] | None
    cond_input_ids: Tensor
    cond_attention_mask: Tensor
    uncond_input_ids: Tensor
    uncond_attention_mask: Tensor
    all_latents: Tensor
    all_next_latents: Tensor
    all_timesteps: Tensor
    sigma: Tensor
    sigma_next: Tensor
    velocity: Tensor
    noise: Tensor
    rollout_log_probs: Tensor
    sde_steps: tuple[int, ...]

    def __post_init__(self) -> None:
        for name in _IDENTITY[:3]:
            value = getattr(self, name)
            if type(value) is not str or not value.strip():
                raise ValueError(f"{name} must be a nonempty string")
        if type(self.guidance_scale) not in (float, int) or not math.isfinite(self.guidance_scale):
            raise ValueError("guidance_scale must be finite")
        interval = self.guidance_interval
        if interval is not None and (
            type(interval) is not tuple
            or len(interval) != 2
            or not all(type(bound) in (float, int) and math.isfinite(bound) for bound in interval)
            or interval[0] > interval[1]
        ):
            raise ValueError("guidance_interval must be an ordered pair of finite bounds")

        if not isinstance(self.all_timesteps, Tensor) or self.all_timesteps.ndim != 2:
            raise ValueError("all_timesteps must have shape [B, T]")
        batch, steps = self.all_timesteps.shape
        if not batch or not steps:
            raise ValueError("the record must contain at least one sample and denoising step")
        if not isinstance(self.all_latents, Tensor) or self.all_latents.ndim != 6:
            raise ValueError("all_latents must have shape [B, T, C, F, H, W]")
        latent_shape = tuple(self.all_latents.shape[2:])
        if not all(latent_shape):
            raise ValueError("latent dimensions must be nonempty")
        for name in ("all_latents", "all_next_latents", "velocity"):
            _require_tensor(name, getattr(self, name), (batch, steps, *latent_shape), torch.float32)
        for name in ("all_timesteps", "sigma", "sigma_next"):
            _require_tensor(name, getattr(self, name), (batch, steps), torch.float32)

        if not isinstance(self.rollout_log_probs, Tensor) or self.rollout_log_probs.ndim != 2:
            raise ValueError("rollout_log_probs must have shape [B, W]")
        selected = self.sde_steps
        if (
            type(selected) is not tuple
            or any(type(step) is not int or not 0 <= step < steps for step in selected)
            or any(left >= right for left, right in pairwise(selected))
        ):
            raise ValueError("sde_steps must contain increasing, unique denoising step indices")
        _require_tensor(
            "rollout_log_probs", self.rollout_log_probs, (batch, len(selected)), torch.float32
        )
        _require_tensor("noise", self.noise, (batch, len(selected), *latent_shape), torch.float32)

        for branch in ("cond", "uncond"):
            name = f"{branch}_input_ids"
            ids = getattr(self, name)
            if not isinstance(ids, Tensor) or ids.ndim != 2 or not ids.shape[1]:
                raise ValueError(f"{name} must have nonempty shape [B, L]")
            shape = (batch, ids.shape[1])
            _require_tensor(name, ids, shape, torch.int64)
            mask_name = f"{branch}_attention_mask"
            mask = getattr(self, mask_name)
            _require_tensor(mask_name, mask, shape, torch.bool, torch.int64)
            if mask.dtype == torch.int64 and not bool(torch.all((mask == 0) | (mask == 1))):
                raise ValueError(f"{mask_name} must be binary")

        for field in fields(self):
            value = getattr(self, field.name)
            if isinstance(value, Tensor):
                # A compact clone isolates the snapshot from the caller's backing storage.
                snapshot = value.detach().clone(memory_format=torch.contiguous_format)
                object.__setattr__(self, field.name, snapshot)

    def save(self, path: str | Path) -> None:
        """Save the versioned record as a tensor-and-primitive payload."""
        torch.save({"schema": _SCHEMA, **vars(self)}, path)

    @classmethod
    def load(cls, path: str | Path) -> Cosmos3Trajectory:
        """Revalidate a saved snapshot using the weights-only CPU loader."""
        payload = torch.load(path, map_location="cpu", weights_only=True)
        if not isinstance(payload, dict) or payload.pop("schema", None) != _SCHEMA:
            raise ValueError("unsupported Cosmos3 trajectory schema")
        if payload.keys() != {field.name for field in fields(cls)}:
            raise ValueError("unexpected Cosmos3 trajectory fields")
        return cls(**payload)


def _compare_tensor(
    name: str, left: Tensor, right: Tensor, step: int | None = None
) -> TrajectoryMismatch | None:
    if left.shape != right.shape or left.dtype != right.dtype:
        return TrajectoryMismatch(name, step)
    # A trailing unit-stride dimension permits byte views of strided [B] slices.
    lhs, rhs = (value.unsqueeze(-1).view(torch.uint8) for value in (left, right))
    if torch.equal(lhs, rhs):
        return None
    changed = (lhs != rhs).flatten(1).any(dim=1)
    return TrajectoryMismatch(name, step, int(changed.nonzero()[0, 0]))


def compare_trajectories(
    expected: Cosmos3Trajectory, actual: Cosmos3Trajectory
) -> TrajectoryMismatch | None:
    """Compare identity, prompt inputs, then each transition in execution order."""
    for name in _IDENTITY:
        if getattr(expected, name) != getattr(actual, name):
            return TrajectoryMismatch(name)
    for name in _PROMPTS:
        if mismatch := _compare_tensor(name, getattr(expected, name), getattr(actual, name)):
            return mismatch
    left_offsets = {step: offset for offset, step in enumerate(expected.sde_steps)}
    right_offsets = {step: offset for offset, step in enumerate(actual.sde_steps)}
    left_steps, right_steps = expected.all_timesteps.shape[1], actual.all_timesteps.shape[1]
    for step in range(min(left_steps, right_steps)):
        for name in _STEP_INPUTS:
            if mismatch := _compare_tensor(
                name, getattr(expected, name)[:, step], getattr(actual, name)[:, step], step
            ):
                return mismatch
        left_offset, right_offset = left_offsets.get(step), right_offsets.get(step)
        if (left_offset is None) != (right_offset is None):
            return TrajectoryMismatch("sde_steps", step)
        observations = (("all_next_latents", step, step),)
        if left_offset is not None and right_offset is not None:
            observations = (
                ("noise", left_offset, right_offset),
                *observations,
                ("rollout_log_probs", left_offset, right_offset),
            )
        for name, left_index, right_index in observations:
            if mismatch := _compare_tensor(
                name,
                getattr(expected, name)[:, left_index],
                getattr(actual, name)[:, right_index],
                step,
            ):
                return mismatch
    if left_steps != right_steps:
        return TrajectoryMismatch("all_timesteps", min(left_steps, right_steps))
    return None
