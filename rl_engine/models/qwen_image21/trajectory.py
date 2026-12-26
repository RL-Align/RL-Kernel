# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Offline trajectory evidence for Qwen-Image 2.1 text-to-image Flow-GRPO."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass, fields
from hashlib import sha256
from itertools import pairwise
from pathlib import Path
from re import fullmatch
from typing import NamedTuple

import torch
from torch import Tensor

_SCHEMA = "qwen-image-21-t2i-trajectory-v1"
_IDENTITY = (
    "profile_id",
    "adapter_version",
    "text_length",
    "text_embedding_digest",
    "prefix_digest",
)
_SDE_FIELDS = ("rollout_variance_noises", "rollout_log_probs")
_FLOAT_DTYPES = (torch.bfloat16, torch.float32)


def _require_cpu_tensor(name: str, value: Tensor, dtypes: tuple[torch.dtype, ...]) -> None:
    if (
        type(value) is not Tensor
        or value.device.type != "cpu"
        or value.layout != torch.strided
        or value.dtype not in dtypes
    ):
        raise ValueError(f"{name} must be a dense CPU tensor with dtype in {dtypes}")
    if value.is_floating_point() and not bool(torch.isfinite(value).all()):
        raise ValueError(f"{name} must contain finite values")


def digest_text_embeddings(embeddings: Tensor, attention_mask: Tensor, *, text_length: int) -> str:
    """Return '<valid rows>:<sha256>' for one sample, using the original mask."""
    _require_cpu_tensor("text_embeddings", embeddings, _FLOAT_DTYPES)
    _require_cpu_tensor("text_attention_mask", attention_mask, (torch.bool, torch.int64))
    if (
        embeddings.ndim != 2
        or not embeddings.shape[1]
        or attention_mask.shape != (embeddings.shape[0],)
        or not bool(((attention_mask == 0) | (attention_mask == 1)).all())
    ):
        raise ValueError("text_attention_mask must provide one binary value per embedding row")
    valid = embeddings.detach()[attention_mask.bool()].contiguous()
    if type(text_length) is not int or not text_length or text_length != valid.shape[0]:
        raise ValueError("text_length must match the number of valid embedding rows")
    digest = sha256(f"{valid.dtype}:{tuple(valid.shape)}:".encode("ascii"))
    digest.update(memoryview(valid.view(torch.uint8).numpy()))
    # Keep the measured row count available after the raw embeddings are discarded.
    return f"{valid.shape[0]}:{digest.hexdigest()}"


def _require_indices(name: str, values: tuple[int, ...], limit: int) -> None:
    if (
        type(values) is not tuple
        or any(type(value) is not int or not 0 <= value < limit for value in values)
        or any(left >= right for left, right in pairwise(values))
    ):
        raise ValueError(f"{name} must contain increasing, unique indices in [0, {limit})")


@dataclass(frozen=True, eq=False, kw_only=True)
class QwenImage21Trajectory:
    """One sample with Miles' timestep-leading layout and explicit observation coverage.

    Latent endpoint indices are in [0, T]; None denotes the full T+1 endpoints.
    Sigmas are the T+1 scheduler boundaries, so step i uses sigmas[i:i+2].
    Scheduler timesteps are FP32 and may include a terminal value. The model
    timesteps separately preserve the BF16 feature inputs. Supply the text digest
    from digest_text_embeddings so the effective length can be checked on load.
    ODE placeholders in full-length SDE tensors are stored as supplied and do not
    participate in comparisons.
    """

    profile_id: str
    adapter_version: str
    text_length: int
    text_embedding_digest: str
    prefix_digest: str
    latents: Tensor
    timesteps: Tensor
    model_timesteps: Tensor
    sigmas: Tensor
    rollout_model_outputs: Tensor
    sde_step_indices: tuple[int, ...]
    rollout_variance_noises: Tensor
    rollout_log_probs: Tensor
    latent_step_indices: Tensor | None = None

    def __post_init__(self) -> None:
        for name in ("profile_id", "adapter_version", "text_embedding_digest", "prefix_digest"):
            value = getattr(self, name)
            if type(value) is not str or not value.strip():
                raise ValueError(f"{name} must be a nonempty string")
        if type(self.text_length) is not int or self.text_length <= 0:
            raise ValueError("text_length must be a positive integer")
        valid_rows, _, digest = self.text_embedding_digest.partition(":")
        if fullmatch(r"[0-9a-f]{64}", digest) is None:
            raise ValueError("text_embedding_digest must come from digest_text_embeddings")
        if valid_rows != str(self.text_length):
            raise ValueError("text_length must match the valid row count in text_embedding_digest")

        _require_cpu_tensor("timesteps", self.timesteps, (torch.float32,))
        _require_cpu_tensor("model_timesteps", self.model_timesteps, (torch.bfloat16,))
        _require_cpu_tensor("sigmas", self.sigmas, (torch.float32,))
        steps = self.model_timesteps.numel()
        if not steps or self.model_timesteps.shape != (steps,):
            raise ValueError("model_timesteps must be a nonempty vector of observed inputs")
        if self.timesteps.shape not in ((steps,), (steps + 1,)):
            raise ValueError("timesteps must cover T steps with an optional terminal value")
        if self.sigmas.shape != (steps + 1,):
            raise ValueError("sigmas must cover T+1 boundaries")

        _require_cpu_tensor("latents", self.latents, _FLOAT_DTYPES)
        indices = self.latent_step_indices
        if indices is None:
            recorded_endpoints = steps + 1
        else:
            _require_cpu_tensor("latent_step_indices", indices, (torch.int64,))
            if indices.ndim != 1 or not indices.numel():
                raise ValueError("latent_step_indices must be a nonempty vector")
            _require_indices("latent_step_indices", tuple(indices.tolist()), steps + 1)
            recorded_endpoints = indices.numel()
        if (
            self.latents.ndim < 2
            or self.latents.shape[0] != recorded_endpoints
            or not all(self.latents.shape[1:])
        ):
            raise ValueError("latents must have one nonempty tensor per recorded endpoint")
        fp32_latents = self.latents.float()
        if not torch.equal(fp32_latents, fp32_latents.to(torch.bfloat16).float()):
            raise ValueError("latents must contain BF16 values stored losslessly in FP32")
        object.__setattr__(self, "latents", fp32_latents)

        _require_cpu_tensor("rollout_model_outputs", self.rollout_model_outputs, _FLOAT_DTYPES)
        if self.rollout_model_outputs.shape != (steps, *self.latents.shape[1:]):
            raise ValueError("rollout_model_outputs must have one velocity per denoising step")

        selected = self.sde_step_indices
        _require_indices("sde_step_indices", selected, steps)
        if indices is not None:
            endpoints = set(indices.tolist())
            if any(step not in endpoints or step + 1 not in endpoints for step in selected):
                raise ValueError("latent_step_indices must cover both endpoints of each SDE step")
        _require_cpu_tensor("rollout_variance_noises", self.rollout_variance_noises, _FLOAT_DTYPES)
        _require_cpu_tensor("rollout_log_probs", self.rollout_log_probs, (torch.float32,))
        sizes = (len(selected), steps)
        if (
            self.rollout_variance_noises.ndim != self.latents.ndim
            or self.rollout_variance_noises.shape[1:] != self.latents.shape[1:]
            or self.rollout_variance_noises.shape[0] not in sizes
        ):
            raise ValueError("rollout_variance_noises must align with the recorded SDE steps")
        if self.rollout_log_probs.ndim != 1 or self.rollout_log_probs.numel() not in sizes:
            raise ValueError("rollout_log_probs must contain one value per recorded SDE step")

        for field in fields(self):
            value = getattr(self, field.name)
            if isinstance(value, Tensor):
                snapshot = value.detach().clone(memory_format=torch.contiguous_format)
                object.__setattr__(self, field.name, snapshot)

    def save(self, path: str | Path) -> None:
        torch.save({"schema": _SCHEMA, **vars(self)}, path)

    @classmethod
    def load(cls, path: str | Path) -> QwenImage21Trajectory:
        payload = torch.load(path, map_location="cpu", weights_only=True)
        if not isinstance(payload, dict) or payload.pop("schema", None) != _SCHEMA:
            raise ValueError("unsupported Qwen-Image 2.1 trajectory schema")
        keys = {field.name for field in fields(cls)}
        if missing := keys - payload.keys():
            raise ValueError(f"missing Qwen-Image 2.1 trajectory fields: {sorted(missing)}")
        if extra := payload.keys() - keys:
            raise ValueError(f"unexpected Qwen-Image 2.1 trajectory fields: {sorted(extra)}")
        return cls(**payload)

    def _observations(self) -> Iterator[tuple[int, str, Tensor | bool | None]]:
        steps = self.model_timesteps.numel()
        indices = self.latent_step_indices
        positions = range(steps + 1) if indices is None else indices.tolist()
        endpoints = dict(zip(positions, self.latents, strict=True))
        selected = {step: offset for offset, step in enumerate(self.sde_step_indices)}
        yield 0, "latents", endpoints.get(0)
        for step in range(steps):
            for name in ("timesteps", "model_timesteps"):
                yield step, name, getattr(self, name)[step]
            yield step, "sigmas", self.sigmas[step : step + 2]
            yield step, "rollout_model_outputs", self.rollout_model_outputs[step]
            offset = selected.get(step)
            yield step, "sde_step_indices", offset is not None
            for name in _SDE_FIELDS:
                tensor = getattr(self, name)
                index = step if tensor.shape[0] == steps else offset
                yield step, name, None if offset is None else tensor[index]
            yield step, "next_latent", endpoints.get(step + 1)


class TrajectoryMismatch(NamedTuple):
    """First difference, with zero-based original step and batch sample index."""

    field: str
    step: int | None = None
    sample: int | None = None
    kind: str = "different"


def _same_value(left: Tensor | bool | None, right: Tensor | bool | None) -> bool:
    if not isinstance(left, Tensor):
        return left is right
    if not isinstance(right, Tensor) or left.shape != right.shape or left.dtype != right.dtype:
        return False
    # torch.equal on floats alone accepts opposite signed zeros.
    return torch.equal(left.reshape(-1).view(torch.uint8), right.reshape(-1).view(torch.uint8))


def _first_difference(
    expected: QwenImage21Trajectory, actual: QwenImage21Trajectory, sample: int
) -> TrajectoryMismatch | None:
    for name in _IDENTITY:
        if getattr(expected, name) != getattr(actual, name):
            kind = "incompatible" if name in ("profile_id", "adapter_version") else "different"
            return TrajectoryMismatch(name, sample=sample, kind=kind)
    # Compare the common prefix before reporting a longer schedule as missing.
    for (step, name, left), (_, _, right) in zip(
        expected._observations(), actual._observations(), strict=False
    ):
        if not _same_value(left, right):
            kind = "missing" if left is None or right is None else "different"
            return TrajectoryMismatch(name, step, sample, kind)
    left_steps, right_steps = expected.model_timesteps.numel(), actual.model_timesteps.numel()
    if left_steps != right_steps:
        return TrajectoryMismatch("timesteps", min(left_steps, right_steps), sample, "missing")
    left_terminal = expected.timesteps[left_steps:]
    right_terminal = actual.timesteps[right_steps:]
    if left_terminal.numel() != right_terminal.numel():
        return TrajectoryMismatch("terminal_timestep", left_steps, sample, "missing")
    if not _same_value(left_terminal, right_terminal):
        return TrajectoryMismatch("terminal_timestep", left_steps, sample)
    return None


def compare_trajectories(
    expected: Sequence[QwenImage21Trajectory], actual: Sequence[QwenImage21Trajectory]
) -> TrajectoryMismatch | None:
    """Compare identity first, then the earliest differing observation across samples."""
    if len(expected) != len(actual):
        return TrajectoryMismatch(
            "sample_count", sample=min(len(expected), len(actual)), kind="missing"
        )
    differences = (
        _first_difference(left, right, sample)
        for sample, (left, right) in enumerate(zip(expected, actual, strict=True))
    )
    return min(
        (difference for difference in differences if difference is not None),
        key=lambda difference: -1 if difference.step is None else difference.step,
        default=None,
    )
