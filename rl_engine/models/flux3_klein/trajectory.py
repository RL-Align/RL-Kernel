"""CPU trajectory records for single-sample FLUX.3 Klein text-to-image replay."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

import torch
from torch import Tensor

_FORMAT_VERSION = 1
_LATENT_WIDTH = 128


def _tensor(name: str, value: Tensor, shape: tuple[int, ...], *dtypes: torch.dtype) -> None:
    if not isinstance(value, Tensor) or value.device.type != "cpu":
        raise ValueError(f"{name} must be a CPU tensor")
    if value.shape != shape or value.dtype not in dtypes:
        raise ValueError(f"{name} must have shape {shape} and dtype in {dtypes}")
    if value.is_floating_point() and not torch.isfinite(value).all():
        raise ValueError(f"{name} must be finite")


def _indices(name: str, value: Tensor, maximum: int) -> list[int]:
    _tensor(name, value, (value.numel(),), torch.int64)
    indices = value.tolist()
    if indices != sorted(set(indices)) or any(index < 0 or index > maximum for index in indices):
        raise ValueError(f"{name} must contain increasing indices in [0, {maximum}]")
    return indices


def _bytes(value: Tensor) -> Tensor:
    return value.detach().contiguous().reshape(-1).view(torch.uint8)


def _same(left: Tensor, right: Tensor) -> bool:
    return (
        left.dtype == right.dtype
        and left.shape == right.shape
        and torch.equal(_bytes(left), _bytes(right))
    )


@dataclass(frozen=True)
class PromptRecord:
    """Identity of one unpadded conditioning branch without storing its embedding."""

    embedding_digest: str
    length: int
    flux3_txt_4d_rope_pos_ids: Tensor

    def __post_init__(self) -> None:
        if (
            type(self.length) is not int
            or self.length < 1
            or not isinstance(self.embedding_digest, str)
            or len(self.embedding_digest) != 64
            or any(char not in "0123456789abcdef" for char in self.embedding_digest)
        ):
            raise ValueError("prompt requires a positive length and a SHA-256 embedding digest")
        _tensor(
            "flux3_txt_4d_rope_pos_ids",
            self.flux3_txt_4d_rope_pos_ids,
            (self.length, 4),
            torch.int64,
            torch.float32,
        )

    @classmethod
    def from_embedding(cls, embedding: Tensor, positions: Tensor) -> PromptRecord:
        """Hash the shape, dtype and actual stored bits of a [tokens, width] embedding."""
        if embedding.ndim != 2 or not all(embedding.shape):
            raise ValueError("prompt embedding must have shape [tokens, width]")
        _tensor("embedding", embedding, tuple(embedding.shape), torch.bfloat16, torch.float32)
        digest = hashlib.sha256(f"{embedding.dtype}:{tuple(embedding.shape)}:".encode("ascii"))
        digest.update(_bytes(embedding).numpy().tobytes())
        return cls(digest.hexdigest(), embedding.shape[0], positions.clone())


@dataclass(frozen=True)
class Flux3Trajectory:
    """A captured request. Timesteps and sigmas keep the terminal endpoint.

    Latents follow Miles's [K, image_tokens, 128] layout, where None for
    latent_step_indices means all T+1 endpoints. Velocity is recorded before
    scheduler arithmetic at every step. Noise and log-probs keep the native T
    axis. Only entries named by sde_step_indices are meaningful.
    """

    latents: Tensor
    timesteps: Tensor
    sigmas: Tensor
    latent_step_indices: Tensor | None
    model_sigmas: Tensor
    pos_prompt: PromptRecord
    neg_prompt: PromptRecord
    flux3_img_4d_rope_pos_ids: Tensor
    guidance_path: str
    text_stream_cached: bool
    weight_version: int
    sde_step_indices: Tensor
    rollout_variance_noises: Tensor
    rollout_model_outputs: Tensor
    rollout_log_probs: Tensor
    profile_id: str

    def __post_init__(self) -> None:
        if self.sigmas.ndim != 1 or self.sigmas.numel() < 2:
            raise ValueError("sigmas must have shape [T+1] with at least one step")
        steps = self.sigmas.numel() - 1
        _tensor("sigmas", self.sigmas, (steps + 1,), torch.float32)
        if not torch.all(self.sigmas[:-1] >= self.sigmas[1:]):
            raise ValueError("sigmas must be nonincreasing")
        _tensor("timesteps", self.timesteps, (steps + 1,), torch.float32)
        _tensor("model_sigmas", self.model_sigmas, (steps,), torch.bfloat16)
        if not isinstance(self.pos_prompt, PromptRecord) or not isinstance(
            self.neg_prompt, PromptRecord
        ):
            raise ValueError("pos_prompt and neg_prompt must be PromptRecord values")

        positions = self.flux3_img_4d_rope_pos_ids
        if positions.ndim != 2 or not positions.shape[0]:
            raise ValueError("flux3_img_4d_rope_pos_ids requires image tokens")
        image_tokens = positions.shape[0]
        _tensor(
            "flux3_img_4d_rope_pos_ids", positions, (image_tokens, 4), torch.int64, torch.float32
        )

        endpoints = (
            list(range(steps + 1))
            if self.latent_step_indices is None
            else _indices("latent_step_indices", self.latent_step_indices, steps)
        )
        sde_steps = _indices("sde_step_indices", self.sde_step_indices, steps - 1)
        if not endpoints or not {i for step in sde_steps for i in (step, step + 1)}.issubset(
            endpoints
        ):
            raise ValueError("latents must include both endpoints for every selected SDE step")
        token_shape = (image_tokens, _LATENT_WIDTH)
        _tensor("latents", self.latents, (len(endpoints), *token_shape), torch.float32)
        _tensor(
            "rollout_model_outputs",
            self.rollout_model_outputs,
            (steps, *token_shape),
            torch.bfloat16,
            torch.float32,
        )
        noise_dtypes = (torch.float32,) if sde_steps else (torch.float32, torch.bfloat16)
        _tensor(
            "rollout_variance_noises",
            self.rollout_variance_noises,
            (steps, *token_shape),
            *noise_dtypes,
        )
        _tensor("rollout_log_probs", self.rollout_log_probs, (steps,), torch.float32)
        ode_steps = sorted(set(range(steps)) - set(sde_steps))
        if torch.count_nonzero(self.rollout_log_probs[ode_steps]) or torch.count_nonzero(
            self.rollout_variance_noises[ode_steps]
        ):
            raise ValueError("ODE steps must contain only zero noise and log-prob placeholders")

        if self.guidance_path not in ("packed", "two_forwards"):
            raise ValueError("guidance_path must be packed or two_forwards")
        if type(self.text_stream_cached) is not bool:
            raise ValueError("text_stream_cached must be a bool")
        if type(self.weight_version) is not int or self.weight_version < 0:
            raise ValueError("weight_version must be a nonnegative integer")
        if not isinstance(self.profile_id, str) or not self.profile_id.strip():
            raise ValueError("profile_id must be a nonempty string")

    @classmethod
    def from_miles(
        cls,
        dit_trajectory: Any,
        denoising_env: Any,
        rollout_debug_tensors: Any,
        rollout_log_probs: Tensor,
        *,
        sde_step_indices: Tensor,
        model_sigmas: Tensor,
        guidance_path: str,
        text_stream_cached: bool,
        weight_version: int,
        profile_id: str,
    ) -> Flux3Trajectory:
        """Adapt one deserialized Miles sample and its observed execution metadata.

        Native SGLang debug noise and log-probs cover all T steps and use zeros
        for ODE. Pass the unsliced arrays to retain the original step axis.
        Supply the observed BF16 model input rather than recreating it from sigmas.
        """
        if dit_trajectory is None or denoising_env is None or rollout_debug_tensors is None:
            raise ValueError("Miles sample must include trajectory, conditioning and debug tensors")
        pos = denoising_env.pos_cond_kwargs
        neg = denoising_env.neg_cond_kwargs
        if pos is None or neg is None:
            raise ValueError("Miles sample must include both CFG branches")
        if not _same(pos.flux3_img_4d_rope_pos_ids, neg.flux3_img_4d_rope_pos_ids):
            raise ValueError("the CFG branches must agree on image position IDs")

        endpoints = dit_trajectory.latent_step_indices
        return cls(
            latents=dit_trajectory.latents.clone(),
            timesteps=dit_trajectory.timesteps.clone(),
            sigmas=dit_trajectory.sigmas.clone(),
            latent_step_indices=None if endpoints is None else endpoints.clone(),
            model_sigmas=model_sigmas.clone(),
            pos_prompt=PromptRecord.from_embedding(
                pos.encoder_hidden_states[0], pos.flux3_txt_4d_rope_pos_ids
            ),
            neg_prompt=PromptRecord.from_embedding(
                neg.encoder_hidden_states[0], neg.flux3_txt_4d_rope_pos_ids
            ),
            flux3_img_4d_rope_pos_ids=pos.flux3_img_4d_rope_pos_ids.clone(),
            guidance_path=guidance_path,
            text_stream_cached=text_stream_cached,
            weight_version=weight_version,
            sde_step_indices=sde_step_indices.clone(),
            rollout_variance_noises=rollout_debug_tensors.rollout_variance_noises.clone(),
            rollout_model_outputs=rollout_debug_tensors.rollout_model_outputs.clone(),
            rollout_log_probs=rollout_log_probs.clone(),
            profile_id=profile_id,
        )

    def save(self, path: str | Path) -> None:
        """Write a versioned, weights-only archive."""
        record = {field.name: getattr(self, field.name) for field in fields(self)}
        for name in ("pos_prompt", "neg_prompt"):
            prompt = record[name]
            record[name] = {field.name: getattr(prompt, field.name) for field in fields(prompt)}
        torch.save({"version": _FORMAT_VERSION, "record": record}, path)

    @classmethod
    def load(cls, path: str | Path) -> Flux3Trajectory:
        payload = torch.load(path, map_location="cpu", weights_only=True)
        if not isinstance(payload, dict) or set(payload) != {"version", "record"}:
            raise ValueError("invalid FLUX.3 trajectory archive")
        if type(payload["version"]) is not int or payload["version"] != _FORMAT_VERSION:
            raise ValueError("unsupported FLUX.3 trajectory version")
        record = payload["record"]
        if not isinstance(record, dict) or record.keys() != {field.name for field in fields(cls)}:
            raise ValueError("invalid FLUX.3 trajectory fields")
        for name in ("pos_prompt", "neg_prompt"):
            prompt = record[name]
            if not isinstance(prompt, dict) or prompt.keys() != {
                field.name for field in fields(PromptRecord)
            }:
                raise ValueError(f"invalid FLUX.3 trajectory {name}")
            record[name] = PromptRecord(**prompt)
        return cls(**record)


@dataclass(frozen=True)
class TrajectoryMismatch:
    field: str
    step: int | None = None


def _latent_rows(record: Flux3Trajectory) -> dict[int, Tensor]:
    indices = record.latent_step_indices
    steps = range(record.latents.shape[0]) if indices is None else indices.tolist()
    return dict(zip(steps, record.latents.unbind(), strict=True))


def compare_trajectories(
    reference: Flux3Trajectory,
    actual: Flux3Trajectory,
    *,
    compare_execution: bool = True,
) -> TrajectoryMismatch | None:
    """Return the first differing field and original step, with exact tensor bits.

    By default execution metadata must also match. Set compare_execution=False
    for a deliberate guidance/cache equivalence check with the same profile.
    """
    metadata = ("profile_id", "weight_version")
    if compare_execution:
        metadata += ("guidance_path", "text_stream_cached")
    for name in metadata:
        if getattr(reference, name) != getattr(actual, name):
            return TrajectoryMismatch(name)
    for name in ("pos_prompt", "neg_prompt"):
        left, right = getattr(reference, name), getattr(actual, name)
        if left.length != right.length:
            return TrajectoryMismatch(f"{name}.length")
        if left.embedding_digest != right.embedding_digest:
            return TrajectoryMismatch(f"{name}.embedding_digest")
        if not _same(left.flux3_txt_4d_rope_pos_ids, right.flux3_txt_4d_rope_pos_ids):
            return TrajectoryMismatch(f"{name}.flux3_txt_4d_rope_pos_ids")
    if not _same(reference.flux3_img_4d_rope_pos_ids, actual.flux3_img_4d_rope_pos_ids):
        return TrajectoryMismatch("flux3_img_4d_rope_pos_ids")
    if reference.sigmas.shape != actual.sigmas.shape:
        return TrajectoryMismatch("sigmas")

    reference_latents, actual_latents = _latent_rows(reference), _latent_rows(actual)
    reference_sde = set(reference.sde_step_indices.tolist())
    actual_sde = set(actual.sde_step_indices.tolist())
    steps = reference.sigmas.numel() - 1
    for step in range(steps + 1):
        for name in ("sigmas", "timesteps"):
            if not _same(getattr(reference, name)[step], getattr(actual, name)[step]):
                return TrajectoryMismatch(name, step)
        if (step in reference_latents) != (step in actual_latents):
            return TrajectoryMismatch("latent_step_indices", step)
        if step in reference_latents and not _same(reference_latents[step], actual_latents[step]):
            return TrajectoryMismatch("latents", step)
        if step == steps:
            break
        for name in ("model_sigmas", "rollout_model_outputs"):
            if not _same(getattr(reference, name)[step], getattr(actual, name)[step]):
                return TrajectoryMismatch(name, step)
        if (step in reference_sde) != (step in actual_sde):
            return TrajectoryMismatch("sde_step_indices", step)
        if step in reference_sde:
            for name in ("rollout_variance_noises", "rollout_log_probs"):
                left, right = getattr(reference, name), getattr(actual, name)
                if not _same(left[step], right[step]):
                    return TrajectoryMismatch(name, step)
    return None
