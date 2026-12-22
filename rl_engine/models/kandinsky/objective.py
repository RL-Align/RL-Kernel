# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Proposed supervised joint flow-matching objective for Kandinsky 6.0 Lite (RFC #1209 row 26).

Both streams share one sigma per example and draw independent noise. The fixture supplies
sigma and noise, so no sampling rule is part of this contract. Each stream is noised as
``sigma * noise + (1 - sigma) * clean``, the convention of the pinned
``FlowMatchEulerDiscreteScheduler.scale_noise``, and its target is ``noise - clean``. The loss
of a stream is the masked per-example MSE divided by the number of valid elements, averaged
over the batch; the joint loss averages the two stream losses with equal weights.

The native path computes in FP32. ``joint_flow_objective_oracle`` is an independent FP64
reference that takes the same predictions and returns analytic gradients, so row 27 can grade
recorded predictions against it.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from rl_engine.models.kandinsky.av_layout import (
    KANDINSKY_LITE_AUDIO_SPEC,
    KANDINSKY_LITE_VIDEO_SPEC,
)

STREAM_LOSS_WEIGHT = 0.5

# Valid-position axis of each channel-first stream latent: latent frames of
# ``[B, C, T, H, W]`` video and time steps of ``[B, C, L]`` audio.
_VALID_AXIS = {"video": 2, "audio": 2}
_STREAM_RANK = {"video": 5, "audio": 3}
# Row 03 owns the rank, channel and patch-divisibility contract of each latent.
_SHAPE_VALIDATORS = {
    "video": KANDINSKY_LITE_VIDEO_SPEC.validate_shape,
    "audio": KANDINSKY_LITE_AUDIO_SPEC.validate_channel_first_shape,
}


class ObjectiveError(ValueError):
    """Raised when objective inputs violate the row 26 contract."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ObjectiveError(message)


@dataclass(frozen=True)
class StreamInputs:
    """One stream's clean latent, noise, model prediction and valid-position mask.

    ``clean``, ``noise`` and ``prediction`` are channel-first latents: ``[B, 16, T, H, W]`` for
    video and ``[B, 40, L]`` for audio. ``valid_mask`` is a boolean ``[B, T]`` (video latent
    frames) or ``[B, L]`` (audio steps) tensor; ``None`` marks every position valid.
    """

    clean: torch.Tensor
    noise: torch.Tensor
    prediction: torch.Tensor
    valid_mask: torch.Tensor | None = None


@dataclass(frozen=True)
class StreamObjective:
    """Per-stream noised input, target and losses."""

    noised: torch.Tensor
    target: torch.Tensor
    per_example_loss: torch.Tensor
    loss: torch.Tensor
    valid_elements: tuple[int, ...]


@dataclass(frozen=True)
class JointFlowObjective:
    """Joint loss with its per-stream parts."""

    loss: torch.Tensor
    video: StreamObjective
    audio: StreamObjective


@dataclass(frozen=True)
class OracleStreamObjective(StreamObjective):
    """FP64 oracle stream result with the analytic gradient of the joint loss."""

    prediction_grad: torch.Tensor


@dataclass(frozen=True)
class OracleJointFlowObjective:
    """FP64 oracle joint loss with its per-stream parts."""

    loss: torch.Tensor
    video: OracleStreamObjective
    audio: OracleStreamObjective


def _validate_sigma(sigma: torch.Tensor) -> int:
    _require(isinstance(sigma, torch.Tensor), "sigma must be a torch.Tensor")
    _require(sigma.is_floating_point(), f"sigma must be floating point, got {sigma.dtype}")
    _require(sigma.dim() == 1, f"sigma must have shape [B], got {tuple(sigma.shape)}")
    _require(sigma.numel() > 0, "sigma must contain at least one example")
    _require(bool(torch.isfinite(sigma).all()), "sigma must be finite")
    _require(
        bool(((sigma >= 0) & (sigma <= 1)).all()),
        "sigma must lie in [0, 1]",
    )
    return sigma.shape[0]


def _validate_stream(stream: str, inputs: StreamInputs, batch: int, device: torch.device) -> None:
    _require(isinstance(inputs, StreamInputs), f"{stream} inputs must be StreamInputs")
    rank = _STREAM_RANK[stream]
    for field in ("clean", "noise", "prediction"):
        tensor = getattr(inputs, field)
        _require(isinstance(tensor, torch.Tensor), f"{stream} {field} must be a torch.Tensor")
        _require(
            tensor.is_floating_point(),
            f"{stream} {field} must be floating point, got {tensor.dtype}",
        )
        try:
            _SHAPE_VALIDATORS[stream](tuple(tensor.shape))
        except ValueError as exc:
            raise ObjectiveError(f"{stream} {field}: {exc}") from exc
        _require(
            tensor.shape[0] == batch,
            f"{stream} {field} batch {tensor.shape[0]} does not match sigma batch {batch}",
        )
        _require(tensor.device == device, f"{stream} {field} must be on {device}")
    shape = inputs.clean.shape
    _require(
        inputs.noise.shape == shape and inputs.prediction.shape == shape,
        f"{stream} clean, noise and prediction shapes must match, got "
        f"{tuple(shape)}, {tuple(inputs.noise.shape)} and {tuple(inputs.prediction.shape)}",
    )
    mask = inputs.valid_mask
    if mask is not None:
        _require(isinstance(mask, torch.Tensor), f"{stream} valid_mask must be a torch.Tensor")
        _require(mask.dtype == torch.bool, f"{stream} valid_mask must be bool, got {mask.dtype}")
        expected = (batch, shape[_VALID_AXIS[stream]])
        _require(
            tuple(mask.shape) == expected,
            f"{stream} valid_mask must have shape {expected}, got {tuple(mask.shape)}",
        )
        _require(mask.device == device, f"{stream} valid_mask must be on {device}")
    # Padded positions never reach the loss or the gradient, so only valid positions
    # must be finite.
    for field in ("clean", "noise", "prediction"):
        finite = torch.isfinite(getattr(inputs, field))
        if mask is not None:
            finite = finite | ~_broadcast_mask(stream, mask, rank)
        _require(bool(finite.all()), f"{stream} {field} must be finite at valid positions")


def _validate_inputs(sigma: torch.Tensor, video: StreamInputs, audio: StreamInputs) -> None:
    batch = _validate_sigma(sigma)
    for stream, inputs in (("video", video), ("audio", audio)):
        _validate_stream(stream, inputs, batch, sigma.device)


def _broadcast_mask(stream: str, mask: torch.Tensor, rank: int) -> torch.Tensor:
    """Reshape a ``[B, N]`` mask so it broadcasts over its stream latent."""
    shape = [mask.shape[0]] + [1] * (rank - 1)
    shape[_VALID_AXIS[stream]] = mask.shape[1]
    return mask.reshape(shape)


def _valid_elements(stream: str, inputs: StreamInputs) -> tuple[int, ...]:
    shape = inputs.clean.shape
    batch = shape[0]
    axis = _VALID_AXIS[stream]
    per_position = 1
    for dim, size in enumerate(shape[1:], start=1):
        if dim != axis:
            per_position *= size
    if inputs.valid_mask is None:
        positions = [shape[axis]] * batch
    else:
        positions = [int(count) for count in inputs.valid_mask.sum(dim=1).tolist()]
    counts = tuple(count * per_position for count in positions)
    for index, count in enumerate(counts):
        _require(
            count > 0,
            f"{stream} example {index} has no valid elements; empty streams are rejected",
        )
    return counts


def _native_stream(
    stream: str,
    inputs: StreamInputs,
    sigma: torch.Tensor,
) -> StreamObjective:
    dtype = torch.float32
    rank = _STREAM_RANK[stream]
    clean = inputs.clean.to(dtype)
    noise = inputs.noise.to(dtype)
    sigma_b = sigma.to(dtype).reshape([-1] + [1] * (rank - 1))
    noised = sigma_b * noise + (1.0 - sigma_b) * clean
    target = noise - clean
    diff = inputs.prediction.to(dtype) - target
    if inputs.valid_mask is not None:
        # Select before squaring so padded positions get exactly zero gradient.
        mask = _broadcast_mask(stream, inputs.valid_mask, rank)
        diff = torch.where(mask, diff, torch.zeros((), dtype=dtype, device=diff.device))
    counts = _valid_elements(stream, inputs)
    squared_sum = diff.square().sum(dim=tuple(range(1, rank)))
    denominator = torch.tensor(counts, dtype=dtype, device=squared_sum.device)
    per_example = squared_sum / denominator
    return StreamObjective(
        noised=noised,
        target=target,
        per_example_loss=per_example,
        loss=per_example.mean(),
        valid_elements=counts,
    )


def joint_flow_objective(
    sigma: torch.Tensor,
    video: StreamInputs,
    audio: StreamInputs,
) -> JointFlowObjective:
    """Native FP32 joint flow-matching loss.

    ``sigma`` is the shared ``[B]`` noise level; ``video`` and ``audio`` carry independent
    noise. Gradients flow to both predictions through autograd.
    """
    _validate_inputs(sigma, video, audio)
    video_result = _native_stream("video", video, sigma)
    audio_result = _native_stream("audio", audio, sigma)
    loss = STREAM_LOSS_WEIGHT * video_result.loss + STREAM_LOSS_WEIGHT * audio_result.loss
    return JointFlowObjective(loss=loss, video=video_result, audio=audio_result)


def _oracle_stream(
    stream: str,
    inputs: StreamInputs,
    sigma: torch.Tensor,
) -> OracleStreamObjective:
    dtype = torch.float64
    clean = inputs.clean.detach().to(device="cpu", dtype=dtype)
    noise = inputs.noise.detach().to(device="cpu", dtype=dtype)
    prediction = inputs.prediction.detach().to(device="cpu", dtype=dtype)
    sigma64 = sigma.detach().to(device="cpu", dtype=dtype)
    batch = clean.shape[0]
    axis = _VALID_AXIS[stream]
    if inputs.valid_mask is None:
        positions = [list(range(clean.shape[axis]))] * batch
    else:
        mask = inputs.valid_mask.detach().to("cpu")
        positions = [torch.nonzero(mask[b]).flatten().tolist() for b in range(batch)]

    noised = torch.empty_like(clean)
    target = torch.empty_like(clean)
    grad = torch.zeros_like(clean)
    per_example = torch.empty(batch, dtype=dtype)
    counts = []
    # Loss = 0.5 * mean_b(stream_b); d/dpred of stream_b = 2 * (pred - target) / count_b.
    grad_scale = STREAM_LOSS_WEIGHT / batch
    for b in range(batch):
        s = sigma64[b]
        noised[b] = s * noise[b] + (1.0 - s) * clean[b]
        target[b] = noise[b] - clean[b]
        valid = torch.tensor(positions[b], dtype=torch.long)
        residual = prediction[b].index_select(axis - 1, valid) - target[b].index_select(
            axis - 1, valid
        )
        count = residual.numel()
        _require(
            count > 0,
            f"{stream} example {b} has no valid elements; empty streams are rejected",
        )
        counts.append(count)
        per_example[b] = residual.square().sum() / count
        grad[b].index_copy_(axis - 1, valid, residual * (2.0 * grad_scale / count))
    return OracleStreamObjective(
        noised=noised,
        target=target,
        per_example_loss=per_example,
        loss=per_example.sum() / batch,
        valid_elements=tuple(counts),
        prediction_grad=grad,
    )


def joint_flow_objective_oracle(
    sigma: torch.Tensor,
    video: StreamInputs,
    audio: StreamInputs,
) -> OracleJointFlowObjective:
    """Independent CPU FP64 reference for :func:`joint_flow_objective`.

    Inputs are upcast exactly from their stored dtype, each example is reduced separately over
    its valid positions only, and ``prediction_grad`` is the analytic gradient of the joint loss
    with respect to each stream's prediction.
    """
    _validate_inputs(sigma, video, audio)
    video_result = _oracle_stream("video", video, sigma)
    audio_result = _oracle_stream("audio", audio, sigma)
    loss = STREAM_LOSS_WEIGHT * video_result.loss + STREAM_LOSS_WEIGHT * audio_result.loss
    return OracleJointFlowObjective(loss=loss, video=video_result, audio=audio_result)
