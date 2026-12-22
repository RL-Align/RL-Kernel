# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""CPU tests for the Kandinsky joint flow-matching objective and its FP64 oracle."""

from __future__ import annotations

from dataclasses import replace

import pytest
import torch

from rl_engine.contracts.numerical import load_contract, resolve_tolerance
from rl_engine.models.kandinsky.objective import (
    STREAM_LOSS_WEIGHT,
    ObjectiveError,
    StreamInputs,
    joint_flow_objective,
    joint_flow_objective_oracle,
)

_CONTRACT = load_contract()


def _ws1_tol(judgment: str, op_class: str, dtype: torch.dtype) -> dict[str, float]:
    """WS1 tier from the shared contract; no row-private thresholds."""
    spec = resolve_tolerance(_CONTRACT, judgment=judgment, op_class=op_class, dtype=dtype)
    return {"atol": spec.atol, "rtol": spec.rtol}


# Noising and targets are elementwise; losses and their gradients are reductions.
ELEMENTWISE_TOL = _ws1_tol("forward_accuracy", "elementwise", torch.float32)
REDUCTION_TOL = _ws1_tol("forward_accuracy", "reduction", torch.float32)
REDUCTION_GRAD_TOL = _ws1_tol("gradient_accuracy", "reduction", torch.float32)
# Autograd rounds the gradient back to a BF16 prediction's dtype.
BF16_REDUCTION_GRAD_TOL = _ws1_tol("gradient_accuracy", "reduction", torch.bfloat16)

VIDEO_SHAPE = (2, 16, 5, 4, 6)
AUDIO_SHAPE = (2, 40, 9)
# Unequal valid lengths between examples and between modalities.
VIDEO_VALID_FRAMES = (5, 3)
AUDIO_VALID_STEPS = (4, 9)


def _length_mask(lengths: tuple[int, ...], size: int) -> torch.Tensor:
    return torch.arange(size).unsqueeze(0) < torch.tensor(lengths).unsqueeze(1)


def _fixture(
    *,
    seed: int = 0,
    prediction_dtype: torch.dtype = torch.float32,
    masked: bool = True,
) -> tuple[torch.Tensor, StreamInputs, StreamInputs]:
    generator = torch.Generator().manual_seed(seed)

    def randn(shape: tuple[int, ...]) -> torch.Tensor:
        # Standard normal values keep every reference tensor near RMS 1 (RFC section 3, rule 1).
        return torch.randn(shape, generator=generator, dtype=torch.float32)

    sigma = torch.tensor([0.25, 0.8], dtype=torch.float32)
    video = StreamInputs(
        clean=randn(VIDEO_SHAPE),
        noise=randn(VIDEO_SHAPE),
        prediction=randn(VIDEO_SHAPE).to(prediction_dtype),
        valid_mask=_length_mask(VIDEO_VALID_FRAMES, VIDEO_SHAPE[2]) if masked else None,
    )
    audio = StreamInputs(
        clean=randn(AUDIO_SHAPE),
        noise=randn(AUDIO_SHAPE),
        prediction=randn(AUDIO_SHAPE).to(prediction_dtype),
        valid_mask=_length_mask(AUDIO_VALID_STEPS, AUDIO_SHAPE[2]) if masked else None,
    )
    return sigma, video, audio


def _with_grad(inputs: StreamInputs) -> StreamInputs:
    return replace(inputs, prediction=inputs.prediction.detach().clone().requires_grad_(True))


def _native_with_grads(sigma, video, audio):
    video = _with_grad(video)
    audio = _with_grad(audio)
    result = joint_flow_objective(sigma, video, audio)
    result.loss.backward()
    return result, video.prediction.grad, audio.prediction.grad


def _assert_close(candidate: torch.Tensor, reference: torch.Tensor, tol: dict) -> None:
    torch.testing.assert_close(candidate.detach().to(torch.float64), reference, **tol)


def _assert_rms1_close(candidate: torch.Tensor, reference: torch.Tensor, tol: dict) -> None:
    """Compare after scaling both by the reference RMS so a fixed atol cannot hide errors."""
    scale = reference.square().mean().sqrt()
    assert scale > 0
    _assert_close(candidate.detach().to(torch.float64) / scale, reference / scale, tol)


def _rms1_mismatch(candidate: torch.Tensor, reference: torch.Tensor, tol: dict) -> bool:
    try:
        _assert_rms1_close(candidate, reference, tol)
    except AssertionError:
        return True
    return False


@pytest.mark.parametrize("prediction_dtype", [torch.float32, torch.bfloat16])
def test_native_matches_fp64_oracle_with_unequal_valid_lengths(prediction_dtype):
    sigma, video, audio = _fixture(prediction_dtype=prediction_dtype)
    native, video_grad, audio_grad = _native_with_grads(sigma, video, audio)
    oracle = joint_flow_objective_oracle(sigma, video, audio)

    for stream, grad in (("video", video_grad), ("audio", audio_grad)):
        got = getattr(native, stream)
        want = getattr(oracle, stream)
        assert got.valid_elements == want.valid_elements
        _assert_close(got.noised, want.noised, ELEMENTWISE_TOL)
        _assert_close(got.target, want.target, ELEMENTWISE_TOL)
        _assert_close(got.per_example_loss, want.per_example_loss, REDUCTION_TOL)
        _assert_close(got.loss, want.loss, REDUCTION_TOL)
        assert grad.dtype == prediction_dtype
        grad_tol = (
            REDUCTION_GRAD_TOL if prediction_dtype == torch.float32 else BF16_REDUCTION_GRAD_TOL
        )
        _assert_rms1_close(grad, want.prediction_grad, grad_tol)
    _assert_close(native.loss, oracle.loss, REDUCTION_TOL)


def test_valid_element_counts_follow_masks():
    sigma, video, audio = _fixture()
    result = joint_flow_objective(sigma, video, audio)

    per_frame = VIDEO_SHAPE[1] * VIDEO_SHAPE[3] * VIDEO_SHAPE[4]
    assert result.video.valid_elements == tuple(n * per_frame for n in VIDEO_VALID_FRAMES)
    assert result.audio.valid_elements == tuple(n * AUDIO_SHAPE[1] for n in AUDIO_VALID_STEPS)


def test_oracle_gradient_matches_fp64_autograd():
    sigma, video, audio = _fixture()
    oracle = joint_flow_objective_oracle(sigma, video, audio)

    def stream_loss(inputs: StreamInputs, prediction: torch.Tensor, axis: int) -> torch.Tensor:
        target = inputs.noise.double() - inputs.clean.double()
        mask_shape = [prediction.shape[0]] + [1] * (prediction.dim() - 1)
        mask_shape[axis] = prediction.shape[axis]
        mask = inputs.valid_mask.reshape(mask_shape).expand_as(prediction).double()
        per_example = ((prediction - target) * mask).square().flatten(1).sum(1)
        return (per_example / mask.flatten(1).sum(1)).mean()

    video_pred = video.prediction.double().requires_grad_(True)
    audio_pred = audio.prediction.double().requires_grad_(True)
    loss = STREAM_LOSS_WEIGHT * stream_loss(
        video, video_pred, 2
    ) + STREAM_LOSS_WEIGHT * stream_loss(audio, audio_pred, 2)
    loss.backward()

    torch.testing.assert_close(oracle.loss, loss.detach(), rtol=1e-12, atol=0)
    torch.testing.assert_close(oracle.video.prediction_grad, video_pred.grad, rtol=1e-12, atol=0)
    torch.testing.assert_close(oracle.audio.prediction_grad, audio_pred.grad, rtol=1e-12, atol=0)


def test_noising_follows_pinned_scale_noise_convention():
    _, video, audio = _fixture(masked=False)
    for value in (0.0, 1.0, 0.3):
        sigma = torch.full((2,), value, dtype=torch.float32)
        result = joint_flow_objective(sigma, video, audio)
        expected = value * video.noise + (1.0 - value) * video.clean
        torch.testing.assert_close(result.video.noised, expected, rtol=0, atol=0)
        torch.testing.assert_close(result.video.target, video.noise - video.clean, rtol=0, atol=0)

    sigma = torch.tensor([0.0, 1.0], dtype=torch.float32)
    result = joint_flow_objective(sigma, video, audio)
    torch.testing.assert_close(result.audio.noised[0], audio.clean[0], rtol=0, atol=0)
    torch.testing.assert_close(result.audio.noised[1], audio.noise[1], rtol=0, atol=0)


def test_streams_are_averaged_with_equal_weights():
    sigma, video, audio = _fixture()
    result = joint_flow_objective(sigma, video, audio)

    assert STREAM_LOSS_WEIGHT == 0.5
    torch.testing.assert_close(result.video.loss, result.video.per_example_loss.mean())
    torch.testing.assert_close(result.audio.loss, result.audio.per_example_loss.mean())
    torch.testing.assert_close(result.loss, 0.5 * result.video.loss + 0.5 * result.audio.loss)


@pytest.mark.parametrize("pad_value", [1e4, float("nan"), float("inf"), float("-inf")])
def test_padded_positions_change_neither_loss_nor_gradient(pad_value):
    sigma, video, audio = _fixture()
    baseline, base_video_grad, base_audio_grad = _native_with_grads(sigma, video, audio)
    base_oracle = joint_flow_objective_oracle(sigma, video, audio)

    def poison(inputs: StreamInputs, axis: int) -> StreamInputs:
        mask_shape = [inputs.clean.shape[0]] + [1] * (inputs.clean.dim() - 1)
        mask_shape[axis] = inputs.clean.shape[axis]
        padded = ~inputs.valid_mask.reshape(mask_shape).expand_as(inputs.clean)
        fields = {}
        for name in ("clean", "noise", "prediction"):
            tensor = getattr(inputs, name).clone()
            tensor[padded] = pad_value
            fields[name] = tensor
        return replace(inputs, **fields)

    poisoned_video = poison(video, 2)
    poisoned_audio = poison(audio, 2)
    poisoned, video_grad, audio_grad = _native_with_grads(sigma, poisoned_video, poisoned_audio)

    assert torch.equal(poisoned.loss, baseline.loss)
    assert torch.equal(poisoned.video.per_example_loss, baseline.video.per_example_loss)
    assert torch.equal(poisoned.audio.per_example_loss, baseline.audio.per_example_loss)
    assert torch.equal(video_grad, base_video_grad)
    assert torch.equal(audio_grad, base_audio_grad)
    assert torch.count_nonzero(video_grad[1, :, VIDEO_VALID_FRAMES[1] :]) == 0
    assert torch.count_nonzero(audio_grad[0, :, AUDIO_VALID_STEPS[0] :]) == 0

    oracle = joint_flow_objective_oracle(sigma, poisoned_video, poisoned_audio)
    assert torch.equal(oracle.loss, base_oracle.loss)
    assert torch.equal(oracle.video.prediction_grad, base_oracle.video.prediction_grad)
    assert torch.equal(oracle.audio.prediction_grad, base_oracle.audio.prediction_grad)


def test_all_true_mask_matches_no_mask():
    sigma, video, audio = _fixture(masked=False)
    unmasked = joint_flow_objective(sigma, video, audio)
    full_video = replace(
        video, valid_mask=torch.ones(VIDEO_SHAPE[0], VIDEO_SHAPE[2], dtype=torch.bool)
    )
    full_audio = replace(
        audio, valid_mask=torch.ones(AUDIO_SHAPE[0], AUDIO_SHAPE[2], dtype=torch.bool)
    )
    masked = joint_flow_objective(sigma, full_video, full_audio)

    assert torch.equal(unmasked.loss, masked.loss)


def test_repeat_and_batch_split_are_byte_equal():
    sigma, video, audio = _fixture()
    first = joint_flow_objective(sigma, video, audio)
    second = joint_flow_objective(sigma, video, audio)
    assert torch.equal(first.loss, second.loss)
    assert torch.equal(first.video.per_example_loss, second.video.per_example_loss)

    def take(inputs: StreamInputs, index: int) -> StreamInputs:
        return StreamInputs(
            clean=inputs.clean[index : index + 1],
            noise=inputs.noise[index : index + 1],
            prediction=inputs.prediction[index : index + 1],
            valid_mask=inputs.valid_mask[index : index + 1],
        )

    for index in range(2):
        single = joint_flow_objective(
            sigma[index : index + 1], take(video, index), take(audio, index)
        )
        assert torch.equal(single.video.per_example_loss[0], first.video.per_example_loss[index])
        assert torch.equal(single.audio.per_example_loss[0], first.audio.per_example_loss[index])


def test_sensitivity_shared_noise_across_modalities_fails_oracle():
    sigma, video, audio = _fixture()
    oracle = joint_flow_objective_oracle(sigma, video, audio)

    # Reuse the video noise draw for audio instead of an independent draw.
    shared = video.noise.flatten()[: audio.noise.numel()].reshape(audio.noise.shape)
    native, _, audio_grad = _native_with_grads(sigma, video, replace(audio, noise=shared))

    assert _rms1_mismatch(native.audio.target, oracle.audio.target, ELEMENTWISE_TOL)
    assert _rms1_mismatch(audio_grad, oracle.audio.prediction_grad, REDUCTION_GRAD_TOL)
    with pytest.raises(AssertionError):
        _assert_close(native.loss, oracle.loss, REDUCTION_TOL)


def test_sensitivity_mean_over_padded_rows_fails_oracle():
    sigma, video, audio = _fixture()
    oracle = joint_flow_objective_oracle(sigma, video, audio)

    target = video.noise - video.clean
    mask = video.valid_mask.reshape(VIDEO_SHAPE[0], 1, VIDEO_SHAPE[2], 1, 1)
    padded_mean = ((video.prediction - target) * mask).square().flatten(1).mean(1)

    with pytest.raises(AssertionError):
        _assert_close(padded_mean, oracle.video.per_example_loss, REDUCTION_TOL)


@pytest.mark.parametrize("objective", [joint_flow_objective, joint_flow_objective_oracle])
def test_empty_stream_is_rejected(objective):
    sigma, video, audio = _fixture()
    mask = audio.valid_mask.clone()
    mask[1] = False

    with pytest.raises(ObjectiveError, match="audio example 1 has no valid elements"):
        objective(sigma, video, replace(audio, valid_mask=mask))


def _replace_stream_fn(stream: str, changes):
    def mutate(sigma, video, audio):
        if stream == "video":
            return sigma, replace(video, **changes(video)), audio
        return sigma, video, replace(audio, **changes(audio))

    return mutate


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda s, v, a: (torch.tensor([0.25, 1.5]), v, a), r"sigma must lie in \[0, 1\]"),
        (lambda s, v, a: (torch.tensor([-0.1, 0.5]), v, a), r"sigma must lie in \[0, 1\]"),
        (lambda s, v, a: (torch.tensor([float("nan"), 0.5]), v, a), "sigma must be finite"),
        (lambda s, v, a: (s.reshape(2, 1), v, a), r"sigma must have shape \[B\]"),
        (lambda s, v, a: (torch.tensor([1, 0]), v, a), "sigma must be floating point"),
        (lambda s, v, a: (s[:1], v, a), "video clean batch 2 does not match sigma batch 1"),
        (
            _replace_stream_fn("video", lambda v: {"noise": v.noise[:, :, :4]}),
            "video clean, noise and prediction shapes must match",
        ),
        (
            _replace_stream_fn("audio", lambda a: {"clean": a.clean[:, :39]}),
            "audio clean: audio channels must be 40",
        ),
        (
            _replace_stream_fn("video", lambda v: {"prediction": v.prediction[..., :5]}),
            "video prediction: .* is not divisible by patch_size",
        ),
        (
            _replace_stream_fn("audio", lambda a: {"prediction": a.prediction.long()}),
            "audio prediction must be floating point",
        ),
        (
            _replace_stream_fn("video", lambda v: {"clean": v.clean.flatten(3)}),
            "video clean: video latent shape must be a 5D shape",
        ),
        (
            _replace_stream_fn(
                "audio",
                lambda a: {
                    "prediction": a.prediction.index_fill(2, torch.tensor([0]), float("inf"))
                },
            ),
            "audio prediction must be finite",
        ),
        (
            _replace_stream_fn("video", lambda v: {"valid_mask": v.valid_mask.float()}),
            "video valid_mask must be bool",
        ),
        (
            _replace_stream_fn("audio", lambda a: {"valid_mask": a.valid_mask[:, :5]}),
            r"audio valid_mask must have shape \(2, 9\)",
        ),
    ],
)
def test_invalid_inputs_are_rejected(mutate, message):
    sigma, video, audio = mutate(*_fixture())

    with pytest.raises(ObjectiveError, match=message):
        joint_flow_objective(sigma, video, audio)
