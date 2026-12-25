# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""CPU tests for the LTX-2.5 joint training objective (RFC #1208 row 25).

An FP64 oracle grades the values and the gradients. The ``REFERENCE`` values come from the pinned
trainer and are compared anywhere. To also run that trainer on the sealed batch, set ``LTX2_REF``
as for row 05's tests and install the dependencies of ltx-trainer.
"""

from __future__ import annotations

import math
import os
import re
from dataclasses import fields, replace
from unittest.mock import Mock

import pytest
import torch

from rl_engine.models.ltx.evidence import TensorRecord
from rl_engine.models.ltx.layout import audio_positions, video_positions
from rl_engine.models.ltx.objective import (
    ObjectiveError,
    SealedBatch,
    SealedStream,
    joint_loss,
    noised_latent,
    stream_loss,
    training_sigma,
)
from rl_engine.models.ltx.schedule import token_shift
from tests.models.ltx.test_guidance_branch_plan import ltx_ref  # noqa: F401
from tests.models.ltx.test_multimodal_guidance_combine import _same_bits, _tier_ratio, _tier_ratios
from tests.models.ltx.test_native_euler_schedule import _pattern

# The training grid of the RFC, 384 x 256 with 49 frames. The trainer's preprocessing makes 52
# audio tokens for it, one more than a rollout of that length has.
VIDEO, AUDIO = (4, 128, 7, 8, 12), (4, 8, 52, 16)
# Denoised tokens of each sample. The audio of the last one is fully masked.
TOKENS = {"video": (672, 576, 96, 672), "audio": (52, 52, 20, 0)}

# The normal, uniform and branch draws of four samples, and the token count of their video. They
# reach the reflection below 0 and below epsilon, the clamp at 1 and the edge of the uniform branch.
DRAWS = (
    (torch.tensor([[0.3, -3.0, 3.5, 0.3], [0.25, 0.25, 0.25, 0.25], [0.5, 0.2, 0.9, 0.1]]), 672),
    (torch.tensor([[-1.2, 0.8, 1.6, -2.575], [0.0, 0.7, 0.9, 0.4], [0.05, 0.6, 0.11, 0.3]]), 6144),
)
REFERENCE_SIGMAS = (
    (0.728914201259613, 0.05711815878748894, 1.0, 0.25075000524520874),
    (0.0010000000474974513, 0.9456182718276978, 0.9786198139190674, 0.001556072966195643),
)
# Digest prefixes of the noised latents, and the losses of each sample, with the first sigmas.
REFERENCE_DIGESTS = {"video": "d11005fd9d5c171f", "audio": "c9a8c1cf40795dfb"}
REFERENCE_LOSSES = {
    "video": (2.734434127807617, 3.474632978439331, 4.878809928894043, 6.946974754333496),
    "audio": (2.5360493659973145, 3.077165365219116, 4.311100482940674, 0.0),
}


def _make_stream(shape, tokens, salt, dtype):
    """Each sample denoises its last ``tokens`` tokens."""
    total = math.prod(shape[1:]) // 128
    denoised = torch.arange(total) >= total - torch.tensor(tokens)[:, None]
    latent, noise = _pattern(shape, salt), _pattern((4, total, 128), salt + 1)
    mask, text_features = denoised[..., None].float(), _pattern((4, 6, 5), salt + 2)
    return SealedStream(latent.to(dtype), noise.to(dtype), mask, text_features)


@pytest.fixture
def batch():
    draws, num_tokens = DRAWS[0]
    return SealedBatch(
        video=_make_stream(VIDEO, TOKENS["video"], 1, torch.bfloat16),
        audio=_make_stream(AUDIO, TOKENS["audio"], 11, torch.float32),
        text_mask=torch.arange(6) >= torch.tensor([[0], [2], [3], [5]]),
        sigma=training_sigma(*draws, num_tokens),
        fps=24.0,
    )


@pytest.fixture
def predictions():
    """BF16 values that were upcast, as in training, with an error that grows with the sample."""
    scale = torch.tensor([0.5, 1.0, 1.5, 2.0], dtype=torch.bfloat16).view(-1, 1, 1)
    return {
        "video_prediction": (_pattern((4, 672, 128), 21) * scale).float(),
        "audio_prediction": (_pattern((4, 52, 128), 22) * scale).float(),
    }


def _make_sample(batch, index):
    """The batch of a rank that holds one sample."""
    part = slice(index, index + 1)
    video, audio = (
        SealedStream(*(getattr(stream, field.name)[part] for field in fields(stream)))
        for stream in (batch.video, batch.audio)
    )
    return SealedBatch(video, audio, batch.text_mask[part], batch.sigma[part], batch.fps)


def _oracle_sigma(normal, uniform, branch, num_tokens):
    """``branch`` tells whether the sample takes the logit-normal value."""
    shift = 0.95 + 1.1 * (num_tokens - 1024) / 3072
    value, low, high = (1 / (1 + math.exp(-shift - z)) for z in (normal, -2.5758, 3.0902))
    stretched = (value - low) / (high - low)
    stretched = stretched if stretched >= 1e-3 else 2e-3 - stretched
    return min(stretched, 1.0) if branch else uniform + 1e-3 * (1 - uniform)


def _oracle_loss(stream, prediction):
    """Select each sample's denoised tokens by indexing and score them in FP64."""
    clean = stream.latent.movedim(1, -1 if stream.latent.ndim == 5 else 2)
    target = stream.noise.double() - clean.reshape(stream.noise.shape).double()
    error = prediction.double() - target.to(stream.noise.dtype)  # rounded as the latent
    losses = []
    for sample, mask in zip(error, stream.denoise_mask):
        active = sample[mask[:, 0] == 1]
        losses.append(active.square().sum() / max(active.numel(), 1))
    return torch.stack(losses)


@pytest.mark.parametrize("case", range(len(DRAWS)))
def test_sigma_draws(case):
    draws, num_tokens = DRAWS[case]
    with torch.device("meta"):  # sigma is on the device of the draws, not on the default one
        sigma = training_sigma(*draws, num_tokens)
    assert tuple(sigma.tolist()) == REFERENCE_SIGMAS[case]
    samples = zip(*draws[:2].tolist(), draws[2] > 0.1)
    oracle = [_oracle_sigma(*sample, num_tokens) for sample in samples]
    assert _tier_ratio(sigma, torch.tensor(oracle, dtype=torch.float64), "elementwise") <= 1


def test_noising(batch):
    for name, digest in REFERENCE_DIGESTS.items():
        stream = getattr(batch, name)
        noised = noised_latent(stream, batch.sigma)
        assert TensorRecord.capture(noised, name=name, layout="BTC").sha256[:16] == digest


@pytest.mark.parametrize("index, name", ((0, "video"), (1, "audio")))
def test_loss_tier(batch, predictions, index, name):
    key = f"{name}_prediction"

    def loss(inputs):
        return joint_loss(batch, **{**predictions, **inputs})[index]

    def oracle(inputs):
        return _oracle_loss(getattr(batch, name), inputs[key])

    inputs = {key: predictions[key]}
    ratios = _tier_ratios(loss, oracle, inputs, torch.ones(4), "reduction")
    assert all(ratio <= 1 for ratio in ratios.values()), ratios
    reference = torch.tensor(REFERENCE_LOSSES[name], dtype=torch.float64)
    assert _tier_ratio(loss({}), reference, "reduction") <= 1


def test_masked_stream(batch, predictions):
    prediction = predictions["audio_prediction"].requires_grad_()
    loss = stream_loss(batch.audio, prediction)
    loss.sum().backward()
    assert loss[3] == 0 and not prediction.grad[3].any()


def test_shared_noise_fails(batch, predictions):
    prediction = predictions["audio_prediction"]
    shared = replace(batch.audio, noise=batch.video.noise[:, :52].float())
    expected = _oracle_loss(batch.audio, prediction)
    assert _tier_ratio(stream_loss(shared, prediction), expected, "reduction") > 1


def test_equal_sample_weights(batch, predictions):
    video, audio, loss = joint_loss(batch, **predictions)
    pairs = zip((batch.video, batch.audio), predictions.values())
    expected = sum(_oracle_loss(*pair) for pair in pairs).mean()
    assert _tier_ratio(loss, expected, "reduction") <= 1
    ranks = [  # with one sample each
        joint_loss(_make_sample(batch, i), *(p[i : i + 1] for p in predictions.values()))[2]
        for i in range(4)
    ]
    assert _tier_ratio(torch.stack(ranks).mean(), expected, "reduction") <= 1
    by_tokens = sum(
        (losses * torch.tensor(tokens)).sum() / sum(tokens)
        for losses, tokens in zip((video, audio), TOKENS.values())
    )
    assert _tier_ratio(by_tokens, expected, "reduction") > 1


def test_rejected_format(batch):
    video, first, prediction = batch.video, _make_sample(batch, 0), torch.zeros(4, 672, 128)
    noise, mask, sigma = video.noise, video.denoise_mask, batch.sigma
    for name, valid, invalid, use in (
        ("noise", noise, noise.float(), lambda x: replace(video, noise=x)),
        ("noise", noise, noise[:, :1], lambda x: replace(video, noise=x)),
        ("denoise_mask", mask, mask.double(), lambda x: replace(video, denoise_mask=x)),
        ("denoise_mask", mask, mask[..., 0], lambda x: replace(video, denoise_mask=x)),
        ("sigma", sigma, sigma.double(), lambda x: replace(batch, sigma=x)),
        ("sigma", sigma[:1], sigma, lambda x: replace(batch, sigma=x, video=first.video)),
        ("sigma", sigma[:1], sigma, lambda x: replace(batch, sigma=x, audio=first.audio)),
        ("prediction", prediction, prediction.bfloat16(), lambda x: stream_loss(video, x)),
        ("prediction", prediction, prediction[:, :1], lambda x: stream_loss(video, x)),
    ):
        expected, received = (f"{x.dtype} {tuple(x.shape)}" for x in (valid, invalid))
        message = f"{name} must be {expected}, got {received}"
        with pytest.raises(ObjectiveError, match=f"^{re.escape(message)}$"):
            use(invalid)


@pytest.fixture
def trainer_path(ltx_ref, monkeypatch):  # noqa: F811
    monkeypatch.syspath_prepend(f"{os.environ['LTX2_REF']}/packages/ltx-trainer/src")


def _supply_draws(monkeypatch, draws, noise=()):
    """Give the reference these values where it draws, in its own order."""
    normal, uniform, branch = draws
    # The last two are the draws of the mask conditions. A zero applies the mask to its sample.
    uniforms = [uniform, branch, torch.zeros(4), torch.zeros(4)]
    for name, values in (("randn", [normal]), ("rand", uniforms), ("randn_like", noise)):
        monkeypatch.setattr(torch, name, Mock(side_effect=values))


def test_live_reference_sigma(trainer_path, monkeypatch):
    from ltx_trainer.timestep_samplers import ShiftedLogitNormalTimestepSampler

    sampler = ShiftedLogitNormalTimestepSampler()
    for (draws, num_tokens), reference in zip(DRAWS, REFERENCE_SIGMAS):
        assert token_shift(num_tokens) == sampler._get_shift_for_sequence_length(num_tokens)
        _supply_draws(monkeypatch, draws)
        assert tuple(sampler.sample(4, num_tokens).tolist()) == reference


def _trainer_batch(batch):
    """What the loss path reads of a dataset batch. Its masks mark the clean tokens."""
    frames, height, width = batch.video.latent.shape[2:]
    grid = {"num_frames": frames, "height": height, "width": width, "fps": batch.fps}
    return {
        "video_latents": {"latents": batch.video.latent, **grid},
        "audio_latents": {"latents": batch.audio.latent},
        "conditions": {
            "video_prompt_embeds": batch.video.text_features,
            "audio_prompt_embeds": batch.audio.text_features,
            "prompt_attention_mask": batch.text_mask,
        },
        "video_masks": {"mask": 1 - batch.video.denoise_mask},
        "audio_masks": {"mask": 1 - batch.audio.denoise_mask},
    }


class _Transformer(torch.nn.Module):
    """Returns fixed predictions and keeps the inputs of the call."""

    def __init__(self, predictions):
        super().__init__()
        self.predictions = predictions

    def forward(self, **inputs):
        self.inputs = inputs
        return self.predictions


@pytest.mark.parametrize("dtype", (torch.bfloat16, torch.float32))
def test_live_reference_step(trainer_path, monkeypatch, tmp_path, batch, predictions, dtype):
    """Run the pinned loss path from the draws to the gradients, with stand-ins for its models.

    The real transformer returns BF16, which Accelerate upcasts. FP32 predictions pass through it
    unchanged and show every bit of their gradients.
    """
    from accelerate import Accelerator
    from ltx_trainer.training_strategies.flexible.config import FlexibleStrategyConfig
    from ltx_trainer.training_strategies.flexible.strategy import FlexibleStrategy
    from ltx_trainer.training_strategies.types import ModelBundle

    streams = {
        name: {
            "is_generated": True,
            "latents_dir": f"{name}_latents",
            "conditions": [{"type": "mask", "mask_dir": f"{name}_masks"}],
        }
        for name in TOKENS
    }
    paths = {"model": {"model_path": tmp_path}, "data": {"preprocessed_data_root": str(tmp_path)}}
    strategy = FlexibleStrategy(FlexibleStrategyConfig(**paths, **streams, lora={}))
    connectors = Mock(create_embeddings=lambda *features: features)
    accelerator = Accelerator(mixed_precision="bf16", cpu=True)

    outputs = [prediction.to(dtype).requires_grad_() for prediction in predictions.values()]
    losses = joint_loss(batch, *(output.float() for output in outputs))
    for scored in ((0,), (1,), (0, 1)):  # each stream alone, then both
        transformer = _Transformer([outputs[i] if i in scored else None for i in range(2)])
        models = ModelBundle(
            {"transformer": accelerator.prepare(transformer), "embeddings_processor": connectors}
        )
        _supply_draws(monkeypatch, DRAWS[0][0], [batch.video.noise, batch.audio.noise])
        reference, _ = strategy._compute_loss(_trainer_batch(batch), models)
        assert _same_bits(sum(losses[i] for i in scored), reference)
        if len(scored) == 1:
            assert tuple(reference.tolist()) == list(REFERENCE_LOSSES.values())[scored[0]]
    scalars = losses[2], reference.mean()  # the mean is that of ``TrainingStrategy.train_step``
    for own, pinned in zip(*(torch.autograd.grad(scalar, outputs) for scalar in scalars)):
        assert own.dtype == dtype and _same_bits(own, pinned)

    calls = transformer.inputs
    for name in TOKENS:
        stream, call = getattr(batch, name), calls[name]
        assert _same_bits(call.latent, noised_latent(stream, batch.sigma))
        timesteps = stream.denoise_mask * batch.sigma.view(-1, 1, 1)
        assert _same_bits(call.timesteps.per_token(), timesteps)
        assert _same_bits(call.sigma, batch.sigma)
        assert _same_bits(call.context, stream.text_features)
        assert torch.equal(call.context_mask[:, 0, 0] == 0, batch.text_mask)  # additive mask
    first_frame = (torch.arange(672) < 8 * 12).float().view(-1, 1)
    assert torch.equal(calls["video"].keyframes_mask, first_frame.expand(4, -1, -1))
    positions = video_positions(batch.video.latent.shape, batch.fps, device="cpu")
    assert _same_bits(calls["video"].positions, positions)
    positions = audio_positions(batch.audio.latent.shape, device="cpu")
    assert _same_bits(calls["audio"].positions, positions)
