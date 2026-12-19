# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""SANA-Video 2.5 base sigma schedule, noise and re-noise update (RFC #1177 row 04).

Mirrors ``sample_av`` without guidance, from ``diffusion/scheduler/sana_video25_sampler.py``
at NVlabs/Sana@21146e6d9b154bb9e5821d8c8f4f22afec7746d6 (git blob d8b981ac). Operand order
and the python-float sigma scalars are upstream's; reassociating them breaks byte equality.
One deliberate difference: the clock and all noise are float32 explicitly, where upstream
inherits the default dtype (float32 in the released pipeline).
"""

import math

import torch

STEPS, VIDEO_SHIFT, AUDIO_SHIFT, ETA = 30, 12.0, 3.0, 0.6
RENOISE_SEED_OFFSET, AUDIO_SEED_OFFSET = 7919, 0x9E3779B97F4A7C15
STREAMS = ("video", "audio")  # draw order within one update


def shift_sigma(sigma, shift):
    shifted = shift * sigma / (1 + (shift - 1) * sigma)
    return torch.where(sigma == 1, torch.ones_like(sigma), shifted)


def sigma_tables(steps=STEPS, device=None):
    """Video and audio sigmas, float32 ``[steps + 1]``, shifted from one shared clock."""
    clock = torch.linspace(1, 0, steps + 1, dtype=torch.float32, device=device)
    return shift_sigma(clock, VIDEO_SHIFT), shift_sigma(clock, AUDIO_SHIFT)


def initial_noise(video_shape, audio_shape, seed, device="cpu"):
    """Initial ``(video, audio)`` noise from two independent generators."""
    video_seed = int(seed) % 2**64
    video_gen = torch.Generator(device).manual_seed(video_seed)
    audio_gen = torch.Generator(device).manual_seed((video_seed + AUDIO_SEED_OFFSET) % 2**64)
    video = torch.randn(video_shape, device=device, dtype=torch.float32, generator=video_gen)
    return video, torch.randn(audio_shape, device=device, dtype=torch.float32, generator=audio_gen)


def _draw(draws, k, step, stream, like, generator):
    if draws is None:
        return torch.randn(like.shape, device=like.device, dtype=torch.float32, generator=generator)
    want = (step, stream, like.shape, torch.float32, like.device)
    if k < len(draws):
        noise = draws[k][2]
        if (*draws[k][:2], noise.shape, noise.dtype, noise.device) == want:
            return noise
    raise ValueError(f"re-noise draw {k} (step {step}, {stream}) is missing or does not match")


@torch.no_grad()
def rollout(velocity_fn, video, audio, seed=0, *, draws=None, steps=STEPS, eta=ETA):
    """Run every update with ``velocity_fn(video, audio, sigma_v, sigma_a, step) -> (v, a)``.

    Returns ``(video, audio, ledger)``. The ledger lists the re-noise draws as
    ``(step, stream, noise)``: video then audio at each nonterminal update, none at the last.
    Pass a ledger as ``draws`` to replay it instead of drawing from the ``seed + 7919``
    generator (``seed`` is then unused); the first record that is missing or does not match
    the request raises.
    """
    device, batch = audio.device, audio.shape[0]
    if video.device != device:
        raise ValueError(f"video is on {video.device} but audio is on {device}")
    sigmas = dict(zip(STREAMS, sigma_tables(steps, device), strict=True))
    generator = None
    if draws is None:
        generator = torch.Generator(device).manual_seed(int(seed) + RENOISE_SEED_OFFSET)
    x, ledger = {"video": video.float(), "audio": audio.float()}, []
    for i in range(steps):
        # As upstream: the current sigmas are read before the callback, which receives views
        # that alias the tables, and each next sigma after it.
        current = [float(sigmas[stream][i]) for stream in STREAMS]
        per_row = [sigmas[stream][i].expand(batch) for stream in STREAMS]
        velocity_v, velocity_a = velocity_fn(x["video"], x["audio"], *per_row, i)
        for stream, v, s0 in zip(STREAMS, (velocity_v, velocity_a), current, strict=True):
            s1 = float(sigmas[stream][i + 1])
            x0, eps = x[stream] - s0 * v, x[stream] + (1 - s0) * v
            if s1 > 0:
                noise = _draw(draws, len(ledger), i, stream, x[stream], generator)
                ledger.append((i, stream, noise))
                eps = math.sqrt(1 - eta**2) * eps + eta * noise
            x[stream] = (1 - s1) * x0 + s1 * eps
    if draws is not None and len(draws) != len(ledger):
        raise ValueError(f"{len(draws) - len(ledger)} supplied re-noise draws were not consumed")
    return x["video"], x["audio"], ledger
