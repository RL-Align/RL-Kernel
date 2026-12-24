# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""CPU tests for the LTX-2.5 sigma grid, initial noise and Euler update (RFC #1208 row 04).

The pinned vectors run anywhere. To also run the reference itself, point ``LTX2_REF`` at a
checkout of Lightricks/LTX-2 at ``PINNED_COMMIT`` with its ltx-pipelines dependencies installed.
"""

from __future__ import annotations

import contextlib
import hashlib
import math
import os
import pathlib
import re
import subprocess
import types
from dataclasses import replace

import numpy as np
import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from rl_engine.models.ltx.schedule import (
    ONE_STAGE_SIGMAS,
    ONE_STAGE_STEPS,
    NoiseDraw,
    ScheduleError,
    StreamState,
    apply_initial_noise,
    check_one_stage_sigmas,
    compute_sigma_schedule,
    draw_initial_noise,
    euler_step,
    one_stage_sigmas,
)

PINNED_COMMIT = "c3a7efb18256cba2d76cc32f5b47811d7c9ad642"
SHAPES = {"video": (1, 24, 16), "audio": (1, 7, 16)}

# SHA-256 prefixes of the BF16 latent after each update of the ``_fixture_states`` trajectory,
# produced by the pinned ``GaussianNoiser`` and ``euler_denoising_loop``.
REFERENCE_DIGESTS = {
    "video": (
        "4cab6ae42813928d",
        "89e955dcfc6dd878",
        "22f18fa13854504b",
        "cb173ae12c2f080d",
        "7e445f372e95c6f6",
        "57dd5d1516b3180c",
        "0806f6d622caaba0",
        "3c2c8b74a3b0c467",
        "ca376f20a2b40379",
        "56c30d484a44613a",
        "b728d91a2ab075de",
        "638a1910624bee0e",
        "a564dcaae903de46",
        "735b5b5869c8c540",
        "db29b77b022fb28c",
        "253a1be139c6c927",
        "1f6b1cf6ed0c740d",
        "b65f2b21dcef2426",
        "14eb76c27d7d73cd",
        "1a15d0c8de9f53ad",
        "17b98e37ba04077c",
        "58ed8318485d4e16",
        "44a16d847869d410",
        "9cddf96b9053003e",
        "17a66562dfa9f7cf",
        "4be007fd97cb25ce",
        "9bb032abc82d733c",
        "3a28e4285875a527",
        "03345f45e12fc12c",
        "a08f1beca3d158b3",
    ),
    "audio": (
        "a3fbfae62f3c1477",
        "06b6edb3dba4f979",
        "43d77295e5104bcd",
        "727405c501afee62",
        "62572d79632d3d4a",
        "7bec1d6b56a38345",
        "20877749f73a70c7",
        "b621902a20523b8a",
        "fed6057a2ce2dd1a",
        "5ea536262edc0dfa",
        "3e7bb79869a67c58",
        "b407623801d41619",
        "060143a382631aee",
        "fa36efe1bcf8c72f",
        "e9737bbc415bc237",
        "1a9ef429dbaa512f",
        "6ed3f9339f767b05",
        "c559a2e18b93919d",
        "4bd32779a6730077",
        "efb1c7819257369e",
        "1d60e203e0ba5765",
        "a8dc78eeda7ea6f5",
        "49f5fa73b34107db",
        "b74e49e4af9725d7",
        "8f323055db870a1c",
        "e0cab7b306fc551e",
        "d77e0a0bb54b5213",
        "476a5e5b92cbe8e0",
        "cc31f8658584c157",
        "58a5f80d09feaca6",
    ),
}


def _pattern(shape: tuple[int, ...], salt: int) -> torch.Tensor:
    """BF16 values in [-2, 2) from integer arithmetic, so no RNG version can change them."""
    index = torch.arange(math.prod(shape), dtype=torch.int64)
    values = ((index * 7919 + salt * 104729) % 4093).float() / 1024 - 2
    return values.reshape(shape).to(torch.bfloat16)


def _denoised(stream: str, step: int) -> torch.Tensor:
    return _pattern(SHAPES[stream], 1000 * (stream == "audio") + step + 10)


def _fixture_inputs() -> tuple[StreamState, StreamState, tuple[NoiseDraw, NoiseDraw]]:
    video_mask = torch.ones(1, 24, 1)
    video_mask[:, :4] = 0.0
    video_mask[:, 4:6] = 0.5
    video = StreamState(
        torch.zeros(SHAPES["video"]).bfloat16(), _pattern((1, 24, 16), 1), video_mask
    )
    zeros = torch.zeros(SHAPES["audio"]).bfloat16()
    audio = StreamState(zeros, zeros.clone(), torch.ones(1, 7, 1))
    draws = (
        NoiseDraw("video", _pattern(SHAPES["video"], 2)),
        NoiseDraw("audio", _pattern(SHAPES["audio"], 3)),
    )
    return video, audio, draws


def _fixture_states() -> dict[str, StreamState]:
    video, audio, draws = _fixture_inputs()
    return dict(zip(SHAPES, apply_initial_noise(video, audio, draws)))


def _digest(latent: torch.Tensor) -> str:
    assert latent.dtype == torch.bfloat16
    raw = latent.contiguous().view(torch.int16).numpy().astype("<i2").tobytes()
    return hashlib.sha256(raw).hexdigest()[:16]


def _bf16(values: np.ndarray) -> np.ndarray:
    """Round FP32 to BF16 (ties to even) using only the bit pattern."""
    bits = values.astype(np.float32).view(np.uint32).astype(np.uint64)
    bits = (bits + 0x7FFF + ((bits >> 16) & 1)) & 0xFFFF0000
    return bits.astype(np.uint32).view(np.float32)


class _RandomOpCounter(TorchDispatchMode):
    """Count every ATen call that consumes RNG state."""

    def __init__(self) -> None:
        super().__init__()
        self.count = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        self.count += torch.Tag.nondeterministic_seeded in func.tags
        return func(*args, **(kwargs or {}))


def test_pinned_grid_has_31_fp32_values_and_exact_ends():
    sigmas = one_stage_sigmas()
    assert sigmas.dtype == torch.float32
    assert tuple(sigmas.tolist()) == ONE_STAGE_SIGMAS
    assert sigmas.numel() == ONE_STAGE_STEPS + 1 == 31
    # The FP32 formula lands one ULP off 1.0 and 0.1; only the terminal zero is exact.
    assert [sigmas[i].item().hex() for i in (0, -2, -1)] == [
        "0x1.fffffe0000000p-1",
        "0x1.9999a00000000p-4",
        "0x0.0p+0",
    ]
    assert (sigmas.diff() < 0).all()


def test_formula_reproduces_pinned_grid():
    computed = compute_sigma_schedule()
    if torch.backends.cpu.get_cpu_capability() in ("AVX2", "AVX512"):
        check_one_stage_sigmas(computed)
    else:
        # Other CPU kernels round torch.linspace differently, which is why sampling uses the pin.
        torch.testing.assert_close(computed, one_stage_sigmas(), rtol=5e-7, atol=0)


def test_latent_length_grid_is_rejected():
    # 6,144 is the real P0 video token count; the one-stage entry point does not use it.
    latent_length_grid = compute_sigma_schedule(num_tokens=6144)
    assert (latent_length_grid - one_stage_sigmas()).abs().max() > 0.1
    with pytest.raises(ScheduleError, match=r"sigma\[0\]"):
        check_one_stage_sigmas(latent_length_grid)


def test_one_ulp_change_is_rejected():
    sigmas = one_stage_sigmas()
    sigmas[17] = torch.nextafter(sigmas[17], torch.tensor(1.0))
    with pytest.raises(ScheduleError, match=r"sigma\[17\]"):
        check_one_stage_sigmas(sigmas)


@pytest.mark.parametrize("stream", SHAPES)
def test_30_updates_match_reference_digests(stream):
    state = _fixture_states()[stream]
    sigmas = one_stage_sigmas()
    for step in range(ONE_STAGE_STEPS):
        state = euler_step(state, _denoised(stream, step), sigmas, step)
        assert _digest(state.latent) == REFERENCE_DIGESTS[stream][step], f"{stream} step {step}"


@pytest.mark.parametrize("stream", SHAPES)
def test_30_updates_match_independent_numpy_oracle(stream):
    state = _fixture_states()[stream]
    sigmas = one_stage_sigmas()
    grid = np.array(ONE_STAGE_SIGMAS, dtype=np.float32)
    mask, clean = state.denoise_mask.numpy(), state.clean_latent.float().numpy()
    x = state.latent.float().numpy()
    skipped_rounding_differs = False
    for step in range(ONE_STAGE_STEPS):
        denoised = _denoised(stream, step)
        x0 = _bf16(denoised.float().numpy() * mask + clean * (np.float32(1) - mask))
        raw_velocity = (x - x0) / grid[step]
        dt = grid[step + 1] - grid[step]
        skipped_rounding = _bf16(x + raw_velocity * dt)
        x = _bf16(x + _bf16(raw_velocity) * dt)
        state = euler_step(state, denoised, sigmas, step)
        np.testing.assert_array_equal(state.latent.float().numpy(), x, err_msg=f"step {step}")
        skipped_rounding_differs |= not np.array_equal(skipped_rounding, x)
    # Without this the fixture could not detect a missing BF16 rounding of the velocity.
    assert skipped_rounding_differs


def test_fully_conditioned_tokens_stay_clean():
    state = _fixture_states()["video"]
    held = state.clean_latent[:, :4]
    assert torch.equal(state.latent[:, :4], held)
    for step in range(ONE_STAGE_STEPS):
        state = euler_step(state, _denoised("video", step), one_stage_sigmas(), step)
        assert torch.equal(state.latent[:, :4], held)


def test_rollout_draws_twice_video_first_and_never_during_updates():
    video, audio, _ = _fixture_inputs()
    generator = torch.Generator().manual_seed(17)
    with _RandomOpCounter() as counter:
        draws = draw_initial_noise(video, audio, generator)
    assert counter.count == 2
    assert [draw.stream for draw in draws] == ["video", "audio"]

    expected = torch.Generator().manual_seed(17)
    for draw in draws:
        want = torch.randn(SHAPES[draw.stream], dtype=torch.bfloat16, generator=expected)
        assert torch.equal(draw.noise, want)

    generator_state, global_state = generator.get_state(), torch.get_rng_state()
    with _RandomOpCounter() as counter:
        states = dict(zip(SHAPES, apply_initial_noise(video, audio, draws)))
        for step in range(ONE_STAGE_STEPS):
            for stream in SHAPES:
                states[stream] = euler_step(
                    states[stream], _denoised(stream, step), one_stage_sigmas(), step
                )
    assert counter.count == 0
    assert torch.equal(generator.get_state(), generator_state)
    assert torch.equal(torch.get_rng_state(), global_state)


def test_audio_first_draw_order_is_rejected_at_first_draw():
    video, audio, draws = _fixture_inputs()
    with pytest.raises(ScheduleError, match="noise draw 0 is for 'audio', expected 'video'"):
        apply_initial_noise(video, audio, draws[::-1])


@pytest.mark.parametrize("count", [0, 1, 3])
def test_missing_or_extra_draws_are_rejected(count):
    video, audio, draws = _fixture_inputs()
    with pytest.raises(ScheduleError, match="expected noise draws"):
        apply_initial_noise(video, audio, (draws + draws)[:count])


def test_inputs_that_would_move_a_cast_point_are_rejected():
    video, audio, draws = _fixture_inputs()
    sigmas = one_stage_sigmas()
    denoised = _denoised("video", 0)
    with pytest.raises(ScheduleError, match="denoised must match"):
        euler_step(video, denoised.float(), sigmas, 0)
    with pytest.raises(ScheduleError, match="denoised must match"):
        euler_step(video, denoised[:, :1], sigmas, 0)
    with pytest.raises(ScheduleError, match="denoise_mask must be float32"):
        replace(video, denoise_mask=video.denoise_mask.bfloat16())
    with pytest.raises(ScheduleError, match="clean_latent must match"):
        replace(video, clean_latent=video.clean_latent.float())
    with pytest.raises(ScheduleError, match="video noise must match"):
        apply_initial_noise(video, audio, (NoiseDraw("video", draws[0].noise.float()), draws[1]))
    with pytest.raises(ScheduleError, match="float32 CPU tensor"):
        euler_step(video, denoised, sigmas.double(), 0)


@pytest.mark.parametrize("value", [1.7, 1.0000001, -1e-7, -0.5, math.nan, math.inf, -math.inf])
def test_denoise_mask_outside_the_unit_interval_is_rejected(value):
    for state in _fixture_inputs()[:2]:
        mask = state.denoise_mask.clone()
        mask[0, -1] = value  # one wrong token is enough
        where = f"denoise_mask[0, {mask.shape[1] - 1}, 0] is {mask[0, -1].item()}, not in [0, 1]"
        with pytest.raises(ScheduleError, match=re.escape(where)):
            replace(state, denoise_mask=mask)


def test_first_wrong_token_of_a_batch_is_named():
    x, mask = torch.zeros(2, 5, 4), torch.ones(2, 5, 1)
    mask[1, 1], mask[1, 3] = 1.5, math.nan
    with pytest.raises(ScheduleError, match=r"denoise_mask\[1, 1, 0\] is 1.5, not in"):
        StreamState(x, x, mask)


@pytest.mark.parametrize("step", [-1, ONE_STAGE_STEPS])
def test_out_of_range_step_is_rejected(step):
    video, _, _ = _fixture_inputs()
    with pytest.raises(ScheduleError, match="step_index"):
        euler_step(video, _denoised("video", 0), one_stage_sigmas(), step)


@pytest.fixture
def ltx_ref(monkeypatch):
    root = os.environ.get("LTX2_REF")
    if not root:
        pytest.skip("LTX2_REF does not point at a Lightricks/LTX-2 checkout")
    head = subprocess.run(
        ["git", "-C", root, "rev-parse", "HEAD"], capture_output=True, text=True, check=True
    ).stdout.strip()
    assert head == PINNED_COMMIT
    for package in ("ltx-core", "ltx-pipelines"):
        monkeypatch.syspath_prepend(str(pathlib.Path(root) / "packages" / package / "src"))


def _recording_denoiser(record, predict):
    from ltx_pipelines.utils.types import DenoisedLatentResult, VideoAudio

    def denoiser(_transformer, video, audio, _sigmas, step, *_contexts):
        record.append((video.latent, audio.latent))
        return VideoAudio(*(DenoisedLatentResult(predict(s, step)) for s in ("video", "audio")))

    return denoiser


def test_live_reference_grid(ltx_ref):
    from ltx_core.components.schedulers import LTX2Scheduler

    reference = LTX2Scheduler().execute(steps=ONE_STAGE_STEPS)
    assert torch.equal(compute_sigma_schedule(), reference)
    long_grid = LTX2Scheduler().execute(steps=30, latent=torch.empty(1, 128, 16, 16, 24))
    assert torch.equal(compute_sigma_schedule(num_tokens=6144), long_grid)


def test_live_reference_reproduces_digests(ltx_ref):
    from ltx_core.components.noisers import GaussianNoiser
    from ltx_core.types import DenoiseMask, LatentState
    from ltx_pipelines.utils.samplers import euler_denoising_loop

    video, audio, draws = _fixture_inputs()
    noiser = GaussianNoiser(torch.Generator())
    supplied = iter(draws)
    noiser._sample_noise = lambda _state: next(supplied).noise
    states = [
        noiser(LatentState(s.latent, DenoiseMask(s.denoise_mask), torch.empty(0), s.clean_latent))
        for s in (video, audio)
    ]
    record = []
    final = euler_denoising_loop(
        one_stage_sigmas(), *states, None, _recording_denoiser(record, _denoised)
    )
    record.append((final.video.latent, final.audio.latent))
    for i, stream in enumerate(SHAPES):
        assert torch.equal(record[0][i], _fixture_states()[stream].latent)
        assert tuple(_digest(step[i]) for step in record[1:]) == REFERENCE_DIGESTS[stream]


def test_live_reference_stage_on_p0_geometry(ltx_ref):
    """Run the reference stage with a stub model on the real 768x512, 121-frame token grid."""
    from ltx_core.components.noisers import GaussianNoiser
    from ltx_core.types import SpatioTemporalScaleFactors, VideoPixelShape
    from ltx_pipelines.utils.blocks.diffusion_stage import DiffusionStage
    from ltx_pipelines.utils.helpers import create_initial_av_latents
    from ltx_pipelines.utils.types import ModalitySpec, VideoAudio

    cpu, scale = torch.device("cpu"), SpatioTemporalScaleFactors.default()
    latents = create_initial_av_latents(
        pixel_shape=VideoPixelShape(batch=1, frames=121, height=512, width=768, fps=24.0),
        device=cpu,
        dtype=torch.bfloat16,
        video_scale_factors=scale,
    )
    shapes = {"video": (1, 6144, 128), "audio": (1, 126, 128)}

    def predict(stream, step):
        return _pattern(shapes[stream], step + 100 * (stream == "audio"))

    class StubStage(DiffusionStage):
        _is_streaming = False
        video_scale_factors = scale
        supports_generated_keyframes = True

        def __init__(self):
            self._dtype, self._device = torch.bfloat16, cpu
            self._model_wrapper = None
            self._transformer_builder = types.SimpleNamespace(
                base=types.SimpleNamespace(paths="stub")
            )

        def _transformer_ctx(self, **_kwargs):
            return contextlib.nullcontext(torch.nn.Identity())

    record = []
    generator = torch.Generator().manual_seed(17)
    with _RandomOpCounter() as counter:
        final = StubStage()(
            denoiser=_recording_denoiser(record, predict),
            sigmas=one_stage_sigmas(),
            noiser=GaussianNoiser(generator),
            modalities=VideoAudio(*(ModalitySpec(x, conditioning_fps=24.0) for x in latents)),
        )
    assert counter.count == 2

    states = []
    for stream, shape in shapes.items():
        zeros = torch.zeros(shape, dtype=torch.bfloat16)
        states.append(StreamState(zeros, zeros.clone(), torch.ones(*shape[:2], 1)))
    draws = draw_initial_noise(*states, torch.Generator().manual_seed(17))
    states = list(apply_initial_noise(*states, draws))
    for step in range(ONE_STAGE_STEPS):
        for i, stream in enumerate(shapes):
            assert torch.equal(states[i].latent, record[step][i]), f"{stream} step {step}"
            states[i] = euler_step(states[i], predict(stream, step), one_stage_sigmas(), step)
    # The stage returns unpacked latents: [B, C, F, H, W] and [B, C, T, mel].
    assert torch.equal(states[0].latent, final.video.latent.flatten(2).transpose(1, 2))
    assert torch.equal(states[1].latent, final.audio.latent.transpose(1, 2).flatten(2))
