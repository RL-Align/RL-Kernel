# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""CPU tests for the pinned static-shift Euler schedule and stream counters."""

from __future__ import annotations

import hashlib

import pytest
import torch

from rl_engine.models.kandinsky.profiles import SCHEDULER_NUM_TRAIN_TIMESTEPS, SCHEDULER_SHIFT
from rl_engine.models.kandinsky.schedule import (
    KANDINSKY_LITE_EULER_CONFIG,
    DualStreamEulerScheduler,
    ScheduleError,
    StaticShiftEulerConfig,
    StaticShiftEulerSchedule,
    StaticShiftEulerScheduler,
    StreamStepCounter,
)

PINNED_50_STEP_TIMESTEPS_DIGEST = "1c43f5c8ac46b13b2e1b3128bfb0af4bc63e589bedd78bc9fea9fe81020d572f"
PINNED_50_STEP_SIGMAS_DIGEST = "07658277635529d12c3b83f46b0118bcc9516b6c5263f9b6282bcca04f859546"


def _tensor_digest(tensor: torch.Tensor) -> str:
    return hashlib.sha256(tensor.contiguous().numpy().tobytes()).hexdigest()


def _video_inputs() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    sample = torch.tensor([[[[0.25, -0.5], [1.0, 0.75]]]], dtype=torch.float32)
    first = torch.tensor([[[[0.5, -0.25], [-0.75, 1.0]]]], dtype=torch.float32)
    second = torch.tensor([[[[-0.5, 0.25], [0.75, -1.0]]]], dtype=torch.float32)
    return sample, first, second


def _audio_inputs() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    sample = torch.tensor([[[[0.25, -0.5], [1.0, 0.75]]]], dtype=torch.bfloat16)
    first = torch.tensor([[[[0.5, -0.25], [-0.75, 1.0]]]], dtype=torch.bfloat16)
    second = torch.tensor([[[[-0.5, 0.25], [0.75, -1.0]]]], dtype=torch.bfloat16)
    return sample, first, second


def test_lite_config_matches_pinned_profile():
    config = KANDINSKY_LITE_EULER_CONFIG
    assert config.num_train_timesteps == SCHEDULER_NUM_TRAIN_TIMESTEPS == 1000
    assert config.shift == SCHEDULER_SHIFT == 5.0
    assert config.use_dynamic_shifting is False
    assert config.invert_sigmas is False
    assert config.stochastic_sampling is False


def test_50_step_grid_matches_pinned_snapshot():
    schedule = StaticShiftEulerSchedule.build(KANDINSKY_LITE_EULER_CONFIG, 50)
    timesteps = schedule.timesteps
    sigmas = schedule.sigmas

    assert timesteps.shape == (50,)
    assert sigmas.shape == (51,)
    assert timesteps.dtype == torch.float32
    assert sigmas.dtype == torch.float32
    assert _tensor_digest(timesteps) == PINNED_50_STEP_TIMESTEPS_DIGEST
    assert _tensor_digest(sigmas) == PINNED_50_STEP_SIGMAS_DIGEST
    assert timesteps[:5].tolist() == [
        1000.0,
        995.87158203125,
        991.6046142578125,
        987.1918334960938,
        982.6257934570312,
    ]
    assert timesteps[-2:].tolist() == [114.81946563720703, 24.414066314697266]
    assert sigmas[-2].item() == 0.0244140662252903
    assert sigmas[0].item() == 1.0
    assert sigmas[-1].item() == 0.0
    assert torch.equal(timesteps, sigmas[:-1] * SCHEDULER_NUM_TRAIN_TIMESTEPS)
    assert bool((sigmas[:-1] >= sigmas[1:]).all().item())


def test_50_step_grid_matches_pinned_diffusers_when_available():
    diffusers = pytest.importorskip("diffusers")
    pinned = diffusers.FlowMatchEulerDiscreteScheduler(
        num_train_timesteps=1000,
        shift=5.0,
    )
    pinned.set_timesteps(50)

    schedule = StaticShiftEulerSchedule.build(KANDINSKY_LITE_EULER_CONFIG, 50)
    assert torch.equal(schedule.timesteps, pinned.timesteps)
    assert torch.equal(schedule.sigmas, pinned.sigmas)


def test_two_synthetic_updates_match_pinned_snapshot():
    schedule = StaticShiftEulerSchedule.build(KANDINSKY_LITE_EULER_CONFIG, 50)
    schedulers = DualStreamEulerScheduler(schedule)
    video_sample, video_first, video_second = _video_inputs()
    audio_sample, audio_first, audio_second = _audio_inputs()
    timesteps = schedule.timesteps

    video_step0 = schedulers.step("video", video_first, timesteps[0], video_sample)
    assert schedulers.cursors == {"video": 1, "audio": 0}
    audio_step0 = schedulers.step("audio", audio_first, timesteps[0], audio_sample)
    assert schedulers.cursors == {"video": 1, "audio": 1}
    video_step1 = schedulers.step("video", video_second, timesteps[1], video_step0)
    audio_step1 = schedulers.step("audio", audio_second, timesteps[1], audio_step0)
    assert schedulers.cursors == {"video": 2, "audio": 2}

    expected_video_step0 = torch.tensor(
        [[[[0.24793580174446106, -0.49896788597106934], [1.003096342086792, 0.7458716034889221]]]],
        dtype=torch.float32,
    )
    expected_video_step1 = torch.tensor(
        [[[[0.2500692903995514, -0.5000346302986145], [0.9998961091041565, 0.7501385807991028]]]],
        dtype=torch.float32,
    )
    expected_audio_step0 = torch.tensor(
        [[[[0.248046875, -0.498046875], [1.0, 0.74609375]]]],
        dtype=torch.bfloat16,
    )
    expected_audio_step1 = torch.tensor(
        [[[[0.25, -0.5], [0.99609375, 0.75]]]],
        dtype=torch.bfloat16,
    )
    assert video_step0.dtype == torch.float32
    assert video_step1.dtype == torch.float32
    assert audio_step0.dtype == torch.bfloat16
    assert audio_step1.dtype == torch.bfloat16
    assert torch.equal(video_step0, expected_video_step0)
    assert torch.equal(video_step1, expected_video_step1)
    assert torch.equal(audio_step0, expected_audio_step0)
    assert torch.equal(audio_step1, expected_audio_step1)


def test_two_synthetic_updates_match_pinned_diffusers_when_available():
    diffusers = pytest.importorskip("diffusers")
    schedule = StaticShiftEulerSchedule.build(KANDINSKY_LITE_EULER_CONFIG, 50)
    dual = DualStreamEulerScheduler(schedule)
    pinned_video = diffusers.FlowMatchEulerDiscreteScheduler(
        num_train_timesteps=1000,
        shift=5.0,
    )
    pinned_audio = diffusers.FlowMatchEulerDiscreteScheduler(
        num_train_timesteps=1000,
        shift=5.0,
    )
    pinned_video.set_timesteps(50)
    pinned_audio.set_timesteps(50)

    video_sample, video_first, video_second = _video_inputs()
    audio_sample, audio_first, audio_second = _audio_inputs()
    timesteps = schedule.timesteps

    video_step0 = dual.step("video", video_first, timesteps[0], video_sample)
    ref_video0 = pinned_video.step(video_first, timesteps[0], video_sample, return_dict=False)[0]
    audio_step0 = dual.step("audio", audio_first, timesteps[0], audio_sample)
    ref_audio0 = pinned_audio.step(audio_first, timesteps[0], audio_sample, return_dict=False)[0]
    video_step1 = dual.step("video", video_second, timesteps[1], video_step0)
    ref_video1 = pinned_video.step(video_second, timesteps[1], ref_video0, return_dict=False)[0]
    audio_step1 = dual.step("audio", audio_second, timesteps[1], audio_step0)
    ref_audio1 = pinned_audio.step(audio_second, timesteps[1], ref_audio0, return_dict=False)[0]

    assert torch.equal(video_step0, ref_video0)
    assert torch.equal(video_step1, ref_video1)
    assert torch.equal(audio_step0, ref_audio0)
    assert torch.equal(audio_step1, ref_audio1)
    assert pinned_video.step_index == pinned_audio.step_index == 2


def test_stream_counters_advance_independently():
    schedule = StaticShiftEulerSchedule.build(KANDINSKY_LITE_EULER_CONFIG, 50)
    dual = DualStreamEulerScheduler(schedule)
    sample = torch.zeros(1, 1, 2, 2)
    pred = torch.zeros_like(sample)
    timesteps = schedule.timesteps

    assert dual.cursors == {"video": 0, "audio": 0}
    dual.step("video", pred, timesteps[0], sample)
    assert dual.cursors == {"video": 1, "audio": 0}
    dual.step("video", pred, timesteps[1], sample)
    assert dual.cursors == {"video": 2, "audio": 0}
    dual.step("audio", pred, timesteps[0], sample)
    assert dual.cursors == {"video": 2, "audio": 1}
    dual.reset("video")
    assert dual.cursors == {"video": 0, "audio": 1}
    dual.reset()
    assert dual.cursors == {"video": 0, "audio": 0}


def test_rejects_reused_stream_counter():
    schedule = StaticShiftEulerSchedule.build(KANDINSKY_LITE_EULER_CONFIG, 50)
    shared = StreamStepCounter("video")
    video = StaticShiftEulerScheduler(schedule, stream="video", counter=shared)
    assert video.cursor == 0

    with pytest.raises(ScheduleError, match="reuse the 'video' step counter"):
        StaticShiftEulerScheduler(schedule, stream="audio", counter=shared)
    with pytest.raises(ScheduleError, match="already owned"):
        StaticShiftEulerScheduler(schedule, stream="video", counter=shared)

    audio = StaticShiftEulerScheduler(schedule, stream="audio", counter=StreamStepCounter("audio"))
    assert audio.cursor == 0
    with pytest.raises(ScheduleError, match="stream must be one of"):
        StreamStepCounter("text")
    with pytest.raises(ScheduleError, match="stream must be one of"):
        DualStreamEulerScheduler(schedule).scheduler("text")


def test_rejects_wrong_timestep_without_advancing_cursor():
    schedule = StaticShiftEulerSchedule.build(KANDINSKY_LITE_EULER_CONFIG, 50)
    scheduler = StaticShiftEulerScheduler(schedule, stream="video")
    sample = torch.zeros(1, 1, 2, 2)
    pred = torch.zeros_like(sample)
    timesteps = schedule.timesteps

    with pytest.raises(ScheduleError, match="timestep mismatch at cursor 0"):
        scheduler.step(pred, timesteps[1], sample)
    assert scheduler.cursor == 0

    with pytest.raises(ScheduleError, match="integer timesteps are not supported"):
        scheduler.step(pred, 1000, sample)
    assert scheduler.cursor == 0

    scheduler.step(pred, timesteps[0], sample)
    assert scheduler.cursor == 1


def test_rejected_step_keeps_counter_and_rejects_exhaustion():
    config = StaticShiftEulerConfig(num_train_timesteps=10, shift=2.0)
    schedule = StaticShiftEulerSchedule.build(config, 2)
    scheduler = StaticShiftEulerScheduler(schedule, stream="audio")
    sample = torch.zeros(1, 1, 2, 2)
    pred = torch.zeros_like(sample)
    timesteps = schedule.timesteps

    with pytest.raises(ScheduleError, match="shape"):
        scheduler.step(torch.zeros(1, 1, 1, 1), timesteps[0], sample)
    assert scheduler.cursor == 0
    with pytest.raises(ScheduleError, match="floating-point"):
        scheduler.step(
            torch.zeros(1, 1, 2, 2, dtype=torch.int32),
            timesteps[0],
            sample,
        )
    assert scheduler.cursor == 0

    scheduler.step(pred, timesteps[0], sample)
    scheduler.step(pred, timesteps[1], sample)
    with pytest.raises(ScheduleError, match="exhausted"):
        scheduler.step(pred, timesteps[1], sample)
    assert scheduler.cursor == 2


@pytest.mark.parametrize(
    "kwargs",
    [
        {"num_train_timesteps": 0, "shift": 5.0},
        {"num_train_timesteps": -1, "shift": 5.0},
        {"num_train_timesteps": 1.5, "shift": 5.0},
        {"num_train_timesteps": True, "shift": 5.0},
        {"num_train_timesteps": 1000, "shift": 0.0},
        {"num_train_timesteps": 1000, "shift": -1.0},
        {"num_train_timesteps": 1000, "shift": float("nan")},
        {"num_train_timesteps": 1000, "shift": float("inf")},
        {"num_train_timesteps": 1000, "shift": True},
        {"num_train_timesteps": 1000, "shift": 5.0, "use_dynamic_shifting": True},
        {"num_train_timesteps": 1000, "shift": 5.0, "invert_sigmas": True},
        {"num_train_timesteps": 1000, "shift": 5.0, "stochastic_sampling": True},
        {"num_train_timesteps": 1000, "shift": 5.0, "use_dynamic_shifting": 1},
    ],
)
def test_invalid_schedule_config_is_rejected(kwargs):
    with pytest.raises(ScheduleError):
        StaticShiftEulerConfig(**kwargs)


def test_invalid_schedule_build_inputs_are_rejected():
    with pytest.raises(ScheduleError, match="positive integer"):
        StaticShiftEulerSchedule.build(KANDINSKY_LITE_EULER_CONFIG, 0)
    with pytest.raises(ScheduleError, match="positive integer"):
        StaticShiftEulerSchedule.build(KANDINSKY_LITE_EULER_CONFIG, -5)
    with pytest.raises(ScheduleError, match="StaticShiftEulerConfig"):
        StaticShiftEulerSchedule.build({"shift": 5.0}, 50)


def test_malformed_schedule_tensors_are_rejected():
    config = KANDINSKY_LITE_EULER_CONFIG
    with pytest.raises(ScheduleError, match="timesteps must equal"):
        StaticShiftEulerSchedule(
            config=config,
            num_inference_steps=1,
            _timesteps=torch.tensor([1.0], dtype=torch.float32),
            _sigmas=torch.tensor([0.5, 0.0], dtype=torch.float32),
        )
    with pytest.raises(ScheduleError, match="positive"):
        StaticShiftEulerSchedule(
            config=config,
            num_inference_steps=1,
            _timesteps=torch.tensor([0.0], dtype=torch.float32),
            _sigmas=torch.tensor([0.0, 0.0], dtype=torch.float32),
        )


def test_schedule_tensors_are_detached_from_callers():
    schedule = StaticShiftEulerSchedule.build(KANDINSKY_LITE_EULER_CONFIG, 50)
    original_timesteps = schedule.timesteps
    original_sigmas = schedule.sigmas
    original_timesteps[0] = -1.0
    original_sigmas[0] = -1.0

    assert schedule.timesteps[0].item() == 1000.0
    assert schedule.sigmas[0].item() == 1.0
    assert not torch.equal(schedule.timesteps, original_timesteps)


def test_custom_static_shift_schedule_is_supported():
    config = StaticShiftEulerConfig(num_train_timesteps=20, shift=1.0)
    schedule = StaticShiftEulerSchedule.build(config, 4)
    assert schedule.timesteps.shape == (4,)
    assert schedule.sigmas.shape == (5,)
    assert schedule.sigmas[0].item() == 1.0
    assert schedule.sigmas[-1].item() == 0.0
    assert bool((schedule.sigmas[:-1] > schedule.sigmas[1:]).all().item())
    assert torch.equal(
        schedule.timesteps,
        schedule.sigmas[:-1] * config.num_train_timesteps,
    )


@pytest.mark.parametrize("shift", [1e-8, 1e-6, 1e-4])
def test_small_positive_shifts_avoid_float32_cancellation(shift):
    config = StaticShiftEulerConfig(num_train_timesteps=1000, shift=shift)
    schedule = StaticShiftEulerSchedule.build(config, 50)
    assert bool(torch.isfinite(schedule.timesteps).all().item())
    assert bool(torch.isfinite(schedule.sigmas).all().item())
    assert schedule.sigmas[0].item() == 1.0
    assert schedule.timesteps[0].item() == 1000.0
    assert schedule.sigmas[-1].item() == 0.0
    assert bool((schedule.sigmas[:-1] > 0.0).all().item())
    assert bool((schedule.sigmas[:-1] > schedule.sigmas[1:]).all().item())
