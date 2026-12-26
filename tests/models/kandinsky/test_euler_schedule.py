# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""CPU tests for the pinned static-shift Euler schedule and stream counters."""

from __future__ import annotations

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

# Captured from FlowMatchEulerDiscreteScheduler at Diffusers commit
# ef7ba9b21e62e9d6febe970c1c2f59be0c8f3098 with num_train_timesteps=1000,
# shift=5.0 and set_timesteps(50). The pinned scheduler applies the static shift
# once in __init__ to derive sigma_min/sigma_max and again in set_timesteps.
PINNED_DIFFUSERS_COMMIT = "ef7ba9b21e62e9d6febe970c1c2f59be0c8f3098"
PINNED_DIFFUSERS_VERSION = "0.44.0.dev0"
PINNED_50_STEP_TIMESTEPS = (
    1000.0,
    995.87158203125,
    991.6046142578125,
    987.1918334960938,
    982.6257934570312,
    977.8982543945312,
    973.00048828125,
    967.9232177734375,
    962.6563110351562,
    957.18896484375,
    951.509521484375,
    945.60546875,
    939.4630737304688,
    933.0677490234375,
    926.4033813476562,
    919.4527587890625,
    912.1970825195312,
    904.6156005859375,
    896.6860961914062,
    888.3837890625,
    879.6820678710938,
    870.5511474609375,
    860.9585571289062,
    850.868408203125,
    840.240966796875,
    829.0320434570312,
    817.1926879882812,
    804.6680297851562,
    791.39697265625,
    777.3106079101562,
    762.3314819335938,
    746.3719482421875,
    729.3324584960938,
    711.099609375,
    691.54345703125,
    670.5145263671875,
    647.8399047851562,
    623.3185424804688,
    596.7152709960938,
    567.753173828125,
    536.10400390625,
    501.3756103515625,
    463.0956726074219,
    420.68994140625,
    373.45343017578125,
    320.5108947753906,
    260.7618713378906,
    192.80360412597656,
    114.81946563720703,
    24.414066314697266,
)
PINNED_50_STEP_SIGMAS = (
    1.0,
    0.9958716034889221,
    0.9916046261787415,
    0.9871918559074402,
    0.9826257824897766,
    0.9778982400894165,
    0.9730004668235779,
    0.9679232239723206,
    0.9626563191413879,
    0.9571889638900757,
    0.9515095353126526,
    0.945605456829071,
    0.9394630789756775,
    0.9330677390098572,
    0.9264034032821655,
    0.9194527864456177,
    0.9121970534324646,
    0.904615581035614,
    0.8966860771179199,
    0.8883838057518005,
    0.8796820640563965,
    0.8705511689186096,
    0.8609585762023926,
    0.8508684039115906,
    0.8402409553527832,
    0.8290320634841919,
    0.8171926736831665,
    0.8046680092811584,
    0.791396975517273,
    0.7773106098175049,
    0.762331485748291,
    0.7463719248771667,
    0.729332447052002,
    0.7110996246337891,
    0.691543459892273,
    0.6705145239830017,
    0.6478399038314819,
    0.6233185529708862,
    0.5967152714729309,
    0.5677531957626343,
    0.5361040234565735,
    0.5013756155967712,
    0.46309566497802734,
    0.4206899404525757,
    0.37345343828201294,
    0.3205108940601349,
    0.2607618570327759,
    0.19280360639095306,
    0.1148194670677185,
    0.0244140662252903,
    0.0,
)


def _require_pinned_diffusers():
    diffusers = pytest.importorskip("diffusers")
    if diffusers.__version__ != PINNED_DIFFUSERS_VERSION:
        pytest.skip(
            f"pinned Diffusers reference requires version {PINNED_DIFFUSERS_VERSION}, "
            f"got {diffusers.__version__}"
        )
    return diffusers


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


def test_50_step_grid_matches_pinned_reference_vectors():
    schedule = StaticShiftEulerSchedule.build(KANDINSKY_LITE_EULER_CONFIG, 50)
    timesteps = schedule.timesteps
    sigmas = schedule.sigmas
    reference_timesteps = torch.tensor(PINNED_50_STEP_TIMESTEPS, dtype=torch.float32)
    reference_sigmas = torch.tensor(PINNED_50_STEP_SIGMAS, dtype=torch.float32)

    assert len(PINNED_50_STEP_TIMESTEPS) == 50
    assert len(PINNED_50_STEP_SIGMAS) == 51
    assert timesteps.shape == (50,)
    assert sigmas.shape == (51,)
    assert timesteps.dtype == torch.float32
    assert sigmas.dtype == torch.float32
    assert torch.equal(timesteps, reference_timesteps)
    assert torch.equal(sigmas, reference_sigmas)
    assert timesteps[-2:].tolist() == [114.81946563720703, 24.414066314697266]
    assert sigmas[-2].item() == 0.0244140662252903
    assert sigmas[0].item() == 1.0
    assert sigmas[-1].item() == 0.0
    assert torch.equal(timesteps, sigmas[:-1] * SCHEDULER_NUM_TRAIN_TIMESTEPS)
    assert bool((sigmas[:-1] >= sigmas[1:]).all().item())


def test_50_step_grid_matches_pinned_diffusers_when_available():
    diffusers = _require_pinned_diffusers()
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
    diffusers = _require_pinned_diffusers()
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
    with pytest.raises(ScheduleError, match="do not match the configured static-shift grid"):
        StaticShiftEulerSchedule(
            config=config,
            num_inference_steps=2,
            _timesteps=torch.tensor([1000.0, 500.0], dtype=torch.float32),
            _sigmas=torch.tensor([1.0, 0.5, 0.0], dtype=torch.float32),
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


@pytest.mark.parametrize("shift", [0.1, 0.2, 0.4])
def test_small_shifts_use_pinned_float32_path(shift):
    config = StaticShiftEulerConfig(num_train_timesteps=1000, shift=shift)
    schedule = StaticShiftEulerSchedule.build(config, 50)
    sigma_max = schedule.sigmas[0].item()
    one = torch.tensor(1.0, dtype=torch.float32)
    first_shift = float(shift * one / (1 + (shift - 1) * one))
    second_shift = shift * first_shift / (1 + (shift - 1) * first_shift)
    expected_sigma_max = float(torch.tensor(second_shift, dtype=torch.float32))
    assert sigma_max == expected_sigma_max
    assert schedule.timesteps[0].item() == pytest.approx(sigma_max * 1000, abs=0.01)
    assert bool(torch.isfinite(schedule.timesteps).all().item())
    assert bool(torch.isfinite(schedule.sigmas).all().item())


def test_tiny_positive_shift_with_nonfinite_float32_grid_is_rejected():
    config = StaticShiftEulerConfig(num_train_timesteps=1000, shift=1e-8)
    with pytest.raises(ScheduleError, match="finite"):
        StaticShiftEulerSchedule.build(config, 50)
