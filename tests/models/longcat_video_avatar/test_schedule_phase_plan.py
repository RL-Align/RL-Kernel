# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

import pytest
import torch

from rl_engine.models.longcat_video_avatar.schedule_phase_plan import SchedulePhasePlan

# LongCat-Video 58eb336: get_timesteps_sigmas(8, use_distill=True) for avatar-v1.5,
# then FlowMatchEulerDiscreteScheduler(shift=7).set_timesteps(8, sigmas=...).
SIGMAS = torch.tensor(
    [
        1.0,
        0.979977548122406,
        0.9544875025749207,
        0.920936107635498,
        0.8747808933258057,
        0.8072772026062012,
        0.6991576552391052,
        0.49799197912216187,
        0.0,
    ],
    dtype=torch.float32,
)


def test_distilled_schedule():
    plan = SchedulePhasePlan()
    assert plan.phases == ("dmd",) * 4 + ("opsd",) * 4
    torch.testing.assert_close(plan.sigmas, SIGMAS, atol=0, rtol=0)
    torch.testing.assert_close(plan.timesteps, SIGMAS[:-1] * 1000, atol=0, rtol=0)


def test_boolean_step_cannot_index_the_sigma_grid():
    x = torch.ones(1, 1, 2, 1, 9)
    with pytest.raises(IndexError, match="AI2V step"):
        SchedulePhasePlan().step(True, x, x)


def test_euler_rejects_mixed_precision():
    x = torch.ones(1, 1, 2, 1, 1)
    plan = SchedulePhasePlan()
    for latents, prediction in ((x.bfloat16(), x), (x, x.bfloat16())):
        with pytest.raises(ValueError, match="FP32"):
            plan.step(0, latents, prediction)


def test_euler_preserves_first_frame_and_negates_prediction():
    plan = SchedulePhasePlan()
    latents = torch.tensor([7.0, -1.0, 2.0]).view(1, 1, 3, 1, 1)
    prediction = torch.tensor([3.0, -2.0, 1.0]).view_as(latents)
    expected = latents.clone()
    for i, dt in enumerate(SIGMAS.diff()):
        expected[:, :, 1:] += dt * -prediction[:, :, 1:]
        latents = plan.step(i, latents, prediction)
        torch.testing.assert_close(latents, expected, atol=0, rtol=0)
