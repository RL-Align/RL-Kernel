# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""CPU FP64 oracle and contract tests for MAGI-2 Preview velocity_objective (RFC #1114 row 49)."""

from __future__ import annotations

import pytest
import torch

from rl_engine.models.magi2.flow_unipc import build_flow_unipc_schedule
from rl_engine.models.magi2.velocity_objective import (
    VelocityObjectiveConfig,
    VelocityObjectiveError,
    add_flow_noise,
    compute_velocity_loss,
    prepare_velocity_batch,
    sigma_to_timestep,
    velocity_target,
)


def _fp64_oracle(
    clean_v: torch.Tensor,
    noise_v: torch.Tensor,
    clean_a: torch.Tensor,
    noise_a: torch.Tensor,
    pred_v: torch.Tensor,
    pred_a: torch.Tensor,
    sigma: float,
):
    cv = clean_v.to(torch.float64)
    nv = noise_v.to(torch.float64)
    ca = clean_a.to(torch.float64)
    na = noise_a.to(torch.float64)
    pv = pred_v.detach().to(torch.float64).requires_grad_(True)
    pa = pred_a.detach().to(torch.float64).requires_grad_(True)
    noised_v = (1.0 - sigma) * cv + sigma * nv
    noised_a = (1.0 - sigma) * ca + sigma * na
    target_v = nv - cv
    target_a = na - ca
    loss_v = ((pv - target_v) ** 2).mean()
    loss_a = ((pa - target_a) ** 2).mean()
    total = loss_v + loss_a
    total.backward()
    return noised_v, noised_a, target_v, target_a, loss_v, loss_a, total, pv.grad, pa.grad


@pytest.mark.parametrize("sigma", [0.0, 0.123456, 0.5, 0.8759, 1.0])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_velocity_objective_matches_fp64_oracle(sigma: float, dtype: torch.dtype) -> None:
    gen = torch.Generator(device="cpu").manual_seed(2026)
    # Deliberately unequal stream sizes so a combined mean would diverge.
    clean_v = torch.randn((2, 3, 4, 4), generator=gen, dtype=dtype)
    noise_v = torch.randn((2, 3, 4, 4), generator=gen, dtype=dtype)
    clean_a = torch.randn((2, 5), generator=gen, dtype=dtype)
    noise_a = torch.randn((2, 5), generator=gen, dtype=dtype)
    pred_v_src = torch.randn((2, 3, 4, 4), generator=gen, dtype=dtype)
    pred_a_src = torch.randn((2, 5), generator=gen, dtype=dtype)

    batch = prepare_velocity_batch(clean_v, noise_v, clean_a, noise_a, sigma)
    assert batch.noised_video.dtype == torch.float32
    assert batch.noised_audio.dtype == torch.float32
    assert batch.target_video.dtype == torch.float32
    assert batch.target_audio.dtype == torch.float32
    assert batch.timestep.dtype == torch.int64
    assert batch.timestep.item() == int(sigma * 1000)

    pred_v = pred_v_src.clone().requires_grad_(True)
    pred_a = pred_a_src.clone().requires_grad_(True)
    result = compute_velocity_loss(pred_v, pred_a, batch.target_video, batch.target_audio)
    result.total_loss.backward()

    assert result.total_loss.dtype == torch.float32
    assert result.video_loss.dtype == torch.float32
    assert result.audio_loss.dtype == torch.float32
    assert result.video_numel == 96
    assert result.audio_numel == 10

    nv_ref, na_ref, tv_ref, ta_ref, lv_ref, la_ref, tot_ref, gv_ref, ga_ref = _fp64_oracle(
        clean_v, noise_v, clean_a, noise_a, pred_v_src, pred_a_src, sigma
    )
    torch.testing.assert_close(batch.noised_video.to(torch.float64), nv_ref, atol=2e-6, rtol=2e-6)
    torch.testing.assert_close(batch.noised_audio.to(torch.float64), na_ref, atol=2e-6, rtol=2e-6)
    torch.testing.assert_close(batch.target_video.to(torch.float64), tv_ref, atol=2e-6, rtol=2e-6)
    torch.testing.assert_close(batch.target_audio.to(torch.float64), ta_ref, atol=2e-6, rtol=2e-6)
    torch.testing.assert_close(result.video_loss.to(torch.float64), lv_ref, atol=2e-5, rtol=2e-5)
    torch.testing.assert_close(result.audio_loss.to(torch.float64), la_ref, atol=2e-5, rtol=2e-5)
    torch.testing.assert_close(result.total_loss.to(torch.float64), tot_ref, atol=2e-5, rtol=2e-5)

    if dtype == torch.float32:
        torch.testing.assert_close(pred_v.grad.to(torch.float64), gv_ref, atol=2e-6, rtol=2e-6)
        torch.testing.assert_close(pred_a.grad.to(torch.float64), ga_ref, atol=2e-6, rtol=2e-6)
    else:
        # BF16 cast boundary rounds the FP32 gradient back to BF16.
        torch.testing.assert_close(pred_v.grad, gv_ref.to(torch.bfloat16), atol=1e-2, rtol=1e-2)
        torch.testing.assert_close(pred_a.grad, ga_ref.to(torch.bfloat16), atol=1e-2, rtol=1e-2)


def test_sigma_to_timestep_matches_released_unipc_schedule() -> None:
    schedule = build_flow_unipc_schedule()
    for sigma_t, ts_t in zip(schedule.sigmas[:-1], schedule.timesteps, strict=True):
        assert sigma_to_timestep(float(sigma_t.item())) == int(ts_t.item())
    # Verify truncation toward zero (not rounding).
    assert sigma_to_timestep(0.9999) == 999
    assert sigma_to_timestep(0.0019) == 1


def test_mutations_fail_oracle_checks() -> None:
    gen = torch.Generator(device="cpu").manual_seed(7)
    clean_v = torch.randn((1, 8, 4), generator=gen, dtype=torch.float32)
    noise_v = torch.randn((1, 8, 4), generator=gen, dtype=torch.float32)
    clean_a = torch.randn((1, 4), generator=gen, dtype=torch.float32)
    noise_a = torch.randn((1, 4), generator=gen, dtype=torch.float32)
    pred_v = torch.randn((1, 8, 4), generator=gen, dtype=torch.float32)
    pred_a = torch.randn((1, 4), generator=gen, dtype=torch.float32)

    batch = prepare_velocity_batch(clean_v, noise_v, clean_a, noise_a, 0.37)
    good = compute_velocity_loss(pred_v, pred_a, batch.target_video, batch.target_audio)

    # 1. Flipped target sign (clean - noise) must diverge.
    flipped = compute_velocity_loss(pred_v, pred_a, -batch.target_video, batch.target_audio)
    assert not torch.isclose(flipped.video_loss, good.video_loss)

    # 2. Swapped streams must diverge (and fail shape check if unequal).
    same_clean_v = torch.randn((1, 4), generator=gen, dtype=torch.float32)
    same_noise_v = torch.randn((1, 4), generator=gen, dtype=torch.float32)
    same_pred_v = torch.randn((1, 4), generator=gen, dtype=torch.float32)
    same_batch = prepare_velocity_batch(same_clean_v, same_noise_v, clean_a, noise_a, 0.37)
    ok_same = compute_velocity_loss(
        same_pred_v, pred_a, same_batch.target_video, same_batch.target_audio
    )
    swapped = compute_velocity_loss(
        pred_a, same_pred_v, same_batch.target_video, same_batch.target_audio
    )
    assert not torch.isclose(swapped.total_loss, ok_same.total_loss)

    # 3. Single combined mean over both streams must differ from sum of per-stream means.
    combined_mean = (
        torch.cat(
            [
                (pred_v - batch.target_video).reshape(-1),
                (pred_a - batch.target_audio).reshape(-1),
            ]
        )
        .square()
        .mean()
    )
    assert not torch.isclose(combined_mean, good.total_loss)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"video_loss_weight": 0.5},
        {"audio_loss_weight": 2.0},
        {"conditional_only": False},
        {"cfg_enabled": True},
        {"text_dropout_prob": 0.1},
        {"num_train_timesteps": 1},
        {"num_train_timesteps": True},
    ],
)
def test_config_rejects_non_contract_options(kwargs: dict) -> None:
    with pytest.raises(VelocityObjectiveError):
        VelocityObjectiveConfig(**kwargs)


def test_input_validation_fails_closed() -> None:
    x = torch.ones(2, 2, dtype=torch.float32)
    y = torch.zeros(2, 2, dtype=torch.float32)

    for bad_sigma in (-0.01, 1.01, float("nan"), float("inf"), True):
        with pytest.raises(VelocityObjectiveError):
            add_flow_noise(x, y, bad_sigma)
        with pytest.raises(VelocityObjectiveError):
            sigma_to_timestep(bad_sigma)

    with pytest.raises(VelocityObjectiveError):
        velocity_target(x, torch.zeros(2, 3, dtype=torch.float32))
    with pytest.raises(VelocityObjectiveError):
        velocity_target(torch.ones(2, 2, dtype=torch.int32), torch.zeros(2, 2, dtype=torch.int32))
    with pytest.raises(VelocityObjectiveError):
        add_flow_noise(torch.tensor([float("nan")]), torch.tensor([0.0]), 0.5)
    with pytest.raises(VelocityObjectiveError):
        velocity_target(torch.empty(0, dtype=torch.float32), torch.empty(0, dtype=torch.float32))
