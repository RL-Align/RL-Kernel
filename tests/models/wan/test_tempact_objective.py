# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""CPU tests for TempAct objective & group advantages (RFC #1354 row 32).

WS1 fixed tiers from RFC #1354 §3:
- Loss and RMS-1-scaled velocity gradient vs FP64 oracle: ``WS1_RED_FP32``
  (atol=1e-4, rtol=1e-4).
- Advantages vs FP64 oracle: ``WS1_EW_FP32`` (atol=1e-5, rtol=1e-5).
"""

from __future__ import annotations

import math

import pytest
import torch

from rl_engine.models.wan.tempact_objective import (
    TempActObjectiveConfig,
    TempActObjectiveError,
    compute_tempact_advantages,
    compute_tempact_advantages_fp64,
    compute_tempact_loss,
    compute_tempact_loss_fp64,
    compute_transition_log_prob,
)

WS1_RED_FP32 = dict(atol=1.0e-4, rtol=1.0e-4)
WS1_EW_FP32 = dict(atol=1.0e-5, rtol=1.0e-5)


def _rms(t: torch.Tensor) -> float:
    return float(t.double().pow(2).mean().sqrt().item())


def _build_branch_inputs(
    target_ratio: float,
    *,
    sigma_t: float = 0.75,
    sigma_next: float = 0.5,
    seed: int = 1354,
    batch: int = 2,
    features: int = 32,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    """Construct tensors so normalized ratio hits ``target_ratio`` cleanly.

    Identity used by TempAct's normalized ratio:
        r_old = x_next - (1 - sigma_next) * (x - sigma_t * v_old)
        (log_ratio + ratio_bias_scale * mean((v - v_old)^2)) * ratio_norm_scale
            = -mean(r_old * (v - v_old)) / sigma_next
    Picking ``v = v_old + alpha * r_old`` places ``ratio`` exactly at
    ``exp(-alpha * mean(r_old^2) / sigma_next)`` without cancellation issues.
    """
    gen = torch.Generator(device="cpu").manual_seed(seed)
    latents = torch.randn((batch, features), generator=gen, dtype=torch.float64) * 0.5
    v_old = torch.randn((batch, features), generator=gen, dtype=torch.float64) * 0.5
    x0_old = latents - sigma_t * v_old
    r_old = torch.randn((batch, features), generator=gen, dtype=torch.float64)
    # Normalize each row so mean(r_old^2) == 1.0 identically.
    r_old = r_old / r_old.pow(2).mean(dim=1, keepdim=True).sqrt()
    next_latents = (1.0 - sigma_next) * x0_old + r_old
    alpha = -sigma_next * math.log(target_ratio)
    velocity = v_old + alpha * r_old
    ref_velocity = v_old + torch.randn((batch, features), generator=gen, dtype=torch.float64) * 0.4
    old_lp = compute_transition_log_prob(
        latents, next_latents, v_old, sigma_t, sigma_next, compute_dtype=torch.float64
    )
    return latents, next_latents, velocity, v_old, ref_velocity, old_lp


class TestConfigAndValidation:
    def test_rejects_invalid_config_and_step4(self) -> None:
        with pytest.raises(TempActObjectiveError, match="aux_loss_beta"):
            TempActObjectiveConfig(aux_loss_beta=0.1)
        with pytest.raises(TempActObjectiveError, match="ratio_norm"):
            TempActObjectiveConfig(ratio_norm=False)
        with pytest.raises(TempActObjectiveError, match="clip_range"):
            TempActObjectiveConfig(clip_range=0.0)
        with pytest.raises(TempActObjectiveError, match="adv_clip_max"):
            TempActObjectiveConfig(adv_clip_max=-1.0)
        with pytest.raises(TempActObjectiveError, match="kl_beta"):
            TempActObjectiveConfig(kl_beta=-1e-4)

        x = torch.zeros(2, 8, dtype=torch.float32)
        with pytest.raises(TempActObjectiveError, match="sigma_next"):
            compute_transition_log_prob(x, x, x, sigma_t=0.25, sigma_next=0.0)

    def test_rejects_bad_shapes_and_nonfinite(self) -> None:
        x, x_n, v, v_o, v_r, old_lp = _build_branch_inputs(1.0)
        adv = torch.zeros(x.shape[0], dtype=torch.float32)
        with pytest.raises(TempActObjectiveError, match="update_step"):
            compute_tempact_loss(
                x, x_n, v, v_o, v_r, old_lp, adv, sigma_t=0.75, sigma_next=0.5, update_step=-1
            )
        with pytest.raises(TempActObjectiveError, match="shape"):
            compute_tempact_loss(
                x, x_n[:-1], v, v_o, v_r, old_lp, adv, sigma_t=0.75, sigma_next=0.5
            )
        bad_v = v.clone()
        bad_v[0, 0] = float("nan")
        with pytest.raises(TempActObjectiveError, match="finite"):
            compute_tempact_loss(x, x_n, bad_v, v_o, v_r, old_lp, adv, sigma_t=0.75, sigma_next=0.5)
        with pytest.raises(TempActObjectiveError, match="at least 2"):
            compute_tempact_advantages(torch.tensor([[1.0]]))


@pytest.mark.parametrize(
    ("ratio_case", "target_ratio"),
    [
        ("inside", 1.0 + 3.0e-6),
        ("above", 1.0 + 5.0e-5),
        ("below", 1.0 - 5.0e-5),
    ],
)
@pytest.mark.parametrize("adv_val", [1.2, -1.2, 3.5, -3.5])
@pytest.mark.parametrize("update_step", [0, 1])
def test_loss_and_velocity_grad_match_fp64_all_branches(
    ratio_case: str, target_ratio: float, adv_val: float, update_step: int
) -> None:
    sigma_t, sigma_next = 0.75, 0.5
    cfg = TempActObjectiveConfig()
    x64, xn64, v0_64, vo64, vr64, olp64 = _build_branch_inputs(
        target_ratio, sigma_t=sigma_t, sigma_next=sigma_next, seed=100 + int(abs(adv_val) * 10)
    )
    adv64 = torch.full((x64.shape[0],), adv_val, dtype=torch.float64)

    # Round inputs to FP32 first so both FP32 candidate and FP64 oracle evaluate identical values.
    x32, xn32, v0_32, vo32, vr32, olp32, adv32 = (
        t.float() for t in (x64, xn64, v0_64, vo64, vr64, olp64, adv64)
    )
    v_ref = v0_32.double().requires_grad_(True)
    res_ref = compute_tempact_loss_fp64(
        x32.double(),
        xn32.double(),
        v_ref,
        vo32.double(),
        vr32.double(),
        olp32.double(),
        adv32.double(),
        sigma_t=sigma_t,
        sigma_next=sigma_next,
        update_step=update_step,
        config=cfg,
    )
    res_ref.total_loss.backward()

    v_got = v0_32.clone().requires_grad_(True)
    res_got = compute_tempact_loss(
        x32,
        xn32,
        v_got,
        vo32,
        vr32,
        olp32,
        adv32,
        sigma_t=sigma_t,
        sigma_next=sigma_next,
        update_step=update_step,
        config=cfg,
    )
    res_got.total_loss.backward()

    # Ensure both FP32 and FP64 took the exact intended clip branch.
    assert res_got.kl_enabled is (update_step % 2 == 0)
    assert res_ref.kl_enabled is res_got.kl_enabled
    if ratio_case == "inside":
        assert bool((torch.abs(res_ref.ratio - 1.0) < cfg.clip_range).all())
        assert bool((torch.abs(res_got.ratio - 1.0) < cfg.clip_range).all())
    elif ratio_case == "above":
        assert bool((res_ref.ratio > 1.0 + cfg.clip_range).all())
        assert bool((res_got.ratio > 1.0 + cfg.clip_range).all())
    else:
        assert bool((res_ref.ratio < 1.0 - cfg.clip_range).all())
        assert bool((res_got.ratio < 1.0 - cfg.clip_range).all())

    # Loss check under WS1 FP32 reduction tier.
    torch.testing.assert_close(res_got.total_loss.double(), res_ref.total_loss, **WS1_RED_FP32)
    torch.testing.assert_close(res_got.policy_loss.double(), res_ref.policy_loss, **WS1_RED_FP32)

    # Exact-zero gradient contract when clipped and KL is off.
    is_clipped_zero = (not res_ref.kl_enabled) and (
        (adv_val > 0 and ratio_case == "above") or (adv_val < 0 and ratio_case == "below")
    )
    if is_clipped_zero:
        assert torch.all(v_ref.grad == 0.0)
        assert torch.all(v_got.grad == 0.0)
    else:
        scale = _rms(v_ref.grad)
        assert scale > 0.0
        torch.testing.assert_close(v_got.grad.double() / scale, v_ref.grad / scale, **WS1_RED_FP32)


def test_sensitivity_kl_clip_and_plain_ratio_negative_controls() -> None:
    """Wrong KL, clip_range, branch sign, or plain ratio shifts loss/grad >= 10x tier."""
    sigma_t, sigma_next = 0.75, 0.5
    cfg = TempActObjectiveConfig()
    threshold = 10.0 * WS1_RED_FP32["atol"]  # 1e-3

    # (a) Missing KL term on even update_step changes RMS-1-scaled gradient >= 10x tier.
    x, xn, v0, vo, vr, olp = _build_branch_inputs(1.0 + 5.0e-5, seed=201)
    x32, xn32, v0_32, vo32, vr32, olp32 = (t.float() for t in (x, xn, v0, vo, vr, olp))
    adv = torch.full((x.shape[0],), 1.5, dtype=torch.float32)

    v_on = v0_32.clone().requires_grad_(True)
    res_on = compute_tempact_loss(
        x32,
        xn32,
        v_on,
        vo32,
        vr32,
        olp32,
        adv,
        sigma_t=sigma_t,
        sigma_next=sigma_next,
        update_step=0,
    )
    res_on.total_loss.backward()
    v_off = v0_32.clone().requires_grad_(True)
    res_off = compute_tempact_loss(
        x32,
        xn32,
        v_off,
        vo32,
        vr32,
        olp32,
        adv,
        sigma_t=sigma_t,
        sigma_next=sigma_next,
        update_step=1,
    )
    res_off.total_loss.backward()
    grad_shift_kl = (v_on.grad - v_off.grad).double().abs().max().item() / _rms(v_on.grad)
    assert grad_shift_kl >= threshold

    # (b) Wrong clip_range (1e-4 vs 1e-5) on clipped branch changes RMS-1-scaled grad >= 10x tier.
    v_c = v0_32.clone().requires_grad_(True)
    res_c = compute_tempact_loss(
        x32,
        xn32,
        v_c,
        vo32,
        vr32,
        olp32,
        adv,
        sigma_t=sigma_t,
        sigma_next=sigma_next,
        update_step=1,
        config=TempActObjectiveConfig(clip_range=1e-4),
    )
    res_c.total_loss.backward()
    grad_shift_clip = (v_c.grad - v_off.grad).double().abs().max().item() / _rms(v_c.grad)
    assert grad_shift_clip >= threshold

    # (c) Plain ratio exp(log_ratio) diverges strongly from normalized ratio when v != v_old.
    gen = torch.Generator(device="cpu").manual_seed(202)
    pert = torch.randn(v0.shape, generator=gen, dtype=v0.dtype) * 0.25
    v_pert = v0 + pert
    lp_norm = compute_transition_log_prob(
        x, xn, v_pert, sigma_t, sigma_next, compute_dtype=torch.float64
    )
    log_ratio_plain = lp_norm - olp
    plain_ratio = torch.exp(log_ratio_plain)
    res_norm = compute_tempact_loss_fp64(
        x,
        xn,
        v_pert,
        vo,
        vr,
        olp,
        adv.double(),
        sigma_t=sigma_t,
        sigma_next=sigma_next,
        update_step=1,
        config=cfg,
    )
    ratio_diff = (plain_ratio - res_norm.ratio).abs().max().item()
    assert ratio_diff >= threshold


def test_advantages_two_groups_equal_reward_and_negative_controls() -> None:
    rewards = torch.tensor(
        [
            [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
            [0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.4, 1.6],
        ],
        dtype=torch.float32,
    )
    got = compute_tempact_advantages(rewards)
    ref = compute_tempact_advantages_fp64(rewards)

    assert torch.all(got[0] == 0.0)
    torch.testing.assert_close(got.double(), ref, **WS1_EW_FP32)

    # Negative control 1: dividing by each group's own std diverges >> 10x limit.
    group_std = rewards.std(dim=1, keepdim=True, correction=1)
    wrong_group_adv = (rewards - rewards.mean(dim=1, keepdim=True)) / (group_std + 1e-6)
    with pytest.raises(AssertionError):
        torch.testing.assert_close(wrong_group_adv.double(), ref, **WS1_EW_FP32)
    assert (wrong_group_adv[1].double() - ref[1]).abs().max().item() >= 10.0 * WS1_EW_FP32["atol"]

    # Negative control 2: population std (correction=0) diverges from Bessel-corrected std.
    wrong_ddof0 = (rewards - rewards.mean(dim=1, keepdim=True)) / (rewards.std(correction=0) + 1e-6)
    with pytest.raises(AssertionError):
        torch.testing.assert_close(wrong_ddof0.double(), ref, **WS1_EW_FP32)


def test_batch_invariance_per_sample_quantities() -> None:
    x, xn, v, vo, vr, olp = _build_branch_inputs(1.0 + 3.0e-6, seed=303, batch=4, features=30)
    x32, xn32, v32, vo32, vr32, olp32 = (t.float() for t in (x, xn, v, vo, vr, olp))
    adv = torch.tensor([0.5, -1.2, 2.8, -0.3], dtype=torch.float32)

    v_full = v32.clone().requires_grad_(True)
    res_full = compute_tempact_loss(
        x32, xn32, v_full, vo32, vr32, olp32, adv, sigma_t=0.75, sigma_next=0.5, update_step=0
    )
    res_full.total_loss.backward()

    idx = 2
    v_one = v32[idx : idx + 1].clone().requires_grad_(True)
    res_one = compute_tempact_loss(
        x32[idx : idx + 1],
        xn32[idx : idx + 1],
        v_one,
        vo32[idx : idx + 1],
        vr32[idx : idx + 1],
        olp32[idx : idx + 1],
        adv[idx : idx + 1],
        sigma_t=0.75,
        sigma_next=0.5,
        update_step=0,
    )
    res_one.total_loss.backward()

    assert torch.equal(
        res_full.log_ratio[idx : idx + 1].view(torch.int32), res_one.log_ratio.view(torch.int32)
    )
    assert torch.equal(
        res_full.v_delta[idx : idx + 1].view(torch.int32), res_one.v_delta.view(torch.int32)
    )
    assert torch.equal(
        res_full.ratio[idx : idx + 1].view(torch.int32), res_one.ratio.view(torch.int32)
    )
    torch.testing.assert_close(v_full.grad[idx : idx + 1] * 4.0, v_one.grad, atol=1e-6, rtol=1e-6)
