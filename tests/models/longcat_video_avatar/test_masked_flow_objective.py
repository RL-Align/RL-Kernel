# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

import pytest
import torch

from rl_engine.models.longcat_video_avatar.masked_flow_objective import MaskedFlowObjective
from rl_engine.models.longcat_video_avatar.schedule_phase_plan import SchedulePhasePlan
from rl_engine.models.longcat_video_avatar.video_latent_layout import VideoLatentLayout


def test_masked_flow_against_fp64_velocity():
    layout = VideoLatentLayout(frames=13, height=16, width=32)
    rng = torch.Generator().manual_seed(17)
    clean, noise, raw = torch.randn(3, 3, *layout.latent_shape, generator=rng).unbind()
    sigma = SchedulePhasePlan().sigmas[[1, 6, 3]]
    fixed = layout.first_frame_mask(3).clone()
    fixed[1, 2:] = True
    fixed[2] = True

    objective = MaskedFlowObjective(clean, noise, sigma, fixed)
    loss = objective.loss(raw.requires_grad_())
    (grad,) = torch.autograd.grad(loss, raw)

    # Independently gather each sample's generated frames in scheduler velocity space.
    reference = clean.double().clone()
    target = torch.zeros_like(reference)
    pred = raw.detach().double().requires_grad_()
    losses = []
    for i, frames in enumerate(([1, 2, 3], [1], [])):
        x = clean[i, :, frames].double()
        velocity = noise[i, :, frames].double() - x
        reference[i, :, frames] = x + sigma[i].double() * velocity
        target[i, :, frames] = -velocity
        residual = -pred[i, :, frames] - velocity
        losses.append(residual.square().sum() / max(residual.numel(), 1))
    expected = torch.stack(losses).mean()
    (expected_grad,) = torch.autograd.grad(expected, pred)
    torch.testing.assert_close(objective.noisy, reference.float())
    torch.testing.assert_close(objective.target, target.float())
    torch.testing.assert_close(loss, expected.float())
    torch.testing.assert_close(grad, expected_grad.float())
    assert not grad[:, :, 0].any() and not grad[2].any()


def test_fully_fixed_batch_has_zero_loss_and_gradient():
    clean = torch.ones(2, 16, 1, 2, 2)
    fixed = VideoLatentLayout(frames=1).first_frame_mask(2)
    objective = MaskedFlowObjective(clean, -clean, torch.tensor(0.5), fixed)
    raw = clean.clone().requires_grad_()
    loss = objective.loss(raw)
    assert loss.item() == 0 and not torch.autograd.grad(loss, raw)[0].any()
    assert torch.equal(objective.noisy, clean)
    with pytest.raises(ValueError, match="nonempty"):
        MaskedFlowObjective(clean[:0], clean[:0], torch.tensor(0.5), fixed[:0])


def test_shared_sigma_keeps_first_frame_without_an_explicit_mask_bit():
    clean = torch.ones(2, 1, 2, 1, 1)
    fixed = torch.zeros(2, 2, dtype=torch.bool)
    objective = MaskedFlowObjective(clean, -clean, torch.tensor(0.25), fixed)
    assert objective.noisy.flatten().tolist() == [1.0, 0.5, 1.0, 0.5]
    assert objective.loss(torch.zeros_like(clean)).item() == 4.0
    for invalid in (float("nan"), -0.1, 1000.0):
        with pytest.raises(ValueError, match="sigma"):
            MaskedFlowObjective(clean, -clean, torch.tensor([0.25, invalid]), fixed)
