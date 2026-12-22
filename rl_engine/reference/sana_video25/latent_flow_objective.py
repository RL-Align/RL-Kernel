# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""SANA-Video 2.5 training objective on sealed latents (RFC #1177 row 23).

Mirrors the training step of ``train_video_scripts/train_sana_video25.py`` at
NVlabs/Sana@21146e6d9b154bb9e5821d8c8f4f22afec7746d6 (git blob 78c13e73) after the encoders.
Every random value is an input. Latents, noise, clock and predictions are float32, as upstream,
where only the denoiser call between the two functions runs in bfloat16.
"""

import torch
import torch.nn.functional as F

from rl_engine.reference.sana_video25.base_schedule_rng import shift_sigma

VIDEO_SHIFT, AUDIO_SHIFT = 6.0, 2.0  # the released training shifts, not the sampler's 12 and 3


def denoiser_inputs(
    video, audio, noise_v, noise_a, clock, drop, text, text_mask, null_text, null_mask
):
    """Noised video and audio, their sigmas, text and mask, in upstream's argument order.

    ``clock`` is the logit-normal sample both streams share and ``drop`` the text dropout
    decision, one value per sample. A dropped sample gets the features and mask of the empty prompt.
    """
    sigma_v, sigma_a = shift_sigma(clock, VIDEO_SHIFT), shift_sigma(clock, AUDIO_SHIFT)
    sv, sa = sigma_v.view(-1, 1, 1, 1, 1), sigma_a.view(-1, 1, 1)
    return (
        (1 - sv) * video + sv * noise_v,
        (1 - sa) * audio + sa * noise_a,
        sigma_v,
        sigma_a,
        torch.where(drop[:, None, None], null_text, text),
        torch.where(drop[:, None], null_mask, text_mask),
    )


def flow_loss(pred_v, pred_a, video, audio, noise_v, noise_a):
    """Video MSE, audio MSE and their sum. Each stream's target is ``noise - clean``."""
    loss_v = F.mse_loss(pred_v, noise_v - video)
    loss_a = F.mse_loss(pred_a, noise_a - audio)
    return loss_v, loss_a, loss_v + loss_a
