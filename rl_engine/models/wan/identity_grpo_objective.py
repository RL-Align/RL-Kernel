# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Loss and advantages of Identity-GRPO for Wan VACE, without a model (RFC #1353 row 20).

Follows alibaba/identity-grpo at c46b2c09dd4d (MIT, Copyright (c) 2025 Alibaba): the training loop
of ``train_wan2_1_vace.py`` and ``PerPromptStatTracker`` of ``flow_grpo/stat_tracking.py``.

A raised error stops only the process that raises it. The training loop must stop the others.
"""

from __future__ import annotations

import math
from collections.abc import Hashable, Sequence
from typing import NamedTuple

import numpy as np
import torch
from torch import Tensor

from rl_engine.models.wan.fixtures import IDENTITY_GRPO
from rl_engine.reference.wan.timestep_condition import tree_sum_lastdim_fp32

_SETTINGS = IDENTITY_GRPO["settings"]
_STD_EPS = 1e-4  # In the code of the tracker, not in the recipe's config.


class IdentityGRPOLoss(NamedTuple):
    loss: Tensor  # FP64 scalar, the only field with a gradient
    policy_loss: Tensor  # FP64 [B]
    kl: Tensor  # FP32 [B], before its weight
    ratio: Tensor  # FP32 [B], before the clip


def identity_grpo_loss(
    log_prob: Tensor,
    old_log_prob: Tensor,
    advantages: Tensor,
    mean: Tensor,
    reference_mean: Tensor,
    std: Tensor,
    *,
    clip_range: float = _SETTINGS["train.clip_range"],
    adv_clip_max: float = _SETTINGS["train.adv_clip_max"],
    kl_weight: float = _SETTINGS["train.beta"],
) -> IdentityGRPOLoss:
    """Clipped policy loss plus the KL term against the model without the adapter, for one step.

    With ``A`` the advantage clipped to ``[-adv_clip_max, adv_clip_max]`` and
    ``r = exp(log_prob - old_log_prob)``, the loss is the mean over the samples of
    ``max(-A * r, -A * clip(r, 1 - clip_range, 1 + clip_range))
    + kl_weight * average((mean - reference_mean)**2) / (2 * std**2)``.

    The loss is FP64 because the advantages are, as in the recipe. The gradients of ``log_prob`` and
    ``mean`` are FP32. The average has a fixed order, so the other samples of the batch do not
    change ``policy_loss``, ``kl`` and ``ratio``.

    Args:
        log_prob: Log-probability of the stored action under the policy, FP32 ``[B]``.
        old_log_prob: The same under the policy that sampled it, FP32 ``[B]``.
        advantages: Result of :func:`identity_grpo_advantages`, FP64 ``[B]``.
        mean: ``prev_sample_mean`` of the policy, FP32 ``[B, ...]``.
        reference_mean: The same without the adapter, computed under ``torch.no_grad()``.
        std: ``std_dev_t`` of :func:`rl_engine.ops.sampling.vace_sde.vace_sde_step`, FP32, one
            value per sample. In the recipe this name is the factor without ``sqrt(-delta)``.

    Raises for a gradient on a fixed input, and if only one of ``log_prob`` and ``mean`` has one.
    The checks read their results on the host.

    Not checked here:

    - Whether all values belong to the same sample and step, ``old_log_prob`` to the policy that
      sampled, and whether ``advantages`` are normalized. The caller matches them by its record.
    - Whether the adapter was off for ``reference_mean``. If it was on, the KL term is zero. That
      is also the right value before the first update.
    - Whether ``std`` has its factor ``sqrt(-delta)``: the divisor is ``2 * s**2 * (-delta)``.
    """
    fixed = {
        "old_log_prob": old_log_prob,
        "advantages": advantages,
        "reference_mean": reference_mean,
        "std": std,
    }
    for name, value in {"log_prob": log_prob, "mean": mean, **fixed}.items():
        dtype = torch.float64 if name == "advantages" else torch.float32
        if value.dtype != dtype:
            raise TypeError(f"{name} must be {dtype}, got {value.dtype}")

    batch = mean.shape[:1]
    if any(value.shape != batch for value in (log_prob, old_log_prob, advantages)):
        raise ValueError("log_prob, old_log_prob and advantages must have the shape [B]")
    if not mean.numel() or mean.ndim < 2 or reference_mean.shape != mean.shape:
        raise ValueError(
            "mean and reference_mean must be nonempty, and must have the shape [B, ...]"
        )
    if std.shape[:1] != batch or std.numel() != len(mean):
        raise ValueError("std must have the shape [B] or [B, 1, 1, 1, 1]")

    for name, value in fixed.items():
        if value.requires_grad:
            raise ValueError(f"{name} must not require a gradient")
    if log_prob.requires_grad != mean.requires_grad:
        raise ValueError("log_prob and mean must both require a gradient, or none of them")

    # Written so that NaN fails.
    if not (0 < clip_range < 1 and 0 < adv_clip_max < math.inf and 0 <= kl_weight < math.inf):
        raise ValueError("the settings must be finite and positive, with clip_range below 1")
    twice_variance = 2 * std.reshape(-1).square()
    normal = (twice_variance >= torch.finfo(torch.float32).tiny) & twice_variance.isfinite()
    if not normal.all():
        raise ValueError("std must have a normal, finite FP32 square")
    # The clips would hide an infinite advantage or old log-probability in a finite loss.
    if not all(value.isfinite().all() for value in (log_prob, old_log_prob, advantages)):
        raise ValueError("log_prob, old_log_prob and advantages must be finite")

    ratio = torch.exp(log_prob - old_log_prob)
    clipped_advantages = advantages.clamp(-adv_clip_max, adv_clip_max)
    # Without the clip of the ratio, because a finite clipped loss can have a NaN gradient.
    unclipped_loss = -clipped_advantages * ratio
    if not unclipped_loss.float().isfinite().all():
        raise ValueError("the advantage times the probability ratio overflows FP32")
    squares = (mean - reference_mean).square().flatten(1)
    kl = tree_sum_lastdim_fp32(squares) / squares.shape[1] / twice_variance
    if not kl.isfinite().all():
        raise ValueError("the KL term is not finite")

    policy_loss = torch.maximum(
        unclipped_loss,
        -clipped_advantages * ratio.clamp(1.0 - clip_range, 1.0 + clip_range),
    )
    loss = policy_loss.mean() + kl_weight * kl.mean()
    return IdentityGRPOLoss(loss, policy_loss.detach(), kl.detach(), ratio.detach())


def identity_grpo_advantages(rewards: Tensor, prompts: Sequence[Hashable]) -> Tensor:
    """Normalize the rewards within each prompt group; FP64 ``[N]``, on the device of ``rewards``.

    Each group uses its own mean and its population standard deviation plus 1e-4, both in FP64. A
    group with equal rewards gets exact zeros.

    Args:
        rewards: ``[N]``, gathered from **all** processes, and converted to FP32 as in the recipe.
            Part of a group is not detected, unless it is a single sample.
        prompts: One key per reward; equal keys form a group. Not a tensor: its elements are never
            equal keys. The recipe takes the prompt text alone, so samples with other reference
            images share a group there.

    A group of one raises, where the recipe returns zero: it comes from rewards that were not
    gathered, or from keys that are never equal. Other group sizes than the recipe's 8 are accepted.
    """
    if rewards.ndim != 1 or not len(rewards) or len(prompts) != len(rewards):
        raise ValueError("expected nonempty rewards of shape [N] and one key for each")
    # The recipe's step before its FP64 statistics. Equal FP32 values add up exactly in FP64, so
    # their advantages are exactly 0, and the trainer drops samples by that test.
    rewards = rewards.float()
    if not rewards.isfinite().all():
        raise ValueError("rewards must be finite in FP32")

    groups: dict[Hashable, list[int]] = {}
    for index, prompt in enumerate(prompts):
        groups.setdefault(prompt, []).append(index)
    if min(map(len, groups.values())) < 2:
        raise ValueError("a prompt group has one sample: rewards not gathered, or keys never equal")

    values = rewards.cpu().double().numpy()
    advantages = np.empty_like(values)
    for indices in groups.values():
        group = values[indices]
        advantages[indices] = (group - np.mean(group)) / (np.std(group) + _STD_EPS)
    return torch.from_numpy(advantages).to(rewards.device)
