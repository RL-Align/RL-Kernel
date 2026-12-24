# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Model-free CPU TempAct loss and group-advantage functions (RFC #1354 row 32).

Matches the published TempAct Self-Forcing configuration and training loop at
commit ``83096848b86fd58fb7b9fc0ac7ebf6e42391524d``:
- ``config/self_forcing.py``:
  - ``clip_range = 1e-5``
  - ``diffusion_adv_clip_max = 2.0``
  - ``diffusion_kl_beta = 0.0005``
  - ``aux_loss_beta = 0.0`` (fail-closed if non-zero)
  - ``ratio_norm = True`` (fail-closed if disabled)
- ``scripts/train_flow_grpo_llm_diffusion_mix_acc.py``:
  - Group-centered advantages divided by the global standard deviation across all
    samples (PyTorch's default Bessel correction, ``correction=1``) plus ``1e-6``.
  - Normalized ratio:
    ``exp((log_ratio + ratio_bias_scale * v_delta) * ratio_norm_scale)`` where
    ``ratio_bias_scale = (1 - sigma_next)^2 * sigma_t^2 / (2 * sigma_next^2)``,
    ``ratio_norm_scale = sigma_next / ((1 - sigma_next) * sigma_t)``, and
    ``v_delta = mean((v - v_old)^2)``.
  - Clipped PPO/GRPO surrogate loss with advantage clamping.
  - KL penalty ``kl_beta * mean((v - v_ref)^2)`` applied on even update steps
    (``(update_step % kl_update_period) == 0``), matching TempAct's
    ``(accum_steps // effective_grad_accum_steps) % 2 == 0`` schedule.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor

OBJECTIVE_ID = "streaming-wan-tempact-v1"
LOG_SQRT_2PI = 0.5 * math.log(2.0 * math.pi)


class TempActObjectiveError(ValueError):
    """Raised when TempAct objective config or inputs violate the RFC #1354 contract."""


@dataclass(frozen=True)
class TempActObjectiveConfig:
    """Published TempAct Self-Forcing training objective settings."""

    clip_range: float = 1e-5
    adv_clip_max: float = 2.0
    kl_beta: float = 0.0005
    aux_loss_beta: float = 0.0
    ratio_norm: bool = True
    std_eps: float = 1e-6
    kl_update_period: int = 2

    def __post_init__(self) -> None:
        for name, val in (
            ("clip_range", self.clip_range),
            ("adv_clip_max", self.adv_clip_max),
            ("kl_beta", self.kl_beta),
            ("aux_loss_beta", self.aux_loss_beta),
            ("std_eps", self.std_eps),
        ):
            if isinstance(val, bool) or not isinstance(val, (int, float)):
                raise TempActObjectiveError(f"{name} must be a finite number, got {val!r}")
            if not math.isfinite(float(val)):
                raise TempActObjectiveError(f"{name} must be finite, got {val!r}")

        if float(self.clip_range) <= 0.0:
            raise TempActObjectiveError(f"clip_range must be > 0, got {self.clip_range!r}")
        if float(self.adv_clip_max) <= 0.0:
            raise TempActObjectiveError(f"adv_clip_max must be > 0, got {self.adv_clip_max!r}")
        if float(self.kl_beta) < 0.0:
            raise TempActObjectiveError(f"kl_beta must be >= 0, got {self.kl_beta!r}")
        if float(self.std_eps) <= 0.0:
            raise TempActObjectiveError(f"std_eps must be > 0, got {self.std_eps!r}")
        if float(self.aux_loss_beta) != 0.0:
            raise TempActObjectiveError(
                "aux_loss_beta must be 0.0 for the published Self-Forcing TempAct config, "
                f"got {self.aux_loss_beta!r}"
            )
        if not isinstance(self.ratio_norm, bool) or not self.ratio_norm:
            raise TempActObjectiveError("ratio_norm must be True per RFC #1354 row 32")
        if (
            isinstance(self.kl_update_period, bool)
            or not isinstance(self.kl_update_period, int)
            or self.kl_update_period < 1
        ):
            raise TempActObjectiveError(
                f"kl_update_period must be an integer >= 1, got {self.kl_update_period!r}"
            )


@dataclass(frozen=True)
class TempActLossResult:
    """Loss terms and diagnostics from a single TempAct objective evaluation."""

    total_loss: Tensor
    policy_loss: Tensor
    kl_loss: Tensor
    kl_enabled: bool
    ratio: Tensor
    log_ratio: Tensor
    v_delta: Tensor
    clipped_advantages: Tensor
    clipfrac: Tensor


def _resolve_config(config: TempActObjectiveConfig | None) -> TempActObjectiveConfig:
    return TempActObjectiveConfig() if config is None else config


def _validate_sigmas(sigma_t: float | int, sigma_next: float | int) -> tuple[float, float]:
    for name, val in (("sigma_t", sigma_t), ("sigma_next", sigma_next)):
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            raise TempActObjectiveError(f"{name} must be a finite float, got {val!r}")
    s_t = float(sigma_t)
    s_n = float(sigma_next)
    if not (math.isfinite(s_t) and math.isfinite(s_n)):
        raise TempActObjectiveError(f"sigma pair must be finite, got ({sigma_t!r}, {sigma_next!r})")
    if not (0.0 < s_t <= 1.0):
        raise TempActObjectiveError(f"sigma_t must lie in (0, 1], got {s_t!r}")
    if not (0.0 < s_n < 1.0):
        raise TempActObjectiveError(
            f"sigma_next must lie in (0, 1) for defined transition density "
            f"(step 4 has sigma_next == 0), got {s_n!r}"
        )
    return s_t, s_n


def _validate_finite_tensor(name: str, tensor: Tensor) -> None:
    if not isinstance(tensor, Tensor):
        raise TempActObjectiveError(f"{name} must be a torch.Tensor, got {type(tensor).__name__}")
    if not tensor.is_floating_point():
        raise TempActObjectiveError(f"{name} must be floating-point, got {tensor.dtype}")
    if not bool(torch.isfinite(tensor).all().item()):
        raise TempActObjectiveError(f"{name} must contain only finite values")


def _pairwise_tree_mean_rows(x: Tensor, compute_dtype: torch.dtype) -> Tensor:
    """Batch-invariant fixed pairwise-tree row mean over dim 1 of a 2-D tensor."""
    x_c = x.to(compute_dtype)
    if x_c.ndim != 2:
        raise TempActObjectiveError(f"expected 2-D tensor for row mean, got {tuple(x_c.shape)}")
    width = x_c.shape[1]
    if width == 0:
        raise TempActObjectiveError("cannot reduce empty feature dimension")
    padded = 1 << (width - 1).bit_length()
    if padded != width:
        x_c = F.pad(x_c, (0, padded - width))
    while x_c.shape[1] > 1:
        half = x_c.shape[1] // 2
        x_c = x_c[:, :half] + x_c[:, half:]
    return x_c[:, 0] / float(width)


def compute_transition_log_prob(
    latents: Tensor,
    next_latents: Tensor,
    velocity: Tensor,
    sigma_t: float | int,
    sigma_next: float | int,
    *,
    compute_dtype: torch.dtype = torch.float32,
) -> Tensor:
    """Compute batch-invariant per-element-mean Gaussian transition log-probability."""
    if compute_dtype not in (torch.float32, torch.float64):
        raise TempActObjectiveError(
            f"compute_dtype must be float32 or float64, got {compute_dtype}"
        )
    s_t, s_n = _validate_sigmas(sigma_t, sigma_next)
    for name, tensor in (
        ("latents", latents),
        ("next_latents", next_latents),
        ("velocity", velocity),
    ):
        _validate_finite_tensor(name, tensor)
    if latents.ndim < 2 or latents.shape[0] < 1:
        raise TempActObjectiveError(
            f"latents must have shape (B, ...) with ndim >= 2, got {tuple(latents.shape)}"
        )
    if next_latents.shape != latents.shape or velocity.shape != latents.shape:
        raise TempActObjectiveError(
            "latents, next_latents, and velocity must share identical shapes; "
            f"got {tuple(latents.shape)}, {tuple(next_latents.shape)}, {tuple(velocity.shape)}"
        )

    x = latents.to(compute_dtype)
    x_next = next_latents.to(compute_dtype)
    v = velocity.to(compute_dtype)
    x0 = x - s_t * v
    mean = (1.0 - s_n) * x0
    z = (x_next - mean) / s_n
    const = -math.log(s_n) - LOG_SQRT_2PI
    lp_elem = -0.5 * (z * z) + const
    return _pairwise_tree_mean_rows(lp_elem.flatten(1), compute_dtype)


def _compute_advantages_impl(
    rewards: Tensor,
    *,
    config: TempActObjectiveConfig | None,
    compute_dtype: torch.dtype,
) -> Tensor:
    cfg = _resolve_config(config)
    _validate_finite_tensor("rewards", rewards)
    if rewards.ndim != 2 or rewards.shape[0] < 1 or rewards.shape[1] < 1:
        raise TempActObjectiveError(
            f"rewards must be 2-D (num_groups, group_size), got {tuple(rewards.shape)}"
        )
    if rewards.numel() < 2:
        raise TempActObjectiveError(
            "rewards must contain at least 2 elements for Bessel-corrected std"
        )
    r = rewards.to(compute_dtype)
    centered = r - r.mean(dim=1, keepdim=True)
    global_std = r.std(correction=1)
    return centered / (global_std + float(cfg.std_eps))


def compute_tempact_advantages(
    rewards: Tensor,
    *,
    config: TempActObjectiveConfig | None = None,
) -> Tensor:
    """Compute TempAct diffusion advantages in FP32.

    Matches TempAct's ``train_flow_grpo_llm_diffusion_mix_acc.py``:
    ``(r - r.mean(dim=1, keepdim=True)) / (r.std(correction=1) + 1e-6)``.
    """
    return _compute_advantages_impl(rewards, config=config, compute_dtype=torch.float32)


def compute_tempact_advantages_fp64(
    rewards: Tensor,
    *,
    config: TempActObjectiveConfig | None = None,
) -> Tensor:
    """FP64 oracle for :func:`compute_tempact_advantages`."""
    return _compute_advantages_impl(rewards, config=config, compute_dtype=torch.float64)


def _compute_loss_impl(
    latents: Tensor,
    next_latents: Tensor,
    velocity: Tensor,
    old_velocity: Tensor,
    ref_velocity: Tensor,
    old_log_prob: Tensor,
    advantages: Tensor,
    *,
    sigma_t: float | int,
    sigma_next: float | int,
    update_step: int,
    config: TempActObjectiveConfig | None,
    compute_dtype: torch.dtype,
) -> TempActLossResult:
    cfg = _resolve_config(config)
    s_t, s_n = _validate_sigmas(sigma_t, sigma_next)
    if isinstance(update_step, bool) or not isinstance(update_step, int) or update_step < 0:
        raise TempActObjectiveError(
            f"update_step must be a non-negative integer, got {update_step!r}"
        )

    for name, tensor in (
        ("latents", latents),
        ("next_latents", next_latents),
        ("velocity", velocity),
        ("old_velocity", old_velocity),
        ("ref_velocity", ref_velocity),
        ("old_log_prob", old_log_prob),
        ("advantages", advantages),
    ):
        _validate_finite_tensor(name, tensor)

    if latents.ndim < 2 or latents.shape[0] < 1:
        raise TempActObjectiveError(
            f"latents must have shape (B, ...) with ndim >= 2, got {tuple(latents.shape)}"
        )
    expected_shape = latents.shape
    for name, tensor in (
        ("next_latents", next_latents),
        ("velocity", velocity),
        ("old_velocity", old_velocity),
        ("ref_velocity", ref_velocity),
    ):
        if tensor.shape != expected_shape:
            raise TempActObjectiveError(
                f"{name} shape {tuple(tensor.shape)} does not match latents {tuple(expected_shape)}"
            )
    batch = expected_shape[0]
    if old_log_prob.shape != (batch,):
        raise TempActObjectiveError(
            f"old_log_prob must have shape ({batch},), got {tuple(old_log_prob.shape)}"
        )
    if advantages.shape != (batch,):
        raise TempActObjectiveError(
            f"advantages must have shape ({batch},), got {tuple(advantages.shape)}"
        )

    current_log_prob = compute_transition_log_prob(
        latents, next_latents, velocity, s_t, s_n, compute_dtype=compute_dtype
    )
    log_ratio = current_log_prob - old_log_prob.to(compute_dtype)

    v = velocity.to(compute_dtype)
    v_old = old_velocity.to(compute_dtype)
    v_ref = ref_velocity.to(compute_dtype)
    v_delta = _pairwise_tree_mean_rows(((v - v_old) ** 2).flatten(1), compute_dtype)

    ratio_bias_scale = ((1.0 - s_n) ** 2) * (s_t**2) / (2.0 * (s_n**2))
    ratio_norm_scale = s_n / ((1.0 - s_n) * s_t)
    ratio = torch.exp((log_ratio + ratio_bias_scale * v_delta) * ratio_norm_scale)

    adv_clipped = torch.clamp(
        advantages.to(compute_dtype), -float(cfg.adv_clip_max), float(cfg.adv_clip_max)
    )
    unclipped = -adv_clipped * ratio
    clipped = -adv_clipped * torch.clamp(
        ratio, 1.0 - float(cfg.clip_range), 1.0 + float(cfg.clip_range)
    )
    policy_loss = torch.maximum(unclipped, clipped).mean()

    kl_per_sample = _pairwise_tree_mean_rows(((v - v_ref) ** 2).flatten(1), compute_dtype)
    kl_loss = kl_per_sample.mean()
    kl_enabled = (update_step % cfg.kl_update_period) == 0
    total_loss = policy_loss + float(cfg.kl_beta) * kl_loss if kl_enabled else policy_loss

    clipfrac = (torch.abs(ratio - 1.0) > float(cfg.clip_range)).to(compute_dtype).mean().detach()
    return TempActLossResult(
        total_loss=total_loss,
        policy_loss=policy_loss,
        kl_loss=kl_loss,
        kl_enabled=kl_enabled,
        ratio=ratio.detach(),
        log_ratio=log_ratio.detach(),
        v_delta=v_delta.detach(),
        clipped_advantages=adv_clipped.detach(),
        clipfrac=clipfrac,
    )


def compute_tempact_loss(
    latents: Tensor,
    next_latents: Tensor,
    velocity: Tensor,
    old_velocity: Tensor,
    ref_velocity: Tensor,
    old_log_prob: Tensor,
    advantages: Tensor,
    *,
    sigma_t: float | int,
    sigma_next: float | int,
    update_step: int = 0,
    config: TempActObjectiveConfig | None = None,
) -> TempActLossResult:
    """Compute the strict FP32 TempAct Self-Forcing RL loss on CPU."""
    return _compute_loss_impl(
        latents,
        next_latents,
        velocity,
        old_velocity,
        ref_velocity,
        old_log_prob,
        advantages,
        sigma_t=sigma_t,
        sigma_next=sigma_next,
        update_step=update_step,
        config=config,
        compute_dtype=torch.float32,
    )


def compute_tempact_loss_fp64(
    latents: Tensor,
    next_latents: Tensor,
    velocity: Tensor,
    old_velocity: Tensor,
    ref_velocity: Tensor,
    old_log_prob: Tensor,
    advantages: Tensor,
    *,
    sigma_t: float | int,
    sigma_next: float | int,
    update_step: int = 0,
    config: TempActObjectiveConfig | None = None,
) -> TempActLossResult:
    """FP64 oracle for :func:`compute_tempact_loss`."""
    return _compute_loss_impl(
        latents,
        next_latents,
        velocity,
        old_velocity,
        ref_velocity,
        old_log_prob,
        advantages,
        sigma_t=sigma_t,
        sigma_next=sigma_next,
        update_step=update_step,
        config=config,
        compute_dtype=torch.float64,
    )


__all__ = [
    "OBJECTIVE_ID",
    "LOG_SQRT_2PI",
    "TempActLossResult",
    "TempActObjectiveConfig",
    "TempActObjectiveError",
    "compute_tempact_advantages",
    "compute_tempact_advantages_fp64",
    "compute_tempact_loss",
    "compute_tempact_loss_fp64",
    "compute_transition_log_prob",
]
