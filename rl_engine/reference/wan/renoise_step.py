# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Reference FP64 contracts for Streaming Wan re-noising step & log-prob (RFC #1354 row 08).

Prior art:
- Vidu-S3 ``#1055`` (flow step and sealed noise record)
- Vidu-S3 ``#1165`` (fail-closed rejection of undefined transition densities)

Matches TempAct (commit ``83096848``) ``self_forcing/compute_log_prob_self_forcing.py``
and Self-Forcing (commit ``33593df3``) ``utils/scheduler.py`` ``FlowMatchScheduler``
with ``shift=5.0, sigma_min=0.0, extra_one_step=True``.
"""

from __future__ import annotations

import math
import struct
from dataclasses import dataclass

import torch

SELF_FORCING_SHIFT = 5.0
SELF_FORCING_NUM_TRAIN_TIMESTEPS = 1000
SELF_FORCING_NOMINAL_STEPS = (1000, 750, 500, 250)
LOG_SQRT_2PI = 0.5 * math.log(2.0 * math.pi)


def float32_bits(value: float) -> int:
    """Return the exact IEEE-754 binary32 bit pattern of ``float(value)``."""
    return struct.unpack("<I", struct.pack("<f", float(value)))[0]


def as_float32_scalar(value: float) -> float:
    """Round a Python float to IEEE-754 binary32 and return it as a Python float."""
    return struct.unpack("<f", struct.pack("<f", float(value)))[0]


@dataclass(frozen=True)
class RecordedSigmaPair:
    """Sealed FP32 ``(sigma, sigma_next)`` transition pair with exact bit identity."""

    sigma: float
    sigma_next: float
    sigma_bits: int
    sigma_next_bits: int

    @classmethod
    def from_values(cls, sigma: float, sigma_next: float) -> "RecordedSigmaPair":
        s_val = as_float32_scalar(sigma)
        sn_val = as_float32_scalar(sigma_next)
        if not (math.isfinite(s_val) and math.isfinite(sn_val)):
            raise ValueError(f"sigma pair must be finite, got ({sigma!r}, {sigma_next!r})")
        if not (0.0 <= s_val <= 1.0 and 0.0 <= sn_val <= 1.0):
            raise ValueError(f"sigma pair must lie in [0, 1], got ({s_val!r}, {sn_val!r})")
        if sn_val >= s_val:
            raise ValueError(
                f"sigma_next must be strictly less than sigma, got ({s_val!r}, {sn_val!r})"
            )
        return cls(
            sigma=s_val,
            sigma_next=sn_val,
            sigma_bits=float32_bits(s_val),
            sigma_next_bits=float32_bits(sn_val),
        )

    @property
    def is_terminal(self) -> bool:
        """True on the final denoising step where no re-noising noise is added."""
        return self.sigma_next == 0.0

    def verify_exact(self, sigma: float, sigma_next: float) -> None:
        """Reject any mismatch in the FP32 bit representation (Probe A07)."""
        got_s = float32_bits(sigma)
        got_sn = float32_bits(sigma_next)
        if got_s != self.sigma_bits or got_sn != self.sigma_next_bits:
            raise ValueError(
                "sigma pair differs from the recorded transition in FP32 bits: "
                f"expected ({self.sigma!r} [0x{self.sigma_bits:08x}], "
                f"{self.sigma_next!r} [0x{self.sigma_next_bits:08x}]), "
                f"got ({as_float32_scalar(sigma)!r} [0x{got_s:08x}], "
                f"{as_float32_scalar(sigma_next)!r} [0x{got_sn:08x}])"
            )


def self_forcing_shifted_schedule(
    *,
    shift: float = SELF_FORCING_SHIFT,
    num_train_timesteps: int = SELF_FORCING_NUM_TRAIN_TIMESTEPS,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return Self-Forcing's ``(sigmas, timesteps)`` FP32 tables with terminal zero."""
    sigmas = torch.linspace(1.0, 0.0, num_train_timesteps + 1, dtype=torch.float32)[:-1]
    sigmas = shift * sigmas / (1.0 + (shift - 1.0) * sigmas)
    timesteps = sigmas * float(num_train_timesteps)
    zero = torch.tensor([0.0], dtype=torch.float32)
    return torch.cat((sigmas, zero)), torch.cat((timesteps, zero))


def validate_step_tensors(
    latents: torch.Tensor,
    velocity: torch.Tensor,
    *,
    noise: torch.Tensor | None = None,
    next_latents: torch.Tensor | None = None,
) -> None:
    """Validate shapes, dtypes, devices, and finiteness for streaming re-noise tensors."""
    if not isinstance(latents, torch.Tensor) or not isinstance(velocity, torch.Tensor):
        raise TypeError("latents and velocity must be torch.Tensor instances")
    if latents.ndim < 2 or latents.shape[0] == 0:
        raise ValueError(f"latents must have shape (B, ...) with B > 0, got {tuple(latents.shape)}")
    if velocity.shape != latents.shape:
        raise ValueError(
            f"velocity shape {tuple(velocity.shape)} != latents shape {tuple(latents.shape)}"
        )
    if velocity.device != latents.device:
        raise ValueError(f"velocity is on {velocity.device}, latents is on {latents.device}")
    for name, tensor in (
        ("latents", latents),
        ("velocity", velocity),
        ("noise", noise),
        ("next_latents", next_latents),
    ):
        if tensor is None:
            continue
        if tensor.dtype not in (torch.float32, torch.bfloat16, torch.float64):
            raise TypeError(f"{name} must be float32, bfloat16, or float64, got {tensor.dtype}")
        if tensor.shape != latents.shape:
            raise ValueError(
                f"{name} shape {tuple(tensor.shape)} != latents shape {tuple(latents.shape)}"
            )
        if tensor.device != latents.device:
            raise ValueError(f"{name} is on {tensor.device}, latents is on {latents.device}")
        if not bool(torch.isfinite(tensor).all()):
            raise ValueError(f"{name} contains non-finite values")


def renoise_step_reference_fp64(
    latents: torch.Tensor,
    velocity: torch.Tensor,
    sigma_pair: RecordedSigmaPair,
    noise: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Independent FP64 golden returning ``(x0, x_next)``."""
    validate_step_tensors(latents, velocity, noise=noise)
    s = float(sigma_pair.sigma)
    sn = float(sigma_pair.sigma_next)
    x0 = latents.double() - s * velocity.double()
    if sigma_pair.is_terminal:
        if noise is not None:
            raise ValueError("terminal step (sigma_next == 0) must not receive noise")
        return x0, x0
    if noise is None:
        raise ValueError("non-terminal re-noising step requires noise tensor")
    x_next = (1.0 - sn) * x0 + sn * noise.double()
    return x0, x_next


def renoise_logprob_reference_fp64(
    latents: torch.Tensor,
    velocity: torch.Tensor,
    next_latents: torch.Tensor,
    sigma_pair: RecordedSigmaPair,
) -> torch.Tensor:
    """Independent FP64 per-sample Gaussian log-probability golden (shape ``(B,)``)."""
    validate_step_tensors(latents, velocity, next_latents=next_latents)
    if sigma_pair.is_terminal:
        raise ValueError("log-probability is undefined on the terminal step (sigma_next == 0)")
    s = float(sigma_pair.sigma)
    sn = float(sigma_pair.sigma_next)
    x0 = latents.double() - s * velocity.double()
    mean = (1.0 - sn) * x0
    z = (next_latents.double() - mean) / sn
    lp_elem = -0.5 * (z * z) - math.log(sn) - LOG_SQRT_2PI
    return lp_elem.flatten(1).mean(dim=1)


def tempact_compute_log_prob_reference(
    noisy_input: torch.Tensor,
    next_noisy_input: torch.Tensor,
    flow_pred: torch.Tensor,
    current_sigma: float,
    next_sigma: float,
) -> torch.Tensor:
    """Verbatim TempAct ``compute_log_prob`` formula reduced per sample."""
    s = torch.as_tensor(current_sigma, dtype=torch.float32, device=noisy_input.device)
    sn = torch.as_tensor(next_sigma, dtype=torch.float32, device=noisy_input.device)
    x0 = noisy_input.float() - flow_pred.float() * s
    lp_elem = (
        -((next_noisy_input.detach().float() - (1.0 - sn) * x0) ** 2) / (2.0 * (sn**2))
        - torch.log(sn)
        - torch.log(torch.sqrt(2.0 * torch.as_tensor(math.pi, device=noisy_input.device)))
    )
    return lp_elem.flatten(1).mean(dim=1)
