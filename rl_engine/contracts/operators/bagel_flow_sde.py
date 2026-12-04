# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Input and precision contract for the BAGEL WS1 stochastic step."""

import math
import struct
from collections.abc import Sequence
from dataclasses import dataclass

import torch

LATENT_WIDTH = 64
MAX_LATENT_TOKENS = 4096


def _fp32(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite FP32 scalar")
    try:
        (rounded,) = struct.unpack("f", struct.pack("f", value))
    except (OverflowError, struct.error) as exc:
        raise ValueError(f"{name} must be a finite FP32 scalar") from exc
    if not math.isfinite(rounded):
        raise ValueError(f"{name} must be a finite FP32 scalar")
    return rounded


@dataclass(frozen=True)
class BagelSDEStep:
    """Adjacent FP32 entries of the shifted schedule and the exploration noise level."""

    timestep: float
    next_timestep: float
    noise_level: float

    def __post_init__(self) -> None:
        t = _fp32(self.timestep, "timestep")
        next_t = _fp32(self.next_timestep, "next_timestep")
        noise_level = _fp32(self.noise_level, "noise_level")
        if not 0.0 <= next_t < t <= 1.0:
            raise ValueError("expected 0 <= next_timestep < timestep <= 1")
        if noise_level <= 0.0:
            raise ValueError("noise_level must be positive for an SDE step")

        denominator = 1.0 - (next_t if t == 1.0 else t)
        eta_squared = _fp32(noise_level * noise_level, "squared noise_level")
        scaled_variance = _fp32(eta_squared * (t - next_t) / denominator, "scaled variance")
        if _fp32(scaled_variance * t, "step variance") <= 0.0:
            raise ValueError("SDE step variance must be positive in FP32")

        object.__setattr__(self, "timestep", t)
        object.__setattr__(self, "next_timestep", next_t)
        object.__setattr__(self, "noise_level", noise_level)


def validate_inputs(
    sample: torch.Tensor,
    velocity: torch.Tensor,
    noise: torch.Tensor | None,
    observed_next: torch.Tensor | None,
    valid_tokens: Sequence[int] | None,
) -> tuple[torch.Tensor, tuple[int, ...] | None]:
    """Return the noise or recorded action and the optional per-request prefix lengths."""
    if sample.ndim != 3 or sample.size(-1) != LATENT_WIDTH:
        raise ValueError(f"sample must have shape [batch, tokens, {LATENT_WIDTH}]")
    batch, tokens, _ = sample.shape
    if not 1 <= batch <= 65535 or not 1 <= tokens <= MAX_LATENT_TOKENS:
        raise ValueError(f"batch and tokens must be in [1, 65535] and [1, {MAX_LATENT_TOKENS}]")
    if (noise is None) == (observed_next is None):
        raise ValueError("provide exactly one of noise or observed_next")
    action_input = observed_next if noise is None else noise
    assert action_input is not None

    allowed = (torch.float32, torch.bfloat16, torch.float16)
    for name, tensor, dtypes in (
        ("sample", sample, allowed),
        ("velocity", velocity, allowed),
        ("noise or observed_next", action_input, (torch.float32,)),
    ):
        if tensor.shape != sample.shape or tensor.device != sample.device:
            raise ValueError(f"{name} must have the shape and device of sample")
        if tensor.dtype not in dtypes or tensor.layout != torch.strided:
            raise ValueError(f"{name} must be a strided tensor with dtype in {dtypes}")

    lengths = None
    if valid_tokens is not None:
        lengths = tuple(valid_tokens)
        if len(lengths) != batch or any(
            type(length) is not int or not 1 <= length <= tokens for length in lengths
        ):
            raise ValueError("valid_tokens must give one integer in [1, tokens] per request")
    return action_input.detach(), lengths
