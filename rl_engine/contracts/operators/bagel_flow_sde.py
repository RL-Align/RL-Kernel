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


@dataclass(frozen=True)
class BagelSDEStep:
    """Adjacent FP32 entries of the shifted schedule and the exploration noise level."""

    timestep: float
    next_timestep: float
    noise_level: float

    def __post_init__(self) -> None:
        try:
            packed = struct.pack("3f", self.timestep, self.next_timestep, self.noise_level)
        except (OverflowError, struct.error) as exc:
            raise ValueError("step parameters must be representable in FP32") from exc
        t, next_t, noise_level = struct.unpack("3f", packed)
        if not 0.0 <= next_t < t <= 1.0:
            raise ValueError("expected 0 <= next_timestep < timestep <= 1")
        if not 0.0 < noise_level < math.inf:
            raise ValueError("noise_level must be positive and finite")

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
    action_input = noise if observed_next is None else observed_next
    if action_input is None or (noise is not None and observed_next is not None):
        raise ValueError("provide exactly one of noise or observed_next")

    allowed = (torch.float32, torch.bfloat16, torch.float16)
    if sample.dtype not in allowed or velocity.dtype not in allowed:
        raise ValueError(f"sample and velocity must have dtype in {allowed}")
    if action_input.dtype != torch.float32:
        raise ValueError("noise or observed_next must have dtype torch.float32")
    if any(t.layout != torch.strided for t in (sample, velocity, action_input)):
        raise ValueError("BAGEL SDE inputs must be strided tensors")
    for tensor in (velocity, action_input):
        if tensor.shape != sample.shape or tensor.device != sample.device:
            raise ValueError("velocity and noise or observed_next must match sample's shape and device")

    lengths = None
    if valid_tokens is not None:
        lengths = tuple(valid_tokens)
        if len(lengths) != batch or any(
            type(length) is not int or not 1 <= length <= tokens for length in lengths
        ):
            raise ValueError("valid_tokens must give one integer in [1, tokens] per request")
    return action_input.detach(), lengths
