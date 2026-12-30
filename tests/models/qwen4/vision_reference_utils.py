# SPDX-License-Identifier: Apache-2.0
"""Reduced CPU profile and exact BF16 checks for vision reference tests."""

import torch

from rl_engine.models.qwen4.spec import VISION_PROFILE, Qwen4VisionSpec

# Keep the real patch layout, head dimension, and interpolation table size.
PROFILE = dict(
    VISION_PROFILE,
    depth=1,
    hidden_size=72,
    num_heads=1,
    intermediate_size=144,
    out_hidden_size=64,
)
SPEC = Qwen4VisionSpec.from_profile(PROFILE)


def assert_bits(a: torch.Tensor, b: torch.Tensor) -> None:
    assert a.shape == b.shape and a.dtype == b.dtype == torch.bfloat16
    assert torch.isfinite(a).all() and torch.isfinite(b).all()
    assert torch.equal(a.contiguous().view(torch.int16), b.contiguous().view(torch.int16))
