# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Sine and cosine features of a flow-matching time.

Same operations in the same order as ``posemb_sincos`` in RLinf 926e01da (Apache-2.0,
``rlinf/models/embodiment/openpi/pi0.py``), so the bytes are equal on the same PyTorch build
and device type.
"""

import math

import torch
from torch import Tensor


def time_features(
    time: Tensor, width: int, min_period: float = 4e-3, max_period: float = 4.0
) -> Tensor:
    """FP32 features ``[B, width]`` of the FP32 times ``[B]``: first the sines, then the cosines.

    The values of ``time`` are not checked, so the caller must not pass step indices.
    """
    if time.dtype != torch.float32:
        raise TypeError(f"time_features: time must be FP32, got {time.dtype}")
    if time.dim() != 1:
        raise ValueError(f"time_features: time must be [B], got {tuple(time.shape)}")
    if width < 2 or width % 2:
        raise ValueError(f"time_features: width must be even and positive, got {width}")
    if not 0 < min_period < max_period < math.inf:
        raise ValueError(f"time_features: bad periods {min_period} and {max_period}")
    fraction = torch.linspace(0.0, 1.0, width // 2, dtype=torch.float32, device=time.device)
    period = min_period * (max_period / min_period) ** fraction
    # Multiplying the time in earlier changes the last bits.
    angle = time[:, None] * (1.0 / period * 2 * math.pi)
    return torch.cat([angle.sin(), angle.cos()], dim=-1)
