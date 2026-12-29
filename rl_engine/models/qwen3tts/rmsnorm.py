# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

import torch

from rl_engine.backends.shared.triton.norm.rmsnorm import TwoRoundingsOp


def rmsnorm_residual(
    x: torch.Tensor, weight: torch.Tensor, residual: torch.Tensor | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the normalized talker states and the BF16 stream before normalization.

    Use the 128-wide form without a residual for the Q and K heads.
    The second output is also the residual input to the next sublayer.
    """
    if x.ndim < 2 or not x.numel() or x.size(-1) not in (128, 1024):
        raise ValueError("expected nonempty rows of width 128 or 1024")
    if weight.shape != (x.size(-1),):
        raise ValueError("expected one weight per channel")
    if residual is not None and (x.size(-1) != 1024 or residual.shape != x.shape):
        raise ValueError("residual must match the 1024-wide states")
    for value in (x, weight, residual):
        if value is not None and (value.dtype != torch.bfloat16 or value.device != x.device):
            raise ValueError("expected BF16 tensors on one device")
    if not x.is_cuda:
        raise ValueError("expected CUDA inputs")
    # Keep the add in BF16. The shared op rounds again before and after the weight.
    stream = x if residual is None else x + residual
    return TwoRoundingsOp()(stream, weight, eps=1e-6), stream
