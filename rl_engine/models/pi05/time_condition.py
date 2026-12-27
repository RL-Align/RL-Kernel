# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""The time path of pi0.5 in FP32 (RFC #1538 row 06)."""

import torch.nn.functional as F
from torch import Tensor

from rl_engine.backends.cuda.gemm.fp32_linear import fp32_linear
from rl_engine.ops.embedding.time_features import time_features


def time_condition(
    time: Tensor, w_in: Tensor, b_in: Tensor, w_out: Tensor, b_out: Tensor
) -> Tensor:
    """Condition ``[B, N]`` of the times ``[B]``: features, then ``time_mlp_in`` and
    ``time_mlp_out`` with SiLU after both layers. One time per sample gives the bits of one time
    for the batch. Two layers in the wrong order have the right shapes and are not detected."""
    if b_in is None or b_out is None:
        raise TypeError("time_condition: both layers need a bias")
    hidden = F.silu(fp32_linear(time_features(time, w_in.shape[1]), w_in, b_in))
    return F.silu(fp32_linear(hidden, w_out, b_out))
