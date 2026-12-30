# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Two-layer BF16 timestep MLP without bias.

Follows ``TimestepEmbedding`` in Diffusers 423ab905 with BF16 weights and no bias.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from rl_engine.backends.cuda.gemm.wan_token_linear import wan_token_linear


def bf16_timestep_mlp(
    features: torch.Tensor, weight_in: torch.Tensor, weight_out: torch.Tensor
) -> torch.Tensor:
    """Return BF16 ``[N, O]``: ``linear(silu(linear(features, weight_in)), weight_out)``.

    ``features`` is BF16 ``[N, K]``, ``weight_in`` ``[H, K]`` and ``weight_out`` ``[O, H]``, all
    BF16 on one CUDA device. The caller rounds the features.

    The result is rounded to BF16 three times: after each linear layer, which sums in FP32,
    and after the SiLU. The first linear layer and the SiLU must not be joined: that drops a
    rounding of the models. The gradients round at the same places.

    One row has the same bits alone and in a batch, forward and in the gradient of
    ``features`` (measured on SM100 and SM120). The gradients of the two weights are sums
    over the rows, so they depend on how a batch is split.
    """
    if features.ndim != 2 or features.shape[0] == 0:
        raise ValueError(
            f"features must have shape [N, K] with N >= 1, got {tuple(features.shape)}"
        )
    if weight_in.numel() == 0 or weight_out.numel() == 0:
        raise ValueError(
            f"weights must not be empty, got {tuple(weight_in.shape)}, {tuple(weight_out.shape)}"
        )
    hidden = F.silu(wan_token_linear(features, weight_in))
    return wan_token_linear(hidden, weight_out)
