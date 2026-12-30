# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""The value of LingBot-VLA 2.0 from its prefix and the robot state (RFC #1539 row 20).

Formula of ``LingbotVLAV2ActionModel`` and ``ValueHead`` in RLinf 926e01da (Apache-2.0).
"""

from collections.abc import Mapping

import torch
from torch import Tensor

from rl_engine.backends.cuda.gemm.token_linear import token_linear
from rl_engine.ops.reduction.prefix import prefix_mean


def value_head(
    prefix_out: Tensor, prefix_mask: Tensor, state: Tensor, weights: Mapping[str, Tensor]
) -> Tensor:
    """FP32 values ``[B, 1]`` from the BF16 tokens ``[B, T, 2560]`` and the state ``[B, 55]``.

    ``weights`` holds the tensors under the names of RLinf. FP32 weights round to BF16 once.
    """
    hidden = torch.cat([prefix_mean(prefix_out, prefix_mask), state.bfloat16()], dim=-1)
    for index in (0, 2, 4):
        if index:
            hidden = hidden.relu()
        name = f"value_head.mlp.{index}"
        weight, bias = (weights[f"{name}.{kind}"].bfloat16() for kind in ("weight", "bias"))
        hidden = token_linear(hidden, weight, bias, fixed_tile=True)
    return hidden.float()
