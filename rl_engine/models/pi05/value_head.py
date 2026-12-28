# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""The value of pi0.5 from its prefix (RFC #1538 row 16).

Formula of ``value_from_prefix`` and ``ValueHead`` in RLinf 926e01da (Apache-2.0).
"""

from collections.abc import Mapping

from torch import Tensor

from rl_engine.backends.cuda.gemm.fp32_linear import fp32_linear
from rl_engine.ops.reduction.prefix_mean import prefix_mean


def value_head(prefix_out: Tensor, prefix_mask: Tensor, weights: Mapping[str, Tensor]) -> Tensor:
    """FP32 values ``[B]``. ``weights`` holds the FP32 tensors under the names of RLinf."""
    hidden = prefix_mean(prefix_out, prefix_mask).float()
    for index in (0, 2, 4, 6):
        if index:
            hidden = hidden.relu()
        name = f"value_head.mlp.{index}"
        hidden = fp32_linear(hidden, weights[f"{name}.weight"], weights[f"{name}.bias"])
    return hidden[:, 0]
