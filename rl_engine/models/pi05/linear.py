# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""BF16 projections for the three pi0.5 towers and the vision projector."""

from torch import Tensor


def project(x: Tensor, weight: Tensor, bias: Tensor | None = None) -> Tensor:
    """Keep the Triton tile fixed across rollout and training row counts."""
    from rl_engine.backends.cuda.gemm.token_linear import token_linear

    return token_linear(x, weight, bias, fixed_tile=True)
