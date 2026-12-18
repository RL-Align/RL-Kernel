# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Public entry point for BAGEL decoder and final norms."""

from __future__ import annotations

import torch

from rl_engine.contracts.operators.mot_fused_add_rmsnorm import EPS, MotRMSNormRoutes


def mot_fused_add_rmsnorm(
    x: torch.Tensor,
    residual: torch.Tensor | None,
    und_weight: torch.Tensor,
    gen_weight: torch.Tensor,
    und_indices: torch.Tensor | None = None,
    gen_indices: torch.Tensor | None = None,
    eps: float = EPS,
    *,
    routes: MotRMSNormRoutes | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (routed norm, updated residual) for a packed [T, 3584] BF16 stream.

    Pass residual=None for norm only. Supply either two ordered index vectors or
    a validated routes snapshot prepared once per pack.
    """
    from rl_engine.runtime.registry import kernel_registry

    op = kernel_registry.get_op("mot_fused_add_rmsnorm", device=x.device)
    return op(x, residual, und_weight, gen_weight, und_indices, gen_indices, eps, routes=routes)
