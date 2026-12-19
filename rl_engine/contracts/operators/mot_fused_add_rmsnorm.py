# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""BAGEL-7B-MoT packed residual / norm contract."""

from __future__ import annotations

import torch

HIDDEN = 3584
EPS = 1e-6


class MotRMSNormRoutes:
    """Own a validated snapshot in logical expert order, reusable across decoder layers."""

    __slots__ = ("_order", "_n_und")

    def __init__(self, und_indices: torch.Tensor, gen_indices: torch.Tensor):
        for indices in (und_indices, gen_indices):
            if not isinstance(indices, torch.Tensor) or indices.ndim != 1:
                raise ValueError("und_indices and gen_indices must be 1-D tensors")
            if indices.dtype not in (torch.int32, torch.int64):
                raise TypeError("route indices must be int32 or int64")
        if und_indices.device != gen_indices.device:
            raise ValueError("route indices must share a device")
        # cat owns the storage, so edits to a packer's scratch buffers cannot invalidate it.
        order = torch.cat((und_indices, gen_indices)).long()
        expected = torch.arange(order.numel(), device=order.device)
        if not torch.equal(order.sort().values, expected):
            raise ValueError("route indices must partition [0, T) exactly once")
        self._order = order
        self._n_und = und_indices.numel()

    def _check(self, x):
        if self._order.device != x.device or self._order.numel() != x.shape[0]:
            raise ValueError("routes must cover T rows on the input device")


def validate_inputs(
    x, residual, und_weight, gen_weight, und_indices, gen_indices, eps, routes=None, *, gold=False
) -> MotRMSNormRoutes:
    """Check the pinned geometry before dispatch. Only the oracle accepts FP64 leaves."""
    if eps != EPS:
        raise ValueError("BAGEL requires eps=1e-6")
    if x.ndim != 2 or x.shape[1] != HIDDEN:
        raise ValueError("x must have shape [T, 3584]")
    if x.dtype != torch.bfloat16 and not (gold and x.dtype == torch.float64):
        raise TypeError("BAGEL requires bfloat16 inputs")
    for name, tensor, shape in (
        ("und_weight", und_weight, (HIDDEN,)),
        ("gen_weight", gen_weight, (HIDDEN,)),
        ("residual", residual, x.shape),
    ):
        if name == "residual" and tensor is None:
            continue
        if tensor.shape != shape or tensor.device != x.device:
            raise ValueError(f"{name} must have shape {tuple(shape)} on {x.device}")
        if tensor.dtype != x.dtype:
            raise TypeError(f"{name} dtype must match x")
    if routes is None:
        routes = MotRMSNormRoutes(und_indices, gen_indices)
    elif (
        not isinstance(routes, MotRMSNormRoutes)
        or und_indices is not None
        or gen_indices is not None
    ):
        raise ValueError("supply either both index tensors or a MotRMSNormRoutes instance")
    routes._check(x)
    return routes
