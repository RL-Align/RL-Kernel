# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Two-expert token partitions shared by BAGEL MoT layers."""

import torch
from torch import Tensor


def _validate_partition(
    und: Tensor, gen: Tensor, tokens: int, device: torch.device, *, copy: bool
) -> tuple[Tensor, Tensor]:
    for name, indices in (("und_indices", und), ("gen_indices", gen)):
        if indices.ndim != 1:
            raise ValueError(f"{name} must be 1-D")
        if indices.dtype not in (torch.int32, torch.int64):
            raise TypeError(f"{name} must have dtype torch.int32 or torch.int64")
        if indices.device != device:
            raise ValueError(f"{name} must be on {device}")
    if und.numel() + gen.numel() != tokens:
        raise ValueError("und_indices and gen_indices must cover every token")
    und = und.to(torch.int64, copy=copy)
    gen = gen.to(torch.int64, copy=copy)
    if tokens and not torch.equal(
        torch.cat((und, gen)).sort().values, torch.arange(tokens, device=device)
    ):
        raise ValueError("routing indices must be a disjoint partition of [0, T)")
    return und, gen


class MotRoutes:
    """Own an int64 snapshot of one pack's validated understanding and generation rows."""

    def __init__(self, und_indices: Tensor, gen_indices: Tensor):
        tokens = und_indices.numel() + gen_indices.numel()
        # Keep version counters even when packing during inference. The caller
        # may subsequently refill the original index buffers for another pack.
        with torch.inference_mode(False):
            self._und, self._gen = _validate_partition(
                und_indices, gen_indices, tokens, und_indices.device, copy=True
            )
        self._versions = (self._und._version, self._gen._version)

    def indices_for(self, x: Tensor) -> tuple[Tensor, Tensor]:
        """Check metadata only. The returned indices must be treated as read-only."""
        if self._versions != (self._und._version, self._gen._version):
            raise ValueError("validated routing indices were modified in place")
        if self._und.device != x.device or self._und.numel() + self._gen.numel() != x.shape[0]:
            raise ValueError("routes must match the input device and token count")
        return self._und, self._gen


def resolve_mot_routes(
    x: Tensor,
    und_indices: Tensor | None,
    gen_indices: Tensor | None,
    routes: MotRoutes | None,
) -> tuple[Tensor, Tensor]:
    if routes is not None:
        if not isinstance(routes, MotRoutes):
            raise TypeError("routes must be a MotRoutes object")
        if und_indices is not None or gen_indices is not None:
            raise ValueError("pass either routes or a pair of routing indices")
        return routes.indices_for(x)
    if und_indices is None or gen_indices is None:
        raise ValueError("both und_indices and gen_indices are required without routes")
    return _validate_partition(und_indices, gen_indices, x.shape[0], x.device, copy=False)
