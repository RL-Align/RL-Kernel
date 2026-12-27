# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Sinusoidal timestep features, cosine first.

The arithmetic is that of ``QwenImage21TemporalTimesteps`` in Diffusers 423ab905. The layout
of the checks follows the Wan timestep row (#1378).
"""

from __future__ import annotations

import math

import torch


def timestep_features(
    values: torch.Tensor,
    *,
    table_device: torch.device | str,
    dim: int = 256,
    max_period: float = 10000.0,
) -> torch.Tensor:
    """Return FP32 ``[N, dim]``: ``cos(values * f)``, then ``sin(values * f)``.

    ``values`` is FP32 ``[N]``, the number that multiplies the frequencies
    ``f[k] = max_period ** (-k / (dim / 2))``. The caller has already applied its scale and
    every rounding of the timestep; the range is not checked.

    ``table_device`` is where the frequencies are computed: ``"cpu"`` or the device of
    ``values``. The exponential of the two can differ in the last bit, so a caller must name
    the device of the model that it follows. Nothing here can detect the wrong one of the two.

    ``torch.compile`` would move a CPU table to CUDA and use another cosine on the CPU, so the
    arithmetic runs eager and breaks the graph, which ``fullgraph=True`` refuses.
    """
    if values.dtype != torch.float32:
        raise TypeError(f"values must be float32, got {values.dtype}")
    if values.ndim != 1 or values.numel() == 0:
        raise ValueError(f"values must have shape [N] with N >= 1, got {tuple(values.shape)}")
    if not isinstance(dim, int) or dim <= 0 or dim % 2:
        raise ValueError(f"dim must be a positive even integer, got {dim!r}")
    if not 0.0 < max_period < math.inf:
        raise ValueError(f"max_period must be positive and finite, got {max_period!r}")
    table = torch.device(table_device)
    if table.type == values.device.type and table.index in (None, values.device.index):
        table = values.device
    elif table.type != "cpu":
        raise ValueError(f"table_device must be 'cpu' or {values.device}, got {table}")

    return _features(values, table, dim // 2, max_period)


# Not on the public function: ``torch.compile(f)`` takes this decorator off ``f`` itself.
@torch.compiler.disable
def _features(
    values: torch.Tensor, table: torch.device, half: int, max_period: float
) -> torch.Tensor:
    steps = torch.arange(half, dtype=torch.float32, device=table)
    frequencies = torch.exp(-math.log(max_period) * steps / half)
    angles = values[:, None] * frequencies.to(values.device)
    return torch.cat([angles.cos(), angles.sin()], dim=-1)
