# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Timestep vector of FLUX.3 Klein (RFC #1477 row 05).

Follows ``Flux3ImageTransformer._timestep_vector`` and its caller in the trainer model of
Miles 300da2ae, ``miles/backends/fsdp_utils/models/native/flux3_image/modeling.py`` (Apache-2.0).
"""

from __future__ import annotations

import torch

from rl_engine.ops.embedding.bf16_timestep_mlp import bf16_timestep_mlp
from rl_engine.ops.embedding.timestep_features import timestep_features


def timestep_values(sigma: torch.Tensor) -> torch.Tensor:
    """Return ``sigma * 1000`` in BF16: sigma is rounded to BF16, and so is the product.

    ``sigma`` is FP32 or BF16 with one or more dimensions and values in [0, 1]. The range check
    reads one value back from the device. It rejects scheduler timesteps up to 1,000, except
    those of 1 and below. Whether sigma belongs to the right step is for the caller to check.

    ``torch.compile`` would drop these roundings, so the product runs eager and breaks the graph,
    which ``fullgraph=True`` refuses.
    """
    if sigma.dtype not in (torch.float32, torch.bfloat16):
        raise TypeError(f"sigma must be float32 or bfloat16, got {sigma.dtype}")
    if sigma.ndim == 0 or sigma.numel() == 0:
        raise ValueError(f"sigma must have shape [N] or [B, L], got {tuple(sigma.shape)}")
    if sigma.requires_grad:
        raise ValueError("sigma comes from a schedule and gets no gradient")
    if not ((sigma >= 0) & (sigma <= 1)).all():
        raise ValueError("sigma must be finite and in [0, 1]; do not pass scheduler timesteps")
    return _multiply(sigma)


# Not on the public function: ``torch.compile(f)`` takes this decorator off ``f`` itself.
@torch.compiler.disable
def _multiply(sigma: torch.Tensor) -> torch.Tensor:
    return 1000.0 * sigma.to(torch.bfloat16)


def timestep_condition(
    sigma: torch.Tensor, weight_in: torch.Tensor, weight_out: torch.Tensor
) -> torch.Tensor:
    """Return the BF16 timestep vector ``[*sigma.shape, O]``.

    ``sigma`` is described in :func:`timestep_values`. ``weight_in`` ``[H, 256]`` and
    ``weight_out`` ``[O, H]`` are BF16 on the CUDA device of ``sigma``; the caller rounds them.
    A square ``weight_out`` that is transposed cannot be detected here.

    Image tokens take the sigma of the step, text tokens a sigma of 0. A row has the same bits
    alone, once per token and in a batch. The gradients of the weights are sums over the rows,
    so they depend on how many rows the caller sends.
    """
    values = timestep_values(sigma).reshape(-1).float()
    features = timestep_features(values, table_device=values.device)
    vector = bf16_timestep_mlp(features.to(torch.bfloat16), weight_in, weight_out)
    return vector.view(*sigma.shape, -1)
