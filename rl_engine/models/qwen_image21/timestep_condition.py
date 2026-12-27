# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Timestep condition of Qwen-Image 2.1 (RFC #1475 row 05).

The rounding points are those of ``pipeline_qwenimage21.py`` and
``transformer_qwenimage21.py`` in Diffusers 423ab905 with BF16 weights and no autocast.
"""

from __future__ import annotations

import torch

from rl_engine.ops.embedding.bf16_timestep_mlp import bf16_timestep_mlp
from rl_engine.ops.embedding.timestep_features import timestep_features


def model_timestep(timesteps: torch.Tensor) -> torch.Tensor:
    """Return the BF16 value that the model gets for each FP32 scheduler timestep ``[B]``.

    The timestep, 0 to 1,000, rounds to BF16, is divided by 1,000 and rounds again. A division
    in FP32 before the first rounding gives other values at some steps. A timestep that was
    already divided is a legal small one here and is not detected.

    ``torch.compile`` would drop the first rounding, so the division runs eager and breaks the
    graph, which ``fullgraph=True`` refuses.
    """
    _check(timesteps, "timesteps", torch.float32, 1000)
    return _divide(timesteps)


# Not on the public function: ``torch.compile(f)`` takes this decorator off ``f`` itself.
@torch.compiler.disable
def _divide(timesteps: torch.Tensor) -> torch.Tensor:
    return timesteps.to(torch.bfloat16) / 1000


def timestep_condition(
    model_timesteps: torch.Tensor,
    weight_in: torch.Tensor,
    weight_out: torch.Tensor,
    *,
    zero_row: bool = True,
) -> torch.Tensor:
    """Return the BF16 condition ``[B + 1, O]``: one row per sample, then the t = 0 row.

    ``model_timesteps`` is BF16 ``[B]`` from 0 to 1: the output of ``model_timestep``, or the
    field of that name in the trajectory record. FP32 values are an error, because a caller
    that divides in FP32 must not round here. A BF16 value of another step, or one that was
    divided before the first rounding, is not detected: compare the records.

    ``weight_in`` ``[H, 256]`` and ``weight_out`` ``[O, H]`` are those of
    ``bf16_timestep_mlp``, which also states the gradients. The timestep takes none.
    ``zero_row=False`` leaves the last row out and does not change the others.
    """
    _check(model_timesteps, "model_timesteps", torch.bfloat16, 1)
    if zero_row:
        model_timesteps = torch.cat([model_timesteps, model_timesteps.new_zeros(1)])
    # The pinned model builds its frequencies on the CPU and keeps them as a buffer.
    features = timestep_features(1000 * model_timesteps.float(), table_device="cpu")
    return bf16_timestep_mlp(features.to(torch.bfloat16), weight_in, weight_out)


def _check(values: torch.Tensor, name: str, dtype: torch.dtype, last: int) -> None:
    if values.dtype != dtype:
        raise TypeError(f"{name} must be {dtype}, got {values.dtype}")
    if values.ndim != 1 or values.numel() == 0:
        raise ValueError(f"{name} must have shape [B] with B >= 1, got {tuple(values.shape)}")
    if values.requires_grad:
        raise ValueError(f"{name} comes from a schedule and takes no gradient")
    if not bool(((values >= 0) & (values <= last)).all()):
        raise ValueError(f"{name} must lie in [0, {last}]")
