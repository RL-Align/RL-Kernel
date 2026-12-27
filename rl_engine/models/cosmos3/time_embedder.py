# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""FP32 time embedder of Cosmos3.

The order of the operations is that of ``Cosmos3OmniTransformer`` in Diffusers 423ab905:
``time_proj``, then ``time_embedder``.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import Tensor

from rl_engine.backends.cuda.gemm.fp32_linear import fp32_linear
from rl_engine.ops.embedding.timestep_features import timestep_features


def _require_fp32(**tensors: Tensor) -> None:
    for name, value in tensors.items():
        if not isinstance(value, Tensor) or value.dtype != torch.float32:
            got = getattr(value, "dtype", type(value).__name__)
            raise TypeError(f"time_embedder: {name} must be an FP32 tensor, got {got}")


def _validate(
    features: Tensor, weight_in: Tensor, bias_in: Tensor, weight_out: Tensor, bias_out: Tensor
) -> None:
    _require_fp32(
        features=features,
        weight_in=weight_in,
        bias_in=bias_in,
        weight_out=weight_out,
        bias_out=bias_out,
    )
    hidden, out = weight_in.shape[:1], weight_out.shape[:1]
    for name, value, shape in (
        ("weight_in", weight_in, hidden + features.shape[-1:]),
        ("bias_in", bias_in, hidden),
        ("weight_out", weight_out, out + hidden),
        ("bias_out", bias_out, out),
    ):
        if value.shape != shape or not value.is_cuda or value.device != features.device:
            raise ValueError(
                f"time_embedder: {name} must be {tuple(shape)} on the CUDA device of the "
                f"features ({features.device}), got {tuple(value.shape)} on {value.device}"
            )


def time_embedding_mlp(
    features: Tensor, weight_in: Tensor, bias_in: Tensor, weight_out: Tensor, bias_out: Tensor
) -> Tensor:
    """Linear, SiLU, linear in FP32: ``[..., K]`` to ``[..., D]``, with both biases, not rounded.

    ``weight_in`` is ``[H, K]`` and ``weight_out`` is ``[D, H]``. The bits of an output row and of
    its input gradient do not depend on the other rows, on the TF32 setting or on autocast. The
    weight and bias gradients add the rows of the call, so another split can change their bits.
    A square ``weight_out`` that is transposed is not detected.

    ``torch.compile`` has another FP32 SiLU with other last bits, so the arithmetic runs eager
    and breaks the graph, which ``fullgraph=True`` refuses. A caller that rounds the result itself
    can lose that rounding when it is compiled.
    """
    _validate(features, weight_in, bias_in, weight_out, bias_out)
    return _mlp(features, weight_in, bias_in, weight_out, bias_out)


# Not on the public function: ``torch.compile(f)`` takes this decorator off ``f`` itself.
@torch.compiler.disable
def _mlp(
    features: Tensor, weight_in: Tensor, bias_in: Tensor, weight_out: Tensor, bias_out: Tensor
) -> Tensor:
    return fp32_linear(F.silu(fp32_linear(features, weight_in, bias_in)), weight_out, bias_out)


def time_embedder(
    timesteps: Tensor,
    weight_in: Tensor,
    bias_in: Tensor,
    weight_out: Tensor,
    bias_out: Tensor,
    *,
    timestep_scale: float = 0.001,
    out_dtype: torch.dtype = torch.bfloat16,
) -> Tensor:
    """Embed FP32 timesteps ``[M]`` as ``[M, D]``: scale, 256 features, ``time_embedding_mlp``.

    ``timesteps`` holds the recorded values before the scale. One row per request and one row per
    token give the same bits. When no gradient is needed, ``t.expand(M)`` computes one row. The
    result is rounded once to BF16; ``out_dtype=torch.float32`` returns the value before that
    rounding. The values of the timesteps are not checked, so a sigma, an already scaled timestep
    or a NaN is accepted.
    """
    _require_fp32(timesteps=timesteps)
    if timesteps.dim() != 1 or timesteps.numel() == 0:
        raise ValueError(
            f"time_embedder: timesteps must be [M] with M >= 1, got {tuple(timesteps.shape)}"
        )
    if not 0.0 < timestep_scale < math.inf:
        raise ValueError(
            f"time_embedder: timestep_scale must be positive and finite, got {timestep_scale}"
        )
    if out_dtype not in (torch.bfloat16, torch.float32):
        raise TypeError(f"time_embedder: out_dtype must be bfloat16 or float32, got {out_dtype}")
    rows, weights = len(timesteps), (weight_in, bias_in, weight_out, bias_out)
    needs_grad = torch.is_grad_enabled() and any(
        getattr(t, "requires_grad", False) for t in (timesteps, *weights)
    )
    # The stride tells without a GPU sync that all rows of ``t.expand(rows)`` are equal.
    one_row = timesteps.stride(0) == 0 and not needs_grad
    if one_row:
        timesteps = timesteps[:1]
    features = timestep_features(timesteps * timestep_scale, table_device=timesteps.device)
    output = time_embedding_mlp(features, *weights).to(out_dtype)
    return output.expand(rows, -1).contiguous() if one_row else output
