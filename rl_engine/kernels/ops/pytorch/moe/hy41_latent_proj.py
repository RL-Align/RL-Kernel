# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Hy4.1-flash latent MoE projections with the shared-expert merge (golden), 3072 <-> 1536.

The steps around the routed experts of ``hy41_route_plan.py`` (RFC #1408 row 17a)::

    x_lat = down_proj(x, W_down)                 BF16(x @ W_down.T)
    out   = up_proj(routed, W_up, shared)        BF16(FP32(routed @ W_up.T) + shared)

``shared`` is the shared expert's output. It is the accumulate input of the up-projection, as
in vLLM's ``LatentUpProjection`` (``residual.addmm_``): the FP32 sum takes it last and is
rounded once. The backward mirrors this, with the shared expert's ``dx`` as the accumulate input
of the down-projection's ``dx``. ``combine_output_norm`` is row 07; its backward comes first and
gives the ``dy`` used here.

Weights are BF16 ``[out, in]`` without bias. Every operand of a product is BF16, so each product
is exact in FP32, and the golden adds them in ascending ``k``. The CUDA kernel accumulates in
FP32 in its own fixed order, so it matches the golden within the FP32 summation error, not byte
for byte.
"""

from __future__ import annotations

import torch
from torch import Tensor

HIDDEN = 3072
LATENT = 1536
_FLOATS = (torch.bfloat16, torch.float32)


def check_gemm(a: Tensor, b: Tensor, residual: Tensor | None, out_dtype: torch.dtype) -> None:
    """``a [M, K]`` and ``b [K, N]`` are BF16; ``residual [M, N]`` is BF16 or FP32."""
    if a.dim() != 2 or b.dim() != 2 or a.shape[1] != b.shape[0]:
        raise ValueError(f"operands do not match: {list(a.shape)} and {list(b.shape)}")
    if a.dtype != torch.bfloat16 or b.dtype != torch.bfloat16:
        raise TypeError(f"operands must be BF16, got {a.dtype} and {b.dtype}")
    if out_dtype not in _FLOATS:
        raise TypeError(f"output must be BF16 or FP32, got {out_dtype}")
    if a.device != b.device:
        raise ValueError(f"operands are on {a.device} and {b.device}")
    if residual is None:
        return
    if residual.shape != (a.shape[0], b.shape[1]):
        raise ValueError(
            f"accumulate input must be {[a.shape[0], b.shape[1]]}, got {list(residual.shape)}"
        )
    if residual.dtype not in _FLOATS:
        raise TypeError(f"accumulate input must be BF16 or FP32, got {residual.dtype}")
    if residual.device != a.device:
        raise ValueError(f"accumulate input is on {residual.device}, operands on {a.device}")


def gemm(a: Tensor, b: Tensor, residual: Tensor | None, out_dtype: torch.dtype) -> Tensor:
    """``out_dtype(((a0*b0 + a1*b1) + ...) + residual)``, FP32, ascending ``k``."""
    check_gemm(a, b, residual, out_dtype)
    columns, rows = a.float().t().contiguous(), b.float().contiguous()
    acc = torch.zeros(a.shape[0], b.shape[1], dtype=torch.float32, device=a.device)
    for k in range(a.shape[1]):
        acc.addcmul_(columns[k, :, None], rows[k])  # exact products, so fused or not is the same
    if residual is not None:
        acc += residual.float()
    return acc.to(out_dtype)


def check_weight(weight: Tensor, out_features: int, in_features: int) -> None:
    if weight.shape != (out_features, in_features):
        raise ValueError(f"weight must be {[out_features, in_features]}, got {list(weight.shape)}")


def require_merge(residual: Tensor | None, name: str) -> Tensor:
    """The shared expert always joins: a caller that forgets it must not get the routed half."""
    if residual is None:
        raise ValueError(f"{name} is required")
    return residual


def down_proj(x: Tensor, weight: Tensor) -> Tensor:
    """``pre_expert_proj``: BF16 ``[T, 3072]`` -> BF16 ``[T, 1536]``."""
    check_weight(weight, LATENT, HIDDEN)
    return gemm(x, weight.t(), None, torch.bfloat16)


def up_proj(
    routed: Tensor, weight: Tensor, shared: Tensor, out_dtype: torch.dtype = torch.bfloat16
) -> Tensor:
    """``post_expert_proj(routed) + shared``, the input of ``combine_output_norm``.

    ``routed`` is the BF16 output of ``combine``. FP32 output is for diagnostics.
    """
    check_weight(weight, HIDDEN, LATENT)
    return gemm(routed, weight.t(), require_merge(shared, "shared"), out_dtype)


def up_backward(dy: Tensor, weight: Tensor) -> Tensor:
    """``dL/drouted`` BF16 ``[T, 1536]``. ``dL/dshared`` is ``dy`` itself."""
    check_weight(weight, HIDDEN, LATENT)
    return gemm(dy, weight, None, torch.bfloat16)


def down_backward(
    dx_lat: Tensor, weight: Tensor, dx_shared: Tensor, out_dtype: torch.dtype = torch.bfloat16
) -> Tensor:
    """``dL/dx`` ``[T, 3072]`` of the whole MoE block: routed path plus the shared expert's ``dx``.

    ``dx_lat`` is the FP32 output of ``dispatch_backward``, rounded once here to BF16.
    """
    check_weight(weight, LATENT, HIDDEN)
    dx_shared = require_merge(dx_shared, "dx_shared")
    return gemm(dx_lat.to(torch.bfloat16), weight, dx_shared, out_dtype)


def weight_grad(x: Tensor, dy: Tensor, out_dtype: torch.dtype = torch.float32) -> Tensor:
    """``dL/dW = dy.T @ x`` ``[out, in]`` for either projection, tokens in row order.

    This sum runs over tokens, so its bytes depend on their order. For microbatches, pass this
    function as the reducer of ``CanonicalBackwardSession.submit_linear``, which restores the
    global token order first. ``dy`` is rounded to BF16 if it is FP32.
    """
    return gemm(dy.to(torch.bfloat16).t(), x, None, out_dtype)
