# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Explicit Muse Glimmer [F1] dispatch plus the shape-invariant boundary norms.

``fused_add_norm`` is post-norm, residual add, pre-norm in one call (see
``rl_engine.reference.norm.fused_add_norm`` for the frozen arithmetic). The caller names the
backend: ``"cuda"``, ``"triton"`` or ``"reference"`` (PyTorch, any device). Nothing switches
backend behind the caller's back.

The boundary norms (the first layer's input norm, the last layer's post-norm, the final norm
and the weightless embedding norm) run once per model step and have no strict kernel yet. They
are shared shape-invariant PyTorch on every backend, so train and rollout read the same bytes.
"""

from __future__ import annotations

from functools import cache
from typing import Literal

from torch import Tensor

from rl_engine.reference.norm.fused_add_norm import (
    NativeFinalNormOp,
    NativeFusedAddNormOp,
    _centered_norm,
)
from rl_engine.reference.norm.rms_norm import shape_invariant_meansq

Backend = Literal["cuda", "triton", "reference"]
_FINAL = NativeFinalNormOp()


@cache
def _op(backend: str):
    if backend == "cuda":
        from rl_engine.backends.cuda.norm.fused_add_norm import CudaFusedAddNormOp

        return CudaFusedAddNormOp()
    if backend == "triton":
        from rl_engine.backends.shared.triton.norm.fused_add_norm import TritonFusedAddNormOp

        return TritonFusedAddNormOp()
    if backend == "reference":
        return NativeFusedAddNormOp()
    raise ValueError(f"unknown fused_add_norm backend {backend!r}")


def fused_add_norm(
    hidden: Tensor,
    residual: Tensor,
    post_weight: Tensor,
    pre_weight: Tensor,
    *,
    post_eps: float,
    pre_eps: float,
    backend: Backend,
) -> tuple[Tensor, Tensor]:
    """Return ``(residual + B(post_norm(hidden)), pre_norm(that sum))``, both in hidden dtype."""
    return _op(backend)(
        hidden, residual, post_weight, pre_weight, post_eps=post_eps, pre_eps=pre_eps
    )


def centered_norm(x: Tensor, weight: Tensor, *, eps: float) -> Tensor:
    """Decoder norm ``B(x * rsqrt(meansq + eps) * (1 + w))`` with FP32 math."""
    return _centered_norm(x.float(), weight, eps).to(x.dtype)


def post_norm_residual(hidden: Tensor, residual: Tensor, weight: Tensor, *, eps: float) -> Tensor:
    """Last-layer tail: ``B(residual + centered_norm(hidden))`` with eager BF16 rounding."""
    return (residual.float() + centered_norm(hidden, weight, eps=eps).float()).to(residual.dtype)


def final_norm(x: Tensor, weight: Tensor, *, eps: float) -> Tensor:
    """Final norm ``B(x * (meansq + eps) ** -0.5 * w)``."""
    return _FINAL(x, weight, eps=eps)


def weightless_norm(x: Tensor, *, eps: float) -> Tensor:
    """Embedding norm ``B(x * (meansq + eps) ** -0.5)``, no gain."""
    xf = x.float()
    return (xf * (shape_invariant_meansq(xf) + float(eps)).pow(-0.5).unsqueeze(-1)).to(x.dtype)


__all__ = [
    "Backend",
    "centered_norm",
    "final_norm",
    "fused_add_norm",
    "post_norm_residual",
    "weightless_norm",
]
