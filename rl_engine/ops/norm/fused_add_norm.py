# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Explicit Muse Glimmer [F1] dispatch plus the shape-invariant boundary norms.

``fused_add_norm`` is post-norm, residual add, pre-norm in one call (see
``rl_engine.reference.norm.fused_add_norm`` for the frozen arithmetic). The caller names the
backend: ``"cuda"``, ``"triton"`` or ``"reference"`` (PyTorch, any device). Nothing switches
backend behind the caller's back.

The boundary norms (the first layer's input norm, the last layer's post-norm, the final norm
and the weightless embedding norm) run once per model step. They are shared shape-invariant
PyTorch on every backend, so train and rollout read the same bytes. SM100 builds also have
them as two kernels for the no-grad forward (:func:`embed_norms`, :func:`last_norms`), which
repeat PyTorch's reduction order; :func:`boundary_kernel_matches` compares them with the
installed PyTorch and the forward uses them only if every byte agrees.
"""

from __future__ import annotations

import logging
from functools import cache
from typing import Literal

import torch
from torch import Tensor

from rl_engine.reference.norm.fused_add_norm import (
    NativeFinalNormOp,
    NativeFusedAddNormOp,
    _centered_norm,
)
from rl_engine.reference.norm.rms_norm import shape_invariant_meansq

logger = logging.getLogger(__name__)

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


def embed_norms(table: Tensor, ids: Tensor, weight: Tensor, *, eps: float) -> tuple[Tensor, Tensor]:
    """``residual = weightless_norm(table[ids])`` and ``centered_norm(residual, weight)`` in one
    SM100 kernel. An id outside the table gives a NaN row."""
    from rl_engine.backends.extension import _C

    residual, normed = _C.muse_boundary_norms_sm100(table, ids, None, None, weight, eps, eps)
    return residual, normed


def last_norms(
    hidden: Tensor,
    residual: Tensor,
    post_weight: Tensor,
    weight: Tensor,
    *,
    post_eps: float,
    eps: float,
) -> Tensor:
    """``final_norm(post_norm_residual(hidden, residual, post_weight), weight)`` in one kernel."""
    from rl_engine.backends.extension import _C

    hidden, residual = hidden.contiguous(), residual.contiguous()
    out = _C.muse_boundary_norms_sm100(hidden, None, residual, post_weight, weight, post_eps, eps)
    return out[0]


@cache
def boundary_kernel_matches(device: torch.device, width: int, eps: float, post_eps: float) -> bool:
    """Whether :func:`embed_norms` and :func:`last_norms` exist for this width and return the
    installed PyTorch's bytes on random rows, for one row and for several. The FP32 means of squares
    are compared too: BF16 results alone would hide most changes of the summation order. Reads the
    host: call it outside a CUDA-graph capture."""
    from rl_engine.backends.extension import _C, sm100_build

    if not sm100_build() or device.type != "cuda" or width % 128 or not 4096 <= width < 8192:
        return False
    rng = torch.Generator(device=device).manual_seed(0)

    def rows(n: int) -> Tensor:
        x = torch.randn((n, width), generator=rng, device=device)
        return (x * torch.rand((n, 1), generator=rng, device=device).mul(8).exp()).bfloat16()

    def means(*xs: Tensor) -> Tensor:
        return torch.stack([shape_invariant_meansq(x.float()) for x in xs], dim=1)

    w1, w2 = rows(2).mul(1e-3).unbind()
    pairs: list[tuple[Tensor, Tensor]] = []
    for n in (1, 511):
        x, residual = rows(n), rows(n)
        ids = torch.randperm(n, generator=rng, device=device)
        res = weightless_norm(x[ids], eps=eps)
        want = (res, centered_norm(res, w1, eps=eps), means(x[ids], res))
        got = _C.muse_boundary_norms_sm100(x, ids, None, None, w1, eps, eps, True)
        pairs += zip(got, want)
        res = post_norm_residual(x, residual, w1, eps=post_eps)
        got = _C.muse_boundary_norms_sm100(x, None, residual, w1, w2, post_eps, eps, True)
        pairs += zip(got, (final_norm(res, w2, eps=eps), means(x, res)))
    ok = all(torch.equal(a, b) for a, b in pairs)
    if not ok:
        logger.warning("boundary norm kernel differs from torch %s: not used", torch.__version__)
    return ok


__all__ = [
    "Backend",
    "boundary_kernel_matches",
    "centered_norm",
    "embed_norms",
    "final_norm",
    "fused_add_norm",
    "last_norms",
    "post_norm_residual",
    "weightless_norm",
]
