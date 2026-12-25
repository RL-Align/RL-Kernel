# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""res_f1 (fusion target d): o_proj / down projection + residual + F1 norm, SM90 strict path.

``seg8_linear_res_f1(a, w, residual, post_w, pre_w)`` is the TP1 group: the
``seg8_fp32_sm90.v1`` projection ``a @ w.T`` (BF16, one rounding of the canonical segment tree),
then ``x2 = residual + post_norm(y)`` and ``pre_norm(x2)`` with the frozen F1 arithmetic.

``seg8_reduce_res_f1(roots, residual, post_w, pre_w)`` is the row-parallel group: ``roots`` are
the ranks' FP32 subtree roots in rank order (``seg8_linear_partial``, as the fixed-tree FP32
collective delivers them). The canonical reduction comes before the norm: the roots fold with the
canonical pairwise tree and round to BF16 once, which is the TP1 hidden, so every TP width gives
the TP1 bytes.

Both return ``(residual_out, pre_normed)``, bitwise equal to the unfused strict composition
``seg8 -> [canonical fold] -> CudaFusedAddNormOp``. The backward is not part of this revision
(seg8 has no dX / dW yet): calls that would record an autograd graph fail closed.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch

from rl_engine.ops.gemm.seg8_linear import _no_autograd, seg8_linear
from rl_engine.reference.norm.fused_add_norm import POST_NORM_EPS, RMS_NORM_EPS


def seg8_linear_res_f1(
    a: torch.Tensor,
    weight: torch.Tensor,
    residual: torch.Tensor,
    post_w: torch.Tensor,
    pre_w: torch.Tensor,
    *,
    post_eps: float = POST_NORM_EPS,
    pre_eps: float = RMS_NORM_EPS,
) -> tuple[torch.Tensor, torch.Tensor]:
    """TP1: ``seg8_linear(a, weight)`` -> residual + F1 norm. Returns ``(residual_out, pre_normed)``."""

    from rl_engine.backends.cuda.gemm.seg8_res_f1 import res_f1_consume

    _no_autograd(a, weight, residual, post_w, pre_w)
    hidden = seg8_linear(a, weight)
    return res_f1_consume(
        [hidden], residual, post_w, pre_w, post_eps=post_eps, pre_eps=pre_eps
    )


def seg8_reduce_res_f1(
    roots: Sequence[torch.Tensor],
    residual: torch.Tensor,
    post_w: torch.Tensor,
    pre_w: torch.Tensor,
    *,
    post_eps: float = POST_NORM_EPS,
    pre_eps: float = RMS_NORM_EPS,
) -> tuple[torch.Tensor, torch.Tensor]:
    """TP-r: canonical fold of the FP32 rank roots (BF16 once) -> residual + F1 norm."""

    from rl_engine.backends.cuda.gemm.seg8_res_f1 import res_f1_consume

    roots = list(roots)
    if len(roots) not in (1, 2, 4, 8):
        raise ValueError(f"seg8_reduce_res_f1: 1, 2, 4 or 8 rank roots, got {len(roots)}")
    if any(r.dtype != torch.float32 for r in roots):
        raise TypeError("seg8_reduce_res_f1: rank roots must be FP32 (seg8_linear_partial)")
    _no_autograd(*roots, residual, post_w, pre_w)
    return res_f1_consume(roots, residual, post_w, pre_w, post_eps=post_eps, pre_eps=pre_eps)


__all__ = ["seg8_linear_res_f1", "seg8_reduce_res_f1"]
