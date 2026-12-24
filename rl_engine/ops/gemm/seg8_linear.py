# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Opt-in linear under GEMM contract ``seg8_fp32_sm90.v1`` (SM90 only).

``seg8_linear(a, w)`` is the TP1 projection ``a @ w.T`` (BF16 out, one rounding of the FP32
canonical segment tree). ``seg8_linear_partial(a_shard, w_shard, tp_world=...)`` is a
row-parallel rank's FP32 subtree root; folding the rank roots with the canonical tree and rounding
once reproduces the TP1 bytes. See ``docs/contracts/seg8-fp32-sm90.md``.

The backward (dX over the segmented N, dW over tokens) is not part of this revision: calls that
would record an autograd graph fail closed instead of silently using another arithmetic.
"""

from __future__ import annotations

import torch

from rl_engine.contracts.operators import seg8_gemm as contract


def _no_autograd(*tensors: torch.Tensor) -> None:
    if torch.is_grad_enabled() and any(t.requires_grad for t in tensors):
        raise NotImplementedError(
            f"{contract.CONTRACT_VERSION}: backward (dX / dW) is not implemented yet; run the "
            "forward under torch.no_grad() / inference_mode()"
        )


def seg8_linear(a: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """TP1 ``a @ weight.T`` for BF16 ``a [..., K]`` and ``weight [N, K]`` (BF16 out)."""

    from rl_engine.backends.cuda.gemm.seg8_gemm import seg8_linear_forward

    _no_autograd(a, weight)
    return seg8_linear_forward(a, weight, segments=contract.SEGMENTS)


def seg8_linear_partial(a: torch.Tensor, weight: torch.Tensor, *, tp_world: int) -> torch.Tensor:
    """FP32 subtree root of a row-parallel rank (``8 / tp_world`` canonical segments)."""

    from rl_engine.backends.cuda.gemm.seg8_gemm import seg8_linear_forward

    _no_autograd(a, weight)
    return seg8_linear_forward(
        a, weight, segments=contract.segments_for_tp(tp_world), out_fp32=True
    )


__all__ = ["seg8_linear", "seg8_linear_partial"]
