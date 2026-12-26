# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""CUDA backend of the res_f1 consumer: residual + F1 norm on the seg8 o_proj / down output.

Kernel: ``csrc/cuda/gemm/seg8_res_f1_sm90.cu`` (``seg8_res_f1_persist_kernel``). Its bytes are
those of the unfused strict composition ``seg8 GEMM -> [canonical FP32 rank fold, BF16 once] ->
fused_add_norm_fwd_kernel`` (frozen F1 semantics: ``rl_engine.reference.norm.fused_add_norm``).
The launch (a persistent grid of ``min(M, occupancy x SMs)`` CTAs walking rows in descending order,
with a ``cp.async.bulk`` row prefetch ring) is a schedule and never changes a byte.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch

from rl_engine.backends.extension import _C, _EXT_AVAILABLE, sm100_build
from rl_engine.contracts.operators import seg8_gemm as contract

_NAME = "seg8_res_f1"
_WEIGHT_DTYPES = (torch.bfloat16, torch.float16, torch.float32)


def seg8_res_f1_sm90_available() -> bool:
    marker = getattr(_C, "seg8_res_f1_sm90_compiled", None)
    return bool(_EXT_AVAILABLE and callable(marker) and marker())


def res_f1_kernel():
    """The consumer kernel of this ``_C`` build (SM90 or SM100), or ``None``."""

    if sm100_build():
        return _C.seg8_res_f1_persist_sm100
    return _C.seg8_res_f1_persist_sm90 if seg8_res_f1_sm90_available() else None


def res_f1_consume(
    src: Sequence[torch.Tensor],
    residual: torch.Tensor,
    post_w: torch.Tensor,
    pre_w: torch.Tensor,
    *,
    post_eps: float,
    pre_eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``(residual_out, pre_normed)`` from ``[hidden]`` (BF16) or FP32 rank roots in rank order.

    ``src`` holds either the TP1 GEMM output (one BF16 ``[..., H]`` tensor) or the 1, 2, 4 or 8
    FP32 subtree roots of a row-parallel projection, which fold with the canonical pairwise tree
    and round to BF16 once before the norm, exactly as the fixed-tree collective would.
    """

    kernel = res_f1_kernel()
    if kernel is None:
        raise RuntimeError(
            f"{_NAME} requires rl_engine._C built with KERNEL_ALIGN_DET_GEMM_SM90=1 (or "
            "KERNEL_ALIGN_SM100=1); refusing any fallback"
        )
    src = list(src)
    if not src:
        raise ValueError(f"{_NAME}: src must hold the hidden tensor or the rank roots")
    if residual.dtype != torch.bfloat16:
        raise TypeError(f"{_NAME}: residual must be BF16, got {residual.dtype}")
    if post_w.dtype not in _WEIGHT_DTYPES or post_w.dtype != pre_w.dtype:
        raise TypeError(
            f"{_NAME}: post/pre weights must share one of {_WEIGHT_DTYPES}, got "
            f"{post_w.dtype} and {pre_w.dtype}"
        )
    if not residual.is_cuda:
        # The binding takes a device guard on the residual and checks the architecture there.
        raise RuntimeError(f"{_NAME} ({contract.CONTRACT_VERSION} consumer) needs CUDA tensors")
    width = residual.shape[-1]
    for t in src:
        if tuple(t.shape) != tuple(residual.shape):
            raise ValueError(
                f"{_NAME}: source shape {tuple(t.shape)} != residual shape {tuple(residual.shape)}"
            )
    flat = [t.reshape(-1, width) for t in src]
    flat = [t if t.is_contiguous() else t.contiguous() for t in flat]
    res2d = residual.reshape(-1, width)
    if not res2d.is_contiguous():
        res2d = res2d.contiguous()
    res_out, pre_out = kernel(
        flat,
        res2d,
        post_w.contiguous(),
        pre_w.contiguous(),
        float(post_eps),
        float(pre_eps),
    )
    return res_out.view(residual.shape), pre_out.view(residual.shape)


__all__ = ["res_f1_consume", "res_f1_kernel", "seg8_res_f1_sm90_available"]
