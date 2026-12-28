# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Strict Kimi-K3.1 AttnRes block-history commit (``k31-attn-res-history-v1``, RFC #924 item 28).

``csrc/cuda/norm/k31_attn_res_history.cu``: at a block boundary the prefix sum becomes the next
block summary; the stacked history ``[T, k, H]`` grows to ``[T, k + 1, H]`` in commit order and is
exactly the contiguous block :func:`rl_engine.ops.norm.attn_res.attn_res_mix` consumes. The move
is a byte copy (no arithmetic), so the golden :mod:`rl_engine.reference.norm.k31_attn_res_history`
(``torch.cat``) is equal bit for bit. The backward splits the gradient back into the history
slots and the prefix (exact slices). Fails closed when the extension symbol is missing.
"""

from __future__ import annotations

from typing import Optional

import torch

from rl_engine.backends.extension import _C, _EXT_AVAILABLE

__all__ = ["K31_ATTN_RES_HISTORY_PROFILE", "attn_res_history_commit"]

K31_ATTN_RES_HISTORY_PROFILE = "k31-attn-res-history-v1"
_SYMBOL = "k31_attn_res_history_commit"


def _ext():
    if not (_EXT_AVAILABLE and _C is not None and hasattr(_C, _SYMBOL)):
        raise RuntimeError(
            "attn_res_history_commit needs the compiled rl_engine._C extension with the "
            f"{_SYMBOL} kernel (CUDA build); there is no silent fallback"
        )
    return _C


def _check(hist: Optional[torch.Tensor], prefix: torch.Tensor) -> None:
    if not prefix.is_cuda or torch.version.hip is not None:
        raise ValueError("prefix must be a CUDA tensor (the kernel is CUDA-only)")
    if prefix.ndim != 2 or not prefix.is_contiguous():
        raise ValueError("prefix must be a contiguous [T, H] tensor")
    if prefix.dtype not in (torch.bfloat16, torch.float16, torch.float32):
        raise ValueError(f"prefix must be BF16/FP16/FP32, got {prefix.dtype}")
    if (prefix.shape[1] * prefix.element_size()) % 16 or prefix.data_ptr() % 16:
        raise ValueError("H * element_size must be a multiple of 16 bytes (16-byte aligned rows)")
    if hist is not None:
        if hist.ndim != 3 or hist.shape[0] != prefix.shape[0] or hist.shape[2] != prefix.shape[1]:
            raise ValueError(f"hist must be [T, k, H], got {tuple(hist.shape)}")
        if hist.dtype != prefix.dtype or hist.device != prefix.device or not hist.is_contiguous():
            raise ValueError("hist must be contiguous and match prefix dtype/device")


class _Commit(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hist, prefix):
        k = 0 if hist is None else hist.shape[1]
        out = torch.empty(
            prefix.shape[0], k + 1, prefix.shape[1], dtype=prefix.dtype, device=prefix.device
        )
        _ext().k31_attn_res_history_commit(hist, prefix, out)
        ctx.k = k
        ctx.has_hist = hist is not None
        return out

    @staticmethod
    def backward(ctx, g):
        g = g.contiguous()
        d_hist = g[:, : ctx.k].contiguous() if ctx.has_hist else None
        return d_hist, g[:, ctx.k].contiguous()


def attn_res_history_commit(hist: Optional[torch.Tensor], prefix: torch.Tensor) -> torch.Tensor:
    """Append ``prefix [T, H]`` to ``hist [T, k, H]`` (``None`` = empty) -> ``[T, k + 1, H]``.

    The first commit (``hist is None``) is a zero-copy ``[T, 1, H]`` view of ``prefix``, exactly
    what the golden's ``torch.cat`` path returns for one entry (same bytes, same aliasing); the
    kernel runs for every later commit. The extension is still required (fail closed).
    """
    _check(hist, prefix)
    _ext()
    if hist is None:
        return prefix.unsqueeze(1)
    return _Commit.apply(hist, prefix)
