# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Bit-exact PyTorch golden of the ``k31-rmsnorm-v1`` CUDA kernel (csrc/cuda/norm/k31_rmsnorm.cu).

The kernel's FP32 reduction order depends only on the row width H, and it uses only correctly
rounded operations (``__fadd_rn``, ``__fmul_rn``, ``__fsqrt_rn``, ``__fdiv_rn``). Elementwise FP32
tensor ops in PyTorch are correctly rounded as well, so replaying the same operations in the same
order reproduces the kernel's bytes on CPU or GPU. This file is that replay; it is deliberately
written step by step and is not fast.
"""

from __future__ import annotations

import torch
from torch import Tensor

K31_RMSNORM_PROFILE = "k31-rmsnorm-v1"
VEC = 8  # BF16 values per 16-byte vector
MAX_VPT = 8  # vectors per thread
MAX_HIDDEN = 16384


def row_threads(nvec: int) -> int:
    """Threads owning one row; mirrors ``k31_rmsnorm::row_threads``."""
    if nvec <= 128:
        return 32
    if nvec <= 256:
        return 64
    if nvec <= 1024:
        return 128
    return 256


def check_hidden(hidden: int) -> None:
    if hidden <= 0 or hidden % VEC or hidden > MAX_HIDDEN:
        raise ValueError(
            f"k31-rmsnorm-v1 needs H to be a positive multiple of {VEC} up to {MAX_HIDDEN}, "
            f"got {hidden}"
        )


def tree_sum(values: Tensor) -> Tensor:
    """Row sums of FP32 ``values [R, H]`` in the kernel's fixed order -> ``[R]``.

    Thread ``t`` folds vectors ``t, t + TPR, ...`` (each element by element), then each warp
    reduces with an XOR butterfly and the warp results are folded in warp order. Vectors a thread
    does not own contribute an exact ``+0.0``.
    """
    rows, hidden = values.shape
    check_hidden(hidden)
    nvec = hidden // VEC
    tpr = row_threads(nvec)
    vpt = -(-nvec // tpr)
    v = values.float().reshape(rows, nvec, VEC)
    if vpt * tpr > nvec:
        pad = torch.zeros(rows, vpt * tpr - nvec, VEC, dtype=v.dtype, device=v.device)
        v = torch.cat([v, pad], dim=1)
    v = v.reshape(rows, vpt, tpr, VEC)  # vector index k * tpr + t
    acc = torch.zeros(rows, tpr, dtype=torch.float32, device=values.device)
    for k in range(vpt):
        for e in range(VEC):
            acc = acc + v[:, k, :, e]
    acc = acc.reshape(rows, tpr // 32, 32)
    lanes = torch.arange(32, device=values.device)
    for off in (16, 8, 4, 2, 1):
        acc = acc + acc[..., lanes ^ off]
    warps = acc[..., 0]
    total = warps[:, 0]
    for i in range(1, warps.shape[1]):
        total = total + warps[:, i]
    return total


def _f32(value: float, like: Tensor) -> Tensor:
    return torch.tensor(value, dtype=torch.float32, device=like.device)


def rstd(x: Tensor, eps: float) -> Tensor:
    """``1 / sqrt(sum(x^2) / H + eps)`` per row of BF16 ``x [R, H]``, FP32 ``[R]``."""
    x32 = x.float()
    total = tree_sum(x32 * x32)
    var = total / _f32(float(x.shape[-1]), x) + _f32(eps, x)
    return _f32(1.0, x) / torch.sqrt(var)


def forward(
    x: Tensor, weight: Tensor, eps: float, round_then_weight: bool
) -> tuple[Tensor, Tensor]:
    """``(y, rstd)`` for BF16 ``x [R, H]`` and ``weight [H]``, byte-equal to the kernel."""
    r = rstd(x, eps)
    n = x.float() * r.unsqueeze(-1)
    if round_then_weight:
        n = n.to(torch.bfloat16).float()
    return (n * weight.float()).to(torch.bfloat16), r


def _g(dy: Tensor, weight: Tensor, round_then_weight: bool) -> Tensor:
    g = dy.float() * weight.float()
    return g.to(torch.bfloat16).float() if round_then_weight else g


def backward_dx(
    dy: Tensor, x: Tensor, weight: Tensor, r: Tensor, round_then_weight: bool
) -> Tensor:
    """``dx`` byte-equal to ``k31_rmsnorm_backward_dx``."""
    g = _g(dy, weight, round_then_weight)
    xh = x.float() * r.unsqueeze(-1)
    c = tree_sum(g * xh) / _f32(float(x.shape[-1]), x)
    return ((g - xh * c.unsqueeze(-1)) * r.unsqueeze(-1)).to(torch.bfloat16)


def weight_grad_rows(dy: Tensor, x: Tensor, r: Tensor, round_then_weight: bool) -> Tensor:
    """FP32 per-row dW contributions ``dy * n`` with ``n`` as the forward used it."""
    n = x.float() * r.unsqueeze(-1)
    if round_then_weight:
        n = n.to(torch.bfloat16).float()
    return dy.float() * n


__all__ = [
    "K31_RMSNORM_PROFILE",
    "backward_dx",
    "check_hidden",
    "forward",
    "row_threads",
    "rstd",
    "tree_sum",
    "weight_grad_rows",
]
