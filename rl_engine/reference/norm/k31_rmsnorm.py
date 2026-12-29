# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Bit-exact PyTorch golden of the ``k31-rmsnorm-v1`` CUDA kernel (csrc/cuda/norm/k31_rmsnorm.cu).

The kernel's FP32 reduction order depends only on the row width H, and it uses only correctly
rounded operations (``__fadd_rn``, ``__fmul_rn``, ``__fsqrt_rn``, ``__fdiv_rn``). FP32 add and
multiply in PyTorch are correctly rounded on every backend, so the reductions and elementwise
products are replayed in FP32. ``torch.sqrt`` on FP32 is not (the x86 CPU kernel is off by one ulp
on some inputs), so the per-row scalar steps (``/ H``, ``+ eps``, ``sqrt``, ``1 / s``) are computed
in FP64 and rounded once to FP32: for these operations FP64 has more than 2p + 2 bits, so the
double rounding equals the correctly rounded FP32 result. This file is that replay; it is
deliberately written step by step and is not fast.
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


def _rn(value: Tensor) -> Tensor:
    """Round an FP64 result of one correctly rounded FP64 op to FP32."""
    return value.to(torch.float32)


def _div_rn(a: Tensor, b: float) -> Tensor:
    """Correctly rounded FP32 ``a / b`` (``__fdiv_rn``) for FP32 ``a`` and an FP32-exact ``b``."""
    return _rn(a.double() / b)


def rstd(x: Tensor, eps: float) -> Tensor:
    """``1 / sqrt(sum(x^2) / H + eps)`` per row of BF16 ``x [R, H]``, FP32 ``[R]``."""
    x32 = x.float()
    total = tree_sum(x32 * x32)
    eps32 = float(torch.tensor(eps, dtype=torch.float32))  # the kernel's (float)eps
    var = _rn(_div_rn(total, float(x.shape[-1])).double() + eps32)  # __fadd_rn
    root = _rn(var.double().sqrt())  # __fsqrt_rn
    return _rn(1.0 / root.double())  # __fdiv_rn(1, root)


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
    # round_then_weight mirrors the trainer's BF16 autograd of ``w * n``: dL/dn is a BF16
    # product there, so the kernel and this golden round ``dy * w`` to BF16 too. (The forward
    # rounding of ``n`` is what the backward treats as the identity, see ``backward_dx``.)
    g = dy.float() * weight.float()
    return g.to(torch.bfloat16).float() if round_then_weight else g


def backward_dx(
    dy: Tensor, x: Tensor, weight: Tensor, r: Tensor, round_then_weight: bool
) -> Tensor:
    """``dx`` byte-equal to ``k31_rmsnorm_backward_dx``.

    ``xh`` is the unrounded ``x * rstd`` in both orders, on purpose: ``round_then_weight``
    rounds ``n = bf16(x * rstd)`` in the forward, and the gradient treats that rounding as the
    identity, so ``dx`` is the derivative of ``x * rstd`` itself. ``weight_grad_rows`` differs
    because ``dW = sum(dy * n)`` uses the value of ``n`` the forward actually multiplied by ``w``.
    """
    g = _g(dy, weight, round_then_weight)
    xh = x.float() * r.unsqueeze(-1)
    c = _div_rn(tree_sum(g * xh), float(x.shape[-1]))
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
