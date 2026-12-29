# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""FP32 linear layer whose rows do not depend on the row count or on the TF32 setting.

Every sum runs in ascending order with fused IEEE multiply-adds, from +0, so the tile
changes the speed and no value. No cuBLAS call or global precision setting takes part.
"""

from __future__ import annotations

import torch
from torch import Tensor

from rl_engine.backends.shared.triton.gemm import det_gemm as shared
from rl_engine.ops.autograd.backward_runtime import record_backward

_KERNEL_ID = "rl_engine.backends.shared.triton.gemm.det_gemm._det_gemm_fp32_kernel"
# (BLOCK_M, BLOCK_N, BLOCK_K, num_warps, num_stages) for one row and for more rows.
# BLOCK_K must be the same in both: the kernel pads K to a multiple of it with products of zero,
# and one of them turns a sum of -0.0 into +0.0.
_ROW_TILE, _TILE = (1, 32, 32, 1, 4), (128, 64, 32, 8, 3)


def _gemm(a: Tensor, b: Tensor) -> Tensor:
    # Triton reads raw memory, which does not hold a lazy negation of PyTorch.
    a, b = a.resolve_neg(), b.resolve_neg()
    (m, k), n = a.shape, b.shape[1]
    # Reading a transposed ``b`` across its rows costs more than a copy from two rows of ``a`` up,
    # except for a small ``b`` such as 32 x 1024, where the two cost about the same.
    if b.stride(1) != 1 and m > 1:
        b = b.contiguous()
    block_m, block_n, block_k, warps, stages = _ROW_TILE if m == 1 else _TILE
    out = a.new_empty(m, n)
    grid = (shared.triton.cdiv(m, block_m), shared.triton.cdiv(n, block_n))
    with torch.cuda.device(a.device):
        shared._det_gemm_fp32_kernel[grid](
            a,
            b,
            out,
            M=m,
            N=n,
            K=k,
            stride_am=a.stride(0),
            stride_ak=a.stride(1),
            stride_bk=b.stride(0),
            stride_bn=b.stride(1),
            stride_cm=out.stride(0),
            stride_cn=out.stride(1),
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            BLOCK_K=block_k,
            PROMOTE_INPUTS=False,
            num_warps=warps,
            num_stages=stages,
            enable_fp_fusion=False,
        )
    return out


def _sum_rows(dy: Tensor) -> Tensor:
    # A row of ones turns the product into the sum over the rows, in their order.
    return _gemm(dy.new_ones(1, 1).expand(1, len(dy)), dy)[0]


class _FP32Linear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, bias):
        need_dx, need_dw, _ = ctx.needs_input_grad
        ctx.save_for_backward(x if need_dw else None, weight if need_dx else None)
        y = _gemm(x, weight.t())
        return y if bias is None else y.add_(bias)

    @staticmethod
    def backward(ctx, dy):
        # Autograd turns gradients on here only for ``create_graph=True``. The products below have
        # no derivative, and ``once_differentiable`` is silent when dy needs no gradient.
        if torch.is_grad_enabled():
            raise RuntimeError("fp32_linear: create_graph=True is not supported")
        x, weight = ctx.saved_tensors
        need_dx, need_dw, need_db = ctx.needs_input_grad
        dx = _gemm(dy, weight) if need_dx else None
        dw = _gemm(dy.t(), x) if need_dw else None
        db = _sum_rows(dy) if need_db else None
        record_backward("fp32_linear", kernel_id=_KERNEL_ID, impl="triton_fp32", family="cuda")
        return dx, dw, db


def _validate(x: Tensor, weight: Tensor, bias: Tensor | None) -> None:
    tensors = [x, weight] if bias is None else [x, weight, bias]
    if any(not isinstance(t, Tensor) or t.dtype != torch.float32 for t in tensors):
        raise TypeError("fp32_linear: x, weight and bias must be FP32 tensors")
    if x.dim() < 1 or weight.dim() != 2 or x.shape[-1] != weight.shape[1]:
        raise ValueError(
            f"fp32_linear: x must be [..., K] and weight [N, K], "
            f"got {tuple(x.shape)} and {tuple(weight.shape)}"
        )
    if bias is not None and bias.shape != weight.shape[:1]:
        raise ValueError(f"fp32_linear: bias must be [{weight.shape[0]}], got {tuple(bias.shape)}")
    if x.numel() == 0 or weight.numel() == 0:
        raise ValueError("fp32_linear: x and weight must not be empty")
    if not x.is_cuda or any(t.device != x.device for t in tensors):
        raise ValueError("fp32_linear: x, weight and bias must be on one CUDA device")
    if torch.version.hip is not None:
        raise RuntimeError("fp32_linear: not validated on ROCm")
    if not shared._TRITON_AVAILABLE:
        raise RuntimeError("fp32_linear: needs Triton, and there is no fallback")


def fp32_linear(x: Tensor, weight: Tensor, bias: Tensor | None = None) -> Tensor:
    """``x[..., K] @ weight[N, K].T + bias[N]`` in FP32 on CUDA, differentiable once in
    reverse mode. A backward with ``create_graph=True`` raises.

    The bits of an output row and of its input gradient depend on that row, the weight and the
    bias alone. Weight and bias gradients add the rows of the call in their order, so another
    split of the rows can change their bits. Their error grows with the number of rows. With values
    scaled to gradients of RMS 1 it is inside the WS1 FP32 limit for 4,096 random rows, and above
    it for 18,720 rows that are all equal.
    Autocast has no effect. A square weight that is transposed has the right shape and is not
    detected.
    """
    _validate(x, weight, bias)
    y = _FP32Linear.apply(x.reshape(-1, x.shape[-1]), weight, bias)
    return y.view(*x.shape[:-1], -1)
