# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Token-linear reference adapted from @daii-0818's Wan operator (#1364)."""

import torch
import torch.nn.functional as F
from torch import Tensor


def validate_token_linear(x: Tensor, weight: Tensor, bias: Tensor | None) -> None:
    if x.ndim < 2 or weight.ndim != 2 or x.shape[-1] != weight.shape[1]:
        raise ValueError("expected x[..., K] and weight[N, K]")
    if not x.numel() or not weight.numel():
        raise ValueError("token linear requires nonempty tensors")
    if x.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16:
        raise TypeError("token linear requires bfloat16 inputs and weights")
    if weight.device != x.device:
        raise ValueError("x and weight must share a device")
    if bias is not None:
        if bias.shape != (weight.shape[0],) or bias.device != x.device:
            raise ValueError("expected bias[N] on the input device")
        if bias.dtype not in (torch.bfloat16, torch.float32):
            raise TypeError("bias must be bfloat16 or float32")


def _fp32_mm(a: Tensor, b: Tensor) -> Tensor:
    """Scope IEEE math to each GEMM, including those run later by autograd."""
    matmul = torch.backends.cuda.matmul
    if a.is_cuda and hasattr(matmul, "fp32_precision"):
        previous = matmul.fp32_precision
        try:
            matmul.fp32_precision = "ieee"
            return a @ b
        finally:
            matmul.fp32_precision = previous

    # CPU and older CUDA builds use the global matmul precision setting.
    mode = torch.get_float32_matmul_precision()
    try:
        torch.set_float32_matmul_precision("highest")
        return a @ b
    finally:
        torch.set_float32_matmul_precision(mode)


class _ReferenceProjection(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight):
        ctx.save_for_backward(x, weight)
        return _fp32_mm(x, weight.t())

    @staticmethod
    def backward(ctx, dy):
        x, weight = ctx.saved_tensors
        with torch.autocast(dy.device.type, enabled=False):
            return _fp32_mm(dy, weight), _fp32_mm(dy.flatten(0, -2).t(), x.flatten(0, -2))


def token_linear_reference_fp32(x: Tensor, weight: Tensor, bias: Tensor | None = None) -> Tensor:
    """Use the original BF16 values with a single FP32 bias addition."""
    validate_token_linear(x, weight, bias)
    with torch.autocast(x.device.type, enabled=False):
        x, weight = x.float(), weight.float()
        y = _ReferenceProjection.apply(x, weight)
        return y if bias is None else y + bias.float()


class TokenLinearReference:
    @staticmethod
    def forward(x: Tensor, weight: Tensor, bias: Tensor | None = None) -> Tensor:
        """Use native PyTorch autograd and round to BF16 only after adding bias."""
        validate_token_linear(x, weight, bias)
        with torch.autocast(x.device.type, enabled=False):
            bias_fp32 = None if bias is None else bias.float()
            return F.linear(x.float(), weight.float(), bias_fp32).bfloat16()

    __call__ = forward
    forward_fp32 = staticmethod(token_linear_reference_fp32)
