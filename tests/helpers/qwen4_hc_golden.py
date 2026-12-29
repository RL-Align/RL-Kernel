# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Independent CPU oracle for HC values and local VJPs.

Combine uses the C library's fmaf before the BF16 store.
RMSNorm and the local Jacobian use FP64 for error comparisons. Exact FP32 affine
rounding and ordered FP32 gradient reductions need their own witnesses.
"""

import ctypes
from ctypes.util import find_library
from functools import lru_cache

import torch
import torch.nn.functional as F


@lru_cache(maxsize=1)
def _libm_fmaf():
    fmaf = ctypes.CDLL(find_library("m")).fmaf
    fmaf.argtypes = (ctypes.c_float, ctypes.c_float, ctypes.c_float)
    fmaf.restype = ctypes.c_float
    return fmaf


def residual_fma_golden(residual, pending, alpha):
    """Independently evaluate FMA_FP32 and convert each result to BF16 on CPU."""
    alpha, pending, residual = torch.broadcast_tensors(
        alpha.detach().cpu()[..., None],
        pending.detach().cpu()[:, None, :],
        residual.detach().cpu(),
    )
    fmaf = _libm_fmaf()
    values = [
        fmaf(a, u, r)
        for a, u, r in zip(
            alpha.flatten().tolist(),
            pending.flatten().tolist(),
            residual.flatten().tolist(),
            strict=True,
        )
    ]
    return torch.tensor(values, dtype=torch.float32).reshape(residual.shape).bfloat16()


class _RoundedForward(torch.autograd.Function):
    """Evaluate at rounded values and differentiate the FP64 expression."""

    @staticmethod
    def forward(ctx, rounded, smooth):
        return rounded

    @staticmethod
    def backward(ctx, grad_output):
        return None, grad_output


def hc_golden(residual, pending, alpha, weight, *, eps=1e-6, grad_next=None, grad_norm=None):
    """Return detached BF16 residual, FP64 normalized values, and FP64 input VJPs."""
    residual, pending, alpha, weight = [
        x.detach().cpu().double().requires_grad_() if x is not None else None
        for x in (residual, pending, alpha, weight)
    ]
    rounded = residual.detach().bfloat16()
    x = residual
    if pending is not None:
        injected = torch.einsum("ts,th->tsh", alpha, pending)
        rounded = residual_fma_golden(residual, pending, alpha)
        smooth = residual + injected
        x = _RoundedForward.apply(rounded.double(), smooth)
    normalized = F.rms_norm(x, (x.shape[-1],), eps=eps) * (1 + weight)
    grads = None
    outputs, cotangents = [], []
    for value, cotangent in ((x, grad_next), (normalized, grad_norm)):
        if cotangent is not None:
            outputs.append(value)
            # Match the public BF16 outputs before entering the FP64 Jacobian.
            cotangents.append(cotangent.detach().cpu().bfloat16().double())
    if outputs:
        inputs = [item for item in (residual, pending, alpha, weight) if item is not None]
        grads = torch.autograd.grad(
            outputs, inputs, cotangents, allow_unused=True, materialize_grads=True
        )
    return rounded, normalized.detach(), grads
