# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Gated RMSNorm for the Gated DeltaNet output (RFC #954 row 22), CUDA.

``y = ((x * rstd) * w) * silu(gate)`` with ``rstd = rsqrt(mean(x^2) + eps)``,
applied per value head: ``x`` and ``gate`` are ``[rows, head_dim]`` (Qwen3.8-27B:
``rows = tokens * 48`` value heads, ``head_dim = 128``) and ``w`` is the plain
``[head_dim]`` weight shared by every head (not ``1 + w``).

Arithmetic contract (``GATED_RMSNORM_BACKEND_ID``): the inputs are widened to
FP32 exactly, every multiply, the row reduction and ``silu(g) = g / (1 + exp(-g))``
run in FP32 with IEEE ``expf``, and the result is cast once at the store. The
gate is therefore never rounded to the input dtype and the normalized value is
not rounded before the weight multiply. This is the arithmetic of vLLM's
``RMSNormGated`` (``norm_before_gate=True``, no group size); the HuggingFace
module rounds the normalized value to the input dtype before the weight
multiply and differs in the last bit.

Rows are independent and use one fixed reduction tree, so the output of a row
does not depend on the number of rows or on its position. The backward returns
``dx`` and ``dgate`` per row and per-row FP32 ``dweight`` contributions that are
folded in ascending row order (``reduce_rows_fp32``): ``dweight`` is repeatable
and independent of the launch shape, and follows the row order of the caller.
"""

import torch

from rl_engine.backends.extension import _C, _EXT_AVAILABLE
from rl_engine.ops.autograd.backward_runtime import record_backward
from rl_engine.ops.autograd.vjp_fp32 import reduce_rows_fp32

GATED_RMSNORM_BACKEND_ID = "rlkernel.gdn_gated_rmsnorm.cuda.v1"


def _require_extension() -> None:
    if not (
        _EXT_AVAILABLE
        and hasattr(_C, "rmsnorm_gated_forward")
        and hasattr(_C, "rmsnorm_gated_backward")
    ):
        raise RuntimeError(
            "Gated RMSNorm CUDA extension is unavailable. Rebuild rl_engine._C with rmsnorm.cu."
        )


class GatedRMSNormCuda(torch.autograd.Function):
    """Autograd wrapper: fused forward, row-local dx / dgate, left-fold dweight."""

    @staticmethod
    def forward(ctx, x, weight, gate, eps=1e-6):
        _require_extension()
        if not (x.is_cuda and weight.is_cuda and gate.is_cuda):
            raise ValueError("x, weight and gate must be CUDA tensors")
        if x.device != weight.device or x.device != gate.device:
            raise ValueError("x, weight and gate must be on the same device")
        if x.dim() != 2 or weight.dim() != 1 or gate.shape != x.shape:
            raise ValueError("expected x [T, H], weight [H] and gate [T, H]")
        if x.shape[1] != weight.shape[0]:
            raise ValueError("hidden size mismatch")
        if gate.dtype != x.dtype:
            raise ValueError("gate must have the dtype of x")
        if not (x.is_contiguous() and weight.is_contiguous() and gate.is_contiguous()):
            raise ValueError("x, weight and gate must be contiguous")
        y, rstd = _C.rmsnorm_gated_forward(x, weight, gate, float(eps))
        ctx.save_for_backward(x, weight, gate, rstd)
        return y

    @staticmethod
    def backward(ctx, grad_out):
        x, weight, gate, rstd = ctx.saved_tensors
        dy = grad_out.contiguous()
        dx, dgate, dw_rows = _C.rmsnorm_gated_backward(dy, x, weight, gate, rstd)
        dw = reduce_rows_fp32(dw_rows).to(weight.dtype)
        record_backward(
            "rms_norm_gated",
            kernel_id=(
                "rl_engine._C.rmsnorm_gated_backward"
                "+rl_engine.ops.autograd.vjp_fp32.reduce_rows_fp32"
            ),
            impl="cuda_rmsnorm_gated_declared_fp32_rowfold_dw",
            family="cuda",
        )
        return dx, dw, dgate, None


def gated_rmsnorm_cuda(x, weight, gate, eps=1e-6):
    """``y = ((x * rstd) * weight) * silu(gate)`` over the last axis of 2-D ``x``."""
    return GatedRMSNormCuda.apply(x, weight, gate, eps)


class GatedRMSNormCudaOp:
    """CUDA gated RMSNorm over the last axis of any-rank ``x`` and ``gate``."""

    backward_impl = "cuda_rmsnorm_gated_declared_fp32_rowfold_dw"

    def __call__(self, x, weight, gate, *, eps=1e-6):
        return self.forward(x, weight, gate, eps=eps)

    def forward(self, x, weight, gate, *, eps=1e-6):
        if gate.shape != x.shape:
            raise ValueError(f"gate must match x, got {tuple(gate.shape)} vs {tuple(x.shape)}")
        hidden = x.shape[-1]
        y = gated_rmsnorm_cuda(
            x.contiguous().view(-1, hidden),
            weight.contiguous(),
            gate.contiguous().view(-1, hidden),
            eps=eps,
        )
        return y.view_as(x)
