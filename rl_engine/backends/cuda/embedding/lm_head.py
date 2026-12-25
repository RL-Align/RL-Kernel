# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

from __future__ import annotations

from typing import Optional

import torch

from rl_engine.backends.extension import _C, _EXT_AVAILABLE
from rl_engine.ops.autograd.backward_runtime import record_backward
from rl_engine.ops.embedding.bias_gradient import lm_head_bias_gradient
from rl_engine.runtime.policy import RLKernelMode, rl_kernel_mode
from rl_engine.utils.logger import logger

_SUPPORTED_DTYPES = {torch.float32, torch.float16, torch.bfloat16}


def _rowwise_gradient_symbol(hidden: torch.Tensor, weight: torch.Tensor) -> str:
    # Both kernels have the same FP32 reduction. Keep older rowwise builds
    # working, and never substitute the legacy BF16 reduction tree here.
    if (
        hidden.dtype == weight.dtype == torch.bfloat16
        and hasattr(_C, "det_gemm_rowwise_fwd_fp32")
        and hasattr(_C, "det_gemm_rowwise_fwd_bf16")
    ):
        return "det_gemm_rowwise_fwd_bf16"
    return "det_gemm_rowwise_fwd_fp32"


def _is_hopper(device: torch.device) -> bool:
    try:
        return torch.cuda.get_device_capability(device)[0] == 9
    except Exception:
        return False


class _SM90LMHeadFunction(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        hidden: torch.Tensor,
        weight: torch.Tensor,
        bias: Optional[torch.Tensor],
        output_fp32: bool,
    ):
        bias_to_save = (
            bias if bias is not None else torch.empty(0, device=hidden.device, dtype=hidden.dtype)
        )
        ctx.save_for_backward(hidden, weight, bias_to_save)
        ctx.has_bias = bias is not None
        ctx.output_fp32 = bool(output_fp32)
        weight_c = weight.contiguous()
        if output_fp32:
            if not hasattr(_C, "lm_head_sm90_forward_fp32"):
                raise RuntimeError("SM90 LM-head requires _C.lm_head_sm90_forward_fp32")
            return _C.lm_head_sm90_forward_fp32(hidden, weight_c, bias)
        return _C.lm_head_sm90_forward(hidden, weight_c, bias)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        hidden, weight, bias = ctx.saved_tensors
        hidden_rows = hidden.reshape(-1, hidden.size(-1))
        dy = grad_output.reshape(hidden_rows.size(0), weight.size(0))
        grad_hidden = grad_weight = grad_bias = None
        used_gemm = False
        if not dy.numel():
            if ctx.needs_input_grad[0]:
                grad_hidden = torch.zeros_like(hidden)
            if ctx.needs_input_grad[1]:
                grad_weight = torch.zeros_like(weight)
        elif any(ctx.needs_input_grad[:2]):
            if not _EXT_AVAILABLE:
                raise RuntimeError(
                    "SM90 LM-head backward requires the deterministic GEMM extension"
                )
            symbol = _rowwise_gradient_symbol(hidden, weight)
            # The legacy BF16 tree rounds intermediate nodes. Only auto mode
            # permits that change in arithmetic when loading an older extension.
            if (
                not hasattr(_C, symbol)
                and rl_kernel_mode() == RLKernelMode.AUTO
                and not ctx.output_fp32
                and all(t.dtype == torch.bfloat16 for t in (grad_output, hidden, weight))
            ):
                symbol = "det_gemm_fwd"
            gemm = getattr(_C, symbol, None)
            if gemm is None:
                raise RuntimeError(
                    f"SM90 LM-head backward requires _C.{symbol}. "
                    "Rebuild the extension with KERNEL_ALIGN_FORCE_SM90=1."
                )
            if ctx.needs_input_grad[0]:
                grad_hidden = (
                    gemm(dy.contiguous(), weight.contiguous()).reshape_as(hidden).to(hidden.dtype)
                )
            if ctx.needs_input_grad[1]:
                # The rowwise kernel can consume the transposed dY view directly.
                grad_weight = gemm(dy.t(), hidden_rows.contiguous()).to(weight.dtype)
            used_gemm = True
        if ctx.has_bias and ctx.needs_input_grad[2]:
            grad_bias = lm_head_bias_gradient(dy, bias.dtype)
        if used_gemm:
            record_backward(
                "lm_head",
                kernel_id=f"rl_engine._C.{symbol}",
                impl="cuda_det_gemm",
                family="cuda",
            )
        elif grad_bias is not None:
            record_backward(
                "lm_head",
                kernel_id="rl_engine.ops.embedding.bias_gradient.lm_head_bias_gradient",
                impl="cuda_lm_head_bias_gradient",
                family="cuda",
            )
        return grad_hidden, grad_weight, grad_bias, None


class SM90LMHeadOp:
    """Single-card SM90 batch-invariant CUDA LM-head op.

    Each output tile uses the same FP32 K reduction for every batch layout.
    Backward projects through the deterministic GEMM extension.
    """

    op_class = "reduction"
    is_batch_invariant = True
    backward_impl = "cuda_det_gemm"

    def __init__(self) -> None:
        if not _EXT_AVAILABLE or not hasattr(_C, "lm_head_sm90_forward"):
            raise RuntimeError(
                "lm_head_sm90_forward is not compiled into the extension. "
                "Rebuild on Hopper with KERNEL_ALIGN_FORCE_SM90=1."
            )
        logger.info("Successfully linked to precompiled _C.lm_head_sm90_forward kernel.")

    def __call__(
        self,
        hidden: torch.Tensor,
        weight: torch.Tensor,
        *,
        bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        return self.forward(hidden, weight, bias=bias)

    def forward(
        self,
        hidden: torch.Tensor,
        weight: torch.Tensor,
        *,
        bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if not self._can_use_sm90(hidden, weight, bias):
            raise RuntimeError(
                "SM90LMHeadOp requires Hopper CUDA bf16/fp16/fp32 inputs; "
                "Native/Triton fallback is forbidden"
            )
        return _SM90LMHeadFunction.apply(hidden, weight, bias, False)

    def forward_fp32(
        self,
        hidden: torch.Tensor,
        weight: torch.Tensor,
        *,
        bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if not self._can_use_sm90(hidden, weight, bias):
            raise RuntimeError(
                "SM90LMHeadOp requires Hopper CUDA bf16/fp16/fp32 inputs; "
                "Native/Triton fallback is forbidden"
            )
        return _SM90LMHeadFunction.apply(hidden, weight, bias, True)

    def parameter_vjp_contributions_fp32(self, *, hidden, weight, grad_output, bias=None):
        del weight, bias
        rows_h = hidden.reshape(-1, hidden.size(-1)).float()
        rows_g = grad_output.reshape(rows_h.size(0), grad_output.size(-1)).float()
        return {"weight": rows_g[:, :, None] * rows_h[:, None, :]}

    @staticmethod
    def _can_use_sm90(
        hidden: torch.Tensor,
        weight: torch.Tensor,
        bias: Optional[torch.Tensor],
    ) -> bool:
        bias_ok = bias is None or (
            bias.is_cuda
            and bias.device == hidden.device
            and bias.dim() == 1
            and bias.dtype in _SUPPORTED_DTYPES
        )
        return (
            hidden.is_cuda
            and weight.is_cuda
            and hidden.device == weight.device
            and _is_hopper(hidden.device)
            and hidden.dim() >= 2
            and weight.dim() == 2
            and hidden.size(-1) == weight.size(1)
            and hidden.dtype in _SUPPORTED_DTYPES
            and weight.dtype in _SUPPORTED_DTYPES
            and bias_ok
        )
