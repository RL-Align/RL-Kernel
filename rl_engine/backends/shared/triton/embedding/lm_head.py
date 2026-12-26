# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Triton deterministic LM head built on the pinned no-split-K GEMM."""

from __future__ import annotations

import os
from typing import Optional

import torch

from rl_engine.backends.shared.triton.gemm.det_gemm import _triton_gemm
from rl_engine.ops.autograd.backward_runtime import record_backward
from rl_engine.ops.embedding.bias_gradient import lm_head_bias_gradient


class _TritonLMHeadFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden, weight, bias, output_fp32=False):
        if (
            hidden.dim() < 2
            or weight.dim() != 2
            or hidden.size(-1) != weight.size(1)
            or not weight.size(1)
        ):
            raise ValueError("LM-head expects [..., H] and [V, H] with positive H")
        if hidden.device.type not in ("cuda", "musa") or hidden.device != weight.device:
            raise RuntimeError("Triton LM-head inputs must share an accelerator device")
        if bias is not None:
            if bias.shape != (weight.size(0),):
                raise ValueError("LM-head bias must have shape [V]")
            if bias.device != hidden.device:
                raise RuntimeError("LM-head bias and hidden must share a device")
            if bias.dtype != torch.bfloat16:
                raise TypeError("Triton LM-head requires BF16 bias")
        ctx.save_for_backward(hidden, weight, bias if bias is not None else hidden.new_empty(0))
        ctx.has_bias = bias is not None
        flat = hidden.reshape(-1, hidden.size(-1)).contiguous()
        out = TritonLMHeadOp.matmul_fp32(flat, weight.t())
        if bias is not None:
            out = out + bias
        if not output_fp32:
            out = out.to(torch.bfloat16)
        return out.reshape(*hidden.shape[:-1], weight.size(0))

    @staticmethod
    def backward(ctx, grad_output):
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
            if ctx.needs_input_grad[0]:
                grad_hidden = TritonLMHeadOp.matmul_grad(dy, weight).reshape_as(hidden)
            if ctx.needs_input_grad[1]:
                grad_weight = TritonLMHeadOp.matmul_grad(dy.t(), hidden_rows)
            used_gemm = True
        if ctx.has_bias and ctx.needs_input_grad[2]:
            grad_bias = lm_head_bias_gradient(dy, bias.dtype)
        if used_gemm:
            record_backward(
                "lm_head",
                kernel_id="rl_engine.backends.shared.triton.gemm.det_gemm._triton_gemm",
                impl="triton_det_gemm",
                family="triton",
            )
        elif grad_bias is not None:
            record_backward(
                "lm_head",
                kernel_id="rl_engine.ops.embedding.bias_gradient.lm_head_bias_gradient",
                impl="triton_lm_head_bias_gradient",
                family="triton",
            )
        return grad_hidden, grad_weight, grad_bias, None


class TritonLMHeadOp:
    op_class = "reduction"
    is_batch_invariant = True
    backward_impl = "triton_det_gemm"

    @staticmethod
    def matmul_fp32(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        """Keep logits in FP32 through bias addition."""
        return _triton_gemm(a, b, output_dtype=torch.float32, compensate=True)

    @staticmethod
    def matmul_grad(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        """Round the compensated FP32 result only at the final BF16 store."""
        # CUDA lowers the store to round-to-nearest-even. The Triton interpreter
        # truncates this conversion, so keep the original PyTorch cast there
        # and on backends where the fused store has not been validated.
        if (
            a.device.type != "cuda"
            or torch.version.hip is not None
            or os.environ.get("TRITON_INTERPRET") == "1"
        ):
            return TritonLMHeadOp.matmul_fp32(a, b).to(torch.bfloat16)
        return _triton_gemm(a, b, output_dtype=torch.bfloat16, compensate=True)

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
        if hidden.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16:
            raise TypeError("TritonLMHeadOp requires BF16 hidden and weight")
        return _TritonLMHeadFn.apply(hidden, weight, bias, False)

    def forward_fp32(
        self,
        hidden: torch.Tensor,
        weight: torch.Tensor,
        *,
        bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if hidden.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16:
            raise TypeError("TritonLMHeadOp requires BF16 hidden and weight")
        return _TritonLMHeadFn.apply(hidden, weight, bias, True)

    def parameter_vjp_contributions_fp32(self, *, hidden, weight, grad_output, bias=None):
        del weight, bias
        rows_h = hidden.reshape(-1, hidden.size(-1)).float()
        rows_g = grad_output.reshape(rows_h.size(0), grad_output.size(-1)).float()
        return {"weight": rows_g[:, :, None] * rows_h[:, None, :]}
