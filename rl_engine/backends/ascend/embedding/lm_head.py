# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

from __future__ import annotations

from typing import Any, Optional

import torch

from rl_engine.backends.ascend.gemm.det_gemm import _rowwise_fp32
from rl_engine.ops.autograd.backward_runtime import record_backward
from rl_engine.utils.logger import logger

_C_npu: Any = None
try:
    from rl_engine import _C_npu

    _NPU_EXT_AVAILABLE = True
except ImportError:  # pragma: no cover - Ascend extension not built
    _NPU_EXT_AVAILABLE = False

_SUPPORTED_DTYPES = {torch.float32, torch.float16, torch.bfloat16}


# Bound each FP32 transpose or result slab. Never split the reduction axis.
_WORKSPACE_ELEMENTS = 1 << 23
_BACKWARD_IMPL = "ascend_rowwise_fp32_lm_head_vjp"


def _projection_vjp(hidden, weight, bias, grad_output, needs):
    rows = hidden.numel() // hidden.size(-1)
    vocab, width = weight.shape
    grad = grad_output.reshape(rows, vocab)
    dh = dw = db = None
    kernels = []
    if not rows or not vocab:
        return (
            torch.zeros_like(hidden) if needs[0] else None,
            torch.zeros_like(weight) if needs[1] else None,
            torch.zeros_like(bias) if bias is not None and needs[2] else None,
            "torch.zeros_like",
        )
    # Pack aligned BF16 operands directly. The projection kernel converts
    # each tile in UB, keeps the FP32 tree, and rounds only at the store.
    direct = hidden.device.type == "npu" and hidden.dtype == weight.dtype == grad.dtype == torch.bfloat16
    packed_weight = direct and rows <= 256 and rows % 8 == 0 and (rows <= 64 or rows % 64 == 0)
    if needs[0] or (needs[1] and not packed_weight):
        kernels.append("rl_engine._C_npu.det_gemm_rowwise_ascend_fwd_fp32")
    if needs[0]:
        # The rowwise binding packs B.T internally. Bound both packs even
        # for vocab-sized K without changing the kernel's 4096-lane tiles.
        step = max(1, _WORKSPACE_ELEMENTS // max(vocab, rows))
        grad_f = grad.float().contiguous()
        if step >= width:
            dh = _rowwise_fp32(grad_f, weight).to(hidden.dtype)
        else:
            dh = hidden.new_empty((rows, width))
            for start in range(0, width, step):
                cols = slice(start, start + step)
                dh[:, cols].copy_(_rowwise_fp32(grad_f, weight[:, cols]))
        dh = dh.reshape_as(hidden)
        del grad_f
    if packed_weight and needs[1]:
        x_t = hidden.reshape(rows, width).t().contiguous()
        # The output is the final gradient. Bound only the transposed input.
        if rows * vocab <= _WORKSPACE_ELEMENTS:
            dw = _C_npu.lm_head_ascend(grad.t().contiguous(), x_t, None, False)
        else:
            dw = weight.new_empty(weight.shape)
            step = max(1, _WORKSPACE_ELEMENTS // max(rows, width))
            for start in range(0, vocab, step):
                slab = slice(start, start + step)
                g = grad[:, slab].t().contiguous()
                dw[slab].copy_(_C_npu.lm_head_ascend(g, x_t, None, False))
        kernels.append("rl_engine._C_npu.lm_head_ascend")
    if needs[1] and not packed_weight:
        dw = weight.new_empty(weight.shape)
        x = hidden.reshape(rows, width).float().contiguous()
        step = max(1, _WORKSPACE_ELEMENTS // max(rows, width))
        for start in range(0, vocab, step):
            slab = slice(start, start + step)
            dw[slab].copy_(_rowwise_fp32(grad[:, slab].t(), x))
    if bias is not None and needs[2]:
        kernels.append("torch.add")
        acc = grad.new_zeros(vocab, dtype=torch.float32)
        for row in range(rows):
            acc.add_(grad[row].float())
        db = acc.to(bias.dtype)
    return dh, dw, db, "+".join(kernels)


class _AscendLMHeadFunction(torch.autograd.Function):
    """Use the same deterministic VJP for both Ascend projection forwards."""

    @staticmethod
    def forward(ctx, hidden, weight, bias, output_fp32, gemm):
        ctx.save_for_backward(hidden, weight, bias)
        if gemm is not None:
            return gemm.linear(hidden, weight)
        return _C_npu.lm_head_ascend(hidden, weight.contiguous(), bias, bool(output_fp32))

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        hidden, weight, bias = ctx.saved_tensors
        dh, dw, db, kernels = _projection_vjp(
            hidden, weight, bias, grad_output, ctx.needs_input_grad
        )
        record_backward("lm_head", kernel_id=kernels, impl=_BACKWARD_IMPL, family="ascend")
        return dh, dw, db, None, None


def megatron_lm_head(hidden, weight, gemm):
    """Keep Megatron's BF16 tree forward while using FP32 rowwise gradients."""
    return _AscendLMHeadFunction.apply(hidden, weight, None, False, gemm)


class AscendLMHeadOp:
    """Single-card batch-invariant Ascend LM-head op.

    The Ascend C forward mirrors the SM90 CUDA kernel's structure: one
    output element per block iteration, full hidden-dimension fp32 reduction
    inside that block over a fixed tile order, bias added in fp32, final
    cast to the output dtype. There is no Split-K and no algorithm
    selection, so a row's logits do not depend on batch layout.
    """

    op_class = "reduction"
    is_batch_invariant = True
    backward_impl = _BACKWARD_IMPL

    def __init__(self) -> None:
        if not _NPU_EXT_AVAILABLE or not hasattr(_C_npu, "lm_head_ascend"):
            raise RuntimeError(
                "lm_head_ascend is not compiled into the extension. "
                "Rebuild on an Ascend NPU host with KERNEL_ALIGN_FORCE_ASCEND=1."
            )
        logger.info("Successfully linked to precompiled _C_npu.lm_head_ascend kernel.")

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
        if not self._can_use_ascend(hidden, weight, bias):
            raise RuntimeError(
                "AscendLMHeadOp requires Ascend NPU bf16/fp16/fp32 inputs; "
                "Native/Triton fallback is forbidden"
            )
        return _AscendLMHeadFunction.apply(hidden, weight, bias, False, None)

    def forward_fp32(
        self,
        hidden: torch.Tensor,
        weight: torch.Tensor,
        *,
        bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if not self._can_use_ascend(hidden, weight, bias):
            raise RuntimeError(
                "AscendLMHeadOp requires Ascend NPU bf16/fp16/fp32 inputs; "
                "Native/Triton fallback is forbidden"
            )
        return _AscendLMHeadFunction.apply(hidden, weight, bias, True, None)

    def parameter_vjp_contributions_fp32(self, *, hidden, weight, grad_output, bias=None):
        del weight, bias
        rows_h = hidden.reshape(-1, hidden.size(-1)).float()
        rows_g = grad_output.reshape(-1, grad_output.size(-1)).float()
        return {"weight": rows_g[:, :, None] * rows_h[:, None, :]}

    @staticmethod
    def _can_use_ascend(
        hidden: torch.Tensor,
        weight: torch.Tensor,
        bias: Optional[torch.Tensor],
    ) -> bool:
        bias_ok = bias is None or (
            bias.device.type == "npu"
            and bias.device == hidden.device
            and bias.dim() == 1
            and bias.dtype in _SUPPORTED_DTYPES
        )
        return (
            hidden.device.type == "npu"
            and weight.device.type == "npu"
            and hidden.device == weight.device
            and hidden.dim() >= 2
            and weight.dim() == 2
            and hidden.size(-1) == weight.size(1)
            and hidden.dtype in _SUPPORTED_DTYPES
            and weight.dtype in _SUPPORTED_DTYPES
            and bias_ok
        )
