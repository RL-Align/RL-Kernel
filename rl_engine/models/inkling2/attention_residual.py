# SPDX-License-Identifier: Apache-2.0
"""Inkling 2 Mini attention O-projection contract (INK-17)."""

from __future__ import annotations

import torch


def attention_o_residual(
    attention: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """Apply deterministic O projection, then add the attention residual.

    The projection reduction runs in FP32 with a fixed hidden-dimension left
    fold. The residual add also occurs in FP32, and the final tensor returns to
    the attention input dtype.
    """
    if attention.ndim < 2 or residual.shape != attention.shape:
        raise ValueError("attention and residual must have the same [..., hidden] shape")
    if (
        weight.ndim != 2
        or weight.shape[1] != attention.shape[-1]
        or weight.shape[0] != residual.shape[-1]
    ):
        raise ValueError("O-projection weight must have shape [hidden, hidden]")
    if attention.device != residual.device or attention.device != weight.device:
        raise ValueError("attention, residual and O-projection weight must share a device")
    if (
        not attention.is_floating_point()
        or not residual.is_floating_point()
        or not weight.is_floating_point()
    ):
        raise TypeError("attention O-projection tensors must be floating point")
    if bias is not None:
        if bias.shape != (weight.shape[0],):
            raise ValueError("O-projection bias must have shape [hidden]")
        if bias.device != attention.device:
            raise ValueError("O-projection bias must share the attention device")

    attention_flat = attention.reshape(-1, attention.shape[-1]).float()
    weight_fp32 = weight.float()
    projected = torch.zeros(
        (attention_flat.shape[0], weight.shape[0]), device=attention.device, dtype=torch.float32
    )
    for hidden_index in range(attention.shape[-1]):
        projected = (
            projected
            + attention_flat[:, hidden_index : hidden_index + 1] * weight_fp32[:, hidden_index]
        )
    if bias is not None:
        projected = projected + bias.float()
    output = projected + residual.reshape(-1, residual.shape[-1]).float()
    return output.reshape_as(residual).to(dtype=attention.dtype)


class _NativeAttentionOResidualFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, attention, residual, weight, bias):
        from rl_engine.backends.extension import _C

        output = _C.inkling2_attention_o_residual_forward(
            attention.contiguous(), residual.contiguous(), weight.contiguous(), bias.contiguous()
        )
        ctx.save_for_backward(attention.contiguous(), residual.contiguous(), weight.contiguous())
        ctx.has_bias = bias.numel() != 0
        ctx.need_bias = ctx.needs_input_grad[3]
        return output

    @staticmethod
    def backward(ctx, dy):
        from rl_engine.backends.extension import _C

        attention, residual, weight = ctx.saved_tensors
        d_attention, d_residual, d_weight, d_bias = _C.inkling2_attention_o_residual_backward(
            dy.contiguous(), attention, residual, weight, bool(ctx.need_bias)
        )
        if not ctx.has_bias or not ctx.need_bias:
            d_bias = None
        return d_attention, d_residual, d_weight, d_bias


def attention_o_residual_cuda(
    attention: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """Run the native CUDA O projection and residual kernel."""
    from rl_engine.backends.extension import _C, _EXT_AVAILABLE

    if not _EXT_AVAILABLE or not hasattr(_C, "inkling2_attention_o_residual_forward"):
        raise RuntimeError("Inkling 2 attention O residual CUDA extension is unavailable")
    if not attention.is_cuda or attention.ndim != 2 or residual.shape != attention.shape:
        raise ValueError("native attention and residual must be matching 2-D CUDA tensors")
    if (
        weight.ndim != 2
        or weight.shape[1] != attention.shape[1]
        or weight.shape[0] != residual.shape[1]
    ):
        raise ValueError("native O-projection weight must have shape [output, input]")
    if attention.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise TypeError("native O residual supports float16, bfloat16, and float32")
    if residual.dtype != attention.dtype or weight.dtype != attention.dtype:
        raise TypeError("native O residual tensors must share dtype")
    if bias is None:
        bias = torch.empty(0, device=attention.device, dtype=attention.dtype)
    elif bias.shape != (weight.shape[0],):
        raise ValueError("bias must have shape [output]")
    if bias.device != attention.device or bias.dtype != attention.dtype:
        raise ValueError("native O residual tensors must share device and dtype")
    return _NativeAttentionOResidualFunction.apply(attention, residual, weight, bias)


def attention_o_residual_rocm(
    attention: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """Run the native ROCm (MI300X-tuned) O projection and residual kernel.

    Same contract and autograd function as the CUDA entry point; the ``_C``
    binding is backed by ``csrc/rocm/inkling2/attention_o_residual.hip`` on ROCm
    builds.
    """
    if torch.version.hip is None:
        raise RuntimeError("attention_o_residual_rocm requires a ROCm (HIP) PyTorch build")
    if not attention.is_cuda:
        raise ValueError("native attention and residual must be matching 2-D ROCm device tensors")
    return attention_o_residual_cuda(attention, residual, weight, bias)


class _TritonAttentionOResidualFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, attention, residual, weight, bias):
        from rl_engine.backends.shared.triton.inkling2_ws1.o_residual import o_residual_forward

        ctx.save_for_backward(attention, weight)
        ctx.has_bias = bias is not None
        ctx.residual_dtype = residual.dtype
        return o_residual_forward(attention, residual, weight, bias, attention.dtype)

    @staticmethod
    def backward(ctx, grad_output):
        from rl_engine.backends.shared.triton.gemm.det_gemm import _triton_gemm

        attention, weight = ctx.saved_tensors
        grad = grad_output.float()
        d_attention = d_residual = d_weight = d_bias = None
        if ctx.needs_input_grad[0]:
            d_attention = _triton_gemm(grad, weight.float(), output_dtype=torch.float32).to(
                attention.dtype
            )
        if ctx.needs_input_grad[1]:
            d_residual = grad_output.to(ctx.residual_dtype)
        if ctx.needs_input_grad[2]:
            d_weight = _triton_gemm(grad.t(), attention.float(), output_dtype=torch.float32).to(
                weight.dtype
            )
        if ctx.has_bias and ctx.needs_input_grad[3]:
            from rl_engine.backends.shared.triton.inkling2_ws1._common import left_fold

            # Fixed-order column sum: one FP32 row per token, left-folded.
            d_bias = left_fold(grad).to(weight.dtype)
        return d_attention, d_residual, d_weight, d_bias


def attention_o_residual_triton(
    attention: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """O projection on the pinned det-GEMM tile with the residual add in the epilogue.

    ``attention`` is ``[T, H_in]``, ``weight`` ``[H_out, H_in]`` and
    ``residual`` ``[T, H_out]`` (the old contract's square case is included).
    The projection accumulates in FP32 exactly like
    ``_triton_gemm(attention, weight.t(), output_dtype=torch.float32)`` (INK-09);
    bias and residual are added in FP32 and the sum is cast once to the
    attention dtype. Rows do not depend on the row count. Backward uses the
    same GEMM tile (no split-K, no atomics); the residual gradient is the
    incoming gradient.
    """
    if not attention.is_cuda or attention.ndim != 2:
        raise ValueError("attention must be a 2-D CUDA tensor")
    if weight.ndim != 2 or weight.shape[1] != attention.shape[1]:
        raise ValueError("O-projection weight must have shape [output, input]")
    if residual.shape != (attention.shape[0], weight.shape[0]):
        raise ValueError("residual must have shape [tokens, output]")
    if attention.dtype not in (torch.bfloat16, torch.float16, torch.float32):
        raise TypeError("attention must be BF16, FP16 or FP32")
    if weight.dtype != attention.dtype:
        raise TypeError("O-projection weight must share the attention dtype")
    if attention.device != residual.device or attention.device != weight.device:
        raise ValueError("attention, residual and weight must share a device")
    if bias is not None and (bias.shape != (weight.shape[0],) or bias.device != weight.device):
        raise ValueError("bias must have shape [output] on the weight device")
    return _TritonAttentionOResidualFunction.apply(attention, residual, weight, bias)
