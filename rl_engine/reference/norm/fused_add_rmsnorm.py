# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Ordered PyTorch implementation of residual addition followed by FP32 RMSNorm.

The caller controls residual precision through the input dtypes. The sum
rounds before normalization and both outputs have the dtype of x + residual.
Forward and backward use the same feature tree and rounding points as Triton.
"""

import math

import torch
from torch import nn
from torch.autograd.function import once_differentiable

from rl_engine.reference.reduction import ordered

_SUPPORTED_DTYPES = (torch.float16, torch.bfloat16, torch.float32)


def _validate_inputs(
    x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, eps: float
) -> None:
    """Check forward shapes, floating dtypes, shared device, and positive finite eps."""
    if x.ndim == 0 or x.shape[-1] == 0:
        raise ValueError("x must have shape [..., D] with D > 0.")
    if residual.shape != x.shape:
        raise ValueError("residual must have the same shape as x.")
    if weight.shape != (x.shape[-1],):
        raise ValueError("weight must have shape [D].")
    if residual.device != x.device or weight.device != x.device:
        raise ValueError("x, residual, and weight must be on the same device.")
    if any(t.dtype not in _SUPPORTED_DTYPES for t in (x, residual, weight)):
        raise TypeError(f"x, residual, and weight must have dtype in {_SUPPORTED_DTYPES}.")
    if not math.isfinite(eps) or eps <= 0:
        raise ValueError("eps must be finite and positive.")


@torch.no_grad()
def ordered_row_sum(values: torch.Tensor) -> torch.Tensor:
    """Pad D to its next power of two and apply the shared FP32 feature tree.

    The caller supplies [..., D] with D > 0. Leading dimensions are independent
    rows. The result has shape [..., 1] for broadcasting. The reduction order
    matches the Triton row kernels and stays fixed across batch sizes.
    """
    n_cols = values.shape[-1]
    block_size = 1 << (n_cols - 1).bit_length()
    padded = torch.nn.functional.pad(values.to(torch.float32), (0, block_size - n_cols))
    return ordered.sum(padded, axis=-1).unsqueeze(-1)


def _divide_by_width(total: torch.Tensor, n_cols: int) -> torch.Tensor:
    """Match tl.div_rn with an FP32 divisor on the same device.

    Dividing by a Python scalar can multiply by a rounded reciprocal on CUDA.
    Build the divisor on device so CUDA graph capture needs no host copy.
    """
    divisor = torch.full((), n_cols, device=total.device, dtype=torch.float32)
    return total / divisor


def _rmsnorm_row_statistics(values: torch.Tensor, eps: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the FP32 square sum and inverse RMS, dividing by the unpadded width."""
    sum_squares = ordered_row_sum(values * values)
    mean_square = _divide_by_width(sum_squares, values.shape[-1])
    return sum_squares, torch.rsqrt(mean_square + eps)


def _rmsnorm_row_correction(
    grad_normalized: torch.Tensor, normalized: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the FP32 dot product and its mean for each input row."""
    correction_sum = ordered_row_sum(grad_normalized * normalized)
    return correction_sum, _divide_by_width(correction_sum, normalized.shape[-1])


def _weight_contribution_fp32(grad_y: torch.Tensor, normalized: torch.Tensor) -> torch.Tensor:
    """Reuse the FP32 normalized values and keep one weight contribution per token."""
    return (grad_y * normalized).reshape(-1, normalized.shape[-1])


@torch.no_grad()
def ordered_forward(
    x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, *, eps: float = 1e-5
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return y, the rounded residual sum and one FP32 inverse RMS per flattened row."""
    _validate_inputs(x, residual, weight, eps)
    output_dtype = torch.result_type(x, residual)
    updated_residual = (x.to(torch.float32) + residual.to(torch.float32)).to(output_dtype)
    values = updated_residual.to(torch.float32)
    _, inverse_rms = _rmsnorm_row_statistics(values, eps)
    normalized = values * inverse_rms
    y = (normalized * weight.to(torch.float32)).to(output_dtype)
    return y, updated_residual, inverse_rms.reshape(-1)


@torch.no_grad()
def ordered_backward(
    updated_residual: torch.Tensor,
    inverse_rms: torch.Tensor,
    weight: torch.Tensor,
    grad_y: torch.Tensor,
    grad_updated_residual_output: torch.Tensor,
    *,
    x_dtype: torch.dtype,
    residual_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return gradients for x, residual and weight from either backend's saved tensors.

    Autograd supplies zero tensors for unused outputs. Direct callers must do the same.
    """
    output_dtype = updated_residual.dtype
    grad_y = grad_y.to(output_dtype).to(torch.float32)
    grad_updated_residual_output = grad_updated_residual_output.to(output_dtype).to(torch.float32)

    inverse_rms = inverse_rms.reshape(*updated_residual.shape[:-1], 1)
    normalized = updated_residual.to(torch.float32) * inverse_rms
    grad_normalized = grad_y * weight.to(torch.float32)
    contributions = _weight_contribution_fp32(grad_y, normalized)
    _, correction = _rmsnorm_row_correction(grad_normalized, normalized)

    # Round the norm branch before adding the residual gradient in FP32.
    grad_from_norm = inverse_rms * (grad_normalized - normalized * correction)
    grad_updated = grad_from_norm.to(output_dtype).to(torch.float32) + grad_updated_residual_output

    # Match the weight kernel's FP32 left fold from positive zero.
    grad_weight = torch.zeros_like(weight, dtype=torch.float32)
    for row in contributions:
        grad_weight.add_(row)
    return grad_updated.to(x_dtype), grad_updated.to(residual_dtype), grad_weight.to(weight.dtype)


@torch.no_grad()
def _ordered_parameter_vjp(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    grad_output: torch.Tensor | None,
    *,
    eps: float,
) -> dict[str, torch.Tensor]:
    """Export the same FP32 weight contributions used by ordered_backward."""
    if grad_output is not None:
        if grad_output.shape != x.shape or grad_output.device != x.device:
            raise ValueError("grad_output must have the same shape and device as x.")
        if grad_output.dtype not in _SUPPORTED_DTYPES:
            raise TypeError(f"grad_output must have dtype in {_SUPPORTED_DTYPES}.")

    if grad_output is None or x.numel() == 0:
        _validate_inputs(x, residual, weight, eps)
        n_cols = x.shape[-1]
        rows = x.new_zeros((x.numel() // n_cols, n_cols), dtype=torch.float32)
    else:
        _, updated_residual, inverse_rms = ordered_forward(x, residual, weight, eps=eps)
        grad_y = grad_output.to(updated_residual.dtype).to(torch.float32)
        normalized = updated_residual.to(torch.float32) * inverse_rms.reshape(*x.shape[:-1], 1)
        rows = _weight_contribution_fp32(grad_y, normalized)
    return {"weight": rows}


class _FusedAddRMSNormNativeFunction(torch.autograd.Function):
    """Use the explicit ordered VJP for both branches of the public PyTorch op."""

    @staticmethod
    def forward(ctx, x, residual, weight, eps):
        """Save the returned sum, one FP32 statistic per row and the weight."""
        y, updated_residual, inverse_rms = ordered_forward(x, residual, weight, eps=eps)
        ctx.save_for_backward(updated_residual, inverse_rms, weight)
        ctx.x_dtype = x.dtype
        ctx.residual_dtype = residual.dtype
        return y, updated_residual

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_y, grad_updated_residual_output):
        """Accumulate both output gradients and return each input's original dtype."""
        grad_x, grad_residual, grad_weight = ordered_backward(
            *ctx.saved_tensors,
            grad_y,
            grad_updated_residual_output,
            x_dtype=ctx.x_dtype,
            residual_dtype=ctx.residual_dtype,
        )
        needs_x_grad, needs_residual_grad, needs_weight_grad = ctx.needs_input_grad[:3]
        if not needs_x_grad:
            grad_x = None
        if not needs_residual_grad:
            grad_residual = None
        if not needs_weight_grad:
            grad_weight = None
        return grad_x, grad_residual, grad_weight, None


class NativeFusedAddRMSNormOp(nn.Module):
    """Ordered FP32 RMSNorm with the same first-order gradient contract as Triton.

    Pass an FP32 residual to keep the sum in FP32. The weight dtype does not
    affect the sum. Weight gradients accumulate in flattened row order.
    """

    op_class = "norm"

    def forward(
        self,
        x: torch.Tensor,
        residual: torch.Tensor,
        weight: torch.Tensor,
        *,
        eps: float = 1e-5,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (y, updated_residual) with the shape and dtype of x + residual.

        x and residual share shape [..., D] with D > 0. The weight has shape [D].
        """
        return _FusedAddRMSNormNativeFunction.apply(x, residual, weight, eps)

    def parameter_vjp_contributions_fp32(
        self,
        *,
        x: torch.Tensor,
        residual: torch.Tensor,
        weight: torch.Tensor,
        grad_output: torch.Tensor | None,
        eps: float = 1e-5,
    ) -> dict[str, torch.Tensor]:
        """Return FP32 weight contributions [M, D] in flattened token order.

        Pass the gradient of y, or None for a residual-only loss. Restore logical
        token order before summing across microbatches and casting to the weight dtype.
        """
        return _ordered_parameter_vjp(x, residual, weight, grad_output, eps=eps)
