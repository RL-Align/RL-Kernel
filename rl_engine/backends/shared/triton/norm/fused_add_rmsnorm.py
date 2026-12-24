# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Fused residual addition and RMSNorm with PyTorch type promotion.

Both outputs have the shape and dtype of x + residual. Round the sum before
computing the FP32 row statistics. Save the returned sum and one FP32 inverse
RMS per row. Both feature reductions use the shared ordered sum over a
power-of-two tile determined by the feature width.

Backward rounds the norm gradient to the sum dtype before adding the
residual gradient. The weight gradient accumulates FP32 contributions
in ascending row order and casts once.
All kernels use the input device's current stream with FP fusion disabled.
"""

import math

import torch
import triton
import triton.language as tl

from rl_engine.backends.shared.triton.reduction import ordered

_SUPPORTED_DEVICES = ("cuda", "hip", "xpu", "musa")
"""Accepted device types; ROCm PyTorch also uses the CUDA namespace."""

_SUPPORTED_DTYPES = (torch.float16, torch.bfloat16, torch.float32)
"""Floating dtypes accepted independently for x, residual, and weight."""

_NUM_WARPS = 4
"""Warps per program for all kernels."""

_WEIGHT_BLOCK_COLS = 128
"""Number of weight columns accumulated by one program."""


@triton.jit
def _rmsnorm_row_statistics(updated_residual, n_cols: tl.constexpr, EPS: tl.constexpr):
    """Return the ordered FP32 squared sum and inverse RMS of one padded row.

    Invalid columns must already be zero. ordered.sum fixes the addition tree;
    divide by the real feature width, not the padded vector length. Return the
    sum as well so conformance tests can distinguish reduction from rsqrt error.
    """
    sum_squares = ordered.sum(updated_residual * updated_residual, axis=-1)
    mean_square = tl.div_rn(sum_squares, n_cols)
    inverse_rms = tl.rsqrt(mean_square + EPS)
    return sum_squares, inverse_rms


@triton.jit
def _rmsnorm_row_correction(grad_normalized, normalized, n_cols: tl.constexpr):
    """Return the ordered FP32 dot sum and its mean for input-gradient correction.

    Both vectors use the same zero padding as the forward pass.
    """
    correction_sum = ordered.sum(grad_normalized * normalized, axis=-1)
    return correction_sum, tl.div_rn(correction_sum, n_cols)


@triton.jit
def _fused_add_rmsnorm_fwd_kernel(
    x_ptr,
    residual_ptr,
    weight_ptr,
    y_ptr,
    updated_residual_ptr,
    inverse_rms_ptr,
    n_cols: tl.constexpr,
    EPS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """Compute u = x + residual and y = u * rsqrt(mean(u**2) + EPS) * weight."""
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_SIZE)
    offsets = row * n_cols + cols
    mask = cols < n_cols

    x = tl.load(x_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    residual = tl.load(residual_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    weight = tl.load(weight_ptr + cols, mask=mask, other=0.0).to(tl.float32)

    # The returned sum and the input to RMSNorm must have identical bits.
    updated_residual = (x + residual).to(updated_residual_ptr.dtype.element_ty)
    values = updated_residual.to(tl.float32)
    _, inverse_rms = _rmsnorm_row_statistics(values, n_cols, EPS)
    normalized = values * inverse_rms
    y = (normalized * weight).to(y_ptr.dtype.element_ty)

    tl.store(y_ptr + offsets, y, mask=mask)
    tl.store(updated_residual_ptr + offsets, updated_residual, mask=mask)
    tl.store(inverse_rms_ptr + row, tl.reshape(inverse_rms, ()))


@triton.jit
def _weight_contribution_fp32(grad_y, updated_residual, inverse_rms):
    """One row's parameter VJP, shared by backward and logical-row export."""
    normalized = updated_residual * inverse_rms
    return grad_y * normalized


@triton.jit
def _fused_add_rmsnorm_weight_contributions_kernel(
    updated_residual_ptr,
    inverse_rms_ptr,
    grad_y_ptr,
    contributions_ptr,
    n_cols: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """Export FP32 weight contributions using the same upstream precision as backward."""
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_SIZE)
    offsets = row * n_cols + cols
    mask = cols < n_cols
    updated_residual = tl.load(updated_residual_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    inverse_rms = tl.load(inverse_rms_ptr + row)
    grad_y = tl.load(grad_y_ptr + offsets, mask=mask, other=0.0)
    grad_y = grad_y.to(updated_residual_ptr.dtype.element_ty).to(tl.float32)
    contributions = _weight_contribution_fp32(grad_y, updated_residual, inverse_rms)
    tl.store(contributions_ptr + offsets, contributions, mask=mask)


@triton.jit
def _fused_add_rmsnorm_bwd_kernel(
    updated_residual_ptr,
    inverse_rms_ptr,
    weight_ptr,
    grad_y_ptr,
    grad_updated_residual_output_ptr,
    grad_x_ptr,
    grad_residual_ptr,
    grad_weight_per_row_ptr,
    n_cols: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """Compute input gradients and each row's FP32 weight-gradient contribution."""
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_SIZE)
    offsets = row * n_cols + cols
    mask = cols < n_cols

    updated_residual = tl.load(updated_residual_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    inverse_rms = tl.load(inverse_rms_ptr + row).to(tl.float32)

    weight = tl.load(weight_ptr + cols, mask=mask, other=0.0).to(tl.float32)

    output_dtype: tl.constexpr = updated_residual_ptr.dtype.element_ty
    grad_y = tl.load(grad_y_ptr + offsets, mask=mask, other=0.0).to(output_dtype).to(tl.float32)
    grad_updated_residual_output = (
        tl.load(grad_updated_residual_output_ptr + offsets, mask=mask, other=0.0)
        .to(output_dtype)
        .to(tl.float32)
    )

    # 1. Reuse the rounded sum and FP32 statistic saved by forward.
    normalized = updated_residual * inverse_rms

    # 2. y = normalized * weight. Save this row's weight-gradient contribution.
    grad_normalized = grad_y * weight
    grad_weight_per_row = _weight_contribution_fp32(grad_y, updated_residual, inverse_rms)

    # 3. RMSNorm backward: rstd * (g - normalized * mean(g * normalized)).
    # One fixed row reduction combines the direct and inverse_rms paths.
    _, correction = _rmsnorm_row_correction(grad_normalized, normalized, n_cols)
    grad_from_norm = inverse_rms * (grad_normalized - normalized * correction)

    # 4. Round at the forward cast boundary, then add the two rounded gradients in FP32.
    grad_updated = grad_from_norm.to(output_dtype).to(tl.float32) + grad_updated_residual_output

    # 5. Both inputs receive the same gradient in their respective dtypes.
    tl.store(grad_x_ptr + offsets, grad_updated.to(grad_x_ptr.dtype.element_ty), mask=mask)
    tl.store(
        grad_residual_ptr + offsets, grad_updated.to(grad_residual_ptr.dtype.element_ty), mask=mask
    )
    tl.store(grad_weight_per_row_ptr + offsets, grad_weight_per_row, mask=mask)


@triton.jit
def _fused_add_rmsnorm_bwd_weight_kernel(
    grad_weight_per_row_ptr,
    grad_weight_ptr,
    n_rows,
    n_cols: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """Left-fold FP32 row contributions; launch ceil(n_cols / BLOCK_SIZE) programs.

    Each program owns a block of columns. Rows are accumulated sequentially,
    with no atomics or row-count-dependent reduction tree. Zero rows yield zero.
    """
    block = tl.program_id(0).to(tl.int64)
    cols = block * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = cols < n_cols

    grad_weight = tl.full((BLOCK_SIZE,), 0.0, tl.float32)
    for row in range(n_rows):
        offsets = tl.cast(row, tl.int64) * n_cols + cols
        contribution = tl.load(grad_weight_per_row_ptr + offsets, mask=mask, other=0.0).to(
            tl.float32
        )
        grad_weight = grad_weight + contribution

    tl.store(grad_weight_ptr + cols, grad_weight.to(grad_weight_ptr.dtype.element_ty), mask=mask)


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
    if x.device.type not in _SUPPORTED_DEVICES:
        raise ValueError(f"Triton fused add RMSNorm requires a device in {_SUPPORTED_DEVICES}.")


def _validate_backward_inputs(
    updated_residual: torch.Tensor,
    inverse_rms: torch.Tensor,
    weight: torch.Tensor,
) -> None:
    """Check saved tensor shapes, shared device, and the weight dtype for backward."""
    if updated_residual.ndim == 0 or updated_residual.shape[-1] == 0:
        raise ValueError("updated_residual must have shape [..., D] with D > 0.")
    if updated_residual.device.type not in _SUPPORTED_DEVICES:
        raise ValueError(f"Triton fused add RMSNorm requires a device in {_SUPPORTED_DEVICES}.")
    n_cols = updated_residual.shape[-1]
    if inverse_rms.shape != (updated_residual.numel() // n_cols,):
        raise ValueError("inverse_rms must have one value per flattened input row.")
    if weight.shape != (n_cols,) or weight.dtype not in _SUPPORTED_DTYPES:
        raise ValueError("weight must have shape [D] and a supported floating dtype.")
    if inverse_rms.device != updated_residual.device or weight.device != updated_residual.device:
        raise ValueError("saved tensors must be on the same device.")


def _launch_fused_add_rmsnorm_fwd(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    *,
    eps: float = 1e-5,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Launch forward on the input device, copying strided tensors if needed.

    Args:
        x: Input activations [..., D] in a supported floating dtype.
        residual: Residual activations with the same shape and device as x.
        weight: Scale vector [D] on the input device.
        eps: Positive finite constant added to the per-row mean square.

    Returns:
        (y, updated_residual, inverse_rms). Both outputs match x + residual.
        inverse_rms has one FP32 value per flattened row.
    """
    _validate_inputs(x, residual, weight, eps)
    n_cols = x.shape[-1]
    n_rows = x.numel() // n_cols
    output_dtype = torch.result_type(x, residual)
    y = torch.empty(x.shape, device=x.device, dtype=output_dtype)
    updated_residual = torch.empty_like(y)
    inverse_rms = torch.empty((n_rows,), device=x.device, dtype=torch.float32)
    if n_rows == 0:
        return y, updated_residual, inverse_rms

    device_module = torch.get_device_module(x.device)
    with device_module.device(x.device):
        _fused_add_rmsnorm_fwd_kernel[(n_rows,)](
            x.contiguous(),
            residual.contiguous(),
            weight.contiguous(),
            y,
            updated_residual,
            inverse_rms,
            n_cols,
            eps,
            BLOCK_SIZE=triton.next_power_of_2(n_cols),
            num_warps=_NUM_WARPS,
            enable_fp_fusion=False,
        )
    return y, updated_residual, inverse_rms


def _launch_fused_add_rmsnorm_bwd(
    updated_residual: torch.Tensor,
    inverse_rms: torch.Tensor,
    weight: torch.Tensor,
    grad_y: torch.Tensor | None,
    grad_updated_residual_output: torch.Tensor | None,
    *,
    x_dtype: torch.dtype,
    residual_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute input gradients per row, then sum the weight contributions in row order.

    An unused output contributes zero. The FP32 normalization gradient rounds
    to the sum dtype before the residual branch contributes its gradient.

    Args:
        updated_residual: Returned residual sum [..., D] saved by forward.
        inverse_rms: FP32 inverse RMS [M] saved by forward.
        weight: Original scale vector [D], retaining its input dtype.
        grad_y: Upstream gradient for y, or None when that output was unused.
        grad_updated_residual_output: Upstream gradient for the residual output,
            or None when that output was unused.
        x_dtype: Original x dtype, used to allocate grad_x.
        residual_dtype: Original residual dtype, used to allocate grad_residual.

    Returns:
        (grad_x, grad_residual, grad_weight), with each gradient stored in its
        corresponding original input dtype and shape.
    """
    _validate_backward_inputs(updated_residual, inverse_rms, weight)
    device = updated_residual.device
    shape = updated_residual.shape
    n_cols = shape[-1]
    n_rows = updated_residual.numel() // n_cols

    grad_x = torch.empty(shape, device=device, dtype=x_dtype)
    grad_residual = torch.empty(shape, device=device, dtype=residual_dtype)
    if n_rows == 0:
        # Empty x/residual have empty gradients; weight receives no contribution.
        grad_weight = torch.zeros_like(weight)
        return grad_x, grad_residual, grad_weight
    grad_weight = torch.empty((n_cols,), device=device, dtype=weight.dtype)

    device_module = torch.get_device_module(device)
    with device_module.device(device):
        # Unused outputs supply zero upstream gradients.
        updated_residual = updated_residual.contiguous()
        inverse_rms = inverse_rms.contiguous()
        weight = weight.contiguous()

        grad_y = torch.zeros_like(updated_residual) if grad_y is None else grad_y.contiguous()
        grad_updated_residual_output = (
            torch.zeros_like(updated_residual)
            if grad_updated_residual_output is None
            else grad_updated_residual_output.contiguous()
        )

        contributions = torch.empty((n_rows, n_cols), device=device, dtype=torch.float32)
        _fused_add_rmsnorm_bwd_kernel[(n_rows,)](
            updated_residual,
            inverse_rms,
            weight,
            grad_y,
            grad_updated_residual_output,
            grad_x,
            grad_residual,
            contributions,
            n_cols,
            BLOCK_SIZE=triton.next_power_of_2(n_cols),
            num_warps=_NUM_WARPS,
            enable_fp_fusion=False,
        )
        # Each program owns its columns and visits every row in order.
        grid = (triton.cdiv(n_cols, _WEIGHT_BLOCK_COLS),)
        _fused_add_rmsnorm_bwd_weight_kernel[grid](
            contributions,
            grad_weight,
            n_rows,
            n_cols,
            BLOCK_SIZE=_WEIGHT_BLOCK_COLS,
            num_warps=_NUM_WARPS,
            enable_fp_fusion=False,
        )
    return grad_x, grad_residual, grad_weight


class _FusedAddRMSNormTritonFunction(torch.autograd.Function):
    """Connect the two outputs and three input gradients to PyTorch autograd."""

    @staticmethod
    def forward(ctx, x, residual, weight, eps):
        """Return both outputs and save tensors and input dtypes for backward."""
        y, updated_residual, inverse_rms = _launch_fused_add_rmsnorm_fwd(
            x, residual, weight, eps=eps
        )
        # Reuse the returned sum for backward.
        ctx.save_for_backward(updated_residual, inverse_rms, weight)
        ctx.x_dtype = x.dtype
        ctx.residual_dtype = residual.dtype
        # Backward explicitly handles an output that was not used by the loss.
        ctx.set_materialize_grads(False)
        return y, updated_residual

    @staticmethod
    def backward(ctx, grad_y, grad_updated_residual_output):
        """Combine both output paths and return gradients in forward-argument order."""
        if grad_y is None and grad_updated_residual_output is None:
            return None, None, None, None
        updated_residual, inverse_rms, weight = ctx.saved_tensors
        grad_x, grad_residual, grad_weight = _launch_fused_add_rmsnorm_bwd(
            updated_residual=updated_residual,
            inverse_rms=inverse_rms,
            weight=weight,
            grad_y=grad_y,
            grad_updated_residual_output=grad_updated_residual_output,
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


class TritonFusedAddRMSNormOp:
    """Fused add RMSNorm with first-order autograd on supported accelerators.

    Inputs may independently use FP16, BF16 or FP32 on the same device.
    Both outputs follow PyTorch type promotion for x + residual. Pass an FP32
    residual to keep the sum in FP32. The weight dtype does not affect the sum.
    Statistics and weight-gradient accumulation use FP32.
    """

    op_class = "norm"

    def __call__(
        self,
        x: torch.Tensor,
        residual: torch.Tensor,
        weight: torch.Tensor,
        *,
        eps: float = 1e-5,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (y, updated_residual) with the shape and dtype of x + residual."""
        return self.forward(x, residual, weight, eps=eps)

    def forward(
        self,
        x: torch.Tensor,
        residual: torch.Tensor,
        weight: torch.Tensor,
        *,
        eps: float = 1e-5,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Add the residual and apply RMSNorm with first-order autograd support.

        Args:
            x: Input activations [..., D]; FP16, BF16, or FP32.
            residual: Same shape/device as x; its dtype may differ from x.
            weight: Scale vector [D] on the same device; FP16, BF16, or FP32.
            eps: Positive finite constant added before taking the inverse RMS.

        Returns:
            (y, updated_residual), both matching x + residual. Backward returns
            gradients in the respective original input dtypes.
        """
        return _FusedAddRMSNormTritonFunction.apply(x, residual, weight, eps)

    def parameter_vjp_contributions_fp32(
        self,
        *,
        x: torch.Tensor,
        residual: torch.Tensor,
        weight: torch.Tensor,
        grad_output: torch.Tensor | None,
        eps: float = 1e-5,
    ) -> dict[str, torch.Tensor]:
        """Return unreduced weight VJPs for the logical-token aggregation protocol.

        grad_output is rounded to the dtype of y. The residual output is independent
        of weight and contributes nothing here; pass None when only it is used.
        The returned weight tensor is FP32 [M, D], even for a low-precision
        weight. This recomputes forward statistics with the production kernel
        and uses backward's exact contribution expression, not a PyTorch oracle.

        For batch/chunk invariance, callers retain token identities, restore
        these rows to the common logical order, and left-fold from FP32 zero.
        Cast to weight.dtype only once after the full logical batch. Adding
        already-reduced microbatch weight.grad tensors is not this protocol.
        Ordinary backward uses this same fold when its input rows are already
        in logical order.
        """
        if grad_output is not None:
            if grad_output.shape != x.shape or grad_output.device != x.device:
                raise ValueError("grad_output must have the same shape and device as x.")
            if grad_output.dtype not in _SUPPORTED_DTYPES:
                raise TypeError(f"grad_output must have dtype in {_SUPPORTED_DTYPES}.")
        _, updated_residual, inverse_rms = _launch_fused_add_rmsnorm_fwd(
            x, residual, weight, eps=eps
        )
        n_rows, n_cols = inverse_rms.numel(), x.shape[-1]
        if grad_output is None:
            return {"weight": torch.zeros((n_rows, n_cols), device=x.device, dtype=torch.float32)}
        contributions = torch.empty((n_rows, n_cols), device=x.device, dtype=torch.float32)
        if n_rows:
            device_module = torch.get_device_module(x.device)
            with device_module.device(x.device):
                _fused_add_rmsnorm_weight_contributions_kernel[(n_rows,)](
                    updated_residual,
                    inverse_rms,
                    grad_output.contiguous(),
                    contributions,
                    n_cols,
                    BLOCK_SIZE=triton.next_power_of_2(n_cols),
                    num_warps=_NUM_WARPS,
                    enable_fp_fusion=False,
                )
        return {"weight": contributions}
