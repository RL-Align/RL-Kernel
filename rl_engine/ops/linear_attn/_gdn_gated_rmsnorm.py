# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

from importlib import import_module

import torch
from torch.autograd.function import once_differentiable

from rl_engine.ops.autograd.backward_runtime import record_backward
from rl_engine.ops.autograd.vjp_fp32 import reduce_rows_fp32, uses_native_row_fold


def _weight_gradient_rows(dy32, sigma, normed):
    # Use the normalized activation before multiplying by a potentially large gradient.
    return (dy32 * sigma) * normed


class GatedRMSNorm(torch.autograd.Function):
    """Row-local dX with the shared FP32 sigmoid VJP and parameter row fold."""

    @staticmethod
    def forward(ctx, x, z, weight, eps, provider, family, kernel_id):
        # Raw kernels and the CPU FP32 bitcast require materialized values.
        x, z, weight = (t.resolve_neg() for t in (x, z, weight))
        y, rstd = provider.gated_rmsnorm_forward(x, z, weight, eps)
        ctx.save_for_backward(x, z, weight, rstd)
        ctx.eps = eps
        ctx.provider = provider
        ctx.family = family
        ctx.kernel_id = kernel_id
        return y

    @staticmethod
    @once_differentiable
    def backward(ctx, dy):
        x, z, weight, rstd = ctx.saved_tensors
        if x.numel() == 0:
            return dy, dy, torch.zeros_like(weight), None, None, None, None

        dy = dy.contiguous().resolve_neg()
        dx = ctx.provider.gated_rmsnorm_backward_dx(dy, x, z, weight, rstd, ctx.eps)
        dy32 = dy.float()
        z32 = z.float()
        sigma = torch.sigmoid(z32)
        normed = x.float() * rstd.unsqueeze(-1)
        rows = _weight_gradient_rows(dy32, sigma, normed)
        if ctx.family == "triton":
            dw = ctx.provider.gated_rmsnorm_reduce_dw(rows, weight.dtype)
            fold_id = ctx.provider.__name__ + "._rmsnorm_gated_dw_fold"
            fold_impl = "triton"
        else:
            native_fold = uses_native_row_fold(rows)
            dw = reduce_rows_fp32(rows).to(weight.dtype)
            if native_fold:
                fold_id = "rl_engine._C.reduce_rows_fp32_left_fold"
                fold_impl = "native"
            else:
                fold_id = "rl_engine.ops.autograd.vjp_fp32.reduce_rows_fp32"
                fold_impl = "aten"
        # Compute the sigmoid slope without subtracting a rounded sigmoid from one.
        abs_z = z32.abs()
        tail = torch.exp(-abs_z)
        slope = tail / (1.0 + tail).square()
        weighted = normed * weight.float()
        # Apply the small slope to the larger factor to avoid premature underflow.
        weight_first = weighted.abs() > dy32.abs()
        first = torch.where(weight_first, weighted, dy32)
        second = torch.where(weight_first, dy32, weighted)
        dz = (first * slope) * second
        # In the far tail the denominator rounds to one, but the slope can underflow.
        tail_magnitude = torch.exp(dy32.abs().log() + weighted.abs().log() - abs_z)
        dz = torch.where(abs_z > 80, torch.copysign(tail_magnitude, dy32 * weighted), dz)
        dz = dz.to(z.dtype)
        record_backward(
            "rms_norm_gated",
            kernel_id=ctx.kernel_id + "+" + fold_id,
            impl=f"{ctx.family}_rmsnorm_gated_dx_{fold_impl}_fp32_rowfold_dw",
            family=ctx.family,
        )
        return dx, dz, dw, None, None, None, None


class _GatedRMSNormProvider:
    def __init__(self):
        self.provider = import_module(self.module_path)

    def __call__(self, x, z, weight, *, eps=1e-6):
        device = "hip" if x.device.type == "cuda" and torch.version.hip else x.device.type
        if device != self.device_type:
            raise RuntimeError(
                f"gdn_gated_rmsnorm candidate {self.family} requires {self.device_type}"
            )
        if x.ndim != 3 or x.size(1) == 0 or x.size(2) != 128 or z.shape != x.shape:
            raise ValueError("x and z must have matching [T, HV, 128] shapes with HV > 0")
        if weight.shape != (128,):
            raise ValueError("weight must have shape [128]")
        if x.dtype not in (torch.bfloat16, torch.float32) or z.dtype != x.dtype:
            raise ValueError("x and z must share a BF16 or FP32 dtype")
        if weight.dtype not in (torch.bfloat16, torch.float32):
            raise ValueError("weight must be BF16 or FP32")
        if z.device != x.device or weight.device != x.device:
            raise ValueError("x, z and weight must share a device")

        y = GatedRMSNorm.apply(
            x.contiguous().view(-1, 128),
            z.contiguous().view(-1, 128),
            weight.contiguous(),
            float(eps),
            self.provider,
            self.family,
            self.kernel_id,
        )
        return y.view_as(x)


class PyTorchGatedRMSNorm(_GatedRMSNormProvider):
    family = "pytorch"
    device_type = "cpu"
    module_path = "rl_engine.reference.norm.qwen4_gated_rmsnorm"
    kernel_id = module_path + ".gated_rmsnorm_backward_dx"


class CudaGatedRMSNorm(_GatedRMSNormProvider):
    family = "cuda"
    device_type = "cuda"
    module_path = "rl_engine.backends.cuda.norm.rmsnorm"
    kernel_id = "rl_engine._C.rmsnorm_gated_backward_dx"


class RocmGatedRMSNorm(_GatedRMSNormProvider):
    family = "triton"
    device_type = "hip"
    module_path = "rl_engine.backends.rocm.norm.gated_rmsnorm"
    kernel_id = module_path + "._rmsnorm_gated_bwd_dx_kernel"
