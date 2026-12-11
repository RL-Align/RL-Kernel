# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Qwen4 four-stream residual injection and grouped RMSNorm."""

from typing import Literal

import torch
from torch.autograd.function import once_differentiable

from rl_engine.kernels.ops.pytorch.mhc.dsv4_mhc import fma_f32
from rl_engine.ops.autograd.vjp_fp32 import reduce_rows_fp32


def _reduce_hidden_torch(x: torch.Tensor, *, mean: bool = False) -> torch.Tensor:
    if mean:
        return x.mean(dim=-1, keepdim=True)
    return x.sum(dim=-1, keepdim=True)


def _residual_update(residual, pending, alpha, *, use_triton):
    """Apply the shared update to validated [T, 4, H] streams."""
    if residual.shape[0] == 0:
        return torch.empty_like(residual)
    if use_triton:
        from rl_engine.backends.shared.triton.model_specific.qwen4.hc import hc_update_triton

        return hc_update_triton(residual, pending, alpha)
    return fma_f32(alpha[..., None], pending[:, None, :].float(), residual.float()).bfloat16()


def _residual_update_vjp(d, pending, alpha, reduce_hidden):
    """Apply the local update VJP after the caller forms its FP32 cotangent."""
    dpending = reduce_rows_fp32((d * alpha[..., None]).transpose(0, 1))
    dalpha = reduce_hidden(d * pending[:, None, :].float()).squeeze(-1)
    return d.bfloat16(), dpending.to(pending.dtype), dalpha


def _resolve_provider(residual: torch.Tensor, provider: str) -> str:
    if provider not in ("unfused", "fused"):
        raise ValueError("provider must be 'unfused' or 'fused'")
    if residual.device.type != "cuda" or residual.shape[-1] != 2048:
        if provider == "fused":
            raise ValueError("fused HC requires CUDA or ROCm with H=2048")
        return "torch"
    if residual.shape[0]:
        from rl_engine.backends.shared.triton.norm.rmsnorm import _TRITON_AVAILABLE

        if not _TRITON_AVAILABLE:
            raise RuntimeError("H=2048 GPU HC requires Triton")
        if torch.version.hip is None and torch.cuda.get_device_capability(residual.device)[0] < 8:
            raise RuntimeError("H=2048 CUDA HC requires SM80 or later for BF16")
    return provider


def hc_combine_norm(
    residual: torch.Tensor,
    pending: torch.Tensor | None,
    alpha: torch.Tensor | None,
    weight: torch.Tensor,
    *,
    eps: float = 1e-6,
    provider: Literal["unfused", "fused"] = "unfused",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return two BF16 [T, 4, H] tensors in checkpoint stream order.

    Residual [T, 4, H] and pending [T, H] are BF16. Alpha [T, 4] is FP32 and
    weight [4, H] is a BF16 or FP32 raw offset. Pass None for both pending
    and alpha to normalize the original residual. Strided inputs and T=0
    are supported. Qwen4 uses H=2048.

    For nonempty H=2048 inputs on CUDA SM80+ and ROCm, both providers
    require Triton and use the same Triton norm and VJP reductions.
    The fused provider combines injection and norm in a single Triton kernel
    after input packing. The unfused provider launches a separate Triton
    update at H=2048 on CUDA/ROCm. Other shapes and devices use the PyTorch
    software FP32 FMA and PyTorch norm and VJP. Injection on this path
    requires FP64 and nextafter support.

    Byte parity has been measured on CUDA SM86. H100 and gfx950 qualification
    are pending.

    In the local VJP, casts have identity derivatives. The two cotangents
    join in FP32 before the input gradients are cast to their input dtypes.
    """
    if residual.ndim != 3 or residual.shape[1] != 4 or residual.shape[2] == 0:
        raise ValueError("residual must have shape [T, 4, H] with H > 0")
    tokens, _, hidden = residual.shape
    if residual.dtype != torch.bfloat16:
        raise TypeError("residual must be BF16")
    if weight.shape != (4, hidden) or weight.dtype not in (torch.bfloat16, torch.float32):
        raise ValueError("weight must be BF16 or FP32 with shape [4, H]")
    if (pending is None) != (alpha is None):
        raise ValueError("pending and alpha must be passed together")
    if pending is not None and alpha is not None:
        if pending.shape != (tokens, hidden) or pending.dtype != torch.bfloat16:
            raise ValueError("pending must be BF16 with shape [T, H]")
        if alpha.shape != (tokens, 4) or alpha.dtype != torch.float32:
            raise ValueError("alpha must be FP32 with shape [T, 4]")
    if any(x is not None and x.device != residual.device for x in (pending, alpha, weight)):
        raise ValueError("all inputs must be on the same device")
    selected_provider = _resolve_provider(residual, provider)
    return _HCCombineNorm.apply(residual, pending, alpha, weight, eps, selected_provider)


class _HCCombineNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, residual, pending, alpha, weight, eps, provider):
        ctx.set_materialize_grads(False)
        ctx.eps = eps
        if residual.shape[0] == 0:
            ctx.save_for_backward(None, None, pending, alpha, weight)
            residual_next = residual if pending is None else torch.empty_like(residual)
            return residual_next, torch.empty_like(residual)

        residual_next = residual
        if pending is not None and provider != "fused":
            residual_next = _residual_update(
                residual, pending, alpha, use_triton=provider == "unfused"
            )

        if provider != "torch":
            from rl_engine.backends.shared.triton.model_specific.qwen4.hc import (
                hc_combine_norm_triton,
                hc_reduce_hidden_triton,
            )

            ctx.reduce_hidden = hc_reduce_hidden_triton
            fuse_injection = provider == "fused"
            residual_next, normalized, rstd = hc_combine_norm_triton(
                residual_next,
                pending if fuse_injection else None,
                alpha if fuse_injection else None,
                weight,
                eps,
            )
        else:
            ctx.reduce_hidden = _reduce_hidden_torch
            x = residual_next.float()
            rstd = (x.square().mean(dim=-1, keepdim=True) + eps).rsqrt()
            normalized = ((x * rstd) * (1.0 + weight.float())).bfloat16()
        ctx.save_for_backward(residual_next, rstd, pending, alpha, weight)
        return residual_next, normalized

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_next, grad_norm):
        residual_next, rstd, pending, alpha, weight = ctx.saved_tensors
        if grad_next is None and grad_norm is None:
            return None, None, None, None, None, None
        if residual_next is None:
            return (
                grad_next if grad_next is not None else grad_norm,
                torch.zeros_like(pending) if pending is not None else None,
                torch.zeros_like(alpha) if alpha is not None else None,
                torch.zeros_like(weight),
                None,
                None,
            )

        reduce_hidden = ctx.reduce_hidden
        dresidual = grad_next.float() if grad_next is not None else None
        dweight = torch.zeros_like(weight) if grad_norm is None else None
        if grad_norm is not None:
            x = residual_next.float()
            rms_scaled = x * rstd
            grad_norm = grad_norm.float()
            scaled = grad_norm * (1.0 + weight.float())

            # Pull out the parallel component so its small epsilon term survives.
            projection = reduce_hidden(scaled * rms_scaled, mean=True)
            coefficient = projection * rstd
            # A 16-bit significand times the widened BF16 input fits exactly in FP32.
            coefficient = (coefficient.view(torch.int32) & ~0xFF).view(torch.float32)
            parallel = coefficient * x
            remainder = scaled - parallel
            remainder_projection = reduce_hidden(remainder * rms_scaled, mean=True)
            eps_fraction = (ctx.eps * rstd) * rstd
            norm_vjp = (
                (remainder - rms_scaled * remainder_projection) + parallel * eps_fraction
            ) * rstd
            dresidual = norm_vjp if dresidual is None else dresidual + norm_vjp
            dweight = reduce_rows_fp32(grad_norm * rms_scaled).to(weight.dtype)

        if pending is not None:
            dr, du, dalpha = _residual_update_vjp(dresidual, pending, alpha, reduce_hidden)
            return dr, du, dalpha, dweight, None, None
        return dresidual.bfloat16(), None, None, dweight, None, None
