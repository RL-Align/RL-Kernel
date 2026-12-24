# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Strict Wan 2.1/2.2 unmerged LoRA linear & fused QKV (RFC #1352 row 13).

Contract ``wan-lora-linear-v1``:
- ``y = round(x W^T + bias + scale * ((x A^T) B^T))`` with all accumulation in
  FP32 and a single cast to ``out_dtype`` (BF16 default, or FP32 for
  pre-rounding verification).
- ``scale`` is strictly applied **once** in FP32 after ``(x A^T) B^T`` (never
  folded into a BF16 factor on one side).
- Base GEMM + optional bias uses Row 07's ``wan_token_linear.gemm`` (``quack``
  on SM90/SM100 or fixed-order Triton). All LoRA products run in strict IEEE
  FP32 via Row 07's ``triton_ieee_gemm`` (inputs widened before launch).
- Frozen base weights skip ``dW`` and ``db`` computation in backward.
- ``wan_lora_qkv_linear`` supports fused ``(H_q + H_k + H_v, K)`` weights with
  three independent LoRA adapters while preserving bitwise equality with three
  separate ``wan_lora_linear`` calls on ``y``, ``dA_i``, and ``dB_i``.
- ``wan_lora_ffn_up_gelu`` applies exact FP32 tanh-approximate GELU to the
  FP32 pre-activation before the single output cast.

Attribution: the fixed scale-placement and IEEE FP32 LoRA product design
follows ``rl_engine/backends/cuda/model_specific/minimax_h3/parallel_lora.py``
on ``test-h3``, paired with Wan Row 07 (#1364) and Row 08 (#1379).
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch

from rl_engine.backends.cuda.gemm import wan_token_linear as wtl
from rl_engine.backends.shared.triton.gemm import wan_token_linear as wtl_triton
from rl_engine.ops.autograd.backward_runtime import record_backward
from rl_engine.reference.gemm.wan_lora_linear import validate_wan_lora_linear

CONTRACT = "wan-lora-linear-v1"
_SQRT_2_OVER_PI = math.sqrt(2.0 / math.pi)
_GELU_COEFF = 0.044715


def _gelu_tanh_fp32(pre: torch.Tensor) -> torch.Tensor:
    p = pre.float()
    inner = _SQRT_2_OVER_PI * (p + _GELU_COEFF * p * p * p)
    return 0.5 * p * (1.0 + torch.tanh(inner))


def _gelu_tanh_bwd_fp32(pre: torch.Tensor, dy: torch.Tensor) -> torch.Tensor:
    p = pre.float()
    inner = _SQRT_2_OVER_PI * (p + _GELU_COEFF * p * p * p)
    th = torch.tanh(inner)
    sech2 = 1.0 - th * th
    d_inner = _SQRT_2_OVER_PI * (1.0 + 3.0 * _GELU_COEFF * p * p)
    return dy.float() * (0.5 * (1.0 + th) + 0.5 * p * sech2 * d_inner)


def _compute_lora_bwd_common(
    x_2d: torch.Tensor,
    w: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    z: torch.Tensor,
    bias: torch.Tensor | None,
    d_pre: torch.Tensor,
    scale: float,
    need_x: bool,
    need_w: bool,
    need_a: bool,
    need_b: bool,
    need_bias: bool,
    x_dtype: torch.dtype,
    x_shape: tuple[int, ...],
) -> tuple[
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
]:
    dz = scale * wtl_triton.triton_ieee_gemm(d_pre, b) if (need_x or need_a) else None
    d_b = (scale * wtl_triton.triton_ieee_gemm(d_pre, z, a_t=True)).to(b.dtype) if need_b else None
    d_a = wtl_triton.triton_ieee_gemm(dz, x_2d, a_t=True).to(a.dtype) if need_a else None

    d_x = None
    if need_x:
        if d_pre.dtype == torch.bfloat16:
            base_dx = wtl.gemm(d_pre, w, out_dtype=torch.float32)
        else:
            base_dx = wtl_triton.triton_ieee_gemm(d_pre, w)
        lora_dx = wtl_triton.triton_ieee_gemm(dz, a)
        d_x = (base_dx + lora_dx).to(x_dtype).view(x_shape)

    d_w = None
    if need_w:
        if d_pre.dtype == torch.bfloat16:
            d_w = wtl.gemm(d_pre, x_2d, out_dtype=w.dtype, a_t=True)
        else:
            d_w = wtl_triton.triton_ieee_gemm(d_pre, x_2d, out_dtype=w.dtype, a_t=True)

    d_bias = (
        wtl_triton.bias_grad_f32(d_pre, bias.dtype) if (need_bias and bias is not None) else None
    )
    return d_x, d_w, d_a, d_b, d_bias


class _WanLoraLinearFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, lora_a, lora_b, bias, scale, out_dtype):
        x_shape = tuple(x.shape)
        x_2d = x.detach().reshape(-1, x_shape[-1]).contiguous()
        w_c = weight.detach().contiguous()
        a_c = lora_a.detach().contiguous()
        b_c = lora_b.detach().contiguous()
        bias_c = bias.detach().contiguous() if bias is not None else None

        base_fp32 = wtl.gemm(x_2d, w_c, bias=bias_c, out_dtype=torch.float32, b_t=True)
        z = wtl_triton.triton_ieee_gemm(x_2d, a_c, b_t=True)
        delta = wtl_triton.triton_ieee_gemm(z, b_c, b_t=True)
        pre = base_fp32 + scale * delta
        y = pre.to(out_dtype).view(*x_shape[:-1], w_c.shape[0])

        ctx.save_for_backward(x_2d, w_c, a_c, b_c, z, bias_c if bias_c is not None else x_2d)
        ctx.has_bias = bias_c is not None
        ctx.scale = scale
        ctx.x_dtype = x.dtype
        ctx.x_shape = x_shape
        return y

    @staticmethod
    def backward(ctx, grad_y):
        x_2d, w_c, a_c, b_c, z, bias_saved = ctx.saved_tensors
        bias_c = bias_saved if ctx.has_bias else None
        dy_2d = grad_y.detach().reshape(-1, w_c.shape[0]).contiguous()
        need_x, need_w, need_a, need_b, need_bias = ctx.needs_input_grad[:5]
        d_x, d_w, d_a, d_b, d_bias = _compute_lora_bwd_common(
            x_2d,
            w_c,
            a_c,
            b_c,
            z,
            bias_c,
            dy_2d,
            ctx.scale,
            need_x,
            need_w,
            need_a,
            need_b,
            need_bias,
            ctx.x_dtype,
            ctx.x_shape,
        )
        record_backward(
            "wan_lora_linear",
            kernel_id=wtl.QUACK_KERNEL_ID if wtl.backend(x_2d.device) == "quack" else "triton_ieee",
            impl="wan_lora_ieee_bwd",
            family="cuda",
        )
        return d_x, d_w, d_a, d_b, d_bias, None, None


class _WanLoraQkvFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w_qkv, bias_qkv, splits, scales, a_q, b_q, a_k, b_k, a_v, b_v, out_dtype):
        x_shape = tuple(x.shape)
        x_2d = x.detach().reshape(-1, x_shape[-1]).contiguous()
        w_c = w_qkv.detach().contiguous()
        bias_c = bias_qkv.detach().contiguous() if bias_qkv is not None else None
        as_c = tuple(t.detach().contiguous() for t in (a_q, a_k, a_v))
        bs_c = tuple(t.detach().contiguous() for t in (b_q, b_k, b_v))

        base_fp32 = wtl.gemm(x_2d, w_c, bias=bias_c, out_dtype=torch.float32, b_t=True)
        h_q, h_k, h_v = splits
        base_slices = (
            base_fp32[:, :h_q],
            base_fp32[:, h_q : h_q + h_k],
            base_fp32[:, h_q + h_k : h_q + h_k + h_v],
        )
        zs = []
        outs = []
        for b_sl, a_i, b_i, s_i in zip(base_slices, as_c, bs_c, scales, strict=True):
            z_i = wtl_triton.triton_ieee_gemm(x_2d, a_i, b_t=True)
            delta_i = wtl_triton.triton_ieee_gemm(z_i, b_i, b_t=True)
            zs.append(z_i)
            outs.append(b_sl + s_i * delta_i)
        y = torch.cat(outs, dim=-1).to(out_dtype).view(*x_shape[:-1], h_q + h_k + h_v)

        ctx.save_for_backward(x_2d, w_c, bias_c if bias_c is not None else x_2d, *as_c, *bs_c, *zs)
        ctx.has_bias = bias_c is not None
        ctx.splits = splits
        ctx.scales = scales
        ctx.x_dtype = x.dtype
        ctx.x_shape = x_shape
        return y

    @staticmethod
    def backward(ctx, grad_y):
        saved = ctx.saved_tensors
        x_2d, w_c, bias_saved = saved[:3]
        bias_c = bias_saved if ctx.has_bias else None
        as_c = saved[3:6]
        bs_c = saved[6:9]
        zs = saved[9:12]
        h_q, h_k, h_v = ctx.splits
        total_n = h_q + h_k + h_v
        dy_2d = grad_y.detach().reshape(-1, total_n).contiguous()
        dy_slices = (
            dy_2d[:, :h_q].contiguous(),
            dy_2d[:, h_q : h_q + h_k].contiguous(),
            dy_2d[:, h_q + h_k : total_n].contiguous(),
        )
        need_x, need_w, need_bias = ctx.needs_input_grad[:3]
        need_as = ctx.needs_input_grad[5:11:2]
        need_bs = ctx.needs_input_grad[6:11:2]

        d_as = [None, None, None]
        d_bs = [None, None, None]
        lora_dx = None
        for idx, (dy_i, a_i, b_i, z_i, s_i, need_a_i, need_b_i) in enumerate(
            zip(dy_slices, as_c, bs_c, zs, ctx.scales, need_as, need_bs, strict=True)
        ):
            dz_i = s_i * wtl_triton.triton_ieee_gemm(dy_i, b_i) if (need_x or need_a_i) else None
            if need_b_i:
                d_bs[idx] = (s_i * wtl_triton.triton_ieee_gemm(dy_i, z_i, a_t=True)).to(b_i.dtype)
            if need_a_i:
                d_as[idx] = wtl_triton.triton_ieee_gemm(dz_i, x_2d, a_t=True).to(a_i.dtype)
            if need_x:
                dx_i = wtl_triton.triton_ieee_gemm(dz_i, a_i)
                lora_dx = dx_i if lora_dx is None else lora_dx + dx_i

        d_x = None
        if need_x:
            w_slices = (
                w_c[:h_q],
                w_c[h_q : h_q + h_k],
                w_c[h_q + h_k : total_n],
            )
            base_dx = None
            for dy_i, w_i in zip(dy_slices, w_slices, strict=True):
                if dy_i.dtype == torch.bfloat16:
                    dx_b = wtl.gemm(dy_i, w_i, out_dtype=torch.float32)
                else:
                    dx_b = wtl_triton.triton_ieee_gemm(dy_i, w_i)
                base_dx = dx_b if base_dx is None else base_dx + dx_b
            d_x = (base_dx + lora_dx).to(ctx.x_dtype).view(ctx.x_shape)

        d_w = None
        if need_w:
            if dy_2d.dtype == torch.bfloat16:
                d_w = wtl.gemm(dy_2d, x_2d, out_dtype=w_c.dtype, a_t=True)
            else:
                d_w = wtl_triton.triton_ieee_gemm(dy_2d, x_2d, out_dtype=w_c.dtype, a_t=True)

        d_bias = (
            wtl_triton.bias_grad_f32(dy_2d, bias_c.dtype)
            if (need_bias and bias_c is not None)
            else None
        )
        record_backward(
            "wan_lora_qkv_linear",
            kernel_id=wtl.QUACK_KERNEL_ID if wtl.backend(x_2d.device) == "quack" else "triton_ieee",
            impl="wan_lora_qkv_ieee_bwd",
            family="cuda",
        )
        return (
            d_x,
            d_w,
            d_bias,
            None,
            None,
            d_as[0],
            d_bs[0],
            d_as[1],
            d_bs[1],
            d_as[2],
            d_bs[2],
            None,
        )


class _WanLoraFFNUpGeluFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, lora_a, lora_b, bias, scale, out_dtype):
        x_shape = tuple(x.shape)
        x_2d = x.detach().reshape(-1, x_shape[-1]).contiguous()
        w_c = weight.detach().contiguous()
        a_c = lora_a.detach().contiguous()
        b_c = lora_b.detach().contiguous()
        bias_c = bias.detach().contiguous() if bias is not None else None

        base_fp32 = wtl.gemm(x_2d, w_c, bias=bias_c, out_dtype=torch.float32, b_t=True)
        z = wtl_triton.triton_ieee_gemm(x_2d, a_c, b_t=True)
        delta = wtl_triton.triton_ieee_gemm(z, b_c, b_t=True)
        pre = base_fp32 + scale * delta
        y = _gelu_tanh_fp32(pre).to(out_dtype).view(*x_shape[:-1], w_c.shape[0])

        ctx.save_for_backward(x_2d, w_c, a_c, b_c, z, pre, bias_c if bias_c is not None else x_2d)
        ctx.has_bias = bias_c is not None
        ctx.scale = scale
        ctx.x_dtype = x.dtype
        ctx.x_shape = x_shape
        return y

    @staticmethod
    def backward(ctx, grad_y):
        x_2d, w_c, a_c, b_c, z, pre, bias_saved = ctx.saved_tensors
        bias_c = bias_saved if ctx.has_bias else None
        dy_2d = grad_y.detach().reshape(-1, w_c.shape[0]).contiguous()
        d_pre = _gelu_tanh_bwd_fp32(pre, dy_2d)
        need_x, need_w, need_a, need_b, need_bias = ctx.needs_input_grad[:5]
        d_x, d_w, d_a, d_b, d_bias = _compute_lora_bwd_common(
            x_2d,
            w_c,
            a_c,
            b_c,
            z,
            bias_c,
            d_pre,
            ctx.scale,
            need_x,
            need_w,
            need_a,
            need_b,
            need_bias,
            ctx.x_dtype,
            ctx.x_shape,
        )
        record_backward(
            "wan_lora_ffn_up_gelu",
            kernel_id="triton_ieee",
            impl="wan_lora_ffn_up_gelu_fp32_pre_bwd",
            family="cuda",
        )
        return d_x, d_w, d_a, d_b, d_bias, None, None


def wan_lora_linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    lora_a: torch.Tensor,
    lora_b: torch.Tensor,
    scale: float | int,
    bias: torch.Tensor | None = None,
    *,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Compute unmerged LoRA linear in FP32 accumulation with one output cast."""
    _, _, _, _, resolved_out = validate_wan_lora_linear(
        x, weight, lora_a, lora_b, scale, bias, out_dtype=out_dtype
    )
    if not x.is_cuda:
        raise ValueError("wan_lora_linear requires CUDA tensors")
    return _WanLoraLinearFn.apply(x, weight, lora_a, lora_b, bias, float(scale), resolved_out)


def wan_lora_qkv_linear(
    x: torch.Tensor,
    weight_qkv: torch.Tensor,
    lora_as: Sequence[torch.Tensor],
    lora_bs: Sequence[torch.Tensor],
    scales: float | int | Sequence[float | int],
    bias_qkv: torch.Tensor | None = None,
    *,
    splits: tuple[int, int, int] | None = None,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Compute fused QKV base projection with three independent unmerged LoRA adapters."""
    if len(lora_as) != 3 or len(lora_bs) != 3:
        raise ValueError("wan_lora_qkv_linear expects exactly 3 (Q, K, V) LoRA factor pairs")
    scale_tuple = (
        (float(scales), float(scales), float(scales))
        if isinstance(scales, (int, float)) and not isinstance(scales, bool)
        else tuple(float(s) for s in scales)
    )
    if len(scale_tuple) != 3:
        raise ValueError(f"expected 3 scales or a scalar, got {scales!r}")
    if splits is None:
        splits = tuple(int(b.shape[0]) for b in lora_bs)
    if len(splits) != 3 or sum(splits) != int(weight_qkv.shape[0]):
        raise ValueError(
            f"splits {splits} must sum to weight_qkv rows ({int(weight_qkv.shape[0])})"
        )
    if not x.is_cuda:
        raise ValueError("wan_lora_qkv_linear requires CUDA tensors")
    h_q, h_k, h_v = splits
    w_slices = (weight_qkv[:h_q], weight_qkv[h_q : h_q + h_k], weight_qkv[h_q + h_k :])
    b_slices = (
        (bias_qkv[:h_q], bias_qkv[h_q : h_q + h_k], bias_qkv[h_q + h_k :])
        if bias_qkv is not None
        else (None, None, None)
    )
    resolved_out = torch.bfloat16 if out_dtype is None else out_dtype
    for w_i, a_i, b_i, s_i, bias_i in zip(
        w_slices, lora_as, lora_bs, scale_tuple, b_slices, strict=True
    ):
        validate_wan_lora_linear(x, w_i, a_i, b_i, s_i, bias_i, out_dtype=resolved_out)
    return _WanLoraQkvFn.apply(
        x,
        weight_qkv,
        bias_qkv,
        splits,
        scale_tuple,
        lora_as[0],
        lora_bs[0],
        lora_as[1],
        lora_bs[1],
        lora_as[2],
        lora_bs[2],
        resolved_out,
    )


def wan_lora_ffn_up_gelu(
    x: torch.Tensor,
    weight: torch.Tensor,
    lora_a: torch.Tensor,
    lora_b: torch.Tensor,
    scale: float | int,
    bias: torch.Tensor | None = None,
    *,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Compute unmerged LoRA linear + exact FP32 tanh-approximate GELU with one cast."""
    _, _, _, _, resolved_out = validate_wan_lora_linear(
        x, weight, lora_a, lora_b, scale, bias, out_dtype=out_dtype
    )
    if not x.is_cuda:
        raise ValueError("wan_lora_ffn_up_gelu requires CUDA tensors")
    return _WanLoraFFNUpGeluFn.apply(x, weight, lora_a, lora_b, bias, float(scale), resolved_out)


class WanLoraLinearOp:
    op_class = "reduction"
    contract = CONTRACT

    def __call__(self, x, weight, lora_a, lora_b, scale, bias=None, *, out_dtype=None):
        return wan_lora_linear(x, weight, lora_a, lora_b, scale, bias, out_dtype=out_dtype)


class WanLoraFFNUpGeluOp:
    op_class = "reduction"
    contract = CONTRACT

    def __call__(self, x, weight, lora_a, lora_b, scale, bias=None, *, out_dtype=None):
        return wan_lora_ffn_up_gelu(x, weight, lora_a, lora_b, scale, bias, out_dtype=out_dtype)


__all__ = [
    "CONTRACT",
    "WanLoraFFNUpGeluOp",
    "WanLoraLinearOp",
    "wan_lora_ffn_up_gelu",
    "wan_lora_linear",
    "wan_lora_qkv_linear",
]
