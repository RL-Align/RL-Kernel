# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Strict Wan 2.1/2.2 unmerged LoRA linear & fused QKV (RFC #1352 row 13).

Contract ``wan-lora-linear-v1``:
- ``y = round(x W^T + bias + scale * ((x A^T) B^T))`` with FP32 accumulation
  and a single cast to ``out_dtype`` (BF16 default, or FP32).
- ``scale`` is strictly applied **once** in FP32 after ``(x A^T) B^T`` (never
  folded into a BF16 factor on one side; differs from vLLM-Omni's load-time
  fold into ``B`` so rows 18/19 bind one explicit contract).
- Explicit rounding points (shared by rows 18/19):
  1. **LoRA factor rounding (Wan RFC §3, point 2):** when FP32 ``lora_a`` /
     ``lora_b`` are passed, they are rounded once to BF16 inside the operator
     and the rounded BF16 factors are used for both forward and backward, while
     ``d_a`` and ``d_b`` are returned unrounded in the caller's parameter dtype
     (FP32 when FP32 factors are passed, BF16 when BF16 factors are passed).
  2. **``gemm="fast"`` intermediate rounding (default):**
     - Forward: ``z_bf16 = round_bf16(x @ A_bf16^T)``, then
       ``delta_fp32 = z_bf16 @ B_bf16^T`` via Row 07's ``wan_token_linear.gemm``.
     - Backward (BF16 ``d_pre``): ``dz_fp32 = scale * (d_pre @ B_bf16)``,
       ``d_b = scale * (d_pre^T @ z_bf16)``,
       ``dz_bf16 = round_bf16(dz_fp32)``, then
       ``d_a = dz_bf16^T @ x`` and ``lora_dx = dz_bf16 @ A_bf16`` via Row 07's
       ``wan_token_linear.gemm`` (accumulating ``base_dx + lora_dx`` in FP32).
     - ``gemm="ieee"`` skips the ``z`` and ``dz`` BF16 intermediate rounds and
       uses strict IEEE FP32 ``triton_ieee_gemm`` for all LoRA products (still
       using the rounded ``A_bf16`` / ``B_bf16`` factors so FP32 and BF16
       factor inputs produce bitwise-identical outputs).
- For ``wan_lora_ffn_up_gelu``, the LoRA term is added to the FP32 base
  projection **before** Row 08's exact ``_gelu_tanh_f32`` and cast once to
  ``out_dtype``, so zero ``B`` is bitwise identical to ``wan_ffn_up_gelu``;
  backward reuses Row 08's ``gelu_tanh_backward`` directly.
- Base GEMM + optional bias uses Row 07's ``wan_token_linear.gemm`` (``quack``
  on SM90/SM100 or fixed-order Triton).
- Frozen base weights skip ``dW`` and ``db`` computation in backward.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch

from rl_engine.backends.cuda.gemm import wan_token_linear as wtl
from rl_engine.backends.shared.triton.gemm import wan_ffn_up_gelu as wffn_triton
from rl_engine.backends.shared.triton.gemm import wan_lora_epilogue as epilogue
from rl_engine.backends.shared.triton.gemm import wan_token_linear as wtl_triton
from rl_engine.ops.autograd.backward_runtime import record_backward
from rl_engine.reference.gemm.wan_lora_linear import validate_wan_lora_linear

CONTRACT = "wan-lora-linear-v1"
GEMM_MODES = ("fast", "ieee")


def _check_gemm(gemm: str) -> None:
    if gemm not in GEMM_MODES:
        raise ValueError(f"unknown LoRA gemm mode {gemm!r}; expected one of {GEMM_MODES}")


def _round_factor_bf16(factor: torch.Tensor) -> torch.Tensor:
    return factor.detach().to(torch.bfloat16).contiguous()


def _lora_delta_fwd(
    x_2d: torch.Tensor,
    a_bf16: torch.Tensor,
    b_bf16: torch.Tensor,
    gemm: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute ``(z, delta_fp32)`` from BF16-rounded LoRA factors."""
    if gemm == "fast":
        z_bf16 = wtl.gemm(x_2d, a_bf16, out_dtype=torch.bfloat16, b_t=True)
        delta_fp32 = wtl.gemm(z_bf16, b_bf16, out_dtype=torch.float32, b_t=True)
        return z_bf16, delta_fp32
    z_fp32 = wtl_triton.triton_ieee_gemm(x_2d, a_bf16, out_dtype=torch.float32, b_t=True)
    delta_fp32 = wtl_triton.triton_ieee_gemm(z_fp32, b_bf16, out_dtype=torch.float32, b_t=True)
    return z_fp32, delta_fp32


def _lora_factor_and_dx_bwd(
    x_2d: torch.Tensor,
    a_bf16: torch.Tensor,
    b_bf16: torch.Tensor,
    z: torch.Tensor,
    d_pre: torch.Tensor,
    scale: float,
    gemm: str,
    need_x: bool,
    need_a: bool,
    need_b: bool,
    a_dtype: torch.dtype,
    b_dtype: torch.dtype,
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    use_fast = gemm == "fast" and d_pre.dtype == torch.bfloat16 and z.dtype == torch.bfloat16
    if use_fast:
        dz_fp32 = (
            scale * wtl.gemm(d_pre, b_bf16, out_dtype=torch.float32) if (need_x or need_a) else None
        )
        d_b = (
            (scale * wtl.gemm(d_pre, z, out_dtype=torch.float32, a_t=True)).to(b_dtype)
            if need_b
            else None
        )
        dz_bf16 = dz_fp32.to(torch.bfloat16) if dz_fp32 is not None else None
        d_a = (
            wtl.gemm(dz_bf16, x_2d, out_dtype=torch.float32, a_t=True).to(a_dtype)
            if need_a
            else None
        )
        lora_dx = wtl.gemm(dz_bf16, a_bf16, out_dtype=torch.float32) if need_x else None
        return lora_dx, d_a, d_b

    dz_fp32 = (
        scale * wtl_triton.triton_ieee_gemm(d_pre, b_bf16, out_dtype=torch.float32)
        if (need_x or need_a)
        else None
    )
    d_b = (scale * wtl_triton.triton_ieee_gemm(d_pre, z, a_t=True)).to(b_dtype) if need_b else None
    d_a = wtl_triton.triton_ieee_gemm(dz_fp32, x_2d, a_t=True).to(a_dtype) if need_a else None
    lora_dx = wtl_triton.triton_ieee_gemm(dz_fp32, a_bf16) if need_x else None
    return lora_dx, d_a, d_b


def _compute_lora_bwd_common(
    x_2d: torch.Tensor,
    w: torch.Tensor,
    a_bf16: torch.Tensor,
    b_bf16: torch.Tensor,
    z: torch.Tensor,
    bias: torch.Tensor | None,
    d_pre: torch.Tensor,
    scale: float,
    gemm: str,
    need_x: bool,
    need_w: bool,
    need_a: bool,
    need_b: bool,
    need_bias: bool,
    a_dtype: torch.dtype,
    b_dtype: torch.dtype,
    x_dtype: torch.dtype,
    x_shape: tuple[int, ...],
) -> tuple[
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
]:
    lora_dx, d_a, d_b = _lora_factor_and_dx_bwd(
        x_2d,
        a_bf16,
        b_bf16,
        z,
        d_pre,
        scale,
        gemm,
        need_x,
        need_a,
        need_b,
        a_dtype,
        b_dtype,
    )

    d_x = None
    if need_x:
        if d_pre.dtype == torch.bfloat16:
            base_dx = wtl.gemm(d_pre, w, out_dtype=torch.float32)
        else:
            base_dx = wtl_triton.triton_ieee_gemm(d_pre, w)
        d_x = (base_dx + lora_dx).to(x_dtype).view(x_shape)

    d_w = None
    if need_w:
        if d_pre.dtype == torch.bfloat16:
            d_w = wtl.gemm(d_pre, x_2d, out_dtype=w.dtype, a_t=True)
        else:
            d_w = wtl_triton.triton_ieee_gemm(d_pre, x_2d, out_dtype=w.dtype, a_t=True)

    d_bias = (
        wtl_triton.triton_dbias(d_pre, out_dtype=bias.dtype)
        if (need_bias and bias is not None)
        else None
    )
    return d_x, d_w, d_a, d_b, d_bias


class _WanLoraLinearFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, lora_a, lora_b, bias, scale, out_dtype, gemm):
        x_shape = tuple(x.shape)
        x_2d = x.detach().reshape(-1, x_shape[-1]).contiguous()
        w_c = weight.detach().contiguous()
        a_bf16 = _round_factor_bf16(lora_a)
        b_bf16 = _round_factor_bf16(lora_b)
        bias_c = bias.detach().contiguous() if bias is not None else None

        base_fp32 = wtl.gemm(x_2d, w_c, bias=bias_c, out_dtype=torch.float32, b_t=True)
        z, delta_fp32 = _lora_delta_fwd(x_2d, a_bf16, b_bf16, gemm)
        y_2d, _ = epilogue.fused_add_scale_gelu(
            base_fp32, delta_fp32, scale, out_dtype=out_dtype, apply_gelu=False, emit_pre=False
        )
        y = y_2d.view(*x_shape[:-1], w_c.shape[0])

        ctx.save_for_backward(x_2d, w_c, a_bf16, b_bf16, z, bias_c if bias_c is not None else x_2d)
        ctx.has_bias = bias_c is not None
        ctx.scale = scale
        ctx.gemm = gemm
        ctx.a_dtype = lora_a.dtype
        ctx.b_dtype = lora_b.dtype
        ctx.x_dtype = x.dtype
        ctx.x_shape = x_shape
        return y

    @staticmethod
    def backward(ctx, grad_y):
        x_2d, w_c, a_bf16, b_bf16, z, bias_saved = ctx.saved_tensors
        bias_c = bias_saved if ctx.has_bias else None
        dy_2d = grad_y.detach().reshape(-1, w_c.shape[0]).contiguous()
        need_x, need_w, need_a, need_b, need_bias = ctx.needs_input_grad[:5]
        d_x, d_w, d_a, d_b, d_bias = _compute_lora_bwd_common(
            x_2d,
            w_c,
            a_bf16,
            b_bf16,
            z,
            bias_c,
            dy_2d,
            ctx.scale,
            ctx.gemm,
            need_x,
            need_w,
            need_a,
            need_b,
            need_bias,
            ctx.a_dtype,
            ctx.b_dtype,
            ctx.x_dtype,
            ctx.x_shape,
        )
        record_backward(
            "wan_lora_linear",
            kernel_id=wtl.QUACK_KERNEL_ID if wtl.backend(x_2d.device) == "quack" else "triton_ieee",
            impl=f"wan_lora_{ctx.gemm}_bwd",
            family="cuda",
        )
        return d_x, d_w, d_a, d_b, d_bias, None, None, None


class _WanLoraQkvFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx, x, w_qkv, bias_qkv, splits, scales, a_q, b_q, a_k, b_k, a_v, b_v, out_dtype, gemm
    ):
        x_shape = tuple(x.shape)
        x_2d = x.detach().reshape(-1, x_shape[-1]).contiguous()
        w_c = w_qkv.detach().contiguous()
        bias_c = bias_qkv.detach().contiguous() if bias_qkv is not None else None
        a_raw = (a_q, a_k, a_v)
        b_raw = (b_q, b_k, b_v)
        as_bf16 = tuple(_round_factor_bf16(t) for t in a_raw)
        bs_bf16 = tuple(_round_factor_bf16(t) for t in b_raw)

        base_fp32 = wtl.gemm(x_2d, w_c, bias=bias_c, out_dtype=torch.float32, b_t=True)
        h_q, h_k, h_v = splits
        base_slices = (
            base_fp32[:, :h_q],
            base_fp32[:, h_q : h_q + h_k],
            base_fp32[:, h_q + h_k : h_q + h_k + h_v],
        )
        zs = []
        outs = []
        for b_sl, a_i, b_i, s_i in zip(base_slices, as_bf16, bs_bf16, scales, strict=True):
            z_i, delta_i = _lora_delta_fwd(x_2d, a_i, b_i, gemm)
            out_i, _ = epilogue.fused_add_scale_gelu(
                b_sl, delta_i, s_i, out_dtype=out_dtype, apply_gelu=False, emit_pre=False
            )
            zs.append(z_i)
            outs.append(out_i)
        y = torch.cat(outs, dim=-1).view(*x_shape[:-1], h_q + h_k + h_v)

        ctx.save_for_backward(
            x_2d, w_c, bias_c if bias_c is not None else x_2d, *as_bf16, *bs_bf16, *zs
        )
        ctx.has_bias = bias_c is not None
        ctx.splits = splits
        ctx.scales = scales
        ctx.gemm = gemm
        ctx.a_dtypes = tuple(t.dtype for t in a_raw)
        ctx.b_dtypes = tuple(t.dtype for t in b_raw)
        ctx.x_dtype = x.dtype
        ctx.x_shape = x_shape
        return y

    @staticmethod
    def backward(ctx, grad_y):
        saved = ctx.saved_tensors
        x_2d, w_c, bias_saved = saved[:3]
        bias_c = bias_saved if ctx.has_bias else None
        as_bf16 = saved[3:6]
        bs_bf16 = saved[6:9]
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
        for idx, (dy_i, a_i, b_i, z_i, s_i, need_a_i, need_b_i, adt, bdt) in enumerate(
            zip(
                dy_slices,
                as_bf16,
                bs_bf16,
                zs,
                ctx.scales,
                need_as,
                need_bs,
                ctx.a_dtypes,
                ctx.b_dtypes,
                strict=True,
            )
        ):
            dx_i, d_as[idx], d_bs[idx] = _lora_factor_and_dx_bwd(
                x_2d, a_i, b_i, z_i, dy_i, s_i, ctx.gemm, need_x, need_a_i, need_b_i, adt, bdt
            )
            if need_x:
                lora_dx = dx_i if lora_dx is None else lora_dx + dx_i

        d_x = None
        if need_x:
            w_slices = (w_c[:h_q], w_c[h_q : h_q + h_k], w_c[h_q + h_k : total_n])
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
            wtl_triton.triton_dbias(dy_2d, out_dtype=bias_c.dtype)
            if (need_bias and bias_c is not None)
            else None
        )
        record_backward(
            "wan_lora_qkv_linear",
            kernel_id=wtl.QUACK_KERNEL_ID if wtl.backend(x_2d.device) == "quack" else "triton_ieee",
            impl=f"wan_lora_qkv_{ctx.gemm}_bwd",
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
            None,
        )


class _WanLoraFFNUpGeluFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, lora_a, lora_b, bias, scale, out_dtype, gemm):
        x_shape = tuple(x.shape)
        x_2d = x.detach().reshape(-1, x_shape[-1]).contiguous()
        w_c = weight.detach().contiguous()
        a_bf16 = _round_factor_bf16(lora_a)
        b_bf16 = _round_factor_bf16(lora_b)
        bias_c = bias.detach().contiguous() if bias is not None else None
        need_pre = any(ctx.needs_input_grad[:5])

        base_fp32 = wtl.gemm(x_2d, w_c, bias=bias_c, out_dtype=torch.float32, b_t=True)
        z, delta_fp32 = _lora_delta_fwd(x_2d, a_bf16, b_bf16, gemm)
        y_2d, pre = epilogue.fused_add_scale_gelu(
            base_fp32, delta_fp32, scale, out_dtype=out_dtype, apply_gelu=True, emit_pre=need_pre
        )
        y = y_2d.view(*x_shape[:-1], w_c.shape[0])

        ctx.save_for_backward(
            x_2d,
            w_c,
            a_bf16,
            b_bf16,
            z,
            pre if pre is not None else x_2d,
            bias_c if bias_c is not None else x_2d,
        )
        ctx.has_bias = bias_c is not None
        ctx.scale = scale
        ctx.gemm = gemm
        ctx.a_dtype = lora_a.dtype
        ctx.b_dtype = lora_b.dtype
        ctx.x_dtype = x.dtype
        ctx.x_shape = x_shape
        return y

    @staticmethod
    def backward(ctx, grad_y):
        x_2d, w_c, a_bf16, b_bf16, z, pre, bias_saved = ctx.saved_tensors
        bias_c = bias_saved if ctx.has_bias else None
        dy_2d = grad_y.detach().reshape(-1, w_c.shape[0]).contiguous()
        # In fast mode, cast d_pre to BF16 once so dX/dW hit SM90 quack Tensor Cores
        # (matching wan_ffn_up_gelu's BF16 backward). In ieee mode, stay strictly FP32.
        dpre_dtype = (
            torch.bfloat16
            if (ctx.gemm == "fast" and dy_2d.dtype == torch.bfloat16)
            else torch.float32
        )
        # Reuse Row 08's exact tanh-GELU backward kernel.
        d_pre = wffn_triton.gelu_tanh_backward(dy_2d, pre, out_dtype=dpre_dtype)
        need_x, need_w, need_a, need_b, need_bias = ctx.needs_input_grad[:5]
        d_x, d_w, d_a, d_b, d_bias = _compute_lora_bwd_common(
            x_2d,
            w_c,
            a_bf16,
            b_bf16,
            z,
            bias_c,
            d_pre,
            ctx.scale,
            ctx.gemm,
            need_x,
            need_w,
            need_a,
            need_b,
            need_bias,
            ctx.a_dtype,
            ctx.b_dtype,
            ctx.x_dtype,
            ctx.x_shape,
        )
        record_backward(
            "wan_lora_ffn_up_gelu",
            kernel_id=(
                wtl.QUACK_KERNEL_ID
                if (ctx.gemm == "fast" and wtl.backend(x_2d.device) == "quack")
                else "triton_ieee"
            ),
            impl=f"wan_lora_ffn_up_gelu_{ctx.gemm}_bwd",
            family="cuda",
        )
        return d_x, d_w, d_a, d_b, d_bias, None, None, None


def wan_lora_linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    lora_a: torch.Tensor,
    lora_b: torch.Tensor,
    scale: float | int,
    bias: torch.Tensor | None = None,
    *,
    out_dtype: torch.dtype | None = None,
    gemm: str = "fast",
) -> torch.Tensor:
    """Compute unmerged LoRA linear in FP32 accumulation with one output cast."""
    _check_gemm(gemm)
    _, _, _, _, resolved_out = validate_wan_lora_linear(
        x, weight, lora_a, lora_b, scale, bias, out_dtype=out_dtype
    )
    if not x.is_cuda:
        raise ValueError("wan_lora_linear requires CUDA tensors")
    return _WanLoraLinearFn.apply(x, weight, lora_a, lora_b, bias, float(scale), resolved_out, gemm)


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
    gemm: str = "fast",
) -> torch.Tensor:
    """Compute fused QKV base projection with three independent unmerged LoRA adapters."""
    _check_gemm(gemm)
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
        gemm,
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
    gemm: str = "fast",
) -> torch.Tensor:
    """Compute unmerged LoRA linear + Row 08 exact FP32 tanh-GELU with one cast."""
    _check_gemm(gemm)
    _, _, _, _, resolved_out = validate_wan_lora_linear(
        x, weight, lora_a, lora_b, scale, bias, out_dtype=out_dtype
    )
    if not x.is_cuda:
        raise ValueError("wan_lora_ffn_up_gelu requires CUDA tensors")
    return _WanLoraFFNUpGeluFn.apply(
        x, weight, lora_a, lora_b, bias, float(scale), resolved_out, gemm
    )


class WanLoraLinearOp:
    op_class = "reduction"
    contract = CONTRACT

    def __call__(self, x, weight, lora_a, lora_b, scale, bias=None, *, out_dtype=None, gemm="fast"):
        return wan_lora_linear(
            x, weight, lora_a, lora_b, scale, bias, out_dtype=out_dtype, gemm=gemm
        )


class WanLoraFFNUpGeluOp:
    op_class = "reduction"
    contract = CONTRACT

    def __call__(self, x, weight, lora_a, lora_b, scale, bias=None, *, out_dtype=None, gemm="fast"):
        return wan_lora_ffn_up_gelu(
            x, weight, lora_a, lora_b, scale, bias, out_dtype=out_dtype, gemm=gemm
        )


__all__ = [
    "CONTRACT",
    "GEMM_MODES",
    "WanLoraFFNUpGeluOp",
    "WanLoraLinearOp",
    "wan_lora_ffn_up_gelu",
    "wan_lora_linear",
    "wan_lora_qkv_linear",
]
