# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Strict Wan 2.1/2.2 unmerged LoRA linear & fused QKV (RFC #1352 row 13).

Contract ``wan-lora-linear-v1``:
- **Summation order (single cast to ``out_dtype``, BF16 default or FP32):**
  - ``gemm="fast"`` linear and fused QKV:
    ``y = round((x W^T + scale * ((x A^T) B^T)) + bias)`` in FP32. Both
    ``quack.gemm_interface.gemm_add`` and the misaligned / forced-Triton
    fallback (``_projection_fallback`` and the unaligned fused-QKV branch)
    accumulate ``delta`` before adding ``bias`` so dispatch choice never
    changes rounding.
  - ``wan_lora_ffn_up_gelu`` and ``gemm="ieee"`` paths:
    ``(x W^T + bias) + delta`` in FP32 (matching
    ``quack.gemm_interface.gemm_add_inplace`` and its fallback, before Row 08's
    exact ``_gelu_tanh_f32`` for FFN up), cast once to ``out_dtype``.
- ``scale`` is strictly applied **once** in FP32 after ``(x A^T) B^T`` (never
  folded into a BF16 factor on one side; differs from vLLM-Omni's load-time
  fold into ``B`` so rows 18/19 bind one explicit contract).
- Explicit BF16 rounding points (shared by rows 18/19):
  1. **LoRA factor rounding (Wan RFC §3, point 2):** FP32 LoRA factors
     ``A`` / ``B`` are rounded once to BF16 before forward and backward;
     the rounded BF16 factors are used for both forward and backward, while
     ``d_a`` and ``d_b`` are returned unrounded in the caller's parameter dtype
     (FP32 when FP32 factors are passed, BF16 when BF16 factors are passed).
  2. **``gemm="fast"`` intermediate rounding (default):**
     - Forward: ``x @ A_bf16^T`` is rounded once to BF16 (``z_bf16``) before
       multiplying by ``B_bf16^T``, producing
       ``delta_fp32 = scale * (z_bf16 @ B_bf16^T)`` in FP32 via Row 07's
       ``wan_token_linear.gemm`` / ``quack`` epilogue ``alpha=scale``. On
       SM90/SM100 ``quack`` TMA-aligned shapes, ``quack.gemm_interface.gemm_add``
       fuses ``(x W^T + delta_fp32) + bias`` in FP32 with a single cast to
       ``out_dtype`` (eliminating the ``(M, N)`` FP32 ``base_fp32`` buffer).
     - Backward (BF16 ``d_pre``): ``dz_fp32 = scale * (d_pre @ B_bf16)``,
       ``d_b = scale * (d_pre^T @ z_bf16)``,
       ``dz_bf16 = round_bf16(dz_fp32)``, then
       ``d_a = dz_bf16^T @ x`` and ``lora_dx = dz_bf16 @ A_bf16`` via Row 07's
       ``wan_token_linear.gemm``. ``d_x = round(d_pre @ W + lora_dx)`` fuses
       via ``quack.gemm_interface.gemm_add`` when TMA-aligned (eliminating both
       the ``base_dx`` and ``base_dx + lora_dx`` FP32 temporaries).
     - ``gemm="ieee"`` skips the ``z`` and ``dz`` BF16 intermediate rounds and
       uses strict IEEE FP32 ``triton_ieee_gemm`` for all LoRA products (still
       using the rounded ``A_bf16`` / ``B_bf16`` factors so FP32 and BF16
       factor inputs produce bitwise-identical outputs).
- For ``wan_lora_ffn_up_gelu``, zero ``B`` is bitwise identical to
  ``wan_ffn_up_gelu``; backward reuses Row 08's ``gelu_tanh_backward`` directly.
- Base GEMM + optional bias uses Row 07's ``wan_token_linear.gemm`` (``quack``
  on SM90/SM100 or fixed-order Triton).
- Frozen base weights skip ``dW`` and ``db`` computation in backward.
- Backward provenance records every actual GPU kernel dispatch executed
  (``quack.gemm_interface.gemm``, ``quack.gemm_interface.gemm_add``, Triton
  BF16 fallback, Triton IEEE, ``triton_dbias``, and ``gelu_tanh_backward``)
  rather than inferring a single kernel from the device backend.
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
QUACK_GEMM_ADD_KERNEL_ID = "quack.gemm_interface.gemm_add"
QUACK_GEMM_ADD_INPLACE_KERNEL_ID = "quack.gemm_interface.gemm_add_inplace"
_QUACK_KERNEL_PREFIX = "quack.gemm_interface."


def _check_gemm(gemm: str) -> None:
    if gemm not in GEMM_MODES:
        raise ValueError(f"unknown LoRA gemm mode {gemm!r}; expected one of {GEMM_MODES}")


def _round_factor_bf16(factor: torch.Tensor) -> torch.Tensor:
    return factor.detach().to(torch.bfloat16).contiguous()


def _quack_gemm_add():
    try:
        from quack.gemm_interface import gemm_add
    except ImportError:
        return None
    return gemm_add


def _quack_gemm_add_inplace():
    try:
        from quack.gemm_interface import gemm_add_inplace
    except ImportError:
        return None
    return gemm_add_inplace


def _quack_c_ok(c: torch.Tensor, a2: torch.Tensor, b2: torch.Tensor) -> bool:
    return (
        c.dtype == torch.float32
        and c.ndim == 2
        and c.is_cuda
        and c.device == a2.device
        and c.shape == (a2.shape[0], b2.shape[1])
        and c.is_contiguous()
        and c.data_ptr() % 16 == 0
    )


def _quack_out_ok(b2: torch.Tensor, out_dtype: torch.dtype) -> bool:
    """``quack`` requires the output row stride (N) to be 16-byte aligned."""
    elem_align = 16 // out_dtype.itemsize
    return int(b2.shape[1]) % elem_align == 0


def _quack_applies_lora(
    a2: torch.Tensor,
    b2: torch.Tensor,
    bias: torch.Tensor | None,
    out_dtype: torch.dtype,
) -> bool:
    return wtl._quack_applies(a2, b2, bias, out_dtype) and _quack_out_ok(b2, out_dtype)


def _dispatch_gemm_bf16(
    a: torch.Tensor,
    b: torch.Tensor,
    *,
    bias: torch.Tensor | None = None,
    out_dtype: torch.dtype | None = None,
    a_t: bool = False,
    b_t: bool = False,
    alpha: float = 1.0,
    dispatches: list[str] | None = None,
) -> torch.Tensor:
    """Dispatch BF16 GEMM (optionally fused with FP32 ``alpha``) and record actual kernel."""
    resolved_out = torch.bfloat16 if out_dtype is None else out_dtype
    a2 = a.t() if a_t else a
    b2 = b.t() if b_t else b
    non_empty = a2.shape[0] > 0 and a2.shape[1] > 0 and b2.shape[1] > 0
    use_quack = _quack_applies_lora(a2, b2, bias, resolved_out)
    if dispatches is not None and non_empty:
        dispatches.append(wtl.QUACK_KERNEL_ID if use_quack else wtl_triton.TRITON_GEMM_KERNEL_ID)
    if use_quack:
        with torch.cuda.device(a2.device):
            return wtl._quack_gemm()(
                a2,
                b2,
                bias=bias,
                alpha=float(alpha),
                out_dtype=resolved_out,
                tuned=False,
                split_k=1,
            )
    out = wtl_triton.triton_gemm(
        a2,
        b2,
        bias=bias,
        out_dtype=torch.float32 if alpha != 1.0 else resolved_out,
    )
    if alpha != 1.0:
        out.mul_(float(alpha))
    return out if out.dtype == resolved_out else out.to(resolved_out)


def _projection_fallback(
    x: torch.Tensor,
    weight: torch.Tensor,
    delta: torch.Tensor,
    bias: torch.Tensor | None,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    """Match ``gemm_add``'s FP32 epilogue for a misaligned view or a forced Triton backend."""
    base = _dispatch_gemm_bf16(x, weight, out_dtype=torch.float32, b_t=True)
    base.add_(delta)
    if bias is not None:
        base.add_(bias)
    return base.to(out_dtype)


def _dispatch_gemm_add_bf16(
    a: torch.Tensor,
    b: torch.Tensor,
    c_fp32: torch.Tensor,
    *,
    bias: torch.Tensor | None = None,
    out_dtype: torch.dtype = torch.bfloat16,
    a_t: bool = False,
    b_t: bool = False,
    dispatches: list[str] | None = None,
) -> torch.Tensor:
    """Compute ``round((A @ B + c_fp32) + bias)`` fusing epilogue add via ``quack.gemm_add``."""
    a2 = a.t() if a_t else a
    b2 = b.t() if b_t else b
    non_empty = a2.shape[0] > 0 and a2.shape[1] > 0 and b2.shape[1] > 0
    qadd = _quack_gemm_add()
    if (
        qadd is not None
        and _quack_applies_lora(a2, b2, bias, out_dtype)
        and _quack_c_ok(c_fp32, a2, b2)
    ):
        if dispatches is not None and non_empty:
            dispatches.append(QUACK_GEMM_ADD_KERNEL_ID)
        with torch.cuda.device(a2.device):
            return qadd(
                a2,
                b2,
                c_fp32,
                bias=bias,
                alpha=1.0,
                beta=1.0,
                out_dtype=out_dtype,
                tuned=False,
                split_k=1,
            )
    base_fp32 = _dispatch_gemm_bf16(
        a, b, out_dtype=torch.float32, a_t=a_t, b_t=b_t, dispatches=dispatches
    )
    base_fp32.add_(c_fp32)
    if bias is not None:
        base_fp32.add_(bias)
    return base_fp32 if out_dtype == torch.float32 else base_fp32.to(out_dtype)


def _dispatch_gemm_ieee(
    a: torch.Tensor,
    b: torch.Tensor,
    *,
    out_dtype: torch.dtype = torch.float32,
    a_t: bool = False,
    b_t: bool = False,
    dispatches: list[str] | None = None,
) -> torch.Tensor:
    """Dispatch strict IEEE FP32 Triton GEMM and record actual kernel."""
    a2 = a.t() if a_t else a
    b2 = b.t() if b_t else b
    if dispatches is not None and a2.shape[0] > 0 and a2.shape[1] > 0 and b2.shape[1] > 0:
        dispatches.append(wtl_triton.TRITON_IEEE_KERNEL_ID)
    return wtl_triton.triton_ieee_gemm(a, b, out_dtype=out_dtype, a_t=a_t, b_t=b_t)


def _record_lora_bwd(kind: str, impl: str, dispatches: list[str]) -> None:
    if dispatches:
        kid = "+".join(dispatches)
        family = "cuda" if all(k.startswith(_QUACK_KERNEL_PREFIX) for k in dispatches) else "triton"
    else:
        kid = "noop"
        family = "noop"
    record_backward(kind, kernel_id=kid, impl=impl, family=family)


def _lora_delta_fwd(
    x_2d: torch.Tensor,
    a_bf16: torch.Tensor,
    b_bf16: torch.Tensor,
    gemm: str,
    *,
    scale: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute ``(z, delta_fp32)`` from BF16-rounded LoRA factors (scaled when ``scale != 1``)."""
    if gemm == "fast":
        z_bf16 = _dispatch_gemm_bf16(x_2d, a_bf16, out_dtype=torch.bfloat16, b_t=True)
        delta_fp32 = _dispatch_gemm_bf16(
            z_bf16, b_bf16, out_dtype=torch.float32, b_t=True, alpha=scale
        )
        return z_bf16, delta_fp32
    z_fp32 = wtl_triton.triton_ieee_gemm(x_2d, a_bf16, out_dtype=torch.float32, b_t=True)
    delta_fp32 = wtl_triton.triton_ieee_gemm(z_fp32, b_bf16, out_dtype=torch.float32, b_t=True)
    if scale != 1.0:
        delta_fp32.mul_(scale)
    return z_fp32, delta_fp32


def _lora_linear_fwd_fused(
    x_2d: torch.Tensor,
    w_c: torch.Tensor,
    bias_c: torch.Tensor | None,
    a_bf16: torch.Tensor,
    b_bf16: torch.Tensor,
    scale: float,
    out_dtype: torch.dtype,
    gemm: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute ``(z, y_2d)`` avoiding the ``(M, N)`` FP32 ``base_fp32`` buffer when fast."""
    if gemm == "fast":
        z, delta_scaled_fp32 = _lora_delta_fwd(x_2d, a_bf16, b_bf16, gemm, scale=scale)
        qadd = _quack_gemm_add()
        w_t = w_c.t()
        if (
            qadd is not None
            and _quack_applies_lora(x_2d, w_t, bias_c, out_dtype)
            and _quack_c_ok(delta_scaled_fp32, x_2d, w_t)
        ):
            with torch.cuda.device(x_2d.device):
                y_2d = qadd(
                    x_2d,
                    w_t,
                    delta_scaled_fp32,
                    bias=bias_c,
                    alpha=1.0,
                    beta=1.0,
                    out_dtype=out_dtype,
                    tuned=False,
                    split_k=1,
                )
            return z, y_2d
        return z, _projection_fallback(x_2d, w_c, delta_scaled_fp32, bias_c, out_dtype)
    base_fp32 = _dispatch_gemm_bf16(x_2d, w_c, bias=bias_c, out_dtype=torch.float32, b_t=True)
    z, delta_fp32 = _lora_delta_fwd(x_2d, a_bf16, b_bf16, gemm, scale=1.0)
    y_2d, _ = epilogue.fused_add_scale_gelu(
        base_fp32, delta_fp32, scale, out_dtype=out_dtype, apply_gelu=False, emit_pre=False
    )
    return z, y_2d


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
    dispatches: list[str],
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    use_fast = gemm == "fast" and d_pre.dtype == torch.bfloat16 and z.dtype == torch.bfloat16
    if use_fast:
        dz_fp32 = (
            _dispatch_gemm_bf16(
                d_pre, b_bf16, out_dtype=torch.float32, alpha=scale, dispatches=dispatches
            )
            if (need_x or need_a)
            else None
        )
        if need_b:
            db_fp32 = _dispatch_gemm_bf16(
                d_pre, z, out_dtype=torch.float32, a_t=True, alpha=scale, dispatches=dispatches
            )
            d_b = db_fp32 if b_dtype == torch.float32 else db_fp32.to(b_dtype)
        else:
            d_b = None
        dz_bf16 = dz_fp32.to(torch.bfloat16) if dz_fp32 is not None else None
        del dz_fp32
        if need_a:
            da_fp32 = _dispatch_gemm_bf16(
                dz_bf16, x_2d, out_dtype=torch.float32, a_t=True, dispatches=dispatches
            )
            d_a = da_fp32 if a_dtype == torch.float32 else da_fp32.to(a_dtype)
        else:
            d_a = None
        lora_dx = (
            _dispatch_gemm_bf16(dz_bf16, a_bf16, out_dtype=torch.float32, dispatches=dispatches)
            if need_x
            else None
        )
        return lora_dx, d_a, d_b

    dz_fp32 = (
        _dispatch_gemm_ieee(d_pre, b_bf16, out_dtype=torch.float32, dispatches=dispatches).mul_(
            scale
        )
        if (need_x or need_a)
        else None
    )
    if need_b:
        db_fp32 = _dispatch_gemm_ieee(d_pre, z, a_t=True, dispatches=dispatches).mul_(scale)
        d_b = db_fp32 if b_dtype == torch.float32 else db_fp32.to(b_dtype)
    else:
        d_b = None
    if need_a:
        da_fp32 = _dispatch_gemm_ieee(dz_fp32, x_2d, a_t=True, dispatches=dispatches)
        d_a = da_fp32 if a_dtype == torch.float32 else da_fp32.to(a_dtype)
    else:
        d_a = None
    lora_dx = _dispatch_gemm_ieee(dz_fp32, a_bf16, dispatches=dispatches) if need_x else None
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
    dispatches: list[str],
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
        dispatches,
    )

    d_x = None
    if need_x:
        if d_pre.dtype == torch.bfloat16:
            d_x = _dispatch_gemm_add_bf16(
                d_pre, w, lora_dx, out_dtype=x_dtype, dispatches=dispatches
            ).view(x_shape)
        else:
            base_dx = _dispatch_gemm_ieee(d_pre, w, dispatches=dispatches)
            base_dx.add_(lora_dx)
            d_x = (base_dx if x_dtype == torch.float32 else base_dx.to(x_dtype)).view(x_shape)
        del lora_dx

    d_w = None
    if need_w:
        if d_pre.dtype == torch.bfloat16:
            d_w = _dispatch_gemm_bf16(
                d_pre, x_2d, out_dtype=w.dtype, a_t=True, dispatches=dispatches
            )
        else:
            d_w = _dispatch_gemm_ieee(
                d_pre, x_2d, out_dtype=w.dtype, a_t=True, dispatches=dispatches
            )

    d_bias = None
    if need_bias and bias is not None:
        if d_pre.shape[0] > 0 and d_pre.shape[1] > 0:
            dispatches.append(wtl_triton.TRITON_DBIAS_KERNEL_ID)
        d_bias = wtl_triton.triton_dbias(d_pre, out_dtype=bias.dtype)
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

        z, y_2d = _lora_linear_fwd_fused(x_2d, w_c, bias_c, a_bf16, b_bf16, scale, out_dtype, gemm)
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
        dispatches: list[str] = []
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
            dispatches,
        )
        _record_lora_bwd("wan_lora_linear", f"wan_lora_{ctx.gemm}_bwd", dispatches)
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

        h_q, h_k, h_v = splits
        qadd = _quack_gemm_add()
        w_t = w_c.t()
        if gemm == "fast":
            if qadd is not None and _quack_applies_lora(x_2d, w_t, bias_c, out_dtype):
                zs = []
                deltas = []
                for a_i, b_i, s_i in zip(as_bf16, bs_bf16, scales, strict=True):
                    z_i, delta_i = _lora_delta_fwd(x_2d, a_i, b_i, gemm, scale=s_i)
                    zs.append(z_i)
                    deltas.append(delta_i)
                delta_qkv = torch.cat(deltas, dim=-1).contiguous()
                del deltas
                if _quack_c_ok(delta_qkv, x_2d, w_t):
                    with torch.cuda.device(x_2d.device):
                        y_2d = qadd(
                            x_2d,
                            w_t,
                            delta_qkv,
                            bias=bias_c,
                            alpha=1.0,
                            beta=1.0,
                            out_dtype=out_dtype,
                            tuned=False,
                            split_k=1,
                        )
                    y = y_2d.view(*x_shape[:-1], h_q + h_k + h_v)
                else:
                    y = _projection_fallback(x_2d, w_c, delta_qkv, bias_c, out_dtype).view(
                        *x_shape[:-1], h_q + h_k + h_v
                    )
            else:
                base = _dispatch_gemm_bf16(x_2d, w_c, out_dtype=torch.float32, b_t=True)
                zs = []
                for part, a_i, b_i, s_i in zip(
                    base.split(splits, dim=-1), as_bf16, bs_bf16, scales, strict=True
                ):
                    z_i, delta_i = _lora_delta_fwd(x_2d, a_i, b_i, gemm, scale=s_i)
                    part.add_(delta_i)
                    del delta_i
                    zs.append(z_i)
                if bias_c is not None:
                    base.add_(bias_c)
                y = base.to(out_dtype).view(*x_shape[:-1], h_q + h_k + h_v)
        else:
            base_fp32 = _dispatch_gemm_bf16(
                x_2d, w_c, bias=bias_c, out_dtype=torch.float32, b_t=True
            )
            base_slices = (
                base_fp32[:, :h_q],
                base_fp32[:, h_q : h_q + h_k],
                base_fp32[:, h_q + h_k : h_q + h_k + h_v],
            )
            zs = []
            outs = []
            for b_sl, a_i, b_i, s_i in zip(base_slices, as_bf16, bs_bf16, scales, strict=True):
                z_i, delta_i = _lora_delta_fwd(x_2d, a_i, b_i, gemm, scale=1.0)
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

        dispatches: list[str] = []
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
                x_2d,
                a_i,
                b_i,
                z_i,
                dy_i,
                s_i,
                ctx.gemm,
                need_x,
                need_a_i,
                need_b_i,
                adt,
                bdt,
                dispatches,
            )
            if need_x:
                if lora_dx is None:
                    lora_dx = dx_i
                else:
                    lora_dx.add_(dx_i)

        d_x = None
        if need_x:
            w_slices = (w_c[:h_q], w_c[h_q : h_q + h_k], w_c[h_q + h_k : total_n])
            base_dx = None
            for dy_i, w_i in zip(dy_slices, w_slices, strict=True):
                if dy_i.dtype == torch.bfloat16:
                    dx_b = _dispatch_gemm_bf16(
                        dy_i, w_i, out_dtype=torch.float32, dispatches=dispatches
                    )
                else:
                    dx_b = _dispatch_gemm_ieee(dy_i, w_i, dispatches=dispatches)
                if base_dx is None:
                    base_dx = dx_b
                else:
                    base_dx.add_(dx_b)
            base_dx.add_(lora_dx)
            d_x = (base_dx if ctx.x_dtype == torch.float32 else base_dx.to(ctx.x_dtype)).view(
                ctx.x_shape
            )

        d_w = None
        if need_w:
            if dy_2d.dtype == torch.bfloat16:
                d_w = _dispatch_gemm_bf16(
                    dy_2d, x_2d, out_dtype=w_c.dtype, a_t=True, dispatches=dispatches
                )
            else:
                d_w = _dispatch_gemm_ieee(
                    dy_2d, x_2d, out_dtype=w_c.dtype, a_t=True, dispatches=dispatches
                )

        d_bias = None
        if need_bias and bias_c is not None:
            if dy_2d.shape[0] > 0 and dy_2d.shape[1] > 0:
                dispatches.append(wtl_triton.TRITON_DBIAS_KERNEL_ID)
            d_bias = wtl_triton.triton_dbias(dy_2d, out_dtype=bias_c.dtype)
        _record_lora_bwd("wan_lora_qkv_linear", f"wan_lora_qkv_{ctx.gemm}_bwd", dispatches)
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

        qadd_inplace = _quack_gemm_add_inplace()
        w_t = w_c.t()
        if (
            gemm == "fast"
            and qadd_inplace is not None
            and _quack_applies_lora(x_2d, w_t, bias_c, torch.float32)
        ):
            z, delta_scaled_fp32 = _lora_delta_fwd(x_2d, a_bf16, b_bf16, gemm, scale=scale)
            if _quack_c_ok(delta_scaled_fp32, x_2d, w_t):
                with torch.cuda.device(x_2d.device):
                    qadd_inplace(
                        x_2d,
                        w_t,
                        delta_scaled_fp32,
                        bias=bias_c,
                        alpha=1.0,
                        beta=1.0,
                        tuned=False,
                        split_k=1,
                    )
                pre = delta_scaled_fp32
                y_2d = wffn_triton.gelu_tanh_forward(pre, out_dtype=out_dtype)
                if not need_pre:
                    pre = None
            else:
                base_fp32 = wtl.gemm(x_2d, w_c, bias=bias_c, out_dtype=torch.float32, b_t=True)
                y_2d, pre = epilogue.fused_add_scale_gelu(
                    base_fp32,
                    delta_scaled_fp32,
                    1.0,
                    out_dtype=out_dtype,
                    apply_gelu=True,
                    emit_pre=need_pre,
                    inplace_base=True,
                )
        else:
            base_fp32 = wtl.gemm(x_2d, w_c, bias=bias_c, out_dtype=torch.float32, b_t=True)
            z, delta_fp32 = _lora_delta_fwd(x_2d, a_bf16, b_bf16, gemm, scale=1.0)
            y_2d, pre = epilogue.fused_add_scale_gelu(
                base_fp32,
                delta_fp32,
                scale,
                out_dtype=out_dtype,
                apply_gelu=True,
                emit_pre=need_pre,
                inplace_base=True,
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
        dispatches: list[str] = []
        if dy_2d.numel() > 0:
            dispatches.append(wffn_triton.KERNEL_ID)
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
            dispatches,
        )
        _record_lora_bwd("wan_lora_ffn_up_gelu", f"wan_lora_ffn_up_gelu_{ctx.gemm}_bwd", dispatches)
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
    "QUACK_GEMM_ADD_INPLACE_KERNEL_ID",
    "QUACK_GEMM_ADD_KERNEL_ID",
    "WanLoraFFNUpGeluOp",
    "WanLoraLinearOp",
    "wan_lora_ffn_up_gelu",
    "wan_lora_linear",
    "wan_lora_qkv_linear",
]
