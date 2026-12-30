# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Strict CUDA MAGI-2 modal dense SwiGLU7 MLP (RFC #1114 row 10)."""

from __future__ import annotations

import functools
import os

import torch

from rl_engine.backends.shared.triton.model_specific.magi2 import modal_dense_swiglu7 as triton_ops
from rl_engine.ops.autograd.backward_runtime import record_backward
from rl_engine.reference.model_specific.magi2.modal_dense_swiglu7 import (
    RMSNORM_EPS,
    SWIGLU7_ALPHA,
    SWIGLU7_LIMIT,
    validate_modal_dense_mlp_inputs,
)

CONTRACT = "magi2-modal-dense-swiglu7-v1"
ENV = "RL_KERNEL_MAGI2_DENSE_BACKEND"
_CHOICES = ("auto", "quack", "triton")
_AUTO_CAPABILITIES = ((9, 0), (10, 0))


def _quack_gemm():
    from quack.gemm_interface import gemm as quack_gemm

    return quack_gemm


@functools.lru_cache(maxsize=None)
def _resolve_backend(choice: str, capability: tuple[int, int]) -> str:
    if choice not in _CHOICES:
        raise ValueError(f"{ENV}={choice!r}; expected one of {_CHOICES}")
    if choice == "triton":
        return "triton"
    try:
        _quack_gemm()
    except ImportError as exc:
        if choice == "quack":
            raise RuntimeError(f"{ENV}=quack but quack is not importable: {exc}") from exc
        return "triton"
    if choice == "auto" and capability not in _AUTO_CAPABILITIES:
        return "triton"
    return "quack"


def backend(device: torch.device | None = None) -> str:
    cap = torch.cuda.get_device_capability(device)
    return _resolve_backend(os.environ.get(ENV, "auto"), tuple(cap))


def _tma_layout(t: torch.Tensor) -> bool:
    if t.dim() != 2 or t.data_ptr() % 16 != 0:
        return False
    s0, s1 = t.stride()
    return (s1 == 1 and s0 % 8 == 0) or (s0 == 1 and s1 % 8 == 0)


def _det_gemm(
    a: torch.Tensor,
    b: torch.Tensor,
    *,
    out_dtype: torch.dtype,
    a_t: bool = False,
    b_t: bool = False,
) -> tuple[torch.Tensor, str]:
    a2 = a.t() if a_t else a
    b2 = b.t() if b_t else b
    if (
        a2.dtype == torch.bfloat16
        and b2.dtype == torch.bfloat16
        and out_dtype in (torch.bfloat16, torch.float32)
        and a2.shape[0] > 0
        and a2.shape[1] > 0
        and b2.shape[1] > 0
        and _tma_layout(a2)
        and _tma_layout(b2)
        and backend(a2.device) == "quack"
    ):
        with torch.cuda.device(a2.device):
            out = _quack_gemm()(a2, b2, out_dtype=out_dtype, tuned=False, split_k=1)
        return out, "quack.gemm_interface.gemm"
    out = triton_ops.bf16_det_gemm(a, b, out_dtype=out_dtype, a_t=a_t, b_t=b_t)
    return out, "triton._bf16_det_gemm_kernel"


class _SwiGLU7Fn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, alpha, limit, out_dtype):
        x_c = x.detach().contiguous()
        y = triton_ops.swiglu7_fwd(x_c, alpha=alpha, limit=limit, out_dtype=out_dtype)
        ctx.save_for_backward(x_c)
        ctx.alpha = alpha
        ctx.limit = limit
        ctx.dx_dtype = torch.float32 if out_dtype == torch.float32 else x_c.dtype
        return y

    @staticmethod
    def backward(ctx, grad_y):
        (x_c,) = ctx.saved_tensors
        dx = triton_ops.swiglu7_bwd(
            x_c,
            grad_y.detach().contiguous(),
            alpha=ctx.alpha,
            limit=ctx.limit,
            dx_dtype=ctx.dx_dtype,
        )
        record_backward(
            "modal_dense_swiglu7",
            kernel_id=(
                "rl_engine.backends.shared.triton.model_specific.magi2"
                ".modal_dense_swiglu7._swiglu7_bwd_kernel"
            ),
            impl="fp32_interleaved_swiglu7_bwd",
            family="cuda",
        )
        return dx, None, None, None


class _ModalRMSNormFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, eps, out_dtype, add_one):
        x_c = x.detach().contiguous()
        w_c = weight.detach().contiguous()
        y, rstd = triton_ops.rmsnorm_bias1_fwd(x_c, w_c, eps, out_dtype, add_one=add_one)
        ctx.add_one = add_one
        ctx.save_for_backward(x_c, w_c, rstd)
        ctx.dx_dtype = x_c.dtype
        return y

    @staticmethod
    def backward(ctx, grad_y):
        x_c, w_c, rstd = ctx.saved_tensors
        dx, dw = triton_ops.rmsnorm_bias1_bwd(
            x_c,
            w_c,
            grad_y.detach().contiguous(),
            rstd,
            need_dw=ctx.needs_input_grad[1],
            add_one=ctx.add_one,
            dx_dtype=ctx.dx_dtype,
        )
        record_backward(
            "modal_dense_swiglu7",
            kernel_id=(
                "rl_engine.backends.shared.triton.model_specific.magi2"
                ".modal_dense_swiglu7._rmsnorm_bias1_bwd_rows_kernel"
            ),
            impl="tiled_fp32_rmsnorm_bias1_bwd" if ctx.add_one else "tiled_fp32_rmsnorm_bwd",
            family="cuda",
        )
        return (dx if ctx.needs_input_grad[0] else None), dw, None, None, None


class _DetLinearNoBiasFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, out_dtype):
        x_c = x.detach().contiguous()
        w_c = weight.detach().contiguous()
        y, _ = _det_gemm(x_c, w_c, out_dtype=out_dtype, b_t=True)
        ctx.save_for_backward(x_c, w_c)
        ctx.x_dtype = x_c.dtype
        ctx.w_dtype = w_c.dtype
        return y

    @staticmethod
    def backward(ctx, grad_y):
        x_c, w_c = ctx.saved_tensors
        dy = grad_y.detach().contiguous()
        dy_b = dy if dy.dtype == torch.bfloat16 else dy.to(torch.bfloat16)
        dx = None
        dw = None
        used = []
        if ctx.needs_input_grad[0]:
            dx, kid = _det_gemm(dy_b, w_c, out_dtype=ctx.x_dtype)
            used.append(kid)
        if ctx.needs_input_grad[1]:
            dw, kid = _det_gemm(dy_b, x_c, out_dtype=ctx.w_dtype, a_t=True)
            used.append(kid)
        record_backward(
            "modal_dense_swiglu7",
            kernel_id=",".join(dict.fromkeys(used)) if used else "none",
            impl="det_bf16_fp32_accum_gemm_bwd",
            family="cuda",
        )
        return dx, dw, None


def magi2_modality_rmsnorm(
    x: torch.Tensor, weight: torch.Tensor, rows_per_modality: tuple[int, int, int]
) -> torch.Tensor:
    """482B direct scale on video, audio and text rows in Miles modality order.

    One flat FP32 vector is shared or three are concatenated. Normalize
    each Q/K head independently and round only the branch pre-norm to BF16.
    """
    if not x.is_cuda or weight.device != x.device:
        raise ValueError("MAGI-2 RMSNorm requires inputs on one CUDA device")
    if x.dtype not in (torch.float32, torch.bfloat16) or weight.dtype != torch.float32:
        raise TypeError("MAGI-2 RMSNorm expects FP32 or BF16 rows and FP32 weights")
    if x.ndim == 2 and x.shape[1] == 6144:
        dtype = torch.bfloat16
    elif x.ndim == 3 and x.shape[1] in (8, 64) and x.shape[2] == 128:
        dtype = torch.float32
    else:
        raise ValueError("Expected MAGI-2 hidden rows or Q/K heads")
    d = x.shape[-1]
    if weight.shape not in ((d,), (3 * d,)):
        raise ValueError("Expected one shared or three modality weights")
    if (
        len(rows_per_modality) != 3
        or any(type(n) is not int or n < 0 for n in rows_per_modality)
        or sum(rows_per_modality) != len(x)
    ):
        raise ValueError("Expected video, audio and text counts covering all rows")

    def norm(rows, w):
        return _ModalRMSNormFn.apply(rows.reshape(-1, d), w, 1e-6, dtype, False).reshape(rows.shape)

    if weight.numel() == d:
        return norm(x, weight)
    return torch.cat(
        [norm(rows, w) for rows, w in zip(x.split(rows_per_modality), weight.chunk(3), strict=True)]
    )


def magi2_swiglu7(
    x: torch.Tensor,
    *,
    alpha: float = SWIGLU7_ALPHA,
    limit: float = SWIGLU7_LIMIT,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Interleaved FP32 SwiGLU7 activation with single output cast."""
    if not x.is_cuda:
        raise ValueError("magi2_swiglu7 requires CUDA tensors")
    if x.shape[-1] % 2 != 0:
        raise ValueError(f"swiglu7 last dim must be even, got {x.shape[-1]}")
    resolved_out = x.dtype if out_dtype is None else out_dtype
    if resolved_out not in (torch.bfloat16, torch.float32):
        raise TypeError(f"out_dtype must be bfloat16 or float32, got {resolved_out}")
    return _SwiGLU7Fn.apply(x, float(alpha), float(limit), resolved_out)


def magi2_modal_dense_mlp(
    x: torch.Tensor,
    modality_ids: torch.Tensor,
    norm_weights: torch.Tensor,
    up_weights: torch.Tensor,
    down_weights: torch.Tensor,
    *,
    alpha: float = SWIGLU7_ALPHA,
    limit: float = SWIGLU7_LIMIT,
    eps: float = RMSNORM_EPS,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Per-modality RMSNorm(w+1) -> up_gate_proj -> FP32 SwiGLU7 -> down_proj.

    Rounding contract:
    - RMSNorm output, ``up_gate_proj`` output, and SwiGLU7 output are cast to BF16.
    - ``down_proj`` output is cast to ``out_dtype`` (default BF16; FP32 allowed).
    - In backward, incoming ``grad_y`` is rounded to BF16 before the deterministic
      BF16 ``down_proj`` backward GEMMs even when ``out_dtype=torch.float32``.
    """
    t_len, num_m, h, _ = validate_modal_dense_mlp_inputs(
        x, modality_ids, norm_weights, up_weights, down_weights, eps=eps, check_values=False
    )
    if not x.is_cuda:
        raise ValueError("magi2_modal_dense_mlp requires CUDA tensors")
    resolved_out = torch.bfloat16 if out_dtype is None else out_dtype
    if resolved_out not in (torch.bfloat16, torch.float32):
        raise TypeError(f"out_dtype must be bfloat16 or float32, got {resolved_out}")

    if t_len == 0:
        return torch.empty((0, h), device=x.device, dtype=resolved_out)
    min_m, max_m = torch.stack([modality_ids.min(), modality_ids.max()]).tolist()
    if min_m < 0 or max_m > num_m:
        raise ValueError(f"modality_ids out of range [0, {num_m}], got [{min_m}, {max_m}]")
    if min_m == max_m or (min_m == num_m - 1 and max_m == num_m):
        m = min(min_m, num_m - 1)
        xn = _ModalRMSNormFn.apply(x, norm_weights[m], float(eps), torch.bfloat16, True)
        up = _DetLinearNoBiasFn.apply(xn, up_weights[m], torch.bfloat16)
        act = magi2_swiglu7(up, alpha=alpha, limit=limit, out_dtype=torch.bfloat16)
        return _DetLinearNoBiasFn.apply(act, down_weights[m], resolved_out)

    remapped = torch.where(modality_ids == num_m, num_m - 1, modality_ids)
    counts = torch.bincount(remapped, minlength=num_m).tolist()
    active = [m for m, c in enumerate(counts) if c > 0]

    order = torch.argsort(remapped, stable=True)
    x_sorted = x.index_select(0, order)
    chunks: list[torch.Tensor] = []
    offset = 0
    for m in active:
        cnt = counts[m]
        xm = x_sorted[offset : offset + cnt]
        xn = _ModalRMSNormFn.apply(xm, norm_weights[m], float(eps), torch.bfloat16, True)
        up = _DetLinearNoBiasFn.apply(xn, up_weights[m], torch.bfloat16)
        act = magi2_swiglu7(up, alpha=alpha, limit=limit, out_dtype=torch.bfloat16)
        chunks.append(_DetLinearNoBiasFn.apply(act, down_weights[m], resolved_out))
        offset += cnt
    out_sorted = torch.cat(chunks, dim=0)
    return torch.empty_like(out_sorted).index_copy(0, order, out_sorted)


__all__ = ["CONTRACT", "magi2_modality_rmsnorm", "magi2_modal_dense_mlp", "magi2_swiglu7"]
