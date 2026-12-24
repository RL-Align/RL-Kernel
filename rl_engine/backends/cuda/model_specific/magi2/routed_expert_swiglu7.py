# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Strict CUDA MAGI-2 routed expert SwiGLU7 (RFC #1114 row 15).

Each expert ``e`` executes independently over its contiguous dispatched slice
``x[offs[e]:offs[e+1]]`` using SM90/SM100 ``quack`` TMA WGMMA GEMMs (or the
deterministic Triton fallback) and vectorized FP32 interleaved SwiGLU7, so
reordering unrelated experts' work preserves every expert's output and
gradients bitwise identically. Empty experts skip GEMMs and receive zero
weight gradients.
"""

from __future__ import annotations

import functools
import os

import torch

from rl_engine.backends.shared.triton.model_specific.magi2 import (
    routed_expert_swiglu7 as triton_ops,
)
from rl_engine.ops.autograd.backward_runtime import record_backward
from rl_engine.reference.model_specific.magi2.routed_expert_swiglu7 import (
    SWIGLU7_ALPHA,
    SWIGLU7_LIMIT,
    validate_routed_expert_inputs,
)

CONTRACT = "magi2-routed-expert-swiglu7-v1"
ENV = "RL_KERNEL_MAGI2_ROUTED_EXPERT_BACKEND"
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


class _RoutedExpertSwiGLU7Fn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, offsets_tuple, up_weights, down_weights, alpha, limit, out_dtype):
        num_experts = up_weights.shape[0]
        hidden = x.shape[1]
        n_routed = x.shape[0]
        x_c = x.detach().contiguous()
        up_c = up_weights.detach().contiguous()
        dn_c = down_weights.detach().contiguous()
        need_save = any(ctx.needs_input_grad[:4])

        if n_routed == 0:
            ctx.offsets = offsets_tuple
            ctx.alpha = alpha
            ctx.limit = limit
            ctx.x_dtype = x.dtype
            ctx.up_dtype = up_weights.dtype
            ctx.dn_dtype = down_weights.dtype
            ctx.save_for_backward(x_c, up_c, dn_c)
            ctx.saved_up = []
            ctx.saved_act = []
            return torch.empty((0, hidden), device=x.device, dtype=out_dtype)

        out = torch.empty((n_routed, hidden), device=x.device, dtype=out_dtype)
        saved_up: list[torch.Tensor | None] = [None] * num_experts
        saved_act: list[torch.Tensor | None] = [None] * num_experts
        for e in range(num_experts):
            start, end = offsets_tuple[e], offsets_tuple[e + 1]
            if end == start:
                continue
            xe = x_c[start:end]
            up_e, _ = _det_gemm(xe, up_c[e], out_dtype=torch.bfloat16, b_t=True)
            act_e = triton_ops.swiglu7_fwd(up_e, alpha=alpha, limit=limit, out_dtype=torch.bfloat16)
            dn_e, _ = _det_gemm(act_e, dn_c[e], out_dtype=out_dtype, b_t=True)
            out[start:end].copy_(dn_e)
            if need_save:
                saved_up[e] = up_e
                saved_act[e] = act_e

        ctx.save_for_backward(x_c, up_c, dn_c)
        ctx.offsets = offsets_tuple
        ctx.alpha = alpha
        ctx.limit = limit
        ctx.x_dtype = x.dtype
        ctx.up_dtype = up_weights.dtype
        ctx.dn_dtype = down_weights.dtype
        ctx.saved_up = saved_up
        ctx.saved_act = saved_act
        return out

    @staticmethod
    def backward(ctx, grad_out):
        x_c, up_c, dn_c = ctx.saved_tensors
        offsets = ctx.offsets
        num_experts = up_c.shape[0]
        need_x, _, need_up, need_dn = ctx.needs_input_grad[:4]
        dy_c = grad_out.detach().contiguous()
        dy_b = dy_c if dy_c.dtype == torch.bfloat16 else dy_c.to(torch.bfloat16)

        dx = torch.zeros_like(x_c) if need_x else None
        d_up = torch.zeros_like(up_c) if need_up else None
        d_dn = torch.zeros_like(dn_c) if need_dn else None
        used: list[str] = []

        for e in range(num_experts):
            start, end = offsets[e], offsets[e + 1]
            if end == start:
                continue
            dy_e = dy_b[start:end]
            act_e = ctx.saved_act[e]
            up_e = ctx.saved_up[e]
            if need_dn and d_dn is not None:
                dw_d, kid = _det_gemm(dy_e, act_e, out_dtype=ctx.dn_dtype, a_t=True)
                d_dn[e].copy_(dw_d)
                used.append(kid)
            if need_x or need_up:
                d_act_e, kid = _det_gemm(dy_e, dn_c[e], out_dtype=torch.bfloat16)
                used.append(kid)
                d_up_e = triton_ops.swiglu7_bwd(
                    up_e, d_act_e, alpha=ctx.alpha, limit=ctx.limit, dx_dtype=torch.bfloat16
                )
                if need_up and d_up is not None:
                    dw_u, kid = _det_gemm(d_up_e, x_c[start:end], out_dtype=ctx.up_dtype, a_t=True)
                    d_up[e].copy_(dw_u)
                    used.append(kid)
                if need_x and dx is not None:
                    dx_e, kid = _det_gemm(d_up_e, up_c[e], out_dtype=ctx.x_dtype)
                    dx[start:end].copy_(dx_e)
                    used.append(kid)

        record_backward(
            "routed_expert_swiglu7",
            kernel_id=",".join(dict.fromkeys(used)) if used else "none",
            impl="per_expert_det_swiglu7_bwd",
            family="cuda",
        )
        return dx, None, d_up, d_dn, None, None, None


def magi2_routed_expert_swiglu7(
    x: torch.Tensor,
    expert_offsets: torch.Tensor,
    up_weights: torch.Tensor,
    down_weights: torch.Tensor,
    *,
    alpha: float = SWIGLU7_ALPHA,
    limit: float = SWIGLU7_LIMIT,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Execute independent per-expert BF16 GEMM + FP32 SwiGLU7 over a supplied route plan."""
    n_routed, num_experts, _, _ = validate_routed_expert_inputs(
        x, expert_offsets, up_weights, down_weights, check_offsets=False
    )
    if not x.is_cuda:
        raise ValueError("magi2_routed_expert_swiglu7 requires CUDA tensors")
    resolved_out = torch.bfloat16 if out_dtype is None else out_dtype
    if resolved_out not in (torch.bfloat16, torch.float32):
        raise TypeError(f"out_dtype must be bfloat16 or float32, got {resolved_out}")
    offs = tuple(int(v) for v in expert_offsets.tolist())
    if offs[0] != 0 or offs[-1] != n_routed:
        raise ValueError(
            f"expert_offsets must start at 0 and end at {n_routed}, "
            f"got [{offs[0]}, ..., {offs[-1]}]"
        )
    for e in range(num_experts):
        if offs[e + 1] < offs[e]:
            raise ValueError(
                f"expert_offsets must be non-decreasing, got offs[{e}]={offs[e]} > {offs[e + 1]}"
            )
    return _RoutedExpertSwiGLU7Fn.apply(
        x, offs, up_weights, down_weights, float(alpha), float(limit), resolved_out
    )


__all__ = ["CONTRACT", "ENV", "backend", "magi2_routed_expert_swiglu7"]
