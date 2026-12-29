# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Strict Streaming Wan per-frame timestep modulation on CUDA (RFC #1354 row 04).

Contract ``wan-frame-timestep-modulation-v1``:
- Accepts one timestep per latent frame ``(B, F)`` through the merged Wan
  ``WanTimestepConditionCudaOp`` (sinusoidal embedding -> cast to ``w1.dtype``
  -> MLP -> SiLU -> ``time_proj``, matching Diffusers / Self-Forcing and
  preserving full autograd), then applies per-frame AdaLN, gated residual
  (strict FP32 gate), and Diffusers final norm.
- Per-frame reductions use fixed ``CHUNK_P = 256`` trees per ``(batch, frame)``,
  guaranteeing bitwise equality for a frame evaluated alone (``F=1``) vs inside
  a multi-frame chunk (``F=3``), and align block warp count with row 11 so
  ``F=1`` outputs match ``wan_adaln_modulate`` / ``wan_final_adaln_norm``
  bitwise.
- Covers ``timestep = 0.0`` for the clean cache-commit pass.
"""

from __future__ import annotations

import torch

from rl_engine.backends.shared.triton.norm import wan_frame_adaln as wfa_triton
from rl_engine.ops.autograd.backward_runtime import record_backward
from rl_engine.reference.norm.wan_frame_adaln import (
    validate_frame_adaln,
    validate_frame_final_adaln,
    validate_frame_gated_residual,
    validate_frame_timesteps,
)

CONTRACT = "wan-frame-timestep-modulation-v1"
_TIMESTEP_CONDITION_OP = None


def _get_timestep_condition_op():
    global _TIMESTEP_CONDITION_OP
    if _TIMESTEP_CONDITION_OP is None:
        from rl_engine.backends.cuda.wan.timestep_condition import WanTimestepConditionCudaOp

        _TIMESTEP_CONDITION_OP = WanTimestepConditionCudaOp()
    return _TIMESTEP_CONDITION_OP


def _ascending_sum_fp32(t: torch.Tensor, dim: int) -> torch.Tensor:
    size = t.shape[dim]
    if size == 0:
        out_shape = t.shape[:dim] + t.shape[dim + 1 :]
        return torch.zeros(out_shape, device=t.device, dtype=torch.float32)
    acc = t.select(dim, 0).float()
    for i in range(1, size):
        acc = acc + t.select(dim, i).float()
    return acc


def wan_frame_timestep_condition(
    timesteps: torch.Tensor,
    w1: torch.Tensor,
    b1: torch.Tensor,
    w2: torch.Tensor,
    b2: torch.Tensor,
    tp_w: torch.Tensor,
    tp_b: torch.Tensor,
    *,
    out_dtype: torch.dtype | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute per-frame ``(temb, time_proj)`` via the merged row 04 CUDA op."""
    b, f = validate_frame_timesteps(timesteps)
    if not timesteps.is_cuda:
        raise ValueError("wan_frame_timestep_condition requires CUDA tensors")
    resolved_out = w1.dtype if out_dtype is None else out_dtype
    if resolved_out not in (torch.bfloat16, torch.float32):
        raise TypeError(f"out_dtype must be bfloat16 or float32, got {resolved_out}")
    temb_flat, tp_flat = _get_timestep_condition_op()(
        timesteps.reshape(-1),
        w1,
        b1,
        w2,
        b2,
        tp_w,
        tp_b,
        out_fp32=(resolved_out == torch.float32),
    )
    temb = temb_flat.view(b, f, -1)
    tp = tp_flat.view(b, f, 6, temb.shape[-1])
    if temb.dtype != resolved_out:
        temb = temb.to(resolved_out)
    if tp.dtype != resolved_out:
        tp = tp.to(resolved_out)
    return temb, tp


class _WanFrameAdaLNFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, time_proj, table, num_frames, offset, eps, out_dtype):
        x_c = x.contiguous()
        tp_c = time_proj.contiguous()
        tbl_c = table.contiguous()
        y, gate = wfa_triton.frame_adaln_fwd(
            x_c, tp_c, tbl_c, num_frames=num_frames, offset=offset, eps=eps, out_dtype=out_dtype
        )
        ctx.save_for_backward(x_c, tp_c, tbl_c)
        ctx.num_frames = num_frames
        ctx.offset = offset
        ctx.eps = eps
        ctx.dx_dtype = torch.float32 if out_dtype == torch.float32 else x_c.dtype
        return y, gate

    @staticmethod
    def backward(ctx, grad_y, grad_gate):
        x_c, tp_c, tbl_c = ctx.saved_tensors
        need_x, need_tp, need_tbl = ctx.needs_input_grad[:3]
        need_mod = need_tp or need_tbl
        dy_c = grad_y.contiguous() if grad_y is not None else torch.zeros_like(x_c)
        dx, d_sh, d_sc = wfa_triton.frame_adaln_bwd(
            x_c,
            tp_c,
            tbl_c,
            dy_c,
            num_frames=ctx.num_frames,
            offset=ctx.offset,
            eps=ctx.eps,
            need_mod=need_mod,
            dx_dtype=ctx.dx_dtype,
        )
        d_x = dx if need_x else None
        d_tp = None
        d_tbl = None
        if need_mod or grad_gate is not None:
            b, f, _, h = tp_c.shape
            off = ctx.offset
            dg_v = (
                grad_gate.contiguous().float()
                if grad_gate is not None
                else torch.zeros((b, f, h), device=x_c.device, dtype=torch.float32)
            )
            if need_tp:
                d_tp = torch.zeros_like(tp_c)
                if d_sh is not None:
                    d_tp[:, :, off, :] = d_sh.to(tp_c.dtype)
                    d_tp[:, :, off + 1, :] = d_sc.to(tp_c.dtype)
                d_tp[:, :, off + 2, :] = dg_v.to(tp_c.dtype)
            if need_tbl:
                d_tbl = torch.zeros_like(tbl_c)
                if d_sh is not None:
                    d_tbl[0, off, :] = _ascending_sum_fp32(_ascending_sum_fp32(d_sh, 1), 0).to(
                        tbl_c.dtype
                    )
                    d_tbl[0, off + 1, :] = _ascending_sum_fp32(_ascending_sum_fp32(d_sc, 1), 0).to(
                        tbl_c.dtype
                    )
                d_tbl[0, off + 2, :] = _ascending_sum_fp32(_ascending_sum_fp32(dg_v, 1), 0).to(
                    tbl_c.dtype
                )
        record_backward(
            "wan_frame_adaln_modulate",
            kernel_id=(
                "rl_engine.backends.shared.triton.norm.wan_frame_adaln"
                "._frame_adaln_bwd_rows_kernel"
            ),
            impl="per_frame_fixed_tree_chunk_fold",
            family="triton",
        )
        return d_x, d_tp, d_tbl, None, None, None, None


class _WanFrameGatedResidualFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, residual, branch_out, gate, num_frames, out_dtype):
        res_c = residual.contiguous()
        br_c = branch_out.contiguous()
        g_c = gate.contiguous()
        out = wfa_triton.frame_gated_residual_fwd(
            res_c, br_c, g_c, num_frames=num_frames, out_dtype=out_dtype
        )
        ctx.save_for_backward(br_c, g_c)
        ctx.num_frames = num_frames
        ctx.dbranch_dtype = torch.float32 if out_dtype == torch.float32 else br_c.dtype
        return out

    @staticmethod
    def backward(ctx, grad_out):
        br_c, g_c = ctx.saved_tensors
        dy = grad_out.contiguous() if grad_out is not None else torch.zeros_like(br_c)
        d_res = dy if ctx.needs_input_grad[0] else None
        d_br, d_gate = wfa_triton.frame_gated_residual_bwd(
            br_c,
            g_c,
            dy,
            num_frames=ctx.num_frames,
            need_branch=ctx.needs_input_grad[1],
            need_gate=ctx.needs_input_grad[2],
            dbranch_dtype=ctx.dbranch_dtype,
        )
        record_backward(
            "wan_frame_gated_residual",
            kernel_id=(
                "rl_engine.backends.shared.triton.norm.wan_frame_adaln"
                "._frame_gated_residual_dgate_stage1_kernel"
            ),
            impl="per_frame_2stage_chunk_dgate",
            family="triton",
        )
        return d_res, d_br, d_gate, None, None


class _WanFrameFinalAdaLNFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, temb, table, num_frames, eps, out_dtype):
        x_c = x.contiguous()
        t_c = temb.contiguous()
        tbl_c = table.contiguous()
        y = wfa_triton.frame_final_adaln_fwd(
            x_c, t_c, tbl_c, num_frames=num_frames, eps=eps, out_dtype=out_dtype
        )
        ctx.save_for_backward(x_c, t_c, tbl_c)
        ctx.num_frames = num_frames
        ctx.eps = eps
        ctx.dx_dtype = torch.float32 if out_dtype == torch.float32 else x_c.dtype
        return y

    @staticmethod
    def backward(ctx, grad_y):
        x_c, t_c, tbl_c = ctx.saved_tensors
        need_x, need_t, need_tbl = ctx.needs_input_grad[:3]
        need_mod = need_t or need_tbl
        dx, d_sh, d_sc = wfa_triton.frame_final_adaln_bwd(
            x_c,
            t_c,
            tbl_c,
            grad_y.contiguous(),
            num_frames=ctx.num_frames,
            eps=ctx.eps,
            need_mod=need_mod,
            dx_dtype=ctx.dx_dtype,
        )
        d_t = None
        d_tbl = None
        if need_mod:
            if need_t:
                d_t = (d_sh + d_sc).to(t_c.dtype)
            if need_tbl:
                d_tbl = torch.empty_like(tbl_c)
                d_tbl[0, 0, :] = _ascending_sum_fp32(_ascending_sum_fp32(d_sh, 1), 0).to(
                    tbl_c.dtype
                )
                d_tbl[0, 1, :] = _ascending_sum_fp32(_ascending_sum_fp32(d_sc, 1), 0).to(
                    tbl_c.dtype
                )
        record_backward(
            "wan_frame_final_adaln_norm",
            kernel_id=(
                "rl_engine.backends.shared.triton.norm.wan_frame_adaln"
                "._frame_final_adaln_bwd_rows_kernel"
            ),
            impl="per_frame_fixed_tree_bf16_mod_fold",
            family="triton",
        )
        return (dx if need_x else None), d_t, d_tbl, None, None, None


def wan_frame_adaln_modulate(
    x: torch.Tensor,
    time_proj: torch.Tensor,
    scale_shift_table: torch.Tensor,
    *,
    num_frames: int,
    slot: int = 0,
    eps: float = 1e-6,
    out_dtype: torch.dtype | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    validate_frame_adaln(x, time_proj, scale_shift_table, num_frames=num_frames, slot=slot, eps=eps)
    if not x.is_cuda:
        raise ValueError("wan_frame_adaln_modulate requires CUDA tensors")
    resolved_out = torch.bfloat16 if out_dtype is None else out_dtype
    return _WanFrameAdaLNFn.apply(
        x, time_proj, scale_shift_table, num_frames, slot * 3, eps, resolved_out
    )


def wan_frame_gated_residual(
    residual: torch.Tensor,
    branch_out: torch.Tensor,
    gate: torch.Tensor,
    *,
    num_frames: int,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    validate_frame_gated_residual(residual, branch_out, gate, num_frames=num_frames)
    if not residual.is_cuda:
        raise ValueError("wan_frame_gated_residual requires CUDA tensors")
    resolved_out = torch.bfloat16 if out_dtype is None else out_dtype
    return _WanFrameGatedResidualFn.apply(residual, branch_out, gate, num_frames, resolved_out)


def wan_frame_final_adaln_norm(
    x: torch.Tensor,
    temb: torch.Tensor,
    scale_shift_table: torch.Tensor,
    *,
    num_frames: int,
    eps: float = 1e-6,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    validate_frame_final_adaln(x, temb, scale_shift_table, num_frames=num_frames, eps=eps)
    if not x.is_cuda:
        raise ValueError("wan_frame_final_adaln_norm requires CUDA tensors")
    resolved_out = torch.bfloat16 if out_dtype is None else out_dtype
    return _WanFrameFinalAdaLNFn.apply(x, temb, scale_shift_table, num_frames, eps, resolved_out)


__all__ = [
    "CONTRACT",
    "wan_frame_adaln_modulate",
    "wan_frame_final_adaln_norm",
    "wan_frame_gated_residual",
    "wan_frame_timestep_condition",
]
