# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Strict Wan 2.1/2.2 AdaLN, block modulation, gated residual & norm_out (RFC #1352 row 11).

All three Wan modulation surfaces share the same contract (``wan-adaln-gate-v1``):
- ``wan_block_modulation`` / ``wan_adaln_modulate``: accepts BF16 or FP32
  ``scale_shift_table`` and ``time_proj``, widens both to FP32 before addition,
  and returns gradients in their stored dtypes. Supports standard 1-row/sample
  and indexed 2-row/sample (for Wan2.2 TI2V-5B row 25). Pass
  ``out_dtype=torch.float32`` to inspect pre-rounding values under WS1 FP32 tiers.
- ``wan_gated_residual``: ``residual + branch_out * gate`` in FP32 with one cast.
  Gate must be FP32. Supports standard and indexed 2-bank layouts.
- ``wan_final_adaln_norm``: Diffusers ``norm_out`` with FP32 LayerNorm and BF16 ``shift``
  and ``1 + scale``. Supports standard and indexed 2-bank layouts.
- Known limit: parameter gradients depend on how a batch is split into micro-batches.
"""

from __future__ import annotations

import torch

from rl_engine.backends.shared.triton.norm import wan_adaln_gate as wag_triton
from rl_engine.ops.autograd.backward_runtime import record_backward
from rl_engine.reference.norm.wan_adaln_gate import (
    validate_wan_adaln_modulate,
    validate_wan_block_modulation,
    validate_wan_final_adaln_norm,
    validate_wan_gated_residual,
)

CONTRACT = "wan-adaln-gate-v1"


def _require_cuda(*tensors: torch.Tensor) -> None:
    if not wag_triton.HAS_TRITON:
        raise RuntimeError("triton is required for wan_adaln_gate (no PyTorch fallback)")
    for t in tensors:
        if not t.is_cuda:
            raise ValueError(f"wan_adaln_gate requires CUDA tensors, got device={t.device}")


def _ascending_sum_fp32(tensor: torch.Tensor, dim: int) -> torch.Tensor:
    """Deterministic ascending-order FP32 fold along ``dim`` (small B/bank axis)."""
    acc = torch.zeros_like(tensor.select(dim, 0), dtype=torch.float32)
    for i in range(tensor.shape[dim]):
        acc = acc + tensor.select(dim, i).float()
    return acc


class _WanBlockModulationFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, scale_shift_table, time_proj, indexed):
        ctx.indexed = indexed
        ctx.table_dtype = scale_shift_table.dtype
        ctx.tp_dtype = time_proj.dtype
        table = scale_shift_table.unsqueeze(0) if indexed else scale_shift_table
        return table.float() + time_proj.float()

    @staticmethod
    def backward(ctx, grad_mod):
        d_table = None
        d_tp = grad_mod.to(ctx.tp_dtype) if ctx.needs_input_grad[1] else None
        if ctx.needs_input_grad[0]:
            if ctx.indexed:
                # Fold banks 0..1 then batch 0..B-1 in ascending FP32 order.
                bank_sum = _ascending_sum_fp32(grad_mod, dim=1)
                d_table = _ascending_sum_fp32(bank_sum, dim=0).unsqueeze(0).to(ctx.table_dtype)
            else:
                d_table = _ascending_sum_fp32(grad_mod, dim=0).unsqueeze(0).to(ctx.table_dtype)
        return d_table, d_tp, None


class _WanBlockAdaLNFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, time_proj, table, index, offset, indexed, broadcast, eps, out_dtype):
        x_c = x.contiguous()
        tp_c = time_proj.contiguous()
        tbl_c = table.contiguous()
        idx_c = index.contiguous() if index is not None else None
        y, gate = wag_triton.block_adaln_fwd(
            x_c,
            tp_c,
            tbl_c,
            idx_c,
            offset=offset,
            indexed=indexed,
            broadcast=broadcast,
            eps=eps,
            out_dtype=out_dtype,
        )
        ctx.save_for_backward(x_c, tp_c, tbl_c, idx_c if idx_c is not None else torch.empty(0))
        ctx.has_index = idx_c is not None
        ctx.offset = offset
        ctx.indexed = indexed
        ctx.broadcast = broadcast
        ctx.eps = eps
        ctx.c = tbl_c.shape[1]
        ctx.dx_dtype = torch.float32 if out_dtype == torch.float32 else x_c.dtype
        return y, gate

    @staticmethod
    def backward(ctx, grad_y, grad_gate):
        x_c, tp_c, tbl_c, idx_saved = ctx.saved_tensors
        idx_c = idx_saved if ctx.has_index else None
        need_x = ctx.needs_input_grad[0]
        need_tp = ctx.needs_input_grad[1]
        need_tbl = ctx.needs_input_grad[2]
        need_mod = need_tp or need_tbl
        dy_c = grad_y.contiguous() if grad_y is not None else torch.zeros_like(x_c)
        dx_out, ds, dc = wag_triton.block_adaln_bwd(
            x_c,
            tp_c,
            tbl_c,
            idx_c,
            dy_c,
            offset=ctx.offset,
            indexed=ctx.indexed,
            broadcast=ctx.broadcast,
            eps=ctx.eps,
            need_mod=need_mod,
            dx_dtype=ctx.dx_dtype,
        )
        d_x = dx_out if need_x else None
        d_tp = None
        d_tbl = None
        if need_mod:
            b, _, h = x_c.shape
            off = ctx.offset
            if ctx.indexed:
                ds_v = ds.view(b, 2, h)
                dc_v = dc.view(b, 2, h)
                dg_v = (
                    grad_gate.contiguous().view(b, 2, h).float()
                    if grad_gate is not None
                    else torch.zeros((b, 2, h), device=x_c.device, dtype=torch.float32)
                )
                if need_tp:
                    d_tp_f = torch.zeros_like(tp_c, dtype=torch.float32)
                    d_tp_f[:, :, off, :] = ds_v
                    d_tp_f[:, :, off + 1, :] = dc_v
                    d_tp_f[:, :, off + 2, :] = dg_v
                    d_tp = d_tp_f.to(tp_c.dtype)
                if need_tbl:
                    d_tbl_f = torch.zeros_like(tbl_c, dtype=torch.float32)
                    d_tbl_f[0, off, :] = _ascending_sum_fp32(_ascending_sum_fp32(ds_v, 1), 0)
                    d_tbl_f[0, off + 1, :] = _ascending_sum_fp32(_ascending_sum_fp32(dc_v, 1), 0)
                    d_tbl_f[0, off + 2, :] = _ascending_sum_fp32(_ascending_sum_fp32(dg_v, 1), 0)
                    d_tbl = d_tbl_f.to(tbl_c.dtype)
            else:
                dg_v = (
                    grad_gate.contiguous().view(b, h).float()
                    if grad_gate is not None
                    else torch.zeros((b, h), device=x_c.device, dtype=torch.float32)
                )
                if need_tp:
                    d_tp_f = torch.zeros_like(tp_c, dtype=torch.float32)
                    d_tp_f[:, off, :] = ds
                    d_tp_f[:, off + 1, :] = dc
                    d_tp_f[:, off + 2, :] = dg_v
                    d_tp = d_tp_f.to(tp_c.dtype)
                if need_tbl:
                    d_tbl_f = torch.zeros_like(tbl_c, dtype=torch.float32)
                    d_tbl_f[0, off, :] = _ascending_sum_fp32(ds, 0)
                    d_tbl_f[0, off + 1, :] = _ascending_sum_fp32(dc, 0)
                    d_tbl_f[0, off + 2, :] = _ascending_sum_fp32(dg_v, 0)
                    d_tbl = d_tbl_f.to(tbl_c.dtype)

        record_backward(
            "wan_adaln_modulate",
            kernel_id=(
                "rl_engine.backends.shared.triton.norm.wan_adaln_gate"
                "._block_adaln_bwd_rows_kernel"
            ),
            impl="fixed_tree_fp32_2stage_chunk_fold",
            family="triton",
        )
        return d_x, d_tp, d_tbl, None, None, None, None, None, None


class _WanGatedResidualFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, residual, branch_out, gate, index, indexed, broadcast, out_dtype):
        res_c = residual.contiguous()
        br_c = branch_out.contiguous()
        gate_c = gate.contiguous()
        idx_c = index.contiguous() if index is not None else None
        out = wag_triton.gated_residual_fwd(
            res_c,
            br_c,
            gate_c,
            idx_c,
            indexed=indexed,
            broadcast=broadcast,
            out_dtype=out_dtype,
        )
        ctx.save_for_backward(br_c, gate_c, idx_c if idx_c is not None else torch.empty(0))
        ctx.has_index = idx_c is not None
        ctx.indexed = indexed
        ctx.broadcast = broadcast
        ctx.res_shape = residual.shape
        ctx.dbranch_dtype = torch.float32 if out_dtype == torch.float32 else br_c.dtype
        return out

    @staticmethod
    def backward(ctx, grad_out):
        br_c, gate_c, idx_saved = ctx.saved_tensors
        idx_c = idx_saved if ctx.has_index else None
        dy_c = grad_out.contiguous()
        d_res = dy_c.view(ctx.res_shape) if ctx.needs_input_grad[0] else None
        d_br, d_gate = wag_triton.gated_residual_bwd(
            br_c,
            gate_c,
            idx_c,
            dy_c,
            indexed=ctx.indexed,
            broadcast=ctx.broadcast,
            need_branch=ctx.needs_input_grad[1],
            need_gate=ctx.needs_input_grad[2],
            dbranch_dtype=ctx.dbranch_dtype,
        )
        record_backward(
            "wan_gated_residual",
            kernel_id="rl_engine.backends.shared.triton.norm.wan_adaln_gate._gated_residual_bwd",
            impl="fp32_2stage_chunk_dgate",
            family="triton",
        )
        return d_res, d_br, d_gate, None, None, None, None


class _WanFinalAdaLNNormFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, temb, table, index, indexed, broadcast, eps, bf16_modulation, out_dtype):
        x_c = x.contiguous()
        t_c = temb.contiguous()
        tbl_c = table.contiguous()
        idx_c = index.contiguous() if index is not None else None
        y = wag_triton.final_adaln_fwd(
            x_c,
            t_c,
            tbl_c,
            idx_c,
            indexed=indexed,
            broadcast=broadcast,
            eps=eps,
            bf16_modulation=bf16_modulation,
            out_dtype=out_dtype,
        )
        ctx.save_for_backward(x_c, t_c, tbl_c, idx_c if idx_c is not None else torch.empty(0))
        ctx.has_index = idx_c is not None
        ctx.indexed = indexed
        ctx.broadcast = broadcast
        ctx.eps = eps
        ctx.bf16_modulation = bf16_modulation
        ctx.dx_dtype = torch.float32 if out_dtype == torch.float32 else x_c.dtype
        return y

    @staticmethod
    def backward(ctx, grad_y):
        x_c, t_c, tbl_c, idx_saved = ctx.saved_tensors
        idx_c = idx_saved if ctx.has_index else None
        need_x, need_t, need_tbl = ctx.needs_input_grad[:3]
        need_mod = need_t or need_tbl
        dx_out, ds, dc = wag_triton.final_adaln_bwd(
            x_c,
            t_c,
            tbl_c,
            idx_c,
            grad_y.contiguous(),
            indexed=ctx.indexed,
            broadcast=ctx.broadcast,
            eps=ctx.eps,
            bf16_modulation=ctx.bf16_modulation,
            need_mod=need_mod,
            dx_dtype=ctx.dx_dtype,
        )
        d_x = dx_out if need_x else None
        d_t = None
        d_tbl = None
        if need_mod:
            b, _, h = x_c.shape
            if ctx.indexed:
                ds_v = ds.view(b, 2, h)
                dc_v = dc.view(b, 2, h)
                if need_t:
                    d_t = (ds_v + dc_v).to(t_c.dtype)
                if need_tbl:
                    d_tbl = torch.empty_like(tbl_c)
                    d_tbl[0, 0, :] = _ascending_sum_fp32(_ascending_sum_fp32(ds_v, 1), 0).to(
                        tbl_c.dtype
                    )
                    d_tbl[0, 1, :] = _ascending_sum_fp32(_ascending_sum_fp32(dc_v, 1), 0).to(
                        tbl_c.dtype
                    )
            else:
                if need_t:
                    d_t = (ds + dc).to(t_c.dtype)
                if need_tbl:
                    d_tbl = torch.empty_like(tbl_c)
                    d_tbl[0, 0, :] = _ascending_sum_fp32(ds, 0).to(tbl_c.dtype)
                    d_tbl[0, 1, :] = _ascending_sum_fp32(dc, 0).to(tbl_c.dtype)

        record_backward(
            "wan_final_adaln_norm",
            kernel_id=(
                "rl_engine.backends.shared.triton.norm.wan_adaln_gate"
                "._final_adaln_bwd_rows_kernel"
            ),
            impl="fixed_tree_fp32_bf16_mod_2stage_fold",
            family="triton",
        )
        return d_x, d_t, d_tbl, None, None, None, None, None, None


def wan_block_modulation(
    scale_shift_table: torch.Tensor,
    time_proj: torch.Tensor,
    *,
    indexed: bool = False,
) -> torch.Tensor:
    """Add ``scale_shift_table`` and ``time_proj`` strictly in FP32 with deterministic backward."""
    validate_wan_block_modulation(scale_shift_table, time_proj, indexed=indexed)
    return _WanBlockModulationFn.apply(scale_shift_table, time_proj, indexed)


def wan_adaln_modulate(
    x: torch.Tensor,
    time_proj: torch.Tensor,
    scale_shift_table: torch.Tensor,
    *,
    slot: int = 0,
    index: torch.Tensor | None = None,
    eps: float = 1e-6,
    out_dtype: torch.dtype | None = None,
    check_range: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused FP32 AdaLN modulation returning ``(normed_x, gate_fp32)``."""
    resolved_out = torch.bfloat16 if out_dtype is None else out_dtype
    if resolved_out not in (torch.bfloat16, torch.float32):
        raise TypeError(f"out_dtype must be bfloat16 or float32, got {resolved_out}")
    indexed, broadcast, offset = validate_wan_adaln_modulate(
        x,
        time_proj,
        scale_shift_table,
        slot=slot,
        index=index,
        eps=eps,
        check_range=check_range,
    )
    _require_cuda(x, time_proj, scale_shift_table)
    return _WanBlockAdaLNFn.apply(
        x, time_proj, scale_shift_table, index, offset, indexed, broadcast, eps, resolved_out
    )


def wan_gated_residual(
    residual: torch.Tensor,
    branch_out: torch.Tensor,
    gate: torch.Tensor,
    *,
    index: torch.Tensor | None = None,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Fused ``residual.float() + branch_out.float() * gate`` with strict FP32 gate."""
    resolved_out = torch.bfloat16 if out_dtype is None else out_dtype
    if resolved_out not in (torch.bfloat16, torch.float32):
        raise TypeError(f"out_dtype must be bfloat16 or float32, got {resolved_out}")
    indexed, broadcast = validate_wan_gated_residual(residual, branch_out, gate, index=index)
    _require_cuda(residual, branch_out, gate)
    return _WanGatedResidualFn.apply(
        residual, branch_out, gate, index, indexed, broadcast, resolved_out
    )


def wan_final_adaln_norm(
    x: torch.Tensor,
    temb: torch.Tensor,
    scale_shift_table: torch.Tensor,
    *,
    index: torch.Tensor | None = None,
    eps: float = 1e-6,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Diffusers-matching Wan final output norm (FP32 LayerNorm, BF16 shift and 1+scale)."""
    resolved_out = torch.bfloat16 if out_dtype is None else out_dtype
    if resolved_out not in (torch.bfloat16, torch.float32):
        raise TypeError(f"out_dtype must be bfloat16 or float32, got {resolved_out}")
    indexed, broadcast = validate_wan_final_adaln_norm(
        x, temb, scale_shift_table, index=index, eps=eps
    )
    _require_cuda(x, temb, scale_shift_table)
    return _WanFinalAdaLNNormFn.apply(
        x, temb, scale_shift_table, index, indexed, broadcast, eps, True, resolved_out
    )


class WanBlockAdaLNOp:
    op_class = "elementwise"
    kernel_id = "rl_engine.backends.shared.triton.norm.wan_adaln_gate._block_adaln_fwd_kernel"

    def __call__(
        self,
        x,
        time_proj,
        scale_shift_table,
        *,
        slot=0,
        index=None,
        eps=1e-6,
        out_dtype=None,
        check_range=True,
    ):
        return wan_adaln_modulate(
            x,
            time_proj,
            scale_shift_table,
            slot=slot,
            index=index,
            eps=eps,
            out_dtype=out_dtype,
            check_range=check_range,
        )


class WanGatedResidualOp:
    op_class = "elementwise"
    kernel_id = "rl_engine.backends.shared.triton.norm.wan_adaln_gate._gated_residual_fwd_kernel"

    def __call__(self, residual, branch_out, gate, *, index=None, out_dtype=None):
        return wan_gated_residual(residual, branch_out, gate, index=index, out_dtype=out_dtype)


class WanFinalAdaLNOutOp:
    op_class = "elementwise"
    kernel_id = "rl_engine.backends.shared.triton.norm.wan_adaln_gate._final_adaln_fwd_kernel"

    def __call__(self, x, temb, scale_shift_table, *, index=None, eps=1e-6, out_dtype=None):
        return wan_final_adaln_norm(
            x, temb, scale_shift_table, index=index, eps=eps, out_dtype=out_dtype
        )


__all__ = [
    "CONTRACT",
    "WanBlockAdaLNOp",
    "WanFinalAdaLNOutOp",
    "WanGatedResidualOp",
    "wan_adaln_modulate",
    "wan_block_modulation",
    "wan_final_adaln_norm",
    "wan_gated_residual",
]
