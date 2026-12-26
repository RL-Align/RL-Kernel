# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Single-launch binary-search Triton kernels for MAGI-2 routed experts (RFC #1114 row 15).

Design mirrors ``flash_mh_moe`` while keeping strict zero-atomic determinism and
B200-safe tensor memory (``BLOCK_T = 64``):
- Native 3-tensor weight layout: ``w_gate`` ``(E, H, I)``, ``w_up`` ``(E, H, I)``,
  ``w_down`` ``(E, I, H)`` (no conversion or interleaving required).
- One launch processes ALL ``E`` experts (e.g. ``E = 3072``): each program maps
  its token tile ``pid_t`` to ``(expert_id, local_tile_idx)`` via an in-register
  binary search over GPU-computed ``tile_offsets`` (``O(log2 E)``).
- Forward fuses ``gate = x @ w_gate[e]`` and ``up = x @ w_up[e]`` in FP32
  registers directly into FP32 SwiGLU7 with a **single** cast to BF16 (matching
  the official kernel's rounding order and avoiding intermediate HBM traffic).
- Backward recomputes ``gate_fp32``/``up_fp32`` inside the fused ``dact`` kernel
  (avoiding ~84 GB saved activations at 8.3M routed rows) and computes ``dw_*``
  with one program per ``(expert, output_tile)`` in ascending row order
  (zero atomics, bitwise repeatable, and skips empty experts).
- Uses ``int64`` offsets for activation tensors so ``8.3M × 1280``+ elements
  never overflow 32-bit addressing.
"""

from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except Exception:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    HAS_TRITON = False

# B200-safe tile size along the routed-token axis.
BLOCK_T = 64
BLOCK_I_FWD = 64
BLOCK_H_FWD = 64
BLOCK_K_H = 32
BLOCK_K_I = 64
BLOCK_M_DW = 64
BLOCK_N_DW = 64

if HAS_TRITON:

    @triton.jit
    def _swiglu7_split_fwd(g, u, ALPHA: tl.constexpr, LIMIT: tl.constexpr):
        g_c = tl.minimum(g, LIMIT)
        u_c = tl.minimum(tl.maximum(u, -LIMIT), LIMIT)
        return (g_c * tl.sigmoid(ALPHA * g_c)) * (u_c + 1.0)

    @triton.jit
    def _swiglu7_split_bwd(g, u, dy, ALPHA: tl.constexpr, LIMIT: tl.constexpr):
        """Exact FP32 SwiGLU7 backward with inclusive ±limit boundaries (matches PR #1390)."""
        g_c = tl.minimum(g, LIMIT)
        u_c = tl.minimum(tl.maximum(u, -LIMIT), LIMIT)
        sig = tl.sigmoid(ALPHA * g_c)
        out_g = g_c * sig
        d_out_g = dy * (u_c + 1.0)
        dg_c = d_out_g * (sig + out_g * ALPHA * (1.0 - sig))
        du_c = dy * out_g
        dg = tl.where(g <= LIMIT, dg_c, 0.0)
        du = tl.where((u >= -LIMIT) & (u <= LIMIT), du_c, 0.0)
        return dg, du

    @triton.jit
    def _find_expert(pid_t, tile_offsets_ptr, num_experts):
        """Binary search expert ``e`` with ``tile_offsets[e] <= pid_t < tile_offsets[e+1]``."""
        lo = 0
        hi = num_experts
        while lo + 1 < hi:
            mid = (lo + hi) >> 1
            if tl.load(tile_offsets_ptr + mid) <= pid_t:
                lo = mid
            else:
                hi = mid
        return lo

    @triton.jit
    def _swiglu7_split_elem_bwd_kernel(
        gate_ptr,
        up_ptr,
        dy_ptr,
        dg_ptr,
        du_ptr,
        numel,
        ALPHA: tl.constexpr,
        LIMIT: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        idx = pid * BLOCK + tl.arange(0, BLOCK)
        mask = idx < numel
        g = tl.load(gate_ptr + idx, mask=mask, other=0.0).to(tl.float32)
        u = tl.load(up_ptr + idx, mask=mask, other=0.0).to(tl.float32)
        dy = tl.load(dy_ptr + idx, mask=mask, other=0.0).to(tl.float32)
        dg, du = _swiglu7_split_bwd(g, u, dy, ALPHA, LIMIT)
        tl.store(dg_ptr + idx, dg.to(dg_ptr.dtype.element_ty), mask=mask)
        tl.store(du_ptr + idx, du.to(du_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _routed_gate_up_swiglu7_fwd_kernel(
        x_ptr,
        w_gate_ptr,
        w_up_ptr,
        act_ptr,
        expert_offsets_ptr,
        tile_offsets_ptr,
        num_experts,
        H,
        I,
        stride_xm,
        stride_xh,
        stride_wge,
        stride_wgh,
        stride_wgi,
        stride_wue,
        stride_wuh,
        stride_wui,
        stride_am,
        stride_ai,
        ALPHA: tl.constexpr,
        LIMIT: tl.constexpr,
        BLOCK_T_C: tl.constexpr,
        BLOCK_I_C: tl.constexpr,
        BLOCK_K_C: tl.constexpr,
        DIVISIBLE_H: tl.constexpr,
        DIVISIBLE_I: tl.constexpr,
    ):
        pid_t = tl.program_id(0)
        pid_i = tl.program_id(1)
        e = _find_expert(pid_t, tile_offsets_ptr, num_experts)
        e_row_start = tl.load(expert_offsets_ptr + e).to(tl.int64)
        e_row_end = tl.load(expert_offsets_ptr + e + 1).to(tl.int64)
        local_tile = (pid_t - tl.load(tile_offsets_ptr + e)).to(tl.int64)

        row_offs = e_row_start + local_tile * BLOCK_T_C + tl.arange(0, BLOCK_T_C).to(tl.int64)
        col_offs = (pid_i * BLOCK_I_C + tl.arange(0, BLOCK_I_C)).to(tl.int64)
        row_mask = row_offs < e_row_end
        col_mask = col_offs < I

        e64 = e.to(tl.int64)
        wg_base = w_gate_ptr + e64 * stride_wge
        wu_base = w_up_ptr + e64 * stride_wue

        g_acc = tl.zeros((BLOCK_T_C, BLOCK_I_C), dtype=tl.float32)
        u_acc = tl.zeros((BLOCK_T_C, BLOCK_I_C), dtype=tl.float32)
        for k0 in range(0, H, BLOCK_K_C):
            ok = (k0 + tl.arange(0, BLOCK_K_C)).to(tl.int64)
            if DIVISIBLE_H:
                x_tile = tl.load(
                    x_ptr + row_offs[:, None] * stride_xm + ok[None, :] * stride_xh,
                    mask=row_mask[:, None],
                    other=0.0,
                )
            else:
                k_mask = ok < H
                x_tile = tl.load(
                    x_ptr + row_offs[:, None] * stride_xm + ok[None, :] * stride_xh,
                    mask=row_mask[:, None] & k_mask[None, :],
                    other=0.0,
                )
            if DIVISIBLE_H and DIVISIBLE_I:
                wg_tile = tl.load(
                    wg_base + ok[:, None] * stride_wgh + col_offs[None, :] * stride_wgi
                )
                wu_tile = tl.load(
                    wu_base + ok[:, None] * stride_wuh + col_offs[None, :] * stride_wui
                )
            else:
                k_mask = ok < H
                w_mask = k_mask[:, None] & col_mask[None, :]
                wg_tile = tl.load(
                    wg_base + ok[:, None] * stride_wgh + col_offs[None, :] * stride_wgi,
                    mask=w_mask,
                    other=0.0,
                )
                wu_tile = tl.load(
                    wu_base + ok[:, None] * stride_wuh + col_offs[None, :] * stride_wui,
                    mask=w_mask,
                    other=0.0,
                )
            g_acc = tl.dot(x_tile, wg_tile, acc=g_acc, out_dtype=tl.float32)
            u_acc = tl.dot(x_tile, wu_tile, acc=u_acc, out_dtype=tl.float32)

        act = _swiglu7_split_fwd(g_acc, u_acc, ALPHA, LIMIT)
        out_mask = row_mask[:, None] if DIVISIBLE_I else (row_mask[:, None] & col_mask[None, :])
        tl.store(
            act_ptr + row_offs[:, None] * stride_am + col_offs[None, :] * stride_ai,
            act.to(act_ptr.dtype.element_ty),
            mask=out_mask,
        )

    @triton.jit
    def _routed_down_fwd_kernel(
        act_ptr,
        w_down_ptr,
        out_ptr,
        expert_offsets_ptr,
        tile_offsets_ptr,
        num_experts,
        I,
        H,
        stride_am,
        stride_ai,
        stride_wde,
        stride_wdi,
        stride_wdh,
        stride_om,
        stride_oh,
        BLOCK_T_C: tl.constexpr,
        BLOCK_H_C: tl.constexpr,
        BLOCK_K_C: tl.constexpr,
        DIVISIBLE_I: tl.constexpr,
        DIVISIBLE_H: tl.constexpr,
    ):
        pid_t = tl.program_id(0)
        pid_h = tl.program_id(1)
        e = _find_expert(pid_t, tile_offsets_ptr, num_experts)
        e_row_start = tl.load(expert_offsets_ptr + e).to(tl.int64)
        e_row_end = tl.load(expert_offsets_ptr + e + 1).to(tl.int64)
        local_tile = (pid_t - tl.load(tile_offsets_ptr + e)).to(tl.int64)

        row_offs = e_row_start + local_tile * BLOCK_T_C + tl.arange(0, BLOCK_T_C).to(tl.int64)
        col_offs = (pid_h * BLOCK_H_C + tl.arange(0, BLOCK_H_C)).to(tl.int64)
        row_mask = row_offs < e_row_end
        col_mask = col_offs < H

        wd_base = w_down_ptr + e.to(tl.int64) * stride_wde
        acc = tl.zeros((BLOCK_T_C, BLOCK_H_C), dtype=tl.float32)
        for k0 in range(0, I, BLOCK_K_C):
            ok = (k0 + tl.arange(0, BLOCK_K_C)).to(tl.int64)
            if DIVISIBLE_I:
                a_tile = tl.load(
                    act_ptr + row_offs[:, None] * stride_am + ok[None, :] * stride_ai,
                    mask=row_mask[:, None],
                    other=0.0,
                )
            else:
                k_mask = ok < I
                a_tile = tl.load(
                    act_ptr + row_offs[:, None] * stride_am + ok[None, :] * stride_ai,
                    mask=row_mask[:, None] & k_mask[None, :],
                    other=0.0,
                )
            if DIVISIBLE_I and DIVISIBLE_H:
                wd_tile = tl.load(
                    wd_base + ok[:, None] * stride_wdi + col_offs[None, :] * stride_wdh
                )
            else:
                k_mask = ok < I
                wd_tile = tl.load(
                    wd_base + ok[:, None] * stride_wdi + col_offs[None, :] * stride_wdh,
                    mask=k_mask[:, None] & col_mask[None, :],
                    other=0.0,
                )
            acc = tl.dot(a_tile, wd_tile, acc=acc, out_dtype=tl.float32)

        out_mask = row_mask[:, None] if DIVISIBLE_H else (row_mask[:, None] & col_mask[None, :])
        tl.store(
            out_ptr + row_offs[:, None] * stride_om + col_offs[None, :] * stride_oh,
            acc.to(out_ptr.dtype.element_ty),
            mask=out_mask,
        )

    @triton.jit
    def _routed_dact_bwd_kernel(
        x_ptr,
        dy_ptr,
        w_gate_ptr,
        w_up_ptr,
        w_down_ptr,
        d_gate_ptr,
        d_up_ptr,
        expert_offsets_ptr,
        tile_offsets_ptr,
        num_experts,
        H,
        I,
        stride_xm,
        stride_xh,
        stride_dym,
        stride_dyh,
        stride_wge,
        stride_wgh,
        stride_wgi,
        stride_wue,
        stride_wuh,
        stride_wui,
        stride_wde,
        stride_wdi,
        stride_wdh,
        stride_dgm,
        stride_dgi,
        stride_dum,
        stride_dui,
        ALPHA: tl.constexpr,
        LIMIT: tl.constexpr,
        BLOCK_T_C: tl.constexpr,
        BLOCK_I_C: tl.constexpr,
        BLOCK_K_C: tl.constexpr,
        DIVISIBLE_H: tl.constexpr,
        DIVISIBLE_I: tl.constexpr,
    ):
        """Recompute FP32 gate/up + compute d_act = dy @ w_down^T -> SwiGLU7 bwd in one launch."""
        pid_t = tl.program_id(0)
        pid_i = tl.program_id(1)
        e = _find_expert(pid_t, tile_offsets_ptr, num_experts)
        e_row_start = tl.load(expert_offsets_ptr + e).to(tl.int64)
        e_row_end = tl.load(expert_offsets_ptr + e + 1).to(tl.int64)
        local_tile = (pid_t - tl.load(tile_offsets_ptr + e)).to(tl.int64)

        row_offs = e_row_start + local_tile * BLOCK_T_C + tl.arange(0, BLOCK_T_C).to(tl.int64)
        col_offs = (pid_i * BLOCK_I_C + tl.arange(0, BLOCK_I_C)).to(tl.int64)
        row_mask = row_offs < e_row_end
        col_mask = col_offs < I

        e64 = e.to(tl.int64)
        wg_base = w_gate_ptr + e64 * stride_wge
        wu_base = w_up_ptr + e64 * stride_wue
        wd_base = w_down_ptr + e64 * stride_wde

        g_acc = tl.zeros((BLOCK_T_C, BLOCK_I_C), dtype=tl.float32)
        u_acc = tl.zeros((BLOCK_T_C, BLOCK_I_C), dtype=tl.float32)
        dact_acc = tl.zeros((BLOCK_T_C, BLOCK_I_C), dtype=tl.float32)
        for k0 in range(0, H, BLOCK_K_C):
            ok = (k0 + tl.arange(0, BLOCK_K_C)).to(tl.int64)
            if DIVISIBLE_H:
                x_tile = tl.load(
                    x_ptr + row_offs[:, None] * stride_xm + ok[None, :] * stride_xh,
                    mask=row_mask[:, None],
                    other=0.0,
                )
                dy_tile = tl.load(
                    dy_ptr + row_offs[:, None] * stride_dym + ok[None, :] * stride_dyh,
                    mask=row_mask[:, None],
                    other=0.0,
                )
            else:
                k_mask = ok < H
                rm = row_mask[:, None] & k_mask[None, :]
                x_tile = tl.load(
                    x_ptr + row_offs[:, None] * stride_xm + ok[None, :] * stride_xh,
                    mask=rm,
                    other=0.0,
                )
                dy_tile = tl.load(
                    dy_ptr + row_offs[:, None] * stride_dym + ok[None, :] * stride_dyh,
                    mask=rm,
                    other=0.0,
                )
            if DIVISIBLE_H and DIVISIBLE_I:
                wg_tile = tl.load(
                    wg_base + ok[:, None] * stride_wgh + col_offs[None, :] * stride_wgi
                )
                wu_tile = tl.load(
                    wu_base + ok[:, None] * stride_wuh + col_offs[None, :] * stride_wui
                )
                wdt_tile = tl.load(
                    wd_base + col_offs[None, :] * stride_wdi + ok[:, None] * stride_wdh
                )
            else:
                k_mask = ok < H
                wm = k_mask[:, None] & col_mask[None, :]
                wg_tile = tl.load(
                    wg_base + ok[:, None] * stride_wgh + col_offs[None, :] * stride_wgi,
                    mask=wm,
                    other=0.0,
                )
                wu_tile = tl.load(
                    wu_base + ok[:, None] * stride_wuh + col_offs[None, :] * stride_wui,
                    mask=wm,
                    other=0.0,
                )
                wdt_tile = tl.load(
                    wd_base + col_offs[None, :] * stride_wdi + ok[:, None] * stride_wdh,
                    mask=wm,
                    other=0.0,
                )
            g_acc = tl.dot(x_tile, wg_tile, acc=g_acc, out_dtype=tl.float32)
            u_acc = tl.dot(x_tile, wu_tile, acc=u_acc, out_dtype=tl.float32)
            dact_acc = tl.dot(dy_tile, wdt_tile, acc=dact_acc, out_dtype=tl.float32)

        dg, du = _swiglu7_split_bwd(g_acc, u_acc, dact_acc, ALPHA, LIMIT)
        out_mask = row_mask[:, None] if DIVISIBLE_I else (row_mask[:, None] & col_mask[None, :])
        tl.store(
            d_gate_ptr + row_offs[:, None] * stride_dgm + col_offs[None, :] * stride_dgi,
            dg.to(d_gate_ptr.dtype.element_ty),
            mask=out_mask,
        )
        tl.store(
            d_up_ptr + row_offs[:, None] * stride_dum + col_offs[None, :] * stride_dui,
            du.to(d_up_ptr.dtype.element_ty),
            mask=out_mask,
        )

    @triton.jit
    def _routed_dx_bwd_kernel(
        d_gate_ptr,
        d_up_ptr,
        w_gate_ptr,
        w_up_ptr,
        dx_ptr,
        expert_offsets_ptr,
        tile_offsets_ptr,
        num_experts,
        I,
        H,
        stride_dgm,
        stride_dgi,
        stride_dum,
        stride_dui,
        stride_wge,
        stride_wgh,
        stride_wgi,
        stride_wue,
        stride_wuh,
        stride_wui,
        stride_dxm,
        stride_dxh,
        BLOCK_T_C: tl.constexpr,
        BLOCK_H_C: tl.constexpr,
        BLOCK_K_C: tl.constexpr,
        DIVISIBLE_I: tl.constexpr,
        DIVISIBLE_H: tl.constexpr,
    ):
        """Compute dx = d_gate @ w_gate[e]^T + d_up @ w_up[e]^T in one launch."""
        pid_t = tl.program_id(0)
        pid_h = tl.program_id(1)
        e = _find_expert(pid_t, tile_offsets_ptr, num_experts)
        e_row_start = tl.load(expert_offsets_ptr + e).to(tl.int64)
        e_row_end = tl.load(expert_offsets_ptr + e + 1).to(tl.int64)
        local_tile = (pid_t - tl.load(tile_offsets_ptr + e)).to(tl.int64)

        row_offs = e_row_start + local_tile * BLOCK_T_C + tl.arange(0, BLOCK_T_C).to(tl.int64)
        col_offs = (pid_h * BLOCK_H_C + tl.arange(0, BLOCK_H_C)).to(tl.int64)
        row_mask = row_offs < e_row_end
        col_mask = col_offs < H

        e64 = e.to(tl.int64)
        wg_base = w_gate_ptr + e64 * stride_wge
        wu_base = w_up_ptr + e64 * stride_wue
        acc_g = tl.zeros((BLOCK_T_C, BLOCK_H_C), dtype=tl.float32)
        acc_u = tl.zeros((BLOCK_T_C, BLOCK_H_C), dtype=tl.float32)
        for k0 in range(0, I, BLOCK_K_C):
            ok = (k0 + tl.arange(0, BLOCK_K_C)).to(tl.int64)
            if DIVISIBLE_I:
                dg_tile = tl.load(
                    d_gate_ptr + row_offs[:, None] * stride_dgm + ok[None, :] * stride_dgi,
                    mask=row_mask[:, None],
                    other=0.0,
                )
                du_tile = tl.load(
                    d_up_ptr + row_offs[:, None] * stride_dum + ok[None, :] * stride_dui,
                    mask=row_mask[:, None],
                    other=0.0,
                )
            else:
                k_mask = ok < I
                rm = row_mask[:, None] & k_mask[None, :]
                dg_tile = tl.load(
                    d_gate_ptr + row_offs[:, None] * stride_dgm + ok[None, :] * stride_dgi,
                    mask=rm,
                    other=0.0,
                )
                du_tile = tl.load(
                    d_up_ptr + row_offs[:, None] * stride_dum + ok[None, :] * stride_dui,
                    mask=rm,
                    other=0.0,
                )
            if DIVISIBLE_I and DIVISIBLE_H:
                wgt_tile = tl.load(
                    wg_base + col_offs[None, :] * stride_wgh + ok[:, None] * stride_wgi
                )
                wut_tile = tl.load(
                    wu_base + col_offs[None, :] * stride_wuh + ok[:, None] * stride_wui
                )
            else:
                k_mask = ok < I
                wm = k_mask[:, None] & col_mask[None, :]
                wgt_tile = tl.load(
                    wg_base + col_offs[None, :] * stride_wgh + ok[:, None] * stride_wgi,
                    mask=wm,
                    other=0.0,
                )
                wut_tile = tl.load(
                    wu_base + col_offs[None, :] * stride_wuh + ok[:, None] * stride_wui,
                    mask=wm,
                    other=0.0,
                )
            acc_g = tl.dot(dg_tile, wgt_tile, acc=acc_g, out_dtype=tl.float32)
            acc_u = tl.dot(du_tile, wut_tile, acc=acc_u, out_dtype=tl.float32)

        acc = acc_g + acc_u

        out_mask = row_mask[:, None] if DIVISIBLE_H else (row_mask[:, None] & col_mask[None, :])
        tl.store(
            dx_ptr + row_offs[:, None] * stride_dxm + col_offs[None, :] * stride_dxh,
            acc.to(dx_ptr.dtype.element_ty),
            mask=out_mask,
        )

    @triton.jit
    def _routed_dw_down_bwd_kernel(
        act_ptr,
        dy_ptr,
        dw_down_ptr,
        expert_offsets_ptr,
        I,
        H,
        stride_am,
        stride_ai,
        stride_dym,
        stride_dyh,
        stride_wde,
        stride_wdi,
        stride_wdh,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K_T: tl.constexpr,
        DIVISIBLE_I: tl.constexpr,
        DIVISIBLE_H: tl.constexpr,
    ):
        """Zero-atomic dw_down[e] = act_e^T @ dy_e in ascending row order."""
        e = tl.program_id(0).to(tl.int64)
        pid_m = tl.program_id(1).to(tl.int64)
        pid_n = tl.program_id(2).to(tl.int64)
        row_start = tl.load(expert_offsets_ptr + e).to(tl.int64)
        row_end = tl.load(expert_offsets_ptr + e + 1).to(tl.int64)

        om = pid_m * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
        on = pid_n * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
        m_mask = om < I
        n_mask = on < H

        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for t0 in range(row_start, row_end, BLOCK_K_T):
            ot = t0 + tl.arange(0, BLOCK_K_T).to(tl.int64)
            t_mask = ot < row_end
            if DIVISIBLE_I:
                at_tile = tl.load(
                    act_ptr + ot[None, :] * stride_am + om[:, None] * stride_ai,
                    mask=t_mask[None, :],
                    other=0.0,
                )
            else:
                at_tile = tl.load(
                    act_ptr + ot[None, :] * stride_am + om[:, None] * stride_ai,
                    mask=m_mask[:, None] & t_mask[None, :],
                    other=0.0,
                )
            if DIVISIBLE_H:
                dy_tile = tl.load(
                    dy_ptr + ot[:, None] * stride_dym + on[None, :] * stride_dyh,
                    mask=t_mask[:, None],
                    other=0.0,
                )
            else:
                dy_tile = tl.load(
                    dy_ptr + ot[:, None] * stride_dym + on[None, :] * stride_dyh,
                    mask=t_mask[:, None] & n_mask[None, :],
                    other=0.0,
                )
            acc = tl.dot(at_tile, dy_tile, acc=acc, out_dtype=tl.float32)

        out_base = dw_down_ptr + e * stride_wde
        if DIVISIBLE_I and DIVISIBLE_H:
            tl.store(
                out_base + om[:, None] * stride_wdi + on[None, :] * stride_wdh,
                acc.to(dw_down_ptr.dtype.element_ty),
            )
        else:
            tl.store(
                out_base + om[:, None] * stride_wdi + on[None, :] * stride_wdh,
                acc.to(dw_down_ptr.dtype.element_ty),
                mask=m_mask[:, None] & n_mask[None, :],
            )

    @triton.jit
    def _routed_dw_gate_up_bwd_kernel(
        x_ptr,
        d_gate_ptr,
        d_up_ptr,
        dw_gate_ptr,
        dw_up_ptr,
        expert_offsets_ptr,
        H,
        I,
        stride_xm,
        stride_xh,
        stride_dgm,
        stride_dgi,
        stride_dum,
        stride_dui,
        stride_wge,
        stride_wgh,
        stride_wgi,
        stride_wue,
        stride_wuh,
        stride_wui,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K_T: tl.constexpr,
        DIVISIBLE_H: tl.constexpr,
        DIVISIBLE_I: tl.constexpr,
    ):
        """Fused zero-atomic dw_gate[e], dw_up[e] = x_e^T @ (dg_e, du_e) in ascending order."""
        e = tl.program_id(0).to(tl.int64)
        pid_m = tl.program_id(1).to(tl.int64)
        pid_n = tl.program_id(2).to(tl.int64)
        row_start = tl.load(expert_offsets_ptr + e).to(tl.int64)
        row_end = tl.load(expert_offsets_ptr + e + 1).to(tl.int64)

        om = pid_m * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
        on = pid_n * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
        m_mask = om < H
        n_mask = on < I

        acc_g = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        acc_u = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for t0 in range(row_start, row_end, BLOCK_K_T):
            ot = t0 + tl.arange(0, BLOCK_K_T).to(tl.int64)
            t_mask = ot < row_end
            if DIVISIBLE_H:
                xt_tile = tl.load(
                    x_ptr + ot[None, :] * stride_xm + om[:, None] * stride_xh,
                    mask=t_mask[None, :],
                    other=0.0,
                )
            else:
                xt_tile = tl.load(
                    x_ptr + ot[None, :] * stride_xm + om[:, None] * stride_xh,
                    mask=m_mask[:, None] & t_mask[None, :],
                    other=0.0,
                )
            if DIVISIBLE_I:
                dg_tile = tl.load(
                    d_gate_ptr + ot[:, None] * stride_dgm + on[None, :] * stride_dgi,
                    mask=t_mask[:, None],
                    other=0.0,
                )
                du_tile = tl.load(
                    d_up_ptr + ot[:, None] * stride_dum + on[None, :] * stride_dui,
                    mask=t_mask[:, None],
                    other=0.0,
                )
            else:
                rm = t_mask[:, None] & n_mask[None, :]
                dg_tile = tl.load(
                    d_gate_ptr + ot[:, None] * stride_dgm + on[None, :] * stride_dgi,
                    mask=rm,
                    other=0.0,
                )
                du_tile = tl.load(
                    d_up_ptr + ot[:, None] * stride_dum + on[None, :] * stride_dui,
                    mask=rm,
                    other=0.0,
                )
            acc_g = tl.dot(xt_tile, dg_tile, acc=acc_g, out_dtype=tl.float32)
            acc_u = tl.dot(xt_tile, du_tile, acc=acc_u, out_dtype=tl.float32)

        wg_base = dw_gate_ptr + e * stride_wge
        wu_base = dw_up_ptr + e * stride_wue
        if DIVISIBLE_H and DIVISIBLE_I:
            tl.store(
                wg_base + om[:, None] * stride_wgh + on[None, :] * stride_wgi,
                acc_g.to(dw_gate_ptr.dtype.element_ty),
            )
            tl.store(
                wu_base + om[:, None] * stride_wuh + on[None, :] * stride_wui,
                acc_u.to(dw_up_ptr.dtype.element_ty),
            )
        else:
            out_mask = m_mask[:, None] & n_mask[None, :]
            tl.store(
                wg_base + om[:, None] * stride_wgh + on[None, :] * stride_wgi,
                acc_g.to(dw_gate_ptr.dtype.element_ty),
                mask=out_mask,
            )
            tl.store(
                wu_base + om[:, None] * stride_wuh + on[None, :] * stride_wui,
                acc_u.to(dw_up_ptr.dtype.element_ty),
                mask=out_mask,
            )


def build_tile_offsets(
    expert_offsets: torch.Tensor, block_t: int = BLOCK_T
) -> tuple[torch.Tensor, int]:
    """Build per-expert tile offsets on GPU and return ``(tile_offsets, total_tiles)``."""
    counts = expert_offsets[1:] - expert_offsets[:-1]
    tiles = (counts + (block_t - 1)) // block_t
    tile_offsets = torch.zeros(
        expert_offsets.shape, device=expert_offsets.device, dtype=torch.int32
    )
    tile_offsets[1:] = torch.cumsum(tiles.to(torch.int32), dim=0, dtype=torch.int32)
    total_tiles = int(tile_offsets[-1].item())
    return tile_offsets, total_tiles


def swiglu7_split_bwd_fp32(
    gate: torch.Tensor,
    up: torch.Tensor,
    dy: torch.Tensor,
    *,
    alpha: float,
    limit: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Standalone FP32 split SwiGLU7 backward (used for exact ±7 boundary testing)."""
    if not HAS_TRITON:
        raise RuntimeError("triton is required for MAGI-2 routed_expert_swiglu7")
    dg = torch.empty_like(gate, dtype=torch.float32)
    du = torch.empty_like(up, dtype=torch.float32)
    numel = gate.numel()
    if numel == 0:
        return dg, du
    block = 1024
    with torch.cuda.device(gate.device):
        _swiglu7_split_elem_bwd_kernel[(triton.cdiv(numel, block),)](
            gate,
            up,
            dy,
            dg,
            du,
            numel,
            ALPHA=float(alpha),
            LIMIT=float(limit),
            BLOCK=block,
            num_warps=4,
            enable_fp_fusion=False,
        )
    return dg, du


def routed_expert_swiglu7_fwd(
    x: torch.Tensor,
    expert_offsets: torch.Tensor,
    tile_offsets: torch.Tensor,
    total_tiles: int,
    w_gate: torch.Tensor,
    w_up: torch.Tensor,
    w_down: torch.Tensor,
    *,
    alpha: float,
    limit: float,
    out_dtype: torch.dtype,
    block_t: int = BLOCK_T,
    block_i: int = BLOCK_I_FWD,
    block_h: int = BLOCK_H_FWD,
    num_warps: int = 4,
    num_stages: int = 4,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Launch fused gate+up+SwiGLU7 and down projection across all experts in 2 launches."""
    if not HAS_TRITON:
        raise RuntimeError("triton is required for MAGI-2 routed_expert_swiglu7")
    n_routed, hidden = x.shape
    num_experts, _, inter = w_gate.shape
    act = torch.empty((n_routed, inter), device=x.device, dtype=torch.bfloat16)
    out = torch.empty((n_routed, hidden), device=x.device, dtype=out_dtype)
    if n_routed == 0 or total_tiles == 0:
        return out, act
    div_h = hidden % BLOCK_K_H == 0 and hidden % block_h == 0
    div_i = inter % BLOCK_K_I == 0 and inter % block_i == 0
    with torch.cuda.device(x.device):
        _routed_gate_up_swiglu7_fwd_kernel[(total_tiles, triton.cdiv(inter, block_i))](
            x,
            w_gate,
            w_up,
            act,
            expert_offsets,
            tile_offsets,
            num_experts,
            hidden,
            inter,
            x.stride(0),
            x.stride(1),
            w_gate.stride(0),
            w_gate.stride(1),
            w_gate.stride(2),
            w_up.stride(0),
            w_up.stride(1),
            w_up.stride(2),
            act.stride(0),
            act.stride(1),
            ALPHA=float(alpha),
            LIMIT=float(limit),
            BLOCK_T_C=block_t,
            BLOCK_I_C=block_i,
            BLOCK_K_C=BLOCK_K_H,
            DIVISIBLE_H=div_h,
            DIVISIBLE_I=div_i,
            num_warps=num_warps,
            num_stages=num_stages,
            enable_fp_fusion=False,
        )
        _routed_down_fwd_kernel[(total_tiles, triton.cdiv(hidden, block_h))](
            act,
            w_down,
            out,
            expert_offsets,
            tile_offsets,
            num_experts,
            inter,
            hidden,
            act.stride(0),
            act.stride(1),
            w_down.stride(0),
            w_down.stride(1),
            w_down.stride(2),
            out.stride(0),
            out.stride(1),
            BLOCK_T_C=block_t,
            BLOCK_H_C=block_h,
            BLOCK_K_C=BLOCK_K_I,
            DIVISIBLE_I=div_i,
            DIVISIBLE_H=div_h,
            num_warps=num_warps,
            num_stages=num_stages,
            enable_fp_fusion=False,
        )
    return out, act


def routed_expert_swiglu7_bwd(
    x: torch.Tensor,
    act: torch.Tensor,
    dy: torch.Tensor,
    expert_offsets: torch.Tensor,
    tile_offsets: torch.Tensor,
    total_tiles: int,
    w_gate: torch.Tensor,
    w_up: torch.Tensor,
    w_down: torch.Tensor,
    *,
    alpha: float,
    limit: float,
    need_x: bool,
    need_gate: bool,
    need_up: bool,
    need_down: bool,
) -> tuple[
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
]:
    """Zero-atomic single-launch-per-stage backward across all experts."""
    if not HAS_TRITON:
        raise RuntimeError("triton is required for MAGI-2 routed_expert_swiglu7")
    n_routed, hidden = x.shape
    num_experts, _, inter = w_gate.shape
    dx = torch.empty_like(x) if need_x else None
    dw_gate = torch.zeros_like(w_gate) if need_gate else None
    dw_up = torch.zeros_like(w_up) if need_up else None
    dw_down = torch.zeros_like(w_down) if need_down else None
    if n_routed == 0 or total_tiles == 0:
        return dx, dw_gate, dw_up, dw_down

    dy_b = dy if dy.dtype == torch.bfloat16 else dy.to(torch.bfloat16)
    div_h = hidden % BLOCK_K_H == 0 and hidden % BLOCK_H_FWD == 0 and hidden % BLOCK_M_DW == 0
    div_i = inter % BLOCK_K_I == 0 and inter % BLOCK_I_FWD == 0 and inter % BLOCK_N_DW == 0

    with torch.cuda.device(x.device):
        if need_down and dw_down is not None:
            _routed_dw_down_bwd_kernel[
                (num_experts, triton.cdiv(inter, BLOCK_M_DW), triton.cdiv(hidden, BLOCK_N_DW))
            ](
                act,
                dy_b,
                dw_down,
                expert_offsets,
                inter,
                hidden,
                act.stride(0),
                act.stride(1),
                dy_b.stride(0),
                dy_b.stride(1),
                dw_down.stride(0),
                dw_down.stride(1),
                dw_down.stride(2),
                BLOCK_M=BLOCK_M_DW,
                BLOCK_N=BLOCK_N_DW,
                BLOCK_K_T=BLOCK_T,
                DIVISIBLE_I=div_i,
                DIVISIBLE_H=div_h,
                num_warps=4,
                num_stages=3,
                enable_fp_fusion=False,
            )

        if need_x or need_gate or need_up:
            d_gate = torch.empty((n_routed, inter), device=x.device, dtype=torch.bfloat16)
            d_up = torch.empty((n_routed, inter), device=x.device, dtype=torch.bfloat16)
            _routed_dact_bwd_kernel[(total_tiles, triton.cdiv(inter, BLOCK_I_FWD))](
                x,
                dy_b,
                w_gate,
                w_up,
                w_down,
                d_gate,
                d_up,
                expert_offsets,
                tile_offsets,
                num_experts,
                hidden,
                inter,
                x.stride(0),
                x.stride(1),
                dy_b.stride(0),
                dy_b.stride(1),
                w_gate.stride(0),
                w_gate.stride(1),
                w_gate.stride(2),
                w_up.stride(0),
                w_up.stride(1),
                w_up.stride(2),
                w_down.stride(0),
                w_down.stride(1),
                w_down.stride(2),
                d_gate.stride(0),
                d_gate.stride(1),
                d_up.stride(0),
                d_up.stride(1),
                ALPHA=float(alpha),
                LIMIT=float(limit),
                BLOCK_T_C=BLOCK_T,
                BLOCK_I_C=BLOCK_I_FWD,
                BLOCK_K_C=BLOCK_K_H,
                DIVISIBLE_H=div_h,
                DIVISIBLE_I=div_i,
                num_warps=4,
                num_stages=3,
                enable_fp_fusion=False,
            )
            if need_x and dx is not None:
                _routed_dx_bwd_kernel[(total_tiles, triton.cdiv(hidden, BLOCK_H_FWD))](
                    d_gate,
                    d_up,
                    w_gate,
                    w_up,
                    dx,
                    expert_offsets,
                    tile_offsets,
                    num_experts,
                    inter,
                    hidden,
                    d_gate.stride(0),
                    d_gate.stride(1),
                    d_up.stride(0),
                    d_up.stride(1),
                    w_gate.stride(0),
                    w_gate.stride(1),
                    w_gate.stride(2),
                    w_up.stride(0),
                    w_up.stride(1),
                    w_up.stride(2),
                    dx.stride(0),
                    dx.stride(1),
                    BLOCK_T_C=BLOCK_T,
                    BLOCK_H_C=BLOCK_H_FWD,
                    BLOCK_K_C=BLOCK_K_I,
                    DIVISIBLE_I=div_i,
                    DIVISIBLE_H=div_h,
                    num_warps=4,
                    num_stages=3,
                    enable_fp_fusion=False,
                )
            if need_gate or need_up:
                dwg_out = dw_gate if dw_gate is not None else torch.empty_like(w_gate)
                dwu_out = dw_up if dw_up is not None else torch.empty_like(w_up)
                _routed_dw_gate_up_bwd_kernel[
                    (num_experts, triton.cdiv(hidden, BLOCK_M_DW), triton.cdiv(inter, BLOCK_N_DW))
                ](
                    x,
                    d_gate,
                    d_up,
                    dwg_out,
                    dwu_out,
                    expert_offsets,
                    hidden,
                    inter,
                    x.stride(0),
                    x.stride(1),
                    d_gate.stride(0),
                    d_gate.stride(1),
                    d_up.stride(0),
                    d_up.stride(1),
                    dwg_out.stride(0),
                    dwg_out.stride(1),
                    dwg_out.stride(2),
                    dwu_out.stride(0),
                    dwu_out.stride(1),
                    dwu_out.stride(2),
                    BLOCK_M=BLOCK_M_DW,
                    BLOCK_N=BLOCK_N_DW,
                    BLOCK_K_T=BLOCK_T,
                    DIVISIBLE_H=div_h,
                    DIVISIBLE_I=div_i,
                    num_warps=4,
                    num_stages=3,
                    enable_fp_fusion=False,
                )
    return dx, dw_gate, dw_up, dw_down


__all__ = [
    "BLOCK_T",
    "HAS_TRITON",
    "build_tile_offsets",
    "routed_expert_swiglu7_bwd",
    "routed_expert_swiglu7_fwd",
    "swiglu7_split_bwd_fp32",
]
