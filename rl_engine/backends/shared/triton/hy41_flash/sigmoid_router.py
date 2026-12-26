# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Deterministic Triton kernels for Hy4.1-flash 512-expert Sigmoid Top-16 router (RFC #1408 #16).

Every kernel uses pinned tile shapes (no autotuning, no split-K, no atomics,
``enable_fp_fusion=False``) and widens GEMM operands to FP32 before launch with
``input_precision="ieee"`` so Triton never silently lowers FP32 dot products to TF32.

Forward contract (per token ``t``, completely row-local -> batch- & permutation-invariant):
1. ``logits[t, e] = sum_h x_fp32[t, h] * W_fp32[e, h]`` in ascending K-tile order.
2. ``s[t, e] = sigmoid_ieee(logits[t, e])`` via precise ``libdevice.exp``.
3. ``key[t, e] = s[t, e] + bias[e]`` (``NaN -> -inf``).
4. Deterministic Top-K selection: descending ``key``, ties broken strictly by
   smallest expert ID ``e``, tracking an explicit ``alive`` mask so all ``K``
   selected IDs are strictly distinct even for degenerate all-``-inf`` rows.
5. Unbiased weights: ``w_raw[k] = s[t, ids[t, k]]`` (``NaN -> 0``);
   ``S = sum_{k=0}^{K-1} w_raw[k]`` in ascending slot order;
   ``weights[t, k] = (w_raw[k] / (S + 1e-20)) * scale`` (when ``norm_topk_prob``).
"""

from __future__ import annotations

import torch
from torch import Tensor

try:
    import triton
    import triton.language as tl
    from triton.language.extra.cuda import libdevice

    _TRITON_AVAILABLE = True
except Exception:  # pragma: no cover
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    libdevice = None  # type: ignore[assignment]
    _TRITON_AVAILABLE = False

CONTRACT = "hy41-sigmoid-top16-router-triton-v1"
LINEAR_KERNEL_ID = (
    "rl_engine.backends.shared.triton.hy41_flash.sigmoid_router._hy41_fp32_linear_kernel"
)
TOPK_FWD_KERNEL_ID = (
    "rl_engine.backends.shared.triton.hy41_flash.sigmoid_router._hy41_sigmoid_topk_fwd_kernel"
)
BWD_DZ_KERNEL_ID = (
    "rl_engine.backends.shared.triton.hy41_flash.sigmoid_router._hy41_sigmoid_topk_bwd_dz_kernel"
)
BWD_DX_KERNEL_ID = (
    "rl_engine.backends.shared.triton.hy41_flash.sigmoid_router._hy41_sigmoid_topk_bwd_dx_kernel"
)
BWD_DW_KERNEL_ID = (
    "rl_engine.backends.shared.triton.hy41_flash.sigmoid_router._hy41_fp32_dweight_kernel"
)

_NORM_EPS = 1e-20


if _TRITON_AVAILABLE:

    @triton.jit
    def _stable_sigmoid_f32(x):
        pos = 1.0 / (1.0 + libdevice.exp(-x))
        ex = libdevice.exp(x)
        neg = ex / (1.0 + ex)
        return tl.where(x >= 0.0, pos, neg)

    @triton.jit
    def _hy41_fp32_linear_kernel(
        x_ptr,
        w_ptr,
        y_ptr,
        T,
        E,
        H,
        stride_xt,
        stride_xh,
        stride_we,
        stride_wh,
        stride_yt,
        stride_ye,
        BLOCK_T: tl.constexpr,
        BLOCK_E: tl.constexpr,
        BLOCK_H: tl.constexpr,
    ):
        pid_t = tl.program_id(0)
        pid_e = tl.program_id(1)
        ot = (pid_t * BLOCK_T + tl.arange(0, BLOCK_T)).to(tl.int64)
        oe = (pid_e * BLOCK_E + tl.arange(0, BLOCK_E)).to(tl.int64)
        oh = tl.arange(0, BLOCK_H).to(tl.int64)
        t_mask = ot < T
        e_mask = oe < E
        acc = tl.zeros((BLOCK_T, BLOCK_E), dtype=tl.float32)
        for h0 in range(0, H, BLOCK_H):
            offs_h = h0 + oh
            h_mask = offs_h < H
            a = tl.load(
                x_ptr + ot[:, None] * stride_xt + offs_h[None, :] * stride_xh,
                mask=t_mask[:, None] & h_mask[None, :],
                other=0.0,
            )
            b = tl.load(
                w_ptr + oe[None, :] * stride_we + offs_h[:, None] * stride_wh,
                mask=e_mask[None, :] & h_mask[:, None],
                other=0.0,
            )
            acc = tl.dot(a, b, acc, input_precision="ieee")
        tl.store(
            y_ptr + ot[:, None] * stride_yt + oe[None, :] * stride_ye,
            acc,
            mask=t_mask[:, None] & e_mask[None, :],
        )

    @triton.jit
    def _hy41_sigmoid_topk_fwd_kernel(
        logits_ptr,
        bias_ptr,
        weights_ptr,
        ids_ptr,
        T,
        E,
        stride_lt,
        stride_le,
        scale,
        eps,
        HAS_BIAS: tl.constexpr,
        NORM_TOPK_PROB: tl.constexpr,
        TOP_K: tl.constexpr,
        BLOCK_E: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        t = tl.program_id(0).to(tl.int64)
        if t >= T:
            return
        e_offs = tl.arange(0, BLOCK_E)
        e_mask = e_offs < E
        logits = tl.load(
            logits_ptr + t * stride_lt + e_offs.to(tl.int64) * stride_le,
            mask=e_mask,
            other=0.0,
        ).to(tl.float32)
        scores = _stable_sigmoid_f32(logits)
        if HAS_BIAS:
            bias = tl.load(bias_ptr + e_offs.to(tl.int64), mask=e_mask, other=0.0).to(tl.float32)
            raw_key = scores + bias
        else:
            raw_key = scores

        neg_inf = float("-inf")
        # Map NaN keys to -inf while keeping valid ordering; alive guarantees distinct IDs.
        key_is_nan = raw_key != raw_key
        base_key = tl.where(e_mask & (~key_is_nan), raw_key, neg_inf)
        alive = e_mask

        slot_offs = tl.arange(0, BLOCK_K)
        w_vec = tl.zeros((BLOCK_K,), dtype=tl.float32)
        id_vec = tl.zeros((BLOCK_K,), dtype=tl.int32)
        total = 0.0

        for slot in range(TOP_K):
            cur_key = tl.where(alive, base_key, neg_inf)
            max_val = tl.max(cur_key, axis=0)
            is_best = alive & (cur_key == max_val)
            chosen = tl.min(tl.where(is_best, e_offs, E), axis=0)
            picked = e_offs == chosen
            alive = alive & (~picked)

            w_val = tl.sum(tl.where(picked, scores, 0.0), axis=0)
            w_val = tl.where(w_val == w_val, w_val, 0.0)
            total = total + w_val

            w_vec = tl.where(slot_offs == slot, w_val, w_vec)
            id_vec = tl.where(slot_offs == slot, chosen.to(tl.int32), id_vec)

        if NORM_TOPK_PROB:
            denom = total + eps
            out_w = (w_vec / denom) * scale
        else:
            out_w = w_vec * scale

        k_mask = slot_offs < TOP_K
        out_base = t * TOP_K + slot_offs.to(tl.int64)
        tl.store(weights_ptr + out_base, out_w, mask=k_mask)
        tl.store(ids_ptr + out_base, id_vec, mask=k_mask)

    @triton.jit
    def _hy41_sigmoid_topk_bwd_dz_kernel(
        logits_ptr,
        ids_ptr,
        d_weights_ptr,
        dz_slots_ptr,
        T,
        stride_lt,
        stride_le,
        scale,
        eps,
        NORM_TOPK_PROB: tl.constexpr,
        TOP_K: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        t = tl.program_id(0).to(tl.int64)
        if t >= T:
            return
        slot_offs = tl.arange(0, BLOCK_K)
        k_mask = slot_offs < TOP_K
        base = t * TOP_K + slot_offs.to(tl.int64)

        ids = tl.load(ids_ptr + base, mask=k_mask, other=0).to(tl.int64)
        dw_out = tl.load(d_weights_ptr + base, mask=k_mask, other=0.0).to(tl.float32)
        z = tl.load(
            logits_ptr + t * stride_lt + ids * stride_le,
            mask=k_mask,
            other=0.0,
        ).to(tl.float32)

        s = _stable_sigmoid_f32(z)
        z_finite = (z == z) & (s == s)
        w_raw = tl.where(k_mask & z_finite, s, 0.0)

        # Ascending-slot sums matching forward order exactly.
        total = 0.0
        for slot in range(TOP_K):
            total = total + tl.sum(tl.where(slot_offs == slot, w_raw, 0.0), axis=0)

        if NORM_TOPK_PROB:
            denom = total + eps
            out_w = (w_raw / denom) * scale
            g = 0.0
            for slot in range(TOP_K):
                g = g + tl.sum(tl.where(slot_offs == slot, dw_out * out_w, 0.0), axis=0)
            dw_raw = (scale * dw_out - g) / denom
        else:
            dw_raw = scale * dw_out

        dz = tl.where(k_mask & z_finite, dw_raw * s * (1.0 - s), 0.0)
        tl.store(dz_slots_ptr + base, dz, mask=k_mask)

    @triton.jit
    def _hy41_sigmoid_topk_bwd_dx_kernel(
        dz_slots_ptr,
        ids_ptr,
        w_ptr,
        dx_ptr,
        T,
        H,
        stride_we,
        stride_wh,
        stride_dxt,
        stride_dxh,
        TOP_K: tl.constexpr,
        BLOCK_H: tl.constexpr,
        OUT_BF16: tl.constexpr,
    ):
        t = tl.program_id(0).to(tl.int64)
        pid_h = tl.program_id(1)
        if t >= T:
            return
        oh = (pid_h * BLOCK_H + tl.arange(0, BLOCK_H)).to(tl.int64)
        h_mask = oh < H
        acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
        for slot in range(TOP_K):
            dz = tl.load(dz_slots_ptr + t * TOP_K + slot).to(tl.float32)
            eid = tl.load(ids_ptr + t * TOP_K + slot).to(tl.int64)
            w_row = tl.load(
                w_ptr + eid * stride_we + oh * stride_wh,
                mask=h_mask,
                other=0.0,
            ).to(tl.float32)
            acc = acc + dz * w_row
        out_val = acc.to(tl.bfloat16) if OUT_BF16 else acc
        tl.store(dx_ptr + t * stride_dxt + oh * stride_dxh, out_val, mask=h_mask)

    @triton.jit
    def _hy41_fp32_dweight_kernel(
        dz_full_ptr,
        x_ptr,
        dw_ptr,
        T,
        E,
        H,
        stride_dt,
        stride_de,
        stride_xt,
        stride_xh,
        stride_dwe,
        stride_dwh,
        BLOCK_E: tl.constexpr,
        BLOCK_H: tl.constexpr,
        BLOCK_T: tl.constexpr,
    ):
        pid_e = tl.program_id(0)
        pid_h = tl.program_id(1)
        oe = (pid_e * BLOCK_E + tl.arange(0, BLOCK_E)).to(tl.int64)
        oh = (pid_h * BLOCK_H + tl.arange(0, BLOCK_H)).to(tl.int64)
        ot = tl.arange(0, BLOCK_T).to(tl.int64)
        e_mask = oe < E
        h_mask = oh < H
        acc = tl.zeros((BLOCK_E, BLOCK_H), dtype=tl.float32)
        for t0 in range(0, T, BLOCK_T):
            offs_t = t0 + ot
            t_mask = offs_t < T
            a = tl.load(
                dz_full_ptr + offs_t[None, :] * stride_dt + oe[:, None] * stride_de,
                mask=e_mask[:, None] & t_mask[None, :],
                other=0.0,
            )
            b = tl.load(
                x_ptr + offs_t[:, None] * stride_xt + oh[None, :] * stride_xh,
                mask=t_mask[:, None] & h_mask[None, :],
                other=0.0,
            )
            acc = tl.dot(a, b, acc, input_precision="ieee")
        tl.store(
            dw_ptr + oe[:, None] * stride_dwe + oh[None, :] * stride_dwh,
            acc,
            mask=e_mask[:, None] & h_mask[None, :],
        )


def _require_triton() -> None:
    if not _TRITON_AVAILABLE:
        raise RuntimeError("Triton is required for Hy4.1-flash sigmoid router kernels")


def fp32_gate_linear_triton(x_2d: Tensor, weight: Tensor) -> Tensor:
    """Deterministic IEEE FP32 ``x_2d @ weight^T`` -> ``[T, E]`` FP32."""
    _require_triton()
    t_size, h_size = x_2d.shape
    e_size = weight.shape[0]
    out = torch.empty((t_size, e_size), device=x_2d.device, dtype=torch.float32)
    if t_size == 0 or e_size == 0:
        return out
    x_f32 = x_2d.to(torch.float32).contiguous()
    w_f32 = weight.to(torch.float32).contiguous()
    block_t, block_e, block_h = 32, 64, 32
    grid = (triton.cdiv(t_size, block_t), triton.cdiv(e_size, block_e))
    with torch.cuda.device(x_2d.device):
        _hy41_fp32_linear_kernel[grid](
            x_f32,
            w_f32,
            out,
            t_size,
            e_size,
            h_size,
            x_f32.stride(0),
            x_f32.stride(1),
            w_f32.stride(0),
            w_f32.stride(1),
            out.stride(0),
            out.stride(1),
            BLOCK_T=block_t,
            BLOCK_E=block_e,
            BLOCK_H=block_h,
            num_warps=4,
            num_stages=2,
            enable_fp_fusion=False,
        )
    return out


def sigmoid_topk_forward_triton(
    logits: Tensor,
    bias: Tensor | None,
    *,
    top_k: int,
    routed_scaling_factor: float,
    norm_topk_prob: bool = True,
    norm_eps: float = _NORM_EPS,
) -> tuple[Tensor, Tensor]:
    """Deterministic row-local sigmoid + bias-selection Top-K forward."""
    _require_triton()
    t_size, e_size = logits.shape
    weights = torch.empty((t_size, top_k), device=logits.device, dtype=torch.float32)
    ids = torch.empty((t_size, top_k), device=logits.device, dtype=torch.int32)
    if t_size == 0:
        return weights, ids
    logits_c = logits.to(torch.float32).contiguous()
    has_bias = bias is not None
    bias_c = (
        bias.to(torch.float32).contiguous()
        if has_bias
        else torch.empty(1, device=logits.device, dtype=torch.float32)
    )
    block_e = triton.next_power_of_2(e_size)
    block_k = triton.next_power_of_2(top_k)
    num_warps = 8 if block_e >= 512 else 4
    with torch.cuda.device(logits.device):
        _hy41_sigmoid_topk_fwd_kernel[(t_size,)](
            logits_c,
            bias_c,
            weights,
            ids,
            t_size,
            e_size,
            logits_c.stride(0),
            logits_c.stride(1),
            float(routed_scaling_factor),
            float(norm_eps),
            HAS_BIAS=has_bias,
            NORM_TOPK_PROB=bool(norm_topk_prob),
            TOP_K=int(top_k),
            BLOCK_E=block_e,
            BLOCK_K=block_k,
            num_warps=num_warps,
            enable_fp_fusion=False,
        )
    return weights, ids


def sigmoid_topk_backward_dz_triton(
    logits: Tensor,
    ids: Tensor,
    d_weights: Tensor,
    *,
    top_k: int,
    routed_scaling_factor: float,
    norm_topk_prob: bool = True,
    norm_eps: float = _NORM_EPS,
) -> Tensor:
    """Compute ``dL/dlogits`` at the ``top_k`` selected slots, FP32 ``[T, K]``."""
    _require_triton()
    t_size = logits.shape[0]
    dz_slots = torch.empty((t_size, top_k), device=logits.device, dtype=torch.float32)
    if t_size == 0:
        return dz_slots
    logits_c = logits.to(torch.float32).contiguous()
    ids_c = ids.to(torch.int32).contiguous()
    dw_c = d_weights.to(torch.float32).contiguous()
    block_k = triton.next_power_of_2(top_k)
    with torch.cuda.device(logits.device):
        _hy41_sigmoid_topk_bwd_dz_kernel[(t_size,)](
            logits_c,
            ids_c,
            dw_c,
            dz_slots,
            t_size,
            logits_c.stride(0),
            logits_c.stride(1),
            float(routed_scaling_factor),
            float(norm_eps),
            NORM_TOPK_PROB=bool(norm_topk_prob),
            TOP_K=int(top_k),
            BLOCK_K=block_k,
            num_warps=2,
            enable_fp_fusion=False,
        )
    return dz_slots


def sigmoid_topk_backward_dx_triton(
    dz_slots: Tensor,
    ids: Tensor,
    weight: Tensor,
    *,
    out_dtype: torch.dtype,
) -> Tensor:
    """Compute row-local ``dX[t, h] = sum_k dz[t, k] * W[ids[t, k], h]``."""
    _require_triton()
    t_size, top_k = dz_slots.shape
    h_size = weight.shape[1]
    dx = torch.empty((t_size, h_size), device=dz_slots.device, dtype=out_dtype)
    if t_size == 0 or h_size == 0:
        return dx
    dz_c = dz_slots.to(torch.float32).contiguous()
    ids_c = ids.to(torch.int32).contiguous()
    w_f32 = weight.to(torch.float32).contiguous()
    block_h = 256
    grid = (t_size, triton.cdiv(h_size, block_h))
    with torch.cuda.device(dz_slots.device):
        _hy41_sigmoid_topk_bwd_dx_kernel[grid](
            dz_c,
            ids_c,
            w_f32,
            dx,
            t_size,
            h_size,
            w_f32.stride(0),
            w_f32.stride(1),
            dx.stride(0),
            dx.stride(1),
            TOP_K=int(top_k),
            BLOCK_H=block_h,
            OUT_BF16=(out_dtype == torch.bfloat16),
            num_warps=4,
            enable_fp_fusion=False,
        )
    return dx


def fp32_gate_dweight_triton(
    dz_slots: Tensor,
    ids: Tensor,
    x_2d: Tensor,
    *,
    num_experts: int,
    d_logits: Tensor | None = None,
) -> Tensor:
    """Compute deterministic FP32 ``dW[e, h] = sum_t dz[t, e] * x_fp32[t, h]``."""
    _require_triton()
    t_size, h_size = x_2d.shape
    dw = torch.zeros((num_experts, h_size), device=x_2d.device, dtype=torch.float32)
    if t_size == 0 or num_experts == 0 or h_size == 0:
        return dw
    dz_full = torch.zeros((t_size, num_experts), device=x_2d.device, dtype=torch.float32)
    dz_full.scatter_(1, ids.long(), dz_slots.to(torch.float32))
    if d_logits is not None:
        dz_full = dz_full + d_logits.to(torch.float32)
    x_f32 = x_2d.to(torch.float32).contiguous()
    block_e, block_h, block_t = 64, 64, 32
    grid = (triton.cdiv(num_experts, block_e), triton.cdiv(h_size, block_h))
    with torch.cuda.device(x_2d.device):
        _hy41_fp32_dweight_kernel[grid](
            dz_full,
            x_f32,
            dw,
            t_size,
            num_experts,
            h_size,
            dz_full.stride(0),
            dz_full.stride(1),
            x_f32.stride(0),
            x_f32.stride(1),
            dw.stride(0),
            dw.stride(1),
            BLOCK_E=block_e,
            BLOCK_H=block_h,
            BLOCK_T=block_t,
            num_warps=4,
            num_stages=2,
            enable_fp_fusion=False,
        )
    return dw


__all__ = [
    "BWD_DW_KERNEL_ID",
    "BWD_DX_KERNEL_ID",
    "BWD_DZ_KERNEL_ID",
    "CONTRACT",
    "LINEAR_KERNEL_ID",
    "TOPK_FWD_KERNEL_ID",
    "_TRITON_AVAILABLE",
    "fp32_gate_dweight_triton",
    "fp32_gate_linear_triton",
    "sigmoid_topk_backward_dx_triton",
    "sigmoid_topk_backward_dz_triton",
    "sigmoid_topk_forward_triton",
]
