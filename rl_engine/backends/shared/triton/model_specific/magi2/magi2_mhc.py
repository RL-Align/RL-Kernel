# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Triton MAGI-2 Preview mHC transforms and Sinkhorn reduction (RFC #1114 row 11).

The numeric contract is ``rl_engine.kernels.ops.pytorch.mhc.magi2_mhc``. Triton kernels
mirror the CUDA contract (FP32 linear algebra, explicit tree4 stream sums, 20-iteration
Sinkhorn with column normalization before rows, and backward through the max subtraction
and all iterations) while remaining portable across Triton GPU backends.
"""

from __future__ import annotations

import torch
from torch import Tensor

from rl_engine.kernels.ops.pytorch.mhc.magi2_mhc import (
    HC,
    POST_MULT,
    SK_EPS,
    SK_ITERS,
    _check_affine_inputs,
    _check_grad,
    _check_out_dtype,
    _check_sinkhorn_args,
    _check_streams,
    _check_transform_output,
)

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except Exception:  # pragma: no cover - exercised only without Triton installed
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    HAS_TRITON = False

PROFILE = "magi2-mhc-v1"
TRITON_BACKEND_IDS = {
    "cuda": "cuda.magi2.mhc_sinkhorn.triton",
    "rocm": "rocm.magi2.mhc_sinkhorn.triton",
}
_SINKHORN_BLOCK_T = 128
_APPLY_MAX_BLOCK_H = 1024


def triton_backend_id(platform_or_device: str | torch.device = "cuda") -> str:
    """Return the strict-profile backend ID for this Triton implementation."""
    if isinstance(platform_or_device, torch.device):
        platform = platform_or_device.type
    else:
        platform = str(platform_or_device).strip().lower()
        if ":" in platform:
            platform = platform.split(":", 1)[0]
    if platform == "cuda" and getattr(torch.version, "hip", None) is not None:
        platform = "rocm"
    if platform == "hip":
        platform = "rocm"
    if platform not in TRITON_BACKEND_IDS:
        raise ValueError(
            f"unsupported MAGI-2 mHC Triton platform {platform_or_device!r}; "
            f"expected one of {sorted(TRITON_BACKEND_IDS)}"
        )
    return TRITON_BACKEND_IDS[platform]


def _require_triton() -> None:
    if not HAS_TRITON:
        raise RuntimeError("MAGI-2 mHC Triton kernels require the triton package")


def _require_gpu(*tensors: Tensor) -> None:
    for tensor in tensors:
        if not tensor.is_cuda:
            raise ValueError("MAGI-2 mHC Triton kernels require CUDA/ROCm tensors")
    if len({tensor.device for tensor in tensors}) > 1:
        raise ValueError("MAGI-2 mHC Triton inputs must be on the same device")


def _block_h(h: int) -> int:
    return min(_APPLY_MAX_BLOCK_H, max(8, triton.next_power_of_2(h)))


def _check_sinkhorn_args_triton(iters: int, eps: float) -> None:
    _check_sinkhorn_args(iters, eps)
    if iters > SK_ITERS:
        raise ValueError(f"Triton MAGI-2 mHC supports at most 20 Sinkhorn iterations, got {iters}")


if HAS_TRITON:

    @triton.jit
    def _tree4(a0, a1, a2, a3):
        return (a0 + a1) + (a2 + a3)

    @triton.jit
    def _fold_half(g, HALF: tl.constexpr):
        g = tl.reshape(g, (4, 2, HALF))
        g = tl.permute(g, (0, 2, 1))
        a, b = tl.split(g)
        return a + b

    @triton.jit
    def _slice_tree(acc):
        """Fixed 128-slice tree matching ``dsv4_mhc.slice_tree``."""
        g = tl.reshape(acc, (4, 32))
        g = _fold_half(g, 16)
        g = _fold_half(g, 8)
        g = _fold_half(g, 4)
        g = _fold_half(g, 2)
        g = _fold_half(g, 1)
        g = tl.reshape(g, (4,))
        pairs = tl.sum(tl.reshape(g, (2, 2)), axis=1)
        return tl.sum(pairs, axis=0)

    @triton.jit
    def _slice_dot(a_ptr, b_ptr, H):
        """FP32 slice_dot: 128 slices x runs of 8 with FMA accumulation."""
        acc = tl.zeros((128,), dtype=tl.float32)
        for chunk in range(0, H, 1024):
            for e in tl.static_range(8):
                idx = chunk + tl.arange(0, 128) * 8 + e
                mask = idx < H
                a = tl.load(a_ptr + idx, mask=mask, other=0.0).to(tl.float32)
                b = tl.load(b_ptr + idx, mask=mask, other=0.0).to(tl.float32)
                acc = tl.fma(a, b, acc)
        return _slice_tree(acc)

    # ------------------------------------------------------------------ affine kernels
    @triton.jit
    def _affine_fwd_kernel(
        raw_ptr,
        alpha_ptr,
        bias_ptr,
        out_ptr,
        n,
        COLS: tl.constexpr,
        scale,
        POST: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n
        alpha_scale = tl.load(alpha_ptr) * scale
        raw = tl.load(raw_ptr + offs, mask=mask, other=0.0)
        bias = tl.load(bias_ptr + (offs % COLS), mask=mask, other=0.0)
        z = alpha_scale * raw + bias
        sig = tl.div_rn(1.0, 1.0 + tl.exp(-z))
        y = sig * 2.0 if POST else sig
        tl.store(out_ptr + offs, y.to(out_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _affine_bwd_kernel(
        d_out_ptr,
        raw_ptr,
        alpha_ptr,
        bias_ptr,
        out_ptr,
        n,
        COLS: tl.constexpr,
        scale,
        POST: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n
        alpha_scale = tl.load(alpha_ptr) * scale
        raw = tl.load(raw_ptr + offs, mask=mask, other=0.0)
        bias = tl.load(bias_ptr + (offs % COLS), mask=mask, other=0.0)
        z = alpha_scale * raw + bias
        sig = tl.div_rn(1.0, 1.0 + tl.exp(-z))
        inner = sig * (1.0 - sig)
        dsig = inner * 2.0 if POST else inner
        d_out = tl.load(d_out_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        dz = d_out * dsig
        tl.store(out_ptr + offs, dz * alpha_scale, mask=mask)

    # ------------------------------------------------------------------ stream mix kernels
    @triton.jit
    def _apply_pre_fwd_kernel(
        h_pre_ptr,
        streams_ptr,
        out_ptr,
        H,
        BLOCK_H: tl.constexpr,
    ):
        token = tl.program_id(0).to(tl.int64)
        offs = tl.program_id(1).to(tl.int64) * BLOCK_H + tl.arange(0, BLOCK_H)
        mask = offs < H
        p0 = tl.load(h_pre_ptr + token * 4 + 0).to(tl.float32)
        p1 = tl.load(h_pre_ptr + token * 4 + 1).to(tl.float32)
        p2 = tl.load(h_pre_ptr + token * 4 + 2).to(tl.float32)
        p3 = tl.load(h_pre_ptr + token * 4 + 3).to(tl.float32)
        base = token * 4 * H
        x0 = tl.load(streams_ptr + base + 0 * H + offs, mask=mask, other=0.0).to(tl.float32)
        x1 = tl.load(streams_ptr + base + 1 * H + offs, mask=mask, other=0.0).to(tl.float32)
        x2 = tl.load(streams_ptr + base + 2 * H + offs, mask=mask, other=0.0).to(tl.float32)
        x3 = tl.load(streams_ptr + base + 3 * H + offs, mask=mask, other=0.0).to(tl.float32)
        y = _tree4(p0 * x0, p1 * x1, p2 * x2, p3 * x3)
        tl.store(
            out_ptr + token * H + offs,
            y.to(out_ptr.dtype.element_ty),
            mask=mask,
        )

    @triton.jit
    def _apply_post_fwd_kernel(
        streams_ptr,
        sub_ptr,
        h_post_ptr,
        h_res_ptr,
        out_ptr,
        H,
        BLOCK_H: tl.constexpr,
    ):
        token = tl.program_id(0).to(tl.int64)
        offs = tl.program_id(1).to(tl.int64) * BLOCK_H + tl.arange(0, BLOCK_H)
        mask = offs < H
        base = token * 4 * H
        x0 = tl.load(streams_ptr + base + 0 * H + offs, mask=mask, other=0.0).to(tl.float32)
        x1 = tl.load(streams_ptr + base + 1 * H + offs, mask=mask, other=0.0).to(tl.float32)
        x2 = tl.load(streams_ptr + base + 2 * H + offs, mask=mask, other=0.0).to(tl.float32)
        x3 = tl.load(streams_ptr + base + 3 * H + offs, mask=mask, other=0.0).to(tl.float32)
        o = tl.load(sub_ptr + token * H + offs, mask=mask, other=0.0).to(tl.float32)
        for i in tl.static_range(4):
            hp = tl.load(h_post_ptr + token * 4 + i).to(tl.float32)
            hbase = h_res_ptr + token * 16 + i * 4
            h0 = tl.load(hbase + 0).to(tl.float32)
            h1 = tl.load(hbase + 1).to(tl.float32)
            h2 = tl.load(hbase + 2).to(tl.float32)
            h3 = tl.load(hbase + 3).to(tl.float32)
            mix = _tree4(h0 * x0, h1 * x1, h2 * x2, h3 * x3)
            y = mix + hp * o
            tl.store(
                out_ptr + (token * 4 + i) * H + offs,
                y.to(out_ptr.dtype.element_ty),
                mask=mask,
            )

    @triton.jit
    def _apply_pre_bwd_dstreams_kernel(
        dy_ptr,
        h_pre_ptr,
        d_streams_ptr,
        H,
        BLOCK_H: tl.constexpr,
    ):
        token = tl.program_id(0).to(tl.int64)
        offs = tl.program_id(1).to(tl.int64) * BLOCK_H + tl.arange(0, BLOCK_H)
        mask = offs < H
        dy = tl.load(dy_ptr + token * H + offs, mask=mask, other=0.0).to(tl.float32)
        base = token * 4 * H
        for i in tl.static_range(4):
            p = tl.load(h_pre_ptr + token * 4 + i).to(tl.float32)
            tl.store(d_streams_ptr + base + i * H + offs, p * dy, mask=mask)

    @triton.jit
    def _apply_pre_bwd_dhpre_kernel(streams_ptr, dy_ptr, d_hpre_ptr, H):
        token = tl.program_id(0).to(tl.int64)
        i = tl.program_id(1)
        dot = _slice_dot(
            streams_ptr + (token * 4 + i) * H,
            dy_ptr + token * H,
            H,
        )
        tl.store(d_hpre_ptr + token * 4 + i, dot)

    @triton.jit
    def _apply_post_bwd_streams_kernel(
        d_new_ptr,
        h_post_ptr,
        h_res_ptr,
        d_out_ptr,
        d_streams_ptr,
        H,
        BLOCK_H: tl.constexpr,
    ):
        token = tl.program_id(0).to(tl.int64)
        offs = tl.program_id(1).to(tl.int64) * BLOCK_H + tl.arange(0, BLOCK_H)
        mask = offs < H
        base = token * 4 * H
        d0 = tl.load(d_new_ptr + base + 0 * H + offs, mask=mask, other=0.0).to(tl.float32)
        d1 = tl.load(d_new_ptr + base + 1 * H + offs, mask=mask, other=0.0).to(tl.float32)
        d2 = tl.load(d_new_ptr + base + 2 * H + offs, mask=mask, other=0.0).to(tl.float32)
        d3 = tl.load(d_new_ptr + base + 3 * H + offs, mask=mask, other=0.0).to(tl.float32)
        hp0 = tl.load(h_post_ptr + token * 4 + 0).to(tl.float32)
        hp1 = tl.load(h_post_ptr + token * 4 + 1).to(tl.float32)
        hp2 = tl.load(h_post_ptr + token * 4 + 2).to(tl.float32)
        hp3 = tl.load(h_post_ptr + token * 4 + 3).to(tl.float32)
        d_out = _tree4(hp0 * d0, hp1 * d1, hp2 * d2, hp3 * d3)
        tl.store(d_out_ptr + token * H + offs, d_out, mask=mask)
        hbase = token * 16
        for j in tl.static_range(4):
            h0 = tl.load(h_res_ptr + hbase + 0 * 4 + j).to(tl.float32)
            h1 = tl.load(h_res_ptr + hbase + 1 * 4 + j).to(tl.float32)
            h2 = tl.load(h_res_ptr + hbase + 2 * 4 + j).to(tl.float32)
            h3 = tl.load(h_res_ptr + hbase + 3 * 4 + j).to(tl.float32)
            d_stream = _tree4(h0 * d0, h1 * d1, h2 * d2, h3 * d3)
            tl.store(d_streams_ptr + base + j * H + offs, d_stream, mask=mask)

    @triton.jit
    def _apply_post_bwd_dhpost_kernel(d_new_ptr, sub_ptr, d_hpost_ptr, H):
        token = tl.program_id(0).to(tl.int64)
        i = tl.program_id(1)
        dot = _slice_dot(
            d_new_ptr + (token * 4 + i) * H,
            sub_ptr + token * H,
            H,
        )
        tl.store(d_hpost_ptr + token * 4 + i, dot)

    @triton.jit
    def _apply_post_bwd_dhres_kernel(d_new_ptr, streams_ptr, d_hres_ptr, H):
        token = tl.program_id(0).to(tl.int64)
        i = tl.program_id(1)
        j = tl.program_id(2)
        dot = _slice_dot(
            d_new_ptr + (token * 4 + i) * H,
            streams_ptr + (token * 4 + j) * H,
            H,
        )
        tl.store(d_hres_ptr + token * 16 + i * 4 + j, dot)

    # ------------------------------------------------------------------ Sinkhorn kernels
    @triton.jit
    def _sinkhorn_fwd_kernel(
        raw_ptr,
        alpha_ptr,
        bias_ptr,
        out_ptr,
        T,
        scale,
        ITERS,
        EPS: tl.constexpr,
        BLOCK_T: tl.constexpr,
    ):
        t = tl.program_id(0).to(tl.int64) * BLOCK_T + tl.arange(0, BLOCK_T)
        mask = t < T
        q = tl.arange(0, 16)
        offs = t[:, None] * 16 + q[None, :]
        alpha_scale = tl.load(alpha_ptr) * scale
        raw = tl.load(raw_ptr + offs, mask=mask[:, None], other=0.0)
        bias = tl.load(bias_ptr + q)
        h = alpha_scale * raw + bias[None, :]
        h3 = tl.reshape(h, (BLOCK_T, 4, 4))
        mx = tl.max(tl.max(h3, axis=2), axis=1)
        m3 = tl.exp(h3 - mx[:, None, None])
        for _ in range(ITERS):
            col = tl.sum(m3, axis=1) + EPS
            m3 = tl.div_rn(m3, col[:, None, :])
            row = tl.sum(m3, axis=2) + EPS
            m3 = tl.div_rn(m3, row[:, :, None])
        out = tl.reshape(m3, (BLOCK_T, 16))
        tl.store(
            out_ptr + offs,
            out.to(out_ptr.dtype.element_ty),
            mask=mask[:, None],
        )

    @triton.jit
    def _sinkhorn_bwd_save_kernel(
        raw_ptr,
        alpha_ptr,
        bias_ptr,
        steps_ptr,
        T,
        scale,
        ITERS,
        EPS: tl.constexpr,
        BLOCK_T: tl.constexpr,
    ):
        t = tl.program_id(0).to(tl.int64) * BLOCK_T + tl.arange(0, BLOCK_T)
        mask = t < T
        q = tl.arange(0, 16)
        offs = t[:, None] * 16 + q[None, :]
        alpha_scale = tl.load(alpha_ptr) * scale
        raw = tl.load(raw_ptr + offs, mask=mask[:, None], other=0.0)
        bias = tl.load(bias_ptr + q)
        h = alpha_scale * raw + bias[None, :]
        h3 = tl.reshape(h, (BLOCK_T, 4, 4))
        mx = tl.max(tl.max(h3, axis=2), axis=1)
        m3 = tl.exp(h3 - mx[:, None, None])
        step_stride = 2 * ITERS * 16
        for it in range(ITERS):
            base = t[:, None] * step_stride + (2 * it) * 16 + q[None, :]
            tl.store(
                steps_ptr + base,
                tl.reshape(m3, (BLOCK_T, 16)),
                mask=mask[:, None],
            )
            col = tl.sum(m3, axis=1) + EPS
            m3 = tl.div_rn(m3, col[:, None, :])
            base = t[:, None] * step_stride + (2 * it + 1) * 16 + q[None, :]
            tl.store(
                steps_ptr + base,
                tl.reshape(m3, (BLOCK_T, 16)),
                mask=mask[:, None],
            )
            row = tl.sum(m3, axis=2) + EPS
            m3 = tl.div_rn(m3, row[:, :, None])

    @triton.jit
    def _sinkhorn_bwd_kernel(
        d_hres_ptr,
        raw_ptr,
        alpha_ptr,
        bias_ptr,
        steps_ptr,
        out_ptr,
        T,
        scale,
        ITERS,
        EPS: tl.constexpr,
        BLOCK_T: tl.constexpr,
    ):
        t = tl.program_id(0).to(tl.int64) * BLOCK_T + tl.arange(0, BLOCK_T)
        mask = t < T
        q = tl.arange(0, 16)
        offs = t[:, None] * 16 + q[None, :]
        alpha_scale = tl.load(alpha_ptr) * scale
        raw = tl.load(raw_ptr + offs, mask=mask[:, None], other=0.0)
        bias = tl.load(bias_ptr + q)
        h = alpha_scale * raw + bias[None, :]
        h3 = tl.reshape(h, (BLOCK_T, 4, 4))
        mx = tl.max(tl.max(h3, axis=2), axis=1)
        mx_mask = h3 == mx[:, None, None]
        cnt = tl.sum(tl.sum(mx_mask.to(tl.float32), axis=2), axis=1)
        maxw = tl.div_rn(mx_mask.to(tl.float32), cnt[:, None, None])
        m0 = tl.exp(h3 - mx[:, None, None])
        g = tl.load(d_hres_ptr + offs, mask=mask[:, None], other=0.0).to(tl.float32)
        g = tl.reshape(g, (BLOCK_T, 4, 4))
        step_stride = 2 * ITERS * 16
        for r in range(ITERS):
            it = ITERS - 1 - r
            offset = (2 * it + 1) * 16
            mpre = tl.reshape(
                tl.load(
                    steps_ptr + t[:, None] * step_stride + offset + q[None, :],
                    mask=mask[:, None],
                    other=0.0,
                ),
                (BLOCK_T, 4, 4),
            )
            den = tl.sum(mpre, axis=2) + EPS
            prod = g * mpre
            sums = tl.sum(prod, axis=2)
            den2 = den * den
            g = tl.div_rn(g, den[:, :, None]) - tl.div_rn(
                sums[:, :, None], den2[:, :, None]
            )
            offset = (2 * it) * 16
            mpre = tl.reshape(
                tl.load(
                    steps_ptr + t[:, None] * step_stride + offset + q[None, :],
                    mask=mask[:, None],
                    other=0.0,
                ),
                (BLOCK_T, 4, 4),
            )
            den = tl.sum(mpre, axis=1) + EPS
            prod = g * mpre
            sums = tl.sum(prod, axis=1)
            den2 = den * den
            g = tl.div_rn(g, den[:, None, :]) - tl.div_rn(
                sums[:, None, :], den2[:, None, :]
            )
        gh = g * m0
        row_sums = tl.sum(gh, axis=2)
        total = tl.sum(row_sums, axis=1)
        gh = gh - maxw * total[:, None, None]
        out = tl.reshape(gh * alpha_scale, (BLOCK_T, 16))
        tl.store(out_ptr + offs, out, mask=mask[:, None])


# --------------------------------------------------------------------------- host helpers
def _empty_like_shape(shape, like: Tensor, dtype=torch.float32) -> Tensor:
    return torch.empty(shape, dtype=dtype, device=like.device)


def mhc_pre_affine_triton(
    raw_pre: Tensor,
    alpha_pre: Tensor,
    bias_pre: Tensor,
    matmul_scale_value: float,
    *,
    out_dtype: torch.dtype = torch.bfloat16,
) -> Tensor:
    _require_triton()
    _check_affine_inputs(raw_pre, alpha_pre, bias_pre, 2, "raw_pre")
    _check_out_dtype(out_dtype)
    _require_gpu(raw_pre, alpha_pre, bias_pre)
    out = torch.empty(raw_pre.shape, dtype=out_dtype, device=raw_pre.device)
    n = raw_pre.numel()
    if n == 0:
        return out
    with torch.cuda.device(raw_pre.device):
        _affine_fwd_kernel[(triton.cdiv(n, 256),)](
            raw_pre.contiguous(),
            alpha_pre.reshape(1).contiguous(),
            bias_pre.contiguous(),
            out,
            n,
            COLS=4,
            scale=float(matmul_scale_value),
            POST=False,
            BLOCK=256,
            num_warps=4,
            enable_fp_fusion=False,
        )
    return out


def mhc_post_affine_triton(
    raw_post: Tensor,
    alpha_post: Tensor,
    bias_post: Tensor,
    matmul_scale_value: float,
    *,
    out_dtype: torch.dtype = torch.bfloat16,
) -> Tensor:
    _require_triton()
    _check_affine_inputs(raw_post, alpha_post, bias_post, 2, "raw_post")
    _check_out_dtype(out_dtype)
    _require_gpu(raw_post, alpha_post, bias_post)
    out = torch.empty(raw_post.shape, dtype=out_dtype, device=raw_post.device)
    n = raw_post.numel()
    if n == 0:
        return out
    with torch.cuda.device(raw_post.device):
        _affine_fwd_kernel[(triton.cdiv(n, 256),)](
            raw_post.contiguous(),
            alpha_post.reshape(1).contiguous(),
            bias_post.contiguous(),
            out,
            n,
            COLS=4,
            scale=float(matmul_scale_value),
            POST=True,
            BLOCK=256,
            num_warps=4,
            enable_fp_fusion=False,
        )
    return out


def mhc_res_sinkhorn_triton(
    raw_res: Tensor,
    alpha_res: Tensor,
    bias_res: Tensor,
    matmul_scale_value: float,
    *,
    iters: int = SK_ITERS,
    eps: float = SK_EPS,
    out_dtype: torch.dtype = torch.bfloat16,
) -> Tensor:
    _require_triton()
    _check_affine_inputs(raw_res, alpha_res, bias_res, 3, "raw_res")
    _check_out_dtype(out_dtype)
    _check_sinkhorn_args_triton(iters, eps)
    _require_gpu(raw_res, alpha_res, bias_res)
    out = torch.empty(raw_res.shape, dtype=out_dtype, device=raw_res.device)
    t = raw_res.shape[0]
    if t == 0:
        return out
    with torch.cuda.device(raw_res.device):
        _sinkhorn_fwd_kernel[(triton.cdiv(t, _SINKHORN_BLOCK_T),)](
            raw_res.contiguous(),
            alpha_res.reshape(1).contiguous(),
            bias_res.contiguous(),
            out,
            t,
            float(matmul_scale_value),
            int(iters),
            EPS=float(eps),
            BLOCK_T=_SINKHORN_BLOCK_T,
            num_warps=4,
            enable_fp_fusion=False,
        )
    return out


def mhc_apply_pre_triton(h_pre: Tensor, streams: Tensor) -> Tensor:
    _require_triton()
    _check_streams(streams, "streams")
    _check_transform_output(h_pre, 2, streams.dtype, streams.shape[0], "h_pre")
    _require_gpu(h_pre, streams)
    t, h = streams.shape[0], streams.shape[2]
    out = torch.empty((t, h), dtype=streams.dtype, device=streams.device)
    if t == 0:
        return out
    block = _block_h(h)
    with torch.cuda.device(streams.device):
        _apply_pre_fwd_kernel[(t, triton.cdiv(h, block))](
            h_pre.contiguous(),
            streams.contiguous(),
            out,
            h,
            BLOCK_H=block,
            num_warps=4,
            enable_fp_fusion=False,
        )
    return out


def mhc_apply_post_triton(
    streams: Tensor,
    sublayer_out: Tensor,
    h_post: Tensor,
    h_res: Tensor,
) -> Tensor:
    _require_triton()
    _check_streams(streams, "streams")
    t, h = streams.shape[0], streams.shape[2]
    _check_grad(sublayer_out, (t, h), "sublayer_out")
    if sublayer_out.dtype != streams.dtype:
        raise ValueError("sublayer_out must have the same dtype as streams")
    _check_transform_output(h_post, 2, streams.dtype, t, "h_post")
    _check_transform_output(h_res, 3, streams.dtype, t, "h_res")
    _require_gpu(streams, sublayer_out, h_post, h_res)
    out = torch.empty((t, HC, h), dtype=streams.dtype, device=streams.device)
    if t == 0:
        return out
    block = _block_h(h)
    with torch.cuda.device(streams.device):
        _apply_post_fwd_kernel[(t, triton.cdiv(h, block))](
            streams.contiguous(),
            sublayer_out.contiguous(),
            h_post.contiguous(),
            h_res.contiguous(),
            out,
            h,
            BLOCK_H=block,
            num_warps=4,
            enable_fp_fusion=False,
        )
    return out


def mhc_apply_pre_backward_triton(
    dy: Tensor, h_pre: Tensor, streams: Tensor
) -> tuple[Tensor, Tensor]:
    _require_triton()
    _check_streams(streams, "streams")
    t, h = streams.shape[0], streams.shape[2]
    _check_transform_output(h_pre, 2, streams.dtype, t, "h_pre")
    _check_grad(dy, (t, h), "dy")
    _require_gpu(dy, h_pre, streams)
    if t == 0:
        return (
            torch.empty((0, HC, h), dtype=torch.float32, device=streams.device),
            torch.empty((0, HC), dtype=torch.float32, device=streams.device),
        )
    d_streams = torch.empty((t, HC, h), dtype=torch.float32, device=streams.device)
    d_hpre = torch.empty((t, HC), dtype=torch.float32, device=streams.device)
    block = _block_h(h)
    with torch.cuda.device(streams.device):
        _apply_pre_bwd_dstreams_kernel[(t, triton.cdiv(h, block))](
            dy.contiguous(),
            h_pre.contiguous(),
            d_streams,
            h,
            BLOCK_H=block,
            num_warps=4,
            enable_fp_fusion=False,
        )
        _apply_pre_bwd_dhpre_kernel[(t, HC)](
            streams.contiguous(),
            dy.contiguous(),
            d_hpre,
            h,
            num_warps=4,
            enable_fp_fusion=False,
        )
    return d_streams, d_hpre


def mhc_apply_post_backward_triton(
    d_new: Tensor,
    streams: Tensor,
    sublayer_out: Tensor,
    h_post: Tensor,
    h_res: Tensor,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    _require_triton()
    _check_streams(streams, "streams")
    t, h = streams.shape[0], streams.shape[2]
    _check_grad(d_new, (t, HC, h), "d_new")
    _check_grad(sublayer_out, (t, h), "sublayer_out")
    if sublayer_out.dtype != streams.dtype:
        raise ValueError("sublayer_out must have the same dtype as streams")
    _check_transform_output(h_post, 2, streams.dtype, t, "h_post")
    _check_transform_output(h_res, 3, streams.dtype, t, "h_res")
    _require_gpu(d_new, streams, sublayer_out, h_post, h_res)
    if t == 0:
        return (
            torch.empty((0, h), dtype=torch.float32, device=streams.device),
            torch.empty((0, HC, h), dtype=torch.float32, device=streams.device),
            torch.empty((0, HC), dtype=torch.float32, device=streams.device),
            torch.empty((0, HC, HC), dtype=torch.float32, device=streams.device),
        )
    d_out = torch.empty((t, h), dtype=torch.float32, device=streams.device)
    d_streams = torch.empty((t, HC, h), dtype=torch.float32, device=streams.device)
    d_hpost = torch.empty((t, HC), dtype=torch.float32, device=streams.device)
    d_hres = torch.empty((t, HC, HC), dtype=torch.float32, device=streams.device)
    block = _block_h(h)
    with torch.cuda.device(streams.device):
        _apply_post_bwd_streams_kernel[(t, triton.cdiv(h, block))](
            d_new.contiguous(),
            h_post.contiguous(),
            h_res.contiguous(),
            d_out,
            d_streams,
            h,
            BLOCK_H=block,
            num_warps=4,
            enable_fp_fusion=False,
        )
        _apply_post_bwd_dhpost_kernel[(t, HC)](
            d_new.contiguous(),
            sublayer_out.contiguous(),
            d_hpost,
            h,
            num_warps=4,
            enable_fp_fusion=False,
        )
        _apply_post_bwd_dhres_kernel[(t, HC, HC)](
            d_new.contiguous(),
            streams.contiguous(),
            d_hres,
            h,
            num_warps=4,
            enable_fp_fusion=False,
        )
    return d_out, d_streams, d_hpost, d_hres


def mhc_pre_affine_backward_triton(
    d_hpre: Tensor,
    raw_pre: Tensor,
    alpha_pre: Tensor,
    bias_pre: Tensor,
    matmul_scale_value: float,
) -> Tensor:
    _require_triton()
    _check_affine_inputs(raw_pre, alpha_pre, bias_pre, 2, "raw_pre")
    _check_grad(d_hpre, (raw_pre.shape[0], HC), "d_hpre")
    _require_gpu(d_hpre, raw_pre, alpha_pre, bias_pre)
    out = torch.empty(raw_pre.shape, dtype=torch.float32, device=raw_pre.device)
    n = raw_pre.numel()
    if n == 0:
        return out
    with torch.cuda.device(raw_pre.device):
        _affine_bwd_kernel[(triton.cdiv(n, 256),)](
            d_hpre.contiguous(),
            raw_pre.contiguous(),
            alpha_pre.reshape(1).contiguous(),
            bias_pre.contiguous(),
            out,
            n,
            COLS=4,
            scale=float(matmul_scale_value),
            POST=False,
            BLOCK=256,
            num_warps=4,
            enable_fp_fusion=False,
        )
    return out


def mhc_post_affine_backward_triton(
    d_hpost: Tensor,
    raw_post: Tensor,
    alpha_post: Tensor,
    bias_post: Tensor,
    matmul_scale_value: float,
) -> Tensor:
    _require_triton()
    _check_affine_inputs(raw_post, alpha_post, bias_post, 2, "raw_post")
    _check_grad(d_hpost, (raw_post.shape[0], HC), "d_hpost")
    _require_gpu(d_hpost, raw_post, alpha_post, bias_post)
    out = torch.empty(raw_post.shape, dtype=torch.float32, device=raw_post.device)
    n = raw_post.numel()
    if n == 0:
        return out
    with torch.cuda.device(raw_post.device):
        _affine_bwd_kernel[(triton.cdiv(n, 256),)](
            d_hpost.contiguous(),
            raw_post.contiguous(),
            alpha_post.reshape(1).contiguous(),
            bias_post.contiguous(),
            out,
            n,
            COLS=4,
            scale=float(matmul_scale_value),
            POST=True,
            BLOCK=256,
            num_warps=4,
            enable_fp_fusion=False,
        )
    return out


def mhc_res_sinkhorn_backward_triton(
    d_hres: Tensor,
    raw_res: Tensor,
    alpha_res: Tensor,
    bias_res: Tensor,
    matmul_scale_value: float,
    *,
    iters: int = SK_ITERS,
    eps: float = SK_EPS,
) -> Tensor:
    _require_triton()
    _check_affine_inputs(raw_res, alpha_res, bias_res, 3, "raw_res")
    _check_grad(d_hres, (raw_res.shape[0], HC, HC), "d_hres")
    _check_sinkhorn_args_triton(iters, eps)
    _require_gpu(d_hres, raw_res, alpha_res, bias_res)
    out = torch.empty(raw_res.shape, dtype=torch.float32, device=raw_res.device)
    t = raw_res.shape[0]
    if t == 0:
        return out
    steps = torch.empty(
        (t, 2 * iters, 16), dtype=torch.float32, device=raw_res.device
    )
    grid = (triton.cdiv(t, _SINKHORN_BLOCK_T),)
    with torch.cuda.device(raw_res.device):
        _sinkhorn_bwd_save_kernel[grid](
            raw_res.contiguous(),
            alpha_res.reshape(1).contiguous(),
            bias_res.contiguous(),
            steps,
            t,
            float(matmul_scale_value),
            int(iters),
            EPS=float(eps),
            BLOCK_T=_SINKHORN_BLOCK_T,
            num_warps=4,
            enable_fp_fusion=False,
        )
        _sinkhorn_bwd_kernel[grid](
            d_hres.contiguous(),
            raw_res.contiguous(),
            alpha_res.reshape(1).contiguous(),
            bias_res.contiguous(),
            steps,
            out,
            t,
            float(matmul_scale_value),
            int(iters),
            EPS=float(eps),
            BLOCK_T=_SINKHORN_BLOCK_T,
            num_warps=4,
            enable_fp_fusion=False,
        )
    return out


# --------------------------------------------------------------------------- autograd
def _zeros_if_none(g: Tensor | None, like: Tensor, shape: tuple[int, ...]) -> Tensor:
    return torch.zeros(shape, dtype=torch.float32, device=like.device) if g is None else g


class MhcPreAffineFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, raw_pre, alpha_pre, bias_pre, scale, out_dtype):
        ctx.save_for_backward(raw_pre, alpha_pre, bias_pre)
        ctx.scale = scale
        return mhc_pre_affine_triton(raw_pre, alpha_pre, bias_pre, scale, out_dtype=out_dtype)

    @staticmethod
    def backward(ctx, d_hpre):
        raw_pre, alpha_pre, bias_pre = ctx.saved_tensors
        d_hpre = _zeros_if_none(d_hpre, raw_pre, (raw_pre.shape[0], HC))
        return (
            mhc_pre_affine_backward_triton(d_hpre, raw_pre, alpha_pre, bias_pre, ctx.scale),
            None,
            None,
            None,
            None,
        )


class MhcPostAffineFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, raw_post, alpha_post, bias_post, scale, out_dtype):
        ctx.save_for_backward(raw_post, alpha_post, bias_post)
        ctx.scale = scale
        return mhc_post_affine_triton(raw_post, alpha_post, bias_post, scale, out_dtype=out_dtype)

    @staticmethod
    def backward(ctx, d_hpost):
        raw_post, alpha_post, bias_post = ctx.saved_tensors
        d_hpost = _zeros_if_none(d_hpost, raw_post, (raw_post.shape[0], HC))
        return (
            mhc_post_affine_backward_triton(
                d_hpost, raw_post, alpha_post, bias_post, ctx.scale
            ),
            None,
            None,
            None,
            None,
        )


class MhcResSinkhornFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, raw_res, alpha_res, bias_res, scale, iters, eps, out_dtype):
        ctx.save_for_backward(raw_res, alpha_res, bias_res)
        ctx.scale = scale
        ctx.iters = iters
        ctx.eps = eps
        return mhc_res_sinkhorn_triton(
            raw_res, alpha_res, bias_res, scale, iters=iters, eps=eps, out_dtype=out_dtype
        )

    @staticmethod
    def backward(ctx, d_hres):
        raw_res, alpha_res, bias_res = ctx.saved_tensors
        d_hres = _zeros_if_none(d_hres, raw_res, (raw_res.shape[0], HC, HC))
        return (
            mhc_res_sinkhorn_backward_triton(
                d_hres,
                raw_res,
                alpha_res,
                bias_res,
                ctx.scale,
                iters=ctx.iters,
                eps=ctx.eps,
            ),
            None,
            None,
            None,
            None,
            None,
            None,
        )


class MhcApplyPreFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, h_pre, streams):
        ctx.save_for_backward(h_pre, streams)
        return mhc_apply_pre_triton(h_pre, streams)

    @staticmethod
    def backward(ctx, dy):
        h_pre, streams = ctx.saved_tensors
        t, h = streams.shape[0], streams.shape[2]
        dy = _zeros_if_none(dy, streams, (t, h))
        d_streams, d_hpre = mhc_apply_pre_backward_triton(dy, h_pre, streams)
        return d_hpre, d_streams


class MhcApplyPostFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, streams, sublayer_out, h_post, h_res):
        ctx.save_for_backward(streams, sublayer_out, h_post, h_res)
        return mhc_apply_post_triton(streams, sublayer_out, h_post, h_res)

    @staticmethod
    def backward(ctx, d_new):
        streams, sublayer_out, h_post, h_res = ctx.saved_tensors
        t, h = streams.shape[0], streams.shape[2]
        d_new = _zeros_if_none(d_new, streams, (t, HC, h))
        d_out, d_streams, d_hpost, d_hres = mhc_apply_post_backward_triton(
            d_new, streams, sublayer_out, h_post, h_res
        )
        return d_streams, d_out, d_hpost, d_hres


def mhc_pre_affine(
    raw_pre: Tensor,
    alpha_pre: Tensor,
    bias_pre: Tensor,
    matmul_scale_value: float,
    *,
    out_dtype: torch.dtype = torch.bfloat16,
) -> Tensor:
    """Autograd Triton ``h_pre = sigmoid(alpha * scale * raw_pre + bias)``."""
    _require_triton()
    return MhcPreAffineFunction.apply(
        raw_pre, alpha_pre, bias_pre, float(matmul_scale_value), out_dtype
    )


def mhc_post_affine(
    raw_post: Tensor,
    alpha_post: Tensor,
    bias_post: Tensor,
    matmul_scale_value: float,
    *,
    out_dtype: torch.dtype = torch.bfloat16,
) -> Tensor:
    """Autograd Triton ``h_post = 2 * sigmoid(alpha * scale * raw_post + bias)``."""
    _require_triton()
    return MhcPostAffineFunction.apply(
        raw_post, alpha_post, bias_post, float(matmul_scale_value), out_dtype
    )


def mhc_res_sinkhorn(
    raw_res: Tensor,
    alpha_res: Tensor,
    bias_res: Tensor,
    matmul_scale_value: float,
    *,
    iters: int = SK_ITERS,
    eps: float = SK_EPS,
    out_dtype: torch.dtype = torch.bfloat16,
) -> Tensor:
    """Autograd Triton 20-iteration Sinkhorn reduction."""
    _require_triton()
    return MhcResSinkhornFunction.apply(
        raw_res,
        alpha_res,
        bias_res,
        float(matmul_scale_value),
        int(iters),
        float(eps),
        out_dtype,
    )


def mhc_apply_pre(h_pre: Tensor, streams: Tensor) -> Tensor:
    """Autograd Triton four-stream -> single-stream mix."""
    _require_triton()
    return MhcApplyPreFunction.apply(h_pre, streams)


def mhc_apply_post(
    streams: Tensor, sublayer_out: Tensor, h_post: Tensor, h_res: Tensor
) -> Tensor:
    """Autograd Triton sublayer output + four-stream residual mix."""
    _require_triton()
    return MhcApplyPostFunction.apply(streams, sublayer_out, h_post, h_res)


__all__ = [
    "HAS_TRITON",
    "POST_MULT",
    "PROFILE",
    "TRITON_BACKEND_IDS",
    "triton_backend_id",
    "mhc_apply_post",
    "mhc_apply_post_backward_triton",
    "mhc_apply_post_triton",
    "mhc_apply_pre",
    "mhc_apply_pre_backward_triton",
    "mhc_apply_pre_triton",
    "mhc_post_affine",
    "mhc_post_affine_backward_triton",
    "mhc_post_affine_triton",
    "mhc_pre_affine",
    "mhc_pre_affine_backward_triton",
    "mhc_pre_affine_triton",
    "mhc_res_sinkhorn",
    "mhc_res_sinkhorn_backward_triton",
    "mhc_res_sinkhorn_triton",
]
