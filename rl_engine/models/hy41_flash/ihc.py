# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Hy4.1-flash strict autocast-off FP32 4-stream iHC & HyperHead (RFC #1408 row 09).

Matches upstream Transformers #50903:
- ``HYV4FlashHyperConnection`` (``hc_mult=4``, ``hc_magnitude=2.0``, ``hc_eps=1e-6``,
  ``rms_norm_eps=1e-5``)
- ``HYV4FlashDecoderLayer`` residual writeback
- ``HYV4FlashHyperHead`` tail collapse

All internal reductions run in strict IEEE FP32 with ``torch.amp.autocast``
disabled and deterministic Triton kernels (no cuBLAS / TF32 / atomics), so
autocast-on and autocast-off runs are bitwise identical for every output and
gradient.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from rl_engine.backends.shared.triton.hy41_flash.ihc import (
    _TRITON_AVAILABLE,
    KERNEL_DFN_BWD_ID,
    KERNEL_DHIDDEN_BWD_ID,
    KERNEL_WRITEBACK_BWD_ID,
    KERNEL_WRITEBACK_DBRANCH_BWD_ID,
    canonical_token_sum_triton,
    ihc_branch_mix_fwd_triton,
    ihc_bwd_dhidden_dfn_triton,
    ihc_g_pre_bwd_triton,
    ihc_rms_dot_fwd_triton,
    ihc_writeback_bwd_dbranch_triton,
    ihc_writeback_bwd_dpost_triton,
    ihc_writeback_fwd_triton,
)
from rl_engine.ops.autograd.backward_runtime import record_backward

CONTRACT = "hy41-ihc-residual-and-head-v1"
HY41_HIDDEN_SIZE = 3072
HY41_HC_MULT = 4
HY41_HC_MAGNITUDE = 2.0
HY41_HC_EPS = 1e-6
HY41_RMS_NORM_EPS = 1e-5


def _validate_streams(x: Tensor, hc_mult: int, name: str = "hidden_streams") -> None:
    if x.ndim != 4:
        raise ValueError(f"{name} must be 4D [B, S, hc_mult, H], got shape {tuple(x.shape)}.")
    if x.shape[2] != hc_mult:
        raise ValueError(f"{name} stream dim must be hc_mult={hc_mult}, got {x.shape[2]}.")
    if x.dtype not in (torch.float32, torch.bfloat16, torch.float16):
        raise TypeError(f"{name} dtype must be fp32/bf16/fp16, got {x.dtype}.")


def _require_fp32_param(t: Tensor, name: str) -> None:
    if t.dtype != torch.float32:
        raise TypeError(f"{name} must be float32, got {t.dtype}.")


def _canonical_stream_sum_fp32(values: Tensor) -> Tensor:
    """Sum along dim=1 in canonical ascending stream order ``0, 1, ..., S-1``."""
    acc = values[:, 0, :]
    for s in range(1, values.shape[1]):
        acc = acc + values[:, s, :]
    return acc


def _canonical_token_sum_fp32(values: Tensor, *, use_triton: bool = False) -> Tensor:
    """Sum along dim=0 in canonical ascending token order ``0, 1, ..., T-1``."""
    if use_triton and values.is_cuda:
        return canonical_token_sum_triton(values)
    if values.shape[0] == 0:
        return torch.zeros(values.shape[1:], device=values.device, dtype=torch.float32)
    acc = values[0].clone()
    for t in range(1, values.shape[0]):
        acc = acc + values[t]
    return acc


def ihc_premix_reference(
    hidden_streams: Tensor,
    fn: Tensor,
    base: Tensor,
    scale: Tensor,
    *,
    hc_mult: int = HY41_HC_MULT,
    hc_magnitude: float = HY41_HC_MAGNITUDE,
    hc_eps: float = HY41_HC_EPS,
    rms_norm_eps: float = HY41_RMS_NORM_EPS,
) -> tuple[Tensor, Tensor]:
    """Pure-PyTorch FP32 reference for ``HYV4FlashHyperConnection``."""
    _validate_streams(hidden_streams, hc_mult)
    _require_fp32_param(fn, "fn")
    _require_fp32_param(base, "base")
    _require_fp32_param(scale, "scale")
    device_type = hidden_streams.device.type
    with torch.amp.autocast(device_type=device_type, enabled=False):
        flat = hidden_streams.flatten(2).float()
        inv_rms = torch.rsqrt(flat.square().mean(-1, keepdim=True) + rms_norm_eps)
        mixes = F.linear(flat, fn.float()) * inv_rms
        pre_b, post_b = base.split(hc_mult, dim=-1)
        pre_scale, post_scale = scale.unbind(0)
        pre_logits, post_logits = mixes.split(hc_mult, dim=-1)
        pre = torch.sigmoid(pre_logits * pre_scale + pre_b) + hc_eps
        post = hc_magnitude * torch.sigmoid(post_logits * post_scale + post_b) + hc_eps
        branch_in = torch.sum(pre.unsqueeze(-1) * hidden_streams.float(), dim=2)
    return post, branch_in.to(hidden_streams.dtype)


def ihc_writeback_reference(post: Tensor, branch_out: Tensor, residual: Tensor) -> Tensor:
    """Pure-PyTorch FP32 reference for ``HYV4FlashDecoderLayer`` residual writeback."""
    device_type = residual.device.type
    with torch.amp.autocast(device_type=device_type, enabled=False):
        out = post.float().unsqueeze(-1) * branch_out.float().unsqueeze(-2) + residual.float()
    return out.to(residual.dtype)


def hyper_head_reference(
    x: Tensor,
    hc_fn: Tensor,
    hc_base: Tensor,
    hc_scale: Tensor,
    *,
    hc_mult: int = HY41_HC_MULT,
    hc_eps: float = HY41_HC_EPS,
    rms_norm_eps: float = HY41_RMS_NORM_EPS,
) -> Tensor:
    """Pure-PyTorch FP32 reference for ``HYV4FlashHyperHead``."""
    _validate_streams(x, hc_mult, name="x")
    _require_fp32_param(hc_fn, "hc_fn")
    _require_fp32_param(hc_base, "hc_base")
    _require_fp32_param(hc_scale, "hc_scale")
    device_type = x.device.type
    with torch.amp.autocast(device_type=device_type, enabled=False):
        flat = x.flatten(2).float()
        inv_rms = torch.rsqrt(flat.square().mean(-1, keepdim=True) + rms_norm_eps)
        mixes = F.linear(flat, hc_fn.float()) * inv_rms
        pre = torch.sigmoid(mixes * hc_scale.float() + hc_base.float()) + hc_eps
        out = torch.sum(pre.unsqueeze(-1) * x.float(), dim=2)
    return out.to(x.dtype)


class _IHCPreMixFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        hidden_streams: Tensor,
        fn: Tensor,
        base: Tensor,
        scale: Tensor,
        hc_mult: int,
        hc_magnitude: float,
        hc_eps: float,
        rms_norm_eps: float,
        use_triton: bool,
    ) -> tuple[Tensor, Tensor]:
        device_type = hidden_streams.device.type
        with torch.amp.autocast(device_type=device_type, enabled=False):
            B, S, M_s, H = hidden_streams.shape
            T = B * S
            D = M_s * H
            x_3d = hidden_streams.reshape(T, M_s, H).contiguous()
            fn_f = fn.contiguous().float()
            base_f = base.contiguous().float()
            scale_f = scale.contiguous().float()

            if use_triton:
                flat = x_3d.reshape(T, D)
                dot, inv_rms = ihc_rms_dot_fwd_triton(flat, fn_f, rms_norm_eps)
            else:
                flat = x_3d.float().reshape(T, D).contiguous()
                inv_rms = torch.rsqrt(flat.square().mean(-1) + rms_norm_eps)
                dot = flat @ fn_f.t()

            mixes = dot * inv_rms.unsqueeze(-1)
            pre_b, post_b = base_f.split(hc_mult, dim=-1)
            pre_scale, post_scale = scale_f.unbind(0)
            pre_logits, post_logits = mixes.split(hc_mult, dim=-1)

            pre_sig = torch.sigmoid(pre_logits * pre_scale + pre_b)
            post_sig = torch.sigmoid(post_logits * post_scale + post_b)
            pre = pre_sig + hc_eps
            post = hc_magnitude * post_sig + hc_eps

            if use_triton:
                branch_in = ihc_branch_mix_fwd_triton(pre, x_3d, hidden_streams.dtype).reshape(
                    B, S, H
                )
            else:
                branch_in_f = _canonical_stream_sum_fp32(pre.unsqueeze(-1) * x_3d.float())
                branch_in = branch_in_f.to(hidden_streams.dtype).reshape(B, S, H)
            post_out = post.reshape(B, S, hc_mult)

        ctx.save_for_backward(
            x_3d,
            fn_f,
            scale_f,
            dot,
            inv_rms,
            pre_logits,
            post_logits,
            pre_sig,
            post_sig,
            pre,
        )
        ctx.hc_mult = hc_mult
        ctx.hc_magnitude = hc_magnitude
        ctx.orig_shape = (B, S, M_s, H)
        ctx.orig_dtype = hidden_streams.dtype
        ctx.use_triton = use_triton
        return post_out, branch_in

    @staticmethod
    def backward(ctx, grad_post: Tensor, grad_branch_in: Tensor):
        (
            x_3d,
            fn_f,
            scale_f,
            dot,
            inv_rms,
            pre_logits,
            post_logits,
            pre_sig,
            post_sig,
            pre,
        ) = ctx.saved_tensors
        B, S, M_s, H = ctx.orig_shape
        T = B * S
        D = M_s * H
        hc_mult = ctx.hc_mult
        hc_magnitude = ctx.hc_magnitude
        device_type = x_3d.device.type

        with torch.amp.autocast(device_type=device_type, enabled=False):
            g_post = (
                grad_post.reshape(T, hc_mult).float()
                if grad_post is not None
                else torch.zeros((T, hc_mult), device=x_3d.device, dtype=torch.float32)
            )
            g_bi = (
                grad_branch_in.reshape(T, H).float()
                if grad_branch_in is not None
                else torch.zeros((T, H), device=x_3d.device, dtype=torch.float32)
            )

            if ctx.use_triton:
                g_pre = ihc_g_pre_bwd_triton(g_bi, x_3d)
            else:
                x_f = x_3d.float()
                g_pre = torch.zeros((T, hc_mult), device=x_3d.device, dtype=torch.float32)
                for s in range(hc_mult):
                    g_pre[:, s] = (g_bi * x_f[:, s, :]).sum(dim=-1)

            pre_scale, post_scale = scale_f.unbind(0)
            d_pre_lin = g_pre * pre_sig * (1.0 - pre_sig)
            d_post_lin = g_post * (hc_magnitude * post_sig * (1.0 - post_sig))

            g_pre_logits = d_pre_lin * pre_scale
            g_post_logits = d_post_lin * post_scale
            g_mixes = torch.cat([g_pre_logits, g_post_logits], dim=-1)

            g_pre_b = _canonical_token_sum_fp32(d_pre_lin, use_triton=ctx.use_triton)
            g_post_b = _canonical_token_sum_fp32(d_post_lin, use_triton=ctx.use_triton)
            g_base = torch.cat([g_pre_b, g_post_b], dim=-1)

            g_pre_scale = _canonical_token_sum_fp32(
                _canonical_stream_sum_fp32((d_pre_lin * pre_logits).unsqueeze(-1)).squeeze(-1),
                use_triton=ctx.use_triton,
            )
            g_post_scale = _canonical_token_sum_fp32(
                _canonical_stream_sum_fp32((d_post_lin * post_logits).unsqueeze(-1)).squeeze(-1),
                use_triton=ctx.use_triton,
            )
            g_scale = torch.stack([g_pre_scale, g_post_scale], dim=0)

            g_dot = g_mixes * inv_rms.unsqueeze(-1)
            g_inv_rms = _canonical_stream_sum_fp32((g_mixes * dot).unsqueeze(-1)).squeeze(-1)

            if ctx.use_triton:
                g_hidden_3d, g_fn = ihc_bwd_dhidden_dfn_triton(
                    x_3d, fn_f, g_dot, inv_rms, g_inv_rms, pre, g_bi, ctx.orig_dtype
                )
                g_hidden = g_hidden_3d.reshape(B, S, M_s, H)
                record_backward(
                    "hy41_ihc_premix",
                    kernel_id=f"{KERNEL_DHIDDEN_BWD_ID}+{KERNEL_DFN_BWD_ID}",
                    impl="triton_hy41_ihc_premix_fp32",
                    family="triton",
                )
            else:
                flat = x_3d.float().reshape(T, D)
                rms_coeff = -(g_inv_rms * (inv_rms**3)) / D
                dflat = g_dot @ fn_f + rms_coeff.unsqueeze(-1) * flat
                g_fn = g_dot.t() @ flat
                g_hidden_f = dflat.reshape(T, M_s, H) + pre.unsqueeze(-1) * g_bi.unsqueeze(-2)
                g_hidden = g_hidden_f.reshape(B, S, M_s, H).to(ctx.orig_dtype)
                record_backward(
                    "hy41_ihc_premix",
                    kernel_id="rl_engine.models.hy41_flash.ihc.reference",
                    impl="pytorch_hy41_ihc_premix_fp32",
                    family="pytorch",
                )

        return (
            g_hidden if ctx.needs_input_grad[0] else None,
            g_fn if ctx.needs_input_grad[1] else None,
            g_base if ctx.needs_input_grad[2] else None,
            g_scale if ctx.needs_input_grad[3] else None,
            None,
            None,
            None,
            None,
            None,
        )


class _IHCWritebackFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx, post: Tensor, branch_out: Tensor, residual: Tensor, use_triton: bool
    ) -> Tensor:
        device_type = residual.device.type
        with torch.amp.autocast(device_type=device_type, enabled=False):
            B, S, M_s, H = residual.shape
            T = B * S
            post_2d = post.reshape(T, M_s).float().contiguous()
            branch_2d = branch_out.reshape(T, H).contiguous()
            res_3d = residual.reshape(T, M_s, H).contiguous()
            if use_triton:
                out_3d = ihc_writeback_fwd_triton(post_2d, branch_2d, res_3d)
            else:
                out_3d = (
                    post_2d.unsqueeze(-1) * branch_2d.float().unsqueeze(-2) + res_3d.float()
                ).to(residual.dtype)
            ctx.save_for_backward(post_2d, branch_2d.float())
            ctx.orig_shape = (B, S, M_s, H)
            ctx.branch_dtype = branch_out.dtype
            ctx.res_dtype = residual.dtype
            ctx.use_triton = use_triton
            return out_3d.reshape(B, S, M_s, H)

    @staticmethod
    def backward(ctx, grad_out: Tensor):
        post_2d, branch_2d_f = ctx.saved_tensors
        B, S, M_s, H = ctx.orig_shape
        T = B * S
        device_type = post_2d.device.type
        with torch.amp.autocast(device_type=device_type, enabled=False):
            g_out_3d = grad_out.reshape(T, M_s, H).float().contiguous()
            if ctx.use_triton:
                dpost_2d = ihc_writeback_bwd_dpost_triton(g_out_3d, branch_2d_f)
                dbranch = ihc_writeback_bwd_dbranch_triton(
                    g_out_3d, post_2d, ctx.branch_dtype
                ).reshape(B, S, H)
                record_backward(
                    "hy41_ihc_writeback",
                    kernel_id=f"{KERNEL_WRITEBACK_BWD_ID}+{KERNEL_WRITEBACK_DBRANCH_BWD_ID}",
                    impl="triton_hy41_ihc_writeback_fp32",
                    family="triton",
                )
            else:
                dpost_2d = (g_out_3d * branch_2d_f.unsqueeze(-2)).sum(dim=-1)
                dbranch_f = _canonical_stream_sum_fp32(g_out_3d * post_2d.unsqueeze(-1))
                dbranch = dbranch_f.reshape(B, S, H).to(ctx.branch_dtype)
                record_backward(
                    "hy41_ihc_writeback",
                    kernel_id="rl_engine.models.hy41_flash.ihc.reference",
                    impl="pytorch_hy41_ihc_writeback_fp32",
                    family="pytorch",
                )
            dpost = dpost_2d.reshape(B, S, M_s)
            dres = g_out_3d.reshape(B, S, M_s, H).to(ctx.res_dtype)
        return (
            dpost if ctx.needs_input_grad[0] else None,
            dbranch if ctx.needs_input_grad[1] else None,
            dres if ctx.needs_input_grad[2] else None,
            None,
        )


class _HyperHeadFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: Tensor,
        hc_fn: Tensor,
        hc_base: Tensor,
        hc_scale: Tensor,
        hc_mult: int,
        hc_eps: float,
        rms_norm_eps: float,
        use_triton: bool,
    ) -> Tensor:
        device_type = x.device.type
        with torch.amp.autocast(device_type=device_type, enabled=False):
            B, S, M_s, H = x.shape
            T = B * S
            D = M_s * H
            x_3d = x.reshape(T, M_s, H).contiguous()
            fn_f = hc_fn.contiguous().float()
            base_f = hc_base.contiguous().float()
            scale_f = hc_scale.contiguous().float()

            if use_triton:
                flat = x_3d.reshape(T, D)
                dot, inv_rms = ihc_rms_dot_fwd_triton(flat, fn_f, rms_norm_eps)
            else:
                flat = x_3d.float().reshape(T, D).contiguous()
                inv_rms = torch.rsqrt(flat.square().mean(-1) + rms_norm_eps)
                dot = flat @ fn_f.t()

            mixes = dot * inv_rms.unsqueeze(-1)
            pre_sig = torch.sigmoid(mixes * scale_f + base_f)
            pre = pre_sig + hc_eps
            if use_triton:
                out = ihc_branch_mix_fwd_triton(pre, x_3d, x.dtype).reshape(B, S, H)
            else:
                out_f = _canonical_stream_sum_fp32(pre.unsqueeze(-1) * x_3d.float())
                out = out_f.to(x.dtype).reshape(B, S, H)

        ctx.save_for_backward(x_3d, fn_f, scale_f, dot, inv_rms, mixes, pre_sig, pre)
        ctx.hc_mult = hc_mult
        ctx.orig_shape = (B, S, M_s, H)
        ctx.orig_dtype = x.dtype
        ctx.use_triton = use_triton
        return out

    @staticmethod
    def backward(ctx, grad_out: Tensor):
        x_3d, fn_f, scale_f, dot, inv_rms, mixes, pre_sig, pre = ctx.saved_tensors
        B, S, M_s, H = ctx.orig_shape
        T = B * S
        D = M_s * H
        hc_mult = ctx.hc_mult
        device_type = x_3d.device.type

        with torch.amp.autocast(device_type=device_type, enabled=False):
            g_out = grad_out.reshape(T, H).float()
            if ctx.use_triton:
                g_pre = ihc_g_pre_bwd_triton(g_out, x_3d)
            else:
                x_f = x_3d.float()
                g_pre = torch.zeros((T, hc_mult), device=x_3d.device, dtype=torch.float32)
                for s in range(hc_mult):
                    g_pre[:, s] = (g_out * x_f[:, s, :]).sum(dim=-1)

            d_lin = g_pre * pre_sig * (1.0 - pre_sig)
            g_mixes = d_lin * scale_f
            g_base = _canonical_token_sum_fp32(d_lin, use_triton=ctx.use_triton)
            g_scale = _canonical_token_sum_fp32(
                _canonical_stream_sum_fp32((d_lin * mixes).unsqueeze(-1)).squeeze(-1),
                use_triton=ctx.use_triton,
            ).reshape(1)

            g_dot = g_mixes * inv_rms.unsqueeze(-1)
            g_inv_rms = _canonical_stream_sum_fp32((g_mixes * dot).unsqueeze(-1)).squeeze(-1)

            if ctx.use_triton:
                g_x_3d, g_fn = ihc_bwd_dhidden_dfn_triton(
                    x_3d, fn_f, g_dot, inv_rms, g_inv_rms, pre, g_out, ctx.orig_dtype
                )
                g_x = g_x_3d.reshape(B, S, M_s, H)
                record_backward(
                    "hy41_hyper_head",
                    kernel_id=f"{KERNEL_DHIDDEN_BWD_ID}+{KERNEL_DFN_BWD_ID}",
                    impl="triton_hy41_hyper_head_fp32",
                    family="triton",
                )
            else:
                flat = x_3d.float().reshape(T, D)
                rms_coeff = -(g_inv_rms * (inv_rms**3)) / D
                dflat = g_dot @ fn_f + rms_coeff.unsqueeze(-1) * flat
                g_fn = g_dot.t() @ flat
                g_x_f = dflat.reshape(T, M_s, H) + pre.unsqueeze(-1) * g_out.unsqueeze(-2)
                g_x = g_x_f.reshape(B, S, M_s, H).to(ctx.orig_dtype)
                record_backward(
                    "hy41_hyper_head",
                    kernel_id="rl_engine.models.hy41_flash.ihc.reference",
                    impl="pytorch_hy41_hyper_head_fp32",
                    family="pytorch",
                )

        return (
            g_x if ctx.needs_input_grad[0] else None,
            g_fn if ctx.needs_input_grad[1] else None,
            g_base if ctx.needs_input_grad[2] else None,
            g_scale if ctx.needs_input_grad[3] else None,
            None,
            None,
            None,
            None,
        )


def hy41_ihc_writeback(
    post: Tensor, branch_out: Tensor, residual: Tensor, *, use_triton: bool = True
) -> Tensor:
    """Apply strict FP32 iHC residual writeback."""
    if residual.ndim != 4:
        raise ValueError(f"residual must be 4D [B, S, hc_mult, H], got {tuple(residual.shape)}.")
    B, S, M_s, H = residual.shape
    if post.shape != (B, S, M_s):
        raise ValueError(f"post shape {tuple(post.shape)} != {(B, S, M_s)}.")
    if branch_out.shape != (B, S, H):
        raise ValueError(f"branch_out shape {tuple(branch_out.shape)} != {(B, S, H)}.")
    dispatch_triton = bool(use_triton and residual.is_cuda)
    if dispatch_triton and not _TRITON_AVAILABLE:
        raise RuntimeError("Triton is required when use_triton=True on CUDA.")
    return _IHCWritebackFn.apply(post, branch_out, residual, dispatch_triton)


class HYV4FlashHyperConnection(nn.Module):
    """Strict autocast-off FP32 4-stream independent Hyper-Connection."""

    def __init__(
        self,
        hidden_size: int = HY41_HIDDEN_SIZE,
        *,
        hc_mult: int = HY41_HC_MULT,
        hc_magnitude: float = HY41_HC_MAGNITUDE,
        hc_eps: float = HY41_HC_EPS,
        rms_norm_eps: float = HY41_RMS_NORM_EPS,
        use_triton: bool = True,
    ) -> None:
        super().__init__()
        if hc_mult != HY41_HC_MULT:
            raise ValueError(f"Hy4.1-flash requires hc_mult={HY41_HC_MULT}, got {hc_mult}.")
        self.hidden_size = int(hidden_size)
        self.hc_mult = int(hc_mult)
        self.hc_post_magnitude = float(hc_magnitude)
        self.hc_eps = float(hc_eps)
        self.rms_norm_eps = float(rms_norm_eps)
        self.use_triton = bool(use_triton)

        width = 2 * self.hc_mult
        self.fn = nn.Parameter(
            torch.empty(width, self.hc_mult * self.hidden_size, dtype=torch.float32)
        )
        self.base = nn.Parameter(torch.empty(width, dtype=torch.float32))
        self.scale = nn.Parameter(torch.empty(2, dtype=torch.float32))

    def forward(self, hidden_streams: Tensor) -> tuple[Tensor, Tensor]:
        _validate_streams(hidden_streams, self.hc_mult)
        if hidden_streams.shape[-1] != self.hidden_size:
            raise ValueError(
                f"Expected hidden_size={self.hidden_size}, got {hidden_streams.shape[-1]}."
            )
        _require_fp32_param(self.fn, "fn")
        _require_fp32_param(self.base, "base")
        _require_fp32_param(self.scale, "scale")
        dispatch_triton = bool(self.use_triton and hidden_streams.is_cuda)
        if dispatch_triton and not _TRITON_AVAILABLE:
            raise RuntimeError("Triton is required when use_triton=True on CUDA.")
        return _IHCPreMixFn.apply(
            hidden_streams,
            self.fn,
            self.base,
            self.scale,
            self.hc_mult,
            self.hc_post_magnitude,
            self.hc_eps,
            self.rms_norm_eps,
            dispatch_triton,
        )


class HYV4FlashHyperHead(nn.Module):
    """Strict autocast-off FP32 tail 4-stream HC collapse."""

    def __init__(
        self,
        hidden_size: int = HY41_HIDDEN_SIZE,
        *,
        hc_mult: int = HY41_HC_MULT,
        hc_eps: float = HY41_HC_EPS,
        rms_norm_eps: float = HY41_RMS_NORM_EPS,
        use_triton: bool = True,
    ) -> None:
        super().__init__()
        if hc_mult != HY41_HC_MULT:
            raise ValueError(f"Hy4.1-flash requires hc_mult={HY41_HC_MULT}, got {hc_mult}.")
        self.hidden_size = int(hidden_size)
        self.hc_mult = int(hc_mult)
        self.eps = float(hc_eps)
        self.rms_norm_eps = float(rms_norm_eps)
        self.use_triton = bool(use_triton)

        self.hc_fn = nn.Parameter(
            torch.empty(self.hc_mult, self.hc_mult * self.hidden_size, dtype=torch.float32)
        )
        self.hc_base = nn.Parameter(torch.empty(self.hc_mult, dtype=torch.float32))
        self.hc_scale = nn.Parameter(torch.empty(1, dtype=torch.float32))

    def forward(self, x: Tensor) -> Tensor:
        _validate_streams(x, self.hc_mult, name="x")
        if x.shape[-1] != self.hidden_size:
            raise ValueError(f"Expected hidden_size={self.hidden_size}, got {x.shape[-1]}.")
        _require_fp32_param(self.hc_fn, "hc_fn")
        _require_fp32_param(self.hc_base, "hc_base")
        _require_fp32_param(self.hc_scale, "hc_scale")
        dispatch_triton = bool(self.use_triton and x.is_cuda)
        if dispatch_triton and not _TRITON_AVAILABLE:
            raise RuntimeError("Triton is required when use_triton=True on CUDA.")
        return _HyperHeadFn.apply(
            x,
            self.hc_fn,
            self.hc_base,
            self.hc_scale,
            self.hc_mult,
            self.eps,
            self.rms_norm_eps,
            dispatch_triton,
        )


__all__ = [
    "CONTRACT",
    "HY41_HC_EPS",
    "HY41_HC_MAGNITUDE",
    "HY41_HC_MULT",
    "HY41_HIDDEN_SIZE",
    "HY41_RMS_NORM_EPS",
    "HYV4FlashHyperConnection",
    "HYV4FlashHyperHead",
    "hy41_ihc_writeback",
    "hyper_head_reference",
    "ihc_premix_reference",
    "ihc_writeback_reference",
]
