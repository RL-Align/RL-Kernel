# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""CUDA MAGI-2 Preview mHC transforms and Sinkhorn reduction (RFC #1114 row 11).

The numeric contract is ``rl_engine.kernels.ops.pytorch.mhc.magi2_mhc``. The compiled
kernels in ``csrc/cuda/mhc/magi2_mhc.cu`` are byte-equal to that golden on CUDA for
forward and backward. ``alpha`` and ``bias`` are frozen, so backward returns gradients for
the per-token inputs only and never reduces across packed rows.
"""

from __future__ import annotations

import importlib

import torch
from torch import Tensor
from torch.version import hip as torch_hip

from rl_engine.kernels.ops.pytorch.mhc.magi2_mhc import (
    HC,
    POST_MULT,
    SK_EPS,
    SK_ITERS,
)

PROFILE = "magi2-mhc-v1"
BACKEND_ID = "cuda.magi2.mhc_sinkhorn"
_SYMBOLS = (
    "magi2_mhc_pre_affine",
    "magi2_mhc_post_affine",
    "magi2_mhc_res_sinkhorn",
    "magi2_mhc_apply_pre",
    "magi2_mhc_apply_post",
    "magi2_mhc_apply_pre_backward",
    "magi2_mhc_apply_post_backward",
    "magi2_mhc_pre_affine_backward",
    "magi2_mhc_post_affine_backward",
    "magi2_mhc_res_sinkhorn_backward",
)


def _extension():
    if torch_hip is not None or not torch.cuda.is_available():
        raise RuntimeError("MAGI-2 mHC requires NVIDIA CUDA")
    try:
        ext = importlib.import_module("rl_engine._C")
    except ImportError as exc:
        raise RuntimeError("Build the CUDA extension first") from exc
    missing = [name for name in _SYMBOLS if not hasattr(ext, name)]
    if missing:
        raise RuntimeError(f"rl_engine._C lacks {missing}; rebuild the CUDA extension")
    return ext


def _bf16_out(out_dtype: torch.dtype) -> bool:
    if out_dtype not in (torch.bfloat16, torch.float32):
        raise ValueError(f"out_dtype must be bfloat16 or float32, got {out_dtype}")
    return out_dtype == torch.bfloat16


def _check_affine_inputs(
    raw: Tensor, alpha: Tensor, bias: Tensor, rank: int, name: str
) -> None:
    tail = (HC,) if rank == 2 else (HC, HC)
    if raw.ndim != rank or tuple(raw.shape[1:]) != tail:
        raise ValueError(f"{name} must have shape [T, {', '.join(str(x) for x in tail)}]")
    if raw.dtype != torch.float32:
        raise ValueError(f"{name} must be float32, got {raw.dtype}")
    if not raw.is_cuda:
        raise ValueError(f"{name} must be on CUDA")
    if alpha.numel() != 1 or alpha.ndim > 1:
        raise ValueError(f"alpha must be a scalar or shape [1], got {tuple(alpha.shape)}")
    if alpha.dtype != torch.float32 or bias.dtype != torch.float32:
        raise ValueError("alpha and bias must be float32")
    if tuple(bias.shape) != tail:
        raise ValueError(f"bias must have shape {tail}, got {tuple(bias.shape)}")
    if alpha.device != raw.device or bias.device != raw.device:
        raise ValueError("raw, alpha and bias must be on the same device")


def _check_streams(x: Tensor, name: str) -> None:
    if x.ndim != 3 or x.shape[1] != HC:
        raise ValueError(f"{name} must have shape [T, {HC}, H], got {tuple(x.shape)}")
    if x.shape[2] <= 0 or x.shape[2] % 8 != 0:
        raise ValueError(f"{name} hidden size must be a positive multiple of 8, got {x.shape[2]}")
    if x.dtype not in (torch.bfloat16, torch.float32):
        raise ValueError(f"{name} must be bfloat16 or float32, got {x.dtype}")
    if not x.is_cuda:
        raise ValueError(f"{name} must be on CUDA")


def _check_transform_output(x: Tensor, rank: int, dtype: torch.dtype, t: int, name: str) -> None:
    tail = (HC,) if rank == 2 else (HC, HC)
    if x.ndim != rank or x.shape[0] != t or tuple(x.shape[1:]) != tail:
        raise ValueError(f"{name} must have shape [{t}, {', '.join(map(str, tail))}]")
    if x.dtype != dtype:
        raise ValueError(f"{name} must have dtype {dtype}, got {x.dtype}")
    if not x.is_cuda:
        raise ValueError(f"{name} must be on CUDA")


def _check_grad(x: Tensor, shape: tuple[int, ...], name: str) -> None:
    if tuple(x.shape) != shape:
        raise ValueError(f"{name} must have shape {shape}, got {tuple(x.shape)}")
    if x.dtype not in (torch.bfloat16, torch.float32):
        raise ValueError(f"{name} must be bfloat16 or float32, got {x.dtype}")
    if not x.is_cuda:
        raise ValueError(f"{name} must be on CUDA")


def _alpha(alpha: Tensor) -> Tensor:
    return alpha.reshape(1).contiguous()


def _check_sinkhorn_args(iters: int, eps: float) -> None:
    if not isinstance(iters, int) or iters < 1:
        raise ValueError(f"iters must be a positive integer, got {iters}")
    if iters > 20:
        raise ValueError(f"CUDA MAGI-2 mHC supports at most 20 Sinkhorn iterations, got {iters}")
    if not isinstance(eps, (int, float)) or not torch.isfinite(torch.tensor(float(eps))):
        raise ValueError(f"eps must be a positive finite number, got {eps}")
    if eps <= 0:
        raise ValueError(f"eps must be a positive finite number, got {eps}")


# --------------------------------------------------------------------------- raw CUDA API


def mhc_pre_affine_cuda(
    raw_pre: Tensor,
    alpha_pre: Tensor,
    bias_pre: Tensor,
    matmul_scale_value: float,
    *,
    out_dtype: torch.dtype = torch.bfloat16,
) -> Tensor:
    _check_affine_inputs(raw_pre, alpha_pre, bias_pre, 2, "raw_pre")
    return _extension().magi2_mhc_pre_affine(
        raw_pre.contiguous(),
        _alpha(alpha_pre),
        bias_pre.contiguous(),
        float(matmul_scale_value),
        _bf16_out(out_dtype),
    )


def mhc_post_affine_cuda(
    raw_post: Tensor,
    alpha_post: Tensor,
    bias_post: Tensor,
    matmul_scale_value: float,
    *,
    out_dtype: torch.dtype = torch.bfloat16,
) -> Tensor:
    _check_affine_inputs(raw_post, alpha_post, bias_post, 2, "raw_post")
    return _extension().magi2_mhc_post_affine(
        raw_post.contiguous(),
        _alpha(alpha_post),
        bias_post.contiguous(),
        float(matmul_scale_value),
        _bf16_out(out_dtype),
    )


def mhc_res_sinkhorn_cuda(
    raw_res: Tensor,
    alpha_res: Tensor,
    bias_res: Tensor,
    matmul_scale_value: float,
    *,
    iters: int = SK_ITERS,
    eps: float = SK_EPS,
    out_dtype: torch.dtype = torch.bfloat16,
) -> Tensor:
    _check_affine_inputs(raw_res, alpha_res, bias_res, 3, "raw_res")
    _check_sinkhorn_args(iters, eps)
    return _extension().magi2_mhc_res_sinkhorn(
        raw_res.contiguous(),
        _alpha(alpha_res),
        bias_res.contiguous(),
        float(matmul_scale_value),
        int(iters),
        float(eps),
        _bf16_out(out_dtype),
    )


def mhc_apply_pre_cuda(h_pre: Tensor, streams: Tensor) -> Tensor:
    _check_streams(streams, "streams")
    _check_transform_output(h_pre, 2, streams.dtype, streams.shape[0], "h_pre")
    return _extension().magi2_mhc_apply_pre(h_pre.contiguous(), streams.contiguous())


def mhc_apply_post_cuda(
    streams: Tensor, sublayer_out: Tensor, h_post: Tensor, h_res: Tensor
) -> Tensor:
    _check_streams(streams, "streams")
    t, h = streams.shape[0], streams.shape[2]
    _check_grad(sublayer_out, (t, h), "sublayer_out")
    if sublayer_out.dtype != streams.dtype:
        raise ValueError("sublayer_out must have the same dtype as streams")
    _check_transform_output(h_post, 2, streams.dtype, t, "h_post")
    _check_transform_output(h_res, 3, streams.dtype, t, "h_res")
    return _extension().magi2_mhc_apply_post(
        streams.contiguous(),
        sublayer_out.contiguous(),
        h_post.contiguous(),
        h_res.contiguous(),
    )


def mhc_apply_pre_backward_cuda(
    dy: Tensor, h_pre: Tensor, streams: Tensor
) -> tuple[Tensor, Tensor]:
    _check_streams(streams, "streams")
    t, h = streams.shape[0], streams.shape[2]
    _check_transform_output(h_pre, 2, streams.dtype, t, "h_pre")
    _check_grad(dy, (t, h), "dy")
    return tuple(
        _extension().magi2_mhc_apply_pre_backward(
            dy.contiguous(), h_pre.contiguous(), streams.contiguous()
        )
    )


def mhc_apply_post_backward_cuda(
    d_new: Tensor,
    streams: Tensor,
    sublayer_out: Tensor,
    h_post: Tensor,
    h_res: Tensor,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    _check_streams(streams, "streams")
    t, h = streams.shape[0], streams.shape[2]
    _check_grad(d_new, (t, HC, h), "d_new")
    _check_grad(sublayer_out, (t, h), "sublayer_out")
    if sublayer_out.dtype != streams.dtype:
        raise ValueError("sublayer_out must have the same dtype as streams")
    _check_transform_output(h_post, 2, streams.dtype, t, "h_post")
    _check_transform_output(h_res, 3, streams.dtype, t, "h_res")
    return tuple(
        _extension().magi2_mhc_apply_post_backward(
            d_new.contiguous(),
            streams.contiguous(),
            sublayer_out.contiguous(),
            h_post.contiguous(),
            h_res.contiguous(),
        )
    )


def mhc_pre_affine_backward_cuda(
    d_hpre: Tensor,
    raw_pre: Tensor,
    alpha_pre: Tensor,
    bias_pre: Tensor,
    matmul_scale_value: float,
) -> Tensor:
    _check_affine_inputs(raw_pre, alpha_pre, bias_pre, 2, "raw_pre")
    _check_grad(d_hpre, (raw_pre.shape[0], HC), "d_hpre")
    return _extension().magi2_mhc_pre_affine_backward(
        d_hpre.contiguous(),
        raw_pre.contiguous(),
        _alpha(alpha_pre),
        bias_pre.contiguous(),
        float(matmul_scale_value),
    )


def mhc_post_affine_backward_cuda(
    d_hpost: Tensor,
    raw_post: Tensor,
    alpha_post: Tensor,
    bias_post: Tensor,
    matmul_scale_value: float,
) -> Tensor:
    _check_affine_inputs(raw_post, alpha_post, bias_post, 2, "raw_post")
    _check_grad(d_hpost, (raw_post.shape[0], HC), "d_hpost")
    return _extension().magi2_mhc_post_affine_backward(
        d_hpost.contiguous(),
        raw_post.contiguous(),
        _alpha(alpha_post),
        bias_post.contiguous(),
        float(matmul_scale_value),
    )


def mhc_res_sinkhorn_backward_cuda(
    d_hres: Tensor,
    raw_res: Tensor,
    alpha_res: Tensor,
    bias_res: Tensor,
    matmul_scale_value: float,
    *,
    iters: int = SK_ITERS,
    eps: float = SK_EPS,
) -> Tensor:
    _check_affine_inputs(raw_res, alpha_res, bias_res, 3, "raw_res")
    _check_grad(d_hres, (raw_res.shape[0], HC, HC), "d_hres")
    _check_sinkhorn_args(iters, eps)
    return _extension().magi2_mhc_res_sinkhorn_backward(
        d_hres.contiguous(),
        raw_res.contiguous(),
        _alpha(alpha_res),
        bias_res.contiguous(),
        float(matmul_scale_value),
        int(iters),
        float(eps),
    )


# --------------------------------------------------------------------------- autograd


def _zeros_if_none(g: Tensor | None, like: Tensor, shape: tuple[int, ...]) -> Tensor:
    return torch.zeros(shape, dtype=torch.float32, device=like.device) if g is None else g


class MhcPreAffineFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, raw_pre, alpha_pre, bias_pre, scale, out_dtype):
        ctx.save_for_backward(raw_pre, alpha_pre, bias_pre)
        ctx.scale = scale
        ctx.out_dtype = out_dtype
        return mhc_pre_affine_cuda(raw_pre, alpha_pre, bias_pre, scale, out_dtype=out_dtype)

    @staticmethod
    def backward(ctx, d_hpre):
        raw_pre, alpha_pre, bias_pre = ctx.saved_tensors
        d_hpre = _zeros_if_none(d_hpre, raw_pre, (raw_pre.shape[0], HC))
        return (
            mhc_pre_affine_backward_cuda(d_hpre, raw_pre, alpha_pre, bias_pre, ctx.scale),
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
        ctx.out_dtype = out_dtype
        return mhc_post_affine_cuda(raw_post, alpha_post, bias_post, scale, out_dtype=out_dtype)

    @staticmethod
    def backward(ctx, d_hpost):
        raw_post, alpha_post, bias_post = ctx.saved_tensors
        d_hpost = _zeros_if_none(d_hpost, raw_post, (raw_post.shape[0], HC))
        return (
            mhc_post_affine_backward_cuda(d_hpost, raw_post, alpha_post, bias_post, ctx.scale),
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
        ctx.out_dtype = out_dtype
        return mhc_res_sinkhorn_cuda(
            raw_res, alpha_res, bias_res, scale, iters=iters, eps=eps, out_dtype=out_dtype
        )

    @staticmethod
    def backward(ctx, d_hres):
        raw_res, alpha_res, bias_res = ctx.saved_tensors
        d_hres = _zeros_if_none(d_hres, raw_res, (raw_res.shape[0], HC, HC))
        return (
            mhc_res_sinkhorn_backward_cuda(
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
        return mhc_apply_pre_cuda(h_pre, streams)

    @staticmethod
    def backward(ctx, dy):
        h_pre, streams = ctx.saved_tensors
        t, h = streams.shape[0], streams.shape[2]
        dy = _zeros_if_none(dy, streams, (t, h))
        d_streams, d_hpre = mhc_apply_pre_backward_cuda(dy, h_pre, streams)
        return d_hpre, d_streams


class MhcApplyPostFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, streams, sublayer_out, h_post, h_res):
        ctx.save_for_backward(streams, sublayer_out, h_post, h_res)
        return mhc_apply_post_cuda(streams, sublayer_out, h_post, h_res)

    @staticmethod
    def backward(ctx, d_new):
        streams, sublayer_out, h_post, h_res = ctx.saved_tensors
        t, h = streams.shape[0], streams.shape[2]
        d_new = _zeros_if_none(d_new, streams, (t, HC, h))
        d_out, d_streams, d_hpost, d_hres = mhc_apply_post_backward_cuda(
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
    """Autograd ``h_pre = sigmoid(alpha * scale * raw_pre + bias)``."""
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
    """Autograd ``h_post = 2 * sigmoid(alpha * scale * raw_post + bias)``."""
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
    """Autograd 20-iteration Sinkhorn reduction."""
    return MhcResSinkhornFunction.apply(
        raw_res, alpha_res, bias_res, float(matmul_scale_value), int(iters), float(eps), out_dtype
    )


def mhc_apply_pre(h_pre: Tensor, streams: Tensor) -> Tensor:
    """Autograd four-stream -> single-stream mix."""
    return MhcApplyPreFunction.apply(h_pre, streams)


def mhc_apply_post(
    streams: Tensor, sublayer_out: Tensor, h_post: Tensor, h_res: Tensor
) -> Tensor:
    """Autograd sublayer output + four-stream residual mix."""
    return MhcApplyPostFunction.apply(streams, sublayer_out, h_post, h_res)


__all__ = [
    "BACKEND_ID",
    "PROFILE",
    "mhc_apply_post",
    "mhc_apply_post_backward_cuda",
    "mhc_apply_post_cuda",
    "mhc_apply_pre",
    "mhc_apply_pre_backward_cuda",
    "mhc_apply_pre_cuda",
    "mhc_post_affine",
    "mhc_post_affine_backward_cuda",
    "mhc_post_affine_cuda",
    "mhc_pre_affine",
    "mhc_pre_affine_backward_cuda",
    "mhc_pre_affine_cuda",
    "mhc_res_sinkhorn",
    "mhc_res_sinkhorn_backward_cuda",
    "mhc_res_sinkhorn_cuda",
]
