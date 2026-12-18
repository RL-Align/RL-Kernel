# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Strict attention-residual mix (Kimi-K3.1-Pro, RFC #924 item 24 ``attnres_residual``).

``attn_res_mix(prefix_sum, block_residual, norm_weight, proj_weight, contract=...)`` scores the
``k`` block-start residuals and the current prefix sum with an RMS-normalised dot product
against ``norm_weight * proj_weight``, softmaxes the ``k + 1`` scores per token and returns
their weighted sum in the input dtype (NeMo AutoModel ``_attn_res_core``).

The forward and backward run the fused CUDA kernel ``attn-res-cuda-v1`` (frozen arithmetic in
``csrc/cuda/norm/attn_res.cu``). Parameter gradients are the per-token partial rows reduced over
tokens with the fixed left-fold kernel ``attn_res_reduce_rows`` (bit-identical to
``reduce_rows_fp32``, no atomics). Unknown
implementations, dtypes, shapes or devices are rejected; there is no silent fallback.
"""

from __future__ import annotations

import torch
from torch.autograd.function import once_differentiable

from rl_engine.contracts.operators.attn_res import ATTN_RES_PROFILE, AttnResContract

__all__ = [
    "ATTN_RES_PROFILES",
    "attn_res_mix",
    "attn_res_mix_param_grad_rows",
    "attn_res_mix_reference",
]

ATTN_RES_PROFILES = {"cuda": ATTN_RES_PROFILE}


def _backend():
    from rl_engine.backends.cuda.norm.attn_res import backend

    return backend()


def _forward(prefix, block, norm_weight, proj_weight, eps):
    tokens = prefix.shape[0]
    sw = norm_weight.float() * proj_weight.float()
    out = torch.empty_like(prefix)
    stats = torch.empty(3, tokens, block.shape[1] + 1, dtype=torch.float32, device=prefix.device)
    _backend().attn_res_fwd(prefix, block, sw, eps, out, stats)
    return out, sw, stats


def _backward(prefix, block, sw, grad_out, stats, want_rows):
    tokens, hidden = prefix.shape
    d_prefix = torch.empty_like(prefix)
    d_block = torch.empty_like(block)
    rows = (
        torch.empty(tokens, hidden, dtype=torch.float32, device=prefix.device)
        if want_rows
        else None
    )
    _backend().attn_res_bwd(prefix, block, sw, grad_out, stats, d_prefix, d_block, rows)
    return d_prefix, d_block, rows


class _AttnResMix(torch.autograd.Function):
    @staticmethod
    def forward(ctx, prefix, block, norm_weight, proj_weight, eps):
        out, sw, stats = _forward(prefix, block, norm_weight, proj_weight, eps)
        ctx.save_for_backward(prefix, block, norm_weight, proj_weight, sw, stats)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out):
        prefix, block, norm_weight, proj_weight, sw, stats = ctx.saved_tensors
        tokens, hidden = prefix.shape
        grad_out = grad_out.to(prefix.dtype).contiguous()
        want_w = ctx.needs_input_grad[2] or ctx.needs_input_grad[3]
        d_prefix, d_block, dsw_rows = _backward(prefix, block, sw, grad_out, stats, want_w)
        d_norm = d_proj = None
        if want_w:
            if tokens == 0:
                dsw = torch.zeros(hidden, dtype=torch.float32, device=prefix.device)
            else:
                dsw = _backend().attn_res_reduce_rows(dsw_rows)
            if ctx.needs_input_grad[2]:
                d_norm = (dsw * proj_weight.float()).to(norm_weight.dtype)
            if ctx.needs_input_grad[3]:
                d_proj = (dsw * norm_weight.float()).to(proj_weight.dtype)
        return d_prefix, d_block, d_norm, d_proj, None


def attn_res_mix(
    prefix_sum: torch.Tensor,
    block_residual: torch.Tensor,
    norm_weight: torch.Tensor,
    proj_weight: torch.Tensor,
    *,
    contract: AttnResContract,
    impl: str = "cuda",
) -> torch.Tensor:
    """Strict AttnRes mix of ``prefix_sum [T, H]`` with ``block_residual [T, k, H]`` -> ``[T, H]``.

    ``norm_weight`` / ``proj_weight`` are ``[H]`` (squeeze NeMo's ``[1, H]`` projection first).
    The result has the dtype of ``prefix_sum``; all math is FP32 inside the kernel.
    """
    _check(prefix_sum, block_residual, norm_weight, proj_weight, contract, impl)
    return _AttnResMix.apply(prefix_sum, block_residual, norm_weight, proj_weight, contract.eps)


def _check(prefix_sum, block_residual, norm_weight, proj_weight, contract, impl) -> None:
    if not isinstance(contract, AttnResContract):
        raise ValueError("contract must be an AttnResContract")
    if impl not in ATTN_RES_PROFILES:
        raise ValueError(
            f"unknown attn_res impl {impl!r}; expected one of {sorted(ATTN_RES_PROFILES)}"
        )
    if ATTN_RES_PROFILES[impl] != contract.profile:
        raise ValueError(f"impl {impl!r} does not implement profile {contract.profile!r}")
    contract.validate(prefix_sum, block_residual, norm_weight, proj_weight)
    if not prefix_sum.is_cuda:
        raise ValueError("attn_res_mix requires CUDA tensors")
    if torch.version.hip is not None:
        raise ValueError("attn_res_mix has no ROCm build")
    for name, t in (
        ("prefix_sum", prefix_sum),
        ("block_residual", block_residual),
        ("norm_weight", norm_weight),
        ("proj_weight", proj_weight),
    ):
        if not t.is_contiguous():
            raise ValueError(f"{name} must be contiguous")


def attn_res_mix_param_grad_rows(
    prefix_sum: torch.Tensor,
    block_residual: torch.Tensor,
    norm_weight: torch.Tensor,
    proj_weight: torch.Tensor,
    grad_out: torch.Tensor,
    *,
    contract: AttnResContract,
    impl: str = "cuda",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Backward without autograd: ``(d_prefix, d_block, score_weight_rows)``.

    ``score_weight_rows [T, H]`` (FP32) are the per-token partial gradients of
    ``norm_weight * proj_weight``. Each row is bitwise independent of the rest of the batch, so a
    caller that aggregates rows by logical token order (``reduce_rows_fp32``) gets the same bits
    however the tokens were batched. ``d_norm = reduce_rows_fp32(rows) * proj_weight`` and
    ``d_proj = reduce_rows_fp32(rows) * norm_weight`` (FP32 products, cast to the weight dtype)
    reproduce what autograd through ``attn_res_mix`` returns.
    """
    _check(prefix_sum, block_residual, norm_weight, proj_weight, contract, impl)
    if grad_out.shape != prefix_sum.shape or grad_out.dtype != prefix_sum.dtype:
        raise ValueError("grad_out must match prefix_sum in shape and dtype")
    if not grad_out.is_contiguous() or grad_out.device != prefix_sum.device:
        raise ValueError("grad_out must be contiguous on the input device")
    with torch.no_grad():
        _, sw, stats = _forward(prefix_sum, block_residual, norm_weight, proj_weight, contract.eps)
        return _backward(prefix_sum, block_residual, sw, grad_out, stats, True)


def attn_res_mix_reference(
    prefix_sum: torch.Tensor,
    block_residual: torch.Tensor,
    norm_weight: torch.Tensor,
    proj_weight: torch.Tensor,
    eps: float,
    dtype: torch.dtype = torch.float64,
) -> torch.Tensor:
    """Pure-torch mirror of NeMo's ``_attn_res_core`` evaluated in ``dtype`` (FP64 default).

    ``values = cat(block_residual, prefix_sum)`` (prefix last), ``keys = v * rsqrt(mean(v^2) +
    eps)``, logits ``sum(keys * (norm_weight * proj_weight))``, softmax over the entries, and the
    probability-weighted sum. Differentiable; returns ``dtype`` (no cast to the input dtype).
    """
    values = torch.cat((block_residual, prefix_sum.unsqueeze(1)), dim=1).to(dtype)
    variance = values.pow(2).mean(-1, keepdim=True)
    keys = values * torch.rsqrt(variance + eps)
    score_weight = norm_weight.to(dtype) * proj_weight.to(dtype)
    probabilities = (keys * score_weight).sum(-1).softmax(-1)
    return (probabilities.unsqueeze(-1) * values).sum(dim=1)
