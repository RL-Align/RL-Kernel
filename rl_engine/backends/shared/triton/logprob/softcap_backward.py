# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Shared BF16 backward, reusing the fixed-order GEMM kernel and model epilogue."""

import torch
import triton

from rl_engine.backends.shared.triton.gemm.det_gemm import _det_gemm_fp32_kernel
from rl_engine.reference.logprob.softcap_linear_logp import (
    ROW_TILE,
    VOCAB_TILE,
    _empty_backward,
    softcap_transform,
)


def _bf16_gemm(a, b, out=None):
    """Use BF16 tensor cores with FP32 accumulation and an optional final output cast."""
    m, k = a.shape
    n = b.size(1)
    # Write the completed dW tile in wider contiguous strips; keep the same K order.
    block_n = 64 if out is None else 128
    if out is None:
        out = torch.empty((m, n), device=a.device, dtype=torch.float32)
    _det_gemm_fp32_kernel[(triton.cdiv(m, 64), triton.cdiv(n, block_n))](
        a,
        b,
        out,
        m,
        n,
        k,
        *a.stride(),
        *b.stride(),
        *out.stride(),
        BLOCK_M=64,
        BLOCK_N=block_n,
        BLOCK_K=32,
        PROMOTE_INPUTS=False,
        enable_fp_fusion=False,
    )
    return out


def bf16_softcap_linear_logp_backward(
    grad_logp,
    hidden,
    weight,
    target,
    bias,
    lse,
    *,
    selected_logp,
    cap,
    multiplier,
    lead_shape,
    hidden_dtype,
    weight_dtype,
    bias_dtype,
    compute_grad_hidden=True,
    compute_grad_weight=True,
    compute_grad_bias=True,
):
    """Keep row/vocabulary reduction order; bound FP32 dW scratch to one tile."""
    n, d = hidden.shape
    for tensor in (grad_logp, lse, selected_logp):
        if tensor.numel() != n or tensor.device != hidden.device:
            raise ValueError(
                "grad_logp, lse and selected_logp must have one value per row on the hidden device"
            )
    if n == 0:
        return _empty_backward(
            hidden,
            weight,
            bias,
            lead_shape,
            hidden_dtype,
            weight_dtype,
            bias_dtype,
            compute_grad_hidden,
            compute_grad_weight,
            compute_grad_bias,
        )
    # Fixed GEMM tiles mask tails; output row count does not select a different reduction.
    vocab = weight.size(0)
    grad = grad_logp.reshape(-1).float()
    target = target.reshape(-1).to(device=hidden.device, dtype=torch.long)
    hp, tp, gp, lp = hidden, target, grad, lse.reshape(-1).float()
    target_grad = -torch.expm1(selected_logp.reshape(-1).float())
    gh = (
        torch.zeros(hp.shape, device=hidden.device, dtype=torch.float32)
        if compute_grad_hidden
        else None
    )
    gw = torch.empty_like(weight, dtype=weight_dtype) if compute_grad_weight else None
    gb = (
        torch.empty_like(bias, dtype=bias_dtype) if bias is not None and compute_grad_bias else None
    )

    row_ids = torch.arange(min(n, ROW_TILE), device=hidden.device)
    # Vocabulary outermost permits casting each finished dW tile only once.
    with torch.cuda.device(hidden.device):
        for v0 in range(0, vocab, VOCAB_TILE):
            v1 = min(v0 + VOCAB_TILE, vocab)
            wt = weight[v0:v1]
            dw = None
            db = None
            for r0 in range(0, hp.size(0), ROW_TILE):
                rows = hp[r0 : r0 + ROW_TILE]
                rows_idx = row_ids[: rows.size(0)]
                logits = _bf16_gemm(rows, wt.t())
                if bias is not None:
                    logits += bias[v0:v1].float()
                with torch.inference_mode(False), torch.enable_grad():
                    projected = logits.detach().bfloat16().requires_grad_(True)
                    z_bf16 = softcap_transform(projected, cap, multiplier)
                dz = -torch.exp(z_bf16.detach().float() - lp[r0 : r0 + ROW_TILE, None])
                local = tp[r0 : r0 + ROW_TILE] - v0
                owns = (local >= 0) & (local < v1 - v0)
                col = local.clamp(0, v1 - v0 - 1)
                dz[rows_idx, col] = torch.where(
                    owns, target_grad[r0 : r0 + ROW_TILE], dz[rows_idx, col]
                )
                dz *= gp[r0 : r0 + ROW_TILE, None]
                with torch.inference_mode(False):
                    dx = torch.autograd.grad(z_bf16, projected, dz.bfloat16())[0]
                if gh is not None:
                    gh[r0 : r0 + ROW_TILE] += _bf16_gemm(dx, wt)
                if gw is not None and n <= ROW_TILE:
                    # One row block finishes dW, so store directly in its final dtype.
                    _bf16_gemm(dx.t(), rows, out=gw[v0:v1])
                elif gw is not None:
                    update = _bf16_gemm(dx.t(), rows)
                    if dw is None:
                        dw = update
                    else:
                        dw += update
                if gb is not None:
                    update_b = dx.float().sum(dim=0)
                    if db is None:
                        db = update_b
                    else:
                        db += update_b
            if gw is not None and n > ROW_TILE:
                gw[v0:v1] = dw.to(weight_dtype)
            if gb is not None:
                gb[v0:v1] = db.to(bias_dtype)
    gh = gh[:n].to(hidden_dtype).reshape(tuple(lead_shape) + (d,)) if gh is not None else None
    return gh, gw, gb
