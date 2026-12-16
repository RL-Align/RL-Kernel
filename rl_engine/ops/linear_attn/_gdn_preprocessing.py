# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""First-order VJPs for the standalone GDN preprocessing operators."""

from contextlib import nullcontext

import torch
from torch.autograd.function import once_differentiable

from rl_engine.backends.shared.triton.linear_attn.gdn_gates import (
    L2NORM_EPS,
    SOFTPLUS_THRESHOLD,
    check_gate_inputs,
    gdn_gates,
    gdn_qk_l2norm,
)
from rl_engine.ops.autograd.vjp_fp32 import reduce_rows_fp32


def _dt_bias_gradient_rows(a, A_log, dt_bias, grad_g):
    s = a.float() + dt_bias.float()
    slope = torch.where(s <= SOFTPLUS_THRESHOLD, s.sigmoid(), 1.0)
    return grad_g * (-A_log.float().exp() * slope)


def _decay_gradient_rows(g, grad_g):
    return grad_g * g


class GDNDecayBeta(torch.autograd.Function):
    @staticmethod
    def forward(ctx, a, b, A_log, dt_bias):
        # Validate the original parameter layout before resolving storage views.
        if any(t.is_neg() for t in (a, b, A_log, dt_bias)):
            check_gate_inputs(a, b, A_log, dt_bias)
            a, b, A_log, dt_bias = (t.resolve_neg() for t in (a, b, A_log, dt_bias))
        with torch.cuda.device(a.device) if a.is_cuda else nullcontext():
            g, beta = gdn_gates(a, b, A_log, dt_bias)
        ctx.save_for_backward(a, A_log, dt_bias, g, beta)
        ctx.b_dtype = b.dtype
        return g, beta

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_g, grad_beta):
        a, A_log, dt_bias, g, beta = ctx.saved_tensors
        ds = _dt_bias_gradient_rows(a, A_log, dt_bias, grad_g)
        db = grad_beta * (beta * (1.0 - beta))
        return (
            ds.to(a.dtype),
            db.to(ctx.b_dtype),
            (
                reduce_rows_fp32(_decay_gradient_rows(g, grad_g)).to(A_log.dtype)
                if ctx.needs_input_grad[2]
                else None
            ),
            reduce_rows_fp32(ds).to(dt_bias.dtype) if ctx.needs_input_grad[3] else None,
        )


def _sum_row_pairs(partial):
    # Each pair depends only on the logical column indices.
    while partial.size(-1) > 1:
        end = partial.size(-1) // 2 * 2
        reduced = partial[..., :end:2] + partial[..., 1:end:2]
        if end != partial.size(-1):
            reduced = torch.cat((reduced, partial[..., -1:]), dim=-1)
        partial = reduced
    return partial


class GDNQKL2Norm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        x = x.resolve_neg()
        with torch.cuda.device(x.device) if x.is_cuda else nullcontext():
            out = gdn_qk_l2norm(x)
        ctx.save_for_backward(x)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out):
        (x,) = ctx.saved_tensors
        if not x.numel():
            return grad_out.to(x.dtype)
        x32 = x.float()
        r = torch.rsqrt(_sum_row_pairs(x32.square()) + L2NORM_EPS)
        dot = _sum_row_pairs(x32 * grad_out)
        return (grad_out * r - x32 * (r * r * r) * dot).to(x.dtype)
