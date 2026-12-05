# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Fixed-order BF16 projections and fused four-stream gate mixing."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

from rl_engine.backends.shared.triton.gemm.det_gemm import _det_gemm_fp32_kernel
from rl_engine.reference.mhc.qwen4_hc import HIDDEN, STREAMS, WIDTH


def _matmul(a, b):
    m, k = a.shape
    n = b.shape[1]
    out = a.new_empty((m, n))
    block_n = 64 if n == WIDTH else 32
    # Launch the existing FP32 accumulator kernel with BF16 tensor-core inputs.
    # The K tile and accumulation order are fixed for all batch sizes.
    _det_gemm_fp32_kernel[(triton.cdiv(m, 32), triton.cdiv(n, block_n))](
        a,
        b,
        out,
        m,
        n,
        k,
        *a.stride(),
        *b.stride(),
        *out.stride(),
        BLOCK_M=32,
        BLOCK_N=block_n,
        BLOCK_K=64,
        PROMOTE_INPUTS=False,
        num_warps=4,
    )
    return out


class _Linear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight):
        ctx.save_for_backward(x, weight)
        return _matmul(x, weight.t())

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        x, weight = ctx.saved_tensors
        grad = grad.contiguous()
        return (
            _matmul(grad, weight) if ctx.needs_input_grad[0] else None,
            _matmul(grad.t(), x) if ctx.needs_input_grad[1] else None,
        )


def linear_cuda(x, weight):
    return _Linear.apply(x, weight)


@triton.jit
def _mix_forward(
    x,
    logits,
    out,
    x_row,
    x_col,
    g_row,
    g_col,
    H: tl.constexpr,
    HC: tl.constexpr,
    BLOCK: tl.constexpr,
    launch_pdl: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    if launch_pdl:
        tl.extra.cuda.gdc_wait()
    acc = tl.full((BLOCK,), 0, tl.float32)
    for stream in tl.static_range(HC):
        offset = stream * H + col
        value = tl.load(x + row * x_row + offset * x_col).to(tl.float32)
        gate = tl.sigmoid(tl.load(logits + row * g_row + offset * g_col).to(tl.float32))
        acc = tl.fma(value, gate, acc)
    if launch_pdl:
        tl.extra.cuda.gdc_launch_dependents()
    tl.store(out + row * H + col, acc / HC)


@triton.jit
def _mix_backward(
    x,
    logits,
    dy,
    dx,
    d_logits,
    x_row,
    x_col,
    g_row,
    g_col,
    dy_row,
    dy_col,
    H: tl.constexpr,
    HC: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    grad = tl.load(dy + row * dy_row + (col % H) * dy_col).to(tl.float32) / HC
    gate = tl.sigmoid(tl.load(logits + row * g_row + col * g_col).to(tl.float32))
    offset = row * (H * HC) + col
    if dx is not None:
        tl.store(dx + offset, grad * gate)
    if d_logits is not None:
        value = tl.load(x + row * x_row + col * x_col).to(tl.float32)
        tl.store(d_logits + offset, (grad * value) * gate * (1.0 - gate))


class _GateMix(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, logits, launch_pdl):
        ctx.save_for_backward(x, logits)
        out = x.new_empty((x.shape[0], HIDDEN))
        _mix_forward[(x.shape[0], HIDDEN // 512)](
            x,
            logits,
            out,
            *x.stride(),
            *logits.stride(),
            H=HIDDEN,
            HC=STREAMS,
            BLOCK=512,
            launch_pdl=launch_pdl,
        )
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        x, logits = ctx.saved_tensors
        dx = x.new_empty(x.shape) if ctx.needs_input_grad[0] else None
        d_logits = logits.new_empty(logits.shape) if ctx.needs_input_grad[1] else None
        _mix_backward[(x.shape[0], x.shape[1] // 512)](
            x,
            logits,
            grad,
            dx,
            d_logits,
            *x.stride(),
            *logits.stride(),
            *grad.stride(),
            H=HIDDEN,
            HC=STREAMS,
            BLOCK=512,
        )
        return dx, d_logits, None


def gate_mix_cuda(x, logits, *, launch_pdl=False):
    return _GateMix.apply(x, logits, launch_pdl)


@triton.jit
def _write_back(
    residual,
    block,
    injection,
    out,
    r_row,
    r_col,
    b_row,
    b_col,
    i_row,
    i_col,
    H: tl.constexpr,
    HC: tl.constexpr,
    BLOCK: tl.constexpr,
    launch_pdl: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    stream = tl.arange(0, HC)
    offset = stream[:, None] * H + col[None, :]
    if launch_pdl:
        tl.extra.cuda.gdc_wait()
    r = tl.load(residual + row * r_row + offset * r_col).to(tl.float32)
    update = tl.load(block + row * b_row + col * b_col).to(tl.float32)
    if injection is None:
        value = r + update[None, :]
    else:
        logits = tl.load(injection + row * i_row + stream * i_col).to(tl.float32)
        gain = 2.0 * tl.sigmoid(logits / HC)
        value = tl.fma(update[None, :], gain[:, None], r)
    if launch_pdl:
        tl.extra.cuda.gdc_launch_dependents()
    tl.store(out + row * (H * HC) + offset, value)


class _WriteBack(torch.autograd.Function):
    @staticmethod
    def forward(ctx, residual, block, injection, launch_pdl):
        ctx.save_for_backward(block, injection)
        out = residual.new_empty(residual.shape)
        _write_back[(residual.shape[0], HIDDEN // 512)](
            residual,
            block,
            injection,
            out,
            *residual.stride(),
            *block.stride(),
            *((0, 0) if injection is None else injection.stride()),
            H=HIDDEN,
            HC=STREAMS,
            BLOCK=512,
            launch_pdl=launch_pdl,
        )
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        block, injection = ctx.saved_tensors
        d_residual = grad if ctx.needs_input_grad[0] else None
        d_block = d_injection = None
        if ctx.needs_input_grad[1] or ctx.needs_input_grad[2]:
            dy = grad.unflatten(1, (STREAMS, HIDDEN)).float()
            gate = None if injection is None else (injection.float() / STREAMS).sigmoid()
            if ctx.needs_input_grad[1]:
                scaled = dy if gate is None else dy * (2 * gate)[..., None]
                d_block = scaled.sum(dim=1).to(grad.dtype)
            if ctx.needs_input_grad[2]:
                weighted = (dy * block.float()[:, None, :]).sum(dim=-1)
                d_injection = (weighted * (2 / STREAMS) * gate * (1 - gate)).to(grad.dtype)
        return d_residual, d_block, d_injection, None


def write_back_cuda(residual, block, injection, *, launch_pdl=False):
    return _WriteBack.apply(residual, block, injection, launch_pdl)
