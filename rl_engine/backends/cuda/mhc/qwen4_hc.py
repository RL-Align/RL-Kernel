# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Fixed-order BF16 projections and fused four-stream gate mixing."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

from rl_engine.backends.shared.triton.gemm.det_gemm import _det_gemm_fp32_kernel
from rl_engine.reference.mhc.qwen4_hc import HIDDEN, RANK, STREAMS, WIDTH

_EPILOGUE_TILE = 1024
_GEMM_TILE_M = 32


def _matmul(a, b, *, is_wgrad: bool = False):
    m, k = a.shape
    n = b.shape[1]
    out = a.new_empty((m, n))
    if is_wgrad and m == WIDTH:
        block_m, block_n, num_stages = 64, 64, 3
    elif n == WIDTH:
        block_m, block_n, num_stages = _GEMM_TILE_M, 64, 3
    else:
        block_m, block_n, num_stages = _GEMM_TILE_M, 32, 4
    # Launch the existing FP32 accumulator kernel with BF16 tensor-core inputs.
    # The K tile and accumulation order are fixed for all batch sizes.
    _det_gemm_fp32_kernel[(triton.cdiv(m, block_m), triton.cdiv(n, block_n))](
        a,
        b,
        out,
        m,
        n,
        k,
        *a.stride(),
        *b.stride(),
        *out.stride(),
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_K=64,
        PROMOTE_INPUTS=False,
        num_warps=4,
        num_stages=num_stages,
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
        with torch.cuda.device(x.device):
            grad = grad.contiguous()
            return (
                _matmul(grad, weight) if ctx.needs_input_grad[0] else None,
                _matmul(grad.t(), x, is_wgrad=True) if ctx.needs_input_grad[1] else None,
            )


def linear_cuda(x, weight):
    with torch.cuda.device(x.device):
        return _Linear.apply(x, weight)


@triton.jit
def _down_silu_forward(
    down,
    low_rank,
    injection,
    d_row,
    d_col,
    RANK_DIM: tl.constexpr = RANK,
    HC: tl.constexpr = STREAMS,
    HAS_INJECTION: tl.constexpr = False,
):
    row = tl.program_id(0).to(tl.int64)
    col = tl.arange(0, RANK_DIM).to(tl.int64)
    val = tl.load(down + row * d_row + col * d_col).to(tl.float32) * (1.0 / HC)
    tl.store(low_rank + row * RANK_DIM + col, val * tl.sigmoid(val))
    if HAS_INJECTION:
        s = tl.arange(0, HC).to(tl.int64)
        inj = tl.load(down + row * d_row + (RANK_DIM + s) * d_col)
        tl.store(injection + row * HC + s, inj)


@triton.jit
def _down_silu_backward(
    down,
    d_low_rank,
    d_injection,
    d_down,
    d_row,
    d_col,
    dl_row,
    dl_col,
    di_row,
    di_col,
    D: tl.constexpr,
    RANK_DIM: tl.constexpr = RANK,
    HC: tl.constexpr = STREAMS,
    HAS_D_LOW: tl.constexpr = True,
    HAS_INJECTION: tl.constexpr = False,
    HAS_D_INJ: tl.constexpr = False,
):
    row = tl.program_id(0).to(tl.int64)
    col = tl.arange(0, RANK_DIM).to(tl.int64)
    out_base = d_down + row * D
    if HAS_D_LOW:
        val = tl.load(down + row * d_row + col * d_col).to(tl.float32) * (1.0 / HC)
        sig = tl.sigmoid(val)
        dy = tl.load(d_low_rank + row * dl_row + col * dl_col).to(tl.float32)
        grad = dy * (sig * (1.0 + val * (1.0 - sig))) * (1.0 / HC)
        tl.store(out_base + col, grad)
    else:
        tl.store(out_base + col, tl.zeros((RANK_DIM,), dtype=tl.bfloat16))
    if HAS_INJECTION:
        s = tl.arange(0, HC).to(tl.int64)
        if HAS_D_INJ:
            inj_g = tl.load(d_injection + row * di_row + s * di_col)
        else:
            inj_g = tl.zeros((HC,), dtype=tl.bfloat16)
        tl.store(out_base + RANK_DIM + s, inj_g)
        if D > RANK_DIM + HC:
            pad_n: tl.constexpr = D - (RANK_DIM + HC)
            # Round up to next power of 2 for Triton arange mask.
            pad_blk: tl.constexpr = 16
            p = tl.arange(0, pad_blk).to(tl.int64)
            tl.store(
                out_base + RANK_DIM + HC + p,
                tl.zeros((pad_blk,), dtype=tl.bfloat16),
                mask=p < pad_n,
            )


class _DownSplitSiLU(torch.autograd.Function):
    @staticmethod
    def forward(ctx, down):
        ctx.save_for_backward(down)
        has_injection = down.shape[1] > RANK
        ctx.has_injection = has_injection
        low_rank = down.new_empty((down.shape[0], RANK))
        injection = down.new_empty((down.shape[0], STREAMS)) if has_injection else None
        _down_silu_forward[(down.shape[0],)](
            down,
            low_rank,
            injection if has_injection else low_rank,
            *down.stride(),
            HAS_INJECTION=has_injection,
            num_warps=4,
        )
        return low_rank, injection

    @staticmethod
    @once_differentiable
    def backward(ctx, d_low_rank, d_injection):
        (down,) = ctx.saved_tensors
        if not ctx.needs_input_grad[0]:
            return None
        with torch.cuda.device(down.device):
            d_down = down.new_empty(down.shape)
            has_d_low = d_low_rank is not None
            has_d_inj = ctx.has_injection and d_injection is not None
            _down_silu_backward[(down.shape[0],)](
                down,
                d_low_rank if has_d_low else down,
                d_injection if has_d_inj else down,
                d_down,
                *down.stride(),
                *((0, 0) if not has_d_low else d_low_rank.stride()),
                *((0, 0) if not has_d_inj else d_injection.stride()),
                D=down.shape[1],
                HAS_D_LOW=has_d_low,
                HAS_INJECTION=ctx.has_injection,
                HAS_D_INJ=has_d_inj,
                num_warps=4,
            )
            return d_down


def down_silu_cuda(down):
    with torch.cuda.device(down.device):
        return _DownSplitSiLU.apply(down)


@triton.jit
def _mix_forward(
    x,
    logits,
    out,
    x_row,
    x_col,
    g_row,
    g_col,
    H: tl.constexpr = HIDDEN,
    HC: tl.constexpr = STREAMS,
    BLOCK: tl.constexpr = _EPILOGUE_TILE,
    launch_pdl: tl.constexpr = False,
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
    tl.store(out + row * H + col, acc / HC)
    if launch_pdl:
        tl.extra.cuda.gdc_launch_dependents()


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
    H: tl.constexpr = HIDDEN,
    HC: tl.constexpr = STREAMS,
    BLOCK: tl.constexpr = _EPILOGUE_TILE,
):
    row = tl.program_id(0).to(tl.int64)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    dy_offset = row * dy_row + (col % H).to(tl.int64) * dy_col
    grad = tl.load(dy + dy_offset).to(tl.float32) / HC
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
        _mix_forward[(x.shape[0], HIDDEN // _EPILOGUE_TILE)](
            x,
            logits,
            out,
            *x.stride(),
            *logits.stride(),
            launch_pdl=launch_pdl,
        )
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        x, logits = ctx.saved_tensors
        with torch.cuda.device(x.device):
            dx = x.new_empty(x.shape) if ctx.needs_input_grad[0] else None
            d_logits = logits.new_empty(logits.shape) if ctx.needs_input_grad[1] else None
            _mix_backward[(x.shape[0], x.shape[1] // _EPILOGUE_TILE)](
                x,
                logits,
                grad,
                dx,
                d_logits,
                *x.stride(),
                *logits.stride(),
                *grad.stride(),
            )
        return dx, d_logits, None


def gate_mix_cuda(x, logits, *, launch_pdl=False):
    with torch.cuda.device(x.device):
        return _GateMix.apply(x, logits, launch_pdl)


@triton.jit
def _write_back(
    residual,
    block,
    alpha,
    out,
    r_row,
    r_col,
    b_row,
    b_col,
    i_row,
    i_col,
    H: tl.constexpr = HIDDEN,
    HC: tl.constexpr = STREAMS,
    BLOCK: tl.constexpr = _EPILOGUE_TILE,
    launch_pdl: tl.constexpr = False,
):
    row = tl.program_id(0).to(tl.int64)
    col = (tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)).to(tl.int64)
    stream = tl.arange(0, HC).to(tl.int64)
    offset = stream[:, None] * H + col[None, :]
    if launch_pdl:
        tl.extra.cuda.gdc_wait()
    r = tl.load(residual + row * r_row + offset * r_col).to(tl.float32)
    update = tl.load(block + row * b_row + col * b_col).to(tl.float32)
    if alpha is None:
        value = r + update[None, :]
    else:
        gain = tl.load(alpha + row * i_row + stream * i_col)
        value = tl.fma(update[None, :], gain[:, None], r)
    tl.store(out + row * (H * HC) + offset, value)
    if launch_pdl:
        tl.extra.cuda.gdc_launch_dependents()


def write_back_cuda(residual, block, alpha, *, launch_pdl=False):
    with torch.cuda.device(residual.device):
        out = residual.new_empty(residual.shape)
        _write_back[(residual.shape[0], HIDDEN // _EPILOGUE_TILE)](
            residual,
            block,
            alpha,
            out,
            *residual.stride(),
            *block.stride(),
            *((0, 0) if alpha is None else alpha.stride()),
            launch_pdl=launch_pdl,
        )
        return out


@triton.jit
def _alpha_grad(products, out, H: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    values = tl.load(products + row * H + tl.arange(0, H))
    tl.store(out + row, tl.sum(values, axis=0))


def alpha_grad_cuda(dy, block):
    # QW4-12 reduces packed FP32 products. Strided BF16 loads change the reduction tree.
    with torch.cuda.device(dy.device):
        products = (dy * block.float()[:, None, :]).contiguous()
        out = dy.new_empty(dy.shape[:2])
        _alpha_grad[(out.numel(),)](products, out, HIDDEN, num_warps=4)
        return out
