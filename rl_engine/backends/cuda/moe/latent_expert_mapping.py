# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Fixed-tile SM90 projections and device-side dispatch sorting for Kimi-K3.1."""

from __future__ import annotations

import importlib
from collections.abc import Iterator
from dataclasses import dataclass
from typing import cast

import torch
from torch import Tensor

from rl_engine.contracts.operators.latent_moe import (
    RMS_NORM_EPS,
    SITU_BETA,
    SITU_LINEAR_BETA,
    LatentMoEContractError,
)
from rl_engine.ops.autograd.canonical_backward import CanonicalBackwardSession, CanonicalRowOrder

try:
    import triton
    import triton.language as tl
    from triton.language.extra import libdevice
except ModuleNotFoundError as exc:
    if exc.name != "triton":
        raise
    triton = None  # type: ignore[assignment]
    libdevice = None  # type: ignore[assignment]


def dispatch_order(experts: Tensor, keys: Tensor) -> tuple[Tensor, Tensor]:
    """Two stable device sorts avoid combining an expert ID with a 63-bit key."""
    by_key = torch.argsort(keys, stable=True)
    by_expert = torch.argsort(experts.index_select(0, by_key), stable=True)
    return by_key.index_select(0, by_expert), by_key


if triton is not None:

    @triton.jit(do_not_specialize=["m", "k"])
    def _gemm(
        a,
        b,
        c,
        m,
        n: tl.constexpr,
        k,
        stride_am,
        stride_ak,
        stride_bk,
        stride_bn,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        tile = tl.program_id(0).to(tl.int64)
        n_tiles = tl.cdiv(n, BLOCK_N)
        # Reuse the same weight tiles across up to eight adjacent row tiles.
        group_m: tl.constexpr = 8
        first_m = tile // (group_m * n_tiles) * group_m
        group_rows = tl.minimum(tl.cdiv(m, BLOCK_M) - first_m, group_m)
        in_group = tile % (group_m * n_tiles)
        row = (first_m + in_group % group_rows) * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
        col = in_group // group_rows * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
        inner = tl.arange(0, BLOCK_K).to(tl.int64)
        a_tile = a + row[:, None] * stride_am + inner[None, :] * stride_ak
        b_tile = b + inner[:, None] * stride_bk + col[None, :] * stride_bn

        accum = tl.zeros((BLOCK_M, BLOCK_N), tl.float32)
        for block in range(tl.cdiv(k, BLOCK_K)):
            valid = tl.cast(block, tl.int64) * BLOCK_K + inner < k
            lhs = tl.load(a_tile, (row[:, None] < m) & valid[None, :], other=0)
            rhs = tl.load(b_tile, valid[:, None] & (col[None, :] < n), other=0)
            accum = tl.dot(lhs, rhs, accum, input_precision="ieee")
            a_tile += tl.full((), BLOCK_K, tl.int64) * stride_ak
            b_tile += tl.full((), BLOCK_K, tl.int64) * stride_bk

        tl.store(
            c + row[:, None] * n + col[None, :], accum, (row[:, None] < m) & (col[None, :] < n)
        )

    @triton.jit
    def _div_rn_noftz(a, b):
        return tl.inline_asm_elementwise(
            "div.rn.f32 $0, $1, $2;",
            "=f,f,f",
            [a, b],
            dtype=tl.float32,
            is_pure=True,
            pack=1,
        )

    @triton.jit
    def _tanh_noftz(x):
        # For |x| < 2^-12, |x|^2 / 3 < 2^-24 / 3 < 2^-25 (< 0.5 ULP in FP32), so IEEE FP32
        # RNE tanhf(x) == x bit-for-bit (including all subnormals and signed zeros), bypassing FTZ.
        return tl.where(tl.abs(x) < 0.000244140625, x, libdevice.tanh(x))

    @triton.jit
    def _situ_terms_triton(g, u, beta, lb):
        one = tl.full(g.shape, 1.0, tl.float32)
        tg = _tanh_noftz(_div_rn_noftz(g, beta))
        a = beta * tg
        s = _div_rn_noftz(one, 1.0 + libdevice.exp(-g))
        p = a * s
        tu = _tanh_noftz(_div_rn_noftz(u, lb))
        uu = lb * tu
        return tg, s, p, uu, tu

    @triton.jit
    def _situ_fwd_kernel(x_ptr, out_ptr, inter, beta, lb, BLOCK: tl.constexpr):
        row = tl.program_id(0).to(tl.int64)
        cols = tl.program_id(1).to(tl.int64) * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
        mask = cols < inter
        xr = x_ptr + row * (2 * inter)
        g = tl.load(xr + cols, mask=mask, other=0.0).to(tl.float32)
        u = tl.load(xr + inter + cols, mask=mask, other=0.0).to(tl.float32)
        _tg, _s, p, uu, _tu = _situ_terms_triton(g, u, beta, lb)
        out = p * uu
        tl.store(out_ptr + row * inter + cols, out.to(out_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _situ_bwd_kernel(x_ptr, dout_ptr, dx_ptr, inter, beta, lb, BLOCK: tl.constexpr):
        row = tl.program_id(0).to(tl.int64)
        cols = tl.program_id(1).to(tl.int64) * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
        mask = cols < inter
        xr = x_ptr + row * (2 * inter)
        dxr = dx_ptr + row * (2 * inter)
        dor = dout_ptr + row * inter
        g = tl.load(xr + cols, mask=mask, other=0.0).to(tl.float32)
        u = tl.load(xr + inter + cols, mask=mask, other=0.0).to(tl.float32)
        d = tl.load(dor + cols, mask=mask, other=0.0).to(tl.float32)
        tg, s, p, uu, tu = _situ_terms_triton(g, u, beta, lb)
        omt = 1.0 - tg * tg
        dpdg = omt * s + p * (1.0 - s)
        dg = (d * uu) * dpdg
        du = (d * p) * (1.0 - tu * tu)
        tl.store(dxr + cols, dg.to(dx_ptr.dtype.element_ty), mask=mask)
        tl.store(dxr + inter + cols, du.to(dx_ptr.dtype.element_ty), mask=mask)


def require_sm90(device: torch.device) -> None:
    if (
        device.type != "cuda"
        or torch.version.hip is not None
        or torch.cuda.get_device_capability(device) != (9, 0)
    ):
        raise LatentMoEContractError("strict latent MoE projections require NVIDIA Hopper SM90")
    if triton is None:
        raise LatentMoEContractError("strict latent MoE projections require Triton")


def matmul(a: Tensor, b: Tensor) -> Tensor:
    """BF16 operands, one full FP32 accumulation per output tile, one BF16 store."""
    # Triton reads raw storage, including when a strided view carries a lazy sign.
    a, b = a.resolve_neg(), b.resolve_neg()
    m, k = a.shape
    n = b.shape[1]
    if k == 0:
        return a.new_zeros((m, n))
    result = a.new_empty((m, n))
    if m:
        block_m, block_n, block_k = 64, 128, 64
        with torch.cuda.device(a.device):
            _gemm[(triton.cdiv(m, block_m) * triton.cdiv(n, block_n),)](
                a, b, result, m, n, k, *a.stride(), *b.stride(), block_m, block_n, block_k
            )
    return result


@dataclass(frozen=True)
class ParameterReduction:
    session: CanonicalBackwardSession | None
    parameter_id: str | None
    slot: int | None
    order: CanonicalRowOrder | None = None
    empty_in_session: bool = False
    fixed_size: bool = False


class _Linear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, reduction):
        ctx.save_for_backward(x, weight)
        ctx.reduction = reduction
        return matmul(x, weight.t())

    @staticmethod
    def backward(ctx, dy):
        x, weight = ctx.saved_tensors
        dx = matmul(dy, weight) if ctx.needs_input_grad[0] else None
        dw = None
        if ctx.needs_input_grad[1]:

            def reducer(rows: Tensor, grads: Tensor) -> Tensor:
                return matmul(grads.t(), rows)

            reduction = ctx.reduction
            if reduction is None:
                dw = reducer(x, dy)
            elif reduction.empty_in_session:
                assert reduction.session is not None and reduction.parameter_id is not None
                dw = (
                    None
                    if reduction.parameter_id in reduction.session.uses
                    else torch.zeros_like(weight)
                )
            elif reduction.session is None:
                assert reduction.order is not None
                dw = reducer(reduction.order.select(x), reduction.order.select(dy))
            else:
                assert reduction.parameter_id is not None and reduction.slot is not None
                dw = reduction.session.submit_linear(
                    reduction.parameter_id,
                    reduction.slot,
                    x,
                    dy,
                    reducer,
                    fixed_size=reduction.fixed_size,
                )
        return dx, dw, None


def linear(x: Tensor, weight: Tensor, reduction: ParameterReduction | None) -> Tensor:
    return cast(Tensor, _Linear.apply(x, weight, reduction))


# The native RMSNorm kernels compute row * H in signed int32. Bound each launch
# even when the loaded extension predates this operator. Only row-local work
# is chunked, so dgamma is still reduced once over the entire logical batch.
_RMSNORM_MAX_ELEMENTS = torch.iinfo(torch.int32).max


def _rmsnorm_chunks(x: Tensor) -> Iterator[slice]:
    rows = _RMSNORM_MAX_ELEMENTS // x.shape[1]
    for start in range(0, x.shape[0], rows):
        yield slice(start, start + rows)


class _RMSNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, reduction):
        from rl_engine.backends.extension import _C

        with torch.cuda.device(x.device):
            if 0 < x.numel() <= _RMSNORM_MAX_ELEMENTS:
                y, rstd = _C.rmsnorm_forward(x, weight, RMS_NORM_EPS)
            else:
                y = torch.empty_like(x)
                rstd = x.new_empty((x.shape[0],), dtype=torch.float32)
                for chunk in _rmsnorm_chunks(x):
                    yc, rc = _C.rmsnorm_forward(x[chunk], weight, RMS_NORM_EPS)
                    y[chunk].copy_(yc)
                    rstd[chunk].copy_(rc)
                    del yc, rc
        ctx.save_for_backward(x, weight, rstd)
        ctx.reduction = reduction
        return y

    @staticmethod
    def backward(ctx, dy):
        from rl_engine.backends.extension import _C
        from rl_engine.ops.autograd.vjp_fp32 import reduce_rows_fp32, rmsnorm_dweight_rows_fp32

        x, weight, rstd = ctx.saved_tensors
        dy = dy.resolve_neg().contiguous()
        dx, dw = None, None
        with torch.cuda.device(x.device):
            if ctx.needs_input_grad[0]:
                if 0 < x.numel() <= _RMSNORM_MAX_ELEMENTS:
                    dx = _C.rmsnorm_backward_dx(dy, x, weight, rstd)
                else:
                    dx = torch.empty_like(x)
                    for chunk in _rmsnorm_chunks(x):
                        dx[chunk].copy_(
                            _C.rmsnorm_backward_dx(dy[chunk], x[chunk], weight, rstd[chunk])
                        )
            if ctx.needs_input_grad[1]:
                rows = rmsnorm_dweight_rows_fp32(x, dy, rstd=rstd)

                def reducer(ordered: Tensor) -> Tensor:
                    if ordered.shape[0] == 0:
                        return torch.zeros_like(weight)
                    return reduce_rows_fp32(ordered).to(weight.dtype)

                reduction = ctx.reduction
                if reduction is None:
                    dw = reducer(rows)
                elif reduction.empty_in_session:
                    assert reduction.session is not None and reduction.parameter_id is not None
                    dw = (
                        None
                        if reduction.parameter_id in reduction.session.uses
                        else torch.zeros_like(weight)
                    )
                elif reduction.session is None:
                    assert reduction.order is not None
                    dw = reducer(reduction.order.select(rows))
                else:
                    assert reduction.parameter_id is not None and reduction.slot is not None
                    dw = reduction.session.submit_rows(
                        reduction.parameter_id,
                        reduction.slot,
                        rows,
                        reducer,
                        fixed_size=reduction.fixed_size,
                    )
        return dx, dw, None


def rmsnorm(x: Tensor, weight: Tensor, reduction: ParameterReduction | None) -> Tensor:
    from rl_engine.backends.extension import _C

    if not hasattr(_C, "rmsnorm_forward") or not hasattr(_C, "rmsnorm_backward_dx"):
        raise LatentMoEContractError("strict latent RMSNorm requires the CUDA RMSNorm extension")
    return cast(
        Tensor,
        _RMSNorm.apply(x.resolve_neg().contiguous(), weight.resolve_neg().contiguous(), reduction),
    )


def _situ_api():
    name = "rl_engine.ops.activation.situ_glu"
    package = importlib.import_module("rl_engine.ops.activation")
    if callable(getattr(package, "situ_glu", None)):
        return package.situ_glu
    try:
        return importlib.import_module(name).situ_glu
    except ModuleNotFoundError as exc:
        if exc.name != name:
            raise
        return None


def _situ_terms(packed: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    gate, up = packed.float().chunk(2, dim=-1)
    return torch.tanh(gate / SITU_BETA), torch.sigmoid(gate), torch.tanh(up / SITU_LINEAR_BETA)


class _StandaloneSiTUGLU(torch.autograd.Function):
    @staticmethod
    def forward(ctx, packed):
        packed = packed.resolve_neg().contiguous()
        ctx.save_for_backward(packed)
        inter = packed.shape[-1] // 2
        out_shape = (*packed.shape[:-1], inter)
        if packed.numel() == 0:
            return packed.new_empty(out_shape)
        if packed.is_cuda and triton is not None:
            rows = packed.numel() // packed.shape[-1]
            out = packed.new_empty((rows, inter))
            block = 512
            with torch.cuda.device(packed.device):
                _situ_fwd_kernel[(rows, triton.cdiv(inter, block))](
                    packed,
                    out,
                    inter,
                    SITU_BETA,
                    SITU_LINEAR_BETA,
                    BLOCK=block,
                    num_warps=4,
                    enable_fp_fusion=False,
                )
            return out.view(out_shape)
        tg, sg, tu = _situ_terms(packed)
        gate_term = (SITU_BETA * tg) * sg
        up_term = SITU_LINEAR_BETA * tu
        return (gate_term * up_term).to(packed.dtype)

    @staticmethod
    def backward(ctx, dy):
        (packed,) = ctx.saved_tensors
        dy = dy.resolve_neg().to(packed.dtype).contiguous()
        if packed.numel() == 0:
            return torch.empty_like(packed)
        if packed.is_cuda and triton is not None:
            inter = packed.shape[-1] // 2
            rows = packed.numel() // packed.shape[-1]
            dx = torch.empty_like(packed)
            block = 512
            with torch.cuda.device(packed.device):
                _situ_bwd_kernel[(rows, triton.cdiv(inter, block))](
                    packed,
                    dy,
                    dx,
                    inter,
                    SITU_BETA,
                    SITU_LINEAR_BETA,
                    BLOCK=block,
                    num_warps=4,
                    enable_fp_fusion=False,
                )
            return dx
        tg, sg, tu = _situ_terms(packed)
        gate_term = (SITU_BETA * tg) * sg
        up_term = SITU_LINEAR_BETA * tu
        dgate_term = (1.0 - tg.square()) * sg + gate_term * (1.0 - sg)
        grad = dy.float()
        dg = (grad * up_term) * dgate_term
        du = (grad * gate_term) * (1.0 - tu.square())
        return torch.cat((dg, du), dim=-1).to(packed.dtype)


def standalone_situ_glu(packed: Tensor) -> Tensor:
    """Apply the packed SiTU-GLU formula and VJP with separate FP32 operations."""
    return cast(Tensor, _StandaloneSiTUGLU.apply(packed))


def situ_glu(packed: Tensor) -> Tensor:
    op = _situ_api()
    if op is not None and packed.numel():
        return cast(Tensor, op(packed.resolve_neg(), beta=SITU_BETA, linear_beta=SITU_LINEAR_BETA))
    return standalone_situ_glu(packed)


def situ_glu_backend() -> str:
    return "pr931_cuda" if _situ_api() is not None else "standalone_non_fma_fp32"
