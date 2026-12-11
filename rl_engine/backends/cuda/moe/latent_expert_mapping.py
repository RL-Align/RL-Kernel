# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Fixed-tile SM90 projections and device-side dispatch sorting for Kimi-K3.1."""

from __future__ import annotations

import importlib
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
from rl_engine.ops.autograd.canonical_backward import CanonicalBackwardSession

try:
    import triton
    import triton.language as tl
except ModuleNotFoundError as exc:
    if exc.name != "triton":
        raise
    triton = None  # type: ignore[assignment]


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
    session: CanonicalBackwardSession
    parameter_id: str
    slot: int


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

            if ctx.reduction is None:
                dw = reducer(x, dy)
            else:
                reduction = ctx.reduction
                dw = reduction.session.submit_linear(
                    reduction.parameter_id, reduction.slot, x, dy, reducer
                )
        return dx, dw, None


def linear(x: Tensor, weight: Tensor, reduction: ParameterReduction | None) -> Tensor:
    return cast(Tensor, _Linear.apply(x, weight, reduction))


class _RMSNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, reduction):
        from rl_engine.backends.extension import _C

        with torch.cuda.device(x.device):
            if x.shape[0]:
                y, rstd = _C.rmsnorm_forward(x, weight, RMS_NORM_EPS)
            else:
                y = torch.empty_like(x)
                rstd = x.new_empty((0,), dtype=torch.float32)
        ctx.save_for_backward(x, weight, rstd)
        ctx.reduction = reduction
        return y

    @staticmethod
    def backward(ctx, dy):
        from rl_engine.backends.extension import _C
        from rl_engine.ops.autograd.vjp_fp32 import reduce_rows_fp32, rmsnorm_dweight_rows_fp32

        x, weight, rstd = ctx.saved_tensors
        dy = dy.contiguous()
        dx, dw = None, None
        with torch.cuda.device(x.device):
            if ctx.needs_input_grad[0]:
                dx = _C.rmsnorm_backward_dx(dy, x, weight, rstd) if x.shape[0] else dy
            if ctx.needs_input_grad[1]:
                rows = rmsnorm_dweight_rows_fp32(x, dy, rstd=rstd)

                def reducer(ordered: Tensor) -> Tensor:
                    if ordered.shape[0] == 0:
                        return torch.zeros_like(weight)
                    return reduce_rows_fp32(ordered).to(weight.dtype)

                if ctx.reduction is None:
                    dw = reducer(rows)
                else:
                    reduction = ctx.reduction
                    dw = reduction.session.submit_rows(
                        reduction.parameter_id, reduction.slot, rows, reducer
                    )
        return dx, dw, None


def rmsnorm(x: Tensor, weight: Tensor, reduction: ParameterReduction | None) -> Tensor:
    from rl_engine.backends.extension import _C

    if not hasattr(_C, "rmsnorm_forward") or not hasattr(_C, "rmsnorm_backward_dx"):
        raise LatentMoEContractError("strict latent RMSNorm requires the CUDA RMSNorm extension")
    return cast(Tensor, _RMSNorm.apply(x.contiguous(), weight.contiguous(), reduction))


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
        ctx.save_for_backward(packed)
        tg, sg, tu = _situ_terms(packed)
        gate_term = (SITU_BETA * tg) * sg
        up_term = SITU_LINEAR_BETA * tu
        return (gate_term * up_term).to(packed.dtype)

    @staticmethod
    def backward(ctx, dy):
        (packed,) = ctx.saved_tensors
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
        return cast(Tensor, op(packed, beta=SITU_BETA, linear_beta=SITU_LINEAR_BETA))
    return standalone_situ_glu(packed)


def situ_glu_backend() -> str:
    return "pr931_cuda" if _situ_api() is not None else "standalone_non_fma_fp32"
