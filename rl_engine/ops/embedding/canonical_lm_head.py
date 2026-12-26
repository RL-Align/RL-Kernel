# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Logical-row canonical CUDA LM-head autograd for WS1."""

from __future__ import annotations

import torch

from rl_engine.backends.extension import _C
from rl_engine.ops.autograd.backward_runtime import record_backward
from rl_engine.ops.autograd.canonical_backward import active_session


class _CanonicalCudaLMHead(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden, weight, logical_keys, parameter_id):
        session = active_session()
        if session is None:
            raise RuntimeError("canonical LM-head requires an active backward session")
        ctx.save_for_backward(hidden, weight)
        ctx.session = session
        ctx.parameter_id = str(parameter_id)
        ctx.slot = session.register(ctx.parameter_id, logical_keys)
        return _C.lm_head_sm90_forward_fp32(hidden, weight.contiguous(), None)

    @staticmethod
    def backward(ctx, grad_out):
        from rl_engine.backends.cuda.embedding.lm_head import _rowwise_gradient_symbol

        hidden, weight = ctx.saved_tensors
        hidden_rows = hidden.reshape(-1, hidden.shape[-1])
        grad_rows = grad_out.reshape(hidden_rows.size(0), weight.size(0)).float()
        symbol = _rowwise_gradient_symbol(hidden, weight)
        gemm = getattr(_C, symbol)
        grad_hidden = gemm(grad_rows, weight).reshape_as(hidden).to(hidden.dtype)

        def reducer(rows, grads):
            return gemm(grads.float().t(), rows).to(weight.dtype)

        grad_weight = ctx.session.submit_linear(
            ctx.parameter_id, ctx.slot, hidden_rows, grad_rows, reducer
        )
        record_backward(
            "lm_head",
            kernel_id=f"rl_engine._C.{symbol}",
            impl="cuda_det_gemm",
            family="cuda",
        )
        return grad_hidden, grad_weight, None, None


def canonical_cuda_lm_head_fp32(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    logical_keys: torch.Tensor,
    *,
    parameter_id: str = "lm_head",
) -> torch.Tensor:
    return _CanonicalCudaLMHead.apply(hidden, weight, logical_keys, parameter_id)


__all__ = ["canonical_cuda_lm_head_fp32"]


class _CanonicalRowLMHead(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden, weight, logical_keys, parameter_id, forward_op, matmul_op, provenance):
        session = active_session()
        if session is None:
            raise RuntimeError("canonical LM-head requires an active backward session")
        with torch.no_grad():
            output = forward_op(hidden, weight, bias=None)
        ctx.save_for_backward(hidden, weight)
        ctx.session = session
        ctx.parameter_id = str(parameter_id)
        ctx.slot = session.register(ctx.parameter_id, logical_keys)
        ctx.matmul_op = matmul_op
        ctx.provenance = provenance
        return output

    @staticmethod
    def backward(ctx, grad_out):
        hidden, weight = ctx.saved_tensors
        hidden_rows = hidden.reshape(-1, hidden.shape[-1]).contiguous()
        grad_rows = grad_out.reshape(hidden_rows.size(0), weight.size(0)).contiguous()
        if ctx.provenance["family"] != "triton":
            grad_rows = grad_rows.to(weight.dtype)
        grad_hidden = ctx.matmul_op(grad_rows, weight).reshape_as(hidden).to(hidden.dtype)

        def reducer(rows, grads):
            return ctx.matmul_op(
                grads.t().contiguous(),
                rows.to(weight.dtype),
            ).to(weight.dtype)

        grad_weight = ctx.session.submit_linear(
            ctx.parameter_id, ctx.slot, hidden_rows, grad_rows, reducer
        )
        record_backward("lm_head", **ctx.provenance)
        return grad_hidden, grad_weight, None, None, None, None, None


# Row-fold backward provenance per backend family. The fold itself is
# backend-agnostic; only the kernels it drives differ.
_ROW_LM_HEAD_PROVENANCE = {
    "triton": {
        "kernel_id": "rl_engine.backends.shared.triton.gemm.det_gemm._triton_gemm",
        "impl": "triton_lm_head_canonical_rowfold",
        "family": "triton",
    },
    "ascend": {
        "kernel_id": "csrc/ascend/gemm/det_gemm_ascend.asc:det_gemm_ascend_fwd_fp32",
        "impl": "ascend_lm_head_canonical_rowfold",
        "family": "ascend",
    },
}


def canonical_row_lm_head(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    logical_keys: torch.Tensor,
    *,
    forward_op,
    matmul_op,
    parameter_id: str = "lm_head",
    family: str = "triton",
) -> torch.Tensor:
    try:
        provenance = _ROW_LM_HEAD_PROVENANCE[family]
    except KeyError:
        raise ValueError(f"no row-fold LM-head provenance for family {family!r}") from None
    return _CanonicalRowLMHead.apply(
        hidden, weight, logical_keys, parameter_id, forward_op, matmul_op, provenance
    )
