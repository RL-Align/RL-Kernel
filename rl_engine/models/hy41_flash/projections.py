# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Hy4.1-flash deterministic linear projections and dense/shared MLPs (RFC #1408 row 08).

Qualifies deterministic Triton GEMMs with FP32 accumulation (no cuBLAS, no TF32,
no split-K, no autotuning) across all Hy4.1-flash projection shapes, dense
layer-0 SwiGLU (``3072 -> 13824 -> 3072``), and shared expert SwiGLU
(``3072 -> 1536 -> 3072``).

- BF16 inputs execute ``_triton_tree_gemm`` (canonical 32-element K-tree with
  FP32 leaf accumulation and BF16 tree nodes).
- FP32 inputs execute ``_triton_gemm_fp32`` (strict IEEE FP32 accumulation,
  ``allow_tf32=False``, no split-K).
- When ``logical_row_ids`` is supplied, ``dw`` sorts rows into canonical
  ascending logical ID order before reducing so ``y``, ``dx``, and ``dw`` are
  all bitwise invariant under row permutations.
- Fail-closed guards reject ``allow_fallback=True``,
  ``allow_low_precision_accum=True``, non-CUDA tensors, unsupported dtypes, and
  shape mismatches immediately.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
from torch import Tensor

from rl_engine.backends.shared.triton.activation.swiglu import TritonSwiGLUOp
from rl_engine.backends.shared.triton.gemm.det_gemm import (
    _TRITON_AVAILABLE,
    _triton_gemm_fp32,
    _triton_tree_gemm,
)
from rl_engine.ops.autograd.backward_runtime import record_backward

CONTRACT = "hy41-projection-and-dense-mlp-v1"
HY41_HIDDEN_SIZE = 3072
HY41_Q_LORA_RANK = 1024
HY41_KV_LORA_RANK = 512
HY41_QK_NOPE_DIM = 192
HY41_QK_ROPE_DIM = 64
HY41_V_HEAD_DIM = 256
HY41_SPARSE_HEADS = 32
HY41_SWA_HEADS = 64
HY41_DENSE_INTERMEDIATE_SIZE = 13824
HY41_SHARED_EXPERT_INTERMEDIATE_SIZE = 1536

_SUPPORTED_DTYPES = (torch.bfloat16, torch.float32)


@dataclass(frozen=True)
class ProjectionSpec:
    name: str
    in_features: int
    out_features: int


HY41_PROJECTION_SPECS: tuple[ProjectionSpec, ...] = (
    ProjectionSpec("q_a_proj", HY41_HIDDEN_SIZE, HY41_Q_LORA_RANK),
    ProjectionSpec("q_b_proj_sparse", HY41_Q_LORA_RANK, HY41_SPARSE_HEADS * HY41_V_HEAD_DIM),
    ProjectionSpec("q_b_proj_swa", HY41_Q_LORA_RANK, HY41_SWA_HEADS * HY41_V_HEAD_DIM),
    ProjectionSpec("kv_a_proj_with_mqa", HY41_HIDDEN_SIZE, HY41_KV_LORA_RANK + HY41_QK_ROPE_DIM),
    ProjectionSpec(
        "kv_b_proj_sparse",
        HY41_KV_LORA_RANK,
        HY41_SPARSE_HEADS * (HY41_QK_NOPE_DIM + HY41_V_HEAD_DIM),
    ),
    ProjectionSpec(
        "kv_b_proj_swa",
        HY41_KV_LORA_RANK,
        HY41_SWA_HEADS * (HY41_QK_NOPE_DIM + HY41_V_HEAD_DIM),
    ),
    ProjectionSpec("linear_gate_sparse", HY41_HIDDEN_SIZE, HY41_SPARSE_HEADS * HY41_V_HEAD_DIM),
    ProjectionSpec("linear_gate_swa", HY41_HIDDEN_SIZE, HY41_SWA_HEADS * HY41_V_HEAD_DIM),
    ProjectionSpec("o_proj_sparse", HY41_SPARSE_HEADS * HY41_V_HEAD_DIM, HY41_HIDDEN_SIZE),
    ProjectionSpec("o_proj_swa", HY41_SWA_HEADS * HY41_V_HEAD_DIM, HY41_HIDDEN_SIZE),
    ProjectionSpec("dense_gate_proj", HY41_HIDDEN_SIZE, HY41_DENSE_INTERMEDIATE_SIZE),
    ProjectionSpec("dense_up_proj", HY41_HIDDEN_SIZE, HY41_DENSE_INTERMEDIATE_SIZE),
    ProjectionSpec("dense_down_proj", HY41_DENSE_INTERMEDIATE_SIZE, HY41_HIDDEN_SIZE),
    ProjectionSpec("shared_gate_proj", HY41_HIDDEN_SIZE, HY41_SHARED_EXPERT_INTERMEDIATE_SIZE),
    ProjectionSpec("shared_up_proj", HY41_HIDDEN_SIZE, HY41_SHARED_EXPERT_INTERMEDIATE_SIZE),
    ProjectionSpec("shared_down_proj", HY41_SHARED_EXPERT_INTERMEDIATE_SIZE, HY41_HIDDEN_SIZE),
)


def _strict_gemm(a: Tensor, b: Tensor) -> Tensor:
    if a.dtype == torch.bfloat16:
        return _triton_tree_gemm(a, b)
    return _triton_gemm_fp32(a, b)


def _validate_strict_args(
    x: Tensor,
    weight: Tensor,
    *,
    allow_fallback: bool,
    allow_low_precision_accum: bool,
    logical_row_ids: Tensor | None,
) -> None:
    if allow_fallback:
        raise ValueError(
            "allow_fallback=True is forbidden for strict Hy4.1-flash projections "
            "(no cuBLAS / torch.matmul fallback)."
        )
    if allow_low_precision_accum:
        raise ValueError(
            "allow_low_precision_accum=True is forbidden for strict Hy4.1-flash projections "
            "(FP32 accumulation is mandatory)."
        )
    if not _TRITON_AVAILABLE:
        raise RuntimeError("Triton is unavailable for strict Hy4.1-flash projections.")
    if not x.is_cuda or not weight.is_cuda:
        raise RuntimeError(
            f"Strict Hy4.1-flash linear requires CUDA tensors, got x={x.device}, w={weight.device}."
        )
    if x.device != weight.device:
        raise RuntimeError(f"Device mismatch: x={x.device} vs weight={weight.device}.")
    if x.dtype not in _SUPPORTED_DTYPES or weight.dtype not in _SUPPORTED_DTYPES:
        raise TypeError(
            f"Unsupported dtype(s): x={x.dtype}, weight={weight.dtype}; "
            f"expected one of {_SUPPORTED_DTYPES}."
        )
    if x.dtype != weight.dtype:
        raise TypeError(f"Dtype mismatch: x={x.dtype} vs weight={weight.dtype}.")
    if x.ndim < 2 or weight.ndim != 2:
        raise ValueError(
            f"Expected x.ndim >= 2 and weight.ndim == 2, got x={tuple(x.shape)}, "
            f"weight={tuple(weight.shape)}."
        )
    if x.shape[-1] != weight.shape[1]:
        raise ValueError(
            f"in_features mismatch: x.shape[-1]={x.shape[-1]} vs weight.shape[1]={weight.shape[1]}."
        )
    if logical_row_ids is not None:
        num_rows = x.numel() // x.shape[-1]
        if logical_row_ids.ndim != 1 or logical_row_ids.shape[0] != num_rows:
            raise ValueError(
                f"logical_row_ids must be 1D of length {num_rows}, "
                f"got {tuple(logical_row_ids.shape)}."
            )
        if logical_row_ids.device != x.device:
            raise RuntimeError("logical_row_ids must be on the same device as x.")


class _Hy41StrictLinearFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: Tensor,
        weight: Tensor,
        logical_row_ids: Tensor | None,
    ) -> Tensor:
        x_2d = x.reshape(-1, x.shape[-1]).contiguous()
        w_c = weight.contiguous()
        out_2d = _strict_gemm(x_2d, w_c.t().contiguous())
        if logical_row_ids is not None:
            ctx.save_for_backward(x_2d, w_c, logical_row_ids.contiguous())
            ctx.has_row_ids = True
        else:
            ctx.save_for_backward(x_2d, w_c)
            ctx.has_row_ids = False
        ctx.orig_shape = x.shape[:-1] + (w_c.shape[0],)
        return out_2d.reshape(ctx.orig_shape)

    @staticmethod
    def backward(ctx, grad_out: Tensor):
        if ctx.has_row_ids:
            x_2d, w_c, row_ids = ctx.saved_tensors
        else:
            x_2d, w_c = ctx.saved_tensors
            row_ids = None
        dy_2d = grad_out.reshape(-1, w_c.shape[0]).contiguous()
        if dy_2d.dtype != x_2d.dtype:
            dy_2d = dy_2d.to(x_2d.dtype)

        dx = None
        if ctx.needs_input_grad[0]:
            dx_2d = _strict_gemm(dy_2d, w_c)
            dx = dx_2d.reshape(x_2d.shape[0], w_c.shape[1]).reshape(
                ctx.orig_shape[:-1] + (w_c.shape[1],)
            )

        dw = None
        if ctx.needs_input_grad[1]:
            if row_ids is not None:
                order = torch.argsort(row_ids, stable=True)
                x_ord = x_2d.index_select(0, order).contiguous()
                dy_ord = dy_2d.index_select(0, order).contiguous()
                dw = _strict_gemm(dy_ord.t().contiguous(), x_ord)
            else:
                dw = _strict_gemm(dy_2d.t().contiguous(), x_2d)

        impl = (
            "triton_det_gemm_tree_bf16" if x_2d.dtype == torch.bfloat16 else "triton_det_gemm_fp32"
        )
        record_backward(
            "hy41_strict_linear",
            kernel_id="rl_engine.backends.shared.triton.gemm.det_gemm._triton_gemm",
            impl=impl,
            family="triton",
        )
        return dx, dw, None


def hy41_strict_linear(
    x: Tensor,
    weight: Tensor,
    *,
    allow_fallback: bool = False,
    allow_low_precision_accum: bool = False,
    logical_row_ids: Tensor | None = None,
) -> Tensor:
    """Apply strict deterministic linear projection with FP32 accumulation."""
    _validate_strict_args(
        x,
        weight,
        allow_fallback=allow_fallback,
        allow_low_precision_accum=allow_low_precision_accum,
        logical_row_ids=logical_row_ids,
    )
    if x.numel() == 0:
        out_shape = x.shape[:-1] + (weight.shape[0],)
        return torch.empty(out_shape, device=x.device, dtype=x.dtype)
    return _Hy41StrictLinearFn.apply(x, weight, logical_row_ids)


class HYV4FlashStrictLinear(nn.Module):
    """Bias-free strict deterministic linear layer for Hy4.1-flash."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        if dtype not in _SUPPORTED_DTYPES:
            raise TypeError(f"Unsupported dtype {dtype}; expected {_SUPPORTED_DTYPES}.")
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.weight = nn.Parameter(torch.empty(out_features, in_features, dtype=dtype))

    def forward(
        self,
        x: Tensor,
        *,
        allow_fallback: bool = False,
        allow_low_precision_accum: bool = False,
        logical_row_ids: Tensor | None = None,
    ) -> Tensor:
        return hy41_strict_linear(
            x,
            self.weight,
            allow_fallback=allow_fallback,
            allow_low_precision_accum=allow_low_precision_accum,
            logical_row_ids=logical_row_ids,
        )


class _HYV4FlashSwiGLUMLP(nn.Module):
    """Plain bias-free SwiGLU MLP using strict deterministic linear + Triton SwiGLU."""

    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        *,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.intermediate_size = int(intermediate_size)
        self.gate_proj = HYV4FlashStrictLinear(hidden_size, intermediate_size, dtype=dtype)
        self.up_proj = HYV4FlashStrictLinear(hidden_size, intermediate_size, dtype=dtype)
        self.down_proj = HYV4FlashStrictLinear(intermediate_size, hidden_size, dtype=dtype)
        self._swiglu = TritonSwiGLUOp()

    def forward(self, x: Tensor, *, logical_row_ids: Tensor | None = None) -> Tensor:
        gate = self.gate_proj(x, logical_row_ids=logical_row_ids)
        up = self.up_proj(x, logical_row_ids=logical_row_ids)
        act = self._swiglu(gate=gate, up=up)
        return self.down_proj(act, logical_row_ids=logical_row_ids)


class HYV4FlashDenseMLP(_HYV4FlashSwiGLUMLP):
    """Hy4.1-flash layer-0 dense SwiGLU MLP (``3072 -> 13824 -> 3072``)."""

    def __init__(
        self,
        hidden_size: int = HY41_HIDDEN_SIZE,
        intermediate_size: int = HY41_DENSE_INTERMEDIATE_SIZE,
        *,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__(hidden_size, intermediate_size, dtype=dtype)


class HYV4FlashSharedExpertMLP(_HYV4FlashSwiGLUMLP):
    """Hy4.1-flash full-width shared expert SwiGLU MLP (``3072 -> 1536 -> 3072``)."""

    def __init__(
        self,
        hidden_size: int = HY41_HIDDEN_SIZE,
        intermediate_size: int = HY41_SHARED_EXPERT_INTERMEDIATE_SIZE,
        *,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__(hidden_size, intermediate_size, dtype=dtype)


__all__ = [
    "CONTRACT",
    "HY41_DENSE_INTERMEDIATE_SIZE",
    "HY41_HIDDEN_SIZE",
    "HY41_PROJECTION_SPECS",
    "HY41_SHARED_EXPERT_INTERMEDIATE_SIZE",
    "HYV4FlashDenseMLP",
    "HYV4FlashSharedExpertMLP",
    "HYV4FlashStrictLinear",
    "ProjectionSpec",
    "hy41_strict_linear",
]
