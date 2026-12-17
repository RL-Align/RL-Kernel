# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""CUDA BAGEL routed per-head Q/K RMSNorm + NeoX RoPE (strict BF16-RoPE profile).

The kernel (``csrc/cuda/rope/mot_qk_norm_rope.cu``) is architecture-neutral and
is validated on SM89. It fails closed: no fallback to eager PyTorch.
"""

from __future__ import annotations

import torch
from torch import Tensor
from torch._subclasses.fake_tensor import is_fake
from torch.autograd.function import once_differentiable

from rl_engine.backends.extension import _C, _EXT_AVAILABLE
from rl_engine.contracts.operators.mot_qk_norm_rope import (
    BAGEL_RMS_EPS,
    BAGEL_ROPE_THETA,
    PROFILE_ID,
    bagel_rope_tables,
    validate_mot_qk_norm_rope,
    validate_mot_qk_norm_rope_tables,
)

_SYMBOLS = ("mot_qk_norm_rope_forward", "mot_qk_norm_rope_backward")


def _require_extension() -> None:
    if not _EXT_AVAILABLE or not all(hasattr(_C, name) for name in _SYMBOLS):
        raise RuntimeError(
            "mot_qk_norm_rope CUDA kernels are not compiled into rl_engine._C; rebuild the "
            "CUDA extension without KERNEL_ALIGN_USE_FAST_MATH"
        )


def _as_stacked_weight(und: Tensor, gen: Tensor) -> Tensor:
    """Return a contiguous [2, D] tensor without copying when und/gen are adjacent rows."""
    if und.device.type == "meta" or gen.device.type == "meta" or is_fake(und) or is_fake(gen):
        return torch.stack((und, gen)).contiguous()
    storage_ptr = und.untyped_storage().data_ptr()
    if (
        storage_ptr != 0
        and und.dtype == gen.dtype
        and und.device == gen.device
        and und.is_contiguous()
        and gen.is_contiguous()
        and storage_ptr == gen.untyped_storage().data_ptr()
        and gen.storage_offset() == und.storage_offset() + und.numel()
    ):
        return und.as_strided((2, und.numel()), (und.numel(), 1))
    return torch.stack((und, gen)).contiguous()


class _MotQkNormRopeFunction(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        query: Tensor,
        key: Tensor,
        und_query_weight: Tensor,
        gen_query_weight: Tensor,
        und_key_weight: Tensor,
        gen_key_weight: Tensor,
        route: Tensor,
        cos: Tensor,
        sin: Tensor,
        eps: float,
    ) -> tuple[Tensor, Tensor]:
        ctx.set_materialize_grads(False)
        query = query.contiguous()
        key = key.contiguous()
        cos = cos.contiguous()
        sin = sin.contiguous()
        q_weight = _as_stacked_weight(und_query_weight, gen_query_weight)
        k_weight = _as_stacked_weight(und_key_weight, gen_key_weight)
        out_query, out_key = _C.mot_qk_norm_rope_forward(
            query, key, q_weight, k_weight, route, cos, sin, float(eps)
        )
        ctx.save_for_backward(query, key, q_weight, k_weight, route, cos, sin)
        ctx.eps = float(eps)
        return out_query, out_key

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_query: Tensor | None, grad_key: Tensor | None):
        needs_q, needs_k, needs_uq, needs_gq, needs_uk, needs_gk = ctx.needs_input_grad[:6]
        active_q = grad_query is not None and (needs_q or needs_uq or needs_gq)
        active_k = grad_key is not None and (needs_k or needs_uk or needs_gk)
        if not active_q and not active_k:
            return (None,) * 10

        query, key, q_weight, k_weight, route, cos, sin = ctx.saved_tensors
        grad_query_bf16 = (
            torch.zeros_like(query)
            if grad_query is None
            else grad_query.to(torch.bfloat16).contiguous()
        )
        grad_key_bf16 = (
            torch.zeros_like(key) if grad_key is None else grad_key.to(torch.bfloat16).contiguous()
        )
        dquery, dkey, dw = _C.mot_qk_norm_rope_backward(
            grad_query_bf16,
            grad_key_bf16,
            query,
            key,
            q_weight,
            k_weight,
            route,
            cos,
            sin,
            ctx.eps,
        )
        needs_any_weight = (active_q and (needs_uq or needs_gq)) or (
            active_k and (needs_uk or needs_gk)
        )
        dw_out = dw.to(q_weight.dtype) if needs_any_weight else None
        return (
            dquery if active_q and needs_q else None,
            dkey if active_k and needs_k else None,
            dw_out[0, 0] if dw_out is not None and active_q and needs_uq else None,
            dw_out[0, 1] if dw_out is not None and active_q and needs_gq else None,
            dw_out[1, 0] if dw_out is not None and active_k and needs_uk else None,
            dw_out[1, 1] if dw_out is not None and active_k and needs_gk else None,
            None,
            None,
            None,
            None,
        )


class MotQkNormRopeCudaOp:
    """Deterministic CUDA path; differentiable w.r.t. query, key and all four weights."""

    backend_id = "rlkernel.cuda.mot_qk_norm_rope"
    profile_id = PROFILE_ID
    op_class = "elementwise"
    fallback = False

    def __init__(self) -> None:
        _require_extension()

    def __call__(
        self,
        query: Tensor,
        key: Tensor,
        und_query_weight: Tensor,
        gen_query_weight: Tensor,
        und_key_weight: Tensor,
        gen_key_weight: Tensor,
        positions: Tensor,
        und_indices: Tensor,
        gen_indices: Tensor,
        *,
        eps: float = BAGEL_RMS_EPS,
        theta: float = BAGEL_ROPE_THETA,
        cos: Tensor | None = None,
        sin: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        return mot_qk_norm_rope(
            query,
            key,
            und_query_weight,
            gen_query_weight,
            und_key_weight,
            gen_key_weight,
            positions,
            und_indices,
            gen_indices,
            eps=eps,
            theta=theta,
            cos=cos,
            sin=sin,
        )


def mot_qk_norm_rope(
    query: Tensor,
    key: Tensor,
    und_query_weight: Tensor,
    gen_query_weight: Tensor,
    und_key_weight: Tensor,
    gen_key_weight: Tensor,
    positions: Tensor,
    und_indices: Tensor,
    gen_indices: Tensor,
    *,
    eps: float = BAGEL_RMS_EPS,
    theta: float = BAGEL_ROPE_THETA,
    cos: Tensor | None = None,
    sin: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    """Apply routed Q/K RMSNorm then RoPE; returns BF16 ``(query, key)``.

    Rows in ``und_indices`` use the und weights and rows in ``gen_indices`` use
    the gen weights; together they must partition ``[0, T)``. Pass an empty
    ``gen_indices`` for BAGEL's und mode. ``positions`` is one id per row; the
    caller gives every latent row of an image the same id.

    Callers running across layers can pass precomputed BF16 ``cos`` and ``sin``
    tables (shape ``[T, 64]``, from ``bagel_rope_tables``) to avoid rebuilding
    them per call, and can pass adjacent rows of a contiguous ``[2, 128]``
    buffer for ``(und_*_weight, gen_*_weight)`` to avoid per-call stacking.
    """
    _require_extension()
    if query.device.type != "cuda":
        raise RuntimeError(f"mot_qk_norm_rope requires CUDA tensors, got {query.device}")
    if torch.version.hip is not None:
        raise RuntimeError("mot_qk_norm_rope CUDA kernel is not validated on ROCm")
    routes = validate_mot_qk_norm_rope(
        query,
        key,
        und_query_weight,
        gen_query_weight,
        und_key_weight,
        gen_key_weight,
        positions,
        und_indices,
        gen_indices,
        eps,
        theta,
    )
    if cos is None and sin is None:
        cos, sin = bagel_rope_tables(routes.positions, theta)
    else:
        cos, sin = validate_mot_qk_norm_rope_tables(cos, sin, query.shape[0], query.device)
    return _MotQkNormRopeFunction.apply(
        query,
        key,
        und_query_weight,
        gen_query_weight,
        und_key_weight,
        gen_key_weight,
        routes.route,
        cos,
        sin,
        eps,
    )


__all__ = ["MotQkNormRopeCudaOp", "mot_qk_norm_rope"]
