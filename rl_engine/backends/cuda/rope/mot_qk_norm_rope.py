# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""CUDA BAGEL routed per-head Q/K RMSNorm + NeoX RoPE (strict BF16-RoPE profile).

The kernel (``csrc/cuda/rope/mot_qk_norm_rope.cu``) is architecture-neutral and
is validated on SM89. It fails closed: no fallback to eager PyTorch.
"""

from __future__ import annotations

import torch
from torch import Tensor

from rl_engine.backends.extension import _C, _EXT_AVAILABLE
from rl_engine.contracts.operators.mot_qk_norm_rope import (
    BAGEL_RMS_EPS,
    BAGEL_ROPE_THETA,
    PROFILE_ID,
    bagel_rope_tables,
    validate_mot_qk_norm_rope,
)

_SYMBOLS = ("mot_qk_norm_rope_forward", "mot_qk_norm_rope_backward")


def _require_extension() -> None:
    if not _EXT_AVAILABLE or not all(hasattr(_C, name) for name in _SYMBOLS):
        raise RuntimeError(
            "mot_qk_norm_rope CUDA kernels are not compiled into rl_engine._C; rebuild the "
            "CUDA extension without KERNEL_ALIGN_USE_FAST_MATH"
        )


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
        query = query.contiguous()
        key = key.contiguous()
        q_weight = torch.stack((und_query_weight, gen_query_weight)).contiguous()
        k_weight = torch.stack((und_key_weight, gen_key_weight)).contiguous()
        out_query, out_key = _C.mot_qk_norm_rope_forward(
            query, key, q_weight, k_weight, route, cos, sin, float(eps)
        )
        ctx.save_for_backward(query, key, q_weight, k_weight, route, cos, sin)
        ctx.eps = float(eps)
        return out_query, out_key

    @staticmethod
    def backward(ctx, grad_query: Tensor | None, grad_key: Tensor | None):
        query, key, q_weight, k_weight, route, cos, sin = ctx.saved_tensors
        grad_query = torch.zeros_like(query) if grad_query is None else grad_query
        grad_key = torch.zeros_like(key) if grad_key is None else grad_key
        dquery, dkey, dw = _C.mot_qk_norm_rope_backward(
            grad_query.to(torch.bfloat16).contiguous(),
            grad_key.to(torch.bfloat16).contiguous(),
            query,
            key,
            q_weight,
            k_weight,
            route,
            cos,
            sin,
            ctx.eps,
        )
        dw = dw.to(q_weight.dtype)
        return (
            dquery,
            dkey,
            dw[0, 0],
            dw[0, 1],
            dw[1, 0],
            dw[1, 1],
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
) -> tuple[Tensor, Tensor]:
    """Apply routed Q/K RMSNorm then RoPE; returns BF16 ``(query, key)``.

    Rows in ``und_indices`` use the und weights and rows in ``gen_indices`` use
    the gen weights; together they must partition ``[0, T)``. Pass an empty
    ``gen_indices`` for BAGEL's und mode. ``positions`` is one id per row; the
    caller gives every latent row of an image the same id.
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
    cos, sin = bagel_rope_tables(routes.positions, theta)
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
