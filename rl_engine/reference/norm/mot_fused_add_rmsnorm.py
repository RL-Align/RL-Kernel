# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Independent FP64 oracle and eager BAGEL baseline for routed RMSNorm."""

from __future__ import annotations

import torch

from rl_engine.contracts.operators.mot_fused_add_rmsnorm import EPS, validate_inputs


def _round_bf16(x):
    # Preserve the mathematical VJP in FP64 through declared forward cast boundaries.
    return x.to(torch.bfloat16).double().detach() + (x - x.detach())


class MotFusedAddRMSNormReferenceOp:
    """Use a dense per-row weight selection independent of the candidate's gather schedule."""

    def __call__(
        self,
        x,
        residual,
        und_weight,
        gen_weight,
        und_indices=None,
        gen_indices=None,
        eps=EPS,
        *,
        routes=None,
    ):
        routes = validate_inputs(
            x, residual, und_weight, gen_weight, und_indices, gen_indices, eps, routes, gold=True
        )
        is_gen = torch.zeros(x.shape[0], device=x.device, dtype=torch.bool)
        is_gen[routes._order[routes._n_und :]] = True
        weight = torch.where(is_gen[:, None], gen_weight.double(), und_weight.double())
        u = x.double() if residual is None else _round_bf16(x.double() + residual.double())
        normalized = u / torch.sqrt(u.square().mean(dim=-1, keepdim=True) + eps)
        return _round_bf16(_round_bf16(normalized) * weight), u


class NativeMotFusedAddRMSNormOp:
    """Eager gather / Qwen2 RMSNorm / scatter path used for timing."""

    def __call__(
        self,
        x,
        residual,
        und_weight,
        gen_weight,
        und_indices=None,
        gen_indices=None,
        eps=EPS,
        *,
        routes=None,
    ):
        routes = validate_inputs(
            x, residual, und_weight, gen_weight, und_indices, gen_indices, eps, routes
        )
        u = x.clone() if residual is None else x + residual
        out = torch.empty_like(u)
        for ids, weight in (
            (routes._order[: routes._n_und], und_weight),
            (routes._order[routes._n_und :], gen_weight),
        ):
            rows = u.index_select(0, ids).float()
            inv = torch.rsqrt(rows.square().mean(dim=-1, keepdim=True) + eps)
            out.index_copy_(0, ids, (rows * inv).to(x.dtype) * weight)
        return out, u
