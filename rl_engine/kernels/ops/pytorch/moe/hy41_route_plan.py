# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Hy4.1-flash MoE route plan and slot-ordered fan-in (golden), Top-16 of 512 experts.

The Top-16 counterpart of the DSv4 Top-6 plan (``route_plan.py``), which stays as it is. From
the router's ``ids`` / ``weights`` ``[T, 16]`` (slot order), the plan sorts the ``T * 16``
(token, slot) pairs by ``(expert, token, slot)``. Dispatched row ``r`` is the flat pair
``perm[r] = token * 16 + slot`` and ``inv[token, slot]`` is its row. All plan arithmetic is
integer.

Expert parallelism: ``token_base`` is the global id of this rank's token 0, and
``pair_keys = global token * 16 + slot`` names a pair across ranks. :func:`inverse_from_keys`
turns the keys of rows in *any* order (an all-to-all arrival, for example) into ``inv`` and
rejects a duplicate or missing slot, so a token's bytes do not depend on the dispatch order
or on the partition.

Forward of the block (Transformers ``HYV4FlashMoE``; only the starred steps live here)::

    x_lat  = pre_expert_proj(x)                      3072 -> 1536, once per token
    rows   = dispatch(x_lat, weights, plan)        * one 1536-wide row per (token, slot)
    y_rows = p_s * expert(rows)                      the expert applies its route weight once
    routed = combine(y_rows, plan)                 * FP32, ascending slot, 1536 wide
    out    = combine_output_norm(post_expert_proj(routed) + shared_experts(x))

The shared expert joins at width 3072, after the up-projection. So unlike the DSv4
``slot_sum``, the fan-in takes no shared or residual operand, and neither does its backward:
``dispatch_backward`` returns the gradient of ``x_lat``, and the shared expert's ``dx`` joins
behind ``pre_expert_proj``.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from rl_engine.kernels.ops.pytorch.moe.k31_combine import k31_moe_combine

TOP_K = 16
NUM_EXPERTS = 512


@dataclass(frozen=True)
class Hy41RoutePlan:
    perm: Tensor  # int64 [P], flat local pair (token * 16 + slot) of each dispatched row
    token: Tensor  # int64 [P], local source token of each dispatched row
    inv: Tensor  # int64 [T, 16], dispatched row of each (token, slot)
    expert_offsets: Tensor  # int32 [E + 1]
    num_tokens: int
    num_experts: int
    token_base: int = 0  # global id of local token 0

    @property
    def rows(self) -> int:
        return self.num_tokens * TOP_K

    @property
    def pair_keys(self) -> Tensor:
        """``global token * 16 + slot`` of each dispatched row, int64 [P]."""
        return self.perm + self.token_base * TOP_K


def check_ids_layout(ids: Tensor) -> None:
    if ids.dim() != 2 or ids.shape[1] != TOP_K:
        raise ValueError(f"ids must be [T, {TOP_K}], got {list(ids.shape)}")
    if ids.dtype not in (torch.int32, torch.int64):
        raise ValueError(f"ids must be int32 or int64, got {ids.dtype}")


def check_ids_values(ids: Tensor, num_experts: int) -> None:
    """Every slot holds a real expert and no token has one twice (one host sync)."""
    if ids.numel() == 0:
        return
    ordered = ids.sort(dim=1).values
    missing = ((ordered[:, 0] < 0) | (ordered[:, -1] >= num_experts)).any()
    duplicate = (ordered[:, 1:] == ordered[:, :-1]).any()
    has_missing, has_duplicate = torch.stack([missing, duplicate]).tolist()
    if has_missing:
        raise ValueError(f"missing slot: expert id outside [0, {num_experts})")
    if has_duplicate:
        raise ValueError("duplicate slot: a token selects one expert twice")


def build_plan(
    ids: Tensor, num_experts: int = NUM_EXPERTS, *, token_base: int = 0, validate: bool = True
) -> Hy41RoutePlan:
    """Plan for the router's ``ids`` int ``[T, 16]``.

    ``validate=False`` skips the value checks and their host sync; use it only on ids that a
    Top-16 router has just produced.
    """
    check_ids_layout(ids)
    if validate:
        check_ids_values(ids, num_experts)
    flat = ids.reshape(-1).to(torch.int64)
    # Stable sort by expert keeps (token, slot) ascending within an expert.
    sorted_ids, perm = torch.sort(flat, stable=True)
    bounds = torch.arange(num_experts + 1, device=ids.device, dtype=torch.int64)
    offsets = torch.searchsorted(sorted_ids, bounds).to(torch.int32)
    inv = torch.empty_like(perm)
    inv[perm] = torch.arange(perm.numel(), device=ids.device)
    t = ids.shape[0]
    return Hy41RoutePlan(
        perm, perm // TOP_K, inv.view(t, TOP_K), offsets, t, num_experts, token_base
    )


def inverse_from_keys(keys: Tensor, num_tokens: int, *, token_base: int = 0) -> Tensor:
    """``inv`` ``[T, 16]`` for rows whose pair keys are ``keys`` int64 ``[P]``, in any order.

    Raises unless the rows are exactly the ``T * 16`` pairs of the tokens
    ``[token_base, token_base + T)`` (host sync).
    """
    if keys.dim() != 1 or keys.dtype != torch.int64:
        raise ValueError("keys must be int64 [P]")
    pairs = num_tokens * TOP_K
    local = keys - token_base * TOP_K
    if bool(((local < 0) | (local >= pairs)).any()):
        raise ValueError("row of a token outside this batch")
    count = torch.bincount(local, minlength=pairs)
    if bool((count > 1).any()):
        raise ValueError("duplicate slot: two rows carry the same (token, slot)")
    if bool((count == 0).any()):
        raise ValueError("missing slot: a (token, slot) has no row")
    inv = torch.empty_like(local)
    inv[local] = torch.arange(pairs, device=keys.device)
    return inv.view(num_tokens, TOP_K)


def check_fanin(rows: Tensor, inv: Tensor) -> None:
    if inv.dim() != 2 or inv.shape[1] != TOP_K or inv.dtype != torch.int64:
        raise ValueError(f"inv must be int64 [T, {TOP_K}]")
    if rows.dim() != 2 or rows.dtype not in (torch.float32, torch.bfloat16):
        raise ValueError("rows must be FP32 or BF16 [T * 16, H]")
    if rows.device != inv.device:
        raise ValueError(f"rows are on {rows.device}, inv on {inv.device}")
    if rows.shape[0] != inv.numel():
        raise ValueError(
            f"missing or extra slot: {rows.shape[0]} rows for {inv.shape[0]} tokens x {TOP_K}"
        )


def slot_fanin(rows: Tensor, inv: Tensor, out_dtype: torch.dtype = torch.float32) -> Tensor:
    """``((rows[inv[t, 0]] + rows[inv[t, 1]]) + ...) + rows[inv[t, 15]]`` in FP32, one cast."""
    check_fanin(rows, inv)
    return k31_moe_combine(rows, inv, out_dtype)


def dispatch(x_lat: Tensor, weights: Tensor, plan: Hy41RoutePlan) -> tuple[Tensor, Tensor]:
    """``(rows [P, H], p_s FP32 [P])`` in plan order."""
    if weights.shape != (plan.num_tokens, TOP_K):
        raise ValueError(f"weights must be [{plan.num_tokens}, {TOP_K}]")
    p_s = weights.reshape(-1).to(torch.float32).index_select(0, plan.perm)
    return x_lat.index_select(0, plan.token), p_s


def combine(y_rows: Tensor, plan: Hy41RoutePlan, out_dtype: torch.dtype = torch.bfloat16) -> Tensor:
    """Routed output ``[T, H]`` from the weighted expert rows, the ``post_expert_proj`` input."""
    return slot_fanin(y_rows, plan.inv, out_dtype)


def combine_backward(dy: Tensor, plan: Hy41RoutePlan) -> Tensor:
    """``dL/dy_rows`` FP32 ``[P, H]``: each row gets its token's ``dy`` (exact)."""
    if dy.dim() != 2 or dy.shape[0] != plan.num_tokens:
        raise ValueError(f"dy must be [{plan.num_tokens}, H]")
    return dy.float().index_select(0, plan.token)


def dispatch_backward(dx_rows: Tensor, plan: Hy41RoutePlan) -> Tensor:
    """``dL/dx_lat`` FP32 ``[T, H]``: the expert-input gradients, fanned in by slot."""
    return slot_fanin(dx_rows, plan.inv, torch.float32)


def weights_backward(dp_s: Tensor, plan: Hy41RoutePlan) -> Tensor:
    """``dL/dweights`` FP32 ``[T, 16]`` from the experts' ``dL/dp_s`` ``[P]`` (exact)."""
    if dp_s.shape != (plan.rows,):
        raise ValueError(f"missing or extra slot: dp_s must be [{plan.rows}]")
    return dp_s.to(torch.float32)[plan.inv]
