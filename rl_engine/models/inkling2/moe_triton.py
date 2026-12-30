# SPDX-License-Identifier: Apache-2.0
"""Fast, row-independent Inkling 2 Mini MoE path on Triton tensor cores (INK-56).

Public entry points (all differentiable, all with deterministic backward):

* :func:`router_gate_logits` - ``x @ W_gate^T`` with FP32 output (2304 -> 128).
* :func:`plan_routes` - stable expert-sorted layout of ``[T, top_k]`` routes.
* :func:`routed_expert_mlp` - token gather (fused into the gate/up GEMM) +
  gate/up + softcapped SwiGLU + down projection, returning expert-sorted rows
  ready for
  :func:`rl_engine.models.inkling2.expert_merge.merge_expert_rows`.
* :func:`grouped_gate_up_act` / :func:`grouped_down` - the two expert GEMMs on
  rows that are already grouped by expert (the EP path after all_to_all);
  :func:`expert_block_schedule` builds their shared row-block schedule.
* :func:`grouped_expert_gemm_triton` - drop-in for ``grouped_expert_gemm``
  (one expert per token, original token order restored; no bias).

Row independence: each output row only depends on its own input row and the
expert weights.  Tile sizes are pinned (see ``ARITHMETIC_CONTRACT``), there is
no split-K and no configuration chosen from the row count.

Reuse: the BF16 expert GEMMs (forward, dX, dW) run on ``torch._grouped_mm``,
which gives the Triton kernels' bits.  The INK-56 kernels stay for what no
library provides: the FP32 router (forward and backward), the softcapped
SwiGLU and its backward, the route plan and FP16/FP32 expert operands.

Weight layout of ``w13``: ``"stacked"`` is the TorchTitan ``[E, 2, F, D]``
(gate rows, then up rows; a ``[E, 2F, D]`` view is accepted too) and
``"interleaved"`` is the SGLang/HF checkpoint ``[E, 2F, D]`` with gate/up rows
alternating (row ``2f`` = gate ``f``, row ``2f+1`` = up ``f``).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import torch

from rl_engine.backends.shared.triton.inkling2_ws1.route_plan import (
    MAX_ROUTES as MAX_SMALL_ROUTES,
)
from rl_engine.backends.shared.triton.inkling2_ws1.route_plan import plan_routes_small
from rl_engine.backends.shared.triton.moe import inkling2_moe as _k
from rl_engine.models.inkling2.router import RoutingResult, route_topk_sigmoid

W13Layout = Literal["stacked", "interleaved"]
# The Triton kernels' contract, then the library that runs the BF16 expert GEMMs.
ARITHMETIC_CONTRACT = _k.ARITHMETIC_CONTRACT + "+bf16-experts=torch._grouped_mm[cutlass,no-split-k]"
GATE_CAP = 4.0
UP_CAP = 25.0


@dataclass(frozen=True)
class RoutePlan:
    """Expert-sorted layout of ``T * top_k`` routes.

    ``row_token[r]`` is the source token of sorted row ``r``;
    ``source_to_routed[t, s]`` is the sorted row of token ``t``'s slot ``s``;
    rows of expert ``e`` are ``expert_offsets[e]:expert_offsets[e + 1]``,
    in ascending ``(token, slot)`` order (stable sort).
    """

    row_token: torch.Tensor
    source_to_routed: torch.Tensor
    expert_offsets: torch.Tensor
    schedule: torch.Tensor

    @property
    def num_rows(self) -> int:
        return int(self.row_token.numel())


def _w13_geometry(w13: torch.Tensor, layout: W13Layout) -> tuple[int, int, int]:
    """Return ``(F, gate_row_step, up_row_offset)`` for a ``[E, 2F, D]`` row view."""
    if w13.ndim == 4:
        if layout != "stacked" or w13.shape[1] != 2:
            raise ValueError("a 4-D w13 must be the stacked [E, 2, F, D] layout")
        intermediate = w13.shape[2]
    elif w13.ndim == 3:
        if w13.shape[1] % 2:
            raise ValueError("w13 must have an even number of rows")
        intermediate = w13.shape[1] // 2
    else:
        raise ValueError("w13 must be [E, 2, F, D] or [E, 2F, D]")
    if not w13.is_contiguous():
        raise ValueError("w13 must be contiguous")
    if layout == "stacked":
        return intermediate, 1, intermediate
    if layout == "interleaved":
        return intermediate, 2, 1
    raise ValueError(f"unknown w13 layout {layout!r}")


def expert_block_schedule(expert_offsets: torch.Tensor, num_rows: int) -> torch.Tensor:
    """Row-block schedule for int32 ``expert_offsets`` ``[E + 1]`` (one launch, no sync).

    Build it once per MoE layer call and pass it as ``schedule=`` to
    :func:`grouped_gate_up_act` and :func:`grouped_down`.
    """
    return _k.block_schedule(expert_offsets, num_rows)


_offsets_schedule = expert_block_schedule


def plan_routes(expert_indices: torch.Tensor, num_experts: int) -> RoutePlan:
    """Build the stable expert-sorted layout for ``[T, top_k]`` expert ids.

    Uses only sort / searchsorted / scatter with unique indices: no atomics and
    no host synchronisation.  Expert ids must lie in ``[0, num_experts)``; they
    are not range-checked here because that would need a host sync.
    """
    if expert_indices.ndim != 2:
        raise ValueError("expert_indices must be [tokens, top_k]")
    if expert_indices.dtype not in (torch.int32, torch.int64):
        raise TypeError("expert_indices must be int32 or int64")
    tokens, top_k = expert_indices.shape
    if expert_indices.is_cuda and 0 < tokens * top_k <= MAX_SMALL_ROUTES:
        # A decode batch: the layout is a closed form of integer counts, one launch.
        row_token, source_to_routed, expert_offsets = plan_routes_small(expert_indices, num_experts)
        return RoutePlan(
            row_token=row_token,
            source_to_routed=source_to_routed,
            expert_offsets=expert_offsets,
            schedule=_offsets_schedule(expert_offsets, tokens * top_k),
        )
    flat = expert_indices.reshape(-1).to(torch.int64)
    sorted_experts, order = torch.sort(flat, stable=True)
    rows = flat.numel()
    source_to_routed = torch.empty_like(order)
    source_to_routed[order] = torch.arange(rows, device=flat.device)
    boundaries = torch.arange(num_experts + 1, device=flat.device, dtype=torch.int64)
    expert_offsets = torch.searchsorted(sorted_experts, boundaries).to(torch.int32)
    row_token = torch.div(order, top_k, rounding_mode="floor").to(torch.int32)
    return RoutePlan(
        row_token=row_token,
        source_to_routed=source_to_routed.view(tokens, top_k),
        expert_offsets=expert_offsets,
        schedule=_offsets_schedule(expert_offsets, rows),
    )


# ---------------------------------------------------------------------------
# Router gate GEMM
# ---------------------------------------------------------------------------


class _RouterGateFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight):
        logits = _k.grouped_gemm(x, weight.unsqueeze(0), None, x.shape[0], out_dtype=torch.float32)
        ctx.save_for_backward(x, weight)
        return logits

    @staticmethod
    def backward(ctx, d_logits):
        x, weight = ctx.saved_tensors
        d_logits = d_logits.contiguous().float()
        d_x = d_w = None
        if ctx.needs_input_grad[0]:
            d_x = _k.grouped_gemm(
                d_logits,
                weight.unsqueeze(0),
                None,
                x.shape[0],
                weight_layout="kn",
                out_dtype=x.dtype,
            )
        if ctx.needs_input_grad[1]:
            d_w = _k.grouped_wgrad(d_logits, x, None, out_dtype=torch.float32)[0]
        return d_x, d_w


def router_gate_logits(hidden: torch.Tensor, gate_weight: torch.Tensor) -> torch.Tensor:
    """Row-independent ``hidden @ gate_weight^T`` with FP32 output.

    Forward: BF16 MMA with FP32 accumulation (same contract as
    ``torch.mm(..., out_dtype=torch.float32)``).  Backward: the FP32 output
    gradient is split into hi/mid/lo BF16 pieces, as in TorchTitan's
    ``HiMidLoLinear(backward_mode="hi_mid_lo")``; ``d_weight`` is reduced over
    tokens in fixed order and returned in FP32 (autograd casts it to the
    parameter dtype).
    """
    if hidden.ndim != 2 or gate_weight.ndim != 2 or hidden.shape[1] != gate_weight.shape[1]:
        raise ValueError("expected hidden [T, D] and gate_weight [E, D]")
    if hidden.dtype != gate_weight.dtype or hidden.dtype not in (torch.bfloat16, torch.float16):
        raise TypeError("router gate GEMM expects BF16/FP16 hidden and weight of one dtype")
    if not hidden.is_cuda or hidden.device != gate_weight.device:
        raise ValueError("router gate GEMM tensors must share one CUDA device")
    return _RouterGateFunction.apply(hidden.contiguous(), gate_weight.contiguous())


def route_tokens(
    hidden: torch.Tensor,
    gate_weight: torch.Tensor,
    selection_bias: torch.Tensor | None = None,
    *,
    top_k: int = 8,
    route_scale: float = 8.0,
) -> RoutingResult:
    """Gate GEMM + INK-24 sigmoid top-k selection (bias only for selection)."""
    logits = router_gate_logits(hidden, gate_weight)
    return route_topk_sigmoid(logits, selection_bias, top_k=top_k, route_scale=route_scale)


# ---------------------------------------------------------------------------
# Expert GEMMs
# ---------------------------------------------------------------------------


# BF16 expert GEMMs (forward, dX, dW) reuse ``torch._grouped_mm``: the CUTLASS
# grouped GEMM never splits K, so it is batch invariant and gives the same bits
# as the INK-56 Triton kernels on SM90 and SM100 (checked by
# ``test_grouped_mm_reuse_matches_triton_kernels``).  FP16 or FP32 operands use
# the Triton kernels (``torch._grouped_mm`` is BF16 only).


def _use_grouped_mm(*tensors: torch.Tensor) -> bool:
    return all(t.dtype == torch.bfloat16 for t in tensors)


def _expert_forward(
    x: torch.Tensor,
    w: torch.Tensor,
    row_token: torch.Tensor | None,
    offsets: torch.Tensor,
    schedule: torch.Tensor,
    rows: int,
) -> torch.Tensor:
    """``Y[r] = X[r] @ W[e(r)]^T``; ``w`` is ``[E, N, K]``."""
    if _use_grouped_mm(x, w):
        xs = _routed_rows(x, row_token)
        if xs.shape[0] == 0:
            return xs.new_empty((0, w.shape[1]))
        return torch._grouped_mm(xs, w.transpose(1, 2), offs=offsets[1:].contiguous())
    return _k.grouped_gemm(x, w, schedule, rows, row_index=row_token)


def _expert_input_grad(
    d: torch.Tensor,
    w: torch.Tensor,
    schedule: torch.Tensor,
    dtype: torch.dtype,
    offsets: torch.Tensor,
) -> torch.Tensor:
    """``dX[r] = dY[r] @ W[e(r)]``."""
    if _use_grouped_mm(d, w) and dtype == torch.bfloat16:
        if d.shape[0] == 0:
            return d.new_empty((0, w.shape[2]))
        return torch._grouped_mm(d, w, offs=offsets[1:].contiguous())
    return _k.grouped_gemm(d, w, schedule, d.shape[0], weight_layout="kn", out_dtype=dtype)


def _expert_weight_grad(
    d: torch.Tensor, xs: torch.Tensor, offsets: torch.Tensor, dtype: torch.dtype
) -> torch.Tensor:
    """``dW[e] = dY_e^T @ X_e`` in row order."""
    if _use_grouped_mm(d, xs) and dtype == torch.bfloat16 and d.shape[0] > 0:
        return torch._grouped_mm(d.t(), xs, offs=offsets[1:].contiguous())
    return _k.grouped_wgrad(d, xs, offsets, out_dtype=dtype)


def _routed_rows(x: torch.Tensor, row_token: torch.Tensor | None) -> torch.Tensor:
    # The weight gradient reads every routed row once per output tile; a
    # temporary gathered copy is faster than a TMA gather per tile (same bits).
    return x if row_token is None else x.index_select(0, row_token)


def _input_grad(
    d_routed: torch.Tensor, source_to_routed: torch.Tensor | None, dtype: torch.dtype
) -> torch.Tensor:
    if source_to_routed is None:
        return d_routed
    return _k.combine_slot_rows(d_routed, source_to_routed, dtype)


class _GateUpActFunction(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x,
        w13,
        row_token,
        source_to_routed,
        expert_offsets,
        schedule,
        num_rows,
        intermediate,
        gate_row_step,
        up_row_offset,
        gate_cap,
        up_cap,
    ):
        experts = w13.shape[0]
        w = w13.view(experts, 2 * intermediate, w13.shape[-1])
        # BF16 gate/up in weight-row column order (the native rounding point),
        # then the FP32 activation.  ``pre`` is kept for backward.
        pre = _expert_forward(x, w, row_token, expert_offsets, schedule, num_rows)
        hidden = _k.softcap_swiglu(
            pre,
            intermediate=intermediate,
            gate_col_step=gate_row_step,
            up_col_offset=up_row_offset,
            gate_cap=gate_cap,
            up_cap=up_cap,
        )
        if not (ctx.needs_input_grad[0] or ctx.needs_input_grad[1]):
            pre = None
        ctx.geometry = (intermediate, gate_row_step, up_row_offset, gate_cap, up_cap)
        ctx.has_row_index = row_token is not None
        ctx.save_for_backward(
            x,
            w13,
            pre,
            row_token if row_token is not None else x.new_empty(0),
            source_to_routed if source_to_routed is not None else x.new_empty(0),
            expert_offsets,
            schedule,
        )
        return hidden

    @staticmethod
    def backward(ctx, d_hidden):
        x, w13, pre, row_token, source_to_routed, offsets, schedule = ctx.saved_tensors
        intermediate, step, up_off, gate_cap, up_cap = ctx.geometry
        if not ctx.has_row_index:
            row_token = None
            source_to_routed = None
        d_pre = _k.softcap_swiglu_backward(
            d_hidden.contiguous(),
            pre,
            intermediate=intermediate,
            gate_col_step=step,
            up_col_offset=up_off,
            gate_cap=gate_cap,
            up_cap=up_cap,
        )
        experts = w13.shape[0]
        w = w13.view(experts, 2 * intermediate, w13.shape[-1])
        d_x = d_w13 = None
        if ctx.needs_input_grad[0]:
            d_routed = _expert_input_grad(d_pre, w, schedule, x.dtype, offsets)
            d_x = _input_grad(d_routed, source_to_routed, x.dtype)
        if ctx.needs_input_grad[1]:
            d_w13 = _expert_weight_grad(d_pre, _routed_rows(x, row_token), offsets, w13.dtype).view(
                w13.shape
            )
        return (d_x, d_w13) + (None,) * 10


class _GroupedLinearFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, row_token, source_to_routed, expert_offsets, schedule, num_rows):
        out = _expert_forward(x, weight, row_token, expert_offsets, schedule, num_rows)
        ctx.has_row_index = row_token is not None
        ctx.save_for_backward(
            x,
            weight,
            row_token if row_token is not None else x.new_empty(0),
            source_to_routed if source_to_routed is not None else x.new_empty(0),
            expert_offsets,
            schedule,
        )
        return out

    @staticmethod
    def backward(ctx, d_out):
        x, weight, row_token, source_to_routed, offsets, schedule = ctx.saved_tensors
        if not ctx.has_row_index:
            row_token = None
            source_to_routed = None
        d_out = d_out.contiguous()
        d_x = d_w = None
        if ctx.needs_input_grad[0]:
            d_routed = _expert_input_grad(d_out, weight, schedule, x.dtype, offsets)
            d_x = _input_grad(d_routed, source_to_routed, x.dtype)
        if ctx.needs_input_grad[1]:
            d_w = _expert_weight_grad(d_out, _routed_rows(x, row_token), offsets, weight.dtype)
        return d_x, d_w, None, None, None, None, None


def _check_expert_inputs(x: torch.Tensor, weight: torch.Tensor, name: str) -> None:
    if x.ndim != 2 or not x.is_cuda:
        raise ValueError(f"{name}: input must be a 2-D CUDA tensor")
    if x.dtype != weight.dtype or x.dtype not in (torch.bfloat16, torch.float16):
        raise TypeError(f"{name}: input and weight must share a BF16/FP16 dtype")
    if x.device != weight.device:
        raise ValueError(f"{name}: input and weight must share a device")
    if not weight.is_contiguous():
        raise ValueError(f"{name}: weight must be contiguous")


def _check_offsets(expert_offsets: torch.Tensor, experts: int) -> torch.Tensor:
    if expert_offsets.shape != (experts + 1,):
        raise ValueError("expert_offsets must be [E + 1]")
    return expert_offsets.to(torch.int32).contiguous()


def grouped_gate_up_act(
    x_sorted: torch.Tensor,
    w13: torch.Tensor,
    expert_offsets: torch.Tensor,
    *,
    w13_layout: W13Layout = "stacked",
    gate_cap: float = GATE_CAP,
    up_cap: float = UP_CAP,
    schedule: torch.Tensor | None = None,
) -> torch.Tensor:
    """``4*tanh(g/4) * sigmoid(g) * 25*tanh(u/25)`` on expert-grouped rows.

    ``x_sorted`` is ``[R, D]`` with expert ``e``'s rows at
    ``expert_offsets[e]:expert_offsets[e+1]``.  ``g`` and ``u`` are rounded to
    the weight dtype before the FP32 activation, as with the native BF16
    grouped GEMM.  Returns ``[R, F]`` in the weight dtype.  ``schedule`` is an
    optional :func:`expert_block_schedule` for the same offsets.
    """
    _check_expert_inputs(x_sorted, w13, "grouped_gate_up_act")
    intermediate, step, up_off = _w13_geometry(w13, w13_layout)
    offsets = _check_offsets(expert_offsets, w13.shape[0])
    rows = x_sorted.shape[0]
    if schedule is None:
        schedule = _offsets_schedule(offsets, rows)
    return _GateUpActFunction.apply(
        x_sorted.contiguous(),
        w13,
        None,
        None,
        offsets,
        schedule,
        rows,
        intermediate,
        step,
        up_off,
        float(gate_cap),
        float(up_cap),
    )


def grouped_down(
    h_sorted: torch.Tensor,
    w2: torch.Tensor,
    expert_offsets: torch.Tensor,
    *,
    schedule: torch.Tensor | None = None,
) -> torch.Tensor:
    """``Y[r] = H[r] @ W2[e(r)]^T`` on expert-grouped rows; ``w2`` is ``[E, D, F]``.

    ``schedule`` is an optional :func:`expert_block_schedule` for the same offsets.
    """
    _check_expert_inputs(h_sorted, w2, "grouped_down")
    if w2.ndim != 3 or w2.shape[2] != h_sorted.shape[1]:
        raise ValueError("w2 must be [E, D, F] matching the hidden width")
    offsets = _check_offsets(expert_offsets, w2.shape[0])
    rows = h_sorted.shape[0]
    if schedule is None:
        schedule = _offsets_schedule(offsets, rows)
    return _GroupedLinearFunction.apply(
        h_sorted.contiguous(), w2, None, None, offsets, schedule, rows
    )


def routed_expert_mlp(
    hidden: torch.Tensor,
    expert_indices: torch.Tensor,
    w13: torch.Tensor,
    w2: torch.Tensor,
    *,
    w13_layout: W13Layout = "stacked",
    gate_cap: float = GATE_CAP,
    up_cap: float = UP_CAP,
    plan: RoutePlan | None = None,
) -> tuple[torch.Tensor, RoutePlan]:
    """Run every ``(token, slot)`` route through its expert MLP (EP1 layout).

    Returns ``(routed_rows [T*K, D], plan)``; ``routed_rows`` is in expert-sorted
    order and ``plan.source_to_routed`` maps ``[T, K]`` slots to its rows, i.e.
    exactly the input of ``merge_expert_rows(routed_rows, plan.source_to_routed,
    route_weights=...)``.  The token gather is fused into the gate/up GEMM; its
    backward folds the ``K`` slot gradients of a token in slot order.
    """
    _check_expert_inputs(hidden, w13, "routed_expert_mlp")
    intermediate, step, up_off = _w13_geometry(w13, w13_layout)
    if w2.shape != (w13.shape[0], hidden.shape[1], intermediate):
        raise ValueError("w2 must be [E, D, F] matching w13")
    if plan is None:
        plan = plan_routes(expert_indices, w13.shape[0])
    rows = plan.num_rows
    h = _GateUpActFunction.apply(
        hidden.contiguous(),
        w13,
        plan.row_token,
        plan.source_to_routed,
        plan.expert_offsets,
        plan.schedule,
        rows,
        intermediate,
        step,
        up_off,
        float(gate_cap),
        float(up_cap),
    )
    out = _GroupedLinearFunction.apply(h, w2, None, None, plan.expert_offsets, plan.schedule, rows)
    return out, plan


def grouped_expert_gemm_triton(
    tokens: torch.Tensor,
    expert_indices: torch.Tensor,
    weights: torch.Tensor,
) -> torch.Tensor:
    """Drop-in for ``grouped_expert_gemm`` without bias, on tensor cores.

    ``tokens`` ``[T, H]``, ``expert_indices`` ``[T]``, ``weights`` ``[E, O, H]``;
    returns ``[T, O]`` in the original token order.  Unlike the INK-27 FP32
    reference, products are BF16 MMA with FP32 accumulation and the output
    keeps the input dtype.
    """
    _check_expert_inputs(tokens, weights, "grouped_expert_gemm_triton")
    if expert_indices.ndim != 1 or expert_indices.numel() != tokens.shape[0]:
        raise ValueError("expert_indices must have one entry per token")
    if weights.ndim != 3 or weights.shape[2] != tokens.shape[1]:
        raise ValueError("weights must have shape [experts, output, hidden]")
    plan = plan_routes(expert_indices.view(-1, 1), weights.shape[0])
    routed = _GroupedLinearFunction.apply(
        tokens.contiguous(),
        weights,
        plan.row_token,
        plan.source_to_routed,
        plan.expert_offsets,
        plan.schedule,
        plan.num_rows,
    )
    return routed.index_select(0, plan.source_to_routed.view(-1))
