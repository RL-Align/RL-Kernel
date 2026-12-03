# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""DSv4.1 MoE route plan, combine and backward fan-in on Triton (ROCm).

The ROCm counterpart of the CUDA release's ``csrc/cuda/moe/moe_route_plan.cu`` and
``moe_slot_sum.cu`` (``rl_engine/kernels/ops/cuda/moe/route_plan.py`` on ``main``).

* :func:`build_plan_triton` is a stable counting sort of the ``T * 6`` (token, slot) pairs
  by expert, in two launches with no host sync: a per-chunk expert histogram, an exclusive
  prefix over chunks (integer ``cumsum``), then each pair's rank among the equal experts
  before it inside its chunk. A stable sort's result is unique, so the plan equals the
  golden ``rl_engine.reference.moe.dsv41_route_plan.build_plan`` exactly.
* :func:`slot_sum_triton` sums per token in slot order in FP32 (slot 0 copied, slots 1..5
  added in order, then the shared expert once and the residual once) and rounds once;
  byte-equal to the golden ``slot_sum``. ``combine_triton`` (BF16 out) and
  ``dispatch_backward_triton`` (FP32 out) are the two uses.

Precondition (as on CUDA): every id lies in ``[0, num_experts)``; the router guarantees it.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch import Tensor

from rl_engine.reference.moe.dsv41_route_plan import TOP_K, RoutePlan

_CHUNK = 256  # pairs per program; part of no numeric contract (the plan is integer)


@triton.jit(do_not_specialize=["pairs"])
def _hist_kernel(IDS, HIST, pairs, E: tl.constexpr, NB: tl.constexpr, CHUNK: tl.constexpr):
    c = tl.program_id(0).to(tl.int64)
    i = c * CHUNK + tl.arange(0, CHUNK)
    ids = tl.load(IDS + i, mask=i < pairs, other=E)  # padding lands in the unused bin E
    hist = tl.histogram(ids, NB)
    b = tl.arange(0, NB)
    tl.store(HIST + c * E + b, hist, mask=b < E)


@triton.jit(do_not_specialize=["pairs"])
def _scatter_kernel(IDS, BASE, PERM, TOKEN, INV, pairs, E: tl.constexpr, CHUNK: tl.constexpr):
    c = tl.program_id(0).to(tl.int64)
    lane = tl.arange(0, CHUNK)
    i = c * CHUNK + lane
    valid = i < pairs
    ids = tl.load(IDS + i, mask=valid, other=E)
    before = (ids[:, None] == ids[None, :]) & (lane[None, :] < lane[:, None])
    rank = tl.sum(before.to(tl.int32), axis=1)
    dest = tl.load(BASE + c * E + ids, mask=valid, other=0) + rank
    dest = dest.to(tl.int64)
    tl.store(PERM + dest, i, mask=valid)
    tl.store(TOKEN + dest, i // 6, mask=valid)
    tl.store(INV + i, dest, mask=valid)


def build_plan_triton(ids: Tensor, num_experts: int) -> RoutePlan:
    """:func:`~rl_engine.reference.moe.dsv41_route_plan.build_plan` on the GPU, no host sync;
    also caches each row's token id."""
    if ids.dim() != 2 or ids.shape[1] != TOP_K:
        raise ValueError("ids must be [T, 6]")
    if ids.device.type != "cuda":
        raise ValueError("build_plan_triton needs GPU ids")
    experts = int(num_experts)
    if experts <= 0:
        raise ValueError("num_experts must be positive")
    t = ids.shape[0]
    pairs = t * TOP_K
    dev = ids.device
    flat = ids.reshape(-1).to(torch.int32).contiguous()
    perm = torch.empty(pairs, dtype=torch.int64, device=dev)
    token = torch.empty(pairs, dtype=torch.int64, device=dev)
    inv = torch.empty(pairs, dtype=torch.int64, device=dev)
    offsets = torch.zeros(experts + 1, dtype=torch.int32, device=dev)
    if pairs:
        chunks = triton.cdiv(pairs, _CHUNK)
        hist = torch.empty(chunks, experts, dtype=torch.int32, device=dev)
        with torch.cuda.device(dev):
            _hist_kernel[(chunks,)](
                flat, hist, pairs, E=experts, NB=triton.next_power_of_2(experts + 1), CHUNK=_CHUNK
            )
            counts = hist.sum(0, dtype=torch.int32)
            offsets[1:] = counts.cumsum(0, dtype=torch.int32)
            base = offsets[:-1].unsqueeze(0) + (hist.cumsum(0, dtype=torch.int32) - hist)
            _scatter_kernel[(chunks,)](
                flat, base.contiguous(), perm, token, inv, pairs, E=experts, CHUNK=_CHUNK
            )
    return RoutePlan(perm, inv.view(t, TOP_K), offsets, t, experts, token)


@triton.jit(do_not_specialize=["tokens"])
def _slot_sum_kernel(
    ROWS,
    INV,
    SHARED,
    RESIDUAL,
    OUT,
    tokens,
    H: tl.constexpr,
    BH: tl.constexpr,
    HAS_SHARED: tl.constexpr,
    HAS_RESIDUAL: tl.constexpr,
    OUT_FP32: tl.constexpr,
):
    t = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1) * BH + tl.arange(0, BH)
    mask = h < H
    r0 = tl.load(INV + t * 6)
    acc = tl.load(ROWS + r0 * H + h, mask=mask, other=0.0).to(tl.float32)
    for s in tl.static_range(1, 6):
        r = tl.load(INV + t * 6 + s)
        acc = acc + tl.load(ROWS + r * H + h, mask=mask, other=0.0).to(tl.float32)
    if HAS_SHARED:
        acc = acc + tl.load(SHARED + t * H + h, mask=mask, other=0.0).to(tl.float32)
    if HAS_RESIDUAL:
        acc = acc + tl.load(RESIDUAL + t * H + h, mask=mask, other=0.0).to(tl.float32)
    out = acc if OUT_FP32 else acc.to(tl.bfloat16)
    tl.store(OUT + t * H + h, out, mask=mask)


def _token_rows(x: Tensor | None, tokens: int, hidden: int, name: str) -> Tensor | None:
    if x is None:
        return None
    if x.shape != (tokens, hidden):
        raise ValueError(f"{name} must be [{tokens}, {hidden}], got {tuple(x.shape)}")
    return x.contiguous()


def slot_sum_triton(
    rows: Tensor,
    plan: RoutePlan,
    shared: Tensor | None = None,
    residual: Tensor | None = None,
    out_dtype: torch.dtype = torch.bfloat16,
) -> Tensor:
    """``((sum_s rows[inv[t, s]]) + shared[t]) + residual[t]`` in FP32, slot order, one round."""
    if out_dtype not in (torch.float32, torch.bfloat16):
        raise TypeError(f"out_dtype must be FP32 or BF16, got {out_dtype}")
    if rows.dim() != 2 or rows.shape[0] != plan.rows:
        raise ValueError(f"rows must be [{plan.rows}, H], got {tuple(rows.shape)}")
    tokens, hidden = plan.num_tokens, rows.shape[1]
    shared = _token_rows(shared, tokens, hidden, "shared")
    residual = _token_rows(residual, tokens, hidden, "residual")
    out = torch.empty(tokens, hidden, dtype=out_dtype, device=rows.device)
    if tokens and hidden:
        rows = rows.contiguous()
        bh = 1024
        with torch.cuda.device(rows.device):
            _slot_sum_kernel[(tokens, triton.cdiv(hidden, bh))](
                rows,
                plan.inv.contiguous(),
                rows if shared is None else shared,
                rows if residual is None else residual,
                out,
                tokens,
                H=hidden,
                BH=bh,
                HAS_SHARED=shared is not None,
                HAS_RESIDUAL=residual is not None,
                OUT_FP32=out_dtype == torch.float32,
                num_warps=4,
                enable_fp_fusion=False,
            )
    return out


def combine_triton(
    y_rows: Tensor, plan: RoutePlan, shared: Tensor | None, residual: Tensor | None
) -> Tensor:
    """MoE block output BF16 ``[T, H]`` (slot order, + shared once, + residual once)."""
    return slot_sum_triton(y_rows, plan, shared, residual, torch.bfloat16)


def dispatch_backward_triton(
    dx_rows: Tensor, plan: RoutePlan, dx_shared: Tensor | None = None
) -> Tensor:
    """``dL/dx`` FP32 ``[T, H]``: slot-ordered fan-in plus the shared expert's ``dx``."""
    return slot_sum_triton(dx_rows, plan, dx_shared, None, torch.float32)
