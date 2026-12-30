# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""LoRA on the H3 tensor-, sequence- and context-parallel projections (``h3-parallel-lora-v2``).

``y = round(x W^T + s * (x A^T) B^T)`` with a frozen base ``W`` and trainable ``A (r, K)``,
``B (N, r)``, FP32 accumulate and one rounding to the activation dtype. The base products run the
kernel of the projection's row, as in ``h3-parallel-v2`` (``h3-projection-gemm-v1`` for Q/K/V,
``fixed_fp32_gemm`` for gate/up, O and down); every LoRA product is a ``h3-projection-gemm-v1``
GEMM in FP32 arithmetic (``ieee``, ``gemm_f32``). ``A``, ``B``, activations and gradients may
be stored in BF16; they are widened to FP32 in the kernel (no FP32 copies), and the LoRA
gradients are rounded once to their dtype.

Every reduction that crosses ranks uses the **8 canonical units** of ``h3-parallel-v2``, so the
result is the same for TP 1/2/4/8, and ``tp=1`` (``Grid(1, 1)``) is the canonical run:

* *column-parallel* (Q/K/V; the hidden and gate halves of ``ff.net.0.proj``, which share one
  ``A``): ``A`` is held whole by every TP rank, ``B`` is cut by output rows like the base.
  ``z = x A^T`` and the forward need no collective. In the backward ``dz = s * sum_N dy B``
  reduces over the sharded output axis: unit ``j`` is output block ``j`` of every weight the
  ``A`` serves, the units are added in balanced-tree order and the ranks' partials in the same
  tree (the base ``dX`` units).
* *row-parallel* (O and FFN-down): ``A`` is cut by input columns (the base's K-units), ``B`` is
  held whole. ``z = sum_K x A^T`` is the base's unit tree, all-reduced (also under sequence
  parallelism: ``z`` is ``T x r``); ``dz = s * dy B``, ``dB`` and the ``A`` shard's gradient
  need no collective.
* *context parallelism*: ``dA`` and ``dB`` sum over tokens, from the rows of every CP rank
  gathered exactly (as the base ``dW``), so every CP rank computes the same gradient.

A Q/K/V column-parallel forward is bitwise ``strict_lora_linear`` (#574), whose base is
``h3-projection-gemm-v1``; everywhere a sum crosses units it is the canonical tree, which ``tp=1``
uses too.

v1 -> v2: the base GEMMs of gate/up, O and down moved to their rows' kernel.

``gemm="fast"`` (``h3-parallel-lora-fast-v1``, opt-in; the default ``"ieee"`` is the contract
above): the four LoRA products whose operands are BF16 values (``z = x A^T`` of the column and
row targets, and ``dy B`` of both, the products that carry the ``K = 5376..14336`` or
``N``-sized sums) run the grid's base GEMM program (``base_gemm.gemm``: BF16 tensor cores, FP32
accumulate, quack on SM100), 5-12x faster than ``ieee`` at the recipe's shapes. The products
are exact either way; only the order of the FP32 additions inside a tile changes, so the bytes
differ from ``"ieee"`` (rel. L2 to FP64 ~6e-6 against ~7e-7, both far below a BF16 rounding).
That program is row- and column-invariant and each unit keeps its shape for every ``tp``, so
every invariance above holds for ``"fast"`` as well: ``Grid(1, 1)`` with ``"fast"`` is the
canonical run of a ``"fast"`` grid. Products with an FP32 operand (``z B^T``, ``dz A``,
``dz^T x``, ``dy^T z``; ``K`` or ``N`` = ``r``) and FP32 adapters stay ``ieee`` in both.

Work that does not change a byte: one ``z`` GEMM for all ``A`` of a column projection (each
output column is the program a call per ``A`` runs); gradients autograd does not ask for (the
frozen base weights) are not computed and their rows are not gathered; each row tensor of a
token sum is gathered once over CP; the ``dA`` of all ``A`` of a column projection is one GEMM
(each element sums the tokens in the same order as a call per ``A``); ``z B^T`` reads ``B^T`` from a
contiguous FP32 copy (``_low_rank_out``): the widening is exact and the program is the same.
"""

from __future__ import annotations

import functools
from collections.abc import Sequence

import torch

from rl_engine.backends.cuda.model_specific.minimax_h3 import base_gemm as bg
from rl_engine.backends.cuda.model_specific.minimax_h3 import parallel as par
from rl_engine.backends.shared.triton.gemm import h3_projection as g

CONTRACT = "h3-parallel-lora-v2"
GEMMS = {"ieee": CONTRACT, "fast": "h3-parallel-lora-fast-v1"}  # gemm -> its contract
F32 = torch.float32


def check_gemm(gemm: str) -> None:
    if gemm not in GEMMS:
        raise ValueError(f"unknown LoRA gemm {gemm!r}; expected one of {tuple(GEMMS)}")


def _bf16_product(
    a: torch.Tensor,
    b: torch.Tensor,
    gemm: str,
    *,
    a_t: bool = False,
    b_t: bool = False,
    out_dtype: torch.dtype = F32,
) -> torch.Tensor:
    """A LoRA product whose operands are BF16 values, FP32 out: the base GEMM program on
    ``gemm="fast"`` (when both are stored BF16), ``ieee`` otherwise."""

    if out_dtype != F32:
        raise ValueError("LoRA products accumulate to FP32")
    if gemm == "fast" and a.dtype == torch.bfloat16 and b.dtype == torch.bfloat16:
        return bg.gemm(a, b, out_dtype=F32, a_t=a_t, b_t=b_t)
    return g.gemm_f32(a, b, a_t=a_t, b_t=b_t)


def _t_f32(t: torch.Tensor) -> torch.Tensor:
    """``t.float().t().contiguous()`` in one copy: a contiguous FP32 transpose of a 2-D ``t``
    (widening BF16 is exact, so the values are the same)."""

    out = torch.empty((t.shape[1], t.shape[0]), device=t.device, dtype=F32)
    return out.copy_(t.t())


def _low_rank_in(x: torch.Tensor, a: torch.Tensor, gemm: str) -> torch.Tensor:
    """``z = x A^T`` (FP32) for ``x (T, K)`` and ``A (r, K)``: bitwise
    ``_bf16_product(x, a, gemm, b_t=True)``.

    ``ieee``: ``A^T`` goes in as a contiguous FP32 ``(K, r)`` copy (widening BF16 is exact) and
    the output, ``r`` columns wide, runs on ``narrow_fp32_config`` tiles, which give the bytes of
    the default ones. Read transposed from the stored rows on 64 x 64 tiles, ``x A^T`` kept a few
    CTAs busy for the whole K chain; at the recipe's shapes this is 2.3-5x faster, copy included.
    """

    if gemm == "fast" and x.dtype == torch.bfloat16 and a.dtype == torch.bfloat16:
        return bg.gemm(x, a, out_dtype=F32, b_t=True)
    return g.gemm_f32(x, _t_f32(a), config=g.narrow_fp32_config(x.shape[0]))


def _units_low_rank_in(x: torch.Tensor, a: torch.Tensor, tp: int, gemm: str) -> torch.Tensor:
    """``par._units_partial(x, a, tp)`` of the LoRA ``z``, bitwise: the K-units of
    ``_low_rank_in``, summed in the canonical tree. One FP32 copy of ``A^T`` serves every unit,
    and ``ieee`` runs all the units in one launch (``units_gemm_f32``: each unit's bytes)."""

    if gemm == "fast" and x.dtype == torch.bfloat16 and a.dtype == torch.bfloat16:
        return par._units_partial(x, a, tp, kernel=functools.partial(_bf16_product, gemm=gemm))
    par.check_tp_size(tp)
    local = par.UNITS // tp
    parts = g.units_gemm_f32(x, _t_f32(a), local, config=g.narrow_fp32_config(x.shape[0]))
    return par.unit_sum([[parts[i]] for i in range(local)])


def _low_rank_grad(grad: torch.Tensor, b: torch.Tensor, gemm: str) -> torch.Tensor:
    """``dz = dY B`` (FP32, before the scale) for ``dY (T, N)`` and ``B (N, r)``: bitwise
    ``_bf16_product(grad, b, gemm)``. ``ieee``: from an FP32 copy of ``B`` on the narrow tiles
    (an ``r``-wide output over a long ``N`` chain, like ``x A^T``)."""

    if gemm == "fast" and grad.dtype == torch.bfloat16 and b.dtype == torch.bfloat16:
        return bg.gemm(grad, b, out_dtype=F32)
    return g.gemm_f32(grad, b.float(), config=g.narrow_fp32_config(grad.shape[0]))


def _column_low_rank_grad(
    grads: Sequence[torch.Tensor], bs: Sequence[torch.Tensor], local: int, gemm: str
) -> torch.Tensor:
    """One A's column ``dz`` (before the all-reduce and the scale): bitwise
    ``unit_sum(column_dx_pieces(grads, bs, local, _bf16_product))``, each ``B`` widened once.
    ``ieee``: each ``B``'s units in one launch (``units_gemm_f32``: each unit's bytes)."""

    if gemm == "fast" and all(t.dtype == torch.bfloat16 for t in (*grads, *bs)):
        product = functools.partial(_bf16_product, gemm=gemm)
        return par.unit_sum(par.column_dx_pieces(grads, bs, local, product))
    config = g.narrow_fp32_config(grads[0].shape[0])
    stacks = [g.units_gemm_f32(grad, b.float(), local, config=config) for grad, b in zip(grads, bs)]
    return par.unit_sum([[stack[j] for stack in stacks] for j in range(local)])


def _lora_da(rows_dz: torch.Tensor, rows_x: torch.Tensor) -> torch.Tensor:
    """``dA = dz^T x`` (FP32, ``r`` rows): bitwise ``gemm_f32(rows_dz, rows_x, a_t=True)`` on
    tiles for a short, wide output."""

    return g.gemm_f32(rows_dz, rows_x, a_t=True, config=g.SHORT_FP32)


def _low_rank_out(z: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """``z B^T`` in FP32 ``ieee`` for ``z (T, r)`` and ``B (N, r)``: bitwise
    ``gemm_f32(z, b, b_t=True)``.

    ``B^T`` goes in as a contiguous FP32 ``(r, N)`` copy. The kernel then loads rows of ``B^T``
    that are adjacent in memory and already FP32 (widening BF16 is exact, so the operands and the
    chain over ``r`` are unchanged); at the recipe's shapes that is 2.4-3.3x faster than reading
    the stored ``(N, r)`` BF16 rows, copy included.
    """

    return g.gemm_f32(z, _t_f32(b))


def _rows_of(t: torch.Tensor, tp: int, rank: int) -> torch.Tensor:
    """This rank's rows of a sequence-parallel tensor (the split ``reduce_scatter`` makes)."""

    n = t.shape[0] // tp
    return t.narrow(0, rank * n, n)


# --- Column-parallel --------------------------------------------------------------------------


class _ColumnParallelLoRA(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x,
        collective,
        tp,
        rank,
        gather,
        cp_shard,
        cp_group,
        scale,
        layout,
        kernel,
        gemm,
        *tensors,
    ):
        """``tensors`` = the weight shards, then per group its ``A`` and its ``B`` shards."""
        n_w = layout[0]
        weights, groups = tensors[:n_w], _groups(tensors[n_w:], layout)
        full_x = collective.all_gather(x) if gather else x
        # one z = x A^T for every A (Q, K, V): an output column's program is the one a call per
        # A runs (same rows of x, same K order), so each z is bitwise its own call's
        a_all = groups[0][0] if len(groups) == 1 else torch.cat([a for a, _ in groups])
        z_all = _low_rank_in(full_x, a_all, gemm)  # (T, sum r)
        zs = z_all.split([a.shape[0] for a, _ in groups], dim=1)
        outs, w_index = [], 0
        for z, (_, bs) in zip(zs, groups):
            for b in bs:
                base = kernel(full_x, weights[w_index], b_t=True, out_dtype=F32)
                low = _low_rank_out(z, b)
                outs.append(par.scaled_add_cast(base, low, scale, x.dtype))
                w_index += 1
        ctx.save_for_backward(x, full_x if gather else x, *tensors, z_all)
        ctx.meta = (collective, tp, rank, gather, cp_shard, cp_group, scale, layout)
        ctx.kernel, ctx.gemm = kernel, gemm
        return tuple(outs)

    @staticmethod
    def backward(ctx, *grads):
        collective, tp, rank, gather, cp_shard, cp_group, scale, layout = ctx.meta
        saved = ctx.saved_tensors
        x, full_x, z_all = saved[0], saved[1], saved[-1]
        n_w = layout[0]
        weights = saved[2 : 2 + n_w]
        groups = _groups(saved[2 + n_w : -1], layout)
        # what autograd asks for (inputs: x, 10 non-tensors, the weights, then per group A, Bs)
        need = ctx.needs_input_grad
        need_w = need[11 : 11 + n_w]
        need_lora = need[11 + n_w :]
        grads = [t.contiguous() for t in grads]
        local = par.UNITS // tp

        # base dX: the h3-parallel-v2 units (output block j of every weight, in order)
        base_partial = par.column_dx_partial(grads, weights, local, ctx.kernel)

        # dz per A: the same units over the weights that A serves, then one all-reduce for all
        dz_parts, w_index = [], 0
        for _, bs in groups:
            served = grads[w_index : w_index + len(bs)]
            dz_parts.append(_column_low_rank_grad(served, bs, local, ctx.gemm))
            w_index += len(bs)
        dz_all = torch.cat(dz_parts, dim=1)
        if tp > 1:
            base_partial = (
                collective.reduce_scatter(base_partial)
                if gather
                else par.all_reduce(collective, base_partial)
            )
            dz_all = collective.all_reduce(dz_all)
        dz_all = dz_all * scale
        widths = [a.shape[0] for a, _ in groups]
        dzs = dz_all.split(widths, dim=1)

        # dX = base + sum over A of dz A (in group order), one rounding
        low = None
        for dz, (a, _) in zip(dzs, groups):
            term = g.gemm_f32(dz.contiguous(), a.float())  # A is small: a copy beats widening
            low = term if low is None else low + term
        if gather:
            low = _rows_of(low, tp, rank)
        dx = par.scaled_add_cast(base_partial, low, 1.0, x.dtype)

        # token sums over every CP rank's rows, each row tensor gathered once: the BF16 grads
        # (for dW and dB), x (for dW and dA), z and dz of all groups in one tensor each
        need_a = [need_lora[i] for i in _a_slots(layout)]
        need_b = [need_lora[i] for i in _b_slots(layout)]
        rows_x = par._cp_rows(full_x, cp_shard, cp_group) if any(need_w) or any(need_a) else None
        rows_g = [
            par._cp_rows(grad, cp_shard, cp_group) if nw or nb else None
            for grad, nw, nb in zip(grads, need_w, need_b)
        ]
        dws = [ctx.kernel(rg, rows_x, a_t=True) if nw else None for rg, nw in zip(rows_g, need_w)]
        rows_z = das = None
        if any(need_a):
            # dA of every A in one GEMM (dz_all^T x): each element sums the tokens in ascending
            # order as one call per A does; x's rows widened once (faster than in the kernel)
            rows_dz_all = par._cp_rows(dz_all, cp_shard, cp_group)
            da_all = _lora_da(rows_dz_all, rows_x.float())  # (sum r, K)
            das = da_all.split(widths, dim=0)
        if any(need_b):
            rows_z = par._cp_rows(z_all, cp_shard, cp_group).split(widths, dim=1)
        lora_grads, w_index = [], 0
        for i, (a, bs) in enumerate(groups):
            lora_grads.append(das[i].to(a.dtype) if need_a[i] else None)  # dA (r, K)
            for b in bs:
                lora_grads.append(
                    (g.gemm_f32(rows_g[w_index], rows_z[i], a_t=True) * scale).to(b.dtype)
                    if need_b[w_index]
                    else None
                )
                w_index += 1
        return (dx, *(None,) * 10, *dws, *lora_grads)


def _groups(flat: Sequence, layout: tuple) -> list:
    """``[(A, (B, ...)), ...]`` from the flat ``A, B..., A, B...`` tensors of ``layout``."""

    groups, i = [], 0
    for count in layout[1:]:
        groups.append((flat[i], tuple(flat[i + 1 : i + 1 + count])))
        i += 1 + count
    return groups


def _a_slots(layout: tuple) -> list[int]:
    """Positions of the ``A`` tensors in the flat LoRA tensors of ``layout``."""

    slots, i = [], 0
    for count in layout[1:]:
        slots.append(i)
        i += 1 + count
    return slots


def _b_slots(layout: tuple) -> list[int]:
    """Positions of the ``B`` tensors (in weight order) in the flat LoRA tensors."""

    return [a + 1 + k for a, count in zip(_a_slots(layout), layout[1:]) for k in range(count)]


def column_parallel_lora_linear(
    x: torch.Tensor,
    weights: Sequence[torch.Tensor],
    groups: Sequence[tuple[torch.Tensor, Sequence[torch.Tensor]]],
    scale: float,
    collective=None,
    tp: int = 1,
    rank: int = 0,
    gather: bool = False,
    cp_shard=None,
    cp_group=None,
    kernel: str = "projection",
    gemm: str = "ieee",
):
    """``column_parallel_linear`` with LoRA: ``groups`` = ``[(A, [B shard per weight]), ...]``.

    ``kernel`` picks the base GEMM as in ``parallel.column_parallel_linear`` (``"fixed"`` for
    gate/up); ``gemm`` the LoRA products' program (``"ieee"`` or ``"fast"``, module doc).

    The ``B`` shards of all groups, in order, line up with ``weights``; an ``A`` serves the
    weights of its group (Q, K and V one each; the hidden and gate halves of the FFN-in share
    one). Returns one output per weight.
    """

    if tp > 1 and collective is None:
        raise ValueError("tp > 1 needs a collective")
    n_b = sum(len(bs) for _, bs in groups)
    if n_b != len(weights):
        raise ValueError(f"{len(weights)} weights but {n_b} B shards")
    for w, b in zip(weights, (b for _, bs in groups for b in bs)):
        if b.shape[0] != w.shape[0]:
            raise ValueError(f"B shard rows {b.shape[0]} differ from the weight's {w.shape[0]}")
    par.check_column_widths(weights, tp)
    check_gemm(gemm)
    gather = gather and tp > 1  # one rank holds every row already
    layout = (len(weights),) + tuple(len(bs) for _, bs in groups)
    flat = [t for a, bs in groups for t in (a, *bs)]
    return _ColumnParallelLoRA.apply(
        x.contiguous(),
        collective,
        tp,
        rank,
        gather,
        cp_shard,
        cp_group,
        scale,
        layout,
        par.kernel_of(kernel),
        gemm,
        *weights,
        *flat,
    )


# --- Row-parallel -----------------------------------------------------------------------------


class _RowParallelLoRA(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, a, b, collective, tp, rank, scatter, cp_shard, cp_group, scale, gemm):
        base = par._units_partial(x, w, tp)  # the rows' kernel (O / down)
        z = _units_low_rank_in(x, a, tp, gemm)
        if tp > 1:
            base = collective.reduce_scatter(base) if scatter else par.all_reduce(collective, base)
            z = collective.all_reduce(z)
        z_rows = _rows_of(z, tp, rank) if scatter else z
        y = par.scaled_add_cast(base, _low_rank_out(z_rows, b), scale, x.dtype)
        ctx.save_for_backward(x, w, a, b, z)
        ctx.meta = (collective, tp, scatter, cp_shard, cp_group, scale, gemm)
        return y

    @staticmethod
    def backward(ctx, grad):
        x, w, a, b, z = ctx.saved_tensors
        collective, tp, scatter, cp_shard, cp_group, scale, gemm = ctx.meta
        need_x, need_w, need_a, need_b = ctx.needs_input_grad[:4]
        if scatter:
            grad = collective.all_gather(grad.contiguous())
        grad = grad.contiguous()
        dz = _low_rank_grad(grad, b, gemm) * scale  # (T, r): reduction over N, not sharded
        dx = (
            par.scaled_add_cast(
                bg.gemm(grad, w, out_dtype=F32), g.gemm_f32(dz, a.float()), 1.0, x.dtype
            )
            if need_x
            else None
        )
        # token sums over every CP rank's rows; the BF16 grad rows serve dW and dB
        rows_g = par._cp_rows(grad, cp_shard, cp_group) if need_w or need_b else None
        rows_x = par._cp_rows(x, cp_shard, cp_group) if need_w or need_a else None
        dw = bg.gemm(rows_g, rows_x, a_t=True) if need_w else None
        da = (
            _lora_da(par._cp_rows(dz, cp_shard, cp_group), rows_x.float()).to(a.dtype)
            if need_a
            else None
        )
        db = (
            (g.gemm_f32(rows_g, par._cp_rows(z, cp_shard, cp_group), a_t=True) * scale).to(b.dtype)
            if need_b
            else None
        )
        return dx, dw, da, db, *(None,) * 8


def row_parallel_lora_linear(
    x: torch.Tensor,
    w_shard: torch.Tensor,
    a_shard: torch.Tensor,
    b: torch.Tensor,
    scale: float,
    collective=None,
    tp: int = 1,
    rank: int = 0,
    scatter: bool = False,
    cp_shard=None,
    cp_group=None,
    gemm: str = "ieee",
):
    """``row_parallel_linear`` with LoRA: ``a_shard (r, K/tp)`` cut like ``w_shard``; ``b (N, r)``
    held whole; ``gemm`` as in ``column_parallel_lora_linear``."""

    if x.dim() != 2 or x.shape[1] != w_shard.shape[1] or a_shard.shape[1] != w_shard.shape[1]:
        raise ValueError("row_parallel_lora_linear needs x, w_shard and a_shard with K/tp columns")
    if b.shape[0] != w_shard.shape[0] or b.shape[1] != a_shard.shape[0]:
        raise ValueError("B must be (N, r) for w_shard (N, K/tp) and a_shard (r, K/tp)")
    if tp > 1 and collective is None:
        raise ValueError("tp > 1 needs a collective")
    check_gemm(gemm)
    scatter = scatter and tp > 1  # one rank holds every row already
    return _RowParallelLoRA.apply(
        x.contiguous(),
        w_shard,
        a_shard,
        b,
        collective,
        tp,
        rank,
        scatter,
        cp_shard,
        cp_group,
        scale,
        gemm,
    )


# --- Sharding, counting and the rollout layout ------------------------------------------------

# The six LoRA targets of an H3 block and how each is cut ("col": B by rows, A whole; "row": A by
# columns, B whole). ``ff.net.0.proj`` is one LoRA over the fused [hidden, gate] weight.
TARGETS = {
    "attn.to_q": "col",
    "attn.to_k": "col",
    "attn.to_v": "col",
    "attn.to_out.0": "row",
    "ff.net.0.proj": "col",
    "ff.net.2": "row",
}


def shard_lora(target: str, a: torch.Tensor, b: torch.Tensor, tp: int, rank: int) -> dict:
    """This TP rank's LoRA tensors for ``target``: the cut of ``h3-parallel-lora-v2``.

    ``ff.net.0.proj`` returns its ``B`` as two shards, ``B.hidden`` and ``B.gate``, cut like the
    base's ``ff.hidden`` / ``ff.gate``.
    """

    kind = TARGETS[target]
    if kind == "row":
        return {"A": par.shard_cols(a, tp, rank), "B": b.contiguous()}
    if target == "ff.net.0.proj":
        half = b.shape[0] // 2
        return {
            "A": a.contiguous(),
            "B.hidden": par.shard_rows(b[:half], tp, rank),
            "B.gate": par.shard_rows(b[half:], tp, rank),
        }
    return {"A": a.contiguous(), "B": par.shard_rows(b, tp, rank)}


def lora_counted(target: str, part: str, tp_rank: int, cp_rank: int) -> bool:
    """Whether this rank counts LoRA tensor ``part`` ("A" / "B...") of ``target`` in a norm.

    TP-replicated tensors (A of a column-parallel target, B of a row-parallel one) count on TP
    rank 0, and every CP rank holds the same gradient, so only CP rank 0 counts.
    """

    if cp_rank != 0:
        return False
    replicated = (TARGETS[target] == "col") == (part == "A")
    return tp_rank == 0 if replicated else True


def to_rollout_layout(lora: dict[str, dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    """The vLLM-Omni names and layout of one block's full (unsharded) LoRA, as upstream
    ``map_lora_tensors(strict=True)`` maps them: data movement only.

    ``qkv_proj`` keeps one A and one B per slice (q, k, v); ``fc1`` gets the A twice and the
    B rows reordered from ``[up, gate]`` to ``[gate, up]`` and split into ``fc1_0`` (gate) and
    ``fc1_1`` (up); ``out_proj`` and ``fc2`` are renames.
    """

    out = {}
    for name, slot in (("attn.to_q", "q"), ("attn.to_k", "k"), ("attn.to_v", "v")):
        out[f"attn.qkv_proj.{slot}.lora_A"] = lora[name]["A"]
        out[f"attn.qkv_proj.{slot}.lora_B"] = lora[name]["B"]
    out["attn.out_proj.lora_A"] = lora["attn.to_out.0"]["A"]
    out["attn.out_proj.lora_B"] = lora["attn.to_out.0"]["B"]
    a, b = lora["ff.net.0.proj"]["A"], lora["ff.net.0.proj"]["B"]
    half = b.shape[0] // 2  # Diffusers' fused weight is [hidden(up), gate]
    out["mlp.fc1_0.lora_A"], out["mlp.fc1_0.lora_B"] = a, b[half:]  # gate
    out["mlp.fc1_1.lora_A"], out["mlp.fc1_1.lora_B"] = a, b[:half]  # up
    out["mlp.fc2.lora_A"] = lora["ff.net.2"]["A"]
    out["mlp.fc2.lora_B"] = lora["ff.net.2"]["B"]
    return out
