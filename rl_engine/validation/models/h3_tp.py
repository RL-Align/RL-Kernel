# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""One H3 block under tensor / sequence / context parallelism (RFC #420 WS2 closeouts).

``run_tp_block`` is the block graph with the attention and FFN projections replaced by the
``h3-parallel-v2`` operators: column-parallel Q/K/V and gate/up, per-head norm, rotary and
attention on the rank's heads, Ulysses head<->sequence all-to-all across the CP group,
row-parallel O and down with the deterministic collective, optional sequence parallelism
(rows of the residual stream sharded across the TP group). With ``tp=cp=1`` it is the
canonical single-GPU block every other layout must equal bitwise.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import torch
import torch.distributed as dist

from rl_engine.backends.cuda.model_specific.minimax_h3 import parallel as par
from rl_engine.backends.cuda.model_specific.minimax_h3 import parallel_lora as pl
from rl_engine.validation.models import h3_block as hb

HIDDEN, HEAD_DIM = hb.HIDDEN, hb.HEAD_DIM


@dataclass
class Grid:
    tp: int
    cp: int
    tp_rank: int
    cp_rank: int
    tp_collective: Any = None
    cp_group: Any = None
    # "interim": the block's DeterministicAttentionOp (Ulysses only; its dK/dV is one GEMM, not a
    # chain a ring could continue). "h3_full": the H3 full-attention kernels (#553), which both
    # Ulysses and the ring (``cp_mode="ring"``, any CP size) reproduce bitwise. "fa4":
    # FlashAttention 4 with its deterministic backward (``fa4_attention``; Ulysses only, fast).
    attention: str = "interim"
    cp_mode: str = "ulysses"
    # The ranks of this grid when it is not the whole world (one pipeline stage; ``None``: the
    # world, or a single GPU), and the global rank of its first member.
    group: Any = None
    first_rank: int = 0
    # The LoRA products' program (``parallel_lora``): "ieee" (``h3-parallel-lora-v2``) or "fast"
    # (``h3-parallel-lora-fast-v1``: BF16-valued products on the base GEMM's tensor-core program).
    lora_gemm: str = "ieee"

    @property
    def rank(self) -> int:
        """This rank's position in the grid: ``cp_rank * tp + tp_rank``."""

        return self.cp_rank * self.tp + self.tp_rank

    def seq_shard(self, length: int) -> par.SeqShard:
        return par.SeqShard(length, self.cp, self.cp_rank)


ATTENTIONS = ("interim", "h3_full", "fa4")


def check_ulysses_heads(tp: int, cp: int, *, attention: str, cp_mode: str) -> None:
    """Refuse, before any group exists, a Ulysses split the H3 attention kernels cannot run.

    Ulysses gives each rank ``56 / tp / cp`` heads. The H3 kernels take the head counts of a TP
    rank (``ring_attention.LEGAL_HEADS``), so e.g. CP7 (8 heads) is refused here instead of
    inside the first block; the ring keeps all local heads and covers those CP sizes.
    """

    if cp == 1 or cp_mode != "ulysses":
        return
    local = par.HEADS // tp
    if attention in ("h3_full", "fa4"):
        from rl_engine.backends.cuda.model_specific.minimax_h3.ring_attention import LEGAL_HEADS

        if local % cp or local // cp not in LEGAL_HEADS:
            raise ValueError(
                f"Ulysses splits {local} heads over cp={cp}, the H3 attention kernels take "
                f"{LEGAL_HEADS} heads: use cp_mode='ring'"
            )
    elif local % cp:
        raise ValueError(f"Ulysses cannot split {local} heads over cp={cp}")


def make_grid(
    tp: int,
    cp: int,
    *,
    local_size: int | None = None,
    attention: str = "interim",
    cp_mode: str = "ulysses",
    pp: int = 1,
    max_size_bytes: int = 256 << 20,
    lora_gemm: str = "ieee",
) -> Grid:
    """Rank ``r`` is ``(cp_rank, tp_rank) = divmod(r, tp)``; TP groups are consecutive ranks.

    With ``pp > 1`` the world is ``pp`` such grids of ``tp * cp`` consecutive ranks each (one per
    pipeline stage, ``h3_pipeline``), and the rank's own one is returned. Every rank creates the
    groups of every grid, in one order.

    ``local_size`` (ranks per node) selects the cross-node collective when the TP group spans
    nodes; ``None`` means the TP group is on one node (CUDA IPC fixed tree).
    ``max_size_bytes`` is the TP collective's largest reduction (the row-parallel partial of the
    rows a TP group holds); it sizes the staging buffer, not the reduction order.
    """

    from rl_engine.distributed.algorithms.collectives import DeterministicCollective
    from rl_engine.distributed.algorithms.hierarchical import HierarchicalCollective

    if attention not in ATTENTIONS or cp_mode not in ("ulysses", "ring"):
        raise ValueError(f"unknown attention {attention!r} or cp_mode {cp_mode!r}")
    if cp_mode == "ring" and attention != "h3_full":
        raise ValueError(
            "the ring continues the H3 kernels' dK/dV chain: use attention='h3_full' "
            "(attention='fa4' runs with cp_mode='ulysses')"
        )
    check_ulysses_heads(tp, cp, attention=attention, cp_mode=cp_mode)
    pl.check_gemm(lora_gemm)
    world, rank = dist.get_world_size(), dist.get_rank()
    size = tp * cp
    if pp < 1 or world != size * pp:
        raise ValueError(f"world {world} != tp {tp} x cp {cp}" + (f" x pp {pp}" if pp != 1 else ""))
    stage, in_stage = divmod(rank, size)
    cp_rank, tp_rank = divmod(in_stage, tp)
    bases = range(0, world, size)
    tp_ranks = [list(range(b + c * tp, b + (c + 1) * tp)) for b in bases for c in range(cp)]
    tp_groups = [dist.new_group(ranks) for ranks in tp_ranks]
    cp_groups = [dist.new_group(list(range(b + t, b + size, tp))) for b in bases for t in range(tp)]
    grids = [dist.new_group(list(range(b, b + size))) for b in bases] if pp > 1 else [None]
    collective: DeterministicCollective | HierarchicalCollective | None = None
    if tp > 1:
        mine = tp_groups[stage * cp + cp_rank]
        if local_size is not None and local_size < tp:
            collective = HierarchicalCollective(
                local_size,
                mine,
                torch.cuda.current_device(),
                max_size_bytes=max_size_bytes,
                group_ranks=tp_ranks,  # every rank creates all TP groups' subgroups (CP > 1)
            )
        else:
            collective = DeterministicCollective(
                mine, torch.cuda.current_device(), max_size_bytes=max_size_bytes
            )
    return Grid(
        tp,
        cp,
        tp_rank,
        cp_rank,
        collective,
        cp_groups[stage * tp + tp_rank] if cp > 1 else None,
        attention,
        cp_mode,
        grids[stage],
        stage * size,
        lora_gemm=lora_gemm,
    )


def _attention_fn(ops):
    def attend(q, k, v):  # (B, S, H', D) -> (B, S, H', D)
        q, k, v = (t.transpose(1, 2).contiguous() for t in (q, k, v))
        return ops.attention(q, k, v, causal=False).transpose(1, 2).contiguous()

    return attend


def run_tp_block(
    weights: dict[str, torch.Tensor],
    hidden: torch.Tensor,
    temb: torch.Tensor,
    index: torch.Tensor,
    rope: tuple[torch.Tensor, torch.Tensor],
    ops: hb.CandidateOps,
    grid: Grid,
    *,
    sp: bool = False,
    seq_len: int | None = None,
    leaves: dict[str, torch.Tensor] | None = None,
    lora: dict[str, dict[str, torch.Tensor]] | None = None,
    lora_scale: float = 2.0,
) -> torch.Tensor:
    """Block 0 for this rank. ``hidden/index/rope`` are the full packed sequence on every rank.

    The rank slices its CP rows (``cp_metadata_coshard``: hidden, AdaLN row index and both
    rotary tables with the same ``SeqShard``) and, with ``sp``, its TP row share of those.
    Returns this rank's rows of the block output (CP rows, or the SP share of them). With
    ``leaves`` the weight shards are tracked and stored there by name so the caller can read
    their gradients.
    """

    if hidden.shape[0] != 1:
        raise ValueError("the parallel block takes one packed sequence (batch 1)")
    tp = grid.tp
    seq = seq_len or hidden.shape[1]
    shard = grid.seq_shard(seq)
    par.require_rows_on_every_rank(shard)  # every rank refuses alike, before any collective
    h = par.coshard(shard, hidden, dim=1)[0]
    idx = par.coshard(shard, index, dim=0)[0]
    cos, sin = par.coshard(shard, rope[0], rope[1], dim=0)
    rows = h.shape[1]
    if sp:
        if rows % tp:
            raise ValueError(f"sequence parallelism needs {rows} local rows divisible by tp={tp}")
        share = rows // tp
        lo, hi = grid.tp_rank * share, (grid.tp_rank + 1) * share
        h_res, idx_res = h[:, lo:hi].contiguous(), idx[lo:hi].contiguous()
    else:
        h_res, idx_res = h, idx
    return run_tp_block_rows(
        weights,
        h_res,
        idx_res,
        cos,
        sin,
        temb,
        ops,
        grid,
        sp=sp,
        shard=shard,
        leaves=leaves,
        lora=lora,
        lora_scale=lora_scale,
    )


def shard_leaf(
    name: str, tensor: torch.Tensor, leaves: dict[str, torch.Tensor] | None
) -> torch.Tensor:
    """A detached view (or contiguous copy) of ``tensor``; a gradient leaf in ``leaves`` if set.

    A contiguous shard (all of the weight for tp=1, a row slice otherwise) stays a view of it: a
    leaf is only read, and a copy per block would keep the weights twice over for as long as
    autograd holds the leaf (all 50 blocks of a checkpointed forward). A tensor that is not
    contiguous is copied.
    """

    tensor = tensor.detach().contiguous()
    if leaves is not None:
        tensor.requires_grad_(True)
        leaves[name] = tensor
    return tensor


ADALN_WEIGHT, ADALN_BIAS = "adaln_proj.linear.weight", "adaln_proj.linear.bias"


def adaln_table(
    temb: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor, ops: hb.CandidateOps, grid: Grid
) -> tuple[torch.Tensor, ...]:
    """The block's six AdaLN tensors from ``temb`` and this rank's rows of the projection.

    ``tp=1``: ``weight`` / ``bias`` are the whole projection and ``ops.projection`` (the WS1
    ``adaln_projection_3mod`` row) computes the table. ``tp>1``: they are this rank's rows
    (``tp_adaln_projection.shard_adaln_projection``) and ``tp_adaln_3mod`` computes its columns
    with the same kernel and all-gathers them in rank order over ``grid.tp_collective``, so every
    rank holds the WS1 bytes (and, for a ``temb`` that requires a gradient, the WS1 ``d_temb``:
    its backward folds the rank-ordered chunk partials in WS1's order). Its backward expects the
    same table gradient on every TP rank, which holds without sequence parallelism; under SP or
    CP a rank's ``d_temb`` is partial with either binding, which is why the full-model tool
    refuses ``--train-time-embedder`` there.

    The projection is frozen on the grid (it is not a gradient leaf): a ``tp>1`` call that would
    build its weight gradient is refused instead of dropping it.
    """

    if grid.tp == 1:
        return ops.projection(temb, weight, bias)
    if torch.is_grad_enabled() and (weight.requires_grad or bias.requires_grad):
        raise ValueError(
            "the grid's AdaLN projection is frozen; its tp>1 binding (tp_adaln_3mod) computes no "
            "weight gradient on the grid: freeze adaln_proj.linear"
        )
    from rl_engine.backends.cuda.model_specific.minimax_h3.tp_adaln_projection import (
        H3TPAdaLNProjectionCudaOp,
    )

    op = H3TPAdaLNProjectionCudaOp(grid.tp_collective, weight.shape[0] * grid.tp)
    return op(temb, weight, bias)


def block_adaln_table(
    weights: dict[str, torch.Tensor],
    temb: torch.Tensor,
    ops: hb.CandidateOps,
    grid: Grid,
    shards: dict[str, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, ...]:
    """One block's AdaLN table (:func:`adaln_table`) from its weights, or from its stored shards.

    What :func:`run_tp_block_rows` computes when the caller hands it no ``table``.
    """

    if shards is not None and ADALN_WEIGHT in shards:
        adaln = shards[ADALN_WEIGHT], shards[ADALN_BIAS]
    elif grid.tp > 1:
        from rl_engine.backends.cuda.model_specific.minimax_h3.tp_adaln_projection import (
            shard_adaln_projection,
        )

        adaln = shard_adaln_projection(
            weights[f"{hb.BLOCK}.{ADALN_WEIGHT}"],
            weights[f"{hb.BLOCK}.{ADALN_BIAS}"],
            grid.tp,
            grid.tp_rank,
        )
    else:
        adaln = weights[f"{hb.BLOCK}.{ADALN_WEIGHT}"], weights[f"{hb.BLOCK}.{ADALN_BIAS}"]
    return adaln_table(temb, *adaln, ops, grid)


def run_tp_block_rows(
    weights: dict[str, torch.Tensor],
    h_res: torch.Tensor,
    idx_res: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    temb: torch.Tensor,
    ops: hb.CandidateOps,
    grid: Grid,
    *,
    sp: bool,
    shard: par.SeqShard,
    leaves: dict[str, torch.Tensor] | None = None,
    shards: dict[str, torch.Tensor] | None = None,
    lora: dict[str, dict[str, torch.Tensor]] | None = None,
    lora_scale: float = 2.0,
    trainable: Callable[[str], bool] | None = None,
    table: tuple[torch.Tensor, ...] | None = None,
    index_checked: Callable[[int], bool] | None = None,
    batch: int = 1,
) -> torch.Tensor:
    """The block body for rows this rank already holds (what a chained model hands each block).

    ``batch``: the rows are ``batch`` requests of one layout, concatenated request by request
    (``ParallelImageTransformer.forward_batch``). Every op but attention is per row and sees
    them as one longer sequence; attention runs on ``(batch, rows / batch, H, D)``, so requests
    do not attend to each other. A request's output rows are the bytes of its own call. Needs
    ``cp == 1`` and no ``sp`` (``idx_res`` / ``cos`` / ``sin`` repeat per request).

    ``h_res`` / ``idx_res`` are this rank's residual rows (its CP rows, or its TP share of them
    with ``sp``), ``cos`` / ``sin`` the rotary tables of its CP rows. Returns the residual rows.

    ``shards`` holds this rank's shards of the sharded projections, keyed like
    ``h3_parallel_model.SHARDED_WEIGHTS`` (a weight-sharded model loads only those), and of the
    AdaLN projection (``adaln_proj.linear.weight`` / ``.bias``, see :func:`adaln_table`); without
    it each shard is cut from the full weight in ``weights``. The two give the same bytes.

    ``lora`` holds this rank's LoRA shards of the six targets (``h3_lora.shard_block_lora``);
    the projections then run ``h3-parallel-lora-v2`` with ``lora_scale``, and the shards are
    gradient leaves ``lora.<target>.<part>`` next to the weight shards.

    ``trainable(name)`` (a trainer's): only those shards become gradient leaves; the others stay
    constants, so their gradients (a frozen base's ``dW``) are not computed at all. ``None``: all.

    ``table`` is this block's AdaLN table when the caller already holds it for this ``temb``
    (:func:`block_adaln_table`; a constant, it carries no gradient): the block then reads it
    instead of computing it. ``None``: the block computes it.

    ``index_checked(table_rows)`` (a chained model's): whether the caller has range-checked the
    AdaLN index against a table of ``table_rows`` rows. The two norms and the two gates then skip
    their own check, which is a host sync each; the kernels still stop on a row outside the table.
    """

    par.require_rows_on_every_rank(shard)  # the chained model enters here, not through run_tp_block
    tp, w = grid.tp, (lambda name: weights[f"{hb.BLOCK}.{name}"])
    rows = shard.sizes[grid.cp_rank]
    coll = grid.tp_collective
    if batch != 1 and (grid.cp != 1 or sp or rows % batch):
        raise ValueError(f"batch={batch} needs cp=1, no sp and rows ({rows}) divisible by it")

    def leaf(name, tensor):
        """This block's weight shard ``name`` (see ``shard_leaf``)."""
        return shard_leaf(name, tensor, leaves if trainable is None or trainable(name) else None)

    def sharded(name, cut):
        """Shard ``name``: the stored one when the model holds shards, else ``cut()``."""
        return leaf(name, shards[name] if shards is not None else cut())

    if table is None:
        table = block_adaln_table(weights, temb, ops, grid, shards)
    check_range = index_checked is None or not index_checked(table[0].shape[0])

    cp_shard = shard if grid.cp > 1 else None  # dW sweeps every CP rank's rows
    cp_args = dict(cp_shard=cp_shard, cp_group=grid.cp_group)

    def lo(target, part):
        """This rank's LoRA tensor ``part`` of ``target`` as a gradient leaf."""
        assert lora is not None
        return leaf(f"lora.{target}.{part}", lora[target][part])

    def proj_in(x, name_weights, gather, groups=None, kernel="projection"):
        """Q/K/V on ``h3-projection-gemm-v1``; gate/up on its row's kernel (``fixed_fp32_gemm``)."""
        flat = x.reshape(-1, HIDDEN)
        if groups is None:
            return par.column_parallel_linear(
                flat, name_weights, coll, tp, gather=gather, kernel=kernel, **cp_args
            )
        return pl.column_parallel_lora_linear(
            flat,
            name_weights,
            groups,
            lora_scale,
            coll,
            tp,
            grid.tp_rank,
            gather,
            kernel=kernel,
            gemm=grid.lora_gemm,
            **cp_args,
        )

    def proj_out(x, w_shard, target):
        if lora is None:
            return par.row_parallel_linear(x, w_shard, coll, tp, scatter=sp, **cp_args)
        return pl.row_parallel_lora_linear(
            x,
            w_shard,
            lo(target, "A"),
            lo(target, "B"),
            lora_scale,
            coll,
            tp,
            grid.tp_rank,
            sp,
            gemm=grid.lora_gemm,
            **cp_args,
        )

    x = ops.norm.forward_modulated(
        h_res, w("norm1.weight"), table[0], table[1], idx_res, check_range=check_range
    )
    q, k, v = proj_in(
        x,
        [
            sharded(
                f"attn.to_{n}.weight",
                lambda n=n: par.shard_rows(w(f"attn.to_{n}.weight"), tp, grid.tp_rank),
            )
            for n in "qkv"
        ],
        sp,
        (
            None
            if lora is None
            else [(lo(f"attn.to_{n}", "A"), [lo(f"attn.to_{n}", "B")]) for n in "qkv"]
        ),
    )
    local_heads = par.HEADS // tp

    def heads(t):
        return t.view(1, rows, local_heads, HEAD_DIM)

    q = ops.qk_norm(heads(q), w("attn.norm_q.weight"))
    k = ops.qk_norm(heads(k), w("attn.norm_k.weight"))
    # the ``h3_mm_rope_3axis_partial`` row (#656), the one the one-block replay binds; forward
    # bytes equal the Diffusers rotation, the input gradient is rounded once from FP32
    q, k = ops.rope(q, cos, sin), ops.rope(k, cos, sin)
    v = heads(v)
    if batch != 1:
        q, k, v = (t.view(batch, rows // batch, local_heads, HEAD_DIM) for t in (q, k, v))
    if grid.attention == "fa4":
        from rl_engine.backends.cuda.model_specific.minimax_h3 import fa4_attention as fa4

        if grid.cp > 1 and grid.cp_mode != "ulysses":
            raise ValueError("attention='fa4' runs with cp_mode='ulysses'")
        attn = par.ulysses_attention(q, k, v, fa4.attention, shard, grid.cp_group)
    elif grid.attention == "h3_full":
        from rl_engine.backends.cuda.model_specific.minimax_h3 import ring_attention as ring

        if grid.cp_mode == "ring":
            attn = ring.ring_attention(q, k, v, shard, grid.cp_group)
        else:
            attn = par.ulysses_attention(q, k, v, ring.local_attention, shard, grid.cp_group)
    else:
        attn = par.ulysses_attention(q, k, v, _attention_fn(ops), shard, grid.cp_group)
    o = proj_out(
        attn.reshape(rows, local_heads * HEAD_DIM),
        sharded(
            "attn.to_out.0.weight",
            lambda: par.shard_cols(w("attn.to_out.0.weight"), tp, grid.tp_rank),
        ),
        "attn.to_out.0",
    )
    h1 = ops.gate(h_res, o.view(1, -1, HIDDEN), table[2], idx_res, check_range=check_range)
    x2 = ops.norm.forward_modulated(
        h1, w("norm2.weight"), table[3], table[4], idx_res, check_range=check_range
    )
    fused = w("ff.net.0.proj.weight")
    half = fused.shape[0] // 2
    hid, gate = proj_in(
        x2,
        [
            sharded("ff.hidden", lambda: par.shard_rows(fused[:half], tp, grid.tp_rank)),
            sharded("ff.gate", lambda: par.shard_rows(fused[half:], tp, grid.tp_rank)),
        ],
        sp,
        (
            None
            if lora is None
            else [
                (
                    lo("ff.net.0.proj", "A"),
                    [lo("ff.net.0.proj", "B.hidden"), lo("ff.net.0.proj", "B.gate")],
                )
            ]
        ),
        kernel="fixed",
    )
    act = ops.swiglu(gate.contiguous(), hid.contiguous())
    down = proj_out(
        act,
        sharded("ff.net.2.weight", lambda: par.shard_cols(w("ff.net.2.weight"), tp, grid.tp_rank)),
        "ff.net.2",
    )
    return ops.gate(h1, down.view(1, -1, HIDDEN), table[5], idx_res, check_range=check_range)


def block_target(
    collective,
    dummy,
    *,
    tp: int,
    cp: int,
    sp: bool = False,
    seq_len: int = 0,
    backward: bool = False,
    local_size: int = -1,
    layout: str = "tiny",
    seed: int = 0,
    attention: str = "interim",
    cp_mode: str = "ulysses",
    lora_rank: int = 0,
    lora_seed: int = 0,
    lora_b_zero: bool = False,
    lora_gemm: str = "ieee",
    temb_grad: bool = False,
):
    """``run_world`` target: this rank's rows of the parallel block (and gradients) for one case."""

    del collective  # the grid builds its own TP/CP groups
    from rl_engine.validation.models.h3_weights import load_h3_block_weights

    grid = make_grid(
        tp,
        cp,
        local_size=local_size if local_size > 0 else None,
        attention=attention,
        cp_mode=cp_mode,
        lora_gemm=lora_gemm,
    )
    return block_case(
        load_h3_block_weights("cuda"),
        grid,
        sp=sp,
        seq_len=seq_len,
        backward=backward,
        layout=layout,
        seed=seed,
        lora_rank=lora_rank,
        lora_seed=lora_seed,
        lora_b_zero=lora_b_zero,
        temb_grad=temb_grad,
    )


def block_case(
    weights,
    grid: Grid,
    *,
    sp=False,
    seq_len=0,
    backward=False,
    layout="tiny",
    seed=0,
    lora_rank: int = 0,
    lora_seed: int = 0,
    lora_b_zero: bool = False,
    temb_grad: bool = False,
):
    """Run block 0 on ``grid``; the global rows this rank returns are in ``rows``.

    ``lora_rank > 0`` puts a seeded LoRA on the six targets (``h3_lora.make_block_lora``,
    scale ``2``), cut for this rank; its gradients are returned as ``dw.lora.<target>.<part>``.
    ``temb_grad`` (with ``backward``) also returns ``temb``'s gradient as ``dtemb`` (a trained
    time embedder's input; whole on every rank without SP / CP).
    """

    lora = None
    if lora_rank:
        from rl_engine.validation.models import h3_lora

        full = h3_lora.make_block_lora(
            0, rank=lora_rank, seed=lora_seed, b_zero=lora_b_zero, device="cuda"
        )
        lora = h3_lora.shard_block_lora(full, grid.tp, grid.tp_rank)

    ctx = hb.make_block_context(weights, layout=layout, seed=seed)
    n = seq_len or ctx["seq_len"]
    hidden = ctx["hidden"][:, :n].clone().requires_grad_(backward)
    index = ctx["index"][:n]
    rope = (ctx["rope"][0][:n], ctx["rope"][1][:n])
    ops = hb.CandidateOps()
    leaves: dict[str, torch.Tensor] | None = {} if backward else None
    temb = ctx["temb"].clone().requires_grad_(backward and temb_grad)
    with torch.set_grad_enabled(backward):
        out = run_tp_block(
            weights,
            hidden,
            temb,
            index,
            rope,
            ops,
            grid,
            sp=sp,
            seq_len=n,
            leaves=leaves,
            lora=lora,
        )
    shard = grid.seq_shard(n)
    lo, hi = shard.lo, shard.hi
    if sp:
        share = (hi - lo) // grid.tp
        lo, hi = lo + grid.tp_rank * share, lo + (grid.tp_rank + 1) * share
    result = {"out": out.detach(), "rows": torch.tensor([lo, hi])}
    if backward:
        gen = torch.Generator().manual_seed(seed + 99)
        full_grad = torch.randn(1, n, HIDDEN, generator=gen).to(out.dtype).cuda()
        out.backward(full_grad[:, lo:hi])
        result["dx"] = hidden.grad[:, lo:hi].detach()
        if temb_grad:
            assert temb.grad is not None
            result["dtemb"] = temb.grad.detach()
        assert leaves is not None
        for name, tensor in leaves.items():
            result["dw." + name] = tensor.grad.detach()
    return result
