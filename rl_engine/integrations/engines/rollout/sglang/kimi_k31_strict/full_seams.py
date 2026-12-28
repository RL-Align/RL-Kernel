# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""ARITH ``v4`` rollout seams: the SGLang call sites ``v3`` leaves native.

Each seam computes what the trainer seam of the same group computes
(:mod:`rl_engine.integrations.orchestrators.miles.kimi_k31_megatron.strict_full`), on the
same shared math (:mod:`rl_engine.integrations.common.kimi_k31_strict_math`):

``gemm``
    ``UnquantizedLinearMethod.apply`` / ``apply_into`` / ``apply_with_addend`` (every BF16
    dense / LoRA-base projection reaches them, LoRA wrappers included) and
    ``kimi_k3_tiny_gemm`` (the KDA ``[f_a | b]`` side GEMMs): det-GEMM forward. The dense
    LoRA ``forward_with_base`` adds ``s B (A x)`` per adapter and output slice with one
    rounding (Miles' ``torch.add(alpha=s)``), in the trainer's order per row host:
    reduce-first for MLA ``o_proj`` and MLP / shared ``down_proj``, per-rank for KDA ``o_proj``.
``tp_reduce``
    ``GroupCoordinator.all_reduce`` of the TP group (layer boundary, MoE latent / shared
    reductions): NCCL all-gather + the rank-ordered fixed tree, written back in place.
``mla``
    ``KimiK3MLAAttention.forward`` of the DSA layers as one unit: non-absorbed MLA, FP8
    indexer payload, stable top-2048 over the request's keys, FP32 tree sparse attention,
    ``sigmoid(g)`` gate, ``o_proj``. Per-request latent and index-key caches live beside
    SGLang's pools (indexed by request slot and position), so a decode row reads the same
    rows the trainer's packed prefill reads.
``moe``
    ``mlp.experts.forward`` of the latent-MoE layers: the raw MXFP4 bytes (kept before the
    Marlin repack), exact LUT dequant, det-GEMM experts on this rank's intermediate shard,
    per-slot reduction (fixed tree over K slices; a plain sum under expert parallel, where one
    rank holds the whole expert), FP32 slot-order combine. Routed-expert LoRA runs inside
    (gate/up delta before SiTU; the down adapter's ``A act`` tree-reduced with the base partial,
    then ``B`` and one add), from SGLang's shared-outer buffers with the pre-scale undone
    (exact for a power-of-two ``alpha / r``; refused otherwise). The kept bytes are
    fingerprinted: a weight release that loses them fails loudly. ``_reduce_latent`` then only
    applies the latent norm (the routed sum is already complete).
``lm_head``
    ``LogitsProcessor._compute_lm_head``: det-GEMM logits of this rank's vocab shard.

The seams are eager, data-dependent code; under ``v5`` plain decode also runs in CUDA graphs
through the fixed-shape paths of :mod:`.decode_graph` (``v4`` needs ``--disable-cuda-graph``, and
prefill graphs stay off). Both need ``SGLANG_K3_AR_FUSION=0``.
"""

from __future__ import annotations

import functools
import logging
from typing import Any, Callable, Optional

import torch

from rl_engine.integrations.common import kimi_k31_strict_math as sm

from . import decode_graph
from .decode_graph import GRAPH

logger = logging.getLogger(__name__)

V4_SEAMS = ("gemm", "tp_reduce", "mla", "moe", "lm_head")
_PATCHED = "_rlk_v4_native"
#: on a partial whose sum every rank already has: ``(process group, the sum)``
_REDUCED = "_rlk_reduced"

_CTX: Any = None


def activate(ctx: Any) -> None:
    global _CTX
    _CTX = ctx


def _on(seam: str) -> bool:
    ctx = _CTX
    return ctx is not None and ctx.strict and seam in ctx.impls


# Cumulative evidence of the layout-dependent paths (readback ``v4_layout``): real and padding rows
# the MLA seam saw, (token, slot) pairs this rank's experts ran, and its expert-parallel rank.
LAYOUT = {
    "mla_rows": 0,
    "mla_padding_rows": 0,
    "expert_pairs": 0,
    "ep_rank": 0,
    "ep_size": 1,
    "row_lora_tp": 0,
    "dp_own_rows": 0,  # DP groups whose rows the MoE reductions tell apart (decode graphs)
}


def _bump(seam: str) -> None:
    ctx = _CTX
    if ctx is not None and seam in ctx.impls:
        ctx.ledger.bump(seam, ctx.path())


def _refuse_foreign_capture(seam: str) -> None:
    """Only the decode runner's capture (:class:`.decode_graph.DecodeGraph`) may record a seam."""
    if not GRAPH.active and torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
        raise RuntimeError(
            f"strict {seam}: only v5 decode runs in CUDA graphs; use --disable-cuda-graph, or "
            "--disable-prefill-cuda-graph under v5"
        )


def _patch(owner: Any, name: str, make: Callable[[Callable[..., Any]], Callable[..., Any]]) -> None:
    native = getattr(owner, name)
    if hasattr(native, _PATCHED):
        return
    new = make(native)
    setattr(new, _PATCHED, native)
    setattr(owner, name, new)


def _bf16_2d(x: torch.Tensor, w: Any) -> bool:
    return (
        isinstance(w, torch.Tensor)
        and x.is_cuda
        and x.dtype == torch.bfloat16
        and w.dtype == torch.bfloat16
        and w.dim() == 2
    )


# ------------------------------------------------------------------------------ gemm


def _row_slices(layer: Any) -> int:
    """Canonical K slices this rank holds of ``layer``'s GEMM (1 unless its K is sharded)."""
    if sm.gemm_impl() != "quack" or not hasattr(layer, "input_is_parallel"):
        return 1
    group = _row_host_group(layer)
    world = 1 if group is None else group.world_size
    return sm.row_slices(world, mlp=getattr(layer, "_rlk_mlp_row", False))


def _install_gemm() -> None:
    from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod

    def make_apply(native):
        @functools.wraps(native)
        def apply(self, layer, x, bias=None):
            w = getattr(layer, "weight", None)
            if _on("gemm") and _bf16_2d(x, w):
                _bump("gemm")
                return sm.strict_linear(x, w, bias, _row_slices(layer))
            return native(self, layer, x, bias)

        return apply

    def make_apply_into(native):
        @functools.wraps(native)
        def apply_into(self, layer, x, output, bias=None):
            w = getattr(layer, "weight", None)
            if _on("gemm") and _bf16_2d(x, w):
                _bump("gemm")
                output.copy_(sm.strict_linear(x, w, bias, _row_slices(layer)).view_as(output))
                return output
            return native(self, layer, x, output, bias)

        return apply_into

    def make_apply_with_addend(native):
        @functools.wraps(native)
        def apply_with_addend(self, layer, x, addend, bias=None):
            w = getattr(layer, "weight", None)
            if _on("gemm") and _bf16_2d(x, w):
                _bump("gemm")
                # GEMM rounded to BF16, then one BF16 add (the trainer's two steps)
                return sm.strict_linear(x, w, bias, _row_slices(layer)) + addend
            return native(self, layer, x, addend, bias)

        return apply_with_addend

    _patch(UnquantizedLinearMethod, "apply", make_apply)
    _patch(UnquantizedLinearMethod, "apply_into", make_apply_into)
    _patch(UnquantizedLinearMethod, "apply_with_addend", make_apply_with_addend)

    import sglang.kernels.ops.gemm as gemm_ops

    if hasattr(gemm_ops, "kimi_k3_tiny_gemm"):

        def make_tiny(native):
            @functools.wraps(native)
            def kimi_k3_tiny_gemm(x, w, *args, **kwargs):
                if _on("gemm") and _bf16_2d(x, w) and not args and not kwargs:
                    _bump("gemm")
                    return sm.strict_linear(x, w)
                return native(x, w, *args, **kwargs)

            return kimi_k3_tiny_gemm

        _patch(gemm_ops, "kimi_k3_tiny_gemm", make_tiny)


# ------------------------------------------------------------------------- tp_reduce


def _install_tp_reduce() -> int:
    """Patch ``all_reduce`` on every distinct TP-like coordinator (attn-TP is the TP group
    when ``attn_tp == tp``; the MoE-TP group under ``ep 1`` too)."""
    from sglang.srt.distributed import parallel_state as ps

    coords: list[Any] = []
    for getter in ("get_tp_group", "get_attn_tp_group", "get_moe_tp_group"):
        fn = getattr(ps, getter, None)
        if fn is None:
            continue
        try:
            c = fn()
        except Exception:  # not initialised in this deployment
            continue
        if c is not None and c.world_size > 1 and all(c is not o for o in coords):
            coords.append(c)
    for coord in coords:
        native = coord.all_reduce
        if hasattr(native, _PATCHED):
            continue

        def make(native, coord=coord):
            @functools.wraps(native)
            def all_reduce(input_: torch.Tensor) -> torch.Tensor:
                if _on("tp_reduce") and input_.is_cuda and input_.dtype == torch.bfloat16:
                    _refuse_foreign_capture("tp_reduce")
                    _bump("tp_reduce")
                    done = getattr(input_, _REDUCED, None)
                    if done is not None and done[0] is coord.device_group:
                        delattr(input_, _REDUCED)
                        input_.copy_(done[1])
                        return input_
                    out = sm.tp_tree_all_reduce(input_.contiguous(), coord.device_group)
                    # callers use the return value or rely on in-place: serve both
                    input_.copy_(out.view_as(input_))
                    return input_
                return native(input_)

            return all_reduce

        new = make(native)
        setattr(new, _PATCHED, native)
        coord.all_reduce = new
    return len(coords)


def _dp_rows(tp: Any, attn: Any) -> Optional[sm.DPRows]:
    """The layout of rows gathered over attention DP, or ``None`` if the TP group is one DP group or
    not made of attention-TP groups in rank order."""
    size = 1 if attn is None else attn.world_size
    if tp is None or tp.world_size == size or tp.world_size % size:
        return None
    ranks, groups = list(tp.ranks), tp.world_size // size
    group, index = divmod(tp.rank_in_group, size)
    if size > 1 and list(attn.ranks) != ranks[group * size : (group + 1) * size]:
        return None
    if size == 1:
        dp, across = None, tp.device_group
    else:
        # one more communicator: every rank makes its own, and NCCL connects it in the warm-up
        dp = attn.device_group
        across = torch.distributed.new_group(ranks[index::size], use_local_synchronization=True)
    return sm.DPRows(dp, across, size, groups, index, group)


def _install_dp_rows() -> int:
    from sglang.srt.distributed import parallel_state as ps

    if GRAPH.dp_rows is None:
        GRAPH.dp_rows = _dp_rows(ps.get_tp_group(), ps.get_attn_tp_group())
    return 0 if GRAPH.dp_rows is None else GRAPH.dp_rows.groups


def _check_ar_fusion_off() -> None:
    try:
        from sglang.srt.layers.communication import k3_ar_fusion
    except ImportError:
        return
    if k3_ar_fusion.enabled():
        raise RuntimeError("strict v4 tp_reduce needs SGLANG_K3_AR_FUSION=0")


# ------------------------------------------------------------------------ gemm: LoRA

#: How Miles adds each row-parallel adapter, per SGLang host: ``reduce_first`` (``LoRALinear``
#: ROW: MLA ``o_proj``, dense / shared ``down_proj``) completes ``A x`` over TP, then adds
#: ``s B (A x)`` to the reduced base; ``per_rank`` (``LoRAUnreducedRowLinear``: KDA ``o_proj``)
#: adds ``s B (A_r x_r)`` to the partial before the reduce, per canonical K slice so that the
#: bits do not depend on the TP size (:func:`strict_math.row_lora_partial`, on both sides).
ROW_REDUCE_FIRST = "reduce_first"
ROW_PER_RANK = "per_rank"


def mark_row_lora_modes(model: torch.nn.Module) -> int:
    """Mark every row host with its adapter order, and the MLP ones for :func:`_row_slices`."""
    from sglang.srt.models.kimi_k3 import KimiK3DeltaAttention, KimiK3MLAAttention, KimiK3MLP

    n = 0
    shared = {id(getattr(module, "shared_experts", None)) for module in model.modules()}
    for module in model.modules():
        if isinstance(module, KimiK3MLAAttention):
            target, mode = getattr(module, "o_proj", None), ROW_REDUCE_FIRST
        elif isinstance(module, KimiK3MLP):
            target, mode = getattr(module, "down_proj", None), ROW_REDUCE_FIRST
        elif isinstance(module, KimiK3DeltaAttention):
            target, mode = getattr(module, "o_proj", None), ROW_PER_RANK
        else:
            continue
        if target is not None:
            host = getattr(target, "base_layer", target)
            host._rlk_row_mode = mode
            host._rlk_mlp_row = isinstance(module, KimiK3MLP)
            # SGLang adds it to the routed experts' rows, then keeps those of this DP group
            host._rlk_own_rows = id(module) in shared
            n += 1
    return n


def _per_batch(bi: Any, key: tuple, build: Callable[[], Any]) -> Any:
    """``build()`` once per LoRA batch object. Without CUDA graphs SGLang builds a new
    ``LoRABatchInfo`` for every batch and fills it before the forward, so every layer of the
    forward reads the same values; a graph batch is updated in place and never remembered."""
    if getattr(bi, "use_cuda_graph", True):
        return build()
    memo = getattr(bi, "_rlk_v4_memo", None)
    if memo is None:
        memo = {}
        object.__setattr__(bi, "_rlk_v4_memo", memo)
    if key not in memo:
        memo[key] = build()
    return memo[key]


@sm.traced("lora_rows")
def _dense_lora_rows(backend: Any, t: int, device: torch.device, r: int):
    """``[(adapter slot, scale, token rows)]`` of the batch's active dense adapters. For a CUDA
    graph the three are device tensors and the rows a mask (:func:`_take`, :func:`_put`)."""
    bi = backend.get_batch_info()
    if bi is None:
        return []
    if GRAPH.active:
        ad = decode_graph.dense_adapter(bi, t, r)
        return [(ad.slot, ad.scale, ad.mask)]
    return _per_batch(bi, ("dense", t, r), lambda: _read_dense_lora_rows(bi, t, device, r))


def _take(v: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
    """The rows an adapter runs on: indices select, a graph's mask keeps every row."""
    return v if rows.dtype == torch.bool else v[rows]


def _put(out: torch.Tensor, rows: torch.Tensor, new: torch.Tensor) -> None:
    """Write :func:`_take`'s results back; rows outside a mask keep their value."""
    if rows.dtype == torch.bool:
        out.copy_(torch.where(rows.view(-1, *[1] * (out.dim() - 1)), new, out))
    else:
        out[rows] = new


def _add_lora(out: torch.Tensor, base: torch.Tensor, rows: torch.Tensor, d: torch.Tensor,
              scale: Any) -> None:  # fmt: skip
    """``out[rows] = lora_add(base[rows], d, scale)``; ``out`` still equals ``base`` there."""
    if rows.dtype == torch.bool:
        sm.lora_add_rows(out, [d], scale, rows)
    else:
        out[rows] = sm.lora_add(base[rows], d, scale)


def _read_dense_lora_rows(bi: Any, t: int, device: torch.device, r: int):
    if getattr(bi, "permutation", None) is not None:
        raise RuntimeError("strict v4 LoRA: permuted LoRA batches are not supported")
    ns = int(bi.num_segments)
    seg = bi.seg_indptr[: ns + 1].tolist()
    if seg[-1] != t:
        raise RuntimeError(f"strict v4 LoRA: batch info covers {seg[-1]} tokens, input has {t}")
    weights = bi.weight_indices[:ns].tolist()
    ranks = bi.lora_ranks.tolist()
    scalings = bi.scalings.tolist()
    by_slot: dict[int, list[int]] = {}
    for i, slot in enumerate(weights):
        if ranks[slot] == 0 or seg[i + 1] == seg[i]:
            continue
        if ranks[slot] != r:
            raise RuntimeError(f"strict v4 LoRA: adapter rank {ranks[slot]} != buffer rank {r}")
        by_slot.setdefault(slot, []).extend(range(seg[i], seg[i + 1]))
    return [
        (slot, float(scalings[slot]), torch.tensor(rows, dtype=torch.long, device=device))
        for slot, rows in sorted(by_slot.items())
    ]


def _row_host_group(host: Any) -> Any:
    """The coordinator of the ranks a row-parallel ``host`` is sharded over (``None``: one rank).

    Under DP attention attention hosts are sharded over the attention-TP group and each DP group
    holds its own rows, while other hosts use the whole TP group: reducing an attention output
    over the TP group would add rows of other DP groups, and hangs when one of them is idle.
    SGLang keeps the group it sharded the host over as ``host.tp_group``; a host without one, or
    a group that cannot communicate, is refused, never guessed."""
    if not hasattr(host, "tp_group"):
        raise RuntimeError(f"strict v4 LoRA: row host {type(host).__name__} has no tp_group")
    group = host.tp_group
    if group is None or group.world_size == 1:
        return None
    if getattr(group, "device_group", None) is None:
        raise RuntimeError(
            f"strict v4 LoRA: row host group {type(group).__name__} of {group.world_size} ranks "
            "has no device group"
        )
    return group


def _reduced_part(out: torch.Tensor, coord: Any) -> torch.Tensor:
    """The reduced ``out`` for a caller who still reduces it: the other ranks contribute exact
    zeros. Every rank already has the sum, so it goes along and the patched all_reduce takes it. An
    op in between drops the attribute, and the reduction then runs."""
    part = out if coord.rank_in_group == 0 else torch.zeros_like(out)
    setattr(part, _REDUCED, (coord.device_group, out.view_as(out)))
    return part


def _own_row_output(base: torch.Tensor, downs: list, ups: list, bounds: list[int],
                    own: sm.DPRows) -> torch.Tensor:  # fmt: skip
    """:data:`ROW_REDUCE_FIRST` in a decode graph for the rows of this rank's DP group (the others
    are NaN): one reduction for ``base`` and the adapters' ``A x``, ``B`` on this rank's rows
    only."""
    t = base.shape[0]
    done = sm.tp_tree_own_block(torch.cat([base, *downs], dim=1), own)
    out, at = done[:, : base.shape[1]].contiguous(), base.shape[1]
    for down, (b, scale, mask) in zip(downs, ups):
        d = sm.strict_linear(done[:, at : at + down.shape[1]], b[bounds[0] : bounds[1]])
        at += down.shape[1]
        sm.lora_add_rows(out, [d], scale, mask[own.block(t)])
    return sm.gather_own_group(out, own)


@sm.traced("dense_lora")
def strict_forward_with_base(backend: Any, layer: Any, x: torch.Tensor, base_fn: Callable[[], Any],
                             lora_a: torch.Tensor, lora_b: torch.Tensor, offsets: Any,
                             reduce: bool = False) -> torch.Tensor:  # fmt: skip
    """``base + s B (A x)`` per active adapter and output slice, in the order Miles uses for the
    host (see :data:`ROW_REDUCE_FIRST` / :data:`ROW_PER_RANK`). ``reduce``: the row host wants
    the reduced output back (SGLang passed ``all_reduce``); else the caller reduces later."""
    base = base_fn()
    r = int(lora_b.shape[-1])
    rows = _dense_lora_rows(backend, x.shape[0], x.device, r)
    bounds = [int(o) for o in offsets]
    host = getattr(layer, "base_layer", layer)
    mode = getattr(host, "_rlk_row_mode", None)
    is_row = hasattr(host, "input_is_parallel")
    if is_row and mode is None:
        raise RuntimeError(f"strict v4 LoRA: row host {type(host).__name__} has no order")
    if is_row and mode == ROW_REDUCE_FIRST:
        coord = _row_host_group(host)
        world = 1 if coord is None else coord.world_size
        own = GRAPH.own_rows(x.shape[0]) if getattr(host, "_rlk_own_rows", False) else None
        if own is not None and world == own.size * own.groups:
            down_b = [(decode_graph.pick(lora_b, s), scale, idx) for s, scale, idx in rows]
            downs = [
                sm.strict_linear(x, decode_graph.pick(lora_a, s)[:r], slices=_row_slices(host))
                for s, _, _ in rows
            ]
            out = _own_row_output(base, downs, down_b, bounds, own)
            return out if reduce else _reduced_part(out, coord)
        full = base if world == 1 else sm.tp_tree_all_reduce(base.contiguous(), coord.device_group)
        out = full.clone()
        for slot, scale, idx in rows:
            a, b = decode_graph.pick(lora_a, slot), decode_graph.pick(lora_b, slot)
            down = sm.strict_linear(_take(x, idx), a[:r], slices=_row_slices(host))
            if world > 1:
                down = sm.tp_tree_all_reduce(down, coord.device_group)
            d = sm.strict_linear(down, b[bounds[0] : bounds[1]])
            _add_lora(out, full, idx, d, scale)
        if reduce or world == 1:
            return out
        return _reduced_part(out, coord)
    out = base.clone()
    if is_row and rows:
        coord = _row_host_group(host)
        world = 1 if coord is None else coord.world_size
        w = host.weight
        if w.dtype != torch.bfloat16 or w.dim() != 2 or getattr(host, "bias", None) is not None:
            raise RuntimeError(
                f"strict v4 LoRA: per-rank row host {type(host).__name__} is not BF16"
            )
        LAYOUT["row_lora_tp"] = world  # TP size the per-slice KDA adapter ran at
        for slot, scale, idx in rows:
            a, b = decode_graph.pick(lora_a, slot), decode_graph.pick(lora_b, slot)
            new = sm.row_lora_partial(
                _take(x, idx), w, a[:r], b[bounds[0] : bounds[1]], scale, world
            )
            _put(out, idx, new)
        rows = []
    for slot, scale, idx in rows:
        xs = _take(x, idx)
        a, b = decode_graph.pick(lora_a, slot), decode_graph.pick(lora_b, slot)
        for i in range(len(bounds) - 1):
            lo, hi = bounds[i], bounds[i + 1]
            d = sm.lora_delta(xs, a[i * r : (i + 1) * r], b[lo:hi])
            _add_lora(out[:, lo:hi], base[:, lo:hi], idx, d, scale)
    if reduce and is_row:
        coord = _row_host_group(host)
        if coord is not None:
            out = sm.tp_tree_all_reduce(out.contiguous(), coord.device_group)
    return out


def _install_dense_lora() -> None:
    from sglang.srt.lora.backend.base_backend import BaseLoRABackend

    owners = [BaseLoRABackend]
    try:
        from sglang.srt.lora.backend.triton_v2_backend import TritonV2LoRABackend

        owners.append(TritonV2LoRABackend)
    except ImportError:
        pass

    def make(native):
        @functools.wraps(native)
        def forward_with_base(
            self, layer, x, base_fn, lora_a, lora_b, output_offset, offsets,
            *, all_reduce=None, kind="linear", pruned_batch_info=None,
        ):  # fmt: skip
            if not _on("gemm") or kind != "linear" or pruned_batch_info is not None:
                return native(self, layer, x, base_fn, lora_a, lora_b, output_offset, offsets,
                              all_reduce=all_reduce, kind=kind,
                              pruned_batch_info=pruned_batch_info)  # fmt: skip
            _bump("gemm")
            return strict_forward_with_base(
                self, layer, x, base_fn, lora_a, lora_b, offsets, reduce=all_reduce is not None
            )

        return forward_with_base

    for owner in owners:
        if "forward_with_base" in vars(owner):
            _patch(owner, "forward_with_base", make)


# --------------------------------------------------------------------------- lm_head


def _install_lm_head() -> None:
    from sglang.srt.layers.logits_processor import LogitsProcessor

    def make(native):
        @functools.wraps(native)
        def _compute_lm_head(self, hidden_states, lm_head, embedding_bias=None, *, out=None):
            w = getattr(lm_head, "weight", None)
            if _on("moe"):
                check_raw_bytes()  # before this forward's logits exist
            if (
                _on("lm_head")
                and not (hasattr(lm_head, "set_lora") and hasattr(lm_head, "apply_lora"))
                and _bf16_2d(hidden_states, w)
            ):
                _bump("lm_head")
                logits = sm.strict_linear(hidden_states, w, embedding_bias)
                if out is not None and out.shape == logits.shape:
                    out.copy_(logits)
                    return out
                return logits
            return native(self, hidden_states, lm_head, embedding_bias, out=out)

        return _compute_lm_head

    _patch(LogitsProcessor, "_compute_lm_head", make)


# ------------------------------------------------------------------- moe: raw MXFP4


_MXFP4_NAMES = (
    ("w13_weight",),
    ("w13_weight_scale", "w13_weight_scale_inv"),
    ("w2_weight",),
    ("w2_weight_scale", "w2_weight_scale_inv"),
)


def _mxfp4_before_repack(layer: Any, reuse_storage: bool) -> tuple[torch.Tensor, ...]:
    """``(w13, w13 scale, w2, w2 scale)`` as the Marlin repack receives them: w13 is
    ``[gate; up]`` (de-interleaved already), unpadded. A repack that reuses the parameter
    storage (in-place reload) would overwrite them, so those are copied."""
    raw = []
    for names in _MXFP4_NAMES:
        t = next((getattr(layer, n) for n in names if getattr(layer, n, None) is not None), None)
        if t is None:
            raise RuntimeError(f"strict v4 moe: MXFP4 layer has no {names[0]}")
        raw.append(t.data)
    w13, _, w2, _ = raw
    inter = getattr(layer, "intermediate_size_per_partition", w2.shape[2] * 2)
    hidden = getattr(layer, "hidden_size", w2.shape[1])
    if w13.shape[1] != 2 * inter or w2.shape[1] != hidden or w2.shape[2] * 2 != inter:
        # Mxfp4MoEMethod pads I / H for Marlin; the loader's layout in the padding is not
        # pinned here, so refuse rather than guess (K3.1 at TP<=8 needs no padding)
        raise RuntimeError(
            f"strict v4 moe: padded MXFP4 expert buffers {tuple(w13.shape)}/{tuple(w2.shape)} "
            f"for I={inter}, H={hidden}"
        )
    for name in ("w13_weight_bias", "w2_weight_bias", "w13_bias", "w2_bias"):
        b = getattr(layer, name, None)
        if isinstance(b, torch.Tensor) and bool(b.data.any()):
            raise RuntimeError(f"strict v4 moe: nonzero {name} (the strict experts have no bias)")
    if reuse_storage:
        raw = [t.clone() for t in raw]
    return tuple(raw)


def _keep_mxfp4(layer: Any, raw: tuple[torch.Tensor, ...]) -> None:
    live = {
        t.data_ptr()
        for t in list(layer.parameters(recurse=False)) + list(layer.buffers(recurse=False))
    }
    if any(r.data_ptr() in live for r in raw):
        raise RuntimeError("strict v4 moe: MXFP4 bytes repacked in place")
    want = getattr(layer, "_rlk_mxfp4_want", None)
    if want is not None:
        # a decode graph points at the first bytes and their fingerprint: update both in place
        for dst, src in zip(layer._rlk_mxfp4_raw, raw):
            if dst.shape != src.shape:
                raise RuntimeError("strict moe: reloaded MXFP4 experts changed shape under a graph")
            dst.copy_(src)
        raw = layer._rlk_mxfp4_raw
        want.copy_(_byte_sums(raw))
    # tensors and a tuple of ints: plain attributes, not parameters / submodules
    object.__setattr__(layer, "_rlk_mxfp4_raw", raw)
    object.__setattr__(layer, "_rlk_mxfp4_fp", _fingerprint(raw))


def _install_mxfp4_raw_keep() -> None:
    """Keep the checkpoint MXFP4 bytes right before the Marlin repack.

    Both MXFP4 MoE paths of this SGLang end in ``marlin_utils_fp4.
    prepare_moe_mxfp4_layer_for_marlin`` (each imports it at call time):
    ``Mxfp4MoEMethod`` (K3 builds ``Mxfp4Config`` for its routed experts) and the
    compressed-tensors W4A16 MXFP4 scheme. The repack allocates new tensors unless it reuses
    the storage (in-place reload); the raw ones are then only referenced here."""
    from sglang.srt.layers.quantization import marlin_utils_fp4 as mod

    def make(native):
        @functools.wraps(native)
        def prepare_moe_mxfp4_layer_for_marlin(layer, *args, **kwargs):
            if not _on("moe"):
                return native(layer, *args, **kwargs)
            reuse = bool(kwargs.get("reuse_parameter_storage", args[0] if args else False))
            raw = _mxfp4_before_repack(layer, reuse)
            out = native(layer, *args, **kwargs)
            _keep_mxfp4(layer, raw)
            return out

        return prepare_moe_mxfp4_layer_for_marlin

    _patch(mod, "prepare_moe_mxfp4_layer_for_marlin", make)


# ------------------------------------------------------------------------- moe block


#: fingerprints of the bytes the running forward used, not yet read back:
#: ``id(holder) -> (expected, device sums)``
_PENDING_FP: dict[int, tuple[tuple[int, ...], torch.Tensor]] = {}


@sm.traced("raw_bytes")
def _raw_bytes(experts: Any) -> tuple[torch.Tensor, ...]:
    """The kept MXFP4 bytes (on the FusedMoE base layer under a LoRA wrapper), checked against
    the fingerprint taken when they were kept: a weight release without CPU backup, or a
    reload that bypassed ``process_weights_after_loading``, must fail loudly, not silently.

    The sums are taken here, on the bytes this layer is about to use, and compared once per
    forward for all layers (:func:`check_raw_bytes`: before the LM head, or at this layer's
    next forward), so the check costs one device read per forward instead of four per layer."""
    holder = getattr(experts, "base_layer", experts)
    raw = getattr(holder, "_rlk_mxfp4_raw", None)
    if raw is None:
        raise RuntimeError("strict v4 moe: no raw MXFP4 bytes kept for this layer")
    if GRAPH.active:
        want = getattr(holder, "_rlk_mxfp4_want", None)
        if want is None:  # in the warm-up forward: outside the graph's memory
            want = torch.tensor(holder._rlk_mxfp4_fp, dtype=torch.int64, device=raw[0].device)
            object.__setattr__(holder, "_rlk_mxfp4_want", want)
        GRAPH.flag("mxfp4_bytes", (_byte_sums(raw) != want).any().long())
        return raw
    if id(holder) in _PENDING_FP:  # a new forward, and no LM head closed the last one
        check_raw_bytes()
    _PENDING_FP[id(holder)] = (getattr(holder, "_rlk_mxfp4_fp", ()), _byte_sums(raw))
    return raw


def check_raw_bytes() -> None:
    """Compare every fingerprint taken since the last check (one device read)."""
    if not _PENDING_FP:
        return
    pending = list(_PENDING_FP.values())
    _PENDING_FP.clear()
    got = torch.stack([sums for _, sums in pending]).tolist()
    if any(tuple(g) != tuple(want) for g, (want, _) in zip(got, pending)):
        raise RuntimeError(
            "strict v4 moe: the kept MXFP4 bytes changed (weights released without CPU backup "
            "or reloaded in place); keep --lora-base-cpu-backup on"
        )


def _byte_sums(raw: tuple[torch.Tensor, ...]) -> torch.Tensor:
    out = []
    for t in raw:
        flat = t.reshape(-1)
        step = max(1, flat.numel() // 4096)
        out.append(flat[::step].to(torch.int64).sum())
    return torch.stack(out)


def _fingerprint(raw: tuple[torch.Tensor, ...]) -> tuple[int, ...]:
    return tuple(_byte_sums(raw).tolist())


@sm.traced("moe_lora_rows")
def _moe_lora_rows(experts: Any, t: int, device: torch.device):
    """``[(adapter slot, scale, token rows)]`` of this batch's active routed-expert adapters
    (for a CUDA graph as in :func:`_dense_lora_rows`)."""
    if (
        not getattr(experts, "set_lora", False)
        or getattr(experts, "gate_up_lora_a_weights", None) is None
    ):
        GRAPH.note_moe_without_lora()
        return []
    from sglang.srt.runtime_context import LoRABatchLayout

    bi = experts.lora_backend.get_batch_info(LoRABatchLayout.TP_GLOBAL)
    if bi is None or bi.moe_lora_info is None:
        GRAPH.note_moe_without_lora()
        return []
    r_max = experts.gate_up_lora_a_weights.shape[2] // 2
    if GRAPH.active:
        ad = decode_graph.moe_adapter(bi, t, r_max)
        return [(ad.slot, ad.scale, ad.mask)]
    return _per_batch(bi, ("moe", t, r_max), lambda: _read_moe_lora_rows(bi, t, device, r_max))


def _read_moe_lora_rows(bi: Any, t: int, device: torch.device, r_max: int):
    mapping = bi.moe_lora_info.token_lora_mapping[:t].to(device).long()
    ranks = bi.lora_ranks.tolist()
    scalings = bi.scalings.tolist()
    rows = []
    for slot in sorted(set(mapping.tolist())):
        if slot < 0 or ranks[slot] == 0:
            continue
        if ranks[slot] != r_max:
            raise RuntimeError(f"strict v4 moe: adapter rank {ranks[slot]} != max rank {r_max}")
        scale = float(scalings[slot])
        if not sm.is_pow2(scale):
            # SGLang stores the MoE B buffers pre-scaled; only a power-of-two scale undoes exactly
            raise RuntimeError(f"strict v4 moe: LoRA scale {scale} is not a power of two")
        rows.append((slot, scale, (mapping == slot).nonzero().squeeze(1)))
    return rows


def _group_lora(experts: Any, slot: int, scale: float, e: torch.Tensor) -> sm.ExpertLoRA:
    """Adapter ``slot``'s LoRA for local experts ``e`` (one per group), stacked, from SGLang's
    MoE buffers: ``a13 [2r, in]`` (shared-outer: expert dim 1), ``b1 / b3 [G, I, r]``,
    ``a2 [G, r, I]``, ``b2`` left to the caller. ``B`` buffers are pre-scaled: divided back."""

    def pick(buf: torch.Tensor) -> torch.Tensor:
        return buf[slot, torch.zeros_like(e) if buf.shape[1] == 1 else e]

    lora = sm.ExpertLoRA(scale=scale)
    a13 = experts.gate_up_lora_a_weights
    if a13.shape[1] != 1:
        raise RuntimeError("strict v4 moe: per-expert gate/up LoRA A needs shared-outer LoRAs")
    lora.a13 = a13[slot, 0]
    gu_b = pick(experts.gate_up_lora_b_weights) / scale
    inter = gu_b.shape[1] // 2
    lora.b1 = gu_b[:, :inter]
    lora.b3 = gu_b[:, inter:]
    if getattr(experts, "down_lora_a_weights", None) is not None:
        lora.a2 = pick(experts.down_lora_a_weights)
    return lora


GROUP_CHUNK = 128  # groups per dequant / GEMM pass (bounds the BF16 expert copies)


def _bf16(t: torch.Tensor) -> torch.Tensor:
    return t if t.dtype == torch.bfloat16 else t.to(torch.bfloat16)


@sm.traced("experts")
def _experts_partials(
    x: torch.Tensor,
    ids: torch.Tensor,
    raw: tuple[torch.Tensor, ...],
    experts: Any,
    adapters: list,
    slices: int = 1,
) -> tuple[torch.Tensor, torch.Tensor | None, int]:
    """Every (token, slot) of this rank's experts in a few grouped det-GEMMs.

    Pairs are grouped by (adapter, expert): adapter groups first (adapter order), then the
    base-only tokens; inside a group, ascending (token, slot). Each group's rows are padded to
    whole tiles of the grouped kernel (none off SM90), so a grouped det-GEMM row has the bits of
    the per-expert det-GEMM
    (rows never mix; the kernel and its K-tree are the per-expert ones). Returns the K-slice
    partials ``out [t, k, latent]`` of ``w2 act`` and ``inner [t, k, r]`` of ``a2 act`` (per
    (token, slot); zeros for other ranks' experts), and ``r``. ``slices``: canonical K slices in
    this rank's shard of the intermediate (:func:`strict_math.row_slices`)."""
    w13, s13, w2, s2 = raw
    t, k = ids.shape
    latent = x.shape[1]
    inter = w2.shape[2] * 2  # this rank's intermediate shard
    n_local = w13.shape[0]
    dev = x.device
    out = x.new_zeros((t * k, w2.shape[1]))
    r_max = 0
    inner = None
    if adapters and getattr(experts, "down_lora_a_weights", None) is not None:
        r_max = experts.down_lora_a_weights.shape[2]
        inner = x.new_zeros((t * k, r_max))

    e_pair = ids.reshape(-1)
    pair = torch.arange(t * k, device=dev)
    valid = (e_pair >= 0) & (e_pair < n_local)
    a_tok = torch.full((t,), len(adapters), dtype=torch.long, device=dev)
    for i, (_slot, _scale, rows) in enumerate(adapters):
        a_tok[rows.to(dev)] = i
    a_pair = a_tok.repeat_interleave(k)
    key = torch.where(valid, a_pair * n_local + e_pair, -1)
    keep = key >= 0
    key, pair = key[keep], pair[keep]
    order = torch.sort(key * (t * k) + pair).indices  # by group, then (token, slot)
    key, pair = key[order], pair[order]
    counts = torch.bincount(key, minlength=(len(adapters) + 1) * n_local)
    active = counts.nonzero().squeeze(1)
    cnt = counts[active].cpu()  # the one host sync: group sizes
    LAYOUT["expert_pairs"] += int(cnt.sum())
    if active.numel() == 0:
        return out.view(t, k, -1), None if inner is None else inner.view(t, k, -1), r_max
    tile = sm.group_row_tile()
    padded = (cnt + tile - 1) // tile * tile
    start_p = torch.cumsum(padded, 0) - padded
    start_c = torch.cumsum(cnt, 0) - cnt
    gid = torch.repeat_interleave(torch.arange(len(cnt)), cnt).to(dev)
    dest = torch.arange(len(pair), device=dev) - start_c.to(dev)[gid] + start_p.to(dev)[gid]
    n_rows = int(padded.sum())
    xp = x.new_zeros((n_rows, latent))
    xp[dest] = x[pair // k]
    g_adapter = (active // n_local).tolist()
    g_expert = active % n_local
    start_list, padded_list = start_p.tolist(), padded.tolist()

    n_groups = len(cnt)
    yp = x.new_empty((n_rows, w2.shape[1]))
    ip = x.new_zeros((n_rows, r_max)) if inner is not None else None
    for c0 in range(0, n_groups, GROUP_CHUNK):
        c1 = min(c0 + GROUP_CHUNK, n_groups)
        r0 = start_list[c0]
        r1 = start_list[c1 - 1] + padded_list[c1 - 1]
        rg = torch.repeat_interleave(torch.arange(c1 - c0, dtype=torch.int32), padded[c0:c1]).to(
            dev
        )
        e = g_expert[c0:c1]
        xc = xp[r0:r1]
        gu = sm.det_grouped_linear(xc, sm.dequant_mxfp4_experts(w13, s13, e, latent), rg)
        # adapter groups: the gate/up delta before SiTU (Miles' fc1 order), per adapter run
        lo_g = c0
        while lo_g < c1 and g_adapter[lo_g] < len(adapters):
            hi_g = lo_g
            while hi_g < c1 and g_adapter[hi_g] == g_adapter[lo_g]:
                hi_g += 1
            slot, scale, _rows = adapters[g_adapter[lo_g]]
            lora = _group_lora(experts, slot, scale, g_expert[lo_g:hi_g])
            a0 = start_list[lo_g] - r0
            a1 = start_list[hi_g - 1] + padded_list[hi_g - 1] - r0
            r = lora.a13.shape[0] // 2
            joint = sm.strict_linear(xc[a0:a1], lora.a13)  # shared A: one row-invariant GEMM
            rga = rg[a0:a1] - (lo_g - c0)
            d = torch.cat(
                [sm.det_grouped_linear(joint[:, :r].contiguous(), _bf16(lora.b1), rga),
                 sm.det_grouped_linear(joint[:, r:].contiguous(), _bf16(lora.b3), rga)],
                dim=-1,
            )  # fmt: skip
            gu[a0:a1] = sm.lora_add(gu[a0:a1], d, scale)
            lo_g = hi_g
        act = sm.situ(gu, sm.SITU_BETA, sm.SITU_LINEAR_BETA)
        yp[r0:r1] = sm.det_grouped_linear(
            act, sm.dequant_mxfp4_experts(w2, s2, e, inter), rg, slices
        )
        if ip is not None:
            lo_g = c0
            while lo_g < c1 and g_adapter[lo_g] < len(adapters):
                hi_g = lo_g
                while hi_g < c1 and g_adapter[hi_g] == g_adapter[lo_g]:
                    hi_g += 1
                slot, scale, _rows = adapters[g_adapter[lo_g]]
                a2 = _group_lora(experts, slot, scale, g_expert[lo_g:hi_g]).a2
                a0 = start_list[lo_g] - r0
                a1 = start_list[hi_g - 1] + padded_list[hi_g - 1] - r0
                if a2 is not None:
                    rga = rg[a0:a1] - (lo_g - c0)
                    ip[r0 + a0 : r0 + a1] = sm.det_grouped_linear(
                        act[a0:a1], _bf16(a2), rga, slices
                    )
                lo_g = hi_g
    out[pair] = yp[dest]
    if inner is not None and ip is not None:
        inner[pair] = ip[dest]
    return out.view(t, k, -1), None if inner is None else inner.view(t, k, -1), r_max


def _local_expert_ids(experts: Any, ids: torch.Tensor, n_local: int) -> torch.Tensor:
    """Routed (global) expert ids -> this EP rank's local ids; other ranks' experts fall outside
    ``[0, n_local)`` and are skipped. SGLang maps them in its token dispatcher, which the strict
    experts bypass."""
    host = getattr(experts, "base_layer", experts)
    ep_size = int(getattr(host, "moe_ep_size", 1))
    if ep_size == 1:
        return ids
    if int(getattr(host, "moe_tp_size", 1)) != 1:
        raise RuntimeError("strict v4 moe: expert parallel with K-sliced experts is not supported")
    if n_local * ep_size != int(host.num_experts):
        raise RuntimeError(
            f"strict v4 moe: {n_local} experts x {ep_size} EP ranks != {host.num_experts}"
        )
    LAYOUT["ep_rank"], LAYOUT["ep_size"] = int(host.moe_ep_rank), ep_size
    return ids - int(host.moe_ep_rank) * n_local


def _moe_experts_forward(moe: Any, experts: Any, native: Callable[..., Any]):
    from sglang.srt.distributed import get_tp_group

    @sm.traced("moe")
    def forward(hidden_states: torch.Tensor, topk_output: Any, *args: Any, **kwargs: Any):
        if not _on("moe"):
            return native(hidden_states, topk_output, *args, **kwargs)
        _refuse_foreign_capture("moe")
        raw = _raw_bytes(experts)
        x = hidden_states
        t = x.shape[0]
        ids = _local_expert_ids(experts, topk_output.topk_ids.long(), raw[0].shape[0])
        w = topk_output.topk_weights.float()
        k = ids.shape[1]
        # token -> (adapter slot, scale); tokens without an adapter run the base experts only
        adapters = _moe_lora_rows(experts, t, x.device)
        group = get_tp_group()
        # expert parallel keeps each expert whole; otherwise its K is sharded over TP
        ep = int(getattr(getattr(experts, "base_layer", experts), "moe_ep_size", 1))
        slices = sm.row_slices(1 if ep > 1 else group.world_size)
        own = GRAPH.own_rows(t) if ep > 1 and ep == group.world_size else None
        if GRAPH.active:
            ad = decode_graph.Adapter(*adapters[0]) if adapters else None
            both, r_max = decode_graph.experts_partials(
                x, ids, raw, experts, ad, slices, ep > 1, own
            )
            out, inner = both, None  # one reduction for the two, taken apart below
        else:
            out, inner, r_max = _experts_partials(x, ids, raw, experts, adapters, slices)
        if own is not None:
            # SGLang keeps this DP group's rows only: complete this rank's share of them
            LAYOUT["dp_own_rows"] = own.groups
            out = sm.one_owner_own_block(out, own)
            w = w[own.block(t)]
            adapters = [(slot, scale, mask[own.block(t)]) for slot, scale, mask in adapters]
        elif group.world_size > 1:
            if ep > 1:
                # whole experts: a (token, slot) is non-zero on its expert's rank only. The tree
                # would gather world x [T, 16, latent] here, 0.9 GB per layer at TP32 and T = 256
                if ep != group.world_size:
                    raise RuntimeError(
                        f"strict moe: {ep} EP ranks in a TP group of {group.world_size}"
                    )
                reduce: Callable[..., Any] = functools.partial(
                    sm.one_owner_all_reduce, positive=GRAPH.active
                )
            else:
                # per-slot K-slice partials -> the full-K expert outputs (subtree-aligned)
                reduce = sm.tp_tree_all_reduce
            out = reduce(out, group.device_group)
            if inner is not None:
                inner = reduce(inner, group.device_group)
        if GRAPH.active and r_max:
            latent = out.shape[-1] - r_max
            out, inner = out[..., :latent].contiguous(), out[..., latent:]
        joined = None
        if inner is not None:
            if experts.down_lora_b_weights.shape[1] != 1:
                raise RuntimeError("strict v4 moe: per-expert down LoRA B needs shared-outer LoRAs")
            # the down adapter's B on the completed a2 act, then one add (Miles' fc2 order)
            for slot, scale, rows in adapters:
                b2 = decode_graph.pick(experts.down_lora_b_weights, slot)[0] / scale
                d = sm.strict_linear(_take(inner, rows).reshape(-1, r_max), b2)
                d = d.view(-1, k, d.shape[-1])
                if rows.dtype == torch.bool:  # a graph's one adapter: added while combining
                    joined = (d, scale, rows)
                else:
                    out[rows] = sm.lora_add(out[rows], d, scale)
        comb = sm.combine_slots(out, w, joined)
        _bump("moe")
        return comb if own is None else sm.gather_own_group(comb, own)

    return forward


def _install_moe_lora_wrapper() -> None:
    """SGLang's LoRA manager wraps ``mlp.experts`` in ``FusedMoEWithLoRA`` after the model
    loads (after :func:`install_model_seams` ran); with the ``triton`` LoRA backend and the
    Marlin runner the wrapper runs its own fused LoRA MoE and never calls the base forward.
    So the wrapper class is patched too: for a base layer the strict block owns, the strict
    experts run with the wrapper's LoRA buffers."""
    from sglang.srt.lora.layers import FusedMoEWithLoRA

    def make(native):
        @functools.wraps(native)
        def forward(self, hidden_states, topk_output, **kwargs):
            owner = getattr(self.base_layer, "_rlk_moe_owner", None)
            if owner is None or not _on("moe"):
                return native(self, hidden_states, topk_output, **kwargs)
            fwd = _moe_experts_forward(owner, self, lambda *a, **k: native(self, *a, **k))
            return fwd(hidden_states, topk_output, **kwargs)

        return forward

    _patch(FusedMoEWithLoRA, "forward", make)


def _install_moe_block(mlp: Any) -> bool:
    experts = getattr(mlp, "experts", None)
    if experts is None or not getattr(mlp, "use_latent_moe", False):
        return False
    # ``mlp`` is the parent of ``experts``: a plain ``setattr`` would register it as a child
    # module, closing a cycle in the module tree (``model.eval()`` then recurses forever).
    object.__setattr__(getattr(experts, "base_layer", experts), "_rlk_moe_owner", mlp)
    if not hasattr(experts, "base_layer") and not hasattr(experts.forward, _PATCHED):
        native = experts.forward
        fwd = _moe_experts_forward(mlp, experts, native)
        setattr(fwd, _PATCHED, native)
        experts.forward = fwd
    if not hasattr(mlp._reduce_latent, _PATCHED):
        native_reduce = mlp._reduce_latent

        def _reduce_latent(latent: torch.Tensor) -> torch.Tensor:
            if _on("moe"):
                return mlp._latent_norm(latent)
            return native_reduce(latent)

        setattr(_reduce_latent, _PATCHED, native_reduce)
        mlp._reduce_latent = _reduce_latent
    return True


# ------------------------------------------------------------------------- mla block


class _RequestCaches:
    """Per DSA layer: cached latent ``[slots, ctx, 576]`` and FP8 index keys, by request
    slot and position (prefix caching is off in the strict recipe).

    The position axis grows with the largest position seen, not the pool's context length:
    SGLang sizes ``req_to_token`` by ``--context-length`` (1,048,576 for the released
    checkpoint), so a full-width cache is 73 GiB per layer at 65 slots (row 53 OOM).
    Growing copies the filled prefix; reads only ever take ``[:s]``, so values are unchanged.
    """

    _ALIGN = 1024

    def __init__(self) -> None:
        self.layers: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}

    def get(self, layer_id: int, pool: torch.Tensor, need: int, latent_dim: int, idx_dim: int,
            k8_dtype: torch.dtype, device: torch.device):  # fmt: skip
        entry = self.layers.get(layer_id)
        slots, ctx = pool.shape
        if need > ctx:
            raise RuntimeError(f"position {need - 1} is outside the request table ({ctx} wide)")
        if entry is not None and entry[0].shape[0] != slots:
            entry = None
        have = 0 if entry is None else entry[0].shape[1]
        if entry is not None and have >= need:
            return entry
        if GRAPH.width is not None and layer_id in self.layers:
            raise RuntimeError(
                f"strict mla: position {need - 1} does not fit the caches the decode graphs point "
                f"at ({have} wide); raise {decode_graph.GRAPH_CTX}"
            )
        width = max(need, have + have // 2)
        width = min(ctx, -(-width // self._ALIGN) * self._ALIGN)
        grown = (
            torch.zeros(slots, width, latent_dim, dtype=torch.bfloat16, device=device),
            torch.zeros(slots, width, idx_dim, dtype=k8_dtype, device=device),
            torch.zeros(slots, width, dtype=torch.float32, device=device),
        )
        if entry is not None:
            for dst, src in zip(grown, entry):
                dst[:, :have] = src
        self.layers[layer_id] = grown
        return grown


_CACHES = _RequestCaches()


def _rollout_mla_dims(attn: Any) -> sm.MLADims:
    ind = attn.indexer
    return sm.MLADims(
        local_heads=attn.num_local_heads,
        qk_nope=attn.qk_nope_head_dim,
        qk_extra=attn.qk_rope_head_dim,
        v_head=attn.v_head_dim,
        kv_lora=attn.kv_lora_rank,
        idx_heads=ind.n_heads,
        idx_dim=ind.head_dim,
        topk=ind.index_topk,
        eps=sm.RMS_EPS,
        idx_eps=sm.INDEXER_K_NORM_EPS,
    )


def _indexer_weights(ind: Any, idx_dim: int):
    if hasattr(ind, "wk_weights_proj"):
        fused = ind.wk_weights_proj.weight
        return fused[:idx_dim], fused[idx_dim:]
    return ind.wk.weight, ind.weights_proj.weight


def _req_to_token(fb: Any) -> torch.Tensor:
    """The ``[slots, ctx]`` request table (sizes the per-request caches). This SGLang keeps the
    pool on the attention backend of the active forward context, not on ``ForwardBatch``."""
    pool = None
    try:
        from sglang.srt.model_executor import forward_context as fc

        if fc.has_forward_context():
            pool = fc.get_req_to_token_pool()
    except ImportError:
        pass
    if pool is None:
        pool = getattr(fb, "req_to_token_pool", None)  # older revisions
    if pool is None:
        raise RuntimeError("strict v4 mla: no req_to_token pool (no forward context active)")
    return pool.req_to_token


def _token_requests(fb: Any, t: int) -> list[tuple[int, int, int]]:
    """``(batch row, first token, token count)`` per real request in batch order.

    Under DP attention SGLang pads each rank's batch to a multiple of the attention TP size
    (``ForwardBatch._pad_inputs_to_size``): the padding rows trail the real ones, carry request
    slot 0 (reserved) and are not requests. ``_original_num_tokens`` is the count before padding.
    """
    real = getattr(fb, "_original_num_tokens", None)
    real = t if real is None else int(real)
    if real > t:
        raise RuntimeError(f"strict v4 mla: {real} real tokens in a {t}-token batch")
    if real == 0:
        return []  # idle rank carrying only padding
    if fb.forward_mode.is_decode():
        return [(b, b, 1) for b in range(real)]
    lens = fb.extend_seq_lens_cpu
    lens = lens.tolist() if isinstance(lens, torch.Tensor) else list(lens)
    rows, start = [], 0
    for b, n in enumerate(lens):
        rows.append((b, start, int(n)))
        start += int(n)
    if start != real:
        raise RuntimeError(f"strict v4 mla: requests cover {start} of {real} real tokens (of {t})")
    return rows


class _ForwardMemo:
    """A host value read from the device once per model forward instead of once per layer.

    It is recomputed when the batch object or the source tensor differs, and whenever the layer
    index does not advance (a new forward), so a batch object that a later forward reuses or
    updates in place is read again."""

    def __init__(self) -> None:
        self.layer = -1
        self.owner: Any = None
        self.source: Any = None
        self.value: int = 0


_POSITIONS = _ForwardMemo()


def _positions_needed(layer_id: int, fb: Any, positions: torch.Tensor) -> int:
    """Largest position of the batch + 1 (one device read per forward)."""
    m = _POSITIONS
    if layer_id <= m.layer or m.owner is not fb or m.source is not positions:
        m.value = int(positions.max().item()) + 1
        m.owner, m.source = fb, positions
    m.layer = layer_id
    return m.value


def _mla_decode_rows(
    attn: Any,
    d: sm.MLADims,
    q4: torch.Tensor,
    q8: torch.Tensor,
    w_eff: torch.Tensor,
    lat_c: torch.Tensor,
    k8_c: torch.Tensor,
    ksc_c: torch.Tensor,
    rows: torch.Tensor,
    ends: torch.Tensor,
    need: int,
) -> torch.Tensor:
    """One query row per request, each over its own cached keys ``[0, ends[b])``.

    Every logit, id and K / V row is a pure function of its query, key and latent row, so the
    batch has the bits of the per-request loop; K / V are expanded for the selected rows only."""
    logits = sm.indexer_logits_rows(q8, w_eff, k8_c[rows, :need], ksc_c[rows, :need], ends)
    # the ranges are [0, position + 1) with position < need: in bounds by construction
    idx = sm.dsa_topk(logits, torch.zeros_like(ends), ends, d.topk, check_ranges=False)
    return sm.sparse_attention_latent_rows(
        q4,
        lat_c,
        rows,
        idx,
        lambda lat: sm.mla_expand_kv_parts(lat, lambda v: attn.kv_b_proj(v)[0], d),
        scale=d.scale,
        max_valid=min(need, d.topk),
    )


def _mla_graph_rows(
    attn: Any,
    d: sm.MLADims,
    fb: Any,
    pos: torch.Tensor,
    q4: torch.Tensor,
    q8: torch.Tensor,
    w_eff: torch.Tensor,
    latent: torch.Tensor,
    k8: torch.Tensor,
    ksc: torch.Tensor,
) -> torch.Tensor:
    """The decode branch below for a CUDA graph: all ``T`` rows of the captured batch over the
    caches' fixed width. Padding rows carry the reserved request slot 0 and position 0."""
    t = q4.shape[0]
    if not fb.forward_mode.is_decode() or fb.req_pool_indices.shape[0] != t:
        raise RuntimeError(f"strict mla: a decode graph takes one token per request, got {t}")
    pool = _req_to_token(fb)
    width = decode_graph.graph_width(pool.shape[1])
    if GRAPH.width not in (None, width):
        raise RuntimeError(f"strict mla: graph width changed from {GRAPH.width} to {width}")
    caches = _CACHES.get(
        attn.layer_id, pool, width, latent.shape[1], k8.shape[1], k8.dtype, q4.device
    )
    GRAPH.width = width  # from here on the caches stay where they are
    lat_c, k8_c, ksc_c = caches
    rows = fb.req_pool_indices.long().clamp(min=0)
    real = rows > 0
    GRAPH.flag("position", ((pos >= width) & real).sum())
    GRAPH.count("mla_rows", real.sum())
    GRAPH.count("mla_padding_rows", (~real).sum())
    p = pos.clamp(0, width - 1)
    lat_c[rows, p] = latent
    k8_c[rows, p] = k8
    ksc_c[rows, p] = ksc
    for _ in range(t):
        _bump("dsa_topk")
    return _mla_decode_rows(attn, d, q4, q8, w_eff, lat_c, k8_c, ksc_c, rows, p + 1, width)


def _strict_mla_forward(attn: Any, native: Callable[..., Any]):
    @sm.traced("mla")
    def forward(positions, hidden_states, forward_batch, zero_allocator=None, **kwargs):
        if not _on("mla"):
            return native(positions, hidden_states, forward_batch, zero_allocator, **kwargs)
        _refuse_foreign_capture("mla")
        nst = getattr(attn, "next_skip_topk", None)
        if nst:
            raise RuntimeError("strict v4 mla: next_skip_topk (top-k reuse) is not supported")
        attn._gate_hidden_states = None  # the gate is applied here, not in o_proj's wrapper
        x = hidden_states
        t = x.shape[0]
        if t == 0:
            out, _ = attn.o_proj(x.new_zeros((0, attn.num_local_heads * attn.v_head_dim)))
            return out
        d = _rollout_mla_dims(attn)
        qkv_a, _ = attn.fused_qkv_a_proj_with_mqa(x)
        q_lora = attn.q_lora_rank
        q_an, q4 = sm.mla_queries(
            x,
            lambda _v: qkv_a[:, :q_lora].contiguous(),
            attn.q_a_layernorm.weight,
            lambda v: attn.q_b_proj(v)[0],
            d,
        )
        latent = sm.mla_latent(
            x, lambda _v: qkv_a[:, q_lora:].contiguous(), attn.kv_a_layernorm.weight, d
        )
        # q_a_layernorm / kv_a_layernorm ran above as the rmsnorm seam's kernel
        # (``_C.rmsnorm_forward``) on the modules' weights, not as module calls: count them
        # where the ledger expects one call per installed norm and forward
        _bump("rmsnorm")
        _bump("rmsnorm")
        ind = attn.indexer
        wk, wproj = _indexer_weights(ind, d.idx_dim)
        q8, w_eff, k8, ksc = sm.indexer_payload(
            q_an, x, ind.wq_b.weight, wk, ind.k_norm.weight, ind.k_norm.bias, wproj, d
        )
        fb = forward_batch
        pos = positions.long()
        if GRAPH.active:
            o = _mla_graph_rows(attn, d, fb, pos, q4, q8, w_eff, latent, k8, ksc)
            out, _ = attn.o_proj(sm.mla_gated_output(o, attn.g_proj(x)[0], d))
            _bump("mla")
            return out
        pool = _req_to_token(fb)
        need = _positions_needed(attn.layer_id, fb, positions)
        lat_c, k8_c, ksc_c = _CACHES.get(
            attn.layer_id,
            pool,
            need,
            latent.shape[1],
            k8.shape[1],
            k8.dtype,
            x.device,
        )
        o = q4.new_zeros((t, d.local_heads, d.v_head))  # padding rows stay zero
        requests = _token_requests(fb, t)
        real = sum(n for _, _, n in requests)
        LAYOUT["mla_rows"] += real
        LAYOUT["mla_padding_rows"] += t - real
        if requests and all(n == 1 for _, _, n in requests):
            # decode: row b is request b's next token; every request in one pass
            rows = fb.req_pool_indices[:real].long()
            p = pos[:real]
            lat_c[rows, p] = latent[:real]
            k8_c[rows, p] = k8[:real]
            ksc_c[rows, p] = ksc[:real]
            o[:real] = _mla_decode_rows(
                attn, d, q4[:real], q8[:real], w_eff[:real], lat_c, k8_c, ksc_c, rows, p + 1, need
            )
            for _ in requests:
                _bump("dsa_topk")  # one stable top-k row per request, as in the loop below
            requests = []
        slots = fb.req_pool_indices.tolist() if requests else []
        for b, r0, n in requests:
            slot = int(slots[b])
            p = pos[r0 : r0 + n]
            lat_c[slot, p] = latent[r0 : r0 + n]
            k8_c[slot, p] = k8[r0 : r0 + n]
            ksc_c[slot, p] = ksc[r0 : r0 + n]
            s = int(p[-1].item()) + 1
            k_tab, v_tab = sm.mla_expand_kv(lat_c[slot, :s], lambda v: attn.kv_b_proj(v)[0], d)
            starts = torch.zeros(n, dtype=torch.int64, device=x.device)
            idx = sm.select_topk(
                q8[r0 : r0 + n],
                w_eff[r0 : r0 + n],
                k8_c[slot, :s],
                ksc_c[slot, :s],
                starts,
                p + 1,
                d.topk,
            )
            _bump("dsa_topk")  # the #932 stable top-k (dsa_topk_select), not SGLang's topk_func
            o[r0 : r0 + n] = sm.sparse_attention(q4[r0 : r0 + n], k_tab, v_tab, idx, scale=d.scale)
        gp, _ = attn.g_proj(x)
        gated = sm.mla_gated_output(o, gp, d)
        out, _ = attn.o_proj(gated)
        _bump("mla")
        if nst is None:
            return out
        return out, None

    return forward


def _install_mla(model: torch.nn.Module) -> int:
    from sglang.srt.models.kimi_k3 import KimiK3MLAAttention

    n = 0
    for module in model.modules():
        if isinstance(module, KimiK3MLAAttention) and getattr(module, "indexer", None) is not None:
            if not hasattr(module.forward, _PATCHED):
                native = module.forward
                fwd = _strict_mla_forward(module, native)
                setattr(fwd, _PATCHED, native)
                module.forward = fwd
            n += 1
    return n


# --------------------------------------------------------------------------- install


def install_class_hooks(ctx: Any, seams: tuple[str, ...]) -> None:
    """Before weights load: class-level patches and the raw-MXFP4 keep."""
    activate(ctx)
    if {"gemm", "mla", "moe", "lm_head"} & set(seams):
        sm.require_gemm()
    if "gemm" in seams:
        _install_gemm()
        _install_dense_lora()
    if "lm_head" in seams:
        _install_lm_head()
    if "moe" in seams:
        _install_mxfp4_raw_keep()
    if "tp_reduce" in seams or "moe" in seams:
        _check_ar_fusion_off()
    if set(V4_SEAMS) & set(seams):
        # check_raw_bytes: close the last eager forward's device reads before recording
        decode_graph.install(_patch, check_raw_bytes)


def install_model_seams(model: torch.nn.Module, ctx: Any, seams: tuple[str, ...]) -> dict[str, int]:
    """After weights load: instance patches (idempotent)."""
    counts: dict[str, int] = {}
    if "tp_reduce" in seams:
        counts["tp_reduce"] = _install_tp_reduce()
        _install_dp_rows()
    if "gemm" in seams:
        mark_row_lora_modes(model)
    if "mla" in seams:
        counts["mla"] = _install_mla(model)
    if "moe" in seams:
        _install_moe_lora_wrapper()
        counts["moe"] = sum(
            _install_moe_block(m) for m in model.modules() if hasattr(m, "_reduce_latent")
        )
    for seam, n in counts.items():
        ctx.ledger.installed[seam] = n
    return counts


__all__ = ["V4_SEAMS", "activate", "install_class_hooks", "install_model_seams"]
