# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Kimi-K3.1 full-strict arithmetic shared by the Miles Megatron trainer and the SGLang rollout.

ARITH ``v4`` binds the seams that ``v1``-``v3`` leave native on both sides: every dense / LoRA-base
GEMM, the TP reductions, the MLA + DSA attention block (projections, indexer, top-2048, sparse
attention, output gate), the latent-MoE block (router weights, MXFP4 experts, slot combine) and the
LM-head GEMM. Both bindings call the functions below, so a trainer row and a rollout row run the
same arithmetic by construction; nothing here depends on the framework.

ARITH ``v5`` is ``v4`` with one operator changed, the BF16 GEMM (:func:`gemm_impl`): quack instead
of det_gemm, see :func:`quack_linear`.

The operators are the ones the item 29 full-checkpoint chain (#1040, ``PortableStrictOps``) runs
bitwise on Blackwell, copied here unchanged so that this module does not import validation code:

* GEMM: ``_C.det_gemm_fwd_rhs_transposed``, the item 31 midpoint K-tree (32-wide FP32 leaves, BF16
  tree nodes); ``K > 32768`` is split into the canonical power-of-two chunks and merged with the
  fixed tree. Each output element depends only on its row and the weight (M-invariant), so a packed
  trainer batch and a decode batch give the same row bits.
* TP reduction: rank-ordered partials gathered by NCCL (exact transport) and summed with the item 31
  fixed tree (FP32 add, BF16 rounding per node). It equals ``DeterministicCollective.all_reduce``
  (item 31 checks the two bit for bit) and, for a row-parallel GEMM whose K slice is a subtree of
  the midpoint tree, the TP1 GEMM.
* DSA indexer: the DeepGEMM ``fp8_mqa_logits`` formula on the per-token FP8 payload, FP32 with fixed
  trees; each ``(query, key)`` logit is a pure function of that query and that key.
* Sparse attention: FP32, fixed slot order (the stable top-2048 order), fixed reduction trees, per
  query row.
* MoE: exact MXFP4 -> BF16 dequantization, det-GEMM expert MLP with the SiTU-GLU kernel, combine in
  router slot order in FP32 with one BF16 rounding.

Backward passes are autograd-correct but not strict: the trainer/rollout comparison is a forward
of the same weights, and LoRA updates are synced to the rollout, so only the forward has to match.
"""

from __future__ import annotations

import dataclasses
import functools
import math
import os
from typing import Any, Callable, NamedTuple, Optional, Sequence

import torch
import torch.distributed as dist
from torch import Tensor

# --------------------------------------------------------------------------- identities

GEMM_PROFILE = "k31-det-gemm-midpoint-ktree-v1+canonical-k-chunks"
TP_REDUCE_PROFILE = "k31-tp-fixed-tree-bf16-v1"
INDEXER_PROFILE = "k31-indexer-fp8-payload-tree-fp32-v1"
SPARSE_ATTN_PROFILE = "k31-sparse-attn-tree-fp32-v1"
MLA_PROFILE = "k31-mla-nonabsorbed-gated-v1"
MOE_PROFILE = "k31-moe-mxfp4-lut-det-gemm-slot-combine-v1"

#: det_gemm TMA kernel limits (item 31): 32-wide K leaves, tree depth 10.
K_TREE_LEAF = 32
DET_GEMM_TMA_MAX_K = K_TREE_LEAF * (1 << 10)
#: output columns per tile of the same kernel (its scalar fallback has other bits)
DET_GEMM_COL_TILE = 64
#: finest TP the canonical K chunking supports (MLP rows under quack: :func:`mlp_row_slices`)
CANONICAL_TP = 8
FP8_MAX = 448.0
#: K3.1 SiTU-GLU constants (``activation_situ_beta`` / ``activation_situ_linear_beta``)
SITU_BETA = 4.0
#: K3.1 ``rms_norm_eps`` (MLA q/kv latent norms, routed-expert norm) and the indexer key
#: LayerNorm eps, pinned by the profile on both sides
RMS_EPS = 1e-5
INDEXER_K_NORM_EPS = 1e-6
SITU_LINEAR_BETA = 25.0


#: ``RL_KERNEL_KIMI_K31_NVTX=1``: NVTX ranges on the strict blocks, for a profiler. Read at import.
NVTX = os.environ.get("RL_KERNEL_KIMI_K31_NVTX") == "1"


def traced(name: str) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """An NVTX range ``k31.<name>`` around the call when :data:`NVTX` is on, else nothing."""

    def wrap(fn: Callable[..., Any]) -> Callable[..., Any]:
        if not NVTX:
            return fn

        @functools.wraps(fn)
        def ranged(*args: Any, **kwargs: Any) -> Any:
            torch.cuda.nvtx.range_push(f"k31.{name}")
            try:
                return fn(*args, **kwargs)
            finally:
                torch.cuda.nvtx.range_pop()

        return ranged

    return wrap


# --------------------------------------------------------------------------- reductions


def tree_sum(x: Tensor, dim: int) -> Tensor:
    """Sum over ``dim`` with a fixed pairwise tree (zero padded to a power of two).

    Elementwise IEEE adds only: the result depends on the element order along ``dim``, never on
    the batch size, chunking or launch shape (#961 / #1040 ``tree_sum``).
    """
    n = x.shape[dim]
    m = 1 << max(0, (n - 1).bit_length())
    if m != n:
        pad = list(x.shape)
        pad[dim] = m - n
        x = torch.cat([x, x.new_zeros(pad)], dim=dim)
    while m > 1:
        m //= 2
        x = x.narrow(dim, 0, m) + x.narrow(dim, m, m)
    return x.squeeze(dim)


def _needs_grad(*tensors: Optional[Tensor]) -> bool:
    return torch.is_grad_enabled() and any(t is not None and t.requires_grad for t in tensors)


def _forward_only(name: str, *tensors: Optional[Tensor]) -> None:
    """Autograd does not see an extension kernel: its output is cut from the graph, and whatever
    is below gets no gradient, without an error. So a kernel without a backward refuses."""
    if _needs_grad(*tensors):
        raise RuntimeError(f"strict Kimi-K3.1: the kernel of {name} has no backward")


class _FixedTreeFn(torch.autograd.Function):
    """The kernel of :func:`fixed_tree`. The gradient of a sum is the same for every part, as in
    autograd through :func:`fixed_tree_reference`."""

    @staticmethod
    def forward(ctx, *parts: Tensor) -> Tensor:  # type: ignore[override]
        from rl_engine.backends.extension import _C

        ctx.parts = len(parts)
        return _C.k31_fixed_tree(list(parts), None)

    @staticmethod
    def backward(ctx, dy: Tensor):  # type: ignore[override]
        return (dy,) * ctx.parts


def fixed_tree(parts: Sequence[Tensor], live: Optional[Tensor] = None) -> Tensor:
    """:func:`fixed_tree_reference`, in one CUDA kernel for 2 to 32 BF16 parts on a GPU. With
    ``live`` (one int32 on the device) the rows from there on are not needed and may stay
    unwritten (forward only)."""
    if len(parts) in (2, 4, 8, 16, 32) and all(
        p.is_cuda and p.dtype == torch.bfloat16 for p in parts
    ):
        if live is None and _needs_grad(*parts):
            return _FixedTreeFn.apply(*parts)
        from rl_engine.backends.extension import _C

        _forward_only("fixed_tree", *parts)
        return _C.k31_fixed_tree(list(parts), live)
    return fixed_tree_reference(parts)


def fixed_tree_reference(parts: Sequence[Tensor]) -> Tensor:
    """Rank-ordered balanced tree, FP32 add + output-dtype rounding at each node (item 31)."""
    level = list(parts)
    if len(level) & (len(level) - 1):
        raise ValueError(f"fixed tree needs a power-of-two number of parts, got {len(level)}")
    while len(level) > 1:
        level = [
            (level[i].float() + level[i + 1].float()).to(level[i].dtype)
            for i in range(0, len(level), 2)
        ]
    return level[0]


# --------------------------------------------------------------------------- GEMM


@functools.lru_cache(maxsize=None)
def gemm_impl() -> str:
    """``det`` (ARITH ``v4``) or ``quack`` (``v5``): the GEMM behind every function below."""
    from rl_engine.integrations.common import kimi_k31_strict_env as env

    return env.gemm_impl()


@functools.lru_cache(maxsize=None)
def mlp_row_slices() -> int:
    """Canonical K slices of an MLP ``down_proj`` (dense MLP, shared experts) under quack: the only
    row-parallel GEMMs SGLang shards over its whole TP group, which may be larger than 8."""
    from rl_engine.integrations.common import kimi_k31_strict_env as env

    return env.mlp_row_slices()


def k_slices(world: int, total: int = CANONICAL_TP) -> int:
    """Canonical K slices, of ``total``, one rank holds of a GEMM whose K is sharded over ``world``
    ranks (1: this rank has the whole K)."""
    if world < 1 or total % world:
        raise ValueError(
            f"TP {world} does not divide the canonical {total} K slices"
            " (for an MLP down_proj, see RL_KERNEL_KIMI_K31_MLP_ROW_SLICES)"
        )
    return total // world


def row_slices(world: int, mlp: bool = False) -> int:
    """``slices`` of a row-parallel GEMM over ``world`` ranks for the functions below: its canonical
    K slices under quack (:func:`quack_linear`), 1 under det_gemm, whose K shards are subtrees.
    ``mlp``: the GEMM is an MLP ``down_proj`` or its adapter's ``A`` (:func:`mlp_row_slices`)."""
    if gemm_impl() != "quack":
        return 1
    return k_slices(world, mlp_row_slices() if mlp else CANONICAL_TP)


def canonical_k_chunks(k: int) -> int:
    """Fewest power-of-two K chunks that keep every chunk on the TMA route (item 31)."""
    chunks = 1
    while k // chunks > DET_GEMM_TMA_MAX_K:
        chunks *= 2
    if chunks > CANONICAL_TP or k % (chunks * K_TREE_LEAF):
        raise ValueError(f"K={k} has no canonical chunking within {CANONICAL_TP}")
    return chunks


def pad_columns(w: Tensor) -> Tensor:
    """``w [..., N, K]`` with zero output columns up to a whole tile, where the tile kernel runs.

    det_gemm takes the tile kernel only for ``N % 64 == 0`` and the scalar one otherwise, and
    their bits differ. The two sides do not call with the same N: SGLang computes the KDA
    ``f_a`` (128 columns) and ``b`` (12 per rank) projections as one 144-column GEMM (padded to
    a multiple of 8), Miles ``f_a`` alone. Padding makes the kernel, hence a column's bits,
    independent of which columns
    share the call."""
    short = -w.shape[-2] % DET_GEMM_COL_TILE
    if not short or not w.is_cuda or group_row_tile() == 1:
        return w
    return torch.nn.functional.pad(w, (0, 0, 0, short))


def det_tree_linear(x: Tensor, w: Tensor) -> Tensor:
    """``x [M, K] @ w [N, K]^T`` (BF16 in, BF16 out) through the det_gemm K-tree."""
    from rl_engine.backends.extension import _C

    if x.dtype != torch.bfloat16 or w.dtype != torch.bfloat16:
        raise TypeError(f"det_tree_linear takes BF16, got {x.dtype} x {w.dtype}")
    x = x.contiguous()
    w = w.contiguous()
    if x.shape[0] == 0:
        return x.new_empty((0, w.shape[0]))
    if x.shape[1] % K_TREE_LEAF:
        # odd K (none in K3.1's BF16 GEMMs): zero padding adds +0.0 leaves, same on both sides
        pad = K_TREE_LEAF - x.shape[1] % K_TREE_LEAF
        x = torch.nn.functional.pad(x, (0, pad))
        w = torch.nn.functional.pad(w, (0, pad))
    n = w.shape[0]
    w = pad_columns(w)
    chunks = canonical_k_chunks(x.shape[1])
    if chunks == 1:
        y = _C.det_gemm_fwd_rhs_transposed(x, w)
        return y if w.shape[0] == n else y[:, :n].contiguous()
    width = x.shape[1] // chunks
    parts = [
        _C.det_gemm_fwd_rhs_transposed(
            x[:, i * width : (i + 1) * width].contiguous(),
            w[:, i * width : (i + 1) * width].contiguous(),
        )
        for i in range(chunks)
    ]
    y = fixed_tree(parts)
    return y if w.shape[0] == n else y[:, :n].contiguous()


#: K -> parts a quack GEMM of that K is cut into; any other K runs as one ascending accumulation.
#: Fixed by the contract, never tuned per batch: the split changes the bits. K3.1's hidden size is
#: the one K where a split pays off (few rows leave most of the GPU idle without it).
QUACK_K_SPLIT = {7168: 4}
#: quack takes only output widths that are a multiple of this
QUACK_COL_MULTIPLE = 8
QUACK_ALIGN = 16  # bytes: the address of the group offsets, which quack checks


def quack_split(k: int) -> int:
    return QUACK_K_SPLIT.get(k, 1)


def _quack_gemm(x: Tensor, w: Tensor, split: int, cu_seqlens_m: Optional[Tensor] = None) -> Tensor:
    """One quack call, BF16 out. ``tuned=False`` and an explicit ``split_k``: nothing is measured or
    chosen at run time. The parts of a split are kept in FP32 and added in ascending order by a
    second kernel (``SEPARATE``), so the result does not depend on their arrival."""
    from quack.gemm_interface import SplitKMode, gemm

    if cu_seqlens_m is not None:
        return gemm(
            x, w.mT, out_dtype=torch.bfloat16, cu_seqlens_m=cu_seqlens_m, tuned=False, split_k=1
        )
    return gemm(
        x,
        w.mT,
        out_dtype=torch.bfloat16,
        tuned=False,
        split_k=split,
        split_k_mode=SplitKMode.SEPARATE,
    )


def _dense_rows(t: Tensor) -> Tensor:
    """``t`` itself if quack can read it in place (dense rows, every other stride a positive
    multiple of 16 elements), else a contiguous copy."""
    if t.stride(-1) == 1 and all(s > 0 and s % 16 == 0 for s in t.stride()[:-1]):
        return t
    return t.contiguous()


def _quack_operands(x: Tensor, w: Tensor, slices: int) -> tuple[Tensor, Tensor, int]:
    """Operands with dense rows and the output width quack takes, and the K of one slice."""
    if x.dtype != torch.bfloat16 or w.dtype != torch.bfloat16:
        raise TypeError(f"the quack GEMM takes BF16, got {x.dtype} x {w.dtype}")
    k = x.shape[-1]
    if w.shape[-1] != k:
        raise ValueError(f"K differs: x {tuple(x.shape)}, w {tuple(w.shape)}")
    if slices < 1 or k % slices:
        raise ValueError(f"K={k} has no {slices} equal slices")
    pad_n = -w.shape[-2] % QUACK_COL_MULTIPLE
    if pad_n:
        w = torch.nn.functional.pad(w, (0, 0, 0, pad_n))
    return _dense_rows(x), _dense_rows(w), k // slices


def quack_linear(x: Tensor, w: Tensor, slices: int = 1) -> Tensor:
    """``x [M, K] @ w [N, K]^T`` (BF16 in, BF16 out) through quack.

    Each element depends only on its row of ``x``, its row of ``w`` and K: not on which rows or
    columns share the call. Unlike the det_gemm K-tree, a K shard is *not* a subtree of the full
    GEMM, so TP independence is part of the call: a row-parallel GEMM is defined as
    :data:`CANONICAL_TP` equal K slices (an MLP ``down_proj``: :func:`mlp_row_slices`), each
    rounded to BF16, added with :func:`fixed_tree`. A rank holding ``slices`` of them returns their
    subtree and the TP reduction continues it, so every TP size that divides the slices gives the
    same bits, and a TP equal to them is one plain call per rank. ``slices=1`` is a
    GEMM with the whole K on the rank (replicated or column-parallel), or one slice."""
    n = w.shape[0]
    if x.shape[0] == 0:
        return x.new_empty((0, n))
    x, w, width = _quack_operands(x, w, slices)
    parts = [
        _quack_gemm(
            x[:, i * width : (i + 1) * width],
            w[:, i * width : (i + 1) * width],
            quack_split(width),
        )
        for i in range(slices)
    ]
    y = fixed_tree(parts)
    return y if y.shape[1] == n else y[:, :n].contiguous()


def _group_offsets(row_group: Tensor, groups: int) -> Tensor:
    """First row of every group (and the end) of an ascending ``row_group``. No host sync."""
    count = torch.zeros(groups + 1, dtype=torch.int32, device=row_group.device)
    one = torch.ones((), dtype=torch.int32, device=row_group.device).expand(row_group.shape[0])
    count.scatter_add_(0, row_group.long() + 1, one)
    return count.cumsum(0).to(torch.int32)


def _quack_grouped(x: Tensor, w: Tensor, row_group: Tensor, slices: int) -> Tensor:
    """:func:`det_grouped_linear` on quack: one call over ragged groups (empty ones allowed).
    ``row_group`` is ascending. No host sync."""
    if x.shape[0] == 0:
        return x.new_empty((0, w.shape[1]))
    return _quack_ragged(x, w, _group_offsets(row_group, w.shape[0]), slices, None)


def _quack_ragged(x: Tensor, w: Tensor, cu: Tensor, slices: int, live: Optional[Tensor]) -> Tensor:
    """Rows ``cu[g] : cu[g + 1]`` of ``x`` times ``w[g]``. The K slices go to quack as strided
    views, as in :func:`quack_linear`: a copy per slice would move all of ``w`` once more, which
    cost more than the GEMMs."""
    n = w.shape[1]
    x, w, width = _quack_operands(x, w, slices)
    if quack_split(width) != 1:
        raise ValueError(f"grouped quack GEMM: K={width} is split, which a grouped call cannot do")
    if cu.data_ptr() % QUACK_ALIGN:  # a view: one pass over some of the groups
        cu = cu.clone()
    parts = [
        _quack_gemm(
            x[:, i * width : (i + 1) * width],
            w[:, :, i * width : (i + 1) * width],
            1,
            cu,
        )
        for i in range(slices)
    ]
    y = fixed_tree(parts, live)
    return y if y.shape[1] == n else y[:, :n].contiguous()


def _base_linear(x: Tensor, w: Tensor, slices: int) -> Tensor:
    """The contract's GEMM. The det_gemm K-tree needs no ``slices``: its K shards are subtrees."""
    if gemm_impl() == "quack":
        return quack_linear(x, w, slices)
    return det_tree_linear(x, w)


class _StrictLinearFn(torch.autograd.Function):
    """Forward: the contract's GEMM. Backward: plain autograd math (not strict)."""

    @staticmethod
    def forward(ctx, x: Tensor, w: Tensor, slices: int) -> Tensor:
        ctx.save_for_backward(x, w)
        shape = x.shape
        y = _base_linear(x.reshape(-1, shape[-1]), w, slices)
        return y.reshape(*shape[:-1], w.shape[0])

    @staticmethod
    def backward(ctx, dy: Tensor):  # type: ignore[override]
        x, w = ctx.saved_tensors
        dx = dw = None
        dy2 = dy.reshape(-1, dy.shape[-1]).to(w.dtype)
        if ctx.needs_input_grad[0]:
            dx = (dy2 @ w).reshape(x.shape).to(x.dtype)
        if ctx.needs_input_grad[1]:
            dw = (dy2.t() @ x.reshape(-1, x.shape[-1]).to(w.dtype)).to(w.dtype)
        return dx, dw, None


@functools.lru_cache(maxsize=None)
def group_row_tile() -> int:
    """Rows each group of :func:`det_grouped_linear` is padded to. The SM90 kernel needs whole
    128-row tiles; every other kernel takes any row count, and padding would only be computed
    and thrown away. Rows never mix, so the padding changes no bit."""
    if gemm_impl() == "quack" or not torch.cuda.is_available():
        return 1
    from rl_engine.backends.extension import _C

    return int(_C.det_gemm_group_row_tile())


@functools.lru_cache(maxsize=None)
def gemm_kernel() -> str:
    """The kernel behind this process's det-GEMMs (recorded in both readbacks): its bits are part
    of the v4 contract, and an extension built without the tile kernel has other bits. For quack
    the package version is named: both sides must run the same one."""
    if not torch.cuda.is_available():
        return "cpu"
    if gemm_impl() == "quack":
        from importlib.metadata import version

        split = ",".join(f"k{k}/{s}" for k, s in sorted(QUACK_K_SPLIT.items()))
        return f"quack-{version('quack-kernels')}+split-{split}+column-pad{QUACK_COL_MULTIPLE}"
    if group_row_tile() > 1:
        return f"mma-tile-{group_row_tile()}x{DET_GEMM_COL_TILE}x{K_TREE_LEAF}+column-pad"
    return "scalar-ktree"


@functools.lru_cache(maxsize=None)
def require_tile_gemm() -> None:
    """Refuse a v4 run whose extension lacks the tile kernel on a GPU that has it (H100, B200).

    The scalar fallback is as deterministic, but its bits differ and it is 4-24x slower on many
    rows; without this check a forgotten build flag would change the results silently."""
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 9:
        return
    if gemm_kernel() == "scalar-ktree":
        raise RuntimeError(
            "strict Kimi-K3.1 v4 needs the tile det-GEMM: rebuild rl_engine._C with "
            "KERNEL_ALIGN_DET_GEMM_SM90=1 (H100 and B200); refusing the scalar fallback"
        )


@functools.lru_cache(maxsize=None)
def require_gemm() -> None:
    """Refuse a full-strict run whose GEMM cannot run as the contract fixes it (fail closed)."""
    if gemm_impl() == "det":
        require_tile_gemm()
        return
    if not torch.cuda.is_available():
        return
    if torch.cuda.get_device_capability()[0] < 9:
        raise RuntimeError("strict Kimi-K3.1 v5: the quack GEMM is checked on H100 / B200 only")
    try:
        from quack.gemm_interface import SplitKMode, gemm  # noqa: F401

        SplitKMode.SEPARATE  # noqa: B018 - older quack has no ordered split
    except (ImportError, AttributeError) as exc:
        raise RuntimeError(
            f"strict Kimi-K3.1 v5 needs quack-kernels with SplitKMode.SEPARATE (0.6.5): {exc}"
        ) from exc


@traced("grouped_gemm")
def det_grouped_linear(x: Tensor, w: Tensor, row_group: Tensor, slices: int = 1) -> Tensor:
    """Row ``r`` of ``x [R, K]`` times ``w[row_group[r]] [N, K]^T`` (BF16 in / out).

    ``R`` is a multiple of :func:`group_row_tile` and every tile of that many rows belongs to
    one group (callers pad each group). Each row has the bits of :func:`det_tree_linear` on its
    group's rows: the CUDA kernel is the det-GEMM with a per-group B offset, and its kernel
    choice mirrors the plain call. Off the GPU it is that per-group loop. Under ``v5`` both are
    quack, and ``slices`` is :func:`quack_linear`'s."""
    if x.dtype != torch.bfloat16 or w.dtype != torch.bfloat16:
        raise TypeError(f"det_grouped_linear takes BF16, got {x.dtype} x {w.dtype}")
    quack = gemm_impl() == "quack"
    if quack and x.is_cuda:
        return _quack_grouped(x, w, row_group, slices)
    if not quack and (x.shape[1] % K_TREE_LEAF or canonical_k_chunks(x.shape[1]) != 1):
        raise ValueError(f"det_grouped_linear: K={x.shape[1]} needs the single-chunk K-tree")
    if not x.is_cuda:
        out = x.new_empty((x.shape[0], w.shape[1]))
        groups, runs = torch.unique_consecutive(row_group, return_counts=True)
        r0 = 0
        for g, n in zip(groups.tolist(), runs.tolist()):
            out[r0 : r0 + n] = _base_linear(x[r0 : r0 + n], w[g], slices)
            r0 += n
        return out
    from rl_engine.backends.extension import _C

    n = w.shape[1]
    w = pad_columns(w)
    y = _C.det_gemm_grouped_rhs_transposed(
        x.contiguous(), w.contiguous(), row_group.to(torch.int32)
    )
    return y if w.shape[1] == n else y[:, :n].contiguous()


@traced("grouped_gemm")
def ragged_linear(x: Tensor, w: Tensor, offsets: Tensor, slices: int = 1) -> Tensor:
    """:func:`det_grouped_linear` for ``v5`` with the groups given as int32 ``offsets [G + 1]``:
    rows ``offsets[g] : offsets[g + 1]`` of ``x`` times ``w[g]``. Rows outside of every group are
    neither read nor written, so a CUDA graph with room for all rows only pays for the ones it
    has."""
    if gemm_impl() != "quack":
        raise RuntimeError("ragged_linear is an ARITH v5 (quack) path")
    if x.dtype != torch.bfloat16 or w.dtype != torch.bfloat16:
        raise TypeError(f"ragged_linear takes BF16, got {x.dtype} x {w.dtype}")
    if offsets.dtype != torch.int32 or offsets.shape != (w.shape[0] + 1,):
        raise ValueError(f"ragged_linear: {w.shape[0]} groups need as many int32 offsets plus one")
    return _quack_ragged(x, w, offsets, slices, offsets[-1:])


def _grouped_input_grad(dy: Tensor, w: Tensor, row_group: Tensor) -> Tensor:
    """``dy[r] @ w[row_group[r]]``: the input gradient of a grouped GEMM (plain math, not strict).
    ``w [G, N, K]``, rows ascending by group."""
    if dy.is_cuda and gemm_impl() == "quack" and dy.shape[0]:
        k = w.shape[-1]
        rhs = torch.nn.functional.pad(w, (0, -k % QUACK_COL_MULTIPLE)).contiguous()
        cu = _group_offsets(row_group, w.shape[0])
        return _quack_gemm(dy.contiguous(), rhs.mT, 1, cu)[:, :k]
    out = dy.new_empty((dy.shape[0], w.shape[-1]))
    groups, runs = torch.unique_consecutive(row_group, return_counts=True)
    r0 = 0
    for g, n in zip(groups.tolist(), runs.tolist()):
        out[r0 : r0 + n] = dy[r0 : r0 + n] @ w[g]
        r0 += n
    return out


def _grouped_weight_grad(dy: Tensor, x: Tensor, counts: Sequence[int]) -> Tensor:
    """``[G, N, K]``: ``dy_g^T x_g`` over the ``counts[g]`` consecutive rows of each group (plain
    math, not strict). Groups of similar size share one batched GEMM, padded with zero rows."""
    out = dy.new_zeros((len(counts), dy.shape[1], x.shape[1]))
    buckets: dict[int, list[int]] = {}
    starts, r0 = [], 0
    for g, n in enumerate(counts):
        starts.append(r0)
        r0 += n
        if n:
            buckets.setdefault((n - 1).bit_length(), []).append(g)
    if r0 != dy.shape[0]:
        raise ValueError(f"group sizes sum to {r0}, not to {dy.shape[0]} rows")
    for members in buckets.values():
        size = torch.tensor([counts[g] for g in members], device=dy.device)
        first = torch.tensor([starts[g] for g in members], device=dy.device)
        step = torch.arange(max(counts[g] for g in members), device=dy.device)
        used = step[None, :] < size[:, None]
        rows = torch.where(used, first[:, None] + step[None, :], 0)
        dy_g = dy[rows].masked_fill_(~used[..., None], 0)
        out[torch.tensor(members, device=dy.device)] = torch.bmm(dy_g.mT, x[rows])
    return out


class _GroupedLinearFn(torch.autograd.Function):
    """Forward: :func:`det_grouped_linear`. Backward: plain autograd math (not strict)."""

    @staticmethod
    def forward(ctx, x: Tensor, w: Tensor, row_group: Tensor, counts, slices: int) -> Tensor:
        ctx.save_for_backward(x, w, row_group)
        ctx.counts = counts
        return det_grouped_linear(x, w, row_group, slices)

    @staticmethod
    def backward(ctx, dy: Tensor):  # type: ignore[override]
        x, w, row_group = ctx.saved_tensors
        dy = dy.to(w.dtype)
        dx = _grouped_input_grad(dy, w, row_group) if ctx.needs_input_grad[0] else None
        dw = _grouped_weight_grad(dy, x, ctx.counts) if ctx.needs_input_grad[1] else None
        return dx, dw, None, None, None


class _FrozenGroupedLinearFn(torch.autograd.Function):
    """:class:`_GroupedLinearFn` for frozen weights made by ``weights()``. They are made again in
    the backward instead of being kept: a layer's BF16 experts are gigabytes."""

    @staticmethod
    def forward(ctx, x: Tensor, weights, row_group: Tensor, slices: int) -> Tensor:
        ctx.save_for_backward(row_group)
        ctx.weights = weights
        return det_grouped_linear(x, weights(), row_group, slices)

    @staticmethod
    def backward(ctx, dy: Tensor):  # type: ignore[override]
        (row_group,) = ctx.saved_tensors
        w = ctx.weights()
        return _grouped_input_grad(dy.to(w.dtype), w, row_group), None, None, None


class _TakeRowsFn(torch.autograd.Function):
    """``x[tok]``; the gradient sums the rows of a token in slot order, one slot at a time, in FP32.
    A token repeats across slots but not within one, so no two GPU threads add to one row and the
    gradient is reproducible."""

    @staticmethod
    def forward(ctx, x: Tensor, tok: Tensor, slot: Tensor, slots: int) -> Tensor:
        ctx.save_for_backward(tok, slot)
        ctx.tokens, ctx.slots = x.shape[0], slots
        return x[tok]

    @staticmethod
    def backward(ctx, dy: Tensor):  # type: ignore[override]
        tok, slot = ctx.saved_tensors
        order = torch.sort(slot, stable=True).indices
        dx = torch.zeros((ctx.tokens, dy.shape[1]), dtype=torch.float32, device=dy.device)
        for rows in order.split(torch.bincount(slot, minlength=ctx.slots).tolist()):
            dx.index_add_(0, tok[rows], dy[rows].float())
        return dx.to(dy.dtype), None, None, None


@traced("gemm")
def strict_linear(x: Tensor, w: Tensor, bias: Optional[Tensor] = None, slices: int = 1) -> Tensor:
    """``F.linear`` with the contract's GEMM forward on any leading shape (BF16). A row-parallel
    GEMM (its K sharded over TP) passes ``slices=row_slices(tp)``."""
    x_dtype = x.dtype
    if x.dtype != torch.bfloat16:
        x = x.to(torch.bfloat16)
    if w.dtype != torch.bfloat16:
        w = w.to(torch.bfloat16)
    if torch.is_grad_enabled() and (x.requires_grad or w.requires_grad):
        y = _StrictLinearFn.apply(x, w, slices)
    else:
        shape = x.shape
        y = _base_linear(x.reshape(-1, shape[-1]), w, slices).reshape(*shape[:-1], w.shape[0])
    if bias is not None:
        y = y + bias.to(y.dtype)
    return y if x_dtype == torch.bfloat16 else y.to(x_dtype)


# --------------------------------------------------------------------------- TP reduction


def _gather_rank_ordered(t: Tensor, group: Any) -> Tensor:
    world = dist.get_world_size(group)
    out = t.new_empty((world, *t.shape))
    dist.all_gather_into_tensor(out, t.contiguous(), group=group)  # type: ignore[attr-defined]
    return out


#: bound on the gathered bytes per call; rows are independent so chunking changes no bit
TP_REDUCE_CHUNK_BYTES = 256 * 1024 * 1024
#: From these sizes on :func:`tp_tree_all_reduce` exchanges blocks instead of gathering every rank.
#: B200: 117 MB gathered over 32 ranks 0.88 -> 0.63 ms, 235 MB over 8 ranks 0.46 -> 0.20 ms;
#: 29 MB over 8 ranks gained nothing.
TP_EXCHANGE_MIN_BYTES = 64 * 1024 * 1024
TP_EXCHANGE_MIN_WORLD = 8


def _exchange_tree(flat: Tensor, group: Any, world: int) -> Tensor:
    """The fixed tree over the ranks of 1-D ``flat``, ``numel`` divisible by ``world``: rank ``b``
    receives everyone's block ``b``, adds it up in rank order, and the results are gathered.
    Elementwise, so the bits are those of gathering everything, for ``2 / world`` of the traffic."""
    # bytes: every backend can move them, whatever it knows about BF16
    got = torch.empty_like(flat)
    dist.all_to_all_single(got.view(torch.uint8), flat.view(torch.uint8), group=group)
    mine = fixed_tree(got.view(world, -1).unbind(0)).contiguous()
    out = torch.empty_like(flat)
    dist.all_gather_into_tensor(  # type: ignore[attr-defined]
        out.view(torch.uint8), mine.view(torch.uint8), group=group
    )
    return out


@traced("tp_reduce")
def tp_tree_all_reduce(partial: Tensor, group: Any) -> Tensor:
    """Sum of every TP rank's ``partial`` with the item 31 fixed tree (forward only)."""
    if group is None or dist.get_world_size(group) == 1:
        return partial
    world = dist.get_world_size(group)
    flat = partial.reshape(-1, partial.shape[-1]) if partial.dim() > 1 else partial.view(1, -1)
    if (
        world >= TP_EXCHANGE_MIN_WORLD
        and flat.numel() % world == 0
        and flat.numel() * flat.element_size() * world >= TP_EXCHANGE_MIN_BYTES
    ):
        return _exchange_tree(flat.contiguous().view(-1), group, world).view(partial.shape)
    rows = flat.shape[0]
    row_bytes = max(1, flat.shape[1] * flat.element_size() * world)
    step = max(1, TP_REDUCE_CHUNK_BYTES // row_bytes)
    if 0 < rows <= step:
        return fixed_tree(_gather_rank_ordered(flat, group).unbind(0)).view(partial.shape)
    out = torch.empty_like(flat)
    for i in range(0, max(rows, 1), step):
        j = min(rows, i + step)
        if j <= i:
            break
        parts = _gather_rank_ordered(flat[i:j], group)
        out[i:j] = fixed_tree(list(parts.unbind(0)))
    return out.view(partial.shape)


@traced("tp_reduce")
def one_owner_all_reduce(partial: Tensor, group: Any, positive: bool = False) -> Tensor:
    """:func:`tp_tree_all_reduce` for BF16 values that at most one rank holds and every other rank
    has as zero (forward only): the same bits without gathering ``world`` copies.

    With one non-zero part the fixed tree only copies it (``x + 0`` is exact) and turns ``-0`` into
    ``+0``. Here the sign of zero is cleared first and the raw bits are summed as integers, so all
    other ranks add 0 and no floating-point rule of the collective (rounding, subnormals) matters.
    ``positive``: ``partial`` has no ``-0`` (:func:`scatter_rows`) and may be overwritten.
    """
    if group is None or dist.get_world_size(group) == 1:
        return partial
    if partial.dtype != torch.bfloat16 or partial.numel() % 2:
        raise ValueError(
            f"one_owner_all_reduce: an even number of BF16 values, got {partial.numel()} of "
            f"{partial.dtype}"
        )
    out = partial.reshape(-1)
    if not positive:
        out = out + 0.0  # a new tensor; -0 + 0 = +0
    dist.all_reduce(out.view(torch.int32), group=group)  # NCCL has no 16-bit integers
    return out.view(partial.shape)


@dataclasses.dataclass(frozen=True)
class DPRows:
    """How rows gathered over attention DP lie on the TP ranks: ``groups`` DP groups of ``size``
    consecutive ranks, each with the same number of rows, ordered by group.

    A rank only needs its own group's rows of a reduction. It completes one block of them, block
    ``rank`` of ``size * groups``, and the ranks of its group then exchange their blocks. The
    reduction runs in two hops: over the ranks of a DP group, then over the DP groups. Both are
    subtrees of the fixed tree over all ranks (powers of two, consecutive ranks), so the bits are
    those of :func:`tp_tree_all_reduce`."""

    dp: Any  #: process group of this rank's DP group
    across: Any  #: process group of the ranks with this rank's index in every DP group
    size: int
    groups: int
    index: int  #: in the DP group
    group: int  #: of the DP groups

    def fits(self, rows: int) -> bool:
        return rows > 0 and rows % (self.size * self.groups) == 0

    def block(self, rows: int) -> slice:
        """The rows this rank completes."""
        n = rows // (self.size * self.groups)
        at = (self.group * self.size + self.index) * n
        return slice(at, at + n)

    def by_index(self, x: Tensor) -> Tensor:
        """Rows ``x [T, ...]`` in the order the first hop sends them: ``[size, groups, T / (size *
        groups), ...]``."""
        n = x.shape[0] // (self.size * self.groups)
        return x.view(self.groups, self.size, n, *x.shape[1:]).transpose(0, 1).contiguous()


def _owner_hop(x: Tensor, group: Any) -> Tensor:
    """Block ``rank`` of ``x [world, ...]`` summed over the ranks as integers."""
    if x.shape[0] == 1:
        return x[0]
    out = torch.empty_like(x[0])
    dist.reduce_scatter_tensor(  # type: ignore[attr-defined]
        out.view(-1).view(torch.int32), x.view(-1).view(torch.int32), group=group
    )
    return out


def _tree_hop(x: Tensor, group: Any) -> Tensor:
    """Block ``rank`` of ``x [world, ...]``, the fixed tree over the ranks."""
    if x.shape[0] == 1:
        return x[0]
    got = torch.empty_like(x)
    dist.all_to_all_single(got.view(torch.uint8), x.view(torch.uint8), group=group)
    return fixed_tree(got.unbind(0)).contiguous()


@traced("tp_reduce")
def one_owner_own_block(ordered: Tensor, rows: DPRows) -> Tensor:
    """:func:`one_owner_all_reduce` (``positive``) for the rows ``rows.block(T)`` only. ``ordered``:
    the partial in the order of :meth:`DPRows.by_index`, without ``-0``."""
    if ordered.dtype != torch.bfloat16 or ordered[0, 0].numel() % 2:
        raise ValueError("one_owner_own_block: blocks with an even number of BF16 values")
    return _owner_hop(_owner_hop(ordered, rows.dp), rows.across)


@traced("tp_reduce")
def tp_tree_own_block(partial: Tensor, rows: DPRows) -> Tensor:
    """:func:`tp_tree_all_reduce` for the rows ``rows.block(T)`` of ``partial [T, C]`` only."""
    return _tree_hop(_tree_hop(rows.by_index(partial), rows.dp), rows.across)


@traced("tp_reduce")
def gather_own_group(mine: Tensor, rows: DPRows) -> Tensor:
    """``[T, ...]`` with the rows of this rank's DP group from its ranks' blocks ``mine``. The rows
    of the other groups are not known here: they are NaN, so that a use of one cannot go unseen."""
    n = mine.shape[0] * rows.size
    out = mine.new_full((n * rows.groups, *mine.shape[1:]), float("nan"))
    part = out[rows.group * n : (rows.group + 1) * n]
    if rows.size == 1:
        part.copy_(mine)
    else:
        dist.all_gather_into_tensor(  # type: ignore[attr-defined]
            part.view(torch.uint8), mine.contiguous().view(torch.uint8), group=rows.dp
        )
    return out


class _TreeAllReduceFn(torch.autograd.Function):
    """All-reduce forward (fixed tree); backward is the identity, as for Megatron's all-reduce."""

    @staticmethod
    def forward(ctx, partial: Tensor, group: Any) -> Tensor:
        return tp_tree_all_reduce(partial, group)

    @staticmethod
    def backward(ctx, dy: Tensor):  # type: ignore[override]
        return dy, None


def tp_all_reduce(partial: Tensor, group: Any) -> Tensor:
    if torch.is_grad_enabled() and partial.requires_grad:
        return _TreeAllReduceFn.apply(partial, group)
    return tp_tree_all_reduce(partial, group)


class _TreeReduceScatterFn(torch.autograd.Function):
    """Sequence-parallel reduce-scatter along dim 0 with the same fixed tree as the all-reduce."""

    @staticmethod
    def forward(ctx, partial: Tensor, group: Any) -> Tensor:
        ctx.group = group
        full = tp_tree_all_reduce(partial, group)
        world = dist.get_world_size(group)
        rank = dist.get_rank(group)
        n = full.shape[0] // world
        return full[rank * n : (rank + 1) * n].contiguous()

    @staticmethod
    def backward(ctx, dy: Tensor):  # type: ignore[override]
        g = _gather_rank_ordered(dy, ctx.group)
        return g.reshape(-1, *dy.shape[1:]), None


def tp_reduce_scatter(partial: Tensor, group: Any) -> Tensor:
    if group is None or dist.get_world_size(group) == 1:
        return partial
    if partial.shape[0] % dist.get_world_size(group):
        raise ValueError("sequence-parallel reduce-scatter needs rows divisible by TP")
    return _TreeReduceScatterFn.apply(partial, group)


# --------------------------------------------------------------------------- norms


class _CanonicalRMSNormFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: Tensor, w: Tensor, eps: float) -> Tensor:
        from rl_engine.backends.extension import _C

        shape = x.shape
        x2 = x.reshape(-1, shape[-1]).contiguous()
        y, rstd = _C.rmsnorm_forward(x2, w.contiguous(), float(eps))
        ctx.save_for_backward(x2, w, rstd)
        ctx.shape = shape
        return y.reshape(shape)

    @staticmethod
    def backward(ctx, dy: Tensor):  # type: ignore[override]
        from rl_engine.backends.extension import _C

        x2, w, rstd = ctx.saved_tensors
        dx = _C.rmsnorm_backward_dx(dy.reshape(x2.shape).contiguous(), x2, w, rstd)
        return dx.reshape(ctx.shape), None, None


def canonical_rmsnorm(x: Tensor, w: Tensor, eps: float) -> Tensor:
    """``_C.rmsnorm_forward`` (``canonical-rms-norm``, the rmsnorm seam of both sides).

    The weight is cast to the activation dtype first on both sides (exact: K3.1 norm weights are
    BF16 in the checkpoint); its gradient is not produced (frozen in the LoRA recipe).
    """
    return _CanonicalRMSNormFn.apply(x, w.detach().to(x.dtype), eps)


def layernorm_tree(x: Tensor, weight: Tensor, bias: Tensor, eps: float) -> Tensor:
    """Row LayerNorm with affine bias over the last dim (power of two), FP32 tree reductions."""
    d = x.shape[-1]
    if d & (d - 1):
        raise ValueError("last dim must be a power of two for the fixed tree")
    xf = x.float()
    mean = tree_sum(xf, -1) * (1.0 / d)
    xc = xf - mean.unsqueeze(-1)
    var = tree_sum(xc * xc, -1) * (1.0 / d)
    y = xc * torch.rsqrt(var + eps).unsqueeze(-1)
    return (y * weight.float() + bias.float()).to(x.dtype)


# --------------------------------------------------------------------------- DSA indexer


def indexer_quantize_k(k: Tensor) -> tuple[Tensor, Tensor]:
    """Per-key power-of-two scaled FP8 e4m3 payload and FP32 scale."""
    kf = k.float()
    amax = kf.abs().amax(-1, keepdim=True).clamp(min=1e-4)
    scale = torch.exp2(torch.ceil(torch.log2(amax / FP8_MAX)))
    fp8 = torch.float8_e4m3fn  # type: ignore[attr-defined]
    return (kf / scale).to(fp8).contiguous(), scale.squeeze(-1).contiguous()


def indexer_quantize_q(q: Tensor, w: Tensor) -> tuple[Tensor, Tensor]:
    """Per-token power-of-two scaled FP8 queries; the scale is folded into the head weights."""
    qf = q.float()
    amax = qf.abs().amax((-1, -2), keepdim=True).clamp(min=1e-4)
    scale = torch.exp2(torch.ceil(torch.log2(amax / FP8_MAX)))
    fp8 = torch.float8_e4m3fn  # type: ignore[attr-defined]
    return (qf / scale).to(fp8).contiguous(), (w * scale[:, :, 0]).contiguous()


def _scores_kernel(q8: Tensor) -> bool:
    """The model's 32 x 128 FP8 queries on a GPU go to ``k31_indexer_scores``; it has the
    reference's bits."""
    fp8 = torch.float8_e4m3fn  # type: ignore[attr-defined]
    return q8.is_cuda and q8.dtype == fp8 and tuple(q8.shape[1:]) == (32, 128)


@traced("indexer_logits")
def indexer_logits_tree(
    q8: Tensor,
    w_eff: Tensor,
    k8: Tensor,
    k_scale: Tensor,
    ks: Tensor,
    ke: Tensor,
    row_chunk: int = 8,
    key_chunk: int = 4096,
) -> Tensor:
    """:func:`indexer_logits_reference`, in one CUDA kernel for the model's shape on a GPU (the
    chunks are the reference's loops only)."""
    if _scores_kernel(q8):
        from rl_engine.backends.extension import _C

        return _C.k31_indexer_scores(q8, w_eff.float(), k8, k_scale.float(), ks, ke)
    return indexer_logits_reference(q8, w_eff, k8, k_scale, ks, ke, row_chunk, key_chunk)


def indexer_logits_reference(
    q8: Tensor,
    w_eff: Tensor,
    k8: Tensor,
    k_scale: Tensor,
    ks: Tensor,
    ke: Tensor,
    row_chunk: int = 8,
    key_chunk: int = 4096,
) -> Tensor:
    """``logits[t, s] = sum_h w_eff[t, h] * relu((q8[t, h] . k8[s]) * k_scale[s])`` (FP32).

    ``q8 [T, H, D]`` / ``k8 [S, D]`` FP8 e4m3, ``w_eff [T, H]``, ``k_scale [S]`` FP32,
    ``ks/ke [T]`` each row's key range; entries outside it are ``-inf``. FP8 products are exact in
    FP32 and the D / H reductions are fixed trees, so each logit is a pure function of its query
    row and key row: chunking (rows or keys) changes no bit.
    """
    t = q8.shape[0]
    s = k8.shape[0]
    out = torch.full((t, s), float("-inf"), dtype=torch.float32, device=q8.device)
    if t == 0 or s == 0:
        return out
    kf = k8.float()
    ksc = k_scale.float()
    ks_h, ke_h = ks.tolist(), ke.tolist()
    cols = torch.arange(s, device=q8.device)
    for i in range(0, t, row_chunk):
        j = min(t, i + row_chunk)
        lo, hi = int(min(ks_h[i:j])), int(max(ke_h[i:j]))
        q = q8[i:j].float()  # [c, H, D]
        w = w_eff[i:j, :, None].float()
        for a in range(lo, hi, key_chunk):
            b = min(hi, a + key_chunk)
            prod = q[:, :, None, :] * kf[None, None, a:b, :]  # [c, H, S', D]
            dots = tree_sum(prod, -1) * ksc[None, None, a:b]  # [c, H, S']
            blk = tree_sum(torch.relu(dots) * w, 1)  # [c, S']
            valid = (cols[None, a:b] >= ks[i:j, None]) & (cols[None, a:b] < ke[i:j, None])
            out[i:j, a:b] = blk.masked_fill(~valid, float("-inf"))
    return out


#: bound on the FP32 product block of :func:`indexer_logits_rows` (bytes); changes no bit
INDEXER_ROWS_BYTES = 512 * 1024 * 1024


@traced("indexer_logits")
def indexer_logits_rows(
    q8: Tensor, w_eff: Tensor, k8: Tensor, k_scale: Tensor, ends: Tensor
) -> Tensor:
    """:func:`indexer_logits_tree` when every query row has its own key table (a decode batch:
    one row per request): ``k8 [T, S, D]`` / ``k_scale [T, S]``, row ``t`` over keys
    ``[0, ends[t])``, ``-inf`` elsewhere. Same products and same trees per ``(query, key)``, so
    each logit has the bits of the per-request call."""
    if _scores_kernel(q8):
        from rl_engine.backends.extension import _C

        starts = torch.zeros_like(ends)
        return _C.k31_indexer_scores(q8, w_eff.float(), k8, k_scale.float(), starts, ends)
    t, h, dim = q8.shape
    s = k8.shape[1]
    out = torch.full((t, s), float("-inf"), dtype=torch.float32, device=q8.device)
    if t == 0 or s == 0:
        return out
    q = q8.float()[:, :, None, :]  # [T, H, 1, D]
    w = w_eff.float()[:, :, None]
    ksc = k_scale.float()
    valid = torch.arange(s, device=q8.device)[None, :] < ends[:, None]
    step = max(1, INDEXER_ROWS_BYTES // (t * h * dim * 4))
    for a in range(0, s, step):
        b = min(s, a + step)
        dots = tree_sum(q * k8[:, None, a:b].float(), -1) * ksc[:, None, a:b]  # [T, H, S']
        out[:, a:b] = tree_sum(torch.relu(dots) * w, 1)
    return out.masked_fill_(~valid, float("-inf"))


_TOPK_CONTRACTS: dict[int, Any] = {}


@traced("topk")
def dsa_topk(
    scores: Tensor, starts: Tensor, ends: Tensor, top_k: int, check_ranges: bool = True
) -> Tensor:
    """The batch-invariant stable top-k of #932 (``dsa_topk`` seam), request-local ids.
    ``check_ranges=False`` skips the kernel's range check (a device sync) for ranges the caller
    built and bounded itself."""
    from rl_engine.contracts.operators.dsa_topk import DSATopKContract
    from rl_engine.ops.attention.dsa_topk import dsa_topk_select

    contract = _TOPK_CONTRACTS.get(top_k)
    if contract is None:
        contract = _TOPK_CONTRACTS[top_k] = DSATopKContract(top_k=int(top_k))
    # the CUDA kernel and the PyTorch golden select the same ids (#932); CPU is for host tests
    impl = "cuda" if scores.is_cuda else "golden"
    return dsa_topk_select(
        scores,
        starts.to(torch.int32),
        ends.to(torch.int32),
        contract=contract,
        impl=impl,
        check_ranges=check_ranges,
    )


# --------------------------------------------------------------------------- sparse attention


def _next_pow2(n: int) -> int:
    return 1 << max(0, (int(n) - 1).bit_length())


def _chunk_attention(q: Tensor, gk: Tensor, gv: Tensor, valid: Tensor, scale: float) -> Tensor:
    s = tree_sum(q.unsqueeze(1) * gk, -1) * scale  # [c, m, H]
    s = s.masked_fill(~valid.unsqueeze(-1), -math.inf)
    p = torch.exp(s - s.amax(1, keepdim=True))
    denom = tree_sum(p, 1)  # [c, H]
    return tree_sum(p.unsqueeze(-1) * gv, 1) / denom.unsqueeze(-1)  # [c, H, Dv]


def _gather_chunk(k: Tensor, v: Tensor, ids: Tensor):
    valid = ids >= 0
    width = _next_pow2(max(1, int(valid.sum(1).max())))
    ids = ids[:, :width]
    valid = valid[:, :width]
    safe = ids.clamp(min=0).long()
    return ids, valid, k[safe].float(), v[safe].float()


def _join_key(k: Tensor, extra: Tensor) -> Tensor:
    """``[S, H, D + De]``: every head's key dims followed by the shared ones."""
    return torch.cat([k, extra.unsqueeze(1).expand(-1, k.shape[1], -1)], dim=-1)


def _tree_kernel(q: Tensor, k: Tensor, v: Tensor) -> bool:
    """BF16 CUDA operands go to ``k31_sparse_attn_tree_fwd``; it has the reference's bits."""
    return q.is_cuda and all(x.dtype == torch.bfloat16 for x in (q, k, v))


@traced("sparse_attention")
def sparse_attention(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    idx: Tensor,
    *,
    scale: float,
    chunk: int = 8,
    k_extra: Optional[Tensor] = None,
) -> Tensor:
    """:func:`sparse_attention_reference`, in one CUDA kernel for BF16 operands on a GPU
    (``chunk`` is the reference's loop only). ``k_extra [S, De]``: the key's last ``De`` dims when
    all heads share them; ``k`` then holds the others, and the kernel reads both in place."""
    if _tree_kernel(q, k, v):
        from rl_engine.backends.extension import _C

        _forward_only("sparse_attention", q, k, v, k_extra)
        return _C.k31_sparse_attn_tree_fwd(q, k, v, idx.to(torch.int32), float(scale), k_extra)
    if k_extra is not None:
        k = _join_key(k, k_extra)
    return sparse_attention_reference(q, k, v, idx, scale=scale, chunk=chunk)


def sparse_attention_reference(
    q: Tensor, k: Tensor, v: Tensor, idx: Tensor, *, scale: float, chunk: int = 8
) -> Tensor:
    """``q [T, H, Dq]`` over the K/V tables ``[S, H, D*]`` at ``idx [T, K]`` (-1 padded valid
    prefix, slot order = top-k order). FP32 ``[T, H, Dv]``. Rows are independent and trimming the
    slot axis to a power of two is bit-identical (padding adds +0.0), so ``chunk`` changes no bit.
    """
    t, h, _ = q.shape
    out = torch.empty(t, h, v.shape[-1], dtype=torch.float32, device=q.device)
    for i in range(0, t, chunk):
        ids, valid, gk, gv = _gather_chunk(k, v, idx[i : i + chunk])
        out[i : i + chunk] = _chunk_attention(q[i : i + chunk].float(), gk, gv, valid, scale)
    return out


def take_rows(src: Tensor, at: Tensor) -> Tensor:
    """``src[at]`` for ``src [N, D]``. BF16 rows on a GPU are copied 16 bytes at a time;
    PyTorch's index kernels move single elements."""
    if src.is_cuda and src.dtype == torch.bfloat16 and src.shape[1] % 8 == 0:
        if src.is_contiguous() and src.data_ptr() % 16 == 0:
            from rl_engine.backends.extension import _C

            _forward_only("take_rows", src)
            return _C.k31_gather_rows(src, at, 1)
    return src.index_select(0, at)


#: query rows per call of :func:`sparse_attention_latent_rows`. The kernel runs one block per (row,
#: head): 16 rows of a TP8 rank are 192 blocks, about one per SM, and the calls run one by one.
#: 64 rows expand to about 0.8 GiB of K / V at 2048 keys.
DECODE_ATTENTION_ROWS = 64


@traced("sparse_attention")
def sparse_attention_latent_rows(
    q: Tensor,
    latent: Tensor,
    rows: Tensor,
    idx: Tensor,
    expand: Callable[[Tensor], tuple[Tensor, ...]],
    *,
    scale: float,
    max_valid: int,
    chunk: int = DECODE_ATTENTION_ROWS,
) -> Tensor:
    """:func:`sparse_attention` when every query row has its own latent table (a decode batch):
    query ``t`` reads ``latent[rows[t], idx[t]]``. Only the selected latent rows go through
    ``expand`` (:func:`mla_expand_kv`, row-wise), so their K / V have the bits of the
    full-table expansion; slot order, trees and the power-of-two slot trim are the same.
    ``expand`` may return the shared key dims apart (:func:`mla_expand_kv_parts`).

    ``max_valid`` bounds the valid ids of every row (the caller knows it on the host), so no
    length is read back from the device."""
    t, h, _ = q.shape
    width = min(_next_pow2(max(1, max_valid)), idx.shape[1])
    out = None
    for i in range(0, t, chunk):
        ids = idx[i : i + chunk, :width]
        valid = ids >= 0
        c = ids.shape[0]
        at = rows[i : i + chunk, None] * latent.shape[1] + ids.clamp(min=0)
        gk, gv, *rest = expand(take_rows(latent.flatten(0, 1), at.view(-1).long()))
        extra = rest[0] if rest else None
        if _tree_kernel(q, gk, gv):
            # slot j of row b is row b * width + j of the expanded tables
            own = torch.arange(c * width, device=ids.device, dtype=torch.int32).view(c, width)
            slot = torch.where(valid, own, -1)
            o = sparse_attention(q[i : i + chunk], gk, gv, slot, scale=scale, k_extra=extra)
        else:
            gk = gk if extra is None else _join_key(gk, extra)
            o = _chunk_attention(
                q[i : i + chunk].float(),
                gk.reshape(c, width, h, -1).float(),
                gv.reshape(c, width, h, -1).float(),
                valid,
                scale,
            )
        if out is None:
            out = o.new_empty((t, h, o.shape[-1]))
        out[i : i + chunk] = o
    if out is None:
        raise ValueError("sparse_attention_latent_rows needs at least one query row")
    return out


#: bound on one ``[H, rows, keys]`` FP32 block of :func:`sparse_attention_backward` (bytes)
SPARSE_BWD_BLOCK_BYTES = 256 * 1024 * 1024


def sparse_attention_backward(
    q: Tensor, k: Tensor, v: Tensor, idx: Tensor, do: Tensor, scale: float
) -> tuple[Tensor, Tensor, Tensor]:
    """FP32 gradients of :func:`sparse_attention` for ``q``, ``k``, ``v``: plain math, not strict.

    The selected ids become a mask over the key table, so the softmax gradient is a few batched
    matmuls over many rows at a time. Autograd through the strict trees needs a gathered table per
    row and thousands of small kernels, which was about half of a trainer step. Matmuls also
    accumulate into ``k`` and ``v`` without the atomics of a CUDA ``index_add_``.
    """
    t, h, _ = q.shape
    s = k.shape[0]
    # [H, rows or keys, D]
    qh, kh, vh, g = (x.float().transpose(0, 1).contiguous() for x in (q, k, v, do))
    dq, dk, dv = torch.zeros_like(qh), torch.zeros_like(kh), torch.zeros_like(vh)
    valid = idx >= 0
    # every row block only needs the keys between its smallest and largest id
    first = torch.where(valid, idx, s).amin(1)
    last = torch.where(valid, idx, -1).amax(1)
    rows = max(1, SPARSE_BWD_BLOCK_BYTES // max(1, 4 * h * s))
    starts = range(0, t, rows)
    spans = [torch.stack((first[i : i + rows].amin(), last[i : i + rows].amax())) for i in starts]
    bounds = torch.stack(spans).tolist() if spans else []
    tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        for i, (a, z) in zip(starts, bounds):
            j, n = min(t, i + rows), int(z) - int(a) + 1
            if n <= 0:
                continue
            a = int(a)
            ok = valid[i:j]
            mask = torch.zeros((j - i, n + 1), dtype=torch.bool, device=q.device)
            mask.scatter_(1, torch.where(ok, idx[i:j] - a, n).long(), True)  # column n: padding
            off = ~mask[:, :n]
            kb, vb = kh[:, a : a + n], vh[:, a : a + n]
            p = (qh[:, i:j] @ kb.mT).mul_(scale).masked_fill_(off, -math.inf).softmax(-1)
            p = p.masked_fill_(off, 0.0)  # also a row without any id
            o = p @ vb
            ds = (g[:, i:j] @ vb.mT).sub_((g[:, i:j] * o).sum(-1, keepdim=True)).mul_(p)
            ds = ds.mul_(scale)
            dq[:, i:j] = ds @ kb
            dk[:, a : a + n] += ds.mT @ qh[:, i:j]
            dv[:, a : a + n] += p.mT @ g[:, i:j]
    finally:
        torch.backends.cuda.matmul.allow_tf32 = tf32
    return dq.transpose(0, 1), dk.transpose(0, 1), dv.transpose(0, 1)


class _SparseAttnFn(torch.autograd.Function):
    """Forward: the strict sparse attention. Backward: :func:`sparse_attention_backward`."""

    @staticmethod
    def forward(ctx, q, k, v, idx, scale, chunk):
        ctx.save_for_backward(q, k, v, idx)
        ctx.scale = scale
        with torch.no_grad():
            return sparse_attention(q, k, v, idx, scale=scale, chunk=chunk)

    @staticmethod
    def backward(ctx, do):  # type: ignore[override]
        q, k, v, idx = ctx.saved_tensors
        dq, dk, dv = sparse_attention_backward(q, k, v, idx, do, ctx.scale)
        return dq.to(q.dtype), dk.to(k.dtype), dv.to(v.dtype), None, None, None


def sparse_attention_autograd(q, k, v, idx, *, scale: float, chunk: int = 8) -> Tensor:
    if torch.is_grad_enabled() and (q.requires_grad or k.requires_grad or v.requires_grad):
        return _SparseAttnFn.apply(q, k, v, idx, scale, chunk)
    return sparse_attention(q, k, v, idx, scale=scale, chunk=chunk)


# --------------------------------------------------------------------------- MLA + DSA block


class MLADims:
    """Per-rank MLA geometry (heads sharded over TP, everything else replicated)."""

    def __init__(
        self,
        *,
        local_heads: int,
        qk_nope: int,
        qk_extra: int,
        v_head: int,
        kv_lora: int,
        idx_heads: int,
        idx_dim: int,
        topk: int,
        eps: float,
        idx_eps: float = INDEXER_K_NORM_EPS,
    ) -> None:
        self.local_heads = local_heads
        self.qk_nope = qk_nope
        self.qk_extra = qk_extra
        self.v_head = v_head
        self.kv_lora = kv_lora
        self.idx_heads = idx_heads
        self.idx_dim = idx_dim
        self.topk = topk
        self.eps = eps
        self.idx_eps = idx_eps

    @property
    def q_head(self) -> int:
        return self.qk_nope + self.qk_extra

    @property
    def scale(self) -> float:
        return self.q_head**-0.5

    @property
    def index_weight_scale(self) -> float:
        return self.idx_heads**-0.5 * self.idx_dim**-0.5


def mla_queries(
    x: Tensor,
    q_a: Callable[[Tensor], Tensor],
    q_a_norm_w: Tensor,
    q_b: Callable[[Tensor], Tensor],
    d: MLADims,
) -> tuple[Tensor, Tensor]:
    """``q_an [T, q_lora]`` (normalised q latent, also the indexer input), ``q4 [T, h, 192]``."""
    q_an = canonical_rmsnorm(q_a(x), q_a_norm_w, d.eps)
    q = q_b(q_an)
    return q_an, q.view(x.shape[0], d.local_heads, d.q_head)


def mla_latent(
    x: Tensor, kv_a: Callable[[Tensor], Tensor], kv_a_norm_w: Tensor, d: MLADims
) -> Tensor:
    """Per-token cached latent ``[T, 512 + 64]``: normalised ``c`` and the unrotated key extra."""
    kva = kv_a(x)
    c_n = canonical_rmsnorm(kva[:, : d.kv_lora].contiguous(), kv_a_norm_w, d.eps)
    return torch.cat([c_n, kva[:, d.kv_lora :]], dim=-1)


@traced("mla_expand_kv")
def mla_expand_kv(
    latent: Tensor, kv_b: Callable[[Tensor], Tensor], d: MLADims
) -> tuple[Tensor, Tensor]:
    """Non-absorbed per-head ``K [S, h, 192]`` (nope from ``kv_b``, extra broadcast) and
    ``V [S, h, 128]``; row-wise, so cached rows and recomputed rows are the same bits."""
    k_nope, v, extra = mla_expand_kv_parts(latent, lambda c: kv_b(c.contiguous()), d)
    return _join_key(k_nope, extra), v.contiguous()


@traced("mla_expand_kv_parts")
def mla_expand_kv_parts(
    latent: Tensor, kv_b: Callable[[Tensor], Tensor], d: MLADims
) -> tuple[Tensor, Tensor, Tensor]:
    """:func:`mla_expand_kv` without its copies: ``K_nope [S, h, 128]`` and ``V [S, h, 128]`` as
    views of one GEMM output, and the key dims all heads share, ``[S, 64]``, as a view of
    ``latent``. ``kv_b`` gets a view too: quack reads it in place."""
    s = latent.shape[0]
    kvb = kv_b(latent[:, : d.kv_lora]).view(s, d.local_heads, d.qk_nope + d.v_head)
    return kvb[..., : d.qk_nope], kvb[..., d.qk_nope :], latent[:, d.kv_lora :]


@traced("indexer_payload")
def indexer_payload(
    q_an: Tensor,
    x: Tensor,
    wq_b: Tensor,
    wk: Tensor,
    k_norm_w: Tensor,
    k_norm_b: Tensor,
    weights_proj: Tensor,
    d: MLADims,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """``(q8, w_eff)`` per query and ``(k8, k_scale)`` per key of the K3.1 lightning indexer.

    NoPE, LayerNorm keys (eps 1e-6, affine), head weights scaled by ``H^-0.5 * D^-0.5``, FP8 e4m3
    payloads with power-of-two scales (the DeepGEMM cache bytes).
    """
    t = x.shape[0]
    with torch.no_grad():
        qi = strict_linear(q_an.detach(), wq_b).view(t, d.idx_heads, d.idx_dim)
        ki = layernorm_tree(strict_linear(x.detach(), wk), k_norm_w, k_norm_b, d.idx_eps)
        wi = strict_linear(x.detach(), weights_proj).float() * d.index_weight_scale
        q8, w_eff = indexer_quantize_q(qi, wi)
        k8, ksc = indexer_quantize_k(ki)
    return q8, w_eff, k8, ksc


def select_topk(
    q8: Tensor,
    w_eff: Tensor,
    k8: Tensor,
    ksc: Tensor,
    starts: Tensor,
    ends: Tensor,
    top_k: int,
) -> Tensor:
    """Top-k ids ``[T, top_k]`` (-1 padded) of each query over ``[start, end)`` of the key table,
    relative to ``start``."""
    logits = indexer_logits_tree(q8, w_eff, k8, ksc, starts, ends)
    return dsa_topk(logits, starts, ends, top_k)


def mla_gated_output(o: Tensor, gp: Tensor, d: MLADims) -> Tensor:
    """``(o_bf16 * sigmoid(g)) -> bf16`` per head, FP32 math, flattened ``[T, h * 128]``."""
    t = o.shape[0]
    ob = o.to(torch.bfloat16)
    gated = (ob.float() * torch.sigmoid(gp.float()).view(t, d.local_heads, d.v_head)).to(
        torch.bfloat16
    )
    return gated.reshape(t, d.local_heads * d.v_head)


# --------------------------------------------------------------------------- MoE

_E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
_LUT: dict[torch.device, Tensor] = {}


def _byte_lut(device: torch.device) -> Tensor:
    lut = _LUT.get(device)
    if lut is None:
        vals = [(-1.0 if c & 8 else 1.0) * _E2M1[c & 7] for c in range(16)]
        v = torch.tensor(vals, dtype=torch.float32)
        b = torch.arange(256)
        lut = torch.stack((v[b & 0xF], v[b >> 4]), dim=-1).to(device)
        _LUT[device] = lut
    return lut


@traced("dequant_mxfp4")
def dequant_mxfp4(packed: Tensor, scale: Tensor, cols: int) -> Tensor:
    """BF16 ``[rows, cols]`` from MXFP4 ``packed [rows, cols / 2]`` (low nibble first) and E8M0
    ``scale [rows, cols / 32]``: ``E2M1 x 2^(scale - 127)``, exact in BF16."""
    if packed.is_cuda:
        first = torch.zeros(1, dtype=torch.long, device=packed.device)
        return _dequant_mxfp4_cuda(packed[None], scale[None], first, cols)[0]
    return dequant_mxfp4_reference(packed, scale, cols)


@traced("dequant_mxfp4")
def dequant_mxfp4_experts(
    packed: Tensor, scale: Tensor, experts: Tensor, cols: int, out: Optional[Tensor] = None
) -> Tensor:
    """``[G, rows, cols]`` BF16 of ``experts [G]`` out of ``packed [E, rows, cols / 2]``: each
    expert's :func:`dequant_mxfp4`, stacked (elementwise, so stacking changes no bit). Written into
    ``out`` if given."""
    if packed.is_cuda:
        return _dequant_mxfp4_cuda(packed, scale, experts, cols, out)
    g, rows = experts.shape[0], packed.shape[1]
    flat_p = packed[experts].reshape(g * rows, -1)
    flat_s = scale[experts].reshape(g * rows, -1)
    dense = dequant_mxfp4_reference(flat_p, flat_s, cols).view(g, rows, cols)
    return dense if out is None else out.copy_(dense)


def _dequant_mxfp4_cuda(
    packed: Tensor, scale: Tensor, experts: Tensor, cols: int, out: Optional[Tensor] = None
) -> Tensor:
    from rl_engine.backends.extension import _C

    if packed.shape[-1] * 2 != cols:
        raise ValueError(f"MXFP4 rows of {packed.shape[-1]} bytes do not hold {cols} elements")
    return _C.k31_mxfp4_dequant_indexed(
        packed.view(torch.uint8), scale.view(torch.uint8), experts.long(), out
    )


def dequant_mxfp4_reference(packed: Tensor, scale: Tensor, cols: int) -> Tensor:
    """The PyTorch LUT version (#1040), the reference of the CUDA kernel."""
    rows = packed.shape[0]
    elems = _byte_lut(packed.device)[packed.long()].reshape(rows, cols // 32, 32)
    sc = torch.ldexp(
        torch.ones(scale.shape, dtype=torch.float32, device=packed.device),
        scale.view(torch.uint8).to(torch.int32) - 127,
    )
    return (elems * sc.unsqueeze(-1)).reshape(rows, cols).to(torch.bfloat16)


@traced("situ")
def situ(gate_up: Tensor, beta: float, linear_beta: float, live: Optional[Tensor] = None) -> Tensor:
    """The #931 SiTU-GLU kernel (``situ_glu`` seam, both sides) on ``[.., 2 * I]``. ``live`` as for
    :func:`fixed_tree` (GPU, forward only)."""
    if live is not None:
        from rl_engine.backends.extension import _C

        _forward_only("situ", gate_up)
        rows, inter = gate_up.shape[0], gate_up.shape[1] // 2
        out = gate_up.new_empty((rows, inter))
        _C.situ_glu_fwd(gate_up.contiguous(), None, beta, linear_beta, out, live)
        return out
    from rl_engine.ops.activation.situ_glu import situ_glu

    return situ_glu(gate_up.contiguous(), beta=beta, linear_beta=linear_beta, impl="cuda")


def lora_add(base: Tensor, delta: Tensor, scale: float | Tensor) -> Tensor:
    """``base + scale * delta`` in FP32, one BF16 rounding: Miles' ``torch.add(out, delta,
    alpha=scale)``, the order every strict LoRA seam uses on both sides. A tensor ``scale`` (read
    by a CUDA graph at replay) must be a power of two: the product is then exact, so the written
    out form below has the bits of ``torch.add``. The caller checks it."""
    if isinstance(scale, Tensor):
        return (base.float() + delta.to(base.dtype).float() * scale).to(base.dtype)
    return torch.add(base, delta.to(base.dtype), alpha=float(scale))


def lora_add_rows(
    base: Tensor, deltas: Sequence[Tensor], scale: float | Tensor, mask: Tensor
) -> None:
    """:func:`lora_add` in place on the rows of ``base [R, C]`` where ``mask [R]`` is set; the
    columns of ``deltas`` side by side are the delta's (forward only, one kernel on a GPU). As for
    :func:`lora_add`, a tensor ``scale`` is a power of two."""
    if base.is_cuda and isinstance(scale, Tensor):
        from rl_engine.backends.extension import _C

        _forward_only("lora_add_rows", base, *deltas)
        _C.k31_lora_add_rows(base, [d.to(base.dtype) for d in deltas], scale.float(), mask)
        return
    delta = deltas[0] if len(deltas) == 1 else torch.cat(list(deltas), dim=-1)
    base.copy_(torch.where(mask[:, None], lora_add(base, delta, scale), base))


def lora_delta(x: Tensor, a: Tensor, b: Tensor, slices: int = 1) -> Tensor:
    """Unscaled ``B (A x)``: two strict GEMMs, the down projection rounded to BF16 between them.
    ``slices``: of ``A``'s K."""
    return strict_linear(strict_linear(x, a, slices=slices), b)


@traced("row_lora")
def row_lora_partial(
    x: Tensor, w: Tensor, a: Tensor, b: Tensor, scale: float | Tensor, world: int
) -> Tensor:
    """This rank's partial of a row-parallel host whose adapter joins *before* the TP reduce
    (Miles ``LoRAUnreducedRowLinear``: KDA ``o_proj``), with bits that do not depend on ``world``.

    ``bf16(base_r + s B (A_r x_r))`` rounds once per rank, so a trainer and a rollout with
    different (attention) TP sizes disagree as soon as ``B`` is nonzero. The add is therefore done
    per canonical K slice (:data:`CANONICAL_TP` over the full K) and the slices are summed with
    the fixed tree, which the TP reduce then continues. ``world == CANONICAL_TP`` is one slice per
    rank: the per-rank order itself. ``x [..., K_r]``, ``w [N, K_r]``, ``a [r, K_r]``, ``b [N, r]``.
    """
    k = x.shape[-1]
    slices = k_slices(world)
    if w.shape[1] != k or a.shape[1] != k or k % (slices * K_TREE_LEAF):
        raise ValueError(
            f"row LoRA: K {k} (w {tuple(w.shape)}, a {tuple(a.shape)}) has no {slices} "
            f"leaf-aligned slices"
        )
    width = k // slices
    parts = []
    for i in range(slices):
        xs = x.narrow(-1, i * width, width).contiguous()
        ws = w.narrow(1, i * width, width).contiguous()
        as_ = a.narrow(1, i * width, width).contiguous()
        parts.append(lora_add(strict_linear(xs, ws), lora_delta(xs, as_, b), scale))
    return fixed_tree(parts)


def is_pow2(v: float) -> bool:
    """``v`` is a power of two: a pre-scaled BF16 ``B`` (SGLang's MoE buffers) divides back
    exactly, and ``det(x, s B) == s det(x, B)`` bit for bit."""
    import math

    m, _ = math.frexp(float(v))
    return v > 0 and m == 0.5


class ExpertLoRA:
    """One adapter's routed-expert LoRA for one expert, in Miles' layout: ``a13 [2r, in]``
    (``[w1_A; w3_A]``, shared by the experts), ``b1 / b3 [I, r]``, ``a2 [r, I]``, ``b2 [out, r]``
    (shared), ``scale``. Either half may be ``None`` (the down adapter is optional)."""

    __slots__ = ("a13", "b1", "b3", "a2", "b2", "scale")

    def __init__(self, a13=None, b1=None, b3=None, a2=None, b2=None, scale=1.0):
        self.a13, self.b1, self.b3, self.a2, self.b2, self.scale = a13, b1, b3, a2, b2, scale


def expert_act(
    x: Tensor, w1: Tensor, w3: Tensor, beta: float, linear_beta: float, lora: ExpertLoRA | None
) -> Tensor:
    """``situ([w1 x | w3 x] (+ s [b1 a1 x | b3 a3 x]))``; ``w1 / w3 / b1 / b3`` may be this rank's
    intermediate rows (output-row slices of the same GEMMs)."""
    g = strict_linear(x, w1)
    u = strict_linear(x, w3)
    gu = torch.cat([g, u], dim=-1)
    if lora is not None and lora.a13 is not None:
        r = lora.a13.shape[0] // 2
        joint = strict_linear(x, lora.a13)
        d = torch.cat(
            [strict_linear(joint[:, :r].contiguous(), lora.b1),
             strict_linear(joint[:, r:].contiguous(), lora.b3)],
            dim=-1,
        )  # fmt: skip
        gu = lora_add(gu, d, lora.scale)
    return situ(gu, beta, linear_beta)


def expert_mlp(
    x: Tensor,
    w1: Tensor,
    w3: Tensor,
    w2: Tensor,
    beta: float,
    linear_beta: float,
    lora: ExpertLoRA | None = None,
) -> Tensor:
    """One expert over its full intermediate (the trainer, EP): ``w2 act (+ s b2 a2 act)``. The
    rollout may shard the intermediate over TP, so both GEMMs on it are row-parallel ones."""
    act = expert_act(x, w1, w3, beta, linear_beta, lora)
    whole = row_slices(1)
    out = strict_linear(act, w2, slices=whole)
    if lora is not None and lora.a2 is not None:
        out = lora_add(out, lora_delta(act, lora.a2, lora.b2, slices=whole), lora.scale)
    return out


def expert_mlp_partial(
    x: Tensor,
    w1: Tensor,
    w3: Tensor,
    w2: Tensor,
    beta: float,
    linear_beta: float,
    lora: ExpertLoRA | None = None,
    slices: int = 1,
) -> tuple[Tensor, Tensor | None]:
    """One expert on this rank's intermediate shard (the rollout, TP-MoE): the K-slice partials
    of ``w2 act`` and of the down adapter's ``a2 act``, this shard being ``slices`` canonical K
    slices. The fixed TP tree completes both (the shards are subtrees of the full-K GEMM); the
    caller then applies ``b2`` and adds it with :func:`lora_add`, as :func:`expert_mlp` does."""
    act = expert_act(x, w1, w3, beta, linear_beta, lora)
    inner = None
    if lora is not None and lora.a2 is not None:
        inner = strict_linear(act, lora.a2, slices=slices)
    return strict_linear(act, w2, slices=slices), inner


@traced("combine_slots")
@traced("expert_groups")
def expert_groups(ids: Tensor, lo: int, hi: int) -> tuple[Tensor, Tensor, Tensor, list[int]]:
    """:func:`expert_plan` as tensors on the device of ``ids``: ``(experts - lo, token rows, slots,
    rows per expert)`` of the routed experts ``lo <= e < hi``, in the same order."""
    t, k = ids.shape
    e = ids.reshape(-1).long() - lo
    pair = ((e >= 0) & (e < hi - lo)).nonzero().squeeze(1)  # ascending (token, slot)
    e = e[pair]
    pair = pair[torch.sort(e, stable=True).indices]
    counts = torch.bincount(e, minlength=hi - lo)
    active = counts.nonzero().squeeze(1)
    tok = torch.div(pair, k, rounding_mode="floor")
    return active, tok, pair - tok * k, counts[active].tolist()


def expert_mlp_grouped(
    x: Tensor,
    row_group: Tensor,
    counts: Sequence[int],
    w13: Callable[[], Tensor],
    w2: Callable[[], Tensor],
    beta: float,
    linear_beta: float,
    lora: ExpertLoRA | None = None,
) -> Tensor:
    """:func:`expert_mlp` over the rows of several experts at once, with its bits per row.

    ``row_group`` (ascending) names each row's expert among the ``counts`` groups, ``w13 [G, 2 I,
    in]`` and ``w2 [G, out, I]`` make the frozen BF16 weights, and ``lora`` holds stacked ``b1 / b3
    [G, I, r]`` and ``a2 [G, r, I]``. A grouped GEMM row has the bits of the per-expert GEMM and the
    shared ``a13`` / ``b2`` are row-wise GEMMs, so grouping changes no output bit."""
    whole = row_slices(1)

    def grouped(rows: Tensor, w: Tensor, slices: int = 1) -> Tensor:
        return _GroupedLinearFn.apply(rows, w.to(torch.bfloat16), row_group, counts, slices)

    gu = _FrozenGroupedLinearFn.apply(x, w13, row_group, 1)
    if lora is not None and lora.a13 is not None:
        r = lora.a13.shape[0] // 2
        joint = strict_linear(x, lora.a13)
        d = torch.cat(
            [grouped(joint[:, :r].contiguous(), lora.b1),
             grouped(joint[:, r:].contiguous(), lora.b3)],
            dim=-1,
        )  # fmt: skip
        gu = lora_add(gu, d, lora.scale)
    act = situ(gu, beta, linear_beta)
    out = _FrozenGroupedLinearFn.apply(act, w2, row_group, whole)
    if lora is not None and lora.a2 is not None:
        delta = strict_linear(grouped(act, lora.a2, whole), lora.b2)
        out = lora_add(out, delta, lora.scale)
    return out


class ExpertRows(NamedTuple):
    """The (token, slot) pairs one rank computes, by expert (:func:`expert_rows`)."""

    perm: Tensor  #: int64 [P], row -> pair
    inv: Tensor  #: int32 [P], pair -> row, -1 for a pair of another rank
    offsets: Tensor  #: int32 [E + 1], first row of every expert; the last one is the row count
    index: Tensor  #: int64 [E], the expert, or -1 if no pair chose it
    has: Tensor  #: bool [P], the row's token has the adapter


def expert_rows(ids: Tensor, experts: int, mask: Optional[Tensor] = None) -> ExpertRows:
    """The pairs of ``ids [T, k]`` whose expert is in ``[0, experts)``, stably sorted by expert, in
    tensors whose shapes depend on ``ids.shape`` only (``P = T * k``; a CUDA graph records this).
    ``mask [T]``: tokens with an adapter. Rows past ``offsets[-1]`` have ``perm`` 0 and no adapter.
    """
    ids = ids.long().contiguous()
    if ids.is_cuda:
        from rl_engine.backends.extension import _C

        return ExpertRows(*_C.k31_expert_plan(ids, experts, mask))
    flat, k = ids.reshape(-1), ids.shape[1]
    at = torch.arange(flat.numel(), device=ids.device)
    valid = (flat >= 0) & (flat < experts)
    key = torch.where(valid, flat, experts)
    order = torch.argsort(key, stable=True)
    count = torch.zeros(experts + 2, dtype=torch.long, device=ids.device)
    offsets = count.scatter_add(0, key + 1, torch.ones_like(key)).cumsum(0)[: experts + 1]
    on = at < offsets[-1]
    perm = torch.where(on, order, 0)
    inv = torch.where(valid, torch.zeros_like(at).scatter(0, order, at), -1)
    each = torch.arange(experts, device=ids.device)
    index = torch.where(offsets[1:] > offsets[:-1], each, -1)
    has = on if mask is None else on & mask[torch.div(perm, k, rounding_mode="floor")]
    return ExpertRows(perm, inv.to(torch.int32), offsets.to(torch.int32), index, has)


def gather_rows(src: Tensor, plan: ExpertRows, k: int) -> Tensor:
    """``out[row] = src[perm[row] // k]`` for the plan's rows. The others stay unwritten; off the
    GPU they are NaN, so that a use of one shows."""
    live = plan.offsets[-1:]
    if src.is_cuda:
        from rl_engine.backends.extension import _C

        _forward_only("gather_rows", src)
        return _C.k31_gather_rows(src.contiguous(), plan.perm, k, live)
    on = torch.arange(plan.perm.shape[0], device=src.device) < live
    out = src.index_select(0, torch.div(plan.perm, k, rounding_mode="floor"))
    return torch.where(on[:, None], out, torch.full_like(out, float("nan")))


def scatter_rows(
    parts: Sequence[Tensor], inv: Tensor, has: Tensor, positive: bool = False
) -> Tensor:
    """``[P, sum of the widths]``: the row of every pair, ``parts`` side by side, and +0 for a pair
    without one. The second part counts only where ``has[row]``. ``positive``: ``-0`` becomes
    ``+0``, as :func:`one_owner_all_reduce` needs it. A fixed tree over K shards must see the
    sign."""
    if inv.is_cuda:
        from rl_engine.backends.extension import _C

        _forward_only("scatter_rows", *parts)
        return _C.k31_scatter_rows(list(parts), inv, has, positive)
    row = inv.long().clamp(min=0)
    on = [inv >= 0, (inv >= 0) & has[row]]
    out = [
        torch.where(m[:, None], p.index_select(0, row), torch.zeros_like(p))
        for p, m in zip(parts, on)
    ]
    y = torch.cat(out, dim=1)
    return y + 0.0 if positive else y


def combine_slots(
    out: Tensor, w: Tensor, lora: tuple[Tensor, Tensor, Tensor] | None = None
) -> Tensor:
    """``sum_s w[:, s] * out[:, s]`` in router slot order, FP32, one rounding (#1040 combine).

    ``lora``: ``(delta, scale, mask [T])``; the rows in ``mask`` first take :func:`lora_add` of
    their ``delta [T, k, C]`` (``scale`` is a 0-d tensor holding a power of two). One kernel on a
    GPU unless a gradient is needed."""
    if out.is_cuda and out.dtype == torch.bfloat16 and not _needs_grad(out, w, *(lora or ())):
        from rl_engine.backends.extension import _C

        if lora is None:
            return _C.k31_combine_slots(out, w.float())
        return _C.k31_combine_slots(out, w.float(), lora[0], lora[1].float(), lora[2])
    if lora is not None:
        delta, scale, mask = lora
        out = torch.where(mask[:, None, None], lora_add(out, delta, scale), out)
    acc = out[:, 0].float() * w[:, 0:1].float()
    for s in range(1, out.shape[1]):
        acc = acc + out[:, s].float() * w[:, s : s + 1].float()
    return acc.to(out.dtype)


@traced("route")
def route(x: Tensor, gate_w: Tensor, bias: Tensor, scaling: float) -> tuple[Tensor, Tensor, Tensor]:
    """The #958 router: exact FP32 gate GEMM, sigmoid top-16 of 896 with the correction bias
    (choice only), renormalised weights. Returns ``(weights [T,16] fp32, ids [T,16], logits)``."""
    from rl_engine.kernels.ops.cuda.router.k31_router import k31_route_topk_cuda
    from rl_engine.ops.router.k31_router import k31_gate_logits

    logits = k31_gate_logits(x, gate_w)
    w, ids = k31_route_topk_cuda(logits, bias.float(), scaling)
    return w, ids, logits


class _RouterWeightsFn(torch.autograd.Function):
    """Identity on :func:`route`'s weights; the backward is the router's own (plain math, not
    strict): renormalised top-k sigmoid scores, then the gate GEMM, to the hidden states."""

    @staticmethod
    def forward(ctx, x: Tensor, gate_w: Tensor, w: Tensor, ids: Tensor, logits, scaling: float):
        ids = ids.long()
        ctx.save_for_backward(x if gate_w.requires_grad else None, gate_w, ids)
        ctx.selected = logits.gather(1, ids)
        ctx.experts, ctx.scaling, ctx.x_dtype = logits.shape[1], scaling, x.dtype
        return w.clone()

    @staticmethod
    def backward(ctx, dw: Tensor):  # type: ignore[override]
        x, gate_w, ids = ctx.saved_tensors
        s = torch.sigmoid(ctx.selected)
        total = s.sum(-1, keepdim=True)
        dw = dw.to(s.dtype)
        ds = (dw - (dw * s).sum(-1, keepdim=True) / total) * (ctx.scaling / total)
        dlogits = s.new_zeros((s.shape[0], ctx.experts)).scatter_(1, ids, ds * s * (1 - s))
        dx = dgate = None
        if ctx.needs_input_grad[0]:
            dx = (dlogits @ gate_w.to(s.dtype)).to(ctx.x_dtype)
        if ctx.needs_input_grad[1]:
            dgate = (dlogits.t() @ x.to(s.dtype)).to(gate_w.dtype)
        return dx, dgate, None, None, None, None


def route_autograd(
    x: Tensor, gate_w: Tensor, bias: Tensor, scaling: float
) -> tuple[Tensor, Tensor, Tensor]:
    """:func:`route` for the trainer: the same bits, and weights that carry the gradient to ``x``
    as Megatron's router does (the expert choice and the logits stay without gradient)."""
    with torch.no_grad():
        w, ids, logits = route(x.detach(), gate_w.detach(), bias, scaling)
    if torch.is_grad_enabled() and (x.requires_grad or gate_w.requires_grad):
        w = _RouterWeightsFn.apply(x, gate_w, w, ids, logits, scaling)
    return w, ids, logits


def weights_for_ids(logits: Tensor, ids: Tensor, scaling: float) -> Tensor:
    """Router weights of replayed ids (R3) from this run's logits (#960
    ``strict_weights_for_ids``)."""
    from rl_engine.ops.moe.k31_moe_layer import strict_weights_for_ids

    return strict_weights_for_ids(logits, ids, scaling)


@traced("expert_plan")
def expert_plan(ids: Tensor, lo: int, hi: int) -> list[tuple[int, Tensor, Tensor]]:
    """``[(expert, token rows, slots)]`` for experts ``lo <= e < hi``, ascending expert, rows in
    ascending (token, slot) order. One device->host copy."""
    ids_h = ids.cpu()
    plan = []
    for e in torch.unique(ids_h).tolist():
        if not lo <= e < hi:
            continue
        tok, slot = (ids_h == e).nonzero(as_tuple=True)
        plan.append((int(e), tok, slot))
    return plan


__all__ = [
    "one_owner_all_reduce",
    "quack_linear",
    "require_gemm",
    "row_slices",
    "mlp_row_slices",
    "require_tile_gemm",
    "GEMM_PROFILE",
    "INDEXER_PROFILE",
    "MLA_PROFILE",
    "MLADims",
    "MOE_PROFILE",
    "SPARSE_ATTN_PROFILE",
    "TP_REDUCE_PROFILE",
    "canonical_rmsnorm",
    "combine_slots",
    "dequant_mxfp4",
    "dequant_mxfp4_experts",
    "dequant_mxfp4_reference",
    "det_tree_linear",
    "expert_mlp",
    "expert_plan",
    "fixed_tree",
    "fixed_tree_reference",
    "gemm_impl",
    "gemm_kernel",
    "group_row_tile",
    "pad_columns",
    "indexer_logits_rows",
    "indexer_logits_reference",
    "indexer_logits_tree",
    "indexer_payload",
    "k_slices",
    "mla_expand_kv",
    "mla_expand_kv_parts",
    "mla_gated_output",
    "mla_latent",
    "mla_queries",
    "route",
    "select_topk",
    "situ",
    "sparse_attention",
    "sparse_attention_autograd",
    "sparse_attention_backward",
    "sparse_attention_latent_rows",
    "sparse_attention_reference",
    "strict_linear",
    "tp_all_reduce",
    "tp_reduce_scatter",
    "tp_tree_all_reduce",
    "traced",
    "tree_sum",
    "weights_for_ids",
]
