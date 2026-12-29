# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Kimi-K3.1 full-strict arithmetic shared by the Miles Megatron trainer and the SGLang rollout.

ARITH ``v4`` binds the seams that ``v1``-``v3`` leave native on both sides: every dense / LoRA-base
GEMM, the TP reductions, the MLA + DSA attention block (projections, indexer, top-2048, sparse
attention, output gate), the latent-MoE block (router weights, MXFP4 experts, slot combine) and the
LM-head GEMM. Both bindings call the functions below, so a trainer row and a rollout row run the
same arithmetic by construction; nothing here depends on the framework.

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

import functools
import math
import os
from typing import Any, Callable, Optional, Sequence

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
#: finest TP the canonical K chunking supports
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


def fixed_tree(parts: Sequence[Tensor]) -> Tensor:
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


class _StrictLinearFn(torch.autograd.Function):
    """Forward: :func:`det_tree_linear`. Backward: plain autograd math (not strict)."""

    @staticmethod
    def forward(ctx, x: Tensor, w: Tensor) -> Tensor:
        ctx.save_for_backward(x, w)
        shape = x.shape
        y = det_tree_linear(x.reshape(-1, shape[-1]), w)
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
        return dx, dw


@functools.lru_cache(maxsize=None)
def group_row_tile() -> int:
    """Rows each group of :func:`det_grouped_linear` is padded to. The SM90 kernel needs whole
    128-row tiles; every other kernel takes any row count, and padding would only be computed
    and thrown away. Rows never mix, so the padding changes no bit."""
    if not torch.cuda.is_available():
        return 1
    from rl_engine.backends.extension import _C

    return int(_C.det_gemm_group_row_tile())


@functools.lru_cache(maxsize=None)
def gemm_kernel() -> str:
    """The kernel behind this process's det-GEMMs (recorded in both readbacks): its bits are part
    of the v4 contract, and an extension built without the tile kernel has other bits."""
    if not torch.cuda.is_available():
        return "cpu"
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


@traced("grouped_gemm")
def det_grouped_linear(x: Tensor, w: Tensor, row_group: Tensor) -> Tensor:
    """Row ``r`` of ``x [R, K]`` times ``w[row_group[r]] [N, K]^T`` (BF16 in / out).

    ``R`` is a multiple of :func:`group_row_tile` and every tile of that many rows belongs to
    one group (callers pad each group). Each row has the bits of :func:`det_tree_linear` on its
    group's rows: the CUDA kernel is the det-GEMM with a per-group B offset, and its kernel
    choice mirrors the plain call. Off the GPU it is that per-group loop."""
    if x.dtype != torch.bfloat16 or w.dtype != torch.bfloat16:
        raise TypeError(f"det_grouped_linear takes BF16, got {x.dtype} x {w.dtype}")
    if x.shape[1] % K_TREE_LEAF or canonical_k_chunks(x.shape[1]) != 1:
        raise ValueError(f"det_grouped_linear: K={x.shape[1]} needs the single-chunk K-tree")
    if not x.is_cuda:
        out = x.new_empty((x.shape[0], w.shape[1]))
        groups, runs = torch.unique_consecutive(row_group, return_counts=True)
        r0 = 0
        for g, n in zip(groups.tolist(), runs.tolist()):
            out[r0 : r0 + n] = det_tree_linear(x[r0 : r0 + n], w[g])
            r0 += n
        return out
    from rl_engine.backends.extension import _C

    n = w.shape[1]
    w = pad_columns(w)
    y = _C.det_gemm_grouped_rhs_transposed(
        x.contiguous(), w.contiguous(), row_group.to(torch.int32)
    )
    return y if w.shape[1] == n else y[:, :n].contiguous()


@traced("gemm")
def strict_linear(x: Tensor, w: Tensor, bias: Optional[Tensor] = None) -> Tensor:
    """``F.linear`` with a det-GEMM forward on any leading shape (BF16)."""
    x_dtype = x.dtype
    if x.dtype != torch.bfloat16:
        x = x.to(torch.bfloat16)
    if w.dtype != torch.bfloat16:
        w = w.to(torch.bfloat16)
    if torch.is_grad_enabled() and (x.requires_grad or w.requires_grad):
        y = _StrictLinearFn.apply(x, w)
    else:
        shape = x.shape
        y = det_tree_linear(x.reshape(-1, shape[-1]), w).reshape(*shape[:-1], w.shape[0])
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


@traced("tp_reduce")
def tp_tree_all_reduce(partial: Tensor, group: Any) -> Tensor:
    """Sum of every TP rank's ``partial`` with the item 31 fixed tree (forward only)."""
    if group is None or dist.get_world_size(group) == 1:
        return partial
    world = dist.get_world_size(group)
    flat = partial.reshape(-1, partial.shape[-1]) if partial.dim() > 1 else partial.view(1, -1)
    rows = flat.shape[0]
    row_bytes = max(1, flat.shape[1] * flat.element_size() * world)
    step = max(1, TP_REDUCE_CHUNK_BYTES // row_bytes)
    out = torch.empty_like(flat)
    for i in range(0, max(rows, 1), step):
        j = min(rows, i + step)
        if j <= i:
            break
        parts = _gather_rank_ordered(flat[i:j], group)
        out[i:j] = fixed_tree(list(parts.unbind(0)))
    return out.view(partial.shape)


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


@traced("sparse_attention")
def sparse_attention(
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


@traced("sparse_attention")
def sparse_attention_latent_rows(
    q: Tensor,
    latent: Tensor,
    rows: Tensor,
    idx: Tensor,
    expand: Callable[[Tensor], tuple[Tensor, Tensor]],
    *,
    scale: float,
    max_valid: int,
    chunk: int = 16,
) -> Tensor:
    """:func:`sparse_attention` when every query row has its own latent table (a decode batch):
    query ``t`` reads ``latent[rows[t], idx[t]]``. Only the selected latent rows go through
    ``expand`` (:func:`mla_expand_kv`, row-wise), so their K / V have the bits of the
    full-table expansion; slot order, trees and the power-of-two slot trim are the same.

    ``max_valid`` bounds the valid ids of every row (the caller knows it on the host), so no
    length is read back from the device."""
    t, h, _ = q.shape
    width = min(_next_pow2(max(1, max_valid)), idx.shape[1])
    out = None
    for i in range(0, t, chunk):
        ids = idx[i : i + chunk, :width]
        valid = ids >= 0
        c = ids.shape[0]
        lat = latent[rows[i : i + chunk, None], ids.clamp(min=0).long()]  # [c, width, D]
        gk, gv = expand(lat.reshape(c * width, -1))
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


class _SparseAttnFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, idx, scale, chunk):
        ctx.save_for_backward(q, k, v, idx)
        ctx.scale = scale
        with torch.no_grad():
            return sparse_attention(q, k, v, idx, scale=scale, chunk=chunk)

    @staticmethod
    def backward(ctx, do):
        q, k, v, idx = ctx.saved_tensors
        dq = torch.zeros(q.shape, dtype=torch.float32, device=q.device)
        dk = torch.zeros(k.shape, dtype=torch.float32, device=q.device)
        dv = torch.zeros(v.shape, dtype=torch.float32, device=q.device)
        step = 8
        for i in range(0, q.shape[0], step):
            ids, valid, gk, gv = _gather_chunk(k, v, idx[i : i + step])
            with torch.enable_grad():
                qi = q[i : i + step].float().requires_grad_()
                gk = gk.requires_grad_()
                gv = gv.requires_grad_()
                o = _chunk_attention(qi, gk, gv, valid, ctx.scale)
                dqi, dgk, dgv = torch.autograd.grad(o, (qi, gk, gv), do[i : i + step].float())
            dq[i : i + step] = dqi
            sel = ids.clamp(min=0).long().reshape(-1)
            m = valid.reshape(-1)
            dk.index_add_(0, sel[m], dgk.reshape(-1, *dgk.shape[2:])[m])
            dv.index_add_(0, sel[m], dgv.reshape(-1, *dgv.shape[2:])[m])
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
    s = latent.shape[0]
    kvb = kv_b(latent[:, : d.kv_lora].contiguous()).view(s, d.local_heads, d.qk_nope + d.v_head)
    k_nope, v = kvb[..., : d.qk_nope], kvb[..., d.qk_nope :]
    extra = latent[:, d.kv_lora :].unsqueeze(1).expand(-1, d.local_heads, -1)
    return torch.cat([k_nope, extra], dim=-1).contiguous(), v.contiguous()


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
def dequant_mxfp4_experts(packed: Tensor, scale: Tensor, experts: Tensor, cols: int) -> Tensor:
    """``[G, rows, cols]`` BF16 of ``experts [G]`` out of ``packed [E, rows, cols / 2]``: each
    expert's :func:`dequant_mxfp4`, stacked (elementwise, so stacking changes no bit)."""
    if packed.is_cuda:
        return _dequant_mxfp4_cuda(packed, scale, experts, cols)
    g, rows = experts.shape[0], packed.shape[1]
    flat_p = packed[experts].reshape(g * rows, -1)
    flat_s = scale[experts].reshape(g * rows, -1)
    return dequant_mxfp4_reference(flat_p, flat_s, cols).view(g, rows, cols)


def _dequant_mxfp4_cuda(packed: Tensor, scale: Tensor, experts: Tensor, cols: int) -> Tensor:
    from rl_engine.backends.extension import _C

    if packed.shape[-1] * 2 != cols:
        raise ValueError(f"MXFP4 rows of {packed.shape[-1]} bytes do not hold {cols} elements")
    return _C.k31_mxfp4_dequant_indexed(
        packed.view(torch.uint8), scale.view(torch.uint8), experts.long()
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
def situ(gate_up: Tensor, beta: float, linear_beta: float) -> Tensor:
    """The #931 SiTU-GLU kernel (``situ_glu`` seam, both sides) on ``[.., 2 * I]``."""
    from rl_engine.ops.activation.situ_glu import situ_glu

    return situ_glu(gate_up.contiguous(), beta=beta, linear_beta=linear_beta, impl="cuda")


def lora_add(base: Tensor, delta: Tensor, scale: float) -> Tensor:
    """``base + scale * delta`` in FP32, one BF16 rounding: Miles' ``torch.add(out, delta,
    alpha=scale)``, the order every strict LoRA seam uses on both sides."""
    return torch.add(base, delta.to(base.dtype), alpha=float(scale))


def lora_delta(x: Tensor, a: Tensor, b: Tensor) -> Tensor:
    """Unscaled ``B (A x)``: two det-GEMMs, the down projection rounded to BF16 between them."""
    return strict_linear(strict_linear(x, a), b)


@traced("row_lora")
def row_lora_partial(
    x: Tensor, w: Tensor, a: Tensor, b: Tensor, scale: float, world: int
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
    if world < 1 or CANONICAL_TP % world:
        raise ValueError(f"row LoRA: TP {world} does not divide the canonical {CANONICAL_TP}")
    slices = CANONICAL_TP // world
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
    """One expert over its full intermediate (the trainer, EP): ``w2 act (+ s b2 a2 act)``."""
    act = expert_act(x, w1, w3, beta, linear_beta, lora)
    out = strict_linear(act, w2)
    if lora is not None and lora.a2 is not None:
        out = lora_add(out, lora_delta(act, lora.a2, lora.b2), lora.scale)
    return out


def expert_mlp_partial(
    x: Tensor,
    w1: Tensor,
    w3: Tensor,
    w2: Tensor,
    beta: float,
    linear_beta: float,
    lora: ExpertLoRA | None = None,
) -> tuple[Tensor, Tensor | None]:
    """One expert on this rank's intermediate shard (the rollout, TP-MoE): the K-slice partials
    of ``w2 act`` and of the down adapter's ``a2 act``. The fixed TP tree completes both (the
    shards are subtrees of the full-K det-GEMM); the caller then applies ``b2`` and adds it with
    :func:`lora_add`, as :func:`expert_mlp` does."""
    act = expert_act(x, w1, w3, beta, linear_beta, lora)
    inner = None
    if lora is not None and lora.a2 is not None:
        inner = strict_linear(act, lora.a2)
    return strict_linear(act, w2), inner


@traced("combine_slots")
def combine_slots(out: Tensor, w: Tensor) -> Tensor:
    """``sum_s w[:, s] * out[:, s]`` in router slot order, FP32, one rounding (#1040 combine)."""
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
    "gemm_kernel",
    "group_row_tile",
    "pad_columns",
    "indexer_logits_rows",
    "indexer_logits_tree",
    "indexer_payload",
    "mla_expand_kv",
    "mla_gated_output",
    "mla_latent",
    "mla_queries",
    "route",
    "select_topk",
    "situ",
    "sparse_attention",
    "sparse_attention_autograd",
    "sparse_attention_latent_rows",
    "strict_linear",
    "tp_all_reduce",
    "tp_reduce_scatter",
    "tp_tree_all_reduce",
    "traced",
    "tree_sum",
    "weights_for_ids",
]
