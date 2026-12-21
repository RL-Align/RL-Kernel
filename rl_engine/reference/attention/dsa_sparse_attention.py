# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""PyTorch goldens for the Kimi-K3.1 DSA sparse attention forward (RFC #924 item 17).

Numeric profile ``k31-sparse-attn-tree-fp32-v2``. For one query row ``t`` with selected key
ids ``idx[t, 0..K-1]`` (ids outside ``[0, S)``, including ``-1``, are padding):

0. Canonical slots: the valid ids of the row sorted ascending (repeats kept), padding last.
   ``n`` = number of valid ids, ``L = max(32, next_pow2(n))`` = the row's slot-tree width.
   Slot ``j < n`` holds the ``j``-th smallest valid id; slots ``n..L-1`` are padding.
1. ``s[j] = tree_D(q[t, h, :] * k[id, hk, :]) * scale``: elementwise FP32 products (exact for
   BF16 inputs), summed over the head dimension with the fold-halves tree of :func:`tree_sum`
   (zero padded to a power of two), then one FP32 multiply by ``scale``.
2. ``m = max(s)`` over the valid slots (exact).
3. ``p[j] = exp(s[j] - m)`` for ``j < n``; padding slots hold ``+0``.
4. ``denom = pair_L(p)``, ``num[d] = pair_L(p[j] * v[id, hk, d])`` (padding leaves ``+0``):
   the adjacent-pair tree ``x[2i] + x[2i + 1]`` per level over the ``L`` canonical slots
   (:func:`pair_tree_sum`). It equals the fold-halves tree over the bit-reversed slot order.
5. ``o[d] = num[d] / denom`` (FP32, IEEE division) and ``lse = m + log(denom)``.

A row with no valid slot returns ``o = 0`` and ``lse = -inf``.

What changed from v1: v1 kept the caller's slot order and folded over ``next_pow2(K)``
slots. v2 sorts first, so a row's bits depend only on the *set* (multiset) of selected ids,
not on their order and not on the padding width ``K``; and the tree width follows the valid
length, so short contexts skip the padding work. ``L`` is part of the definition: a wider
zero-padded tree gives the same value except that it turns a ``-0`` root into ``+0``.

Every output row depends only on its own query row, its own index row and the selected
key/value rows, so it does not depend on the batch, on the number of query rows, on the
key-table capacity, on the padding width ``K`` or on the order of the ids.

``hk = h // (H // H_kv)``: ``H_kv == H`` is the non-absorbed K3.1 layout (``K [S, H, 192]``,
``V [S, H, 128]``), ``H_kv == 1`` the absorbed latent layout (``K = latent [S, 1, 576]``,
``V = latent[..., :512]``).

``dsa_sparse_attention_golden`` gathers the selected rows by index (the operator's form);
``dsa_sparse_attention_masked_reference`` never indexes with ``idx``: it scores every key of
the table densely, builds the canonical slot space from a key mask and moves scores and
values into it with one-hot contractions, so an index bug in the gather shows up as a bit
difference. ``dsa_sparse_attention_dense_fp64`` is the textbook masked softmax over the
whole key table in FP64, a tolerance check of the semantics.

Paged caches: ``paged_slot_ids`` maps logical ids (positions in a request's sequence) to
physical rows of the flat ``[num_blocks * block_size, D]`` view of a paged latent cache,
*after* canonical sorting, so the physical block layout never changes the bits.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor

__all__ = [
    "SPARSE_ATTN_PROFILE",
    "canonicalize_ids",
    "canonicalize_paged_ids",
    "dsa_sparse_attention_dense_fp64",
    "dsa_sparse_attention_golden",
    "dsa_sparse_attention_golden_canonical",
    "dsa_sparse_attention_masked_reference",
    "next_pow2",
    "pair_tree_sum",
    "paged_slot_ids",
    "slot_tree_width",
    "tree_sum",
]

SPARSE_ATTN_PROFILE = "k31-sparse-attn-tree-fp32-v2"
MIN_SLOT_TREE = 32


def next_pow2(n: int) -> int:
    return 1 << max(0, (int(n) - 1).bit_length())


def tree_sum(x: Tensor, dim: int) -> Tensor:
    """Fold-halves tree sum over ``dim`` (zero padded to a power of two).

    ``x[i] + x[i + m/2]`` at every level, elementwise IEEE adds only, so the result depends on
    the element order along ``dim`` and nothing else. Same tree as the v4 strict math.
    """
    dim = dim % x.dim()
    n = x.shape[dim]
    m = next_pow2(n)
    if m != n:
        pad = list(x.shape)
        pad[dim] = m - n
        x = torch.cat([x, x.new_zeros(pad)], dim=dim)
    while m > 1:
        m //= 2
        x = x.narrow(dim, 0, m) + x.narrow(dim, m, m)
    return x.squeeze(dim)


def slot_tree_width(n_valid: Tensor) -> Tensor:
    """Per-row slot-tree width ``L = max(32, next_pow2(n_valid))`` (int64, same shape)."""
    n = n_valid.long().clamp_min(1)
    width = torch.ones_like(n)
    while bool((width < n).any()):
        width = torch.where(width < n, width * 2, width)
    return width.clamp_min(MIN_SLOT_TREE)


def pair_tree_sum(x: Tensor, dim: int, width: Tensor) -> Tensor:
    """Adjacent-pair tree sum over ``dim`` with a per-row width.

    ``x`` has rows along dim 0; ``width[r]`` is the number of leaves of row ``r``, a power of
    two at most ``max(32, next_pow2(x.shape[dim]))``. Each level adds ``x[2i] + x[2i + 1]``;
    row ``r`` takes entry 0 after ``log2(width[r])`` levels, so leaves past its width never
    enter its sum. Elementwise IEEE adds only.
    """
    dim = dim % x.dim()
    n = x.shape[dim]
    m = max(next_pow2(max(n, 1)), MIN_SLOT_TREE)
    if m != n:
        pad = list(x.shape)
        pad[dim] = m - n
        x = torch.cat([x, x.new_zeros(pad)], dim=dim)
    shape = [x.shape[0]] + [1] * (x.dim() - 2)
    w = width.to(x.device).long().view(shape)
    out = x.narrow(dim, 0, 1).squeeze(dim)
    level = 1
    while m > 1:
        x = x.narrow(dim, 0, m).unflatten(dim, (m // 2, 2))
        x = x.select(dim + 1, 0) + x.select(dim + 1, 1)
        m //= 2
        level *= 2
        out = torch.where(w == level, x.narrow(dim, 0, 1).squeeze(dim), out)
    return out


def canonicalize_ids(idx: Tensor, bound: int) -> tuple[Tensor, Tensor]:
    """Canonical slot order: ``(ids [T, K] int64, n_valid [T] int64)``.

    Ids in ``[0, bound)`` are valid; they are sorted ascending (repeats kept) and moved to
    the front, padding (``-1``) to the back.
    """
    ids = idx.long()
    valid = (ids >= 0) & (ids < bound)
    big = torch.iinfo(torch.int64).max
    key = torch.where(valid, ids, torch.full_like(ids, big))
    key = key.sort(dim=-1).values
    n_valid = valid.sum(-1)
    canon = torch.where(key == big, torch.full_like(key, -1), key)
    return canon, n_valid


def paged_slot_ids(
    canon: Tensor, block_table: Tensor, token_req: Tensor, block_size: int, total_slots: int
) -> Tensor:
    """Map canonical logical ids to rows of the flat paged view (``-1`` stays padding).

    ``row = block_table[token_req[t], id // block_size] * block_size + id % block_size``;
    a logical id past the table, a negative block entry or a row outside ``[0, total_slots)``
    becomes padding. Sorting happens before this mapping, on logical ids.
    """
    ids = canon.long()
    bt = block_table.long()
    req = token_req.long().unsqueeze(-1).expand_as(ids)
    blk = torch.div(ids, block_size, rounding_mode="floor")
    ok = (ids >= 0) & (blk < bt.shape[1]) & (req >= 0) & (req < bt.shape[0])
    phys_blk = bt[req.clamp(0, bt.shape[0] - 1), blk.clamp(0, bt.shape[1] - 1)]
    rows = phys_blk * block_size + ids.remainder(block_size)
    ok = ok & (phys_blk >= 0) & (rows < total_slots)
    return torch.where(ok, rows, torch.full_like(rows, -1))


def canonicalize_paged_ids(
    idx: Tensor, block_table: Tensor, token_req: Tensor, block_size: int, total_slots: int
) -> tuple[Tensor, Tensor]:
    """Paged step 0: ``(rows [T, K] int64, n_valid [T] int64)`` over the flat paged view.

    A logical id is valid when it maps to a legal physical row. Valid logical ids are sorted
    ascending first, then mapped, so the result does not depend on where the blocks live.
    """
    ok = paged_slot_ids(idx, block_table, token_req, block_size, total_slots) >= 0
    logical = torch.where(ok, idx.long(), torch.full_like(idx, -1, dtype=torch.long))
    canon, n_valid = canonicalize_ids(logical, torch.iinfo(torch.int64).max)
    return paged_slot_ids(canon, block_table, token_req, block_size, total_slots), n_valid


def _check(q: Tensor, k: Tensor, v: Tensor, idx: Tensor) -> tuple[int, int]:
    if q.dim() != 3 or k.dim() != 3 or v.dim() != 3:
        raise ValueError("q [T, H, Dq], k [S, Hkv, Dq], v [S, Hkv, Dv] must be 3-D")
    if idx.dim() != 2 or idx.shape[0] != q.shape[0]:
        raise ValueError(f"idx must be [T, K] with T={q.shape[0]}, got {tuple(idx.shape)}")
    if idx.is_floating_point():
        raise ValueError("idx must be an integer tensor")
    heads, hkv = q.shape[1], k.shape[1]
    if v.shape[1] != hkv or k.shape[0] != v.shape[0] or k.shape[2] != q.shape[2]:
        raise ValueError("k/v shapes do not match q")
    if hkv < 1 or heads % hkv:
        raise ValueError(f"H={heads} must be a multiple of H_kv={hkv}")
    return heads, hkv


def _expand_heads(x: Tensor, heads: int) -> Tensor:
    """``[..., Hkv, D] -> [..., H, D]`` with head ``h`` reading kv head ``h // (H // Hkv)``."""
    hkv = x.shape[-2]
    if hkv == heads:
        return x
    return x.repeat_interleave(heads // hkv, dim=-2)


def _softmax_tail(s: Tensor, gv: Tensor, valid: Tensor, width: Tensor) -> tuple[Tensor, Tensor]:
    """Steps 2-5 on canonical-slot scores ``s [T, K, H]`` and values ``gv [T, K, H, Dv]``."""
    if s.shape[1] == 0:  # no slot at all: every row is the empty row
        return gv.new_zeros((s.shape[0], *gv.shape[2:])), s.new_full(
            (s.shape[0], s.shape[2]), -math.inf
        )
    vh = valid.unsqueeze(-1)  # [T, K, 1]
    s = s.masked_fill(~vh, -math.inf)
    m = s.amax(1)  # [T, H]
    has = valid.any(1).unsqueeze(-1)  # [T, 1]
    m_safe = torch.where(has, m, torch.zeros_like(m))
    p = torch.where(vh, torch.exp(s - m_safe.unsqueeze(1)), torch.zeros_like(s))
    denom = pair_tree_sum(p, 1, width)  # [T, H]
    pv = torch.where(vh.unsqueeze(-1), p.unsqueeze(-1) * gv, torch.zeros_like(gv))
    num = pair_tree_sum(pv, 1, width)
    o = num / torch.where(has, denom, torch.ones_like(denom)).unsqueeze(-1)
    o = torch.where(has.unsqueeze(-1), o, torch.zeros_like(o))
    lse = torch.where(has, m + torch.log(denom), torch.full_like(m, -math.inf))
    return o, lse


def _scale_t(scale: float, device: torch.device) -> Tensor:
    return torch.tensor(float(scale), dtype=torch.float32, device=device)


def dsa_sparse_attention_golden_canonical(
    q: Tensor, k: Tensor, v: Tensor, canon: Tensor, *, scale: float, chunk: int = 8
) -> tuple[Tensor, Tensor]:
    """Steps 1-5 on ids already in canonical order (valid ids first, ``-1`` padding last).

    Used directly for paged caches (canonical logical ids mapped to physical rows, which
    must not be re-sorted). Rows are processed ``chunk`` at a time; rows are independent,
    so ``chunk`` changes no bit.
    """
    heads, _ = _check(q, k, v, canon)
    t_len, s_kv = q.shape[0], k.shape[0]
    sc = _scale_t(scale, q.device)
    o = torch.empty(t_len, heads, v.shape[-1], dtype=torch.float32, device=q.device)
    lse = torch.empty(t_len, heads, dtype=torch.float32, device=q.device)
    for i in range(0, t_len, max(1, int(chunk))):
        ids = canon[i : i + chunk].long()
        valid = (ids >= 0) & (ids < s_kv)
        width = slot_tree_width(valid.sum(-1))
        safe = torch.where(valid, ids, torch.zeros_like(ids))
        gk = _expand_heads(k[safe].float(), heads)  # [c, K, H, Dq]
        gv = _expand_heads(v[safe].float(), heads)  # [c, K, H, Dv]
        s = tree_sum(q[i : i + chunk].float().unsqueeze(1) * gk, -1) * sc  # [c, K, H]
        o[i : i + chunk], lse[i : i + chunk] = _softmax_tail(s, gv, valid, width)
    return o, lse


def dsa_sparse_attention_golden(
    q: Tensor, k: Tensor, v: Tensor, idx: Tensor, *, scale: float, chunk: int = 8
) -> tuple[Tensor, Tensor]:
    """Gather-form golden: ``(o FP32 [T, H, Dv], lse FP32 [T, H])``.

    Canonicalizes ``idx`` (step 0), then runs :func:`dsa_sparse_attention_golden_canonical`.
    Ids outside ``[0, S)`` are padding. Valid ids must be distinct within a row, as the
    operator requires: a repeated id is counted once per slot here, but once per key in
    :func:`dsa_sparse_attention_masked_reference`.
    """
    _check(q, k, v, idx)
    canon, _ = canonicalize_ids(idx, k.shape[0])
    return dsa_sparse_attention_golden_canonical(q, k, v, canon, scale=scale, chunk=chunk)


def _one_hot_move(equation: str, onehot: Tensor, x: Tensor) -> Tensor:
    """Exact one-hot contraction of FP32 ``x``: at most one nonzero term per output.

    The exact zeros of the other terms would turn a ``-0.0`` into ``+0.0``, so magnitude and
    sign bit move separately.
    """
    magnitude = torch.einsum(equation, onehot, x.abs().double())
    negative = torch.einsum(equation, onehot, torch.signbit(x).double()) > 0
    return torch.where(negative, -magnitude, magnitude).float()


def dsa_sparse_attention_masked_reference(
    q: Tensor, k: Tensor, v: Tensor, idx: Tensor, *, scale: float
) -> tuple[Tensor, Tensor]:
    """Explicit-mask reference with the profile's arithmetic; never indexes with ``idx``.

    Scores ``q`` against every row of the key table and builds the key mask
    ``keep[t, j] = any(idx[t, :] == j)``. The canonical slot of a kept key is its rank among
    the kept keys of the row (a prefix count), and the one-hot matrix
    ``sel[t, slot, j] = keep[t, j] and rank[t, j] == slot`` moves scores and values into
    slot space. Each contraction has at most one nonzero term, so it is exact and the result
    is bitwise equal to the golden whenever the gather picks the right rows (finite key/value
    tables, no repeated id). Memory is ``O(T * K * S)``: reduced fixtures only.
    """
    heads, _ = _check(q, k, v, idx)
    s_kv = k.shape[0]
    kf = _expand_heads(k.float(), heads)  # [S, H, Dq]
    vf = _expand_heads(v.float(), heads)  # [S, H, Dv]
    s_full = tree_sum(q.float().unsqueeze(1) * kf.unsqueeze(0), -1) * _scale_t(scale, q.device)
    keys = torch.arange(s_kv, device=q.device)
    keep = (idx.long().unsqueeze(-1) == keys).any(1)  # [T, S]
    rank = keep.long().cumsum(-1) - 1  # [T, S]
    slots = torch.arange(idx.shape[1], device=q.device)
    sel = keep.unsqueeze(1) & (rank.unsqueeze(1) == slots.view(1, -1, 1))  # [T, K, S]
    # One-hot FP64 contractions: every output is 1 * x plus exact zeros, so it equals x
    # exactly in any summation order (FP64 also keeps TF32 out of the matmul).
    onehot = sel.double()
    s = _one_hot_move("tks,tsh->tkh", onehot, s_full)  # [T, K, H]
    gv = _one_hot_move("tks,shd->tkhd", onehot, vf)  # [T, K, H, Dv]
    valid = sel.any(-1)
    return _softmax_tail(s, gv, valid, slot_tree_width(keep.sum(-1)))


def dsa_sparse_attention_dense_fp64(
    q: Tensor, k: Tensor, v: Tensor, idx: Tensor, *, scale: float
) -> tuple[Tensor, Tensor]:
    """Textbook FP64 softmax over the whole key table with unselected keys masked to ``-inf``.

    Set semantics (key-id order, duplicates collapse), FP64 throughout: only a tolerance
    check of what the operator computes, not of how.
    """
    heads, _ = _check(q, k, v, idx)
    s_kv = k.shape[0]
    kd = _expand_heads(k.double(), heads)
    vd = _expand_heads(v.double(), heads)
    s = torch.einsum("thd,shd->ths", q.double(), kd) * float(scale)
    keep = torch.zeros(q.shape[0], s_kv, dtype=torch.bool, device=q.device)
    ids = idx.long()
    valid = (ids >= 0) & (ids < s_kv)
    rows = torch.arange(q.shape[0], device=q.device).unsqueeze(1).expand_as(ids)
    keep[rows[valid], ids[valid]] = True
    s = s.masked_fill(~keep.unsqueeze(1), -math.inf)
    lse = torch.logsumexp(s, -1)
    p = torch.exp(s - lse.unsqueeze(-1)).nan_to_num(0.0)
    o = torch.einsum("ths,shd->thd", p, vd)
    return o, lse
