# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""PyTorch goldens for the Kimi-K3.1 DSA sparse attention forward (RFC #924 item 17).

Numeric profile ``k31-sparse-attn-tree-fp32-v1``. For one query row ``t`` and head ``h`` with
selected key ids ``idx[t, 0..K-1]`` (``-1`` = padding slot):

1. ``s[slot] = tree_D(q[t, h, :] * k[id, hk, :]) * scale``: elementwise FP32 products (exact for
   BF16 inputs), summed over the head dimension with the fold-halves tree of :func:`tree_sum`
   (zero padded to a power of two), then one FP32 multiply by ``scale``.
2. ``m = max(s)`` over the valid slots (exact); padding slots hold ``-inf``.
3. ``p[slot] = exp(s[slot] - m)``; padding slots hold ``+0``.
4. ``denom = tree_K(p)``, ``num[d] = tree_K(p[slot] * v[id, hk, d])``: the same fold-halves tree
   over the slot axis zero padded to ``next_pow2(K)``.
5. ``o[d] = num[d] / denom`` (FP32, IEEE division) and ``lse = m + log(denom)``.

Slot order is the top-k order (the #932 stable order), not the key-id order. Every output row
depends only on its own query row, its own index row and the selected key/value rows, so it
does not depend on the batch, on the number of query rows, on the key-table capacity or on the
padding width ``K`` (zero padding of a fold-halves tree adds exact ``+0``). A row with no valid
slot returns ``o = 0`` and ``lse = -inf``.

``hk = h // (H // H_kv)``: ``H_kv == H`` is the non-absorbed K3.1 layout (``K [S, H, 192]``,
``V [S, H, 128]``), ``H_kv == 1`` the absorbed latent layout (``K = latent [S, 1, 576]``,
``V = latent[..., :512]``).

``dsa_sparse_attention_golden`` gathers the selected rows by index (the operator's form);
``dsa_sparse_attention_masked_reference`` never indexes with ``idx``: it scores every key of
the table densely and selects with an explicit one-hot mask, so an index bug in the gather
shows up as a bit difference. ``dsa_sparse_attention_dense_fp64`` is the textbook masked
softmax over the whole key table in FP64, a tolerance check of the semantics.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor

__all__ = [
    "SPARSE_ATTN_PROFILE",
    "dsa_sparse_attention_dense_fp64",
    "dsa_sparse_attention_golden",
    "dsa_sparse_attention_masked_reference",
    "next_pow2",
    "tree_sum",
]

SPARSE_ATTN_PROFILE = "k31-sparse-attn-tree-fp32-v1"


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


def _softmax_tail(s: Tensor, gv: Tensor, valid: Tensor) -> tuple[Tensor, Tensor]:
    """Steps 2-5 on slot-space scores ``s [T, K, H]`` and values ``gv [T, K, H, Dv]``."""
    vh = valid.unsqueeze(-1)  # [T, K, 1]
    s = s.masked_fill(~vh, -math.inf)
    m = s.amax(1)  # [T, H]
    has = valid.any(1).unsqueeze(-1)  # [T, 1]
    m_safe = torch.where(has, m, torch.zeros_like(m))
    p = torch.where(vh, torch.exp(s - m_safe.unsqueeze(1)), torch.zeros_like(s))
    denom = tree_sum(p, 1)  # [T, H]
    num = tree_sum(torch.where(vh.unsqueeze(-1), p.unsqueeze(-1) * gv, torch.zeros_like(gv)), 1)
    o = num / torch.where(has, denom, torch.ones_like(denom)).unsqueeze(-1)
    o = torch.where(has.unsqueeze(-1), o, torch.zeros_like(o))
    lse = torch.where(has, m + torch.log(denom), torch.full_like(m, -math.inf))
    return o, lse


def _scale_t(scale: float, device: torch.device) -> Tensor:
    return torch.tensor(float(scale), dtype=torch.float32, device=device)


def dsa_sparse_attention_golden(
    q: Tensor, k: Tensor, v: Tensor, idx: Tensor, *, scale: float, chunk: int = 8
) -> tuple[Tensor, Tensor]:
    """Gather-form golden: ``(o FP32 [T, H, Dv], lse FP32 [T, H])``.

    Rows are processed ``chunk`` at a time; rows are independent, so ``chunk`` changes no bit.
    Slots with ids outside ``[0, S)`` are padding.
    """
    heads, _ = _check(q, k, v, idx)
    t_len, s_kv = q.shape[0], k.shape[0]
    sc = _scale_t(scale, q.device)
    o = torch.empty(t_len, heads, v.shape[-1], dtype=torch.float32, device=q.device)
    lse = torch.empty(t_len, heads, dtype=torch.float32, device=q.device)
    for i in range(0, t_len, max(1, int(chunk))):
        ids = idx[i : i + chunk].long()
        valid = (ids >= 0) & (ids < s_kv)
        safe = torch.where(valid, ids, torch.zeros_like(ids))
        gk = _expand_heads(k[safe].float(), heads)  # [c, K, H, Dq]
        gv = _expand_heads(v[safe].float(), heads)  # [c, K, H, Dv]
        s = tree_sum(q[i : i + chunk].float().unsqueeze(1) * gk, -1) * sc  # [c, K, H]
        o[i : i + chunk], lse[i : i + chunk] = _softmax_tail(s, gv, valid)
    return o, lse


def dsa_sparse_attention_masked_reference(
    q: Tensor, k: Tensor, v: Tensor, idx: Tensor, *, scale: float
) -> tuple[Tensor, Tensor]:
    """Explicit-mask reference with the profile's arithmetic; never indexes with ``idx``.

    Scores ``q`` against every row of the key table, builds the one-hot mask
    ``sel[t, slot, j] = (idx[t, slot] == j)`` and moves scores and values into slot space as
    one-hot contractions. Each has at most one nonzero term, so it is exact and the result is
    bitwise equal to the golden whenever the gather picks the right rows (finite key/value
    tables). Memory is ``O(T * K * S)``: reduced fixtures only.
    """
    heads, _ = _check(q, k, v, idx)
    s_kv = k.shape[0]
    kf = _expand_heads(k.float(), heads)  # [S, H, Dq]
    vf = _expand_heads(v.float(), heads)  # [S, H, Dv]
    s_full = tree_sum(q.float().unsqueeze(1) * kf.unsqueeze(0), -1) * _scale_t(scale, q.device)
    keys = torch.arange(s_kv, device=q.device)
    sel = idx.long().unsqueeze(-1) == keys  # [T, K, S]
    # One-hot FP64 contractions: every output is 1 * x plus exact zeros, so it equals x
    # exactly in any summation order (FP64 also keeps TF32 out of the matmul).
    onehot = sel.double()
    s = torch.einsum("tks,tsh->tkh", onehot, s_full.double()).float()  # [T, K, H]
    gv = torch.einsum("tks,shd->tkhd", onehot, vf.double()).float()  # [T, K, H, Dv]
    return _softmax_tail(s, gv, sel.any(-1))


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
