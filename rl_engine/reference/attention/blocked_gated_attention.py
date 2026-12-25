# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Layout-invariant reference for Muse Glimmer F3/F4: packed training, paged steps, KV writes.

``rl_engine.ops.attention`` reaches this module only for an explicit ``backend="reference"``.
The strict CUDA/Triton kernels anchor key blocks to absolute position zero, so a query's bytes
do not depend on how its sequence was packed, chunked or paged. The FP64 / FP32 golds in
``gated_attention.py`` judge accuracy and lack that property. This reference has it on any
device, so model-level train == prefill == chunked prefill == decode checks run on CPU:

* keys in 64-key blocks and queries in 64-row tiles, both aligned to absolute position zero,
  so a token always sits in the same lane of the same tile. Every product is a fixed-shape FP32
  ``bmm``, so a row's bytes depend only on its own inputs (the assumption the softcap LM-head
  reference makes for its fixed row blocks);
* two passes: the exact maximum over visible keys, then ascending-block accumulation of the
  ``exp`` sum (64-wide half-split tree) and of ``P @ V``. A block a row cannot see leaves that
  row untouched, so trimming invisible blocks (an evicted prefix) changes nothing;
* ``y = B(B(attention) * sigmoid(gate))``, as the kernels.

It does not reproduce the kernels' bits, is slow, and accepts any GQA head counts with
128-wide heads. Paged metadata is validated on the host with the kernels' rules.
"""

from __future__ import annotations

import torch
from torch import Tensor

from rl_engine.contracts.operators.gated_attention import (
    BLOCK_N,
    CHUNK_KV,
    HEAD_DIM,
    LOCAL_WINDOW,
    MAX_CONTEXT,
    PAGE_SIZE,
    SOFTMAX_SCALE,
)

TILE_M = BLOCK_N

__all__ = [
    "ReferencePagedStep",
    "TILE_M",
    "packed_forward",
    "paged_forward",
    "write_kv_cache",
]


def _half_sum(x: Tensor) -> Tensor:
    width = x.shape[-1]
    while width > 1:
        width //= 2
        x = x[..., :width] + x[..., width:]
    return x[..., 0]


def _attend(q: Tensor, k: Tensor, v: Tensor, q_start: int, key_start: int, window) -> Tensor:
    """One sequence. ``q [Tq, Hq, D]`` at positions ``q_start + i``; ``k/v [Lk, Hk, D]`` at
    positions ``key_start + j`` (a multiple of ``BLOCK_N``). Returns FP32 ``[Tq, Hq, D]``."""
    tq, hq, d = q.shape
    lk, hk, _ = k.shape
    group = hq // hk
    blocks = -(-lk // BLOCK_N)
    pad = blocks * BLOCK_N - lk
    dev = q.device

    def tiles(x: Tensor) -> Tensor:
        x = torch.nn.functional.pad(x.float(), (0, 0, 0, 0, 0, pad))
        x = x.view(blocks, BLOCK_N, hk, d).permute(0, 2, 1, 3)
        return x.repeat_interleave(group, dim=1).contiguous()  # [blocks, Hq, 64, D]

    kb, vb = tiles(k), tiles(v)
    out = q.new_empty((tq, hq, d), dtype=torch.float32)
    lanes = torch.arange(BLOCK_N, device=dev)
    key_end = key_start + lk
    q_end = q_start + tq
    for tile in range(q_start // TILE_M, (q_end - 1) // TILE_M + 1):
        p0 = tile * TILE_M
        first, stop = max(q_start, p0), min(q_end, p0 + TILE_M)
        qt = q.new_zeros((hq, TILE_M, d), dtype=torch.float32)
        qt[:, first - p0 : stop - p0] = q[first - q_start : stop - q_start].float().transpose(0, 1)
        qpos = p0 + torch.arange(TILE_M, device=dev)
        lo = 0 if window is None else max(0, first - window + 1 - key_start) // BLOCK_N
        hi = min(blocks - 1, (stop - 1 - key_start) // BLOCK_N)
        scores, masks = [], []
        row_max = q.new_full((hq, TILE_M), float("-inf"), dtype=torch.float32)
        for b in range(lo, hi + 1):
            kpos = key_start + b * BLOCK_N + lanes
            visible = (kpos[None, :] <= qpos[:, None]) & (kpos[None, :] < key_end)
            if window is not None:
                visible &= qpos[:, None] - kpos[None, :] < window
            s = torch.bmm(qt, kb[b].transpose(1, 2)) * SOFTMAX_SCALE
            s = s.masked_fill(~visible, float("-inf"))
            row_max = torch.maximum(row_max, s.amax(dim=-1))
            scores.append(s)
            masks.append(visible.any(dim=-1))
        denom = q.new_zeros((hq, TILE_M), dtype=torch.float32)
        acc = q.new_zeros((hq, TILE_M, d), dtype=torch.float32)
        # The result does not depend on the shift, so it is a constant for autograd. Padding
        # lanes that see no key keep a finite shift and a unit divisor; their rows are dropped.
        shift = torch.where(torch.isinf(row_max), 0.0, row_max).detach()
        for b, s, seen in zip(range(lo, hi + 1), scores, masks, strict=True):
            p = torch.exp(s - shift[..., None])
            denom = torch.where(seen, denom + _half_sum(p), denom)
            acc = torch.where(seen[..., None], acc + torch.bmm(p, vb[b]), acc)
        rows = (acc / torch.where(denom > 0, denom, 1.0)[..., None])[:, first - p0 : stop - p0]
        out[first - q_start : stop - q_start] = rows.transpose(0, 1)
    return out


def _gate(attention: Tensor, gate: Tensor) -> Tensor:
    return (attention.flatten(1).bfloat16().float() * torch.sigmoid(gate.float())).bfloat16()


def _check_heads(q: Tensor, k: Tensor | None, gate: Tensor, layout) -> None:
    if layout is not None and getattr(layout, "tp", 1) > 1:
        raise ValueError("the reference gated attention has no tensor-parallel path")
    if q.ndim != 3 or q.shape[-1] != HEAD_DIM or q.dtype != torch.bfloat16:
        raise ValueError(f"q must be BF16 [T, Hq, {HEAD_DIM}]")
    if gate.shape != (q.shape[0], q.shape[1] * HEAD_DIM) or gate.dtype != torch.bfloat16:
        raise ValueError("gate must be BF16 [T, Hq * 128]")
    if k is not None and (
        k.ndim != 3
        or k.shape[0] != q.shape[0]
        or k.shape[-1] != HEAD_DIM
        or q.shape[1] % k.shape[1]
    ):
        raise ValueError("k/v must be [T, Hk, 128] with Hq a multiple of Hk")


def _offsets(cu: Tensor, total: int, max_seqlen: int) -> list[int]:
    if cu.dtype != torch.int32 or cu.ndim != 1 or cu.numel() < 2:
        raise ValueError("cu_seqlens must be a 1-D int32 tensor with at least two entries")
    host = [int(x) for x in cu.tolist()]
    lengths = [b - a for a, b in zip(host, host[1:])]
    if host[0] != 0 or host[-1] != total or min(lengths) < 0:
        raise ValueError("cu_seqlens must start at 0, be non-decreasing and end at the token count")
    if max(lengths) > int(max_seqlen) or int(max_seqlen) > MAX_CONTEXT:
        raise ValueError("max_seqlen must cover every sequence and stay within the context")
    return host


def packed_forward(q, k, v, gate, cu_seqlens, max_seqlen, *, local: bool, layout=None) -> Tensor:
    """Training layout: K/V are the same packed tokens as Q; every sequence starts at 0."""
    _check_heads(q, k, gate, layout)
    if v.shape != k.shape or v.dtype != torch.bfloat16 or k.dtype != torch.bfloat16:
        raise ValueError("k and v must be BF16 tensors of one shape")
    host = _offsets(cu_seqlens, q.shape[0], max_seqlen)
    window = LOCAL_WINDOW if local else None
    pieces = []
    for start, end in zip(host, host[1:]):
        if end > start:
            pieces.append(_attend(q[start:end], k[start:end], v[start:end], 0, 0, window))
    attention = torch.cat(pieces) if pieces else q.new_zeros(q.shape, dtype=torch.float32)
    return _gate(attention, gate)


def _check_cache(name: str, cache: Tensor, kv_heads: int | None) -> None:
    if cache.ndim != 4 or cache.shape[1] != PAGE_SIZE or cache.shape[-1] != HEAD_DIM:
        raise ValueError(f"{name} must be [pages, {PAGE_SIZE}, Hk, {HEAD_DIM}]")
    if cache.dtype != torch.bfloat16 or not cache.is_contiguous():
        raise ValueError(f"{name} must be contiguous BF16")
    if kv_heads is not None and cache.shape[2] != kv_heads:
        raise ValueError(f"{name} holds {cache.shape[2]} KV heads, expected {kv_heads}")


class ReferencePagedStep:
    """Host snapshot of one step's paged metadata, validated once (``paged_attention_step``)."""

    def __init__(self, cu_seqlens_q, block_table, seq_lens, max_seqlen_q, num_pages, kv_origin):
        for name, t, ndim in (
            ("cu_seqlens_q", cu_seqlens_q, 1),
            ("block_table", block_table, 2),
            ("seq_lens", seq_lens, 1),
        ):
            if not isinstance(t, Tensor) or t.dtype != torch.int32 or t.ndim != ndim:
                raise ValueError(f"{name} must be a {ndim}-D int32 tensor")
        batch = cu_seqlens_q.numel() - 1
        if not 1 <= batch <= 65535 or block_table.shape[0] != batch or seq_lens.shape != (batch,):
            raise ValueError("block_table and seq_lens need one row per sequence")
        offsets = [int(x) for x in cu_seqlens_q.tolist()]
        q_lens = [b - a for a, b in zip(offsets, offsets[1:])]
        if offsets[0] != 0 or min(q_lens) < 0 or max(q_lens) > int(max_seqlen_q):
            raise ValueError("cu_seqlens_q must start at 0 and cover max_seqlen_q")
        ends = [int(x) for x in seq_lens.tolist()]
        if kv_origin is None:
            origins = [0] * batch
        else:
            if kv_origin.dtype != torch.int32 or kv_origin.shape != (batch,):
                raise ValueError("kv_origin needs one int32 value per sequence")
            origins = [int(x) for x in kv_origin.tolist()]
        width = block_table.shape[1] * PAGE_SIZE
        table = block_table.tolist()
        for row, (q_len, end, origin) in enumerate(zip(q_lens, ends, origins, strict=True)):
            if not q_len <= end <= MAX_CONTEXT:
                raise ValueError("each seq_len must cover its new tokens and fit the context")
            if origin < 0 or origin % CHUNK_KV:
                raise ValueError(f"kv_origin must be a nonnegative multiple of {CHUNK_KV}")
            if origin > max(end - q_len - (LOCAL_WINDOW - 1), 0):
                raise ValueError("kv_origin drops keys visible to the earliest new query")
            if end - origin > width:
                raise ValueError("each seq_len must fit the block table")
            used = table[row][: -(-(end - origin) // PAGE_SIZE)]
            if any(page < 0 or page >= num_pages for page in used):
                raise ValueError("block_table references a page outside the cache")
        self.offsets, self.ends, self.origins = offsets, ends, origins
        self.block_table = block_table.clone()
        self.num_pages = int(num_pages)
        self.cropped = kv_origin is not None
        self.active = True

    def close(self) -> None:
        self.active = False


def paged_forward(
    q, gate, k_cache, v_cache, *, local: bool, metadata=None, layout=None, **raw
) -> Tensor:
    """Query paged KV with absolute, post-append ``seq_lens``; new K/V already written."""
    _check_heads(q, None, gate, layout)
    _check_cache("k_cache", k_cache, None)
    _check_cache("v_cache", v_cache, k_cache.shape[2])
    if v_cache.shape != k_cache.shape or q.shape[1] % k_cache.shape[2]:
        raise ValueError("k_cache and v_cache must match and divide the query heads")
    if metadata is None:
        names = ("cu_seqlens_q", "block_table", "seq_lens", "max_seqlen_q")
        if any(raw.get(n) is None for n in names):
            raise ValueError("all paged metadata arguments are required")
        origin = raw.get("kv_origin")
        if origin is not None and not local:
            raise ValueError("kv_origin is for local attention only")
        step = ReferencePagedStep(
            raw["cu_seqlens_q"],
            raw["block_table"],
            raw["seq_lens"],
            raw["max_seqlen_q"],
            k_cache.shape[0],
            origin,
        )
    else:
        if any(value is not None for value in raw.values()):
            raise ValueError("cannot mix raw arguments with prepared metadata")
        if not isinstance(metadata, ReferencePagedStep) or not metadata.active:
            raise ValueError("expected active reference paged_attention_step metadata")
        if metadata.num_pages != k_cache.shape[0]:
            raise ValueError("metadata does not match the cache capacity")
        if metadata.cropped and not local:
            raise ValueError("kv_origin metadata is for local attention only")
        step = metadata
    if step.offsets[-1] != q.shape[0]:
        raise ValueError("cu_seqlens must end at the token count")
    window = LOCAL_WINDOW if local else None
    pieces = []
    for row, (start, end) in enumerate(zip(step.offsets, step.offsets[1:])):
        if end == start:
            continue
        stop, origin = step.ends[row], step.origins[row]
        length = stop - origin
        pages = step.block_table[row, : -(-length // PAGE_SIZE)].long().to(k_cache.device)
        keys = k_cache[pages].flatten(0, 1)[:length]
        values = v_cache[pages].flatten(0, 1)[:length]
        pieces.append(_attend(q[start:end], keys, values, stop - (end - start), origin, window))
    attention = torch.cat(pieces) if pieces else q.new_zeros(q.shape, dtype=torch.float32)
    return _gate(attention, gate)


def write_kv_cache(k, v, k_cache, v_cache, slot_mapping, *, layout=None) -> None:
    """Copy ``[T, Hk, 128]`` rows to cache slots; negative slots are skipped."""
    if layout is not None and getattr(layout, "tp", 1) > 1:
        raise ValueError("the reference KV write has no tensor-parallel path")
    _check_cache("k_cache", k_cache, k.shape[1] if k.ndim == 3 else None)
    _check_cache("v_cache", v_cache, k_cache.shape[2])
    if k.shape != v.shape or k.dtype != torch.bfloat16 or v.dtype != torch.bfloat16:
        raise ValueError("k and v must be BF16 tensors of one shape")
    if slot_mapping.dtype != torch.int64 or slot_mapping.shape != (k.shape[0],):
        raise ValueError("slot_mapping must be int64 [T]")
    slots = slot_mapping.to(k_cache.device)
    live = slots >= 0
    chosen = slots[live]
    capacity = k_cache.shape[0] * PAGE_SIZE
    if chosen.numel():
        if int(chosen.max()) >= capacity:
            raise ValueError("slot_mapping references a slot outside the cache")
        if chosen.unique().numel() != chosen.numel():
            raise ValueError("slot_mapping contains duplicate nonnegative slots")
    k_cache.view(capacity, *k_cache.shape[2:])[chosen] = k[live]
    v_cache.view(capacity, *v_cache.shape[2:])[chosen] = v[live]
