# SPDX-License-Identifier: Apache-2.0
"""Strict attention contract and the PyTorch reference backend (INK-56 P1).

Contract (what every backend, including the batch-invariant Triton kernel of
the attention session, must implement)::

    out, lse = backend(q, k_store, v_store, rel, query_pos, query_seg,
                       block_table, block_size, window=..., scale=...)

* ``q`` [N, H, D] BF16: post-clip (and, for full layers, tau-scaled) queries
  of the new tokens, packed over segments (documents / requests); the rows of
  one segment are contiguous.
* ``k_store`` / ``v_store`` [M, Hkv, D] BF16: key/value rows. The key at
  document position ``j`` of segment ``s`` is row
  ``block_table[s, j // block_size] * block_size + j % block_size``.
  Training passes the fresh K/V with ``block_size = 1``; inference passes a
  paged pool (``block_size = 128``) after writing the new rows.
* ``rel`` [N, H, E] BF16 relative logits; ``rel[i, h, d]`` is added to the
  score of the key at distance ``d = query_pos - key_pos`` when ``d < E``.
* Keys of query ``i``: same segment, positions ``max(0, p - window) .. p``
  (``window=None``: all ``0 .. p``). GQA head map ``h -> h // (H / Hkv)``.
* Returns ``out`` [N, H, D] BF16 (the softmax-weighted values, one cast) and
  ``lse`` [N, H] FP32 natural-log sum of exp over real keys (no sink).
* Keyword extras: ``layout`` (the call's ``StrictLayout``: ``cu_seqlens``,
  ``seg_start``) and ``fresh_kv`` (K/V are this call's rows, training); a
  backend may ignore them.

Batch invariance: a query's result depends only on its own document prefix.
The reference fixes every reduction by document position. Keys are gathered
over 64-wide tiles aligned to document position ``64 * t``.
``score = fp32(q . k) * scale (+ rel)`` where ``q . k`` is one element of the
pinned FP32 GEMM (``det_gemm`` 64x64x32 tile, sequential K order over D, no
TF32). The max is exact; ``e = exp(score - max)`` is an exact zero on masked
slots. The denominator is a pair-tree sum per tile, left-folded over tiles in
increasing position. The numerator ``e @ v`` is again the pinned GEMM, whose
K loop walks the keys in increasing position from a 64-aligned start, so
leading/trailing masked keys only add exact zeros. Hence query chunking,
packing, batch size and paging do not change any bit.
"""

from __future__ import annotations

from typing import Callable, Protocol

import torch

from rl_engine.ops.norm.fixed_tree import fixed_sum_last

TILE = 64
REFERENCE_KERNEL_ID = (
    "rl_engine.inkling2.strict_attention.reference[tile64,det_gemm_fp32 qk/pv,pair-tree denom]"
)


class AttentionBackend(Protocol):
    kernel_id: str

    def __call__(
        self,
        q: torch.Tensor,
        k_store: torch.Tensor,
        v_store: torch.Tensor,
        rel: torch.Tensor,
        query_pos: torch.Tensor,
        query_seg: torch.Tensor,
        block_table: torch.Tensor,
        block_size: int,
        *,
        window: int | None,
        scale: float,
    ) -> tuple[torch.Tensor, torch.Tensor]: ...


def _tile_fold(tiles: torch.Tensor) -> torch.Tensor:
    """Left fold over the tile axis (dim 2 of [C, H, T, ...])."""
    acc = tiles[:, :, 0]
    for t in range(1, tiles.shape[2]):
        acc = acc + tiles[:, :, t]
    return acc


def _segment_runs(query_seg: torch.Tensor) -> list[tuple[int, int, int]]:
    segs, counts = torch.unique_consecutive(query_seg, return_counts=True)
    runs, start = [], 0
    for seg, count in zip(segs.tolist(), counts.tolist(), strict=True):
        runs.append((seg, start, start + count))
        start += count
    return runs


def reference_attention(
    q: torch.Tensor,
    k_store: torch.Tensor,
    v_store: torch.Tensor,
    rel: torch.Tensor,
    query_pos: torch.Tensor,
    query_seg: torch.Tensor,
    block_table: torch.Tensor,
    block_size: int,
    *,
    window: int | None,
    scale: float,
    budget_bytes: int = 1 << 29,
    **_: object,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Eager implementation of the strict attention contract (reference speed)."""
    from .ops import det_matmul

    n, heads, dim = q.shape
    kv_heads = k_store.shape[1]
    group = heads // kv_heads
    extent = rel.shape[-1]
    if heads % kv_heads or k_store.shape[2] != dim or v_store.shape != k_store.shape:
        raise ValueError("invalid strict attention geometry")
    device = q.device
    pos = query_pos.long()
    outs, lses = [], []
    for seg, seg_start, seg_stop in _segment_runs(query_seg):
        start = seg_start
        while start < seg_stop:
            # The chunk size only bounds memory; results do not depend on it.
            span = int(pos[start:seg_stop].max()) + 1 if window is None else window + 1
            per_query = 4 * heads * (span + 2 * TILE) * 4
            stop = min(seg_stop, start + max(1, budget_bytes // per_query))
            qp = pos[start:stop]
            c = stop - start
            lo = torch.zeros_like(qp) if window is None else (qp - window).clamp(min=0)
            t_lo = int((lo // TILE).min())
            t_hi = int((qp // TILE).max()) + 1
            ntiles = t_hi - t_lo
            kpos = torch.arange(t_lo * TILE, t_hi * TILE, device=device)
            valid = (kpos[None, :] >= lo[:, None]) & (kpos[None, :] <= qp[:, None])
            safe = torch.where(kpos <= qp.max(), kpos, torch.zeros_like(kpos))
            rows = block_table[seg, safe // block_size].long() * block_size + safe % block_size
            keys, values = k_store[rows], v_store[rows]  # [L, Hkv, D]
            qc = q[start:stop]
            scores = torch.empty((c, heads, kpos.numel()), device=device, dtype=torch.float32)
            for h in range(kv_heads):
                qh = qc[:, h * group : (h + 1) * group].reshape(c * group, dim)
                sh = det_matmul(qh, keys[:, h].t())
                scores[:, h * group : (h + 1) * group] = sh.view(c, group, -1)
            scores = scores * scale
            distance = qp[:, None] - kpos[None, :]
            has_bias = (distance >= 0) & (distance < extent)
            index = distance.clamp(0, extent - 1)[:, None, :].expand(-1, heads, -1)
            bias = rel[start:stop].float().gather(-1, index)
            scores = torch.where(has_bias[:, None, :], scores + bias, scores)
            scores = scores.masked_fill(~valid[:, None, :], float("-inf"))
            peak = scores.amax(-1, keepdim=True)
            expo = (scores - peak).exp()  # masked -> exact 0
            denom = _tile_fold(fixed_sum_last(expo.view(c, heads, ntiles, TILE)))  # [C, H, 1]
            numer = torch.empty((c, heads, dim), device=device, dtype=torch.float32)
            for h in range(kv_heads):
                eh = expo[:, h * group : (h + 1) * group].reshape(c * group, -1)
                numer[:, h * group : (h + 1) * group] = det_matmul(eh, values[:, h]).view(
                    c, group, dim
                )
            outs.append((numer / denom).to(q.dtype))
            lses.append((peak + denom.log()).squeeze(-1))
            start = stop
    return torch.cat(outs), torch.cat(lses)


reference_attention.kernel_id = REFERENCE_KERNEL_ID  # type: ignore[attr-defined]


def triton_attention(
    q: torch.Tensor,
    k_store: torch.Tensor,
    v_store: torch.Tensor,
    rel: torch.Tensor,
    query_pos: torch.Tensor,
    query_seg: torch.Tensor,
    block_table: torch.Tensor,
    block_size: int,
    *,
    window: int | None,
    scale: float,
    layout=None,
    fresh_kv: bool = False,
    gate: torch.Tensor | None = None,
    sinks: torch.Tensor | None = None,
    **_: object,
) -> tuple[torch.Tensor, torch.Tensor]:
    """ink56-attention-kernel's batch-invariant Triton relative attention (ARITH v2).

    Same contract as the reference (BF16 context, natural-log LSE, no sink), a
    different reduction order: the kernel's own tiles, identical rows for a
    document position across the varlen (training), chunked and paged
    (inference) entry points. ``fresh_kv``: K/V are this call's rows, one
    document per segment (training, differentiable); otherwise K/V live in a
    paged buffer addressed by ``block_table`` (no autograd).

    With ``gate`` [N, H*D] and ``sinks`` [N, H] the kernel's fused epilogue
    returns ``bf16((ctx * sigmoid(gate)) * sigmoid(lse - sinks))`` instead of
    the context (bitwise equal to ``apply_attention_sink_gate`` + BF16 cast).
    Launch metadata is built once per forward and table (no host sync).
    """
    from rl_engine.backends.shared.triton.attention import inkling2_attention as kernel

    if layout is None:
        raise ValueError("the Triton attention backend needs the call's layout")
    group = q.shape[1] // k_store.shape[1]
    fused = {"gate": gate, "sinks": sinks}
    if fresh_kv:
        meta = layout.memo.get("attn_varlen")
        if meta is None:
            meta = kernel.varlen_attention_meta(layout.cu_seqlens, q.shape[0], group)
            layout.memo["attn_varlen"] = meta
        return kernel.inkling2_attention_varlen(
            q,
            k_store,
            v_store,
            rel,
            None,
            window=window,
            scale=scale,
            out_dtype=q.dtype,
            meta=meta,
            **fused,
        )
    if block_size % 64 == 0:
        key = ("attn_paged", id(block_table), block_size)
        hit = layout.memo.get(key)
        if hit is None or hit[0] is not block_table:
            meta = kernel.paged_attention_meta(
                layout.cu_seqlens,
                layout.seg_start,
                block_table.to(torch.int32),
                block_size,
                q.shape[0],
                group,
            )
            hit = (block_table, meta)  # keeps the table alive: id() cannot be reused
            layout.memo[key] = hit
        return kernel.inkling2_attention_paged(
            q,
            k_store,
            v_store,
            rel,
            None,
            None,
            None,
            page_size=block_size,
            window=window,
            scale=scale,
            out_dtype=q.dtype,
            meta=hit[1],
            **fused,
        )
    # The paged kernel needs pages of 64k slots. Other page sizes (for example
    # SGLang's per-token req_to_token, page size 1) gather each sequence's K/V
    # rows into one contiguous buffer and use the chunk entry point: the same
    # arithmetic over the same keys, slower (one gather of every prefix row and
    # one host sync for the buffer size). Prefer page sizes of 64 or 128.
    counts = (layout.cu_seqlens[1:] - layout.cu_seqlens[:-1]).long()
    ends = layout.seg_start.long() + counts  # keys per sequence: positions 0 .. end - 1
    kv_starts = torch.cumsum(ends, 0) - ends
    total = int(ends.sum())
    row_seg = torch.repeat_interleave(
        torch.arange(ends.numel(), device=q.device), ends, output_size=total
    )
    row_pos = torch.arange(total, device=q.device) - kv_starts[row_seg]
    slots = block_table[row_seg, row_pos // block_size].long() * block_size + row_pos % block_size
    return kernel.inkling2_attention_chunk(
        q,
        k_store[slots],
        v_store[slots],
        rel,
        layout.cu_seqlens,
        layout.seg_start,
        kv_starts.to(torch.int32),
        window=window,
        scale=scale,
        out_dtype=q.dtype,
        **fused,
    )


triton_attention.fused_sink_gate = True  # type: ignore[attr-defined]
# With fresh K/V (training) the kernel addresses rows through the layout's cu_seqlens: the
# [S, N] key table is not read, so the layout does not build it.
triton_attention.fresh_kv_table = False  # type: ignore[attr-defined]
triton_attention.kernel_id = (  # type: ignore[attr-defined]
    "rl_engine.triton.inkling2_attention[ebbf10913,varlen+paged,bf16-out,fused-sink-gate,decode-rows16(sm100)]"
)

_BACKENDS: dict[str, Callable[..., tuple[torch.Tensor, torch.Tensor]]] = {
    "reference": reference_attention,
    "triton": triton_attention,
}


def register_attention_backend(name: str, backend: Callable[..., tuple]) -> None:
    """Register a backend implementing the contract above (needs a ``kernel_id``)."""
    if not getattr(backend, "kernel_id", None):
        raise ValueError("attention backend must expose a kernel_id")
    _BACKENDS[name] = backend


def get_attention_backend(name: str) -> Callable[..., tuple[torch.Tensor, torch.Tensor]]:
    try:
        return _BACKENDS[name]
    except KeyError:
        raise KeyError(f"unknown strict attention backend {name!r}: {sorted(_BACKENDS)}") from None
