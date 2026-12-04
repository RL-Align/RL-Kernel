# SPDX-License-Identifier: Apache-2.0
"""INK-56: batch-invariant relative attention for the strict Inkling 2 model.

Thin, model-level wrapper over the Triton kernel in
``rl_engine.backends.shared.triton.attention.inkling2_attention``.  All three entry
points run the same attention arithmetic (contiguous and paged K/V addressing are two
compilations of one kernel) and give bitwise-identical rows for the same document
position, whatever the batch, packing, prefill chunking or paging:

* :func:`strict_relative_attention` - training layout (packed documents), autograd.
* :func:`strict_relative_attention_chunk` - chunked prefill over contiguous K/V.
* :func:`strict_relative_attention_paged` - decode / prefill over a paged KV cache.

Each takes ``meta=``: build it once per batch / decode step with
:func:`varlen_attention_meta`, :func:`chunk_attention_meta` or :func:`paged_attention_meta`
and reuse it for all layers and visits (saves the per-call index kernels; no host sync).

Each also takes ``gate=`` ([T, Hq * D], the ``gate_attn`` output) and ``sinks=`` ([T, Hq],
the ``attn_sink_proj`` output): the sink / output gate then runs in the kernel epilogue and
the first output is the bf16 input of ``wo_ud``, bit-identical to
``apply_attention_sink_gate_strict(ctx, lse, sinks, gate).bfloat16()``; in training the
gradients flow to ``gate`` and ``sinks`` too.

Inputs are exactly what Miles TorchTitan ``Inkling2Attention.forward`` hands to
``relative_attention``: q after the L2 clip (and log-scaling tau on full layers),
k after the L2 clip, v after the value RMSNorm (all bf16, token-major), and
``rel = rel_logits_proj(r)`` [T, Hq, extent] (bf16, tau already applied).  The
output is the pre-sink context (fp32 by default, like SGLang ``out_dtype``) and
the natural-log LSE (fp32, [T, Hq]); gate and sink stay outside the kernel, e.g.
``rl_engine.models.inkling2.sink_gate.apply_attention_sink_gate``.

Mask: local layers keep keys with ``0 <= pos_q - pos_k <= sliding_window - 1``
(Miles ``window = sliding_window - 1``, SGLang ``sliding_window_size = 1023``: 1024
keys including the query itself); full layers keep every earlier key of the
document.  Bias ``rel[t, h, pos_q - pos_k]`` is added only for distances below
the extent (1024).  Scale is ``head_dim ** -0.5``.
"""

from __future__ import annotations

from typing import Optional

import torch

from rl_engine.backends.shared.triton.attention.inkling2_attention import (
    AttentionMeta,
    chunk_attention_meta,
    inkling2_attention_chunk,
    inkling2_attention_paged,
    inkling2_attention_varlen,
    paged_attention_meta,
    varlen_attention_meta,
)

SLIDING_WINDOW = 1024
PAGE_SIZE = 128


def attention_window(is_local: bool, sliding_window: int = SLIDING_WINDOW) -> Optional[int]:
    """Largest allowed ``pos_q - pos_k`` (Miles ``Inkling2Attention.window``)."""
    return sliding_window - 1 if is_local else None


def cu_seqlens_from_positions(positions: torch.Tensor) -> torch.Tensor:
    """Document boundaries of a packed sequence, as in Miles ``PackedDocs``.

    A document starts wherever ``positions == 0``; the first token must start one.
    Returns int32 ``cu_seqlens`` of length ``num_docs + 1``.  Syncs with the host.
    """
    if positions.ndim != 1 or positions.numel() == 0:
        raise ValueError("positions must be a nonempty 1-D tensor")
    starts = torch.nonzero(positions == 0).flatten()
    if starts.numel() == 0 or int(starts[0]) != 0:
        raise ValueError("the first token must start a document (position 0)")
    end = torch.tensor([positions.numel()], device=positions.device, dtype=starts.dtype)
    return torch.cat([starts, end]).to(torch.int32)


def strict_relative_attention(
    q_THD: torch.Tensor,
    k_TKD: torch.Tensor,
    v_TKD: torch.Tensor,
    rel_THE: Optional[torch.Tensor],
    cu_seqlens: torch.Tensor,
    *,
    is_local: bool,
    sliding_window: int = SLIDING_WINDOW,
    out_dtype: torch.dtype = torch.float32,
    meta: Optional[AttentionMeta] = None,
    gate: Optional[torch.Tensor] = None,
    sinks: Optional[torch.Tensor] = None,
    rel_r: Optional[torch.Tensor] = None,
    rel_proj: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Training layout; drop-in for Miles ``relative_attention`` (returns out, lse).

    q [T, Hq, D], k/v [T, Hkv, D] bf16; rel [T, Hq, E]; ``cu_seqlens`` int32
    [docs + 1] (see :func:`cu_seqlens_from_positions`).  Differentiable in q, k, v
    and rel, including the gradient that flows back through ``lse``; the backward
    is deterministic (no atomics).
    """
    return inkling2_attention_varlen(
        q_THD,
        k_TKD,
        v_TKD,
        rel_THE,
        cu_seqlens,
        window=attention_window(is_local, sliding_window),
        out_dtype=out_dtype,
        meta=meta,
        gate=gate,
        sinks=sinks,
        rel_r=rel_r,
        rel_proj=rel_proj,
    )


def strict_relative_attention_chunk(
    q_THD: torch.Tensor,
    k_TKD: torch.Tensor,
    v_TKD: torch.Tensor,
    rel_THE: Optional[torch.Tensor],
    cu_q: torch.Tensor,
    q_start_positions: torch.Tensor,
    kv_starts: torch.Tensor,
    *,
    is_local: bool,
    sliding_window: int = SLIDING_WINDOW,
    out_dtype: torch.dtype = torch.float32,
    pack_gqa: Optional[bool] = None,
    meta: Optional[AttentionMeta] = None,
    gate: Optional[torch.Tensor] = None,
    sinks: Optional[torch.Tensor] = None,
    rel_r: Optional[torch.Tensor] = None,
    rel_proj: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Prefill chunk with contiguous K/V history (inference, no autograd).

    Sequence i: queries ``q[cu_q[i]:cu_q[i+1]]`` at positions ``q_start_positions[i]``
    onward; K/V of positions ``0 .. q_start + n - 1`` are rows ``kv_starts[i] + pos``.
    """
    return inkling2_attention_chunk(
        q_THD,
        k_TKD,
        v_TKD,
        rel_THE,
        cu_q,
        q_start_positions,
        kv_starts,
        window=attention_window(is_local, sliding_window),
        out_dtype=out_dtype,
        meta=meta,
        gate=gate,
        sinks=sinks,
        rel_r=rel_r,
        rel_proj=rel_proj,
        pack_gqa=pack_gqa,
    )


def strict_relative_attention_paged(
    q_THD: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    rel_THE: Optional[torch.Tensor],
    cu_q: torch.Tensor,
    q_start_positions: torch.Tensor,
    page_table: torch.Tensor,
    *,
    is_local: bool,
    page_size: int = PAGE_SIZE,
    sliding_window: int = SLIDING_WINDOW,
    out_dtype: torch.dtype = torch.float32,
    pack_gqa: Optional[bool] = None,
    meta: Optional[AttentionMeta] = None,
    gate: Optional[torch.Tensor] = None,
    sinks: Optional[torch.Tensor] = None,
    rel_r: Optional[torch.Tensor] = None,
    rel_proj: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Decode (one query per sequence) or prefill over a paged cache (no autograd).

    k_cache/v_cache [slots, Hkv, D]; position p of sequence i is in slot
    ``page_table[i, p // page_size] * page_size + p % page_size``.  For decode pass
    ``cu_q = arange(B + 1)`` and ``q_start_positions = seq_lens - 1``.
    """
    return inkling2_attention_paged(
        q_THD,
        k_cache,
        v_cache,
        rel_THE,
        cu_q,
        q_start_positions,
        page_table,
        page_size=page_size,
        window=attention_window(is_local, sliding_window),
        out_dtype=out_dtype,
        meta=meta,
        gate=gate,
        sinks=sinks,
        rel_r=rel_r,
        rel_proj=rel_proj,
        pack_gqa=pack_gqa,
    )


__all__ = [
    "AttentionMeta",
    "PAGE_SIZE",
    "SLIDING_WINDOW",
    "attention_window",
    "cu_seqlens_from_positions",
    "strict_relative_attention",
    "strict_relative_attention_chunk",
    "strict_relative_attention_paged",
    "chunk_attention_meta",
    "paged_attention_meta",
    "varlen_attention_meta",
]
