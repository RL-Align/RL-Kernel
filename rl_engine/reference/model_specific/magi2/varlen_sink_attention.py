# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Independent padded FP32 oracle for MAGI-2 varlen sink attention (RFC #1114 row 13).

Computes exact bidirectional or causal scaled dot-product attention per variable-length
segment in FP32 (with TF32 explicitly disabled) with optional learnable per-head sink
logits (``sink_layout="sh"`` matching SandAI's ``(num_sinks, num_heads_q)`` parameter)
and optional logit softcapping.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

VALID_SINK_LAYOUTS = ("sh",)


def normalize_sink_tensor(
    sink: torch.Tensor | None,
    *,
    num_heads_q: int,
    sink_layout: str = "sh",
) -> torch.Tensor | None:
    """Validate and normalize ``sink`` to 2D contiguous FP32 shape ``(S, H_q)``."""
    if sink_layout not in VALID_SINK_LAYOUTS:
        raise ValueError(
            f"unsupported sink_layout={sink_layout!r}; expected one of {VALID_SINK_LAYOUTS}"
        )
    if sink is None:
        return None
    if sink.dtype != torch.float32:
        raise ValueError(f"sink must be float32, got {sink.dtype}")
    if sink.ndim == 1:
        if sink.shape[0] != num_heads_q:
            raise ValueError(f"1D sink must have shape ({num_heads_q},), got {tuple(sink.shape)}")
        return sink.unsqueeze(0).contiguous()
    if sink.ndim == 2:
        if sink.shape[0] < 1 or sink.shape[1] != num_heads_q:
            raise ValueError(
                f"2D sink with layout='sh' must have shape (S>=1, {num_heads_q}), "
                f"got {tuple(sink.shape)}"
            )
        return sink.contiguous()
    raise ValueError(f"sink must be 1D or 2D, got {sink.ndim}D tensor")


def validate_varlen_sink_attention_inputs(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    *,
    sink: torch.Tensor | None = None,
    sink_layout: str = "sh",
    softmax_scale: float | None = None,
    softcap: float = 0.0,
) -> tuple[float, list[int], list[int]]:
    """Validate shapes, dtypes, and segment boundaries for varlen sink attention.

    Returns ``(resolved_scale, q_offsets, k_offsets)`` as Python lists of ints.
    """
    if q.ndim != 3 or k.ndim != 3 or v.ndim != 3:
        raise ValueError(
            f"q, k, v must be 3D packed tensors (total_tokens, heads, head_dim); "
            f"got {tuple(q.shape)}, {tuple(k.shape)}, {tuple(v.shape)}"
        )
    if k.shape != v.shape:
        raise ValueError(f"k and v shapes must match; got {tuple(k.shape)} vs {tuple(v.shape)}")
    if not (q.dtype == k.dtype == v.dtype):
        raise ValueError(f"q, k, v dtypes must match; got {q.dtype}, {k.dtype}, {v.dtype}")
    if q.dtype not in (torch.bfloat16, torch.float32):
        raise ValueError(f"unsupported q/k/v dtype {q.dtype}; expected bfloat16 or float32")
    if not (q.device == k.device == v.device):
        raise ValueError("q, k, v must reside on the same device")

    total_q, num_heads_q, head_dim = q.shape
    total_k, num_heads_kv, head_dim_k = k.shape
    if head_dim != head_dim_k or head_dim <= 0:
        raise ValueError(f"mismatched or non-positive head_dim: {head_dim} vs {head_dim_k}")
    if num_heads_q <= 0 or num_heads_kv <= 0 or num_heads_q % num_heads_kv != 0:
        raise ValueError(
            f"num_heads_q ({num_heads_q}) must be a positive multiple of "
            f"num_heads_kv ({num_heads_kv})"
        )

    if cu_seqlens_q.ndim != 1 or cu_seqlens_k.ndim != 1:
        raise ValueError("cu_seqlens_q and cu_seqlens_k must be 1D integer tensors")
    if cu_seqlens_q.dtype not in (torch.int32, torch.int64) or cu_seqlens_k.dtype not in (
        torch.int32,
        torch.int64,
    ):
        raise ValueError("cu_seqlens_q and cu_seqlens_k must have int32 or int64 dtype")
    if cu_seqlens_q.numel() < 1 or cu_seqlens_q.numel() != cu_seqlens_k.numel():
        raise ValueError(
            f"cu_seqlens_q and cu_seqlens_k must have identical length >= 1; "
            f"got {cu_seqlens_q.numel()} vs {cu_seqlens_k.numel()}"
        )

    q_offs = [int(x) for x in cu_seqlens_q.detach().cpu().tolist()]
    k_offs = [int(x) for x in cu_seqlens_k.detach().cpu().tolist()]
    if q_offs[0] != 0 or k_offs[0] != 0:
        raise ValueError(f"cu_seqlens must start at 0; got q[0]={q_offs[0]}, k[0]={k_offs[0]}")
    if any(b < a for a, b in zip(q_offs[:-1], q_offs[1:])):
        raise ValueError(f"cu_seqlens_q must be non-decreasing; got {q_offs}")
    if any(b < a for a, b in zip(k_offs[:-1], k_offs[1:])):
        raise ValueError(f"cu_seqlens_k must be non-decreasing; got {k_offs}")
    if q_offs[-1] != total_q:
        raise ValueError(f"cu_seqlens_q[-1]={q_offs[-1]} does not match q.shape[0]={total_q}")
    if k_offs[-1] != total_k:
        raise ValueError(f"cu_seqlens_k[-1]={k_offs[-1]} does not match k.shape[0]={total_k}")

    if sink is not None:
        if sink.device != q.device:
            raise ValueError(f"sink must be on {q.device}, got {sink.device}")
        normalize_sink_tensor(sink, num_heads_q=num_heads_q, sink_layout=sink_layout)

    if not math.isfinite(float(softcap)):
        raise ValueError(f"softcap must be finite, got {softcap}")

    scale = (1.0 / math.sqrt(head_dim)) if softmax_scale is None else float(softmax_scale)
    if not math.isfinite(scale) or scale <= 0.0:
        raise ValueError(f"softmax_scale must be finite and > 0.0, got {scale}")

    return scale, q_offs, k_offs


def varlen_sink_attention_reference(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    *,
    sink: torch.Tensor | None = None,
    sink_layout: str = "sh",
    softmax_scale: float | None = None,
    softcap: float = 0.0,
    causal: bool = False,
    compute_dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Independent per-segment padded FP32/FP64 oracle with exact autograd.

    Args:
        q: ``(total_q, num_heads_q, head_dim)``
        k: ``(total_k, num_heads_kv, head_dim)``
        v: ``(total_k, num_heads_kv, head_dim)``
        cu_seqlens_q: ``(num_segments + 1,)`` int32/int64 cumulative query lengths.
        cu_seqlens_k: ``(num_segments + 1,)`` int32/int64 cumulative key lengths.
        sink: Optional FP32 learnable sink logits of shape ``(S, num_heads_q)``
            (``sink_layout="sh"``) or ``(num_heads_q,)``.
        sink_layout: Must be ``"sh"``.
        softmax_scale: Optional query-key scale; defaults to ``head_dim ** -0.5``.
        softcap: Optional logit softcap (``> 0`` applies ``softcap * tanh(s / softcap)``;
            any value ``<= 0``, including ``-1.0``, disables softcapping).
        causal: Whether to apply causal masking (lower-right aligned for ``len_q != len_k``).
        compute_dtype: Reference precision (``torch.float32`` default, or ``torch.float64``).

    Returns:
        ``(out, lse)`` where ``out`` has shape ``(total_q, num_heads_q, head_dim)`` in
        ``compute_dtype`` and ``lse`` has shape ``(num_heads_q, total_q)`` in FP32
        (natural-log log-sum-exp including sink logits).
    """
    scale, q_offs, k_offs = validate_varlen_sink_attention_inputs(
        q,
        k,
        v,
        cu_seqlens_q,
        cu_seqlens_k,
        sink=sink,
        sink_layout=sink_layout,
        softmax_scale=softmax_scale,
        softcap=softcap,
    )
    total_q, num_heads_q, head_dim = q.shape
    num_heads_kv = k.shape[1]
    group_size = num_heads_q // num_heads_kv

    q_ref = q.to(compute_dtype)
    k_ref = k.to(compute_dtype)
    v_ref = v.to(compute_dtype)
    sink_2d = (
        normalize_sink_tensor(sink, num_heads_q=num_heads_q, sink_layout=sink_layout).to(
            compute_dtype
        )
        if sink is not None
        else None
    )

    prev_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        out_chunks: list[torch.Tensor] = []
        lse_chunks: list[torch.Tensor] = []
        sink_lse_per_head = (
            torch.logsumexp(sink_2d, dim=0) if sink_2d is not None else None
        )  # (H_q,)

        for qs, qe, ks, ke in zip(q_offs[:-1], q_offs[1:], k_offs[:-1], k_offs[1:]):
            lq = qe - qs
            lk = ke - ks
            if lq == 0:
                continue
            if lk == 0:
                out_chunks.append(
                    torch.zeros((lq, num_heads_q, head_dim), device=q.device, dtype=compute_dtype)
                )
                if sink_lse_per_head is not None:
                    lse_seg = (
                        sink_lse_per_head.to(torch.float32).unsqueeze(1).expand(num_heads_q, lq)
                    )
                else:
                    lse_seg = torch.full(
                        (num_heads_q, lq), float("-inf"), device=q.device, dtype=torch.float32
                    )
                lse_chunks.append(lse_seg)
                continue

            q_seg = q_ref[qs:qe].permute(1, 0, 2)  # (H_q, lq, D)
            k_seg = k_ref[ks:ke].permute(1, 0, 2)  # (H_kv, lk, D)
            v_seg = v_ref[ks:ke].permute(1, 0, 2)  # (H_kv, lk, D)
            if group_size > 1:
                k_seg = k_seg.repeat_interleave(group_size, dim=0)
                v_seg = v_seg.repeat_interleave(group_size, dim=0)

            scores = torch.matmul(q_seg, k_seg.transpose(-2, -1)) * scale  # (H_q, lq, lk)
            if softcap > 0.0:
                scores = softcap * torch.tanh(scores / softcap)
            if causal:
                q_idx = torch.arange(lq, device=q.device).unsqueeze(1)
                k_idx = torch.arange(lk, device=q.device).unsqueeze(0)
                mask = k_idx > (q_idx + (lk - lq))
                scores = scores.masked_fill(mask.unsqueeze(0), float("-inf"))

            if sink_2d is not None:
                # Virtual sink tokens have logits sink_2d (S, H_q) and zero values.
                sink_logits = sink_2d.transpose(0, 1).unsqueeze(1).expand(num_heads_q, lq, -1)
                aug_scores = torch.cat([scores, sink_logits], dim=-1)  # (H_q, lq, lk + S)
                lse_seg = torch.logsumexp(aug_scores, dim=-1)  # (H_q, lq)
                probs = F.softmax(aug_scores, dim=-1)[..., :lk]  # (H_q, lq, lk)
            else:
                lse_seg = torch.logsumexp(scores, dim=-1)  # (H_q, lq)
                probs = F.softmax(scores, dim=-1)
                if causal:
                    # Handle fully masked rows (when lq > lk) cleanly as 0.
                    probs = torch.nan_to_num(probs, nan=0.0)

            out_seg = torch.matmul(probs, v_seg).permute(1, 0, 2)  # (lq, H_q, D)
            out_chunks.append(out_seg)
            lse_chunks.append(lse_seg.to(torch.float32))

        if not out_chunks:
            out = torch.empty((0, num_heads_q, head_dim), device=q.device, dtype=compute_dtype)
            lse = torch.empty((num_heads_q, 0), device=q.device, dtype=torch.float32)
        else:
            out = torch.cat(out_chunks, dim=0)
            lse = torch.cat(lse_chunks, dim=1)
        return out, lse
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32


__all__ = [
    "VALID_SINK_LAYOUTS",
    "normalize_sink_tensor",
    "validate_varlen_sink_attention_inputs",
    "varlen_sink_attention_reference",
]
