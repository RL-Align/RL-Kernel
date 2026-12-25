# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Strict CUDA MAGI-2 varlen sink attention with LSE and sink gradients (RFC #1114 row 13).

Wraps the deterministic zero-atomic Triton tiled varlen sink attention kernels
in a PyTorch ``autograd.Function`` with strict input validation and backward
runtime provenance reporting.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from rl_engine.backends.shared.triton.model_specific.magi2 import (
    varlen_sink_attention as triton_ops,
)
from rl_engine.ops.autograd.backward_runtime import record_backward
from rl_engine.reference.model_specific.magi2.varlen_sink_attention import (
    normalize_sink_tensor,
    validate_varlen_sink_attention_inputs,
)

CONTRACT = "magi2-varlen-sink-attention-v1"
BACKEND_ID = "cuda.magi2.varlen_sink_attention"


@dataclass(frozen=True)
class VarlenSinkAttentionResult:
    """Output, natural-log LSE, and execution metadata for varlen sink attention."""

    out: torch.Tensor
    lse: torch.Tensor
    contract: str = CONTRACT
    backend_id: str = BACKEND_ID
    kernel_id: str = (
        "rl_engine.backends.shared.triton.model_specific.magi2"
        ".varlen_sink_attention._varlen_sink_attn_fwd_kernel"
    )


class _VarlenSinkAttentionFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        sink: torch.Tensor | None,
        cu_seqlens_q: torch.Tensor,
        cu_seqlens_k: torch.Tensor,
        max_seqlen_q: int,
        max_seqlen_k: int,
        scale: float,
        softcap: float,
        causal: bool,
        sink_layout: str,
        out_dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        q_c = q.detach().contiguous()
        k_c = k.detach().contiguous()
        v_c = v.detach().contiguous()
        cu_q_c = cu_seqlens_q.detach().to(device=q.device, dtype=torch.int32).contiguous()
        cu_k_c = cu_seqlens_k.detach().to(device=q.device, dtype=torch.int32).contiguous()
        sink_was_1d = sink is not None and sink.ndim == 1
        sink_2d = (
            normalize_sink_tensor(sink.detach(), num_heads_q=q_c.shape[1], sink_layout=sink_layout)
            if sink is not None
            else None
        )

        out, lse = triton_ops.varlen_sink_attn_fwd(
            q_c,
            k_c,
            v_c,
            cu_q_c,
            cu_k_c,
            max_seqlen_q=max_seqlen_q,
            sink_2d=sink_2d,
            scale=scale,
            softcap=softcap,
            causal=causal,
            out_dtype=out_dtype,
        )
        ctx.save_for_backward(
            q_c,
            k_c,
            v_c,
            out,
            lse,
            cu_q_c,
            cu_k_c,
            sink_2d if sink_2d is not None else torch.empty(0, device=q.device),
        )
        ctx.has_sink = sink_2d is not None
        ctx.sink_was_1d = sink_was_1d
        ctx.max_seqlen_q = max_seqlen_q
        ctx.max_seqlen_k = max_seqlen_k
        ctx.scale = scale
        ctx.softcap = softcap
        ctx.causal = causal
        ctx.mark_non_differentiable(lse)
        return out, lse

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor, grad_lse: torch.Tensor | None):
        del grad_lse
        q_c, k_c, v_c, out, lse, cu_q_c, cu_k_c, sink_saved = ctx.saved_tensors
        sink_2d = sink_saved if ctx.has_sink else None

        need_dq = bool(ctx.needs_input_grad[0])
        need_dkdv = bool(ctx.needs_input_grad[1] or ctx.needs_input_grad[2])
        need_dsink = bool(ctx.has_sink and ctx.needs_input_grad[3])

        dq, dk, dv, dsink = triton_ops.varlen_sink_attn_bwd(
            grad_out,
            q_c,
            k_c,
            v_c,
            out,
            lse,
            cu_q_c,
            cu_k_c,
            max_seqlen_q=ctx.max_seqlen_q,
            max_seqlen_k=ctx.max_seqlen_k,
            sink_2d=sink_2d,
            scale=ctx.scale,
            softcap=ctx.softcap,
            causal=ctx.causal,
            need_dq=need_dq,
            need_dkdv=need_dkdv,
            need_dsink=need_dsink,
        )
        if dsink is not None and ctx.sink_was_1d:
            dsink = dsink.squeeze(0)

        record_backward(
            "varlen_sink_attention",
            kernel_id=(
                "rl_engine.backends.shared.triton.model_specific.magi2"
                ".varlen_sink_attention._varlen_sink_attn_bwd_dq_kernel+"
                "rl_engine.backends.shared.triton.model_specific.magi2"
                ".varlen_sink_attention._varlen_sink_attn_bwd_dkdv_kernel"
            ),
            impl="zero_atomic_tiled_varlen_sink_bwd",
            family="triton",
        )
        return (
            dq if ctx.needs_input_grad[0] else None,
            dk if ctx.needs_input_grad[1] else None,
            dv if ctx.needs_input_grad[2] else None,
            dsink if ctx.needs_input_grad[3] else None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )


def varlen_sink_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    *,
    max_seqlen_q: int | None = None,
    max_seqlen_k: int | None = None,
    sink: torch.Tensor | None = None,
    sink_layout: str = "sh",
    softmax_scale: float | None = None,
    softcap: float = 0.0,
    causal: bool = False,
    out_dtype: torch.dtype | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run deterministic CUDA/Triton varlen attention with LSE and learnable sinks.

    Args:
        q: ``(total_q, num_heads_q, head_dim)`` CUDA BF16 or FP32 tensor.
        k: ``(total_k, num_heads_kv, head_dim)`` CUDA tensor matching ``q.dtype``.
        v: ``(total_k, num_heads_kv, head_dim)`` CUDA tensor matching ``k.shape``.
        cu_seqlens_q: ``(num_segments + 1,)`` int32/int64 cumulative query offsets.
        cu_seqlens_k: ``(num_segments + 1,)`` int32/int64 cumulative key offsets.
        max_seqlen_q: Optional max query segment length (inferred if omitted).
        max_seqlen_k: Optional max key segment length (inferred if omitted).
        sink: Optional FP32 sink logits of shape ``(S, num_heads_q)`` or ``(num_heads_q,)``.
        sink_layout: Must be ``"sh"``.
        softmax_scale: Optional attention scale; defaults to ``head_dim ** -0.5``.
        softcap: Optional logit softcap (``<= 0.0``, including ``-1.0``, disables softcap).
        causal: Whether to apply causal masking (default ``False`` for MAGI-2 DiT).
        out_dtype: Optional output dtype (``bfloat16`` or ``float32``; defaults to ``q.dtype``).

    Returns:
        ``(out, lse)`` where ``out`` has shape ``(total_q, num_heads_q, head_dim)``
        and ``lse`` has shape ``(num_heads_q, total_q)`` in FP32 (natural log).
    """
    if q.device.type != "cuda":
        raise ValueError(f"varlen_sink_attention requires CUDA tensors, got {q.device}")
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
    resolved_out_dtype = q.dtype if out_dtype is None else out_dtype
    if resolved_out_dtype not in (torch.bfloat16, torch.float32):
        raise ValueError(f"out_dtype must be bfloat16 or float32, got {resolved_out_dtype}")

    inferred_max_q = max((b - a for a, b in zip(q_offs[:-1], q_offs[1:])), default=0)
    inferred_max_k = max((b - a for a, b in zip(k_offs[:-1], k_offs[1:])), default=0)
    resolved_max_q = inferred_max_q if max_seqlen_q is None else int(max_seqlen_q)
    resolved_max_k = inferred_max_k if max_seqlen_k is None else int(max_seqlen_k)
    if resolved_max_q < inferred_max_q:
        raise ValueError(
            f"max_seqlen_q ({resolved_max_q}) < actual max segment length ({inferred_max_q})"
        )
    if resolved_max_k < inferred_max_k:
        raise ValueError(
            f"max_seqlen_k ({resolved_max_k}) < actual max segment length ({inferred_max_k})"
        )

    return _VarlenSinkAttentionFn.apply(
        q,
        k,
        v,
        sink,
        cu_seqlens_q,
        cu_seqlens_k,
        resolved_max_q,
        resolved_max_k,
        scale,
        float(softcap) if float(softcap) > 0.0 else 0.0,
        bool(causal),
        sink_layout,
        resolved_out_dtype,
    )


def varlen_sink_attention_with_metadata(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    *,
    max_seqlen_q: int | None = None,
    max_seqlen_k: int | None = None,
    sink: torch.Tensor | None = None,
    sink_layout: str = "sh",
    softmax_scale: float | None = None,
    softcap: float = 0.0,
    causal: bool = False,
    out_dtype: torch.dtype | None = None,
) -> VarlenSinkAttentionResult:
    """Run ``varlen_sink_attention`` and return output, LSE, and provenance metadata."""
    out, lse = varlen_sink_attention(
        q,
        k,
        v,
        cu_seqlens_q,
        cu_seqlens_k,
        max_seqlen_q=max_seqlen_q,
        max_seqlen_k=max_seqlen_k,
        sink=sink,
        sink_layout=sink_layout,
        softmax_scale=softmax_scale,
        softcap=softcap,
        causal=causal,
        out_dtype=out_dtype,
    )
    return VarlenSinkAttentionResult(out=out, lse=lse)


__all__ = [
    "BACKEND_ID",
    "CONTRACT",
    "VarlenSinkAttentionResult",
    "varlen_sink_attention",
    "varlen_sink_attention_with_metadata",
]
