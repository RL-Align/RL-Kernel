# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Pinned Muse-Glimmer eager PyTorch candidate for global and local attention."""

from __future__ import annotations

import torch

from rl_engine.contracts.operators.gated_attention import LOCAL_WINDOW, SOFTMAX_SCALE


def gated_attention_eager_bf16(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    gate: torch.Tensor,
    cu_seqlens: torch.Tensor,
    *,
    scale: float = SOFTMAX_SCALE,
    window: int | None = None,
) -> torch.Tensor:
    """The pinned eager model path in BF16, per sequence.

    ``matmul(q, kᵀ) * scaling`` in BF16, FP32 softmax cast back to BF16, BF16 ``P·V``,
    then ``attn_output * torch.sigmoid(gate)`` with both factors in BF16.
    """

    outs = []
    offsets = cu_seqlens.tolist()
    for start, end in zip(offsets, offsets[1:]):
        length = end - start
        if length == 0:
            continue
        qs = q[start:end].transpose(0, 1).unsqueeze(0)  # [1, Hq, L, D]
        ks = k[start:end].transpose(0, 1).unsqueeze(0)
        vs = v[start:end].transpose(0, 1).unsqueeze(0)
        group = qs.shape[1] // ks.shape[1]
        ks = ks.repeat_interleave(group, dim=1)
        vs = vs.repeat_interleave(group, dim=1)
        weights = torch.matmul(qs, ks.transpose(2, 3)) * scale
        mask = torch.full((length, length), float("-inf"), device=q.device).triu(1)
        if window is not None:
            mask = mask + torch.full_like(mask, float("-inf")).tril(-window)
        weights = weights + mask.to(weights.dtype)
        weights = torch.softmax(weights, dim=-1, dtype=torch.float32).to(qs.dtype)
        out = torch.matmul(weights, vs).transpose(1, 2).contiguous()  # [1, L, Hq, D]
        outs.append(out.reshape(length, -1))
    attn = torch.cat(outs, 0) if outs else q.flatten(1) + (k.sum() + v.sum()) * 0
    return attn * torch.sigmoid(gate[: attn.shape[0]])


class NativeGlobalGatedAttentionOp:
    backend = "pytorch"
    window: int | None = None

    def __call__(self, q, k, v, gate, cu_seqlens, max_seqlen):
        return self.forward(q, k, v, gate, cu_seqlens, max_seqlen)

    def forward(self, q, k, v, gate, cu_seqlens, max_seqlen):
        return gated_attention_eager_bf16(q, k, v, gate, cu_seqlens, window=self.window)

    def forward_fp32(self, q, k, v, gate, cu_seqlens, max_seqlen):
        """Compatibility entry point for callers predating the separate WS1 gold classes."""
        from rl_engine.reference.attention.gated_attention import gated_attention_fp32

        return gated_attention_fp32(q, k, v, gate, cu_seqlens, window=self.window)


class NativeLocalGatedAttentionOp(NativeGlobalGatedAttentionOp):
    window = LOCAL_WINDOW
