# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Independent FP64 reference and native SDPA baseline for BAGEL attention."""

import torch
import torch.nn.functional as F
from torch import Tensor

from rl_engine.contracts.operators.gen_joint_attention import validate_gen_joint_attention


def gen_joint_attention_fp64(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    cu_seqlens_q: Tensor,
    cu_seqlens_k: Tensor,
    *,
    causal: bool = False,
    softmax_scale: float | None = None,
    return_lse: bool = False,
) -> Tensor | tuple[Tensor, Tensor]:
    """Compute branch-local attention in FP64 with the explicit bottom-right mask."""
    q_offsets, k_offsets, scale = validate_gen_joint_attention(
        q, k, v, cu_seqlens_q, cu_seqlens_k, softmax_scale
    )
    group_size = q.size(1) // k.size(1)
    outs, lses = [], []
    for q0, q1, k0, k1 in zip(
        q_offsets[:-1], q_offsets[1:], k_offsets[:-1], k_offsets[1:], strict=True
    ):
        qb = q[q0:q1].transpose(0, 1).double()
        kb = k[k0:k1].transpose(0, 1).double().repeat_interleave(group_size, dim=0)
        vb = v[k0:k1].transpose(0, 1).double().repeat_interleave(group_size, dim=0)
        scores = (qb @ kb.transpose(1, 2)) * scale
        if causal:
            qi = torch.arange(q1 - q0, device=q.device)
            kj = torch.arange(k1 - k0, device=q.device)
            scores = scores.masked_fill(kj > (k1 - k0) - (q1 - q0) + qi[:, None], -torch.inf)
        if return_lse:
            lses.append(scores.logsumexp(dim=-1).detach())
        outs.append((scores.softmax(dim=-1) @ vb).transpose(0, 1))
    out = torch.cat(outs)
    return (out, torch.cat(lses, dim=1)) if return_lse else out


class GenJointAttentionFP64Op:
    forward = staticmethod(gen_joint_attention_fp64)


def native_gen_joint_attention(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    cu_seqlens_q: Tensor,
    cu_seqlens_k: Tensor,
    *,
    causal: bool = False,
    softmax_scale: float | None = None,
) -> Tensor:
    """Run native PyTorch SDPA per branch with equivalent bottom-right semantics."""
    from torch.nn.attention.bias import causal_lower_right

    q_offsets, k_offsets, scale = validate_gen_joint_attention(
        q, k, v, cu_seqlens_q, cu_seqlens_k, softmax_scale
    )
    outs = []
    for q0, q1, k0, k1 in zip(
        q_offsets[:-1], q_offsets[1:], k_offsets[:-1], k_offsets[1:], strict=True
    ):
        qb, kb, vb = (
            t.transpose(0, 1).unsqueeze(0).contiguous() for t in (q[q0:q1], k[k0:k1], v[k0:k1])
        )
        sq, skv = q1 - q0, k1 - k0
        mask = causal_lower_right(sq, skv) if causal and sq != skv else None
        out = F.scaled_dot_product_attention(
            qb, kb, vb, attn_mask=mask, is_causal=causal and sq == skv, scale=scale, enable_gqa=True
        )
        outs.append(out.squeeze(0).transpose(0, 1).contiguous())
    return torch.cat(outs)
