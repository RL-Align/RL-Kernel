# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Kimi-K3.1-Pro zero-atomic deterministic Gated DSA sparse attention backward.

Implements RFC #924 item 18 (``dsa_sparse_attention_bwd``):
- Deterministic FP32 forward recompute and backward (``dQ``, ``dK``, ``dV``, ``d_gate``)
  matching Kimi-K3.1 selected keys, canonical slot ordering, and cast rules.
- Zero FP32 atomics in ``dK``/``dV`` via inverted-CSR key-centric canonical
  ``(query_id, slot, head)`` reduction.
- Explicit frozen-indexer gradient policy (``indexer_grad_policy="frozen"``)
  that fails closed if differentiable indexer scores are passed.
- Optional activation-checkpointed recompute inside ``autograd.Function.backward``
  producing 0-bit diff relative to saved-forward backward.
"""

from __future__ import annotations

import math
from typing import Literal

import torch
from torch import Tensor

IndexerGradPolicy = Literal["frozen"]
VALID_INDEXER_GRAD_POLICIES: tuple[str, ...] = ("frozen",)


class FrozenIndexerPolicyError(RuntimeError):
    """Raised when an operation violates the explicit frozen-indexer gradient policy."""


def _require_cuda_ext():
    from rl_engine import _C

    for sym in ("k31_dsa_sparse_fwd_recompute", "k31_dsa_sparse_bwd"):
        if not hasattr(_C, sym):
            raise RuntimeError(f"rl_engine._C missing required CUDA symbol: {sym}")
    return _C


def enforce_frozen_indexer_policy(
    topk_indices: Tensor,
    *,
    indexer_grad_policy: str = "frozen",
    index_scores: Tensor | None = None,
) -> None:
    """Fail-closed enforcement of Kimi-K3.1 frozen DSA indexer gradient contract."""
    if indexer_grad_policy not in VALID_INDEXER_GRAD_POLICIES:
        raise FrozenIndexerPolicyError(
            f"Unsupported indexer_grad_policy={indexer_grad_policy!r}; "
            f"Kimi-K3.1 Phase A strict contract requires {VALID_INDEXER_GRAD_POLICIES!r}."
        )
    if topk_indices.is_floating_point() or topk_indices.requires_grad:
        raise FrozenIndexerPolicyError(
            "topk_indices must be discrete non-differentiable int32 indices under frozen policy."
        )
    if index_scores is not None and index_scores.requires_grad:
        raise FrozenIndexerPolicyError(
            "Differentiable index_scores passed under indexer_grad_policy='frozen'. "
            "Detach indexer scores explicitly before sparse attention."
        )


def _warp_tree_dot_f32(a: Tensor, b: Tensor) -> Tensor:
    """Bit-exact replica of CUDA stride-32 lane sum + 5-step balanced binary-tree warp sum.

    Args:
        a, b: 1D float32 tensors of identical length ``D``.
    """
    d_len = a.shape[0]
    lanes = torch.zeros(32, dtype=torch.float32, device=a.device)
    n_iters = (d_len + 31) // 32
    for it in range(n_iters):
        start = it * 32
        end = min(start + 32, d_len)
        w = end - start
        lanes[:w] = lanes[:w] + (a[start:end] * b[start:end])

    # 5-step balanced binary tree matching __shfl_xor_sync(16, 8, 4, 2, 1)
    for offset in (16, 8, 4, 2, 1):
        idx = torch.arange(32, device=a.device) ^ offset
        lanes = lanes + lanes[idx]
    return lanes[0]


def _deterministic_sigmoid_f32(x: Tensor) -> Tensor:
    return 1.0 / (1.0 + torch.exp(-x))


def golden_dsa_sparse_fwd_recompute(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    topk_indices: Tensor,
    scale: float | None = None,
    gate: Tensor | None = None,
) -> tuple[Tensor, Tensor, Tensor]:
    """Bit-exact FP32 golden reference for ``k31_dsa_sparse_fwd_recompute``."""
    device = q.device
    t_len, h_num, d_qk = q.shape
    s_kv, h_kv, _ = k.shape
    d_v = v.shape[2]
    k_sel = topk_indices.shape[1]
    scale_f = float(1.0 / math.sqrt(d_qk) if scale is None else scale)
    scale_t = torch.tensor(scale_f, dtype=torch.float32, device=device)

    qf = q.to(torch.float32)
    kf = k.to(torch.float32)
    vf = v.to(torch.float32)
    gf = gate.to(torch.float32) if gate is not None else None
    heads_per_kv = h_num // h_kv

    out_y = torch.empty((t_len, h_num, d_v), dtype=torch.bfloat16, device=device)
    out_pre = torch.zeros((t_len, h_num, d_v), dtype=torch.float32, device=device)
    out_lse = torch.full((t_len, h_num), float("-inf"), dtype=torch.float32, device=device)

    idx_cpu = topk_indices.detach().cpu().tolist()
    for t in range(t_len):
        slots = idx_cpu[t]
        for h in range(h_num):
            h_kv_i = h // heads_per_kv
            q_vec = qf[t, h]
            scores = []
            max_s = None
            for s in range(k_sel):
                kid = int(slots[s])
                if kid < 0 or kid >= s_kv:
                    scores.append(None)
                    continue
                sc = _warp_tree_dot_f32(q_vec, kf[kid, h_kv_i]) * scale_t
                scores.append(sc)
                if max_s is None or float(sc.item()) > float(max_s.item()):
                    max_s = sc

            if max_s is None:
                lse_val = torch.tensor(float("-inf"), dtype=torch.float32, device=device)
            else:
                sum_exp = torch.tensor(0.0, dtype=torch.float32, device=device)
                for sc in scores:
                    if sc is not None:
                        sum_exp = sum_exp + torch.exp(sc + (-max_s))
                lse_val = max_s + torch.log(sum_exp)
            out_lse[t, h] = lse_val

            o_acc = torch.zeros(d_v, dtype=torch.float32, device=device)
            if max_s is not None:
                for s in range(k_sel):
                    sc = scores[s]
                    if sc is None:
                        continue
                    kid = int(slots[s])
                    p = torch.exp(sc + (-lse_val))
                    o_acc = o_acc + p * vf[kid, h_kv_i]
            out_pre[t, h] = o_acc
            if gf is not None:
                sig = _deterministic_sigmoid_f32(gf[t, h])
                out_y[t, h] = (o_acc * sig).to(torch.bfloat16)
            else:
                out_y[t, h] = o_acc.to(torch.bfloat16)

    return out_y, out_pre, out_lse


def golden_dsa_sparse_bwd(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    topk_indices: Tensor,
    pre_gate_o: Tensor,
    lse: Tensor,
    dy: Tensor,
    scale: float | None = None,
    gate: Tensor | None = None,
) -> tuple[Tensor, Tensor, Tensor, Tensor | None]:
    """Bit-exact zero-atomic FP32 golden reference for ``k31_dsa_sparse_bwd``."""
    device = q.device
    t_len, h_num, d_qk = q.shape
    s_kv, h_kv, _ = k.shape
    d_v = v.shape[2]
    k_sel = topk_indices.shape[1]
    scale_f = float(1.0 / math.sqrt(d_qk) if scale is None else scale)
    scale_t = torch.tensor(scale_f, dtype=torch.float32, device=device)
    heads_per_kv = h_num // h_kv

    qf = q.to(torch.float32)
    kf = k.to(torch.float32)
    vf = v.to(torch.float32)
    dyf = dy.to(torch.float32)
    of = pre_gate_o.to(torch.float32)
    gf = gate.to(torch.float32) if gate is not None else None

    dq = torch.zeros((t_len, h_num, d_qk), dtype=torch.bfloat16, device=device)
    dk = torch.zeros((s_kv, h_kv, d_qk), dtype=torch.bfloat16, device=device)
    dv = torch.zeros((s_kv, h_kv, d_v), dtype=torch.bfloat16, device=device)
    dgate = (
        torch.zeros((t_len, h_num, d_v), dtype=torch.bfloat16, device=device)
        if gf is not None
        else None
    )

    do_buf = torch.zeros((t_len, h_num, d_v), dtype=torch.float32, device=device)
    p_buf = torch.zeros((t_len, h_num, k_sel), dtype=torch.float32, device=device)
    ds_buf = torch.zeros((t_len, h_num, k_sel), dtype=torch.float32, device=device)

    idx_cpu = topk_indices.detach().cpu().tolist()
    key_to_edges: list[list[tuple[int, int]]] = [[] for _ in range(s_kv)]
    for t in range(t_len):
        for s in range(k_sel):
            kid = int(idx_cpu[t][s])
            if 0 <= kid < s_kv:
                key_to_edges[kid].append((t, s))

    # Stage B: dQ, d_gate, dO, P, dS
    for t in range(t_len):
        slots = idx_cpu[t]
        for h in range(h_num):
            h_kv_i = h // heads_per_kv
            if gf is not None:
                sig = _deterministic_sigmoid_f32(gf[t, h])
                do_vec = dyf[t, h] * sig
                dgate[t, h] = ((do_vec * of[t, h]) * (1.0 + (-sig))).to(torch.bfloat16)
            else:
                do_vec = dyf[t, h]
            do_buf[t, h] = do_vec
            delta = _warp_tree_dot_f32(of[t, h], do_vec)
            lse_val = lse[t, h]

            dq_acc = torch.zeros(d_qk, dtype=torch.float32, device=device)
            for s in range(k_sel):
                kid = int(slots[s])
                if kid < 0 or kid >= s_kv or not math.isfinite(float(lse_val.item())):
                    continue
                sc = _warp_tree_dot_f32(qf[t, h], kf[kid, h_kv_i]) * scale_t
                p = torch.exp(sc + (-lse_val))
                dp = _warp_tree_dot_f32(do_vec, vf[kid, h_kv_i])
                ds = (p * (dp + (-delta))) * scale_t
                p_buf[t, h, s] = p
                ds_buf[t, h, s] = ds
                dq_acc = dq_acc + ds * kf[kid, h_kv_i]
            dq[t, h] = dq_acc.to(torch.bfloat16)

    # Stage C: Canonical ascending (t, slot, h) key-centric dK, dV
    for kid in range(s_kv):
        edges = key_to_edges[kid]  # already sorted in strictly ascending (t, slot)
        for h_kv_i in range(h_kv):
            h_start = h_kv_i * heads_per_kv
            h_end = h_start + heads_per_kv
            dk_acc = torch.zeros(d_qk, dtype=torch.float32, device=device)
            dv_acc = torch.zeros(d_v, dtype=torch.float32, device=device)
            for t, s in edges:
                for h in range(h_start, h_end):
                    ds = ds_buf[t, h, s]
                    p = p_buf[t, h, s]
                    dk_acc = dk_acc + ds * qf[t, h]
                    dv_acc = dv_acc + p * do_buf[t, h]
            dk[kid, h_kv_i] = dk_acc.to(torch.bfloat16)
            dv[kid, h_kv_i] = dv_acc.to(torch.bfloat16)

    return dq, dk, dv, dgate


def k31_dsa_sparse_fwd_recompute(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    topk_indices: Tensor,
    *,
    scale: float | None = None,
    gate: Tensor | None = None,
    indexer_grad_policy: str = "frozen",
    index_scores: Tensor | None = None,
) -> tuple[Tensor, Tensor, Tensor]:
    """Strict CUDA deterministic Gated DSA sparse attention forward recompute."""
    enforce_frozen_indexer_policy(
        topk_indices,
        indexer_grad_policy=indexer_grad_policy,
        index_scores=index_scores,
    )
    scale_f = float(1.0 / math.sqrt(q.shape[-1]) if scale is None else scale)
    ext = _require_cuda_ext()
    y, pre_o, lse = ext.k31_dsa_sparse_fwd_recompute(q, k, v, topk_indices, scale_f, gate)
    return y, pre_o, lse


def k31_dsa_sparse_bwd(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    topk_indices: Tensor,
    pre_gate_o: Tensor,
    lse: Tensor,
    dy: Tensor,
    *,
    scale: float | None = None,
    gate: Tensor | None = None,
    indexer_grad_policy: str = "frozen",
    index_scores: Tensor | None = None,
) -> tuple[Tensor, Tensor, Tensor, Tensor | None]:
    """Strict CUDA zero-atomic deterministic Gated DSA sparse attention backward."""
    enforce_frozen_indexer_policy(
        topk_indices,
        indexer_grad_policy=indexer_grad_policy,
        index_scores=index_scores,
    )
    scale_f = float(1.0 / math.sqrt(q.shape[-1]) if scale is None else scale)
    ext = _require_cuda_ext()
    dq, dk, dv, dgate = ext.k31_dsa_sparse_bwd(
        q, k, v, topk_indices, pre_gate_o, lse, dy, scale_f, gate
    )
    return dq, dk, dv, (dgate if gate is not None else None)


class _K31DSASparseAttentionFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        q: Tensor,
        k: Tensor,
        v: Tensor,
        topk_indices: Tensor,
        gate: Tensor | None,
        scale: float,
        recompute_in_backward: bool,
    ) -> Tensor:
        y, pre_o, lse = k31_dsa_sparse_fwd_recompute(q, k, v, topk_indices, scale=scale, gate=gate)
        ctx.scale = scale
        ctx.has_gate = gate is not None
        ctx.recompute_in_backward = recompute_in_backward
        if recompute_in_backward:
            gate_t = gate if gate is not None else q.new_empty(0)
            ctx.save_for_backward(q, k, v, topk_indices, gate_t)
        else:
            ctx.save_for_backward(
                q, k, v, topk_indices, gate if gate is not None else q.new_empty(0), pre_o, lse
            )
        return y

    @staticmethod
    def backward(ctx, dy: Tensor):
        saved = ctx.saved_tensors
        q, k, v, topk_indices, gate_saved = saved[:5]
        gate = gate_saved if ctx.has_gate else None
        if ctx.recompute_in_backward:
            _, pre_o, lse = k31_dsa_sparse_fwd_recompute(
                q, k, v, topk_indices, scale=ctx.scale, gate=gate
            )
        else:
            pre_o, lse = saved[5], saved[6]

        dq, dk, dv, dgate = k31_dsa_sparse_bwd(
            q, k, v, topk_indices, pre_o, lse, dy, scale=ctx.scale, gate=gate
        )
        # topk_indices gradient is strictly None under frozen-indexer policy
        return dq, dk, dv, None, dgate, None, None


def k31_dsa_sparse_attention(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    topk_indices: Tensor,
    *,
    gate: Tensor | None = None,
    scale: float | None = None,
    recompute_in_backward: bool = True,
    indexer_grad_policy: str = "frozen",
    index_scores: Tensor | None = None,
) -> Tensor:
    """Autograd-ready deterministic Kimi-K3.1 Gated DSA sparse attention."""
    enforce_frozen_indexer_policy(
        topk_indices,
        indexer_grad_policy=indexer_grad_policy,
        index_scores=index_scores,
    )
    scale_f = float(1.0 / math.sqrt(q.shape[-1]) if scale is None else scale)
    return _K31DSASparseAttentionFn.apply(
        q, k, v, topk_indices, gate, scale_f, recompute_in_backward
    )
