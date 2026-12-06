# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Stand-in operators and autograd wrappers for the item-27 reduced chain.

Everything here is a labelled stand-in for an operator owned by another work item, written as
fixed-order FP32 PyTorch (elementwise IEEE ops only, reductions through :func:`tree_sum`), so every
output row is a pure function of its own inputs:

* ``kda_short_conv`` / ``kda_short_conv_step`` -- q/k/v causal short conv (kernel 4) + SiLU, the
  torch stand-in kept as the pre-kernel golden and used by the HF reference path (the strict chain
  calls the CUDA kernel ``rl_engine.ops.linear_attn.k31_short_conv``; state layout here is
  ``[N, W - 1, C]``, the kernel's is ``[N, C, W - 1]``);
* ``gated_rmsnorm_tree`` -- KDA ``o_norm`` (FusedRMSNormGated, sigmoid gate);
* ``layernorm_tree`` -- DSA indexer ``k_norm`` (LayerNorm with bias);
* ``indexer_quantize_*`` / ``sparse_attention_ref`` -- items 15/17/18 stand-ins (FP8 indexer
  payload as in the repo DeepGEMM path, fixed-order FP32 sparse attention from #961);
* ``det_linear`` / ``strict_rmsnorm`` -- autograd wrappers over ``det_gemm`` and the row-wise
  RMSNorm kernels (dX only, the checkpoint weights are frozen).
"""

from __future__ import annotations

import math
from typing import Optional, Sequence

import torch
import torch.nn.functional as F
from torch import Tensor

FP8_MAX = 448.0

# --------------------------------------------------------------------------- reductions


def tree_sum(x: Tensor, dim: int) -> Tensor:
    """Sum over ``dim`` with a fixed pairwise tree (zero padded to a power of two).

    Elementwise IEEE adds only: the result depends on the element ORDER along ``dim`` but never
    on batch size, chunking or launch shape. (From #961 ``dsa_topk_ablation.tree_sum``.)
    """
    n = x.shape[dim]
    m = 1 << max(0, (n - 1).bit_length())
    if m != n:
        pad = list(x.shape)
        pad[dim] = m - n
        x = torch.cat([x, x.new_zeros(pad)], dim=dim)
    while m > 1:
        m //= 2
        x = x.narrow(dim, 0, m) + x.narrow(dim, m, m)
    return x.squeeze(dim)


# --------------------------------------------------------------------------- KDA short conv


def kda_short_conv(
    x: Tensor,
    weight: Tensor,
    cu_seqlens: Sequence[int],
    initial_state: Optional[Tensor] = None,
) -> tuple[Tensor, Tensor]:
    """Packed causal depthwise conv (kernel ``W``) + SiLU, golden arithmetic of the future kernel.

    ``x [T, C]`` (BF16/FP32), ``weight [C, W]`` FP32 (squeeze the checkpoint's ``[C, 1, W]``),
    ``cu_seqlens`` host boundaries ``[N + 1]``, ``initial_state [N, W - 1, C]`` (the last ``W - 1``
    PRE-conv inputs of each sequence, oldest first, dtype of ``x``) or ``None`` (zeros, as the HF
    zero left-padding). Returns ``(y [T, C] in x.dtype, final_state [N, W - 1, C] in x.dtype)``.

    Arithmetic per output element, all FP32 with every product rounded before the add (no FMA)::

        acc = w[c, 0] * x[t - W + 1];  acc = acc + w[c, 1] * x[t - W + 2];  ...  (taps ascending)
        y   = silu(acc)  # x / (1 + exp(-x)), the torch fp32 pointwise kernel; cast to x.dtype

    The final state is exactly the last ``W - 1`` inputs of ``cat(initial_state, x_seq)``, so a
    sequence split into any chunks produces the same bits as one call.
    """
    if x.ndim != 2 or weight.ndim != 2 or weight.shape[0] != x.shape[1]:
        raise ValueError("x must be [T, C] and weight [C, W]")
    if weight.dtype != torch.float32:
        raise ValueError("short-conv weight must be FP32")
    bounds = [int(b) for b in cu_seqlens]
    n = len(bounds) - 1
    if bounds[0] != 0 or bounds[-1] != x.shape[0] or any(b < a for a, b in zip(bounds, bounds[1:])):
        raise ValueError("cu_seqlens must be nondecreasing and span [0, T]")
    width = weight.shape[1]
    keep = width - 1
    if initial_state is not None and initial_state.shape != (n, keep, x.shape[1]):
        raise ValueError(f"initial_state must be [{n}, {keep}, {x.shape[1]}]")
    outs, states = [], []
    for i in range(n):
        seg = x[bounds[i] : bounds[i + 1]]
        hist = initial_state[i] if initial_state is not None else seg.new_zeros(keep, x.shape[1])
        ext = torch.cat([hist, seg], dim=0)
        outs.append(_conv_taps(ext.float(), weight, seg.shape[0]).to(x.dtype))
        states.append(ext[ext.shape[0] - keep :])
    y = torch.cat(outs, dim=0) if outs else x.new_empty(0, x.shape[1])
    return y, torch.stack(states, dim=0)


def _conv_taps(ext: Tensor, weight: Tensor, length: int) -> Tensor:
    """``ext [length + W - 1, C]`` FP32 -> silu(conv) ``[length, C]`` FP32 (fixed tap order)."""
    acc = ext[0:length] * weight[:, 0]
    for j in range(1, weight.shape[1]):
        acc = acc + ext[j : j + length] * weight[:, j]
    return F.silu(acc)


def kda_short_conv_step(x: Tensor, weight: Tensor, state_pool: Tensor, slots: Tensor) -> Tensor:
    """One decode step: ``x [N, C]``, ``state_pool [S, W - 1, C]`` updated IN PLACE at ``slots``.

    Bitwise equal to :func:`kda_short_conv` of the same token with ``initial_state`` gathered from
    the pool (same tap order, same FP32 pointwise ops). Returns ``y [N, C]`` in ``x.dtype``.
    """
    keep = weight.shape[1] - 1
    if state_pool.shape[1:] != (keep, x.shape[1]) or state_pool.dtype != x.dtype:
        raise ValueError("state_pool must be [S, W-1, C] with the dtype of x")
    if slots.dtype != torch.int64 or slots.shape != (x.shape[0],):
        raise ValueError("slots must be int64 [N]")
    hist = state_pool[slots]
    ext = torch.cat([hist, x.unsqueeze(1)], dim=1).float()  # [N, W, C]
    acc = ext[:, 0] * weight[:, 0]
    for j in range(1, weight.shape[1]):
        acc = acc + ext[:, j] * weight[:, j]
    y = F.silu(acc).to(x.dtype)
    state_pool[slots] = ext[:, 1:].to(x.dtype)
    return y


# --------------------------------------------------------------------------- norms


def gated_rmsnorm_tree(o: Tensor, g: Tensor, weight: Tensor, eps: float) -> Tensor:
    """KDA ``o_norm``: ``rmsnorm(o) * weight * sigmoid(g)`` per ``[token, head]`` row of ``D``.

    ``o, g [T, H, D]`` (``D`` a power of two), ``weight [D]`` FP32. FP32 math, the mean through
    :func:`tree_sum`; result in ``o.dtype`` (modeling_kimi_linear.py:517 ``FusedRMSNormGated``).
    """
    d = o.shape[-1]
    if d & (d - 1):
        raise ValueError("head dim must be a power of two for the fixed tree")
    of = o.float()
    ms = tree_sum(of * of, -1) * (1.0 / d)
    rstd = torch.rsqrt(ms + eps)
    y = (of * rstd.unsqueeze(-1)) * weight
    return (y * torch.sigmoid(g.float())).to(o.dtype)


def layernorm_tree(x: Tensor, weight: Tensor, bias: Tensor, eps: float) -> Tensor:
    """Row LayerNorm with affine bias over the last dim (power of two), FP32 tree reductions."""
    d = x.shape[-1]
    if d & (d - 1):
        raise ValueError("last dim must be a power of two for the fixed tree")
    xf = x.float()
    mean = tree_sum(xf, -1) * (1.0 / d)
    xc = xf - mean.unsqueeze(-1)
    var = tree_sum(xc * xc, -1) * (1.0 / d)
    y = xc * torch.rsqrt(var + eps).unsqueeze(-1)
    return (y * weight.float() + bias.float()).to(x.dtype)


# --------------------------------------------------------------------------- indexer helpers


def indexer_quantize_k(k: Tensor) -> tuple[Tensor, Tensor]:
    """Per-key power-of-two scaled FP8 e4m3 payload and FP32 scale (the DeepGEMM cache bytes)."""
    kf = k.float()
    amax = kf.abs().amax(-1, keepdim=True).clamp(min=1e-4)
    scale = torch.exp2(torch.ceil(torch.log2(amax / FP8_MAX)))
    return (kf / scale).to(torch.float8_e4m3fn).contiguous(), scale.squeeze(-1).contiguous()


def indexer_quantize_q(q: Tensor, w: Tensor) -> tuple[Tensor, Tensor]:
    """Per-token power-of-two scaled FP8 queries; the scale is folded into the head weights."""
    qf = q.float()
    amax = qf.abs().amax((-1, -2), keepdim=True).clamp(min=1e-4)
    scale = torch.exp2(torch.ceil(torch.log2(amax / FP8_MAX)))
    return (qf / scale).to(torch.float8_e4m3fn).contiguous(), (w * scale[:, :, 0]).contiguous()


def next_pow2(n: int) -> int:
    return 1 << max(0, (int(n) - 1).bit_length())


# --------------------------------------------------------------------------- sparse attention


def _chunk_attention(q: Tensor, gk: Tensor, gv: Tensor, valid: Tensor, scale: float) -> Tensor:
    """Fixed-order sparse attention of ``c`` query rows over ``m`` gathered slots.

    ``q [c, H, Dq]``, ``gk [c, m, H, Dq]``, ``gv [c, m, H, Dv]`` (FP32), ``valid [c, m]``; ``m`` is
    a power of two. Slot order is the given order; every reduction is a :func:`tree_sum`.
    """
    s = tree_sum(q.unsqueeze(1) * gk, -1) * scale  # [c, m, H]
    s = s.masked_fill(~valid.unsqueeze(-1), -math.inf)
    p = torch.exp(s - s.amax(1, keepdim=True))
    denom = tree_sum(p, 1)  # [c, H]
    return tree_sum(p.unsqueeze(-1) * gv, 1) / denom.unsqueeze(-1)  # [c, H, Dv]


def _gather_chunk(k: Tensor, v: Tensor, ids: Tensor):
    """Trim the slot axis to a power of two covering the valid prefix, gather K/V in FP32."""
    valid = ids >= 0
    width = next_pow2(max(1, int(valid.sum(1).max())))
    ids = ids[:, :width]
    valid = valid[:, :width]
    safe = ids.clamp(min=0).long()
    return ids, valid, k[safe].float(), v[safe].float()


def sparse_attention_ref(
    q: Tensor, k: Tensor, v: Tensor, idx: Tensor, *, scale: float, chunk: int = 2
) -> Tensor:
    """Forward of the stand-in for items 17/18: ``q [T, H, Dq]``, K/V tables ``[Tg, H, D*]`` indexed
    by the global slot ids ``idx [T, K]`` (int32, ``-1`` padded valid-prefix). FP32 output
    ``[T, H, Dv]``. Trimming the slot axis to a power of two is bit-identical (padding adds +0.0).
    """
    t, h, _ = q.shape
    out = torch.empty(t, h, v.shape[-1], dtype=torch.float32, device=q.device)
    for i in range(0, t, chunk):
        ids, valid, gk, gv = _gather_chunk(k, v, idx[i : i + chunk])
        out[i : i + chunk] = _chunk_attention(q[i : i + chunk].float(), gk, gv, valid, scale)
    return out


class _SparseAttnFn(torch.autograd.Function):
    """Autograd wrapper: recompute-per-row backward with a fixed accumulation order."""

    @staticmethod
    def forward(ctx, q, k, v, idx, scale, chunk):
        ctx.save_for_backward(q, k, v, idx)
        ctx.scale = scale
        with torch.no_grad():
            return sparse_attention_ref(q, k, v, idx, scale=scale, chunk=chunk)

    @staticmethod
    def backward(ctx, do):
        q, k, v, idx = ctx.saved_tensors
        dq = torch.zeros(q.shape, dtype=torch.float32, device=q.device)
        dk = torch.zeros(k.shape, dtype=torch.float32, device=q.device)
        dv = torch.zeros(v.shape, dtype=torch.float32, device=q.device)
        # One query row per step: the slot ids of a row are unique, so index_add_ never races, and
        # rows are visited in ascending order, so each K/V row accumulates in a fixed order.
        for i in range(q.shape[0]):
            ids, valid, gk, gv = _gather_chunk(k, v, idx[i : i + 1])
            with torch.enable_grad():
                qi = q[i : i + 1].float().requires_grad_()
                gk = gk.requires_grad_()
                gv = gv.requires_grad_()
                o = _chunk_attention(qi, gk, gv, valid, ctx.scale)
                dqi, dgk, dgv = torch.autograd.grad(o, (qi, gk, gv), do[i : i + 1].float())
            dq[i] = dqi[0]
            sel = ids[0][valid[0]].long()
            dk.index_add_(0, sel, dgk[0][valid[0]])
            dv.index_add_(0, sel, dgv[0][valid[0]])
        return dq.to(q.dtype), dk.to(k.dtype), dv.to(v.dtype), None, None, None


def sparse_attention_ref_autograd(q, k, v, idx, *, scale: float, chunk: int = 2) -> Tensor:
    return _SparseAttnFn.apply(q, k, v, idx, scale, chunk)


# --------------------------------------------------------------------------- autograd wrappers


class _DetLinear(torch.autograd.Function):
    """``y = x @ W.T`` through ``det_gemm_linear``; backward ``dX = dY @ W`` through det-GEMM."""

    @staticmethod
    def forward(ctx, x, w):
        from rl_engine.ops.gemm.det_gemm import det_gemm_linear

        ctx.save_for_backward(w)
        return det_gemm_linear(x, w)

    @staticmethod
    def backward(ctx, dy):
        from rl_engine.ops.gemm.det_gemm import det_gemm_linear_input_gradient

        (w,) = ctx.saved_tensors
        return det_gemm_linear_input_gradient(dy.to(w.dtype).contiguous(), w), None


def det_linear(x: Tensor, w: Tensor) -> Tensor:
    """Strict dense projection (item 09 stand-in): cuBLASLt no-split-K, M-invariant. K % 8 == 0."""
    if x.dtype != torch.bfloat16 or w.dtype != torch.bfloat16:
        raise ValueError("det_linear takes BF16 activations and weights")
    if x.shape[-1] % 8:
        raise ValueError("det_linear needs K to be a multiple of 8 (zero-pad otherwise)")
    return _DetLinear.apply(x.contiguous(), w)


class _StrictRMSNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, eps):
        from rl_engine.backends.extension import _C

        y, rstd = _C.rmsnorm_forward(x.contiguous(), w.contiguous(), float(eps))
        ctx.save_for_backward(x, w, rstd)
        return y

    @staticmethod
    def backward(ctx, dy):
        from rl_engine.backends.extension import _C

        x, w, rstd = ctx.saved_tensors
        return _C.rmsnorm_backward_dx(dy.contiguous(), x.contiguous(), w, rstd), None, None


def strict_rmsnorm(x: Tensor, w: Tensor, eps: float) -> Tensor:
    """Row-wise RMSNorm kernel (item 08 stand-in): fixed tree per row, row-count independent."""
    return _StrictRMSNorm.apply(x, w, eps)
