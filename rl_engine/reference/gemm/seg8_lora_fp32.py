# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Simulated reference of contract ``seg8_lora_fp32_sm90.v1`` (unmerged LoRA on seg8_fp32_sm90.v1).

Every root ``R(P, Q, S)`` is the seg8 probe kernel's FP32 segment partials folded with the canonical
tree in PyTorch FP32 (``rl_engine.reference.gemm.seg8_fp32``); the FP32 elementwise steps are
separate torch ops (``l * s``, then ``root + t``), so no FMA contraction happens. The strict kernels
must reproduce these bytes exactly. See ``docs/contracts/seg8-lora-fp32-sm90.md``.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from rl_engine.reference.gemm.seg8_fp32 import canonical_tree_fp32, seg8_probe_partials


def _pad64(t: torch.Tensor) -> torch.Tensor:
    k = t.size(-1)
    kp = -(-k // 64) * 64
    return t.contiguous() if kp == k else F.pad(t, (0, kp - k)).contiguous()


def root(p: torch.Tensor, q: torch.Tensor, segments: int) -> torch.Tensor:
    """``R(p, q, segments)``: FP32 canonical root of ``p @ q.T`` (probe partials + tree)."""

    return canonical_tree_fp32(seg8_probe_partials(p.contiguous(), q.contiguous(), segments))


def _lora_term(u, b, slices, r, ns):
    parts = [root(_pad64(u[:, i * r:(i + 1) * r]), _pad64(b[i * ns:(i + 1) * ns]), 1)
             for i in range(slices)]
    return parts[0] if slices == 1 else torch.cat(parts, 1)


def lora_forward_reference(x, w, a, b, s, *, slices=1, segments=8, return_u=False):
    """``y = bf16(R(x, W) + s * R(pad64(u_i), pad64(B_i), 1))`` with ``u = bf16(R(x, A))``."""

    r, ns = a.size(0) // slices, w.size(0) // slices
    base = root(x, w, segments)
    u = root(x, a, segments).to(torch.bfloat16)
    lt = _lora_term(u, b, slices, r, ns)
    y = (base + lt * s).to(torch.bfloat16)
    return (y, u) if return_u else y


def lora_backward_reference(x, w, a, b, s, g, u, *, slices=1, segments_n=8):
    """``(dx, da, db)`` for W frozen; ``u`` is the forward's rounded LoRA shrink."""

    r, ns, n = a.size(0) // slices, w.size(0) // slices, w.size(0)
    bbd_t = torch.zeros(slices * r, n, dtype=b.dtype, device=b.device)
    for i in range(slices):
        bbd_t[i * r:(i + 1) * r, i * ns:(i + 1) * ns] = b[i * ns:(i + 1) * ns].t()
    v = (root(g, bbd_t, segments_n) * s).to(torch.bfloat16)
    dx = (root(g, w.t().contiguous(), segments_n)
          + root(_pad64(v), _pad64(a.t().contiguous()), 1)).to(torch.bfloat16)
    db_full = root(g.t().contiguous(), u.t().contiguous(), 8)
    if slices == 1:
        db = (db_full * s).to(torch.bfloat16)
    else:
        db = (torch.cat([db_full[i * ns:(i + 1) * ns, i * r:(i + 1) * r] for i in range(slices)], 0)
              * s).to(torch.bfloat16)
    da = root(v.t().contiguous(), x.t().contiguous(), 8).to(torch.bfloat16)
    return dx, da, db


__all__ = ["lora_backward_reference", "lora_forward_reference", "root"]
