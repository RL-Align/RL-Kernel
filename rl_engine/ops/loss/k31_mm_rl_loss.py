# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Kimi-K3.1 multimodal RL clipped policy-gradient loss (RFC #924 item 60).

Profile ``k31-mmrl-grpo-loss-v2``: the GRPO objective of ``contracts/operators/loss.py`` evaluated
on the trainer-recomputed selected-token logp, with

* ``token_normalizer = global_active_tokens``; ``summation_order``: the per-sequence fold is a fixed
  chunk + tree order that depends only on the row index inside the sequence (1024-row chunks,
  slot j * 256 + t, per-thread sequential fold over j, 256-leaf stride-halving tree, chunk
  partials folded the same way), sequences in ascending index; FP32 accumulation, one division
  by the global active count. This replaces the v1 serial per-sequence fold (kernel structure only:
  one 256-thread block per 1024-row chunk); the gradient `dlogp` does not depend on the fold;
* the loss mask fused into the kernel: a canonical row trains iff ``labels >= 0``. Prompt rows and
  vision soft tokens carry ``IGNORE_INDEX`` (-100) and never contribute;
* ``-min(r A, clip(r) A)`` with asymmetric ``[1 - eps_low, 1 + eps_high]`` clip bounds;
  ``d loss / d logp = -A r / n`` while the un-clipped branch is the minimum (ties belong to it),
  0 on a binding clip.

``k31_mm_rl_grpo_loss`` runs the CUDA kernel (``rl_engine._C.k31_mm_rl_grpo_loss``) and fails
closed when the symbol is missing; ``k31_mm_rl_grpo_loss_reference`` is the PyTorch golden that
performs the identical sequence of IEEE FP32 operations. ``group_advantages`` implements the
contract's group-relative advantage (two-pass population variance).
"""

from __future__ import annotations

from typing import NamedTuple

import torch
from torch import Tensor

PROFILE = "k31-mmrl-grpo-loss-v2"
IGNORE_INDEX = -100


class LossOut(NamedTuple):
    loss: Tensor  # FP32 scalar [1]
    dlogp: Tensor  # FP32 [T], gradient w.r.t. the logp rows (0 on masked rows)
    stats: Tensor  # FP32 [4]: n_active, n_clip_binding, mean ratio, reserved


def _ext():
    from rl_engine.backends.extension import _C

    if _C is None or not hasattr(_C, "k31_mm_rl_grpo_loss"):
        raise RuntimeError(
            "rl_engine._C lacks k31_mm_rl_grpo_loss; rebuild the CUDA extension (no fallback)"
        )
    return _C


def _check(logp: Tensor, old_logp: Tensor, labels: Tensor, cu: Tensor, adv: Tensor) -> None:
    if logp.dtype != torch.float32 or old_logp.dtype != torch.float32 or adv.dtype != torch.float32:
        raise ValueError("logp, old_logp and adv must be FP32")
    if labels.dtype != torch.int32 or cu.dtype != torch.int32:
        raise ValueError("labels and cu must be int32")
    if logp.shape != old_logp.shape or logp.shape != labels.shape or logp.dim() != 1:
        raise ValueError("logp / old_logp / labels must be equal-length 1-D tensors")
    if cu.shape[0] != adv.shape[0] + 1:
        raise ValueError("cu must hold len(adv) + 1 boundaries")


THREADS = 256
ROWS_PER_THREAD = 4
CHUNK = THREADS * ROWS_PER_THREAD


def _tree(x: Tensor) -> Tensor:
    """Stride-halving tree over the last dim (256 leaves): ``a[t] += a[t + stride]``."""
    h = x.shape[-1] // 2
    while h >= 1:
        x = x[..., :h] + x[..., h : 2 * h]
        h //= 2
    return x[..., 0]


def _fixed_fold(x: Tensor) -> Tensor:
    """Fixed-shape fold of one sequence's per-row values (the kernel's order, row index only)."""
    n = x.shape[0]
    if n == 0:
        return torch.zeros((), dtype=torch.float32, device=x.device)
    nc = -(-n // CHUNK)
    xp = torch.zeros(nc * CHUNK, dtype=torch.float32, device=x.device)
    xp[:n] = x
    xp = xp.view(nc, ROWS_PER_THREAD, THREADS)  # [chunk, j, t]: slot = j * 256 + t
    acc = torch.zeros(nc, THREADS, dtype=torch.float32, device=x.device)
    for j in range(ROWS_PER_THREAD):
        acc = acc + xp[:, j, :]
    parts = _tree(acc)  # [nc]
    m = -(-nc // THREADS)
    pp = torch.zeros(m * THREADS, dtype=torch.float32, device=x.device)
    pp[:nc] = parts
    pp = pp.view(m, THREADS)
    acc2 = torch.zeros(THREADS, dtype=torch.float32, device=x.device)
    for j in range(m):
        acc2 = acc2 + pp[j]
    return _tree(acc2)


def k31_mm_rl_grpo_loss(
    logp: Tensor,
    old_logp: Tensor,
    labels: Tensor,
    cu: Tensor,
    adv: Tensor,
    *,
    clip_eps_low: float = 0.2,
    clip_eps_high: float = 0.2,
) -> LossOut:
    """CUDA fused loss mask + clipped-PG loss + ``dlogp`` (see the module docstring)."""
    _check(logp, old_logp, labels, cu, adv)
    ext = _ext()
    loss, dlogp, stats = ext.k31_mm_rl_grpo_loss(
        logp.contiguous(),
        old_logp.contiguous(),
        labels.contiguous(),
        cu.contiguous(),
        adv.contiguous(),
        1.0 - float(clip_eps_low),
        1.0 + float(clip_eps_high),
    )
    return LossOut(loss, dlogp, stats)


def k31_mm_rl_grpo_loss_reference(
    logp: Tensor,
    old_logp: Tensor,
    labels: Tensor,
    cu: Tensor,
    adv: Tensor,
    *,
    clip_eps_low: float = 0.2,
    clip_eps_high: float = 0.2,
) -> LossOut:
    """PyTorch golden: the same FP32 operations, folds written out as explicit ordered loops."""
    _check(logp, old_logp, labels, cu, adv)
    dev = logp.device
    lo_b = torch.tensor(1.0 - float(clip_eps_low), dtype=torch.float32, device=dev)
    hi_b = torch.tensor(1.0 + float(clip_eps_high), dtype=torch.float32, device=dev)
    s = adv.shape[0]
    t = logp.shape[0]
    bounds = cu.long()
    seq = torch.repeat_interleave(
        torch.arange(s, device=dev), bounds[1:] - bounds[:-1], output_size=t
    )
    act = labels >= 0
    a_row = adv[seq]
    ratio = torch.exp(logp - old_logp)
    u = ratio * a_row
    c = torch.minimum(torch.maximum(ratio, lo_b), hi_b) * a_row
    term = -torch.minimum(u, c)
    pick_u = u <= c
    n = act.sum().to(torch.float32)
    g = torch.where(pick_u, -(a_row * ratio), torch.zeros_like(ratio)) / n
    dlogp = torch.where(act, g, torch.zeros_like(g))
    # fixed fold (identical to the kernel): chunks of 1024 rows, slot = j * 256 + t, per-thread
    # sequential fold over j, 256-leaf stride-halving tree, then the chunk partials of a sequence
    # folded the same way, then sequences in ascending order.
    term_m = torch.where(act, term, torch.zeros_like(term))
    ratio_m = torch.where(act, ratio, torch.zeros_like(ratio))
    bl = bounds.tolist()
    total = torch.zeros((), dtype=torch.float32, device=dev)
    rtotal = torch.zeros((), dtype=torch.float32, device=dev)
    for i in range(s):
        total = total + _fixed_fold(term_m[bl[i] : bl[i + 1]])
        rtotal = rtotal + _fixed_fold(ratio_m[bl[i] : bl[i + 1]])
    clipped = (act & ~pick_u).sum().to(torch.float32)
    loss = (total / n).reshape(1)
    stats = torch.stack([n, clipped, rtotal / n, torch.zeros_like(n)])
    return LossOut(loss, dlogp, stats)


def group_advantages(
    rewards: Tensor, group_size: int, *, std_eps: float = 1e-6, mean_only: bool = False
) -> Tensor:
    """Group-relative advantages (``AdvantageNormalizer.MEAN_STD_POPULATION``, two-pass variance).

    ``rewards [S]`` FP32 with consecutive groups of ``group_size`` samples of one prompt. Mean and
    variance are accumulated sequentially in sample order (a fixed order independent of anything
    but the group), ``std = max(sqrt(var), std_eps)``.
    """
    if rewards.dtype != torch.float32:
        raise ValueError("rewards must be FP32")
    if group_size < 2 or rewards.shape[0] % group_size:
        raise ValueError("rewards must form groups of >= 2 samples")
    r = rewards.view(-1, group_size)
    acc = torch.zeros(r.shape[0], dtype=torch.float32, device=r.device)
    for j in range(group_size):
        acc = acc + r[:, j]
    mean = acc / group_size
    dev = r - mean[:, None]
    if mean_only:
        return dev.reshape(-1)
    sq = torch.zeros_like(acc)
    for j in range(group_size):
        sq = sq + dev[:, j] * dev[:, j]
    std = torch.sqrt(sq / group_size).clamp_min(std_eps)
    return (dev / std[:, None]).reshape(-1)


__all__ = [
    "IGNORE_INDEX",
    "LossOut",
    "PROFILE",
    "group_advantages",
    "k31_mm_rl_grpo_loss",
    "k31_mm_rl_grpo_loss_reference",
]
