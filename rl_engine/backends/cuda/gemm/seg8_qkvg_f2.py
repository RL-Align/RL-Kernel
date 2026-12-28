# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""CUDA backend of the fused q|k|v|gate projection + F2 epilogue (SM90; a
``KERNEL_ALIGN_SM100=1`` build runs ``seg8_qkvg_f2_sm100``, see ``seg8_sm100``).

Kernel: ``csrc/cuda/gemm/seg8_gemm_sm90.cu`` (``seg8_qkvg_f2_sm90``) with the epilogue in
``csrc/cuda/gemm/seg8_qkvg_f2_epilogue.cuh``. GEMM contract ``seg8_fp32_sm90.v1``, then the strict
F2 forward (per-head qk-norm, q * 3.87, RoPE on local layers) on the q and k heads; every output
byte equals the unfused composition (``docs/contracts/seg8-qkvg-f2.md``).

The schedule below only decides where FP32 partials live and in which order tiles run; it never
changes a byte:

* ``per_cta`` (``select_per_cta``): subtree size folded inside one CTA. 8 runs F2 in the GEMM
  epilogue; smaller subtrees (decode, narrow N) store FP32 roots and a combine kernel folds them
  with the top of the canonical tree and applies F2.
* ``cluster_n``: 2 CTAs along N share the A tile by TMA multicast (several M- and N-tiles), else 1;
  ``cluster_m`` is 1.
* tail split (``select_tail_split``, ``per_cta == 8`` only): when the grid overflows its last full
  wave by a few tiles, the last ``tail_groups`` cluster groups of the grouped order run as
  ``tail_z`` subtree items each after the full items, and a combine kernel folds their roots.
* ``per_cta == 8`` runs the staged seg8 mainloop (F2 on epilogue warps, direct segment
  accumulation); ``persistent`` (default) lets the kernel pick a persistent grid of one CTA per SM
  for 2-CTA clusters with more CTAs than SMs (else one cluster per work item).
"""

from __future__ import annotations

from functools import lru_cache

import torch

from rl_engine.backends.cuda.gemm import seg8_sm100 as sm100
from rl_engine.backends.cuda.gemm.seg8_gemm import _MIN_CTAS, _require, select_per_cta
from rl_engine.backends.extension import _C, sm100_build
from rl_engine.contracts.operators import seg8_gemm as contract

HEAD_DIM = 128
TAIL_SUBTREES = (8, 4, 2)  # tail_z candidates, largest first


def select_cluster_n(m_tiles: int, n_tiles: int) -> int:
    """CTAs per cluster along N (A-tile multicast): the seg8 kernel's automatic choice."""

    return 2 if m_tiles >= 2 and n_tiles >= 2 else 1


def select_tail_split(
    m_tiles: int, n_tiles: int, cluster_n: int, *, sms: int = _MIN_CTAS
) -> tuple[int, int]:
    """Tail split of a full-subtree (``per_cta == 8``) grid -> ``(tail_groups, tail_z)``.

    Decided from the tile grid only (never from data). Let ``rem`` = CTAs beyond the last full
    wave. The tail is ``rem`` rounded up to whole columns of the last grouped block (one
    ``cluster_n``-wide column x its M-groups, the end of the grouped order); each tail cluster group
    runs as ``tail_z`` subtree items, ``tail_z`` = the largest of 8 / 4 / 2 with ``tail * tail_z <=
    sms``. ``(0, 1)`` = no split (no partial wave, a grid of at most one wave, or a tail too large).
    """

    if m_tiles < 1 or n_tiles < 1 or cluster_n not in (1, 2):
        raise ValueError("invalid tile grid")
    cs = cluster_n  # cluster_m == 1
    m_groups = m_tiles
    n_groups = -(-n_tiles // cluster_n)
    ctas = m_groups * n_groups * cs
    rem = ctas % sms
    if ctas <= sms or rem == 0:
        return 0, 1
    group_g = contract.GROUP_M  # M-groups per grouped block (cluster_m == 1)
    last_rows = m_groups - ((m_groups - 1) // group_g) * group_g
    unit = last_rows * cs  # CTAs of one column of the last grouped block
    tail_ctas = -(-rem // unit) * unit
    for z in TAIL_SUBTREES:
        if tail_ctas * z <= sms and tail_ctas < ctas:
            return tail_ctas // cs, z
    return 0, 1


@lru_cache(maxsize=512)
def schedule(m: int, n: int, tail_split: bool = True) -> tuple[int, int, int, int]:
    """``(per_cta, cluster_n, tail_groups, tail_z)`` for ``m`` rows and ``n`` weight rows."""

    m_tiles = -(-m // contract.TILE_M)
    n_tiles = -(-n // contract.TILE_N)
    per_cta = select_per_cta(m, n, contract.SEGMENTS)
    cn = select_cluster_n(m_tiles, n_tiles)
    tg, tz = 0, 1
    if tail_split and per_cta == contract.SEGMENTS and m > 0:
        tg, tz = select_tail_split(m_tiles, n_tiles, cn)
    return per_cta, cn, tg, tz


def seg8_qkvg_f2_forward(
    h: torch.Tensor,
    w: torch.Tensor,
    positions: torch.Tensor | None,
    cos: torch.Tensor | None,
    sin: torch.Tensor | None,
    *,
    is_local: bool,
    q_heads: int,
    kv_heads: int,
    tail_split: bool = True,
    persistent: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """``(q [M, Hq, 128], k [M, Hk, 128], v [M, Hk, 128], gate [M, Hq * 128])``.

    ``h [M, K]`` BF16, ``w [2 (Hq + Hk) 128, K]`` BF16 with rows q | k | v | gate. Local layers
    take ``positions`` int64 [M] and the shared BF16 ``cos`` / ``sin`` tables [P, 64]; positions are
    bounds-checked on the device (no host sync, CUDA-graph capturable). ``tail_split`` and
    ``persistent`` are schedule switches for A/B measurements (bytes identical).
    """

    _require(h, w)
    if h.dim() != 2 or w.dim() != 2 or w.size(1) != h.size(1):
        raise RuntimeError(f"{contract.CONTRACT_VERSION}: h must be [M, K] and w [N, K]")
    contract.check_reduced_dim(h.size(1), contract.SEGMENTS)
    q_heads, kv_heads = int(q_heads), int(kv_heads)
    n = w.size(0)
    if q_heads < 1 or kv_heads < 1 or n != 2 * (q_heads + kv_heads) * HEAD_DIM:
        raise RuntimeError(
            f"seg8_qkvg_f2: weight rows must be q | k | v | gate = 2 * ({q_heads} + {kv_heads}) "
            f"* {HEAD_DIM}, got {n}"
        )
    if not h.is_contiguous():
        h = h.contiguous()
    if not w.is_contiguous():
        w = w.contiguous()
    if not is_local:
        positions = cos = sin = None
    if sm100_build():
        return sm100.qkvg_f2_forward(
            h, w, positions, cos, sin, is_local=is_local, q_heads=q_heads, kv_heads=kv_heads
        )
    per_cta, cn, tg, tz = schedule(h.size(0), n, bool(tail_split))
    max_ctas = -1 if persistent else 0  # -1: the kernel's automatic grid; 0: one cluster per item
    q, k, v, g = _C.seg8_qkvg_f2_sm90(
        h, w, positions, cos, sin, bool(is_local), q_heads, kv_heads, per_cta, cn, tg, tz, max_ctas
    )
    return q, k, v, g


__all__ = [
    "schedule",
    "select_cluster_n",
    "select_tail_split",
    "seg8_qkvg_f2_forward",
]
