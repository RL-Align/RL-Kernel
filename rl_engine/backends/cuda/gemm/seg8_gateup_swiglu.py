# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""CUDA backends of the strict gate/up + F5 SwiGLU forward on ``seg8_fp32_sm90.v1`` (SM90; a
``KERNEL_ALIGN_SM100=1`` build runs ``seg8_gateup_swiglu_sm100`` for every shape, see ``seg8_sm100``).

Fused GEMM (``seg8_gateup_swiglu_forward``). Kernel: ``csrc/cuda/gemm/seg8_gemm_sm90.cu``
(``seg8_gateup_swiglu_sm90_kernel``: the seg8 mainloop with its trimmed prologue, a split-B W tile
and ``SwigluTmaEpilogue``; ``seg8_tree_combine_swiglu_kernel`` there when CTAs fold only part of
the segment tree). The weight is the standard packed ``w_gu = cat[Wg; Wu] [2 Ns, K]`` read in
place: CTA tile ``t`` loads gate rows ``64t..64t+63`` and up rows ``Ns+64t..Ns+64t+63`` as two
64-row TMA boxes, so one thread holds a gate column and its up column in the same row. Each column
is the same seg8 arithmetic as in ``seg8_linear_forward(x, Wg)`` / ``(x, Wu)`` (the column's tile
position never changes the bytes), the roots round to BF16 once and F5 (``_C.swiglu_forward``:
FP32 math, one BF16 rounding) runs in the epilogue, so ``s`` equals the unfused strict composition
bit for bit. Outputs go out by TMA stores from shared memory: inference writes ``s [M, Ns]`` only,
training also the packed ``gu [M, 2 Ns]`` that the backward reads.

Decode tail (``seg8_gateup_swiglu_partial_tree``). Kernel:
``csrc/cuda/gemm/seg8_gateup_swiglu_sm90.cu``. When the seg8 schedule leaves ``z > 1`` subtree
roots (``per_cta < 8``: one M-tile, i.e. decode), the seg8 GEMM (one-warpgroup instance for
M <= 64) writes them and one kernel folds the gate and up roots with the top of the canonical tree,
rounds both to BF16 and applies the strict F5. It replaces the pair
``seg8_tree_combine_kernel<z, BF16>`` -> ``swiglu_packed_forward`` with identical bytes and no
BF16 gate/up round trip through HBM.
"""

from __future__ import annotations

import torch

from rl_engine.backends.cuda.gemm import seg8_sm100 as sm100
from rl_engine.backends.cuda.gemm.seg8gu_gemm import (
    _require,
    select_per_cta,
    seg8_gemm_partials,
    seg8_sm90_available,
)
from rl_engine.backends.extension import _C, sm100_build
from rl_engine.contracts.operators import seg8_gemm as contract

# 64-row gate / up halves of the 128-wide CTA tile.
BLOCK = contract.TILE_N // 2


def seg8_gateup_swiglu_forward(
    x: torch.Tensor,
    w_gu: torch.Tensor,
    *,
    train: bool = False,
    schedule: int | str = "auto",
    cluster_n: int | None = None,
    max_ctas: int | None = None,
):
    """``s = F5(x @ Wg.T, x @ Wu.T)`` BF16 ``[..., Ns]`` for ``w_gu = cat[Wg; Wu] [2 Ns, K]``.

    ``train`` returns ``(s, gu)`` with the packed BF16 ``gu [M, 2 Ns]`` (the merged gate/up GEMM
    bytes) for the backward. One extension call, CUDA-graph capturable: no host synchronisation,
    the schedule depends only on the static shape. ``schedule`` (``"auto"`` or ``per_cta`` in
    (1, 2, 4, 8)), ``cluster_n`` (``None`` = kernel default, 1 or 2) and ``max_ctas`` (``None`` =
    kernel default, 0 = one cluster per work item, > 0 = persistent cap) never change a byte.
    """

    _require(x, w_gu)
    k = x.size(-1)
    if w_gu.dim() != 2 or w_gu.size(1) != k:
        raise RuntimeError(f"seg8_gateup_swiglu: w_gu must be [2 Ns, {k}]")
    n2 = w_gu.size(0)
    if n2 <= 0 or n2 % (2 * BLOCK):
        raise RuntimeError(f"seg8_gateup_swiglu: Ns = {n2 // 2} must be a positive multiple of {BLOCK}")
    if not w_gu.is_contiguous():
        raise RuntimeError("seg8_gateup_swiglu: w_gu must be contiguous (read in place, no copy)")
    contract.check_reduced_dim(k, contract.SEGMENTS)
    lead = x.shape[:-1]
    x2d = x.reshape(-1, k)
    if not x2d.is_contiguous():
        x2d = x2d.contiguous()
    if sm100_build():
        outs = sm100.gateup_swiglu_forward(x2d, w_gu, train=train, schedule=schedule)
        s = outs[0].reshape(*lead, n2 // 2)
        return (s, outs[1]) if train else s
    if isinstance(schedule, str):
        if schedule != "auto":
            raise ValueError(f"unknown {contract.CONTRACT_VERSION} schedule {schedule!r}")
        per_cta = select_per_cta(x2d.size(0), n2, contract.SEGMENTS)
    else:
        per_cta = int(schedule)
        if per_cta not in contract.SUBTREE_SIZES:
            raise ValueError(f"per_cta must be one of {contract.SUBTREE_SIZES}")
    if cluster_n is not None and cluster_n not in (1, 2):
        raise ValueError("cluster_n must be 1 or 2")
    if max_ctas is not None and max_ctas < 0:
        raise ValueError("max_ctas must be >= 0")
    with torch.cuda.device(x.device):
        outs = _C.seg8_gateup_swiglu_sm90(
            x2d, w_gu, per_cta, bool(train),
            cluster_n=int(cluster_n or 0), max_ctas=-1 if max_ctas is None else int(max_ctas),
        )
    s = outs[0].reshape(*lead, n2 // 2)
    if train:
        return s, outs[1]
    return s


def seg8_tree_combine_swiglu(part: torch.Tensor) -> torch.Tensor:
    """``s [M, H]`` (BF16) from the merged gate/up GEMM's FP32 subtree roots ``part [z, M, 2H]``.

    ``z`` in (2, 4, 8) and ``H % 8 == 0``. Bytes equal ``swiglu_packed_forward`` of the BF16 tree
    root that ``seg8_linear_forward`` returns for the same roots.
    """

    if not seg8_sm90_available():
        raise RuntimeError(
            f"{contract.CONTRACT_VERSION} requires rl_engine._C built with "
            "KERNEL_ALIGN_DET_GEMM_SM90=1; refusing any fallback"
        )
    with torch.cuda.device(part.device):
        return _C.seg8_tree_combine_swiglu_sm90(part)


def seg8_gateup_swiglu_partial_tree(
    x2d: torch.Tensor,
    w_gu: torch.Tensor,
    *,
    per_cta: int,
    cluster_n: int | None = None,
    cluster_m: int | None = None,
) -> torch.Tensor:
    """``s = F5(gate, up)`` of ``x2d [M, K] @ w_gu.T`` (``w_gu = cat[Wg; Wu]``) for a schedule with
    ``per_cta < 8``: the seg8 GEMM writes ``8 / per_cta`` FP32 subtree roots and
    :func:`seg8_tree_combine_swiglu` folds them. Two launches; no host synchronisation."""

    if per_cta >= contract.SEGMENTS:
        raise ValueError("the partial-tree path needs per_cta < 8 (z > 1 subtree roots)")
    part = seg8_gemm_partials(
        x2d, w_gu, per_cta=per_cta, segments=contract.SEGMENTS, cluster_n=cluster_n,
        cluster_m=cluster_m,
    )
    return seg8_tree_combine_swiglu(part)



__all__ = [
    "BLOCK",
    "seg8_gateup_swiglu_forward",
    "seg8_gateup_swiglu_partial_tree",
    "seg8_tree_combine_swiglu",
]
