# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""CUDA backend of GEMM contract ``seg8_fp32_sm90.v1`` (SM90 TMA + WGMMA); a
``KERNEL_ALIGN_SM100=1`` build runs ``seg8_fp32_sm100.v1`` instead (``seg8_sm100``).

Kernel: ``csrc/cuda/gemm/seg8_gemm_sm90.cu``. One tile configuration (128 x 128 x 64, two
consumer warpgroups) for every M; K is cut into fixed segments aligned to the canonical TP8
shards and the FP32 segment partials fold with the canonical tree.

The *schedule* chooses how many consecutive segments one CTA folds itself (``per_cta``) before the
remaining subtree roots are folded with the top of the tree: inside the GEMM by the CTA that takes
the last 32-bit arrival ticket of the output tile (decode M <= ``TICKET_FOLD_MAX_M``, or two
subtrees on at most one wave of CTAs), or by ``seg8_tree_combine_kernel`` (other launches,
``fused_fold=False``, or when the stream has no ticket slot / the launch has too many tiles). It
only decides where FP32 partials live (registers / shared memory or a global workspace) and which
CTA or kernel folds them; every schedule evaluates the same tree, so the choice may depend on the
shape (it is a launch-occupancy decision for small M and narrow N) without changing any output byte.
"""

from __future__ import annotations

import torch

from rl_engine.backends.cuda.gemm import seg8_sm100 as sm100
from rl_engine.backends.extension import _C, _EXT_AVAILABLE, sm100_build
from rl_engine.contracts.operators import seg8_gemm as contract

# Fold segments in-CTA while the grid has at least this many CTAs (H100: 132 SMs).
_MIN_CTAS = 132


def seg8_sm90_available() -> bool:
    marker = getattr(_C, "seg8_gemm_sm90_compiled", None)
    return bool(_EXT_AVAILABLE and callable(marker) and marker())


def _require(a: torch.Tensor, w: torch.Tensor) -> None:
    if sm100_build():
        return  # the SM100 launches check their operands and refuse any other device
    if not seg8_sm90_available():
        raise RuntimeError(
            f"{contract.CONTRACT_VERSION} requires rl_engine._C built with "
            "KERNEL_ALIGN_DET_GEMM_SM90=1; refusing any fallback"
        )
    if not (a.is_cuda and w.is_cuda) or a.device != w.device:
        raise RuntimeError(f"{contract.CONTRACT_VERSION}: inputs must share one CUDA device")
    if torch.cuda.get_device_capability(a.device)[0] != 9:
        raise RuntimeError(f"{contract.CONTRACT_VERSION} is scoped to SM90 (H100)")
    if a.dtype != torch.bfloat16 or w.dtype != torch.bfloat16:
        raise RuntimeError(f"{contract.CONTRACT_VERSION}: BF16 inputs only")


def select_per_cta(m: int, n: int, segments: int) -> int:
    """Schedule: segments folded inside one CTA (bytes never depend on it).

    Picks the subtree size minimising waves x (segments per CTA + one segment of fixed cost),
    ties to the larger subtree (fewer FP32 partials). With one M-tile (decode, W streaming) an
    8-segment subtree counts 1.4x: its pipeline has 5 stages instead of 7 next to the fold buffer.
    """

    m_tiles = -(-m // contract.TILE_M)
    tiles = m_tiles * -(-n // contract.TILE_N)
    best, best_cost = segments, None
    per_cta = segments
    while per_cta >= 1:
        items = tiles * (segments // per_cta)
        work = per_cta * (1.4 if (m_tiles == 1 and per_cta == 8) else 1.0)
        cost = -(-items // _MIN_CTAS) * (work + 1.0)
        if best_cost is None or cost < best_cost:
            best, best_cost = per_cta, cost
        per_cta //= 2
    return best


def seg8_linear_forward(
    a: torch.Tensor,
    w: torch.Tensor,
    *,
    segments: int = contract.SEGMENTS,
    out_fp32: bool = False,
    schedule: int | str = "auto",
    cluster_n: int | None = None,
    max_ctas: int | None = None,
    fused_fold: bool | None = None,
) -> torch.Tensor:
    """``a @ w.T`` under ``seg8_fp32_sm90.v1`` for ``a [..., K]`` and ``w [N, K]``.

    ``segments`` is the number of canonical segments the reduced dimension of this call holds:
    8 at TP1, ``8 / tp`` on a row-parallel TP rank (then ``out_fp32=True`` returns the rank's FP32
    subtree root for the fixed-tree collective). ``schedule`` is ``"auto"`` or an explicit
    ``per_cta`` in (1, 2, 4, 8); ``cluster_n`` (``None`` = kernel default, 1 or 2) is the number
    of N-adjacent CTAs that share the A tile by TMA multicast; ``max_ctas`` (``None`` = kernel
    default: a persistent grid of one CTA per SM for 2-CTA-cluster launches of at most
    ``PERSISTENT_MAX_KTILES`` k-tiles per work item with more CTAs than SMs and at most
    ``PERSISTENT_MAX_ROUNDS`` work items per CTA, else one CTA per work item; 0 = one CTA per work
    item) caps a persistent grid; ``fused_fold`` (``None`` = kernel default True) folds several
    subtree roots inside the GEMM (ticket fold) where the kernel's rule picks it (M <=
    ``TICKET_FOLD_MAX_M``, or two subtrees on at most one wave of CTAs), ``False`` always uses the
    tree-combine kernel. None of them changes the result.
    """

    _require(a, w)
    k = a.size(-1)
    if w.dim() != 2 or w.size(1) != k:
        raise RuntimeError(f"{contract.CONTRACT_VERSION}: weight must be [N, {k}]")
    contract.check_reduced_dim(k, segments)
    lead = a.shape[:-1]
    a2d = a.reshape(-1, k)
    if not a2d.is_contiguous():
        a2d = a2d.contiguous()
    if not w.is_contiguous():
        w = w.contiguous()
    m, n = a2d.size(0), w.size(0)
    if sm100_build():
        out = sm100.gemm(a2d, w, segments=segments, out_fp32=out_fp32, schedule=schedule)
        return out.reshape(*lead, n)
    if isinstance(schedule, str):
        if schedule != "auto":
            raise ValueError(f"unknown {contract.CONTRACT_VERSION} schedule {schedule!r}")
        per_cta = select_per_cta(m, n, segments)
    else:
        per_cta = int(schedule)
        if per_cta not in contract.SUBTREE_SIZES or per_cta > segments:
            raise ValueError(f"per_cta must be one of {contract.SUBTREE_SIZES} and <= {segments}")
    with torch.cuda.device(a.device):
        launch = {}
        if cluster_n is not None:
            if cluster_n not in (1, 2):
                raise ValueError("cluster_n must be 1 or 2")
            launch["cluster_n"] = int(cluster_n)
        if max_ctas is not None:
            if max_ctas < 0:
                raise ValueError("max_ctas must be >= 0")
            launch["max_ctas"] = int(max_ctas)
        if fused_fold is not None:
            launch["fused_fold"] = bool(fused_fold)
        out = _C.seg8_gemm_sm90(a2d, w, segments, per_cta, out_fp32, **launch)
    return out.reshape(*lead, n)


__all__ = ["seg8_linear_forward", "seg8_sm90_available", "select_per_cta"]
