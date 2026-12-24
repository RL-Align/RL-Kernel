# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""gen2 port of gen2/gateup-tail a82935e78 rl_engine/backends/cuda/gemm/seg8_gemm.py (the gate/up
entry points; namespace seg8gu in csrc/cuda/gemm/seg8_gateup_gemm_sm90.cu).

CUDA backend of GEMM contract ``seg8_fp32_sm90.v1`` (SM90 TMA + WGMMA).

Kernel: ``csrc/cuda/gemm/seg8_gemm_sm90.cu``. One tile configuration (128 x 128 x 64, two
consumer warpgroups) for every M; K is cut into fixed segments aligned to the canonical TP8
shards and the FP32 segment partials fold with the canonical tree.

The *schedule* chooses how many consecutive segments one CTA folds itself (``per_cta``) before the
tree-combine kernel folds the remaining subtree roots. It only decides where FP32 partials live
(registers / shared memory or a global workspace); every schedule evaluates the same tree, so the
choice may depend on the shape (it is a launch-occupancy decision for small M and narrow N) without
changing any output byte.
"""

from __future__ import annotations

import torch

from rl_engine.backends.extension import _C, _EXT_AVAILABLE
from rl_engine.contracts.operators import seg8_gemm as contract

# Fold segments in-CTA while the grid has at least this many CTAs (H100: 132 SMs).
_MIN_CTAS = 132
# seg8_gemm_mn launches with at least this many output rows (the backward's dX over T >= 2048
# tokens and dW over the N_out rows) run the capped persistent grid with the TMA-store epilogue
# (``max_ctas=-1``); smaller ones keep one cluster per work item (``max_ctas=0``). Schedule only.
_PERSIST_MN_MIN_M = 2048


def seg8_sm90_available() -> bool:
    marker = getattr(_C, "seg8_gemm_sm90_compiled", None)
    return bool(_EXT_AVAILABLE and callable(marker) and marker())


def _require(a: torch.Tensor, w: torch.Tensor) -> None:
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


def token_tail_k_total(t: int, segments: int = contract.SEGMENTS) -> int:
    """Padded token range of a reduction over ``t`` tokens (the backward's dW): ``t`` rounded up
    to ``segments`` whole 64-wide k-tiles (8 x 64 = 512 at TP-independent dW).

    Tail rule: the ``segments`` canonical segments cut ``k_total`` instead of ``t``, and the token
    rows ``[t, k_total)`` of both MN-major operands are TMA out-of-bounds zero fill. Every byte then
    equals the same call on copies of the operands zero-padded to ``k_total`` rows; for ``t`` a
    multiple of ``segments * 64`` it is ``t`` and the call is the unpadded one (same launch).
    """

    unit = segments * contract.SEGMENT_MULTIPLE
    if t <= 0:
        raise ValueError(f"{contract.CONTRACT_VERSION}: token count must be positive, got {t}")
    return -(-t // unit) * unit


def _check_k_total(k: int, k_total: int | None, segments: int, a_mn: bool, b_mn: bool) -> int:
    """``k_total`` kwarg of the MN-major entries: 0 (no tail) or ``token_tail_k_total(k)``."""

    if k_total is None or k_total == k:
        contract.check_reduced_dim(k, segments)
        return 0
    if not (a_mn and b_mn):
        raise ValueError(
            f"{contract.CONTRACT_VERSION}: k_total (zero-filled token tail) is for mode "
            "(a_mn, b_mn) = (True, True) only"
        )
    if k_total != token_tail_k_total(k, segments):
        raise ValueError(
            f"{contract.CONTRACT_VERSION}: k_total = {k_total} must be K = {k} rounded up to a "
            f"multiple of {segments * contract.SEGMENT_MULTIPLE}"
        )
    contract.check_reduced_dim(k_total, segments)
    return int(k_total)


def seg8_linear_forward(
    a: torch.Tensor,
    w: torch.Tensor,
    *,
    segments: int = contract.SEGMENTS,
    out_fp32: bool = False,
    schedule: int | str = "auto",
    cluster_n: int | None = None,
    max_ctas: int | None = None,
    cluster_m: int | None = None,
) -> torch.Tensor:
    """The plain seg8 GEMM of this tree (gen2/seg8, ``seg8_gemm.seg8_linear_forward``).

    gen2 port: the gate/up kernels live in their own translation unit (namespace ``seg8gu``);
    the plain ``seg8_gemm_sm90`` entry point is gen2/seg8's. ``cluster_m`` is a schedule knob
    of the 0098f8ef instance and is ignored (no effect on bytes by contract).
    """
    from rl_engine.backends.cuda.gemm.seg8_gemm import seg8_linear_forward as _plain

    del cluster_m
    return _plain(
        a, w, segments=segments, out_fp32=out_fp32, schedule=schedule, cluster_n=cluster_n,
        max_ctas=max_ctas,
    )


def seg8_gemm_partials(
    a: torch.Tensor,
    w: torch.Tensor,
    *,
    per_cta: int,
    segments: int = contract.SEGMENTS,
    cluster_n: int | None = None,
    cluster_m: int | None = None,
    max_ctas: int | None = None,
) -> torch.Tensor:
    """The ``segments / per_cta`` FP32 subtree roots ``[z, M, N]`` of ``a @ w.T``, unfolded.

    Root ``zz`` folds segments ``[zz * per_cta, (zz + 1) * per_cta)`` with the canonical subtree,
    exactly as the kernel stores them for its tree-combine kernel. A fused consumer evaluates the
    remaining top levels of the same tree (e.g. the gate/up + SwiGLU decode tail). ``a [M, K]``
    and ``w [N, K]`` contiguous; the cluster / grid knobs are schedule only, as in
    :func:`seg8_linear_forward`.
    """

    _require(a, w)
    if a.dim() != 2 or w.dim() != 2 or w.size(1) != a.size(1):
        raise RuntimeError(f"{contract.CONTRACT_VERSION}: a [M, K] and w [N, K] expected")
    contract.check_reduced_dim(a.size(1), segments)
    if per_cta not in contract.SUBTREE_SIZES or per_cta > segments:
        raise ValueError(f"per_cta must be one of {contract.SUBTREE_SIZES} and <= {segments}")
    if not a.is_contiguous() or not w.is_contiguous():
        raise RuntimeError(f"{contract.CONTRACT_VERSION}: contiguous operands expected")
    for name, v in (("cluster_n", cluster_n), ("cluster_m", cluster_m)):
        if v is not None and v not in (1, 2):
            raise ValueError(f"{name} must be 1 or 2")
    if max_ctas is not None and max_ctas < 0:
        raise ValueError("max_ctas must be >= 0")
    with torch.cuda.device(a.device):
        return _C.seg8_gemm_sm90_partials(
            a, w, segments, int(per_cta), cluster_n=int(cluster_n or 0),
            max_ctas=int(max_ctas or 0), cluster_m=int(cluster_m or 0),
        )


def seg8_gemm_mn(
    a: torch.Tensor,
    w: torch.Tensor,
    *,
    a_mn: bool,
    b_mn: bool = True,
    segments: int = contract.SEGMENTS,
    out_fp32: bool = False,
    schedule: int | str = "auto",
    cluster_n: int | None = None,
    cluster_m: int | None = None,
    max_ctas: int | None = None,
    k_total: int | None = None,
) -> torch.Tensor:
    """``op(a) @ op(w).T`` under ``seg8_fp32_sm90.v1`` with MN-major operands read in place.

    For the backward GEMMs, which reduce over a dimension that is not the operands' contiguous one:

    * ``a_mn=False``: ``a`` is ``[M, K]`` (K-major, as in the forward); ``a_mn=True``: ``a`` is
      stored ``[K, M]`` and read transposed (MN-major).
    * ``b_mn=True``: ``w`` is stored ``[K, N]`` and read transposed (MN-major). Only MN-major B is
      provided; use :func:`seg8_linear_forward` for K-major ``w [N, K]``.

    Returns ``[M, N]``. ``segments`` cuts K as in :func:`seg8_linear_forward` (dX of a
    column-parallel layer: ``8 / tp`` segments over the rank's N shard; dW: 8 segments over
    tokens). The bytes must equal :func:`seg8_linear_forward` on the transposed contiguous copies.
    The schedule (``per_cta`` from :func:`select_per_cta`, clusters, ``max_ctas``) never changes
    them.

    ``max_ctas``: ``None`` = ``-1`` for ``M >= 2048`` output rows, else ``0``; ``0`` = one cluster
    per work item (register epilogue); ``-1`` = a static persistent grid of at most 32 work items
    per CTA with the TMA-store epilogue (single-subtree launches on 1 x 2 clusters); ``> 0`` = a
    persistent grid of at most ``max_ctas`` CTAs.

    ``k_total`` (mode ``(True, True)`` only, the dW over ``K`` tokens): ``None`` / ``K`` = no
    tail; else ``token_tail_k_total(K, segments)``: the segments cut the zero-filled padded token
    range (see :func:`token_tail_k_total`), so K need not be a multiple of ``segments * 64``.
    """

    _require(a, w)
    if not b_mn:
        raise ValueError("seg8_gemm_mn reads w MN-major; use seg8_linear_forward for w [N, K]")
    if a.dim() != 2 or w.dim() != 2:
        raise RuntimeError(f"{contract.CONTRACT_VERSION}: seg8_gemm_mn takes 2-D operands")
    k = a.size(0) if a_mn else a.size(1)
    m = a.size(1) if a_mn else a.size(0)
    if w.size(0) != k:
        raise RuntimeError(f"{contract.CONTRACT_VERSION}: w must be stored [{k}, N]")
    kt = _check_k_total(k, k_total, segments, a_mn, True)
    if not a.is_contiguous() or not w.is_contiguous():
        raise RuntimeError(
            f"{contract.CONTRACT_VERSION}: seg8_gemm_mn reads operands in their stored layout; "
            "pass contiguous tensors (no transposing copy is made)"
        )
    n = w.size(1)
    if isinstance(schedule, str):
        if schedule != "auto":
            raise ValueError(f"unknown {contract.CONTRACT_VERSION} schedule {schedule!r}")
        per_cta = select_per_cta(m, n, segments)
    else:
        per_cta = int(schedule)
        if per_cta not in contract.SUBTREE_SIZES or per_cta > segments:
            raise ValueError(f"per_cta must be one of {contract.SUBTREE_SIZES} and <= {segments}")
    for name, v in (("cluster_n", cluster_n), ("cluster_m", cluster_m)):
        if v is not None and v not in (1, 2):
            raise ValueError(f"{name} must be 1 or 2")
    if max_ctas is None:
        max_ctas = -1 if m >= _PERSIST_MN_MIN_M else 0
    elif max_ctas < -1:
        raise ValueError("max_ctas must be -1 (auto persistent), 0 or a positive cap")
    with torch.cuda.device(a.device):
        launch = {"k_total": kt} if kt else {}
        return _C.seg8_gemm_sm90_mn(
            a, w, bool(a_mn), True, segments, per_cta, out_fp32,
            cluster_n=int(cluster_n or 0), cluster_m=int(cluster_m or 0), max_ctas=int(max_ctas),
            **launch,
        )


def seg8_gemm_trim(
    a: torch.Tensor,
    w: torch.Tensor,
    *,
    a_mn: bool = False,
    b_mn: bool = False,
    segments: int = contract.SEGMENTS,
    out_fp32: bool = False,
    schedule: int | str = "auto",
    cluster_n: int | None = None,
    k_total: int | None = None,
) -> torch.Tensor:
    """The trimmed fixed-cost kernel instances; bytes equal to the default ones.

    Modes:

    * ``(a_mn, b_mn) = (False, False)``: :func:`seg8_linear_forward` on 2-D ``a [M, K]`` and
      ``w [N, K]``.
    * ``(False, True)`` and ``(True, True)``: :func:`seg8_gemm_mn`, with ``w`` stored ``[K, N]``.

    The instruction, k order, canonical tree and rounding are the same. Only the per-work-item
    fixed cost differs:

    * relaxed cluster start arrive;
    * CTA-local TMA of the first stages before the start barrier;
    * 16 B stores;
    * no producer tail when unclustered.

    Every output byte must equal the default instances. The bit gates compare them.
    ``cluster_m`` is fixed to 1. ``cluster_n`` (``None`` = kernel default, 1 or 2) and
    ``schedule`` work as in :func:`seg8_linear_forward`. Neither changes the result.
    ``k_total``: the token-tail rule of :func:`seg8_gemm_mn` (mode ``(True, True)`` only).
    """

    _require(a, w)
    if a_mn and not b_mn:
        raise ValueError("seg8_gemm_trim: an MN-major A needs an MN-major w (mode (True, True))")
    if a.dim() != 2 or w.dim() != 2:
        raise RuntimeError(f"{contract.CONTRACT_VERSION}: seg8_gemm_trim takes 2-D operands")
    k = a.size(0) if a_mn else a.size(1)
    m = a.size(1) if a_mn else a.size(0)
    if (w.size(0) if b_mn else w.size(1)) != k:
        shape = f"[{k}, N]" if b_mn else f"[N, {k}]"
        raise RuntimeError(f"{contract.CONTRACT_VERSION}: w must be stored {shape}")
    kt = _check_k_total(k, k_total, segments, a_mn, b_mn)
    if not a.is_contiguous() or not w.is_contiguous():
        raise RuntimeError(
            f"{contract.CONTRACT_VERSION}: seg8_gemm_trim reads operands in their stored layout; "
            "pass contiguous tensors (no copy is made)"
        )
    n = w.size(1) if b_mn else w.size(0)
    if isinstance(schedule, str):
        if schedule != "auto":
            raise ValueError(f"unknown {contract.CONTRACT_VERSION} schedule {schedule!r}")
        per_cta = select_per_cta(m, n, segments)
    else:
        per_cta = int(schedule)
        if per_cta not in contract.SUBTREE_SIZES or per_cta > segments:
            raise ValueError(f"per_cta must be one of {contract.SUBTREE_SIZES} and <= {segments}")
    if cluster_n is not None and cluster_n not in (1, 2):
        raise ValueError("cluster_n must be 1 or 2")
    with torch.cuda.device(a.device):
        launch = {"k_total": kt} if kt else {}
        return _C.seg8_gemm_sm90_trim(
            a, w, bool(a_mn), bool(b_mn), segments, per_cta, out_fp32,
            cluster_n=int(cluster_n or 0), **launch,
        )


def seg8_gemm_mn_lanes(
    a: torch.Tensor,
    w: torch.Tensor,
    *,
    lanes: int,
    seg_per_lane: int,
    combine: bool,
    a_mn: bool = False,
    cluster_n: int | None = None,
    cluster_m: int | None = None,
    trim: bool = False,
) -> torch.Tensor:
    """``lanes`` independent :func:`seg8_gemm_mn` reductions side by side along K, in one launch.

    Lane ``l`` is the K block ``[l K / lanes, (l + 1) K / lanes)`` of the stored operands (``a``
    as in :func:`seg8_gemm_mn`, ``w`` stored ``[K, N]`` read MN-major), cut into ``seg_per_lane``
    contract segments; each CTA folds a whole lane subtree (``per_cta = seg_per_lane``, subtree
    index = lane). Lane ``l``'s FP32 root has the bytes of
    ``seg8_gemm_mn(a_lane, w_lane, segments=seg_per_lane, out_fp32=True)``.

    ``combine=False`` returns the FP32 lane roots ``[lanes, M, N]``; ``combine=True`` (2 lanes)
    returns ``bf16(root_0 + root_1)`` (FP32 lane sum in declared order, rounded once). The gate/up
    dX reads ``d_gate_up [T, 2N]`` and ``w_gate_up [2N, H]`` this way: lane 0 = gate, 1 = up.
    The cluster kwargs and ``trim`` (the :func:`seg8_gemm_trim` instances; ``cluster_m`` must
    then be ``None`` or 1) are schedule only.
    """

    _require(a, w)
    if a.dim() != 2 or w.dim() != 2:
        raise RuntimeError(f"{contract.CONTRACT_VERSION}: seg8_gemm_mn_lanes takes 2-D operands")
    if not 1 <= lanes <= 8:
        raise ValueError("lanes must be in [1, 8]")
    if combine and lanes != 2:
        raise ValueError("combine sums exactly 2 lanes")
    k = a.size(0) if a_mn else a.size(1)
    if w.size(0) != k:
        raise RuntimeError(f"{contract.CONTRACT_VERSION}: w must be stored [{k}, N]")
    if k % lanes:
        raise ValueError(f"{contract.CONTRACT_VERSION}: K = {k} does not split into {lanes} lanes")
    contract.check_reduced_dim(k // lanes, seg_per_lane)
    if not a.is_contiguous() or not w.is_contiguous():
        raise RuntimeError(
            f"{contract.CONTRACT_VERSION}: seg8_gemm_mn_lanes reads operands in their stored "
            "layout; pass contiguous tensors (no transposing copy is made)"
        )
    for name, v in (("cluster_n", cluster_n), ("cluster_m", cluster_m)):
        if v is not None and v not in (1, 2):
            raise ValueError(f"{name} must be 1 or 2")
    if trim and cluster_m not in (None, 1):
        raise ValueError("the trimmed instances run cluster_m = 1 only")
    with torch.cuda.device(a.device):
        return _C.seg8_gemm_sm90_mn_lanes(
            a, w, bool(a_mn), True, int(lanes), int(seg_per_lane), bool(combine),
            cluster_n=int(cluster_n or 0), cluster_m=int(cluster_m or 0), trim=bool(trim),
        )


__all__ = [
    "seg8_gemm_mn",
    "seg8_gemm_trim",
    "seg8_gemm_mn_lanes",
    "seg8_gemm_partials",
    "seg8_linear_forward",
    "seg8_sm90_available",
    "select_per_cta",
    "token_tail_k_total",
]
