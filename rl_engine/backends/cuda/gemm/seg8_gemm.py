# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""CUDA backend of GEMM contract ``seg8_fp32_sm90.v1`` (SM90 TMA + WGMMA).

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
    """Schedule: segments folded inside one CTA (largest subtree that still fills the GPU)."""

    tiles = -(-m // contract.TILE_M) * -(-n // contract.TILE_N)
    per_cta = segments
    while per_cta > 1 and tiles * (segments // per_cta) < _MIN_CTAS:
        per_cta //= 2
    return per_cta


def seg8_linear_forward(
    a: torch.Tensor,
    w: torch.Tensor,
    *,
    segments: int = contract.SEGMENTS,
    out_fp32: bool = False,
    schedule: int | str = "auto",
) -> torch.Tensor:
    """``a @ w.T`` under ``seg8_fp32_sm90.v1`` for ``a [..., K]`` and ``w [N, K]``.

    ``segments`` is the number of canonical segments the reduced dimension of this call holds:
    8 at TP1, ``8 / tp`` on a row-parallel TP rank (then ``out_fp32=True`` returns the rank's FP32
    subtree root for the fixed-tree collective). ``schedule`` is ``"auto"`` or an explicit
    ``per_cta`` in (1, 2, 4, 8); it never changes the result.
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
    if isinstance(schedule, str):
        if schedule != "auto":
            raise ValueError(f"unknown {contract.CONTRACT_VERSION} schedule {schedule!r}")
        per_cta = select_per_cta(m, n, segments)
    else:
        per_cta = int(schedule)
        if per_cta not in contract.SUBTREE_SIZES or per_cta > segments:
            raise ValueError(f"per_cta must be one of {contract.SUBTREE_SIZES} and <= {segments}")
    with torch.cuda.device(a.device):
        out = _C.seg8_gemm_sm90(a2d, w, segments, per_cta, out_fp32)
    return out.reshape(*lead, n)


__all__ = ["seg8_linear_forward", "seg8_sm90_available", "select_per_cta"]
