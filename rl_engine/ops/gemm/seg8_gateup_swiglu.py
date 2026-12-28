# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Strict gate/up projection + F5 SwiGLU under GEMM contract ``seg8_fp32_sm90.v1`` (SM90 only).

Forward: the bytes of the strict composition ``gu = seg8(x, cat[Wg; Wu])`` (BF16, one rounding of
the FP32 canonical tree per column) -> F5 ``s = bf16(silu_f32(g) * u)``. The route is a static
function of the shapes (``M`` tokens, ``N`` = this rank's gate/up width); every route gives the
same bytes:

* Inference, decode (``M <= 64`` and ``per_cta < 8``: the seg8 schedule leaves ``z > 1`` subtree
  roots): the one-warpgroup seg8 instance writes the FP32 subtree roots and one kernel evaluates
  the tree top for gate and up, rounds both to BF16 and applies F5
  (``seg8_gateup_swiglu_partial_tree``).
* Inference, ``M >= 4096`` (``_FUSED_FWD_MIN_M``; schedule only): one fused launch on the packed
  weight read in place, whose CTA tile holds 64 gate rows and the matching 64 up rows (split-B,
  trimmed prologue) with F5 in the epilogue and ``s`` stored by TMA
  (``seg8_gateup_swiglu_forward``).
* Otherwise, and for every training forward: the trimmed seg8 GEMM (``seg8_gemm_trim``) for ``gu``,
  then the vectorized packed F5 (``_C.swiglu_packed_forward_vec``: 8 columns per thread, the
  per-element arithmetic and bytes of ``_C.swiglu_packed_forward``). Training saves ``gu``.

Backward, with explicit saved tensors (no autograd):

* ``dgu = [dg | du]`` = F5 backward into one packed ``[T, 2N]`` gradient
  (``_C.swiglu_packed_backward_dgu_vec``; bytes of ``cat(_C.swiglu_packed_backward)``).
* ``dX`` = one lane-grouped trimmed seg8 launch (``seg8_gemm_mn_lanes(trim=True)``) over ``dgu``
  (K-major, K = 2N) and ``w_gu [2N, K_in]`` read in place as an MN-major operand: lane 0 (K rows
  ``[0, N)``) is the gate reduction and lane 1 (``[N, 2N)``) the up reduction, each in the
  ``8 / tp`` canonical segments of this rank's shard and folded inside one CTA. TP1 returns
  ``bf16(root_gate + root_up)`` (FP32 lane sum in declared order, rounded once, by the 2-subtree
  combine kernel); a TP rank returns the pair of FP32 subtree roots (views of the
  ``[2, T, K_in]`` lane-root workspace) for the fixed-tree collective.
* ``dW = dgu^T @ x``: one stacked seg8 launch ``[2N, K_in]`` over tokens in 8 segments of
  ``T_pad / 8``, with ``dgu`` and ``x`` read in place as MN-major operands; ``dw_gate`` /
  ``dw_up`` are its row halves. Output rows are independent, so the bytes equal the two per-lane
  launches. Token tail rule (``DW_TOKEN_TAIL_RULE``): ``T_pad = round_up(T, 512)``
  (``token_tail_k_total``) and the token rows ``[T, T_pad)`` of both operands are TMA
  out-of-bounds zero fill, so dW at any ``T`` has the bytes of the same launch on ``dgu`` and
  ``x`` zero-padded to ``T_pad`` tokens; ``T`` a multiple of 512 is the unpadded launch itself.
  Schedule: with at most 64 k-tiles per work item (``T_pad <= 4096``,
  ``_PERSIST_DW_MAX_KTILES``) the capped persistent grid with the TMA-store epilogue
  (``seg8_gemm_mn(max_ctas=-1)``), whose store overlaps the next item's mainloop; above that the
  trimmed instances. dW is a batch sum: batch invariance does not apply to it; determinism and
  TP-shard equality do.

Every other launch is row-independent in the token dimension and accepts any ``T >= 1`` (TMA
zero-fills the rows past ``T`` of the last M-tile and the epilogues mask their stores): ``s``,
``gu``, ``dgu`` and ``dX`` rows of a length-``T`` call equal the same rows inside a longer call.

No operand is transposed in memory: the MN-major GEMM must give the bytes of the K-major GEMM on the
transposed copies. Every launch here is unclustered along M (``cluster_m = 1``; kernel loop i0
measured that faster than the auto 2 x 2 cluster on this group), and ``cluster_n`` stays
automatic. The trimmed instances cut the fixed cost per work item (relaxed cluster start, early
CTA-local TMA, 16 B stores); like the persistent and fused schedules they are schedule only: the
bytes must equal the default instances (``seg8_linear_forward`` / ``seg8_gemm_mn``).

The functions follow the gateup_swiglu kernel-loop protocol (``prepare_weights``, ``gateup_swiglu``,
``gateup_swiglu_train``, ``gateup_swiglu_backward``) and must run without autograd recording
(``torch.no_grad()`` / ``inference_mode()``).
"""

from __future__ import annotations

import torch

from rl_engine.contracts.operators import seg8_gemm as contract

# Every strict call runs a kernel with "seg8" in its name (the seg8 GEMMs, the fused gate/up GEMM and
# the SwiGLU tree combine).
STRICT_KERNEL_REGEX = r"seg8"
# Schedule only (bytes unchanged), static per shape. The inference forward at M >= 4096 tokens runs
# the fused split-B + SwiGLU-epilogue launch (kernel loop i2-v5: fwd.tp1.M8192 -11% vs GEMM -> F5);
# M = 2048 keeps the trimmed GEMM + vectorized F5 (i2-v1 / i2-v3).
_FUSED_FWD_MIN_M = 4096
# dW runs the persistent TMA-store grid when a work item has at most 64 k-tiles (T <= 4096 tokens;
# i2-v2: dW 2268 -> 1672 us at fwdbwd.tp1.M2048, fwdbwd.tp1.M8192 +1.7% overall), the trimmed
# instances otherwise.
_PERSIST_DW_MAX_KTILES = 64
# dW over T tokens: the 8 token segments cut T_pad = round_up(T, 8 * 64), rows [T, T_pad) are
# zero fill (bytes of the zero-padded call); T % 512 == 0 is the unpadded launch.
DW_TOKEN_TAIL_RULE = "dw.tokens.zero_pad_to_512.v1"


def _no_autograd(*tensors: torch.Tensor) -> None:
    if torch.is_grad_enabled() and any(t.requires_grad for t in tensors):
        raise NotImplementedError(
            f"{contract.CONTRACT_VERSION} gate/up + SwiGLU: autograd is not wired; call the "
            "forward/backward functions under torch.no_grad() / inference_mode()"
        )


def _ext():
    from rl_engine.backends.cuda.gemm import seg8gu_gemm as seg8_gemm
    from rl_engine.backends.extension import _C

    return seg8_gemm, _C


def _fused():
    from rl_engine.backends.cuda.gemm.seg8_gateup_swiglu import seg8_gateup_swiglu_forward

    return seg8_gateup_swiglu_forward


def prepare_weights(w_gate: torch.Tensor, w_up: torch.Tensor) -> dict:
    """Static layout of one layer's (or one rank shard's) gate/up weights ``[N, K]`` each.

    ``w_gu = cat[Wg; Wu]`` feeds the fused forward (read in place by the split-B tile); ``wg`` /
    ``wu`` are its contiguous row halves (views, no second copy), read in place by the backward.
    """

    if w_gate.shape != w_up.shape or w_gate.dim() != 2:
        raise ValueError("w_gate and w_up must both be [N, K]")
    n = w_gate.size(0)
    w_gu = torch.cat([w_gate, w_up], 0).contiguous()
    return {"w_gu": w_gu, "wg": w_gu[:n], "wu": w_gu[n:]}


def _x2d(x: torch.Tensor) -> torch.Tensor:
    x2d = x.reshape(-1, x.size(-1))
    return x2d if x2d.is_contiguous() else x2d.contiguous()


def _gate_up(x2d: torch.Tensor, wp: dict) -> torch.Tensor:
    seg8_gemm, _ = _ext()
    return seg8_gemm.seg8_gemm_trim(x2d, wp["w_gu"])


def _forward_route(m: int, n2: int) -> str:
    """Static route of the inference forward for ``M = m`` tokens and ``2N = n2`` (see module doc)."""

    from rl_engine.backends.cuda.gemm.seg8gu_gemm import select_per_cta
    from rl_engine.backends.extension import sm100_build

    n = n2 // 2
    if sm100_build():  # one fused launch at every M; its kernel picks the schedule
        return "fused" if n % (contract.TILE_N // 2) == 0 else "gemm_f5"
    if (
        m <= contract.ONE_WG_MAX_M
        and select_per_cta(m, n2, contract.SEGMENTS) < contract.SEGMENTS
        and n % 8 == 0
    ):
        return "partial_tree"
    if m >= _FUSED_FWD_MIN_M and n % (contract.TILE_N // 2) == 0:
        return "fused"
    return "gemm_f5"


def _dw_persistent(t_pad: int) -> bool:
    """dW schedule for ``T_pad`` (padded) tokens: the persistent TMA-store grid (True) or trimmed."""

    return t_pad // contract.TILE_K <= _PERSIST_DW_MAX_KTILES


def gateup_swiglu(x: torch.Tensor, wp: dict) -> torch.Tensor:
    """Inference forward ``s [..., N]`` (BF16). No host syncs: CUDA-graph capturable.

    The route depends on static shapes only (``_forward_route``); every route gives the same bytes.
    """

    _no_autograd(x, wp["w_gu"])
    seg8_gemm, C = _ext()
    x2d = _x2d(x)
    w_gu = wp["w_gu"]
    route = _forward_route(x2d.size(0), w_gu.size(0))
    if route == "partial_tree":
        from rl_engine.backends.cuda.gemm import seg8_gateup_swiglu as tail

        per_cta = seg8_gemm.select_per_cta(x2d.size(0), w_gu.size(0), contract.SEGMENTS)
        s = tail.seg8_gateup_swiglu_partial_tree(x2d, w_gu, per_cta=per_cta, cluster_m=1)
    elif route == "fused":
        s = _fused()(x2d, w_gu, train=False)
    else:
        s = C.swiglu_packed_forward_vec(_gate_up(x2d, wp))
    return s.reshape(*x.shape[:-1], s.size(-1))


def gateup_swiglu_train(x: torch.Tensor, wp: dict):
    """Training forward: ``(s, saved)`` with ``saved = gu [T, 2N]`` (the packed BF16 gate/up)."""

    _no_autograd(x, wp["w_gu"])
    _, C = _ext()
    gu = _gate_up(_x2d(x), wp)
    s = C.swiglu_packed_forward_vec(gu)
    return s.reshape(*x.shape[:-1], s.size(-1)), gu


def gateup_swiglu_backward(ds: torch.Tensor, x: torch.Tensor, wp: dict, saved, tp_world: int):
    """``(dx, (dw_gate, dw_up))`` of the strict gate/up + SwiGLU for upstream ``ds [T, N]``.

    ``tp_world == 1``: ``dx`` BF16 ``[T, K]``; ``tp_world > 1`` (column-parallel rank with the N
    shard): ``dx = (root_gate, root_up)``, FP32 ``[T, K]`` subtree roots of ``8 / tp`` segments.
    ``dw_gate`` / ``dw_up`` are BF16 ``[N, K]`` (row views of one stacked ``[2N, K]`` result).
    """

    _no_autograd(ds, x, wp["w_gu"])
    seg8_gemm, C = _ext()
    gu = saved
    x2d = _x2d(x)
    ds2d = ds.reshape(-1, ds.size(-1))
    if not ds2d.is_contiguous():
        ds2d = ds2d.contiguous()
    n = ds2d.size(1)
    # Packed gradient dgu [T, 2N] = [dg | du], laid out like gu.
    dgu = C.swiglu_packed_backward_dgu_vec(ds2d, gu)
    segs = contract.segments_for_tp(tp_world)
    # dX: one trimmed launch over K = 2N, lane 0 = dg @ Wg, lane 1 = du @ Wu (W read MN-major).
    lanes = seg8_gemm.seg8_gemm_mn_lanes
    if tp_world == 1:
        dx = lanes(dgu, wp["w_gu"], lanes=2, seg_per_lane=segs, combine=True, trim=True)
    else:
        roots = lanes(dgu, wp["w_gu"], lanes=2, seg_per_lane=segs, combine=False, trim=True)
        dx = (roots[0], roots[1])
    # dW: one stacked launch over tokens, dgu [T, 2N] read MN-major as A^T, x [T, K] as B; the
    # token segments cut T_pad = round_up(T, 512) with zero-filled rows [T, T_pad) (tail rule).
    t_pad = seg8_gemm.token_tail_k_total(x2d.size(0), contract.SEGMENTS)
    if _dw_persistent(t_pad):
        dw = seg8_gemm.seg8_gemm_mn(
            dgu, x2d, a_mn=True, segments=contract.SEGMENTS, cluster_m=1, max_ctas=-1,
            k_total=t_pad,
        )
    else:
        dw = seg8_gemm.seg8_gemm_trim(
            dgu, x2d, a_mn=True, b_mn=True, segments=contract.SEGMENTS, k_total=t_pad
        )
    return dx, (dw[:n], dw[n:])


def unpack_weight_grad(dw):
    """``(dw_gate, dw_up)`` from the backward's weight-gradient result."""

    return tuple(dw)


__all__ = [
    "DW_TOKEN_TAIL_RULE",
    "STRICT_KERNEL_REGEX",
    "gateup_swiglu",
    "gateup_swiglu_backward",
    "gateup_swiglu_train",
    "prepare_weights",
    "unpack_weight_grad",
]
