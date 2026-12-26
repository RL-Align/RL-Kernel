# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""CUDA backend of contract ``seg8_lora_fp32_sm90.v1`` (unmerged LoRA, fold-point design).

Kernels: ``seg8_gemm_sm90_foldpoint`` (``csrc/cuda/gemm/seg8_lora_base_sm90.cu``: the seg8 GEMM writing
FP32 subtree planes, optionally carrying the small LoRA operand as one extra N-tile) and
``seg8_lora_fold_kernel`` (``csrc/cuda/gemm/seg8_lora_fold_sm90.cu``: folds the planes, rounds the
small operand, runs the padded-rank LoRA k-tile and rounds y / dX once).

Launches per call:

* forward: base GEMM (+ u tile when it adds no wave, else a separate seg8 shrink launch) -> fold;
  2 launches when u rides, 3 otherwise. Row-parallel TP ranks: the planes are the rank's FP32
  payload ``[M, N + U]`` (base root | u root) for the fixed-tree collective; the fold kernel is the
  post-collective step (here applied to the rank's own subtree as the stand-in).
* dX: ``g @ W`` over the canonical segments of N with ``Bbd^T`` as the extra tile (v root) -> fold
  (``dX = bf16(root + R(pad64(v), pad64(A^T), 1))``, writes v for dA).
* dA, dB: token reductions with ``seg8_linear_forward`` (8 segments of M / 8).

Which launch carries u and how many segments one CTA folds are schedule decisions: the bytes are
those of the contract for every choice (gated bitwise).

A ``KERNEL_ALIGN_SM100=1`` build runs contract ``seg8_lora_fp32_sm100.v1`` behind the same four entry
points (``lora_prep``, ``lora_forward``, ``lora_dx``, ``lora_grads``; see ``seg8_sm100``). ``p`` is
the ``LoraPrep`` that ``lora_prep`` of the same build returned.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from rl_engine.backends.cuda.gemm import seg8_gemm as base
from rl_engine.backends.cuda.gemm import seg8_sm100 as sm100
from rl_engine.backends.extension import _C, sm100_build
from rl_engine.contracts.operators import seg8_gemm as seg8_contract
from rl_engine.contracts.operators import seg8_lora as contract

_SMS = 132  # H100 SXM: CTAs of one wave of the base launch (one 384-thread CTA per SM)


def _cdiv(a: int, b: int) -> int:
    return -(-a // b)


def pad64(t: torch.Tensor) -> torch.Tensor:
    """``t`` zero-padded along its last dim to a multiple of 64 (contiguous)."""

    k = t.size(-1)
    kp = _cdiv(k, contract.LORA_K_TILE) * contract.LORA_K_TILE
    return t.contiguous() if kp == k else F.pad(t, (0, kp - k)).contiguous()


def _pad64_t(t: torch.Tensor, cols: int | None = None) -> torch.Tensor:
    """``pad64(t.t().contiguous())`` (or ``t.T`` zero-padded to ``cols`` columns) in one zero-fill and
    one transposing copy: the same bytes as transposing, then padding."""

    rows = t.size(0)
    kp = _cdiv(rows, contract.LORA_K_TILE) * contract.LORA_K_TILE if cols is None else cols
    if kp == rows:
        return t.t().contiguous()
    out = t.new_zeros(t.size(1), kp)
    out[:, :rows].copy_(t.t())
    return out


def _map(t: torch.Tensor) -> torch.Tensor:
    return _C.seg8_tmap_sw128_sm90(t, seg8_contract.TILE_N)


def base_ctas(m: int, n: int, segments: int, per_cta: int, extra_tile: bool) -> int:
    """CTAs of one seg8 launch (CM = 1, auto CN), padding CTAs of an odd cluster count included."""

    m_tiles = _cdiv(m, seg8_contract.TILE_M)
    n_tiles = _cdiv(n, seg8_contract.TILE_N) + (1 if extra_tile else 0)
    cn = 2 if (m_tiles >= 2 and n_tiles >= 2) else 1
    return m_tiles * _cdiv(n_tiles, cn) * cn * (segments // per_cta)


def ride_fits(m: int, n: int, segments: int, per_cta: int) -> bool:
    """Schedule: the small operand rides the base launch only if that adds no wave."""

    plain = base_ctas(m, n, segments, per_cta, False)
    return base_ctas(m, n, segments, per_cta, True) <= _cdiv(plain, _SMS) * _SMS


class LoraPrep:
    """Weight-derived operands and their cached TMA maps (W frozen; A, B per weight update)."""

    def __init__(self, w, a, b, slices, backward, forward=True):
        n, k = w.shape
        u = a.size(0)
        if slices < 1 or u % slices or n % slices:
            raise ValueError(f"{contract.CONTRACT_VERSION}: slices must divide N and A rows")
        r, ns = u // slices, n // slices
        if b.shape != (n, r) or a.size(1) != k:
            raise ValueError(f"{contract.CONTRACT_VERSION}: A [slices*r, K], B [N, r] expected")
        if u > contract.MAX_SMALL_OPERAND or r not in (32, 64):
            raise ValueError(f"{contract.CONTRACT_VERSION}: rank 32 or 64, slices * rank <= 64")
        if slices > 1 and ns % seg8_contract.TILE_N:
            raise ValueError(f"{contract.CONTRACT_VERSION}: slice width {ns} must be a multiple of 128")
        for t in (w, a, b):
            if t.dtype != torch.bfloat16 or not t.is_cuda:
                raise ValueError(f"{contract.CONTRACT_VERSION}: BF16 CUDA weights only")
        self.n, self.k, self.u, self.r, self.ns, self.slices = n, k, u, r, ns, slices
        self.forward = forward
        if forward:
            self.w = w.contiguous()
            self.a = a.contiguous()
            self.bpad = pad64(b)  # [N, 64]: pad64(B_i) of every slice, stacked
            self.w_map, self.a_map, self.bpad_map = _map(self.w), _map(self.a), _map(self.bpad)
        else:  # backward-only prep (autograd backward): the dX / dA / dB operands only
            if not backward:
                raise ValueError(f"{contract.CONTRACT_VERSION}: a prep needs forward or backward operands")
            self.w = self.a = self.bpad = self.w_map = self.a_map = self.bpad_map = None
        self.backward = backward
        if backward:
            self.wt = w.t().contiguous()  # [K, N]
            if slices == 1:  # the one diagonal block is all of Bbd^T
                bbd_t = b.t().contiguous()
            else:
                bbd_t = torch.zeros(u, n, dtype=b.dtype, device=b.device)
                for i in range(slices):
                    bbd_t[i * r:(i + 1) * r, i * ns:(i + 1) * ns] = b[i * ns:(i + 1) * ns].t()
            self.bbd_t = bbd_t  # [U, N] block-diagonal Bbd^T
            self.at_pad = _pad64_t(a)  # [K, 64] = pad64(A^T)
            self.wt_map, self.bbd_map, self.at_map = _map(self.wt), _map(self.bbd_t), _map(self.at_pad)


def lora_prep(w, a, b, slices, *, backward=False, forward=True):
    """``forward=False`` (with ``backward=True``) skips the forward-only operands and maps."""
    if sm100_build():
        return sm100.LoraPrep(w, a, b, slices, backward, forward)
    base._require(a, w)
    return LoraPrep(w, a, b, slices, backward, forward)


def foldpoint_planes(act, w, w_map, xw, xw_map, segments, *, ride="auto"):
    """FP32 subtree planes of ``act @ w.T`` and ``act @ xw.T``: ``(planes, up, u_col0)``."""

    m, n = act.size(0), w.size(0)
    per_cta = base.select_per_cta(m, n, segments)
    if ride == "auto":
        ride = ride_fits(m, n, segments, per_cta)
    if ride:
        planes = _C.seg8_gemm_sm90_foldpoint(act, w, w_map, xw, xw_map, segments, per_cta, 0)
        return planes, planes, n
    planes = _C.seg8_gemm_sm90_foldpoint(act, w, w_map, None, None, segments, per_cta, 0)
    per_u = base.select_per_cta(m, xw.size(0), segments)
    up = _C.seg8_gemm_sm90_foldpoint(act, xw, xw_map, None, None, segments, per_u, 0)
    return planes, up, 0


def lora_forward(x, s, p, *, segments, write_u=False, ride="auto"):
    """``y`` (and the rounded ``u`` when ``write_u``) of ``x [M, K]``."""

    if sm100_build():
        return sm100.lora_forward(x, s, p, segments=segments, write_u=write_u)
    seg8_contract.check_reduced_dim(p.k, segments)
    if not p.forward:
        raise ValueError(f"{contract.CONTRACT_VERSION}: this prep holds backward operands only")
    planes, up, c0 = foldpoint_planes(x, p.w, p.w_map, p.a, p.a_map, segments, ride=ride)
    y, u = _C.seg8_lora_fold_sm90(planes, p.n, up, c0, p.u, p.bpad, p.bpad_map, float(s), p.ns,
                                  p.r, True, write_u)
    return y, u


def lora_dx(g, s, p, *, segments, ride="auto"):
    """``(dX, v)`` of ``g [M, N]`` (reduction over the canonical segments of N)."""

    if sm100_build():
        return sm100.lora_dx(g, s, p, segments=segments)
    seg8_contract.check_reduced_dim(p.n, segments)
    planes, up, c0 = foldpoint_planes(g, p.wt, p.wt_map, p.bbd_t, p.bbd_map, segments, ride=ride)
    dx, v = _C.seg8_lora_fold_sm90(planes, p.k, up, c0, p.u, p.at_pad, p.at_map, float(s), p.k,
                                   p.u, False, True)
    return dx, v


def _token_root(p, q):
    """R(p, q, 8) over tokens (FP32). The gen2/seg8 kernel (43061265 line) has no W multicast
    (always CM = 1), so it takes no ``cluster_m``."""

    return base.seg8_linear_forward(p, q, segments=seg8_contract.SEGMENTS, out_fp32=True)


def lora_grads(x, g, u, v, s, p, *, pad_to: int | None = None):
    """``(dA, dB)``: token reductions over 8 segments of M / 8 (needs M % 512 == 0).

    ``pad_to`` (a multiple of 512, >= M): the inputs hold M unpadded tokens, zero-padded to
    ``pad_to`` inside the transposes (the same operands as padding first)."""

    if sm100_build():
        return sm100.lora_grads(x, g, u, v, s, p, pad_to=pad_to)
    if pad_to is None:
        def tr(t):
            return t.t().contiguous()
    else:
        if pad_to < x.size(0) or pad_to % contract.TOKEN_MULTIPLE:
            raise ValueError(f"{contract.CONTRACT_VERSION}: pad_to {pad_to} for {x.size(0)} tokens")

        def tr(t):
            return _pad64_t(t, pad_to)
    db_full = _token_root(tr(g), tr(u))  # [N, U]
    if p.slices == 1:
        db = (db_full * s).to(torch.bfloat16)
    else:
        blocks = [db_full[i * p.ns:(i + 1) * p.ns, i * p.r:(i + 1) * p.r] for i in range(p.slices)]
        db = (torch.cat(blocks, 0) * s).to(torch.bfloat16)
    da = _token_root(tr(v), tr(x)).to(torch.bfloat16)
    return da, db


__all__ = [
    "LoraPrep",
    "base_ctas",
    "foldpoint_planes",
    "lora_dx",
    "lora_forward",
    "lora_grads",
    "lora_prep",
    "pad64",
    "ride_fits",
]
