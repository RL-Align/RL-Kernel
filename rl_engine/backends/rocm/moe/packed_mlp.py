# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""ROCm routed-expert MLP (MXFP8 x MXFP4) on gfx950: forward and dX backward.

The counterpart of ``sm90_fused_mlp.Sm90FusedMoeMlp`` with the methods ``Dsv4MoE`` calls; the
bytes differ from the SM90 profile's. Contract: a row is reduced inside one program, in ascending
order, so its bytes depend only on that row and its expert. Rows past ``expert_offsets[-1]``, the
padding of the static expert-parallel exchange, are skipped.

Forward: fc1 and fc3 are each one grouped GEMM on the MX bytes. One gfx950 instruction multiplies
E4M3 by E2M1 with both scales; it rounds the FP32 sum coarser than an FMA. Backward (frozen base,
no dW): there the weight's scale changes along the reduction, so the experts that have rows are
expanded to BF16 once per call.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch import Tensor

from rl_engine.kernels.ops.triton.moe.fused_mlp import _arch, _load_mxfp4_b, _search_steps
from rl_engine.moe.backends.routed_checks import check_routed_batch
from rl_engine.moe.backends.sm90_fused_mlp import Sm90FusedMoeMlp
from rl_engine.moe.contract import ExpertBatch
from rl_engine.moe.mx_format import MXTensor

# BM rows x BN output columns per program, BK reduced elements per step.
_FORWARD_TILE = dict(BM=64, BN=128, BK=256, num_warps=4, num_stages=2)
_BACKWARD_TILE = dict(BM=128, BN=128, BK=64, num_warps=8, num_stages=2)
_EXPAND_TILE = dict(BN=64, BK=128, num_warps=4)


@triton.jit
def _expert_rows(OFFSETS, pid, E: tl.constexpr, BM: tl.constexpr, STEPS: tl.constexpr):
    """Row tile ``pid`` -> (expert, first row, end of the expert's rows).

    Expert ``e`` owns the tiles from ``e + offsets[e] // BM`` on. Those starts are at least
    ``ceil(rows_e / BM)`` apart, so no launch has to count tiles first; a surplus tile
    begins at or after the end.
    """
    lo, hi = 0, E
    for _ in tl.static_range(STEPS):
        mid = (lo + hi) // 2
        right = mid + tl.load(OFFSETS + mid) // BM <= pid
        lo, hi = tl.where(right, mid, lo), tl.where(right, hi, mid)
    first = tl.load(OFFSETS + lo)
    return lo, first + (pid - lo - first // BM) * BM, tl.load(OFFSETS + lo + 1)


# In both GEMMs the output columns are the first grid dimension, so that neighbouring programs
# read the same rows.
@triton.jit
def _forward(
    XC,
    XS,
    WC,
    WS,
    OFFSETS,
    Y,
    K: tl.constexpr,
    N: tl.constexpr,
    E: tl.constexpr,
    STEPS: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    """y[r] = x[r] @ W[expert of r]^T, W packed MXFP4 [E, N, K]."""
    expert, row0, end = _expert_rows(OFFSETS, tl.program_id(1), E, BM, STEPS)
    if row0 >= end:
        return
    rows = row0.to(tl.int64) + tl.arange(0, BM)
    live = rows[:, None] < end
    cols = tl.program_id(0) * BN + tl.arange(0, BN)
    w_rows = expert.to(tl.int64) * N + cols
    acc = tl.zeros((BM, BN), tl.float32)
    for k in range(0, K, BK):
        block = k // 32 + tl.arange(0, BK // 32)[None, :]
        x = tl.load(XC + rows[:, None] * K + k + tl.arange(0, BK)[None, :], live, other=0)
        sx = tl.load(XS + rows[:, None] * (K // 32) + block, live, other=0)
        w = tl.load(WC + w_rows[None, :] * (K // 2) + k // 2 + tl.arange(0, BK // 2)[:, None])
        sw = tl.load(WS + w_rows[:, None] * (K // 32) + block)
        acc = tl.dot_scaled(x, sx, "e4m3", w, sw, "e2m1", acc)
    tl.store(Y + rows[:, None] * N + cols[None, :], acc.to(Y.dtype.element_ty), live)


@triton.jit
def _backward(
    DY,
    W,
    OFFSETS,
    DX,
    K: tl.constexpr,
    N: tl.constexpr,
    E: tl.constexpr,
    STEPS: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    """dx[r] = dy[r] @ W[expert of r], W BF16 [E, K, N]."""
    expert, row0, end = _expert_rows(OFFSETS, tl.program_id(1), E, BM, STEPS)
    if row0 >= end:
        return
    rows = row0.to(tl.int64) + tl.arange(0, BM)
    live = rows[:, None] < end
    cols = tl.program_id(0) * BN + tl.arange(0, BN)
    acc = tl.zeros((BM, BN), tl.float32)
    for k in range(0, K, BK):
        ks = k + tl.arange(0, BK)
        dy = tl.load(DY + rows[:, None] * K + ks[None, :], live, other=0)
        w = tl.load(W + (expert.to(tl.int64) * K + ks)[:, None] * N + cols[None, :])
        acc = tl.dot(dy, w, acc)
    tl.store(DX + rows[:, None] * N + cols[None, :], acc, live)


@triton.jit
def _expand(
    WC, WS, OFFSETS, W, K: tl.constexpr, N: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr
):
    """Packed MXFP4 [E, N, K] -> BF16, for the experts that have rows."""
    expert = tl.program_id(2)
    if tl.load(OFFSETS + expert) == tl.load(OFFSETS + expert + 1):
        return
    n = tl.program_id(1) * BN + tl.arange(0, BN)
    w_rows = expert.to(tl.int64) * N + n
    k0 = tl.program_id(0) * BK
    w = _load_mxfp4_b(WC, WS, w_rows, k0, n < N, K, K // 32, BK)
    tl.store(W + w_rows[:, None] * K + (k0 + tl.arange(0, BK))[None, :], tl.trans(w))


@triton.jit
def _swiglu_backward(DH, Z, PS, DZ, DP, F: tl.constexpr, BF: tl.constexpr):
    """One row: dz = BF16([dgate | dup]), and dp_s over ascending blocks of BF columns.

    ``clamp_swiglu.RocmClampSwiGLUWeighted`` needs the forward's saved sigmoid and SiLU; here
    both are computed again from ``z``.
    """
    row = tl.program_id(0).to(tl.int64)
    p_s = tl.load(PS + row)
    dp_s = 0.0
    for f in range(0, F, BF):
        cols = row * (2 * F) + f + tl.arange(0, BF)
        gate, up = tl.load(Z + cols), tl.load(Z + cols + F)
        dh = tl.load(DH + row * F + f + tl.arange(0, BF)).to(tl.float32)
        g = tl.minimum(gate, 10.0)
        u = tl.minimum(tl.maximum(up, -10.0), 10.0)
        sigmoid = tl.div_rn(1.0, 1.0 + tl.exp(-g))
        silu = g * sigmoid
        dgate = (dh * p_s * u) * (sigmoid * (1.0 + g * (1.0 - sigmoid)))
        dup = dh * p_s * silu
        tl.store(DZ + cols, tl.where(gate < 10.0, dgate, 0.0).to(tl.bfloat16))
        inside = (up > -10.0) & (up < 10.0)
        tl.store(DZ + cols + F, tl.where(inside, dup, 0.0).to(tl.bfloat16))
        dp_s += tl.sum(dh * silu * u, axis=0)
    tl.store(DP + row, dp_s)


def _project(x: MXTensor, w: MXTensor, offsets: Tensor, dtype: torch.dtype) -> Tensor:
    """``x[r] @ w[expert of r].T`` in ``dtype``."""
    experts, n, k = w.shape
    y = torch.empty(x.shape[0], n, dtype=dtype, device=offsets.device)
    grid = (n // _FORWARD_TILE["BN"], experts + x.shape[0] // _FORWARD_TILE["BM"])
    with torch.cuda.device(y.device):
        _forward[grid](
            x.codes.contiguous(), x.scales.contiguous(), w.codes.contiguous(),
            w.scales.contiguous(), offsets, y,
            K=k, N=n, E=experts, STEPS=_search_steps(experts), **_FORWARD_TILE,
        )  # fmt: skip
    return y


def _project_back(dy: Tensor, w: MXTensor, offsets: Tensor) -> Tensor:
    """BF16 ``dy[r] @ w[expert of r]`` in FP32."""
    experts, n, k = w.shape
    expanded = dy.new_empty(w.shape)
    dx = dy.new_empty((dy.shape[0], k), dtype=torch.float32)
    expand_grid = (k // _EXPAND_TILE["BK"], n // _EXPAND_TILE["BN"], experts)
    grid = (k // _BACKWARD_TILE["BN"], experts + dy.shape[0] // _BACKWARD_TILE["BM"])
    with torch.cuda.device(dy.device):
        _expand[expand_grid](
            w.codes.contiguous(), w.scales.contiguous(), offsets, expanded, K=k, N=n, **_EXPAND_TILE
        )
        _backward[grid](
            dy.contiguous(), expanded, offsets, dx,
            K=n, N=k, E=experts, STEPS=_search_steps(experts), **_BACKWARD_TILE,
        )  # fmt: skip
    return dx


class RocmPackedMoeMlp:
    """Routed-expert MLP: y = fc3(mx_quant(swiglu(fc1(x_q)) * p_s)), and its input VJP."""

    name = "rocm-packed-moe-mlp"
    numeric_profile = "p5-rocm-packed-mlp-v1"

    def __init__(self) -> None:
        from rl_engine import _C

        self._ext = _C  # for swiglu_quant
        self._checked: dict[int, Tensor] = {}

    def _check_weight(self, w: MXTensor) -> None:
        """Once per frozen weight; ``_checked`` keeps its scales alive, so their id stays theirs."""
        if id(w.scales) in self._checked:
            return
        arch = _arch(w.scales.device.index or 0)
        if arch != "gfx950":
            raise NotImplementedError(f"{self.name} requires gfx950, got {arch}")
        if bool(((w.scales < 2) | (w.scales > 252)).any()):
            raise NotImplementedError(
                f"{self.name} needs MXFP4 scale codes in [2, 252] (exact BF16 expansion)"
            )
        self._checked[id(w.scales)] = w.scales

    def fc1_z(self, batch: ExpertBatch, x_q: MXTensor) -> Tensor:
        """fc1 -> FP32 z [M, 2F] (gate | up)."""
        check_routed_batch(
            batch, x_q, name=self.name, profile=self.numeric_profile, align=_FORWARD_TILE["BK"]
        )
        self._check_weight(batch.w1)
        self._check_weight(batch.w2)
        return _project(x_q, batch.w1, batch.expert_offsets, torch.float32)

    swiglu_quant = Sm90FusedMoeMlp.swiglu_quant  # the same native kernel

    def fc3(self, batch: ExpertBatch, h_q: MXTensor) -> Tensor:
        """fc3 (down projection): BF16 y [M, H]."""
        if tuple(h_q.shape) != (batch.rows, batch.ffn):
            raise ValueError(f"h_q {tuple(h_q.shape)} != {(batch.rows, batch.ffn)}")
        return _project(h_q, batch.w2, batch.expert_offsets, torch.bfloat16)

    def forward(self, batch: ExpertBatch, x_q: MXTensor) -> Tensor:
        """Routed MLP forward for base weights."""
        h_q, _ = self.swiglu_quant(self.fc1_z(batch, x_q), batch.p_s)  # type: ignore[misc]
        return self.fc3(batch, h_q)

    def backward(
        self,
        batch: ExpertBatch,
        x_q: MXTensor,
        dy: Tensor,
        z_add: Tensor | None = None,
        dh_add: Tensor | None = None,
        return_dz: bool = False,
    ):
        """``(dx FP32 [M, H], dp_s FP32 [M])`` for ``dy`` ``[M, H]`` (cast to BF16).

        LoRA: ``z_add`` (FP32 ``[M, 2F]``) is added to the recomputed fc1 output, and
        ``dh_add`` (FP32 ``[M, F]``) to ``dy @ W2`` before its BF16 round. With
        ``return_dz`` the BF16 ``dz [M, 2F]`` is returned too, as a third item.
        """
        if dy.shape != (batch.rows, batch.hidden):
            raise ValueError(f"dy {tuple(dy.shape)} != {(batch.rows, batch.hidden)}")
        z = self.fc1_z(batch, x_q)
        if z_add is not None:
            z.add_(z_add)
        dh = _project_back(dy.to(torch.bfloat16), batch.w2, batch.expert_offsets)
        if dh_add is not None:
            dh.add_(dh_add)
        dh = dh.to(torch.bfloat16)
        dz, dp_s = dh.new_empty(z.shape), z.new_empty(batch.rows)
        with torch.cuda.device(dh.device):
            _swiglu_backward[(batch.rows,)](
                dh, z, batch.p_s.contiguous(), dz, dp_s, F=batch.ffn, BF=128, num_warps=2
            )
        dx = _project_back(dz, batch.w1, batch.expert_offsets)
        return (dx, dp_s, dz) if return_dz else (dx, dp_s)
