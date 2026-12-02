# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""DSv4.1 routed-expert MLP on Triton (ROCm): MXFP8 x MXFP4 forward and dX backward.

The ROCm counterpart of the CUDA release's ``Sm90FusedMoeMlp``
(``rl_engine/moe/backends/sm90_fused_mlp.py`` on ``main``), with the same provider surface
(``fc1_z``, ``fc1_swiglu_quant``, ``swiglu_quant``, ``fc3``, ``forward``, ``backward``), so
the MoE block drives either one.

Forward, profile ``dsv41-triton-routed-mlp-v1``::

    z   = fc1(x_q, W1[e])                 gate | up, FP32 accumulate (BF16 dot on exactly
                                          decoded MX operands, scale folded per 32-block)
    h   = BF16(SiLU(min(z_g, 10)) * clamp(z_u, -10, 10) * p_s)
    h_q = mx_quant(h)                     E4M3 + E8M0 per 32 columns (the oracle recipe)
    y   = BF16(fc3(h_q, W2[e]))

The MX operand loaders, the tile table and ``fc3`` are the branch's portable lane
(``rl_engine.kernels.ops.triton.moe.fused_mlp``). ``fc1`` is one kernel with two modes, the
fused SwiGLU + quantization epilogue and the FP32 ``z`` store, so the backward's
recomputed ``z`` is the forward's accumulator byte for byte. The standalone epilogue
(:meth:`TritonRoutedMoeMlp.swiglu_quant`, the LoRA path) runs the same code on ``z``
(+ ``z_add[token]``), so ``swiglu_quant(fc1_z(x))`` equals ``fc1_swiglu_quant(x)``.

Backward, profile ``dsv41-triton-routed-bwd-bf16-v1`` (frozen base, no dW)::

    z            = fc1_z(x_q)                       (+ z_add, LoRA)
    dh           = BF16(dy @ W2[e]  (+ dh_add))     BF16 dot, FP32 accumulate
    dz, dp_s     = clamp-SwiGLU backward             (P5-2 oracle formulas, same sigmoid
                                                     as the forward)
    dx           = dz @ W1[e]                        FP32

``dp_s`` sums ``(dh * silu) * u`` over the F columns: each program reduces its column tile,
and the per-tile partials are added in ascending tile order by a second kernel.

Every tile is pinned per architecture, there is no split-K and no atomics, and each row's
bytes depend only on that row and its expert: batch-invariant and run-to-run identical.
Not byte-equal to the CUDA kernels (tensor-core accumulation order differs).
Fail-closed: no oracle fallback; a batch must carry this provider's profile.
"""

from __future__ import annotations

import functools
from typing import Any

import torch
import triton
import triton.language as tl
from torch import Tensor

from rl_engine.backends.rocm.moe.dsv41_routed_checks import check_routed_batch
from rl_engine.kernels.ops.triton.moe.fused_mlp import (
    _arch,
    _block_prefix,
    _decode_e2m1,
    _e8m0_code_and_inv,
    _e8m0_scale,
    _grid_blocks,
    _hw_fnuz,
    _launch_kw,
    _load_mxfp4_b,
    _load_mxfp8_a,
    _locate_token_block,
    _search_steps,
    _swiglu_bf16,
    routed_fc3,
)
from rl_engine.kernels.ops.triton.moe.fused_mlp import tiles as forward_tiles
from rl_engine.moe.contract import ExpertBatch
from rl_engine.moe.mx_format import MX_BLOCK, MXTensor

PROFILE = "dsv41-triton-routed-mlp-v1"
BWD_PROFILE = "dsv41-triton-routed-bwd-bf16-v1"
# hidden and ffn must be multiples of this, so no launch needs a partial-K tile.
ALIGN = 128
# The backward expands e2m1 * 2^(s - 127) to BF16; codes in [2, 252] keep every value a
# BF16 number (exact), as on CUDA.
_BWD_SCALE_RANGE = (2, 252)
_GATE_MAX = tl.constexpr(10.0)
_UP_MIN = tl.constexpr(-10.0)
_UP_MAX = tl.constexpr(10.0)

# Pinned per architecture; part of the backward's numeric profile.
_BWD_TILES: dict[str, dict[str, dict[str, int]]] = {
    "default": {
        "dh": dict(BM=64, BN=64, BK=64, num_warps=4, num_stages=2),
        "dx": dict(BM=64, BN=64, BK=64, num_warps=4, num_stages=2),
        "epilogue": dict(BM=32, BN=64, num_warps=4),
    },
    "gfx942": {
        "dh": dict(BM=64, BN=64, BK=64, num_warps=4, num_stages=2),
        "dx": dict(BM=64, BN=64, BK=64, num_warps=4, num_stages=2),
        "epilogue": dict(BM=32, BN=64, num_warps=4),
    },
}


def _bwd_tiles(kernel: str, device: torch.device) -> dict[str, int]:
    index = device.index if device.index is not None else torch.cuda.current_device()
    table = _BWD_TILES.get(_arch(index), _BWD_TILES["default"])
    return dict(table[kernel])


# --------------------------------------------------------------------------- helpers
@triton.jit
def _quant_store(
    h, offs_m, f0, m_mask, HC, HS, F: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr
):
    """MX-quantize an FP32 tile of ``h`` (BF16 values) and store codes / E8M0 scales."""
    groups: tl.constexpr = BN // 32
    hg = tl.reshape(h, (BM, groups, 32))
    code, inv = _e8m0_code_and_inv(tl.max(tl.abs(hg), axis=2))
    q = tl.reshape(hg * inv[:, :, None], (BM, BN))
    q = tl.minimum(tl.maximum(q, -448.0), 448.0).to(tl.float8e4nv)
    offs_f = f0 + tl.arange(0, BN)
    tl.store(
        HC + offs_m[:, None] * F + offs_f[None, :],
        q.to(tl.uint8, bitcast=True),
        mask=m_mask[:, None] & (offs_f < F)[None, :],
    )
    offs_s = f0 // 32 + tl.arange(0, groups)
    tl.store(
        HS + offs_m[:, None] * (F // 32) + offs_s[None, :],
        code.to(tl.uint8),
        mask=m_mask[:, None] & (offs_s < F // 32)[None, :],
    )


@triton.jit
def _epilogue(
    g,
    u,
    p_s,
    offs_m,
    f0,
    m_mask,
    HC,
    HS,
    HOUT,
    F: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    STORE_H: tl.constexpr,
):
    """clamp-SwiGLU * p_s -> BF16 h -> MX quant; the one epilogue of every fc1 path."""
    hb = _swiglu_bf16(g, u, True, p_s[:, None])
    if STORE_H:
        offs_f = f0 + tl.arange(0, BN)
        tl.store(
            HOUT + offs_m[:, None] * F + offs_f[None, :],
            hb,
            mask=m_mask[:, None] & (offs_f < F)[None, :],
        )
    _quant_store(hb.to(tl.float32), offs_m, f0, m_mask, HC, HS, F, BM, BN)


@triton.jit
def _load_mxfp4_kn(
    CODES, SCALES, rows, k_mask, n0, N: tl.constexpr, BK: tl.constexpr, BN: tl.constexpr
):
    """Weight tile ``[BK, BN]`` as BF16 for ``dy @ W``: ``rows`` index the weight's rows
    (the reduction), the columns ``n0 .. n0+BN`` its packed last dim (low nibble first)."""
    offs_j = n0 // 2 + tl.arange(0, BN // 2)
    mask = k_mask[:, None] & (offs_j < N // 2)[None, :]
    byte = tl.load(CODES + rows[:, None] * (N // 2) + offs_j[None, :], mask=mask, other=0)
    s = _e8m0_scale(
        tl.load(SCALES + rows[:, None] * (N // 32) + (offs_j // 16)[None, :], mask=mask, other=127)
    )
    lo = _decode_e2m1(byte & 0xF) * s
    hi = _decode_e2m1(byte >> 4) * s
    return tl.reshape(tl.join(lo, hi), (BK, BN)).to(tl.bfloat16)


# --------------------------------------------------------------------------- fc1
@triton.jit
def _fc1_kernel(
    XC,
    XS,
    WC,
    WS,
    OFFS,
    PREFIX,
    PS,
    HC,
    HS,
    HOUT,
    Z,
    n_experts,
    H: tl.constexpr,
    F: tl.constexpr,
    SEARCH_STEPS: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    HW_FNUZ: tl.constexpr,
    STORE_Z: tl.constexpr,
    STORE_H: tl.constexpr,
):
    """MXFP8 x MXFP4 fc1; ``STORE_Z`` writes FP32 ``z = [gate | up]``, else the epilogue."""
    expert, row0, row_end = _locate_token_block(
        OFFS, PREFIX, n_experts, tl.program_id(0), BM, SEARCH_STEPS
    )
    if row0 >= row_end:
        return
    f0 = tl.program_id(1).to(tl.int64) * BN
    offs_m = row0.to(tl.int64) + tl.arange(0, BM)
    offs_f = f0 + tl.arange(0, BN)
    m_mask = offs_m < row_end
    f_mask = offs_f < F
    nblk: tl.constexpr = H // 32
    gate_rows = expert.to(tl.int64) * (2 * F) + offs_f
    up_rows = gate_rows + F
    acc_g = tl.zeros((BM, BN), dtype=tl.float32)
    acc_u = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in tl.range(0, H, BK):
        a = _load_mxfp8_a(XC, XS, offs_m, k0, m_mask, H, nblk, BK, HW_FNUZ)
        acc_g = tl.dot(a, _load_mxfp4_b(WC, WS, gate_rows, k0, f_mask, H, nblk, BK), acc_g)
        acc_u = tl.dot(a, _load_mxfp4_b(WC, WS, up_rows, k0, f_mask, H, nblk, BK), acc_u)
    if STORE_Z:
        mask = m_mask[:, None] & f_mask[None, :]
        tl.store(Z + offs_m[:, None] * (2 * F) + offs_f[None, :], acc_g, mask=mask)
        tl.store(Z + offs_m[:, None] * (2 * F) + F + offs_f[None, :], acc_u, mask=mask)
    else:
        p_s = tl.load(PS + offs_m, mask=m_mask, other=0.0)
        _epilogue(acc_g, acc_u, p_s, offs_m, f0, m_mask, HC, HS, HOUT, F, BM, BN, STORE_H)


@triton.jit(do_not_specialize=["rows"])
def _swiglu_quant_kernel(
    Z,
    ZADD,
    TOKEN,
    PS,
    HC,
    HS,
    HOUT,
    rows,
    F: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    HAS_ADD: tl.constexpr,
):
    offs_m = tl.program_id(0).to(tl.int64) * BM + tl.arange(0, BM)
    f0 = tl.program_id(1).to(tl.int64) * BN
    offs_f = f0 + tl.arange(0, BN)
    m_mask = offs_m < rows
    mask = m_mask[:, None] & (offs_f < F)[None, :]
    g = tl.load(Z + offs_m[:, None] * (2 * F) + offs_f[None, :], mask=mask, other=0.0)
    u = tl.load(Z + offs_m[:, None] * (2 * F) + F + offs_f[None, :], mask=mask, other=0.0)
    if HAS_ADD:
        tok = tl.load(TOKEN + offs_m, mask=m_mask, other=0)
        g = g + tl.load(ZADD + tok[:, None] * (2 * F) + offs_f[None, :], mask=mask, other=0.0)
        u = u + tl.load(ZADD + tok[:, None] * (2 * F) + F + offs_f[None, :], mask=mask, other=0.0)
    p_s = tl.load(PS + offs_m, mask=m_mask, other=0.0)
    _epilogue(g, u, p_s, offs_m, f0, m_mask, HC, HS, HOUT, F, BM, BN, True)


# --------------------------------------------------------------------------- backward
@triton.jit
def _bwd_dh_kernel(
    DY,
    WC,
    WS,
    OFFS,
    PREFIX,
    Z,
    PS,
    DHADD,
    DZ,
    DPSP,
    n_experts,
    H: tl.constexpr,
    F: tl.constexpr,
    NPART: tl.constexpr,
    SEARCH_STEPS: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    HAS_ADD: tl.constexpr,
):
    """``dh = BF16(dy @ W2[e] (+ dh_add))`` fused with the clamp-SwiGLU backward."""
    expert, row0, row_end = _locate_token_block(
        OFFS, PREFIX, n_experts, tl.program_id(0), BM, SEARCH_STEPS
    )
    if row0 >= row_end:
        return
    pid_n = tl.program_id(1)
    offs_m = row0.to(tl.int64) + tl.arange(0, BM)
    offs_f = pid_n.to(tl.int64) * BN + tl.arange(0, BN)
    m_mask = offs_m < row_end
    f_mask = offs_f < F
    mask = m_mask[:, None] & f_mask[None, :]
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in tl.range(0, H, BK):
        offs_k = k0 + tl.arange(0, BK)
        dy = tl.load(DY + offs_m[:, None] * H + offs_k[None, :], mask=m_mask[:, None], other=0.0)
        rows = expert.to(tl.int64) * H + offs_k
        w = _load_mxfp4_kn(WC, WS, rows, offs_k < H, pid_n * BN, F, BK, BN)
        acc = tl.dot(dy, w, acc)
    if HAS_ADD:
        acc = acc + tl.load(DHADD + offs_m[:, None] * F + offs_f[None, :], mask=mask, other=0.0)
    dh = acc.to(tl.bfloat16).to(tl.float32)
    gate = tl.load(Z + offs_m[:, None] * (2 * F) + offs_f[None, :], mask=mask, other=0.0)
    up = tl.load(Z + offs_m[:, None] * (2 * F) + F + offs_f[None, :], mask=mask, other=0.0)
    p_s = tl.load(PS + offs_m, mask=m_mask, other=0.0)
    g = tl.minimum(gate, _GATE_MAX)
    u = tl.minimum(tl.maximum(up, _UP_MIN), _UP_MAX)
    sig = tl.sigmoid(g)
    silu = g * sig
    weighted = dh * p_s[:, None]
    dsilu = sig * (1.0 + g * (1.0 - sig))
    dgate = tl.where(gate < _GATE_MAX, (weighted * u) * dsilu, 0.0)
    dup = tl.where((up > _UP_MIN) & (up < _UP_MAX), weighted * silu, 0.0)
    tl.store(DZ + offs_m[:, None] * (2 * F) + offs_f[None, :], dgate.to(tl.bfloat16), mask=mask)
    tl.store(DZ + offs_m[:, None] * (2 * F) + F + offs_f[None, :], dup.to(tl.bfloat16), mask=mask)
    part = tl.sum(tl.where(mask, (dh * silu) * u, 0.0), axis=1)
    tl.store(DPSP + offs_m * NPART + pid_n, part, mask=m_mask)


@triton.jit(do_not_specialize=["rows"])
def _dps_reduce_kernel(P, OUT, rows, NPART: tl.constexpr, BM: tl.constexpr):
    """``dp_s[m] = ((p[m, 0] + p[m, 1]) + ...)``, ascending column tiles."""
    m = tl.program_id(0).to(tl.int64) * BM + tl.arange(0, BM)
    mask = m < rows
    acc = tl.load(P + m * NPART, mask=mask, other=0.0)
    for j in tl.static_range(1, NPART):
        acc = acc + tl.load(P + m * NPART + j, mask=mask, other=0.0)
    tl.store(OUT + m, acc, mask=mask)


@triton.jit
def _bwd_dx_kernel(
    DZ,
    WC,
    WS,
    OFFS,
    PREFIX,
    DX,
    n_experts,
    H: tl.constexpr,
    F2: tl.constexpr,
    SEARCH_STEPS: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    """``dx = dz @ W1[e]``, FP32."""
    expert, row0, row_end = _locate_token_block(
        OFFS, PREFIX, n_experts, tl.program_id(0), BM, SEARCH_STEPS
    )
    if row0 >= row_end:
        return
    pid_n = tl.program_id(1)
    offs_m = row0.to(tl.int64) + tl.arange(0, BM)
    offs_n = pid_n.to(tl.int64) * BN + tl.arange(0, BN)
    m_mask = offs_m < row_end
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in tl.range(0, F2, BK):
        offs_k = k0 + tl.arange(0, BK)
        dz = tl.load(DZ + offs_m[:, None] * F2 + offs_k[None, :], mask=m_mask[:, None], other=0.0)
        rows = expert.to(tl.int64) * F2 + offs_k
        w = _load_mxfp4_kn(WC, WS, rows, offs_k < F2, pid_n * BN, H, BK, BN)
        acc = tl.dot(dz, w, acc)
    tl.store(
        DX + offs_m[:, None] * H + offs_n[None, :],
        acc,
        mask=m_mask[:, None] & (offs_n < H)[None, :],
    )


# --------------------------------------------------------------------------- provider
class TritonRoutedMoeMlp:
    """Routed-expert MLP on Triton: ``y = fc3(mx_quant(swiglu(fc1(x_q)) * p_s))`` and its dX."""

    name = "dsv41-triton-routed-mlp"
    numeric_profile = PROFILE
    backward_profile = BWD_PROFILE

    def __init__(self) -> None:
        self._checked: dict[tuple, bool] = {}

    def capabilities(self) -> dict[str, Any]:
        return {
            "backend": self.name,
            "operators": ["routed_mlp_fwd", "routed_mlp_bwd_dx"],
            "geometry": ["packed"],
            "devices": ["rocm:gfx942", "rocm:gfx950", "cuda (validation)"],
            "lora": "z_add / dh_add hooks",
            "backward": True,
        }

    def provenance(self, device: torch.device) -> dict[str, Any]:
        return {
            "requested_backend": self.name,
            "actual_backend": self.name,
            "numeric_profile": self.numeric_profile,
            "backward_profile": self.backward_profile,
            "triton_version": triton.__version__,
            "torch_version": torch.__version__,
            "tiles": {
                "fc1": forward_tiles("routed_fc1", device),
                "fc3": forward_tiles("routed_fc3", device),
                "dh": _bwd_tiles("dh", device),
                "dx": _bwd_tiles("dx", device),
            },
            "split_k": 1,
            "batch_invariant": True,
        }

    # ------------------------------------------------------------ checks
    def _check_batch(self, batch: ExpertBatch, x_q: MXTensor) -> None:
        check_routed_batch(batch, x_q, name=self.name, profile=PROFILE, align=ALIGN)

    def _check_backward_weight(self, w: MXTensor) -> None:
        key = (w.scales.data_ptr(), tuple(w.scales.shape))
        if key in self._checked:
            return
        lo, hi = _BWD_SCALE_RANGE
        if bool(((w.scales < lo) | (w.scales > hi)).any()):
            raise NotImplementedError(
                f"{self.name} backward needs MXFP4 scale codes in [{lo}, {hi}] "
                "(exact BF16 expansion); fail-closed"
            )
        self._checked[key] = True

    # ------------------------------------------------------------ forward
    def _fc1(self, batch: ExpertBatch, x_q: MXTensor, *, store_z: bool, store_h: bool):
        self._check_batch(batch, x_q)
        dev = x_q.codes.device
        m, hidden = x_q.shape
        n_experts = batch.expert_offsets.numel() - 1
        f = batch.ffn
        cfg = forward_tiles("routed_fc1", dev)
        if hidden % cfg["BK"] or f % MX_BLOCK or cfg["BN"] % MX_BLOCK:
            raise ValueError(f"H must be a multiple of {cfg['BK']} and F of {MX_BLOCK}")
        if store_z:
            z = torch.empty(m, 2 * f, dtype=torch.float32, device=dev)
            codes = scales = h = z  # placeholders, never written
        else:
            z = None
            codes = torch.empty(m, f, dtype=torch.uint8, device=dev)
            scales = torch.empty(m, f // MX_BLOCK, dtype=torch.uint8, device=dev)
            h = torch.empty(m, f, dtype=torch.bfloat16, device=dev) if store_h else codes
        if m:
            w1 = batch.w1
            grid = (_grid_blocks(n_experts, m, cfg["BM"]), triton.cdiv(f, cfg["BN"]))
            with torch.cuda.device(dev):
                _fc1_kernel[grid](
                    x_q.codes,
                    x_q.scales,
                    w1.codes,
                    w1.scales,
                    batch.expert_offsets,
                    _block_prefix(batch.expert_offsets, cfg["BM"]),
                    batch.p_s.contiguous(),
                    codes,
                    scales,
                    h,
                    z if z is not None else codes,
                    n_experts,
                    H=hidden,
                    F=f,
                    SEARCH_STEPS=_search_steps(n_experts),
                    BM=cfg["BM"],
                    BN=cfg["BN"],
                    BK=cfg["BK"],
                    HW_FNUZ=_hw_fnuz(dev),
                    STORE_Z=store_z,
                    STORE_H=store_h,
                    enable_fp_fusion=False,
                    **_launch_kw(cfg),
                )
        if store_z:
            return z
        h_q = MXTensor(codes=codes, scales=scales, elem_format="e4m3", shape=(m, f))
        return (h_q, h) if store_h else h_q

    def fc1_z(self, batch: ExpertBatch, x_q: MXTensor) -> Tensor:
        """fc1 alone -> FP32 ``z [M, 2F]`` (gate | up): the forward's accumulators."""
        return self._fc1(batch, x_q, store_z=True, store_h=False)

    def fc1_swiglu_quant(self, batch: ExpertBatch, x_q: MXTensor) -> MXTensor:
        """fc1 with clamp-SwiGLU * p_s and MX re-quantization fused: ``h_q [M, F]``."""
        return self._fc1(batch, x_q, store_z=False, store_h=False)

    def swiglu_quant(
        self,
        z: Tensor,
        p_s: Tensor,
        z_add: Tensor | None = None,
        token: Tensor | None = None,
    ) -> tuple[MXTensor, Tensor]:
        """FP32 ``z [M, 2F]`` -> ``(h_q MXFP8, h BF16)``: the fused fc1 epilogue on its own.
        With ``z_add`` FP32 ``[T, 2F]`` and ``token`` ``[M]``, row ``r`` uses
        ``z[r] + z_add[token[r]]`` (FP32 add): the LoRA path."""
        if z.dtype != torch.float32 or z.ndim != 2 or z.shape[1] % (2 * MX_BLOCK):
            raise ValueError("z must be FP32 [M, 2F] with F a multiple of 32")
        m, f = z.shape[0], z.shape[1] // 2
        if p_s.shape != (m,):
            raise ValueError(f"p_s must be [{m}]")
        if (z_add is None) != (token is None):
            raise ValueError("z_add and token go together")
        dev = z.device
        codes = torch.empty(m, f, dtype=torch.uint8, device=dev)
        scales = torch.empty(m, f // MX_BLOCK, dtype=torch.uint8, device=dev)
        h = torch.empty(m, f, dtype=torch.bfloat16, device=dev)
        if m:
            cfg = _bwd_tiles("epilogue", dev)
            z = z.contiguous()
            add = z if z_add is None else z_add.float().contiguous()
            tok = codes if token is None else token.long().contiguous()
            if z_add is not None and (z_add.ndim != 2 or z_add.shape[1] != 2 * f):
                raise ValueError(f"z_add must be [T, {2 * f}]")
            with torch.cuda.device(dev):
                _swiglu_quant_kernel[(triton.cdiv(m, cfg["BM"]), triton.cdiv(f, cfg["BN"]))](
                    z,
                    add,
                    tok,
                    p_s.float().contiguous(),
                    codes,
                    scales,
                    h,
                    m,
                    F=f,
                    BM=cfg["BM"],
                    BN=cfg["BN"],
                    HAS_ADD=z_add is not None,
                    num_warps=cfg["num_warps"],
                    enable_fp_fusion=False,
                )
        return MXTensor(codes=codes, scales=scales, elem_format="e4m3", shape=(m, f)), h

    def fc3(self, batch: ExpertBatch, h_q: MXTensor) -> Tensor:
        """fc3 (down projection): BF16 ``y [M, H]``."""
        return routed_fc3(h_q, batch.w2, batch.expert_offsets)

    def forward(self, batch: ExpertBatch, x_q: MXTensor) -> Tensor:
        """Routed MLP forward for base weights: fc1 + SwiGLU + quant, then fc3."""
        return self.fc3(batch, self.fc1_swiglu_quant(batch, x_q))

    # ------------------------------------------------------------ backward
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
        self._check_batch(batch, x_q)
        self._check_backward_weight(batch.w1)
        self._check_backward_weight(batch.w2)
        dev = x_q.codes.device
        m, hidden = x_q.shape
        f = batch.ffn
        if dy.shape != (m, hidden):
            raise ValueError(f"dy must be [{m}, {hidden}], got {tuple(dy.shape)}")
        z = self.fc1_z(batch, x_q)
        if z_add is not None:
            if z_add.shape != (m, 2 * f):
                raise ValueError(f"z_add must be [{m}, {2 * f}]")
            z.add_(z_add.float())
        dz = torch.empty(m, 2 * f, dtype=torch.bfloat16, device=dev)
        dp_s = torch.empty(m, dtype=torch.float32, device=dev)
        dx = torch.empty(m, hidden, dtype=torch.float32, device=dev)
        if m:
            n_experts = batch.expert_offsets.numel() - 1
            offsets = batch.expert_offsets
            cdh = _bwd_tiles("dh", dev)
            cdx = _bwd_tiles("dx", dev)
            if hidden % cdh["BK"] or (2 * f) % cdx["BK"]:
                raise ValueError("H and 2F must be multiples of the backward BK")
            npart = triton.cdiv(f, cdh["BN"])
            parts = torch.empty(m, npart, dtype=torch.float32, device=dev)
            if dh_add is not None and dh_add.shape != (m, f):
                raise ValueError(f"dh_add must be [{m}, {f}]")
            dy16 = dy.to(torch.bfloat16).contiguous()
            add = z if dh_add is None else dh_add.float().contiguous()
            steps = _search_steps(n_experts)
            with torch.cuda.device(dev):
                _bwd_dh_kernel[(_grid_blocks(n_experts, m, cdh["BM"]), npart)](
                    dy16,
                    batch.w2.codes,
                    batch.w2.scales,
                    offsets,
                    _block_prefix(offsets, cdh["BM"]),
                    z,
                    batch.p_s.contiguous(),
                    add,
                    dz,
                    parts,
                    n_experts,
                    H=hidden,
                    F=f,
                    NPART=npart,
                    SEARCH_STEPS=steps,
                    BM=cdh["BM"],
                    BN=cdh["BN"],
                    BK=cdh["BK"],
                    HAS_ADD=dh_add is not None,
                    enable_fp_fusion=False,
                    **_launch_kw(cdh),
                )
                _dps_reduce_kernel[(triton.cdiv(m, 128),)](
                    parts, dp_s, m, NPART=npart, BM=128, num_warps=4, enable_fp_fusion=False
                )
                _bwd_dx_kernel[
                    (_grid_blocks(n_experts, m, cdx["BM"]), triton.cdiv(hidden, cdx["BN"]))
                ](
                    dz,
                    batch.w1.codes,
                    batch.w1.scales,
                    offsets,
                    _block_prefix(offsets, cdx["BM"]),
                    dx,
                    n_experts,
                    H=hidden,
                    F2=2 * f,
                    SEARCH_STEPS=steps,
                    BM=cdx["BM"],
                    BN=cdx["BN"],
                    BK=cdx["BK"],
                    enable_fp_fusion=False,
                    **_launch_kw(cdx),
                )
        return (dx, dp_s, dz) if return_dz else (dx, dp_s)


@functools.lru_cache(maxsize=1)
def routed_backend() -> TritonRoutedMoeMlp:
    """The process-wide routed-expert provider (weights are passed per call)."""
    return TritonRoutedMoeMlp()
