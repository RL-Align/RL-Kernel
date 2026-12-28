# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Triton strict KDA recurrence (profile ``kda-recurrent-triton-v1``).

Portable implementation of the token-serial KDA recurrence (no ``wgmma`` /
``tcgen05`` / tensor-core instructions, so it compiles for SM80+, SM90 and
SM120 alike). It is the Triton twin of ``csrc/cuda/linear_attn/kda_recurrent.cu``
(profile ``kda-recurrent-cuda-v1``); the two are each self-consistent but are
*different* profiles: ``tl.sum`` does not expose its reduction tree, so the
Triton profile does not promise bitwise equality with the CUDA one.

Strict properties (all tested bitwise):

* prefill over ``T`` tokens == ``T`` single-token decode calls == any split into
  chunks with the FP32 state carried between calls (one code path, the state
  never leaves FP32);
* every ``(sequence, value head, V tile)`` program is independent, so results do
  not depend on batch size, packing neighbours or sequence order;
* contraction is disabled (``enable_fp_fusion=False``): every multiply and add
  rounds separately unless written as ``tl.fma``, so kernel variants that differ
  only in constexpr flags (initial state, checkpoints) share the same bits;
* the backward recomputes the forward from FP32 checkpoints through the same
  ``_kda_token_inputs`` / ``_kda_state_step`` helpers and uses no atomics: V-tile
  partial gradients are summed in a fixed order on the host side.

The pinned launch constants (``BV``, ``num_warps``) are part of the profile.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

__all__ = [
    "TRITON_KDA_BV",
    "TRITON_KDA_NUM_WARPS",
    "kda_recurrent_bwd_triton",
    "kda_recurrent_fwd_triton",
]

#: V rows per program. Pinned: the ``tl.sum`` layout depends on the tile shape.
TRITON_KDA_BV = 32
#: Warps per program. Pinned for the same reason.
TRITON_KDA_NUM_WARPS = 4

_GATE_LOWER_BOUND_SIGMOID = 0
_GATE_SOFTPLUS = 1


@triton.jit
def _kda_token_inputs(
    q_ptr,
    k_ptr,
    v_ptr,
    g_ptr,
    beta_ptr,
    A_log_ptr,
    dt_bias_ptr,
    t,
    i_h,
    i_hv,
    o_k,
    o_v,
    lower_bound,
    scale,
    eps,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    GATE_MODE: tl.constexpr,
    USE_L2NORM: tl.constexpr,
):
    """Load token ``t`` and apply the fused FP32 preprocessing.

    Returns ``(qs, kn, v, decay, beta)``: scaled normalised q, normalised k,
    the value rows of this tile, ``exp(gk)`` and ``sigmoid(beta_raw)``.
    """
    b_q = tl.load(q_ptr + (t * H + i_h) * K + o_k).to(tl.float32)
    b_k = tl.load(k_ptr + (t * H + i_h) * K + o_k).to(tl.float32)
    b_v = tl.load(v_ptr + (t * HV + i_hv) * V + o_v).to(tl.float32)
    if USE_L2NORM:
        b_q = tl.div_rn(b_q, tl.sqrt_rn(tl.sum(b_q * b_q, 0) + eps))
        b_k = tl.div_rn(b_k, tl.sqrt_rn(tl.sum(b_k * b_k, 0) + eps))
    b_q = b_q * scale
    b_x = tl.load(g_ptr + (t * HV + i_hv) * K + o_k).to(tl.float32)
    b_x = b_x + tl.load(dt_bias_ptr + i_hv * K + o_k)
    b_a = tl.exp(tl.load(A_log_ptr + i_hv))
    if GATE_MODE == 0:
        b_gk = lower_bound * tl.sigmoid(b_a * b_x)
    else:
        b_gk = -b_a * tl.where(b_x > 20.0, b_x, tl.log(1.0 + tl.exp(b_x)))
    b_decay = tl.exp(b_gk)
    b_beta = tl.sigmoid(tl.load(beta_ptr + t * HV + i_hv).to(tl.float32))
    return b_q, b_k, b_v, b_decay, b_beta


@triton.jit
def _kda_state_step(b_h, b_k, b_v, b_decay, b_beta):
    """One recurrence step on a ``[BV, K]`` V-major tile.

    Returns ``(h_decayed, u, w, h_new)``; ``h_new = fma(w, k, h_decayed)``.
    """
    b_hd = b_h * b_decay[None, :]
    b_u = tl.sum(b_hd * b_k[None, :], 1)
    b_w = b_beta * (b_v - b_u)
    b_hn = tl.fma(b_w[:, None], b_k[None, :], b_hd)
    return b_hd, b_u, b_w, b_hn


@triton.jit(do_not_specialize=["lower_bound", "scale", "eps"])
def _kda_fwd_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    g_ptr,
    beta_ptr,
    A_log_ptr,
    dt_bias_ptr,
    o_ptr,
    h0_ptr,
    h0_idx_ptr,
    ht_ptr,
    ht_idx_ptr,
    ckpt_ptr,
    ckpt_off_ptr,
    cu_ptr,
    lower_bound,
    scale,
    eps,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BV: tl.constexpr,
    CKPT: tl.constexpr,
    GATE_MODE: tl.constexpr,
    USE_L2NORM: tl.constexpr,
    HAS_HT: tl.constexpr,
    SAVE_CKPT: tl.constexpr,
):
    i_v = tl.program_id(0)
    i_nh = tl.program_id(1)
    i_n = i_nh // HV
    i_hv = i_nh % HV
    i_h = i_hv // (HV // H)
    bos = tl.load(cu_ptr + i_n).to(tl.int64)
    eos = tl.load(cu_ptr + i_n + 1).to(tl.int64)
    o_k = tl.arange(0, K)
    o_v = i_v * BV + tl.arange(0, BV)
    tile = o_v[:, None] * K + o_k[None, :]

    # The initial state always comes through this one masked load (slot < 0 reads
    # nothing and yields zeros). A `tl.zeros` initialiser would let the compiler
    # pick a different register layout for the loop-carried state, and with it a
    # different `tl.sum` tree, so a fresh sequence would not match a continued one.
    slot = tl.load(h0_idx_ptr + i_n).to(tl.int64)
    use_h0 = (tl.zeros([BV, K], dtype=tl.int32) + (slot >= 0).to(tl.int32)) != 0
    b_h = tl.load(h0_ptr + (tl.maximum(slot, 0) * HV + i_hv) * V * K + tile, mask=use_h0, other=0.0)
    if SAVE_CKPT:
        c_base = tl.load(ckpt_off_ptr + i_n).to(tl.int64)
    for t in range(bos, eos):
        if SAVE_CKPT:
            if (t - bos) % CKPT == 0:
                c = c_base + (t - bos) // CKPT
                tl.store(ckpt_ptr + (c * HV + i_hv) * V * K + tile, b_h)
        b_q, b_k, b_v, b_decay, b_beta = _kda_token_inputs(
            q_ptr, k_ptr, v_ptr, g_ptr, beta_ptr, A_log_ptr, dt_bias_ptr,
            t, i_h, i_hv, o_k, o_v, lower_bound, scale, eps,
            H, HV, K, V, GATE_MODE, USE_L2NORM,
        )  # fmt: skip
        _, _, _, b_h = _kda_state_step(b_h, b_k, b_v, b_decay, b_beta)
        b_o = tl.sum(b_h * b_q[None, :], 1)
        tl.store(o_ptr + (t * HV + i_hv) * V + o_v, b_o.to(o_ptr.dtype.element_ty))
    if HAS_HT:
        slot = tl.load(ht_idx_ptr + i_n).to(tl.int64)
        if slot >= 0:
            tl.store(ht_ptr + (slot * HV + i_hv) * V * K + tile, b_h)


@triton.jit(do_not_specialize=["lower_bound", "scale", "eps"])
def _kda_bwd_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    g_ptr,
    beta_ptr,
    A_log_ptr,
    dt_bias_ptr,
    do_ptr,
    dht_ptr,
    ckpt_ptr,
    ckpt_off_ptr,
    scratch_ptr,
    cu_ptr,
    dq_ptr,
    dk_ptr,
    dgk_ptr,
    dbeta_ptr,
    dv_ptr,
    dh0_ptr,
    lower_bound,
    scale,
    eps,
    T,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BV: tl.constexpr,
    NV: tl.constexpr,
    CKPT: tl.constexpr,
    GATE_MODE: tl.constexpr,
    USE_L2NORM: tl.constexpr,
    HAS_DH0: tl.constexpr,
):
    """Reverse scan. Partial (per V tile) grads of qs, kn, gk and beta are
    written to ``[NV, T, HV, K]`` / ``[NV, T, HV]``; ``dv`` is complete."""
    i_v = tl.program_id(0)
    i_nh = tl.program_id(1)
    i_n = i_nh // HV
    i_hv = i_nh % HV
    i_h = i_hv // (HV // H)
    bos = tl.load(cu_ptr + i_n).to(tl.int64)
    eos = tl.load(cu_ptr + i_n + 1).to(tl.int64)
    o_k = tl.arange(0, K)
    o_v = i_v * BV + tl.arange(0, BV)
    tile = o_v[:, None] * K + o_k[None, :]
    c_base = tl.load(ckpt_off_ptr + i_n).to(tl.int64)
    pid = (i_nh * NV + i_v).to(tl.int64)
    s_base = scratch_ptr + pid * CKPT * BV * K
    s_tile = tl.arange(0, BV)[:, None] * K + o_k[None, :]

    # Always a real load (zeros are passed when there is no final-state grad): a
    # `tl.zeros` initialiser could change the loop-carried layout, see the forward.
    b_dh = tl.load(dht_ptr + (i_n * HV + i_hv) * V * K + tile)
    length = eos - bos
    n_chunks = (length + CKPT - 1) // CKPT
    for ci in range(0, n_chunks):
        c = n_chunks - 1 - ci
        t0 = bos + c * CKPT
        t1 = tl.minimum(t0 + CKPT, eos)
        # Recompute the chunk forward from its FP32 checkpoint, stashing the
        # state *before* each token.
        b_h = tl.load(ckpt_ptr + ((c_base + c) * HV + i_hv) * V * K + tile)
        for t in range(t0, t1):
            tl.store(s_base + (t - t0) * BV * K + s_tile, b_h)
            b_q, b_k, b_v, b_decay, b_beta = _kda_token_inputs(
                q_ptr, k_ptr, v_ptr, g_ptr, beta_ptr, A_log_ptr, dt_bias_ptr,
                t, i_h, i_hv, o_k, o_v, lower_bound, scale, eps,
                H, HV, K, V, GATE_MODE, USE_L2NORM,
            )  # fmt: skip
            _, _, _, b_h = _kda_state_step(b_h, b_k, b_v, b_decay, b_beta)
        tl.debug_barrier()
        for ti in range(0, t1 - t0):
            t = t1 - 1 - ti
            b_hp = tl.load(s_base + (t - t0) * BV * K + s_tile)
            b_q, b_k, b_v, b_decay, b_beta = _kda_token_inputs(
                q_ptr, k_ptr, v_ptr, g_ptr, beta_ptr, A_log_ptr, dt_bias_ptr,
                t, i_h, i_hv, o_k, o_v, lower_bound, scale, eps,
                H, HV, K, V, GATE_MODE, USE_L2NORM,
            )  # fmt: skip
            b_hd, b_u, b_w, b_hn = _kda_state_step(b_hp, b_k, b_v, b_decay, b_beta)
            b_do = tl.load(do_ptr + (t * HV + i_hv) * V + o_v).to(tl.float32)
            # o = h_new @ qs
            b_dh += b_do[:, None] * b_q[None, :]
            b_dq = tl.sum(b_hn * b_do[:, None], 0)
            # h_new = h_dec + w k^T
            b_dw = tl.sum(b_dh * b_k[None, :], 1)
            b_dvv = b_beta * b_dw
            b_du = -b_dvv
            b_dk = tl.sum(b_dh * b_w[:, None] + b_hd * b_du[:, None], 0)
            b_dbeta = tl.sum(b_dw * (b_v - b_u), 0)
            # u = h_dec @ k
            b_dhd = b_dh + b_du[:, None] * b_k[None, :]
            # h_dec = h_prev * exp(gk)  =>  d gk = sum_v(d h_dec * h_dec)
            b_dgk = tl.sum(b_dhd * b_hd, 0)
            b_dh = b_dhd * b_decay[None, :]
            part = ((i_v * T + t) * HV + i_hv) * K + o_k
            tl.store(dq_ptr + part, b_dq)
            tl.store(dk_ptr + part, b_dk)
            tl.store(dgk_ptr + part, b_dgk)
            tl.store(dbeta_ptr + (i_v * T + t) * HV + i_hv, b_dbeta)
            tl.store(dv_ptr + (t * HV + i_hv) * V + o_v, b_dvv)
        tl.debug_barrier()
    if HAS_DH0:
        tl.store(dh0_ptr + (i_n * HV + i_hv) * V * K + tile, b_dh)


def _gate_mode_id(gate_mode: str) -> int:
    return _GATE_LOWER_BOUND_SIGMOID if gate_mode == "lower_bound_sigmoid" else _GATE_SOFTPLUS


def kda_recurrent_fwd_triton(
    q, k, v, g, beta, A_log, dt_bias, cu_seqlens, *, contract, out_dtype,
    h0=None, h0_idx=None, ht=None, ht_idx=None, ckpt=None, ckpt_offsets=None, ckpt_interval=64,
):  # fmt: skip
    """Launch the forward; see ``rl_engine.ops.linear_attn.kda`` for the API."""
    T, H, K = q.shape
    HV, V = v.shape[1], v.shape[2]
    if V % TRITON_KDA_BV or K & (K - 1):
        raise ValueError(f"Triton KDA needs V % {TRITON_KDA_BV} == 0 and power-of-two K")
    N = cu_seqlens.numel() - 1
    o = torch.empty((T, HV, V), dtype=out_dtype, device=q.device)
    dummy = torch.empty(1, dtype=torch.float32, device=q.device)
    dummy_i = torch.empty(1, dtype=torch.int32, device=q.device)
    grid = (V // TRITON_KDA_BV, N * HV)
    _kda_fwd_kernel[grid](
        q, k, v, g, beta, A_log, dt_bias, o,
        dummy if h0 is None else h0,
        torch.full((N,), -1, dtype=torch.int64, device=q.device) if h0 is None else h0_idx,
        dummy if ht is None else ht, dummy_i if ht_idx is None else ht_idx,
        dummy if ckpt is None else ckpt, dummy_i if ckpt_offsets is None else ckpt_offsets,
        cu_seqlens,
        float(contract.lower_bound or 0.0), contract.resolved_scale, contract.l2norm_eps,
        H=H, HV=HV, K=K, V=V, BV=TRITON_KDA_BV, CKPT=ckpt_interval,
        GATE_MODE=_gate_mode_id(contract.gate_mode), USE_L2NORM=contract.use_qk_l2norm,
        HAS_HT=ht is not None, SAVE_CKPT=ckpt is not None,
        num_warps=TRITON_KDA_NUM_WARPS, num_stages=1, enable_fp_fusion=False,
    )  # fmt: skip
    return o


def kda_recurrent_bwd_triton(
    q, k, v, g, beta, A_log, dt_bias, do, cu_seqlens, ckpt, ckpt_offsets, *, contract,
    ckpt_interval=64, dht=None, need_dh0=False,
):  # fmt: skip
    """Returns per-token grads w.r.t. ``(qs, kn, gk, sigmoid(beta), v)`` and ``dh0``.

    ``qs``/``kn``/``gk`` grads are per value head ``[T, HV, K]``; V-tile partials
    are summed in ascending tile order here, never with atomics.
    """
    T, H, K = q.shape
    HV, V = v.shape[1], v.shape[2]
    N = cu_seqlens.numel() - 1
    BV = TRITON_KDA_BV
    NV = V // BV
    dev = q.device
    f32 = torch.float32
    dq_p = torch.empty((NV, T, HV, K), dtype=f32, device=dev)
    dk_p = torch.empty_like(dq_p)
    dgk_p = torch.empty_like(dq_p)
    dbeta_p = torch.empty((NV, T, HV), dtype=f32, device=dev)
    dv = torch.empty((T, HV, V), dtype=f32, device=dev)
    dh0 = torch.empty((N, HV, V, K), dtype=f32, device=dev) if need_dh0 else None
    scratch = torch.empty((N * HV * NV, ckpt_interval, BV, K), dtype=f32, device=dev)
    dummy = torch.empty(1, dtype=f32, device=dev)
    dht_buf = torch.zeros((N, HV, V, K), dtype=f32, device=dev) if dht is None else dht.contiguous()
    _kda_bwd_kernel[(NV, N * HV)](
        q, k, v, g, beta, A_log, dt_bias, do.contiguous(),
        dht_buf, ckpt, ckpt_offsets, scratch, cu_seqlens,
        dq_p, dk_p, dgk_p, dbeta_p, dv, dummy if dh0 is None else dh0,
        float(contract.lower_bound or 0.0), contract.resolved_scale, contract.l2norm_eps, T,
        H=H, HV=HV, K=K, V=V, BV=BV, NV=NV, CKPT=ckpt_interval,
        GATE_MODE=_gate_mode_id(contract.gate_mode), USE_L2NORM=contract.use_qk_l2norm,
        HAS_DH0=need_dh0,
        num_warps=TRITON_KDA_NUM_WARPS, num_stages=1, enable_fp_fusion=False,
    )  # fmt: skip
    dqs, dkn, dgk, dbeta = dq_p[0].clone(), dk_p[0].clone(), dgk_p[0].clone(), dbeta_p[0].clone()
    for i in range(1, NV):
        dqs += dq_p[i]
        dkn += dk_p[i]
        dgk += dgk_p[i]
        dbeta += dbeta_p[i]
    return dqs, dkn, dgk, dbeta, dv, dh0
