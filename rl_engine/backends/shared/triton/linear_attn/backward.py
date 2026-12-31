# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Triton ports of the Gated DeltaNet backward (RFC #954 row 21).

Same contracts and formulas as ``rl_engine.backends.cuda.linear_attn.backward`` (documented in
``docs/operators/gdn-backward.md``): FP32 arithmetic, the gradient of every dtype rounding is the
identity, no atomics, one fixed order per sum. The L2 norm and recurrence backward reduce in the
order of the CUDA kernels with explicit round-to-nearest operations: the 32-lane fold and butterfly
for the L2 norm and the replay, ascending left folds over the key columns and over the value rows
for the gradients. A ``tl.sum`` only selects one index or adds two elements, so the bits do not
depend on the warp count. The L2 bits equal the CUDA bits; the recurrence bits do where ``tl.exp``
equals ``expf``. The conv and the gates fold in ascending token order; their FMA contraction is not
pinned.
"""

from __future__ import annotations

from typing import Any

import torch

try:
    import triton
    import triton.language as tl
    from triton.language.extra import libdevice

    _TRITON_AVAILABLE = True
except ImportError:  # pragma: no cover - Triton is optional
    _TRITON_AVAILABLE = False

from rl_engine.backends.cuda.linear_attn.causal_conv1d import (
    prepare_packed_arguments,
    validate_conv_bias,
)
from rl_engine.backends.cuda.linear_attn.gates_l2norm import validate_gates_l2norm_arguments
from rl_engine.backends.cuda.linear_attn.recurrence import (
    GdnCheckpoints,
    validate_checkpoints,
    validate_recurrence_arguments,
)

BACKWARD_BACKEND_ID = "rlkernel.gdn_backward.triton.v1"

if _TRITON_AVAILABLE:
    from rl_engine.backends.shared.triton.linear_attn.recurrence import declared_sum

    # ---- conv -------------------------------------------------------------------------

    @triton.jit
    def _window(X, STATE, slot, start, pos, offs, mask, k: tl.constexpr, WIDTH: tl.constexpr, DIM):
        tail: tl.constexpr = WIDTH - 1
        cache_dtype = STATE.dtype.element_ty
        v = pos + k
        from_state = v < tail
        cached = tl.load(STATE + (slot * DIM + offs) * tail + v, mask=mask & from_state, other=0.0)
        token = tl.load(X + (start + v - tail) * DIM + offs, mask=mask & (v >= tail), other=0.0).to(
            cache_dtype
        )
        return tl.where(from_state, cached, token).to(tl.float32)

    @triton.jit
    def _conv_dacc_kernel(
        X,
        W,
        BIAS,
        STATE,
        DOUT,
        DACC,
        TOKEN_START,
        TOKEN_SLOT,
        DIM,
        WIDTH: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        SILU: tl.constexpr,
        PRODUCT: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        t = tl.program_id(0).to(tl.int64)
        offs = tl.program_id(1).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        mask = offs < DIM
        start = tl.load(TOKEN_START + t).to(tl.int64)
        slot = tl.load(TOKEN_SLOT + t).to(tl.int64)
        pos = t - start
        acc = tl.zeros([BLOCK], dtype=tl.float32)
        if HAS_BIAS:
            acc = libdevice.add_rn(acc, tl.load(BIAS + offs, mask=mask, other=0.0).to(tl.float32))
        for k in tl.static_range(WIDTH):
            win = _window(X, STATE, slot, start, pos, offs, mask, k, WIDTH, DIM)
            wk = tl.load(W + offs * WIDTH + k, mask=mask, other=0.0).to(tl.float32)
            prod = libdevice.mul_rn(win, wk)
            if PRODUCT == 1:
                prod = prod.to(tl.bfloat16).to(tl.float32)
            elif PRODUCT == 2:
                prod = prod.to(tl.float16).to(tl.float32)
            acc = libdevice.add_rn(acc, prod)
        d = tl.load(DOUT + t * DIM + offs, mask=mask, other=0.0).to(tl.float32)
        if SILU:
            s = tl.math.div_rn(1.0, 1.0 + tl.exp(-acc))
            d = d * (s * (1.0 + acc * (1.0 - s)))
        tl.store(DACC + t * DIM + offs, d, mask=mask)

    @triton.jit
    def _conv_dx_kernel(
        W,
        DACC,
        DNEW,
        DX,
        TOKEN_START,
        TOKEN_LEN,
        TOKEN_SLOT,
        DIM,
        WIDTH: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        t = tl.program_id(0).to(tl.int64)
        offs = tl.program_id(1).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        mask = offs < DIM
        start = tl.load(TOKEN_START + t).to(tl.int64)
        length = tl.load(TOKEN_LEN + t).to(tl.int64)
        slot = tl.load(TOKEN_SLOT + t).to(tl.int64)
        pos = t - start
        tail: tl.constexpr = WIDTH - 1
        acc = tl.zeros([BLOCK], dtype=tl.float32)
        for j in tl.static_range(WIDTH):
            valid = pos + j < length
            d = tl.load(DACC + (t + j) * DIM + offs, mask=mask & valid, other=0.0)
            wk = tl.load(W + offs * WIDTH + (WIDTH - 1 - j), mask=mask, other=0.0).to(tl.float32)
            acc = acc + d * wk
        j_state = tail + pos - length
        has_state = (j_state >= 0) & (j_state < tail)
        pass_through = tl.load(
            DNEW + (slot * DIM + offs) * tail + j_state, mask=mask & has_state, other=0.0
        )
        acc = acc + pass_through
        tl.store(DX + t * DIM + offs, acc.to(DX.dtype.element_ty), mask=mask)

    @triton.jit
    def _conv_dstate_kernel(
        W,
        DACC,
        DNEW,
        DSTATE,
        CU,
        SLOTS,
        DIM,
        WIDTH: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        seq = tl.program_id(0)
        offs = tl.program_id(1).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        mask = offs < DIM
        start = tl.load(CU + seq).to(tl.int64)
        length = tl.load(CU + seq + 1).to(tl.int64) - start
        slot = tl.load(SLOTS + seq).to(tl.int64)
        tail: tl.constexpr = WIDTH - 1
        touched = mask & (length > 0)
        for v in tl.static_range(tail):
            acc = tl.zeros([BLOCK], dtype=tl.float32)
            for k in tl.static_range(WIDTH):
                p = v - k
                valid = (p >= 0) & (p < length)
                d = tl.load(DACC + (start + p) * DIM + offs, mask=touched & valid, other=0.0)
                wk = tl.load(W + offs * WIDTH + k, mask=mask, other=0.0).to(tl.float32)
                acc = acc + d * wk
            j = v - length
            has_state = (j >= 0) & (j < tail)
            pass_through = tl.load(
                DNEW + (slot * DIM + offs) * tail + j, mask=touched & has_state, other=0.0
            )
            acc = acc + pass_through
            tl.store(
                DSTATE + (slot * DIM + offs) * tail + v,
                acc.to(DSTATE.dtype.element_ty),
                mask=touched,
            )

    @triton.jit
    def _conv_dweight_kernel(
        X,
        STATE,
        DACC,
        DW,
        DB,
        TOKEN_START,
        TOKEN_SLOT,
        TOKENS,
        DIM,
        WIDTH: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        mask = offs < DIM
        db = tl.zeros([BLOCK], dtype=tl.float32)
        for k in tl.static_range(WIDTH):
            dwk = tl.zeros([BLOCK], dtype=tl.float32)
            for t in range(0, TOKENS):
                start = tl.load(TOKEN_START + t).to(tl.int64)
                slot = tl.load(TOKEN_SLOT + t).to(tl.int64)
                d = tl.load(DACC + t * DIM + offs, mask=mask, other=0.0)
                win = _window(X, STATE, slot, start, t - start, offs, mask, k, WIDTH, DIM)
                dwk = dwk + d * win
            tl.store(DW + offs * WIDTH + k, dwk, mask=mask)
        for t in range(0, TOKENS):
            db = db + tl.load(DACC + t * DIM + offs, mask=mask, other=0.0)
        tl.store(DB + offs, db, mask=mask)

    # ---- gates and L2 ---------------------------------------------------------------------

    @triton.jit
    def _l2_backward_kernel(
        QKV,
        DQ,
        DK,
        DQKV,
        HEADS: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        ROW_STRIDE,
        SCALE,
        NORMALIZE: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        t = row // (2 * HEADS)
        r = row % (2 * HEADS)
        is_k = r >= HEADS
        h = tl.where(is_k, r - HEADS, r)
        TILES: tl.constexpr = HEAD_DIM // 32
        tile = tl.arange(0, TILES)
        offs = tile[:, None] * 32 + tl.arange(0, 32)[None, :]  # [TILES, 32]
        base = t * ROW_STRIDE + tl.where(is_k, HEADS * HEAD_DIM, 0) + h * HEAD_DIM
        src = (t * HEADS + h) * HEAD_DIM + offs
        dy = tl.where(is_k, tl.load(DK + src), libdevice.mul_rn(tl.load(DQ + src), SCALE))
        if NORMALIZE:
            x = tl.load(QKV + base + offs).to(tl.float32)
            sq = declared_sum(libdevice.mul_rn(x, x)[:, None, :], tile, TILES, 1, 32)
            dot = declared_sum(libdevice.mul_rn(dy, x)[:, None, :], tile, TILES, 1, 32)
            n = tl.sqrt_rn(libdevice.add_rn(sq, 1e-6))
            n3 = libdevice.mul_rn(libdevice.mul_rn(n, n), n)
            coeff = tl.math.div_rn(dot, n3)[:, None]
            out = libdevice.sub_rn(tl.math.div_rn(dy, n[:, None]), libdevice.mul_rn(x, coeff))
        else:
            out = dy
        tl.store(DQKV + base + offs, out.to(DQKV.dtype.element_ty))

    @triton.jit
    def _gates_backward_kernel(
        A,
        B,
        A_LOG,
        DT_BIAS,
        DG,
        DBETA,
        DA,
        DB,
        DA_ROWS,
        DDT_ROWS,
        N,
        HV: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        mask = offs < N
        h = offs % HV
        x = tl.load(A + offs, mask=mask, other=0.0).to(tl.float32) + tl.load(
            DT_BIAS + h, mask=mask, other=0.0
        ).to(tl.float32)
        big = x > 20.0
        # not tl.minimum: it would turn a NaN into 20 and hide it
        sp = tl.where(big, x, libdevice.log1p(tl.exp(tl.where(big, 0.0, x))))
        sig = tl.math.div_rn(1.0, 1.0 + tl.exp(-x))
        neg_decay = -tl.exp(tl.load(A_LOG + h, mask=mask, other=0.0).to(tl.float32))
        dg = tl.load(DG + offs, mask=mask, other=0.0)
        dxs = dg * neg_decay * tl.where(big, 1.0, sig)
        tl.store(DA + offs, dxs.to(DA.dtype.element_ty), mask=mask)
        tl.store(DDT_ROWS + offs, dxs, mask=mask)
        tl.store(DA_ROWS + offs, dg * (neg_decay * sp), mask=mask)
        bv = tl.load(B + offs, mask=mask, other=0.0).to(tl.float32)
        beta = tl.math.div_rn(1.0, 1.0 + tl.exp(-bv))
        dbeta = tl.load(DBETA + offs, mask=mask, other=0.0)
        tl.store(DB + offs, (dbeta * (beta * (1.0 - beta))).to(DB.dtype.element_ty), mask=mask)

    @triton.jit
    def _fold_tokens_kernel(ROWS, OUT, TOKENS, HV: tl.constexpr, BLOCK: tl.constexpr):
        offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        mask = offs < HV
        acc = tl.zeros([BLOCK], dtype=tl.float32)
        for t in range(0, TOKENS):
            acc = acc + tl.load(ROWS + t * HV + offs, mask=mask, other=0.0)
        tl.store(OUT + offs, acc, mask=mask)

    # ---- recurrence ------------------------------------------------------------------

    @triton.jit
    def _ascending_sum(acc, x, lo, LO: tl.constexpr):  # acc [ROWS], x [LO, ROWS] -> [ROWS]
        """Continue the left fold ``acc`` of every row over the next ``LO`` columns, ascending.

        The ``tl.sum`` only selects column ``j``: the other terms are -0.0, the exact identity of
        FP32 addition.
        """
        for j in tl.static_range(LO):
            acc = libdevice.add_rn(acc, tl.sum(tl.where(lo[:, None] == j, x, -0.0), axis=0))
        return acc

    @triton.jit
    def _recurrence_bwd_kernel(
        Q,
        K_,
        V,
        G,
        BETA,
        DOUT,
        CKPT,
        CU,
        SLOTS,
        SCR_S,
        SCR_A,
        SCR_R,
        DQ,
        DK,
        DV,
        DG_FOLD,
        DBETA,
        DSTATE,
        NCHUNKS,
        INTERVAL: tl.constexpr,
        HEADS: tl.constexpr,
        HV: tl.constexpr,
        DIM: tl.constexpr,
        LANES: tl.constexpr,
    ):
        hv = tl.program_id(0)
        seq = tl.program_id(1)
        start = tl.load(CU + seq)
        end = tl.load(CU + seq + 1)
        if end > start:
            slot = tl.load(SLOTS + seq).to(tl.int64)
            rows = tl.arange(0, DIM)  # value rows: V == K == DIM
            cols = tl.arange(0, DIM)
            head = hv // (HV // HEADS)
            # replay layout of the columns: [TILES, LANES], as in the forward
            TILES: tl.constexpr = DIM // LANES
            tile = tl.arange(0, TILES)
            tcols = tile[:, None] * LANES + tl.arange(0, LANES)[None, :]
            # The reverse pass takes LO columns at a time and updates the state gradient in place.
            # That needs one thread per element of a [LO, DIM] tile: 32 * num_warps <= LO * DIM.
            LO: tl.constexpr = 8
            lo = tl.arange(0, LO)
            dbase = (slot * HV + hv) * DIM
            length = end - start
            nch = (length + INTERVAL - 1) // INTERVAL
            prog = seq.to(tl.int64) * HV + hv
            blk = prog * INTERVAL
            # one token: [DIM, DIM] terms of dq, the same for dk, then ddecay[DIM] and dbeta[DIM]
            RED_Q = SCR_R + prog * (2 * DIM * DIM + 2 * DIM)
            RED_K = RED_Q + DIM * DIM
            RED_S = RED_K + DIM * DIM
            for cj in range(0, nch):
                ci = nch - 1 - cj
                c0 = ci * INTERVAL
                n = tl.minimum(length - c0, INTERVAL)
                cb = ((seq.to(tl.int64) * NCHUNKS + ci) * HV + hv) * DIM
                S = tl.load(CKPT + (cb + rows[None, :, None]) * DIM + tcols[:, None, :]).to(
                    tl.float32
                )
                # replay the forward of this chunk (the arithmetic of _recurrence_kernel), keeping
                # the state before every token
                for ti in range(0, n):
                    t = tl.cast(start + c0 + ti, tl.int64)
                    decay = tl.exp(tl.load(G + t * HV + hv))
                    b = tl.load(BETA + t * HV + hv)
                    vv = tl.load(V + (t * HV + hv) * DIM + rows).to(tl.float32)
                    kt = tl.load(K_ + (t * HEADS + head) * DIM + tcols)[:, None, :]
                    soffs = ((blk + ti) * DIM + rows[None, :, None]) * DIM + tcols[:, None, :]
                    tl.store(SCR_S + soffs, S)
                    D = libdevice.mul_rn(S, decay)
                    a = declared_sum(libdevice.mul_rn(D, kt), tile, TILES, DIM, LANES)
                    tl.store(SCR_A + (blk + ti) * DIM + rows, a)
                    delta = libdevice.mul_rn(libdevice.sub_rn(vv, a), b)
                    U = libdevice.add_rn(D, libdevice.mul_rn(delta[None, :, None], kt))
                    S = U.to(CKPT.dtype.element_ty).to(tl.float32)
                tl.debug_barrier()
                for tj in range(0, n):
                    ti = n - 1 - tj
                    t = tl.cast(start + c0 + ti, tl.int64)
                    decay = tl.exp(tl.load(G + t * HV + hv))
                    b = tl.load(BETA + t * HV + hv)
                    vv = tl.load(V + (t * HV + hv) * DIM + rows).to(tl.float32)
                    dO = tl.load(DOUT + (t * HV + hv) * DIM + rows).to(tl.float32)
                    a = tl.load(SCR_A + (blk + ti) * DIM + rows)
                    va = libdevice.sub_rn(vv, a)
                    delta = libdevice.mul_rn(va, b)
                    kbase = (t * HEADS + head) * DIM
                    ddelta = tl.full([DIM], -0.0, tl.float32)  # -0.0 + x is x
                    for i in range(0, DIM // LO):
                        c = i * LO + lo
                        kk = tl.load(K_ + kbase + c)[:, None]
                        qq = tl.load(Q + kbase + c)[:, None]
                        dS = tl.load(DSTATE + (dbase + rows[None, :]) * DIM + c[:, None])
                        dU = libdevice.add_rn(dS, libdevice.mul_rn(dO[None, :], qq))
                        ddelta = _ascending_sum(ddelta, libdevice.mul_rn(dU, kk), lo, LO)
                    dv = libdevice.mul_rn(ddelta, b)
                    da = -dv
                    tl.store(DV + (t * HV + hv) * DIM + rows, dv)
                    ddecay = tl.full([DIM], -0.0, tl.float32)
                    for i in range(0, DIM // LO):
                        c = i * LO + lo
                        kk = tl.load(K_ + kbase + c)[:, None]
                        qq = tl.load(Q + kbase + c)[:, None]
                        dS = tl.load(DSTATE + (dbase + rows[None, :]) * DIM + c[:, None])
                        Sp = tl.load(SCR_S + ((blk + ti) * DIM + rows[None, :]) * DIM + c[:, None])
                        D = libdevice.mul_rn(Sp, decay)
                        U = libdevice.add_rn(D, libdevice.mul_rn(delta[None, :], kk))
                        dU = libdevice.add_rn(dS, libdevice.mul_rn(dO[None, :], qq))
                        dD = libdevice.add_rn(dU, libdevice.mul_rn(da[None, :], kk))
                        ddecay = _ascending_sum(ddecay, libdevice.mul_rn(dD, Sp), lo, LO)
                        tl.store(
                            DSTATE + (dbase + rows[None, :]) * DIM + c[:, None],
                            libdevice.mul_rn(dD, decay),
                        )
                        # terms of the row folds, stored [row, column]
                        red = rows[None, :] * DIM + c[:, None]
                        tl.store(RED_Q + red, libdevice.mul_rn(dO[None, :], U))
                        dk_term = libdevice.add_rn(
                            libdevice.mul_rn(dU, delta[None, :]), libdevice.mul_rn(da[None, :], D)
                        )
                        tl.store(RED_K + red, dk_term)
                    tl.store(RED_S + rows, ddecay)
                    tl.store(RED_S + DIM + rows, libdevice.mul_rn(ddelta, va))
                    tl.debug_barrier()
                    dq = tl.full([DIM], -0.0, tl.float32)
                    dk = tl.full([DIM], -0.0, tl.float32)
                    dg = -0.0
                    dbeta = -0.0
                    for r0 in range(0, DIM, 16):
                        for j in tl.static_range(16):
                            r = r0 + j
                            dq = libdevice.add_rn(dq, tl.load(RED_Q + r * DIM + cols))
                            dk = libdevice.add_rn(dk, tl.load(RED_K + r * DIM + cols))
                            dg = libdevice.add_rn(dg, tl.load(RED_S + r))
                            dbeta = libdevice.add_rn(dbeta, tl.load(RED_S + DIM + r))
                    tl.store(DQ + (t * HV + hv) * DIM + cols, dq)
                    tl.store(DK + (t * HV + hv) * DIM + cols, dk)
                    tl.store(DG_FOLD + t * HV + hv, dg)
                    tl.store(DBETA + t * HV + hv, dbeta)
                    tl.debug_barrier()


def _check() -> None:
    if not _TRITON_AVAILABLE:
        raise RuntimeError("Triton is not available")


def _token_maps(cu32: torch.Tensor, slots64: torch.Tensor, tokens: int):
    lengths = cu32[1:] - cu32[:-1]
    start = torch.repeat_interleave(cu32[:-1], lengths, output_size=tokens)
    length = torch.repeat_interleave(lengths, lengths, output_size=tokens)
    slot = torch.repeat_interleave(slots64, lengths, output_size=tokens)
    return start, length, slot


def gdn_conv_backward_triton(
    x: torch.Tensor,
    weight: torch.Tensor,
    state: torch.Tensor,
    cu_seqlens: torch.Tensor,
    slots: torch.Tensor,
    dout: torch.Tensor,
    *,
    bias: torch.Tensor | None = None,
    activation: str | None = "silu",
    dnew_state: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor]:
    """Return ``(dx, dweight, dbias | None, dstate)`` for ``causal_conv1d_packed_triton``."""
    _check()
    if activation not in (None, "silu", "swish"):
        raise ValueError(f"activation must be None, 'silu' or 'swish', got {activation!r}")
    cu32, slots64 = prepare_packed_arguments(x, weight, state, cu_seqlens, slots)
    validate_conv_bias(bias, weight, x)
    if bias is not None:
        bias = bias.contiguous()
    if (
        dout.shape != x.shape
        or dout.dtype != x.dtype
        or dout.device != x.device
        or not dout.is_contiguous()
    ):
        raise ValueError("dout must be contiguous and match x")
    if dnew_state is not None and (
        dnew_state.shape != state.shape or dnew_state.device != state.device
    ):
        raise ValueError("dnew_state must match the state bank")
    tokens, dim = x.shape
    width = weight.shape[1]
    dnew = (
        torch.zeros(state.shape, dtype=torch.float32, device=x.device)
        if dnew_state is None
        else dnew_state.to(torch.float32).contiguous()
    )
    dx = torch.zeros_like(x)
    dstate = dnew.to(state.dtype).clone()  # untouched slots pass the gradient through
    dweight = torch.zeros(weight.shape, dtype=torch.float32, device=x.device)
    dbias = torch.zeros(dim, dtype=torch.float32, device=x.device)
    promoted = torch.promote_types(state.dtype, weight.dtype)
    product = {torch.bfloat16: 1, torch.float16: 2}.get(promoted, 0)
    block = 256
    grid_c = triton.cdiv(dim, block)
    with torch.get_device_module(x.device).device(x.device):  # not the caller's GPU
        if tokens:
            start, length, slot = _token_maps(cu32, slots64, tokens)
            dacc = torch.empty(tokens, dim, dtype=torch.float32, device=x.device)
            _conv_dacc_kernel[(tokens, grid_c)](
                x,
                weight,
                bias if bias is not None else weight,
                state,
                dout,
                dacc,
                start,
                slot,
                dim,
                WIDTH=width,
                HAS_BIAS=bias is not None,
                SILU=activation is not None,
                PRODUCT=product,
                BLOCK=block,
            )
            _conv_dx_kernel[(tokens, grid_c)](
                weight, dacc, dnew, dx, start, length, slot, dim, WIDTH=width, BLOCK=block
            )
            _conv_dstate_kernel[(slots64.numel(), grid_c)](
                weight, dacc, dnew, dstate, cu32, slots64, dim, WIDTH=width, BLOCK=block
            )
            _conv_dweight_kernel[(grid_c,)](
                x, state, dacc, dweight, dbias, start, slot, tokens, dim, WIDTH=width, BLOCK=block
            )
    return (
        dx,
        dweight.to(weight.dtype),
        (dbias.to(weight.dtype) if bias is not None else None),
        dstate,
    )


def gdn_gates_l2norm_backward_triton(
    mixed_qkv: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    dq: torch.Tensor,
    dk: torch.Tensor,
    dg: torch.Tensor,
    dbeta: torch.Tensor,
    *,
    num_k_heads: int,
    head_dim: int,
    scale: float,
    use_qk_l2norm: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return ``(dqkv, da, db, dA_log, ddt_bias)``; the v segment of ``dqkv`` stays zero."""
    _check()
    validate_gates_l2norm_arguments(mixed_qkv, a, b, A_log, dt_bias, num_k_heads, head_dim)
    if head_dim & (head_dim - 1):
        raise ValueError("the Triton port needs a power-of-two head_dim")
    tokens, hv = a.shape
    for name, tensor, shape in (
        ("dq", dq, (tokens, num_k_heads, head_dim)),
        ("dk", dk, (tokens, num_k_heads, head_dim)),
        ("dg", dg, (tokens, hv)),
        ("dbeta", dbeta, (tokens, hv)),
    ):
        if (
            tensor.shape != shape
            or tensor.dtype != torch.float32
            or tensor.device != mixed_qkv.device
            or not tensor.is_contiguous()
        ):
            raise ValueError(f"{name} must be contiguous FP32 {shape} on the input device")
    dqkv = torch.zeros_like(mixed_qkv)
    da = torch.empty_like(a)
    db = torch.empty_like(b)
    f32 = {"dtype": torch.float32, "device": a.device}
    dA_rows = torch.empty(tokens, hv, **f32)
    ddt_rows = torch.empty(tokens, hv, **f32)
    dA_log = torch.zeros(hv, **f32)
    ddt_bias = torch.zeros(hv, **f32)
    with torch.get_device_module(mixed_qkv.device).device(mixed_qkv.device):  # not the caller's GPU
        if tokens:
            _l2_backward_kernel[(tokens * 2 * num_k_heads,)](
                mixed_qkv,
                dq,
                dk,
                dqkv,
                num_k_heads,
                head_dim,
                mixed_qkv.shape[1],
                float(scale),
                use_qk_l2norm,
                num_warps=1,  # speed only: the 32 lanes of the fold are one warp
            )
            _gates_backward_kernel[(triton.cdiv(tokens * hv, 256),)](
                a,
                b,
                A_log.contiguous(),  # read as plain [HV] vectors
                dt_bias.contiguous(),
                dg,
                dbeta,
                da,
                db,
                dA_rows,
                ddt_rows,
                tokens * hv,
                hv,
                BLOCK=256,
            )
            heads_grid = (triton.cdiv(hv, 64),)  # one program per 64 value heads
            _fold_tokens_kernel[heads_grid](dA_rows, dA_log, tokens, hv, BLOCK=64)
            _fold_tokens_kernel[heads_grid](ddt_rows, ddt_bias, tokens, hv, BLOCK=64)
    return dqkv, da, db, dA_log.to(A_log.dtype), ddt_bias.to(dt_bias.dtype)


def gdn_recurrence_backward_triton(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    state: torch.Tensor,
    cu_seqlens: torch.Tensor,
    slots: torch.Tensor,
    ckpt: GdnCheckpoints,
    dout: torch.Tensor,
    *,
    dnew_state: torch.Tensor | None = None,
) -> tuple[torch.Tensor, ...]:
    """Return ``(dq, dk, dv, dg, dbeta, dstate)`` of ``gdn_recurrence_with_checkpoints_triton``."""
    _check()
    cu32, slots64 = validate_recurrence_arguments(q, k, v, g, beta, state, cu_seqlens, slots)
    if dout.shape != v.shape or dout.device != v.device:
        raise ValueError("dout must match the output shape [T, HV, V]")
    if dnew_state is not None and (
        dnew_state.shape != state.shape or dnew_state.device != state.device
    ):
        raise ValueError("dnew_state must match the state bank")
    tokens, heads, dim = q.shape
    hv = v.shape[1]
    if dim & (dim - 1) or dim < 16:
        raise ValueError("the Triton port needs a power-of-two head dim of at least 16")
    validate_checkpoints(ckpt, state, cu32)
    interval = ckpt.interval
    dout = dout.contiguous()
    dnew = (
        torch.zeros(state.shape, dtype=torch.float32, device=state.device)
        if dnew_state is None
        else dnew_state.to(torch.float32).contiguous()
    )
    f32: dict[str, Any] = {"dtype": torch.float32, "device": q.device}
    dstate = dnew.clone()
    dv = torch.empty(v.shape, **f32)
    dq_hv = torch.empty(tokens, hv, dim, **f32)
    dk_hv = torch.empty(tokens, hv, dim, **f32)
    dg = torch.empty(tokens, hv, **f32)
    dbeta = torch.empty(tokens, hv, **f32)
    with torch.get_device_module(q.device).device(q.device):  # not the caller's GPU
        if tokens and slots64.numel():
            programs = slots64.numel() * hv
            scr_s = torch.empty(programs * interval * dim * dim, **f32)
            scr_a = torch.empty(programs * interval * dim, **f32)
            scr_r = torch.empty(programs * (2 * dim * dim + 2 * dim), **f32)
            _recurrence_bwd_kernel[(hv, slots64.numel())](
                q,
                k,
                v,
                g,
                beta,
                dout,
                ckpt.states,
                cu32,
                slots64,
                scr_s,
                scr_a,
                scr_r,
                dq_hv,
                dk_hv,
                dv,
                dg,
                dbeta,
                dstate,
                ckpt.states.shape[1],
                INTERVAL=interval,
                HEADS=heads,
                HV=hv,
                DIM=dim,
                LANES=min(dim, 32),
                num_warps=min(dim // 16, 8),  # speed only
            )

    def group_sum(x: torch.Tensor) -> torch.Tensor:
        x = x.view(tokens, heads, hv // heads, dim)
        total = x[:, :, 0]
        for j in range(1, x.shape[2]):  # ascending value heads of one q/k head
            total = total + x[:, :, j]
        return total.contiguous()

    return (
        group_sum(dq_hv),
        group_sum(dk_hv),
        dv.to(v.dtype),
        dg * torch.exp(g),
        dbeta,
        dstate.to(state.dtype),
    )
