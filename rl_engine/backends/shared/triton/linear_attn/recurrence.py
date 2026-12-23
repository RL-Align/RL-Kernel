# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Triton port of the Gated DeltaNet token-serial recurrence (RFC #954 row 20).

Same contract as ``rl_engine.backends.cuda.linear_attn.recurrence``: FP32 arithmetic,
the state rounded to its dtype after every token, a token's result depending only on earlier
tokens of its sequence. ``tl.sum`` and ``tl.exp`` have their own order and last-bit behavior,
so the bits are not equal to the CUDA path; the port is held to the FP32 golden and to its own
chunk / batch / slot invariance.
"""

from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl

    _TRITON_AVAILABLE = True
except ImportError:  # pragma: no cover - Triton is optional
    _TRITON_AVAILABLE = False

from rl_engine.backends.cuda.linear_attn.recurrence import (
    GdnCheckpoints,
    validate_recurrence_arguments,
)

RECURRENCE_BACKEND_ID = "rlkernel.gdn_recurrence_token_serial.triton.v1"

if _TRITON_AVAILABLE:

    @triton.jit
    def _recurrence_kernel(
        Q,
        K_,
        V,
        G,
        BETA,
        STATE,
        CU,
        SLOTS,
        OUT,
        NEW_STATE,
        CKPT,
        INTERVAL,
        NCHUNKS,
        HAS_CKPT: tl.constexpr,
        HEADS: tl.constexpr,
        HV: tl.constexpr,
        DIM: tl.constexpr,
        BV: tl.constexpr,
    ):
        vb = tl.program_id(0)
        hv = tl.program_id(1)
        seq = tl.program_id(2)
        start = tl.load(CU + seq)
        end = tl.load(CU + seq + 1)
        if end > start:
            slot = tl.load(SLOTS + seq).to(tl.int64)
            rows = vb * BV + tl.arange(0, BV)
            cols = tl.arange(0, DIM)
            head = hv // (HV // HEADS)
            offs = ((slot * HV + hv) * DIM + rows[:, None]) * DIM + cols[None, :]
            S = tl.load(STATE + offs).to(tl.float32)
            for t in range(start, end):
                t64 = tl.cast(t, tl.int64)
                if HAS_CKPT:
                    if (t - start) % INTERVAL == 0:
                        cb = (
                            (seq.to(tl.int64) * NCHUNKS + (t - start) // INTERVAL) * HV + hv
                        ) * DIM
                        coffs = (cb + rows[:, None]) * DIM + cols[None, :]
                        tl.store(CKPT + coffs, S.to(CKPT.dtype.element_ty))
                decay = tl.exp(tl.load(G + t64 * HV + hv))
                b = tl.load(BETA + t64 * HV + hv)
                vv = tl.load(V + (t64 * HV + hv) * DIM + rows).to(tl.float32)
                kk = tl.load(K_ + (t64 * HEADS + head) * DIM + cols)
                qq = tl.load(Q + (t64 * HEADS + head) * DIM + cols)
                D = S * decay
                delta = (vv - tl.sum(D * kk[None, :], axis=1)) * b
                U = D + delta[:, None] * kk[None, :]
                o = tl.sum(U * qq[None, :], axis=1)
                tl.store(OUT + (t64 * HV + hv) * DIM + rows, o.to(OUT.dtype.element_ty))
                S = U.to(NEW_STATE.dtype.element_ty).to(tl.float32)
            tl.store(NEW_STATE + offs, S.to(NEW_STATE.dtype.element_ty))


def _forward(q, k, v, g, beta, state, cu_seqlens, slots, out_fp32, interval):
    if not _TRITON_AVAILABLE:
        raise RuntimeError("Triton is not available")
    if not q.is_cuda:
        raise ValueError("q must be a CUDA tensor")
    cu32, slots64 = validate_recurrence_arguments(q, k, v, g, beta, state, cu_seqlens, slots)
    tokens, heads, dim = q.shape
    hv = v.shape[1]
    if dim & (dim - 1) or dim < 16:  # the kernel tiles the value rows in unmasked blocks of 16
        raise ValueError("the Triton port needs a power-of-two head dim of at least 16")
    out = torch.empty(v.shape, dtype=torch.float32 if out_fp32 else v.dtype, device=v.device)
    new_state = state.clone()
    nchunks = 0
    if interval:
        max_len = int((cu32[1:] - cu32[:-1]).max().item()) if slots64.numel() else 0
        nchunks = (max_len + interval - 1) // interval
        ckpt = torch.zeros(
            slots64.numel(), nchunks, hv, dim, dim, dtype=state.dtype, device=state.device
        )
    else:
        ckpt = torch.empty(0, dtype=state.dtype, device=state.device)
    with torch.get_device_module(q.device).device(q.device):  # not the caller's GPU
        if tokens and slots64.numel():
            block = 16
            _recurrence_kernel[(triton.cdiv(dim, block), hv, slots64.numel())](
                q,
                k,
                v,
                g,
                beta,
                state,
                cu32,
                slots64,
                out,
                new_state,
                ckpt,
                max(interval, 1),
                nchunks,
                HAS_CKPT=bool(interval),
                HEADS=heads,
                HV=hv,
                DIM=dim,
                BV=block,
            )
    return out, new_state, ckpt


def gdn_recurrence_triton(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    state: torch.Tensor,
    cu_seqlens: torch.Tensor,
    slots: torch.Tensor,
    *,
    out_fp32: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``(out [T, HV, V], new_state)``; ``out`` is FP32 or the dtype of ``v``."""
    out, new_state, _ = _forward(q, k, v, g, beta, state, cu_seqlens, slots, out_fp32, 0)
    return out, new_state


def gdn_recurrence_with_checkpoints_triton(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    state: torch.Tensor,
    cu_seqlens: torch.Tensor,
    slots: torch.Tensor,
    *,
    interval: int,
    out_fp32: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, GdnCheckpoints]:
    """Like ``gdn_recurrence_triton``; also return the ``GdnCheckpoints`` for the backward."""
    if interval <= 0:
        raise ValueError("interval must be positive")
    out, new_state, states = _forward(
        q, k, v, g, beta, state, cu_seqlens, slots, out_fp32, int(interval)
    )
    return out, new_state, GdnCheckpoints(states, int(interval))
