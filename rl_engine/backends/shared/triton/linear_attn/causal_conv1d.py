# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Triton port of the packed causal depthwise conv1d (RFC #954 row 18).

Implements the contract of ``rl_engine.backends.cuda.linear_attn.causal_conv1d``:
tokens rounded to the cache dtype, products rounded to the promoted cache / weight
dtype, FP32 accumulation from ``0 + bias`` in tap order, ``silu(a) = a / (1 + exp(-a))``.
Triton's ``tl.exp`` differs from CUDA ``expf`` by ulps, so the bits are not required to
equal the CUDA path; the port is held to the reference and to its own invariances.
"""

from __future__ import annotations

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

CAUSAL_CONV1D_BACKEND_ID = "rlkernel.gdn_causal_conv1d.triton.v1"

if _TRITON_AVAILABLE:

    @triton.jit
    def _conv_fwd_kernel(
        X,
        W,
        BIAS,
        STATE,
        OUT,
        TOKEN_START,
        TOKEN_SLOT,
        DIM,
        WIDTH: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        SILU: tl.constexpr,
        PRODUCT: tl.constexpr,  # 0 fp32, 1 bf16, 2 fp16
        BLOCK: tl.constexpr,
    ):
        t = tl.program_id(0).to(tl.int64)
        offs = tl.program_id(1).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        mask = offs < DIM
        start = tl.load(TOKEN_START + t).to(tl.int64)
        slot = tl.load(TOKEN_SLOT + t).to(tl.int64)
        pos = t - start
        tail: tl.constexpr = WIDTH - 1
        cache_dtype = STATE.dtype.element_ty
        acc = tl.zeros([BLOCK], dtype=tl.float32)
        if HAS_BIAS:
            acc = libdevice.add_rn(acc, tl.load(BIAS + offs, mask=mask, other=0.0).to(tl.float32))
        for k in tl.static_range(WIDTH):
            v = pos + k
            from_state = v < tail
            cached = tl.load(
                STATE + (slot * DIM + offs) * tail + v,
                mask=mask & from_state,
                other=0.0,
            )
            token = tl.load(
                X + (start + v - tail) * DIM + offs, mask=mask & (v >= tail), other=0.0
            ).to(cache_dtype)
            win = tl.where(from_state, cached, token).to(tl.float32)
            wk = tl.load(W + offs * WIDTH + k, mask=mask, other=0.0).to(tl.float32)
            # explicit rounding: Triton would otherwise fuse the FP32 product into an FMA
            prod = libdevice.mul_rn(win, wk)
            if PRODUCT == 1:
                prod = prod.to(tl.bfloat16).to(tl.float32)
            elif PRODUCT == 2:
                prod = prod.to(tl.float16).to(tl.float32)
            acc = libdevice.add_rn(acc, prod)
        if SILU:
            acc = tl.math.div_rn(acc, 1.0 + tl.exp(-acc))
        tl.store(OUT + t * DIM + offs, acc.to(OUT.dtype.element_ty), mask=mask)

    @triton.jit
    def _conv_state_kernel(
        X,
        STATE,
        NEW_STATE,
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
        cache_dtype = STATE.dtype.element_ty
        for j in tl.static_range(tail):
            v = length + j
            from_state = v < tail
            cached = tl.load(
                STATE + (slot * DIM + offs) * tail + v, mask=mask & from_state, other=0.0
            )
            token = tl.load(
                X + (start + v - tail) * DIM + offs, mask=mask & (v >= tail), other=0.0
            ).to(cache_dtype)
            tl.store(
                NEW_STATE + (slot * DIM + offs) * tail + j,
                tl.where(from_state, cached, token),
                mask=mask,
            )


def causal_conv1d_packed_triton(
    x: torch.Tensor,
    weight: torch.Tensor,
    state: torch.Tensor,
    cu_seqlens: torch.Tensor,
    slots: torch.Tensor,
    *,
    bias: torch.Tensor | None = None,
    activation: str | None = "silu",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``(out [T, C] in x.dtype, new_state)``; ``state`` is not modified."""
    if not _TRITON_AVAILABLE:
        raise RuntimeError("Triton is not available")
    if activation not in (None, "silu", "swish"):
        raise ValueError(f"activation must be None, 'silu' or 'swish', got {activation!r}")
    if not x.is_cuda:
        raise ValueError("x must be a CUDA tensor")
    cu32, slots64 = prepare_packed_arguments(x, weight, state, cu_seqlens, slots)
    validate_conv_bias(bias, weight, x)
    if bias is not None:
        bias = bias.contiguous()  # the kernel reads it as a plain [C] vector
    tokens, dim = x.shape
    width = weight.shape[1]
    lengths = cu32[1:] - cu32[:-1]
    token_start = torch.repeat_interleave(cu32[:-1], lengths, output_size=tokens)
    token_slot = torch.repeat_interleave(slots64, lengths, output_size=tokens)
    promoted = torch.promote_types(state.dtype, weight.dtype)
    product = {torch.bfloat16: 1, torch.float16: 2}.get(promoted, 0)
    out = torch.empty_like(x)
    new_state = state.clone()
    block = 256
    grid_c = triton.cdiv(dim, block)
    with torch.get_device_module(x.device).device(x.device):  # not the caller's GPU
        if tokens:
            _conv_fwd_kernel[(tokens, grid_c)](
                x,
                weight,
                bias if bias is not None else weight,
                state,
                out,
                token_start,
                token_slot,
                dim,
                WIDTH=width,
                HAS_BIAS=bias is not None,
                SILU=activation is not None,
                PRODUCT=product,
                BLOCK=block,
            )
        if slots64.numel():
            _conv_state_kernel[(slots64.numel(), grid_c)](
                x, state, new_state, cu32, slots64, dim, WIDTH=width, BLOCK=block
            )
    return out, new_state
