# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Packed causal depthwise conv1d with explicit boundary state (RFC #642 Task 21).

One kernel serves training, prefill and decode. Each output element is

```text
acc  = f32(bias[c]) or 0
for j in 0..W-1 (increasing):
    acc = acc + f32(P(window[c, t + j] * weight[c, j]))
y    = act(acc).to(x.dtype)          # act(acc) = acc / (1 + exp(-acc)) for SiLU
```

where ``window`` is the sequence's ``W-1`` boundary values from ``conv_state``
followed by its tokens rounded to the state dtype, and ``P`` rounds the product
to ``promote(state.dtype, weight.dtype)``: a BF16 cache with BF16 weights rounds
each product to BF16, FP32 weights keep FP32 products. This is the arithmetic of
``rl_engine.reference.linear_attn.CausalConv1dUpdateOp`` (the vLLM decode
update extracted in #469/#659) extended from one token to a packed sequence.
FP contraction is disabled at launch, so the pre-activation sum has no FMA and
matches the CPU reference bit for bit; only the SiLU exponential is device
specific.

Every output element is computed independently from its window, so results
do not depend on batch composition, tile size or where a temporal chunk
boundary falls: a decode call (one token, state carried in) and a prefill call
give identical bits for the same logical prefix.

Backward differentiates the mathematical convolution (product rounding is
treated as identity). It returns gradients for ``x``, ``weight``, ``bias`` and
the incoming ``conv_state`` bank, and accepts a gradient for the returned bank
so a carried state can be trained through. ``weight``/``bias`` gradients are
reduced over fixed token tiles and then over tiles in index order: they are
run-to-run deterministic for one packing, not packing invariant.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

BLOCK_T = 64
BLOCK_C = 128
# Forward tile width and warps. Each output element is computed on its own, so
# these do not change any bit; 32 channels x 8 warps measured fastest on B200 at
# Qwen4 widths (RFC #923 QW4-14: 4096 x 8192 BF16, 0.24 -> 0.15 ms).
FWD_BLOCK_C = 32
FWD_NUM_WARPS = 8
_TL_DTYPES = {torch.float32: tl.float32, torch.bfloat16: tl.bfloat16, torch.float16: tl.float16}


@triton.jit
def _window_value(
    x,
    conv_state,
    bos,
    slot,
    rel,
    o_c,
    mask_t,
    mask_c,
    stride_x_tok,
    stride_s_block,
    stride_s_chan,
    W: tl.constexpr,
    STATE_DTYPE: tl.constexpr,
):
    """FP32 copy of window position ``rel`` (< 0 reads the boundary state)."""
    from_x = rel >= 0
    xv = tl.load(
        x + (bos + rel)[:, None] * stride_x_tok + o_c[None, :],
        mask=(mask_t & from_x)[:, None] & mask_c[None, :],
        other=0,
    )
    sv = tl.load(
        conv_state + slot * stride_s_block + o_c[None, :] * stride_s_chan + (W - 1 + rel)[:, None],
        mask=(mask_t & ~from_x & (rel >= 1 - W))[:, None] & mask_c[None, :],
        other=0,
    )
    xv = xv.to(STATE_DTYPE).to(tl.float32)
    return tl.where(from_x[:, None], xv, sv.to(tl.float32))


@triton.jit
def _rounded_product(val, w, PROD_DTYPE: tl.constexpr):
    return (val * w).to(PROD_DTYPE).to(tl.float32)


@triton.jit
def _conv_acc(
    x,
    conv_state,
    weight,
    bias,
    bos,
    slot,
    o_t,
    o_c,
    mask_t,
    mask_c,
    stride_x_tok,
    stride_s_block,
    stride_s_chan,
    W: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    STATE_DTYPE: tl.constexpr,
    PROD_DTYPE: tl.constexpr,
    BT: tl.constexpr,
    BC: tl.constexpr,
):
    acc = tl.zeros((BT, BC), dtype=tl.float32)
    if HAS_BIAS:
        acc += tl.load(bias + o_c, mask=mask_c, other=0).to(tl.float32)[None, :]
    for j in tl.static_range(W):
        val = _window_value(
            x,
            conv_state,
            bos,
            slot,
            o_t - (W - 1) + j,
            o_c,
            mask_t,
            mask_c,
            stride_x_tok,
            stride_s_block,
            stride_s_chan,
            W,
            STATE_DTYPE,
        )
        w = tl.load(weight + o_c * W + j, mask=mask_c, other=0).to(tl.float32)
        acc = acc + _rounded_product(val, w[None, :], PROD_DTYPE)
    return acc


@triton.jit
def _causal_conv1d_fwd_kernel(
    x,
    conv_state,
    weight,
    bias,
    y,
    cu_seqlens,
    indices,
    tiles,
    stride_x_tok,
    stride_s_block,
    stride_s_chan,
    C,
    W: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    SILU: tl.constexpr,
    STATE_DTYPE: tl.constexpr,
    PROD_DTYPE: tl.constexpr,
    BT: tl.constexpr,
    BC: tl.constexpr,
):
    i_tile, i_c = tl.program_id(0), tl.program_id(1)
    seq = tl.load(tiles + i_tile * 2).to(tl.int64)
    start = tl.load(tiles + i_tile * 2 + 1).to(tl.int64)
    bos = tl.load(cu_seqlens + seq).to(tl.int64)
    length = tl.load(cu_seqlens + seq + 1).to(tl.int64) - bos
    slot = tl.load(indices + seq).to(tl.int64)
    o_t = start + tl.arange(0, BT)
    o_c = i_c * BC + tl.arange(0, BC)
    mask_t = o_t < length
    mask_c = o_c < C
    acc = _conv_acc(
        x,
        conv_state,
        weight,
        bias,
        bos,
        slot,
        o_t,
        o_c,
        mask_t,
        mask_c,
        stride_x_tok,
        stride_s_block,
        stride_s_chan,
        W,
        HAS_BIAS,
        STATE_DTYPE,
        PROD_DTYPE,
        BT,
        BC,
    )
    if SILU:
        acc = acc / (1.0 + tl.exp(-acc))
    p_y = y + (bos + o_t)[:, None] * C + o_c[None, :]
    tl.store(p_y, acc.to(y.dtype.element_ty), mask=mask_t[:, None] & mask_c[None, :])


@triton.jit
def _causal_conv1d_final_state_kernel(
    x,
    conv_state,
    new_state,
    cu_seqlens,
    indices,
    stride_x_tok,
    stride_s_block,
    stride_s_chan,
    C,
    W: tl.constexpr,
    STATE_DTYPE: tl.constexpr,
    BC: tl.constexpr,
):
    """Final window = the last W-1 window values of the sequence, in state dtype."""
    seq, i_c = tl.program_id(0), tl.program_id(1)
    bos = tl.load(cu_seqlens + seq).to(tl.int64)
    length = tl.load(cu_seqlens + seq + 1).to(tl.int64) - bos
    slot = tl.load(indices + seq).to(tl.int64)
    o_c = i_c * BC + tl.arange(0, BC)
    mask_c = o_c < C
    for i in tl.static_range(W - 1):
        rel = length - (W - 1) + i
        if rel >= 0:
            val = tl.load(x + (bos + rel) * stride_x_tok + o_c, mask=mask_c, other=0).to(
                STATE_DTYPE
            )
        else:
            val = tl.load(
                conv_state + slot * stride_s_block + o_c * stride_s_chan + (W - 1 + rel),
                mask=mask_c,
                other=0,
            )
        tl.store(new_state + slot * stride_s_block + o_c * stride_s_chan + i, val, mask=mask_c)


@triton.jit
def _causal_conv1d_bwd_dacc_kernel(
    x,
    conv_state,
    weight,
    bias,
    grad_y,
    dacc,
    dweight_part,
    dbias_part,
    cu_seqlens,
    indices,
    tiles,
    stride_x_tok,
    stride_s_block,
    stride_s_chan,
    stride_gy_tok,
    C,
    W: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    SILU: tl.constexpr,
    STATE_DTYPE: tl.constexpr,
    PROD_DTYPE: tl.constexpr,
    BT: tl.constexpr,
    BC: tl.constexpr,
):
    """dL/dacc per token, plus this tile's weight/bias gradient partials."""
    i_tile, i_c = tl.program_id(0), tl.program_id(1)
    seq = tl.load(tiles + i_tile * 2).to(tl.int64)
    start = tl.load(tiles + i_tile * 2 + 1).to(tl.int64)
    bos = tl.load(cu_seqlens + seq).to(tl.int64)
    length = tl.load(cu_seqlens + seq + 1).to(tl.int64) - bos
    slot = tl.load(indices + seq).to(tl.int64)
    o_t = start + tl.arange(0, BT)
    o_c = i_c * BC + tl.arange(0, BC)
    mask_t = o_t < length
    mask_c = o_c < C
    mask = mask_t[:, None] & mask_c[None, :]
    gy = tl.load(grad_y + (bos + o_t)[:, None] * stride_gy_tok + o_c[None, :], mask=mask, other=0)
    gy = gy.to(tl.float32)
    if SILU:
        acc = _conv_acc(
            x,
            conv_state,
            weight,
            bias,
            bos,
            slot,
            o_t,
            o_c,
            mask_t,
            mask_c,
            stride_x_tok,
            stride_s_block,
            stride_s_chan,
            W,
            HAS_BIAS,
            STATE_DTYPE,
            PROD_DTYPE,
            BT,
            BC,
        )
        s = tl.sigmoid(acc)
        gy = gy * (s * (1.0 + acc * (1.0 - s)))
    gy = tl.where(mask, gy, 0.0)
    tl.store(dacc + (bos + o_t)[:, None] * C + o_c[None, :], gy, mask=mask)
    if HAS_BIAS:
        tl.store(dbias_part + i_tile * C + o_c, tl.sum(gy, 0), mask=mask_c)
    for j in tl.static_range(W):
        val = _window_value(
            x,
            conv_state,
            bos,
            slot,
            o_t - (W - 1) + j,
            o_c,
            mask_t,
            mask_c,
            stride_x_tok,
            stride_s_block,
            stride_s_chan,
            W,
            STATE_DTYPE,
        )
        tl.store(dweight_part + (i_tile * C + o_c) * W + j, tl.sum(gy * val, 0), mask=mask_c)


@triton.jit
def _window_grad(
    dacc,
    weight,
    grad_state_out,
    bos,
    length,
    slot,
    u,
    o_c,
    mask_u,
    mask_c,
    stride_s_block,
    stride_s_chan,
    C,
    W: tl.constexpr,
    HAS_GRAD_STATE: tl.constexpr,
    BU: tl.constexpr,
    BC: tl.constexpr,
):
    """Gradient of window position u (0 <= u < length + W - 1), fixed order."""
    grad = tl.zeros((BU, BC), dtype=tl.float32)
    for j in tl.static_range(W):
        t = u - j
        valid = mask_u & (t >= 0) & (t < length)
        d = tl.load(
            dacc + (bos + t)[:, None] * C + o_c[None, :],
            mask=valid[:, None] & mask_c[None, :],
            other=0,
        )
        w = tl.load(weight + o_c * W + j, mask=mask_c, other=0).to(tl.float32)
        grad = grad + d * w[None, :]
    if HAS_GRAD_STATE:
        i = u - length
        valid = mask_u & (i >= 0) & (i < W - 1)
        gs = tl.load(
            grad_state_out + slot * stride_s_block + o_c[None, :] * stride_s_chan + i[:, None],
            mask=valid[:, None] & mask_c[None, :],
            other=0,
        )
        grad = grad + gs.to(tl.float32)
    return grad


@triton.jit
def _causal_conv1d_bwd_dx_kernel(
    dacc,
    weight,
    grad_state_out,
    dx,
    cu_seqlens,
    indices,
    tiles,
    stride_s_block,
    stride_s_chan,
    C,
    W: tl.constexpr,
    HAS_GRAD_STATE: tl.constexpr,
    BT: tl.constexpr,
    BC: tl.constexpr,
):
    i_tile, i_c = tl.program_id(0), tl.program_id(1)
    seq = tl.load(tiles + i_tile * 2).to(tl.int64)
    start = tl.load(tiles + i_tile * 2 + 1).to(tl.int64)
    bos = tl.load(cu_seqlens + seq).to(tl.int64)
    length = tl.load(cu_seqlens + seq + 1).to(tl.int64) - bos
    slot = tl.load(indices + seq).to(tl.int64)
    o_t = start + tl.arange(0, BT)
    o_c = i_c * BC + tl.arange(0, BC)
    mask_t = o_t < length
    mask_c = o_c < C
    grad = _window_grad(
        dacc,
        weight,
        grad_state_out,
        bos,
        length,
        slot,
        o_t + W - 1,
        o_c,
        mask_t,
        mask_c,
        stride_s_block,
        stride_s_chan,
        C,
        W,
        HAS_GRAD_STATE,
        BT,
        BC,
    )
    p = dx + (bos + o_t)[:, None] * C + o_c[None, :]
    tl.store(p, grad.to(dx.dtype.element_ty), mask=mask_t[:, None] & mask_c[None, :])


@triton.jit
def _causal_conv1d_bwd_state_kernel(
    dacc,
    weight,
    grad_state_out,
    grad_state_in,
    cu_seqlens,
    indices,
    stride_s_block,
    stride_s_chan,
    C,
    W: tl.constexpr,
    HAS_GRAD_STATE: tl.constexpr,
    BW: tl.constexpr,
    BC: tl.constexpr,
):
    seq, i_c = tl.program_id(0), tl.program_id(1)
    bos = tl.load(cu_seqlens + seq).to(tl.int64)
    length = tl.load(cu_seqlens + seq + 1).to(tl.int64) - bos
    slot = tl.load(indices + seq).to(tl.int64)
    u = tl.arange(0, BW).to(tl.int64)
    o_c = i_c * BC + tl.arange(0, BC)
    mask_u = u < W - 1
    mask_c = o_c < C
    grad = _window_grad(
        dacc,
        weight,
        grad_state_out,
        bos,
        length,
        slot,
        u,
        o_c,
        mask_u,
        mask_c,
        stride_s_block,
        stride_s_chan,
        C,
        W,
        HAS_GRAD_STATE,
        BW,
        BC,
    )
    p = grad_state_in + slot * stride_s_block + o_c[None, :] * stride_s_chan + u[:, None]
    tl.store(p, grad.to(grad_state_in.dtype.element_ty), mask=mask_u[:, None] & mask_c[None, :])


@triton.jit
def _sum_partials_kernel(part, out, N, M, BM: tl.constexpr):
    """out[m] = sum over n in increasing order of part[n, m] (FP32)."""
    o_m = tl.program_id(0) * BM + tl.arange(0, BM)
    mask = o_m < M
    acc = tl.zeros((BM,), dtype=tl.float32)
    for n in range(N):
        acc += tl.load(part + n * M + o_m, mask=mask, other=0)
    tl.store(out + o_m, acc, mask=mask)


def _fixed_order_sum(part: torch.Tensor) -> torch.Tensor:
    n, m = part.shape
    out = torch.zeros(m, device=part.device, dtype=torch.float32)
    if n and m:
        _sum_partials_kernel[(triton.cdiv(m, 1024),)](part, out, n, m, BM=1024)
    return out


def build_tiles(boundaries: tuple[int, ...], device: torch.device) -> torch.Tensor:
    """``[n_tiles, 2]`` int32 (sequence, first token) covering every token once."""
    tiles = [
        (seq, start)
        for seq, (lo, hi) in enumerate(zip(boundaries, boundaries[1:], strict=False))
        for start in range(0, hi - lo, BLOCK_T)
    ]
    return torch.tensor(tiles, dtype=torch.int32).reshape(-1, 2).to(device)


def _launch_meta(x, conv_state, weight):
    prod = torch.promote_types(conv_state.dtype, weight.dtype)
    return {
        "W": weight.shape[1],
        "STATE_DTYPE": _TL_DTYPES[conv_state.dtype],
        "PROD_DTYPE": _TL_DTYPES[prod],
    }


class CausalConv1dSequenceFunction(torch.autograd.Function):
    """Autograd over the packed conv; see the module docstring for arithmetic."""

    @staticmethod
    def forward(ctx, x, weight, bias, conv_state, indices, cu_seqlens_device, tiles, silu):
        tokens, channels = x.shape
        sequences = indices.shape[0]
        meta = _launch_meta(x, conv_state, weight)
        y = torch.empty((tokens, channels), device=x.device, dtype=x.dtype)
        new_state = conv_state.clone()
        grid_c = triton.cdiv(channels, BLOCK_C)
        common = (x.stride(0), conv_state.stride(0), conv_state.stride(1), channels)
        if tiles.shape[0] and channels:
            _causal_conv1d_fwd_kernel[(tiles.shape[0], triton.cdiv(channels, FWD_BLOCK_C))](
                x,
                conv_state,
                weight,
                bias,
                y,
                cu_seqlens_device,
                indices,
                tiles,
                *common,
                HAS_BIAS=bias is not None,
                SILU=silu,
                BT=BLOCK_T,
                BC=FWD_BLOCK_C,
                num_warps=FWD_NUM_WARPS,
                enable_fp_fusion=False,
                **meta,
            )
        if sequences and channels and meta["W"] > 1:
            _causal_conv1d_final_state_kernel[(sequences, grid_c)](
                x,
                conv_state,
                new_state,
                cu_seqlens_device,
                indices,
                *common,
                W=meta["W"],
                STATE_DTYPE=meta["STATE_DTYPE"],
                BC=BLOCK_C,
            )
        ctx.save_for_backward(x, weight, bias, conv_state, indices, cu_seqlens_device, tiles)
        ctx.silu = silu
        return y, new_state

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_y, grad_new_state):
        x, weight, bias, conv_state, indices, cu_seqlens_device, tiles = ctx.saved_tensors
        tokens, channels = x.shape
        meta = _launch_meta(x, conv_state, weight)
        width = meta["W"]
        n_tiles = tiles.shape[0]
        grid_c = triton.cdiv(channels, BLOCK_C)
        if grad_y is None:
            grad_y = torch.zeros_like(x)
        else:
            # The kernel indexes channels with unit stride; only the token
            # stride is passed.
            grad_y = grad_y.contiguous()
        dacc = torch.zeros((tokens, channels), device=x.device, dtype=torch.float32)
        dweight_part = torch.zeros(
            (n_tiles, channels * width), device=x.device, dtype=torch.float32
        )
        dbias_part = torch.zeros((n_tiles, channels), device=x.device, dtype=torch.float32)
        common = (x.stride(0), conv_state.stride(0), conv_state.stride(1))
        if n_tiles and channels:
            _causal_conv1d_bwd_dacc_kernel[(n_tiles, grid_c)](
                x,
                conv_state,
                weight,
                bias,
                grad_y,
                dacc,
                dweight_part,
                dbias_part,
                cu_seqlens_device,
                indices,
                tiles,
                *common,
                grad_y.stride(0),
                channels,
                HAS_BIAS=bias is not None,
                SILU=ctx.silu,
                BT=BLOCK_T,
                BC=BLOCK_C,
                enable_fp_fusion=False,
                **meta,
            )
        has_grad_state = grad_new_state is not None
        grad_state_out = grad_new_state.contiguous() if has_grad_state else conv_state
        dx = torch.zeros_like(x)
        if n_tiles and channels:
            _causal_conv1d_bwd_dx_kernel[(n_tiles, grid_c)](
                dacc,
                weight,
                grad_state_out,
                dx,
                cu_seqlens_device,
                indices,
                tiles,
                conv_state.stride(0),
                conv_state.stride(1),
                channels,
                W=width,
                HAS_GRAD_STATE=has_grad_state,
                BT=BLOCK_T,
                BC=BLOCK_C,
                enable_fp_fusion=False,
            )
        grad_state_in = None
        if ctx.needs_input_grad[3]:
            # Unused slots pass the returned bank's gradient straight through.
            grad_state_in = (
                grad_state_out.clone().to(conv_state.dtype)
                if has_grad_state
                else torch.zeros_like(conv_state)
            )
            if indices.shape[0] and channels and width > 1:
                _causal_conv1d_bwd_state_kernel[(indices.shape[0], grid_c)](
                    dacc,
                    weight,
                    grad_state_out,
                    grad_state_in,
                    cu_seqlens_device,
                    indices,
                    conv_state.stride(0),
                    conv_state.stride(1),
                    channels,
                    W=width,
                    HAS_GRAD_STATE=has_grad_state,
                    BW=triton.next_power_of_2(width),
                    BC=BLOCK_C,
                    enable_fp_fusion=False,
                )
        grad_weight = _fixed_order_sum(dweight_part).reshape(channels, width).to(weight.dtype)
        grad_bias = None
        if bias is not None:
            grad_bias = _fixed_order_sum(dbias_part).to(bias.dtype)
        return dx, grad_weight, grad_bias, grad_state_in, None, None, None, None
