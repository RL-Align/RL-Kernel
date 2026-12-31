# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Strict fused Vidu S3 Q/K RMSNorm + split-half RoPE + identity add (RFC #1015 row 09).

One Triton launch per tensor computes, for every (token, head) row of ``D = 128``::

    n   = rms_norm(x, weight)                 # per head, fp32 statistics, eps 1e-6
    y   = rotate(n, cos[t], sin[t])           # split-half per axis, tail passes
    out = y + r_embed[id[t]]                  # optional identity row

with the rounding of the released eager chain at every step, so the output is
bitwise equal to ``apply_rotary(rms_norm(x, w), phases) + r_embed[...]``.

RMSNorm statistics replay PyTorch's own reductions (``h3-rmsnorm-v1`` style):
a 128-wide row is read as 32 lanes of 4 consecutive values, each lane folds its
4 values in order, then lanes fold by a shuffle-down tree (16, 8, 4, 2, 1).

* **Mini** (``weight_in_fp32=True``): ``F.rms_norm(x.float(), w.float())``. The
  fused CUDA layer-norm kernel accumulates ``s = fma(v, v, s)`` per lane;
  ``rstd = rsqrt(s / 128 + eps)``; ``n = bf16(w * (rstd * x))``.
* **Pro** (``weight_in_fp32=False``): ``x32.square().mean(-1)`` in the generic
  reduce kernel: each square is rounded, lanes add ``((q0 + q1) + q2) + q3``;
  ``n = bf16(bf16(x32 * rsqrt(mean + eps)) * w)``.

``normalize=False`` skips the norm (Mini history K is stored normed and is only
re-roped). The rotation has the three released forms: plain (two products and a
sum, no FMA), ``fused`` (``fma(own, cos, other * sin)``, Editing Pro) and
``low_precision`` (each product and the sum rounded to the activation dtype,
segment tables). The identity add rounds once to the activation dtype.

Backward is analytic, in fp32, with one cast per output and no atomics:

* ``dn = R^T g`` (``g`` itself on tail channels); ``dx = rstd * (u - xhat * <u, xhat> / D)``
  with ``u = dn * w`` and ``xhat = rstd * x``; ``dx`` is row-local.
* ``dweight = sum(dn * xhat)`` and ``d r_embed[k] = sum(g)`` over the rows with
  identity ``k`` are summed per fixed 32-row tile, in (batch, token, head) row
  order; tile partials are then added in fixed groups of 32 consecutive tiles,
  level by level, so the order depends only on the row count, never on the
  launch.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import triton
import triton.language as tl
from torch import Tensor
from triton.language.extra.cuda import libdevice

from rl_engine.reference.vidu_s3.rope import RotaryPhases

NORM_DIM = 128
EPS = 1e-6
_NORM_NONE, _NORM_MINI, _NORM_PRO = 0, 1, 2
_ADD_NONE, _ADD_ONE, _ADD_IDS = 0, 1, 2
_FORM_PLAIN, _FORM_FUSED, _FORM_LOWP = 0, 1, 2
_FWD_ROWS = 16
_FWD_WARPS = 4
_BWD_ROWS = 32
_BWD_WARPS = 4
_FOLD_COLS = 128
_FOLD_GROUP = 32
_DTYPES = (torch.bfloat16, torch.float16, torch.float32)


# ----------------------------------------------------------------------------- shared helpers


@triton.jit
def _fold_half(s, ROWS: tl.constexpr, WIDTH: tl.constexpr):
    """``s[:, j] + s[:, j + WIDTH/2]``: one shuffle-down level of a warp tree."""
    pairs = tl.permute(tl.reshape(s, (ROWS, 2, WIDTH // 2)), (0, 2, 1))
    low, high = tl.split(pairs)
    return low + high


@triton.jit
def _row_rstd(x, eps, ROWS: tl.constexpr, NORM: tl.constexpr):
    """Replay of PyTorch's 128-wide RMS statistics on an fp32 ``[ROWS, 128]`` tile."""
    # Lane l holds x[4l .. 4l+3]: split the tile into the four per-lane vectors.
    quads = tl.reshape(x, (ROWS, 32, 2, 2))
    even, odd = tl.split(quads)  # even = x[4l + 2a], odd = x[4l + 2a + 1]
    v0, v2 = tl.split(even)
    v1, v3 = tl.split(odd)
    if NORM == 1:
        s = v0 * v0
        s = tl.fma(v1, v1, s)
        s = tl.fma(v2, v2, s)
        s = tl.fma(v3, v3, s)
    else:
        s = ((v0 * v0 + v1 * v1) + v2 * v2) + v3 * v3
    s = _fold_half(s, ROWS, 32)
    s = _fold_half(s, ROWS, 16)
    s = _fold_half(s, ROWS, 8)
    s = _fold_half(s, ROWS, 4)
    s = _fold_half(s, ROWS, 2)
    mean = tl.reshape(s, (ROWS,)) * (1.0 / 128.0)
    return libdevice.rsqrt(mean + eps)


@triton.jit
def _normalized(x, w, rstd, NORM: tl.constexpr, ACT: tl.constexpr):
    """Normalized value rounded to the activation dtype, returned as fp32."""
    if NORM == 1:
        value = (w * (rstd * x)).to(ACT)
    elif NORM == 2:
        value = ((x * rstd).to(ACT).to(tl.float32) * w).to(ACT)
    else:
        value = x.to(ACT)
    return value.to(tl.float32)


@triton.jit
def _rotary_geometry(
    channel,
    W0: tl.constexpr,
    W1: tl.constexpr,
    W2: tl.constexpr,
    AXES: tl.constexpr,
):
    if AXES == 3:
        in_first = channel < W0
        in_second = channel < W0 + W1
        axis_start = tl.where(in_first, 0, tl.where(in_second, W0, W0 + W1))
        width = tl.where(in_first, W0, tl.where(in_second, W1, W2))
        rotating = channel < W0 + W1 + W2
    else:
        axis_start = tl.zeros_like(channel)
        width = tl.full(channel.shape, W0, channel.dtype)
        rotating = channel < W0
    local = channel - axis_start
    first_half = local < width // 2
    partner = tl.where(first_half, channel + width // 2, channel - width // 2)
    partner = tl.where(rotating, partner, channel)
    column = axis_start // 2 + local % (width // 2)
    return rotating, first_half, partner, column


# ----------------------------------------------------------------------------- forward


@triton.jit
def _vs3_qk_norm_rope_fwd(
    x_ptr,
    w_ptr,
    cos_ptr,
    sin_ptr,
    embed_ptr,
    ids_ptr,
    out_ptr,
    rstd_ptr,
    n_rows,
    tokens,
    heads,
    sxb,
    sxt,
    sxh,
    sxd,
    sob,
    sot,
    soh,
    sod,
    s_cos_t,
    s_cos_c,
    s_sin_t,
    s_sin_c,
    s_embed,
    eps,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
    W0: tl.constexpr,
    W1: tl.constexpr,
    W2: tl.constexpr,
    AXES: tl.constexpr,
    BROADCAST: tl.constexpr,
    NORM: tl.constexpr,
    ADD: tl.constexpr,
    FORM: tl.constexpr,
    LOWP_ROUND: tl.constexpr,
    SAVE_RSTD: tl.constexpr,
    ROWS: tl.constexpr,
):
    act: tl.constexpr = out_ptr.dtype.element_ty
    in_act: tl.constexpr = x_ptr.dtype.element_ty
    row = tl.program_id(0).to(tl.int64) * ROWS + tl.arange(0, ROWS)
    rows_ok = row < n_rows
    head = row % heads
    token = (row // heads) % tokens
    batch = row // (heads * tokens)
    x_row = x_ptr + batch * sxb + token * sxt + head * sxh
    o_row = out_ptr + batch * sob + token * sot + head * soh

    channel = tl.arange(0, BLOCK_D)
    rotating, first_half, partner, column = _rotary_geometry(channel, W0, W1, W2, AXES)
    in_dim = channel < D
    ok = rows_ok[:, None] & in_dim[None, :]
    ok_rot = ok & rotating[None, :]

    own = tl.load(x_row[:, None] + channel[None, :] * sxd, ok, other=0.0).to(tl.float32)
    other = tl.load(x_row[:, None] + partner[None, :] * sxd, ok_rot, other=0.0).to(tl.float32)
    if NORM != 0:
        rstd = _row_rstd(own, eps, ROWS, NORM)
        if SAVE_RSTD:
            tl.store(rstd_ptr + row, rstd, rows_ok)
        w_own = tl.load(w_ptr + channel, in_dim, other=0.0).to(tl.float32)
        w_other = tl.load(w_ptr + partner, in_dim & rotating, other=0.0).to(tl.float32)
        own = _normalized(own, w_own[None, :], rstd[:, None], NORM, in_act)
        other = _normalized(other, w_other[None, :], rstd[:, None], NORM, in_act)

    if BROADCAST:
        table_row = tl.zeros_like(token)
    else:
        table_row = token
    cosine = tl.load(
        cos_ptr + table_row[:, None] * s_cos_t + column[None, :] * s_cos_c, ok_rot, other=1.0
    ).to(tl.float32)
    sine = tl.load(
        sin_ptr + table_row[:, None] * s_sin_t + column[None, :] * s_sin_c, ok_rot, other=0.0
    ).to(tl.float32)
    signed_other = tl.where(first_half[None, :], -other, other)
    if FORM == 2:
        cos_term = own * cosine
        sin_term = signed_other * sine
        if LOWP_ROUND:
            cos_term = cos_term.to(in_act).to(tl.float32)
            sin_term = sin_term.to(in_act).to(tl.float32)
        value = cos_term + sin_term
        if LOWP_ROUND:
            value = value.to(in_act).to(tl.float32)
    elif FORM == 1:
        value = tl.fma(own, cosine, signed_other * sine)
    else:
        value = own * cosine + signed_other * sine
    value = tl.where(rotating[None, :], value, own)

    if ADD != 0:
        value = value.to(act).to(tl.float32)
        if ADD == 2:
            embed_row = tl.load(ids_ptr + token, rows_ok, other=0).to(tl.int64)
        else:
            embed_row = tl.zeros_like(token)
        identity = tl.load(
            embed_ptr + embed_row[:, None] * s_embed + channel[None, :], ok, other=0.0
        ).to(tl.float32)
        value = value + identity
    tl.store(o_row[:, None] + channel[None, :] * sod, value.to(act), ok)


# ----------------------------------------------------------------------------- backward


@triton.jit
def _vs3_qk_norm_rope_bwd(
    g_ptr,
    x_ptr,
    w_ptr,
    rstd_ptr,
    cos_ptr,
    sin_ptr,
    ids_ptr,
    dx_ptr,
    dw_part_ptr,
    de_part_ptr,
    n_rows,
    tokens,
    heads,
    n_embed,
    sgb,
    sgt,
    sgh,
    sgd,
    sxb,
    sxt,
    sxh,
    sxd,
    sdb,
    sdt,
    sdh,
    sdd,
    s_cos_t,
    s_cos_c,
    s_sin_t,
    s_sin_c,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
    W0: tl.constexpr,
    W1: tl.constexpr,
    W2: tl.constexpr,
    AXES: tl.constexpr,
    BROADCAST: tl.constexpr,
    NORM: tl.constexpr,
    ADD: tl.constexpr,
    ROWS: tl.constexpr,
):
    tile = tl.program_id(0)
    row = tile.to(tl.int64) * ROWS + tl.arange(0, ROWS)
    rows_ok = row < n_rows
    head = row % heads
    token = (row // heads) % tokens
    batch = row // (heads * tokens)
    g_row = g_ptr + batch * sgb + token * sgt + head * sgh

    channel = tl.arange(0, BLOCK_D)
    rotating, first_half, partner, column = _rotary_geometry(channel, W0, W1, W2, AXES)
    in_dim = channel < D
    ok = rows_ok[:, None] & in_dim[None, :]
    ok_rot = ok & rotating[None, :]

    g_own = tl.load(g_row[:, None] + channel[None, :] * sgd, ok, other=0.0).to(tl.float32)
    g_other = tl.load(g_row[:, None] + partner[None, :] * sgd, ok_rot, other=0.0).to(tl.float32)
    if BROADCAST:
        table_row = tl.zeros_like(token)
    else:
        table_row = token
    cosine = tl.load(
        cos_ptr + table_row[:, None] * s_cos_t + column[None, :] * s_cos_c, ok_rot, other=1.0
    ).to(tl.float32)
    sine = tl.load(
        sin_ptr + table_row[:, None] * s_sin_t + column[None, :] * s_sin_c, ok_rot, other=0.0
    ).to(tl.float32)
    # y_c = n_c cos + sgn_c n_p sin with sgn_c = -1 on the first half, so
    # dn_c = g_c cos - sgn_c g_p sin.
    dn = g_own * cosine + tl.where(first_half[None, :], g_other, -g_other) * sine
    dn = tl.where(rotating[None, :], dn, g_own)

    if NORM != 0:
        x_row = x_ptr + batch * sxb + token * sxt + head * sxh
        x = tl.load(x_row[:, None] + channel[None, :] * sxd, ok, other=0.0).to(tl.float32)
        rstd = tl.load(rstd_ptr + row, rows_ok, other=0.0)
        w = tl.load(w_ptr + channel, in_dim, other=0.0).to(tl.float32)
        xhat = x * rstd[:, None]
        u = dn * w[None, :]
        dot = tl.sum(u * xhat, axis=1)
        dx = rstd[:, None] * (u - xhat * (dot / D)[:, None])
        dw = tl.sum(tl.where(ok, dn * xhat, 0.0), axis=0)
        tl.store(dw_part_ptr + tile.to(tl.int64) * D + channel, dw, in_dim)
    else:
        dx = dn
    d_row = dx_ptr + batch * sdb + token * sdt + head * sdh
    tl.store(d_row[:, None] + channel[None, :] * sdd, dx.to(dx_ptr.dtype.element_ty), ok)

    if ADD != 0:
        if ADD == 2:
            embed_row = tl.load(ids_ptr + token, rows_ok, other=-1).to(tl.int64)
        else:
            embed_row = tl.where(rows_ok, 0, -1).to(tl.int64)
        base = de_part_ptr + tile.to(tl.int64) * n_embed * D
        for k in range(n_embed):
            hit = (embed_row == k)[:, None] & ok
            tl.store(base + k * D + channel, tl.sum(tl.where(hit, g_own, 0.0), axis=0), in_dim)


@triton.jit
def _vs3_fold_tiles(part_ptr, out_ptr, n_tiles, n_cols, GROUP: tl.constexpr, BLOCK: tl.constexpr):
    """Add each group of ``GROUP`` consecutive ``[n_cols]`` partials in ascending order."""
    col = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    group = tl.program_id(1).to(tl.int64)
    ok = col < n_cols
    acc = tl.zeros((BLOCK,), tl.float32)
    for i in range(GROUP):
        tile = group * GROUP + i
        acc += tl.load(part_ptr + tile * n_cols + col, ok & (tile < n_tiles), other=0.0)
    tl.store(out_ptr + group * n_cols + col, acc.to(out_ptr.dtype.element_ty), ok)


# ----------------------------------------------------------------------------- host side


@dataclass(frozen=True)
class _Spec:
    widths: tuple[int, int, int]
    axes: int
    norm: int
    add: int
    form: int
    eps: float


def _layout(x: Tensor) -> tuple[int, int, int, tuple[int, int, int, int]]:
    """(batch, tokens, heads, strides as [B, T, H, D]) for [T, H, D] or [B, H, T, D]."""
    if x.ndim == 3:
        t, h, _ = x.shape
        st, sh, sd = x.stride()
        return 1, t, h, (0, st, sh, sd)
    b, h, t, _ = x.shape
    sb, sh, st, sd = x.stride()
    return b, t, h, (sb, st, sh, sd)


def _check_phases(x: Tensor, phases: RotaryPhases) -> tuple[tuple[int, int, int], int]:
    if not x.is_cuda or x.ndim not in (3, 4):
        raise ValueError("strict Vidu S3 RoPE needs a CUDA tensor shaped [T,H,D] or [B,H,T,D]")
    if x.dtype not in _DTYPES:
        raise ValueError(f"unsupported activation dtype {x.dtype}")
    cos, sin, widths = phases
    tokens = x.shape[0] if x.ndim == 3 else x.shape[2]
    rot = sum(widths)
    if len(widths) not in (1, 3) or any(w <= 0 or w % 2 for w in widths):
        raise ValueError(f"unsupported RoPE widths {widths}")
    if (
        cos.ndim != 2
        or cos.shape != sin.shape
        or cos.shape[0] not in (1, tokens)
        or cos.shape[1] != rot // 2
        or rot > x.shape[-1]
    ):
        raise ValueError("RoPE table does not match tokens/head_dim")
    if cos.device != x.device or sin.device != x.device:
        raise ValueError("RoPE tables and input must share a device")
    padded = tuple(widths) if len(widths) == 3 else (widths[0], widths[0], widths[0])
    return padded, len(widths)  # type: ignore[return-value]


def _forward(
    x: Tensor,
    weight: Tensor | None,
    phases: RotaryPhases,
    embed: Tensor | None,
    ids: Tensor | None,
    spec: _Spec,
    out_dtype: torch.dtype,
    save_rstd: bool,
) -> tuple[Tensor, Tensor | None]:
    batch, tokens, heads, xs = _layout(x)
    out = torch.empty(x.shape, device=x.device, dtype=out_dtype)
    _, _, _, os_ = _layout(out)
    rows = batch * tokens * heads
    rstd = torch.empty(rows, device=x.device, dtype=torch.float32) if save_rstd else None
    cos, sin = phases.cos, phases.sin
    if rows:
        dummy = x
        with torch.cuda.device(x.device):
            _vs3_qk_norm_rope_fwd[(triton.cdiv(rows, _FWD_ROWS),)](
                x,
                weight if weight is not None else dummy,
                cos,
                sin,
                embed if embed is not None else dummy,
                ids if ids is not None else dummy,
                out,
                rstd if rstd is not None else dummy,
                rows,
                tokens,
                heads,
                *xs,
                *os_,
                cos.stride(0),
                cos.stride(1),
                sin.stride(0),
                sin.stride(1),
                embed.stride(0) if embed is not None else 0,
                spec.eps,
                D=x.shape[-1],
                BLOCK_D=triton.next_power_of_2(x.shape[-1]),
                W0=spec.widths[0],
                W1=spec.widths[1],
                W2=spec.widths[2],
                AXES=spec.axes,
                BROADCAST=cos.shape[0] == 1,
                NORM=spec.norm,
                ADD=spec.add,
                FORM=spec.form,
                LOWP_ROUND=x.dtype != torch.float32,
                SAVE_RSTD=rstd is not None,
                ROWS=_FWD_ROWS,
                num_warps=_FWD_WARPS,
                enable_fp_fusion=False,
            )
    return out, rstd


def _fold(parts: Tensor, dtype: torch.dtype) -> Tensor:
    """Fixed-order tree sum over dim 0 (groups of ``_FOLD_GROUP``), cast once at the end."""
    shape = parts.shape[1:]
    flat = parts.reshape(parts.shape[0], -1)
    n_cols = flat.shape[1]
    if flat.shape[0] == 0:
        return torch.zeros(shape, device=parts.device, dtype=dtype)
    with torch.cuda.device(parts.device):
        while True:
            groups = triton.cdiv(flat.shape[0], _FOLD_GROUP)
            last = groups == 1
            out = torch.empty(
                (groups, n_cols), device=parts.device, dtype=dtype if last else torch.float32
            )
            _vs3_fold_tiles[(triton.cdiv(n_cols, _FOLD_COLS), groups)](
                flat, out, flat.shape[0], n_cols, GROUP=_FOLD_GROUP, BLOCK=_FOLD_COLS, num_warps=4
            )
            flat = out
            if last:
                return out.reshape(shape)


class _QKNormRope(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, embed, cos, sin, ids, widths, spec):  # type: ignore[override]
        phases = RotaryPhases(cos, sin, widths)
        need_grad = any(ctx.needs_input_grad[:3])
        out, rstd = _forward(
            x, weight, phases, embed, ids, spec, x.dtype, spec.norm != 0 and need_grad
        )
        ctx.spec = spec
        ctx.save_for_backward(x, weight, embed, cos, sin, ids, rstd)
        return out

    @staticmethod
    def backward(ctx, grad):  # type: ignore[override]
        x, weight, embed, cos, sin, ids, rstd = ctx.saved_tensors
        spec: _Spec = ctx.spec
        batch, tokens, heads, xs = _layout(x)
        _, _, _, gs = _layout(grad)
        dx = torch.empty(x.shape, device=x.device, dtype=x.dtype)
        _, _, _, ds = _layout(dx)
        rows = batch * tokens * heads
        n_tiles = triton.cdiv(rows, _BWD_ROWS)
        d = x.shape[-1]
        # Row-0 adds only need one partial per tile; id adds need one per table row.
        n_embed = 0 if embed is None else (embed.shape[0] if spec.add == _ADD_IDS else 1)
        dw_part = torch.empty(
            (n_tiles if spec.norm else 1, d), device=x.device, dtype=torch.float32
        )
        de_part = torch.empty(
            (n_tiles if n_embed else 1, max(n_embed, 1), d), device=x.device, dtype=torch.float32
        )
        if rows:
            dummy = x
            with torch.cuda.device(x.device):
                _vs3_qk_norm_rope_bwd[(n_tiles,)](
                    grad,
                    x,
                    weight if weight is not None else dummy,
                    rstd if rstd is not None else dummy,
                    cos,
                    sin,
                    ids if ids is not None else dummy,
                    dx,
                    dw_part,
                    de_part,
                    rows,
                    tokens,
                    heads,
                    n_embed,
                    *gs,
                    *xs,
                    *ds,
                    cos.stride(0),
                    cos.stride(1),
                    sin.stride(0),
                    sin.stride(1),
                    D=d,
                    BLOCK_D=triton.next_power_of_2(d),
                    W0=spec.widths[0],
                    W1=spec.widths[1],
                    W2=spec.widths[2],
                    AXES=spec.axes,
                    BROADCAST=cos.shape[0] == 1,
                    NORM=spec.norm,
                    ADD=spec.add,
                    ROWS=_BWD_ROWS,
                    num_warps=_BWD_WARPS,
                )
        d_weight = None
        if spec.norm != 0 and ctx.needs_input_grad[1]:
            d_weight = _fold(dw_part, weight.dtype)
        d_embed = None
        if spec.add != 0 and ctx.needs_input_grad[2]:
            if spec.add == _ADD_IDS:
                d_embed = _fold(de_part, embed.dtype)
            else:
                d_embed = torch.zeros_like(embed)
                d_embed[0] = _fold(de_part[:, 0], embed.dtype)
        dx_out = dx if ctx.needs_input_grad[0] else None
        return dx_out, d_weight, d_embed, None, None, None, None, None


def qk_norm_rope(
    x: Tensor,
    weight: Tensor | None,
    phases: RotaryPhases,
    *,
    weight_in_fp32: bool,
    normalize: bool = True,
    r_embed: Tensor | None = None,
    embed_ids: Tensor | None = None,
    fused: bool = False,
    low_precision: bool = False,
    eps: float = EPS,
    check_range: bool = True,
) -> Tensor:
    """Fused ``rope(rms_norm(x, weight)) + r_embed[ids]`` for ``[T,H,D]`` or ``[B,H,T,D]``.

    ``weight_in_fp32`` picks the Mini (True) or Pro (False) cast order.
    ``normalize=False`` rotates ``x`` as given (Mini history K, stored normed).
    ``r_embed`` is the ``[R, D]`` identity table (or one ``[D]`` row); without
    ``embed_ids`` every token adds row 0 (video Q/K, history K); with ``embed_ids``
    (``[T]`` integers) token ``t`` adds row ``embed_ids[t]`` (reference Q/K).
    ``check_range=False`` skips the host sync that refuses ids outside the table
    (for CUDA graph capture); the caller then guarantees them.
    Differentiable in ``x``, ``weight`` and ``r_embed``; the tables are constants.
    """
    widths, axes = _check_phases(x, phases)
    if fused and low_precision:
        raise ValueError("fused and low_precision rotations are exclusive")
    d = x.shape[-1]
    if normalize:
        if d != NORM_DIM:
            raise ValueError(f"the strict RMSNorm replay is pinned to head_dim {NORM_DIM}")
        if weight is None or weight.shape != (d,) or weight.device != x.device:
            raise ValueError("normalize=True needs a [D] weight on the input device")
        if eps != EPS:
            raise ValueError(f"Vidu S3 Q/K RMSNorm pins eps={EPS}")
        weight = weight.contiguous()  # both kernels index the weight with unit stride
    else:
        weight = None
    embed = None
    ids = None
    if r_embed is not None:
        embed = r_embed if r_embed.ndim == 2 else r_embed.reshape(1, -1)
        if embed.shape[1] != d or embed.dtype != x.dtype or embed.device != x.device:
            raise ValueError("r_embed must be [R, D] (or [D]) in the activation dtype")
        if embed.shape[0] == 0:
            raise ValueError("r_embed needs at least one row")
        if embed.stride(1) != 1:
            raise ValueError("r_embed rows must be contiguous")
        if embed_ids is not None:
            tokens = x.shape[0] if x.ndim == 3 else x.shape[2]
            if embed_ids.shape != (tokens,) or embed_ids.device != x.device:
                raise ValueError("embed_ids must be [T] on the input device")
            if embed_ids.dtype not in (torch.int32, torch.int64):
                raise ValueError("embed_ids must be integers")
            if check_range and tokens:
                lo, hi = int(embed_ids.min()), int(embed_ids.max())
                if lo < 0 or hi >= embed.shape[0]:
                    raise IndexError(f"embed_ids [{lo}, {hi}] out of range [0, {embed.shape[0]})")
            ids = embed_ids.contiguous()
    elif embed_ids is not None:
        raise ValueError("embed_ids without r_embed")
    spec = _Spec(
        widths=widths,
        axes=axes,
        norm=(_NORM_MINI if weight_in_fp32 else _NORM_PRO) if normalize else _NORM_NONE,
        add=_ADD_NONE if embed is None else (_ADD_IDS if ids is not None else _ADD_ONE),
        form=_FORM_FUSED if fused else (_FORM_LOWP if low_precision else _FORM_PLAIN),
        eps=float(eps),
    )
    return _QKNormRope.apply(x, weight, embed, phases.cos, phases.sin, ids, phases.widths, spec)


def rotate(
    x: Tensor,
    phases: RotaryPhases,
    *,
    fused: bool = False,
    low_precision: bool = False,
    output_dtype: torch.dtype | None = None,
) -> Tensor:
    """Strict released ``apply_rotary`` (row 10); differentiable when ``output_dtype`` is unset."""
    if output_dtype is None or output_dtype == x.dtype:
        return qk_norm_rope(
            x,
            None,
            phases,
            weight_in_fp32=False,
            normalize=False,
            fused=fused,
            low_precision=low_precision,
        )
    widths, axes = _check_phases(x, phases)
    if fused and low_precision:
        raise ValueError("fused and low_precision rotations are exclusive")
    spec = _Spec(
        widths=widths,
        axes=axes,
        norm=_NORM_NONE,
        add=_ADD_NONE,
        form=_FORM_FUSED if fused else (_FORM_LOWP if low_precision else _FORM_PLAIN),
        eps=EPS,
    )
    out, _ = _forward(x, None, phases, None, None, spec, output_dtype, False)
    return out
