# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Strict Vidu S3 token embeds and velocity head (RFC #1015 row 24).

* :func:`embed`: ``Linear(+bias)`` then affine RMSNorm, for the video patch embed
  (48 channels) and the audio embed (64 DAC + 768 speech channels)::

      h = bf16(x W^T + b)
      y = bf16(w32 * (rstd * h32))      # "mini": norm weight applied in fp32
      y = bf16(bf16(h32 * rstd) * w)    # "pro"

* :func:`velocity_head`: ``linear(norm(x) * (1 + adaLN)[step])``, hidden -> 48::

      m = bf16(bf16(x32 * rstd) * s)
      v = bf16(m W^T + b)

Every cast is where the released modules have it. The products are the fixed-order BF16
GEMM of :func:`.dense_mlp.strict_linear` (64-wide K steps, fp32 accumulator, no split-K).
The statistics add in the order of the Pro norm (:func:`.sandwich_norm.pro_norm`), so a Pro
output is bitwise the chain ``strict_linear`` + norm it replaces. ``F.rms_norm``, the Mini
norm, adds a 4096-wide row in another order that PyTorch does not specify; Mini uses the Pro
order here, and about three BF16 outputs in a million differ from that chain.

The chain takes three to five launches for a few microseconds of work each; here the embed is
two and the head is one. A row's bytes depend on that row only.

Backward
--------
The norm's VJP is row-local, in fp32, with one rounding per output, and is shared by both
operators (:func:`_norm_backward`): the affine weight and the ``1 + adaLN`` row enter the
same way. Sums over rows (norm weight, scale row, embed bias) are formed per 16-row tile, the
tiles per group of 64, and the groups are added in ascending order. ``dx`` and ``dW`` are the
GEMMs of :mod:`.dense_mlp`. No atomics.

:func:`final_scale_table` builds the ``1 + Linear(SiLU(t))`` rows with the released CPU
arithmetic and a fixed-order gradient.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from torch import Tensor
from triton.language.extra.cuda import libdevice

from rl_engine.backends.cuda.vidu_s3 import adaln
from rl_engine.backends.cuda.vidu_s3 import dense_mlp as dm
from rl_engine.backends.cuda.vidu_s3.sandwich_norm import EPS, NormOrder, _fold_half
from rl_engine.ops.autograd.backward_runtime import record_backward

BF = torch.bfloat16
F32 = torch.float32
_ROWS = 64  # the smallest MMA height
_NORM_ROWS = 16
_LINEAR_COLS = 128
_STRIP = 128  # 32 threads x 4 lanes: what the released Pro norm loads per step
_BLOCK_K = 64
KERNEL_ID = {
    "embed": (
        "rl_engine.backends.cuda.vidu_s3.embed_head._linear_kernel"
        "+rl_engine.backends.cuda.vidu_s3.embed_head._affine_norm_kernel"
    ),
    "velocity_head": "rl_engine.backends.cuda.vidu_s3.embed_head._head_kernel",
    "backward": "rl_engine.backends.cuda.vidu_s3.embed_head._norm_backward_kernel",
}
BACKWARD_IMPL = "rowlocal_norm_vjp_fixed_tile_fold_grouped_gemm_fp32acc"


# ----------------------------------------------------------------------------- kernels


@triton.jit
def _rstd(acc, inv_h, eps, ROWS: tl.constexpr):
    """``rsqrt(sum / H + eps)`` from 128 column sums: add the 4 lanes, halve the 32 threads."""
    even, odd = tl.split(tl.reshape(acc, (ROWS, 32, 2, 2)))
    v0, v2 = tl.split(even)
    v1, v3 = tl.split(odd)
    s = ((v0 + v1) + v2) + v3
    s = _fold_half(s, ROWS, 32)
    s = _fold_half(s, ROWS, 16)
    s = _fold_half(s, ROWS, 8)
    s = _fold_half(s, ROWS, 4)
    s = _fold_half(s, ROWS, 2)
    return libdevice.rsqrt(tl.reshape(s, (ROWS,)) * inv_h + eps)


@triton.jit
def _add_strips(acc, v, ROWS: tl.constexpr, STRIP: tl.constexpr, WIDE: tl.constexpr):
    """Add the ``WIDE / STRIP`` (2 or 4) strips of ``v`` to ``acc``, one after the other.

    Wide loads only hide latency: the order is that of one strip per step.
    """
    halves = tl.permute(tl.reshape(v, (ROWS, 2, WIDE // 2)), (0, 2, 1))
    first, second = tl.split(halves)
    if WIDE == 4 * STRIP:
        s0, s1 = tl.split(tl.permute(tl.reshape(first, (ROWS, 2, STRIP)), (0, 2, 1)))
        s2, s3 = tl.split(tl.permute(tl.reshape(second, (ROWS, 2, STRIP)), (0, 2, 1)))
        acc = (((acc + s0) + s1) + s2) + s3
    else:
        acc = (acc + first) + second
    return acc


@triton.jit
def _linear_kernel(
    X, W, B, OUT, T, K, stride_x, stride_w,
    H: tl.constexpr, ROWS: tl.constexpr, COLS: tl.constexpr, BLOCK_K: tl.constexpr,
):  # fmt: skip
    """``bf16(x W^T + b)``, one program per tile, K walked in order on one accumulator."""
    rows = tl.program_id(0).to(tl.int64) * ROWS + tl.arange(0, ROWS)
    cols = tl.program_id(1) * COLS + tl.arange(0, COLS)
    live = (rows < T)[:, None]
    y = tl.zeros((ROWS, COLS), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        ks = k0 + tl.arange(0, BLOCK_K)
        in_k = (ks < K)[None, :]
        a = tl.load(X + rows[:, None] * stride_x + ks[None, :], mask=live & in_k, other=0.0)
        b = tl.load(W + cols[:, None] * stride_w + ks[None, :], mask=in_k, other=0.0)
        y = tl.dot(a, tl.trans(b), y)
    y = y + tl.load(B + cols).to(tl.float32)[None, :]
    tl.store(OUT + rows[:, None] * H + cols[None, :], y.to(tl.bfloat16), mask=live)


@triton.jit
def _affine_norm_kernel(
    X, W, OUT, RSTD, T, eps, inv_h,
    H: tl.constexpr, ROWS: tl.constexpr, STRIP: tl.constexpr, WIDE: tl.constexpr,
    MINI: tl.constexpr,
):  # fmt: skip
    """``norm(x) * w`` with the cast order of either variant; ``OUT`` may be ``X``."""
    rows = tl.program_id(0).to(tl.int64) * ROWS + tl.arange(0, ROWS)
    live = (rows < T)[:, None]
    acc = tl.zeros((ROWS, STRIP), dtype=tl.float32)
    for h0 in range(0, H, WIDE):
        at = rows[:, None] * H + (h0 + tl.arange(0, WIDE))[None, :]
        x = tl.load(X + at, mask=live, other=0.0).to(tl.float32)
        acc = _add_strips(acc, x * x, ROWS, STRIP, WIDE)  # x * x is exact in fp32
    rstd = _rstd(acc, inv_h, eps, ROWS)
    tl.store(RSTD + rows, rstd, mask=rows < T)
    for h0 in range(0, H, WIDE):
        cols = h0 + tl.arange(0, WIDE)
        at = rows[:, None] * H + cols[None, :]
        n = tl.load(X + at, mask=live, other=0.0).to(tl.float32) * rstd[:, None]
        if not MINI:
            n = n.to(tl.bfloat16).to(tl.float32)
        w = tl.load(W + cols).to(tl.float32)[None, :]
        tl.store(OUT + at, (n * w).to(tl.bfloat16), mask=live)


@triton.jit
def _head_kernel(
    X, S, W, B, OUT, RSTD, T, N, stride_w, eps, inv_h,
    H: tl.constexpr, ROWS: tl.constexpr, STRIP: tl.constexpr, WIDE: tl.constexpr,
    BLOCK_K: tl.constexpr, BLOCK_N: tl.constexpr,
):  # fmt: skip
    rows = tl.program_id(0).to(tl.int64) * ROWS + tl.arange(0, ROWS)
    live = rows < T
    acc = tl.zeros((ROWS, STRIP), dtype=tl.float32)
    for h0 in range(0, H, WIDE):
        at = rows[:, None] * H + (h0 + tl.arange(0, WIDE))[None, :]
        x = tl.load(X + at, mask=live[:, None], other=0.0).to(tl.float32)
        acc = _add_strips(acc, x * x, ROWS, STRIP, WIDE)
    rstd = _rstd(acc, inv_h, eps, ROWS)
    tl.store(RSTD + rows, rstd, mask=live)
    ns = tl.arange(0, BLOCK_N)
    y = tl.zeros((ROWS, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, H, BLOCK_K):
        ks = k0 + tl.arange(0, BLOCK_K)
        x = tl.load(X + rows[:, None] * H + ks[None, :], mask=live[:, None], other=0.0)
        n = (x.to(tl.float32) * rstd[:, None]).to(tl.bfloat16)
        s = tl.load(S + ks).to(tl.float32)[None, :]
        m = (n.to(tl.float32) * s).to(tl.bfloat16)
        w = tl.load(W + ns[:, None] * stride_w + ks[None, :], mask=(ns < N)[:, None], other=0.0)
        y = tl.dot(m, tl.trans(w), y)
    b = tl.load(B + ns, mask=ns < N, other=0.0).to(tl.float32)[None, :]
    tl.store(
        OUT + rows[:, None] * N + ns[None, :],
        (y + b).to(tl.bfloat16),
        mask=live[:, None] & (ns < N)[None, :],
    )


@triton.jit
def _norm_backward_kernel(
    G, X, RSTD, W, DX, M, PART, T, inv_h,
    H: tl.constexpr, ROWS: tl.constexpr, STRIP: tl.constexpr, WIDE: tl.constexpr,
    ROUND_N: tl.constexpr, SUM_DX: tl.constexpr, KEEP_M: tl.constexpr, PARTS: tl.constexpr,
):  # fmt: skip
    """VJP of ``norm(x) * w`` for one tile of rows: ``dx``, the tile's ``dw`` and, on request, more.

    ``dx = rstd * (g w - xhat <g w, xhat> / H)`` with ``xhat = rstd x``. ``SUM_DX`` adds the
    tile's column sums of ``dx`` (an embed's bias gradient), ``KEEP_M`` stores
    ``bf16(bf16(xhat) * w)``, the input the head's GEMM consumed.
    """
    tile = tl.program_id(0).to(tl.int64)
    rows = tile * ROWS + tl.arange(0, ROWS)
    live = (rows < T)[:, None]
    rstd = tl.load(RSTD + rows, mask=rows < T, other=0.0)[:, None]
    acc = tl.zeros((ROWS, STRIP), dtype=tl.float32)
    for h0 in range(0, H, WIDE):
        cols = h0 + tl.arange(0, WIDE)
        at = rows[:, None] * H + cols[None, :]
        g = tl.load(G + at, mask=live, other=0.0).to(tl.float32)
        x = tl.load(X + at, mask=live, other=0.0).to(tl.float32)
        w = tl.load(W + cols).to(tl.float32)[None, :]
        acc = _add_strips(acc, (g * w) * (x * rstd), ROWS, STRIP, WIDE)
    s = _fold_half(acc, ROWS, 128)
    s = _fold_half(s, ROWS, 64)
    s = _fold_half(s, ROWS, 32)
    s = _fold_half(s, ROWS, 16)
    s = _fold_half(s, ROWS, 8)
    s = _fold_half(s, ROWS, 4)
    s = _fold_half(s, ROWS, 2)
    dot = tl.reshape(s, (ROWS, 1)) * inv_h
    for h0 in range(0, H, WIDE):
        cols = h0 + tl.arange(0, WIDE)
        at = rows[:, None] * H + cols[None, :]
        g = tl.load(G + at, mask=live, other=0.0).to(tl.float32)
        x = tl.load(X + at, mask=live, other=0.0).to(tl.float32)
        w = tl.load(W + cols).to(tl.float32)[None, :]
        xhat = x * rstd
        n = xhat.to(tl.bfloat16).to(tl.float32) if ROUND_N else xhat
        dx = (rstd * (g * w - xhat * dot)).to(tl.bfloat16)
        tl.store(DX + at, dx, mask=live)
        tl.store(PART + tile * PARTS * H + cols, tl.sum(g * n, axis=0))
        if SUM_DX:
            tl.store(PART + (tile * PARTS + 1) * H + cols, tl.sum(dx.to(tl.float32), axis=0))
        if KEEP_M:
            tl.store(M + at, (n * w).to(tl.bfloat16), mask=live)


@triton.jit
def _fold_kernel(PART, OUT, tiles, WIDTH, GROUP: tl.constexpr, BLOCK: tl.constexpr):
    """Column sums of the tile partials: fixed ``GROUP``-tile sums, added in ascending order."""
    cols = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for t0 in range(0, tiles, GROUP):
        ts = t0 + tl.arange(0, GROUP)
        at = ts.to(tl.int64)[:, None] * WIDTH + cols[None, :]
        acc = acc + tl.sum(tl.load(PART + at, mask=(ts < tiles)[:, None], other=0.0), axis=0)
    tl.store(OUT + cols, acc)


# ----------------------------------------------------------------------------- host side


def _check(name: str, x: Tensor, hidden: int, **tensors: Tensor) -> None:
    for key, t in (("x", x), *tensors.items()):
        if not t.is_cuda or t.dtype != BF:
            raise TypeError(f"{name}: {key} must be a bf16 CUDA tensor")
        if t.device != x.device:
            raise ValueError(f"{name}: {key} must be on {x.device}, got {t.device}")
    if x.dim() != 2:
        raise ValueError(f"{name}: x must be [tokens, width], got {tuple(x.shape)}")
    if hidden < 2 * _STRIP or hidden & (hidden - 1):
        raise ValueError(f"{name}: the hidden width must be a power of two >= 256, got {hidden}")


def _shape(name: str, key: str, t: Tensor, want: tuple[int, ...]) -> None:
    if tuple(t.shape) != want:
        raise ValueError(f"{name}: {key} must be {list(want)}, got {list(t.shape)}")


def _norm_backward(
    grad: Tensor, x: Tensor, rstd: Tensor, w: Tensor, *, round_n: bool, sum_dx: bool, keep_m: bool
) -> tuple[Tensor, Tensor, Tensor | None, Tensor | None]:
    """``(dx, dw, column sums of dx, m)`` of ``norm(x) * w``; the sums are fp32."""
    rows, hidden = x.shape
    grad = grad.contiguous()
    dx = torch.empty_like(x)
    m = torch.empty_like(x) if keep_m else None
    tiles, parts = triton.cdiv(rows, _NORM_ROWS), 2 if sum_dx else 1
    out = torch.zeros(parts * hidden, device=x.device, dtype=F32)
    if rows:
        part = torch.empty((tiles, parts * hidden), device=x.device, dtype=F32)
        _norm_backward_kernel[(tiles,)](
            grad, x, rstd, w, dx, dx if m is None else m, part, rows, 1.0 / hidden,
            H=hidden, ROWS=_NORM_ROWS, STRIP=_STRIP, WIDE=min(4 * _STRIP, hidden),
            ROUND_N=round_n, SUM_DX=sum_dx, KEEP_M=keep_m, PARTS=parts,
            num_warps=4, enable_fp_fusion=False,
        )  # fmt: skip
        _fold_kernel[(parts * hidden // 64,)](
            part, out, tiles, parts * hidden, GROUP=64, BLOCK=64, num_warps=4
        )
    return dx, out[:hidden], out[hidden:] if sum_dx else None, m


def _record(kind: str) -> None:
    record_backward(
        f"vidu_s3_{kind}",
        kernel_id=f"{KERNEL_ID['backward']}+{dm.KERNEL_ID['tma']}",
        impl=BACKWARD_IMPL,
        family="triton",
    )


class _EmbedFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, bias, norm_weight, order):
        tokens, width = x.shape
        hidden = weight.shape[0]
        x = x.contiguous()
        out = torch.empty((tokens, hidden), device=x.device, dtype=BF)
        rstd = torch.empty(tokens, device=x.device, dtype=F32)
        # Without a backward the pre-norm rows live in the output until they are normed.
        pre = torch.empty_like(out) if any(ctx.needs_input_grad) else out
        if tokens:
            _linear_kernel[(triton.cdiv(tokens, _ROWS), hidden // _LINEAR_COLS)](
                x, weight, bias, pre, tokens, width, x.stride(0), weight.stride(0),
                H=hidden, ROWS=_ROWS, COLS=_LINEAR_COLS, BLOCK_K=_BLOCK_K, num_warps=4,
            )  # fmt: skip
            _affine_norm_kernel[(triton.cdiv(tokens, _NORM_ROWS),)](
                pre, norm_weight, out, rstd, tokens, EPS, 1.0 / hidden,
                H=hidden, ROWS=_NORM_ROWS, STRIP=_STRIP, WIDE=min(4 * _STRIP, hidden),
                MINI=order == "mini", num_warps=4, enable_fp_fusion=False,
            )  # fmt: skip
        ctx.order = order
        ctx.save_for_backward(x, weight, norm_weight, pre, rstd)
        return out

    @staticmethod
    def backward(ctx, grad):
        x, weight, norm_weight, pre, rstd = ctx.saved_tensors
        need_x, need_w, need_b, need_n = ctx.needs_input_grad[:4]
        dh, dn, db, _ = _norm_backward(
            grad, pre, rstd, norm_weight, round_n=ctx.order == "pro", sum_dx=need_b, keep_m=False
        )
        _record("embed")
        return (
            dm._dx(dh, weight, "tma", lora=False) if need_x else None,
            dm._dw(dh, x, "tma", weight.dtype) if need_w else None,
            db.to(BF) if db is not None else None,
            dn.to(BF) if need_n else None,
            None,
        )


def embed(x: Tensor, weight: Tensor, bias: Tensor, norm_weight: Tensor, *, order: NormOrder):
    """``rms_norm(x W^T + b) * norm_weight`` for ``[T, K]`` bf16 tokens; ``[T, hidden]`` bf16."""
    hidden = weight.shape[0]
    _check("embed", x, hidden, weight=weight, bias=bias, norm_weight=norm_weight)
    _shape("embed", "weight", weight, (hidden, x.shape[1]))
    _shape("embed", "bias", bias, (hidden,))
    _shape("embed", "norm_weight", norm_weight, (hidden,))
    if order not in ("mini", "pro"):
        raise ValueError(f"order must be 'pro' or 'mini', got {order!r}")
    with torch.cuda.device(x.device):  # Triton launches on the current device
        return _EmbedFn.apply(
            x, weight.contiguous(), bias.contiguous(), norm_weight.contiguous(), order
        )


class _HeadFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, table, step, weight, bias):
        tokens, hidden = x.shape
        channels = weight.shape[0]
        x = x.contiguous()
        scale = table[step].to(BF).contiguous()
        out = torch.empty((tokens, channels), device=x.device, dtype=BF)
        rstd = torch.empty(tokens, device=x.device, dtype=F32)
        if tokens:
            _head_kernel[(triton.cdiv(tokens, _ROWS),)](
                x, scale, weight, bias, out, rstd, tokens, channels, weight.stride(0),
                EPS, 1.0 / hidden,
                H=hidden, ROWS=_ROWS, STRIP=_STRIP, WIDE=2 * _STRIP, BLOCK_K=_BLOCK_K,
                BLOCK_N=max(16, triton.next_power_of_2(channels)),
                num_warps=8, enable_fp_fusion=False,
            )  # fmt: skip
        ctx.table_meta = (table.shape, table.dtype, step)
        ctx.save_for_backward(x, scale, weight, rstd)
        return out

    @staticmethod
    def backward(ctx, grad):
        x, scale, weight, rstd = ctx.saved_tensors
        need_x, need_t, _, need_w, need_b = ctx.needs_input_grad[:5]
        dy = grad.contiguous()
        dx = ds = m = d_table = None
        if need_w and not (need_x or need_t):
            # Only the GEMM input is needed: the kernel's bf16(bf16(rstd x) * scale) again.
            m = (x.float() * rstd[:, None]).to(BF) * scale
        elif need_x or need_t:
            g = dm._dx(dy, weight, "tma", lora=False).contiguous()
            dx, ds, _, m = _norm_backward(
                g, x, rstd, scale, round_n=True, sum_dx=False, keep_m=need_w
            )
        if need_t:
            shape, dtype, step = ctx.table_meta
            d_table = torch.zeros(shape, device=x.device, dtype=dtype)
            d_table[step] = ds.to(dtype)
        _record("velocity_head")
        return (
            dx if need_x else None,
            d_table,
            None,
            dm._dw(dy, m, "tma", weight.dtype) if need_w else None,
            dy.float().sum(0).to(BF) if need_b else None,
        )


def velocity_head(x: Tensor, table: Tensor, step: int, weight: Tensor, bias: Tensor) -> Tensor:
    """``linear(norm(x) * table[step])`` for ``[T, hidden]`` bf16 tokens; ``[T, channels]`` bf16.

    ``table`` is ``[steps, hidden]``, bf16 or fp32 holding bf16 values, which keeps its
    gradient in fp32 for :func:`final_scale_table`.
    """
    hidden = x.shape[-1]
    _check("velocity_head", x, hidden, weight=weight, bias=bias)
    _shape("velocity_head", "weight", weight, (weight.shape[0], hidden))
    _shape("velocity_head", "bias", bias, (weight.shape[0],))
    if table.dim() != 2 or table.shape[1] != hidden or table.dtype not in (BF, F32):
        raise ValueError(f"velocity_head: table must be [steps, {hidden}] bf16 or fp32")
    if table.device != x.device:
        raise ValueError("velocity_head: table must be on the tokens' device")
    if not 0 <= step < table.shape[0]:
        raise IndexError(f"step {step} out of range [0, {table.shape[0]})")
    with torch.cuda.device(x.device):
        return _HeadFn.apply(x, table, int(step), weight.contiguous(), bias.contiguous())


# ----------------------------------------------------------------------------- scale table


class _ScaleTableFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, temb, weight, bias, dtype):
        w, b, e = (t.detach().to("cpu", BF) for t in (weight, bias, temb))
        with torch.autocast("cpu", enabled=False):
            table = torch.cat([1 + F.linear(F.silu(e[s : s + 1]), w, b) for s in range(len(e))])
        ctx.bias_like = (bias.device, bias.dtype)
        ctx.save_for_backward(temb, weight)
        return table.to(weight.device, dtype)

    @staticmethod
    def backward(ctx, grad):
        temb, weight = ctx.saved_tensors
        d_pre = grad.to(weight.device, F32)
        grads = adaln.projection_backward(
            d_pre,
            temb,
            weight,
            fp32_silu=False,
            needs=ctx.needs_input_grad[:3],
            bias_like=ctx.bias_like,
        )
        record_backward(
            "vidu_s3_final_scale_table",
            kernel_id="rl_engine.backends.shared.triton.gemm.det_gemm._det_gemm_fp32_kernel",
            impl="fp32_stepwise_outer_fold_det_gemm_fp32_dinput",
            family="triton",
        )
        return (*grads, None)


def final_scale_table(
    temb: Tensor, weight: Tensor, bias: Tensor, *, dtype: torch.dtype = BF
) -> Tensor:
    """``[steps, hidden]`` rows ``1 + Linear(SiLU(t))`` of the final layer.

    The forward is the released CPU bf16 evaluation, one row per GEMM; SiLU runs in bf16 for
    every variant. Differentiable in all three inputs, steps folded in ascending order.
    """
    hidden = temb.shape[-1]
    _shape("final_scale_table", "temb", temb, (temb.shape[0], hidden))
    _shape("final_scale_table", "weight", weight, (hidden, hidden))
    _shape("final_scale_table", "bias", bias, (hidden,))
    if dtype not in (BF, F32):
        raise TypeError("table dtype must be bf16 or fp32")
    return _ScaleTableFn.apply(temb, weight, bias, dtype)


def contract() -> dict[str, str]:
    """Provenance of both operators for evidence JSON."""
    return {
        "forward": f"{KERNEL_ID['embed']}, {KERNEL_ID['velocity_head']}",
        "gemm": "bf16 mma, fp32 accumulator, 64-wide k steps in order, no split-k",
        "backward": BACKWARD_IMPL,
    }
