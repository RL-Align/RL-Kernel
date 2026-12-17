# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Triton RoPE kernel (GPT-NeoX / HF rotate-half), matching NativeRoPEOp.

For a token at absolute position ``p`` and head_dim index ``d`` (half = D // 2)::

    inv_freq[i] = theta ** (-i / half)              i in [0, half)
    angle       = p * inv_freq[d % half]
    out[d<half]  = x[d] * cos(angle) - x[d+half] * sin(angle)
    out[d>=half] = x[d] * cos(angle) + x[d-half] * sin(angle)

cos/sin are built in fp32 with the *exact* reference math (``theta ** x``) so the
fp32 path stays bit-close to the gold even at large positions where cos/sin are
numerically sensitive; the Triton kernel does the elementwise rotation in fp32
and rounds back to the input dtype on store.

RoPE is a per-position orthogonal rotation, so the input gradient is the same
rotation with the sine negated::

    grad_x = grad_out * cos - rotate_half(grad_out) * sin

which the same kernel produces when called with ``sin_sign = -1``.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch import Tensor

from rl_engine.backends.extension import _C, _EXT_AVAILABLE
from rl_engine.backends.shared.rope_tables import build_cos_sin

_FUSED_TABLE_BUILDER = (
    getattr(_C, "rope_build_cos_sin", None)
    if (_EXT_AVAILABLE and torch.version.hip is None)
    else None
)


_ROW_TASKS_PER_PROGRAM = 4


@triton.jit
def _rope_kernel(
    x_ptr,  # [n_rows, D] flattened input
    cos_ptr,  # [S, HALF] fp32 cosine cache
    sin_ptr,  # [S, HALF] fp32 sine cache
    out_ptr,  # [n_rows, D] output
    n_rows,
    S,
    seq_len,
    heads,
    SIN_SIGN: tl.constexpr,  # +1.0 forward, -1.0 backward
    HALF: tl.constexpr,  # rotary_dim // 2 (any positive int)
    BLOCK: tl.constexpr,  # next power of two >= HALF
    ROTARY_DIM: tl.constexpr,  # 2 * HALF
    D: tl.constexpr,  # head_dim
    TAIL_BLOCK: tl.constexpr,  # next power of two >= min(tail, 1024)
    ROWS_PER_PROG: tl.constexpr,  # rows handled by one program
    stride_row,
    stride_d,
):
    """Each program handles ROWS_PER_PROG rows (one [B, H, S] vector per row)."""
    base_row = tl.program_id(0) * ROWS_PER_PROG
    d = tl.arange(0, BLOCK)
    mask = d < HALF
    out_dtype = out_ptr.dtype.element_ty
    for rr in tl.static_range(ROWS_PER_PROG):
        row = base_row + rr
        if row < n_rows:
            # 1-D positions: rows are [..., S, D] contiguous so the table index
            # is row % S. For [B, H, S, D] x with [B, S] positions the caller
            # passes heads > 0 and the row -> (b * seq_len + s) mapping avoids
            # the [H, B, S, D] permute copy.
            if heads > 0:
                rows_per_batch = heads * seq_len
                batch = row // rows_per_batch
                seq_idx = batch * seq_len + (row % seq_len)
            else:
                seq_idx = row % S
            cos = tl.load(cos_ptr + seq_idx * HALF + d, mask=mask, other=0.0)
            sin = tl.load(sin_ptr + seq_idx * HALF + d, mask=mask, other=0.0) * SIN_SIGN

            base = row * stride_row
            x1 = tl.load(x_ptr + base + d * stride_d, mask=mask, other=0.0).to(tl.float32)
            x2 = tl.load(x_ptr + base + (d + HALF) * stride_d, mask=mask, other=0.0).to(
                tl.float32
            )

            out1 = x1 * cos - x2 * sin
            out2 = x2 * cos + x1 * sin

            tl.store(out_ptr + base + d * stride_d, out1.to(out_dtype), mask=mask)
            tl.store(out_ptr + base + (d + HALF) * stride_d, out2.to(out_dtype), mask=mask)

            # Copy the non-rotated tail unchanged in the same launch.
            if ROTARY_DIM < D:
                for tail_start in tl.static_range(ROTARY_DIM, D, TAIL_BLOCK):
                    offs = tail_start + tl.arange(0, TAIL_BLOCK)
                    tail_mask = offs < D
                    vals = tl.load(x_ptr + base + offs * stride_d, mask=tail_mask)
                    tl.store(out_ptr + base + offs * stride_d, vals, mask=tail_mask)


def _build_cos_sin(positions: Tensor, half: int, theta: float, device: torch.device):
    """fp32 cos/sin caches of shape [S, half], identical math to NativeRoPEOp."""
    return build_cos_sin(
        positions, half, theta, device, fused_builder=_FUSED_TABLE_BUILDER
    )


def _launch_rope(
    x: Tensor,
    cos: Tensor,
    sin: Tensor,
    S: int,
    sin_sign: float,
    rotary_dim: int,
    seq_len: int = 0,
    heads: int = 0,
) -> Tensor:
    D = x.shape[-1]
    half = rotary_dim // 2
    x_2d = x.contiguous().reshape(-1, D)
    n_rows = x_2d.shape[0]

    out = torch.empty_like(x_2d)
    if n_rows == 0:
        return out.reshape(x.shape)
    rows_per_prog = _ROW_TASKS_PER_PROGRAM
    grid = (triton.cdiv(n_rows, rows_per_prog),)
    tail = D - rotary_dim
    _rope_kernel[grid](
        x_2d,
        cos,
        sin,
        out,
        n_rows,
        S,
        seq_len,
        heads,
        SIN_SIGN=float(sin_sign),
        HALF=half,
        BLOCK=triton.next_power_of_2(half),
        ROTARY_DIM=rotary_dim,
        D=D,
        TAIL_BLOCK=triton.next_power_of_2(max(1, min(tail, 1024))),
        ROWS_PER_PROG=rows_per_prog,
        stride_row=x_2d.stride(0),
        stride_d=x_2d.stride(1),
    )
    return out.reshape(x.shape)


def _rope_table_mapped(
    x: Tensor,
    positions: Tensor,
    theta: float,
    rotary_dim: int | None,
    *,
    allow_permute: bool = False,
) -> tuple[Tensor, Tensor, Tensor, int, int, int]:
    """Build (x_2d, cos, sin, table_len, seq_len, heads) for [S] or [B, S] positions.

    With ``allow_permute=False`` the ``[B, H, S, D]`` + ``[B, S]`` case keeps x
    in ``[B, H, S, D]`` row order and returns ``(seq, heads)`` so the kernel maps
    each row to its ``b * S + s`` table row without materializing the
    ``[H, B, S, D]`` permute copy.
    """
    D = x.shape[-1]
    if D % 2 != 0:
        raise ValueError(f"RoPE head_dim must be even, got {D}")
    if rotary_dim is None:
        rotary_dim = D
    if rotary_dim <= 0 or rotary_dim % 2 != 0 or rotary_dim > D:
        raise ValueError(f"rotary_dim must be a positive even int <= head_dim {D}, got {rotary_dim}")
    if positions.dim() == 1:
        table_len = int(positions.shape[0])
        n_rows = x.numel() // D
        if n_rows % table_len != 0:
            raise ValueError(
                f"row count {n_rows} not divisible by seq length {table_len}; "
                "expected a [..., S, D] contiguous layout."
            )
        x_2d = x.contiguous().reshape(-1, D)
        cos, sin = _build_cos_sin(positions, rotary_dim // 2, float(theta), x.device)
        return x_2d, cos, sin, table_len, 0, 0
    if positions.dim() != 2:
        raise ValueError(f"positions must be [S] or [B, S], got shape {tuple(positions.shape)}")
    batch, seq = positions.shape
    if x.shape[0] != batch or x.shape[-2] != seq:
        raise ValueError(
            f"positions {tuple(positions.shape)} is incompatible with x {tuple(x.shape)}; "
            "expected x [B, ..., S, D]"
        )
    table_len = batch * seq
    if x.dim() == 4:
        if allow_permute:
            x_2d = x.permute(1, 0, 2, 3).contiguous().reshape(-1, D)
            if x_2d.shape[0] % table_len != 0:
                raise ValueError(f"row count {x_2d.shape[0]} not divisible by B*S={table_len}")
            cos, sin = _build_cos_sin(
                positions.reshape(-1), rotary_dim // 2, float(theta), x.device
            )
            return x_2d, cos, sin, table_len, 0, 0
        x_2d = x.contiguous().reshape(-1, D)
        if x_2d.shape[0] % table_len != 0:
            raise ValueError(f"row count {x_2d.shape[0]} not divisible by B*S={table_len}")
        cos, sin = _build_cos_sin(positions.reshape(-1), rotary_dim // 2, float(theta), x.device)
        return x_2d, cos, sin, table_len, int(seq), int(x.shape[1])
    if x.dim() != 3:
        raise ValueError(
            f"RoPE [B, S] positions require x [B, S, D] or [B, H, S, D], got {x.dim()}D"
        )
    x_2d = x.contiguous().reshape(-1, D)
    if x_2d.shape[0] % table_len != 0:
        raise ValueError(f"row count {x_2d.shape[0]} not divisible by B*S={table_len}")
    cos, sin = _build_cos_sin(positions.reshape(-1), rotary_dim // 2, float(theta), x.device)
    return x_2d, cos, sin, table_len, 0, 0


def _rope_table(
    x: Tensor, positions: Tensor, theta: float, rotary_dim: int | None
) -> tuple[Tensor, Tensor, Tensor, int]:
    x_2d, cos, sin, table_len, _seq_len, _heads = _rope_table_mapped(
        x, positions, theta, rotary_dim, allow_permute=True
    )
    return x_2d, cos, sin, table_len


def _restore_rope(out_2d: Tensor, x: Tensor, positions: Tensor) -> Tensor:
    if positions.dim() == 1 or x.dim() != 4:
        return out_2d.reshape(x.shape)
    heads, batch, seq, dim = x.shape[1], x.shape[0], x.shape[2], x.shape[3]
    return out_2d.reshape(heads, batch, seq, dim).permute(1, 0, 2, 3).contiguous()


def _rope_forward_no_grad(
    x: Tensor, positions: Tensor, theta: float, rotary_dim: int | None
) -> Tensor:
    x_2d, cos, sin, table_len, seq_len, heads = _rope_table_mapped(
        x, positions, theta, rotary_dim, allow_permute=False
    )
    rd = x_2d.shape[-1] if rotary_dim is None else rotary_dim
    out_2d = _launch_rope(
        x_2d, cos, sin, table_len, sin_sign=1.0, rotary_dim=rd, seq_len=seq_len, heads=heads
    )
    return out_2d.reshape(x.shape)


class _RoPEFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: Tensor, positions: Tensor, theta: float, rotary_dim: int | None) -> Tensor:
        x_2d, cos, sin, table_len, seq_len, heads = _rope_table_mapped(
            x, positions, theta, rotary_dim, allow_permute=False
        )
        ctx.save_for_backward(cos, sin)
        ctx.seq_len = table_len
        ctx.row_seq_len = seq_len
        ctx.row_heads = heads
        ctx.x_shape = tuple(x.shape)
        ctx.rotary_dim = x_2d.shape[-1] if rotary_dim is None else rotary_dim
        out_2d = _launch_rope(
            x_2d,
            cos,
            sin,
            table_len,
            sin_sign=1.0,
            rotary_dim=ctx.rotary_dim,
            seq_len=seq_len,
            heads=heads,
        )
        return out_2d.reshape(x.shape)

    @staticmethod
    def backward(ctx, grad_out: Tensor):
        cos, sin = ctx.saved_tensors
        grad_x = None
        if ctx.needs_input_grad[0]:
            grad_x = _launch_rope(
                grad_out,
                cos,
                sin,
                ctx.seq_len,
                sin_sign=-1.0,
                rotary_dim=ctx.rotary_dim,
                seq_len=ctx.row_seq_len,
                heads=ctx.row_heads,
            ).reshape(grad_out.shape)
        return grad_x, None, None, None


class TritonRoPEOp:
    """Triton RoPE op (GPT-NeoX rotate-half), differentiable w.r.t. ``x``.

    Qwen3 defaults: theta=1e6, head_dim=128, full-dimension rotation. cos/sin are
    computed in fp32 from ``positions`` and ``theta`` (matching the reference) and
    the rotation runs in a Triton kernel -- no external cos/sin cache is accepted.
    """

    op_class = "elementwise"

    def __call__(
        self,
        x: Tensor,
        positions: Tensor,
        *,
        theta: float = 1_000_000.0,
        rotary_dim: int | None = None,
    ) -> Tensor:
        return self.forward(x, positions, theta=theta, rotary_dim=rotary_dim)

    def forward(
        self,
        x: Tensor,
        positions: Tensor,
        *,
        theta: float = 1_000_000.0,
        rotary_dim: int | None = None,
    ) -> Tensor:
        if x.device.type not in ("cuda", "hip", "xpu", "musa"):
            raise RuntimeError(f"TritonRoPEOp requires a GPU tensor, got device '{x.device}'.")
        if not torch.is_grad_enabled() or not x.requires_grad:
            return _rope_forward_no_grad(x, positions, theta, rotary_dim)
        return _RoPEFunction.apply(x, positions, theta, rotary_dim)
