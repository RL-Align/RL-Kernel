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

which the same kernel produces when called with the backward path.

Performance notes:
- One fused kernel launch evaluates the trig once per token position and loops
  over the heads inside the program. No cos/sin table allocation or transpose
  copy is made per call.
- The frequency table is cached per (device, head_dim, theta, angle_form).
- ``angle_form="divide"`` uses exact IEEE division (``tl.div_rn``) and disables
  FMA contraction to match RLinf's eager forward bytewise output. Its backward
  computes the inverse rotation in FP32 and rounds once to the input dtype.
  Divide requires an explicit layout (``"bhsd"`` or ``"bshd"``).
- The historical ``inverse`` path keeps default fusion; backward negates via
  ``sin = sin * -1.0`` to preserve its pre-row-10 bit pattern.
"""

from __future__ import annotations

from functools import lru_cache

import torch
import triton
import triton.language as tl
from torch import Tensor


@triton.jit
def _rope_kernel(
    x_ptr,  # [n_rows, D] flattened input
    positions_ptr,  # [table_len] flattened positions
    freq_ptr,  # [HALF] fp32 frequency table
    out_ptr,  # [n_rows, D] output
    n_tokens,
    heads,
    seq_len,
    table_len,
    HALF: tl.constexpr,  # D // 2, power-of-two block width
    DIVIDE: tl.constexpr,
    LAYOUT: tl.constexpr,  # 0 = BSHD/flat, 1 = BHSD
    BACKWARD: tl.constexpr,
    stride_row,
    stride_d,
):
    """One program per token; loads x/cos/sin once and loops over heads."""
    token = tl.program_id(0)
    if token >= n_tokens:
        return

    pos_idx = token % table_len
    pos = tl.load(positions_ptr + pos_idx).to(tl.float32)
    d = tl.arange(0, HALF)
    freq = tl.load(freq_ptr + d)
    if DIVIDE:
        # RLinf evaluates ``pos / timescale``; Triton's default ``/`` lowers to
        # an approximate divide on CUDA and is not byte-identical to torch.
        angles = tl.div_rn(pos, freq)
    else:
        angles = pos * freq
    cos = tl.cos(angles)
    sin = tl.sin(angles)
    if BACKWARD:
        # Use a multiply so the historical inverse path keeps its exact
        # pre-row-10 fusion pattern; unary negation changed BF16/FP32 bits.
        sin = sin * -1.0

    out_dtype = out_ptr.dtype.element_ty
    for h in range(0, heads):
        if LAYOUT == 0:
            row = token * heads + h
        else:
            row = (token // seq_len) * (heads * seq_len) + h * seq_len + (token % seq_len)
        base = row * stride_row
        x1 = tl.load(x_ptr + base + d * stride_d).to(tl.float32)
        x2 = tl.load(x_ptr + base + (d + HALF) * stride_d).to(tl.float32)

        out1 = (x1 * cos - x2 * sin).to(out_dtype)
        out2 = (x2 * cos + x1 * sin).to(out_dtype)

        tl.store(out_ptr + base + d * stride_d, out1)
        tl.store(out_ptr + base + (d + HALF) * stride_d, out2)


_ANGLE_FORMS = ("inverse", "divide")
_LAYOUTS = ("auto", "bhsd", "bshd")


def _validate_rope_options(angle_form: str, layout: str) -> None:
    if angle_form not in _ANGLE_FORMS:
        raise ValueError(f"angle_form must be one of {_ANGLE_FORMS}, got {angle_form!r}")
    if layout not in _LAYOUTS:
        raise ValueError(f"layout must be one of {_LAYOUTS}, got {layout!r}")
    if angle_form == "divide" and layout == "auto":
        raise ValueError("angle_form='divide' requires an explicit layout: 'bhsd' or 'bshd'")


def _resolve_layout(x: Tensor, positions: Tensor, layout: str) -> str:
    if layout != "auto":
        return layout
    if positions.dim() == 1 and x.dim() == 4 and x.shape[1] == positions.shape[0]:
        if x.shape[-2] != positions.shape[0]:
            return "bshd"
        return "bhsd"
    if (
        positions.dim() == 2
        and x.ndim >= 3
        and x.shape[0] == positions.shape[0]
        and x.shape[1] == positions.shape[1]
        and x.shape[-2] != positions.shape[1]
    ):
        return "bshd"
    return "bhsd"


@lru_cache(maxsize=64)
def _freq_table(
    device: torch.device,
    half: int,
    theta: float,
    angle_form: str,
) -> Tensor:
    """Cached FP32 frequency table (timescale for divide, inverse freq otherwise)."""
    # inference_mode(False) keeps a cache populated during inference reusable
    # by later training calls (inference tensors cannot be saved for backward).
    with torch.inference_mode(False), torch.no_grad():
        if angle_form == "divide":
            head_dim = 2 * half
            freq_exponents = (2.0 / head_dim) * torch.arange(
                0, half, dtype=torch.float32, device=device
            )
            return (theta**freq_exponents).contiguous()
        inv_freq = 1.0 / (
            theta ** (torch.arange(0, half, dtype=torch.float32, device=device) / half)
        )
        return inv_freq.contiguous()


def _num_warps(half: int) -> int:
    """One lane per element when possible; capped for wide head dimensions."""
    return max(1, min(4, half // 32))


def _rope_geometry(
    x: Tensor, positions: Tensor, layout: str
) -> tuple[str, int, int, int, int, int]:
    """Validate inputs and return (layout, layout_mode, heads, seq_len, table_len, n_tokens)."""
    layout = _resolve_layout(x, positions, layout)
    D = x.shape[-1]
    if D % 2 != 0:
        raise ValueError(f"RoPE head_dim must be even, got {D}")
    if positions.dim() == 1:
        seq_len = int(positions.shape[0])
        table_len = seq_len
        if layout == "bshd" and x.dim() == 4:
            batch, seq, heads, _ = x.shape
            if seq != seq_len:
                raise ValueError(
                    f"positions {tuple(positions.shape)} is incompatible with x {tuple(x.shape)}; "
                    f"expected sequence length {seq_len} on dim 1 for layout='bshd'"
                )
            n_tokens = int(batch) * seq_len
            return layout, 0, int(heads), seq_len, table_len, n_tokens
        if x.dim() == 4:
            if x.shape[2] != seq_len:
                raise ValueError(
                    f"positions {tuple(positions.shape)} is incompatible with x {tuple(x.shape)}; "
                    "expected a [B, H, S, D] layout"
                )
            batch, heads = x.shape[0], x.shape[1]
            n_tokens = int(batch) * seq_len
            return layout, 1, int(heads), seq_len, table_len, n_tokens
        if x.dim() in (2, 3):
            n_rows = x.numel() // D
            if n_rows % seq_len != 0:
                raise ValueError(
                    f"row count {n_rows} not divisible by seq length {seq_len}; "
                    "expected a [..., S, D] contiguous layout."
                )
            return layout, 0, 1, seq_len, table_len, int(n_rows)
        raise ValueError(
            f"positions {tuple(positions.shape)} is incompatible with x {tuple(x.shape)}; "
            "expected a [..., S, D] layout"
        )

    if positions.dim() != 2:
        raise ValueError(f"positions must be [S] or [B, S], got shape {tuple(positions.shape)}")
    batch, seq_len = positions.shape
    batch, seq_len = int(batch), int(seq_len)
    table_len = batch * seq_len
    if layout == "bshd":
        if x.ndim not in (3, 4) or x.shape[0] != batch or x.shape[1] != seq_len:
            raise ValueError(
                f"positions {tuple(positions.shape)} is incompatible with x {tuple(x.shape)}; "
                "expected x [B, S, ..., D] for layout='bshd'"
            )
        heads = int(x.shape[2]) if x.ndim == 4 else 1
        return layout, 0, heads, seq_len, table_len, batch * seq_len
    if x.ndim not in (3, 4) or x.shape[0] != batch or x.shape[-2] != seq_len:
        raise ValueError(
            f"positions {tuple(positions.shape)} is incompatible with x {tuple(x.shape)}; "
            "expected x [B, ..., S, D]"
        )
    heads = int(x.shape[1]) if x.ndim == 4 else 1
    return layout, 1, heads, seq_len, table_len, batch * seq_len


def _prepare_rope(
    x: Tensor,
    positions: Tensor,
    theta: float,
    angle_form: str,
    layout: str,
) -> tuple[Tensor, Tensor, int, int, int, int, int, int]:
    """Validate and build compact metadata/frequency table for kernel launch."""
    _validate_rope_options(angle_form, layout)
    (
        layout,
        layout_mode,
        heads,
        seq_len,
        table_len,
        n_tokens,
    ) = _rope_geometry(x, positions, layout)
    D = x.shape[-1]
    positions_flat = positions.to(device=x.device).contiguous().reshape(-1)
    if positions_flat.numel() != table_len:
        raise ValueError(
            f"positions {tuple(positions.shape)} is incompatible with x {tuple(x.shape)}"
        )
    freq = _freq_table(x.device, D // 2, float(theta), angle_form)
    return positions_flat, freq, layout_mode, heads, seq_len, table_len, n_tokens, D


def _launch_rope(
    x: Tensor,
    positions_flat: Tensor,
    freq: Tensor,
    *,
    layout_mode: int,
    heads: int,
    seq_len: int,
    table_len: int,
    n_tokens: int,
    D: int,
    angle_form: str,
    backward: bool,
) -> Tensor:
    half = D // 2
    x_rows = x.contiguous().reshape(-1, D)
    if n_tokens == 0:
        return torch.empty_like(x).contiguous()

    out_rows = torch.empty_like(x_rows)
    _rope_kernel[(n_tokens,)](
        x_rows,
        positions_flat,
        freq,
        out_rows,
        n_tokens,
        heads,
        seq_len,
        table_len,
        HALF=half,
        DIVIDE=angle_form == "divide",
        LAYOUT=layout_mode,
        BACKWARD=bool(backward),
        stride_row=x_rows.stride(0),
        stride_d=x_rows.stride(1),
        num_warps=_num_warps(half),
        # RLinf's eager rotation rounds both products before the add/sub.
        # Contracting them into one FMA changes 1 ULP in some BF16 outputs.
        # The historical inverse path keeps Triton's default fusion.
        enable_fp_fusion=angle_form != "divide",
    )
    return out_rows.reshape(x.shape)


class _RoPEFunction(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: Tensor,
        positions: Tensor,
        theta: float,
        angle_form: str,
        layout: str,
    ) -> Tensor:
        (
            positions_flat,
            freq,
            layout_mode,
            heads,
            seq_len,
            table_len,
            n_tokens,
            D,
        ) = _prepare_rope(x, positions, theta, angle_form, layout)
        ctx.save_for_backward(positions_flat, freq)
        ctx.layout_mode = layout_mode
        ctx.heads = heads
        ctx.seq_len = seq_len
        ctx.table_len = table_len
        ctx.n_tokens = n_tokens
        ctx.D = D
        ctx.angle_form = angle_form
        return _launch_rope(
            x,
            positions_flat,
            freq,
            layout_mode=layout_mode,
            heads=heads,
            seq_len=seq_len,
            table_len=table_len,
            n_tokens=n_tokens,
            D=D,
            angle_form=angle_form,
            backward=False,
        )

    @staticmethod
    def backward(ctx, grad_out: Tensor):
        positions_flat, freq = ctx.saved_tensors
        grad_x = None
        if ctx.needs_input_grad[0]:
            grad_x = _launch_rope(
                grad_out,
                positions_flat,
                freq,
                layout_mode=ctx.layout_mode,
                heads=ctx.heads,
                seq_len=ctx.seq_len,
                table_len=ctx.table_len,
                n_tokens=ctx.n_tokens,
                D=ctx.D,
                angle_form=ctx.angle_form,
                backward=True,
            )
        return grad_x, None, None, None, None


class TritonRoPEOp:
    """Triton RoPE op (GPT-NeoX rotate-half), differentiable w.r.t. ``x``.

    Qwen3 defaults: theta=1e6, head_dim=128, full-dimension rotation. cos/sin are
    computed in fp32 from ``positions`` and ``theta`` (matching the reference) and
    the rotation runs in a Triton kernel -- no external cos/sin cache is accepted.

    ``angle_form`` selects the angle construction: ``"inverse"`` keeps the
    historical ``pos * (1 / theta ** (2*i/head_dim))`` path; ``"divide"`` uses
    RLinf's pi0.5 ``pos / theta ** (2*i/head_dim)`` formula. ``layout`` is the
    4D input layout for 2D positions or 1D BSHD positions: ``"bhsd"`` or
    ``"bshd"``; ``"divide"`` requires an explicit layout.
    """

    op_class = "elementwise"

    def __init__(self, *, angle_form: str = "inverse", layout: str = "auto") -> None:
        _validate_rope_options(angle_form, layout)
        self.angle_form = angle_form
        self.layout = layout

    def __call__(
        self,
        x: Tensor,
        positions: Tensor,
        *,
        theta: float = 1_000_000.0,
        angle_form: str | None = None,
        layout: str | None = None,
    ) -> Tensor:
        return self.forward(x, positions, theta=theta, angle_form=angle_form, layout=layout)

    def forward(
        self,
        x: Tensor,
        positions: Tensor,
        *,
        theta: float = 1_000_000.0,
        angle_form: str | None = None,
        layout: str | None = None,
    ) -> Tensor:
        if x.device.type not in ("cuda", "hip", "xpu", "musa"):
            raise RuntimeError(f"TritonRoPEOp requires a GPU tensor, got device '{x.device}'.")
        use_angle_form = self.angle_form if angle_form is None else angle_form
        use_layout = self.layout if layout is None else layout
        _validate_rope_options(use_angle_form, use_layout)
        if not (torch.is_grad_enabled() and x.requires_grad):
            (
                positions_flat,
                freq,
                layout_mode,
                heads,
                seq_len,
                table_len,
                n_tokens,
                D,
            ) = _prepare_rope(x, positions, theta, use_angle_form, use_layout)
            return _launch_rope(
                x,
                positions_flat,
                freq,
                layout_mode=layout_mode,
                heads=heads,
                seq_len=seq_len,
                table_len=table_len,
                n_tokens=n_tokens,
                D=D,
                angle_form=use_angle_form,
                backward=False,
            )
        return _RoPEFunction.apply(x, positions, theta, use_angle_form, use_layout)
