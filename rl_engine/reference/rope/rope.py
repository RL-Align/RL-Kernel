# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

from __future__ import annotations

import torch
from torch import Tensor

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


def _build_cos_sin_table(
    positions: Tensor,
    half: int,
    theta: float,
    device: torch.device,
    *,
    angle_form: str,
) -> tuple[Tensor, Tensor]:
    pos = positions.to(device=device, dtype=torch.float32).reshape(-1, 1)
    if angle_form == "divide":
        head_dim = 2 * half
        freq_exponents = (2.0 / head_dim) * torch.arange(
            0, half, dtype=torch.float32, device=device
        )
        timescale = float(theta) ** freq_exponents
        freqs = pos / timescale[None, :]
    else:
        inv_freq = 1.0 / (
            float(theta) ** (torch.arange(0, half, dtype=torch.float32, device=device) / half)
        )
        freqs = pos * inv_freq
    return freqs.cos().contiguous(), freqs.sin().contiguous()


def _prepare_rope_rows(x: Tensor, positions: Tensor, layout: str) -> Tensor:
    layout = _resolve_layout(x, positions, layout)
    D = x.shape[-1]
    if D % 2 != 0:
        raise ValueError(f"RoPE head_dim must be even, got {D}")
    if positions.dim() == 1:
        table_len = int(positions.shape[0])
        if layout == "bshd" and x.dim() == 4:
            batch, seq, heads, _ = x.shape
            if seq != table_len:
                raise ValueError(
                    f"positions {tuple(positions.shape)} is incompatible with x {tuple(x.shape)}; "
                    f"expected sequence length {table_len} on dim 1 for layout='bshd'"
                )
            x_rows = x.permute(0, 2, 1, 3).contiguous().reshape(-1, D)
        else:
            x_rows = x.contiguous().reshape(-1, D)
            n_rows = x_rows.shape[0]
            if n_rows % table_len != 0:
                raise ValueError(
                    f"row count {n_rows} not divisible by seq length {table_len}; "
                    "expected a [..., S, D] contiguous layout."
                )
        if x_rows.shape[0] % table_len != 0:
            raise ValueError(f"row count {x_rows.shape[0]} not divisible by seq length {table_len}")
        return x_rows
    if positions.dim() != 2:
        raise ValueError(f"positions must be [S] or [B, S], got shape {tuple(positions.shape)}")
    batch, seq = positions.shape
    if layout == "bshd":
        if x.ndim < 3 or x.shape[0] != batch or x.shape[1] != seq:
            raise ValueError(
                f"positions {tuple(positions.shape)} is incompatible with x {tuple(x.shape)}; "
                "expected x [B, S, ..., D] for layout='bshd'"
            )
    elif x.ndim < 3 or x.shape[0] != batch or x.shape[-2] != seq:
        raise ValueError(
            f"positions {tuple(positions.shape)} is incompatible with x {tuple(x.shape)}; "
            "expected x [B, ..., S, D]"
        )
    if x.dim() == 4:
        if layout == "bshd":
            x_rows = x.permute(2, 0, 1, 3).contiguous().reshape(-1, D)
        else:
            x_rows = x.permute(1, 0, 2, 3).contiguous().reshape(-1, D)
    elif x.dim() == 3:
        x_rows = x.contiguous().reshape(-1, D)
    else:
        raise ValueError(
            f"RoPE [B, S] positions require x [B, S, D] or [B, H, S, D], got {x.dim()}D"
        )
    table_len = batch * seq
    if x_rows.shape[0] % table_len != 0:
        raise ValueError(f"row count {x_rows.shape[0]} not divisible by B*S={table_len}")
    return x_rows


def _restore_rope_rows(
    out_rows: Tensor,
    x: Tensor,
    positions: Tensor,
    layout: str,
) -> Tensor:
    layout = _resolve_layout(x, positions, layout)
    if positions.dim() == 1:
        if layout == "bshd" and x.dim() == 4:
            batch, seq, heads, dim = x.shape
            return out_rows.reshape(batch, heads, seq, dim).permute(0, 2, 1, 3).contiguous()
        return out_rows.reshape(x.shape)
    if x.dim() != 4:
        return out_rows.reshape(x.shape)
    if layout == "bshd":
        batch, seq, heads, dim = x.shape
        return out_rows.reshape(heads, batch, seq, dim).permute(1, 2, 0, 3).contiguous()
    heads, batch, seq, dim = x.shape[1], x.shape[0], x.shape[2], x.shape[3]
    return out_rows.reshape(heads, batch, seq, dim).permute(1, 0, 2, 3).contiguous()


class NativeRoPEOp:
    """Pure PyTorch reference RoPE — GPT-NeoX style (HF rotate-half).

    Qwen3-8B defaults: theta=1e6, head_dim=128, full-dimension rotation (half=64).
    Dimension pairing: (i, i+half) — NOT adjacent (i, i+1).
    cos/sin are computed internally in fp32 from positions and theta — no external
    cos/sin cache is accepted or returned.

    ``angle_form="inverse"`` / ``layout="bhsd"`` preserve the historical Qwen3
    path. ``angle_form="divide"`` requires an explicit layout (for pi0.5 use
    ``"bshd"``) and matches RLinf's pi0.5 ``[B, T, H, D]`` Q/K path with
    ``pos / theta ** (2*i/head_dim)`` angles and one FP32 rounding.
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
        """Apply RoPE in input dtype. Cos/sin always computed in fp32."""
        return self._apply(
            x,
            positions,
            theta=theta,
            angle_form=angle_form,
            layout=layout,
            output_fp32=False,
        )

    def forward_fp32(
        self,
        x: Tensor,
        positions: Tensor,
        *,
        theta: float = 1_000_000.0,
        angle_form: str | None = None,
        layout: str | None = None,
    ) -> Tensor:
        """fp32 gold standard: internal computation and output are fp32."""
        return self._apply(
            x,
            positions,
            theta=theta,
            angle_form=angle_form,
            layout=layout,
            output_fp32=True,
        )

    def _apply(
        self,
        x: Tensor,
        positions: Tensor,
        *,
        theta: float,
        angle_form: str | None,
        layout: str | None,
        output_fp32: bool,
    ) -> Tensor:
        use_angle_form = self.angle_form if angle_form is None else angle_form
        use_layout = self.layout if layout is None else layout
        _validate_rope_options(use_angle_form, use_layout)
        use_layout = _resolve_layout(x, positions, use_layout)
        x_rows = _prepare_rope_rows(x, positions, use_layout)
        D = x.shape[-1]
        half = D // 2
        cos, sin = _build_cos_sin_table(
            positions.reshape(-1),
            half,
            float(theta),
            x.device,
            angle_form=use_angle_form,
        )
        row_index = torch.arange(x_rows.shape[0], device=x.device) % cos.shape[0]
        cos_rows = cos[row_index]
        sin_rows = sin[row_index]
        # Always upcast before the rotation so autograd accumulates in FP32
        # and the input gradient is rounded once at the input-dtype boundary.
        xf = x_rows.float()
        x1, x2 = xf[..., :half], xf[..., half:]
        out_rows = torch.cat([x1 * cos_rows - x2 * sin_rows, x2 * cos_rows + x1 * sin_rows], dim=-1)
        if not output_fp32:
            out_rows = out_rows.to(dtype=x.dtype)
        return _restore_rope_rows(out_rows, x, positions, use_layout)
