# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

from __future__ import annotations

import torch
from torch import Tensor


class NativeRoPEOp:
    """Pure PyTorch reference RoPE — GPT-NeoX style (HF rotate-half).

    Qwen3-8B defaults: theta=1e6, head_dim=128, full-dimension rotation (half=64).
    Dimension pairing: (i, i+half) — NOT adjacent (i, i+1).
    cos/sin are computed internally in fp32 from positions and theta — no external
    cos/sin cache is accepted or returned.
    """

    op_class = "elementwise"

    def __init__(self) -> None:
        pass

    def __call__(
        self, x: Tensor, positions: Tensor, *, theta: float = 1_000_000.0, rotary_dim: int | None = None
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
        """Apply RoPE in input dtype. Cos/sin always computed in fp32.

        ``rotary_dim`` rotates only the first ``rotary_dim`` columns and passes
        the tail through unchanged (partial RoPE, Qwen3.8-27B uses 64 of 256).
        ``None`` (default) rotates the full head dim.
        """
        cos, sin = self._compute_cos_sin(x, positions, theta=theta, rotary_dim=rotary_dim)
        return self._apply(x, cos, sin)

    def forward_fp32(
        self,
        x: Tensor,
        positions: Tensor,
        *,
        theta: float = 1_000_000.0,
        rotary_dim: int | None = None,
    ) -> Tensor:
        """fp32 gold standard: internal computation and output are fp32."""
        cos, sin = self._compute_cos_sin(x, positions, theta=theta, rotary_dim=rotary_dim)
        xf = x.float()
        return self._apply(xf, cos, sin)

    @staticmethod
    def _apply(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
        rotary_dim = cos.shape[-1]
        x_rot = x[..., :rotary_dim]
        half = rotary_dim // 2
        x1, x2 = x_rot[..., :half], x_rot[..., half:]
        rotated = torch.cat([-x2, x1], dim=-1)
        out_rot = x_rot * cos + rotated * sin
        if rotary_dim == x.shape[-1]:
            return out_rot.to(dtype=x.dtype)
        return torch.cat([out_rot, x[..., rotary_dim:]], dim=-1).to(dtype=x.dtype)

    # ------------------------------------------------------------------ #
    # Helpers
    # ------------------------------------------------------------------ #

    @staticmethod
    def _compute_cos_sin(
        x: Tensor, positions: Tensor, *, theta: float, rotary_dim: int | None
    ) -> tuple[Tensor, Tensor]:
        """Compute cos/sin tables in fp32 from positions and theta.

        Args:
            x: [..., D] — only x.shape[-1] (head_dim) is used.
            positions: [S] or [B, S] int64 — absolute token positions.
            theta: RoPE base frequency (Qwen3 = 1e6).
            rotary_dim: columns rotated (<= D); None = full head_dim.

        Returns:
            cos, sin: broadcastable to the rotated columns, fp32.
        """
        D = x.shape[-1]
        if rotary_dim is None:
            rotary_dim = D
        if rotary_dim <= 0 or rotary_dim % 2 != 0 or rotary_dim > D:
            raise ValueError(f"rotary_dim must be a positive even int <= head_dim {D}, got {rotary_dim}")
        half = rotary_dim // 2

        # inv_freq[i] = 1 / (theta^(2i/D)) = 1 / (theta^(i/half))
        # shape: [half]
        inv_freq = 1.0 / (
            theta ** (torch.arange(0, half, dtype=torch.float32, device=x.device) / half)
        )

        # positions: [S] -> [S, 1] or [B, S] -> [B, S, 1]
        pos_float = positions.to(device=x.device, dtype=torch.float32).unsqueeze(-1)

        # freqs: [S, half] or [B, S, half]
        freqs = pos_float * inv_freq

        # Duplicate to full dim: [S, D] or [B, S, D]
        emb = torch.cat([freqs, freqs], dim=-1)

        cos = emb.cos()
        sin = emb.sin()

        # Reshape for broadcasting with x: keep the (..., S, rotary_dim) axes
        # and insert singleton leading/head axes so x of any rank >= 2 works
        # (rank 4 gives the usual [1, 1, S, D] / [B, 1, S, D]).
        if positions.dim() == 1:
            # positions [S] -> cos/sin [1, ..., 1, S, D] matching x rank
            lead = (1,) * max(x.dim() - 2, 0)
            cos = cos.reshape(*lead, cos.shape[-2], cos.shape[-1])
            sin = sin.reshape(*lead, sin.shape[-2], sin.shape[-1])
        else:
            # positions [B, S] -> cos/sin [B, 1, ..., 1, S, D] matching x rank
            if x.dim() < 3:
                raise ValueError(
                    "RoPE [B, S] positions require x with at least 3 dims [..., S, D], "
                    f"got x of rank {x.dim()}"
                )
            between = (1,) * (x.dim() - 3)
            cos = cos.reshape(cos.shape[0], *between, cos.shape[1], cos.shape[2])
            sin = sin.reshape(sin.shape[0], *between, sin.shape[1], sin.shape[2])

        return cos, sin
