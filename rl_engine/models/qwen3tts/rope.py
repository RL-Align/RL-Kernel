# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

import torch

from rl_engine.backends.shared.triton.rope.split_half import SplitHalfOp


def rope_table(positions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Build the talker's BF16 half-width tables at the requested token positions."""
    if positions.dtype not in (torch.int32, torch.int64):
        raise ValueError("positions must be integers")
    if positions.ndim == 2 and positions.size(0) == 3:
        # All three axes carry the same position in the text/audio talker.
        if not torch.equal(positions, positions[:1].expand_as(positions)):
            raise ValueError("the talker requires three equal position axes")
        positions = positions[0]
    if positions.ndim != 1 or not positions.numel():
        raise ValueError("expected positions [S] or [3, S]")
    exponent = torch.arange(0, 128, 2, dtype=torch.float32, device="cpu") / 128
    inv_freq = 1.0 / (1_000_000.0**exponent)
    angles = positions.float()[:, None] * inv_freq.to(positions.device)
    return angles.cos().bfloat16(), angles.sin().bfloat16()


def rope_three_roundings(
    q: torch.Tensor,
    k: torch.Tensor,
    *,
    positions: torch.Tensor | None = None,
    table: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Rotate THD inputs using positions or a preselected table for the same tokens."""
    if q.ndim != 3 or not q.size(0) or q.shape[1:] != (16, 128) or k.shape != (q.size(0), 8, 128):
        raise ValueError("expected Q [S, 16, 128] and K [S, 8, 128]")
    if not q.is_cuda or q.device != k.device or q.dtype != torch.bfloat16 or k.dtype != q.dtype:
        raise ValueError("expected BF16 Q and K on one CUDA device")
    if (positions is None) == (table is None):
        raise ValueError("supply exactly one of positions or table")
    if positions is not None:
        table = rope_table(positions)
    if (
        table is None
        or len(table) != 2
        or any(
            t.shape != (q.size(0), 64) or t.dtype != q.dtype or t.device != q.device for t in table
        )
    ):
        raise ValueError("expected two BF16 tables of shape [S, 64] on the Q device")
    rotate = SplitHalfOp()
    return rotate(q, *table), rotate(k, *table)
