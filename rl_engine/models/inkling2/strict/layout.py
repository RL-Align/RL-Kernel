# SPDX-License-Identifier: Apache-2.0
"""Row layouts shared by the strict model and its framework bindings.

A call processes ``N`` packed rows grouped into contiguous segments (training:
documents; inference: requests). ``full_layout`` is the training layout
``forward_full`` uses; ``cached_layout`` builds the same fields for rows
appended to sequences that already hold ``prefix_len`` tokens. Bindings that
keep their own module tree (Miles TorchTitan) call these and
``conv_history`` so key order and convolution history match bitwise.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field

import torch

DEBUG_ENV = "RL_KERNEL_INKLING2_STRICT_DEBUG"


def debug_checks() -> bool:
    """Eager input checks that synchronize with the host (off unless the env is 1)."""
    return os.environ.get(DEBUG_ENV) == "1"


@dataclass
class StrictLayout:
    seg: torch.Tensor  # [N] segment of each row (int64)
    pos: torch.Tensor  # [N] position inside the segment's document (int64)
    tau: torch.Tensor  # [N] FP32 full-attention log scaling
    hist_index: torch.Tensor  # [N, taps-1] rows of cat(state, x): lag 1 .. taps-1
    state_index: torch.Tensor  # [S, taps-1] rows of cat(state, x): next state, oldest first
    num_segments: int
    taps: int  # kernel taps - 1 (history length)
    cu_seqlens: torch.Tensor  # [S + 1] int32 row boundaries of the segments
    seg_start: torch.Tensor  # [S] int32 position of each segment's first row
    # Training layouts: document starts [S] (long) and the row count N. The attention key
    # table over the fresh K/V rows (block_size 1, [S, N]) is built from them on first use:
    # only the reference backend reads it, and it is S * N entries (4 GB at 1M rows in
    # 1000 documents). None for inference.
    table_starts: torch.Tensor | None = None
    block_size: int = 1
    # Per-forward memo for backends (e.g. attention launch metadata).
    memo: dict = field(default_factory=dict)

    @property
    def block_table(self) -> torch.Tensor | None:
        """Training key table: document position ``j`` of segment ``s`` is row ``table[s, j]``."""
        if self.table_starts is None:
            return None
        table = self.memo.get("train_block_table")
        if table is None:
            n = self.pos.shape[0]
            table = self.table_starts[:, None] + torch.arange(n, device=self.pos.device)[None, :]
            table = table.clamp_(max=n - 1).to(torch.int32)
            self.memo["train_block_table"] = table
        return table

    def table_for(self, attention) -> tuple[torch.Tensor, int]:
        """``(block_table, block_size)`` to pass to a training attention call.

        A backend that reads the fresh K/V through the layout (``fresh_kv_table = False``,
        the Triton varlen path) gets a one-column placeholder and never builds the table.
        """
        if getattr(attention, "fresh_kv_table", True):
            table = self.block_table
            assert table is not None
            return table, self.block_size
        return (
            self.memo.setdefault(
                "table_placeholder",
                torch.zeros((self.num_segments, 1), dtype=torch.int32, device=self.pos.device),
            ),
            self.block_size,
        )


def log_scaling_tau(pos: torch.Tensor, n_floor: int, alpha: float) -> torch.Tensor:
    """Miles ``PackedDocs`` tau: ``1 + alpha * log(max((pos + 1) / n_floor, 1))`` in FP32."""
    ratio = (pos + 1).float() / n_floor
    return 1.0 + alpha * torch.log(torch.clamp(ratio, min=1.0))


def _history_index(seg, local, starts, lengths, num_segments: int, taps: int):
    device = seg.device
    lags = torch.arange(1, taps + 1, device=device)
    back = local[:, None] - lags[None, :]
    rows = torch.arange(seg.shape[0], device=device)
    from_x = num_segments * taps + rows[:, None] - lags[None, :]
    from_state = seg[:, None] * taps + taps + back
    hist_index = torch.where(back >= 0, from_x, from_state)
    q = torch.arange(taps, device=device)
    ext = lengths[:, None] + q[None, :]  # index into [state_s; x_s]
    state_index = torch.where(
        ext < taps,
        torch.arange(num_segments, device=device)[:, None] * taps + ext,
        num_segments * taps + starts[:, None] + ext - taps,
    )
    return hist_index, state_index


def full_layout(
    positions: torch.Tensor,
    *,
    cu_seqlens: torch.Tensor | None = None,
    sconv_kernel: int = 4,
    log_n_floor: int = 8192,
    log_alpha: float = 0.1,
) -> StrictLayout:
    """Packed training layout; ``positions`` restart at 0 at every document (Miles).

    ``cu_seqlens`` ([docs + 1], int, on the positions device) names the document
    boundaries; with it the layout needs no host synchronization. Without it the
    boundaries are found from ``positions == 0`` (one sync for the document count).
    Position checks run only with ``RL_KERNEL_INKLING2_STRICT_DEBUG=1``.
    """
    pos = positions.long()
    n = pos.shape[0]
    if pos.ndim != 1 or n == 0:
        raise ValueError("positions must be a nonempty 1-D packed sequence")
    if cu_seqlens is None:
        starts = torch.nonzero(pos == 0).flatten()
    else:
        starts = cu_seqlens[:-1].to(device=pos.device, dtype=torch.long)
    num_segments = starts.shape[0]
    lengths = torch.diff(starts, append=torch.full((1,), n, device=pos.device))
    seg = torch.cumsum((pos == 0).long(), 0) - 1
    if debug_checks():
        steps = pos[1:] - pos[:-1]
        if int(pos[0]) != 0 or bool(((steps != 1) & (pos[1:] != 0)).any()):
            raise ValueError("positions must count 0, 1, 2, ... within each document")
        if cu_seqlens is not None and not torch.equal(torch.nonzero(pos == 0).flatten(), starts):
            raise ValueError("cu_seqlens disagree with positions")
    taps = sconv_kernel - 1
    hist_index, state_index = _history_index(seg, pos, starts, lengths, num_segments, taps)
    bounds = torch.cat((starts, torch.full((1,), n, device=pos.device, dtype=starts.dtype)))
    return StrictLayout(
        seg=seg,
        pos=pos,
        tau=log_scaling_tau(pos, log_n_floor, log_alpha),
        hist_index=hist_index,
        state_index=state_index,
        num_segments=num_segments,
        taps=taps,
        cu_seqlens=bounds.to(torch.int32),
        seg_start=torch.zeros(num_segments, device=pos.device, dtype=torch.int32),
        table_starts=starts,
        block_size=1,
    )


def cached_layout(
    segments: list[tuple[int, int, int]],
    *,
    device: torch.device | str,
    sconv_kernel: int = 4,
    log_n_floor: int = 8192,
    log_alpha: float = 0.1,
) -> StrictLayout:
    """Inference layout from ``(row_start, row_end, prefix_len)`` per segment, in row order."""
    if not segments:
        raise ValueError("need at least one segment")
    expected = 0
    for start, end, prefix in segments:
        if start != expected or end <= start or prefix < 0:
            raise ValueError("segments must tile the rows contiguously, each nonempty")
        expected = end
    counts = torch.tensor([e - s for s, e, _ in segments], device=device)
    starts = torch.tensor([s for s, _, _ in segments], device=device)
    prefix = torch.tensor([p for _, _, p in segments], device=device)
    seg = torch.repeat_interleave(torch.arange(len(segments), device=device), counts)
    local = torch.arange(expected, device=device) - starts[seg]
    pos = prefix[seg] + local
    taps = sconv_kernel - 1
    hist_index, state_index = _history_index(seg, local, starts, counts, len(segments), taps)
    return StrictLayout(
        seg=seg,
        pos=pos,
        tau=log_scaling_tau(pos, log_n_floor, log_alpha),
        hist_index=hist_index,
        state_index=state_index,
        num_segments=len(segments),
        taps=taps,
        cu_seqlens=torch.cat((starts, counts.sum().view(1))).to(torch.int32),
        seg_start=prefix.to(torch.int32),
    )


def decode_layout(
    positions: torch.Tensor,
    *,
    sconv_kernel: int = 4,
    log_n_floor: int = 8192,
    log_alpha: float = 0.1,
) -> StrictLayout:
    """One new row per sequence, positions on the GPU: no host value at all.

    Row ``i`` is sequence ``i`` at document position ``positions[i]`` (its
    prefix length). Everything is derived on the device from ``positions`` and
    the batch size, so the layout can be captured once in a CUDA graph and
    replayed with new positions (SGLang decode).
    """
    pos = positions.long()
    b = pos.shape[0]
    if pos.ndim != 1 or b == 0:
        raise ValueError("decode positions must be a nonempty 1-D tensor")
    device = pos.device
    seg = torch.arange(b, device=device)
    taps = sconv_kernel - 1
    hist_index, state_index = _history_index(
        seg, torch.zeros_like(seg), seg, torch.ones_like(seg), b, taps
    )
    return StrictLayout(
        seg=seg,
        pos=pos,
        tau=log_scaling_tau(pos, log_n_floor, log_alpha),
        hist_index=hist_index,
        state_index=state_index,
        num_segments=b,
        taps=taps,
        cu_seqlens=torch.arange(b + 1, device=device, dtype=torch.int32),
        seg_start=pos.to(torch.int32),
    )


def conv_history(
    x: torch.Tensor, layout: StrictLayout, state: torch.Tensor | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (history [N, taps-1, C] for ``ops.short_conv``, next state [S, taps-1, C]).

    ``state`` [S, taps-1, C] holds each segment's previous raw inputs, oldest
    first (zeros / None for a sequence that starts in this call).
    """
    s, taps, c = layout.num_segments, layout.taps, x.shape[-1]
    if state is None:
        flat = x.new_zeros((s * taps, c))
    else:
        if state.shape != (s, taps, c):
            raise ValueError(f"conv state must be {(s, taps, c)}, got {tuple(state.shape)}")
        flat = state.to(x.dtype).reshape(s * taps, c)
    ext = torch.cat((flat, x))
    return ext[layout.hist_index], ext[layout.state_index]
