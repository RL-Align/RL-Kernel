# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Gated DeltaNet (GDN) output and state comparison for hybrid-attention models.

GDN carries a recurrent state across tokens, so the first diverging position of a
sequence matters more than a mismatch count: every later token inherits the error.
Positions are reported relative to each sequence start; a ``chunk_size`` lets the
report say whether first divergences sit on chunk boundaries, which points at a
chunked-prefill vs token-recurrent arithmetic difference rather than a kernel bug.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch

from rl_engine.validation.common.bitwise import TensorDiff, row_mismatch, summarize_diff


@dataclass(frozen=True)
class GDNLayerCapture:
    """One side's GDN tensors for one layer over packed sequences.

    ``output`` is the core GDN output per token ``[T, ...]`` before the gated norm and
    output projection. ``final_state`` is the recurrent state after each sequence's last
    token ``[N, HV, V, K]``; ``conv_state`` is the causal-conv window ``[N, C, W-1]``.
    ``cu_seqlens`` is ``[N + 1]`` with ``cu_seqlens[-1] == T``.
    """

    output: torch.Tensor
    cu_seqlens: torch.Tensor
    final_state: torch.Tensor | None = None
    conv_state: torch.Tensor | None = None

    def __post_init__(self) -> None:
        cu = self.cu_seqlens
        if cu.ndim != 1 or cu.numel() < 2 or cu.dtype.is_floating_point:
            raise ValueError("cu_seqlens must be an integer tensor [N + 1]")
        if int(cu[0]) != 0 or int(cu[-1]) != self.output.shape[0]:
            raise ValueError("cu_seqlens must start at 0 and end at the token count")
        if bool((cu[1:] < cu[:-1]).any()):
            raise ValueError("cu_seqlens must be non-decreasing")
        sequences = cu.numel() - 1
        for name in ("final_state", "conv_state"):
            tensor = getattr(self, name)
            if tensor is not None and tensor.shape[0] != sequences:
                raise ValueError(f"{name} must have one row per sequence ({sequences})")


@dataclass(frozen=True)
class GDNLayerDiff:
    output: TensorDiff
    final_state: TensorDiff | None
    conv_state: TensorDiff | None
    sequences: int
    diverged_sequences: int
    first_mismatch_positions: tuple[int | None, ...]
    first_mismatch_on_chunk_boundary: int | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "output": self.output.to_dict(),
            "final_state": None if self.final_state is None else self.final_state.to_dict(),
            "conv_state": None if self.conv_state is None else self.conv_state.to_dict(),
            "sequences": self.sequences,
            "diverged_sequences": self.diverged_sequences,
            "first_mismatch_positions": list(self.first_mismatch_positions),
            "first_mismatch_on_chunk_boundary": self.first_mismatch_on_chunk_boundary,
        }


def compare_gdn_layer(
    reference: GDNLayerCapture,
    candidate: GDNLayerCapture,
    chunk_size: int | None = None,
) -> GDNLayerDiff:
    """Compare one GDN layer: per-token output, final recurrent state and conv state."""
    if not torch.equal(reference.cu_seqlens.cpu(), candidate.cu_seqlens.cpu()):
        raise ValueError("reference and candidate must pack the same sequences")
    if chunk_size is not None and chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    bad = row_mismatch(reference.output, candidate.output).cpu()
    bounds = reference.cu_seqlens.cpu().tolist()
    firsts: list[int | None] = []
    for start, end in zip(bounds[:-1], bounds[1:]):
        hits = torch.nonzero(bad[start:end]).flatten()
        firsts.append(int(hits[0]) if hits.numel() else None)
    on_boundary = None
    if chunk_size is not None:
        on_boundary = sum(1 for pos in firsts if pos is not None and pos % chunk_size == 0)

    def optional(name: str) -> TensorDiff | None:
        ref, cand = getattr(reference, name), getattr(candidate, name)
        if ref is None or cand is None:
            return None
        return summarize_diff(ref, cand)

    return GDNLayerDiff(
        output=summarize_diff(reference.output, candidate.output),
        final_state=optional("final_state"),
        conv_state=optional("conv_state"),
        sequences=len(firsts),
        diverged_sequences=sum(1 for pos in firsts if pos is not None),
        first_mismatch_positions=tuple(firsts),
        first_mismatch_on_chunk_boundary=on_boundary,
    )
