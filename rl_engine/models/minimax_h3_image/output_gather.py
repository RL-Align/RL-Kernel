# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""MiniMax-H3-Image output gather (RFC #738 ``image_transformer_output_gather``).

The transformer's last node is the selected PDD head over every packed row; the scheduler then
needs the velocity of the image rows only, in selection order (references first, generated rows
after them). This module is that step, for one rank or for rows sharded across ranks:

* **Head on held rows.** :func:`run_head` runs the step's bound head on the rows this rank holds.
  The head is a per-row FP32 projection (fixed K loop, no split-K), so a row's output does not
  depend on which other rows share the call; its logical keys are the rows' sequence-wide
  positions, not their positions in the local slice.
* **Global selection.** :class:`ImageSelection` holds the sequence-wide image rows of the packed
  stream the transformer runs, the sequence length it was built for and the reference-row count.
  Indices are always sequence-wide: a selection built for another length (e.g. a CP rank's local
  slice) is refused by :func:`gather` before any collective (probe I22).
* **Gather.** :func:`gather` takes the head output of the held rows and returns the selected rows
  on every rank, ``full.index_select(selected)`` bit for bit. Across ranks it is the H3
  ``distributed_packed_io`` gather (``h3-parallel-v2`` ``gather_selected``): only the selected rows
  travel, nothing is added. On one rank it is ``index_select``.
* **Split.** :func:`split` separates the reference prefix from the generated suffix *after* the
  gather, so the scheduler updates only rows whose global index says they are generated.

The gather is data movement: it introduces no rounding, and its backward hands each rank the
gradient of the rows it owns (zero elsewhere), with no summation.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch

from rl_engine.backends.cuda.model_specific.minimax_h3 import parallel as par

CONTRACT = "h3-image-output-gather-v1"
RFC_ROW = "image_transformer_output_gather"
HEAD_WIDTH = 96
BACKEND = (
    "rl_engine.models.minimax_h3_image.output_gather.gather "
    "(h3-parallel-v2 gather_selected; index_select on one rank)"
)


class OutputGatherError(ValueError):
    """The selection, the held rows or the head output do not describe one packed sequence."""


@dataclass(frozen=True, eq=False)
class ImageSelection:
    """Sequence-wide image rows of a packed stream, references first."""

    indices: torch.Tensor  # int64 [N_image]
    sequence_length: int
    num_reference_rows: int

    def __post_init__(self) -> None:
        idx = self.indices
        if idx.dim() != 1 or idx.dtype != torch.int64:
            raise OutputGatherError("image indices must be a 1-D int64 tensor")
        if self.sequence_length < 1:
            raise OutputGatherError("the packed sequence needs at least one row")
        if idx.numel() == 0:
            raise OutputGatherError("a selection needs at least one image row")
        lo, hi = int(idx.min()), int(idx.max())
        if lo < 0 or hi >= self.sequence_length:
            raise OutputGatherError(
                f"image indices must lie in [0, {self.sequence_length}), got [{lo}, {hi}]"
            )
        if int(torch.unique(idx).numel()) != idx.numel():
            raise OutputGatherError("image indices must be unique")
        if not 0 <= self.num_reference_rows <= idx.numel():
            raise OutputGatherError(
                f"{self.num_reference_rows} reference rows for {idx.numel()} image rows"
            )

    @classmethod
    def packed(cls, num_text: int, sequence_length: int, num_reference_rows: int):
        """The image rows of a stream packed ``[text, references, target]`` (the strict order)."""

        indices = torch.arange(int(num_text), int(sequence_length), dtype=torch.int64)
        return cls(indices, int(sequence_length), int(num_reference_rows))

    @property
    def num_rows(self) -> int:
        return int(self.indices.numel())

    def artifact(self) -> dict[str, Any]:
        from rl_engine.models.minimax_h3.trajectory import tensor_digest

        return {
            "contract": CONTRACT,
            "sequence_length": self.sequence_length,
            "num_image_rows": self.num_rows,
            "num_reference_rows": self.num_reference_rows,
            "image_indices_sha256": tensor_digest(self.indices.cpu()),
        }


@dataclass(frozen=True)
class RowOwnership:
    """The contiguous packed rows this rank holds: ``shard`` over the ranks of ``group``.

    ``group`` is the process group whose members split the sequence (the CP group, or the whole
    grid with sequence parallelism); ``None`` with ``shard.cp > 1`` is the world group.
    """

    shard: par.SeqShard
    group: Any = None

    @classmethod
    def single(cls, length: int) -> RowOwnership:
        """Every row on this rank: the single-GPU layout."""

        return cls(par.SeqShard(int(length), 1, 0))

    @property
    def lo(self) -> int:
        return self.shard.lo

    @property
    def hi(self) -> int:
        return self.shard.hi

    @property
    def rows(self) -> int:
        return self.shard.hi - self.shard.lo


def logical_keys(batch: int, ownership: RowOwnership, device: torch.device) -> torch.Tensor:
    """``(batch row, sequence-wide position)`` of every held row, flattened like ``[B, rows]``."""

    rows = torch.arange(batch, device=device).repeat_interleave(ownership.rows)
    positions = torch.arange(ownership.lo, ownership.hi, device=device).repeat(batch)
    return torch.stack([rows, positions], dim=1)


def run_head(bound: Any, hidden: torch.Tensor, ownership: RowOwnership) -> torch.Tensor:
    """The bound PDD head on the held rows: FP32 ``[B, rows, 5376]`` -> ``[B, rows, 96]``."""

    if hidden.dim() != 3 or hidden.shape[1] != ownership.rows:
        raise OutputGatherError(
            f"expected [B, {ownership.rows}, C] held rows, got {tuple(hidden.shape)}"
        )
    batch = hidden.shape[0]
    out = bound(
        hidden.reshape(-1, hidden.shape[-1]).contiguous(),
        logical_keys=logical_keys(batch, ownership, hidden.device),
    )
    return out.view(batch, ownership.rows, HEAD_WIDTH)


def gather(local: torch.Tensor, selection: ImageSelection, ownership: RowOwnership) -> torch.Tensor:
    """The selected rows of the head output, ``[B, N_image, 96]`` in selection order, on every rank.

    ``local`` is the head output of the held rows, ``[B, rows, 96]``.
    """

    shard = ownership.shard
    if selection.sequence_length != shard.length:
        raise OutputGatherError(
            f"the selection was built for {selection.sequence_length} packed rows, the ranks hold "
            f"a sequence of {shard.length}: image indices must be sequence-wide, not local"
        )
    if local.dim() != 3 or local.shape[-1] != HEAD_WIDTH:
        raise OutputGatherError(f"expected a [B, rows, {HEAD_WIDTH}] head output")
    if local.dtype != torch.float32:
        raise OutputGatherError(f"the head output is FP32, got {local.dtype}")
    if local.shape[1] != shard.sizes[shard.rank]:
        raise OutputGatherError(
            f"rank {shard.rank} holds {shard.sizes[shard.rank]} rows, the head output has "
            f"{local.shape[1]}"
        )
    selected = selection.indices.to(local.device)
    return par.gather_selected(local, shard, selected, ownership.group, dim=1)


def split(velocity: torch.Tensor, selection: ImageSelection) -> tuple[torch.Tensor, torch.Tensor]:
    """``(reference, generated)`` rows of a gathered velocity (views, references first)."""

    if velocity.dim() != 3 or velocity.shape[1] != selection.num_rows:
        raise OutputGatherError(
            f"expected [B, {selection.num_rows}, {HEAD_WIDTH}] gathered rows, "
            f"got {tuple(velocity.shape)}"
        )
    r = selection.num_reference_rows
    return velocity[:, :r], velocity[:, r:]


def binding() -> dict[str, str]:
    """Provenance of the ``velocity`` node: this row runs, nothing else selects the rows."""

    return {"rfc_row": RFC_ROW, "status": "row", "backend": BACKEND}
