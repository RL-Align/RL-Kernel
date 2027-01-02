# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Allocation-free planning for generic online LogP forward."""

from dataclasses import dataclass
from math import prod
from operator import index

import torch

_INT_MAX = (1 << 31) - 1
_INT64_MAX = (1 << 63) - 1
_FLOATS = (torch.float16, torch.bfloat16, torch.float32, torch.float64)


@dataclass(frozen=True)
class OnlineLogpMemory:
    logits_bytes: int
    token_ids_bytes: int
    indices_bytes: int
    output_bytes: int
    workspace_bytes: int
    headroom_bytes: int

    @property
    def total_bytes(self) -> int:
        return (
            self.logits_bytes
            + self.token_ids_bytes
            + self.indices_bytes
            + self.output_bytes
            + self.workspace_bytes
            + self.headroom_bytes
        )

    def check_budget(self, available_bytes: int) -> None:
        """Check a whole-operation budget before allocating any inputs."""
        if self.total_bytes > index(available_bytes):
            raise torch.cuda.OutOfMemoryError(
                f"online LogP needs {self.total_bytes} bytes including "
                f"{self.workspace_bytes} workspace and {self.headroom_bytes} headroom, "
                f"budget is {available_bytes} bytes"
            )


def estimate_online_logp_memory(
    rows: int,
    vocab_size: int,
    dtype: torch.dtype,
    *,
    indexed_rows: int | None = None,
    output_dtype: torch.dtype = torch.float32,
    logits_contiguous: bool = True,
    token_ids_contiguous: bool = True,
    indices_contiguous: bool = True,
    headroom_bytes: int = 0,
) -> OnlineLogpMemory:
    """Logical bytes at the native boundary, with int64 IDs and optional row indices.

    Omit indexed_rows for dense calls. Zero selects the empty indexed path.
    Indexed and preallocated outputs still span every row. Only contiguous copies
    require global scratch. Excludes allocator rounding and unused backing storage.
    Python integer arithmetic keeps intermediate products exact.
    """
    rows, vocab_size = index(rows), index(vocab_size)
    count = 0 if indexed_rows is None else index(indexed_rows)
    headroom_bytes = index(headroom_bytes)
    if not 0 <= rows <= _INT_MAX or not 0 <= count <= _INT_MAX:
        raise ValueError("online LogP row count exceeds CUDA grid-x limits")
    if not 1 <= vocab_size <= _INT_MAX:
        raise ValueError("online LogP vocab_size must be in [1, INT_MAX]")
    if headroom_bytes < 0:
        raise ValueError("headroom_bytes must be non-negative")
    if dtype not in _FLOATS or output_dtype not in _FLOATS:
        raise TypeError("online LogP requires float16, bfloat16, float32 or float64")
    logits = rows * vocab_size * dtype.itemsize
    ids = rows * torch.int64.itemsize
    indices = count * torch.int64.itemsize
    workspace = (
        (0 if logits_contiguous else logits)
        + (0 if token_ids_contiguous else ids)
        + (0 if indices_contiguous else indices)
    )
    if indexed_rows is not None and count == 0:
        # Native empty selections return the output without reading inputs.
        workspace = 0
    plan = OnlineLogpMemory(
        logits, ids, indices, rows * output_dtype.itemsize, workspace, headroom_bytes
    )
    if plan.total_bytes > _INT64_MAX:
        raise OverflowError("online LogP footprint exceeds signed 64-bit byte range")
    return plan


def _ready_ids(ids: torch.Tensor, device: torch.device) -> bool:
    return ids.is_contiguous() and ids.dtype == torch.long and ids.device == device


def check_online_logp_inputs(
    logits: torch.Tensor,
    token_ids: torch.Tensor,
    row_indices: torch.Tensor | None = None,
    output: torch.Tensor | None = None,
) -> None:
    """Reject unsafe sizes before reshape can materialize a strided tensor."""
    if logits.ndim == 0:
        raise ValueError("online LogP requires a vocabulary dimension")
    rows = prod(logits.shape[:-1])
    if token_ids.numel() != rows:
        raise ValueError("token_ids length must match logits rows")
    if output is not None and (
        output.shape != logits.shape[:-1]
        or not output.is_contiguous()
        or output.device != logits.device
    ):
        raise ValueError("online LogP needs contiguous output matching logits rows and device")
    count = None if row_indices is None else row_indices.numel()
    ids_ready = _ready_ids(token_ids, logits.device)
    indices_ready = row_indices is None or _ready_ids(row_indices, logits.device)
    # Ready inputs still need a full FP32 output unless the caller supplies it.
    copy_logits = not logits.is_contiguous()
    if (
        output is not None
        and not copy_logits
        and ids_ready
        and indices_ready
        and rows <= _INT_MAX
        and (count is None or count <= _INT_MAX)
        and 0 < logits.size(-1) <= _INT_MAX
    ):
        return
    if count == 0:
        # The native call skips all copies, but the wrapper still flattens
        # logits and converts IDs. Probe reshape compatibility without allocating.
        try:
            logits.view(-1, logits.size(-1))
        except RuntimeError:
            copy_logits = True
        else:
            copy_logits = False
        if copy_logits or not ids_ready:
            # Use the dense accounting for just the copies made by the wrapper.
            count = None
    plan = estimate_online_logp_memory(
        rows,
        logits.size(-1),
        logits.dtype,
        indexed_rows=count,
        output_dtype=torch.float32 if output is None else output.dtype,
        logits_contiguous=not copy_logits,
        token_ids_contiguous=ids_ready,
        indices_contiguous=indices_ready,
    )
    needed = plan.workspace_bytes + (plan.output_bytes if output is None else 0)
    if not needed or not logits.is_cuda:
        return
    # Live inputs and caller-owned output have already been paid for. Allow
    # allocator cache reuse. Fragmentation or a racing allocation can still OOM.
    with torch.cuda.device(logits.device):
        if torch.cuda.is_current_stream_capturing():
            return
        free, _ = torch.cuda.mem_get_info()
        if needed <= free:
            return
        available = free + torch.cuda.memory_reserved() - torch.cuda.memory_allocated()
    if needed > available:
        raise torch.cuda.OutOfMemoryError(
            f"online LogP needs {needed} additional bytes including "
            f"{plan.workspace_bytes} workspace, at most {available} bytes available"
        )
