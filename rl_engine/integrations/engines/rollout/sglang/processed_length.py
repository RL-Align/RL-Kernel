# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Report processed lengths for completed SGLang GDN batches."""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import TYPE_CHECKING, Literal, NamedTuple

if TYPE_CHECKING:
    from sglang.srt.managers.schedule_batch import FINISH_ABORT, Req, ScheduleBatch
    from sglang.srt.managers.scheduler import Scheduler
    from sglang.srt.managers.utils import GenerationBatchResult


_RESULT_HANDLER = "sglang.srt.managers.scheduler.Scheduler.process_batch_result"
_LOGGER = logging.getLogger(__name__)

# --- Completion records ----------------------------------------------------

CompletionStatus = Literal[
    "completed", "finished", "already_finished", "retracted", "discarded", "padding"
]


class GDNProcessedLength(NamedTuple):
    """Cumulative input endpoint for a completed batch row.

    Completed and finished rows carry a length. Records can be retained.
    """

    forward_iter: int
    batch_row: int
    request_id: str | None
    processed_length: int | None
    status: CompletionStatus


class _RowBeforeResult(NamedTuple):
    request_id: str
    finished: bool
    retracted: bool
    output_count: int
    middle_chunks: int | None


_processed_length_consumer: Callable[[GDNProcessedLength], None] | None = None


# --- Hook registration -----------------------------------------------------


def _register_processed_length_hook() -> None:
    from sglang.srt.disaggregation.utils import DisaggregationMode
    from sglang.srt.layers.attention.linear.gdn_backend import GDNAttnBackend
    from sglang.srt.managers.schedule_batch import FINISH_ABORT
    from sglang.srt.model_executor.forward_batch_info import ForwardMode
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    def process_batch_result(
        native_result_handler: Callable,
        self: Scheduler,
        batch: ScheduleBatch,
        result: GenerationBatchResult,
    ):
        # Step 1. Observe only ordinary eager GDN prefill and decode.
        consumer = _processed_length_consumer
        if (
            consumer is None
            or batch.forward_mode not in (ForwardMode.EXTEND, ForwardMode.DECODE)
            or not batch.spec_algorithm.is_none()
            or not self.is_generation
            or self.disaggregation_mode != DisaggregationMode.NULL
            or result.can_run_cuda_graph
        ):
            return native_result_handler(self, batch, result)

        backend = self.tp_worker.model_runner.attn_backend
        gdn = getattr(backend, "linear_attn_backend", backend)
        prefill = batch.forward_mode == ForwardMode.EXTEND
        if not isinstance(gdn, GDNAttnBackend) or (prefill and gdn.enable_mis):
            return native_result_handler(self, batch, result)

        # Step 2. Snapshot shared requests before SGLang mutates them in place.
        rows_before = _snapshot_rows(batch.reqs, prefill)
        native_return = native_result_handler(self, batch, result)

        # Step 3. Verify row ownership before delivering any completion records.
        if rows_before is not None:
            _deliver_lengths(batch, rows_before, consumer, FINISH_ABORT)
        return native_return

    HookRegistry.register(_RESULT_HANDLER, process_batch_result, HookType.AROUND)


def _snapshot_rows(reqs: list[Req], prefill: bool) -> list[_RowBeforeResult] | None:
    rows = []
    for req in reqs:
        if req.beam_group is not None:
            return None
        rows.append(
            _RowBeforeResult(
                req.rid,
                req.finished(),
                req.is_retracted,
                len(req.output_ids),
                req.inflight_middle_chunks if prefill else None,
            )
        )
    return rows


def _deliver_lengths(
    batch: ScheduleBatch,
    rows_before: list[_RowBeforeResult],
    consumer: Callable[[GDNProcessedLength], None],
    abort_reason: type[FINISH_ABORT],
) -> None:
    forward_iter = batch.forward_iter
    if forward_iter is None:
        return

    seq_lens_cpu = batch.seq_lens_cpu
    req_pool_indices_cpu = batch.req_pool_indices_cpu
    if (
        seq_lens_cpu is None
        or req_pool_indices_cpu is None
        or seq_lens_cpu.device.type != "cpu"
        or req_pool_indices_cpu.device.type != "cpu"
        or seq_lens_cpu.ndim != 1
        or seq_lens_cpu.shape != req_pool_indices_cpu.shape
    ):
        return

    reqs = batch.reqs
    row_count = len(rows_before)
    if len(reqs) != row_count or row_count > seq_lens_cpu.shape[0]:
        return
    for i, before in enumerate(rows_before):
        if reqs[i].rid != before.request_id:
            return

    for batch_row, (seq_len, req_pool_idx) in enumerate(
        zip(seq_lens_cpu.tolist(), req_pool_indices_cpu.tolist(), strict=True)
    ):
        if req_pool_idx <= 0 or batch_row >= row_count:
            record = GDNProcessedLength(forward_iter, batch_row, None, None, "padding")
        else:
            before = rows_before[batch_row]
            status = _row_status(reqs[batch_row], before, abort_reason)
            processed = seq_len if status in ("completed", "finished") else None
            record = GDNProcessedLength(
                forward_iter, batch_row, before.request_id, processed, status
            )

        try:
            consumer(record)
        except Exception as exc:
            _LOGGER.error(
                "SGLang GDN length consumer failed at forward %d row %d (%s)",
                forward_iter,
                batch_row,
                type(exc).__name__,
            )


def _row_status(
    req: Req, before: _RowBeforeResult, abort_reason: type[FINISH_ABORT]
) -> CompletionStatus:
    if before.retracted or req.is_retracted:
        return "retracted"
    if before.finished:
        return "already_finished"
    if isinstance(req.finished_reason, abort_reason):
        return "discarded"

    # Middle prefill chunks advance input without appending a token.
    accepted_output = len(req.output_ids) > before.output_count
    completed_chunk = (
        before.middle_chunks is not None and req.inflight_middle_chunks < before.middle_chunks
    )
    if not (accepted_output or completed_chunk):
        return "discarded"
    return "finished" if req.finished() else "completed"
