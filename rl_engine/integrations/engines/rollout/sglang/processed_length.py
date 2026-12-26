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
    from sglang.srt.plugins.hook_registry import HookType


_RESULT_HANDLER = "sglang.srt.managers.scheduler.Scheduler.process_batch_result"
_LOGGER = logging.getLogger(__name__)

# --- Completion records ----------------------------------------------------

CompletionStatus = Literal[
    "completed", "finished", "already_finished", "retracted", "discarded", "padding"
]


class GDNProcessedLength(NamedTuple):
    """Cumulative processed length per batch row.

    Length is None unless completed or finished. Records may be retained.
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


def _processed_length_hook() -> tuple[str, Callable, HookType]:
    from sglang.srt.disaggregation.utils import DisaggregationMode
    from sglang.srt.layers.attention.linear.gdn_backend import GDNAttnBackend
    from sglang.srt.managers.schedule_batch import FINISH_ABORT
    from sglang.srt.model_executor.forward_batch_info import ForwardMode
    from sglang.srt.plugins.hook_registry import HookType

    warned: set[str] = set()

    def snapshot_rows(
        scheduler: Scheduler, batch: ScheduleBatch, result: GenerationBatchResult
    ) -> list[_RowBeforeResult] | None:
        if (
            batch.forward_mode not in (ForwardMode.EXTEND, ForwardMode.DECODE)
            or not batch.spec_algorithm.is_none()
            or not scheduler.is_generation
            or scheduler.disaggregation_mode != DisaggregationMode.NULL
            or result.can_run_cuda_graph
        ):
            return None

        backend = scheduler.tp_worker.model_runner.attn_backend
        gdn = getattr(backend, "linear_attn_backend", backend)
        prefill = batch.forward_mode == ForwardMode.EXTEND
        if not isinstance(gdn, GDNAttnBackend) or (prefill and gdn.enable_mis):
            return None

        rows = []
        for req in batch.reqs:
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

    def process_batch_result(
        native_result_handler: Callable,
        self: Scheduler,
        batch: ScheduleBatch,
        result: GenerationBatchResult,
    ):
        consumer = _processed_length_consumer
        if consumer is None:
            return native_result_handler(self, batch, result)

        try:
            rows_before = snapshot_rows(self, batch, result)
        except Exception as exc:
            _LOGGER.error("SGLang GDN length snapshot failed (%s)", type(exc).__name__)
            rows_before = None

        # Keep native execution outside both observation steps.
        native_return = native_result_handler(self, batch, result)
        if rows_before is None:
            return native_return

        try:
            reason = _deliver_lengths(batch, rows_before, consumer, FINISH_ABORT)
        except Exception as exc:
            _LOGGER.error("SGLang GDN length batch failed (%s)", type(exc).__name__)
            return native_return
        if reason and reason not in warned:
            warned.add(reason)
            _LOGGER.warning(
                "Skipped SGLang GDN lengths (forward_iter=%s, %s). Logged once per reason.",
                batch.forward_iter,
                reason,
            )
        return native_return

    return _RESULT_HANDLER, process_batch_result, HookType.AROUND


def _deliver_lengths(
    batch: ScheduleBatch,
    rows_before: list[_RowBeforeResult],
    consumer: Callable[[GDNProcessedLength], None],
    abort_reason: type[FINISH_ABORT],
) -> str | None:
    """Validate the batch before delivering any rows."""
    forward_iter = batch.forward_iter
    if forward_iter is None:
        return "missing forward_iter"

    seq_lens_cpu = batch.seq_lens_cpu
    req_pool_indices_cpu = batch.req_pool_indices_cpu
    if seq_lens_cpu is None or req_pool_indices_cpu is None:
        return "missing CPU metadata"
    if seq_lens_cpu.device.type != "cpu" or req_pool_indices_cpu.device.type != "cpu":
        return "non-CPU metadata"
    if seq_lens_cpu.ndim != 1 or seq_lens_cpu.shape != req_pool_indices_cpu.shape:
        return "invalid metadata shape"

    reqs = batch.reqs
    row_count = len(rows_before)
    if len(reqs) != row_count or row_count > seq_lens_cpu.shape[0]:
        return "row count mismatch"
    for i, before in enumerate(rows_before):
        if reqs[i].rid != before.request_id:
            return "request ID changed"

    req_pool_indices = req_pool_indices_cpu.tolist()
    for batch_row, seq_len in enumerate(seq_lens_cpu.tolist()):
        try:
            if batch_row >= row_count or req_pool_indices[batch_row] <= 0:
                record = GDNProcessedLength(forward_iter, batch_row, None, None, "padding")
            else:
                before = rows_before[batch_row]
                status = _row_status(reqs[batch_row], before, abort_reason)
                processed = seq_len if status in ("completed", "finished") else None
                record = GDNProcessedLength(
                    forward_iter, batch_row, before.request_id, processed, status
                )
            consumer(record)
        except Exception as exc:
            _LOGGER.error(
                "SGLang GDN length delivery failed at forward %d row %d (%s)",
                forward_iter,
                batch_row,
                type(exc).__name__,
            )
    return None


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
