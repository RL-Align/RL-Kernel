# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Report processed lengths for completed SGLang GDN batches."""

from __future__ import annotations

import logging
from collections.abc import Callable
from functools import partial
from typing import TYPE_CHECKING, Literal, NamedTuple

if TYPE_CHECKING:
    from sglang.srt.disaggregation.utils import DisaggregationMode
    from sglang.srt.layers.attention.linear.gdn_backend import GDNAttnBackend
    from sglang.srt.managers.schedule_batch import FINISH_ABORT, Req, ScheduleBatch
    from sglang.srt.managers.scheduler import Scheduler
    from sglang.srt.managers.utils import GenerationBatchResult
    from sglang.srt.model_executor.forward_batch_info import ForwardMode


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
    middle_chunks: int


_processed_length_consumer: Callable[[GDNProcessedLength], None] | None = None


# --- Hook registration -----------------------------------------------------


def _register_processed_length_hook() -> None:
    from sglang.srt.disaggregation.utils import DisaggregationMode
    from sglang.srt.layers.attention.linear.gdn_backend import GDNAttnBackend
    from sglang.srt.managers.schedule_batch import FINISH_ABORT
    from sglang.srt.model_executor.forward_batch_info import ForwardMode
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    is_supported = partial(
        _ordinary_gdn,
        backend_type=GDNAttnBackend,
        prefill_mode=ForwardMode.EXTEND,
        decode_mode=ForwardMode.DECODE,
        disagg_disabled=DisaggregationMode.NULL,
    )
    HookRegistry.register(
        _RESULT_HANDLER,
        partial(_process_batch_result, is_supported, ForwardMode.EXTEND, FINISH_ABORT),
        HookType.AROUND,
    )


# --- Result handling -------------------------------------------------------


def _ordinary_gdn(
    *,
    backend_type: type[GDNAttnBackend],
    prefill_mode: ForwardMode,
    decode_mode: ForwardMode,
    disagg_disabled: DisaggregationMode,
    scheduler: Scheduler,
    batch: ScheduleBatch,
    result: GenerationBatchResult,
) -> bool:
    if (
        batch.forward_mode not in (prefill_mode, decode_mode)
        or not batch.spec_algorithm.is_none()
        or not scheduler.is_generation
        or scheduler.disaggregation_mode != disagg_disabled
        or result.can_run_cuda_graph
        or any(req.beam_group is not None for req in batch.reqs)
    ):
        return False
    backend = scheduler.tp_worker.model_runner.attn_backend
    gdn = getattr(backend, "linear_attn_backend", backend)
    return isinstance(gdn, backend_type) and (
        batch.forward_mode == decode_mode or not gdn.enable_mis
    )


def _process_batch_result(
    is_supported: Callable[..., bool],
    prefill_mode: ForwardMode,
    abort_reason: type[FINISH_ABORT],
    native_result_handler: Callable,
    self: Scheduler,
    batch: ScheduleBatch,
    result: GenerationBatchResult,
):
    if _processed_length_consumer is None or not is_supported(
        scheduler=self, batch=batch, result=result
    ):
        return native_result_handler(self, batch, result)

    # The overlap queue shares Req objects with the result handler, which mutates them.
    prefill = batch.forward_mode == prefill_mode
    rows_before = tuple(
        _RowBeforeResult(
            req.rid,
            req.finished(),
            req.is_retracted,
            len(req.output_ids),
            req.inflight_middle_chunks,
        )
        for req in batch.reqs
    )
    native_return = native_result_handler(self, batch, result)
    _deliver_lengths(batch, rows_before, prefill, abort_reason)
    return native_return


def _deliver_lengths(
    batch: ScheduleBatch,
    rows_before: tuple[_RowBeforeResult, ...],
    prefill: bool,
    abort_reason: type[FINISH_ABORT],
) -> None:
    consumer = _processed_length_consumer
    if consumer is None or batch.forward_iter is None:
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

    if (
        len(rows_before) != len(batch.reqs)
        or len(batch.reqs) > seq_lens_cpu.shape[0]
        or any(
            req.rid != before.request_id
            for req, before in zip(batch.reqs, rows_before, strict=True)
        )
    ):
        return

    for batch_row, (seq_len, req_pool_idx) in enumerate(
        zip(seq_lens_cpu.tolist(), req_pool_indices_cpu.tolist(), strict=True)
    ):
        if req_pool_idx <= 0 or batch_row >= len(rows_before):
            record = GDNProcessedLength(batch.forward_iter, batch_row, None, None, "padding")
        else:
            before = rows_before[batch_row]
            status = _row_status(batch.reqs[batch_row], before, prefill, abort_reason)
            processed = seq_len if status in ("completed", "finished") else None
            record = GDNProcessedLength(
                batch.forward_iter, batch_row, before.request_id, processed, status
            )

        try:
            consumer(record)
        except Exception as exc:
            _LOGGER.error(
                "SGLang GDN length consumer failed at forward %d row %d (%s)",
                batch.forward_iter,
                batch_row,
                type(exc).__name__,
            )


def _row_status(
    req: Req, before: _RowBeforeResult, prefill: bool, abort_reason: type[FINISH_ABORT]
) -> CompletionStatus:
    if before.retracted or req.is_retracted:
        return "retracted"
    if before.finished:
        return "already_finished"
    if isinstance(req.finished_reason, abort_reason):
        return "discarded"

    # Middle prefill chunks advance input without appending a token.
    accepted_output = len(req.output_ids) > before.output_count
    completed_chunk = prefill and req.inflight_middle_chunks < before.middle_chunks
    if not (accepted_output or completed_chunk):
        return "discarded"
    return "finished" if req.finished() else "completed"
