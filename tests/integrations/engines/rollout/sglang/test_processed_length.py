# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

from functools import partial
from types import SimpleNamespace

import pytest
import torch

from rl_engine.integrations.engines.rollout.sglang import processed_length, set_gdn_consumers

pytestmark = pytest.mark.unit


class _GDNBackend:
    enable_mis = False


class _Abort:
    pass


class _Req:
    def __init__(self, rid, *, finished=False, retracted=False, middle_chunks=0):
        self.rid = rid
        self.finished_reason = object() if finished else None
        self.is_retracted = retracted
        self.output_ids = []
        self.inflight_middle_chunks = middle_chunks
        self.beam_group = None

    def finished(self):
        return self.finished_reason is not None


class _CopyDone:
    def __init__(self):
        self.waits = 0

    def synchronize(self):
        self.waits += 1


_supported = partial(
    processed_length._ordinary_gdn,
    backend_type=_GDNBackend,
    prefill_mode="extend",
    decode_mode="decode",
    disagg_disabled="none",
)


def _scheduler():
    backend = SimpleNamespace(linear_attn_backend=_GDNBackend())
    return SimpleNamespace(
        tp_worker=SimpleNamespace(model_runner=SimpleNamespace(attn_backend=backend)),
        is_generation=True,
        disaggregation_mode="none",
        running_batch=SimpleNamespace(seq_lens_cpu=torch.tensor([999])),
    )


def _batch(reqs, lengths, *, mode="extend", tick=1, request_rows=None, speculative=False):
    if request_rows is None:
        request_rows = list(range(1, len(lengths) + 1))
    return SimpleNamespace(
        reqs=reqs,
        seq_lens_cpu=torch.tensor(lengths, dtype=torch.int64),
        req_pool_indices_cpu=torch.tensor(request_rows, dtype=torch.int64),
        forward_mode=mode,
        forward_iter=tick,
        spec_algorithm=SimpleNamespace(is_none=lambda: not speculative),
    )


@pytest.fixture
def consumed():
    records = []
    set_gdn_consumers(on_processed_length=records.append)
    yield records
    set_gdn_consumers()


def _process(batch, native, *, scheduler=None, overlap=False, graph=False):
    if scheduler is None:
        scheduler = _scheduler()
    result = SimpleNamespace(
        can_run_cuda_graph=graph,
        copy_done=_CopyDone() if overlap else None,
    )

    return processed_length._process_batch_result(
        _supported, "extend", _Abort, native, scheduler, batch, result
    )


@pytest.mark.parametrize("overlap", [False, True])
def test_length_belongs_to_completed_batch_and_excludes_its_sample(consumed, overlap):
    scheduler = _scheduler()
    request = _Req("short")
    native_calls = []
    marker = object()

    def native(scheduler, batch, result):
        native_calls.append(batch.forward_iter)
        if result.copy_done is not None:
            result.copy_done.synchronize()
        request.output_ids.append(198)
        return marker

    for tick, mode, length in [(1, "extend", 8), (2, "decode", 9), (3, "decode", 10)]:
        completed = _batch([request], [length], mode=mode, tick=tick)
        scheduler.running_batch = _batch([request], [length + 1], mode="decode", tick=tick + 1)
        assert _process(completed, native, scheduler=scheduler, overlap=overlap) is marker

    assert native_calls == [1, 2, 3]
    assert len(request.output_ids) == 3
    assert consumed == [
        (1, 0, "short", 8, "completed"),
        (2, 0, "short", 9, "completed"),
        (3, 0, "short", 10, "completed"),
    ]


def test_prefix_and_variable_input_rows_stay_aligned_on_reorder(consumed):
    long = _Req("reused")
    short = _Req("cold")
    prefill = _batch([long, short], [518, 14], request_rows=[7, 2], tick=10)
    prefill.prefix_lens = [512, 0]
    prefill.extend_lens = [6, 14]

    def native(_scheduler, batch, _result):
        for req in batch.reqs:
            req.output_ids.append(5)

    _process(prefill, native)
    _process(_batch([short, long], [15, 519], mode="decode", request_rows=[2, 7], tick=11), native)

    assert consumed == [
        (10, 0, "reused", 518, "completed"),
        (10, 1, "cold", 14, "completed"),
        (11, 0, "cold", 15, "completed"),
        (11, 1, "reused", 519, "completed"),
    ]


@pytest.mark.parametrize("mode", ["extend", "decode"])
def test_finished_retracted_discarded_and_padding_have_distinct_records(consumed, mode):
    normal = _Req("normal")
    last = _Req("last")
    prior = _Req("prior", finished=True)
    retracted = _Req("retracted", retracted=True)
    discarded = _Req("discarded")
    aborted = _Req("aborted")
    padding = _Req("dummy")
    batch = _batch(
        [normal, last, prior, retracted, discarded, aborted, padding],
        [8, 9, 10, 11, 12, 13, 1, 1],
        mode=mode,
        request_rows=[2, 3, 4, 5, 6, 7, 0, 0],
    )

    def native(_scheduler, _batch, _result):
        normal.output_ids.append(4)
        last.output_ids.append(5)
        last.finished_reason = object()
        discarded.finished_reason = _Abort()
        aborted.output_ids.append(6)
        aborted.finished_reason = _Abort()

    _process(batch, native)
    assert consumed == [
        (1, 0, "normal", 8, "completed"),
        (1, 1, "last", 9, "finished"),
        (1, 2, "prior", None, "already_finished"),
        (1, 3, "retracted", None, "retracted"),
        (1, 4, "discarded", None, "discarded"),
        (1, 5, "aborted", None, "discarded"),
        (1, 6, None, None, "padding"),
        (1, 7, None, None, "padding"),
    ]


def test_middle_prefill_chunk_completes_without_a_sample(consumed):
    live = _Req("middle", middle_chunks=2)
    aborted = _Req("aborted-middle", finished=True, middle_chunks=1)
    batch = _batch([live, aborted], [256, 512])

    def native(_scheduler, _batch, _result):
        live.inflight_middle_chunks -= 1
        aborted.inflight_middle_chunks -= 1

    _process(batch, native, overlap=True)
    assert live.output_ids == []
    assert consumed == [
        (1, 0, "middle", 256, "completed"),
        (1, 1, "aborted-middle", None, "already_finished"),
    ]


def test_nested_results_keep_their_own_snapshots(consumed):
    outer_req = _Req("outer", middle_chunks=1)
    inner_req = _Req("inner")
    outer = _batch([outer_req], [256])
    inner = _batch([inner_req], [9], mode="decode", tick=2)

    def finish_inner(_scheduler, _batch, _result):
        inner_req.output_ids.append(5)

    def finish_outer(scheduler, _batch, _result):
        _process(inner, finish_inner, scheduler=scheduler)
        outer_req.inflight_middle_chunks -= 1

    _process(outer, finish_outer)

    assert consumed == [(2, 0, "inner", 9, "completed"), (1, 0, "outer", 256, "completed")]


def test_delivery_requires_native_success(consumed):
    request = _Req("request")
    batch = _batch([request], [8])
    scheduler = _scheduler()
    copy_events = []

    def native(_scheduler, _batch, result):
        copy_events.append(result.copy_done)
        result.copy_done.synchronize()
        request.output_ids.append(5)
        raise RuntimeError("native handler failed")

    with pytest.raises(RuntimeError, match="native handler failed"):
        _process(batch, native, scheduler=scheduler, overlap=True)
    assert copy_events[0].waits == 1
    assert consumed == []

    def recovered(_scheduler, _batch, result):
        copy_events.append(result.copy_done)
        result.copy_done.synchronize()
        request.output_ids.append(6)

    _process(_batch([request], [9], mode="decode", tick=2), recovered, overlap=True)
    assert copy_events[1].waits == 1
    assert consumed == [(2, 0, "request", 9, "completed")]


def test_length_consumer_error_does_not_interrupt_later_rows(caplog):
    batch = _batch([_Req("first"), _Req("second")], [8, 11])
    records = []
    output = object()

    def consume(record):
        if record.request_id == "first":
            raise ValueError("test length consumer failed")
        records.append(record)

    def native(_scheduler, batch, _result):
        for req in batch.reqs:
            req.output_ids.append(198)
        return output

    set_gdn_consumers(on_processed_length=consume)
    try:
        assert _process(batch, native, overlap=True) is output
    finally:
        set_gdn_consumers()

    assert records == [(1, 1, "second", 11, "completed")]
    assert "SGLang GDN length consumer failed at forward 1 row 0 (ValueError)" in caplog.text
    assert caplog.records[0].exc_info is None


def test_unset_length_consumer_leaves_native_result_without_batch_metadata():
    output = object()
    set_gdn_consumers(on_state=lambda _: None)
    try:
        assert _process(object(), lambda *_: output, scheduler=object()) is output
    finally:
        set_gdn_consumers()


@pytest.mark.parametrize("variant", ["graph", "mixed", "speculative", "non_gdn", "mis", "disagg"])
def test_only_ordinary_eager_gdn_is_reported(consumed, variant):
    req = _Req("request")
    batch = _batch(
        [req],
        [8],
        mode="mixed" if variant == "mixed" else "extend",
        speculative=variant == "speculative",
    )
    scheduler = _scheduler()
    backend = scheduler.tp_worker.model_runner.attn_backend
    if variant == "non_gdn":
        backend.linear_attn_backend = object()
    elif variant == "mis":
        backend.linear_attn_backend.enable_mis = True
    elif variant == "disagg":
        scheduler.disaggregation_mode = "prefill"

    def native(_scheduler, _batch, _result):
        req.output_ids.append(5)

    _process(batch, native, scheduler=scheduler, graph=variant == "graph")
    assert req.output_ids == [5]
    assert consumed == []


def test_gpu_metadata_is_never_read_by_the_adapter(consumed):
    req = _Req("request")
    batch = _batch([req], [8])

    def device_read():
        pytest.fail("The adapter must not read a CUDA tensor")

    batch.seq_lens_cpu = SimpleNamespace(device=SimpleNamespace(type="cuda"), tolist=device_read)

    def native(_scheduler, _batch, _result):
        req.output_ids.append(5)

    _process(batch, native)
    assert req.output_ids == [5]
    assert consumed == []
