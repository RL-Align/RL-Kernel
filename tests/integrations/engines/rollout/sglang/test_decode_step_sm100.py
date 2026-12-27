# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""The strict decode graph's device tables: the SM100 kernel returns the integers and error flags of
the PyTorch composition, and the eager step checks its write slots once."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from rl_engine.backends.extension import sm100_build
from rl_engine.integrations.engines.rollout.sglang import paged_kv as pk
from rl_engine.ops.attention import gated_attention as ga

FULL, SLIDING = "full_attention", "sliding_attention"
REQUESTS, TOKENS, PAGES = 96, 4096 + 8, 2 * 96 * 257

pytestmark = pytest.mark.skipif(
    not (
        sm100_build() and torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 10
    ),
    reason="needs an SM100 device and a KERNEL_ALIGN_SM100=1 build",
)


class _Pool:
    page_size = 16

    def __init__(self):
        self.buffer = torch.zeros(1, 2, 128, dtype=torch.bfloat16, device="cuda").expand(
            PAGES * 16, 2, 128
        )

    def get_key_buffer(self, _):
        return self.buffer

    get_value_buffer = get_key_buffer


@pytest.fixture(scope="module")
def req_to_token():
    g = torch.Generator().manual_seed(0)
    per = -(-TOKENS // 16)
    pages = torch.randperm(PAGES, generator=g)[: REQUESTS * per].view(REQUESTS, per)
    slots = pages[:, :, None] * 16 + torch.arange(16)
    return slots.reshape(REQUESTS, -1)[:, :TOKENS].to(torch.int32).cuda()


def _graph(req_to_token, monkeypatch, *, check_slots=True, types=(SLIDING, FULL), max_bs=64):
    # the caches are only counted here, so one expanded row stands for them
    monkeypatch.setattr(
        pk.SGLangPagedKV, "_paged", staticmethod(lambda b, heads: SimpleNamespace(shape=(PAGES,)))
    )
    return pk.StrictDecodeGraph(
        max_bs=max_bs,
        layer_types=types,
        layer_ids=range(len(types)),
        kv_heads_local=2,
        rope_rows=TOKENS,
        check_slots=check_slots,
        pool=_Pool(),
        req_to_token=req_to_token,
    )


def _fill(graph, req_to_token, bs, seed=0):
    g = torch.Generator().manual_seed(seed)
    ends = torch.randint(1, TOKENS + 1, (bs,), generator=g)
    ends[0] = TOKENS if seed % 2 else 1
    req = torch.randperm(REQUESTS, generator=g)[:bs]
    slots = req_to_token.cpu()[req, ends - 1].long()
    graph.fill(
        SimpleNamespace(
            forward_mode=SimpleNamespace(name="DECODE"),
            batch_size=bs,
            seq_lens_cpu=ends,
            out_cache_loc=slots.cuda(),
            req_pool_indices=req.cuda(),
        )
    )


def _both(graph, bs):
    args = graph.slots[:bs], graph.req[:bs], graph.meta[0, :bs], graph.meta[1, :bs]
    out = []
    for build in (graph._tables, graph._tables_sm100):
        graph.flag.zero_()
        out.append((build(*args), int(graph.flag)))
    return out


def _assert_same(graph, bs):
    (want, flag), (got, kernel_flag) = _both(graph, bs)
    assert kernel_flag == flag
    for kind in {FULL, *graph.kinds}:
        for a, b in zip(want[kind], got[kind]):
            if a is None:
                assert b is None or kind not in graph.kinds
            else:
                assert a.dtype == b.dtype == torch.int32 and torch.equal(a, b)
    return flag


@pytest.mark.parametrize("check_slots", [False, True])
@pytest.mark.parametrize("types", [(SLIDING, FULL), (FULL,), (SLIDING,)])
def test_tables_equal_torch(req_to_token, monkeypatch, check_slots, types):
    graph = _graph(req_to_token, monkeypatch, check_slots=check_slots, types=types)
    for seed, bs in enumerate((1, 2, 3, 8, 17, 64, 64)):
        _fill(graph, req_to_token, bs, seed)
        assert _assert_same(graph, bs) == 0
        assert _assert_same(graph, graph.max_bs) == 0  # padded rows


def test_every_flag_equals_torch(req_to_token, monkeypatch):
    graph = _graph(req_to_token, monkeypatch)
    mismatch = pk.FLAG_SLOT_MISMATCH

    def case(change):
        _fill(graph, req_to_token, 20, seed=5)
        change()
        return _assert_same(graph, 24)

    assert case(lambda: graph.slots[3].fill_(graph.capacity)) == pk.FLAG_SLOT_RANGE | mismatch
    assert case(lambda: graph.slots[3].fill_(-2)) == pk.FLAG_SLOT_RANGE
    assert case(lambda: graph.slots[19].copy_(graph.slots[2])) == pk.FLAG_SLOT_DUPLICATE | mismatch
    assert case(lambda: graph.slots[7].add_(1)) & mismatch
    row, end = int(graph.req[4]), int(graph.meta[1, 4])
    for value in (-1, graph.capacity):
        saved = req_to_token[row, 0].clone()
        try:
            _fill(graph, req_to_token, 20, seed=5)
            req_to_token[row, 0] = value  # the first page: always in the full table
            flag = _assert_same(graph, 24)
            assert flag & pk.FLAG_PAGE_FULL
            assert bool(flag & pk.FLAG_PAGE_SLIDING) == (
                end <= 2048 + 511 and int(graph.meta[2, 4]) == 0
            )
        finally:
            req_to_token[row, 0] = saved


@pytest.mark.parametrize(
    "field,value", [("req", REQUESTS), ("req", -1), ("end", TOKENS + 1), ("end", 0)]
)
def test_rows_outside_the_request_table_are_flagged(req_to_token, monkeypatch, field, value):
    graph = _graph(req_to_token, monkeypatch, check_slots=False)
    _fill(graph, req_to_token, 5)
    target = graph.req[2] if field == "req" else graph.meta[1, 2]
    target.fill_(value)
    graph._tables_sm100(graph.slots[:5], graph.req[:5], graph.meta[0, :5], graph.meta[1, :5])
    assert int(graph.flag) == pk.FLAG_ROW_RANGE
    assert "req_to_token" in graph.describe(pk.FLAG_ROW_RANGE)


def _prefill(req_to_token, monkeypatch, types, prefix, q, **kw):
    monkeypatch.setattr(
        pk.SGLangPagedKV, "_paged", staticmethod(lambda b, _: SimpleNamespace(shape=(PAGES,)))
    )
    req = torch.randperm(REQUESTS)[: len(q)]
    rows = [req_to_token[r, p : p + n].long() for r, p, n in zip(req.tolist(), prefix, q)]
    batch = SimpleNamespace(
        forward_mode=SimpleNamespace(name="EXTEND"),
        batch_size=len(q),
        extend_seq_lens_cpu=q,
        extend_prefix_lens_cpu=prefix,
        req_pool_indices=req.cuda(),
        out_cache_loc=torch.cat(rows),
    )
    kv = pk.SGLangPagedKV(
        batch,
        layer_types=types,
        layer_ids=range(len(types)),
        kv_heads_local=2,
        pool=_Pool(),
        req_to_token=req_to_token,
        defer_checks=True,
        **kw,
    )
    return kv, req


@pytest.mark.parametrize("types", [(SLIDING, SLIDING, FULL), (FULL,), (SLIDING,)])
def test_deferred_checks_leave_the_same_metadata(req_to_token, monkeypatch, types):
    for prefix, q in (
        ([0], [1]),
        ([0, 0], [512, 7]),
        ([2047, 3000, 5], [1, 600, 300]),
        ([4000], [104]),
    ):
        kv, _ = _prefill(req_to_token, monkeypatch, types, prefix, q)
        with kv.step_kv.open(
            kv.layout, backend="cuda"
        ) as want:  # reads the same checks on the host
            assert int(kv.flag) == 0 and len(kv.layer_kv) == len(want) == len(types)
            for a, b in zip(kv.layer_kv, want):
                assert a.k_cache is b.k_cache and a.write_slots is b.write_slots
                assert a.block_table is b.block_table and a.kv_origin is b.kv_origin
                for x, y in zip(a.metadata._inputs, b.metadata._inputs, strict=True):
                    if isinstance(x, torch.Tensor):
                        assert x.dtype == y.dtype and x.device == y.device and torch.equal(x, y)
                    else:
                        assert x == y


def test_deferred_page_errors_are_flagged_and_clamped(req_to_token, monkeypatch):
    kept = req_to_token.clone()
    try:
        for value, page in ((-1, 0), (PAGES * 16, PAGES - 1)):
            req_to_token[:, 0] = value  # the first page of every request
            kv, _ = _prefill(req_to_token, monkeypatch, (SLIDING, FULL), [3000, 16], [4, 4])
            assert int(kv.flag) == pk.FLAG_PAGE_FULL | pk.FLAG_PAGE_SLIDING
            tables = {kv_i.kv_origin is None: kv_i.metadata._inputs.table for kv_i in kv.layer_kv}
            assert tables[True][:, 0].tolist() == [page, page] and int(tables[False][1, 0]) == page
            assert all(0 <= int(t.min()) and int(t.max()) < PAGES for t in tables.values())
    finally:
        req_to_token.copy_(kept)


def test_slots_are_read_once_per_scope(monkeypatch):
    slots = torch.tensor([5, 2, -1, 9], device="cuda")
    k = torch.ones(4, 2, 128, dtype=torch.bfloat16, device="cuda")
    caches = [torch.zeros(4, 16, 2, 128, dtype=torch.bfloat16, device="cuda") for _ in range(2)]
    reads = []
    sort = torch.Tensor.sort
    monkeypatch.setattr(
        torch.Tensor, "sort", lambda t, *a, **kw: reads.append(1) or sort(t, *a, **kw)
    )

    def write(s):
        ga.write_kv_cache(k, k, *caches, s, backend="cuda")

    with ga.paged_attention_steps([], [(slots, 64)]):
        write(slots)
        write(slots)
        assert len(reads) == 1
        write(slots.clone())  # another storage is checked
        assert len(reads) == 2
        with pytest.raises(ValueError, match="duplicate"):
            write(torch.tensor([5, 5, 1, 2], device="cuda"))
        with pytest.raises(ValueError, match="outside"):  # fewer pages than were checked
            ga.write_kv_cache(
                k,
                k,
                caches[0][:1],
                caches[1][:1],
                torch.tensor([5, 2, 1, 16], device="cuda"),
                backend="cuda",
            )
    reads.clear()
    write(slots)
    assert len(reads) == 1 and caches[0].view(-1, 2, 128)[[2, 5, 9]].eq(1).all()
    with pytest.raises(ValueError, match="duplicate"):
        with ga.paged_attention_steps([], [(torch.tensor([3, 3], device="cuda"), 64)]):
            raise AssertionError("not reached")
