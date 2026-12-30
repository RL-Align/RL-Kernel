# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Force distinct decode and dense entry points. Never compare a fallback with itself."""

from types import SimpleNamespace as NS

import pytest
import torch

from rl_engine.backends.ascend.attention import deterministic_attn as attn
from rl_engine.backends.ascend.attention import vllm_paged_dense as reader


def _meta(lengths, pages, slots, device="cpu"):
    n = len(lengths)
    return NS(
        causal=True,
        num_actual_tokens=n,
        query_start_loc_gpu=torch.arange(n + 1, device=device, dtype=torch.int32),
        seq_lens_gpu=torch.tensor(lengths, device=device, dtype=torch.int32),
        block_tables=torch.tensor(pages, device=device, dtype=torch.int64),
        slot_mapping=torch.tensor(slots, device=device, dtype=torch.int64),
    )


def _run(op, q, cache, meta, bnsd, graph=False, out=None, info=None):
    return reader.paged_dense_attention(
        op,
        q,
        cache,
        meta,
        torch.empty_like(q) if out is None else out,
        num_kv_heads=cache.size(2 if bnsd else 3),
        scale=128**-0.5,
        use_bnsd=bnsd,
        graph_decode=graph,
        provenance=info,
    )


def _bits(got, want):
    x, y = got.cpu().contiguous(), want.cpu().contiguous()
    assert x.shape == y.shape and x.dtype == y.dtype == torch.bfloat16
    assert torch.isfinite(x).all() and torch.isfinite(y).all()
    bad = x.view(torch.int16) != y.view(torch.int16)
    if bad.any():
        i = tuple(bad.nonzero()[0].tolist())
        pytest.fail(f"{bad.sum().item()} BF16 bit mismatches, first {i}: {x[i]} != {y[i]}")


def test_eager_skips_synthetic_rows_and_keeps_mixed_dense(monkeypatch):
    monkeypatch.setattr(reader, "_can_page", lambda *args: True)
    q = torch.ones(4, 4, 128, dtype=torch.bfloat16)
    cache = torch.zeros(2, 3, 8, 2, 128, dtype=q.dtype)
    meta = _meta([1, 9, -1], [[1, -1], [2, 0], [-1, -1]], [-1] * 3)
    meta.num_actual_tokens = 2
    seen = []

    def paged(q, k, v, schedule, scale, bnsd):
        seen.append(schedule.tolist())
        return q.clone()

    op = NS(forward_paged_decode=paged, forward=lambda q, k, v, **kw: q)
    info = {}
    result = _run(op, q, cache, meta, False, info=info)
    assert not info["dense_kv_materialized"]
    assert seen == [[[1, 1, 1, -1], [9, 9, 2, 0]]]
    assert result[:2].eq(1).all() and result[2:].eq(0).all()
    for starts in ([0, 0, 2], [0, 1, 1, 2], [0, 2, 3]):
        meta.query_start_loc_gpu = torch.tensor(starts)
        meta.num_actual_tokens = starts[-1]
        meta.seq_lens_gpu = torch.tensor([2, 9, 1])
        meta.block_tables[2, 0] = 0
        _run(op, q, cache, meta, False, info=info)
        assert info["dense_kv_materialized"] and len(seen) == 1
    meta = _meta([9], [[0, 3]], [0])
    with pytest.raises(ValueError, match="outside"):
        _run(op, q, cache, meta, False)


@torch.inference_mode()
def test_schedule_fullgraph_keeps_int64_and_dynamic_metadata(monkeypatch):
    monkeypatch.setattr(reader, "_can_page", lambda *args: True)
    q = torch.zeros(2, 4, 128, dtype=torch.bfloat16)
    cache = torch.zeros(2, 3, 8, 2, 128, dtype=q.dtype)
    meta = _meta([1, 9], [[0, -1], [2, 0]], [0, -1])
    seen = []

    def probe(q, k, v, schedule, scale, bnsd):
        seen.append(schedule.clone())
        return q + schedule[:, 0, None, None].to(q.dtype)

    monkeypatch.setattr(attn, "_C_npu", NS(deterministic_paged_decode_ascend=probe))
    op = NS(forward_paged_decode=attn.DeterministicAttentionAscendOp.forward_paged_decode)

    @torch.compile(backend="eager", fullgraph=True)
    def run():
        return _run(op, q, cache, meta, False, graph=True)

    assert run()[0].eq(1).all()
    meta.seq_lens_gpu[0] = 12
    meta.block_tables[0, 1] = 2**32
    meta.slot_mapping[1] = 5
    assert run()[0].eq(12).all()
    assert seen[-1].tolist() == [[12, 0, 0, 2**32], [9, 5, 2, 0]]


@pytest.fixture
def ops():
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("Ascend NPU required")
    assert hasattr(attn._C_npu, "deterministic_paged_decode_ascend"), "rebuild _C_npu"
    op = attn.DeterministicAttentionAscendOp()
    return NS(forward_paged_decode=op.forward_paged_decode), NS(forward=op.forward)


@pytest.mark.parametrize("bnsd", [False, True])
@pytest.mark.parametrize("page_size", [16, 48, 128])
@torch.inference_mode()
def test_decode_vs_dense_and_prefill_tail(ops, bnsd, page_size):
    native, dense = ops
    gen = torch.Generator().manual_seed(1507)
    q = torch.randn(4, 32, 128, generator=gen, dtype=torch.bfloat16)
    k, v = torch.randn(2, 281, 8, 128, generator=gen, dtype=q.dtype)
    for length in (1, 16, 47, 48, 63, 64, 65, 127, 128, 129, 255, 256, 257, 281):
        count = (length + page_size - 1) // page_size
        # Poison the last page tail and the unused page.
        cache = torch.full((2, count + 1, page_size, 8, 128), float("nan"), dtype=q.dtype)
        for x, y in zip(cache, (k, v), strict=True):
            x.flatten(0, 1)[:length].copy_(y[:length])
        cache = cache.flip(1)
        if bnsd:
            cache = cache.transpose(2, 3).contiguous()
        cache = cache.to("npu")
        meta = _meta([length], [list(range(count, 0, -1)) + [-1]], [0], "npu")
        query = q[-1:].to("npu")
        got = _run(native, query, cache, meta, bnsd)
        _bits(got, _run(dense, query, cache, meta, bnsd))
        # Independent training-style dense causal call, no paged reader.
        n = min(4, length)
        prior = dense.forward(
            *[
                x.transpose(0, 1)[None].contiguous().to("npu")
                for x in (q[-n:], k[:length], v[:length])
            ],
            causal=True,
            scale=128**-0.5,
        )
        _bits(got[0], prior[0, :, -1])


@torch.inference_mode()
def test_paged_decode_rounds_bf16_ties_like_dense(ops):
    native, dense = ops
    q = torch.zeros(1, 4, 128, dtype=torch.bfloat16, device="npu")
    cache = torch.zeros(2, 1, 128, 1, 128, dtype=q.dtype)
    # With equal scores, averaging adjacent BF16 values lands on an exact tie.
    eps = torch.finfo(q.dtype).eps
    pair = torch.tensor([[1, 1 + eps], [1 + eps, 1 + 2 * eps]])
    cache[1, 0, :2, 0, :4] = torch.cat((pair, -pair), dim=1)
    cache = cache.to("npu")
    meta = _meta([2], [[0]], [1], "npu")
    got = _run(native, q, cache, meta, False)
    _bits(got, _run(dense, q, cache, meta, False))
    want = torch.tensor([1, 1 + 2 * eps, -1, -1 - 2 * eps], dtype=q.dtype)
    _bits(got[0, 0, :4], want)


@pytest.mark.parametrize("length", [4095, 4096, 4097])
@torch.inference_mode()
def test_score_cache_boundary(ops, length):
    native, dense = ops
    gen = torch.Generator().manual_seed(4096)
    q = torch.randn(1, 4, 128, generator=gen, dtype=torch.bfloat16).to("npu")
    cache = torch.randn(2, 33, 128, 1, 128, generator=gen, dtype=q.dtype).to("npu")
    meta = _meta([length], [list(reversed(range(33)))], [0], "npu")
    _bits(_run(native, q, cache, meta, False), _run(dense, q, cache, meta, False))


@pytest.mark.parametrize("bnsd", [False, True])
@torch.inference_mode()
def test_native_graph_replay_and_bad_pages(ops, bnsd):
    native, dense = ops
    gen = torch.Generator().manual_seed(1510)
    cache = torch.randn(2, 6, 128, 8, 128, dtype=torch.bfloat16, generator=gen)
    cache[:, 5].fill_(float("nan"))
    if bnsd:
        cache = cache.transpose(2, 3).contiguous()
    cache = cache.to("npu")
    q = torch.randn(3, 32, 128, dtype=cache.dtype, generator=gen).to("npu")
    out = torch.empty_like(q)
    meta = _meta([1, 1, 1], [[1, 5, -1]] * 3, [128] * 3, "npu")

    def step():
        _run(native, q, cache, meta, bnsd, graph=True, out=out)

    stream = torch.npu.Stream()
    stream.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(stream):
        for _ in range(3):
            step()
    torch.npu.current_stream().wait_stream(stream)
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, stream=stream):
        step()
    for lengths, table, slots in (
        ([127, 129, 0], [[2, 5, -1], [2, 4, -1], [-1, -1, -1]], [382, 512, -1]),
        ([257, 1, 256], [[3, 4, 1], [0, -1, 5], [3, 2, 5]], [128, 0, 383]),
        ([64, 0, 281], [[0, -1, -1], [99, 5, -1], [2, 0, 3]], [63, -1, 408]),
    ):
        q.add_(0.125)
        cache[:, 0].add_(0.25)
        meta.seq_lens_gpu.copy_(torch.tensor(lengths, dtype=torch.int32))
        meta.block_tables.copy_(torch.tensor(table))
        meta.slot_mapping.copy_(torch.tensor(slots))
        graph.replay()
        _bits(out, _run(dense, q, cache, meta, bnsd, graph=True))
        for row, length in enumerate(lengths):
            if slots[row] < 0:
                assert out[row].cpu().eq(0).all()
                continue
            one = _meta([length], [table[row]], [slots[row]], "npu")
            _bits(out[row : row + 1], _run(dense, q[row : row + 1], cache, one, bnsd))
    for length, page in ((0, 0), (-1, 0), (385, 0), (129, 6), (129, -1), (129, 2**32)):
        meta.seq_lens_gpu[0] = length
        meta.block_tables[0, 1] = page
        graph.replay()
        result = out.cpu()
        assert result[0].isnan().all() and result[1].eq(0).all() and result[2].isfinite().all()


@torch.inference_mode()
def test_binding_and_fallback_guards(ops):
    native, dense = ops
    q = torch.ones(1, 4, 128, device="npu", dtype=torch.bfloat16)
    k = torch.ones(2, 16, 2, 128, device="npu", dtype=q.dtype)
    fn = attn._C_npu.deterministic_paged_decode_ascend
    for meta in (torch.zeros(1, 2), torch.zeros(1, 1027), torch.zeros(2, 3)):
        with pytest.raises(RuntimeError, match="schedule|length"):
            fn(q, k, k, meta.long().to("npu"), 1.0, False)
    with pytest.raises(RuntimeError, match="int64"):
        fn(q, k, k, torch.zeros(1, 3, dtype=torch.int32, device="npu"), 1.0, False)
    meta = _meta([1], [[0] * 1025], [0], "npu")
    op = NS(forward=dense.forward, forward_paged_decode=native.forward_paged_decode)
    for cache in (torch.stack([k, k]), torch.stack([k, k]).transpose(1, 2)):
        if not cache.is_contiguous():
            meta.block_tables = meta.block_tables[:, :1]
        info = {}
        _bits(_run(op, q, cache, meta, False, info=info), q)
        assert info["dense_kv_materialized"]


def test_full_causal_training_row_matches_decode(ops):
    native, dense = ops
    gen = torch.Generator().manual_seed(892)
    q = torch.randn(1, 32, 129, 128, generator=gen, dtype=torch.bfloat16).to("npu")
    k, v = torch.randn(2, 1, 8, 129, 128, generator=gen, dtype=q.dtype).to("npu")
    q.requires_grad_(True)
    with torch.enable_grad():
        trained = dense.forward(q, k, v, causal=True, scale=128**-0.5)
    assert trained.requires_grad
    with torch.inference_mode():
        cache = torch.full((2, 2, 8, 128, 128), float("nan"), device="npu", dtype=q.dtype)
        for pages, x in zip(cache, (k, v), strict=True):
            pages[1].copy_(x[0, :, :128])
            pages[0, :, 0].copy_(x[0, :, -1])
        meta = _meta([129], [[1, 0]], [0], "npu")
        got = _run(native, q.detach()[:, :, -1], cache, meta, True)
        _bits(got, trained[:, :, -1])


@pytest.mark.parametrize("bnsd", [False, True])
def test_page_stride_contract(bnsd):
    shape = (8, 128, 128) if bnsd else (128, 8, 128)
    cache = torch.empty(3, 2, *shape, dtype=torch.bfloat16)
    k, v = cache.unbind(1)
    assert k.stride(0) == v.stride(0) == 262144 and v.storage_offset() == 131072
    assert not k.is_contiguous() and not v.is_contiguous()
    assert reader._valid_kv_pages(k) and reader._valid_kv_pages(v)
    assert not reader._valid_kv_pages(k.transpose(1, 2))
    assert not reader._valid_kv_pages(k[:1].expand_as(k))
    assert not reader._valid_kv_pages(torch.as_strided(k, k.shape, (131073, *k.stride()[1:])))


@pytest.mark.parametrize("bnsd", [False, True])
@torch.inference_mode()
def test_interleaved_decode_replay(ops, bnsd):
    native, dense = ops
    # Production: 155 physical blocks, 32 table columns, 128 tokens/page.
    # V starts half a page pitch after K. Build the views on device so
    # tensor.to() cannot silently pack them before dispatch.
    gen = torch.Generator().manual_seed(1636051)
    shape = (8, 128, 128) if bnsd else (128, 8, 128)
    backing = torch.randn(155, 2, *shape, generator=gen, dtype=torch.bfloat16).to("npu")
    k, v = backing.unbind(1)
    assert k.stride(0) == v.stride(0) == 262144
    assert v.data_ptr() - k.data_ptr() == 131072 * k.element_size()
    cache = backing.transpose(0, 1)
    q = torch.randn(2, 32, 128, generator=gen, dtype=k.dtype).to("npu")
    out = torch.empty_like(q)
    meta = _meta([1, 1], [[0] + [-1] * 31] * 2, [0, 0], "npu")

    def step():
        _run(native, q, cache, meta, bnsd, graph=True, out=out)

    stream = torch.npu.Stream()
    stream.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(stream):
        for _ in range(3):
            step()
    torch.npu.current_stream().wait_stream(stream)
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, stream=stream):
        step()

    for lengths, ids in (
        ([129, 281], [[154, 0], [154, 3, 77]]),
        ([256, 1], [[0, 154], [1]]),
        ([281, 128], [[2, 151, 154], [77]]),
    ):
        q.add_(0.125)
        backing[154].add_(0.25)
        pages = [row + [-1] * (32 - len(row)) for row in ids]
        slots = [row[-1] * 128 + (n - 1) % 128 for row, n in zip(ids, lengths, strict=True)]
        meta.seq_lens_gpu.copy_(torch.tensor(lengths, dtype=torch.int32))
        meta.block_tables.copy_(torch.tensor(pages))
        meta.slot_mapping.copy_(torch.tensor(slots))
        graph.replay()
        # Independent compact reference from a different storage layout.
        compact = torch.stack((k.contiguous(), v.contiguous()))
        ref = _run(dense, q, compact, meta, bnsd)
        _bits(out, ref)
        _bits(_run(native, q, cache, meta, bnsd), ref)
        # Also use a full-kernel object with both routes to check provenance.
        info = {}
        both = NS(forward=dense.forward, forward_paged_decode=native.forward_paged_decode)
        _bits(_run(both, q, cache, meta, bnsd, info=info), ref)
        assert info["dense_kv_materialized"] is False


@torch.inference_mode()
def test_independent_pitches_and_invalid_inner_view(ops):
    native, dense = ops
    gen = torch.Generator().manual_seed(83)
    q = torch.randn(1, 4, 128, dtype=torch.bfloat16, generator=gen).to("npu")
    k, v = [
        torch.randn(4, pitch, dtype=q.dtype, generator=gen).to("npu")[:, :4096].view(4, 16, 2, 128)
        for pitch in (4112, 8224)
    ]
    assert k.stride(0) == 4112 and v.stride(0) == 8224
    meta = _meta([41], [[3, 1, 2]], [40], "npu")
    cache = (k, v)
    out = reader.paged_dense_attention(
        native, q, cache, meta, torch.empty_like(q), num_kv_heads=2, scale=128**-0.5, use_bnsd=False
    )
    _bits(out, _run(dense, q, torch.stack(cache), meta, False))
    fn = attn._C_npu.deterministic_paged_decode_ascend
    schedule = torch.tensor([[41, 40, 3, 1, 2]], dtype=torch.int64, device="npu")
    with pytest.raises(RuntimeError, match="page strides"):
        fn(q, k.transpose(1, 2), v.transpose(1, 2), schedule, 128**-0.5, True)


@pytest.mark.parametrize("bnsd", [False, True])
@torch.inference_mode()
def test_multi_item_per_group_invalid_then_valid_replay(ops, bnsd):
    native, dense = ops
    # 4 rows x 8 KV heads = 32 work items across 24 CV groups, so group 0
    # processes row 0 (invalid: slot=-1, len=0) followed by row 3 (valid: len=65).
    gen = torch.Generator().manual_seed(166903)
    shape = (8, 64, 128) if bnsd else (64, 8, 128)
    cache = torch.randn(2, 8, *shape, generator=gen, dtype=torch.bfloat16).to("npu")
    q = torch.randn(4, 32, 128, generator=gen, dtype=cache.dtype).to("npu")
    out = torch.empty_like(q)
    meta = _meta(
        [0, 17, 0, 65],
        [[0, 1], [2, -1], [3, -1], [4, 5]],
        [-1, 2 * 64 + 16, -1, 5 * 64 + 0],
        "npu",
    )

    def check_rows(actual):
        for invalid_row in (0, 2):
            assert actual[invalid_row].cpu().view(torch.uint16).eq(0).all()
        for valid_row in (1, 3):
            one = _meta(
                [int(meta.seq_lens_gpu[valid_row].item())],
                [meta.block_tables[valid_row].tolist()],
                [int(meta.slot_mapping[valid_row].item())],
                "npu",
            )
            ref = _run(dense, q[valid_row : valid_row + 1], cache, one, bnsd)
            _bits(actual[valid_row : valid_row + 1], ref)

    # Eager repeated calls
    for _ in range(3):
        eager_out = _run(native, q, cache, meta, bnsd, graph=True)
        check_rows(eager_out)

    # ACLGraph capture + multi-round replay
    def step():
        _run(native, q, cache, meta, bnsd, graph=True, out=out)

    stream = torch.npu.Stream()
    stream.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(stream):
        for _ in range(3):
            step()
    torch.npu.current_stream().wait_stream(stream)
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, stream=stream):
        step()

    for lengths, pages, slots in (
        ([0, 17, 0, 65], [[0, 1], [2, -1], [3, -1], [4, 5]], [-1, 2 * 64 + 16, -1, 5 * 64]),
        ([0, 65, 0, 73], [[1, 0], [5, 6], [2, -1], [6, 7]], [-1, 6 * 64, -1, 7 * 64 + 8]),
        ([0, 1, 0, 128], [[0, -1], [3, -1], [1, -1], [7, 4]], [-1, 3 * 64, -1, 4 * 64 + 63]),
    ):
        q.add_(0.125)
        meta.seq_lens_gpu.copy_(torch.tensor(lengths, dtype=torch.int32))
        meta.block_tables.copy_(torch.tensor(pages, dtype=torch.int64))
        meta.slot_mapping.copy_(torch.tensor(slots, dtype=torch.int64))
        graph.replay()
        check_rows(out)
