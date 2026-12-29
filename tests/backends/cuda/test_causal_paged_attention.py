# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

import pytest
import torch

from rl_engine.backends.cuda.attention.flash_attn import StrictFlashAttention4Core
from tests.backends.cuda.packed_checks import require_packed_core


@pytest.mark.parametrize("bad", ["short", "long", "empty", "overflow", "gap", "page", "missing"])
def test_causal_cache_metadata(bad):
    lengths = torch.tensor([3, 5], dtype=torch.int32)
    keys = torch.tensor([[7, 8, 9, -1, -1], [0, 1, 2, 3, 4]])
    query = torch.tensor([[9], [4]])
    table = torch.tensor([[2, -1], [1, 0]], dtype=torch.int32)
    check = StrictFlashAttention4Core._validate_paged_positions
    check(query, keys, lengths, 5, table, 3, 4)
    if bad == "gap":
        keys[0, 1] += 1
    elif bad == "page":
        table[1, 1] = 3
    elif bad == "missing":
        query = None
    else:
        lengths[0] = {"short": 2, "long": 4, "empty": 0, "overflow": 6}[bad]
    with pytest.raises(ValueError, match="causal"):
        check(query, keys, lengths, 5, table, 3, 4)


def test_original_paged_call_keeps_noncausal_schedule():
    core = require_packed_core()
    torch.manual_seed(10)
    q = torch.randn(2, 1, 8, 128, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(20, 16, 4, 128, device="cuda", dtype=q.dtype)
    v = torch.randn_like(k)
    kwargs = dict(
        page_table=torch.randperm(20, device=q.device, dtype=torch.int32).view(2, 10),
        seqused_k=torch.tensor([65, 145], device=q.device, dtype=torch.int32),
        max_seqlen_k=160,
    )
    actual = core.forward_paged_bshd_with_lse(q, k, v, **kwargs)
    out, lse = core._paged_op(
        q,
        k,
        v,
        **kwargs,
        softmax_scale=None,
        causal=False,
        num_splits=1,
        pack_gqa=True,
        deterministic=True,
        return_lse=True,
    )
    for x, y in ((actual.out, out), (actual.lse, lse)):
        assert torch.equal(x.contiguous().view(torch.uint8), y.contiguous().view(torch.uint8))


def test_causal_paged_matches_trailing_query():
    core = require_packed_core(gqa=True)
    torch.manual_seed(10)
    q, k, v = [torch.randn(1, 144, h, 128, device="cuda", dtype=torch.bfloat16) for h in (8, 4, 4)]
    ids = torch.arange(144, device=q.device)[None]
    plain = core.forward_bshd_with_lse(
        q, k, v, causal=True, query_position_ids=ids, key_position_ids=ids
    )
    kwargs = dict(
        page_table=torch.arange(9, device=q.device, dtype=torch.int32)[None],
        seqused_k=torch.tensor([129], device=q.device, dtype=torch.int32),
        max_seqlen_k=144,
        query_position_ids=ids[:, 128:129],
        key_position_ids=ids,
        causal=True,
    )
    args = (q[:, 128:129], k.view(9, 16, 4, 128), v.view(9, 16, 4, 128))
    step = core.forward_causal_paged_bshd_with_lse(*args, **kwargs)
    assert step.provenance["causal"] and not step.provenance["fallback"]
    for x, y in ((step.out, plain.out[:, 128:129]), (step.lse, plain.lse[:, :, 128:129])):
        assert torch.equal(x.contiguous().view(torch.uint8), y.contiguous().view(torch.uint8))
    kwargs["seqused_k"].add_(1)
    with pytest.raises(ValueError, match="causal cache"):
        core.forward_causal_paged_bshd_with_lse(*args, **kwargs)


def test_causal_paged_graph_replays_updated_metadata():
    core = require_packed_core(gqa=True)
    torch.manual_seed(10)
    n = 272
    q, k, v = [torch.randn(1, n, h, 128, device="cuda", dtype=torch.bfloat16) for h in (8, 4, 4)]
    ids = torch.arange(n, device=q.device)[None]
    plain = core.forward_bshd_with_lse(
        q, k, v, causal=True, query_position_ids=ids, key_position_ids=ids
    )
    table = torch.arange(n // 16, device=q.device, dtype=torch.int32)[None]
    lengths = torch.ones(1, device=q.device, dtype=torch.int32)
    pos = ids[:, :1].clone()
    query = q[:, :1].clone()
    cache = [x.view(-1, 16, 4, 128).clone() for x in (k, v)]

    def decode():
        return core.forward_causal_paged_bshd_with_lse(
            query,
            *cache,
            page_table=table,
            seqused_k=lengths,
            max_seqlen_k=n,
            causal=True,
            query_position_ids=pos,
            key_position_ids=ids,
        )

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        decode()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        step = decode()
    for length in (1, 127, 128, 129, 255, 256, 257, 17):
        row = slice(length - 1, length)
        query.copy_(q[:, row])
        pos.fill_(length - 1)
        lengths.fill_(length)
        table.copy_(torch.randperm(n // 16, device=q.device, dtype=table.dtype)[None])
        for buf, src in zip(cache, (k, v), strict=True):
            buf[table[0].long()] = src.view_as(buf)
        graph.replay()
        for x, y in ((step.out, plain.out[:, row]), (step.lse, plain.lse[:, :, row])):
            assert torch.equal(x.contiguous().view(torch.uint8), y.contiguous().view(torch.uint8))
