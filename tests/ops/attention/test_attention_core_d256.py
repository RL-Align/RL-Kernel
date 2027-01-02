# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Qwen3.8-27B strict attention core (RFC #954 row 14): Q24 / KV4, D256, paged KV.

Each backend (CUDA, Triton) must pass the invariance cases against itself; accuracy is
checked against the FP32 CPU spec and FP64 softmax attention.
"""

from __future__ import annotations

import pytest
import torch

from rl_engine.backends.shared.attention_d256 import PagedKVLayout
from rl_engine.contracts.operators.attention import STRICT_ATTENTION_D256_CORE_ID
from rl_engine.reference.attention.d256_paged import d256_paged_attention_reference

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")

HQ, HKV, D = 24, 4, 256
GROUP = HQ // HKV
L2 = 32768


@pytest.fixture(scope="module", params=["cuda", "triton"])
def op(request):
    if request.param == "cuda":
        from rl_engine.backends.cuda.attention.deterministic_attn_d256 import (
            DeterministicAttentionD256Op,
        )

        try:
            return DeterministicAttentionD256Op()
        except RuntimeError as exc:
            pytest.skip(str(exc))
    pytest.importorskip("triton")
    from rl_engine.backends.shared.triton.attention.deterministic_attn_d256 import (
        TritonDeterministicAttentionD256Op,
    )

    return TritonDeterministicAttentionD256Op()


def _random(shape, seed, scale=1.0, dtype=torch.bfloat16):
    generator = torch.Generator().manual_seed(seed)
    return (torch.randn(shape, generator=generator) * scale).to(dtype).cuda()


def _request(tokens, seed, hq=HQ, hkv=HKV):
    """One request's post-norm q [tokens, Hq, D] and k, v [tokens, Hkv, D]."""
    return (
        _random((tokens, hq, D), seed),
        _random((tokens, hkv, D), seed + 1),
        _random((tokens, hkv, D), seed + 2),
    )


def _packed(k, v, lengths, query_lens=None):
    layout = PagedKVLayout.packed(lengths, query_lens, device=k.device)
    return k.unsqueeze(2), v.unsqueeze(2), layout


def _paged(requests, page_size, seed=0, query_lens=None, spare_pages=3):
    """Put each request's keys in shuffled pages of one cache filled with garbage."""
    lengths = [k.size(0) for k, _ in requests]
    counts = [(n + page_size - 1) // page_size for n in lengths]
    total = sum(counts) + spare_pages
    order = torch.randperm(total, generator=torch.Generator().manual_seed(seed))
    hkv = requests[0][0].size(1)
    k_pages = _random((total, hkv, page_size, D), seed + 11, scale=30.0)
    v_pages = _random((total, hkv, page_size, D), seed + 12, scale=30.0)
    table = torch.full((len(requests), max(max(counts), 1) + 1), -1, dtype=torch.int32)
    used = 0
    for row, ((k, v), count) in enumerate(zip(requests, counts)):
        pages = order[used : used + count]
        used += count
        table[row, :count] = pages
        for index, page in enumerate(pages.tolist()):
            chunk = slice(index * page_size, (index + 1) * page_size)
            rows = k[chunk].size(0)
            k_pages[page, :, :rows] = k[chunk].transpose(0, 1)
            v_pages[page, :, :rows] = v[chunk].transpose(0, 1)
    layout = PagedKVLayout(table.cuda(), tuple(query_lens or lengths), tuple(lengths))
    return k_pages, v_pages, layout


def _logical(pages, layout, page_size):
    """Read page-shaped values back in logical order: one [seq_len, Hkv, D] per request."""
    out = []
    for row, length in enumerate(layout.seq_lens):
        position = torch.arange(length, device=pages.device)
        ids = layout.page_table[row, position // page_size].long()
        out.append(pages[ids, :, position % page_size])
    return out


def _bits_equal(a, b):
    assert a.dtype == b.dtype and a.shape == b.shape
    assert torch.equal(a, b), f"max abs diff {(a.float() - b.float()).abs().max().item()}"


def _softmax_attention_fp64(q, k, v):
    """One request, q [T, Hq, D] querying the trailing T positions of k, v [S, Hkv, D]."""
    tokens, keys = q.size(0), k.size(0)
    group = q.size(1) // k.size(1)
    q, k, v = q.transpose(0, 1), k.transpose(0, 1), v.transpose(0, 1)
    k, v = k.repeat_interleave(group, 0), v.repeat_interleave(group, 0)
    scores = q @ k.transpose(1, 2) / 16.0
    positions = torch.arange(keys - tokens, keys, device=q.device)
    future = torch.arange(keys, device=q.device)[None, :] > positions[:, None]
    weights = torch.softmax(scores.masked_fill(future, float("-inf")), dim=-1)
    return (weights @ v).transpose(0, 1)


def test_backend_identity(op):
    assert op.core_id == STRICT_ATTENTION_D256_CORE_ID
    assert op.backend_id.endswith("deterministic_attention_d256")


@pytest.mark.parametrize("tokens", [1, 63, 64, 65, 200])
def test_forward_matches_fp32_spec_and_fp64(op, tokens):
    q, k, v = _request(tokens, seed=tokens)
    k_pages, v_pages, layout = _packed(k, v, [tokens])
    out, lse = op.forward_with_lse(q, k_pages, v_pages, layout, output_fp32=True)

    spec, spec_lse = d256_paged_attention_reference(
        q, k_pages, v_pages, layout.page_table, [tokens], [tokens]
    )
    golden = _softmax_attention_fp64(q.double(), k.double(), v.double())
    torch.testing.assert_close(out.cpu(), spec, rtol=2e-5, atol=2e-6)
    torch.testing.assert_close(lse.cpu(), spec_lse, rtol=2e-6, atol=2e-6)
    torch.testing.assert_close(out.double(), golden, rtol=2e-4, atol=1e-5)
    _bits_equal(op(q, k_pages, v_pages, layout), out.to(torch.bfloat16))


@pytest.mark.parametrize("chunk", [1, 7, 64, 65])
def test_prefill_chunks_and_decode_match_training_forward(op, chunk):
    tokens = 150
    q, k, v = _request(tokens, seed=3)
    k_pages, v_pages, layout = _packed(k, v, [tokens])
    with torch.no_grad():
        prefill = op(q, k_pages, v_pages, layout)
    train = op(q.clone().requires_grad_(), k_pages, v_pages, layout)
    _bits_equal(train.detach(), prefill)

    start = 0 if chunk > 1 else tokens - 40  # decode: the last 40 positions, one at a time
    parts = []
    for lo in range(start, tokens, chunk):
        hi = min(lo + chunk, tokens)
        step = PagedKVLayout.packed([hi], [hi - lo], device=q.device)
        parts.append(op(q[lo:hi], k[:hi].unsqueeze(2), v[:hi].unsqueeze(2), step))
    _bits_equal(torch.cat(parts), prefill[start:])


def test_batch_composition_does_not_change_a_request(op):
    lengths = [97, 130, 1, 64]
    requests = [_request(n, seed=10 * i) for i, n in enumerate(lengths)]

    def run(order):
        q = torch.cat([requests[i][0] for i in order])
        k = torch.cat([requests[i][1] for i in order])
        v = torch.cat([requests[i][2] for i in order])
        out = op(q, *_packed(k, v, [lengths[i] for i in order]))
        return dict(zip(order, out.split([lengths[i] for i in order])))

    alone = {i: run([i])[i] for i in range(len(lengths))}
    for order in ([0, 1, 2, 3], [3, 1, 0, 2], [2, 0]):
        for i, out in run(order).items():
            _bits_equal(out, alone[i])

    # A mixed step: one full prefill, one chunk and one decode in the same call.
    q = torch.cat([requests[0][0], requests[1][0][-33:], requests[3][0][-1:]])
    k = torch.cat([requests[i][1] for i in (0, 1, 3)])
    v = torch.cat([requests[i][2] for i in (0, 1, 3)])
    out = op(q, *_packed(k, v, [97, 130, 64], [97, 33, 1]))
    _bits_equal(out, torch.cat([alone[0], alone[1][-33:], alone[3][-1:]]))


@pytest.mark.parametrize("page_size", [1, 16, 37, 64, 256])
def test_kv_page_layout_does_not_change_bits(op, page_size):
    lengths = [150, 70]
    requests = [_request(n, seed=20 + i) for i, n in enumerate(lengths)]
    q = torch.cat([r[0] for r in requests])
    k = torch.cat([r[1] for r in requests])
    v = torch.cat([r[2] for r in requests])
    packed = op(q, *_packed(k, v, lengths))
    paged = _paged([(r[1], r[2]) for r in requests], page_size, seed=page_size)
    _bits_equal(op(q, *paged), packed)


def test_engine_cache_view_with_interleaved_kv_strides(op):
    """vLLM holds [pages, Hkv, page_size, 2 * D]; k and v are views of it."""
    q, k, v = _request(80, seed=30)
    k_pages, v_pages, layout = _paged([(k, v)], 16, seed=1)
    cache = torch.cat([k_pages, v_pages], dim=-1)
    out = op(q, cache[..., :D], cache[..., D:], layout)
    _bits_equal(out, op(q, *_packed(k, v, [80])))

    upstream = _random((80, HQ, D), seed=33)
    dense = _gradients(op, q, k_pages, v_pages, layout, upstream)
    views = [cache[..., :D].detach().requires_grad_(), cache[..., D:].detach().requires_grad_()]
    query = q.clone().requires_grad_()
    op(query, *views, layout).backward(upstream)
    for grad, expected in zip((query.grad, views[0].grad, views[1].grad), dense):
        _bits_equal(grad, expected)


def test_padding_does_not_change_bits(op):
    lengths = [90, 41, 65]
    width = 120
    requests = [_request(n, seed=40 + i) for i, n in enumerate(lengths)]
    alone = [op(q, *_packed(k, v, [q.size(0)])) for q, k, v in requests]
    for left in (False, True):
        q = _random((3, HQ, width, D), seed=50, scale=40.0)
        k = _random((3, HKV, width, D), seed=51, scale=40.0)
        v = _random((3, HKV, width, D), seed=52, scale=40.0)
        mask = torch.zeros(3, width, dtype=torch.bool, device="cuda")
        for row, (rq, rk, rv) in enumerate(requests):
            start = width - rq.size(0) if left else 0
            span = slice(start, start + rq.size(0))
            q[row, :, span], k[row, :, span] = rq.transpose(0, 1), rk.transpose(0, 1)
            v[row, :, span], mask[row, span] = rv.transpose(0, 1), True
        out = op.forward_padded(q, k, v, key_padding_mask=mask).transpose(1, 2)
        for row in range(3):
            _bits_equal(out[row][mask[row]], alone[row])
            assert not out[row][~mask[row]].any()


@pytest.mark.parametrize("hq, hkv", [(12, 2), (6, 1)])
def test_head_split_rows_match_the_full_head_set(op, hq, hkv):
    """TP2 / TP4 own whole 6:1 groups, and a row never depends on the other groups."""
    q, k, v = _request(70, seed=60)
    full = op(q, *_packed(k, v, [70]))
    shard = op(q[:, :hq], *_packed(k[:, :hkv].contiguous(), v[:, :hkv].contiguous(), [70]))
    _bits_equal(shard, full[:, :hq])


def _gradients(op, q, k_pages, v_pages, layout, upstream):
    q, k_pages, v_pages = (t.detach().clone().requires_grad_() for t in (q, k_pages, v_pages))
    out = op(q, k_pages, v_pages, layout)
    out.backward(upstream)
    return q.grad, k_pages.grad, v_pages.grad


def test_backward_is_deterministic_and_matches_fp64(op):
    tokens = 150
    q, k, v = _request(tokens, seed=70)
    upstream = _random((tokens, HQ, D), seed=73)
    args = _packed(k, v, [tokens])
    first = _gradients(op, q, *args, upstream)
    for again, value in zip(_gradients(op, q, *args, upstream), first):
        _bits_equal(again, value)

    golden_inputs = [t.double().requires_grad_() for t in (q, k, v)]
    _softmax_attention_fp64(*golden_inputs).backward(upstream.double())
    for grad, golden in zip(first, golden_inputs):
        got = grad.double().reshape(golden.grad.shape)
        # One BF16 rounding (2^-8) on top of the FP32 sums.
        bound = golden.grad.abs() * 2.0**-8 + 2e-5 * golden.grad.abs().max()
        assert ((got - golden.grad).abs() <= bound).all()


def test_backward_with_cached_prefix_matches_fp64(op):
    keys, queries = 140, 30
    q, k, v = _request(keys, seed=80)
    q = q[-queries:]
    upstream = _random((queries, HQ, D), seed=83)
    args = _packed(k, v, [keys], [queries])
    got = _gradients(op, q, *args, upstream)
    golden_inputs = [t.double().requires_grad_() for t in (q, k, v)]
    _softmax_attention_fp64(*golden_inputs).backward(upstream.double())
    for grad, golden in zip(got, golden_inputs):
        value = grad.double().reshape(golden.grad.shape)
        bound = golden.grad.abs() * 2.0**-8 + 2e-5 * golden.grad.abs().max()
        assert ((value - golden.grad).abs() <= bound).all()


@pytest.mark.parametrize("page_size", [1, 16, 64])
def test_backward_batch_and_layout_invariance(op, page_size):
    lengths = [70, 133, 16]
    requests = [_request(n, seed=90 + i) for i, n in enumerate(lengths)]
    upstream = [_random((n, HQ, D), seed=95 + i) for i, n in enumerate(lengths)]
    alone = []
    for (q, k, v), grad in zip(requests, upstream):
        dq, dk, dv = _gradients(op, q, *_packed(k, v, [q.size(0)]), grad)
        alone.append((dq, dk.squeeze(2), dv.squeeze(2)))

    order = [2, 0, 1]
    q = torch.cat([requests[i][0] for i in order])
    paged = _paged([(requests[i][1], requests[i][2]) for i in order], page_size, seed=7)
    dq, dk, dv = _gradients(op, q, *paged, torch.cat([upstream[i] for i in order]))
    layout = paged[2]
    for i, dq_i, dk_i, dv_i in zip(
        order,
        dq.split([lengths[i] for i in order]),
        _logical(dk, layout, page_size),
        _logical(dv, layout, page_size),
    ):
        _bits_equal(dq_i, alone[i][0])
        _bits_equal(dk_i, alone[i][1])
        _bits_equal(dv_i, alone[i][2])


def test_remapping_the_page_table_after_the_forward_does_not_redirect_gradients(op):
    q, k, v = _request(40, seed=105)
    k_pages, v_pages, layout = _paged([(k, v)], 16, seed=11)
    upstream = _random((40, HQ, D), seed=108)
    want = _gradients(op, q, k_pages, v_pages, layout, upstream)
    leaves = [t.detach().clone().requires_grad_() for t in (q, k_pages, v_pages)]
    out = op(*leaves, layout)
    layout.page_table[:, :2] = layout.page_table[:, :2].flip(1)  # still valid, disjoint pages
    out.backward(upstream)
    for leaf, value in zip(leaves, want):
        _bits_equal(leaf.grad, value)


def test_l2_length_prefill_decode_and_layout(op):
    """32,768 positions: full prefill = tail chunk = one-token decode, packed = paged."""
    hq, hkv = 6, 1  # one head group: the per-row arithmetic does not depend on the count
    q, k, v = _request(L2, seed=100, hq=hq, hkv=hkv)
    args = _packed(k, v, [L2])
    with torch.no_grad():
        prefill = op(q, *args)
    tail = op(q[-70:], *_packed(k, v, [L2], [70]))
    _bits_equal(tail, prefill[-70:])
    _bits_equal(op(q[-1:], *_packed(k, v, [L2], [1])), prefill[-1:])
    _bits_equal(op(q[-70:], *_paged([(k, v)], 16, seed=3, query_lens=[70])), prefill[-70:])


def test_l2_length_backward_is_deterministic(op):
    if "triton" in op.backend_id:
        keys, queries = L2, 64  # cached-prefix step; the CUDA case covers the full length
    else:
        keys, queries = L2, L2
    q, k, v = _request(keys, seed=110, hq=6, hkv=1)
    q = q[-queries:]
    upstream = _random((queries, 6, D), seed=113)
    args = _packed(k, v, [keys], [queries])
    first = _gradients(op, q, *args, upstream)
    for again, value in zip(_gradients(op, q, *args, upstream), first):
        assert torch.isfinite(value).all()
        _bits_equal(again, value)


def test_fails_closed_outside_the_profile(op):
    q, k, v = _request(8, seed=120)
    k_pages, v_pages, layout = _packed(k, v, [8])
    with pytest.raises(ValueError, match="q must be"):
        op(q[..., :128], k_pages, v_pages, layout)
    with pytest.raises(ValueError, match="Hq == 6"):
        op(q[:, :8], k_pages, v_pages, layout)
    with pytest.raises(ValueError, match="BF16"):
        op(q.to(torch.float16), k_pages, v_pages, layout)
    with pytest.raises(ValueError, match="query_lens sum"):
        op(q[:4], k_pages, v_pages, layout)
    with pytest.raises(ValueError, match="outside k_pages"):
        op(q, k_pages[:4], v_pages[:4], layout)
    with pytest.raises(ValueError, match="query_len <= seq_len"):
        PagedKVLayout.packed([8], [9], device="cuda")

    shared = PagedKVLayout(layout.page_table.repeat(2, 1), (8, 8), (8, 8))
    doubled = torch.cat([q, q]).requires_grad_()
    out = op(doubled, k_pages, v_pages, shared)
    with pytest.raises(ValueError, match="disjoint KV pages"):
        out.sum().backward()


def test_empty_call_and_nondefault_stream(op):
    q, k, v = _request(40, seed=130)
    args = _packed(k, v, [40])
    expected = op(q, *args)
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        got = op(q, *args)
    stream.synchronize()
    _bits_equal(got, expected)
    empty = op(q[:0], *_packed(k, v, [40], [0]))
    assert empty.shape == (0, HQ, D)
