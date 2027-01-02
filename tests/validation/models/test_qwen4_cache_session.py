# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""SP1 operator integration and failure localization."""

from collections import Counter

import pytest
import torch

from rl_engine.kernels.ops.pytorch.indexer import qsa_indexer as ref
from rl_engine.ops.attention.qsa_block_select import qsa_select_blocks
from rl_engine.validation.models.qwen4_cache_session import PAGE, QSA, operator_factory
from rl_engine.validation.models.qwen4_ws1_prefill_decode import (
    PackedStep,
    _check_cache,
    _compare,
    _execute,
    _singleton,
    assert_qwen4_prefill_decode,
)
from tests.validation.models._qwen4_mixed_cache import _batch


@pytest.fixture(scope="module")
def factory():
    previous = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        yield operator_factory("cpu")
    finally:
        torch.set_num_threads(previous)


DEVICES = [
    "cpu",
    pytest.param(
        "cuda",
        marks=[
            pytest.mark.cuda_only,
            pytest.mark.skipif(not torch.cuda.is_available(), reason="requires NVIDIA CUDA"),
        ],
    ),
]


@pytest.mark.parametrize("device", DEVICES)
def test_operator_session(device, factory):
    make = factory if device == "cpu" else operator_factory(device)
    tokens, mask = _batch(device)

    def run(ids):
        calls = Counter()
        boundaries = []

        def observe(session, phase, step, gdn, ple, out, blocks):
            calls[phase] += 1
            offsets = step.cu_seqlens.tolist()
            for i, row in enumerate(step.rows):
                if offsets[i] == offsets[i + 1]:
                    continue
                # Snapshot before scratch reuse. The harness checks all tokens
                # and seven cache fields separately against fresh prefill.
                last = offsets[i + 1] - 1
                data = torch.cat(
                    [
                        x[last].contiguous().view(torch.uint8).flatten()
                        for x in (gdn, ple, out, blocks)
                    ]
                )
                boundaries.append((phase, row, int(step.positions[last]), data.cpu()))

        assert_qwen4_prefill_decode(
            lambda *args: make(*args, observe=observe),
            ids,
            mask,
            chunk_ends=(3, 4, 5, 15),
            include_mixed=True,
        )
        assert calls == {"prefill": 13, "decode": 6, "mixed": 1}
        assert len(boundaries) == 52
        return boundaries

    base = run(tokens)
    repeat = run(tokens)
    neighbor = tokens.clone()
    neighbor[3, mask[3]] += 17
    changes = Counter()
    for a, b, c in zip(base, repeat, run(neighbor), strict=True):
        assert a[:3] == b[:3] == c[:3]
        assert torch.equal(a[3], b[3]), a[:3]
        if not torch.equal(a[3], c[3]):
            changes[a[1]] += 1
    assert changes == {3: 17}


def _relocate_pages(session):
    # Physical rows move together. Logical token and block order stays fixed.
    session.pool = session.pool.roll(1, 1)
    session.keys = session.keys.roll(1, 0)
    session.table = (session.table + 1) % len(session.keys)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(
    ("ends", "move_after"),
    [
        pytest.param((4, 8, 9, 16, 17, 20), None, id="aligned"),
        pytest.param((1, 4, 9, 20), None, id="one-token"),
        pytest.param((3, 8, 15, 20), None, id="partial"),
        pytest.param((5, 9, 15, 20), 15, id="relocated"),
    ],
)
@torch.inference_mode()
def test_single_row_continuation(device, factory, ends, move_after):
    make = factory if device == "cpu" else operator_factory(device)
    tokens = torch.arange(20, device=device) * 13 + 5
    session = make(1, len(tokens), tokens.device)
    start = 0
    for end in ends:
        expected, cache = _singleton(make, tokens[:end])
        step = PackedStep(
            (0,),
            tokens[start:end],
            torch.arange(start, end, device=device),
            torch.tensor([0, end - start], device="cpu"),
        )
        call = session.decode if start and end == start + 1 else session.prefill
        result = call(step)
        label = f"single row end={end}"
        _compare(expected.output[start:], result.output, f"{label} output")
        _compare(expected.selected_blocks[start:], result.selected_blocks, f"{label} blocks")
        _check_cache(cache, session.read_cache(0), end, label)
        if end == move_after:
            # The next append closes the open block and crosses a page.
            _relocate_pages(session)
            _check_cache(cache, session.read_cache(0), end, f"{label} relocated")
        start = end


def test_relocate_pages_between_calls(factory):
    # Move live KV and compressed keys together, including partially filled
    # pages. A lookup by stale physical slot must fail on the next append.
    def relocate(session, phase, *unused):
        if phase == "prefill":
            _relocate_pages(session)

    assert_qwen4_prefill_decode(
        lambda *args: factory(*args, observe=relocate),
        *_batch(),
        chunk_ends=(3, 4, 5, 15),
        include_mixed=True,
    )


@pytest.mark.parametrize(
    ("fault", "expected"),
    [
        ("partial", "row=2 end=2 qsa_indexer"),
        ("paused", "row=3 end=9 qsa_scales"),
        ("conv", "row=0 end=16 ple_conv"),
        ("metadata", "row=2 end=2 invalid QSA tail metadata"),
    ],
)
def test_mixed_physical_corruption(factory, fault, expected):
    def inject(session, phase, *unused):
        if phase != "mixed":
            return
        if fault == "partial":
            session.tail.tail_keys[2].view(torch.uint8)[0, 0, 0] ^= 1
        elif fault == "paused":
            session.pool[1, session.table[3, 0], 0, 0, 128] ^= 1
        elif fault == "conv":
            session.history[0].view(torch.uint8)[0, 0, 0] ^= 1
        else:
            session.tail.tail_first_pos[2] += 1

    with pytest.raises(AssertionError, match=expected):
        assert_qwen4_prefill_decode(
            lambda *args: factory(*args, observe=inject),
            *_batch(),
            chunk_ends=(3,),
            include_mixed=True,
        )


@pytest.mark.parametrize("device", DEVICES)
def test_qsa_budget_across_shuffled_pages(device):
    """Compare 511 through 514 complete groups with a packed CPU oracle."""
    if device == "cuda":
        from rl_engine.kernels.ops.cuda.indexer.qsa_indexer import (
            qsa_compress_keys_mean4_cuda as compress,
        )
        from rl_engine.kernels.ops.cuda.indexer.qsa_indexer import (
            qsa_indexer_score_packed_cuda as packed,
        )
        from rl_engine.kernels.ops.cuda.indexer.qsa_indexer import (
            qsa_indexer_score_paged_cuda as paged,
        )
    else:
        packed, paged, compress = (
            ref.qsa_indexer_score_packed,
            ref.qsa_indexer_score_paged,
            ref.qsa_compress_keys_mean4,
        )
    rng = torch.Generator().manual_seed(92330)
    pos = torch.cat([torch.arange(n - 13, n) for n in (2055, 19, 2059)])
    q = torch.randn(39, 4, 128, generator=rng).bfloat16()
    raw = torch.randn(4133, 1, 128, generator=rng).bfloat16()
    cu = torch.tensor([0, 2055, 2055, 2074, 4133], dtype=torch.int32)
    qcu = torch.tensor([0, 13, 13, 26, 39], dtype=torch.int32)
    vis = ref.qsa_visible_blocks(pos)
    k, kcu, first = ref.qsa_compress_keys_mean4(raw, cu)
    target = ref.qsa_indexer_score_packed(q, k, qcu, kcu, vis, logits_width=514)
    ids = qsa_select_blocks(target, pos, contract=QSA, impl="golden")
    keys, offsets, starts = compress(raw.to(device), cu.to(device))
    assert torch.equal(keys.cpu().view(torch.int16), k.view(torch.int16))
    assert torch.equal(offsets.cpu(), kcu) and torch.equal(starts.cpu(), first)
    q, qcu, vis, pos = [v.to(device) for v in (q, qcu, vis, pos)]
    a = packed(q, keys, qcu, offsets, vis, logits_width=514)
    counts = offsets.diff()
    table = torch.randperm(132, generator=rng, dtype=torch.int32).view(4, 33).to(device)
    pool = keys.new_full((132, 16, 1, 128), float("nan"))
    for r, n in enumerate(counts.tolist()):
        i = torch.arange(n, device=device)
        pool[table[r, i // 16], i % 16] = keys[int(kcu[r]) : int(kcu[r + 1])]
    order = torch.randperm(39, generator=rng).to(device)
    seq = torch.arange(4, dtype=torch.int32, device=device).repeat_interleave(qcu.diff())
    shuffled = paged(q[order], pool, table, counts, seq[order], vis[order], logits_width=514)
    b = shuffled[order.argsort()]
    for scores in (a, b):
        ref.assert_fp32_bits_equal(scores.cpu(), target)
        got = qsa_select_blocks(
            scores, pos, contract=QSA, impl="cuda" if device == "cuda" else "golden"
        )
        assert torch.equal(got.cpu(), ids)
    assert int((vis > 512).sum()) == 12


def _reuse_prefix(session, n):
    """Fork row 0 into row 1. Share sealed pages and copy the writable tail."""
    assert session.lengths == [n, 0]
    full, rem = divmod(n, PAGE)
    src, dst = session.table
    dst[:full].copy_(src[:full])
    if rem:
        session.pool[:, dst[full], :rem] = session.pool[:, src[full], :rem]
        session.keys[dst[full], : rem // 4] = session.keys[src[full], : rem // 4]
    for bank in (
        session.state,
        session.conv,
        session.tokens,
        session.history,
        session.tail.tail_keys,
        session.tail.tail_len,
        session.tail.tail_first_pos,
    ):
        bank[1].copy_(bank[0])
    session.lengths[1] = n


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("n", [PAGE - 1, PAGE, PAGE + 1])
@torch.inference_mode()
def test_prefix_reuse(device, factory, n):
    _check_fork(device, factory, n, _reuse_prefix)


def _check_fork(device, factory, n, fork):
    """A child appends while its parent is idle, then both decode in reverse order."""
    make = factory if device == "cpu" else operator_factory(device)
    ids = torch.arange(n + 2, device=device) * 13 + 5
    requests = torch.stack([ids, ids.clone()])
    requests[1, n:] += 17
    session = make(2, n + 2, ids.device)
    ends = [0, 0]
    full = [_singleton(make, ids)[0] for ids in requests]

    def check_rows():
        for row, end in enumerate(ends):
            _, cache = _singleton(make, requests[row, :end])
            live = session.read_cache(row)
            label = f"reuse row={row} end={end}"
            _check_cache(cache, live, end, label)
            if end >= 2:
                _compare(requests[row, end - 2 : end], live.ple_tokens, label + " raw tokens")

    def append(rows, width):
        offsets = torch.arange(len(rows) + 1, device="cpu") * width
        pos = torch.cat([torch.arange(ends[r], ends[r] + width, device=device) for r in rows])
        tokens = torch.cat([requests[r, ends[r] : ends[r] + width] for r in rows])
        step = PackedStep(rows, tokens, pos, offsets)
        call = session.decode if width == 1 else session.prefill
        result = _execute(call, step, "reuse")
        for i, row in enumerate(rows):
            start = ends[row]
            ends[row] += width
            expected = full[row]
            span = slice(i * width, (i + 1) * width)
            for name in ("output", "selected_blocks"):
                _compare(
                    getattr(expected, name)[start : ends[row]],
                    getattr(result, name)[span],
                    f"reuse row={row} end={ends[row]} {name}",
                    token_start=start,
                )
        check_rows()

    append((0,), n)
    fork(session, n)
    ends[1] = n
    check_rows()
    append((1,), 1)
    append((1, 0), 1)
    append((0,), 1)


@torch.inference_mode()
def test_reused_prefix_rejects_shared_writable_page(factory):
    # Both rows append at offset 15. An aliased tail must be observable
    # when the parent overwrites the child's final KV entry.
    def alias(session, n):
        _reuse_prefix(session, n)
        session.table[1, 0] = session.table[0, 0]

    with pytest.raises(AssertionError, match="reuse row=1 end=17 output token=16"):
        _check_fork("cpu", factory, PAGE - 1, alias)
