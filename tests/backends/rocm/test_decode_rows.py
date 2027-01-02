# SPDX-License-Identifier: Apache-2.0
"""Decode operands of the V4 rollout: the cache rows and index lists of a plain loop."""

import pytest
import torch

pytestmark = pytest.mark.skipif(
    not torch.version.hip or not torch.cuda.is_available(), reason="requires ROCm GPU"
)
WIDTH = 12


def _cache(g, pages, rows):
    # No NaN codes. A page takes 64 bytes more than its rows need.
    cache = torch.randint(0, 0x7F, (pages, rows * 584 + 64), generator=g)
    cache[:, rows * 576 :] = torch.randint(119, 135, (pages, rows * 8 + 64), generator=g)
    return cache.byte()


def _row(cache, slot, dtype):
    rows = cache.shape[1] // 584
    page, at = cache[slot // rows], slot % rows
    codes, rope = page[at * 576 :][:448], page[at * 576 + 448 :][:128]
    scale = torch.exp2(page[rows * 576 + at * 8 :][:7].float() - 127)
    values = codes.clone().view(dtype).float().view(7, 64) * scale[:, None]
    return torch.cat([values.flatten().bfloat16(), rope.clone().view(torch.bfloat16)])


def _paged(cache, slots):
    pages, stride = cache.shape
    view = cache.cuda().as_strided((pages, stride // 584, 576), (stride, 576, 1))
    flat = torch.tensor(sum(slots, []), dtype=torch.int32).cuda()
    return view, flat, torch.tensor([0, *map(len, slots)]).cumsum(0).int().cuda()


def _entries(g, slots):
    """A cache with 2 rows per page, the slots, and a block table with each request's pages."""
    table = torch.zeros(len(slots), 100, dtype=torch.int32)
    for row, own in zip(table, slots, strict=True):
        row[::33][: len(own)] = torch.tensor(own) // 2
    cache = _cache(g, 20, 2)
    return cache, (*_paged(cache, slots), table.cuda())


@pytest.mark.parametrize("fnuz, compressed", [(True, True), (False, False)])
def test_rows_and_lists(fnuz, compressed):
    from rl_engine.backends.rocm.attention.decode_rows import decode_rows

    g = torch.Generator().manual_seed(0)
    window = _cache(g, 6, 8)
    window_slots = [[40, 7, 8], [], [1, 2, 3, 47, 5]]
    entry_slots = [[24, 3, 39, 15], [2], []] if compressed else [[], [], []]
    entries, second = _entries(g, entry_slots) if compressed else (None, [None] * 4)
    kv, indices = decode_rows(WIDTH, *_paged(window, window_slots), *second, fnuz)
    encoding = torch.float8_e4m3fnuz if fnuz else torch.float8_e4m3fn
    for r in range(3):
        rows = [_row(window, slot, encoding) for slot in window_slots[r]]
        rows += [_row(entries, slot, torch.float8_e4m3fn) for slot in entry_slots[r]]
        first, count = r * WIDTH, len(rows)
        assert indices[r].tolist() == [*range(first, first + count), *[-1] * (WIDTH - count)]
        if rows:
            got = kv[first : first + count].cpu()
            assert torch.equal(got.view(torch.int16), torch.stack(rows).view(torch.int16))


def test_a_replayed_graph_refuses_long_lists_and_pages_of_other_requests(monkeypatch):
    from rl_engine.backends.rocm.attention.decode_rows import decode_rows

    checks = []
    monkeypatch.setattr(torch, "_assert_async", lambda valid, message: checks.append(valid))
    g = torch.Generator().manual_seed(0)
    window = _paged(_cache(g, 6, 8), [[40, 7, 8], [1]])
    _, entries = _entries(g, [[24, 3, 39, 15], [2]])
    args = (7, *window, *entries, False)  # request 0 needs all 7 rows
    decode_rows(*args)  # compiles outside the capture
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        decode_rows(*args)
    slots, pointers = args[5:7]

    def valid():
        graph.replay()
        return checks[-1].item()

    assert valid()
    # Page 12 is only in the table of request 0, page 1 in both.
    for slot, own in ((24, False), (-1, False), (3, True)):
        slots[4] = slot
        assert valid() is own
    pointers[1:] = torch.tensor([5, 5])  # request 0 gets the entry of request 1 too
    assert not valid()
