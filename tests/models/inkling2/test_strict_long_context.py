# SPDX-License-Identifier: Apache-2.0
"""INK-71 CPU checks: strict layout and KV pool at 128K / 1M token contexts (no GPU)."""

from __future__ import annotations

import pytest
import torch

from rl_engine.models.inkling2.strict import (
    PagedSequenceCache,
    StrictInkling2Config,
    StrictKVPool,
    StrictSequenceState,
    full_layout,
)

GIB = 1 << 30


def _small_config(window: int = 64) -> StrictInkling2Config:
    return StrictInkling2Config(
        hidden=64,
        num_layers=8,
        n_heads=4,
        n_kv_heads=2,
        head_dim=8,
        sliding_window=window,
        local_layers=frozenset({0, 1, 2, 4, 5, 6}),
        core_start=2,
        core_end=6,
        num_passes=2,
    )


class _Triton:
    fresh_kv_table = False


class _Reference:
    pass


def test_training_key_table_is_built_on_demand_only():
    docs = [5, 3, 8]
    pos = torch.cat([torch.arange(n) for n in docs])
    layout = full_layout(pos)
    assert "train_block_table" not in layout.memo
    placeholder, block = layout.table_for(_Triton())
    assert placeholder.shape == (3, 1) and block == 1
    assert "train_block_table" not in layout.memo  # the Triton path never builds the [S, N] table
    table, block = layout.table_for(_Reference())
    assert block == 1 and table.dtype == torch.int32 and table.shape == (3, sum(docs))
    starts = [0, 5, 8]
    for s, n in enumerate(docs):  # document position j of segment s is row start + j
        assert table[s, :n].tolist() == [starts[s] + j for j in range(n)]
    assert layout.block_table is table  # built once


def test_one_million_rows_in_many_documents_do_not_build_the_quadratic_table():
    docs, doc_len = 1000, 1048
    pos = torch.arange(doc_len).repeat(docs)  # 1,048,000 rows
    layout = full_layout(pos)
    layout.table_for(_Triton())
    assert layout.num_segments == docs and "train_block_table" not in layout.memo
    # the table the old layout always built: S * N int32 entries
    assert docs * pos.numel() * 4 > 4_000_000_000


def test_inference_layout_has_no_training_table():
    layout = full_layout(torch.arange(4))
    layout.table_starts = None
    assert layout.block_table is None


def test_windowed_pool_makes_128k_fit_next_to_the_weights():
    cfg = StrictInkling2Config()
    pages = 131072 // 128
    default = StrictKVPool(cfg, num_pages=pages, device="meta")
    ring = StrictKVPool(cfg, num_pages=pages, device="meta", max_chunk=8192)
    assert default.nbytes == 24 * GIB  # 48 visits x 128K rows x 4 KiB
    assert ring.ring_pages == 73  # ceil((1023 + 8192) / 128) + 1
    # 8 full visits x 128K rows + 40 local visits x 73 pages
    assert ring.nbytes == (8 * pages * 128 + 40 * 73 * 128) * 4096
    assert ring.nbytes < 5.5 * GIB
    # one million tokens: the full visits alone are 32 GiB, the dense pool 192 GiB
    million = 1048576 // 128
    assert StrictKVPool(cfg, num_pages=million, device="meta").nbytes == 192 * GIB
    assert StrictKVPool(cfg, num_pages=million, device="meta", max_chunk=8192).nbytes < 33.5 * GIB


def test_default_pool_is_unchanged():
    cfg = _small_config()
    pool = StrictKVPool(cfg, num_pages=4, page_size=16, device="cpu")
    assert not pool.windowed and pool.k.shape == (cfg.num_visits, 64, 2, 8)
    k, _ = pool.kv_buffers(3)
    assert k.data_ptr() == pool.k[3].data_ptr()
    assert pool.visit_is_local(0) and not pool.visit_is_local(cfg.num_visits - 1)


def _slots(cache: PagedSequenceCache, visit: int, positions: torch.Tensor) -> torch.Tensor:
    table, block = cache.block_table(visit)
    return table[0, positions // block].long() * block + positions % block


@pytest.mark.parametrize("chunks", [[100, 37, 1, 1, 64, 5, 100, 100], [1] * 40 + [100, 99]])
def test_ring_never_overwrites_a_row_a_later_query_of_the_chunk_still_reads(chunks):
    cfg = _small_config(window=64)
    pool = StrictKVPool(
        cfg, num_pages=32, page_size=16, device="cpu", dtype=torch.float32, max_chunk=100
    )
    state = StrictSequenceState.new(pool)
    window = cfg.window(0)
    assert window == 63
    local_visit = next(v for v in range(cfg.num_visits) if pool.visit_is_local(v))
    full_visit = next(v for v in range(cfg.num_visits) if not pool.visit_is_local(v))
    for count in chunks:
        cache = PagedSequenceCache([state], [count])
        prefix = state.length
        new = torch.arange(prefix, prefix + count)
        for visit, reach in ((local_visit, window), (full_visit, None)):
            k, _ = cache.kv_buffers(visit)
            k[_slots(cache, visit, new)] = (new + 1).float().view(-1, 1, 1)
            for q in range(prefix, prefix + count):
                lo = 0 if reach is None else max(0, q - reach)
                keys = torch.arange(lo, q + 1)
                got = k[_slots(cache, visit, keys)][:, 0, 0].float()
                assert torch.equal(
                    got, (keys + 1).float()
                ), f"visit {visit} query {q}: a window row was overwritten"
        cache.commit()


def test_windowed_pool_limits_and_recycles_rings():
    cfg = _small_config()
    pool = StrictKVPool(
        cfg, num_pages=16, page_size=16, device="cpu", max_chunk=32, max_sequences=2
    )
    a, b = StrictSequenceState.new(pool), StrictSequenceState.new(pool)
    PagedSequenceCache([a, b], [8, 8])
    assert set(a.local_pages).isdisjoint(b.local_pages)
    assert len(a.local_pages) == pool.ring_pages == 7  # ceil((63 + 32) / 16) + 1
    with pytest.raises(ValueError, match="at most 32"):
        PagedSequenceCache([a], [33])
    c = StrictSequenceState.new(pool)
    with pytest.raises(RuntimeError, match="no free local ring"):
        PagedSequenceCache([c], [4])
    first = list(a.local_pages)
    a.release()
    assert a.local_pages is None
    PagedSequenceCache([c], [4])
    assert c.local_pages == first
