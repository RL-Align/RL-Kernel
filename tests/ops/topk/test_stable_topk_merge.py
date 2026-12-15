# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Chunked strict top-k: stable_topk_merge is byte-equal to one-shot stable_topk and the golden."""

from __future__ import annotations

import pytest
import torch

from rl_engine.contracts.operators.dsa_topk import DSATopKContract
from rl_engine.kernels.ops.pytorch.topk import stable_topk_merge, stable_topk_per_row


def _ready() -> bool:
    if not torch.cuda.is_available() or torch.version.hip is not None:
        return False
    try:
        import rl_engine._C as ext
    except ImportError:
        return False
    return hasattr(ext, "stable_topk_per_row_out") and hasattr(ext, "stable_topk_merge_out")


pytestmark = pytest.mark.skipif(
    not _ready(), reason="CUDA rl_engine._C with stable_topk + stable_topk_merge required"
)

DEV = "cuda"


def _scores(kind: str, rows: int, width: int, seed: int = 0) -> torch.Tensor:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    if kind == "randn":
        x = torch.randn(rows, width, generator=gen)
    elif kind == "few_values":
        x = torch.randint(-3, 4, (rows, width), generator=gen).float()
    elif kind == "relu":  # indexer-like plateau: most scores exactly zero
        x = torch.relu(torch.randn(rows, width, generator=gen) - 1.5)
    elif kind == "constant":
        x = torch.full((rows, width), 0.25)
    elif kind == "zeros":
        x = torch.zeros(rows, width)
    elif kind == "special":
        pool = torch.tensor(
            [0.0, -0.0, 1.0, -1.0, float("inf"), -float("inf"), 1e-45, -1e-45, 3.0e38]
        )
        x = pool[torch.randint(0, len(pool), (rows, width), generator=gen)]
        x[:, ::7] = float("nan")
        x[:, 3::11] = -float("nan")
    else:
        raise AssertionError(kind)
    return x.to(DEV).contiguous()


def _ranges(rows: int, width: int, mode: str):
    if mode == "full":
        s = torch.zeros(rows, dtype=torch.int32)
        e = torch.full((rows,), width, dtype=torch.int32)
    else:  # causal-like with varied starts
        e = torch.linspace(1, width, rows).long().clamp(1, width).int()
        s = (e // 5).int() if mode == "start" else torch.zeros_like(e)
    return s.to(DEV), e.to(DEV)


def _chunked(scores, s, e, top_k, chunk, impl="cuda"):
    from rl_engine.ops.attention.dsa_topk_long import dsa_topk_select_chunked

    return dsa_topk_select_chunked(
        scores, scores.shape[1], s, e, contract=DSATopKContract(top_k=top_k),
        chunk_keys=chunk, impl=impl,
    )  # fmt: skip


def _oneshot(scores, s, e, top_k):
    from rl_engine.kernels.ops.cuda.topk import stable_topk_per_row_cuda

    return stable_topk_per_row_cuda(scores, s, e, top_k)


@pytest.mark.parametrize("kind", ["randn", "few_values", "relu", "constant", "zeros", "special"])
@pytest.mark.parametrize("mode", ["full", "causal", "start"])
@pytest.mark.parametrize("top_k,chunk", [(256, 1000), (256, 100), (256, 4096), (2048, 3001)])
def test_chunked_equals_one_shot_and_golden(kind, mode, top_k, chunk):
    rows, width = 9, 9000
    x = _scores(kind, rows, width, seed=3)
    s, e = _ranges(rows, width, mode)
    one = _oneshot(x, s, e, top_k)
    assert torch.equal(stable_topk_per_row(x, s, e, top_k), one)
    got = _chunked(x, s, e, top_k, chunk)
    assert got.dtype == torch.int32 and torch.equal(got, one)
    assert torch.equal(_chunked(x, s, e, top_k, chunk, impl="golden"), one)


@pytest.mark.parametrize("top_k", [1, 2, 7, 64, 100, 513, 1024, 2047, 2048])
@pytest.mark.parametrize("chunk", [5, 513, 4096, 20000])
def test_top_k_and_chunk_sizes(top_k, chunk):
    rows, width = 4, 5000
    x = _scores("relu", rows, width, seed=5)
    s, e = _ranges(rows, width, "start")
    assert torch.equal(_chunked(x, s, e, top_k, chunk), _oneshot(x, s, e, top_k))


@pytest.mark.parametrize("width", [1, 2047, 2048, 2049, 4097, 70001])
def test_widths_incl_shorter_than_k(width):
    x = _scores("few_values", 3, width, seed=9)
    s, e = _ranges(3, width, "causal")
    for chunk in (width, max(1, width // 3), 1000):
        assert torch.equal(_chunked(x, s, e, 2048, chunk), _oneshot(x, s, e, 2048))


def test_padding_rows_and_empty_ranges():
    x = _scores("randn", 5, 3000, seed=1)
    s = torch.tensor([0, 10, 0, 2999, 100], dtype=torch.int32, device=DEV)
    e = torch.tensor([0, 10, 5, 3000, 2500], dtype=torch.int32, device=DEV)
    got = _chunked(x, s, e, 256, 700)
    assert torch.equal(got, _oneshot(x, s, e, 256))
    assert (got[0] == -1).all() and (got[1] == -1).all()
    assert (got[2, :5] >= 0).all() and (got[2, 5:] == -1).all()


def test_merge_kernel_alone_matches_golden_with_ragged_lists():
    gen = torch.Generator(device="cpu").manual_seed(11)
    rows, lists, k = 6, 9, 130
    chunks = [torch.randint(-4, 4, (rows, 300), generator=gen).float() for _ in range(lists)]
    cs, ci = [], []
    for n, c in enumerate(chunks):
        c = c.to(DEV)
        ends = torch.full(
            (rows,), 300 - 37 * (n % 4) - (n == 2) * 290, dtype=torch.int32, device=DEV
        )
        loc = _oneshot(c, torch.zeros_like(ends), ends, k)
        ok = loc >= 0
        cs.append(torch.where(ok, c.gather(1, loc.clamp(min=0).long()), 0.0))
        ci.append(torch.where(ok, loc + n * 300, -1))
    cand_s, cand_i = torch.stack(cs, 1), torch.stack(ci, 1).int()
    from rl_engine.kernels.ops.cuda.topk import stable_topk_merge_cuda

    got = stable_topk_merge_cuda(cand_s, cand_i, k)
    assert torch.equal(got, stable_topk_merge(cand_s, cand_i, k))


def test_long_row_one_shot_comparison_and_determinism():
    x = _scores("relu", 2, 600_000, seed=21)
    s = torch.zeros(2, dtype=torch.int32, device=DEV)
    e = torch.full((2,), 600_000, dtype=torch.int32, device=DEV)
    one = _oneshot(x, s, e, 2048)
    a = _chunked(x, s, e, 2048, 65536)
    b = _chunked(x, s, e, 2048, 100_000)
    assert torch.equal(a, one) and torch.equal(b, one)


def test_row_position_and_batch_invariance():
    x = _scores("few_values", 8, 20000, seed=2)
    s, e = _ranges(8, 20000, "start")
    full = _chunked(x, s, e, 512, 3333)
    for r in (0, 3, 7):
        assert torch.equal(
            _chunked(x[r : r + 1], s[r : r + 1], e[r : r + 1], 512, 3333), full[r : r + 1]
        )
    perm = torch.randperm(8, device=DEV)
    assert torch.equal(_chunked(x[perm], s[perm], e[perm], 512, 3333), full[perm])


def test_streaming_callable_never_needs_full_matrix():
    x = _scores("relu", 3, 12000, seed=4)
    s, e = _ranges(3, 12000, "causal")
    seen = []

    def tile(c0, c1):
        seen.append((c0, c1))
        return x[:, c0:c1]

    from rl_engine.ops.attention.dsa_topk_long import dsa_topk_select_chunked

    got = dsa_topk_select_chunked(
        tile, 12000, s, e, contract=DSATopKContract(top_k=300), chunk_keys=2500
    )
    assert torch.equal(got, _oneshot(x, s, e, 300))
    assert max(c1 - c0 for c0, c1 in seen) == 2500


def test_fail_closed():
    from rl_engine.kernels.ops.cuda.topk import stable_topk_merge_cuda
    from rl_engine.ops.attention.dsa_topk_long import dsa_topk_select_chunked

    cs = torch.zeros(2, 3, 16, device=DEV)
    ci = torch.zeros(2, 3, 16, dtype=torch.int32, device=DEV)
    with pytest.raises(ValueError):
        stable_topk_merge_cuda(cs, ci, 15)  # list length != top_k
    with pytest.raises(ValueError):
        stable_topk_merge_cuda(cs, ci, 0)
    with pytest.raises(ValueError):
        stable_topk_merge_cuda(cs.new_zeros(2, 3, 4096), ci.new_zeros(2, 3, 4096), 4096)
    with pytest.raises(TypeError):
        stable_topk_merge_cuda(cs.half(), ci, 16)
    with pytest.raises(TypeError):
        stable_topk_merge_cuda(cs, ci.long(), 16)
    with pytest.raises(ValueError):
        stable_topk_merge_cuda(cs.new_zeros(2, 0, 16), ci.new_zeros(2, 0, 16), 16)
    with pytest.raises(ValueError):
        stable_topk_merge_cuda(cs.cpu(), ci.cpu(), 16)
    x = _scores("randn", 2, 100)
    s, e = _ranges(2, 100, "full")
    c = DSATopKContract(top_k=8)
    with pytest.raises(ValueError):
        dsa_topk_select_chunked(x, 100, s, e, contract=c, chunk_keys=0)
    with pytest.raises(ValueError):
        dsa_topk_select_chunked(x, 99, s, e, contract=c, chunk_keys=10)  # shape mismatch
    with pytest.raises(ValueError):
        dsa_topk_select_chunked(x, 100, s, e + 1, contract=c, chunk_keys=10)  # end > width
    with pytest.raises(ValueError):
        dsa_topk_select_chunked(x, 100, s.long(), e, contract=c, chunk_keys=10)
    with pytest.raises(ValueError):
        dsa_topk_select_chunked(x, 100, s, e, contract=c, chunk_keys=10, impl="triton")
    with pytest.raises(ValueError):
        dsa_topk_select_chunked(x.double(), 100, s, e, contract=c, chunk_keys=10)


@pytest.mark.parametrize("top_k", [1, 2, 7])
def test_one_key_chunks(top_k):
    x = _scores("few_values", 3, 3000, seed=6)
    s, e = _ranges(3, 3000, "start")
    assert torch.equal(_chunked(x, s, e, top_k, 1), _oneshot(x, s, e, top_k))
