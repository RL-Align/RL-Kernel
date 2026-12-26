# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Kimi-K3.1 DSA top-k (RFC #924 item 16): CUDA ``stable_topk`` vs golden, ties, >2048 keys,
prefill/decode parity, batch invariance and CP index mapping. Single GPU only."""

from __future__ import annotations

import pytest
import torch

from rl_engine.contracts.operators.dsa_topk import DSATopKContract
from rl_engine.ops.attention.dsa_topk import (
    dsa_topk_decode,
    dsa_topk_prefill,
    dsa_topk_select,
    packed_causal_ranges,
    sort_indices_ascending,
)


def _ready() -> bool:
    if not torch.cuda.is_available() or torch.version.hip is not None:
        return False
    try:
        import rl_engine._C as ext
    except ImportError:
        return False
    return hasattr(ext, "stable_topk_per_row_out")


pytestmark = [
    pytest.mark.ws1,
    pytest.mark.cuda_only,
    pytest.mark.skipif(not _ready(), reason="CUDA rl_engine._C with stable_topk required"),
]

C = DSATopKContract(top_k=2048)


def _scores(kind: str, rows: int, width: int, seed: int = 0) -> torch.Tensor:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    if kind == "randn":
        x = torch.randn(rows, width, generator=gen)
    elif kind == "relu":  # indexer-like: most scores exactly zero
        x = torch.relu(torch.randn(rows, width, generator=gen) - 1.5)
    elif kind == "few_values":
        x = torch.randint(-3, 4, (rows, width), generator=gen).float()
    elif kind == "zeros":
        x = torch.zeros(rows, width)
    elif kind == "constant":
        x = torch.full((rows, width), 0.25)
    else:
        raise AssertionError(kind)
    return x.cuda()


def _cu(*lengths):
    return torch.tensor([0, *torch.tensor(lengths).cumsum(0).tolist()], dtype=torch.int64)


def _both(scores, starts, ends, contract=C):
    cuda = dsa_topk_select(scores, starts, ends, contract=contract, impl="cuda")
    gold = dsa_topk_select(scores, starts, ends, contract=contract, impl="golden")
    return cuda, gold


def _oracle_row(row: torch.Tensor, n: int, k: int) -> list[int]:
    """Independent rule: sort by (score desc, index desc) over finite, non--0.0 scores."""
    vals = row[:n].tolist()
    order = sorted(range(n), key=lambda i: (-vals[i], -i))
    return order[:k]


@pytest.mark.parametrize("kind", ["randn", "relu", "few_values", "zeros", "constant"])
@pytest.mark.parametrize("rows,width", [(7, 100), (64, 2048), (16, 3000), (8, 8192)])
def test_cuda_equals_golden(kind, rows, width):
    s = _scores(kind, rows, width, seed=width)
    gen = torch.Generator().manual_seed(rows)
    ends = torch.randint(1, width + 1, (rows,), generator=gen, dtype=torch.int32).cuda()
    ends[0] = width
    starts = torch.zeros_like(ends)
    cuda, gold = _both(s, starts, ends)
    assert torch.equal(cuda, gold)


@pytest.mark.parametrize("kind", ["randn", "relu", "few_values"])
def test_matches_independent_oracle(kind):
    s = _scores(kind, 6, 5000, seed=11)
    ends = torch.tensor([5000, 4097, 2049, 2048, 700, 1], dtype=torch.int32).cuda()
    out = dsa_topk_select(s, torch.zeros_like(ends), ends, contract=C)
    cpu = s.cpu()
    for r, n in enumerate(ends.tolist()):
        want = _oracle_row(cpu[r], n, 2048)
        got = [i for i in out[r].tolist() if i >= 0]
        assert got == want


def test_all_equal_rows_pick_largest_indices():
    s = _scores("constant", 3, 6000)
    ends = torch.tensor([6000, 4096, 3000], dtype=torch.int32).cuda()
    out = dsa_topk_select(s, torch.zeros_like(ends), ends, contract=C)
    for r, n in enumerate(ends.tolist()):
        assert out[r].tolist() == list(range(n - 1, n - 1 - 2048, -1))


def test_fewer_than_topk_visible_keys():
    s = _scores("relu", 5, 3000)
    ends = torch.tensor([1, 5, 100, 2047, 2048], dtype=torch.int32).cuda()
    cuda, gold = _both(s, torch.zeros_like(ends), ends)
    assert torch.equal(cuda, gold)
    for r, n in enumerate(ends.tolist()):
        assert sorted(i for i in cuda[r].tolist() if i >= 0) == list(range(n))
        assert (cuda[r, n:] == -1).all()


@pytest.mark.parametrize("top_k", [1, 64, 1000])
def test_smaller_top_k(top_k):
    c = DSATopKContract(top_k=top_k)
    s = _scores("relu", 8, 4096)
    ends = torch.full((8,), 4096, dtype=torch.int32).cuda()
    cuda, gold = _both(s, torch.zeros_like(ends), ends, c)
    assert cuda.shape == (8, top_k) and torch.equal(cuda, gold)


@pytest.mark.parametrize("length", [4096, 8192])
@pytest.mark.parametrize("kind", ["randn", "relu"])
def test_long_single_sequence_prefill(length, kind):
    """Sequences with > 2048 valid keys; 8192 checks the last 1024 queries (CP-style shard)."""
    q0 = 0 if length == 4096 else length - 1024
    cu = _cu(length)
    s = _scores(kind, length - q0, length, seed=length)
    cuda = dsa_topk_prefill(s, cu, contract=C, query_start=q0, impl="cuda")
    gold = dsa_topk_prefill(s, cu, contract=C, query_start=q0, impl="golden")
    assert torch.equal(cuda, gold)
    rows = (cuda >= 0).sum(1)
    pos = torch.arange(q0, length, device="cuda")
    assert torch.equal(rows, torch.clamp(pos + 1, max=2048).to(rows.dtype))
    assert int(rows.max()) == 2048  # many rows have > 2048 valid keys
    assert bool((cuda.max(1).values <= pos).all())


def test_packed_multi_document_stays_in_document():
    cu = _cu(3000, 5, 2500, 4100)
    t = int(cu[-1])
    s = _scores("relu", t, t, seed=2)
    out = dsa_topk_prefill(s, cu, contract=C)
    starts, ends, _ = packed_causal_ranges(cu, device="cuda")
    assert torch.equal(out, dsa_topk_prefill(s, cu, contract=C, impl="golden"))
    for r in (0, 4, 2999, 3000, 3004, 3005, 5504, 5505, t - 1):
        v = out[r][out[r] >= 0]
        assert bool(((v >= starts[r]) & (v < ends[r])).all())
        assert v.numel() == min(2048, int(ends[r] - starts[r]))


@pytest.mark.parametrize("kind", ["relu", "few_values"])
def test_prefill_equals_token_by_token_decode(kind):
    n = 4200
    cu = _cu(n)
    s = _scores(kind, n, n, seed=4)
    pre = dsa_topk_prefill(s, cu, contract=C, global_indices=False)
    for t in (0, 1, 2046, 2047, 2048, 2049, 3000, 4095, n - 1):
        row = s[t : t + 1, : t + 1].contiguous()  # fresh 1-row call, history width t + 1
        dec = dsa_topk_decode(row, torch.tensor([t + 1], dtype=torch.int32).cuda(), contract=C)
        assert torch.equal(dec[0], pre[t]), t  # same set AND same order
    # batched decode of many sequences with different histories, padded width
    toks = [5, 2048, 2049, 4000, 4199]
    w = max(toks) + 1
    batch = torch.stack([s[t, :w] for t in toks])
    lens = torch.tensor([t + 1 for t in toks], dtype=torch.int32).cuda()
    dec = dsa_topk_decode(batch, lens, contract=C)
    assert torch.equal(dec, pre[toks])


def test_batch_invariance_neighbours_and_reordering():
    lens = (2600, 3100, 700)
    big = _cu(*lens)
    t = int(big[-1])
    s = _scores("relu", t, t, seed=9)
    packed = dsa_topk_prefill(s, big, contract=C)
    # sequence 1 alone must give the same local indices
    lo, hi = int(big[1]), int(big[2])
    alone = dsa_topk_prefill(s[lo:hi, lo:hi].contiguous(), _cu(lens[1]), contract=C)
    seg = packed[lo:hi]
    assert torch.equal(alone, torch.where(seg >= 0, seg - lo, seg))
    # neighbours removed / added: sequences 0+1 only
    pair = dsa_topk_prefill(s[:hi, :hi].contiguous(), _cu(*lens[:2]), contract=C)
    assert torch.equal(pair, packed[:hi])
    # row order does not matter
    starts, ends, _ = packed_causal_ranges(big, device="cuda")
    perm = torch.randperm(t, generator=torch.Generator().manual_seed(0)).cuda()
    out = dsa_topk_select(s[perm], starts[perm], ends[perm], contract=C)
    local = dsa_topk_select(s, starts, ends, contract=C)
    assert torch.equal(out, local[perm])


def test_cp_query_shards_give_same_global_indices():
    cu = _cu(3500, 2000, 1000)
    t = int(cu[-1])
    s = _scores("relu", t, t, seed=21)
    full = dsa_topk_prefill(s, cu, contract=C)
    for lo, hi in ((0, 1800), (1800, 4100), (4100, t)):  # shards cut through documents
        part = dsa_topk_prefill(s[lo:hi], cu, contract=C, query_start=lo, query_end=hi)
        assert torch.equal(part, full[lo:hi])


def test_special_values_match_golden():
    gen = torch.Generator().manual_seed(0)
    pool = torch.tensor([0.0, -0.0, 1.0, -1.0, float("inf"), -float("inf"), float("nan"), 1e-45])
    s = pool[torch.randint(0, pool.numel(), (12, 3000), generator=gen)].cuda()
    ends = torch.tensor(
        [3000, 2500, 2049, 2048, 2047, 100, 1, 0, 3000, 2999, 10, 4], dtype=torch.int32
    )
    ends = ends.cuda()
    cuda, gold = _both(s, torch.zeros_like(ends), ends)
    assert torch.equal(cuda, gold)
    # policy: positive NaN > +inf > finite > -inf, all in-range keys are candidates
    row = torch.tensor([[1.0, float("nan"), float("inf"), -float("inf")]]).cuda()
    out = dsa_topk_select(
        row,
        torch.zeros(1, dtype=torch.int32).cuda(),
        torch.full((1,), 4, dtype=torch.int32).cuda(),
        contract=DSATopKContract(top_k=4),
    )
    assert out[0].tolist() == [1, 2, 0, 3]


def test_run_to_run_determinism():
    cu = _cu(4096)
    s = _scores("relu", 4096, 4096, seed=5)
    first = dsa_topk_prefill(s, cu, contract=C)
    for _ in range(5):
        assert torch.equal(dsa_topk_prefill(s, cu, contract=C), first)


def test_sort_indices_ascending_cuda():
    s = _scores("relu", 4, 3000)
    ends = torch.full((4,), 3000, dtype=torch.int32).cuda()
    out = dsa_topk_select(s, torch.zeros_like(ends), ends, contract=C)
    asc = sort_indices_ascending(out)
    assert bool((asc[:, 1:] > asc[:, :-1]).all())
    assert torch.equal(asc.sort(dim=1).values, out.sort(dim=1).values)


def test_cuda_fail_closed_inputs():
    s = _scores("relu", 2, 100)
    z = torch.zeros(2, dtype=torch.int32).cuda()
    e = torch.full((2,), 100, dtype=torch.int32).cuda()
    with pytest.raises(ValueError):
        dsa_topk_select(s.half(), z, e, contract=C)
    with pytest.raises(ValueError):
        dsa_topk_select(s, z.cpu(), e, contract=C)
    with pytest.raises(ValueError):
        dsa_topk_select(s, z, e + 1, contract=C)
    with pytest.raises(ValueError):
        dsa_topk_select(s, e, z, contract=C)  # start > end
    with pytest.raises(ValueError):
        dsa_topk_prefill(s, _cu(3), contract=C)  # rows != queries


@pytest.mark.parametrize("width", [8192, 70000])
def test_launch_threads_do_not_change_bytes(width):
    s = _scores("relu", 6, width, seed=3)
    ends = torch.full((6,), width, dtype=torch.int32).cuda()
    starts = torch.zeros_like(ends)
    ref = dsa_topk_select(s, starts, ends, contract=C)
    for threads in (256, 512, 1024):
        assert torch.equal(dsa_topk_select(s, starts, ends, contract=C, threads=threads), ref)


def test_decode_hot_path_is_cuda_graph_capturable():
    n, w = 4, 5000
    s = _scores("relu", n, w, seed=8)
    lens = torch.tensor([5000, 3000, 2049, 100], dtype=torch.int32).cuda()
    zeros = torch.zeros(n, dtype=torch.int32).cuda()
    out = torch.empty(n, 2048, dtype=torch.int32).cuda()
    kw = dict(contract=C, check_ranges=False, zero_starts=zeros, out=out)
    ref = dsa_topk_decode(s, lens, contract=C)
    dsa_topk_decode(s, lens, **kw)  # warm-up outside capture
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        dsa_topk_decode(s, lens, **kw)
    out.fill_(7)
    graph.replay()
    assert torch.equal(out, ref)
    lens.copy_(torch.tensor([10, 5000, 4096, 2048], dtype=torch.int32))  # new lengths, same graph
    graph.replay()
    assert torch.equal(out, dsa_topk_decode(s, lens, contract=C))


@pytest.mark.parametrize("kind", ["randn", "relu", "few_values", "zeros", "same22", "quant"])
@pytest.mark.parametrize("width", [131072, 300000])
def test_wide_rows_hit_split_bucket_path_and_match_golden(kind, width):
    """Long rows overflow the 11-bit candidate bucket (22-bit split pass); ties overflow both."""
    if kind == "same22":  # one 22-bit bucket holds every key: only the 10 low bits differ
        gen = torch.Generator(device="cuda").manual_seed(1)
        bits = torch.full((3, width), 1.5, device="cuda").view(torch.int32)
        s = (bits + torch.randint(0, 1 << 10, (3, width), generator=gen, device="cuda",
                                  dtype=torch.int32)).view(torch.float32)  # fmt: skip
    elif kind == "quant":
        s = (_scores("randn", 3, width, seed=2) * 40).round() / 40
    else:
        s = _scores(kind, 3, width, seed=width)
    ends = torch.tensor([width, width - 1, width // 2 + 7], dtype=torch.int32).cuda()
    starts = torch.tensor([0, 1, 5], dtype=torch.int32).cuda()
    cuda, gold = _both(s, starts, ends)
    assert torch.equal(cuda, gold)


def test_auto_threads_device_zero(monkeypatch):
    from rl_engine.ops.attention import dsa_topk

    monkeypatch.setattr(torch.cuda, "current_device", lambda: 1)
    monkeypatch.setattr(dsa_topk, "_sm_count", lambda index: 8 if index == 0 else 1)
    assert dsa_topk._auto_threads(torch.empty(4, 32, device="cuda:0")) == 512


def test_quick_decode_benchmark_preallocated_topk(monkeypatch):
    from benchmarks import benchmark_kimi_k31_dsa_topk as bench

    original = torch.topk
    checked = []

    def check_out(x, k, *, dim, out):
        result = original(x, k, dim=dim, out=out)
        expected = original(x, k, dim=dim)
        assert result.values.data_ptr() == out[0].data_ptr()
        assert result.indices.data_ptr() == out[1].data_ptr()
        assert torch.equal(result.values, expected.values)
        assert torch.equal(result.indices, expected.indices)
        assert torch.equal(x.gather(dim, result.indices), result.values)
        checked.append(x.shape[0])
        return result

    def once(fn):
        fn()
        return 1.0

    monkeypatch.setattr(bench, "bench_ms", once)
    monkeypatch.setattr(torch, "topk", check_out)
    report = bench.run_perf(quick=True)
    assert all(row["torch.topk"] == 1.0 for row in report["decode"].values())
    assert checked == [1, 8]
