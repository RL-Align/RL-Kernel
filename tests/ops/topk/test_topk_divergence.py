# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""First-divergence locator (RFC #924 item 47): CUDA kernel byte-equal to the torch golden."""

from __future__ import annotations

import pytest
import torch

from rl_engine.kernels.ops.pytorch.topk import topk_divergence


def _ready() -> bool:
    if not torch.cuda.is_available() or torch.version.hip is not None:
        return False
    try:
        import rl_engine._C as ext
    except ImportError:
        return False
    return hasattr(ext, "topk_divergence_out")


pytestmark = [
    pytest.mark.ws1,
    pytest.mark.cuda_only,
    pytest.mark.skipif(not _ready(), reason="CUDA rl_engine._C with topk_divergence required"),
]


def _cuda(a, b):
    from rl_engine.kernels.ops.cuda.topk import topk_divergence_cuda

    return topk_divergence_cuda(a, b)


def _same(a, b):
    got, ref = _cuda(a, b), topk_divergence(a, b)
    for g, r in zip(got, ref):
        assert g.dtype == r.dtype and torch.equal(g, r), (g, r)
    return got


def _rows(r, k, hi, seed, valid=None):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    out = torch.empty(r, k, dtype=torch.int32, device="cuda")
    for i in range(r):
        n = k if valid is None else int(valid[i])
        out[i] = -1
        if hi > 1_000_000:  # wide key space: random draws (collisions are irrelevant here)
            out[i, :n] = torch.randint(0, hi, (n,), generator=gen, device="cuda").int()
        else:
            out[i, :n] = torch.randperm(hi, generator=gen, device="cuda")[:n].int()
    return out


def test_identical_rows_report_nothing():
    a = _rows(64, 2048, 5000, 0)
    first, a_only, b_only, summary = _same(a, a.clone())
    assert bool((first == -1).all()) and not a_only.any() and not b_only.any()
    assert summary.tolist() == [-1, -1, 0, 0]


def test_reordered_rows_differ_in_order_only():
    a = _rows(40, 2048, 6000, 1)
    b = a.flip(1).contiguous()
    first, a_only, b_only, summary = _same(a, b)
    assert not a_only.any() and not b_only.any()
    assert bool((first >= 0).all()) and summary.tolist() == [0, -1, 40, 0]


def test_set_difference_counts_and_first_rank():
    a = _rows(8, 2048, 9000, 2)
    b = a.clone()
    b[3, 1500] = 123456  # replace one key (valid indices are < 9000)
    b[5, 0] = 7777777
    b[5, 2047] = 7777778
    first, a_only, b_only, summary = _same(a, b)
    assert first.tolist() == [-1, -1, -1, 1500, -1, 0, -1, -1]
    assert a_only[3] == b_only[3] == 1 and a_only[5] == b_only[5] == 2
    assert summary.tolist() == [3, 3, 2, 2]


def test_short_rows_and_minus_one_padding():
    valid = [0, 1, 5, 2047, 2048, 1000]
    a = _rows(6, 2048, 4000, 3, valid)
    b = a.clone()
    b[2, 3], b[2, 4] = b[2, 4].clone(), b[2, 3].clone()  # order only
    b[5, 999] = 99999  # set change of the last valid slot
    b[1, 0] = -7  # any negative is padding: row 1 loses its only key
    first, a_only, b_only, summary = _same(a, b)
    assert first.tolist()[2] == 3 and a_only[2] == 0 and b_only[2] == 0
    assert first[1] == 0 and a_only[1] == 1 and b_only[1] == 0
    assert a_only[5] == 1 and b_only[5] == 1
    assert first[0] == -1 and first[3] == -1 and first[4] == -1


def test_unequal_valid_counts():
    a = _rows(4, 2048, 3000, 4, [2048, 100, 100, 0])
    b = _rows(4, 2048, 3000, 5, [100, 2048, 100, 7])
    _same(a, b)


@pytest.mark.parametrize("k", [1, 2, 17, 255, 256, 257, 1000, 2047, 2048])
@pytest.mark.parametrize("hi", [4096, 70000, 2**31 - 2])
def test_random_widths_match_golden(k, hi):
    a = _rows(24, k, max(hi, k), 10 + k)
    b = a.clone()
    gen = torch.Generator(device="cuda").manual_seed(k)
    for i in range(24):
        if i % 3 == 0:
            b[i] = b[i][torch.randperm(k, generator=gen, device="cuda")]
        elif i % 3 == 1:
            j = int(torch.randint(0, k, (1,), generator=gen, device="cuda"))
            b[i, j] = (b[i, j] + 1) % (2**31 - 1)
    _same(a, b)


def test_duplicate_keys_are_counted_per_entry():
    a = torch.full((1, 2048), -1, dtype=torch.int32, device="cuda")
    b = a.clone()
    a[0, :4] = torch.tensor([5, 5, 6, 7], dtype=torch.int32)
    b[0, :4] = torch.tensor([5, 6, 8, 8], dtype=torch.int32)
    _, a_only, b_only, _ = _same(a, b)
    assert a_only.item() == 1 and b_only.item() == 2


def test_deterministic_and_large_batch():
    a = _rows(512, 2048, 20000, 6)
    b = a.clone()
    b[::7, 100:140] = b[::7, 100:140].flip(1)
    b[::11, 5] = 30000
    r1, r2 = _same(a, b), _cuda(a, b)
    assert all(torch.equal(x, y) for x, y in zip(r1, r2))


def test_non_contiguous_empty_and_fail_closed():
    a = _rows(10, 2048, 5000, 7)
    wide = torch.cat([a, a], dim=1)
    _same(wide[:, ::2], a)
    out = _cuda(a[:0], a[:0])
    assert out.first_rank.numel() == 0 and out.summary.tolist() == [-1, -1, 0, 0]
    with pytest.raises(ValueError):
        _cuda(a.long(), a.long())
    with pytest.raises(ValueError):
        _cuda(a, a[:5])
    with pytest.raises(ValueError):
        _cuda(
            torch.zeros(2, 2049, dtype=torch.int32, device="cuda"),
            torch.zeros(2, 2049, dtype=torch.int32, device="cuda"),
        )
    with pytest.raises(ValueError):
        _cuda(a.cpu(), a.cpu())


def test_max_key_narrows_the_sort_without_changing_bytes():
    from rl_engine.kernels.ops.cuda.topk import topk_divergence_cuda

    a = _rows(256, 2048, 9000, 11)
    b = a.clone()
    b[::3, 10:90] = b[::3, 10:90].flip(1)
    b[::5, 1000] = 8999 + 1
    ref = topk_divergence(a, b)
    for max_key in (9000, 16383, 70000, 2**31 - 2):
        got = topk_divergence_cuda(a, b, max_key=max_key, check_max_key=True)
        assert all(torch.equal(x, y) for x, y in zip(got, ref)), max_key


def test_max_key_is_validated():
    from rl_engine.kernels.ops.cuda.topk import topk_divergence_cuda

    a = _rows(4, 64, 1000, 12)
    with pytest.raises(ValueError):
        topk_divergence_cuda(a, a, max_key=10, check_max_key=True)  # indices exceed the promise
    with pytest.raises(ValueError):
        topk_divergence_cuda(a, a, max_key=-1)
    with pytest.raises(ValueError):
        topk_divergence_cuda(a, a, max_key=2**31 - 1)


def test_key_outside_the_promised_range_is_reported_as_absent_not_read_out_of_bounds():
    from rl_engine.kernels.ops.cuda.topk import topk_divergence_cuda

    a = torch.tensor([[5000, 1, -1]], dtype=torch.int32, device="cuda")
    b = torch.tensor([[1, 5000, -1]], dtype=torch.int32, device="cuda")
    out = topk_divergence_cuda(a, b, max_key=100)  # bitmap path, promise broken
    assert out.first_rank.item() == 0 and out.a_only.item() == 1 and out.b_only.item() == 1
    exact = topk_divergence_cuda(a, b, max_key=5000)
    assert exact.a_only.item() == 0 and exact.b_only.item() == 0
