# SPDX-License-Identifier: Apache-2.0
"""The in-place pooled-state short convolution equals the packed kernel with a gathered state."""

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA and Triton")

K, C, HEADS = 4, 256, 2


def _case(lengths, keep, seed):
    from rl_engine.models.inkling2 import short_conv_triton as sc

    g = torch.Generator(device="cuda").manual_seed(seed)
    n, t = len(lengths), sum(lengths)
    x = torch.randn(t, C, device="cuda", generator=g).bfloat16()
    cu = torch.tensor([0, *torch.tensor(lengths).cumsum(0).tolist()], device="cuda")
    # a continuing request resumes at position 5; a new one starts at 0
    pos = torch.cat(
        [
            torch.arange(L, device="cuda") + (5 if k else 0)
            for L, k in zip(lengths, keep, strict=True)
        ]
    )
    slots = 11
    pool = torch.randn(slots, K - 1, C, device="cuda", generator=g).bfloat16()
    pool[3, 0, 0], pool[7, 1, 5] = float("nan"), float("inf")  # stale slots must not leak
    rows = torch.tensor([7, 3, 9, 0, 5][:n], device="cuda", dtype=torch.int64)
    keep_t = torch.tensor(keep, device="cuda", dtype=torch.int32)
    return sc, x, cu, pos, pool, rows, keep_t, g


def _dense_state(pool, rows, keep_t):
    state = pool[rows].clone()
    state[keep_t == 0] = 0
    return state


@pytest.mark.parametrize("lengths", [[1, 1, 1], [5, 2, 1, 8, 3], [2, 1], [3]])
@pytest.mark.parametrize("dynamic", [False, True])
def test_indexed_conv_is_bitwise_the_gathered_kernel(lengths, dynamic):
    keep = ([1, 0, 1, 1, 0][: len(lengths)]) if len(lengths) > 1 else [1]
    sc, x, cu, pos, pool, rows, keep_t, g = _case(lengths, keep, seed=len(lengths))
    state = _dense_state(pool, rows, keep_t)
    if dynamic:
        sw = torch.randn(K, C, device="cuda", generator=g)
        coef = torch.randn(x.shape[0], HEADS * K, device="cuda", generator=g).bfloat16()
        want, want_next = sc.inkling_dynamic_conv_with_coefficients(
            x, pos, sw, coef, heads=HEADS, cu_seqlens=cu, state=state
        )
        ref = (pool, rows, keep_t)
        base = pool.clone()
        got = sc.inkling_dynamic_conv_with_coefficients_indexed(
            x, pos, sw, coef, heads=HEADS, cu_seqlens=cu, state_ref=ref
        )
    else:
        w = torch.randn(C, 1, K, device="cuda", generator=g).bfloat16()
        want, want_next = sc.inkling_short_conv(x, pos, w, cu_seqlens=cu, state=state)
        base = pool.clone()
        got = sc.inkling_short_conv_indexed(
            x, pos, w, cu_seqlens=cu, state_ref=(pool, rows, keep_t)
        )
    assert torch.equal(got, want)
    assert torch.equal(pool[rows].nan_to_num(), want_next.nan_to_num())
    other = [s for s in range(pool.shape[0]) if s not in rows.tolist()]
    assert torch.equal(pool[other].nan_to_num(), base[other].nan_to_num())  # nothing else moved


def test_indexed_conv_without_a_keep_mask():
    sc, x, cu, pos, pool, rows, _, g = _case([1, 1, 1], [1, 1, 1], seed=9)
    pool.nan_to_num_()  # no mask here: the stale NaN/inf slots would be read as state
    w = torch.randn(C, 1, K, device="cuda", generator=g).bfloat16()
    want, want_next = sc.inkling_short_conv(x, pos, w, cu_seqlens=cu, state=pool[rows].clone())
    got = sc.inkling_short_conv_indexed(x, pos, w, cu_seqlens=cu, state_ref=(pool, rows, None))
    assert torch.equal(got, want) and torch.equal(pool[rows].nan_to_num(), want_next.nan_to_num())


@pytest.mark.parametrize("lengths", [[1, 1, 1], [5, 2, 1, 8, 3]])
@pytest.mark.parametrize("dynamic", [False, True])
def test_pair_launch_is_bitwise_two_single_launches(lengths, dynamic):
    keep = [1, 0, 1, 1, 0][: len(lengths)] if len(lengths) > 1 else [1]
    sc, x, cu, pos, pool, rows, keep_t, g = _case(lengths, keep, seed=3)
    x1 = torch.randn(x.shape, device="cuda", generator=g).bfloat16()
    pool1 = torch.randn(pool.shape, device="cuda", generator=g).bfloat16()
    pool1[1, 2, 3] = float("inf")
    singles = [(pool.clone(), pool1.clone()), (pool.clone(), pool1.clone())]
    refs = (
        (singles[0][0], rows, keep_t),
        (singles[0][1], rows, keep_t),
    )
    pair = ((singles[1][0], rows, keep_t), (singles[1][1], rows, keep_t))
    if dynamic:
        sws = tuple(torch.randn(K, C, device="cuda", generator=g) for _ in range(2))
        coefs = tuple(
            torch.randn(x.shape[0], HEADS * K, device="cuda", generator=g).bfloat16()
            for _ in range(2)
        )
        want = [
            sc.inkling_dynamic_conv_with_coefficients_indexed(
                xx, pos, sw, cf, heads=HEADS, cu_seqlens=cu, state_ref=r
            )
            for xx, sw, cf, r in zip((x, x1), sws, coefs, refs, strict=True)
        ]
        got = sc.inkling_dynamic_conv_with_coefficients_indexed_pair(
            (x, x1), pos, sws, coefs, heads=HEADS, cu_seqlens=cu, state_refs=pair
        )
    else:
        ws = tuple(torch.randn(C, 1, K, device="cuda", generator=g).bfloat16() for _ in range(2))
        want = [
            sc.inkling_short_conv_indexed(xx, pos, w, cu_seqlens=cu, state_ref=r)
            for xx, w, r in zip((x, x1), ws, refs, strict=True)
        ]
        got = sc.inkling_short_conv_indexed_pair((x, x1), pos, ws, cu_seqlens=cu, state_refs=pair)
    for a, b in zip(got, want, strict=True):
        assert torch.equal(a, b)
    for a, b in zip(pair, refs, strict=True):
        assert torch.equal(a[0].nan_to_num(), b[0].nan_to_num())
