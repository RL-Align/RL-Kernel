# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""CPU checks for the NoPE GQA TP attention, including a threaded TP2/4/8 simulation."""

from __future__ import annotations

import threading

import pytest
import torch

from rl_engine.distributed.algorithms.attention_tp import (
    AttentionShape,
    attention_tp,
    shard_attention_weights,
)

_SHAPE = AttentionShape(hidden=12, q_heads=16, kv_heads=2, head_dim=16)
_LEAF = 32  # the strict GEMM's largest leaf


def _tree(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """CPU stand-in for the strict GEMM: midpoint bisection over K, one rounding per node."""

    dtype = a.dtype

    def node(lo: int, hi: int) -> torch.Tensor:
        if hi - lo <= _LEAF:
            acc = torch.zeros(a.shape[0], b.shape[1])
            for k in range(lo, hi):
                acc = acc + a[:, k, None].float() * b[None, k].float()
            return acc.to(dtype)
        mid = lo + (hi - lo) // 2
        return (node(lo, mid).float() + node(mid, hi).float()).to(dtype)

    return node(0, a.shape[1])


class _TreeGemm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, a, b):
        ctx.save_for_backward(a, b)
        return _tree(a, b)

    @staticmethod
    def backward(ctx, grad):
        a, b = ctx.saved_tensors
        return _tree(grad, b.t()), _tree(a.t(), grad)


def _gemm(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return _TreeGemm.apply(a, b)


def _full(shape: AttentionShape, dtype=torch.float32, seed: int = 0) -> dict[str, torch.Tensor]:
    gen = torch.Generator().manual_seed(seed)

    def r(*size: int) -> torch.Tensor:
        return (torch.randn(*size, generator=gen) * 0.4).to(dtype)

    d = shape.head_dim
    return {
        "q_proj": r(shape.hidden, shape.q_heads * d),
        "k_proj": r(shape.hidden, shape.kv_heads * d),
        "v_proj": r(shape.hidden, shape.kv_heads * d),
        "o_proj": r(shape.q_heads * d, shape.hidden),
    }


def _reference(x: torch.Tensor, f: dict[str, torch.Tensor], s: AttentionShape) -> torch.Tensor:
    bsz, sq, _ = x.shape
    d = s.head_dim
    q = (x @ f["q_proj"]).reshape(bsz, sq, s.q_heads, d).transpose(1, 2)
    k = (x @ f["k_proj"]).reshape(bsz, sq, s.kv_heads, d).transpose(1, 2)
    v = (x @ f["v_proj"]).reshape(bsz, sq, s.kv_heads, d).transpose(1, 2)
    out = torch.nn.functional.scaled_dot_product_attention(
        q, k.repeat_interleave(s.group, 1), v.repeat_interleave(s.group, 1), is_causal=True
    )
    return out.transpose(1, 2).reshape(bsz, sq, -1) @ f["o_proj"]


class _SimGroup:
    """In-process ranks on threads; all_reduce is the balanced lower-before-upper rank tree."""

    def __init__(self, world_size: int) -> None:
        self.world_size = world_size
        self.barrier = threading.Barrier(world_size)
        self.slots: list[torch.Tensor | None] = [None] * world_size


class _SimCollective:
    def __init__(self, group: _SimGroup, rank: int) -> None:
        self.group, self.rank, self.world_size = group, rank, group.world_size

    def all_reduce(self, t: torch.Tensor) -> torch.Tensor:
        g = self.group
        g.slots[self.rank] = t.clone()
        g.barrier.wait()
        parts = list(g.slots)
        while len(parts) > 1:
            parts = [parts[i] + parts[i + 1] for i in range(0, len(parts), 2)]
        g.barrier.wait()
        return parts[0]


def _bits_equal(a: torch.Tensor, b: torch.Tensor) -> bool:
    bits = {2: torch.int16, 4: torch.int32}[a.element_size()]
    return a.dtype == b.dtype and torch.equal(a.contiguous().view(bits), b.contiguous().view(bits))


def _train(f, x, dy, tp: int, rank: int, collective, pass_rank: bool = True):
    w = {
        k: v.clone().requires_grad_()
        for k, v in shard_attention_weights(f, _SHAPE, tp, rank).items()
    }
    x = x.clone().requires_grad_()
    if pass_rank:
        out = attention_tp(x, w, _SHAPE, _gemm, collective, rank=rank)
    else:  # the rank comes from collective.rank
        out = attention_tp(x, w, _SHAPE, _gemm, collective)
    out.backward(dy)
    return {"out": out.detach(), "dx": x.grad, **{k: p.grad for k, p in w.items()}}


def _run_tp(f, x, dy, tp: int, pass_rank: bool = True) -> list[dict]:
    group, results, errors = _SimGroup(tp), [None] * tp, []

    def worker(rank: int) -> None:
        try:
            results[rank] = _train(f, x, dy, tp, rank, _SimCollective(group, rank), pass_rank)
        except BaseException as exc:  # surface thread failures in the test
            errors.append(exc)
            group.barrier.abort()

    threads = [threading.Thread(target=worker, args=(r,)) for r in range(tp)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    if errors:
        raise errors[0]
    return results  # type: ignore[return-value]


def test_tp1_matches_a_plain_gqa_reference() -> None:
    f = _full(_SHAPE)
    x = torch.randn(2, 7, _SHAPE.hidden, generator=torch.Generator().manual_seed(1))
    w = shard_attention_weights(f, _SHAPE, 1, 0)
    out = attention_tp(x, w, _SHAPE, _gemm, None)
    torch.testing.assert_close(out, _reference(x, f, _SHAPE), rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("pass_rank", (True, False), ids=("rank_passed", "rank_inferred"))
@pytest.mark.parametrize("dtype", (torch.float32, torch.bfloat16))
@pytest.mark.parametrize("tp", (2, 4, 8))
def test_simulated_tp_reproduces_tp1_bits(tp: int, dtype: torch.dtype, pass_rank: bool) -> None:
    f = _full(_SHAPE, dtype)
    gen = torch.Generator().manual_seed(2)
    x = torch.randn(2, 9, _SHAPE.hidden, generator=gen).to(dtype)
    dy = torch.randn(2, 9, _SHAPE.hidden, generator=gen).to(dtype)
    ref = _train(f, x, dy, 1, 0, None)
    d = _SHAPE.head_dim
    for rank, got in enumerate(_run_tp(f, x, dy, tp, pass_rank)):
        nq, nkv = _SHAPE.q_heads_local(tp), _SHAPE.kv_heads_local(tp)
        first = _SHAPE.first_kv_head(tp, rank)
        q = slice(rank * nq * d, (rank + 1) * nq * d)
        kv = slice(first * 2 * d, (first + nkv) * 2 * d)
        expected = {
            "out": ref["out"],
            "dx": ref["dx"],
            "q_proj": ref["q_proj"][:, q],
            "kv_proj": ref["kv_proj"][:, kv],
            "o_proj": ref["o_proj"][q],
        }
        for name, value in expected.items():
            assert _bits_equal(got[name], value), f"tp={tp} rank={rank} {name}"


def test_kv_copies_send_negative_zero_so_each_head_counts_once() -> None:
    """Without the -0.0 mask, TP4 would add each KV head's dX twice."""

    f = _full(_SHAPE)
    gen = torch.Generator().manual_seed(5)
    x, dy = torch.randn(1, 4, _SHAPE.hidden, generator=gen), torch.randn(
        1, 4, _SHAPE.hidden, generator=gen
    )
    ref = _train(f, x, dy, 1, 0, None)["dx"]
    got = _run_tp(f, x, dy, 4)
    assert [_SHAPE.holds_first_copy(4, r) for r in range(4)] == [True, False, True, False]
    assert all(_bits_equal(g["dx"], ref) for g in got)


def test_prefill_then_decode_with_the_cache_continues_the_sequence() -> None:
    f = _full(_SHAPE)
    w = shard_attention_weights(f, _SHAPE, 1, 0)
    x = torch.randn(2, 8, _SHAPE.hidden, generator=torch.Generator().manual_seed(3))
    whole = attention_tp(x, w, _SHAPE, torch.matmul, None)
    out, cache = attention_tp(x[:, :3], w, _SHAPE, torch.matmul, None, return_cache=True)
    parts = [out]
    for t in range(3, 8):
        out, cache = attention_tp(
            x[:, t : t + 1], w, _SHAPE, torch.matmul, None, kv_cache=cache, return_cache=True
        )
        parts.append(out)
    assert cache.shape == (2, 8, _SHAPE.kv_heads, 2, _SHAPE.head_dim)
    torch.testing.assert_close(torch.cat(parts, 1), whole, rtol=1e-5, atol=1e-5)


def test_bf16_autocast_leaves_the_bits_unchanged() -> None:
    f = _full(_SHAPE, torch.bfloat16)
    w = shard_attention_weights(f, _SHAPE, 1, 0)
    x = torch.randn(1, 5, _SHAPE.hidden, generator=torch.Generator().manual_seed(4)).to(
        torch.bfloat16
    )
    plain = attention_tp(x, w, _SHAPE, _gemm, None)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        cast = attention_tp(x, w, _SHAPE, _gemm, None)
    assert _bits_equal(cast, plain)


def test_empty_sequence_returns_the_cache_unchanged() -> None:
    w = shard_attention_weights(_full(_SHAPE), _SHAPE, 1, 0)
    x = torch.empty(2, 0, _SHAPE.hidden, requires_grad=True)
    cache = torch.randn(2, 3, _SHAPE.kv_heads, 2, _SHAPE.head_dim)
    out, cache2 = attention_tp(x, w, _SHAPE, torch.matmul, None, kv_cache=cache, return_cache=True)
    assert out.shape == x.shape and cache2 is cache
    out.sum().backward()
    assert x.grad is not None


def test_bad_tp_and_wrong_shard_are_rejected() -> None:
    f = _full(_SHAPE)
    with pytest.raises(ValueError, match="must be 1, 2, 4 or 8"):
        shard_attention_weights(f, _SHAPE, 3, 0)
    with pytest.raises(ValueError, match="outside"):
        shard_attention_weights(f, _SHAPE, 2, 2)
    with pytest.raises(ValueError, match="do not split"):
        AttentionShape(hidden=4, q_heads=8, kv_heads=2, head_dim=2).check(1)
    w = shard_attention_weights(f, _SHAPE, 1, 0)
    with pytest.raises(ValueError, match="not a tp=2 shard"):
        attention_tp(
            torch.randn(1, 2, _SHAPE.hidden), w, _SHAPE, torch.matmul, _SimGroupStub(), rank=0
        )


def test_rank_is_inferred_from_the_collective_or_rejected() -> None:
    """Every worker must not silently act as rank 0 when ``rank`` is omitted."""

    f = _full(_SHAPE)
    x = torch.randn(1, 2, _SHAPE.hidden)
    w = shard_attention_weights(f, _SHAPE, 2, 1)
    with pytest.raises(ValueError, match="pass rank="):
        attention_tp(x, w, _SHAPE, torch.matmul, _SimGroupStub())
    with pytest.raises(ValueError, match="does not match collective.rank=1"):
        attention_tp(x, w, _SHAPE, torch.matmul, _RankedStub(1), rank=0)
    with pytest.raises(ValueError, match="outside tp=2"):
        attention_tp(x, w, _SHAPE, torch.matmul, _SimGroupStub(), rank=2)
    with pytest.raises(ValueError, match="outside tp=1"):
        attention_tp(
            x, shard_attention_weights(f, _SHAPE, 1, 0), _SHAPE, torch.matmul, None, rank=1
        )


class _SimGroupStub:
    """A TP2 collective without a ``rank`` attribute."""

    world_size = 2

    def all_reduce(self, t: torch.Tensor) -> torch.Tensor:
        return t


class _RankedStub(_SimGroupStub):
    def __init__(self, rank: int) -> None:
        self.rank = rank
