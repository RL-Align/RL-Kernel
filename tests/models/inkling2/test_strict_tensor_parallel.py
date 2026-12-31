# SPDX-License-Identifier: Apache-2.0
"""INK-36 / INK-40: the tensor-parallel strict model gives the bits of one GPU.

CPU (gloo, 2 and 4 processes): the two exchanges, the split of the weights, and the sharded
expert paths against the whole ones. GPU (NCCL, one process per GPU, 2 and 4): the whole
model in every mode, eager and in a replayed CUDA graph.
"""

import dataclasses
import os
import socket
import traceback
from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from rl_engine.models.inkling2.strict import StrictInkling2Config, TensorParallel
from rl_engine.models.inkling2.strict import moe as strict_moe
from rl_engine.models.inkling2.strict import random_weights, shard_config, shard_weights
from rl_engine.models.inkling2.strict.parallel import check_shard


def _tiny() -> StrictInkling2Config:
    # as in test_strict_model.py, with the released 3 query heads per KV head and 4 KV heads
    return StrictInkling2Config(
        hidden=256,
        vocab_size=512,
        valid_vocab=500,
        n_heads=12,
        n_kv_heads=4,
        head_dim=128,
        d_rel=16,
        rel_extent=1024,
        sliding_window=40,
        num_experts=16,
        moe_hidden=128,
        gate_rank=64,
    )


def _bits(x: torch.Tensor) -> torch.Tensor:
    return x.contiguous().view(torch.int32 if x.dtype == torch.float32 else torch.int16)


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _entry(rank, size, port, backend, body, args, queue):
    try:
        if backend == "nccl":
            torch.cuda.set_device(rank)
        dist.init_process_group(
            backend,
            init_method=f"tcp://127.0.0.1:{port}",
            rank=rank,
            world_size=size,
            timeout=timedelta(minutes=10),
        )
        body(TensorParallel.from_group(dist.group.WORLD), *args)
        queue.put((rank, None))
        dist.destroy_process_group()
    except BaseException:  # reported by the parent
        queue.put((rank, traceback.format_exc()))
        raise


def _run(size: int, backend: str, body, *args, timeout: int = 180) -> None:
    ctx = mp.get_context("spawn")
    queue, port = ctx.Queue(), _free_port()
    procs = [
        ctx.Process(target=_entry, args=(r, size, port, backend, body, args, queue), daemon=True)
        for r in range(size)
    ]
    for p in procs:
        p.start()
    try:
        for _ in range(size):
            rank, error = queue.get(timeout=timeout)
            assert error is None, f"rank {rank}:\n{error}"
        for p in procs:
            p.join(timeout=60)
            assert p.exitcode == 0
    finally:
        for p in procs:
            if p.is_alive():
                p.terminate()


# ------------------------------------------------------------------------------- CPU
def test_split_covers_the_weights_once():
    cfg = _tiny()
    whole = random_weights(cfg, device="cpu", seed=1)
    for size in (2, 4):
        assert shard_config(cfg, size).n_heads * size == cfg.n_heads
        shards = [shard_weights(whole, r, size) for r in range(size)]
        for shard in shards:
            check_shard(shard, size)
        for i, layer in enumerate(whole.layers):
            for f in dataclasses.fields(layer):
                value = getattr(layer, f.name)
                if not isinstance(value, torch.Tensor):
                    continue
                parts = [getattr(s.layers[i], f.name) for s in shards]
                if parts[0].shape == value.shape:
                    assert all(p is value for p in parts), f.name
                    continue
                dim = [a != b for a, b in zip(parts[0].shape, value.shape, strict=True)].index(True)
                assert torch.equal(torch.cat(parts, dim), value), f.name
    with pytest.raises(ValueError, match="KV heads do not split over 3"):
        shard_config(dataclasses.replace(cfg, n_heads=24, n_kv_heads=8), 3)
    with pytest.raises(ValueError, match="not the weights of one of 2"):
        check_shard(whole, 2)  # whole tensors are never taken for a shard
    half = shard_weights(whole, 0, 2)
    half.unembed = half.unembed[:256]
    with pytest.raises(ValueError, match="unembed"):
        check_shard(half, 2)


def _exchanges(tp: TensorParallel) -> None:
    generator = torch.Generator().manual_seed(0)
    # any bit pattern: NaN payloads, -0.0 and subnormals must survive
    raw = torch.randint(-(2**15), 2**15, (37, tp.size * 6), generator=generator).to(torch.int16)
    heads = raw.view(torch.bfloat16).chunk(tp.size, dim=1)[tp.rank]
    assert torch.equal(tp.gather_heads(heads).view(torch.int16), raw)
    owner = torch.randint(0, tp.size, (37, 1), generator=generator)
    mine = torch.where(owner == tp.rank, raw, torch.zeros_like(raw)).view(torch.bfloat16)
    assert torch.equal(tp.union_rows(mine).view(torch.int16), raw)
    tp.check_same(raw, "raw")
    tp.check_same(raw[:1, 1], "one value of a table")  # one sampled logprob: stride > 1
    try:
        tp.check_same(torch.tensor([0.0 if tp.rank else -0.0]), "a sign")
    except RuntimeError as error:
        assert "disagree on a sign" in str(error)
    else:
        raise AssertionError("different bits were not noticed")


@pytest.mark.parametrize("size", [2, 4])
def test_exchanges_keep_every_bit(size):
    _run(size, "gloo", _exchanges)


def _row_expert(rows, w13, w2, *, gate_cap, up_cap):
    """A CPU stand-in for ``expert_rows``: one row at a time, so rows are independent."""
    out = [
        w2.float() @ torch.tanh(w13[0::2].float() @ r * (w13[1::2].float() @ r))
        for r in rows.float()
    ]
    return torch.stack([y.bfloat16() for y in out]) if out else rows.new_zeros((0, w2.shape[0]))


def _planned_mlp(hidden, ids, w13, w2, *, w13_layout, gate_cap, up_cap, plan):
    """A CPU stand-in for ``routed_expert_mlp``; rows past the last expert stay garbage."""
    x = hidden.index_select(0, plan.row_token.long())
    out = torch.full_like(x, float("nan"))
    bounds = plan.expert_offsets.tolist()
    for e, (a, b) in enumerate(zip(bounds[:-1], bounds[1:], strict=True)):
        out[a:b] = _row_expert(x[a:b], w13[e], w2[e], gate_cap=gate_cap, up_cap=up_cap)
    return out, plan


def _sharded_experts(tp: TensorParallel, backend: str) -> None:
    strict_moe.expert_rows = _row_expert
    if backend == "triton_moe":
        from rl_engine.models.inkling2 import moe_triton  # imports Triton

        moe_triton.routed_expert_mlp = _planned_mlp
        moe_triton._offsets_schedule = lambda offsets, rows: None  # a Triton launch, not used here
    g = torch.Generator().manual_seed(5)
    n, d, f, e, k = 29, 16, 8, 16, 8
    x = torch.randn(n, d, generator=g).bfloat16()
    scores = torch.rand(n, e, generator=g)
    scores[:, 3::4] = -1.0  # experts nobody asks for
    w13 = torch.randn(e, 2 * f, d, generator=g).bfloat16()
    w2 = torch.randn(e, d, f, generator=g).bfloat16()
    first = tp.rank * (e // tp.size)
    mine = slice(first, first + e // tp.size)
    weights = torch.rand(n, k, generator=g)
    everyone = scores.topk(k, dim=-1).indices
    low_half = torch.stack([torch.randperm(8, generator=g) for _ in range(n)])  # idle ranks
    caps = {"gate_cap": 4.0, "up_cap": 25.0}
    for ids in (everyone, low_half):
        rows = [
            _row_expert(x[t : t + 1], w13[i], w2[i], **caps)[0]
            for t in range(n)
            for i in ids[t].tolist()
        ]
        want = strict_moe.slot_order_merge(torch.stack(rows).view(n, k, d), weights)
        got = getattr(strict_moe, backend)(
            x, ids, weights, w13[mine], w2[mine], **caps, parallel=tp
        )
        assert torch.equal(_bits(got), _bits(want))


@pytest.mark.parametrize("backend", ["reference_moe", "triton_moe"])
@pytest.mark.parametrize("size", [2, 4])
def test_sharded_experts_equal_the_whole_set(size, backend):
    if backend == "triton_moe":
        pytest.importorskip("triton")  # here, not in the workers: a skip there is a failure
    _run(size, "gloo", _sharded_experts, backend)


# ------------------------------------------------------------------------------- GPU
def _doc(seed: int, length: int) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    return torch.randint(0, 500, (length,), generator=gen).cuda()


def _targets(doc: torch.Tensor) -> torch.Tensor:
    return torch.cat((doc[1:], doc.new_full((1,), -100)))


@torch.no_grad()
def _model_modes(tp: TensorParallel, arith: str) -> None:
    from rl_engine.models.inkling2.strict import StrictInkling2Model, StrictKVPool

    os.environ["RL_KERNEL_INKLING2_ARITH"] = arith
    whole = StrictInkling2Model(random_weights(_tiny(), device="cuda", seed=3))
    model = StrictInkling2Model(shard_weights(whole.weights, tp.rank, tp.size), parallel=tp)
    model.pack_query_projections()
    docs = [_doc(20 + i, n) for i, n in enumerate((130, 41, 77))]
    tokens, targets = torch.cat(docs), torch.cat([_targets(d) for d in docs])
    positions = torch.cat([torch.arange(len(d), device="cuda") for d in docs])
    want = whole.forward_full(tokens, positions, targets=targets)
    got = model.forward_full(tokens, positions, targets=targets)
    assert got.evidence["fallback_free"] and got.evidence["logical_visits"] == 48
    assert got.evidence["topology"]["groups"]["tp"]["size"] == tp.size
    assert torch.equal(got.routes, want.routes)
    assert torch.equal(_bits(got.hidden), _bits(want.hidden))
    assert torch.equal(_bits(got.logprob), _bits(want.logprob))

    # prefill in chunks, then decode, from this rank's KV heads
    doc, start = docs[0], 0
    pool = StrictKVPool(model.cache_config, num_pages=4, page_size=128)
    state = model.new_sequence(pool)
    rows = []
    for size in (60, 9, 40, *[1] * 21):
        part = slice(start, start + size)
        rows.append(
            model.prefill_chunk([state], [doc[part]], targets=[_targets(doc)[part]]).logprob
        )
        start += size
    assert start == len(doc)
    assert torch.equal(_bits(torch.cat(rows)), _bits(want.logprob[: len(doc)]))
    try:
        with torch.enable_grad():
            model.forward_full(tokens, positions)
    except RuntimeError as error:
        assert "no backward" in str(error)
    else:
        raise AssertionError("a tensor-parallel forward must refuse autograd")
    if arith != "v1":
        _graph_replay(tp, model, docs, list(want.logprob.split([len(d) for d in docs])))


def _graph_replay(tp, model, docs, full) -> None:
    """Decode of three requests in one captured CUDA graph, collectives included."""
    from tests.models.inkling2.test_strict_model import _StaticCache

    model.side_stream = torch.cuda.Stream()
    prompts, steps = [40, 20, 61], 8
    caches = [_StaticCache(model.cache_config, 3, 2) for _ in range(2)]
    for cache in caches:
        segments, rows = [], []
        for d, p in zip(docs, prompts, strict=True):
            segments.append((len(rows), len(rows) + p, 0))
            rows.extend(d[:p].tolist())
        cache.segments = segments
        model.forward_cached(torch.tensor(rows, device="cuda"), None, cache)

    def inputs(i):
        return (
            torch.stack([d[p + i] for d, p in zip(docs, prompts, strict=True)]),
            torch.tensor([p + i for p in prompts], device="cuda"),
            torch.stack([_targets(d)[p + i] for d, p in zip(docs, prompts, strict=True)]),
        )

    tok, pos, tgt = (t.clone() for t in inputs(0))
    warm = model.forward_cached(tok, pos, caches[1], targets=tgt, decode=True).logprob
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = model.forward_cached(tok, pos, caches[0], targets=tgt, decode=True)
    for i in range(steps):
        for held, new in zip((tok, pos, tgt), inputs(i), strict=True):
            held.copy_(new)
        graph.replay()
        got = out.logprob.clone()
        if i == 0:
            assert torch.equal(_bits(got), _bits(warm))
        want = torch.stack([f[p + i] for f, p in zip(full, prompts, strict=True)])
        assert torch.equal(_bits(got), _bits(want)), i
        tp.check_same(got, "a replayed logprob")


@pytest.mark.parametrize("arith", ["v1", "v2", "v3"])
@pytest.mark.parametrize("size", [2, 4])
def test_model_equals_one_gpu(size, arith):
    if torch.cuda.device_count() < size:
        pytest.skip(f"needs {size} GPUs")
    pytest.importorskip("triton")
    _run(size, "nccl", _model_modes, arith, timeout=900)
