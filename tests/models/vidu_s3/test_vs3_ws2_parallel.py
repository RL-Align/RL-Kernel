# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""RFC #1015 rows 34-36 on CPU: exact data movement, tree order, TP/EP plumbing.

Bitwise TP1/2/4/8 and EP invariance of the strict block is a GPU claim (Triton
GEMM/attention/RMSNorm); it is gated by ``benchmarks/distributed/vidu_s3_ws2_matrix.py`` on
the cluster. Here the eager CPU fallbacks stand in for those kernels, so the
block-level checks compare with a tolerance while every collective is checked
for exact bytes.
"""

from __future__ import annotations

import os
import socket
from dataclasses import replace
from typing import cast

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from rl_engine.models.vidu_s3 import parallel as par
from rl_engine.models.vidu_s3 import tp_block
from rl_engine.models.vidu_s3.config import preset
from rl_engine.reference.vidu_s3 import ops
from rl_engine.reference.vidu_s3.block import (
    avatar_positions,
    modulation_tables,
    pro_avatar_block,
    random_block_weights,
)

# ----------------------------------------------------------------------------- single process


def test_sequence_counts_lower_ranks_take_remainder():
    assert par.sequence_counts(10, 4) == [3, 3, 2, 2]
    assert par.sequence_counts(3, 8) == [1, 1, 1, 0, 0, 0, 0, 0]
    assert par.sequence_offsets([3, 3, 2, 2]) == [0, 3, 6, 8]


def test_tree_sum_is_the_balanced_tree():
    big, one, zero = torch.tensor([2.0**24]), torch.tensor([1.0]), torch.tensor([0.0])
    parts = [big, one, one, -big, zero, zero, zero, zero]
    # (big+1) rounds to big, (1-big) is exact: the tree gives 1, left-to-right gives 0
    assert par.tree_sum(parts).item() == 1.0
    seq = parts[0]
    for p in parts[1:]:
        seq = seq + p
    assert seq.item() == 0.0
    with pytest.raises(ValueError):
        par.tree_sum(parts[:3])


def _group(size: int, rank: int) -> par.TPGroup:
    fake = None if size == 1 else cast(dist.ProcessGroup, object())
    return par.TPGroup(size, rank, fake)


def test_local_units_compose_to_the_eight_leaf_tree():
    torch.manual_seed(0)
    units = [torch.randn(5, 7) * (10.0**i) for i in range(par.UNITS)]
    full = par.tree_sum(units)
    for size in par.SUPPORTED_TP:
        subtrees = [
            par.tree_sum([units[u] for u in _group(size, r).local_units]) for r in range(size)
        ]
        assert torch.equal(par.tree_sum(subtrees), full)


def test_tp_group_fails_closed():
    with pytest.raises(ValueError):
        par.TPGroup(3, 0)
    with pytest.raises(ValueError):
        par.TPGroup(2, 0)  # no group
    with pytest.raises(ValueError):
        par.unit_partial(torch.zeros(2, 12), torch.zeros(12, 3), par.SINGLE, 12)


def test_select_routes_breaks_ties_by_expert_id():
    logits = torch.zeros(2, 6)
    bias = torch.tensor([0.0, 0.0, 1.0, 0.0, 1.0, 0.0])
    r = tp_block.select_routes(logits, bias, 3)
    assert r.indices.tolist() == [[2, 4, 0], [2, 4, 0]]
    assert torch.allclose(r.weights.sum(-1), torch.ones(2))


def test_select_routes_matches_the_golden_router_bitwise():
    """Same indices and weight bytes as ``ops.route_from_logits``: stable sort, slot_sum."""
    g = torch.Generator().manual_seed(0)
    logits = torch.randn(512, 256, generator=g) * 3
    bias = torch.randn(256, generator=g) * 0.1
    logits[:4, :16] = 0.25  # exact ties inside the top 8
    for top_k in (8, 6):
        r = tp_block.select_routes(logits, bias, top_k)
        ref = ops.route_from_logits(logits, bias, top_k)
        assert torch.equal(r.indices, ref.indices)
        assert torch.equal(r.weights, ref.weights)
    # released lanes pair s1 with s5, so the two half-ulp terms add up before meeting 1.0;
    # a left-to-right fold rounds each of them away
    s = torch.tensor([[1.0, 2.0**-24, 0.0, 0.0, 0.0, 2.0**-24, 0.0, 0.0]])
    assert ops.slot_sum(s).item() == 1.0 + 2.0**-23


def test_strict_tp1_block_tracks_the_golden_block_with_references():
    cfg, layer = _small_cfg(), 1
    w, tables, pos, streams, hist, sizes = _inputs(cfg, layer)
    video, audio, caption, refs = streams
    strict = tp_block.pro_avatar_block_tp(
        cfg,
        tp_block.shard_block_weights(cfg, w, layer, par.SINGLE),
        layer,
        tables,
        video,
        audio,
        caption,
        1,
        pos,
        hist,
        sizes,
        par.SINGLE,
        refs=refs,
    )
    gold = pro_avatar_block(cfg, w, layer, tables, video, audio, refs, caption, 1, pos, hist)
    assert strict.refs is not None and strict.reference_kv is not None
    assert strict.ref_routing is not None
    assert gold.reference_kv is not None and gold.caption is not None and strict.routing is not None
    # a near-tie can flip a token's expert set (strict router GEMM differs from
    # cuBLAS/eager by an ulp); such tokens legitimately differ, all others match
    flipped = (
        strict.routing.indices.sort(-1).values != gold.routing["video"].indices.sort(-1).values
    ).any(-1)
    assert flipped.float().mean() < 0.1
    for name, a, b in (
        ("video", strict.video[~flipped], gold.video[~flipped]),
        ("audio", strict.audio, gold.audio),
        ("caption", strict.caption, gold.caption),
        ("refs", strict.refs, gold.refs),
        ("ref_k", strict.reference_kv[0], gold.reference_kv[0]),
        ("ref_v", strict.reference_kv[1], gold.reference_kv[1]),
    ):
        assert a is not None
        close = ((a.float() - b.float()).abs() <= 0.05 + 0.05 * b.float().abs()).float().mean()
        assert close == 1.0, (name, float(close))
    same = (
        strict.ref_routing.indices.sort(-1).values == gold.routing["refs"].indices.sort(-1).values
    )
    assert same.all(-1).float().mean() > 0.9


# ----------------------------------------------------------------------------- multi process (gloo)


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _small_cfg():
    return replace(
        preset("avatar-pro"),
        hidden_size=1024,
        num_attention_heads=8,
        num_layers=4,
        ffn_hidden_size=512,
        condition_ffn_hidden_size=256,
        num_experts=16,
        expert_hidden_size=64,
        top_k=4,
    )


REF_GRIDS = ((1, 2, 3), (1, 2, 2))


def _inputs(cfg, layer, seed=7):
    g = torch.Generator().manual_seed(seed)
    w = random_block_weights(cfg, layer, seed=seed)
    emb = tuple(torch.randn(1, cfg.hidden_size, generator=g).to(torch.bfloat16) for _ in range(4))
    tables = modulation_tables(cfg, w, emb, last=False)
    grid, frames, audio_tokens, past_frames, past_audio = (3, 5), 3, 25, 2, 13
    pos = avatar_positions(
        cfg,
        frames=frames,
        grid=grid,
        past_frames=past_frames,
        past_audio=past_audio,
        audio_tokens=audio_tokens,
        reference_grids=REF_GRIDS,
    )
    hd, h, d = cfg.hidden_size, cfg.num_attention_heads, cfg.head_dim
    tv, tc = frames * grid[0] * grid[1], 11

    def rnd(*shape):
        return torch.randn(*shape, generator=g).to(torch.bfloat16)

    tr = sum(f * a * b for f, a, b in REF_GRIDS)
    streams = (rnd(tv, hd), rnd(audio_tokens, hd), rnd(tc, hd), rnd(tr, hd))
    hist = [
        (
            rnd(past_frames * grid[0] * grid[1], h, d),
            rnd(past_frames * grid[0] * grid[1], h, d),
            rnd(past_audio, h, d),
            rnd(past_audio, h, d),
        )
    ]
    return w, tables, pos, streams, hist, tp_block.StreamSizes(tv, audio_tokens, tc, tr)


def _worker(rank: int, world: int, port: int, failures) -> None:
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    dist.init_process_group("gloo", rank=rank, world_size=world)
    try:
        torch.manual_seed(1234)  # same full tensors on every rank
        tp = par.TPGroup(world, rank, dist.group.WORLD)
        x = torch.randn(13, 4, 3)

        # gather is an exact byte copy of the token slices
        assert torch.equal(par.gather_sequence(par.split_sequence(x, tp), 13, tp), x)

        # heads_to_sequence / sequence_to_heads round trip
        heads = x[:, par.head_slice(4, tp)]
        seq = par.heads_to_sequence(heads.contiguous(), tp)
        assert torch.equal(seq, par.split_sequence(x, tp))
        assert torch.equal(par.sequence_to_heads(seq, 13, tp), heads)

        # reduce-scatter / all-reduce over rank subtrees = the 8-unit tree
        units = [torch.randn(13, 6) * (3.0**u) for u in range(par.UNITS)]
        full = par.tree_sum(units)
        mine = par.tree_sum([units[u] for u in tp.local_units])
        assert torch.equal(par.reduce_scatter_sequence(mine, tp), par.split_sequence(full, tp))
        assert torch.equal(par.all_reduce_tree(mine, tp), full)

        # row-parallel GEMM partial: local units compose to the TP1 result
        a, b = torch.randn(13, 64).to(torch.bfloat16), torch.randn(64, 9).to(torch.bfloat16)
        ks = slice(tp.rank * 64 // world, (tp.rank + 1) * 64 // world)
        got = par.row_linear_scatter(a[:, ks], b[ks], tp, 64)
        ref_y = par.row_linear_scatter(a, b, par.SINGLE, 64)
        assert torch.equal(got, par.split_sequence(ref_y, tp))

        # block: TP=world vs TP1 (eager CPU fallbacks -> tolerance), MoE layer
        cfg, layer = _small_cfg(), 1
        w, tables, pos, streams, hist, sizes = _inputs(cfg, layer)
        video, audio, caption, refs = streams
        ref_w = tp_block.shard_block_weights(cfg, w, layer, par.SINGLE)
        ref = tp_block.pro_avatar_block_tp(
            cfg,
            ref_w,
            layer,
            tables,
            video,
            audio,
            caption,
            1,
            pos,
            hist,
            sizes,
            par.SINGLE,
            refs=refs,
        )
        sw = tp_block.shard_block_weights(cfg, w, layer, tp)
        hs = par.head_slice(cfg.num_attention_heads, tp)
        out = tp_block.pro_avatar_block_tp(
            cfg,
            sw,
            layer,
            tables,
            par.split_sequence(video, tp),
            par.split_sequence(audio, tp),
            par.split_sequence(caption, tp),
            1,
            pos,
            [tuple(t[:, hs] for t in hist[0])],
            sizes,
            tp,
            refs=par.split_sequence(refs, tp),
        )
        assert ref.caption is not None and ref.refs is not None and ref.reference_kv is not None
        assert out.reference_kv is not None and out.ref_routing is not None
        assert ref.ref_routing is not None
        for name, got_t, ref_t in (
            ("video", out.video, par.split_sequence(ref.video, tp)),
            ("audio", out.audio, par.split_sequence(ref.audio, tp)),
            ("caption", out.caption, par.split_sequence(ref.caption, tp)),
            ("raw_k", out.current[0], ref.current[0][:, hs]),
            ("refs", out.refs, par.split_sequence(ref.refs, tp)),
            ("ref_k", out.reference_kv[0], ref.reference_kv[0][:, hs]),
            ("ref_v", out.reference_kv[1], ref.reference_kv[1][:, hs]),
        ):
            torch.testing.assert_close(got_t, ref_t, atol=2e-2, rtol=2e-2, msg=name)
        assert out.routing is not None and ref.routing is not None
        # routing indices: the logits tree is exact on CPU too (fp64 per-unit GEMMs)
        assert (out.routing.indices == ref.routing.indices).float().mean() > 0.99
        assert (out.ref_routing.indices == ref.ref_routing.indices).float().mean() > 0.99

        # cached reference K/V (local heads) gives the same video as computing it
        cached = tp_block.pro_avatar_block_tp(
            cfg,
            sw,
            layer,
            tables,
            par.split_sequence(video, tp),
            par.split_sequence(audio, tp),
            par.split_sequence(caption, tp),
            1,
            pos,
            [tuple(t[:, hs] for t in hist[0])],
            sizes,
            tp,
            reference_kv=out.reference_kv,
        )
        assert torch.equal(cached.video, out.video) and cached.refs is None

        # EP over the same group: moe_ep on local tokens vs moe_tp on TP1
        ep = tp_block.EPGroup(world, rank, dist.group.WORLD)
        ew = tp_block.shard_block_weights(cfg, w, layer, par.SINGLE, ep)
        xin = torch.randn(sizes.video, cfg.hidden_size).to(torch.bfloat16)
        ref_moe, ref_r = tp_block.moe_tp(cfg, ref_w, xin, sizes.video, par.SINGLE)
        got_moe, got_r = tp_block.moe_ep(cfg, ew, par.split_sequence(xin, tp), ep)
        assert torch.equal(got_r.indices, par.split_sequence(ref_r.indices, tp))
        torch.testing.assert_close(got_moe, par.split_sequence(ref_moe, tp), atol=1e-2, rtol=1e-2)
    except Exception as exc:  # pragma: no cover - reported by the parent
        failures.put(f"rank {rank}: {type(exc).__name__}: {exc}")
        raise
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("world", [2, 4])
def test_collectives_and_block_over_gloo(world):
    ctx = mp.get_context("spawn")
    failures = ctx.SimpleQueue()
    try:
        mp.spawn(_worker, args=(world, _free_port(), failures), nprocs=world, join=True)
    except Exception:
        msgs = []
        while not failures.empty():
            msgs.append(failures.get())
        raise AssertionError("\n".join(msgs) or "worker failed")


def test_a_skipped_golden_comparison_is_not_reported_as_a_pass():
    from benchmarks.distributed.vidu_s3_ws2_matrix import skipped_cell, summarize_cells

    equal = {"cell": "golden", "layer": 0, "reported_only": True, "rows": [{"equal": True}]}
    oom = skipped_cell("golden", 0, RuntimeError("Tried to allocate 2.00 GiB"))
    both = summarize_cells([equal, equal])["golden/L0"]
    assert both["pass"] and (both["equal_ranks"], both["skipped_ranks"]) == (2, 0)
    for cells, equal_ranks in (([equal, oom], 1), ([oom, oom], 0)):
        s = summarize_cells(cells)["golden/L0"]
        assert not s["pass"]
        assert (s["ranks"], s["equal_ranks"]) == (2, equal_ranks)
        assert s["skipped_ranks"] == 2 - equal_ranks


def test_gather_heads_takes_a_strided_input(monkeypatch):
    def all_gather(bufs, x, group=None):
        for r, b in enumerate(bufs):
            assert b.is_contiguous() and x.is_contiguous()
            b.copy_(x + r)

    monkeypatch.setattr(par.dist, "all_gather", all_gather)
    x = torch.arange(24.0).view(2, 3, 4).transpose(0, 1)  # [T=3, H/tp=2, 4], permuted strides
    out = par.gather_heads(x, _group(2, 0))
    assert torch.equal(out, torch.cat([x, x + 1], dim=1))
