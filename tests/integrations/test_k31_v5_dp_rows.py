# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Decode graphs under attention DP: a rank completes only the rows its own DP group keeps.

Real process groups (gloo on the CPU, NCCL with one rank per GPU). The reductions are compared with
the fixed tree over all ranks, and the two seams that use them (routed experts, shared experts) with
the paths that complete every row everywhere. Rows of other DP groups must come back as NaN.
"""

from __future__ import annotations

import datetime
import os
import socket
import sys
import types

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from rl_engine.integrations.common import kimi_k31_strict_math as sm

from . import test_k31_v4_moe_grouped as moe

SEED = 5


def _same(a: torch.Tensor, b: torch.Tensor) -> bool:
    return torch.equal(a.contiguous().view(torch.int16), b.contiguous().view(torch.int16))


def _coord(ranks: list[int], rank: int, group=None):
    return types.SimpleNamespace(
        ranks=ranks, world_size=len(ranks), rank_in_group=ranks.index(rank), device_group=group
    )


def _coords(rank: int, world: int, size: int):
    """SGLang's coordinators of the TP group and of this rank's attention-TP group."""
    first = rank // size * size
    ranks = list(range(first, first + size))
    attn = dist.new_group(ranks, use_local_synchronization=True) if size > 1 else None

    return _coord(list(range(world)), rank, dist.group.WORLD), _coord(ranks, rank, attn)


def _seams(rank: int, world: int, size: int, device: str):
    """``full_seams`` with this layout. On the CPU the kernels are the ones of the seam tests."""
    tp, attn = _coords(rank, world, size)
    for name in ("sglang", "sglang.srt", "sglang.srt.distributed"):
        sys.modules[name] = types.ModuleType(name)
    sys.modules["sglang.srt.distributed"].get_tp_group = lambda: tp  # type: ignore[attr-defined]
    from rl_engine.integrations.engines.rollout.sglang.kimi_k31_strict import full_seams as fs

    sm.gemm_impl = lambda: "quack"  # type: ignore[assignment]
    if device == "cpu":
        from .test_k31_v4_lora_seams import _situ
        from .test_k31_v5_quack import fake_quack

        sm._quack_gemm, sm.situ = fake_quack, _situ  # type: ignore[assignment]
        # gloo has no BF16 all-gather, which the full path uses for small tensors
        sm.TP_EXCHANGE_MIN_WORLD, sm.TP_EXCHANGE_MIN_BYTES = 2, 1
    fs._on, fs._bump = (lambda seam: True), (lambda seam: None)  # type: ignore[assignment]
    fs.GRAPH.dp_rows = fs._dp_rows(tp, attn)
    assert fs.GRAPH.dp_rows is not None
    return fs, tp, fs.GRAPH.dp_rows


def _check_rows(got: torch.Tensor, want: torch.Tensor, rows: sm.DPRows) -> None:
    n = got.shape[0] // rows.groups
    mine = torch.zeros(got.shape[0], dtype=torch.bool)
    mine[rows.group * n : (rows.group + 1) * n] = True
    mine = mine.to(got.device)
    assert _same(got[mine], want[mine]) and want[mine].abs().sum() > 0
    assert torch.isnan(got[~mine]).all()


def _reductions(rank: int, world: int, size: int, device: str) -> None:
    _, _, rows = _seams(rank, world, size, device)
    g = torch.Generator().manual_seed(SEED)
    t, k, c = 3 * world, 4, 24
    mag = torch.exp2(torch.randint(-12, 13, (world, t, c), generator=g).float())
    parts = (torch.randn(world, t, c, generator=g) * mag).to(torch.bfloat16)
    parts[..., ::7] = -0.0
    want = sm.fixed_tree_reference(list(parts)).to(device)
    got = sm.tp_tree_own_block(parts[rank].to(device), rows)
    assert _same(got, want[rows.block(t)])
    assert _same(got, want[3 * rank : 3 * rank + 3])
    _check_rows(sm.gather_own_group(got, rows), want, rows)

    full = torch.randn(t, k, c, generator=g).to(torch.bfloat16)
    owner = torch.randint(-1, world, (t, k, 1), generator=g)
    mine = torch.where(owner == rank, full, torch.zeros_like(full)).to(device)
    want = torch.where(owner >= 0, full, torch.zeros_like(full)).to(device)
    got = sm.one_owner_own_block(rows.by_index(mine), rows)
    assert _same(got, want[rows.block(t)])
    # sabotage: rows sent in their own order instead of the first hop's
    bad = sm.one_owner_own_block(mine.view(size, rows.groups, 3, k, c), rows)
    same = torch.tensor(int(_same(bad, want[rows.block(t)])))
    if size > 1 and rows.groups > 1:
        same = same.to(device)
        dist.all_reduce(same)
        assert int(same) < world
    assert not rows.fits(t + 1) and not rows.fits(0)


def _moe_experts(rank: int, world: int, t: int, device: str, seed: int):
    """Rank ``rank``'s expert-parallel share of one MoE layer with an adapter on some tokens."""
    moe.E = world * 2
    x, ids, raw, experts, adapters = moe._case(device, t, seed)
    own = slice(rank * 2, rank * 2 + 2)
    g = torch.Generator().manual_seed(seed + 100)
    slot, scale, on = adapters[1]
    mask = torch.zeros(t, dtype=torch.bool, device=device)
    mask[on] = True
    host = types.SimpleNamespace(moe_ep_size=world, moe_ep_rank=rank, moe_tp_size=1,
                                 num_experts=moe.E)  # fmt: skip
    layer = types.SimpleNamespace(
        base_layer=host,
        gate_up_lora_a_weights=experts.gate_up_lora_a_weights,
        gate_up_lora_b_weights=experts.gate_up_lora_b_weights[:, own],
        down_lora_a_weights=experts.down_lora_a_weights[:, own],
        down_lora_b_weights=moe._rand(g, 3, 1, moe.LAT, moe.R, device=device),
    )
    w = torch.rand(t, moe.TOPK, generator=g).to(device)
    ad = (torch.tensor([slot], device=device), torch.tensor(scale, device=device), mask)
    return x, ids, w, tuple(b[own].contiguous() for b in raw), layer, ad


def _routed_experts(rank: int, world: int, size: int, device: str) -> None:
    fs, tp, rows = _seams(rank, world, size, device)
    t = 2 * world
    x, ids, w, raw, layer, ad = _moe_experts(rank, world, t, device, SEED)
    fs._raw_bytes = lambda experts: raw
    static = [x, ids, w, *ad]

    def forward(layout, *inputs):
        x, ids, w, *ad = inputs
        fs.GRAPH.dp_rows = layout
        fs._moe_lora_rows = lambda *a: [tuple(ad)]
        run = fs._moe_experts_forward(None, layer, lambda *a, **k: pytest.fail("native"))
        return run(x, types.SimpleNamespace(topk_ids=ids, topk_weights=w))

    with fs.GRAPH.capture_scope(torch.device(device)):
        want = forward(None, *static)
        got = forward(rows, *static)
        _check_rows(got, want, rows)
        assert fs.LAYOUT["dp_own_rows"] == rows.groups
        # rows that do not split evenly take the path that completes all of them
        assert _same(forward(rows, *(v[:-1] if v.dim() and v.shape[0] == t else v for v in static)),
                     want[:-1])  # fmt: skip
    if device == "cpu":
        return
    recorded = torch.cuda.CUDAGraph()
    with fs.GRAPH.capture_scope(torch.device(device)):
        for _ in range(2):
            forward(rows, *static)
        torch.cuda.synchronize()
        with torch.cuda.graph(recorded):
            out = forward(rows, *static)
    for seed in range(1, 4):
        x2, ids2, w2, _, _, ad2 = _moe_experts(rank, world, t, device, SEED + seed)
        new = [x2, ids2 if seed != 3 else torch.full_like(ids2, 1), w2, *ad2]
        for v, n in zip(static, new):
            v.copy_(n)
        recorded.replay()
        with fs.GRAPH.capture_scope(torch.device(device)):
            _check_rows(out, forward(None, *new), rows)


def _shared_experts(rank: int, world: int, size: int, device: str) -> None:
    fs, tp, rows = _seams(rank, world, size, device)
    t, n, k, r = 3 * world, 48, 8 * 64, 32
    g = torch.Generator().manual_seed(SEED)
    x, wt = moe._rand(g, t, k, s=1.0, device=device), moe._rand(g, n, k, device=device)
    a, b = moe._rand(g, 2, r, k, device=device), moe._rand(g, 2, n, r, device=device)
    mask = torch.arange(t, device=device) % 4 != 1  # another pattern in every block of 3 rows
    ad = [(torch.tensor([1], device=device), torch.tensor(2.0, device=device), mask)]
    ks = slice(rank * k // world, (rank + 1) * k // world)

    def forward(layout, reduce, lora=True, own=True):
        host = types.SimpleNamespace(
            input_is_parallel=True, tp_group=tp, _rlk_mlp_row=False,
            _rlk_row_mode=fs.ROW_REDUCE_FIRST, _rlk_own_rows=own,
        )  # fmt: skip
        fs.GRAPH.dp_rows, fs._dense_lora_rows = layout, lambda *_: ad if lora else []
        xs = x[:, ks].contiguous()
        return fs.strict_forward_with_base(
            None, host, xs, lambda: sm.strict_linear(xs, wt[:, ks], slices=fs._row_slices(host)),
            a[:, :, ks], b, [0, n], reduce=reduce,
        )  # fmt: skip

    with fs.GRAPH.capture_scope(torch.device(device)):
        for lora in (True, False):
            want = forward(None, True, lora)
            _check_rows(forward(rows, True, lora), want, rows)
            group, out = getattr(forward(rows, False, lora), fs._REDUCED)
            assert group is tp.device_group
            _check_rows(out, want, rows)
            assert _same(forward(rows, True, lora, own=False), want)  # any other host: all rows
        assert not _same(want, forward(None, True))  # the adapter moves the output
    assert _same(forward(rows, True), forward(None, True))  # eager: all rows


def _worker(rank: int, world: int, size: int, port: int, backend: str) -> None:
    torch.set_num_threads(1)
    if backend == "gloo":
        os.environ["GLOO_SOCKET_IFNAME"] = "lo"
    dist.init_process_group(
        backend, init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=world,
        timeout=datetime.timedelta(seconds=60),
    )  # fmt: skip
    if backend == "nccl":
        torch.cuda.set_device(rank)
    for check in (_reductions, _routed_experts, _shared_experts):
        check(rank, world, size, "cpu" if backend == "gloo" else f"cuda:{rank}")
    dist.destroy_process_group()


@pytest.mark.parametrize(
    "backend, world, size",
    [("gloo", 8, 4), ("gloo", 8, 2), ("gloo", 4, 1), ("nccl", 4, 2), ("nccl", 2, 1)],
)
def test_a_rank_completes_its_dp_groups_rows(backend, world, size):
    if backend == "nccl" and torch.cuda.device_count() < world:
        pytest.skip(f"needs {world} GPUs")
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    mp.spawn(_worker, args=(world, size, port, backend), nprocs=world, join=True)


def test_other_layouts_keep_every_row():
    from rl_engine.integrations.engines.rollout.sglang.kimi_k31_strict import full_seams as fs

    tp = _coord([0, 1, 2, 3], 1)
    assert fs._dp_rows(tp, tp) is None  # one DP group
    assert fs._dp_rows(tp, _coord([1, 3], 1)) is None  # not consecutive ranks
    assert fs._dp_rows(tp, _coord([0, 1, 2], 1)) is None
    rows = fs._dp_rows(tp, None)
    assert (rows.size, rows.groups, rows.group, rows.index) == (1, 4, 1, 0)
    assert rows.block(8) == slice(2, 4)
    graph = fs.decode_graph.DecodeGraph()
    graph.dp_rows = rows
    assert graph.own_rows(8) is None  # eager
    with graph.capture_scope(torch.device("cpu")):
        assert graph.own_rows(8) is rows and graph.own_rows(9) is None
