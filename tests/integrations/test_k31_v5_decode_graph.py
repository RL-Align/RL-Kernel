# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""ARITH v5 decode in CUDA graphs == the eager seams, bitwise.

The fixed-shape paths of ``decode_graph`` (what a graph records) run here on the CPU against the
eager paths of ``full_seams`` and against the per-expert / trainer references, with padded rows,
empty group slots and rows without an adapter. ``meta`` tensors prove that the recorded path never
reads a value back: any host read of one raises. The ``cuda`` tests record real graphs and replay
them on inputs that differ from the captured ones.
"""

from __future__ import annotations

import contextlib
import sys
import types

import pytest
import torch

from rl_engine.integrations.common import kimi_k31_strict_math as sm

from . import test_k31_v4_decode_rows as decode_rows
from . import test_k31_v4_lora_seams as lora_seams
from . import test_k31_v4_mla_seams as mla
from . import test_k31_v4_moe_grouped as moe
from .test_k31_v4_lora_seams import SCALE, TP, _rand, _situ, env  # noqa: F401
from .test_k31_v4_mla_seams import cpu_kernels  # noqa: F401
from .test_k31_v5_quack import v5  # noqa: F401


@pytest.fixture
def seams(monkeypatch):
    for name in ("sglang", "sglang.srt"):
        monkeypatch.setitem(sys.modules, name, sys.modules.get(name) or types.ModuleType(name))
    from rl_engine.integrations.engines.rollout.sglang.kimi_k31_strict import decode_graph as dg
    from rl_engine.integrations.engines.rollout.sglang.kimi_k31_strict import full_seams as fs

    graph = dg.DecodeGraph()
    monkeypatch.setattr(dg, "GRAPH", graph)
    monkeypatch.setattr(fs, "GRAPH", graph)
    monkeypatch.setattr(fs, "_CACHES", fs._RequestCaches())
    monkeypatch.setattr(fs, "_on", lambda seam: True)
    monkeypatch.setattr(fs, "_bump", lambda seam: None)
    monkeypatch.setattr(fs, "_PENDING_FP", {})
    monkeypatch.setattr(fs, "LAYOUT", {**fs.LAYOUT, "mla_rows": 0, "expert_pairs": 0})
    return types.SimpleNamespace(dg=dg, fs=fs, graph=graph)


def _same(a: torch.Tensor, b: torch.Tensor) -> bool:
    kind = {torch.bfloat16: torch.int16, torch.float32: torch.int32}[a.dtype]
    return a.dtype == b.dtype and torch.equal(a.contiguous().view(kind), b.contiguous().view(kind))


CPU = torch.device("cpu")


# ------------------------------------------------------------------------------- experts
def _expert_case(device: str, t: int, seed: int = 0, lora: bool = True):
    x, ids, raw, experts, adapters = moe._case(device, t, seed)
    slot, scale, rows = adapters[1]  # adapter slot 2 on every third token
    mask = torch.zeros(t, dtype=torch.bool, device=device)
    mask[rows] = True
    ad = (torch.tensor([slot], device=device), torch.tensor(scale, device=device), mask)
    return x, ids, raw, experts, (adapters[1:] if lora else []), (ad if lora else None)


@pytest.mark.parametrize("lora", [True, False], ids=["lora", "base"])
@pytest.mark.parametrize("t", [2, 40])
@pytest.mark.parametrize("passes", ["one", "many"])
def test_experts_equal_the_per_expert_reference(seams, monkeypatch, lora, t, passes):
    monkeypatch.setattr(sm, "situ", moe._situ)
    if passes == "many":
        monkeypatch.setattr(seams.dg, "expert_bytes", lambda: 1)
    x, ids, raw, experts, adapters, ad = _expert_case("cpu", t, lora=lora)
    want_out, want_inner = moe._reference(x, ids, raw, experts, adapters)
    with seams.graph.capture_scope(CPU):
        both, r = seams.dg.experts_partials(
            x, ids, raw, experts, None if ad is None else seams.dg.Adapter(*ad)
        )
    out, inner = both[..., : moe.LAT], both[..., moe.LAT :]
    assert _same(out, want_out) and out.abs().sum() > 0
    assert r == (moe.R if lora else 0) and inner.shape[-1] == r
    assert not lora or _same(inner, want_inner)
    eager = seams.fs._experts_partials(x, ids, raw, experts, adapters)
    assert _same(out, eager[0])
    assert seams.graph.layout()["expert_pairs"] == seams.fs.LAYOUT["expert_pairs"] > 0


@pytest.mark.parametrize("passes", ["one", "many"])
@pytest.mark.parametrize("own", ["none", "one expert", "all"])
def test_any_number_of_own_rows(seams, monkeypatch, own, passes):
    """The rows of a rank are data: none of the pairs, all of them, or all on one expert."""
    monkeypatch.setattr(sm, "situ", moe._situ)
    if passes == "many":
        monkeypatch.setattr(seams.dg, "expert_bytes", lambda: 1)
    x, ids, raw, experts, adapters, ad = _expert_case("cpu", 12)
    if own == "none":
        ids = torch.where(torch.arange(12)[:, None] % 2 == 0, -1, moe.E)
        ids = ids.expand(12, moe.TOPK)
    elif own == "one expert":
        ids = torch.full_like(ids, 3)
    else:
        ids = ids.clamp(0, moe.E - 1)
    want = torch.cat(moe._reference(x, ids, raw, experts, adapters), dim=-1)
    with seams.graph.capture_scope(CPU):
        got, _ = seams.dg.experts_partials(x, ids, raw, experts, seams.dg.Adapter(*ad))
    assert _same(got, want) and (got.abs().sum() > 0) == (own != "none")


@pytest.mark.parametrize("offsets", ["group", "past the end"])
def test_wrong_offsets_are_caught(seams, monkeypatch, offsets):
    """One row in the neighbour's group, or one row too few."""
    monkeypatch.setattr(sm, "situ", moe._situ)
    x, ids, raw, experts, _, _ = _expert_case("cpu", 40, lora=False)
    with seams.graph.capture_scope(CPU):
        want, _ = seams.dg.experts_partials(x, ids, raw, experts, None)
        plan = sm.expert_rows(ids, moe.E)
        plan.offsets[3 if offsets == "group" else moe.E] -= 1
        monkeypatch.setattr(sm, "expert_rows", lambda *a: plan)
        got, _ = seams.dg.experts_partials(x, ids, raw, experts, None)
    bad = (got.view(torch.int16) != want.view(torch.int16)).any(-1)
    assert int(bad.sum()) == 1


def test_the_sign_of_zero_survives_unless_dropped():
    """A K-sharded expert goes through the fixed tree, where ``-0 + -0`` stays ``-0``."""
    y = torch.tensor([[-0.0] * 8, [1.0] * 8, [7.0] * 8], dtype=torch.bfloat16)
    inv, has = torch.tensor([1, -1, 0], dtype=torch.int32), torch.ones(3, dtype=torch.bool)
    kept, dropped = (sm.scatter_rows([y], inv, has, positive) for positive in (False, True))
    assert torch.equal(kept, dropped) and kept[0, 0] == 1
    assert torch.signbit(kept).any(1).tolist() == [False, False, True]
    assert not torch.signbit(dropped).any()


def test_adapter_buffers_are_read_in_place(seams, monkeypatch):
    """Gathering them per group and dividing by the scale took 1.8 ms of a 17 ms decode step."""
    monkeypatch.setattr(sm, "situ", moe._situ)
    x, ids, raw, experts, _, ad = _expert_case("cpu", 40)
    real, seen = sm._quack_gemm, []

    def record(xs, ws, *args):
        seen.append(ws.untyped_storage().data_ptr())
        return real(xs, ws, *args)

    monkeypatch.setattr(sm, "_quack_gemm", record)
    with seams.graph.capture_scope(CPU):
        seams.dg.experts_partials(x, ids, raw, experts, seams.dg.Adapter(*ad))
    up, down = (
        b.untyped_storage().data_ptr()
        for b in (experts.gate_up_lora_b_weights, experts.down_lora_a_weights)
    )
    assert seen.count(up) == 2 and seen.count(down) >= 1


def test_wrong_adapter_rows_or_slot_are_caught(seams, monkeypatch):
    monkeypatch.setattr(sm, "situ", moe._situ)
    x, ids, raw, experts, adapters, (slot, scale, mask) = _expert_case("cpu", 40)
    want, _ = moe._reference(x, ids, raw, experts, adapters)
    with seams.graph.capture_scope(CPU):
        # not the scale: SGLang's B is pre-scaled, so a power of two cancels (dense LoRA below)
        for bad in [(slot, scale, ~mask), (slot * 0, scale, mask)]:
            got = seams.dg.experts_partials(x, ids, raw, experts, seams.dg.Adapter(*bad))[0]
            assert not _same(got[..., : moe.LAT], want)


def test_tensor_scale_has_the_bits_of_torch_add():
    g = torch.Generator().manual_seed(0)
    mag = torch.exp2(torch.randint(-20, 20, (2, 1 << 16), generator=g).float())
    a, b = (torch.randn(2, 1 << 16, generator=g) * mag).to(torch.bfloat16)
    for s in (0.5, 1.0, 2.0, 8.0):
        assert _same(sm.lora_add(a, b, torch.tensor(s)), sm.lora_add(a, b, s))


# --------------------------------------------------------------------------- LoRA blocks
def _graph_info(bi, slots: torch.Tensor):
    """SGLang's static batch info: buffers longer than the batch, one entry per row."""
    pad = torch.ones(2, dtype=slots.dtype)  # slot 1 has rank 0
    bi.use_cuda_graph, bi.permutation, bi.bs = True, None, slots.shape[0]
    bi.weight_indices = torch.cat([slots, pad])
    bi.moe_lora_info = types.SimpleNamespace(token_lora_mapping=torch.cat([slots, pad]))
    return bi


def test_moe_block_with_lora_equals_the_trainer(env, seams, monkeypatch):  # noqa: F811
    case = lora_seams._moe_case()
    want = lora_seams._trainer_comb(*case)
    native = lora_seams._sglang_experts

    def graph_experts(full_seams, fc1, fc2, lora, rank, has_lora):
        experts = native(full_seams, fc1, fc2, lora, rank, has_lora)
        _graph_info(experts.lora_backend.get_batch_info(), torch.where(has_lora, 0, 1))
        return experts

    monkeypatch.setattr(lora_seams, "_sglang_experts", graph_experts)
    # both ranks are threads of this process; a real rank has its own process and scratch
    monkeypatch.setattr(seams.graph, "scratch",
                        lambda shape, device: torch.empty(shape, dtype=torch.bfloat16))  # fmt: skip
    with seams.graph.capture_scope(CPU, 6):
        for out in lora_seams._rollout_comb(env, case):
            assert _same(out, want)
        seams.graph.publish_flags()
    seams.graph.check()
    assert seams.graph.sites == {6: [0, TP, 0]}


@pytest.mark.parametrize("mode", ["column", "reduce_first", "per_rank"])
def test_dense_lora_equals_eager(env, seams, monkeypatch, mode):  # noqa: F811
    slots = torch.tensor([0, 0, 0, 1, 1, 0])  # rows 3 and 4: a base request
    eager = lora_seams._dense_backend
    row = lora_seams._row_case()

    def run():
        if mode != "column":
            return lora_seams._row_rollout(env, mode, row)
        g = torch.Generator().manual_seed(1)
        n, h, r = lora_seams.N, lora_seams.H, lora_seams.R
        x, w = _rand(g, 6, h, s=1.0), _rand(g, 2 * n, h)
        lora_a, lora_b = _rand(g, 2, 2 * r, h), _rand(g, 2, 2 * n, r, s=0.2)
        layer = types.SimpleNamespace(base_layer=types.SimpleNamespace())
        return [
            seams.fs.strict_forward_with_base(
                lora_seams._dense_backend(), layer, x, lambda: sm.strict_linear(x, w),
                lora_a, lora_b, (0, n, 2 * n),
            )
        ]  # fmt: skip

    want = run()

    def graph_backend():
        backend = eager()
        _graph_info(backend.get_batch_info(), slots)
        return backend

    monkeypatch.setattr(lora_seams, "_dense_backend", graph_backend)
    with seams.graph.capture_scope(CPU):
        for a, b in zip(run(), want):
            assert _same(a, b)
    monkeypatch.setattr(lora_seams, "SCALE", 2 * SCALE)  # a wrong scale is caught
    with seams.graph.capture_scope(CPU):
        assert not _same(run()[0], want[0])
    monkeypatch.setattr(lora_seams, "SCALE", SCALE)
    slots.fill_(1)  # so are missing adapter rows
    with seams.graph.capture_scope(CPU):
        assert not _same(run()[0], want[0])


# ----------------------------------------------------------------------------------- mla
def _mla_steps(seams, monkeypatch, graph: bool):
    """Two prefilled requests, then decode steps in a 4-row batch with two padding rows."""
    monkeypatch.setattr(seams.fs, "_CACHES", seams.fs._RequestCaches())
    x = torch.randn(17, mla.H, generator=torch.Generator().manual_seed(3)).to(torch.bfloat16)
    pool = torch.zeros(4, 16, dtype=torch.int32)
    fwd = seams.fs._strict_mla_forward(
        mla._rollout_attn(mla._weights()), lambda *a, **k: pytest.fail("native ran")
    )
    fwd(torch.tensor([0, 1, 2, 0, 1]), x[:5], mla._batch("extend", [2, 1], [3, 2], pool))
    outs = []
    for i in range(6):
        real = x[5 + 2 * i : 7 + 2 * i]
        if not graph:
            batch = mla._batch("decode", [2, 1], None, pool)
            outs.append(fwd(torch.tensor([3 + i, 2 + i]), real, batch))
            continue
        batch = mla._batch("decode", [2, 1, 0, 0], None, pool)
        rows = torch.cat([real, torch.full((2, mla.H), 7.0, dtype=torch.bfloat16)])
        with seams.graph.capture_scope(CPU):
            outs.append(fwd(torch.tensor([3 + i, 2 + i, 0, 0]), rows, batch)[:2])
            seams.graph.publish_flags()
    return outs


def test_mla_steps_equal_eager(cpu_kernels, seams, monkeypatch):  # noqa: F811
    mla._install_forward_context(monkeypatch)
    monkeypatch.setenv(seams.dg.GRAPH_CTX, "12")
    want = _mla_steps(seams, monkeypatch, graph=False)
    got = _mla_steps(seams, monkeypatch, graph=True)
    assert all(_same(a, b) for a, b in zip(got, want))
    seams.graph.check()
    layout = seams.graph.layout()
    assert (layout["mla_rows"], layout["mla_padding_rows"]) == (12, 12)
    assert seams.graph.width == 12 and 9 > mla.TOPK


def test_caches_written_one_position_off_are_caught(cpu_kernels, seams, monkeypatch):  # noqa: F811
    mla._install_forward_context(monkeypatch)
    want = _mla_steps(seams, monkeypatch, graph=False)
    native = seams.fs._mla_decode_rows

    def shifted(attn, d, q4, q8, w_eff, lat, k8, ksc, rows, ends, need):
        for cache in (lat, k8, ksc):
            cache[:, 1:] = cache[:, :-1].clone()
        return native(attn, d, q4, q8, w_eff, lat, k8, ksc, rows, ends, need)

    monkeypatch.setattr(seams.fs, "_mla_decode_rows", shifted)
    got = _mla_steps(seams, monkeypatch, graph=True)
    assert not all(_same(a, b) for a, b in zip(got, want))


def test_positions_past_the_width_stop_the_run(cpu_kernels, seams, monkeypatch):  # noqa: F811
    mla._install_forward_context(monkeypatch)
    monkeypatch.setenv(seams.dg.GRAPH_CTX, "6")
    _mla_steps(seams, monkeypatch, graph=True)
    with pytest.raises(RuntimeError, match="position"):
        seams.graph.check()
    # the captured caches may not move
    pool = torch.zeros(4, 4096, dtype=torch.int32)
    caches = seams.fs._RequestCaches()
    args = (4, 2, torch.float8_e4m3fn, CPU)
    caches.get(3, pool, 6, *args)
    with pytest.raises(RuntimeError, match="does not fit the caches"):
        caches.get(3, pool, 1025, *args)


# ------------------------------------------------------------------------- no host reads
def test_the_recorded_path_reads_nothing_back(cpu_kernels, seams, monkeypatch):  # noqa: F811
    """On ``meta`` tensors ``.item()``, ``.tolist()``, ``nonzero`` and boolean indexing raise."""
    meta = torch.device("meta")
    with pytest.raises((RuntimeError, NotImplementedError)):
        torch.zeros(2, device=meta).max().item()

    def linear(x, w, *a):
        return x.new_empty((x.shape[0], w.shape[-2]))

    monkeypatch.setattr(sm, "ragged_linear", linear)
    monkeypatch.setattr(sm, "_base_linear", linear)
    monkeypatch.setattr(sm, "situ", lambda gu, *a: gu.chunk(2, -1)[0])
    monkeypatch.setattr(
        sm, "dsa_topk",
        lambda s, *a, **k: torch.empty((s.shape[0], a[2]), dtype=torch.int32, device=meta),
    )  # fmt: skip
    monkeypatch.setattr(
        sm, "dequant_mxfp4_experts",
        lambda p, s, e, cols, out: out,
    )  # fmt: skip

    def to_meta(v):
        return v.to(meta) if isinstance(v, torch.Tensor) else v

    x, ids, raw, experts, _, ad = _expert_case("cpu", 8)
    for name, v in vars(experts).items():
        setattr(experts, name, to_meta(v))
    raw = tuple(map(to_meta, raw))
    bi = types.SimpleNamespace(
        use_cuda_graph=True, permutation=None, bs=8, scalings=torch.empty(2, device=meta),
        lora_ranks=torch.empty(2, dtype=torch.int32, device=meta),
        weight_indices=torch.empty(8, dtype=torch.int32, device=meta),
    )  # fmt: skip
    backend = types.SimpleNamespace(get_batch_info=lambda layout=None: bi)
    w = {k: v.to(meta) for k, v in mla._weights().items()}
    mla._install_forward_context(monkeypatch)
    batch = mla._batch("decode", [0] * 4, None, torch.zeros(4, 16, dtype=torch.int32))
    batch.req_pool_indices = batch.req_pool_indices.to(meta)
    fwd = seams.fs._strict_mla_forward(mla._rollout_attn(w), None)
    holder = types.SimpleNamespace(_rlk_mxfp4_raw=raw, _rlk_mxfp4_fp=(1, 2, 3, 4))
    with seams.graph.capture_scope(meta):
        both, r = seams.dg.experts_partials(
            to_meta(x), to_meta(ids), raw, experts, seams.dg.Adapter(*map(to_meta, ad))
        )
        assert both.shape == (8, moe.TOPK, moe.LAT + moe.R) and r == moe.R
        seams.fs._raw_bytes(holder)
        h = torch.empty(8, 64, dtype=torch.bfloat16, device=meta)
        lora_a = torch.empty(2, 32, 64, dtype=torch.bfloat16, device=meta)
        lora_b = torch.empty(2, 96, 32, dtype=torch.bfloat16, device=meta)
        y = seams.fs.strict_forward_with_base(
            backend,
            types.SimpleNamespace(),
            h,
            lambda: h.new_empty((8, 96)),
            lora_a,
            lora_b,
            (0, 96),
        )
        assert y.shape == (8, 96)
        pos = torch.zeros(4, dtype=torch.int64, device=meta)
        o = fwd(pos, torch.empty(4, mla.H, dtype=torch.bfloat16, device=meta), batch)
        assert o.shape == (4, mla.H)


# ---------------------------------------------------------------------- checks and hooks
def test_changed_expert_bytes_stop_the_run_and_a_reload_updates_in_place(seams):
    raw = tuple(torch.arange(64, dtype=torch.uint8) + i for i in range(4))
    layer = torch.nn.Module()
    seams.fs._keep_mxfp4(layer, raw)

    def step():
        with seams.graph.capture_scope(CPU):
            used = seams.fs._raw_bytes(layer)
            seams.graph.publish_flags()
        return used

    step()
    seams.graph.check()
    new = tuple(t + 9 for t in raw)
    seams.fs._keep_mxfp4(layer, new)
    used = step()
    seams.graph.check()
    assert all(a is b and torch.equal(a, c) for a, b, c in zip(used, raw, new))
    assert not seams.fs._PENDING_FP  # nothing left for a device read inside a capture
    raw[2].zero_()
    step()
    for sync in (False, True):
        with pytest.raises(RuntimeError, match="mxfp4_bytes"):
            seams.graph.check(sync)


def test_batches_the_graph_cannot_serve_are_refused(seams):
    g = seams.graph
    batch = types.SimpleNamespace(batch_size=2, max_seq_len_host=None)
    batch.seq_lens_cpu = torch.tensor([5, 12, 99])
    g.check_batch(batch)  # nothing captured yet
    g.width = 12
    g.check_batch(batch)
    batch.max_seq_len_host = 13
    with pytest.raises(RuntimeError, match="13 tokens"):
        g.check_batch(batch)
    g.lora_rank, g.sites = 32, {4: [3, 2, 0]}
    g.check_lora([0, 32], [0.0, 2.0])
    g.check_lora([0, 0], [0.0, 3.0])
    for ranks, scales, why in [
        ([32, 32], [2.0, 2.0], "2 adapters"),
        ([0, 32], [2.0, 3.0], "power of two"),
        ([16], [2.0], "rank 16"),
    ]:
        with pytest.raises(RuntimeError, match=why):
            g.check_lora(ranks, scales)
    g.sites[8] = [3, 0, 2]
    with pytest.raises(RuntimeError, match="before the LoRA buffers"):
        g.check_lora([0, 32], [0.0, 2.0])


def test_graph_width_comes_from_the_environment(seams, monkeypatch):
    assert seams.dg.graph_width(1 << 20) == 4096 and seams.dg.graph_width(100) == 100
    monkeypatch.setenv(seams.dg.GRAPH_CTX, "2560")
    assert seams.dg.graph_width(1 << 20) == 2560
    monkeypatch.setenv(seams.dg.GRAPH_CTX, "0")
    with pytest.raises(ValueError, match="positive"):
        seams.dg.graph_width(10)


@pytest.mark.parametrize("gib,passes", [(None, 1), ("2", 3)])
def test_all_experts_of_an_ep8_rank_fit_in_one_pass(seams, monkeypatch, gib, passes):
    """K3.1's shapes on ``meta``: 112 local experts, 32 tokens x 16 experts, one adapter. Every pass
    is replayed in every step, so the default budget must not split them."""
    meta = torch.device("meta")
    if gib:
        monkeypatch.setenv(seams.dg.GRAPH_EXPERT_GIB, gib)
    groups = []

    def dequant(p, s, e, cols, out):
        groups.append(e.shape[0])
        assert out.shape == (e.shape[0], p.shape[1], cols)
        return out

    monkeypatch.setattr(sm, "dequant_mxfp4_experts", dequant)
    monkeypatch.setattr(sm, "ragged_linear",
                        lambda x, w, *a: x.new_empty((x.shape[0], w.shape[1])))  # fmt: skip
    monkeypatch.setattr(sm, "strict_linear", lambda x, w: x.new_empty((x.shape[0], w.shape[0])))
    monkeypatch.setattr(sm, "situ", lambda gu, *a: gu.chunk(2, -1)[0])
    n, lat, inter, r = 112, 3584, 3072, 32
    raw = [torch.empty(shape, dtype=torch.uint8, device=meta)
           for shape in ((n, 2 * inter, lat // 2), (n, 2 * inter, lat // 32),
                         (n, lat, inter // 2), (n, lat, inter // 32))]  # fmt: skip

    def bf(*shape):
        return torch.empty(shape, dtype=torch.bfloat16, device=meta)

    experts = types.SimpleNamespace(
        gate_up_lora_a_weights=bf(2, 1, 2 * r, lat), gate_up_lora_b_weights=bf(2, n, 2 * inter, r),
        down_lora_a_weights=bf(2, n, r, inter),
    )  # fmt: skip
    adapter = seams.dg.Adapter(torch.empty(1, dtype=torch.int64, device=meta),
                               torch.empty((), device=meta),
                               torch.empty(32, dtype=torch.bool, device=meta))  # fmt: skip
    ids = torch.empty((32, 16), dtype=torch.int64, device=meta)
    with seams.graph.capture_scope(meta):
        seams.dg.experts_partials(bf(32, lat), ids, raw, experts, adapter, 8)
    assert len(groups) == 2 * passes
    assert sum(groups[::2]) == n  # every expert once


def test_the_expert_budget_comes_from_the_environment(seams, monkeypatch):
    assert seams.dg.expert_bytes() == 10 * 1024**3
    monkeypatch.setenv(seams.dg.GRAPH_EXPERT_GIB, "3")
    assert seams.dg.expert_bytes() == 3 * 1024**3
    monkeypatch.setenv(seams.dg.GRAPH_EXPERT_GIB, "0")
    with pytest.raises(ValueError, match="positive"):
        seams.dg.expert_bytes()


@pytest.mark.parametrize("passes", ["one", "many"])
def test_the_scratch_holds_no_state(seams, monkeypatch, passes):
    """A weight release drops it without a host copy: whatever it holds afterwards, same bits."""
    monkeypatch.setattr(sm, "situ", moe._situ)
    if passes == "many":
        monkeypatch.setattr(seams.dg, "expert_bytes", lambda: 1)
    x, ids, raw, experts, _, ad = _expert_case("cpu", 40)

    def run():
        with seams.graph.capture_scope(CPU):
            return seams.dg.experts_partials(x, ids, raw, experts, seams.dg.Adapter(*ad))[0]

    want = run()
    memory = seams.graph._scratch.data_ptr()
    for junk in (float("nan"), float("inf"), -3.0):
        seams.graph._scratch.fill_(junk)
        assert _same(run(), want)
    assert seams.graph._scratch.data_ptr() == memory


def test_scratch_grows_outside_a_capture_only_and_keeps_the_old_one(seams, monkeypatch):
    entered = []

    @contextlib.contextmanager
    def region():
        entered.append(1)
        yield

    graph = seams.graph
    graph.scratch_region = region
    small = graph.scratch((2, 3), CPU)
    assert graph.scratch((1, 6), CPU).data_ptr() == small.data_ptr() and len(entered) == 1
    big = graph.scratch((4, 5), CPU)
    assert big.shape == (4, 5) and big.dtype == torch.bfloat16 and len(entered) == 2
    assert graph._outgrown[0].data_ptr() == small.data_ptr()  # an older graph writes there
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    with pytest.raises(RuntimeError, match="inside a capture"):
        graph.scratch((100,), torch.device("cuda"))


def test_hooks_scope_the_capture_and_check_before_a_replay(seams, monkeypatch):
    log: list[str] = []

    class Runner:
        captured_req_width, record_nolora_graph, device = 1, False, "cpu"
        backend = types.SimpleNamespace(_memory_saver_adapter=None)

        def capture_one_shape(self, size, forward, stream_idx=None):
            log.append(f"capture {size} {seams.graph.active}")

        def execute(self, forward_batch):
            log.append("replay")

    class Lora:
        def prepare_lora_batch(self, fb, weight_indices, lora_ranks, scalings, use_cuda_graph):
            log.append("stage")

    modules = {
        "sglang.srt.lora.backend.triton_backend": {"TritonLoRABackend": Lora},
        "sglang.srt.model_executor.runner.decode_cuda_graph_runner": {
            "DecodeCudaGraphRunner": Runner
        },
        "sglang.srt.constants": {"GPU_MEMORY_TYPE_CUDA_GRAPH": "cuda_graph"},
    }
    for name, attrs in modules.items():
        parts = name.split(".")
        for i in range(1, len(parts)):
            parent = ".".join(parts[:i])
            monkeypatch.setitem(
                sys.modules, parent, sys.modules.get(parent) or types.ModuleType(parent)
            )
        mod = types.ModuleType(name)
        vars(mod).update(attrs)
        monkeypatch.setitem(sys.modules, name, mod)
    seams.dg.install(seams.fs._patch, lambda: log.append("settle"))
    seams.dg.install(seams.fs._patch, lambda: log.append("twice"))  # idempotent

    runner = Runner()
    runner.model_runner = types.SimpleNamespace(
        lora_manager=types.SimpleNamespace(lora_backend=Lora())
    )
    runner.capture_one_shape(4, None)
    assert log == ["settle", "capture 4 True"] and not seams.graph.active
    assert seams.graph.scratch_region is contextlib.nullcontext
    regions = []
    adapter = types.SimpleNamespace(enabled=True, region=lambda *a, **k: regions.append((a, k)))
    Runner.backend = types.SimpleNamespace(_memory_saver_adapter=adapter)
    runner.capture_one_shape(8, None)
    seams.graph.scratch_region()
    assert regions == [(("cuda_graph",), {"enable_cpu_backup": False})]
    del log[2:]
    batch = types.SimpleNamespace(batch_size=1, max_seq_len_host=9, seq_lens_cpu=None)
    seams.graph.width = 8
    with pytest.raises(RuntimeError, match="9 tokens"):
        runner.execute(batch)
    batch.max_seq_len_host = 8
    runner.execute(batch)
    assert log[2:] == ["replay"] and seams.graph.replays == 1
    Lora().prepare_lora_batch(batch, [0], [32, 32], [2.0, 2.0], False)  # an eager batch
    with pytest.raises(RuntimeError, match="2 adapters"):
        Lora().prepare_lora_batch(batch, [0], [32, 32], [2.0, 2.0], True)

    runner.model_runner.lora_manager.lora_backend = object()
    with pytest.raises(RuntimeError, match="triton LoRA backend"):
        runner.capture_one_shape(4, None)
    runner.captured_req_width = 2
    with pytest.raises(RuntimeError, match="one-token"):
        runner.capture_one_shape(4, None)
    monkeypatch.setattr(sm, "gemm_impl", lambda: "det")
    with pytest.raises(RuntimeError, match="ARITH v5"):
        runner.capture_one_shape(4, None)


def test_other_captures_are_refused(seams, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    with pytest.raises(RuntimeError, match="disable-prefill-cuda-graph"):
        seams.fs._refuse_foreign_capture("mla")
    seams.graph.active = True
    seams.fs._refuse_foreign_capture("mla")


# --------------------------------------------------------------------------- real graphs
def _gpu():
    if not torch.cuda.is_available():
        pytest.skip("no GPU")
    return torch.device("cuda")


def _record(graph, run):
    """SGLang's sequence: two eager warm-ups, then the capture."""
    recorded = torch.cuda.CUDAGraph()
    with graph.capture_scope(torch.device("cuda")):
        for _ in range(2):
            graph.begin_forward()
            run()
        torch.cuda.synchronize()
        graph.begin_forward()
        with torch.cuda.graph(recorded):
            out = run()
            graph.publish_flags()
    return recorded, out


@pytest.mark.parametrize("lora", [True, False], ids=["lora", "base"])
@pytest.mark.parametrize("passes", ["one", "many"])
def test_replayed_experts_equal_eager(seams, monkeypatch, lora, passes):
    _gpu()
    if passes == "many":
        monkeypatch.setattr(seams.dg, "expert_bytes", lambda: 1)
    t = 48
    x, ids, raw, experts, _, ad = _expert_case("cuda", t, lora=lora)
    static = [x.clone(), ids.clone()] + ([] if ad is None else [v.clone() for v in ad])

    def run():
        adapter = seams.dg.Adapter(*static[2:]) if lora else None
        return seams.dg.experts_partials(static[0], static[1], raw, experts, adapter)[0]

    recorded, both = _record(seams.graph, run)
    out, inner = both[..., : moe.LAT], both[..., moe.LAT :]
    for seed in range(1, 6):
        x2, ids2, _, _, _, _ = _expert_case("cuda", t, seed)
        if seed == 4:
            ids2 = torch.full_like(ids2, -1)  # no expert of this rank
        if seed == 5:
            ids2 = torch.zeros_like(ids2)  # one expert takes every pair
        static[0].copy_(x2)
        static[1].copy_(ids2)
        adapters = []
        if lora:
            slot, scale = (0, moe.SCALES[0]) if seed % 2 else (2, moe.SCALES[1])
            mask = torch.arange(t, device="cuda") % (seed + 1) == 0
            static[2].fill_(slot), static[3].fill_(scale), static[4].copy_(mask)
            adapters = [(slot, scale, mask.nonzero().squeeze(1))]
        seams.graph._scratch.fill_(float("nan"))  # as after a release without a host copy
        recorded.replay()
        want_out, want_inner, _ = seams.fs._experts_partials(x2, ids2, raw, experts, adapters)
        assert _same(out, want_out), seed
        assert not lora or _same(inner, want_inner), seed
    torch.cuda.synchronize()
    seams.graph.check()


def test_replayed_mla_rows_equal_eager(seams, monkeypatch):
    device = _gpu()
    width, slots, t = 3000, 6, 4
    monkeypatch.setenv(seams.dg.GRAPH_CTX, str(width))
    mla._install_forward_context(monkeypatch)
    d = decode_rows._dims(2048)
    q4, q8, w_eff, lat, k8, ksc, _, _, kv_b = decode_rows._case("cuda", [width - 3] * t, slots)
    pool = torch.zeros(slots, width, dtype=torch.int32, device=device)
    batch = mla._batch("decode", [0] * t, None, pool)
    batch.req_pool_indices = batch.req_pool_indices.to(device)
    attn = types.SimpleNamespace(layer_id=0, kv_b_proj=lambda v: (sm.strict_linear(v, kv_b), None))
    seams.fs._CACHES.layers[0] = tuple(v.clone() for v in (lat, k8, ksc))
    eager = tuple(v.clone() for v in (lat, k8, ksc))
    pos = torch.zeros(t, dtype=torch.int64, device=device)
    new = [q4, q8, w_eff, lat[0, :t].clone(), k8[0, :t].clone(), ksc[0, :t].clone()]

    def run():
        return seams.fs._mla_graph_rows(attn, d, batch, pos, *new)

    recorded, out = _record(seams.graph, run)
    for i, (where, at) in enumerate(
        [([2, 1, 5, 0], [5, 2047, 2999, 0]), ([2, 1, 3, 4], [6, 2048, 1, 2900])]
    ):
        rows, p = torch.tensor(where, device=device), torch.tensor(at, device=device)
        batch.req_pool_indices.copy_(rows)
        pos.copy_(p)
        for buf, src in zip(new[3:], (lat, k8, ksc)):
            buf.copy_(src[1, 10 * i : 10 * i + t])
        recorded.replay()
        for cache, buf in zip(eager, new[3:]):
            cache[rows, p] = buf
        want = seams.fs._mla_decode_rows(attn, d, *new[:3], *eager, rows, p + 1, max(at) + 1)
        real = rows > 0
        assert _same(out[real], want[real]), i
    torch.cuda.synchronize()
    seams.graph.check()
    pos[0] = width
    recorded.replay()
    torch.cuda.synchronize()
    with pytest.raises(RuntimeError, match="position"):
        seams.graph.check()


def _plan_case(t: int, k: int, experts: int, share: float, seed: int = 0):
    """``share`` of the pairs is on this rank."""
    g = torch.Generator().manual_seed(seed)
    ids = torch.randint(0, experts, (t, k), generator=g)
    other = torch.where(torch.rand(t, k, generator=g) < 0.5, -1, experts)
    ids = torch.where(torch.rand(t, k, generator=g) < share, ids, other)
    return ids, torch.rand(t, generator=g) < 0.5


@pytest.mark.parametrize(
    "t,k,experts,share",
    [
        (256, 16, 28, 0.03),
        (256, 16, 28, 0.0),
        (256, 16, 28, 1.0),
        (1, 1, 1, 1.0),
        (33, 16, 112, 0.2),
        (1024, 16, 1024, 0.7),
    ],
)
def test_expert_row_kernels_equal_the_references(t, k, experts, share):
    device = _gpu()
    from rl_engine.backends.extension import _C

    ids, mask = _plan_case(t, k, experts, share)
    g = torch.Generator().manual_seed(1)
    for m in (mask, None):
        want = sm.expert_rows(ids, experts, m)
        got = sm.expert_rows(ids.to(device), experts, None if m is None else m.to(device))
        assert all(torch.equal(a.cpu(), b) and a.dtype == b.dtype for a, b in zip(got, want))
    n = int(want.offsets[-1])
    src = _rand(g, t, 3584)
    rows = sm.gather_rows(src.to(device), got, k)
    assert _same(rows[:n].cpu(), sm.gather_rows(src, want, k)[:n])
    y = [_rand(g, t * k, c) for c in (72, 40)]
    y[0][:, ::3] = -0.0
    live = got.offsets[-1:]
    wide = torch.cat([y[1], y[1]], 1)
    for positive in (False, True):
        for parts in (y, y[:1], [y[0], wide[:, 3:43]]):  # the last one: a strided view
            on = [p.to(device) for p in parts]
            back = sm.scatter_rows(on, got.inv, got.has, positive)
            assert _same(back.cpu(), sm.scatter_rows(parts, want.inv, want.has, positive))
    assert _same(_C.k31_fixed_tree([p.to(device) for p in (wide, wide)], live)[:n].cpu(),
                 sm.fixed_tree_reference([wide, wide])[:n])  # fmt: skip
    gu = _rand(g, t * k, 128).to(device)
    full, some = sm.situ(gu, 2.0, 4.0), sm.situ(gu, 2.0, 4.0, live)
    assert _same(some[:n], full[:n])


@pytest.mark.parametrize("cols", [576, 72, 20])  # 20: not whole 16-byte words, PyTorch's kernel
def test_take_rows_equals_indexing(cols):
    device = _gpu()
    g = torch.Generator().manual_seed(3)
    src = _rand(g, 300, cols)
    at = torch.randint(0, 300, (5000,), generator=g)
    got = sm.take_rows(src.to(device), at.to(device))
    assert _same(got.cpu(), src[at])
    assert not _same(got.cpu(), src[(at + 1) % 300])
    if cols % 8 == 0:  # a row the table does not have is NaN, not somebody's memory
        from rl_engine.backends.extension import _C

        bad = _C.k31_gather_rows(src.to(device), torch.tensor([2, 300, -1], device=device), 1)
        assert _same(bad[0].cpu(), src[2]) and bad[1:].isnan().all()


def test_rows_past_the_live_ones_are_not_written():
    """Only the rows a rank has cost time: the outputs land in memory full of sevens."""
    device = _gpu()
    ids, _ = _plan_case(64, 16, 28, 0.1)
    plan = sm.expert_rows(ids.to(device), 28)
    n = int(plan.offsets[-1])
    x = torch.ones(64 * 16, 3584, dtype=torch.bfloat16, device=device)
    w = torch.ones(28, 128, 3584, dtype=torch.bfloat16, device=device)
    for run in (
        lambda: sm.gather_rows(x[:64], plan, 16),
        lambda: sm.situ(x, 2.0, 4.0, plan.offsets[-1:]),
        lambda: sm.fixed_tree([x, x], plan.offsets[-1:]),
        lambda: sm.ragged_linear(x, w, plan.offsets),
    ):
        like = run()  # warm: a first call may allocate for itself
        torch.cuda.empty_cache()  # then the only free blocks of this size are the ones below
        filled = [torch.full_like(like, 7.0) for _ in range(4)]
        del filled
        got = run()
        assert (got[n:] == 7.0).all() and not (got[:n] == 7.0).all()
        del like, got


def test_dequant_kernel_skips_negative_experts():
    _gpu()
    from rl_engine.backends.extension import _C

    _, _, raw, _, _ = moe._case("cuda", 2)
    index = torch.tensor([3, -1, 0] + [-1] * 9 + [5, -1], device="cuda")
    live = index >= 0
    got = _C.k31_mxfp4_dequant_indexed(raw[0], raw[1], index)
    want = torch.stack(
        [sm.dequant_mxfp4_reference(raw[0][e], raw[1][e], moe.LAT) for e in index[live].tolist()]
    )
    assert _same(got[live], want)
    # an empty group is not written: the allocator hands the freed block out again
    filled = torch.full_like(got, 7.0)
    ptr = filled.data_ptr()
    del filled
    again = _C.k31_mxfp4_dequant_indexed(raw[0], raw[1], index)
    assert again.data_ptr() == ptr
    assert (again[~live] == 7.0).all() and _same(again[live], want)


@pytest.mark.parametrize("cols", [512, 256], ids=["aligned", "unaligned"])
@pytest.mark.parametrize("offset", [0, 3])
def test_dequant_kernel_reads_rows_at_any_address(cols, offset):
    """Miles keeps ``[packed | scale]`` in one row: 272 bytes for 512 columns, 136 for 256."""
    _gpu()
    from rl_engine.backends.extension import _C

    g = torch.Generator().manual_seed(cols + offset)
    e, rows, half = 5, 37, cols // 2
    width = half + cols // 32
    joint = torch.randint(0, 255, (e, rows, width), generator=g, dtype=torch.uint8)
    flat = torch.zeros(joint.numel() + offset, dtype=torch.uint8, device="cuda")
    flat[offset:] = joint.flatten().cuda()
    raw = flat[offset:].view(e, rows, width)
    index = torch.tensor([4, -1, 2, 0] + [-1] * 40 + [1], device="cuda")
    got = _C.k31_mxfp4_dequant_indexed(raw[..., :half], raw[..., half:], index)
    for i, x in enumerate(index.tolist()):
        if x >= 0:
            want = sm.dequant_mxfp4_reference(joint[x, :, :half], joint[x, :, half:], cols)
            assert _same(got[i].cpu(), want), i
