# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""RFC #1015 row 55: the full strict arm for the released engine (CPU, fake engine modules)."""

from __future__ import annotations

import os
import socket
import types

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import nn
from torch.nn import functional as F

from benchmarks.vidu_s3 import native_strict_arm as sa

BF = torch.bfloat16


def _lin(i, o, bias=False):
    m = nn.Linear(i, o, bias=bias, dtype=BF)
    nn.init.normal_(m.weight, std=0.1)
    return m


class RMSNorm(nn.Module):
    def __init__(self, dim, affine=True):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim, dtype=BF)) if affine else None

    def forward(self, x):
        y = F.rms_norm(x.float(), (x.shape[-1],), None, eps=1e-6).to(x.dtype)
        return y if self.weight is None else y * self.weight


class GatedMLP(nn.Module):
    def __init__(self, h, f):
        super().__init__()
        self.linear_fc1, self.linear_fc2 = _lin(h, 2 * f), _lin(f, h)

    def forward(self, x):
        gate, up = self.linear_fc1(x).chunk(2, -1)
        return self.linear_fc2((F.silu(gate.float()) * up.float()).to(x.dtype))


class MLP(nn.Module):
    tp_group = None

    def __init__(self, h, f):
        super().__init__()
        self.linear_fc1, self.linear_fc2 = _lin(h, f), _lin(f, h)

    def forward(self, x, counts=None):
        return self.linear_fc2(F.gelu(self.linear_fc1(x)))


class Router(nn.Module):
    def __init__(self, h, e, k):
        super().__init__()
        self.proj, self.gate, self.top_k = _lin(h, h), _lin(h, e), k
        self.register_buffer("expert_bias", torch.zeros(e))


class Experts(nn.Module):
    def __init__(self, h, e, f):
        super().__init__()
        self.linear_fc1, self.linear_fc2 = nn.Module(), nn.Module()
        self.linear_fc1.weight = nn.Parameter(torch.randn(e, h, f, dtype=BF))
        self.linear_fc2.weight = nn.Parameter(torch.randn(e, f, h, dtype=BF))


class MoE(nn.Module):
    tp_group = None

    def __init__(self, h, e, f, k):
        super().__init__()
        self.router, self.experts = Router(h, e, k), Experts(h, e, f)

    def forward(self, x, counts=None):
        return x * 2

    def editing_targets(self, x, counts):
        return x * 2


class Int8Linear(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("weight", torch.zeros(4, 4, dtype=torch.int8))


class Block(nn.Module):
    def __init__(self, mlp):
        super().__init__()
        self.norm, self.q_layernorm = RMSNorm(256, affine=False), RMSNorm(sa.HEAD_DIM)
        self.x_qkv, self.x_mlp = _lin(256, 768), mlp
        self.register_buffer("x_modulation", torch.ones(2, 256, dtype=BF), persistent=False)


class Model(nn.Module):
    def __init__(self, mlp):
        super().__init__()
        self.embed, self.block = nn.Embedding(3, 4), Block(mlp)


def engine(noise=0.0):
    def attn(q, k, v, *, tensor_layout="NHD"):
        qt, kt, vt = (t.transpose(1, 2).float() for t in (q, k, v))
        return (F.scaled_dot_product_attention(qt, kt, vt).transpose(1, 2) + noise).to(q.dtype)

    def flash(q, k, v, causal=False):
        return attn(q, k, v)

    phases = types.new_class("RotaryPhases", (tuple,), {})
    phases.__new__ = lambda cls, *a: tuple.__new__(cls, a)

    def blocks(name, **extra):
        ident = lambda x, counts, group: x  # noqa: E731
        return types.SimpleNamespace(
            __name__=name, RMSNorm=RMSNorm, sage_attention=attn, flash_attn_func=flash,
            RotaryPhases=phases, apply_rotary=lambda x, p, **kw: x + noise,
            heads_to_sequence=ident, **extra,
        )  # fmt: skip

    def tables(name):
        t = lambda *a, **kw: phases(torch.ones(2), torch.zeros(2), (4,))  # noqa: E731
        return types.SimpleNamespace(__name__=name, video_rotary=t, temporal_rotary=t)

    return types.SimpleNamespace(
        dense=blocks("engine.dense"),
        moe=blocks(
            "engine.moe", MLP=MLP, MoE=MoE,
            gather_sequence=lambda x, c, g: x, reduce_scatter_sequence=lambda x, c, g: x,
        ),
        layers=types.SimpleNamespace(GatedMLP=GatedMLP),
        dense_backbone=tables(Model.__module__),
        moe_backbone=tables("engine.moe_backbone"),
    )  # fmt: skip


def kernels(shift=0.0, moe=False):
    def attention(q, k, v):
        out = F.scaled_dot_product_attention(*(t.transpose(0, 1)[None].float() for t in (q, k, v)))
        return (out[0].transpose(0, 1) + shift).to(q.dtype)

    def norm(x, w, mini):
        y = F.rms_norm(x.float(), (x.shape[-1],), None, eps=1e-6).to(x.dtype)
        return y if w is None else y * w

    table = lambda *a, **kw: (torch.ones(2), torch.zeros(2), (4,))  # noqa: E731
    extra = {}
    if moe:
        extra = {
            "router": lambda x, p, g: F.linear(x.float(), p.float()) @ g.float().t(),
            "route": lambda lo, b, k: (torch.ones(len(lo), k), lo.topk(k, -1).indices),
            "experts": lambda x, a, b, w, i: x * 2,
        }
    return sa.StrictKernels(
        attention=attention,
        linear=lambda x, w, b: F.linear(x, w, b) + shift,
        swiglu_mlp=lambda x, a, b: F.linear(
            (lambda g, u: (F.silu(g.float()) * u.float()).to(x.dtype))(
                *F.linear(x, a).chunk(2, -1)
            ),
            b,
        ),  # fmt: skip
        gelu_mlp=lambda x, a, b: F.linear(F.gelu(F.linear(x, a)), b),
        norm=norm,
        rotate=lambda x, p, **kw: x,
        video_rotary=table,
        temporal_rotary=table,
        **extra,
    )


def x(rows=5, dim=256, seed=0):
    return torch.randn(rows, dim, generator=torch.Generator().manual_seed(seed)).to(BF)


def run(model, eng, arm):
    h = model.block.norm(x())
    q = model.block.x_qkv(h).view(5, 3, 2, 128)
    a = eng.dense.sage_attention(q[None, :, 0], q[None, :, 1], q[None, :, 2])
    return model.block.x_mlp(model.block.norm(a[0].flatten(1)))


def test_every_site_is_dispatched_and_nested_calls_count_once():
    eng, model, arm = engine(), Model(GatedMLP(256, 64)), sa.Arm(mode="strict")
    want = run(model, eng, arm)
    patched = sa.install(model, eng, arm, kernels())
    assert torch.equal(run(model, eng, arm), want)
    assert arm.calls == {"norm": 2, "linear": 1, "attention": 1, "mlp": 1}
    assert "mlp:block.x_mlp" in patched and "qk_norm:block.q_layernorm" in patched
    assert not any("linear_fc1" in p for p in patched)  # claimed by the MLP site


def test_shadow_measures_each_family_and_returns_the_strict_bytes():
    eng, model = engine(noise=0.25), Model(GatedMLP(256, 64))
    arm = sa.Arm(mode="shadow", current=("backbone", 3))
    sa.install(model, eng, arm, kernels())
    q = x(5, 256).view(5, 2, 128)[None]
    out = eng.dense.flash_attn_func(q, q, q)
    assert torch.equal(out[0], kernels().attention(q[0], q[0], q[0]))
    model.block.x_qkv(x())
    rows = {r["family"]: r for r in arm.report()["distances"]}
    assert rows["attention"]["index"] == 3 and 0.2 < rows["attention"]["max_abs"] < 0.3
    assert rows["linear"]["max_abs"] == 0.0 and rows["linear"]["min_equal_fraction"] == 1.0


def test_native_mode_changes_nothing_and_needs_no_kernels():
    eng, model, arm = engine(noise=0.5), Model(GatedMLP(256, 64)), sa.Arm(mode="native")
    want = run(model, eng, arm)
    sa.install(model, eng, arm, None)
    assert torch.equal(run(model, eng, arm), want)
    with pytest.raises(sa.ArmError, match="kernel set"):
        sa.install(Model(GatedMLP(256, 64)), engine(), sa.Arm(mode="strict"), None)


def test_unknown_weight_owner_and_dtype_are_refused():
    model = Model(GatedMLP(256, 64))
    model.block.extra = Int8Linear()
    with pytest.raises(sa.ArmError, match="Int8Linear"):
        sa.install(model, engine(), sa.Arm(), kernels())
    model = Model(GatedMLP(256, 64))
    model.block.x_qkv = nn.Linear(256, 768, bias=False)
    with pytest.raises(sa.ArmError, match="BF16"):
        sa.install(model, engine(), sa.Arm(), kernels())


def test_unsupported_attention_calls_are_refused():
    eng, arm = engine(), sa.Arm()
    sa.install(Model(GatedMLP(256, 64)), eng, arm, kernels())
    q = x(5, 256).view(1, 5, 2, 128)
    with pytest.raises(sa.ArmError, match="causal"):
        eng.dense.flash_attn_func(q, q, q, causal=True)
    with pytest.raises(sa.ArmError, match="layout"):
        eng.dense.sage_attention(q, q, q, tensor_layout="HND")
    with pytest.raises(sa.ArmError, match="sm_scale"):
        eng.dense.sage_attention(q, q, q, sm_scale=0.5)
    with pytest.raises(sa.ArmError, match="one problem"):
        eng.dense.sage_attention(torch.cat((q, q)), torch.cat((q, q)), torch.cat((q, q)))
    assert arm.depth == 0  # a refused call leaves the dispatcher usable


def test_a_kernel_calling_back_into_the_engine_is_refused():
    arm = sa.Arm(mode="strict")
    inner = arm.site("linear", lambda v: v, lambda v: v)
    outer = arm.site("mlp", lambda v: v, lambda v: inner(v))
    with pytest.raises(sa.ArmError, match="called back"):
        outer(torch.ones(2))


def test_moe_and_editing_targets_share_one_strict_path():
    model = Model(MoE(256, 6, 16, 2))
    eng = engine()
    eng.dense_backbone.__name__ = "engine.dense_backbone"
    eng.moe_backbone.__name__ = Model.__module__
    arm = sa.Arm(mode="shadow")
    sa.install(model, eng, arm, kernels(moe=True))
    h = x()
    assert torch.equal(model.block.x_mlp(h), h * 2)
    assert torch.equal(model.block.x_mlp.editing_targets(h, (5,)), h * 2)
    assert arm.calls == {"moe": 2} and arm.report()["distances"][0]["max_abs"] == 0.0
    with pytest.raises(sa.ArmError, match="MoE"):
        sa.install(Model(MoE(256, 6, 16, 2)), eng, sa.Arm(), kernels())


def test_audit_names_numeric_work_outside_the_sites():
    arm = sa.Arm(mode="strict")
    site = arm.site("linear", lambda v: v, lambda v: v @ v.t())
    audit, v = sa.Audit(arm), torch.ones(3, 3)
    with audit:
        site(v) + 1
    assert audit.report()["not_allowed"] == []
    with audit:
        (v @ v).sum()
    assert audit.report()["not_allowed"] == ["mm", "sum"]


def test_rank_tree_sum_order_and_size():
    parts = [torch.tensor([v]) for v in (1e8, 1.0, -1e8, 1.0)]
    want = (parts[0] + parts[1]) + (parts[2] + parts[3])
    assert torch.equal(sa.rank_tree_sum(parts), want)
    with pytest.raises(sa.ArmError, match="power-of-two"):
        sa.rank_tree_sum(parts[:3])


def _reduce_worker(rank, port, queue):
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    dist.init_process_group("gloo", rank=rank, world_size=4)
    counts = (3, 3, 2, 2)
    full = [torch.randn(10, 6, generator=torch.Generator().manual_seed(r)) for r in range(4)]
    want = sa.rank_tree_sum(full)
    start = sum(counts[:rank])
    group = dist.group.WORLD
    got = sa.ordered_reduce_scatter(full[rank], counts, group)
    ok = torch.equal(got, want[start : start + counts[rank]])
    ok &= torch.equal(sa.ordered_all_reduce(full[rank], group), want)
    # a row's bytes do not depend on the rows sent with it
    alone = sa.ordered_reduce_scatter(full[rank][:4], (1, 1, 1, 1), group)
    ok &= torch.equal(alone, want[rank : rank + 1])
    queue.put(bool(ok))
    dist.destroy_process_group()


def test_ordered_collectives_match_the_tree_on_four_ranks():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    ctx = mp.get_context("spawn")
    queue = ctx.Queue()
    procs = [ctx.Process(target=_reduce_worker, args=(r, port, queue)) for r in range(4)]
    [p.start() for p in procs]
    results = [queue.get(timeout=90) for _ in procs]
    [p.join() for p in procs]
    assert results == [True] * 4


def test_eager_editing_view_only_hides_the_backend_name():
    mod = types.SimpleNamespace(dist=dist)
    sa.disable_editing_graph(mod)
    assert mod.dist.get_backend(None) == "eager" and mod.dist.ProcessGroup is dist.ProcessGroup


def test_merging_takes_the_worst_rank_and_the_steady_calls():
    def rank(scale):
        arm = sa.Arm()
        for i in range(4):
            d = arm.distances.setdefault(("norm", ("backbone", i)), sa.Distance())
            d.add(torch.ones(2) * (1 + scale * i), torch.ones(2))
        rep = arm.report()
        rep["operator_ms"] = [
            {"role": "backbone", "index": i, "norm": scale * (100 if i < 2 else i)}
            for i in range(4)
        ]
        return rep

    ranks = [rank(0.1), rank(0.2)]
    merged = sa.merge_distances(ranks)
    assert merged["families"]["norm"]["max_abs"] == pytest.approx(0.6)
    assert merged["families"]["norm"]["calls"] == 8 and len(merged["per_engine_call"]) == 4
    # mean of 0.1 * (2, 3) and 0.2 * (2, 3): the warm-up calls are left out
    assert sa.merge_operator_ms(ranks, warmup=2)["norm"] == pytest.approx(0.375)


def test_shadow_sees_a_single_bit():
    arm = sa.Arm(mode="shadow")

    def off_by_one_bit(v):
        out = v.clone()
        out.view(torch.int16)[3, 7] += 1
        return out

    arm.site("linear", lambda v: v, off_by_one_bit)(x())
    row = arm.report()["distances"][0]
    assert row["max_abs"] > 0 and row["min_equal_fraction"] == 1 - 1 / x().numel()
