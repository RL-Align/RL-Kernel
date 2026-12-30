# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""RFC #1015 row 55: RL-Kernel attention arm for the released engine (CPU, fake engine modules)."""

from __future__ import annotations

import types

import pytest
import torch

from benchmarks.vidu_s3 import native_rlkernel_arm as arm
from rl_engine.reference.vidu_s3 import ops


def fake_engine(noise: float = 0.0):
    """A module with the engine's two attention names; 'native' is ops.attention plus noise."""

    def native_attn(q, k, v):
        return ops.attention(q, k, v) + noise

    def sage_attention(q, k, v, *, tensor_layout="NHD"):
        if tensor_layout == "HND":
            q, k, v = (t.transpose(1, 2) for t in (q, k, v))
        out = torch.stack([native_attn(q[b], k[b], v[b]) for b in range(q.shape[0])])
        return out.transpose(1, 2) if tensor_layout == "HND" else out

    def flash_attn_func(q, k, v, causal=False):
        assert not causal
        return torch.stack([native_attn(q[b], k[b], v[b]) for b in range(q.shape[0])])

    return types.SimpleNamespace(
        __name__="engine.transformer.modules.dense",
        sage_attention=sage_attention,
        flash_attn_func=flash_attn_func,
    )


def qkv(b=1, lq=7, ls=11, h=3, d=16, seed=0, dtype=torch.bfloat16):
    g = torch.Generator().manual_seed(seed)
    mk = lambda n: torch.randn(b, n, h, d, generator=g).to(dtype)  # noqa: E731
    return mk(lq), mk(ls), mk(ls)


def test_install_patches_both_names_and_matches_the_golden(monkeypatch):
    monkeypatch.setattr(arm, "TILE", 3)  # several query tiles, last one partial
    mod, stats = fake_engine(), arm.ArmStats()
    assert arm.install([mod], ops.attention, stats) == [
        "dense.sage_attention",
        "dense.flash_attn_func",
    ]
    q, k, v = qkv()
    want = ops.attention(q[0], k[0], v[0])[None]
    assert torch.equal(mod.sage_attention(q, k, v), want)
    assert torch.equal(mod.flash_attn_func(q, k, v), want)
    assert stats.report()["calls"] == 2 and not stats.report()["shadow"]


def test_hnd_layout_round_trips():
    mod = fake_engine()
    arm.install([mod], ops.attention, arm.ArmStats())
    q, k, v = qkv()
    nhd = mod.sage_attention(q, k, v)
    hnd = mod.sage_attention(*(t.transpose(1, 2) for t in (q, k, v)), tensor_layout="HND")
    assert torch.equal(hnd.transpose(1, 2), nhd)


def test_unsupported_calls_fail_closed():
    mod = fake_engine()
    arm.install([mod], ops.attention, arm.ArmStats())
    q, k, v = qkv()
    with pytest.raises(arm.ArmError, match="causal"):
        mod.flash_attn_func(q, k, v, causal=True)
    with pytest.raises(arm.ArmError, match="unsupported arguments"):
        mod.sage_attention(q, k, v, sm_scale=0.5)
    with pytest.raises(arm.ArmError, match="layout"):
        mod.sage_attention(q, k, v, tensor_layout="XYZ")
    with pytest.raises(arm.ArmError, match="heads"):
        mod.sage_attention(q, k[:, :, :1], v[:, :, :1])
    with pytest.raises(arm.ArmError, match="no attention call site"):
        arm.install([types.SimpleNamespace(__name__="x")], ops.attention, arm.ArmStats())


def test_shadow_records_the_distance_per_engine_call():
    mod, stats = fake_engine(noise=0.25), arm.ArmStats()
    arm.install([mod], ops.attention, stats, shadow=True)
    q, k, v = qkv()
    stats.current = ("backbone", 3)
    out = mod.flash_attn_func(q, k, v)
    stats.current = ("backbone", 4)
    mod.sage_attention(q, k, v)
    rep = stats.report()
    assert rep["shadow"] and [r["index"] for r in rep["per_engine_call"]] == [3, 4]
    row = rep["per_engine_call"][0]
    assert row["calls"] == 1 and 0.2 < row["max_abs"] < 0.3 and row["mean_equal_fraction"] < 1.0
    assert out.dtype == q.dtype


def test_shadow_with_identical_kernels_reports_zero_distance():
    mod, stats = fake_engine(), arm.ArmStats()
    arm.install([mod], ops.attention, stats, shadow=True)
    q, k, v = qkv()
    mod.flash_attn_func(q, k, v)
    row = stats.report()["per_engine_call"][0]
    assert row["max_abs"] == 0.0 and row["max_rel_l2"] == 0.0 and row["mean_equal_fraction"] == 1.0


@pytest.mark.parametrize("out,ref", [(1.0, 0.0), (float("nan"), 1.0), (1.0, float("nan"))])
def test_shadow_never_reports_an_undefined_distance_as_zero(out, ref):
    b = arm.Bucket()
    b.add(torch.zeros(4), torch.zeros(4))
    assert b.max_rel_l2 == 0.0
    b.add(torch.full((4,), out), torch.full((4,), ref))
    assert b.max_rel_l2 == float("inf") and b.max_abs > 0
