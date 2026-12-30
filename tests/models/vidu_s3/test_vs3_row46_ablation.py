# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""RFC #1015 row 46: Sage reference backend and drift report assembly (CPU)."""

from __future__ import annotations

import math
import types

import pytest
import torch

from benchmarks.vidu_s3 import native_rlkernel_arm as arm
from benchmarks.vidu_s3 import row46_attention_ablation_gate as g
from benchmarks.vidu_s3.sage_reference import attention_fp64
from rl_engine.reference.vidu_s3 import ops


def qkv(lq=37, ls=301, h=4, d=64, seed=0):
    gen = torch.Generator().manual_seed(seed)
    mk = lambda n: (torch.randn(n, h, d, generator=gen) * 2).to(torch.bfloat16)  # noqa: E731
    return mk(lq), mk(ls), mk(ls)


def test_sage_ref_is_close_to_exact_but_not_equal_and_deterministic():
    q, k, v = qkv()
    out = arm.sage_ref_attention(q, k, v)
    again = arm.sage_ref_attention(q, k, v)
    exact = attention_fp64(q[None], k[None], v[None])[0].float()
    golden = ops.attention(q, k, v).float()
    assert out.dtype == q.dtype and torch.equal(out, again)
    rel = lambda a, b: float((a.float() - b).norm() / b.norm())  # noqa: E731
    assert 0 < rel(out, exact) < 0.1  # quantisation error: nonzero, small
    assert rel(golden, exact) < rel(out, exact)  # BF16-input fp32 attention is closer to exact


def test_sage_ref_depends_on_the_whole_sequence_unlike_the_golden():
    q, k, v = qkv()
    full = arm.sage_ref_attention(q, k, v)
    half = arm.sage_ref_attention(q[:16], k, v)
    # Q scales belong to 16-row windows: rows 0..15 quantise the same alone or in the batch
    assert torch.allclose(full[:16].float(), half.float(), atol=2e-2)
    k2 = k.clone()
    k2[200:] += 1.0  # changes the K mean and the K window scales for every row
    assert not torch.equal(arm.sage_ref_attention(q, k2, v)[:16], full[:16])
    # the golden's rows only see their own query row
    assert torch.equal(ops.attention(q, k, v)[:16], ops.attention(q[:16], k, v))


def test_sage_ref_installs_without_row_tiling():
    mod = types.SimpleNamespace(
        __name__="engine.transformer.modules.dense",
        sage_attention=lambda q, k, v, *, tensor_layout="NHD": q,
        flash_attn_func=lambda q, k, v, causal=False: q,
    )
    stats = arm.ArmStats()
    arm.install([mod], arm.sage_ref_attention, stats)
    q, k, v = (t[None] for t in qkv(lq=5, ls=40))
    out = mod.flash_attn_func(q, k, v)
    assert out.shape == q.shape and torch.equal(out[0], arm.sage_ref_attention(q[0], k[0], v[0]))


def test_drift_helpers():
    ref = torch.randn(50, 8)
    assert g.drift(ref, ref) == {"rel_l2": 0.0, "max_abs": 0.0, "equal_fraction": 1.0}
    d = g.drift(ref, ref + 0.1)
    assert d["max_abs"] == pytest.approx(0.1, abs=1e-6) and 0 < d["rel_l2"] < 1
    assert math.isinf(g.psnr(ref, ref)) and g.psnr(ref, ref + 0.1) > 20
    assert g.psnr(ref * 0, ref * 0 + 0.1) == pytest.approx(20.0, abs=1e-3)
    s = g.series_stats([1.0, 1.0, 2.0, 2.0, 4.0, 4.0])
    assert s["late_over_early"] == 4.0 and s["max"] == 4.0


def test_drift_never_reports_an_undefined_distance_as_zero():
    zero, one, nan = torch.zeros(4), torch.ones(4), torch.full((4,), math.nan)
    assert g.drift(zero, zero)["rel_l2"] == 0.0
    for ref, x in ((zero, one), (one, nan), (nan, one)):
        assert g.drift(ref, x)["rel_l2"] == math.inf


def rep(arm_name="golden", finite=True, calls=1, cons=None):
    r = {
        "outputs": {"backbone": {"calls": calls}, "refiner": {"calls": 1}, "decode": {"calls": 1}},
        "finite": finite,
        "env": {"torch": "2.11", "gpu": "B200", "capability": [10, 0], "attention_path": "x"},
        "latency": {"backbone": {"steady": {"count": 6, "p50": 0.3}}},
        "arm": {"name": arm_name},
    }
    if cons is not None:
        r["arm"]["consistency"] = cons
    return r


def drifts(ok=True):
    side = {
        "per_call": [{"rel_l2": 0.01 if ok else math.nan, "max_abs": 0.1, "equal_fraction": 0.5}]
    }
    d = {"backbone": side, "refiner": side, "decode": {"psnr_db": [40.0], "min_psnr_db": 40.0}}
    return {"native_vs_golden": d, "sage_ref_vs_golden": d, "sage_ref_vs_native": d}


def build(**kw):
    reports = {k: rep() for k in ("native", "golden", "sage_ref")}
    reports["sage_ref_shadow"] = rep(cons=kw.pop("cons", [{"max_rel_l2": 0.01}]))
    if "calls" in kw:
        reports["sage_ref"] = rep(calls=kw.pop("calls"))
    return g.build_report(reports, kw.pop("repeats", True), kw.pop("d", drifts()), 0.25)


def test_a_clean_ablation_passes_and_lists_what_is_not_covered():
    out = build()
    assert out["pass"], [c for c in out["checks"] if not c["pass"]]
    assert any("Sparge" in n for n in out["not_covered"]) and any(
        "reward" in n for n in out["not_covered"]
    )


def test_each_gate_fails_for_its_own_reason():
    failing = lambda o: {c["name"] for c in o["checks"] if not c["pass"]}  # noqa: E731
    assert failing(build(repeats=False)) == {"sage_ref_repeats_bitwise"}
    assert failing(build(calls=2)) == {"same_engine_call_sequence"}
    assert failing(build(cons=[{"max_rel_l2": 0.9}])) == {
        "sage_ref_attention_distance_to_native_within_bound"
    }
    assert failing(build(d=drifts(ok=False))) == {"drift_finite"}


def test_drift_series_must_cover_every_engine_call():
    failing = lambda o: {c["name"] for c in o["checks"] if not c["pass"]}  # noqa: E731
    empty = {role: [] for role in g.ROLES}
    nothing_saved = {k: g.compare_arms(empty, empty) for k in drifts()}
    assert failing(build(d=nothing_saved)) == {"drift_series_complete"}
    short = drifts()
    short["native_vs_golden"] = {**short["native_vs_golden"], "decode": {"psnr_db": []}}
    assert failing(build(d=short)) == {"drift_series_complete"}
    unequal = drifts()
    unequal["native_vs_golden"] = {
        **unequal["native_vs_golden"],
        "refiner": {"error": "8 vs 7 outputs"},
    }
    assert failing(build(d=unequal)) == {"drift_series_complete"}


def test_not_covered_depends_on_the_native_kernel():
    has_sage = lambda o: any("real SageAttention" in n for n in o["not_covered"])  # noqa: E731
    assert has_sage(build())  # the native kernel of this synthetic report is not Sage
    reports = {k: rep() for k in ("native", "golden", "sage_ref")}
    reports["sage_ref_shadow"] = rep(cons=[{"max_rel_l2": 0.01}])
    reports["native"]["env"]["attention_path"] = "sageattn_qk_int8_pv_fp8_cuda_sm90"
    assert not has_sage(g.build_report(reports, True, drifts(), 0.25))
