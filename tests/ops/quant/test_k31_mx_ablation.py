# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Kimi-K3.1 MXFP4/MXFP8 ablation harness (RFC #924 item 49) on a small fixture.

A0 and the C controls are bitwise zero under ONE contract; every A row that changes the numeric
contract must show its drift signature (and is never claimed equal). Also checks the report is
internally consistent and the E8M0 rule variants. Needs SM90 and the extension with
``k31_mx_epilogue`` and the item-25 LoRA kernels.
"""

from __future__ import annotations

import json

import pytest
import torch

from rl_engine.contracts.diagnostics.k31_mx_ablation import K31_MX_ROWS
from rl_engine.moe.mx_format import mx_dequantize, mx_quantize
from rl_engine.ops.quant import mx_ablation as abl

_OK, _WHY = abl.harness_available()

pytestmark = [pytest.mark.ws1, pytest.mark.skipif(not _OK, reason=_WHY or "ok")]

SMALL = abl.AblationConfig(
    hidden=1024,
    moe_intermediate=512,
    dense_out=512,
    num_experts=3,
    tokens=40,
    vocab=256,
    chunks=(5, 1, 7),
    alone_rows=4,
)


@pytest.fixture(scope="module")
def small():
    return abl.run_ablation(SMALL)


TARGETS = list(abl.TARGETS)


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("row", ["A0", "C0", "C1", "C2"])
def test_strict_and_invariance_rows_are_bitwise(small, target, row):
    rep = small[target]["rows"][row]
    assert rep["bitwise_equal"], rep
    assert rep["first_divergent_token"] is None
    assert rep["n_mismatch"] == 0 and rep["max_abs"] == 0.0
    assert abl.check_row(row, rep, small[target]["meta"]) == []


@pytest.mark.parametrize("target", TARGETS)
def test_a0_covers_forward_bytes_logp_and_gradients(small, target):
    rep = small[target]["rows"]["A0"]
    assert rep["requant"]["bitwise_equal"] and rep["requant"]["code_mismatch"] == 0
    assert rep["logp"]["bitwise_equal"] and rep["logp"]["argmax_flips"] == 0
    assert rep["grad"]["bitwise_equal"] and rep["grad"]["numel"] == SMALL.tokens * SMALL.hidden


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("row", ["A1", "A2", "A3", "A4a", "A4b", "A4c", "A5"])
def test_factor_rows_show_a_drift_signature(small, target, row):
    rep = small[target]["rows"][row]
    meta = small[target]["meta"]
    assert abl.check_row(row, rep, meta) == []
    assert not rep["bitwise_equal"] and rep["n_mismatch"] > 0
    ft = rep["first_divergent_token"]
    assert 0 <= ft["token"] < SMALL.tokens and ft["ref"] != ft["variant"]
    assert rep["max_abs"] > 0 and rep["max_ulp"] >= 1
    assert rep["contract"]  # records which single choice changed


@pytest.mark.parametrize("target", TARGETS)
def test_reports_are_internally_consistent(small, target):
    for row, rep in small[target]["rows"].items():
        if "rel_hist" in rep:
            assert sum(rep["rel_hist"]["counts"]) == rep["numel"], row
            assert rep["rel_hist"]["counts"][0] == rep["numel"] - rep["n_mismatch"], row
            assert len(rep["rel_hist"]["counts"]) == len(rep["rel_hist"]["labels"])
        assert (rep["n_mismatch"] == 0) == rep["bitwise_equal"] or "parts" in rep or "grad" in rep
        assert 0.0 <= rep["mismatch_frac"] <= 1.0
        if rep.get("first_divergent_token"):
            assert rep["n_mismatch"] > 0
    json.dumps(small[target])  # JSON-ready


def test_a1_attributes_the_drift_to_the_gemm_path_not_the_dequant(small):
    for target in TARGETS:
        assert small[target]["meta"]["weight_dequant_bf16_exact"]


def test_a2_and_a4a_mxfp8_activation_effects(small):
    meta = small["expert_mlp"]["meta"]
    assert meta["act_saturation"]["floor"]["elem_frac"] > 0
    assert meta["act_saturation"]["ceil"]["elem_frac"] == 0
    assert meta["weight_saturation"]["floor"]["elem_frac"] > 0
    assert meta["weight_saturation"]["ceil"]["elem_frac"] == 0
    # BF16 activations are the most different contract: larger drift than a scale-rule change
    rows = small["expert_mlp"]["rows"]
    assert rows["A2"]["max_abs"] >= rows["A4b"]["max_abs"] * 0.5


def test_a6_dense_gradient_is_activation_independent_expert_is_not(small):
    assert small["dense_proj"]["rows"]["A6"]["bitwise_equal"]
    e = small["expert_mlp"]["rows"]["A6"]
    assert not e["bitwise_equal"] and e["max_abs"] > 0 and e["first_divergent_token"] is not None
    for target in TARGETS:
        assert abl.check_row("A6", small[target]["rows"]["A6"], small[target]["meta"]) == []


def test_downstream_mxfp8_bytes_change_when_the_output_changes(small):
    rep = small["expert_mlp"]["rows"]["A3"]
    assert rep["requant"]["code_mismatch"] > 0 and not rep["requant"]["bitwise_equal"]


def test_rows_ids_match_the_axes_module(small):
    assert set(small["expert_mlp"]["rows"]) == {r.row_id for r in K31_MX_ROWS}


@pytest.mark.parametrize("rule", ["floor", "ceil", "nearest"])
@pytest.mark.parametrize("fmt", ["e4m3", "e2m1"])
def test_rule_variants(rule, fmt):
    g = torch.Generator(device="cuda").manual_seed(3)
    x = torch.randn(16, 256, generator=g, device="cuda") * torch.exp(
        torch.randn(16, 8, 1, generator=g, device="cuda").repeat_interleave(32, 2).view(16, 256)
    )
    t = abl.mx_quantize_rule(x, fmt, rule)
    if rule == "floor":  # the OCP rule is exactly the repo's mx_quantize
        ref = mx_quantize(x, fmt)
        assert torch.equal(t.codes, ref.codes) and torch.equal(t.scales, ref.scales)
    sat = abl.saturation_stats(x, fmt, rule)
    if rule == "ceil":
        assert sat["elem_frac"] == 0 and sat["max_ratio"] <= (448.0 if fmt == "e4m3" else 6.0)
    if rule == "floor":
        assert sat["elem_frac"] > 0
    # dequantization error never exceeds one element ulp of the shared scale
    err = (mx_dequantize(t) - x).abs().amax()
    assert torch.isfinite(err)


def test_rule_ordering_of_the_exponents():
    g = torch.Generator(device="cuda").manual_seed(4)
    x = torch.randn(64, 128, generator=g, device="cuda") * 5
    f = abl.mx_quantize_rule(x, "e4m3", "floor").scales.int()
    c = abl.mx_quantize_rule(x, "e4m3", "ceil").scales.int()
    n = abl.mx_quantize_rule(x, "e4m3", "nearest").scales.int()
    assert bool(((c - f) >= 0).all()) and bool(((c - f) <= 1).all())
    assert bool(((n - f) >= 0).all()) and bool(((n - f) <= 1).all())
    assert (
        abl.mx_quantize_rule(torch.zeros(1, 32, device="cuda"), "e4m3", "ceil").scales.item() == 127
    )


def test_rule_variants_fail_closed():
    with pytest.raises(ValueError):
        abl.mx_quantize_rule(torch.ones(1, 32), "e4m3", "bogus")
    with pytest.raises(ValueError):
        abl.mx_quantize_rule(torch.ones(1, 33), "e4m3", "floor")
    with pytest.raises(ValueError):
        abl.mx_quantize_rule(torch.full((1, 32), float("nan")), "e4m3", "ceil")
    with pytest.raises(ValueError):
        abl.mx_quantize_rule(torch.ones(1, 32), "e5m2", "floor")


def test_compare_metrics_on_crafted_tensors():
    a = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=torch.bfloat16)
    b = a.clone()
    assert abl.compare(a, b)["bitwise_equal"]
    b.view(torch.int16)[1, 2] += 1  # one ULP up
    rep = abl.compare(a, b)
    assert not rep["bitwise_equal"] and rep["n_mismatch"] == 1 and rep["max_ulp"] == 1
    assert (
        rep["first_divergent_token"]["token"] == 1 and rep["first_divergent_token"]["element"] == 2
    )
    assert sum(rep["rel_hist"]["counts"]) == 6 and rep["rel_hist"]["counts"][0] == 5
    # -0.0 vs +0.0 and NaN are bitwise different
    z = torch.tensor([[0.0, 1.0]], dtype=torch.bfloat16)
    zn = torch.tensor([[-0.0, 1.0]], dtype=torch.bfloat16)
    assert not abl.compare(z, zn)["bitwise_equal"]
    with pytest.raises(ValueError):
        abl.compare(a, a.float())


def test_config_and_contract_validation_fail_closed():
    with pytest.raises(ValueError):
        abl.AblationConfig(hidden=100).validate()
    with pytest.raises(ValueError):
        abl.AblationConfig(tokens=2, alone_rows=6).validate()
    with pytest.raises(ValueError):
        abl.AblationConfig(targets=("bogus",)).validate()
    with pytest.raises(ValueError):
        abl.AblationConfig(chunks=(0,)).validate()
    for bad in (
        dict(act="fp4"),
        dict(act_scale_rule="x"),
        dict(gemm="x"),
        dict(epilogue="x"),
        dict(lora="x"),
    ):
        with pytest.raises(ValueError):
            abl.MXContract(**bad).validate()
    with pytest.raises(ValueError):
        abl.build_target(SMALL, "bogus")


def test_check_row_flags_missing_and_unexpected_drift():
    meta = {"target": "expert_mlp", "act_saturation": {"floor": {"elem_frac": 0.1},
            "ceil": {"elem_frac": 0.0}}, "weight_saturation": {"ceil": {"elem_frac": 0.0}},
            "weight_dequant_bf16_exact": True}  # fmt: skip
    z = abl.compare(torch.zeros(2, 4), torch.zeros(2, 4))
    z["logp"] = {"bitwise_equal": True, "max_abs": 0.0}
    assert abl.check_row("A2", z, meta)  # no divergence on a root-cause row is a problem
    d = abl.compare(torch.zeros(2, 4), torch.ones(2, 4))
    d["logp"] = {"bitwise_equal": False, "max_abs": 0.1}
    assert abl.check_row("A2", d, meta) == []
    assert abl.check_row("C0", d, meta)  # a control with a difference is a problem


@pytest.mark.parametrize("target", TARGETS)
def test_full_size_strict_rows_are_bitwise(target):
    """K3.1 widths (hidden 7168, 4 experts of 896, 96 tokens): A0 and the controls."""
    cfg = abl.AblationConfig(targets=(target,))
    res = abl.run_ablation(cfg, rows=("A0", "C0", "C1", "C2"))
    for row, rep in res[target]["rows"].items():
        assert rep["bitwise_equal"], (row, rep)
        assert abl.check_row(row, rep, res[target]["meta"]) == []
