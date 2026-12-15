# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Kimi-K3.1 DSA top-k ablation harness (RFC #924 item 47) on a small fixture, plus one
full-size (8K tokens, top-2048) run of the strict and invariance rows.

Needs SM90, the pinned DeepGEMM (``pip install -e ".[dsv4]"``; CUDA_HOME at CUDA 12.8+ for its
JIT) and the CUDA extension with ``stable_topk`` and ``topk_divergence``.
"""

from __future__ import annotations

import pytest
import torch

from rl_engine.ops.attention import dsa_topk_ablation as abl

_OK, _WHY = abl.harness_available()

pytestmark = [
    pytest.mark.ws1,
    pytest.mark.cuda_only,
    pytest.mark.skipif(not _OK, reason=_WHY or "ok"),
]

SMALL = abl.AblationConfig(
    layouts={"long": (3000,), "packed": (1800, 700, 900)}, top_k=256, chunk=512, relevant_frac=0.06
)


@pytest.fixture(scope="module")
def small():
    return abl.run_ablation(SMALL)


@pytest.mark.parametrize("layout", ["long", "packed"])
@pytest.mark.parametrize("row", ["A0", "C0", "C1", "C2"])
def test_strict_and_invariance_rows_are_bitwise(small, layout, row):
    rep = small[layout]["rows"][row]
    assert rep["bitwise_equal"], rep
    assert rep["first_divergent_token"] is None
    assert rep.get("out_max_abs", 0.0) == 0.0
    assert abl.check_row(row, rep, small[layout]["meta"]) == []


@pytest.mark.parametrize("layout", ["long", "packed"])
def test_fixture_has_relu_ties_at_the_cutoff(small, layout):
    meta = small[layout]["meta"]
    assert meta["zero_score_frac"] > 0.5
    assert meta["selectable_queries"] > 0
    assert meta["tie_at_cutoff_frac"] > 0.3
    assert meta["decode_tokens"] >= len(meta["lengths"])


@pytest.mark.parametrize("layout", ["long", "packed"])
def test_a1_indexer_precision_drift_signature(small, layout):
    rep = small[layout]["rows"]["A1"]
    assert abl.check_row("A1", rep, small[layout]["meta"]) == []
    assert rep["set_diff_frac"] > 0 and rep["out_max_abs"] > 0
    ft = rep["first_divergent_token"]
    assert ft["key_a"] != ft["key_b"] or ft["keys_only_in_a"] or ft["keys_only_in_b"]


@pytest.mark.parametrize("layout", ["long", "packed"])
def test_a2_tie_order_drift_signature(small, layout):
    rep = small[layout]["rows"]["A2"]
    assert abl.check_row("A2", rep, small[layout]["meta"]) == []
    assert rep["set_diff_frac_selectable"] > 0.3
    assert rep["cutoff_gap"]["n"] > 0 and rep["cutoff_gap"]["tie_frac"] > 0.9  # flips are ties
    assert rep["first_divergent_token"]["rank"] >= 0


@pytest.mark.parametrize("layout", ["long", "packed"])
def test_a4_gather_order_changes_bits_not_the_set(small, layout):
    rep = small[layout]["rows"]["A4"]
    assert abl.check_row("A4", rep, small[layout]["meta"]) == []
    assert rep["set_diff_frac"] == 0 and rep["order_diff_frac"] > 0.5
    assert 0 < rep["out_max_abs"] < 1e-3  # FP32 rounding only


@pytest.mark.parametrize("layout", ["long", "packed"])
def test_a3_rows_report_and_are_internally_consistent(small, layout):
    a3a = small[layout]["rows"]["A3a"]
    dec = a3a["parts"]["decode_paged_vs_prefill"]
    assert dec["queries"] == small[layout]["meta"]["decode_tokens"]
    assert dec["logit_mismatch_entries"] >= 0
    # logits equal bit for bit => the indices are equal (the converse need not hold)
    if dec["logit_mismatch_entries"] == 0:
        assert dec["bitwise_equal"]
    assert "prefix_hit_vs_recompute" in small[layout]["rows"]["A3b"]["parts"]


def test_run_reports_first_divergence_consistently(small):
    for layout in small.values():
        for rep in layout["rows"].values():
            ft = rep["first_divergent_token"]
            assert (ft is None) == rep["bitwise_equal"] or "out_max_abs" in rep
            if ft is not None:
                assert 0 <= ft["position_in_sequence"] < max(layout["meta"]["lengths"])


def test_locator_impls_agree_inside_the_harness():
    cfg = abl.AblationConfig(layouts={"long": (1200,)}, top_k=128, chunk=400)
    fx = abl.build_fixture(cfg, "long")
    run = abl.Ablation(fx)
    native = abl.select_torch_topk(fx, run.s_fp8)
    a = abl.compare_indices(fx, run.idx_train, native, impl="cuda")
    b = abl.compare_indices(fx, run.idx_train, native, impl="torch")
    assert a == b and not a["bitwise_equal"]


def test_native_topk_prefers_smaller_index_and_stable_the_larger():
    s = torch.zeros(1, 6, device="cuda")
    starts = torch.zeros(1, dtype=torch.int32, device="cuda")
    ends = torch.full((1,), 6, dtype=torch.int32, device="cuda")
    native = abl.torch_topk_select(s, starts, ends, 3)
    from rl_engine.contracts.operators.dsa_topk import DSATopKContract
    from rl_engine.ops.attention.dsa_topk import dsa_topk_select

    strict = dsa_topk_select(s, starts, ends, contract=DSATopKContract(top_k=3))
    assert strict.tolist() == [[5, 4, 3]]
    assert sorted(native.tolist()[0]) != sorted(strict.tolist()[0])  # all-equal row: tie rule


def test_reference_attention_is_batch_invariant_and_order_sensitive():
    gen = torch.Generator(device="cuda").manual_seed(0)
    t, k = 96, 300
    q = torch.randn(t, 2, 64, generator=gen, device="cuda")
    kv = torch.randn(t, 64, generator=gen, device="cuda")
    idx = torch.stack(
        [torch.randperm(t, generator=gen, device="cuda")[: min(k, t)] for _ in range(t)]
    )
    idx = idx.int()
    ref = abl.reference_sparse_attention(q, kv, idx, chunk=16)
    assert torch.equal(ref, abl.reference_sparse_attention(q, kv, idx, chunk=40))
    assert torch.equal(ref, abl.reference_sparse_attention(q, kv, idx, chunk=16))
    shuffled = idx[:, torch.randperm(idx.shape[1], generator=gen, device="cuda")].contiguous()
    flipped = abl.reference_sparse_attention(q, kv, shuffled, chunk=16)
    assert not torch.equal(ref, flipped) and (ref - flipped).abs().max() < 1e-4
    padded = torch.cat([idx, torch.full((t, 5), -1, dtype=torch.int32, device="cuda")], 1)
    assert torch.allclose(ref, abl.reference_sparse_attention(q, kv, padded), atol=1e-5)


def test_fail_closed():
    with pytest.raises(ValueError):
        abl.AblationConfig(layouts={}).validate()
    with pytest.raises(ValueError):
        abl.AblationConfig(layouts={"x": (0,)}).validate()
    with pytest.raises(ValueError):
        abl.AblationConfig(top_k=0).validate()
    with pytest.raises(ValueError):
        abl.AblationConfig(top_k=4096).validate()
    with pytest.raises(ValueError):
        abl.AblationConfig(decode_frac=1.0).validate()
    with pytest.raises(ValueError):
        abl.run_ablation(SMALL, layouts=("nope",))
    with pytest.raises(ValueError):
        abl.run_ablation(SMALL, rows=("A9",))


def test_check_row_flags_wrong_signatures():
    meta = {"selectable_queries": 10}
    bit = {"bitwise_equal": False, "first_divergent_token": {"query": 1}}
    assert abl.check_row("A0", bit, meta)
    assert abl.check_row("C0", {"bitwise_equal": True, "out_max_abs": 1e-9}, meta)
    none = {"bitwise_equal": True, "first_divergent_token": None, "set_diff_frac": 0.0}
    assert abl.check_row("A1", none, meta)
    assert abl.check_row("A2", none, meta)
    assert abl.check_row("A4", none, meta)


def test_unavailable_deepgemm_fails_closed(monkeypatch):
    monkeypatch.setattr(abl, "harness_available", lambda: (False, "DeepGEMM unavailable: test"))
    with pytest.raises(RuntimeError, match="DeepGEMM unavailable"):
        abl.run_ablation(SMALL)


def test_full_size_strict_and_invariance_rows():
    """8192 tokens, top-2048, 32 x 128: the shapes of the RFC."""
    cfg = abl.AblationConfig(layouts={"long": (8192,)})
    res = abl.run_ablation(cfg, rows=("A0", "A2", "C1"))["long"]
    for row in ("A0", "C1"):
        assert res["rows"][row]["bitwise_equal"], res["rows"][row]
    a2 = res["rows"]["A2"]
    assert a2["set_diff_frac_selectable"] > 0.5 and res["meta"]["zero_score_frac"] > 0.5
    assert a2["first_divergent_token"]["key_a"] != a2["first_divergent_token"]["key_b"]


def test_c0_small_layout():
    config = abl.AblationConfig(layouts={"tiny": (512,)}, top_k=128, chunk=256)
    result = abl.run_ablation(config)
    assert result["tiny"]["rows"]["C0"]["bitwise_equal"]
