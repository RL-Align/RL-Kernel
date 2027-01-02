# SPDX-License-Identifier: Apache-2.0
import copy
import gzip
import json
import os
import subprocess
import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from rl_engine.models.qwen4 import reuse_qualification as q
from rl_engine.models.qwen4.spec import OFFICIAL_FINGERPRINT, VISION_PROFILE

hopper = pytest.mark.skipif(
    torch.version.hip is not None
    or not torch.cuda.is_available()
    or torch.cuda.get_device_capability() != (9, 0),
    reason="requires one CUDA Hopper SM90 device",
)


def test_shape_catalog():
    g = q.GEOMETRY
    for key in g.keys() & OFFICIAL_FINGERPRINT.keys():
        assert g[key] == OFFICIAL_FINGERPRINT[key], key
    for key in (
        "hidden_size",
        "num_heads",
        "intermediate_size",
        "out_hidden_size",
        "spatial_merge_size",
    ):
        assert g["vision_" + key] == VISION_PROFILE[key], key
    assert g["qsa_q_gate_out_dim"] == 16 * 256 * 2 == 8192
    assert g["qsa_q_gate_kv_out_dim"] == (2 * 16 + 2 * 2) * 256 == 9216
    assert g["qsa_q_gate_kv_idx_out_dim"] == 9216 + (4 + 1) * 128 == 9856
    assert g["gdn_qkv_out_dim"] == 2 * 16 * 128 + 32 * 128 == 8192
    assert g["gdn_qkvz_out_dim"] == 8192 + 32 * 128 == 12288
    assert g["gdn_ba_out_dim"] == 32 + 32 == 64
    assert g["hc_hidden_size"] == g["hc_count"] * g["hidden_size"] == 8192
    assert g["hc_down_inject_pad_size"] == (-(256 + 4)) % 16 == 12
    assert g["hc_down_inject_padded_out_dim"] == 256 + 4 + 12 == 272
    assert g["ple_kv_out_dim"] == g["hc_hidden_size"] + g["hidden_size"] == 10240
    assert (
        g["vision_merged_hidden_size"]
        == g["vision_hidden_size"] * g["vision_spatial_merge_size"] ** 2
        == 4608
    )
    assert len(set(q.PROJECTIONS)) == 24
    assert (256, 2048) not in set(q.PROJECTIONS)
    assert {
        (2048, 64),
        (2048, 8192),
        (2048, 9216),
        (2048, 9856),
        (2048, 10240),
        (2048, 12288),
        (8192, 256),
        (256, 8192),
        (8192, 4),
        (8192, 272),
        (1152, 1152),
        (4608, 4608),
    } <= set(q.PROJECTIONS)
    gemm_mapped = set()
    for row in q.PROJECTION_MAP:
        assert row["qualified_in"] in set(q.FAMILIES)
        if row["qualified_in"] == "gemm":
            gemm_mapped.add(row["logical_shape"])
            gemm_mapped.update(row["fused_shapes"])
        elif row["entry_point"] == "mlp.shared_expert.gate_proj / up_proj":
            gemm_mapped.add(row["logical_shape"])
    assert gemm_mapped == set(q.PROJECTIONS)
    assert all(q.V % n == 0 for n in (64, 128, 256, 512)) and q.V // 64 == 3880
    assert [row["row"] for row in q.COVERAGE] == list(range(1, 17))
    assert {row["capability"] for row in q.COVERAGE if row["disposition"] == "direct_cuda"} == set(
        q.FAMILIES
    )
    assert all(row["owner"] for row in q.COVERAGE)
    assert set(q.STATUSES) == {
        "passed",
        "qualified_with_gap",
        "fail_closed_unsupported",
        "missing_binding",
    }


def test_folding_rounds_before_multiply():
    offset = torch.tensor([1 / 256], dtype=torch.bfloat16)
    scale = 1 + offset.float()
    assert q.folded_weight(offset).item() == 1
    assert (scale * 1.5).bfloat16().item() != (q.folded_weight(offset) * 1.5).item()


REPORT = Path(__file__).resolve().parents[3] / "reports/experiments/qwen4/qw4-08-h200.json.gz"


@pytest.fixture(scope="module")
def hopper_report():
    with gzip.open(REPORT, "rt") as f:
        return json.load(f)


def test_documented_timings_match_report(hopper_report):
    guide = REPORT.parents[3] / "docs/operators/qwen4-reuse-qualification.md"
    table = guide.read_text().split("### Representative H200 timings", 1)[1]
    table = table.split("## Reproduce on Hopper", 1)[0]
    cases = hopper_report["cases"]
    seen = set()
    for line in table.splitlines():
        if not line.startswith("| ") or not line[2].isdigit():
            continue
        index, _, strict, native, ratio = (v.strip() for v in line.strip("|").split("|"))
        i = int(index)
        assert i not in seen
        seen.add(i)
        timing = cases[i]["latency"]
        assert strict == f"{timing['strict_ms']:.3f}"
        assert native == f"{timing['native_ms']:.3f}"
        assert ratio == f"{timing['ratio']:.2f}×"
    assert len(seen) == 27
    assert {cases[i]["family"] for i in seen} == {case["family"] for case in cases}


def test_verdict_requires_evidence(monkeypatch, hopper_report):
    case = q.Audit("attention").case("control", {"D": 128}, "forward", "BF16")
    with pytest.raises(AssertionError):
        q.validate_case(case)
    case.update(status="unknown")
    with pytest.raises(AssertionError):
        q.validate_case(case)

    pos_zero = torch.tensor([0.0], dtype=torch.bfloat16)
    neg_zero = torch.tensor([-0.0], dtype=torch.bfloat16)
    assert torch.equal(pos_zero, neg_zero)
    assert not q.bitwise_equal(pos_zero, neg_zero)
    assert not q.bitwise_equal(pos_zero, torch.tensor([0.0], dtype=torch.float32))
    assert q.bitwise_equal(pos_zero, torch.tensor([0.0], dtype=torch.bfloat16))

    # Empty input must never pass collection or release gate.
    empty_gate = q.evaluate_release_gate([])
    assert empty_gate["collection_complete"] is False
    assert empty_gate["all_entries_releasable"] is False
    assert empty_gate["missing_case_count"] == len(q.expected_case_keys()) == 1250
    assert empty_gate["releasable_entry_count"] == 0

    # Exercise independent projection verdicts and a missing binding with its direct control.
    subset = [
        c
        for c in hopper_report["cases"]
        if (
            c["operator"] == "rlkernel.det_gemm.cublaslt_nosplitk.v1"
            and c["direction"] == "dW"
            and (c["shape"]["K"], c["shape"]["N"]) in {(2048, 64), (8192, 4)}
        )
        or (
            c["family"] == "gemm"
            and c["operator"]
            in {"DetGemmOp", "rl_engine.ops.gemm.canonical_linear:canonical_linear_fp32"}
        )
        or c["profile"] == "QSA blocks"
    ]
    gate = q.evaluate_release_gate(
        list(reversed(subset)), expected_keys={q.case_key(c) for c in subset}
    )
    assert gate["collection_complete"] is True
    assert gate["all_entries_releasable"] is False
    assert gate["missing_binding_blocks_release"] is True
    assert gate["missing_binding_entries"] == [
        {
            "family": "gemm",
            "operator": "rl_engine.ops.gemm.canonical_linear:canonical_linear_fp32",
            "profile": "logical-key CUDA session",
            "direction": "forward",
        }
    ]
    assert gate["pending_semantics_entries"] == []
    by_key = {(e["operator"], e["profile"], e["direction"]): e for e in gate["entries"]}
    lt_dw = by_key["rlkernel.det_gemm.cublaslt_nosplitk.v1", "BF16 linear", "dW"]
    assert lt_dw["releasable"] is False
    assert lt_dw["blocking_reasons"] == ["qualified_with_gap"]
    assert lt_dw["releasable_shapes"] == ["2048->64"]
    assert lt_dw["blocked_shapes"] == {"8192->4": ["qualified_with_gap"]}
    assert by_key["StableTopkCudaOp", "QSA blocks", "forward"]["releasable"] is True

    # Measurable failures in Audit.measure must record qualified_with_gap instead of aborting.
    monkeypatch.setattr(q, "_launches", lambda fn: ["mock_kernel"])
    monkeypatch.setattr(q, "_latency_and_peak", lambda fn: (0.1, 512))
    one = torch.ones((1, 4), dtype=torch.bfloat16)

    audit_acc = q.Audit("gemm")
    acc_case = audit_acc.measure(
        "DetGemmOp",
        {"M": 1, "N": 4, "K": 4},
        "forward",
        "BF16 linear passing control",
        lambda: one,
        lambda: one,
        torch.full((1, 4), 2.0, dtype=torch.float64),
        lambda: one,
        tolerance=0.012,
    )
    assert len(audit_acc.cases) == 1 and acc_case["status"] == "qualified_with_gap"
    assert acc_case["peak_extra_bytes"] == {"strict": 512, "native": 512}
    assert acc_case["gap_details"]["property"] == "accuracy_vs_fp64"
    q.validate_case(acc_case)

    calls = {"n": 0}

    def drifting():
        calls["n"] += 1
        return one if calls["n"] == 1 else one + 1.0

    audit_rep = q.Audit("gemm")
    rep_case = audit_rep.measure(
        "DetGemmOp",
        {"M": 1, "N": 4, "K": 4},
        "forward",
        "BF16 linear passing control",
        drifting,
        lambda: one,
        one.double(),
        lambda: one,
    )
    assert len(audit_rep.cases) == 1 and rep_case["status"] == "qualified_with_gap"
    assert rep_case["repeatability"] is False
    assert rep_case["gap_details"]["property"] == "repeatability"
    q.validate_case(rep_case)

    audit_bi = q.Audit("gemm")
    bi_case = audit_bi.measure(
        "DetGemmOp",
        {"M": 1, "N": 4, "K": 4},
        "forward",
        "BF16 linear passing control",
        lambda: one,
        lambda: one,
        one.double(),
        lambda: one + 0.5,
        allow_bi_gap=False,
    )
    assert len(audit_bi.cases) == 1 and bi_case["status"] == "qualified_with_gap"
    assert bi_case["batch_invariance"] == {"out": False}
    assert bi_case["gap_details"]["property"] == "batch_invariance"
    q.validate_case(bi_case)

    # Zero-tolerance exact checks must reject mismatched dtypes (e.g. int64 vs int32 slots).
    wrong_int = q.accuracy(
        torch.tensor([0, 1], dtype=torch.int64),
        torch.tensor([0, 1], dtype=torch.int32),
        "PyTorch stable expert sort and gather",
        0,
    )
    assert wrong_int["within_tolerance"] is False
    assert wrong_int["output_dtype"] == "torch.int64"
    assert wrong_int["reference_dtype"] == "torch.int32"
    wrong_fp = q.accuracy(
        torch.tensor([1.0], dtype=torch.bfloat16),
        torch.tensor([1.0], dtype=torch.float32),
        "non-fp64 ref",
        0,
    )
    assert wrong_fp["within_tolerance"] is False
    wrong_bf16_returned_fp32 = q.accuracy(
        torch.tensor([1.0], dtype=torch.float32),
        torch.tensor([1.0], dtype=torch.float64),
        "independent PyTorch FP64",
        0,
        expected_dtype=torch.bfloat16,
    )
    assert wrong_bf16_returned_fp32["within_tolerance"] is False
    assert wrong_bf16_returned_fp32["output_dtype"] == "torch.float32"
    assert wrong_bf16_returned_fp32["expected_output_dtype"] == "torch.bfloat16"
    ok_fp64 = q.accuracy(
        torch.tensor([1.0], dtype=torch.bfloat16),
        torch.tensor([1.0], dtype=torch.float64),
        "independent PyTorch FP64",
        0,
        expected_dtype=torch.bfloat16,
    )
    assert ok_fp64["within_tolerance"] is True

    # Singleton batch dtype drift (same numeric value, BF16 vs FP32) must fail bitwise check.
    audit_dt = q.Audit("lm_head")
    dt_case = audit_dt.measure(
        "SM90LMHeadOp",
        {"T": 1, "V": 4, "H": 4},
        "dX",
        "untied BF16",
        lambda: one,
        lambda: one,
        one.double(),
        lambda: one,
        outputs=("dX",),
        singleton_batch=lambda size: {"dX": torch.ones((size, 4), dtype=torch.float32)},
        allow_bi_gap=False,
    )
    assert len(audit_dt.cases) == 1 and dt_case["status"] == "qualified_with_gap"
    assert dt_case["batch_invariance"] == {"dX": False}
    probe16 = dt_case["singleton_batches"]["seeded"]["16"]["dX"]
    assert probe16["byte_equal"] is False
    assert probe16["actual_dtype"] == "torch.float32"
    assert probe16["expected_dtype"] == "torch.bfloat16"
    q.validate_case(dt_case)


def test_hopper_report_status_counts(hopper_report):
    report = hopper_report
    assert report["schema_version"] == 2
    assert report["source_dirty"] is False
    assert len(report["source_revision"]) == len(report["kernel_base"]) == 40
    assert len(report["extension_sha256"]) == 64
    counts = Counter(case["status"] for case in report["cases"])
    assert report["status_counts"] == counts
    assert set(counts) == set(q.STATUSES)
    assert counts["missing_binding"] == 2 and counts["fail_closed_unsupported"] == 4
    gate = report["release_gate"]
    assert gate == q.evaluate_release_gate(report["cases"])
    assert gate["collection_complete"] is True
    assert gate["missing_case_count"] == 0 and gate["duplicate_case_count"] == 0
    assert gate["unexpected_case_count"] == 0 and gate["invalid_case_count"] == 0
    assert gate["missing_binding_blocks_release"] is True
    assert {(e["operator"], e["direction"]) for e in gate["missing_binding_entries"]} == {
        ("rl_engine.ops.gemm.canonical_linear:canonical_linear_fp32", "forward"),
        ("rl_engine.ops.embedding.canonical_lm_head:canonical_cuda_lm_head_fp32", "backward"),
    }
    assert gate["pending_semantics_entries"] == []
    assert len(report["projection_map"]) == len(q.PROJECTION_MAP)
    for case in report["cases"]:
        q.validate_case(case)
        peaks = case["peak_extra_bytes"]
        if case["execution_ok"]:
            assert peaks.keys() == {"strict", "native"}
            assert all(type(value) is int and value >= 0 for value in peaks.values())
        else:
            assert peaks is None
        if case["execution_ok"] and case["shape"].get("T", 0) > 1:
            token_grads = set(case["batch_invariance"]) & {
                "dX",
                "dX_mlp",
                "dX_gate",
                "dlogits",
                "dGate",
                "dUp",
            }
            if token_grads:
                assert set(case["isolated_row"]["outputs"]) == token_grads

    # Adversarial gate check 1: replacing failing M=2048 with a duplicate passing M must block.
    tampered_dup = copy.deepcopy(report["cases"])
    fail_idx = next(
        i
        for i, c in enumerate(tampered_dup)
        if c["operator"] == "rlkernel.det_gemm.cublaslt_nosplitk.v1"
        and c["direction"] == "dW"
        and c["shape"] == {"M": 2048, "N": 4, "K": 8192}
    )
    pass_copy = copy.deepcopy(
        next(
            c
            for c in tampered_dup
            if c["operator"] == "rlkernel.det_gemm.cublaslt_nosplitk.v1"
            and c["direction"] == "dW"
            and c["shape"] == {"M": 512, "N": 4, "K": 8192}
        )
    )
    tampered_dup[fail_idx] = pass_copy
    dup_gate = q.evaluate_release_gate(tampered_dup)
    assert dup_gate["collection_complete"] is False
    assert dup_gate["missing_case_count"] == 1 and dup_gate["duplicate_case_count"] == 1
    lt_dw_dup = next(
        e
        for e in dup_gate["entries"]
        if e["operator"] == "rlkernel.det_gemm.cublaslt_nosplitk.v1" and e["direction"] == "dW"
    )
    assert lt_dw_dup["releasable"] is False
    assert "8192->4" in lt_dw_dup["blocked_shapes"]
    assert set(lt_dw_dup["blocked_shapes"]["8192->4"]) >= {
        "duplicate_case",
        "missing_required_case",
    }

    # Adversarial gate check 2: forcing status='passed' with failed BI must block.
    tampered_status = copy.deepcopy(report["cases"])
    tampered_status[fail_idx]["status"] = "passed"
    tampered_status[fail_idx]["gap_details"] = None
    stale_gate = q.evaluate_release_gate(tampered_status)
    assert stale_gate["collection_complete"] is False
    assert stale_gate["invalid_case_count"] == 1
    lt_dw_stale = next(
        e
        for e in stale_gate["entries"]
        if e["operator"] == "rlkernel.det_gemm.cublaslt_nosplitk.v1" and e["direction"] == "dW"
    )
    assert lt_dw_stale["releasable"] is False
    assert "8192->4" in lt_dw_stale["blocked_shapes"]
    assert set(lt_dw_stale["blocked_shapes"]["8192->4"]) >= {
        "inconsistent_status",
        "invalid_case_evidence",
    }

    # Adversarial gate check 3: missing QSA producer confirmation must block.
    tampered_qsa = copy.deepcopy(report["cases"])
    for c in tampered_qsa:
        if c["family"] == "stable_topk" and c["profile"] == "QSA blocks":
            c["model_semantics_match"] = None
    qsa_gate = q.evaluate_release_gate(tampered_qsa)
    assert qsa_gate["collection_complete"] is False
    assert qsa_gate["invalid_case_count"] == 6
    qsa_entry = next(
        e
        for e in qsa_gate["entries"]
        if e["operator"] == "StableTopkCudaOp" and e["profile"] == "QSA blocks"
    )
    assert qsa_entry["releasable"] is False
    assert "unconfirmed_model_semantics" in qsa_entry["blocking_reasons"]

    # Adversarial gate check 4: removing required isolated_row evidence on cuBLASLt 8192->4 dX.
    tampered_iso = copy.deepcopy(report["cases"])
    dx_case = next(
        c
        for c in tampered_iso
        if c["operator"] == "rlkernel.det_gemm.cublaslt_nosplitk.v1"
        and c["direction"] == "dX"
        and c["shape"] == {"M": 64, "N": 4, "K": 8192}
    )
    dx_case.pop("isolated_row")
    iso_gate = q.evaluate_release_gate(tampered_iso)
    assert iso_gate["collection_complete"] is False
    assert iso_gate["invalid_case_count"] == 1
    lt_dx_iso = next(
        e
        for e in iso_gate["entries"]
        if e["operator"] == "rlkernel.det_gemm.cublaslt_nosplitk.v1" and e["direction"] == "dX"
    )
    assert lt_dx_iso["releasable"] is False
    assert "missing_required_evidence" in lt_dx_iso["blocked_shapes"]["8192->4"]

    # Adversarial gate check 5: failed TP simulation with status='passed' must block.
    tampered_tp = copy.deepcopy(report["cases"])
    tp_case = next(
        c
        for c in tampered_tp
        if c["operator"] == "cuda-vocab-parallel-logp-ws2"
        and c["direction"] == "forward"
        and c["shape"]["T"] == 8
    )
    tp_case["single_device_tp_simulation"]["2"]["lse_equal"] = False
    tp_gate = q.evaluate_release_gate(tampered_tp)
    assert tp_gate["collection_complete"] is False
    assert tp_gate["invalid_case_count"] == 1
    tp_entry = next(
        e
        for e in tp_gate["entries"]
        if e["operator"] == "cuda-vocab-parallel-logp-ws2" and e["direction"] == "forward"
    )
    assert tp_entry["releasable"] is False
    assert "inconsistent_status" in tp_entry["blocking_reasons"]

    # Adversarial gate check 6: missing required T=1 logprob fixed fixture must block.
    tampered_fixture = copy.deepcopy(report["cases"])
    fused_t1 = next(
        c
        for c in tampered_fixture
        if c["operator"] == "FusedLinearLogpSM90Op"
        and c["direction"] == "dX"
        and c["shape"]["T"] == 1
    )
    fused_t1["singleton_batches"].pop("target_id=0, dLP=1")
    fused_t1["batch_invariance"] = {"dX": True}
    fused_t1["status"] = "passed"
    fused_t1["gap_details"] = None
    fx_gate = q.evaluate_release_gate(tampered_fixture)
    assert fx_gate["collection_complete"] is False
    assert fx_gate["invalid_case_count"] == 1
    fused_entry = next(
        e
        for e in fx_gate["entries"]
        if e["operator"] == "FusedLinearLogpSM90Op" and e["direction"] == "dX"
    )
    assert fused_entry["releasable"] is False
    assert "missing_required_evidence" in fused_entry["blocking_reasons"]

    # Adversarial gate check 7: missing batch size '128' in singleton_batches must block.
    tampered_size = copy.deepcopy(report["cases"])
    lt_m1 = next(
        c
        for c in tampered_size
        if c["operator"] == "rlkernel.det_gemm.cublaslt_nosplitk.v1"
        and c["direction"] == "dX"
        and c["shape"] == {"M": 1, "N": 64, "K": 2048}
    )
    lt_m1["singleton_batches"]["seeded"].pop("128")
    sz_gate = q.evaluate_release_gate(tampered_size)
    assert sz_gate["collection_complete"] is False
    assert sz_gate["invalid_case_count"] == 1
    lt_dx_sz = next(
        e
        for e in sz_gate["entries"]
        if e["operator"] == "rlkernel.det_gemm.cublaslt_nosplitk.v1" and e["direction"] == "dX"
    )
    assert lt_dx_sz["releasable"] is False
    assert "missing_required_evidence" in lt_dx_sz["blocked_shapes"]["2048->64"]

    # Adversarial gate check 8: BF16 embedding returning FP32 output_dtype must block.
    tampered_emb = copy.deepcopy(report["cases"])
    emb_fwd = next(
        c
        for c in tampered_emb
        if c["operator"] == "SM90EmbeddingOp"
        and c["profile"] == "BF16 lookup"
        and c["direction"] == "forward"
        and c["shape"]["T"] == 1
    )
    emb_fwd["accuracy_vs_fp64"]["out"]["output_dtype"] = "torch.float32"
    emb_gate = q.evaluate_release_gate(tampered_emb)
    assert emb_gate["collection_complete"] is False
    # The invalid-ID rejection also loses its only valid positive control.
    assert emb_gate["invalid_case_count"] == 2
    rejected = next(e for e in emb_gate["entries"] if e["profile"] == "invalid token ID")
    assert "missing_passing_control" in rejected["blocking_reasons"]
    emb_entry = next(
        e
        for e in emb_gate["entries"]
        if e["operator"] == "SM90EmbeddingOp"
        and e["profile"] == "BF16 lookup"
        and e["direction"] == "forward"
    )
    assert emb_entry["releasable"] is False
    assert "inconsistent_status" in emb_entry["blocking_reasons"]

    # Adversarial gate check 9: unfused_p5_byte_equal=False with status='passed' must block.
    tampered_p5 = copy.deepcopy(report["cases"])
    se_fwd = next(
        c
        for c in tampered_p5
        if c["family"] == "shared_expert" and c["direction"] == "forward" and c["shape"]["T"] == 16
    )
    se_fwd["unfused_p5_byte_equal"] = False
    p5_gate = q.evaluate_release_gate(tampered_p5)
    assert p5_gate["collection_complete"] is False
    assert p5_gate["invalid_case_count"] == 1
    se_entry = next(
        e
        for e in p5_gate["entries"]
        if e["family"] == "shared_expert" and e["direction"] == "forward"
    )
    assert se_entry["releasable"] is False
    assert "inconsistent_status" in se_entry["blocking_reasons"]


@pytest.mark.parametrize(
    "edit",
    [
        lambda c: c["accuracy_vs_fp64"]["out"].update(relative_l2=1.0),
        lambda c: c["accuracy_vs_fp64"]["out"].update(relative_l2_limit=2.0, relative_l2=1.0),
        lambda c: c["accuracy_vs_fp64"]["out"].update(relative_l2=float("nan")),
        lambda c: c["accuracy_vs_fp64"]["out"].pop("relative_l2"),
        lambda c: c["isolated_row"]["outputs"]["out"].pop("byte_equal"),
        lambda c: c["isolated_row"]["outputs"]["out"].update(actual_dtype="torch.float32"),
        lambda c: c.pop("reported_backend_id"),
        lambda c: c.update(reported_backend_id="unrelated"),
        lambda c: c.update(actual_kernel_launch=[]),
        lambda c: c["gating_properties"].remove("accuracy_vs_fp64"),
        lambda c: c["gating_properties"].append("unknown_gate"),
        lambda c: c["latency"].update(ratio=float("inf")),
    ],
    ids=[
        "above-limit",
        "rewritten-limit",
        "nan",
        "missing-error",
        "missing-byte-flag",
        "dtype",
        "missing-backend",
        "wrong-backend",
        "no-launch",
        "removed-gate",
        "extra-gate",
        "ratio",
    ],
)
def test_release_gate_rechecks_passed_measurements(hopper_report, edit):
    original = next(
        c
        for c in hopper_report["cases"]
        if c["family"] == "gemm" and c["profile"] == "BF16 linear" and c["direction"] == "forward"
    )
    case = copy.deepcopy(original)
    keys = {q.case_key(case)}
    assert q.evaluate_release_gate([case], expected_keys=keys)["all_entries_releasable"]
    edit(case)
    result = q.evaluate_release_gate([case], expected_keys=keys)
    assert result["invalid_case_count"] == 1
    assert not result["collection_complete"]
    assert not result["entries"][0]["releasable"]
    assert not result["entries"][0]["releasable_shapes"]


@pytest.mark.parametrize(
    "field, edit",
    [
        ("grouped_semantics_controls", lambda c: c["grouped_semantics_controls"].clear()),
        (
            "grouped_semantics_controls",
            lambda c: c["grouped_semantics_controls"]["per_stream_vs_model_ref"].update(
                byte_equal=False
            ),
        ),
        (
            "grouped_semantics_controls",
            lambda c: c["grouped_semantics_controls"].pop("flat_8192_norm_error"),
        ),
        ("duplicate_id_permutation", lambda c: c["duplicate_id_permutation"].clear()),
        ("singleton_batches", lambda c: c["singleton_batches"]["seeded"].update({"16": None})),
        ("unfused_p5_diff", lambda c: c["unfused_p5_diff"].update(differing=1)),
        ("qsa_producer", lambda c: c["qsa_producer"]["ordered_ids"].reverse()),
    ],
)
def test_missing_or_contradictory_controls(hopper_report, field, edit):
    case = copy.deepcopy(
        next(c for c in hopper_report["cases"] if field in c and c["status"] == "passed")
    )
    edit(case)
    result = q.evaluate_release_gate([case], expected_keys={q.case_key(case)})
    assert not result["collection_complete"] and not result["entries"][0]["releasable"]


def test_rejection_cannot_approve_unsupported_geometry(hopper_report):
    cases = hopper_report["cases"]
    for c in cases:
        if c["execution_ok"]:
            continue
        changed = copy.deepcopy(c)
        if c["status"] == "passed":
            changed["rejection"]["passing_control"] = {"T": 100000}
        else:
            changed.update(status="passed", model_semantics_match=True)
        with pytest.raises(AssertionError):
            q.validate_case(changed)
    index = next(
        i
        for i, c in enumerate(cases)
        if c["operator"] == "build_plan_cuda" and c["shape"]["top_k"] == 8
    )
    rows = list(cases)
    rows[index] = dict(rows[index], status="passed", model_semantics_match=True)
    result = q.evaluate_release_gate(rows)
    assert not result["collection_complete"]
    assert (
        result["releasable_entry_count"] == hopper_report["release_gate"]["releasable_entry_count"]
    )
    assert not next(e for e in result["entries"] if e["profile"] == "Qwen4")["releasable"]


def test_gate_checks_gap_evidence_and_control_identity(hopper_report):
    cases = hopper_report["cases"]
    gap = copy.deepcopy(
        next(c for c in cases if c["family"] == "gemm" and c["status"] == "qualified_with_gap")
    )
    gap["accuracy_vs_fp64"]["out"].pop("output_dtype")
    assert (
        q.evaluate_release_gate([gap], expected_keys={q.case_key(gap)})["invalid_case_count"] == 1
    )
    rejection = copy.deepcopy(next(c for c in cases if c["status"] == "missing_binding"))
    rejection["rejection"]["message"] = "unrelated binding"
    with pytest.raises(AssertionError):
        q.validate_case(rejection)
    invalid_id = next(c for c in cases if c["profile"] == "invalid token ID")
    alone = q.evaluate_release_gate([invalid_id], expected_keys={q.case_key(invalid_id)})
    assert alone["entries"][0]["blocking_reasons"] == ["missing_passing_control"]


def test_router_tie_order_and_pending_semantics(hopper_report):
    cases = hopper_report["cases"]
    router = copy.deepcopy(next(c for c in cases if c["profile"] == "MoE router"))
    assert router["moe_tie_ids"] == list(range(255, 247, -1))
    router.update(status="passed", model_semantics_match=True, gap_details=None)
    unexpected = q.evaluate_release_gate([router], expected_keys={q.case_key(router)})
    assert unexpected["invalid_cases"] == [{"index": 0, "reason": "MoE tie order"}]
    assert not unexpected["entries"][0]["releasable"]

    qsa = copy.deepcopy(next(c for c in cases if c["profile"] == "QSA blocks"))
    qsa["pending_properties"] = {"ordered_replay": "follow-up"}
    pending = q.evaluate_release_gate([qsa], expected_keys={q.case_key(qsa)})
    assert pending["collection_complete"] and not pending["all_entries_releasable"]
    assert pending["entries"][0]["blocking_reasons"] == ["pending_model_semantics"]


def test_bad_report_shape_fails_closed(hopper_report):
    case = hopper_report["cases"][0]
    for malformed in (None, [], dict(case, shape={"T": []}), dict(case, status={})):
        result = q.evaluate_release_gate([malformed], expected_keys={q.case_key(case)})
        assert not result["collection_complete"] and not result["all_entries_releasable"]
        assert result["invalid_cases"][0]["index"] == 0


def test_benchmark_describes_current_device(monkeypatch):
    from benchmarks.models.qwen4 import benchmark_reuse_qualification as bench

    def properties(index):
        assert index == 3
        return SimpleNamespace(name="test device", major=9, minor=0, multi_processor_count=114)

    monkeypatch.setattr(torch.cuda, "current_device", lambda: 3)
    monkeypatch.setattr(torch.cuda, "get_device_properties", properties)
    assert bench._device_info() == {
        "device": "test device",
        "compute_capability": [9, 0],
        "num_sms": 114,
    }


def test_qualification_rejects_same_count_shape_substitution(monkeypatch, hopper_report):
    cases = [copy.deepcopy(c) for c in hopper_report["cases"] if c["family"] == "activation"]
    monkeypatch.setattr(torch.version, "hip", None)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda: (9, 0))
    monkeypatch.setattr(torch, "manual_seed", lambda seed: None)
    monkeypatch.setitem(q.RUNNERS, "activation", lambda audit: audit.cases.extend(cases))
    assert q.qualify("activation") == cases
    cases[0]["shape"]["D"] += 1
    with pytest.raises(RuntimeError, match="activation: incomplete matrix"):
        q.qualify("activation")


def test_source_provenance_and_compressed_output(tmp_path, monkeypatch):
    from benchmarks.models.qwen4 import benchmark_reuse_qualification as bench

    monkeypatch.setattr(
        bench, "_git", lambda *args: "b" * 40 if args[0] == "rev-parse" else " M code"
    )
    assert bench._source_info()["kernel_base"] is None
    out = tmp_path / "results" / "report.json.gz"
    monkeypatch.setattr(bench, "report", lambda: {"release_gate": {"collection_complete": True}})
    monkeypatch.setattr(sys, "argv", ["bench", "--out", str(out), "--kernel-base", "a" * 40])
    bench.main()
    first = out.read_bytes()
    data = json.loads(gzip.decompress(first))
    assert data["source_revision"] == "b" * 40 and data["source_dirty"] is True
    assert data["kernel_base"] == "a" * 40
    bench.main()
    assert first == out.read_bytes()
    monkeypatch.setattr(bench, "_git", lambda *args: None)
    assert bench._source_info()["source_revision"] is None
    assert bench._source_info()["source_dirty"] is None


def test_benchmark_cli_exit_code(tmp_path, monkeypatch):
    from benchmarks.models.qwen4 import benchmark_reuse_qualification as bench

    out_bad = tmp_path / "incomplete.json"
    monkeypatch.setattr(
        bench,
        "report",
        lambda: {
            "release_gate": {
                "collection_complete": False,
                "missing_case_count": 1,
                "duplicate_case_count": 1,
                "unexpected_case_count": 0,
                "invalid_case_count": 0,
            }
        },
    )
    monkeypatch.setattr(sys, "argv", ["benchmark_reuse_qualification.py", "--out", str(out_bad)])
    with pytest.raises(SystemExit) as exc:
        bench.main()
    assert exc.value.code == 1
    assert (
        out_bad.exists()
        and json.loads(out_bad.read_text())["release_gate"]["collection_complete"] is False
    )

    out_ok = tmp_path / "complete.json"
    monkeypatch.setattr(
        bench,
        "report",
        lambda: {"release_gate": {"collection_complete": True, "all_entries_releasable": False}},
    )
    monkeypatch.setattr(sys, "argv", ["benchmark_reuse_qualification.py", "--out", str(out_ok)])
    bench.main()
    assert (
        out_ok.exists()
        and json.loads(out_ok.read_text())["release_gate"]["collection_complete"] is True
    )


@pytest.mark.parametrize("observed", [None, [987, 987], [0], [0, 0], [0, False], [0, float("nan")]])
def test_duplicate_id_gap_requires_measurements(hopper_report, observed):
    original = next(
        c for c in hopper_report["cases"] if c["profile"] == "three duplicate token IDs"
    )
    case = copy.deepcopy(original)
    case["gap_details"]["observed"] = observed
    with pytest.raises(AssertionError, match="duplicate ID"):
        q.validate_case(case)


@pytest.mark.parametrize("values", [(0, 1), (1, 1), (1, 0), (0, 0)])
def test_direct_duplicate_order_uses_actual_gradients(hopper_report, values):
    original = next(
        c for c in hopper_report["cases"] if c["profile"] == "three duplicate token IDs"
    )
    case = copy.deepcopy(original)
    case["gating_properties"].remove("permutation_invariance")
    case.update(status="passed", gap_details=None)
    dy = torch.tensor([[256], [1], [-256]], dtype=torch.bfloat16)
    first, second = (torch.tensor([[v]], dtype=torch.bfloat16) for v in values)
    case["accuracy_vs_fp64"]["dW"] = q.accuracy(
        first, dy.double().sum(0, keepdim=True), "FP64 sum", 0, expected_dtype=q.BF16
    )
    if values[0] != 1:
        q._record_gap(
            case, "accuracy_vs_fp64", "exact", {"dW": case["accuracy_vs_fp64"]["dW"]}, "fixture"
        )
    q._record_duplicate_gradients(case, first, second, dy)
    q.validate_case(case)
    assert case["duplicate_id_permutation"]["observed"] == list(values)
    stale = copy.deepcopy(case)
    stale["duplicate_id_permutation"]["observed"][1] += 7
    with pytest.raises(AssertionError, match="duplicate ID"):
        q.validate_case(stale)
    assert case["permutation_invariance"] is (values[0] == values[1])
    assert case["model_semantics_match"] is (values == (1, 1))
    assert (case["status"] == "passed") is (values == (1, 1))
    if values[0] != values[1]:
        gap = case["gap_details"]
        item = next(
            g
            for g in [gap, *gap.get("additional_gaps", [])]
            if g["property"] == "permutation_invariance"
        )
        assert item["observed"] == list(values)


def test_local_smoke():
    smoke = q.local_smoke()
    assert len(smoke) == 4
    assert smoke["NativeRatioKLOp"] == {"ratio": 1, "KL": 0}


def test_bad_smoke_kl_rejected_under_optimization():
    code = """
from rl_engine.models.qwen4 import reuse_qualification as q
from rl_engine.reference.loss.ratio_kl import NativeRatioKLOp
original = NativeRatioKLOp.forward

def changed(*args, **kwargs):
    ratio, kl = original(*args, **kwargs)
    kl[-1, -1] = 5
    return ratio, kl

NativeRatioKLOp.forward = changed
try:
    q.local_smoke()
except AssertionError:
    pass
else:
    raise RuntimeError("invalid KL accepted under python -O")
"""
    subprocess.run([sys.executable, "-O", "-c", code], check=True, cwd=REPORT.parents[3])


def test_cuda_guard(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="requires a CUDA SM90 device"):
        q.qualify("logprob")


@hopper
@pytest.mark.parametrize("family", q.FAMILIES)
def test_hopper_family(family, monkeypatch):
    monkeypatch.setenv("RL_KERNEL_DET_GEMM_BACKEND", "sm90")
    cases = q.qualify(family)
    gaps = [c for c in cases if c["status"] == "qualified_with_gap"]
    canonical = {
        "embedding": "embedding.canonical_embedding:canonical_embedding",
        "lm_head": "embedding.canonical_lm_head:canonical_cuda_lm_head_fp32",
        "rmsnorm": "norm.canonical_rmsnorm:canonical_cuda_rmsnorm",
        "gemm": "gemm.canonical_linear:canonical_linear_fp32",
    }
    records = {
        c["direction"]: c
        for c in cases
        if c["operator"] == "rl_engine.ops." + canonical.get(family, "")
    }
    if family in canonical:
        backward = "dW" if family == "embedding" else "backward"
        assert set(records) == ({"forward"} if family == "gemm" else {"forward", backward})
    if family in {"embedding", "lm_head", "rmsnorm"}:
        kernel = {
            "embedding": "embedding_sm90_forward",
            "lm_head": "lm_head_sm90_forward",
            "rmsnorm": "rmsnorm_fwd_kernel",
        }[family]
        assert records["forward"]["status"] == "passed"
        assert any(kernel in launch for launch in records["forward"]["actual_kernel_launch"])
    if family in {"gemm", "lm_head"}:
        direction, direct, control_direction = (
            ("forward", "DetGemmOp", "forward")
            if family == "gemm"
            else ("backward", "SM90LMHeadOp", "dX")
        )
        failed = records[direction]
        assert failed["status"] == "missing_binding"
        assert failed["latency"] is None and failed["actual_kernel_launch"] is None
        rejection = failed["rejection"]
        assert rejection["exception_type"] == "AttributeError"
        assert (
            rejection["message"]
            == "module 'rl_engine._C' has no attribute 'det_gemm_rowwise_fwd_fp32'"
        )
        assert (rejection["control_operator"], rejection["control_direction"]) == (
            direct,
            control_direction,
        )
        (control,) = (
            c
            for c in cases
            if c["operator"] == direct
            and c["direction"] == control_direction
            and c["shape"] == rejection["passing_control"] == failed["shape"]
        )
        assert control["status"] == "passed" and control["actual_kernel_launch"]
    if family in {"embedding", "rmsnorm"}:
        backward = "dW" if family == "embedding" else "backward"
        assert records[backward]["status"] == "passed"
        assert records[backward]["permutation_invariance"]
        assert records[backward]["batch_invariance"] == (
            {"dW": True} if family == "embedding" else {"dX": True, "dW": True}
        )
        backward_launch = (
            "warpMergeSort" if family == "embedding" else "reduce_rows_fp32_left_fold_kernel"
        )
        assert any(
            backward_launch in launch for launch in records[backward]["actual_kernel_launch"]
        )
        if family == "embedding":
            assert records[backward]["duplicate_id_permutation"] == {
                "upstream": [256, 1, -256],
                "logical_positions": [0, 1, 2],
                "reordered_positions": [0, 2, 1],
                "observed": [1, 1],
            }
    if family == "gemm":
        shapes = {
            (c["shape"]["M"], c["shape"]["K"], c["shape"]["N"], c["direction"])
            for c in cases
            if c["operator"] == "rlkernel.det_gemm.sm90.v1"
        }
        matrix = {
            (m, k, n, way)
            for m in q.GEMM_ROWS
            for k, n in q.PROJECTIONS
            for way in ("forward", "dX", "dW")
        }
        assert shapes == matrix
    if family == "embedding":
        (duplicate,) = (c for c in cases if c["profile"] == "three duplicate token IDs")
        assert duplicate["operator"] == "SM90EmbeddingOp"
        assert duplicate["permutation_invariance"] is False
        assert duplicate["duplicate_id_permutation"]["observed"] == [0, 1]
        gap = duplicate["gap_details"]
        order = next(
            g
            for g in [gap, *gap.get("additional_gaps", [])]
            if g["property"] == "permutation_invariance"
        )
        assert order["observed"] == duplicate["duplicate_id_permutation"]["observed"]
        assert any(c.get("rejection", {}).get("exception_type") == "RuntimeError" for c in cases)
    if family == "logprob":
        batched = {
            (c["operator"], c["shape"]["T"]): c
            for c in cases
            if c["direction"] == "dX" and c["shape"]["T"] > 1
        }
        assert set(batched) == {
            (op, t)
            for op in ("FusedLinearLogpSM90Op", "sm90_deterministic_linear_logp")
            for t in (8, 32, 128)
        }
        for case in batched.values():
            assert case["isolated_row"]["index"] == 1
            iso_dx = case["isolated_row"]["outputs"]["dX"]
            assert iso_dx["elements"] == q.H
            assert case["isolated_row"]["byte_equal"] == iso_dx["byte_equal"]
            if not iso_dx["byte_equal"]:
                assert not case["batch_invariance"]["dX"]
                assert case["status"] == "qualified_with_gap"
            assert (case["status"] == "qualified_with_gap") == (not case["batch_invariance"]["dX"])
        # Verified cross-Hopper (H100 + H200) gap reproducer: fused T=32 isolated row 1.
        fused = batched["FusedLinearLogpSM90Op", 32]
        assert fused["status"] == "qualified_with_gap" and not fused["batch_invariance"]["dX"]
        observed = fused["gap_details"]["observed"]["isolated row 1 dX"]
        assert observed == fused["isolated_row"]["outputs"]["dX"]
        assert observed["elements"] == q.H and not observed["byte_equal"]
        singleton = {
            c["operator"]: c for c in cases if c["direction"] == "dX" and c["shape"]["T"] == 1
        }
        assert set(singleton) == {"FusedLinearLogpSM90Op", "sm90_deterministic_linear_logp"}
        for case in singleton.values():
            assert set(case["singleton_batches"]) == {"seeded", "target_id=0, dLP=1"}
            any_diff = False
            for fixture_probes in case["singleton_batches"].values():
                assert set(fixture_probes) == {"16", "32", "128"}
                for probe in fixture_probes.values():
                    assert probe["dX"]["elements"] == q.H
                    if not probe["dX"]["byte_equal"]:
                        any_diff = True
            assert case["batch_invariance"]["dX"] == (not any_diff)
            assert (case["status"] == "qualified_with_gap") == any_diff
        # Verified cross-Hopper (H100 + H200) T=1 reproducers on fixed target_id=0, dLP=1.
        fused_fixed = singleton["FusedLinearLogpSM90Op"]["singleton_batches"]["target_id=0, dLP=1"]
        assert any(not probe["dX"]["byte_equal"] for probe in fused_fixed.values())
        frozen_fixed = singleton["sm90_deterministic_linear_logp"]["singleton_batches"][
            "target_id=0, dLP=1"
        ]
        assert not frozen_fixed["128"]["dX"]["byte_equal"]
        assert any(
            c["status"] == "fail_closed_unsupported" and c["shape"]["label"] == -100 for c in cases
        )
    if family == "rmsnorm":
        folded = {
            (c["shape"]["T"], c["shape"]["D"], c["direction"]): c
            for c in cases
            if c["profile"] == "BF16 pre-folded 1+w"
        }
        assert set(folded) == {
            (t, d, direction)
            for t in (1, 16, 256, 2048)
            for d in (128, 256, 2048)
            for direction in ("forward", "dX", "dW")
        }
        for (_, _, direction), case in folded.items():
            metrics = case["fp32_1_plus_w"]
            if direction == "dW":
                assert case["model_semantics_match"] and case["status"] == "passed"
                assert metrics["actual_dtype"] == metrics["expected_dtype"] == "torch.bfloat16"
                assert metrics["differing"] == metrics["max_abs"] == 0
                precision = metrics["effective_weight_gradient"]
                assert precision["differing"] > 0 and precision["equal_after_bf16_cast"]
            else:
                assert metrics["differing"] > 0
                assert not case["model_semantics_match"] and case["status"] == "qualified_with_gap"
        dx = folded[16, 2048, "dX"]["fp32_1_plus_w"]
        assert dx["elements"] == 16 * 2048 and dx["differing"] > 0 and dx["max_abs"] > 0
        hc_grouped = {
            (c["shape"]["T"], c["direction"]): c
            for c in cases
            if c["profile"] == "4-stream HC/PLE grouped FP32 1+w"
        }
        assert set(hc_grouped) == {
            (t, direction) for t in (1, 16, 256, 2048) for direction in ("forward", "dX", "dW")
        }
        assert all(c["status"] == "passed" for c in hc_grouped.values())
        controls = hc_grouped[16, "forward"]["grouped_semantics_controls"]
        assert controls["per_stream_vs_model_ref"]["differing"] == 0
        assert controls["shared_stream0_weight_error"]["differing"] > 0
        assert controls["flat_8192_norm_error"]["differing"] > 0
    if family == "shared_expert":
        assert all(c["unfused_p5_byte_equal"] for c in cases if c["direction"] == "forward")
        for c in cases:
            if c["direction"] == "composed backward":
                assert set(c["accuracy_vs_fp64"]) == {
                    "dX",
                    "dX_mlp",
                    "dX_gate",
                    "dW_fc1",
                    "dW_fc2",
                    "dW_gate",
                }
    if family == "stable_topk":
        assert [c["gap_details"]["observed"] for c in gaps] == [list(range(255, 247, -1))]
        qsa_cases = [c for c in cases if c["profile"] == "QSA blocks"]
        assert len(qsa_cases) == 6
        assert all(
            c["status"] == "passed"
            and c["model_semantics_match"] is True
            and not c["pending_properties"]
            and c["qsa_producer"]["matches_stable_topk"] is True
            for c in qsa_cases
        )
        cutoff = next(c for c in qsa_cases if c["shape"]["cols"] == 513)
        assert cutoff["qsa_producer"]["ordered_ids"] == list(range(512, 0, -1))
    if family == "route_plan":
        assert [c["shape"]["top_k"] for c in cases if not c["execution_ok"]] == [8]
    if family == "attention":
        assert {c["shape"]["D"] for c in cases if not c["execution_ok"]} == {72, 256}


@hopper
def test_cublaslt_nosplitk():
    env = dict(
        os.environ,
        RL_KERNEL_DET_GEMM_BACKEND="cublaslt_nosplitk",
        CUBLAS_WORKSPACE_CONFIG=":16:8",
        CUBLASLT_WORKSPACE_SIZE="1",
    )
    subprocess.run(
        [
            sys.executable,
            "-c",
            "from rl_engine.models.qwen4.reuse_qualification import qualify\n"
            "cases = qualify('gemm')\nassert len(cases)==504\n"
            "assert all(c['reported_backend_id']=='rlkernel.det_gemm.cublaslt_nosplitk.v1' "
            "for c in cases)",
        ],
        env=env,
        check=True,
    )
