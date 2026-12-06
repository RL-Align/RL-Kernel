# SPDX-License-Identifier: Apache-2.0
from collections import Counter
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest
import torch

from rl_engine.models.qwen4 import reuse_qualification as q

hopper = pytest.mark.skipif(
    torch.version.hip is not None
    or not torch.cuda.is_available()
    or torch.cuda.get_device_capability() != (9, 0),
    reason="requires one CUDA Hopper SM90 device",
)


def test_shape_catalog():
    g = q.GEOMETRY
    assert g["qsa_q_gate_kv_out_dim"] == (2 * 16 + 2 * 2) * 256 == 9216
    assert g["qsa_q_gate_kv_idx_out_dim"] == 9216 + (4 + 1) * 128 == 9856
    assert len(set(q.PROJECTIONS)) == 15 and {(2048, 9216), (2048, 9856)} <= set(q.PROJECTIONS)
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


def test_verdict_requires_evidence():
    case = q.Audit("attention").case("control", {"D": 128}, "forward", "BF16")
    with pytest.raises(AssertionError):
        q.validate_case(case)
    case.update(status="unknown")
    with pytest.raises(AssertionError):
        q.validate_case(case)


def test_hopper_report_status_counts():
    artifact = Path(__file__).resolve().parents[3] / (
        "docs/validation/qwen4-qw4-08-reuse-qualification-hopper.json"
    )
    report = json.loads(artifact.read_text())
    counts = Counter(case["status"] for case in report["cases"])
    assert report["status_counts"] == counts
    assert set(counts) == set(q.STATUSES)
    assert counts["missing_binding"] == 2 and counts["fail_closed_unsupported"] == 4
    for case in report["cases"]:
        q.validate_case(case)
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


def test_local_smoke():
    assert len(q.local_smoke()) == 4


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
        controls = {(m, 2048, 64, way) for m in (1, 7, 128) for way in ("forward", "dX", "dW")}
        assert shapes == matrix | controls
    if family == "embedding":
        assert [(c["operator"], c["gap_details"]["observed"]) for c in gaps] == [
            ("SM90EmbeddingOp", [0, 1])
        ]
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
            assert case["isolated_row"]["outputs"]["dX"]["elements"] == q.H
        fused = batched["FusedLinearLogpSM90Op", 32]
        assert fused["status"] == "qualified_with_gap" and not fused["batch_invariance"]["dX"]
        observed = fused["gap_details"]["observed"]["isolated row 1 dX"]
        assert observed == fused["isolated_row"]["outputs"]["dX"]
        assert (observed["differing"], observed["max_abs"]) == (20, 0.0001220703125)
        singleton = {
            c["operator"]: c for c in gaps if c["direction"] == "dX" and c["shape"]["T"] == 1
        }
        assert set(singleton) == {"FusedLinearLogpSM90Op", "sm90_deterministic_linear_logp"}
        for case in singleton.values():
            assert case["batch_invariance"] == {"dX": False}
            assert set(case["singleton_batches"]["seeded"]) == {"16", "32", "128"}
        fast = singleton["FusedLinearLogpSM90Op"]["singleton_batches"]["seeded"]
        for probe in fast.values():
            assert probe["dX"]["elements"] == q.H
            assert (probe["dX"]["differing"], probe["dX"]["max_abs"]) == (7, 0.000244140625)
        frozen = singleton["sm90_deterministic_linear_logp"]["singleton_batches"][
            "target_id=0, dLP=1"
        ]
        assert (frozen["128"]["dX"]["differing"], frozen["128"]["dX"]["max_abs"]) == (
            2,
            0.0001220703125,
        )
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
        assert (dx["differing"], dx["elements"], dx["max_abs"]) == (8926, 32768, 0.03125)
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
            "cases = qualify('gemm')\nassert len(cases)==324\n"
            "assert all(c['reported_backend_id']=='rlkernel.det_gemm.cublaslt_nosplitk.v1' "
            "for c in cases)",
        ],
        env=env,
        check=True,
    )
