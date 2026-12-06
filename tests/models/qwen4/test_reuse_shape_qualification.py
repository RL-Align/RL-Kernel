# SPDX-License-Identifier: Apache-2.0
import os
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
    assert set(q.STATUSES) == {"passed", "qualified_with_gap", "fail_closed_unsupported"}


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


def test_local_smoke():
    assert len(q.local_smoke()) == 4


@hopper
@pytest.mark.parametrize("family", q.FAMILIES)
def test_hopper_family(family, monkeypatch):
    monkeypatch.setenv("RL_KERNEL_DET_GEMM_BACKEND", "sm90")
    cases = q.qualify(family)
    gaps = [c for c in cases if c["status"] == "qualified_with_gap"]
    if family == "gemm":
        shapes = {
            (c["shape"]["M"], c["shape"]["K"], c["shape"]["N"], c["direction"]) for c in cases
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
        assert [c["gap_details"]["observed"] for c in gaps] == [[0, 1]]
        assert any(c.get("rejection", {}).get("exception_type") == "RuntimeError" for c in cases)
    if family == "logprob":
        assert any(
            c["operator"] == "FusedLinearLogpSM90Op" and c["direction"] == "dX" for c in gaps
        )
        assert any(
            c["status"] == "fail_closed_unsupported" and c["shape"]["label"] == -100 for c in cases
        )
    if family == "rmsnorm":
        folded = [c for c in cases if "fp32_1_plus_w" in c]
        assert len(folded) == 12
        assert all(
            c["fp32_1_plus_w"]["differing"] > 0 and c["status"] == "qualified_with_gap"
            for c in folded
        )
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
