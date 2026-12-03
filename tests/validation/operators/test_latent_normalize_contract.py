# SPDX-License-Identifier: Apache-2.0
"""Negative controls for the latent operator's validation-harness contract."""

import argparse
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from rl_engine.validation.operators.op_checks import CandidateSpec, run_operator_suite
from rl_engine.validation.operators.operator_specs import make_operator_case


@pytest.mark.parametrize("op", ["latent_normalize", "latent_denormalize"])
def test_latent_harness_rejects_fp32_output_for_bf16_input(op):
    args = argparse.Namespace(op=op, batch=2, seq=7, seed=386)
    case = make_operator_case(args, torch.bfloat16, torch.device("cpu"))
    # Numerically accurate FP32 output must still fail the BF16 output contract.
    wrong = run_operator_suite(
        op, cases=[case], candidates=[CandidateSpec(name="wrong-dtype", fn=case.gold_fn)]
    )
    assert not wrong.passed

    def correct(**inputs):
        return case.gold_fn(**inputs).to(inputs["x"].dtype)

    assert run_operator_suite(
        op, cases=[case], candidates=[CandidateSpec(name="correct-dtype", fn=correct)]
    ).passed


@pytest.mark.parametrize("op", ["latent_normalize", "latent_denormalize"])
def test_latent_input_builder_rejects_fp16(op):
    args = argparse.Namespace(op=op, batch=2, seq=7, seed=386)
    with pytest.raises(ValueError, match="only float32 and bfloat16"):
        make_operator_case(args, torch.float16, torch.device("cpu"))


@pytest.mark.parametrize("op", ["latent_normalize", "latent_denormalize"])
def test_latent_cli_rejects_fp16_without_traceback(op):
    root = Path(__file__).resolve().parents[3]
    result = subprocess.run(
        [
            sys.executable,
            "tools/validation/operators/check_operator.py",
            "--op",
            op,
            "--candidate",
            "pytorch",
            "--device",
            "cpu",
            "--dtype",
            "fp16",
        ],
        cwd=root,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 2
    assert f"{op} supports only --dtype fp32 or bf16" in result.stderr
    assert "Traceback" not in result.stderr
