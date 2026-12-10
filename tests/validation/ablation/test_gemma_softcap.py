# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

import json
import subprocess
import sys

import pytest
import torch

from rl_engine.validation.ablation.gemma_softcap import _compare, run_softcap_ablation


@pytest.fixture(
    params=[
        "cpu",
        pytest.param(
            "cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required")
        ),
    ]
)
def device(request):
    return request.param


def test_fixed_replay_detects_each_softcap_fault(device):
    logits = torch.tensor([[45.0, -13.0, 0.25], [-35.0, 12.0, 3.0]], device=device)
    targets = torch.tensor([1, 0], device=device)
    original_logits, original_targets = logits.clone(), targets.clone()
    report = run_softcap_ablation(logits, targets)
    arms = report["arms"]

    assert arms["control"]["first_drift_stage"] is None
    assert arms["control"]["selected_score"]["bitwise_mismatch_count"] == 0
    for name in ("disabled", "bf16_arithmetic", "after_logprob"):
        assert arms[name]["first_drift_stage"] == "pre_lse_logits"
        assert arms[name]["selected_score"]["bitwise_mismatch_count"] > 0
        assert arms[name]["selected_score"]["first_mismatch_index"] == [0]

    # Independent FP64 calculation for the two placement extremes.
    x = logits.double()
    cap = 30 * torch.tanh(x / 30)
    ref = cap.gather(-1, targets[:, None]).squeeze(-1) - torch.logsumexp(cap, -1)
    uncapped = x.gather(-1, targets[:, None]).squeeze(-1) - torch.logsumexp(x, -1)
    misplaced = 30 * torch.tanh(uncapped / 30)
    assert arms["disabled"]["selected_score"]["max_abs"] == pytest.approx(
        (uncapped - ref).abs().max().item(), rel=1e-5, abs=1e-5
    )
    assert arms["after_logprob"]["selected_score"]["max_abs"] == pytest.approx(
        (misplaced - ref).abs().max().item(), rel=1e-5, abs=1e-5
    )
    assert torch.equal(logits, original_logits) and torch.equal(targets, original_targets)


def test_active_mask_and_noncontiguous_rows(device):
    logits = torch.tensor(
        [[[45.0, -13.0], [12.0, -7.0]], [[8.0, 20.0], [-35.0, 1.0]]], device=device
    ).transpose(0, 1)
    targets = torch.tensor([[0, -999], [1, 0]], device=device)
    mask = torch.tensor([[True, False], [False, True]], device=device)
    report = run_softcap_ablation(logits, targets, active_mask=mask)
    assert report["provenance"]["active_rows"] == 2
    assert report["arms"]["disabled"]["selected_score"]["active_count"] == 2
    assert report["arms"]["disabled"]["pre_lse_logits"]["active_count"] == 4
    assert report["arms"]["disabled"]["selected_score"]["first_mismatch_index"] in ([0, 0], [1, 1])


def test_no_drift_is_not_forced_and_bitwise_zero_is_distinguished(device):
    logits = torch.zeros((1, 1), device=device)
    report = run_softcap_ablation(logits, torch.zeros(1, device=device, dtype=torch.long))
    assert all(arm["first_drift_stage"] is None for arm in report["arms"].values())
    a = torch.tensor([-0.0, 1.0], device=device)
    b = torch.tensor([0.0, 1.0], device=device)
    result = _compare(a, b, torch.tensor([True, True], device=device))
    assert result["bitwise_mismatch_count"] == 1
    assert result["first_mismatch_index"] == [0]
    assert result["max_abs"] == 0


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_input_dtypes_and_repeated_report(dtype, device):
    logits = torch.tensor([[45, 3, -5], [0, 10, -20]], dtype=dtype, device=device)
    targets = torch.tensor([0, 2], device=device, dtype=torch.int32)
    first = run_softcap_ablation(logits, targets)
    assert first == run_softcap_ablation(logits, targets)
    assert first["provenance"]["input_dtype"] == str(dtype)
    assert first["arms"]["control"]["selected_score"]["bitwise_mismatch_count"] == 0


def test_invalid_inputs_are_rejected():
    logits = torch.ones((2, 3))
    targets = torch.tensor([0, 1])
    with pytest.raises(ValueError, match="target_ids must"):
        run_softcap_ablation(logits, targets.float())
    with pytest.raises(ValueError, match="within the vocabulary"):
        run_softcap_ablation(logits, torch.tensor([0, 3]))
    with pytest.raises(ValueError, match="at least one"):
        run_softcap_ablation(logits, targets, active_mask=torch.zeros(2, dtype=torch.bool))
    with pytest.raises(ValueError, match="finite"):
        run_softcap_ablation(logits * float("nan"), targets)
    with pytest.raises(ValueError, match="active_mask"):
        run_softcap_ablation(logits, targets, active_mask=torch.ones(2))


def test_cli_emits_reproducible_json():
    command = [sys.executable, "-m", "rl_engine.validation.ablation.gemma_softcap", "--rows", "2"]
    report = json.loads(subprocess.check_output(command, text=True))
    assert report["provenance"]["seed"] == 415
    assert report["provenance"]["input_source"] == "synthetic"
    assert report["arms"]["control"]["selected_score"]["bitwise_mismatch_count"] == 0
