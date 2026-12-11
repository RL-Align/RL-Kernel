# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

import importlib.util
import json

import pytest
import torch

from rl_engine.reference.activation.final_logit_softcap import NativeFinalLogitSoftcapOp
from rl_engine.reference.logprob.batch_invariant_logp import NativeBatchInvariantLogpOp
from rl_engine.validation.ablation.gemma_softcap import _compare, run_logit_softcap_ablation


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
    report = run_logit_softcap_ablation(logits, targets)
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


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required")
def test_registry_triton_softcap_ablation():
    if importlib.util.find_spec("triton") is None:
        pytest.skip("Triton not installed")
    from rl_engine.backends.shared.triton.activation.final_logit_softcap import (
        TritonFinalLogitSoftcapOp,
    )
    from rl_engine.backends.shared.triton.logprob.batch_invariant_logp import (
        TritonBatchInvariantLogpOp,
    )
    from rl_engine.runtime.registry import kernel_registry

    logits = torch.zeros((2, 262144), device="cuda", dtype=torch.bfloat16)
    logits[0, 0], logits[0, 1] = 45.0, -13.0
    logits[1, 0], logits[1, 1] = -35.0, 12.0
    targets = torch.tensor([1, 0], device="cuda")
    softcap = kernel_registry.get_op("final_logit_softcap", device=logits.device)
    logprob = kernel_registry.get_op("batch_invariant_logp", device=logits.device)
    assert isinstance(softcap, TritonFinalLogitSoftcapOp)
    assert isinstance(logprob, TritonBatchInvariantLogpOp)

    reference = logprob(softcap(logits), targets)
    disabled = logprob(logits.float(), targets)
    misplaced = softcap(disabled)
    bf16_logits = (30.0 * torch.tanh(logits / 30.0)).float()
    bf16_reference = NativeFinalLogitSoftcapOp()(logits)
    bf16_diff = (logprob(bf16_logits, targets) - logprob(bf16_reference, targets)).abs()
    report = run_logit_softcap_ablation(logits, targets, use_registry=True)
    native = run_logit_softcap_ablation(logits, targets)

    assert report["reference_implementations"]["softcap"] == type(softcap).__name__
    assert report["reference_implementations"]["logprob"] == type(logprob).__name__
    assert report["arms"]["bf16_arithmetic"]["pre_lse_logits"] == (
        native["arms"]["bf16_arithmetic"]["pre_lse_logits"]
    )
    assert report["arms"]["control"]["selected_score"]["bitwise_mismatch_count"] == 0
    assert report["arms"]["disabled"]["first_drift_stage"] == "pre_lse_logits"
    assert report["arms"]["disabled"]["selected_score"]["bitwise_mismatch_count"] == 2
    assert report["arms"]["disabled"]["selected_score"]["max_abs"] == pytest.approx(
        (disabled - reference).abs().max().item(), abs=1e-6
    )
    assert report["arms"]["bf16_arithmetic"]["selected_score"]["max_abs"] == pytest.approx(
        bf16_diff.max().item(), abs=1e-6
    )
    assert report["arms"]["after_logprob"]["score_semantics"] == "unnormalized_score"
    assert report["arms"]["after_logprob"]["selected_score"]["max_abs"] == pytest.approx(
        (misplaced - reference).abs().max().item(), abs=1e-6
    )
    mask = torch.tensor([True, False], device="cuda")
    masked_targets = torch.tensor([1, -999], device="cuda")
    masked = run_logit_softcap_ablation(logits, masked_targets, active_mask=mask, use_registry=True)
    assert masked["arms"]["disabled"]["selected_score"]["active_count"] == 1
    assert masked["arms"]["disabled"]["selected_score"]["bitwise_mismatch_count"] == 1


def test_active_mask_and_noncontiguous_rows(device):
    logits = torch.tensor(
        [[[45.0, -13.0], [12.0, -7.0]], [[8.0, 20.0], [-35.0, 1.0]]], device=device
    ).transpose(0, 1)
    targets = torch.tensor([[0, -999], [1, 0]], device=device)
    mask = torch.tensor([[True, False], [False, True]], device=device)
    report = run_logit_softcap_ablation(logits, targets, active_mask=mask)
    assert report["provenance"]["active_rows"] == 2
    assert report["arms"]["disabled"]["selected_score"]["active_count"] == 2
    assert report["arms"]["disabled"]["pre_lse_logits"]["active_count"] == 4
    assert report["arms"]["disabled"]["pre_lse_logits"]["first_mismatch_index"] == [0, 0, 0]
    # The first active row selects its dominant token and both scores round to
    # zero; the second active row is the first selected-score mismatch.
    assert report["arms"]["disabled"]["selected_score"]["first_mismatch_index"] == [1, 1]


def test_no_drift_is_not_forced_and_bitwise_zero_is_distinguished(device):
    logits = torch.zeros((1, 1), device=device)
    report = run_logit_softcap_ablation(logits, torch.zeros(1, device=device, dtype=torch.long))
    assert all(arm["first_drift_stage"] is None for arm in report["arms"].values())
    for dtype in (torch.float16, torch.bfloat16, torch.float32):
        a = torch.tensor([-0.0, 1.0], device=device, dtype=dtype)
        b = torch.tensor([0.0, 1.0], device=device, dtype=dtype)
        result = _compare(a, b, torch.tensor([True, True], device=device))
        assert result["bitwise_mismatch_count"] == 1
        assert result["first_mismatch_index"] == [0]
        assert result["max_abs"] == 0


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_input_dtypes_and_repeated_report(dtype, device):
    logits = torch.tensor([[45, 3, -5], [0, 10, -20]], dtype=dtype, device=device)
    targets = torch.tensor([0, 2], device=device, dtype=torch.int32)
    first = run_logit_softcap_ablation(logits, targets)
    assert first == run_logit_softcap_ablation(logits, targets)
    assert first["provenance"]["input_dtype"] == str(dtype)
    assert first["arms"]["control"]["selected_score"]["bitwise_mismatch_count"] == 0
    assert first["arms"]["bf16_arithmetic"]["comparison_input_dtype"] == "torch.bfloat16"
    assert first["arms"]["bf16_arithmetic"]["input_quantized_for_comparison"] == (
        dtype != torch.bfloat16
    )


def test_bf16_arithmetic_uses_the_same_quantized_input_for_both_paths(device):
    # These FP32 values change on conversion to BF16, exposing a comparison
    # that accidentally includes input quantization in the arithmetic arm.
    logits = torch.tensor([[45.13, -13.06, 0.251]], device=device)
    target = torch.tensor([1], device=device)
    arm = run_logit_softcap_ablation(logits, target)["arms"]["bf16_arithmetic"]
    common = logits.to(torch.bfloat16)
    # Independently spell out each declared rounding boundary.
    scaled = (common.float() / 30.0).to(torch.bfloat16)
    activation = torch.tanh(scaled.float()).to(torch.bfloat16)
    low = (activation.float() * 30.0).to(torch.bfloat16).float()
    gold = (30.0 * torch.tanh(common.double() / 30.0)).float()
    expected_max = (low - gold).abs().max().item()
    assert arm["pre_lse_logits"]["max_abs"] == pytest.approx(expected_max, abs=1e-5)
    low_score = low.double()[0, 1] - torch.logsumexp(low.double()[0], dim=0)
    gold_score = gold.double()[0, 1] - torch.logsumexp(gold.double()[0], dim=0)
    assert arm["selected_score"]["max_abs"] == pytest.approx(
        (low_score - gold_score).abs().item(), abs=1e-5
    )
    assert arm["input_quantized_for_comparison"]


def test_ablation_ignores_nonfinite_inactive_rows(device):
    logits = torch.tensor([[45.0, -13.0], [float("nan"), float("inf")]], device=device)
    targets = torch.tensor([1, -100], device=device)
    mask = torch.tensor([True, False], device=device)
    report = run_logit_softcap_ablation(logits, targets, active_mask=mask)
    assert report["provenance"]["active_rows"] == 1
    assert report["arms"]["control"]["first_drift_stage"] is None
    json.dumps(report, allow_nan=False)


@pytest.mark.parametrize("vocab", [257, 262144])
def test_vocab_tail_and_batch_placement_invariance(device, vocab):
    logits = torch.zeros((2, vocab), dtype=torch.bfloat16, device=device)
    logits[0, 0], logits[0, -1] = 45.0, -13.0
    logits[1, 0], logits[1, -1] = -35.0, 12.0
    targets = torch.tensor([vocab - 1, 0], device=device)
    report = run_logit_softcap_ablation(logits, targets)
    assert report["arms"]["control"]["selected_score"]["bitwise_mismatch_count"] == 0
    assert report["arms"]["disabled"]["selected_score"]["bitwise_mismatch_count"] == 2

    softcap, logprob = NativeFinalLogitSoftcapOp(), NativeBatchInvariantLogpOp()
    all_scores = logprob(softcap(logits), targets)
    single_score = logprob(softcap(logits[1:2]), targets[1:2])
    assert torch.equal(
        all_scores[1:2].contiguous().view(torch.uint8), single_score.view(torch.uint8)
    )


def test_invalid_inputs_are_rejected():
    logits = torch.ones((2, 3))
    targets = torch.tensor([0, 1])
    with pytest.raises(ValueError, match="target_ids must"):
        run_logit_softcap_ablation(logits, targets.float())
    with pytest.raises(ValueError, match="within the vocabulary"):
        run_logit_softcap_ablation(logits, torch.tensor([0, 3]))
    with pytest.raises(ValueError, match="at least one"):
        run_logit_softcap_ablation(logits, targets, active_mask=torch.zeros(2, dtype=torch.bool))
    with pytest.raises(ValueError, match="finite"):
        run_logit_softcap_ablation(logits * float("nan"), targets)
    with pytest.raises(ValueError, match="active_mask"):
        run_logit_softcap_ablation(logits, targets, active_mask=torch.ones(2))
