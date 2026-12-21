# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

import importlib.util
import json

import pytest
import torch

from rl_engine.reference.activation.final_logit_softcap import NativeFinalLogitSoftcapOp
from rl_engine.reference.attention.cp_attention import DeterministicCPAttentionReferenceOp
from rl_engine.reference.attention.stateful_kv import StatefulKVCache
from rl_engine.reference.embedding.lm_head import NativeLMHeadOp
from rl_engine.reference.logprob.batch_invariant_logp import NativeBatchInvariantLogpOp
from rl_engine.validation.ablation.gemma4_overlay import gemma4_ablation_overlay
from rl_engine.validation.ablation.gemma4_softcap import run_logit_softcap_ablation as run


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
    report = run(logits, targets)
    arms = report["arms"]

    specs = {
        p["name"]: p
        for p in gemma4_ablation_overlay()["gemma4"]["subprobes"]
        if p["task"] == "ablation_logit_softcap"
    }
    assert {name: arm["probe"] for name, arm in arms.items()} == specs
    assert report["runtime_outputs"] is None
    assert report["control_pairs"] == {}
    assert report["schema_version"] == "rlkernel.gemma4.softcap_ablation.v2"
    assert report["repeat_control"]["first_drift"] is None
    assert arms["softcap_batch_composition"]["control_passed"] is True
    for name in ("softcap_disabled", "softcap_bf16_arithmetic", "softcap_after_logprob"):
        assert arms[name]["control_passed"] is None
        assert arms[name]["first_drift"] == "pre_lse_logits"
        assert arms[name]["selected_score"]["bitwise_mismatch_count"] > 0
        assert arms[name]["selected_score"]["first_mismatch_index"] == [0]

    # Independent FP64 calculation for the two placement extremes.
    x = logits.double()
    cap = 30 * torch.tanh(x / 30)
    ref = cap.gather(-1, targets[:, None]).squeeze(-1) - torch.logsumexp(cap, -1)
    uncapped = x.gather(-1, targets[:, None]).squeeze(-1) - torch.logsumexp(x, -1)
    misplaced = 30 * torch.tanh(uncapped / 30)
    assert arms["softcap_disabled"]["selected_score"]["max_abs"] == pytest.approx(
        (uncapped - ref).abs().max().item(), rel=1e-5, abs=1e-5
    )
    assert arms["softcap_after_logprob"]["selected_score"]["max_abs"] == pytest.approx(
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
    # Hopper may prefer the compiled batch-invariant SM90 implementation.
    assert isinstance(logprob, TritonBatchInvariantLogpOp) or type(logprob).__name__ == (
        "BatchInvariantLogpSM90Op"
    )

    reference = logprob(softcap(logits), targets)
    disabled = logprob(logits.float(), targets)
    misplaced = softcap(disabled)
    bf16_logits = (30.0 * torch.tanh(logits / 30.0)).float()
    bf16_reference = NativeFinalLogitSoftcapOp()(logits)
    bf16_diff = (logprob(bf16_logits, targets) - logprob(bf16_reference, targets)).abs()
    report = run(logits, targets, use_registry=True)
    native = run(logits, targets)

    assert report["arms"]["softcap_batch_composition"]["control_passed"] is True
    expected = report["provenance"]["preferred_backend"]
    actual = {"softcap": type(softcap).__name__, "logprob": type(logprob).__name__}
    assert report["provenance"]["actual_backend"] == actual
    assert report["provenance"]["fallback"] is (expected != actual)
    assert report["reference_implementations"]["softcap"] == type(softcap).__name__
    assert report["reference_implementations"]["logprob"] == type(logprob).__name__
    assert report["arms"]["softcap_bf16_arithmetic"]["pre_lse_logits"] == (
        native["arms"]["softcap_bf16_arithmetic"]["pre_lse_logits"]
    )
    assert report["repeat_control"]["selected_score"]["bitwise_mismatch_count"] == 0
    assert report["arms"]["softcap_disabled"]["first_drift"] == "pre_lse_logits"
    assert report["arms"]["softcap_disabled"]["selected_score"]["bitwise_mismatch_count"] == 2
    assert report["arms"]["softcap_disabled"]["selected_score"]["max_abs"] == pytest.approx(
        (disabled - reference).abs().max().item(), abs=1e-6
    )
    assert report["arms"]["softcap_bf16_arithmetic"]["selected_score"]["max_abs"] == pytest.approx(
        bf16_diff.max().item(), abs=1e-6
    )
    assert report["arms"]["softcap_after_logprob"]["score_semantics"] == "unnormalized_score"
    assert report["arms"]["softcap_after_logprob"]["selected_score"]["max_abs"] == pytest.approx(
        (misplaced - reference).abs().max().item(), abs=1e-6
    )
    mask = torch.tensor([True, False], device="cuda")
    masked_targets = torch.tensor([1, -999], device="cuda")
    masked = run(
        logits, masked_targets, active_mask=mask, use_registry=True, checks=["softcap_disabled"]
    )
    assert masked["arms"]["softcap_disabled"]["selected_score"]["active_count"] == 1
    assert masked["arms"]["softcap_disabled"]["selected_score"]["bitwise_mismatch_count"] == 1


def test_active_mask_and_noncontiguous_rows(device):
    logits = torch.tensor(
        [[[45.0, -13.0], [12.0, -7.0]], [[8.0, 20.0], [-35.0, 1.0]]], device=device
    ).transpose(0, 1)
    targets = torch.tensor([[0, -999], [1, 0]], device=device)
    mask = torch.tensor([[True, False], [False, True]], device=device)
    report = run(logits, targets, active_mask=mask)
    assert report["provenance"]["active_rows"] == 2
    assert report["arms"]["softcap_disabled"]["selected_score"]["active_count"] == 2
    assert report["arms"]["softcap_disabled"]["pre_lse_logits"]["active_count"] == 4
    assert report["arms"]["softcap_disabled"]["pre_lse_logits"]["first_mismatch_index"] == [0, 0, 0]
    # The first active row selects its dominant token and both scores round to
    # zero; the second active row is the first selected-score mismatch.
    assert report["arms"]["softcap_disabled"]["selected_score"]["first_mismatch_index"] == [1, 1]


def test_no_drift_is_not_forced_and_bitwise_zero_is_distinguished(device):
    logits = torch.zeros((2, 1), device=device)
    report = run(logits, torch.zeros(2, device=device, dtype=torch.long))
    assert all(arm["first_drift"] is None for arm in report["arms"].values())
    runtime_outputs = run(
        logits[:1], runtime_outputs={"capped_logits": -logits[:1]}, checks=["runtime_outputs"]
    )["runtime_outputs"]
    assert runtime_outputs["mismatches"] == {"pre_lse_logits": 1}
    assert runtime_outputs["pre_lse_logits"]["first_mismatch_index"] == [0, 0]
    assert runtime_outputs["pre_lse_logits"]["max_abs"] == 0
    assert runtime_outputs["pre_lse_logits"]["signed_zero_only"] is True


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_input_dtypes_and_repeated_report(dtype, device):
    logits = torch.tensor([[45, 3, -5], [0, 10, -20]], dtype=dtype, device=device)
    targets = torch.tensor([0, 2], device=device, dtype=torch.int32)
    first = run(logits, targets)
    assert first == run(logits, targets)
    assert first["provenance"]["input_dtype"] == str(dtype)
    assert first["repeat_control"]["selected_score"]["bitwise_mismatch_count"] == 0
    assert first["arms"]["softcap_bf16_arithmetic"]["comparison_input_dtype"] == "torch.bfloat16"
    assert first["arms"]["softcap_bf16_arithmetic"]["input_quantized_for_comparison"] == (
        dtype != torch.bfloat16
    )


def test_bf16_arithmetic_uses_the_same_quantized_input_for_both_paths(device):
    # These FP32 values change on conversion to BF16, exposing a comparison
    # that accidentally includes input quantization in the arithmetic arm.
    logits = torch.tensor([[45.13, -13.06, 0.251]], device=device)
    target = torch.tensor([1], device=device)
    arm = run(logits, target, checks=["softcap_bf16_arithmetic"])["arms"]["softcap_bf16_arithmetic"]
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
    report = run(logits, targets, active_mask=mask, checks=["repeat_control"])
    assert report["provenance"]["active_rows"] == 1
    assert report["repeat_control"]["first_drift"] is None
    json.dumps(report, allow_nan=False)


@pytest.mark.parametrize("vocab", [257, 262144])
def test_vocab_tail_and_batch_placement_invariance(device, vocab):
    logits = torch.zeros((2, vocab), dtype=torch.bfloat16, device=device)
    logits[0, 0], logits[0, -1] = 45.0, -13.0
    logits[1, 0], logits[1, -1] = -35.0, 12.0
    targets = torch.tensor([vocab - 1, 0], device=device)
    report = run(logits, targets)
    assert report["repeat_control"]["selected_score"]["bitwise_mismatch_count"] == 0
    assert report["arms"]["softcap_disabled"]["selected_score"]["bitwise_mismatch_count"] == 2

    control = report["arms"]["softcap_batch_composition"]
    assert control["control_passed"] is True
    assert control["mismatches"] == {"pre_lse_logits": 0, "selected_score": 0}
    assert control["batch_rows"] == 2
    assert control["selected_score"]["active_count"] == 2


def test_batch_dependent_score_passes_repeat_but_fails_c1(monkeypatch, device):
    original = NativeBatchInvariantLogpOp.__call__

    def bad_logprob(self, logits, targets):
        result = original(self, logits, targets)
        if targets.numel() > 1:
            result[1, 0] = torch.nextafter(result[1, 0], result.new_tensor(torch.inf))
        return result

    monkeypatch.setattr(NativeBatchInvariantLogpOp, "__call__", bad_logprob)
    logits = torch.zeros(2, 2, 3, device=device)
    ids = torch.tensor([[0, -1], [1, -1]], device=device)
    report = run(logits, ids, active_mask=ids >= 0)
    assert report["repeat_control"]["first_drift"] is None
    control = report["arms"]["softcap_batch_composition"]
    assert control["control_passed"] is False
    assert control["first_drift"] == "selected_score"
    assert control["mismatches"] == {"pre_lse_logits": 0, "selected_score": 1}
    assert control["selected_score"]["first_mismatch_index"] == [1, 0]
    # The unmodified score is -log(3), so one ULP is exactly 2**-23.
    assert control["selected_score"]["max_abs"] == 2**-23


@pytest.mark.parametrize("checks", [None, ["C1"], ["softcap_batch_composition"]])
@pytest.mark.parametrize("masked", [False, True])
def test_local_c1_needs_two_active_rows_before_dispatch(monkeypatch, device, masked, checks):
    from rl_engine.runtime.registry import kernel_registry

    def unexpected(*args, **kwargs):
        pytest.fail("C1 must validate the active batch before resolving operators")

    monkeypatch.setattr(kernel_registry, "get_op", unexpected)
    logits = torch.zeros(2 if masked else 1, 3, device=device)
    mask = torch.tensor([False, True], device=device) if masked else None
    targets = torch.tensor([-100, 1], device=device) if masked else None
    with pytest.raises(ValueError, match="C1.*at least two active rows.*checks"):
        run(logits, targets, active_mask=mask, checks=checks, use_registry=True)


def test_c1_reports_position_dependent_drift_for_two_supplied_rows(monkeypatch):
    original = NativeFinalLogitSoftcapOp.forward

    def bad_softcap(self, x):
        result = original(self, x)
        if x.shape[0] > 1:
            result[-1, 0] = -0.0
        return result

    monkeypatch.setattr(NativeFinalLogitSoftcapOp, "forward", bad_softcap)
    report = run(torch.tensor([[2.0, 0.0, 0.0], [0.0, 0.0, 1.0]]))
    control = report["arms"]["softcap_batch_composition"]
    assert control["batch_rows"] == 2
    assert control["pre_lse_logits"]["first_mismatch_index"] == [1, 0]
    assert control["control_passed"] is False
    assert control["mismatches"] == {"pre_lse_logits": 1}
    assert control["first_drift"] == "pre_lse_logits"
    assert "softcap_after_logprob" not in report["arms"]
    assert report["scope"] == "softcap_only"
    assert "logprob" not in report["reference_implementations"]


def test_runtime_captures_are_separate_and_masked():
    logits = torch.tensor([[45.0, -13.0], [-35.0, 12.0]])
    targets = torch.tensor([1, 0])
    capped = NativeFinalLogitSoftcapOp()(logits)
    scores = NativeBatchInvariantLogpOp()(capped, targets)
    scores[1] += 1
    report = run(logits, targets, runtime_outputs={"capped_logits": capped, "logprob": scores})
    assert report["runtime_outputs"]["mismatches"] == {"pre_lse_logits": 0, "selected_score": 1}
    assert report["runtime_outputs"]["first_drift"] == "selected_score"
    assert report["runtime_outputs"]["selected_score"]["first_mismatch_index"] == [1]
    assert report["arms"] == run(logits, targets)["arms"]
    scores[1] = torch.nan
    masked = run(
        logits,
        targets,
        active_mask=targets > 0,
        runtime_outputs={"logprob": scores},
        checks=["runtime_outputs"],
    )
    assert masked["runtime_outputs"]["mismatches"] == {"selected_score": 0}
    json.dumps(masked, allow_nan=False)


def test_registry_fallback_compares_actual_and_preferred(monkeypatch):
    from rl_engine.runtime.registry import OpBackend, kernel_registry

    logits, targets = torch.ones(2, 3), torch.tensor([0, 1])
    normal = run(logits, targets, use_registry=True)
    assert normal["provenance"]["fallback"] is False
    # Simulate an unavailable first choice without importing GPU modules.
    monkeypatch.setitem(
        kernel_registry._priority_map["cpu"],
        "final_logit_softcap",
        [OpBackend.TRITON_FINAL_LOGIT_SOFTCAP, OpBackend.PYTORCH_NATIVE_FINAL_LOGIT_SOFTCAP],
    )
    monkeypatch.setattr(kernel_registry, "_instance_cache", {})
    monkeypatch.setattr(kernel_registry, "_failed_backends", {"TRITON_FINAL_LOGIT_SOFTCAP"})
    route = run(logits, targets, use_registry=True)["provenance"]
    assert route["preferred_backend"]["softcap"] == "TritonFinalLogitSoftcapOp"
    assert route["actual_backend"]["softcap"] == "NativeFinalLogitSoftcapOp"
    assert route["fallback"] is True


@pytest.mark.parametrize("bad_op", ["final_logit_softcap", "batch_invariant_logp"])
def test_runtime_reference_is_independent_of_selected_backend(monkeypatch, bad_op):
    from rl_engine.runtime.registry import kernel_registry

    x, ids = torch.tensor([[45.0, 1.0], [-35.0, 2.0]]), torch.tensor([0, 1])
    cap, score = NativeFinalLogitSoftcapOp(), NativeBatchInvariantLogpOp()
    if bad_op == "final_logit_softcap":
        monkeypatch.setattr(cap, "forward", lambda logits: logits.clone())
    else:
        apply = score.apply
        monkeypatch.setattr(score, "apply", lambda *a, **kw: apply(*a, **kw) + 1)
    candidates = {"final_logit_softcap": cap, "batch_invariant_logp": score}
    monkeypatch.setattr(kernel_registry, "get_op", lambda name, device: candidates[name])
    z = cap(x)
    actual = {"capped_logits": z, "logprob": score(z, ids)}
    report = run(x, ids, runtime_outputs=actual, use_registry=True)
    assert report["repeat_control"]["first_drift"] is None
    assert report["arms"]["softcap_batch_composition"]["control_passed"]
    observed = report["runtime_outputs"]
    assert observed["first_drift"] == (
        "pre_lse_logits" if bad_op == "final_logit_softcap" else "selected_score"
    )
    assert observed["reference_implementations"] == {
        "softcap": "NativeFinalLogitSoftcapOp",
        "logprob": "NativeBatchInvariantLogpOp",
    }
    assert (
        observed
        == run(x, ids, runtime_outputs=actual, checks=["runtime_outputs"])["runtime_outputs"]
    )


@pytest.mark.parametrize("name", ["final_logit_softcap", "batch_invariant_logp"])
def test_missing_registry_entry_fails_before_scoring(monkeypatch, name):
    from rl_engine.runtime.registry import kernel_registry

    monkeypatch.delitem(kernel_registry._priority_map["cpu"], name)
    with pytest.raises(RuntimeError, match=name):
        run(torch.ones(2, 2), torch.arange(2), use_registry=True)


def test_registry_rejects_unrelated_implementation(monkeypatch):
    from rl_engine.runtime.registry import kernel_registry

    monkeypatch.setattr(kernel_registry, "get_op", lambda *a, **kw: NativeBatchInvariantLogpOp())
    with pytest.raises(RuntimeError, match="final_logit_softcap"):
        run(torch.ones(2, 2), use_registry=True, checks=["repeat_control"])


def test_invalid_inputs_are_rejected():
    logits = torch.ones((2, 3))
    targets = torch.tensor([0, 1])
    with pytest.raises(ValueError, match="target_ids must"):
        run(logits, targets.float())
    with pytest.raises(ValueError, match="within the vocabulary"):
        run(logits, torch.tensor([0, 3]))
    with pytest.raises(ValueError, match="at least one"):
        run(logits, targets, active_mask=torch.zeros(2, dtype=torch.bool))
    with pytest.raises(ValueError, match="finite"):
        run(logits * float("nan"), targets)
    with pytest.raises(ValueError, match="active_mask"):
        run(logits, targets, active_mask=torch.ones(2))
    with pytest.raises(ValueError, match="requires target_ids"):
        run(logits, runtime_outputs={"logprob": torch.zeros(2)})
    with pytest.raises(ValueError, match="pre_lse_logits"):
        run(logits, runtime_outputs={"capped_logits": logits.bfloat16()})
    with pytest.raises(ValueError, match="selected_score"):
        run(logits, targets, runtime_outputs={"logprob": torch.zeros(2, 1)})
    with pytest.raises(ValueError, match="non-finite"):
        run(logits, runtime_outputs={"capped_logits": logits * torch.nan})


def test_only_runs_requested_paths(monkeypatch):
    from rl_engine.runtime.registry import kernel_registry

    x, ids = torch.tensor([[2.0, 36.0]]), torch.tensor([0])
    calls = []

    def get_op(name, device):
        calls.append(name)
        assert name == "final_logit_softcap"
        return NativeFinalLogitSoftcapOp()

    monkeypatch.setattr(kernel_registry, "get_op", get_op)
    report = run(
        x, ids, use_registry=True, runtime_outputs={"capped_logits": x}, checks=["runtime_outputs"]
    )
    assert calls == []  # Comparing a capture alone must not dispatch the candidate again.
    assert report["runtime_outputs"]["first_drift"] == "pre_lse_logits"
    assert report["arms"] == {} and report["repeat_control"] is None
    assert "logprob" not in report["provenance"]["actual_backend"]
    report = run(x, use_registry=True, checks=["softcap_bf16_arithmetic"])
    assert calls == []  # The arithmetic pair always uses PyTorch softcap.
    assert list(report["arms"]) == ["softcap_bf16_arithmetic"]
    assert report["repeat_control"] is None


def test_selecting_one_probe_reproduces_its_full_report(device):
    x = torch.tensor([[20.0, 1.1], [-30.0, -40.1]], device=device)
    ids = torch.tensor([1, 0], device=device)
    full = run(x, ids)
    for name, expected in full["arms"].items():
        result = run(x, ids, checks=[name])
        assert result["arms"] == {name: expected}
        assert result["repeat_control"] is None
    repeat = run(x, ids, checks=["repeat_control"])
    assert repeat["repeat_control"] == full["repeat_control"] and repeat["arms"] == {}


@pytest.mark.parametrize(
    "checks,reason",
    [
        ([], "nonempty"),
        ("runtime_outputs", "sequence"),
        (["unknown"], "unknown checks"),
        (["repeat_control", "repeat_control"], "unique"),
        (["C1", "softcap_batch_composition"], "duplicate.*C1"),
        (["softcap_after_logprob"], "target_ids"),
        (["runtime_outputs"], "capped_logits or logprob"),
        (["C0"], "C0.*control_pairs.*baseline and repartitioned"),
        (["C2"], "C2.*control_pairs.*prefill and decode"),
    ],
)
def test_rejects_ambiguous_unknown_or_unavailable_checks(checks, reason):
    with pytest.raises(ValueError, match=reason):
        run(torch.zeros(2, 2), checks=checks)


def _pairs(capture):
    # Store independent snapshots, including when the two runs agree.
    second = {k: v.clone() if isinstance(v, torch.Tensor) else v for k, v in capture.items()}
    return {
        "C0": {
            "baseline": dict(capture, ownership_id="same-heads", partition_id="plan-a"),
            "repartitioned": dict(second, ownership_id="same-heads", partition_id="plan-b"),
        },
        "C1": {"alone": dict(capture, batch_size=1), "batch": dict(second, batch_size=3)},
        "C2": {"prefill": dict(capture, query_count=8), "decode": dict(second, query_count=1)},
    }


def test_saved_rows_must_be_independent_even_at_different_offsets(device):
    buffer = torch.zeros(1, 6, device=device)
    pairs = _pairs(dict(replay_id="seq", sample_id=0, position=7, raw_logits=buffer[:, :3]))
    pair = pairs["C2"]
    pair["decode"]["raw_logits"] = buffer[:, 1:4]
    with pytest.raises(ValueError, match="independent snapshots"):
        run(control_pairs={"C2": pair})

    pair["decode"]["raw_logits"] = buffer[:, 3:]
    assert run(control_pairs={"C2": pair})["control_pairs"]["C2"]["first_drift"] is None


def _tail(device="cpu"):
    raw = torch.tensor([[45.0, -13.0, 0.0]], dtype=torch.bfloat16, device=device)
    ids = torch.tensor([1], device=device)
    capped = NativeFinalLogitSoftcapOp()(raw)
    return dict(
        replay_id="weights-and-history",
        sample_id=4,
        position=7,
        target_ids=ids,
        raw_logits=raw,
        capped_logits=capped,
        logprob=NativeBatchInvariantLogpOp()(capped, ids),
    )


def test_full_report_and_explicit_control_selection(device):
    logits = torch.tensor([[45.0, -13.0, 0.0], [-35.0, 12.0, 3.0]], device=device)
    ids = torch.tensor([1, 0], device=device)
    capped = NativeFinalLogitSoftcapOp()(logits)
    runtime = {"capped_logits": capped, "logprob": NativeBatchInvariantLogpOp()(capped, ids)}
    pairs = _pairs(_tail(device))
    del pairs["C1"]  # Local C1 needs no captured pair.
    full = run(logits, ids, runtime_outputs=runtime, control_pairs=pairs)
    quick = run(logits, ids)
    assert full["arms"] == quick["arms"]
    assert full["repeat_control"] == quick["repeat_control"]
    assert full["runtime_outputs"]["mismatches"] == {"pre_lse_logits": 0, "selected_score": 0}
    assert set(full["control_pairs"]) == {"C0", "C2"}
    assert all(result["bitwise_equal"] for result in full["control_pairs"].values())
    for row in ("C0", "C2"):
        single = run(logits, ids, control_pairs={row: pairs[row]})
        assert single["control_pairs"] == {row: full["control_pairs"][row]}
        assert single["arms"] == quick["arms"]
        with pytest.raises(ValueError, match=row):
            run(
                logits,
                ids,
                control_pairs={k: v for k, v in pairs.items() if k != row},
                checks=["C0", "C1", "C2"],
            )
    controls = run(logits, ids, control_pairs=pairs, checks=["C0", "C1", "C2"])
    assert controls["control_pairs"] == full["control_pairs"]
    name = "softcap_batch_composition"
    assert controls["arms"] == {name: full["arms"][name]}
    assert controls["repeat_control"] is controls["runtime_outputs"] is None
    json.dumps(full, allow_nan=False)


def test_external_pairs_are_separate_from_local_arms_and_runtime_outputs(device):
    tail = _tail(device)
    pairs = _pairs(tail)
    pairs["C0"]["repartitioned"]["raw_logits"] = -tail["raw_logits"]
    pairs["C1"]["batch"]["capped_logits"] = tail["raw_logits"].float()
    pairs["C2"]["decode"]["logprob"] = tail["logprob"] + 1
    logits = torch.cat([tail["raw_logits"], -tail["raw_logits"]])
    ids = torch.tensor([1, 0], device=device)
    capped = NativeFinalLogitSoftcapOp()(logits)
    report = run(
        logits,
        ids,
        runtime_outputs={
            "logprob": NativeBatchInvariantLogpOp()(capped, ids),
            "capped_logits": capped,
        },
        control_pairs=pairs,
    )
    assert report["arms"]["softcap_batch_composition"]["control_passed"] is True
    assert report["runtime_outputs"]["first_drift"] is None
    checks = report["control_pairs"]
    assert checks["C0"]["first_drift"] == "raw_logits"
    assert checks["C1"]["first_drift"] == "pre_lse_logits"
    both = run(logits, ids, control_pairs=pairs, checks=["C1"])
    assert both["control_pairs"] == {"C1": checks["C1"]}
    assert both["arms"] == {
        "softcap_batch_composition": report["arms"]["softcap_batch_composition"]
    }
    external = run(control_pairs=pairs, checks=["C1"])
    assert external["control_pairs"] == both["control_pairs"] and not external["arms"]
    assert checks["C2"]["first_drift"] == "selected_score"
    assert checks["C2"]["mismatches"] == {"raw_logits": 0, "pre_lse_logits": 0, "selected_score": 1}
    for check in checks.values():
        assert check["bitwise_equal"] is False
        assert "probe" not in check and "control_passed" not in check
    json.dumps(report, allow_nan=False)


def test_pair_only_checks_partial_coverage_without_running_operators(monkeypatch):
    tail = _tail()
    del tail["raw_logits"], tail["capped_logits"]
    pairs = _pairs(tail)

    def unexpected(*args, **kwargs):
        pytest.fail("unexpected local replay")

    monkeypatch.setattr(NativeFinalLogitSoftcapOp, "forward", unexpected)
    monkeypatch.setattr(NativeBatchInvariantLogpOp, "__call__", unexpected)
    report = run(control_pairs=pairs)
    assert report["scope"] == "captured_pairs_only"
    assert not report["arms"] and "provenance" not in report
    for check in report["control_pairs"].values():
        assert check["bitwise_equal"] is True
        assert check["mismatches"] == {"selected_score": 0}
    c2 = run(control_pairs=pairs, checks=["C2"])
    assert list(c2["control_pairs"]) == ["C2"]


@pytest.mark.parametrize(
    "row,side,key,value,reason",
    [
        ("C0", "baseline", "partition_id", "plan-b", "partition_id"),
        ("C0", "baseline", "partition_id", " plan-b ", "partition_id"),
        ("C0", "baseline", "ownership_id", "other-heads", "ownership_id"),
        ("C1", "batch", "batch_size", 1, "batch_size"),
        ("C2", "prefill", "query_count", 1, "query_count"),
        ("C2", "prefill", "query_count", 9, "query_count"),
        ("C2", "decode", "query_count", 2, "query_count"),
        ("C2", "decode", "replay_id", "other-state", "replay_id"),
        ("C2", "decode", "sample_id", 5, "sample_id"),
        ("C2", "decode", "position", 6, "position"),
        ("C2", "decode", "target_ids", torch.tensor([0]), "target_ids"),
        ("C2", "decode", "target_ids", torch.tensor([1], dtype=torch.int32), "target_ids"),
        ("C2", "decode", "raw_logits", torch.ones(1, 3), "raw_logits"),
        ("C2", "decode", "capped_logits", torch.ones(2, 3), "capped_logits"),
        ("C2", "decode", "logprob", torch.tensor([torch.inf]), "non-finite"),
    ],
)
def test_incomparable_captures_are_rejected(row, side, key, value, reason):
    pairs = _pairs(_tail())
    pairs[row][side][key] = value
    with pytest.raises(ValueError, match=reason):
        run(control_pairs={row: pairs[row]})


@pytest.mark.parametrize(
    "row,left,right",
    [
        ("C0", "baseline", "repartitioned"),
        ("C1", "alone", "batch"),
        ("C2", "prefill", "decode"),
    ],
)
def test_pairs_reject_self_comparisons_but_allow_separate_rows(row, left, right, device):
    pair = _pairs(_tail(device))[row]
    scores = torch.zeros(2, device=device)
    pair[left]["logprob"] = scores[:1]
    # A different stride on a length-one view still points at the same score.
    for view in (scores[:1].detach(), scores[:1:2]):
        pair[right]["logprob"] = view
        with pytest.raises(ValueError, match="logprob.*independent"):
            run(control_pairs={row: pair})
    pair[right]["logprob"] = scores[1:]
    assert run(control_pairs={row: pair})["control_pairs"][row]["bitwise_equal"]


def test_rejects_incomplete_or_misspelled_captures():
    with pytest.raises(ValueError, match="provide logits"):
        run()
    with pytest.raises(ValueError, match="C1.*logits or control_pairs.*alone and batch"):
        run(checks=["C1"])
    with pytest.raises(ValueError, match="local checks.*require logits"):
        run(checks=["repeat_control"])
    with pytest.raises(ValueError, match="require logits"):
        run(runtime_outputs={"logprob": torch.ones(1)})
    with pytest.raises(ValueError, match="runtime_outputs"):
        run(torch.ones(2, 2), runtime_outputs={"logprobs": torch.ones(2)})
    with pytest.raises(ValueError, match="control_pairs"):
        run(control_pairs={"C3": {}})
    pairs = _pairs(_tail())
    del pairs["C2"]["decode"]["raw_logits"]
    with pytest.raises(ValueError, match="identical capture fields"):
        run(control_pairs=pairs)
    del pairs["C2"]["decode"]
    with pytest.raises(ValueError, match="prefill and decode"):
        run(control_pairs=pairs)


def test_scores_require_matching_targets_but_logits_do_not():
    tail = _tail()
    del tail["target_ids"]
    with pytest.raises(ValueError, match="logprob requires target_ids"):
        run(control_pairs=_pairs(tail))
    tail["target_ids"] = torch.tensor([3])
    with pytest.raises(ValueError, match="outside vocabulary"):
        run(control_pairs=_pairs(tail))
    del tail["logprob"], tail["target_ids"]
    control_pairs = run(control_pairs=_pairs(tail))["control_pairs"]
    assert control_pairs["C2"]["mismatches"] == {"raw_logits": 0, "pre_lse_logits": 0}


def test_capture_order_and_signed_zero_survive_bf16_raw_inputs():
    tail = _tail()
    tail["raw_logits"] = tail.pop("raw_logits")  # Deliberately last in insertion order.
    pairs = _pairs(tail)
    decode = pairs["C2"]["decode"]
    decode["raw_logits"] = tail["raw_logits"].clone()
    decode["raw_logits"][0, -1] = -0.0
    decode["logprob"] = tail["logprob"] + 1
    result = run(control_pairs=pairs, checks=["C2"])["control_pairs"]["C2"]
    assert result["first_drift"] == "raw_logits"
    assert result["raw_logits"]["first_mismatch_index"] == [0, 2]
    assert result["raw_logits"]["max_abs"] == 0
    assert result["raw_logits"]["signed_zero_only"] is True
    assert result["selected_score"]["signed_zero_only"] is False
    assert result["mismatches"] == {"raw_logits": 1, "pre_lse_logits": 0, "selected_score": 1}


def test_score_only_rejects_nonfinite_reference_logits(monkeypatch, device):
    # An unselected -inf disappears inside logsumexp and leaves a plausible zero score.
    def broken_softcap(self, x):
        return x.new_tensor([[-torch.inf, 0.0]])

    monkeypatch.setattr(NativeFinalLogitSoftcapOp, "forward", broken_softcap)
    with pytest.raises(ValueError, match="non-finite.*pre_lse_logits"):
        run(
            torch.zeros(1, 2, device=device),
            torch.tensor([1], device=device),
            runtime_outputs={"logprob": torch.zeros(1, device=device)},
            checks=["runtime_outputs"],
        )


def test_after_logprob_rejects_overflow_before_saturation(device):
    limit = torch.finfo(torch.float32).max
    with pytest.raises(ValueError, match="non-finite.*selected_score"):
        run(
            torch.tensor([[limit, -limit]], device=device),
            torch.tensor([1], device=device),
            checks=["softcap_after_logprob"],
        )


def test_bf16_input_overflow_is_not_hidden_by_tanh_saturation():
    logits = torch.full((1, 2), torch.finfo(torch.float32).max)
    with pytest.raises(ValueError, match="overflow"):
        run(logits, checks=["softcap_bf16_arithmetic"])
    assert run(logits, checks=["repeat_control"])["repeat_control"]["first_drift"] is None


def test_external_capture_cannot_make_an_unserializable_report():
    logits = torch.zeros(2, 1)
    scores = torch.full((2,), torch.finfo(torch.float32).max)
    with pytest.raises(ValueError, match="non-finite"):
        run(
            logits,
            torch.zeros(2, dtype=torch.long),
            runtime_outputs={"logprob": scores},
            checks=["runtime_outputs"],
        )


def test_c1_rejects_a_broadcastable_but_truncated_kernel_output(monkeypatch):
    original = NativeFinalLogitSoftcapOp.forward

    def truncated(self, x):
        result = original(self, x)
        return result[:, :1] if len(x) == 1 else result

    monkeypatch.setattr(NativeFinalLogitSoftcapOp, "forward", truncated)
    with pytest.raises(ValueError, match="aligned FP32"):
        run(torch.zeros(2, 3), checks=["softcap_batch_composition"])


def _attention_inputs(device):
    rng = torch.Generator().manual_seed(415)

    def rand(*shape):
        return torch.randn(*shape, generator=rng).to(device)

    # Four query heads, two KV heads and eight positions. Each head shard
    # contains a complete GQA group. The projection covers the full vocabulary.
    return rand(1, 4, 8, 8), rand(1, 2, 8, 8), rand(1, 2, 8, 8), rand(257, 32)


def _capture_last(context, weight, *, position, **metadata):
    # Project and score the whole prefill before selecting the matching token.
    hidden = context.transpose(1, 2).flatten(2).squeeze(0)
    raw = NativeLMHeadOp().forward_fp32(hidden, weight)
    ids = torch.full((len(raw),), len(weight) - 1, dtype=torch.long, device=raw.device)
    capped = NativeFinalLogitSoftcapOp()(raw)
    scores = NativeBatchInvariantLogpOp()(capped, ids)
    return dict(
        replay_id="seed-415",
        sample_id=0,
        position=position,
        target_ids=ids[-1:],
        raw_logits=raw[-1:],
        capped_logits=capped[-1:],
        logprob=scores[-1:],
        **metadata,
    )


def test_c0_compares_independently_computed_head_shards(device):
    q, k, v, weight = _attention_inputs(device)
    attend = DeterministicCPAttentionReferenceOp(strict_bitwise=True).forward_fp32_with_lse
    full, _ = attend(q, k, v)
    # Simulate two contiguous head partitions on one device, without a process group.
    shards = [
        attend(q_part, k_part, v_part)[0]
        for q_part, k_part, v_part in zip(q.chunk(2, 1), k.chunk(2, 1), v.chunk(2, 1), strict=True)
    ]
    baseline = _capture_last(
        full, weight, position=full.size(2) - 1, ownership_id="kv-0-0-1-1", partition_id="one"
    )

    def check(parts):
        gathered = torch.cat(parts, dim=1)
        candidate = _capture_last(
            gathered,
            weight,
            position=gathered.size(2) - 1,
            ownership_id="kv-0-0-1-1",
            partition_id="two",
        )
        pair = {"baseline": baseline, "repartitioned": candidate}
        return run(control_pairs={"C0": pair})["control_pairs"]["C0"]

    assert check(shards)["bitwise_equal"] is True
    # Deliberately assemble the buffers in the wrong order despite valid metadata.
    wrong = check(shards[::-1])
    assert wrong["first_drift"] == "raw_logits"
    assert wrong["bitwise_equal"] is False


def test_c2_compares_full_prefill_with_one_query_from_stateful_cache(device):
    q, k, v, weight = _attention_inputs(device)
    attend = DeterministicCPAttentionReferenceOp(strict_bitwise=True).forward_fp32_with_lse
    full, _ = attend(q, k, v)
    prefill = _capture_last(full, weight, position=full.size(2) - 1, query_count=full.size(2))
    cache = StatefulKVCache.allocate(
        n_layers=1,
        batch=1,
        n_kv_heads=k.size(1),
        max_seq_len=k.size(2),
        head_dim=k.size(3),
        dtype=k.dtype,
        device=device,
    )
    cache.write(k[:, :, :-1], v[:, :, :-1])
    cache.write(k[:, :, -1:], v[:, :, -1:])

    def check():
        ck, cv, length = cache.read()
        assert length == q.size(2)
        step, _ = attend(q[:, :, -1:], ck, cv)
        decode = _capture_last(step, weight, position=length - 1, query_count=step.size(2))
        pair = {"prefill": prefill, "decode": decode}
        return run(control_pairs={"C2": pair})["control_pairs"]["C2"]

    assert check()["mismatches"] == {"raw_logits": 0, "pre_lse_logits": 0, "selected_score": 0}
    cache.v[0, 0, 0, -2, 0] += 5
    corrupted = check()
    assert corrupted["first_drift"] == "raw_logits"
    assert corrupted["bitwise_equal"] is False
