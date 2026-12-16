# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

import json
from unittest.mock import patch

import pytest
import torch

from rl_engine.contracts.diagnostics.attention_matrix import attention_debug_matrix
from rl_engine.validation.ablation.gemma4_overlay import (
    compare_gemma4_boundaries,
    gemma4_ablation_overlay,
)


@pytest.fixture(params=["cpu", "cuda", "rocm"])
def device(request):
    if request.param == "cpu":
        return torch.device("cpu")
    if not torch.cuda.is_available() or (torch.version.hip is not None) != (
        request.param == "rocm"
    ):
        pytest.skip(f"{request.param} required")
    return torch.device("cuda")


def test_overlay_preserves_canonical_matrix_and_is_independent():
    base = attention_debug_matrix()
    manifest = gemma4_ablation_overlay()
    assert json.loads(json.dumps(manifest)) == manifest
    extra = manifest.pop("gemma4")
    assert manifest == base
    assert extra["scope"] == "diagnostic-only"
    assert extra["platforms"] == ["cuda", "rocm"]
    manifest["rows"].clear()
    extra["subprobes"][0]["name"] = "mutated"
    fresh = gemma4_ablation_overlay()
    assert fresh["rows"] == base["rows"]
    assert fresh["gemma4"]["subprobes"][0]["name"] != "mutated"


def test_rfc_tasks_and_parent_expectations():
    matrix = gemma4_ablation_overlay()
    probes = matrix["gemma4"]["subprobes"]
    rows = {row["id"]: row for row in matrix["rows"]}
    assert {p["task"] for p in probes} == {
        "ablation_hybrid_layer_type",
        "ablation_rope_family",
        "ablation_global_k_eq_v",
        "ablation_attention_window_mask",
        "ablation_gelu_tanh",
        "ablation_tied_weight",
        "ablation_logit_softcap",
        "ablation_hybrid_kv_cache",
        "ablation_distributed_ownership",
    }
    assert len({p["name"] for p in probes}) == len(probes)
    for probe in probes:
        assert probe["row"] != "A0"
        assert probe["expected"] == rows[probe["row"]]["expected"]
    assert {p["row"] for p in probes if p["task"] == "ablation_distributed_ownership"} == {
        "A4",
        "C0",
    }
    assert {p["name"] for p in probes if p["task"] == "ablation_logit_softcap"} == {
        "softcap_disabled",
        "softcap_bf16_arithmetic",
        "softcap_after_logprob",
        "softcap_batch_composition",
    }
    assert {p["row"] for p in probes if p["expected"] == "exact_zero"} == {"C0", "C1", "C2"}


def test_ownership_gates_cannot_produce_drift_numbers():
    for probe in gemma4_ablation_overlay()["gemma4"]["subprobes"]:
        if probe["row"] == "A4":
            with pytest.raises(ValueError, match="comparability gate"):
                compare_gemma4_boundaries(probe["name"], {}, {})
    with pytest.raises(ValueError, match="unknown Gemma 4 probe"):
        compare_gemma4_boundaries("unknown", {}, {})


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_first_drift_in_capture_order_counts_elements(device, dtype):
    x = torch.tensor([[0.0, 1.0], [2.0, 3.0]], device=device, dtype=dtype).t()
    y = x.contiguous()
    y[0, 0], y[1, 1] = -0.0, -15.75
    result = compare_gemma4_boundaries(
        "gelu_tanh_gating",
        {"input": x, "z_gate": x, "a_output": x[0, 0]},
        {"input": x.contiguous(), "z_gate": y, "a_output": y[0, 0]},
    )
    assert result["first_drift"] == "z_gate"
    assert result["mismatches"] == {"input": 0, "z_gate": 2, "a_output": 1}
    assert result["control_passed"] is None


def test_exact_controls_and_no_drift_diagnostic(device):
    same = {"tail": torch.tensor([0.0], device=device)}
    changed = {"tail": torch.tensor([-0.0], device=device)}
    for name in (
        "preserved_logical_partition",
        "softcap_batch_composition",
        "cache_prefill_decode_tail",
    ):
        assert compare_gemma4_boundaries(name, same, same)["control_passed"] is True
        assert compare_gemma4_boundaries(name, same, changed)["control_passed"] is False
    result = compare_gemma4_boundaries("softcap_disabled", same, same)
    assert result["first_drift"] is None
    assert result["control_passed"] is None


def test_singleton_slice_and_expanded_mask(device):
    values = torch.tensor([1.0, 0.0, 2.0], device=device)
    mask = torch.tensor([True], device=device).expand(3)
    result = compare_gemma4_boundaries(
        "sliding_window_boundary",
        {"mask": mask, "tail": values[1::2]},
        {"mask": mask.clone(), "tail": -values[1::2]},
    )
    assert result["mismatches"] == {"mask": 0, "tail": 1}
    assert result["first_drift"] == "tail"


def test_integer_positions_and_bool_masks_skip_finiteness_checks(device):
    positions = torch.tensor([1023, 1024, 1025], dtype=torch.int64, device=device)
    mask = torch.tensor([True, True, False], device=device)
    with patch.object(torch, "isfinite", wraps=torch.isfinite) as isfinite:
        result = compare_gemma4_boundaries(
            "cache_prefill_decode_tail",
            {"position": positions, "mask": mask},
            {"position": positions.roll(1), "mask": mask.roll(1)},
        )
    isfinite.assert_not_called()
    assert result["mismatches"] == {"position": 3, "mask": 2}
    assert result["first_drift"] == "position"
    assert result["control_passed"] is False


def test_incomparable_captures():
    x = torch.ones(2)
    compare = compare_gemma4_boundaries
    with pytest.raises(ValueError, match="coverage"):
        compare("untied_lm_head", {}, {})
    with pytest.raises(ValueError, match="order"):
        compare("untied_lm_head", {"x": x, "y": x}, {"y": x, "x": x})
    with pytest.raises(ValueError, match="coverage"):
        compare("untied_lm_head", {"x": x}, {"y": x})
    for other in (x.double(), x[None], x.to("meta"), x.to_sparse()):
        with pytest.raises(ValueError, match="incomparable"):
            compare("untied_lm_head", {"x": x}, {"x": other})
    with pytest.raises(ValueError, match="incomparable"):
        compare("untied_lm_head", {"x": x[:0]}, {"x": x[:0]})
    with pytest.raises(ValueError, match="names"):
        compare("untied_lm_head", {"": x}, {"": x})
    for value in (float("nan"), float("inf")):
        bad = torch.tensor([value, 0.0])
        with pytest.raises(ValueError, match="non-finite"):
            compare("untied_lm_head", {"x": bad}, {"x": bad})


def test_softcap_boundary_on_gemma_vocabulary(device):
    from rl_engine.reference.activation.final_logit_softcap import NativeFinalLogitSoftcapOp
    from rl_engine.reference.logprob.batch_invariant_logp import NativeBatchInvariantLogpOp

    if device.type == "cpu":
        cap = NativeFinalLogitSoftcapOp()
        logp = NativeBatchInvariantLogpOp()
    else:
        pytest.importorskip("triton")
        from rl_engine.backends.shared.triton.activation.final_logit_softcap import (
            TritonFinalLogitSoftcapOp,
        )
        from rl_engine.backends.shared.triton.logprob.batch_invariant_logp import (
            TritonBatchInvariantLogpOp,
        )

        cap = TritonFinalLogitSoftcapOp()
        logp = TritonBatchInvariantLogpOp()

    logits = torch.zeros((2, 262144), device=device, dtype=torch.bfloat16)
    logits[0, 0] = 45.0
    targets = torch.tensor([1, 0], device=device)
    capped, raw = cap(logits), logits.float()
    scores = logp(capped, targets)
    single = cap(logits[:1])
    control = compare_gemma4_boundaries(
        "softcap_batch_composition",
        {"logit_softcap": capped[:1], "logprob": scores[:1]},
        {"logit_softcap": single, "logprob": logp(single, targets[:1])},
    )
    assert control["control_passed"] is True
    result = compare_gemma4_boundaries(
        "softcap_disabled",
        {"lm_head": logits, "logit_softcap": capped, "logprob": scores},
        {"lm_head": logits, "logit_softcap": raw, "logprob": logp(raw, targets)},
    )
    assert result["first_drift"] == "logit_softcap"
    assert result["mismatches"] == {"lm_head": 0, "logit_softcap": 1, "logprob": 1}
