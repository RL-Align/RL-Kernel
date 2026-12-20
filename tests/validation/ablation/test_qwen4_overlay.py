# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

import copy
import dataclasses
import json
import math
import re
from collections.abc import Mapping
from pathlib import Path
from unittest.mock import patch

import pytest
import torch

from rl_engine.contracts.diagnostics.attention_axes import (
    ATTENTION_DEBUG_AXES,
    ATTENTION_INVARIANT_CONTROLS,
    attention_debug_probe_metadata,
)
from rl_engine.contracts.diagnostics.attention_matrix import attention_debug_matrix
from rl_engine.contracts.operators.attention import AttentionContractError
from rl_engine.validation.ablation import qwen4_overlay as ov

unit = pytest.mark.unit

# Core schema/classification fields are pinned verbatim; free-text descriptions
# and pending reasons are checked semantically and against the design document
# to avoid maintaining three verbatim copies of the same probe table.
EXPECTED_SUBPROBES = [
    {
        "task_id": "QW4-41",
        "task": "ablation_kv_fp4",
        "row": "A6",
        "name": "kv_fp4_disabled",
        "expected": "diagnostic",
        "required_boundaries": ["kv_logical_k", "kv_logical_v"],
        "capture_platforms": ["cpu", "cuda"],
    },
    {
        "task_id": "QW4-41",
        "task": "ablation_kv_fp4",
        "row": "A6",
        "name": "kv_fp4_k_only",
        "expected": "diagnostic",
        "required_boundaries": ["kv_logical_k", "kv_logical_v"],
        "capture_platforms": ["cpu", "cuda"],
    },
    {
        "task_id": "QW4-41",
        "task": "ablation_kv_fp4",
        "row": "A6",
        "name": "kv_fp4_v_only",
        "expected": "diagnostic",
        "required_boundaries": ["kv_logical_k", "kv_logical_v"],
        "capture_platforms": ["cpu", "cuda"],
    },
    {
        "task_id": "QW4-41",
        "task": "ablation_kv_fp4",
        "row": "A6",
        "name": "kv_fp8_kv",
        "expected": "diagnostic",
        "required_boundaries": ["kv_logical_k", "kv_logical_v"],
        "capture_platforms": ["cpu", "cuda"],
    },
    {
        "task_id": "QW4-41",
        "task": "ablation_kv_fp4",
        "row": "A6",
        "name": "kv_scale_clamp_min_changed",
        "expected": "diagnostic",
        "required_boundaries": ["kv_scales_k", "kv_scales_v"],
        "capture_platforms": ["cpu", "cuda"],
    },
    {
        "task_id": "QW4-41",
        "task": "ablation_kv_fp4",
        "row": "A6",
        "name": "kv_scale_clamp_max_changed",
        "expected": "diagnostic",
        "required_boundaries": ["kv_scales_k", "kv_scales_v"],
        "capture_platforms": ["cpu", "cuda"],
    },
    {
        "task_id": "QW4-41",
        "task": "ablation_kv_fp4",
        "row": "A6",
        "name": "kv_scale_rounding_changed",
        "expected": "diagnostic",
        "required_boundaries": ["kv_scales_k", "kv_scales_v"],
        "capture_platforms": ["cpu", "cuda"],
    },
    {
        "task_id": "QW4-41",
        "task": "ablation_kv_fp4",
        "row": "A6",
        "name": "kv_e2m1_code_rounding_changed",
        "expected": "diagnostic",
        "required_boundaries": ["kv_codes_k", "kv_codes_v"],
        "capture_platforms": ["cpu", "cuda"],
    },
    {
        "task_id": "QW4-41",
        "task": "ablation_kv_fp4",
        "row": "A6",
        "name": "kv_group_boundary_16",
        "expected": "diagnostic",
        "required_boundaries": ["kv_logical_k", "kv_logical_v"],
        "capture_platforms": ["cpu", "cuda"],
    },
    {
        "task_id": "QW4-41",
        "task": "ablation_kv_fp4",
        "row": "A6",
        "name": "kv_partial_qsa_block",
        "expected": "diagnostic",
        "required_boundaries": ["kv_logical_k", "kv_logical_v", "selected_tokens"],
        "capture_platforms": ["cpu", "cuda"],
    },
    {
        "task_id": "QW4-41",
        "task": "ablation_kv_fp4",
        "row": "C1",
        "name": "kv_fp4_batch_composition_control",
        "expected": "exact_zero",
        "required_boundaries": ["kv_logical_k", "kv_logical_v", "kv_fp4_raw_k", "kv_fp4_raw_v"],
        "capture_platforms": ["cpu", "cuda"],
    },
    {
        "task_id": "QW4-42",
        "task": "ablation_qsa_selection",
        "row": None,
        "name": "qsa_indexer_tie_break_changed",
        "expected": "diagnostic",
        "required_boundaries": ["selected_block_ids"],
        "capture_platforms": ["cpu", "cuda"],
    },
    {
        "task_id": "QW4-42",
        "task": "ablation_qsa_selection",
        "row": None,
        "name": "qsa_selection_budget_changed",
        "expected": "diagnostic",
        "required_boundaries": ["selected_block_ids"],
        "capture_platforms": ["cpu", "cuda"],
    },
    {
        "task_id": "QW4-42",
        "task": "ablation_qsa_selection",
        "row": "A3",
        "name": "qsa_partial_block_omitted",
        "expected": "diagnostic",
        "required_boundaries": ["selected_tokens"],
        "capture_platforms": ["cpu", "cuda"],
    },
    {
        "task_id": "QW4-42",
        "task": "ablation_qsa_selection",
        "row": "C1",
        "name": "qsa_selection_batch_composition_control",
        "expected": "exact_zero",
        "required_boundaries": ["selected_block_ids"],
        "capture_platforms": ["cpu", "cuda"],
    },
    {
        "task_id": "QW4-43",
        "task": "ablation_gdn_state",
        "row": "A6",
        "name": "gdn_state_dtype_bf16",
        "expected": "diagnostic",
        "required_boundaries": ["gdn_output", "gdn_conv_state", "gdn_recurrent_state"],
        "capture_platforms": ["cpu", "cuda"],
    },
    {
        "task_id": "QW4-43",
        "task": "ablation_gdn_state",
        "row": None,
        "name": "gdn_conv_state_reset",
        "expected": "diagnostic",
        "required_boundaries": ["gdn_output", "gdn_conv_state", "gdn_recurrent_state"],
        "capture_platforms": ["cpu", "cuda"],
    },
    {
        "task_id": "QW4-43",
        "task": "ablation_gdn_state",
        "row": None,
        "name": "gdn_recurrent_state_reset",
        "expected": "diagnostic",
        "required_boundaries": ["gdn_output", "gdn_conv_state", "gdn_recurrent_state"],
        "capture_platforms": ["cpu", "cuda"],
    },
    {
        "task_id": "QW4-43",
        "task": "ablation_gdn_state",
        "row": "C1",
        "name": "gdn_packed_batch_control",
        "expected": "exact_zero",
        "required_boundaries": ["gdn_output", "gdn_conv_state", "gdn_recurrent_state"],
        "capture_platforms": ["cpu", "cuda"],
    },
    {
        "task_id": "QW4-43",
        "task": "ablation_gdn_state",
        "row": "C2",
        "name": "gdn_prefill_decode_tail_control",
        "expected": "exact_zero",
        "required_boundaries": ["gdn_output", "gdn_conv_state", "gdn_recurrent_state"],
        "capture_platforms": ["cpu", "cuda"],
    },
    {
        "task_id": "QW4-44",
        "task": "ablation_hyper_connection",
        "row": None,
        "name": "hc_fused_unfused_combine_norm",
        "expected": "exact_zero",
        "required_boundaries": [
            "hc_residual",
            "hc_normalized",
            "hc_grad_residual",
            "hc_grad_pending",
            "hc_grad_alpha",
            "hc_grad_weight",
        ],
        "capture_platforms": ["cuda"],
    },
    {
        "task_id": "QW4-44",
        "task": "ablation_hyper_connection",
        "row": "C1",
        "name": "hc_batch_composition_control",
        "expected": "exact_zero",
        "required_boundaries": [
            "hc_residual",
            "hc_normalized",
            "hc_grad_residual",
            "hc_grad_pending",
            "hc_grad_alpha",
            "hc_grad_weight_rows",
        ],
        "capture_platforms": ["cpu", "cuda"],
    },
    {
        "task_id": "QW4-45",
        "task": "ablation_ple",
        "row": None,
        "name": "ple_placement_owner_mismatch",
        "expected": "rejected",
        "required_boundaries": [],
        "capture_platforms": ["cpu", "cuda"],
    },
]

EXPECTED_PENDING = [
    {
        "task_id": "QW4-42",
        "task": "ablation_qsa_selection",
        "name": "qsa_selection_replay_disabled",
        "required_boundaries": ["selected_block_ids"],
        "platform": "cuda",
        "status": "pending_contract",
    },
    {
        "task_id": "QW4-42",
        "task": "ablation_qsa_selection",
        "name": "qsa_indexer_dtype_fp8",
        "required_boundaries": ["indexer_scores", "selected_block_ids"],
        "platform": "cuda",
        "status": "pending_contract",
    },
    {
        "task_id": "QW4-43",
        "task": "ablation_gdn_state",
        "name": "gdn_chunk_size_changed",
        "required_boundaries": ["gdn_output", "gdn_conv_state", "gdn_recurrent_state"],
        "platform": "cuda",
        "status": "pending_contract",
    },
    {
        "task_id": "QW4-41",
        "task": "ablation_kv_fp4",
        "name": "kv_cache_page_boundary",
        "required_boundaries": ["paged_kv_rows_k", "paged_kv_rows_v"],
        "platform": "cuda",
        "status": "pending_contract",
    },
    {
        "task_id": "QW4-46",
        "task": "ablation_router_r3",
        "name": "router_r3_replay_disabled",
        "required_boundaries": ["router_logits", "router_expert_ids", "moe_output"],
        "platform": "cuda",
        "status": "pending_contract",
    },
    {
        "task_id": "QW4-46",
        "task": "ablation_router_r3",
        "name": "router_dtype_bf16",
        "required_boundaries": ["router_logits", "router_expert_ids", "moe_output"],
        "platform": "cuda",
        "status": "pending_contract",
    },
    {
        "task_id": "QW4-46",
        "task": "ablation_router_r3",
        "name": "router_tie_break_changed",
        "required_boundaries": ["router_logits", "router_expert_ids", "moe_output"],
        "platform": "cuda",
        "status": "pending_contract",
    },
    {
        "task_id": "QW4-46",
        "task": "ablation_router_r3",
        "name": "router_shared_expert_gate_disabled",
        "required_boundaries": ["router_logits", "router_expert_ids", "moe_output"],
        "platform": "cuda",
        "status": "pending_contract",
    },
    {
        "task_id": "QW4-46",
        "task": "ablation_router_r3",
        "name": "router_packed_token_identity_control",
        "required_boundaries": ["router_logits", "router_expert_ids", "moe_output"],
        "platform": "cuda",
        "status": "pending_contract",
    },
    {
        "task_id": "QW4-47",
        "task": "ablation_rollout_correction",
        "name": "rollout_token_importance_raw_parity_control",
        "required_boundaries": ["selected_token_logprobs"],
        "platform": "cuda",
        "status": "pending_contract",
    },
    {
        "task_id": "QW4-47",
        "task": "ablation_rollout_correction",
        "name": "rollout_score_centering_raw_parity_control",
        "required_boundaries": ["selected_token_logprobs"],
        "platform": "cuda",
        "status": "pending_contract",
    },
    {
        "task_id": "QW4-47",
        "task": "ablation_rollout_correction",
        "name": "rollout_mxfp8_experts",
        "required_boundaries": ["expert_output", "selected_token_logprobs"],
        "platform": "cuda",
        "status": "pending_contract",
    },
    {
        "task_id": "QW4-44",
        "task": "ablation_hyper_connection",
        "name": "hc_stream_order_reversed",
        "required_boundaries": ["hc_mixed"],
        "platform": "cuda",
        "status": "pending_contract",
    },
    {
        "task_id": "QW4-44",
        "task": "ablation_hyper_connection",
        "name": "hc_down_cast_omitted",
        "required_boundaries": ["hc_down"],
        "platform": "cuda",
        "status": "pending_contract",
    },
    {
        "task_id": "QW4-44",
        "task": "ablation_hyper_connection",
        "name": "hc_silu_cast_omitted",
        "required_boundaries": ["hc_silu"],
        "platform": "cuda",
        "status": "pending_contract",
    },
    {
        "task_id": "QW4-44",
        "task": "ablation_hyper_connection",
        "name": "hc_up_cast_omitted",
        "required_boundaries": ["hc_up"],
        "platform": "cuda",
        "status": "pending_contract",
    },
    {
        "task_id": "QW4-44",
        "task": "ablation_hyper_connection",
        "name": "hc_writeback_product_rounded_early",
        "required_boundaries": ["hc_residual"],
        "platform": "cuda",
        "status": "pending_contract",
    },
    {
        "task_id": "QW4-44",
        "task": "ablation_hyper_connection",
        "name": "hc_pdl_disabled",
        "required_boundaries": [
            "hc_residual",
            "hc_normalized",
            "hc_grad_residual",
            "hc_grad_pending",
            "hc_grad_alpha",
            "hc_grad_weight",
        ],
        "platform": "cuda",
        "status": "pending_contract",
    },
    {
        "task_id": "QW4-45",
        "task": "ablation_ple",
        "name": "ple_hash_collision_redirect",
        "required_boundaries": ["ple_hash_rows", "ple_lookup", "ple_residual", "ple_conv_history"],
        "platform": "cuda",
        "status": "pending_contract",
    },
    {
        "task_id": "QW4-45",
        "task": "ablation_ple",
        "name": "ple_ngram_sequence_boundary",
        "required_boundaries": ["ple_hash_rows", "ple_lookup", "ple_residual", "ple_conv_history"],
        "platform": "cuda",
        "status": "pending_contract",
    },
    {
        "task_id": "QW4-45",
        "task": "ablation_ple",
        "name": "ple_storage_fp8_roundtrip",
        "required_boundaries": ["ple_hash_rows", "ple_lookup", "ple_residual", "ple_conv_history"],
        "platform": "cuda",
        "status": "pending_contract",
    },
    {
        "task_id": "QW4-45",
        "task": "ablation_ple",
        "name": "ple_preserved_placement_load",
        "required_boundaries": ["ple_hash_rows", "ple_lookup", "ple_residual", "ple_conv_history"],
        "platform": "cuda",
        "status": "pending_contract",
    },
    {
        "task_id": "QW4-45",
        "task": "ablation_ple",
        "name": "ple_conv_history_reset",
        "required_boundaries": ["ple_hash_rows", "ple_lookup", "ple_residual", "ple_conv_history"],
        "platform": "cuda",
        "status": "pending_contract",
    },
    {
        "task_id": "QW4-45",
        "task": "ablation_ple",
        "name": "ple_newest_conv_slot_cleared",
        "required_boundaries": ["ple_hash_rows", "ple_lookup", "ple_residual", "ple_conv_history"],
        "platform": "cuda",
        "status": "pending_contract",
    },
    {
        "task_id": "QW4-45",
        "task": "ablation_ple",
        "name": "ple_conv_prefix_resume_control",
        "required_boundaries": ["ple_hash_rows", "ple_lookup", "ple_residual", "ple_conv_history"],
        "platform": "cuda",
        "status": "pending_contract",
    },
    {
        "task_id": "QW4-45",
        "task": "ablation_ple",
        "name": "ple_packed_neighbor_control",
        "required_boundaries": ["ple_hash_rows", "ple_lookup", "ple_residual", "ple_conv_history"],
        "platform": "cuda",
        "status": "pending_contract",
    },
    {
        "task_id": "QW4-46",
        "task": "ablation_router_r3",
        "name": "router_rocm_aiter_online_tune",
        "required_boundaries": ["router_logits", "router_expert_ids", "moe_output"],
        "platform": "rocm",
        "status": "open",
    },
    {
        "task_id": "QW4-46",
        "task": "ablation_router_r3",
        "name": "router_rocm_monokernel_mode",
        "required_boundaries": ["router_logits", "router_expert_ids", "moe_output"],
        "platform": "rocm",
        "status": "open",
    },
]


@unit
def test_overlay_preserves_canonical_matrix_and_is_independent():
    base = attention_debug_matrix()
    manifest = ov.qwen4_ablation_overlay()
    assert json.loads(json.dumps(manifest)) == manifest
    extra = manifest.pop("qwen4")
    assert manifest == base
    assert extra["schema_version"] == "rlkernel.qwen4.ablation.v1"
    assert extra["work_item"] == "QW4-40"
    assert extra["scope"] == "diagnostic-only"
    assert extra["platforms"] == ["cuda"]
    assert extra["platform_status"] == {
        "cuda": "pending_hardware_validation",
        "rocm": "open",
    }
    assert extra["open_rocm_scope"] == (
        "All ROCm cells for QW4-41..QW4-47 are open; pending_subprobes lists the two "
        "ROCm-only QW4-46 cells and CUDA pending_contract probes."
    )
    assert extra["base_schema_version"] == "rlkernel.attention.debug_matrix.v1"
    assert set(extra) == {
        "schema_version",
        "work_item",
        "scope",
        "platforms",
        "platform_status",
        "open_rocm_scope",
        "base_schema_version",
        "subprobes",
        "pending_subprobes",
    }
    manifest["rows"].clear()
    extra["subprobes"][0]["name"] = "mutated"
    fresh = ov.qwen4_ablation_overlay()
    assert fresh["rows"] == base["rows"]
    assert fresh["qwen4"]["subprobes"][0]["name"] != "mutated"


@unit
def test_exact_probe_and_pending_tables():
    manifest = ov.qwen4_ablation_overlay()
    subprobes = manifest["qwen4"]["subprobes"]
    pending = manifest["qwen4"]["pending_subprobes"]
    assert [
        {key: value for key, value in probe.items() if key != "description"} for probe in subprobes
    ] == EXPECTED_SUBPROBES
    assert [
        {key: value for key, value in probe.items() if key != "reason"} for probe in pending
    ] == EXPECTED_PENDING
    active_keys = set(EXPECTED_SUBPROBES[0]) | {"description"}
    pending_keys = set(EXPECTED_PENDING[0]) | {"reason"}
    for probe in subprobes:
        assert set(probe) == active_keys
        assert isinstance(probe["description"], str)
        assert probe["description"] and probe["description"] == probe["description"].strip()
    for probe in pending:
        assert set(probe) == pending_keys
        assert isinstance(probe["reason"], str)
        assert probe["reason"] and probe["reason"] == probe["reason"].strip()

    base = attention_debug_matrix()
    rows = {row["id"]: row for row in base["rows"]}
    assert {p["task_id"] for p in subprobes} | {p["task_id"] for p in pending} == {
        "QW4-41",
        "QW4-42",
        "QW4-43",
        "QW4-44",
        "QW4-45",
        "QW4-46",
        "QW4-47",
    }
    base_names = {probe for axis in ATTENTION_DEBUG_AXES for probe in axis.subprobes}
    base_names.update(ATTENTION_INVARIANT_CONTROLS)
    assert not ({p["name"] for p in subprobes} & base_names)
    assert len({p["name"] for p in subprobes}) == len(subprobes)
    assert len({p["name"] for p in pending}) == len(pending)
    assert not ({p["name"] for p in pending} & ({p["name"] for p in subprobes} | base_names))
    for item in pending:
        assert item["required_boundaries"]
        assert (item["platform"], item["status"]) in {
            ("rocm", "open"),
            ("cuda", "pending_contract"),
        }
    assert all(p["row"] != "A0" for p in subprobes)
    for probe in subprobes:
        if probe["row"] is None:
            assert probe["expected"] in {"diagnostic", "exact_zero", "rejected"}
        else:
            assert probe["expected"] == rows[probe["row"]]["expected"]
        if probe["expected"] == "rejected":
            assert probe["required_boundaries"] == []
        else:
            assert probe["required_boundaries"]
    assert {p["row"] for p in subprobes if p["expected"] == "exact_zero"} >= {
        "C1",
        "C2",
    }
    assert not any(p["row"] in {"A0", "A1", "A2", "A4", "A5", "A7", "C0"} for p in subprobes)
    assert any(p["row"] is None and p["expected"] == "rejected" for p in subprobes)
    assert any(p["row"] is None and p["expected"] == "exact_zero" for p in subprobes)
    assert any(p["row"] is None and p["expected"] == "diagnostic" for p in subprobes)


@unit
def test_live_inheritance_and_metadata_resolution(monkeypatch):
    meta = ov.qwen4_probe_metadata(" kv_fp4_disabled ")
    assert {key: value for key, value in meta.items() if key != "description"} == (
        EXPECTED_SUBPROBES[0]
    )
    assert meta["description"]
    meta["required_boundaries"].append("mutated")
    fresh = ov.qwen4_probe_metadata("kv_fp4_disabled")
    assert {key: value for key, value in fresh.items() if key != "description"} == (
        EXPECTED_SUBPROBES[0]
    )
    for probe in EXPECTED_SUBPROBES:
        first = ov.qwen4_probe_metadata(probe["name"])
        assert {key: value for key, value in first.items() if key != "description"} == probe
        assert isinstance(first["description"], str) and first["description"].strip()
        description = first["description"]
        first["description"] = "mutated"
        fresh = ov.qwen4_probe_metadata(probe["name"])
        assert fresh["description"] == description
        assert {key: value for key, value in fresh.items() if key != "description"} == probe

    with pytest.raises(AttentionContractError, match="unknown Qwen4"):
        ov.qwen4_probe_metadata("missing_probe")
    with pytest.raises(ov.Qwen4PendingProbeError, match="pending"):
        ov.qwen4_probe_metadata("router_rocm_aiter_online_tune")
    with pytest.raises(ov.Qwen4PendingProbeError, match="pending"):
        ov.qwen4_probe_metadata("hc_down_cast_omitted")
    assert issubclass(ov.Qwen4PendingProbeError, AttentionContractError)
    assert issubclass(ov.Qwen4ComparabilityGateError, AttentionContractError)
    assert issubclass(AttentionContractError, ValueError)
    for bad in ("", "   ", 7, None):
        with pytest.raises(AttentionContractError):
            ov.qwen4_probe_metadata(bad)
    with pytest.raises(AttentionContractError, match="unknown Attention debug probe"):
        attention_debug_probe_metadata("kv_fp4_disabled")

    original_row = ov.attention_debug_matrix_row

    def make_altered(expected):
        def altered_row(row_id):
            row = original_row(row_id)
            if row_id != "C1":
                return row
            payload = row.to_dict()
            payload["expected"] = expected

            class AlteredRow:
                pass

            altered = AlteredRow()
            altered.expected = expected
            altered.to_dict = lambda: dict(payload)
            return altered

        return altered_row

    original_matrix = ov.attention_debug_matrix

    def make_matrix(expected):
        def altered_matrix():
            matrix = copy.deepcopy(original_matrix())
            for row in matrix["rows"]:
                if row["id"] == "C1":
                    row["expected"] = expected
            return matrix

        return altered_matrix

    for expected in ("diagnostic", "rejected"):
        with monkeypatch.context() as patch_ctx:
            patch_ctx.setattr(ov, "attention_debug_matrix_row", make_altered(expected))
            patch_ctx.setattr(ov, "attention_debug_matrix", make_matrix(expected))
            if expected == "rejected":
                with pytest.raises(AttentionContractError, match="invalid rejected"):
                    ov.qwen4_probe_metadata("gdn_packed_batch_control")
            else:
                assert (
                    ov.qwen4_probe_metadata("gdn_packed_batch_control")["expected"] == "diagnostic"
                )
                manifest = ov.qwen4_ablation_overlay()
                probe = next(
                    item
                    for item in manifest["qwen4"]["subprobes"]
                    if item["name"] == "gdn_packed_batch_control"
                )
                assert probe["expected"] == "diagnostic"


@unit
def test_base_manifest_fail_closed(monkeypatch):
    def expect_failure(mutator, match):
        matrix = copy.deepcopy(attention_debug_matrix())
        mutator(matrix)
        with monkeypatch.context() as patch_ctx:
            patch_ctx.setattr(ov, "attention_debug_matrix", lambda: matrix)
            with pytest.raises(AttentionContractError, match=match):
                ov.qwen4_ablation_overlay()

    expect_failure(lambda matrix: matrix.__setitem__("qwen4", {}), "already contains")
    required_keys = (
        "schema_version",
        "method",
        "baseline_row",
        "cartesian_product",
        "replay_identity",
        "row_baseline",
        "metrics",
        "topology_gate",
        "rows",
    )
    for key in required_keys:
        expect_failure(lambda matrix, key=key: matrix.pop(key), "missing required")
    expect_failure(
        lambda matrix: matrix.__setitem__("schema_version", "wrong"),
        "schema_version",
    )
    expect_failure(lambda matrix: matrix.__setitem__("method", "wrong"), "one-at-a-time")
    expect_failure(lambda matrix: matrix.__setitem__("baseline_row", "A1"), "baseline row")
    expect_failure(lambda matrix: matrix.__setitem__("cartesian_product", True), "Cartesian")
    expect_failure(lambda matrix: matrix.__setitem__("replay_identity", None), "nonempty string")
    expect_failure(lambda matrix: matrix.__setitem__("row_baseline", ""), "nonempty string")
    expect_failure(lambda matrix: matrix.__setitem__("metrics", []), "nonempty list")
    expect_failure(lambda matrix: matrix.__setitem__("topology_gate", [None]), "nonempty list")
    expect_failure(lambda matrix: matrix["rows"].pop(), "exact ordered")
    expect_failure(lambda matrix: matrix["rows"].reverse(), "exact ordered")
    expect_failure(lambda matrix: matrix["rows"].append({"id": "A8"}), "exact ordered")
    expect_failure(lambda matrix: matrix["rows"][0].__setitem__("label", "changed"), "disagrees")

    original_row = ov.attention_debug_matrix_row

    def altered_row(row_id):
        row = original_row(row_id)
        return dataclasses.replace(row, label="changed") if row_id == "A6" else row

    with monkeypatch.context() as patch_ctx:
        patch_ctx.setattr(ov, "attention_debug_matrix_row", altered_row)
        with pytest.raises(AttentionContractError, match="disagrees"):
            ov.qwen4_ablation_overlay()

    def raising_row(row_id):
        raise ValueError(f"row lookup failed for {row_id}")

    with monkeypatch.context() as patch_ctx:
        patch_ctx.setattr(ov, "attention_debug_matrix_row", raising_row)
        with pytest.raises(ValueError, match="row lookup failed"):
            ov.qwen4_ablation_overlay()


@unit
def test_all_public_apis_fail_closed_on_incompatible_base_manifest(monkeypatch):
    baseline = {"selected_block_ids": torch.tensor([1], dtype=torch.int32)}
    candidate = {"selected_block_ids": torch.tensor([1], dtype=torch.int32)}
    mutations = (
        (
            lambda matrix: matrix.__setitem__(
                "schema_version", "rlkernel.attention.debug_matrix.v2"
            ),
            "schema_version",
        ),
        (lambda matrix: matrix["rows"].reverse(), "exact ordered"),
        (lambda matrix: matrix.__setitem__("method", "wrong"), "one-at-a-time"),
    )
    for mutate, match in mutations:
        matrix = copy.deepcopy(attention_debug_matrix())
        mutate(matrix)
        with monkeypatch.context() as patch_ctx:
            patch_ctx.setattr(ov, "attention_debug_matrix", lambda current=matrix: current)
            calls = (
                ov.qwen4_ablation_overlay,
                lambda: ov.qwen4_probe_metadata("kv_fp4_disabled"),
                lambda: ov.qwen4_probe_metadata("missing_probe"),
                lambda: ov.qwen4_probe_metadata("router_rocm_aiter_online_tune"),
                lambda: ov.qwen4_probe_classification("kv_fp4_disabled"),
                lambda: ov.qwen4_probe_classification("ple_placement_owner_mismatch"),
                lambda: ov.compare_qwen4_boundaries(
                    "qsa_indexer_tie_break_changed", baseline, candidate
                ),
                lambda: ov.compare_qwen4_boundaries("missing_probe", {}, {}),
                lambda: ov.compare_qwen4_boundaries("ple_placement_owner_mismatch", {}, {}),
            )
            for call in calls:
                with pytest.raises(AttentionContractError, match=match):
                    call()


@unit
def test_gate_and_probe_resolution_errors_before_tensors():
    with pytest.raises(ov.Qwen4ComparabilityGateError):
        ov.compare_qwen4_boundaries("ple_placement_owner_mismatch", {}, {})
    assert not isinstance(ov.Qwen4ComparabilityGateError("x"), ov.Qwen4PendingProbeError)
    with pytest.raises(ov.Qwen4PendingProbeError):
        ov.compare_qwen4_boundaries("router_rocm_monokernel_mode", {}, {})
    with pytest.raises(ov.Qwen4PendingProbeError):
        ov.compare_qwen4_boundaries("hc_down_cast_omitted", {}, {})
    with pytest.raises(AttentionContractError) as exc:
        ov.compare_qwen4_boundaries("unknown_probe", {}, {})
    assert not isinstance(exc.value, ov.Qwen4ComparabilityGateError)
    assert not isinstance(exc.value, ov.Qwen4PendingProbeError)


class DuplicateMapping(Mapping):
    def __init__(self, pairs):
        self._pairs = pairs

    def __iter__(self):
        return (name for name, _ in self._pairs)

    def __len__(self):
        return len(self._pairs)

    def __getitem__(self, key):
        for name, value in self._pairs:
            if name == key:
                return value
        raise KeyError(key)


@unit
def test_comparator_cpu_counts_order_and_result_schema():
    probe = "qsa_selection_batch_composition_control"
    tensors = {
        "selected_block_ids": torch.tensor([[0, 1]], dtype=torch.int32),
        "extra": torch.tensor([[2.0, 3.0]]),
    }
    baseline = {name: value.clone() for name, value in tensors.items()}
    candidate = {name: value.clone() for name, value in tensors.items()}
    baseline_snapshot = {name: value.clone() for name, value in baseline.items()}
    candidate_snapshot = {name: value.clone() for name, value in candidate.items()}
    report = ov.compare_qwen4_boundaries(probe, baseline, candidate)
    for name in baseline:
        assert torch.equal(baseline[name], baseline_snapshot[name])
        assert torch.equal(candidate[name], candidate_snapshot[name])
    assert report["schema_version"] == "rlkernel.qwen4.ablation_result.v1"
    assert report["scope"] == "diagnostic-only"
    assert report["platform"] == "cpu"
    assert report["probe"] == ov.qwen4_probe_metadata(probe)
    assert report["boundaries"] == list(tensors)
    assert report["required_boundaries"] == ["selected_block_ids"]
    assert report["compared_elements"] == {"selected_block_ids": 2, "extra": 2}
    assert report["total_compared_elements"] == 4
    assert report["first_drift"] is None
    assert report["mismatches"] == {"selected_block_ids": 0, "extra": 0}
    assert report["control_passed"] is True
    assert report["capture_provenance"]["selected_block_ids"] == {
        "device": "cpu",
        "dtype": "int32",
        "shape": [1, 2],
    }
    assert json.loads(json.dumps(report)) == report

    changed = {name: value.clone() for name, value in tensors.items()}
    changed["selected_block_ids"][0, 1] = 2
    report = ov.compare_qwen4_boundaries(probe, baseline, changed)
    assert report["first_drift"] == "selected_block_ids"
    assert report["mismatches"] == {"selected_block_ids": 1, "extra": 0}
    assert report["control_passed"] is False

    multi = {name: value.clone() for name, value in tensors.items()}
    multi["selected_block_ids"][0, 0] = 9
    multi["extra"][0, 0] = 9.0
    multi_report = ov.compare_qwen4_boundaries(probe, baseline, multi)
    assert multi_report["first_drift"] == "selected_block_ids"
    assert multi_report["mismatches"]["selected_block_ids"] == 1
    assert multi_report["mismatches"]["extra"] == 1

    extra = {**baseline, "tail": torch.tensor([1.0])}
    extra_candidate = {**candidate, "tail": torch.tensor([2.0])}
    extra_report = ov.compare_qwen4_boundaries(probe, extra, extra_candidate)
    assert extra_report["boundaries"] == list(extra)
    assert extra_report["first_drift"] == "tail"
    assert extra_report["control_passed"] is False

    diagnostic = ov.compare_qwen4_boundaries(
        "qsa_indexer_tie_break_changed",
        {"selected_block_ids": torch.tensor([1])},
        {"selected_block_ids": torch.tensor([2])},
    )
    assert diagnostic["control_passed"] is None
    assert diagnostic["first_drift"] == "selected_block_ids"


@unit
def test_cuda_only_probe_rejects_cpu_capture():
    hc_boundaries = (
        "hc_residual",
        "hc_normalized",
        "hc_grad_residual",
        "hc_grad_pending",
        "hc_grad_alpha",
        "hc_grad_weight",
    )
    baseline = {name: torch.tensor([1.0]) for name in hc_boundaries}
    candidate = {name: torch.tensor([1.0]) for name in hc_boundaries}
    with pytest.raises(ValueError, match="capture platform"):
        ov.compare_qwen4_boundaries("hc_fused_unfused_combine_norm", baseline, candidate)
    with pytest.raises(ov.Qwen4PendingProbeError, match="pending"):
        ov.compare_qwen4_boundaries(
            "gdn_chunk_size_changed",
            {"gdn_output": torch.tensor([1.0])},
            {"gdn_output": torch.tensor([1.0])},
        )


@unit
def test_platform_status_is_immutable():
    with pytest.raises(TypeError):
        ov.QWEN4_PLATFORM_STATUS["cuda"] = "validated"


@unit
def test_probe_classification_uses_live_base_row():
    from rl_engine.contracts.diagnostics.attention_matrix import attention_debug_matrix_row

    categories = {
        "diagnostic": "overlay_diagnostic",
        "exact_zero": "overlay_invariant_control",
        "rejected": "overlay_comparability_gate",
    }
    for probe in EXPECTED_SUBPROBES:
        result = ov.qwen4_probe_classification(probe["name"])
        assert result["name"] == probe["name"]
        assert result["task_id"] == probe["task_id"]
        assert result["expected"] == probe["expected"]
        if probe["row"] is None:
            assert result["category"] == categories[probe["expected"]]
            assert result["root_cause_axis"] is None
            assert result["root_cause_label"] is None
        else:
            parent = attention_debug_matrix_row(probe["row"])
            assert result["category"] == parent.category
            assert result["root_cause_axis"] == parent.root_cause_axis
            labels = {"A3": "Mask / sequence boundary", "A6": "Numerical policy"}
            assert result["root_cause_label"] == labels.get(probe["row"])
    with pytest.raises(AttentionContractError, match="unknown Qwen4"):
        ov.qwen4_probe_classification("missing_probe")
    with pytest.raises(ov.Qwen4PendingProbeError, match="pending"):
        ov.qwen4_probe_classification("gdn_chunk_size_changed")
    for probe in EXPECTED_SUBPROBES:
        assert set(ov.qwen4_probe_classification(probe["name"])) == {
            "name",
            "task_id",
            "category",
            "root_cause_axis",
            "root_cause_label",
            "expected",
        }
    parent = attention_debug_matrix_row("A6")

    class FakeRow:
        category = "custom_category"
        root_cause_axis = "custom_axis"
        probe = parent.probe
        expected = "diagnostic"

    with (
        patch.object(ov, "_validate_base_manifest", lambda _matrix: None),
        patch.object(ov, "attention_debug_matrix_row", lambda _row: FakeRow()),
        patch.object(
            ov,
            "attention_debug_probe_metadata",
            return_value={"root_cause_label": "Custom label"},
        ),
    ):
        live = ov.qwen4_probe_classification("kv_fp4_disabled")
    assert live["category"] == "custom_category"
    assert live["root_cause_axis"] == "custom_axis"
    assert live["root_cause_label"] == "Custom label"


@unit
def test_empty_required_boundary_rejected_for_every_active_probe():
    with patch.object(ov, "_resolve_capture_platform", return_value="cuda"):
        for probe in EXPECTED_SUBPROBES:
            required = probe["required_boundaries"]
            if not required:
                continue
            baseline = {name: torch.tensor([1], dtype=torch.int32) for name in required}
            candidate = {name: tensor.clone() for name, tensor in baseline.items()}
            empty_name = required[0]
            baseline[empty_name] = torch.empty(0, dtype=torch.int32)
            candidate[empty_name] = torch.empty(0, dtype=torch.int32)
            with pytest.raises(ValueError, match="empty required boundaries"):
                ov.compare_qwen4_boundaries(probe["name"], baseline, candidate)


@unit
def test_empty_required_boundary_rejected_before_scan_and_bit_view():
    empty = torch.empty(0, dtype=torch.float32)
    optional = torch.tensor([1.0])
    with (
        patch.object(torch, "isfinite", side_effect=AssertionError("isfinite must not run")),
        patch.object(ov, "_element_bits", side_effect=AssertionError("bit view must not run")),
        patch.object(ov, "_storage_interval", side_effect=AssertionError("storage must not run")),
    ):
        with pytest.raises(ValueError, match="empty required boundaries"):
            ov.compare_qwen4_boundaries(
                "qsa_selection_batch_composition_control",
                {"selected_block_ids": empty, "extra": optional},
                {"selected_block_ids": empty.clone(), "extra": optional.clone()},
            )


@unit
def test_all_supported_dtypes_and_signed_zero():
    for dtype in (
        torch.bool,
        torch.int8,
        torch.uint8,
        torch.int16,
        torch.int32,
        torch.int64,
        torch.float16,
        torch.bfloat16,
        torch.float32,
        torch.float64,
    ):
        if dtype is torch.bool:
            x = torch.tensor([False, True], dtype=dtype)
            y = torch.tensor([False, False], dtype=dtype)
        elif dtype.is_floating_point:
            x = torch.tensor([0.0, 1.0], dtype=dtype)
            y = torch.tensor([0.0, 2.0], dtype=dtype)
        else:
            x = torch.tensor([0, 1], dtype=dtype)
            y = torch.tensor([0, 2], dtype=dtype)
        result = ov.compare_qwen4_boundaries(
            "qsa_indexer_tie_break_changed",
            {"selected_block_ids": x},
            {"selected_block_ids": y.clone()},  # noqa: E501
        )
        assert result["mismatches"] == {"selected_block_ids": 1}
        assert result["first_drift"] == "selected_block_ids"
        same = ov.compare_qwen4_boundaries(
            "qsa_indexer_tie_break_changed",
            {"selected_block_ids": x},
            {"selected_block_ids": x.clone()},  # noqa: E501
        )
        assert same["mismatches"] == {"selected_block_ids": 0}
        assert same["first_drift"] is None

    for dtype in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
        result = ov.compare_qwen4_boundaries(
            "qsa_indexer_tie_break_changed",
            {"selected_block_ids": torch.tensor([0.0], dtype=dtype)},
            {"selected_block_ids": torch.tensor([-0.0], dtype=dtype)},
        )
        assert result["mismatches"] == {"selected_block_ids": 1}


@unit
def test_strided_expanded_empty_and_finiteness_skip():
    x = torch.tensor([[0.0, 1.0], [2.0, 3.0]]).t()
    same = ov.compare_qwen4_boundaries(
        "qsa_indexer_tie_break_changed",
        {"selected_block_ids": x},
        {"selected_block_ids": x.contiguous()},  # noqa: E501
    )
    assert same["mismatches"] == {"selected_block_ids": 0}
    expanded = torch.tensor([True]).expand(3)
    scalar = torch.tensor(1.0)
    result = ov.compare_qwen4_boundaries(
        "qsa_indexer_tie_break_changed",
        {"selected_block_ids": expanded, "ms": scalar},
        {"selected_block_ids": expanded.clone(), "ms": -scalar},
    )
    assert result["mismatches"] == {"selected_block_ids": 0, "ms": 1}

    empty = torch.empty(0, dtype=torch.float32)
    with pytest.raises(ValueError, match="empty required boundaries"):
        ov.compare_qwen4_boundaries(
            "qsa_indexer_tie_break_changed",
            {"selected_block_ids": empty},
            {"selected_block_ids": empty.clone()},
        )
    optional_empty = torch.tensor([1])
    extra_empty = ov.compare_qwen4_boundaries(
        "qsa_indexer_tie_break_changed",
        {"selected_block_ids": optional_empty, "extra": torch.empty(0)},
        {"selected_block_ids": optional_empty.clone(), "extra": torch.empty(0)},
    )
    assert extra_empty["total_compared_elements"] == 1
    assert extra_empty["mismatches"] == {"selected_block_ids": 0, "extra": 0}

    with pytest.raises(ValueError, match="empty required boundaries"):
        ov.compare_qwen4_boundaries(
            "qsa_selection_batch_composition_control",
            {"selected_block_ids": empty},
            {"selected_block_ids": empty.clone()},
        )
    marker = torch.tensor([1.0])
    with pytest.raises(ValueError, match="empty required boundaries"):
        ov.compare_qwen4_boundaries(
            "qsa_selection_batch_composition_control",
            {"selected_block_ids": empty, "marker": marker},
            {"selected_block_ids": empty.clone(), "marker": marker.clone()},
        )
    with pytest.raises(ValueError, match="gdn_conv_state"):
        ov.compare_qwen4_boundaries(
            "gdn_prefill_decode_tail_control",
            {"gdn_output": x, "gdn_conv_state": empty, "gdn_recurrent_state": x},
            {
                "gdn_output": x.clone(),
                "gdn_conv_state": empty.clone(),
                "gdn_recurrent_state": x.clone(),
            },
        )

    ints = torch.tensor([0, 1], dtype=torch.int64)
    raw = torch.tensor([0x7F, 0x01], dtype=torch.uint8)
    flags = torch.tensor([False, True], dtype=torch.bool)
    with patch.object(torch, "isfinite", wraps=torch.isfinite) as isfinite:
        ov.compare_qwen4_boundaries(
            "qsa_indexer_tie_break_changed",
            {"selected_block_ids": ints, "raw": raw, "flags": flags},
            {"selected_block_ids": ints.clone(), "raw": raw.clone(), "flags": flags.clone()},
        )
    isfinite.assert_not_called()

    for bad in (float("nan"), float("inf"), -float("inf")):
        tensor = torch.tensor([bad, 0.0])
        with pytest.raises(ValueError, match="non-finite"):
            ov.compare_qwen4_boundaries(
                "qsa_indexer_tie_break_changed",
                {"selected_block_ids": tensor},
                {"selected_block_ids": tensor.clone()},
            )

    raw_result = ov.compare_qwen4_boundaries(
        "qsa_indexer_tie_break_changed",
        {"selected_block_ids": x, "byte": torch.tensor([0x7F], dtype=torch.uint8)},
        {"selected_block_ids": x.clone(), "byte": torch.tensor([0x00], dtype=torch.uint8)},
    )
    assert raw_result["mismatches"] == {"selected_block_ids": 0, "byte": 1}


@unit
def test_missing_required_duplicate_and_mapping_errors():
    x = torch.tensor([1.0])
    with pytest.raises(ValueError, match="missing required boundaries"):
        ov.compare_qwen4_boundaries(
            "gdn_prefill_decode_tail_control",
            {"gdn_output": x},
            {"gdn_output": x.clone()},
        )
    with pytest.raises(ValueError, match="mapping"):
        ov.compare_qwen4_boundaries("qsa_indexer_tie_break_changed", [], [])
    for baseline, candidate, match in (
        ({}, {}, "nonempty"),
        ({"selected_block_ids": x}, {"other": x.clone()}, "coverage"),
        (
            {"a": x, "selected_block_ids": x},
            {"selected_block_ids": x.clone(), "a": x.clone()},
            "order",
        ),  # noqa: E501
        ({" hc_down": x}, {" hc_down": x.clone()}, "stripped"),
        ({1: x}, {1: x.clone()}, "stripped"),
    ):
        with pytest.raises(ValueError, match=match):
            ov.compare_qwen4_boundaries("qsa_indexer_tie_break_changed", baseline, candidate)
    dup_a = DuplicateMapping([("selected_block_ids", x), ("selected_block_ids", x.clone())])
    dup_b = DuplicateMapping([("selected_block_ids", x.clone()), ("selected_block_ids", x.clone())])
    with pytest.raises(ValueError, match="unique"):
        ov.compare_qwen4_boundaries("qsa_indexer_tie_break_changed", dup_a, dup_b)


@unit
def test_independence_and_incomparable_tensors():
    x = torch.tensor([1.0])
    same_mapping = {"selected_block_ids": x}
    with pytest.raises(ValueError, match="independent"):
        ov.compare_qwen4_boundaries("qsa_indexer_tie_break_changed", same_mapping, same_mapping)
    with pytest.raises(ValueError, match="share underlying storage"):
        ov.compare_qwen4_boundaries(
            "qsa_indexer_tie_break_changed", {"selected_block_ids": x}, {"selected_block_ids": x}
        )
    shared = x.view(1)
    with pytest.raises(ValueError, match="share underlying storage"):
        ov.compare_qwen4_boundaries(
            "qsa_indexer_tie_break_changed",
            {"selected_block_ids": x},
            {"selected_block_ids": shared},  # noqa: E501
        )
    import numpy as np

    buffer = np.arange(8, dtype=np.float32)
    overlapping_a = torch.from_numpy(buffer[0:4])
    overlapping_b = torch.from_numpy(buffer[1:5])
    with pytest.raises(ValueError, match="share underlying storage"):
        ov.compare_qwen4_boundaries(
            "qsa_indexer_tie_break_changed",
            {"selected_block_ids": overlapping_a},
            {"selected_block_ids": overlapping_b},
        )
    with pytest.raises(ValueError, match="torch.Tensor"):
        ov.compare_qwen4_boundaries(
            "qsa_indexer_tie_break_changed",
            {"selected_block_ids": [1.0]},
            {"selected_block_ids": x},  # noqa: E501
        )
    nested = torch.nested.nested_tensor([torch.tensor([1.0])])
    with pytest.raises(ValueError, match="nested"):
        ov.compare_qwen4_boundaries(
            "qsa_indexer_tie_break_changed",
            {"selected_block_ids": nested},
            {"selected_block_ids": nested.clone()},  # noqa: E501
        )
    for other, match in (
        (x.to_sparse(), "layout"),
        (x.to("meta"), "meta"),
        (torch.complex(x, torch.zeros_like(x)), "complex"),
        (x.double(), "incomparable"),
        (x[None], "incomparable"),
        (x[:0], "incomparable"),
    ):
        with pytest.raises(ValueError, match=match):
            ov.compare_qwen4_boundaries(
                "qsa_indexer_tie_break_changed",
                {"selected_block_ids": x},
                {"selected_block_ids": other.clone()},  # noqa: E501
            )
    quantized = torch.quantize_per_tensor(x, scale=0.1, zero_point=0, dtype=torch.qint8)
    with pytest.raises(ValueError, match="quantized"):
        ov.compare_qwen4_boundaries(
            "qsa_indexer_tie_break_changed",
            {"selected_block_ids": quantized},
            {"selected_block_ids": quantized.clone()},
        )
    unsupported = []
    if hasattr(torch, "float8_e4m3fn"):
        unsupported.append(torch.zeros(2, dtype=torch.float8_e4m3fn))
    if hasattr(torch, "uint32"):
        unsupported.append(torch.zeros(2, dtype=torch.uint32))
    for tensor in unsupported:
        with pytest.raises(ValueError, match="unsupported dtype"):
            ov.compare_qwen4_boundaries(
                "qsa_indexer_tie_break_changed",
                {"selected_block_ids": tensor},
                {"selected_block_ids": tensor.clone()},  # noqa: E501
            )
    with pytest.raises(ValueError, match="non-strided|layout"):
        ov.compare_qwen4_boundaries(
            "qsa_indexer_tie_break_changed",
            {"selected_block_ids": x.to_sparse()},
            {"selected_block_ids": x},
        )


@unit
def test_lossless_widening_and_platform_helpers():
    for dtype in (torch.bfloat16, torch.float16):
        original = torch.tensor([1.5 + 2**-7, -3.25], dtype=dtype)
        widened = original.float()
        assert torch.equal(widened.to(dtype).view(torch.int16), original.view(torch.int16))
        result = ov.compare_qwen4_boundaries(
            "qsa_indexer_tie_break_changed",
            {"selected_block_ids": widened},
            {"selected_block_ids": widened.clone()},
        )
        assert result["mismatches"] == {"selected_block_ids": 0}
    base = torch.tensor([1.5, -2.25], dtype=torch.bfloat16)
    widened = base.float()
    with pytest.raises(ValueError, match="incomparable"):
        ov.compare_qwen4_boundaries(
            "qsa_indexer_tie_break_changed",
            {"selected_block_ids": widened},
            {"selected_block_ids": widened.bfloat16()},
        )
    assert ov._device_platform("cpu", None) == "cpu"
    assert ov._device_platform("cuda", None) == "cuda"
    assert ov._device_platform("cuda", "6.0") == "rocm"
    assert ov._device_platform("mps", None) == "mps"
    assert ov._resolve_capture_platform(["cpu", "cpu"], None) == "cpu"
    assert ov._resolve_capture_platform(["cuda", "cuda"], None) == "cuda"
    for devices, hip, match in (
        (["cpu", "cuda"], None, "mixed"),
        (["cuda"], "6.0", "ROCm"),
        (["mps"], None, "unsupported"),
        ([], None, "at least one"),
    ):
        with pytest.raises(ValueError, match=match):
            ov._resolve_capture_platform(devices, hip)
    with patch.object(torch.version, "hip", "hip-sentinel"):
        with patch.object(
            ov, "_resolve_capture_platform", wraps=ov._resolve_capture_platform
        ) as resolve:
            ov.compare_qwen4_boundaries(
                "qsa_indexer_tie_break_changed",
                {"selected_block_ids": torch.tensor([1.0])},
                {"selected_block_ids": torch.tensor([1.0])},
            )
        assert resolve.call_args.args == (["cpu"], "hip-sentinel")
        with patch.object(
            ov, "_resolve_capture_platform", side_effect=ValueError("ROCm")
        ) as resolve:
            with pytest.raises(ValueError, match="ROCm"):
                ov.compare_qwen4_boundaries(
                    "qsa_indexer_tie_break_changed",
                    {"selected_block_ids": torch.tensor([1.0])},
                    {"selected_block_ids": torch.tensor([1.0])},
                )
        assert resolve.call_args.args == (["cpu"], "hip-sentinel")


@unit
def test_contract_constants_anchor_probe_descriptions():
    from rl_engine.contracts.profiles.precision.qwen4 import Endpoint, PrecisionPair
    from rl_engine.models.qwen4.spec import OFFICIAL_FINGERPRINT, TEXT_SEMANTICS
    from rl_engine.reference.quant import nvfp4_kv_quant as nvfp4

    assert OFFICIAL_FINGERPRINT["hc_count"] == 4
    assert OFFICIAL_FINGERPRINT["num_experts"] == 256
    assert OFFICIAL_FINGERPRINT["num_experts_per_tok"] == 8
    assert OFFICIAL_FINGERPRINT["split_ngram_parts"] == 128
    assert OFFICIAL_FINGERPRINT["ngram_size"] == 3
    assert TEXT_SEMANTICS["indexer_budget_blocks"] == 512
    assert (
        OFFICIAL_FINGERPRINT["indexer_budget"] // OFFICIAL_FINGERPRINT["indexer_compress_ratio"]
        == 512
    )  # noqa: E501
    ratio = OFFICIAL_FINGERPRINT["indexer_compress_ratio"]
    assert 512 * ratio + ratio - 1 == 2051
    assert TEXT_SEMANTICS["rotary_dim"] == 64
    assert nvfp4.GROUP_SIZE == TEXT_SEMANTICS["kv_scale_group_size"] == 16
    assert nvfp4.SCALE_MIN == 2**-9
    assert 2 * nvfp4.SCALE_MIN == 2**-8
    assert nvfp4.SCALE_MAX == 448
    assert nvfp4.NVFP4_ROW_BYTES_PER_GROUP * (nvfp4.QWEN4_HEAD_DIM // nvfp4.GROUP_SIZE) == 144
    assert TEXT_SEMANTICS["kv_cache_dtype"] == "fp4"
    assert TEXT_SEMANTICS["kv_scale_dtype"] == "e4m3"
    assert TEXT_SEMANTICS["kv_quantize_after"] == "qk_norm_and_rope"
    assert TEXT_SEMANTICS["include_current_partial_block"] is True
    assert TEXT_SEMANTICS["qk_norm"] is True
    assert TEXT_SEMANTICS["router"] == "softmax"
    assert TEXT_SEMANTICS["num_shared_experts"] == 1
    assert TEXT_SEMANTICS["shared_expert_gate"] == "sigmoid"
    assert OFFICIAL_FINGERPRINT["output_gate_type"] == "sigmoid"
    assert OFFICIAL_FINGERPRINT["heads_per_ngram"] == 8
    assert 2 * OFFICIAL_FINGERPRINT["heads_per_ngram"] == 16
    assert OFFICIAL_FINGERPRINT["ple_conv_kernel_size"] == 4
    descriptions = {
        probe["name"]: probe["description"]
        for probe in ov.qwen4_ablation_overlay()["qwen4"]["subprobes"]
    }
    budget = TEXT_SEMANTICS["indexer_budget_blocks"]
    assert abs(round(math.log2(nvfp4.SCALE_MIN))) == 9
    assert "2^-9" in descriptions["kv_scale_clamp_min_changed"]
    candidate_exp = abs(int(round(math.log2(2 * nvfp4.SCALE_MIN))))
    assert f"2^-{candidate_exp}" in descriptions["kv_scale_clamp_min_changed"]
    assert str(int(nvfp4.SCALE_MAX)) in descriptions["kv_scale_clamp_max_changed"]
    assert str(int(nvfp4.SCALE_MAX) // 2) in descriptions["kv_scale_clamp_max_changed"]
    assert str(budget) in descriptions["qsa_selection_budget_changed"]
    assert str(budget - 1) in descriptions["qsa_selection_budget_changed"]
    assert str(nvfp4.GROUP_SIZE) in descriptions["kv_group_boundary_16"]
    assert {field.name for field in dataclasses.fields(Endpoint)} == {
        "kv_fp4",
        "kv_recipe_id",
        "gdn_state_dtype",
        "qsa_indexer_dtype",
        "ple_storage_dtype",
        "ple_frozen",
        "checkpoint_format",
        "weight_sha256",
    }
    assert {field.name for field in dataclasses.fields(PrecisionPair)} == {
        "train",
        "rollout",
        "rollout_expert_dtype",
        "backend",
        "monokernel",
    }


@unit
@patch.object(torch, "isfinite", wraps=torch.isfinite)
def test_isfinite_patch_reaches_comparator(isfinite):
    x = torch.tensor([1.0])
    ov.compare_qwen4_boundaries(
        "qsa_indexer_tie_break_changed",
        {"selected_block_ids": x},
        {"selected_block_ids": x.clone()},  # noqa: E501
    )
    assert isfinite.called


_DESIGN_DOC = (
    Path(__file__).resolve().parents[3] / "docs" / "architecture" / "qwen4-ablation-overlay.md"
)


def _parse_design_doc_probe_tables():
    lines = _DESIGN_DOC.read_text(encoding="utf-8").splitlines()
    start = lines.index("## Probe table")
    active = []
    pending = []
    in_pending = False
    for line in lines[start + 1 :]:
        if line.startswith("## "):
            break
        if line.startswith("Pending probes"):
            in_pending = True
            continue
        if not line.startswith("| `QW4-"):
            continue
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        task_match = re.fullmatch(r"`(QW4-\d+)` `([^`]+)`", cells[0])
        assert task_match, line
        if not in_pending:
            assert len(cells) == 7, line
            row = None if cells[2] == "`null`" else cells[2].strip("`")
            active.append(
                {
                    "task_id": task_match.group(1),
                    "task": task_match.group(2),
                    "row": row,
                    "name": cells[1].strip("`"),
                    "expected": cells[3].strip("`"),
                    "required_boundaries": re.findall(r"`([^`]+)`", cells[4]),
                    "capture_platforms": re.findall(r"`([^`]+)`", cells[5]),
                    "description": cells[6],
                }
            )
        else:
            assert len(cells) == 6, line
            pending.append(
                {
                    "task_id": task_match.group(1),
                    "task": task_match.group(2),
                    "name": cells[1].strip("`"),
                    "required_boundaries": re.findall(r"`([^`]+)`", cells[2]),
                    "platform": cells[3].strip("`"),
                    "status": cells[4].strip("`"),
                    "reason": cells[5].strip("`"),
                }
            )
    return active, pending


@unit
def test_probe_semantics_design_doc_consistency_and_classification():
    manifest = ov.qwen4_ablation_overlay()
    active = manifest["qwen4"]["subprobes"]
    pending = manifest["qwen4"]["pending_subprobes"]
    doc_active, doc_pending = _parse_design_doc_probe_tables()
    assert doc_active == active
    assert doc_pending == pending

    descriptions = {probe["name"]: probe["description"] for probe in active}
    assert "selected tokens unchanged" in descriptions["kv_partial_qsa_block"]
    gdn_description = descriptions["gdn_state_dtype_bf16"]
    assert "FP32 recurrent state" in gdn_description
    assert "BF16 recurrent state" in gdn_description
    assert "convolution history held fixed" in gdn_description
    hc_description = descriptions["hc_batch_composition_control"]
    assert "hc_grad_weight_rows" in hc_description
    assert "pre-reduction" in hc_description

    kv_class = ov.qwen4_probe_classification("kv_partial_qsa_block")
    assert kv_class == {
        "name": "kv_partial_qsa_block",
        "task_id": "QW4-41",
        "category": "root_cause",
        "root_cause_axis": "numerical_policy",
        "root_cause_label": "Numerical policy",
        "expected": "diagnostic",
    }
    qsa_class = ov.qwen4_probe_classification("qsa_partial_block_omitted")
    assert qsa_class["category"] == "root_cause"
    assert qsa_class["root_cause_axis"] == "mask_sequence_boundary"
    assert qsa_class["root_cause_label"] == "Mask / sequence boundary"


@unit
def test_real_hc_combine_norm_batch_control_with_packed_neighbor_gradients():
    from rl_engine.models.qwen4.hc import hc_combine_norm
    from rl_engine.ops.autograd.vjp_fp32 import reduce_rows_fp32

    generator = torch.Generator().manual_seed(40)
    tokens, hidden = 6, 16
    target_positions = (1, 4)
    target_index = torch.tensor(target_positions)
    residual = torch.randn((tokens, 4, hidden), generator=generator).bfloat16()
    pending = torch.randn((tokens, hidden), generator=generator).bfloat16()
    alpha = torch.rand((tokens, 4), generator=generator)
    weight = torch.randn((4, hidden), generator=generator)
    grad_next = torch.randn((tokens, 4, hidden), generator=generator).bfloat16()
    grad_norm = torch.randn((tokens, 4, hidden), generator=generator).bfloat16()

    def run(residual_in, pending_in, alpha_in, weight_in, grad_next_in, grad_norm_in):
        residual_arg = residual_in.clone().requires_grad_()
        pending_arg = pending_in.clone().requires_grad_()
        alpha_arg = alpha_in.clone().requires_grad_()
        weight_arg = weight_in.clone().requires_grad_()
        next_residual, normalized = hc_combine_norm(
            residual_arg, pending_arg, alpha_arg, weight_arg
        )
        grads = torch.autograd.grad(
            (next_residual, normalized),
            (residual_arg, pending_arg, alpha_arg, weight_arg),
            (grad_next_in, grad_norm_in),
        )
        return (
            next_residual.detach(),
            normalized.detach(),
            *(grad.detach() for grad in grads),
        )

    def weight_rows(next_residual, grad_norm_in):
        # QW4-12 FP32 pre-reduction row contribution: FP32(dN) * (x * rstd).
        x = next_residual.float()
        rstd = (x.square().mean(dim=-1, keepdim=True) + 1e-6).rsqrt()
        return grad_norm_in.float() * (x * rstd)

    packed = run(residual, pending, alpha, weight, grad_next, grad_norm)
    alone = run(
        residual[target_index],
        pending[target_index],
        alpha[target_index],
        weight,
        grad_next[target_index],
        grad_norm[target_index],
    )
    # Call-level dw includes packed neighbor contributions, so the old capture
    # definition mismatches even though each target row is bitwise invariant.
    packed_dw, alone_dw = packed[-1], alone[-1]
    assert int((packed_dw.view(torch.int32) != alone_dw.view(torch.int32)).sum()) > 0
    isolated_next = grad_next.clone()
    isolated_norm = grad_norm.clone()
    outside = [token for token in range(tokens) if token not in target_positions]
    isolated_next[outside] = 0
    isolated_norm[outside] = 0
    isolated = run(residual, pending, alpha, weight, isolated_next, isolated_norm)
    assert torch.equal(isolated[-1].view(torch.int32), alone_dw.view(torch.int32))

    packed_rows_all = weight_rows(packed[0], grad_norm)
    assert torch.equal(
        reduce_rows_fp32(packed_rows_all).view(torch.int32), packed_dw.view(torch.int32)
    )
    alone_rows = weight_rows(alone[0], grad_norm[target_index])
    assert torch.equal(reduce_rows_fp32(alone_rows).view(torch.int32), alone_dw.view(torch.int32))
    packed_target_rows = packed_rows_all[target_index]
    assert torch.equal(packed_target_rows.view(torch.int32), alone_rows.view(torch.int32))

    baseline = {
        "hc_residual": alone[0].clone(),
        "hc_normalized": alone[1].clone(),
        "hc_grad_residual": alone[2].clone(),
        "hc_grad_pending": alone[3].clone(),
        "hc_grad_alpha": alone[4].clone(),
        "hc_grad_weight_rows": alone_rows.clone(),
    }
    candidate = {
        "hc_residual": packed[0][target_index].clone(),
        "hc_normalized": packed[1][target_index].clone(),
        "hc_grad_residual": packed[2][target_index].clone(),
        "hc_grad_pending": packed[3][target_index].clone(),
        "hc_grad_alpha": packed[4][target_index].clone(),
        "hc_grad_weight_rows": packed_target_rows.clone(),
    }
    report = ov.compare_qwen4_boundaries("hc_batch_composition_control", baseline, candidate)
    assert report["control_passed"] is True
    assert report["first_drift"] is None
    assert report["mismatches"] == {name: 0 for name in baseline}
    assert report["compared_elements"]["hc_grad_weight_rows"] == (
        len(target_positions) * 4 * hidden
    )

    # The old call-level dw capture, even supplied as an extra boundary, still
    # fails the fixed control on the same real-operator mismatch.
    old_capture_baseline = {**baseline, "hc_grad_weight": alone_dw.clone()}
    old_capture_candidate = {**candidate, "hc_grad_weight": packed_dw.clone()}
    old_report = ov.compare_qwen4_boundaries(
        "hc_batch_composition_control", old_capture_baseline, old_capture_candidate
    )
    assert old_report["control_passed"] is False
    assert old_report["first_drift"] == "hc_grad_weight"
    assert old_report["mismatches"]["hc_grad_weight"] > 0

    # BF16 weight still folds the same FP32 pre-reduction rows before its cast.
    bf16_weight = weight.bfloat16()
    bf16_packed = run(residual, pending, alpha, bf16_weight, grad_next, grad_norm)
    bf16_alone = run(
        residual[target_index],
        pending[target_index],
        alpha[target_index],
        bf16_weight,
        grad_next[target_index],
        grad_norm[target_index],
    )
    bf16_packed_rows = weight_rows(bf16_packed[0], grad_norm)
    bf16_alone_rows = weight_rows(bf16_alone[0], grad_norm[target_index])
    for rows, trace in ((bf16_packed_rows, bf16_packed), (bf16_alone_rows, bf16_alone)):
        assert torch.equal(
            reduce_rows_fp32(rows).to(torch.bfloat16).view(torch.int16),
            trace[-1].view(torch.int16),
        )
    bf16_baseline = {
        "hc_residual": bf16_alone[0].clone(),
        "hc_normalized": bf16_alone[1].clone(),
        "hc_grad_residual": bf16_alone[2].clone(),
        "hc_grad_pending": bf16_alone[3].clone(),
        "hc_grad_alpha": bf16_alone[4].clone(),
        "hc_grad_weight_rows": bf16_alone_rows.clone(),
    }
    bf16_candidate = {
        "hc_residual": bf16_packed[0][target_index].clone(),
        "hc_normalized": bf16_packed[1][target_index].clone(),
        "hc_grad_residual": bf16_packed[2][target_index].clone(),
        "hc_grad_pending": bf16_packed[3][target_index].clone(),
        "hc_grad_alpha": bf16_packed[4][target_index].clone(),
        "hc_grad_weight_rows": bf16_packed_rows[target_index].clone(),
    }
    bf16_report = ov.compare_qwen4_boundaries(
        "hc_batch_composition_control", bf16_baseline, bf16_candidate
    )
    assert bf16_report["control_passed"] is True
    assert bf16_report["mismatches"] == {name: 0 for name in bf16_baseline}


@unit
def test_real_nvfp4_batch_control_captures_logical_and_raw_bytes():
    from rl_engine.reference.quant.nvfp4_kv_quant import (
        nvfp4_kv_dequantize,
        nvfp4_kv_quantize,
        pack_vllm_nvfp4_row,
    )

    generator = torch.Generator().manual_seed(41)
    target_index = torch.tensor([1, 3])
    keys = torch.randn((5, 256), generator=generator)
    values = torch.randn((5, 256), generator=generator)

    def capture(tensor):
        packed, scales = nvfp4_kv_quantize(tensor)
        logical = nvfp4_kv_dequantize(packed, scales, out_dtype=torch.float32)
        raw = pack_vllm_nvfp4_row(packed, scales)
        return logical, raw

    keys_logical, keys_raw = capture(keys)
    values_logical, values_raw = capture(values)
    alone_keys_logical, alone_keys_raw = capture(keys[target_index].contiguous())
    alone_values_logical, alone_values_raw = capture(values[target_index].contiguous())
    baseline = {
        "kv_logical_k": alone_keys_logical.clone(),
        "kv_logical_v": alone_values_logical.clone(),
        "kv_fp4_raw_k": alone_keys_raw.clone(),
        "kv_fp4_raw_v": alone_values_raw.clone(),
    }
    candidate = {
        "kv_logical_k": keys_logical[target_index].clone(),
        "kv_logical_v": values_logical[target_index].clone(),
        "kv_fp4_raw_k": keys_raw[target_index].clone(),
        "kv_fp4_raw_v": values_raw[target_index].clone(),
    }
    report = ov.compare_qwen4_boundaries("kv_fp4_batch_composition_control", baseline, candidate)
    assert report["control_passed"] is True
    assert report["mismatches"] == {name: 0 for name in baseline}
    assert report["compared_elements"]["kv_logical_k"] == 2 * 256
    assert report["compared_elements"]["kv_fp4_raw_k"] == 2 * 144
    assert report["capture_provenance"]["kv_logical_k"]["dtype"] == "float32"
    assert report["capture_provenance"]["kv_fp4_raw_k"]["dtype"] == "uint8"

    raw_changed = {name: tensor.clone() for name, tensor in candidate.items()}
    raw_changed["kv_fp4_raw_k"][0, 0] ^= 1
    raw_report = ov.compare_qwen4_boundaries(
        "kv_fp4_batch_composition_control", baseline, raw_changed
    )
    assert raw_report["control_passed"] is False
    assert raw_report["first_drift"] == "kv_fp4_raw_k"
    assert raw_report["mismatches"]["kv_fp4_raw_k"] == 1

    logical_changed = {name: tensor.clone() for name, tensor in candidate.items()}
    logical_changed["kv_logical_k"][0, 0] += 1.0
    logical_report = ov.compare_qwen4_boundaries(
        "kv_fp4_batch_composition_control", baseline, logical_changed
    )
    assert logical_report["control_passed"] is False
    assert logical_report["first_drift"] == "kv_logical_k"
    assert logical_report["mismatches"]["kv_logical_k"] == 1


@unit
def test_real_qsa_golden_selection_detects_reordered_same_block_set():
    from rl_engine.contracts.operators.qsa_block_select import QSABlockSelectContract
    from rl_engine.ops.attention.qsa_block_select import qsa_select_blocks

    contract = QSABlockSelectContract(block_topk=4, compress_ratio=4)
    positions = torch.tensor([15], dtype=torch.int32)
    scores_a = torch.tensor([[4.0, 3.0, 2.0, 1.0]], dtype=torch.float32)
    scores_b = torch.tensor([[1.0, 2.0, 3.0, 4.0]], dtype=torch.float32)
    selected_a = qsa_select_blocks(scores_a, positions, contract=contract, impl="golden")
    selected_b = qsa_select_blocks(scores_b, positions, contract=contract, impl="golden")
    assert selected_a.tolist() == [[0, 1, 2, 3]]
    assert selected_b.tolist() == [[3, 2, 1, 0]]
    assert set(selected_a.flatten().tolist()) == set(selected_b.flatten().tolist())
    same = ov.compare_qwen4_boundaries(
        "qsa_selection_batch_composition_control",
        {"selected_block_ids": selected_a},
        {"selected_block_ids": selected_a.clone()},
    )
    assert same["control_passed"] is True
    reordered = ov.compare_qwen4_boundaries(
        "qsa_selection_batch_composition_control",
        {"selected_block_ids": selected_a},
        {"selected_block_ids": selected_b.clone()},
    )
    assert reordered["control_passed"] is False
    assert reordered["first_drift"] == "selected_block_ids"
    assert reordered["mismatches"] == {"selected_block_ids": 4}


@unit
def test_real_gdn_trace_captures_both_banks_and_dtype_ablation():
    from rl_engine.contracts.operators.gdn import GDNContract
    from rl_engine.validation.ablation import qwen4_gdn as gdn

    contract = GDNContract(1, 2, 32, 16, scale=32**-0.5)
    generator = torch.Generator().manual_seed(42)
    batch, length = 2, 9
    heads = contract.num_v_heads
    width = 2 * contract.num_k_heads * contract.key_dim + heads * contract.value_dim

    def rand(*shape):
        return torch.randn(*shape, generator=generator)

    data = tuple(rand(batch, length, n).bfloat16() for n in (width, heads, heads))
    params = ((rand(width, 4) * 0.25).bfloat16(), rand(heads), rand(heads))

    def trace(tensor_data, dtype):
        return gdn._run(
            tensor_data,
            params,
            contract=contract,
            dtype=dtype,
            triton=False,
            segment=length,
        )

    packed_fp32 = trace(data, torch.float32)
    alone_fp32 = trace(tuple(tensor[:1] for tensor in data), torch.float32)
    packed_bf16 = trace(data, torch.bfloat16)

    baseline = {
        "gdn_output": alone_fp32.output.clone(),
        "gdn_conv_state": alone_fp32.conv.clone(),
        "gdn_recurrent_state": alone_fp32.recurrent.clone(),
    }
    candidate = {
        "gdn_output": packed_fp32.output[:1].clone(),
        "gdn_conv_state": packed_fp32.conv[:1].clone(),
        "gdn_recurrent_state": packed_fp32.recurrent[:1].clone(),
    }
    report = ov.compare_qwen4_boundaries("gdn_packed_batch_control", baseline, candidate)
    assert report["control_passed"] is True
    assert report["mismatches"] == {name: 0 for name in baseline}
    assert report["capture_provenance"]["gdn_conv_state"]["dtype"] == "bfloat16"
    assert report["capture_provenance"]["gdn_recurrent_state"]["dtype"] == "float32"

    corrupted_conv = {name: tensor.clone() for name, tensor in baseline.items()}
    corrupted_conv["gdn_conv_state"][0, 0, 0] += 1
    conv_report = ov.compare_qwen4_boundaries("gdn_packed_batch_control", baseline, corrupted_conv)
    assert conv_report["control_passed"] is False
    assert conv_report["first_drift"] == "gdn_conv_state"
    assert conv_report["mismatches"]["gdn_output"] == 0
    assert conv_report["mismatches"]["gdn_recurrent_state"] == 0

    corrupted_recurrent = {name: tensor.clone() for name, tensor in baseline.items()}
    corrupted_recurrent["gdn_recurrent_state"][0, 0, 0, 0] += 1
    recurrent_report = ov.compare_qwen4_boundaries(
        "gdn_packed_batch_control", baseline, corrupted_recurrent
    )
    assert recurrent_report["control_passed"] is False
    assert recurrent_report["first_drift"] == "gdn_recurrent_state"
    assert recurrent_report["mismatches"]["gdn_output"] == 0
    assert recurrent_report["mismatches"]["gdn_conv_state"] == 0

    fp32_capture = {
        "gdn_output": packed_fp32.output.float().clone(),
        "gdn_conv_state": packed_fp32.conv.float().clone(),
        "gdn_recurrent_state": packed_fp32.recurrent.float().clone(),
    }
    bf16_capture = {
        "gdn_output": packed_bf16.output.float().clone(),
        "gdn_conv_state": packed_bf16.conv.float().clone(),
        "gdn_recurrent_state": packed_bf16.recurrent.float().clone(),
    }
    dtype_report = ov.compare_qwen4_boundaries("gdn_state_dtype_bf16", fp32_capture, bf16_capture)
    assert dtype_report["control_passed"] is None
    assert dtype_report["mismatches"]["gdn_conv_state"] == 0
    assert dtype_report["mismatches"]["gdn_recurrent_state"] > 0


@pytest.mark.cuda_only
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU required")
def test_cuda_boundary_comparison_and_device_mismatch():
    x = torch.tensor([0.0, 1.0], device="cuda")
    y = x.clone()
    y[1] = -0.0
    result = ov.compare_qwen4_boundaries(
        "qsa_indexer_tie_break_changed", {"selected_block_ids": x}, {"selected_block_ids": y}
    )
    assert result["platform"] == "cuda"
    assert result["mismatches"] == {"selected_block_ids": 1}
    assert result["capture_provenance"]["selected_block_ids"]["device"].startswith("cuda")
    signed_zero = ov.compare_qwen4_boundaries(
        "qsa_indexer_tie_break_changed",
        {"selected_block_ids": torch.tensor([0.0], device="cuda")},
        {"selected_block_ids": torch.tensor([-0.0], device="cuda")},
    )
    assert signed_zero["mismatches"] == {"selected_block_ids": 1}
    view = torch.arange(4, dtype=torch.float32, device="cuda").reshape(2, 2).t()
    ok = ov.compare_qwen4_boundaries(
        "qsa_indexer_tie_break_changed",
        {"selected_block_ids": view},
        {"selected_block_ids": view.contiguous()},  # noqa: E501
    )
    assert ok["mismatches"] == {"selected_block_ids": 0}
    with pytest.raises(ValueError, match="incomparable"):
        ov.compare_qwen4_boundaries(
            "qsa_indexer_tie_break_changed",
            {"selected_block_ids": torch.tensor([1.0])},
            {"selected_block_ids": torch.tensor([1.0], device="cuda")},
        )


@pytest.mark.cuda_only
@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.device_count() < 2,
    reason="two CUDA GPUs required",
)
def test_cuda_cross_device_boundary_provenance():
    baseline = {
        "selected_block_ids": torch.tensor([1.0], device="cuda:0"),
        "extra": torch.tensor([2.0], device="cuda:1"),
    }
    candidate = {
        "selected_block_ids": torch.tensor([1.0], device="cuda:0"),
        "extra": torch.tensor([2.0], device="cuda:1"),
    }
    result = ov.compare_qwen4_boundaries("qsa_indexer_tie_break_changed", baseline, candidate)
    assert result["platform"] == "cuda"
    assert result["capture_provenance"]["selected_block_ids"]["device"] == "cuda:0"
    assert result["capture_provenance"]["extra"]["device"] == "cuda:1"


@pytest.mark.cuda_only
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU required")
def test_cuda_hc_fused_unfused_probe_accepts_cuda_captures():
    names = (
        "hc_residual",
        "hc_normalized",
        "hc_grad_residual",
        "hc_grad_pending",
        "hc_grad_alpha",
        "hc_grad_weight",
    )
    baseline = {name: torch.tensor([1.0], device="cuda") for name in names}
    candidate = {name: tensor.clone() for name, tensor in baseline.items()}
    result = ov.compare_qwen4_boundaries("hc_fused_unfused_combine_norm", baseline, candidate)
    assert result["platform"] == "cuda"
    assert result["control_passed"] is True
    assert result["total_compared_elements"] == len(names)
