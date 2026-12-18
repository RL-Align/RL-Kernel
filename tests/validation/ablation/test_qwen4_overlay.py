# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

import copy
import dataclasses
import json
import math
from collections.abc import Mapping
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


EXPECTED_SUBPROBES = [
    {
        "task_id": "QW4-41",
        "task": "ablation_kv_fp4",
        "row": "A6",
        "name": "kv_fp4_disabled",
        "expected": "diagnostic",
        "required_boundaries": ["kv_logical_k", "kv_logical_v"],
        "capture_platforms": ["cpu", "cuda"],
        "description": "Baseline NVFP4 K/V vs candidate BF16 K/V",
    },
    {
        "task_id": "QW4-41",
        "task": "ablation_kv_fp4",
        "row": "A6",
        "name": "kv_fp4_k_only",
        "expected": "diagnostic",
        "required_boundaries": ["kv_logical_k", "kv_logical_v"],
        "capture_platforms": ["cpu", "cuda"],
        "description": "Baseline NVFP4 K/V vs candidate NVFP4 K + BF16 V",
    },
    {
        "task_id": "QW4-41",
        "task": "ablation_kv_fp4",
        "row": "A6",
        "name": "kv_fp4_v_only",
        "expected": "diagnostic",
        "required_boundaries": ["kv_logical_k", "kv_logical_v"],
        "capture_platforms": ["cpu", "cuda"],
        "description": "Baseline NVFP4 K/V vs candidate BF16 K + NVFP4 V",
    },
    {
        "task_id": "QW4-41",
        "task": "ablation_kv_fp4",
        "row": "A6",
        "name": "kv_fp8_kv",
        "expected": "diagnostic",
        "required_boundaries": ["kv_logical_k", "kv_logical_v"],
        "capture_platforms": ["cpu", "cuda"],
        "description": "Baseline NVFP4 K/V vs candidate E4M3 FP8 K/V (comparison-only)",
    },
    {
        "task_id": "QW4-41",
        "task": "ablation_kv_fp4",
        "row": "A6",
        "name": "kv_scale_clamp_min_changed",
        "expected": "diagnostic",
        "required_boundaries": ["kv_scales_k", "kv_scales_v"],
        "capture_platforms": ["cpu", "cuda"],
        "description": "Baseline E4M3 scale clamp minimum 2^-9 vs candidate minimum 2^-8; maximum 448 unchanged",  # noqa: E501
    },
    {
        "task_id": "QW4-41",
        "task": "ablation_kv_fp4",
        "row": "A6",
        "name": "kv_scale_clamp_max_changed",
        "expected": "diagnostic",
        "required_boundaries": ["kv_scales_k", "kv_scales_v"],
        "capture_platforms": ["cpu", "cuda"],
        "description": "Baseline E4M3 scale clamp maximum 448 vs candidate maximum 224; minimum 2^-9 unchanged",  # noqa: E501
    },
    {
        "task_id": "QW4-41",
        "task": "ablation_kv_fp4",
        "row": "A6",
        "name": "kv_scale_rounding_changed",
        "expected": "diagnostic",
        "required_boundaries": ["kv_scales_k", "kv_scales_v"],
        "capture_platforms": ["cpu", "cuda"],
        "description": "Baseline clamp(amax * fp32(1/6)) E4M3 scale vs candidate amax / 6 E4M3 rounding",  # noqa: E501
    },
    {
        "task_id": "QW4-41",
        "task": "ablation_kv_fp4",
        "row": "A6",
        "name": "kv_e2m1_code_rounding_changed",
        "expected": "diagnostic",
        "required_boundaries": ["kv_codes_k", "kv_codes_v"],
        "capture_platforms": ["cpu", "cuda"],
        "description": "Baseline scaled-midpoint RNE E2M1 codes vs candidate truncation toward zero",  # noqa: E501
    },
    {
        "task_id": "QW4-41",
        "task": "ablation_kv_fp4",
        "row": "A6",
        "name": "kv_group_boundary_16",
        "expected": "diagnostic",
        "required_boundaries": ["kv_logical_k", "kv_logical_v"],
        "capture_platforms": ["cpu", "cuda"],
        "description": "Baseline 16-element groups from element 0 vs candidate groups shifted by one element",  # noqa: E501
    },
    {
        "task_id": "QW4-41",
        "task": "ablation_kv_fp4",
        "row": "A3",
        "name": "kv_partial_qsa_block",
        "expected": "diagnostic",
        "required_boundaries": ["kv_logical_k", "kv_logical_v", "selected_tokens"],
        "capture_platforms": ["cpu", "cuda"],
        "description": "Baseline NVFP4 for all visible K/V vs candidate BF16 for current partial-block K/V only; selected tokens unchanged",  # noqa: E501
    },
    {
        "task_id": "QW4-41",
        "task": "ablation_kv_fp4",
        "row": "C1",
        "name": "kv_fp4_batch_composition_control",
        "expected": "exact_zero",
        "required_boundaries": ["kv_logical_k", "kv_logical_v", "kv_fp4_raw_k", "kv_fp4_raw_v"],
        "capture_platforms": ["cpu", "cuda"],
        "description": "Same NVFP4 row evaluated alone vs in packed batch; dequantized values and raw bytes exact zero",  # noqa: E501
    },
    {
        "task_id": "QW4-42",
        "task": "ablation_qsa_selection",
        "row": None,
        "name": "qsa_indexer_tie_break_changed",
        "expected": "diagnostic",
        "required_boundaries": ["selected_block_ids"],
        "capture_platforms": ["cpu", "cuda"],
        "description": "Baseline ties break toward larger block ID vs candidate smaller block ID",
    },
    {
        "task_id": "QW4-42",
        "task": "ablation_qsa_selection",
        "row": None,
        "name": "qsa_selection_budget_changed",
        "expected": "diagnostic",
        "required_boundaries": ["selected_block_ids"],
        "capture_platforms": ["cpu", "cuda"],
        "description": "Baseline 512-block budget vs candidate 511-block budget -1 padded to 512",
    },
    {
        "task_id": "QW4-42",
        "task": "ablation_qsa_selection",
        "row": "A3",
        "name": "qsa_partial_block_omitted",
        "expected": "diagnostic",
        "required_boundaries": ["selected_tokens"],
        "capture_platforms": ["cpu", "cuda"],
        "description": "Baseline includes current partial block vs candidate omits it",
    },
    {
        "task_id": "QW4-42",
        "task": "ablation_qsa_selection",
        "row": "C1",
        "name": "qsa_selection_batch_composition_control",
        "expected": "exact_zero",
        "required_boundaries": ["selected_block_ids"],
        "capture_platforms": ["cpu", "cuda"],
        "description": "Selected block IDs for a row match alone vs packed batch; exact zero",
    },
    {
        "task_id": "QW4-43",
        "task": "ablation_gdn_state",
        "row": "A6",
        "name": "gdn_state_dtype_bf16",
        "expected": "diagnostic",
        "required_boundaries": ["gdn_output", "gdn_conv_state", "gdn_recurrent_state"],
        "capture_platforms": ["cpu", "cuda"],
        "description": "Baseline FP32 state vs candidate BF16 state captured at common lossless float32",  # noqa: E501
    },
    {
        "task_id": "QW4-43",
        "task": "ablation_gdn_state",
        "row": None,
        "name": "gdn_conv_state_reset",
        "expected": "diagnostic",
        "required_boundaries": ["gdn_output", "gdn_conv_state", "gdn_recurrent_state"],
        "capture_platforms": ["cpu", "cuda"],
        "description": "Baseline preserved conv history vs candidate reset conv bank at boundary",
    },
    {
        "task_id": "QW4-43",
        "task": "ablation_gdn_state",
        "row": None,
        "name": "gdn_recurrent_state_reset",
        "expected": "diagnostic",
        "required_boundaries": ["gdn_output", "gdn_conv_state", "gdn_recurrent_state"],
        "capture_platforms": ["cpu", "cuda"],
        "description": "Baseline preserved recurrent bank vs candidate reset at handoff",
    },
    {
        "task_id": "QW4-43",
        "task": "ablation_gdn_state",
        "row": "C1",
        "name": "gdn_packed_batch_control",
        "expected": "exact_zero",
        "required_boundaries": ["gdn_output", "gdn_conv_state", "gdn_recurrent_state"],
        "capture_platforms": ["cpu", "cuda"],
        "description": "Packed row compared alone vs in packed batch including both banks; exact zero",  # noqa: E501
    },
    {
        "task_id": "QW4-43",
        "task": "ablation_gdn_state",
        "row": "C2",
        "name": "gdn_prefill_decode_tail_control",
        "expected": "exact_zero",
        "required_boundaries": ["gdn_output", "gdn_conv_state", "gdn_recurrent_state"],
        "capture_platforms": ["cpu", "cuda"],
        "description": "Prefill tail vs decode tail at same state including both banks; exact zero",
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
        "description": "Baseline unfused vs candidate fused combine+norm forward and local gradients byte parity",  # noqa: E501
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
            "hc_grad_weight",
        ],
        "capture_platforms": ["cpu", "cuda"],
        "description": "HC residual, normalized, and local gradients row match alone vs packed batch; exactly zero",  # noqa: E501
    },
    {
        "task_id": "QW4-45",
        "task": "ablation_ple",
        "row": None,
        "name": "ple_placement_owner_mismatch",
        "expected": "rejected",
        "required_boundaries": [],
        "capture_platforms": ["cpu", "cuda"],
        "description": "Logical PLE shard/owner mapping differs (comparability gate)",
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
        "reason": "QW4-23 selection replay/export follow-up not merged",
    },
    {
        "task_id": "QW4-42",
        "task": "ablation_qsa_selection",
        "name": "qsa_indexer_dtype_fp8",
        "required_boundaries": ["indexer_scores", "selected_block_ids"],
        "platform": "cuda",
        "status": "pending_contract",
        "reason": "QW4-22 indexer score contract not merged",
    },
    {
        "task_id": "QW4-43",
        "task": "ablation_gdn_state",
        "name": "gdn_chunk_size_changed",
        "required_boundaries": ["gdn_output", "gdn_conv_state", "gdn_recurrent_state"],
        "platform": "cuda",
        "status": "pending_contract",
        "reason": "QW4-14/QW4-17 #1023 recurrent ops not merged",
    },
    {
        "task_id": "QW4-41",
        "task": "ablation_kv_fp4",
        "name": "kv_cache_page_boundary",
        "required_boundaries": ["paged_kv_rows_k", "paged_kv_rows_v"],
        "platform": "cuda",
        "status": "pending_contract",
        "reason": "QW4-25 paged NVFP4 cache contract not merged",
    },
    {
        "task_id": "QW4-46",
        "task": "ablation_router_r3",
        "name": "router_r3_replay_disabled",
        "required_boundaries": ["router_logits", "router_expert_ids", "moe_output"],
        "platform": "cuda",
        "status": "pending_contract",
        "reason": "QW4-26/QW4-27 router/R3 contract not merged",
    },
    {
        "task_id": "QW4-46",
        "task": "ablation_router_r3",
        "name": "router_dtype_bf16",
        "required_boundaries": ["router_logits", "router_expert_ids", "moe_output"],
        "platform": "cuda",
        "status": "pending_contract",
        "reason": "QW4-26/QW4-27 router/R3 contract not merged",
    },
    {
        "task_id": "QW4-46",
        "task": "ablation_router_r3",
        "name": "router_tie_break_changed",
        "required_boundaries": ["router_logits", "router_expert_ids", "moe_output"],
        "platform": "cuda",
        "status": "pending_contract",
        "reason": "QW4-26/QW4-27 router/R3 contract not merged",
    },
    {
        "task_id": "QW4-46",
        "task": "ablation_router_r3",
        "name": "router_shared_expert_gate_disabled",
        "required_boundaries": ["router_logits", "router_expert_ids", "moe_output"],
        "platform": "cuda",
        "status": "pending_contract",
        "reason": "QW4-26/QW4-27 router/R3 contract not merged",
    },
    {
        "task_id": "QW4-46",
        "task": "ablation_router_r3",
        "name": "router_packed_token_identity_control",
        "required_boundaries": ["router_logits", "router_expert_ids", "moe_output"],
        "platform": "cuda",
        "status": "pending_contract",
        "reason": "QW4-26/QW4-27 router/R3 contract not merged",
    },
    {
        "task_id": "QW4-47",
        "task": "ablation_rollout_correction",
        "name": "rollout_token_importance_raw_parity_control",
        "required_boundaries": ["selected_token_logprobs"],
        "platform": "cuda",
        "status": "pending_contract",
        "reason": "QW4-47 rollout correction contract not merged",
    },
    {
        "task_id": "QW4-47",
        "task": "ablation_rollout_correction",
        "name": "rollout_score_centering_raw_parity_control",
        "required_boundaries": ["selected_token_logprobs"],
        "platform": "cuda",
        "status": "pending_contract",
        "reason": "QW4-47 rollout correction contract not merged",
    },
    {
        "task_id": "QW4-47",
        "task": "ablation_rollout_correction",
        "name": "rollout_mxfp8_experts",
        "required_boundaries": ["expert_output", "selected_token_logprobs"],
        "platform": "cuda",
        "status": "pending_contract",
        "reason": "QW4-47 rollout correction contract not merged",
    },
    {
        "task_id": "QW4-44",
        "task": "ablation_hyper_connection",
        "name": "hc_stream_order_reversed",
        "required_boundaries": ["hc_mixed"],
        "platform": "cuda",
        "status": "pending_contract",
        "reason": "QW4-13/#946 HC low-rank mix contract not merged",
    },
    {
        "task_id": "QW4-44",
        "task": "ablation_hyper_connection",
        "name": "hc_down_cast_omitted",
        "required_boundaries": ["hc_down"],
        "platform": "cuda",
        "status": "pending_contract",
        "reason": "QW4-13/#946 HC low-rank mix contract not merged",
    },
    {
        "task_id": "QW4-44",
        "task": "ablation_hyper_connection",
        "name": "hc_silu_cast_omitted",
        "required_boundaries": ["hc_silu"],
        "platform": "cuda",
        "status": "pending_contract",
        "reason": "QW4-13/#946 HC low-rank mix contract not merged",
    },
    {
        "task_id": "QW4-44",
        "task": "ablation_hyper_connection",
        "name": "hc_up_cast_omitted",
        "required_boundaries": ["hc_up"],
        "platform": "cuda",
        "status": "pending_contract",
        "reason": "QW4-13/#946 HC low-rank mix contract not merged",
    },
    {
        "task_id": "QW4-44",
        "task": "ablation_hyper_connection",
        "name": "hc_writeback_product_rounded_early",
        "required_boundaries": ["hc_residual"],
        "platform": "cuda",
        "status": "pending_contract",
        "reason": "QW4-13/#946 HC low-rank mix contract not merged",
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
        "reason": "QW4-13/#946 PDL-chain parity contract not merged",
    },
    {
        "task_id": "QW4-45",
        "task": "ablation_ple",
        "name": "ple_hash_collision_redirect",
        "required_boundaries": ["ple_hash_rows", "ple_lookup", "ple_residual", "ple_conv_history"],
        "platform": "cuda",
        "status": "pending_contract",
        "reason": "QW4-11/#1014 PLE lookup/conv contract not merged",
    },
    {
        "task_id": "QW4-45",
        "task": "ablation_ple",
        "name": "ple_ngram_sequence_boundary",
        "required_boundaries": ["ple_hash_rows", "ple_lookup", "ple_residual", "ple_conv_history"],
        "platform": "cuda",
        "status": "pending_contract",
        "reason": "QW4-11/#1014 PLE lookup/conv contract not merged",
    },
    {
        "task_id": "QW4-45",
        "task": "ablation_ple",
        "name": "ple_storage_fp8_roundtrip",
        "required_boundaries": ["ple_hash_rows", "ple_lookup", "ple_residual", "ple_conv_history"],
        "platform": "cuda",
        "status": "pending_contract",
        "reason": "QW4-11/#1014 PLE lookup/conv contract not merged",
    },
    {
        "task_id": "QW4-45",
        "task": "ablation_ple",
        "name": "ple_preserved_placement_load",
        "required_boundaries": ["ple_hash_rows", "ple_lookup", "ple_residual", "ple_conv_history"],
        "platform": "cuda",
        "status": "pending_contract",
        "reason": "QW4-11/#1014 PLE lookup/conv contract not merged",
    },
    {
        "task_id": "QW4-45",
        "task": "ablation_ple",
        "name": "ple_conv_history_reset",
        "required_boundaries": ["ple_hash_rows", "ple_lookup", "ple_residual", "ple_conv_history"],
        "platform": "cuda",
        "status": "pending_contract",
        "reason": "QW4-11/#1014 PLE lookup/conv contract not merged",
    },
    {
        "task_id": "QW4-45",
        "task": "ablation_ple",
        "name": "ple_newest_conv_slot_cleared",
        "required_boundaries": ["ple_hash_rows", "ple_lookup", "ple_residual", "ple_conv_history"],
        "platform": "cuda",
        "status": "pending_contract",
        "reason": "QW4-11/#1014 PLE lookup/conv contract not merged",
    },
    {
        "task_id": "QW4-45",
        "task": "ablation_ple",
        "name": "ple_conv_prefix_resume_control",
        "required_boundaries": ["ple_hash_rows", "ple_lookup", "ple_residual", "ple_conv_history"],
        "platform": "cuda",
        "status": "pending_contract",
        "reason": "QW4-11/#1014 PLE lookup/conv contract not merged",
    },
    {
        "task_id": "QW4-45",
        "task": "ablation_ple",
        "name": "ple_packed_neighbor_control",
        "required_boundaries": ["ple_hash_rows", "ple_lookup", "ple_residual", "ple_conv_history"],
        "platform": "cuda",
        "status": "pending_contract",
        "reason": "QW4-11/#1014 PLE lookup/conv contract not merged",
    },
    {
        "task_id": "QW4-46",
        "task": "ablation_router_r3",
        "name": "router_rocm_aiter_online_tune",
        "required_boundaries": ["router_logits", "router_expert_ids", "moe_output"],
        "platform": "rocm",
        "status": "open",
        "reason": "AITER online-tuned selection is ROCm-only; MI35x track is open",
    },
    {
        "task_id": "QW4-46",
        "task": "ablation_router_r3",
        "name": "router_rocm_monokernel_mode",
        "required_boundaries": ["router_logits", "router_expert_ids", "moe_output"],
        "platform": "rocm",
        "status": "open",
        "reason": "Monokernel on/off is ROCm-only; MI35x track is open",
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
    assert subprobes == EXPECTED_SUBPROBES
    assert pending == EXPECTED_PENDING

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
    assert meta == EXPECTED_SUBPROBES[0]
    meta["required_boundaries"].append("mutated")
    assert ov.qwen4_probe_metadata("kv_fp4_disabled") == EXPECTED_SUBPROBES[0]
    for probe in EXPECTED_SUBPROBES:
        first = ov.qwen4_probe_metadata(probe["name"])
        assert first == probe
        first["description"] = "mutated"
        assert ov.qwen4_probe_metadata(probe["name"]) == probe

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
    descriptions = {item["name"]: item["description"] for item in EXPECTED_SUBPROBES}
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
