# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Qwen4 ablation taxonomy overlay on the PR #230 Attention replay matrix."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

import torch

from rl_engine.contracts.diagnostics.attention_axes import (
    ATTENTION_DEBUG_AXES,
    ATTENTION_INVARIANT_CONTROLS,
    attention_debug_probe_metadata,
)
from rl_engine.contracts.diagnostics.attention_matrix import (
    ATTENTION_DEBUG_MATRIX_SCHEMA_VERSION,
    attention_debug_matrix,
    attention_debug_matrix_row,
)
from rl_engine.contracts.operators.attention import AttentionContractError

QWEN4_OVERLAY_SCHEMA_VERSION = "rlkernel.qwen4.ablation.v1"
QWEN4_RESULT_SCHEMA_VERSION = "rlkernel.qwen4.ablation_result.v1"
QWEN4_WORK_ITEM = "QW4-40"
QWEN4_SCOPE = "diagnostic-only"
QWEN4_PLATFORMS = ("cuda",)
QWEN4_PLATFORM_STATUS = MappingProxyType(
    {
        "cuda": "pending_hardware_validation",
        "rocm": "open",
    }
)
_PLATFORM_STATUS_VALUES = frozenset({"pending_hardware_validation", "validated", "open"})
_ACCEPTED_BASE_SCHEMA_VERSIONS = frozenset({"rlkernel.attention.debug_matrix.v1"})
if set(QWEN4_PLATFORM_STATUS) != {"cuda", "rocm"} or not (
    set(QWEN4_PLATFORM_STATUS.values()) <= _PLATFORM_STATUS_VALUES
):
    raise RuntimeError("invalid Qwen4 platform_status map")
QWEN4_OPEN_ROCM_SCOPE = (
    "All ROCm cells for QW4-41..QW4-47 are open; pending_subprobes lists the two "
    "ROCm-only QW4-46 cells and CUDA pending_contract probes."
)
_CUDA_ONLY_PROBES = frozenset({"hc_fused_unfused_combine_norm"})

_REQUIRED_BASE_KEYS = (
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
_EXPECTED_BASE_ROWS = tuple(f"A{i}" for i in range(8)) + tuple(f"C{i}" for i in range(3))
_SUPPORTED_DTYPES = frozenset(
    {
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
    }
)
_BIT_VIEWS = {
    1: torch.uint8,
    2: torch.int16,
    4: torch.int32,
    8: torch.int64,
}


class Qwen4PendingProbeError(AttentionContractError):
    """Raised when a pending Qwen4 probe is requested."""


class Qwen4ComparabilityGateError(AttentionContractError):
    """Raised for a comparability gate (A4 or overlay-scoped); no drift number."""


@dataclass(frozen=True)
class _Probe:
    task_id: str
    task: str
    row: str | None
    name: str
    required_boundaries: tuple[str, ...]
    description: str
    expected_override: str | None = None

    def metadata(self) -> dict[str, Any]:
        if self.row is None:
            if self.expected_override not in {"diagnostic", "exact_zero", "rejected"}:
                raise RuntimeError(f"overlay probe {self.name!r} needs an explicit expectation")
            expected = self.expected_override
        else:
            parent = attention_debug_matrix_row(self.row)
            if self.expected_override is not None and self.expected_override != parent.expected:
                raise RuntimeError(
                    f"overlay probe {self.name!r} expected override disagrees with row {self.row}"
                )
            expected = parent.expected
        if expected == "rejected":
            if self.row not in {None, "A4"} or self.required_boundaries:
                raise AttentionContractError(
                    f"overlay probe {self.name!r} has invalid rejected expectation"
                )
        elif expected not in {"diagnostic", "exact_zero"}:
            raise AttentionContractError(
                f"overlay probe {self.name!r} has unsupported expectation {expected!r}"
            )
        elif not self.required_boundaries:
            raise AttentionContractError(
                f"overlay probe {self.name!r} needs required boundaries for {expected!r}"
            )
        return {
            "task_id": self.task_id,
            "task": self.task,
            "row": self.row,
            "name": self.name,
            "expected": expected,
            "required_boundaries": list(self.required_boundaries),
            "capture_platforms": ["cuda"] if self.name in _CUDA_ONLY_PROBES else ["cpu", "cuda"],
            "description": self.description,
        }


@dataclass(frozen=True)
class _PendingProbe:
    task_id: str
    task: str
    name: str
    required_boundaries: tuple[str, ...]
    platform: str
    status: str
    reason: str

    def metadata(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "task": self.task,
            "name": self.name,
            "required_boundaries": list(self.required_boundaries),
            "platform": self.platform,
            "status": self.status,
            "reason": self.reason,
        }


def _probe(
    task_id: str,
    task: str,
    row: str | None,
    name: str,
    boundaries: tuple[str, ...],
    description: str,
    expected: str | None = None,
) -> _Probe:
    return _Probe(task_id, task, row, name, boundaries, description, expected)


QW4_41 = "ablation_kv_fp4"
QW4_42 = "ablation_qsa_selection"
QW4_43 = "ablation_gdn_state"
QW4_44 = "ablation_hyper_connection"
QW4_45 = "ablation_ple"
QW4_46 = "ablation_router_r3"
QW4_47 = "ablation_rollout_correction"

_PROBES: tuple[_Probe, ...] = (
    # QW4-41 FP4 K/V ablation
    _probe(
        "QW4-41",
        QW4_41,
        "A6",
        "kv_fp4_disabled",
        ("kv_logical_k", "kv_logical_v"),
        "Baseline NVFP4 K/V vs candidate BF16 K/V",
    ),
    _probe(
        "QW4-41",
        QW4_41,
        "A6",
        "kv_fp4_k_only",
        ("kv_logical_k", "kv_logical_v"),
        "Baseline NVFP4 K/V vs candidate NVFP4 K + BF16 V",
    ),
    _probe(
        "QW4-41",
        QW4_41,
        "A6",
        "kv_fp4_v_only",
        ("kv_logical_k", "kv_logical_v"),
        "Baseline NVFP4 K/V vs candidate BF16 K + NVFP4 V",
    ),
    _probe(
        "QW4-41",
        QW4_41,
        "A6",
        "kv_fp8_kv",
        ("kv_logical_k", "kv_logical_v"),
        "Baseline NVFP4 K/V vs candidate E4M3 FP8 K/V (comparison-only)",
    ),
    _probe(
        "QW4-41",
        QW4_41,
        "A6",
        "kv_scale_clamp_min_changed",
        ("kv_scales_k", "kv_scales_v"),
        "Baseline E4M3 scale clamp minimum 2^-9 vs candidate minimum 2^-8; maximum 448 unchanged",
    ),
    _probe(
        "QW4-41",
        QW4_41,
        "A6",
        "kv_scale_clamp_max_changed",
        ("kv_scales_k", "kv_scales_v"),
        "Baseline E4M3 scale clamp maximum 448 vs candidate maximum 224; minimum 2^-9 unchanged",
    ),
    _probe(
        "QW4-41",
        QW4_41,
        "A6",
        "kv_scale_rounding_changed",
        ("kv_scales_k", "kv_scales_v"),
        "Baseline clamp(amax * fp32(1/6)) E4M3 scale vs candidate amax / 6 E4M3 rounding",
    ),
    _probe(
        "QW4-41",
        QW4_41,
        "A6",
        "kv_e2m1_code_rounding_changed",
        ("kv_codes_k", "kv_codes_v"),
        "Baseline scaled-midpoint RNE E2M1 codes vs candidate truncation toward zero",
    ),
    _probe(
        "QW4-41",
        QW4_41,
        "A6",
        "kv_group_boundary_16",
        ("kv_logical_k", "kv_logical_v"),
        "Baseline 16-element groups from element 0 vs candidate groups shifted by one element",
    ),
    _probe(
        "QW4-41",
        QW4_41,
        "A6",
        "kv_partial_qsa_block",
        ("kv_logical_k", "kv_logical_v", "selected_tokens"),
        "Baseline NVFP4 for all visible K/V vs candidate BF16 for current "
        "partial-block K/V only; selected tokens unchanged",
    ),
    _probe(
        "QW4-41",
        QW4_41,
        "C1",
        "kv_fp4_batch_composition_control",
        ("kv_logical_k", "kv_logical_v", "kv_fp4_raw_k", "kv_fp4_raw_v"),
        "Same NVFP4 row evaluated alone vs in packed batch; dequantized values "
        "and raw bytes exact zero",
    ),
    # QW4-42 QSA selection ablation
    _probe(
        "QW4-42",
        QW4_42,
        None,
        "qsa_indexer_tie_break_changed",
        ("selected_block_ids",),
        "Baseline ties break toward larger block ID vs candidate smaller block ID",
        "diagnostic",
    ),
    _probe(
        "QW4-42",
        QW4_42,
        None,
        "qsa_selection_budget_changed",
        ("selected_block_ids",),
        "Baseline 512-block budget vs candidate 511-block budget -1 padded to 512",
        "diagnostic",
    ),
    _probe(
        "QW4-42",
        QW4_42,
        "A3",
        "qsa_partial_block_omitted",
        ("selected_tokens",),
        "Baseline includes current partial block vs candidate omits it",
    ),
    _probe(
        "QW4-42",
        QW4_42,
        "C1",
        "qsa_selection_batch_composition_control",
        ("selected_block_ids",),
        "Selected block IDs for a row match alone vs packed batch; exact zero",
    ),
    # QW4-43 GDN state ablation
    _probe(
        "QW4-43",
        QW4_43,
        "A6",
        "gdn_state_dtype_bf16",
        ("gdn_output", "gdn_conv_state", "gdn_recurrent_state"),
        "Baseline FP32 recurrent state vs candidate BF16 recurrent state, with BF16 "
        "convolution history held fixed, captured at common lossless float32",
    ),
    _probe(
        "QW4-43",
        QW4_43,
        None,
        "gdn_conv_state_reset",
        ("gdn_output", "gdn_conv_state", "gdn_recurrent_state"),
        "Baseline preserved conv history vs candidate reset conv bank at boundary",
        "diagnostic",
    ),
    _probe(
        "QW4-43",
        QW4_43,
        None,
        "gdn_recurrent_state_reset",
        ("gdn_output", "gdn_conv_state", "gdn_recurrent_state"),
        "Baseline preserved recurrent bank vs candidate reset at handoff",
        "diagnostic",
    ),
    _probe(
        "QW4-43",
        QW4_43,
        "C1",
        "gdn_packed_batch_control",
        ("gdn_output", "gdn_conv_state", "gdn_recurrent_state"),
        "Packed row compared alone vs in packed batch including both banks; exact zero",
    ),
    _probe(
        "QW4-43",
        QW4_43,
        "C2",
        "gdn_prefill_decode_tail_control",
        ("gdn_output", "gdn_conv_state", "gdn_recurrent_state"),
        "Prefill tail vs decode tail at same state including both banks; exact zero",
    ),
    # QW4-44 hyper-connection ablation (QW4-13-specific probes pending contract)
    _probe(
        "QW4-44",
        QW4_44,
        None,
        "hc_fused_unfused_combine_norm",
        (
            "hc_residual",
            "hc_normalized",
            "hc_grad_residual",
            "hc_grad_pending",
            "hc_grad_alpha",
            "hc_grad_weight",
        ),
        "Baseline unfused vs candidate fused combine+norm forward and local gradients byte parity",
        "exact_zero",
    ),
    _probe(
        "QW4-44",
        QW4_44,
        "C1",
        "hc_batch_composition_control",
        (
            "hc_residual",
            "hc_normalized",
            "hc_grad_residual",
            "hc_grad_pending",
            "hc_grad_alpha",
            "hc_grad_weight_rows",
        ),
        "HC residual, normalized, and local gradients row match alone vs packed "
        "batch; hc_grad_weight_rows captures target-token FP32 pre-reduction "
        "weight-gradient rows; exactly zero",
    ),
    # QW4-45 PLE ablation (QW4-11 lookup/conv probes pending contract)
    _probe(
        "QW4-45",
        QW4_45,
        None,
        "ple_placement_owner_mismatch",
        (),
        "Logical PLE shard/owner mapping differs (comparability gate)",
        "rejected",
    ),
)

_PENDING: tuple[_PendingProbe, ...] = (
    _PendingProbe(
        "QW4-42",
        QW4_42,
        "qsa_selection_replay_disabled",
        ("selected_block_ids",),
        "cuda",
        "pending_contract",
        "QW4-23 selection replay/export follow-up not merged",
    ),
    _PendingProbe(
        "QW4-42",
        QW4_42,
        "qsa_indexer_dtype_fp8",
        ("indexer_scores", "selected_block_ids"),
        "cuda",
        "pending_contract",
        "QW4-22 indexer score contract not merged",
    ),
    _PendingProbe(
        "QW4-43",
        QW4_43,
        "gdn_chunk_size_changed",
        ("gdn_output", "gdn_conv_state", "gdn_recurrent_state"),
        "cuda",
        "pending_contract",
        "QW4-14/QW4-17 #1023 recurrent ops not merged",
    ),
    _PendingProbe(
        "QW4-41",
        QW4_41,
        "kv_cache_page_boundary",
        ("paged_kv_rows_k", "paged_kv_rows_v"),
        "cuda",
        "pending_contract",
        "QW4-25 paged NVFP4 cache contract not merged",
    ),
    _PendingProbe(
        "QW4-46",
        QW4_46,
        "router_r3_replay_disabled",
        ("router_logits", "router_expert_ids", "moe_output"),
        "cuda",
        "pending_contract",
        "QW4-26/QW4-27 router/R3 contract not merged",
    ),
    _PendingProbe(
        "QW4-46",
        QW4_46,
        "router_dtype_bf16",
        ("router_logits", "router_expert_ids", "moe_output"),
        "cuda",
        "pending_contract",
        "QW4-26/QW4-27 router/R3 contract not merged",
    ),
    _PendingProbe(
        "QW4-46",
        QW4_46,
        "router_tie_break_changed",
        ("router_logits", "router_expert_ids", "moe_output"),
        "cuda",
        "pending_contract",
        "QW4-26/QW4-27 router/R3 contract not merged",
    ),
    _PendingProbe(
        "QW4-46",
        QW4_46,
        "router_shared_expert_gate_disabled",
        ("router_logits", "router_expert_ids", "moe_output"),
        "cuda",
        "pending_contract",
        "QW4-26/QW4-27 router/R3 contract not merged",
    ),
    _PendingProbe(
        "QW4-46",
        QW4_46,
        "router_packed_token_identity_control",
        ("router_logits", "router_expert_ids", "moe_output"),
        "cuda",
        "pending_contract",
        "QW4-26/QW4-27 router/R3 contract not merged",
    ),
    _PendingProbe(
        "QW4-47",
        QW4_47,
        "rollout_token_importance_raw_parity_control",
        ("selected_token_logprobs",),
        "cuda",
        "pending_contract",
        "QW4-47 rollout correction contract not merged",
    ),
    _PendingProbe(
        "QW4-47",
        QW4_47,
        "rollout_score_centering_raw_parity_control",
        ("selected_token_logprobs",),
        "cuda",
        "pending_contract",
        "QW4-47 rollout correction contract not merged",
    ),
    _PendingProbe(
        "QW4-47",
        QW4_47,
        "rollout_mxfp8_experts",
        ("expert_output", "selected_token_logprobs"),
        "cuda",
        "pending_contract",
        "QW4-47 rollout correction contract not merged",
    ),
    _PendingProbe(
        "QW4-44",
        QW4_44,
        "hc_stream_order_reversed",
        ("hc_mixed",),
        "cuda",
        "pending_contract",
        "QW4-13/#946 HC low-rank mix contract not merged",
    ),
    _PendingProbe(
        "QW4-44",
        QW4_44,
        "hc_down_cast_omitted",
        ("hc_down",),
        "cuda",
        "pending_contract",
        "QW4-13/#946 HC low-rank mix contract not merged",
    ),
    _PendingProbe(
        "QW4-44",
        QW4_44,
        "hc_silu_cast_omitted",
        ("hc_silu",),
        "cuda",
        "pending_contract",
        "QW4-13/#946 HC low-rank mix contract not merged",
    ),
    _PendingProbe(
        "QW4-44",
        QW4_44,
        "hc_up_cast_omitted",
        ("hc_up",),
        "cuda",
        "pending_contract",
        "QW4-13/#946 HC low-rank mix contract not merged",
    ),
    _PendingProbe(
        "QW4-44",
        QW4_44,
        "hc_writeback_product_rounded_early",
        ("hc_residual",),
        "cuda",
        "pending_contract",
        "QW4-13/#946 HC low-rank mix contract not merged",
    ),
    _PendingProbe(
        "QW4-44",
        QW4_44,
        "hc_pdl_disabled",
        (
            "hc_residual",
            "hc_normalized",
            "hc_grad_residual",
            "hc_grad_pending",
            "hc_grad_alpha",
            "hc_grad_weight",
        ),
        "cuda",
        "pending_contract",
        "QW4-13/#946 PDL-chain parity contract not merged",
    ),
    _PendingProbe(
        "QW4-45",
        QW4_45,
        "ple_hash_collision_redirect",
        ("ple_hash_rows", "ple_lookup", "ple_residual", "ple_conv_history"),
        "cuda",
        "pending_contract",
        "QW4-11/#1014 PLE lookup/conv contract not merged",
    ),
    _PendingProbe(
        "QW4-45",
        QW4_45,
        "ple_ngram_sequence_boundary",
        ("ple_hash_rows", "ple_lookup", "ple_residual", "ple_conv_history"),
        "cuda",
        "pending_contract",
        "QW4-11/#1014 PLE lookup/conv contract not merged",
    ),
    _PendingProbe(
        "QW4-45",
        QW4_45,
        "ple_storage_fp8_roundtrip",
        ("ple_hash_rows", "ple_lookup", "ple_residual", "ple_conv_history"),
        "cuda",
        "pending_contract",
        "QW4-11/#1014 PLE lookup/conv contract not merged",
    ),
    _PendingProbe(
        "QW4-45",
        QW4_45,
        "ple_preserved_placement_load",
        ("ple_hash_rows", "ple_lookup", "ple_residual", "ple_conv_history"),
        "cuda",
        "pending_contract",
        "QW4-11/#1014 PLE lookup/conv contract not merged",
    ),
    _PendingProbe(
        "QW4-45",
        QW4_45,
        "ple_conv_history_reset",
        ("ple_hash_rows", "ple_lookup", "ple_residual", "ple_conv_history"),
        "cuda",
        "pending_contract",
        "QW4-11/#1014 PLE lookup/conv contract not merged",
    ),
    _PendingProbe(
        "QW4-45",
        QW4_45,
        "ple_newest_conv_slot_cleared",
        ("ple_hash_rows", "ple_lookup", "ple_residual", "ple_conv_history"),
        "cuda",
        "pending_contract",
        "QW4-11/#1014 PLE lookup/conv contract not merged",
    ),
    _PendingProbe(
        "QW4-45",
        QW4_45,
        "ple_conv_prefix_resume_control",
        ("ple_hash_rows", "ple_lookup", "ple_residual", "ple_conv_history"),
        "cuda",
        "pending_contract",
        "QW4-11/#1014 PLE lookup/conv contract not merged",
    ),
    _PendingProbe(
        "QW4-45",
        QW4_45,
        "ple_packed_neighbor_control",
        ("ple_hash_rows", "ple_lookup", "ple_residual", "ple_conv_history"),
        "cuda",
        "pending_contract",
        "QW4-11/#1014 PLE lookup/conv contract not merged",
    ),
    _PendingProbe(
        "QW4-46",
        QW4_46,
        "router_rocm_aiter_online_tune",
        ("router_logits", "router_expert_ids", "moe_output"),
        "rocm",
        "open",
        "AITER online-tuned selection is ROCm-only; MI35x track is open",
    ),
    _PendingProbe(
        "QW4-46",
        QW4_46,
        "router_rocm_monokernel_mode",
        ("router_logits", "router_expert_ids", "moe_output"),
        "rocm",
        "open",
        "Monokernel on/off is ROCm-only; MI35x track is open",
    ),
)


def _validate_probe_specs() -> None:
    base_names = {probe for axis in ATTENTION_DEBUG_AXES for probe in axis.subprobes}
    base_names.update(ATTENTION_INVARIANT_CONTROLS)
    names: set[str] = set()
    for spec in _PROBES:
        if spec.name in names or spec.name in base_names:
            raise RuntimeError(f"duplicate or reserved Qwen4 overlay probe {spec.name!r}")
        names.add(spec.name)
        if spec.row == "A0":
            raise RuntimeError("overlay probes cannot attach to baseline row A0")
        spec.metadata()
    for pending in _PENDING:
        if pending.name in names or pending.name in base_names:
            raise RuntimeError(f"duplicate or reserved pending Qwen4 probe {pending.name!r}")
        names.add(pending.name)
        if (pending.platform, pending.status) not in {
            ("rocm", "open"),
            ("cuda", "pending_contract"),
        }:
            raise RuntimeError("pending probe must be rocm/open or cuda/pending_contract")
        if not pending.required_boundaries:
            raise RuntimeError(f"pending probe {pending.name!r} needs required boundaries")


_validate_probe_specs()


def _validate_base_manifest(matrix: Any) -> None:
    if not isinstance(matrix, dict):
        raise AttentionContractError("base Attention manifest must be a dict")
    if "qwen4" in matrix:
        raise AttentionContractError("base Attention manifest already contains a qwen4 key")
    missing = [key for key in _REQUIRED_BASE_KEYS if key not in matrix]
    if missing:
        raise AttentionContractError(
            "base Attention manifest is missing required fields: " + ", ".join(missing)
        )
    if (
        matrix["schema_version"] != ATTENTION_DEBUG_MATRIX_SCHEMA_VERSION
        or matrix["schema_version"] not in _ACCEPTED_BASE_SCHEMA_VERSIONS
    ):
        raise AttentionContractError("base Attention manifest schema_version is not supported")
    if matrix["method"] != "fixed_replay_one_at_a_time":
        raise AttentionContractError("base Attention manifest must be one-at-a-time")
    if matrix["baseline_row"] != "A0":
        raise AttentionContractError("base Attention manifest must use baseline row A0")
    if matrix["cartesian_product"] is not False:
        raise AttentionContractError("base Attention manifest must not be a Cartesian product")
    for key in ("replay_identity", "row_baseline"):
        if not isinstance(matrix[key], str) or not matrix[key].strip():
            raise AttentionContractError(f"base Attention manifest {key} must be a nonempty string")
    for key in ("metrics", "topology_gate"):
        value = matrix[key]
        if (
            not isinstance(value, list)
            or not value
            or any(not isinstance(item, str) or not item.strip() for item in value)
        ):
            raise AttentionContractError(
                f"base Attention manifest {key} must be a nonempty list of strings"
            )
    rows = matrix["rows"]
    if not isinstance(rows, list):
        raise AttentionContractError("base Attention manifest rows must be a list")
    row_ids = []
    for row in rows:
        if not isinstance(row, dict):
            raise AttentionContractError("base Attention manifest row must be a dict")
        row_ids.append(row.get("id"))
    if row_ids != list(_EXPECTED_BASE_ROWS):
        raise AttentionContractError("expected exact ordered A0-A7/C0-C2 base rows")
    for row in rows:
        authoritative = attention_debug_matrix_row(row["id"]).to_dict()
        if row != authoritative:
            raise AttentionContractError(
                f"base Attention row {row['id']!r} disagrees with attention_debug_matrix_row"
            )


def _validated_base_manifest() -> dict[str, Any]:
    matrix = attention_debug_matrix()
    _validate_base_manifest(matrix)
    return matrix


def qwen4_ablation_overlay() -> dict[str, Any]:
    """Return a fresh additive manifest. Subprobes describe cases, not results."""
    matrix = _validated_base_manifest()
    return {
        **matrix,
        "qwen4": {
            "schema_version": QWEN4_OVERLAY_SCHEMA_VERSION,
            "work_item": QWEN4_WORK_ITEM,
            "scope": QWEN4_SCOPE,
            "platforms": list(QWEN4_PLATFORMS),
            "platform_status": dict(QWEN4_PLATFORM_STATUS),
            "open_rocm_scope": QWEN4_OPEN_ROCM_SCOPE,
            "base_schema_version": matrix["schema_version"],
            "subprobes": [spec.metadata() for spec in _PROBES],
            "pending_subprobes": [pending.metadata() for pending in _PENDING],
        },
    }


def _resolve_probe_metadata(probe: str) -> dict[str, Any]:
    if not isinstance(probe, str) or not probe.strip():
        raise AttentionContractError("Qwen4 probe name must be a non-empty string")
    normalized = probe.strip()
    for spec in _PROBES:
        if spec.name == normalized:
            return spec.metadata()
    for pending in _PENDING:
        if pending.name == normalized:
            raise Qwen4PendingProbeError(
                f"Qwen4 probe {normalized!r} is pending on {pending.platform} "
                f"(status {pending.status})"
            )
    raise AttentionContractError(f"unknown Qwen4 ablation probe {probe!r}")


def qwen4_probe_metadata(probe: str) -> dict[str, Any]:
    """Resolve one active overlay probe to fresh metadata."""
    _validated_base_manifest()
    return _resolve_probe_metadata(probe)


def _device_platform(device_type: str, hip_version: str | None) -> str:
    if not isinstance(device_type, str) or not device_type:
        raise ValueError("tensor device type must be a non-empty string")
    if device_type == "cpu":
        return "cpu"
    if device_type == "cuda":
        return "rocm" if hip_version is not None else "cuda"
    return device_type


def _resolve_capture_platform(device_types: Iterable[str], hip_version: str | None) -> str:
    types = tuple(device_types)
    if not types:
        raise ValueError("expected at least one tensor device")
    labels = {_device_platform(device_type, hip_version) for device_type in types}
    if labels == {"cpu"}:
        return "cpu"
    if labels == {"cuda"}:
        return "cuda"
    if "rocm" in labels:
        raise ValueError("ROCm captures are out of scope for this CUDA-track overlay")
    raise ValueError(f"unsupported or mixed capture platforms: {sorted(labels)}")


def _boundary_names(mapping: Mapping[str, Any], label: str) -> list[str]:
    names: list[str] = []
    seen: set[str] = set()
    for name in mapping:
        if not isinstance(name, str) or not name or name != name.strip():
            raise ValueError(f"{label} boundary names must be stripped nonempty strings")
        if name in seen:
            raise ValueError(f"{label} boundary names must be unique")
        seen.add(name)
        names.append(name)
    return names


def _validate_tensor(name: str, tensor: Any) -> tuple[int, ...]:
    if not isinstance(tensor, torch.Tensor):
        raise ValueError(f"boundary {name!r} must be a torch.Tensor")
    if bool(getattr(tensor, "is_nested", False)):
        raise ValueError(f"incomparable tensor boundary {name!r}: nested tensor")
    try:
        if tensor.layout != torch.strided:
            raise ValueError(f"incomparable tensor boundary {name!r}: non-strided layout")
        if tensor.is_meta:
            raise ValueError(f"incomparable tensor boundary {name!r}: meta tensor")
        if tensor.is_quantized:
            raise ValueError(f"incomparable tensor boundary {name!r}: quantized tensor")
        if tensor.is_complex():
            raise ValueError(f"incomparable tensor boundary {name!r}: complex tensor")
        if tensor.dtype not in _SUPPORTED_DTYPES:
            raise ValueError(
                f"incomparable tensor boundary {name!r}: unsupported dtype {tensor.dtype}"
            )
        if tensor.element_size() not in _BIT_VIEWS:
            raise ValueError(f"incomparable tensor boundary {name!r}: unsupported element size")
        return tuple(tensor.shape)
    except (RuntimeError, TypeError, NotImplementedError) as exc:
        raise ValueError(f"incomparable tensor boundary {name!r}") from exc


def _element_bits(tensor: torch.Tensor) -> torch.Tensor:
    try:
        return tensor.detach().resolve_neg().view(_BIT_VIEWS[tensor.element_size()])
    except (RuntimeError, TypeError, NotImplementedError) as exc:
        raise ValueError("could not view tensor bits") from exc


def _storage_interval(tensor: torch.Tensor) -> tuple[torch.device, int, int]:
    try:
        storage = tensor.untyped_storage()
        start = int(storage.data_ptr())
        nbytes = int(storage.nbytes())
    except (RuntimeError, TypeError, NotImplementedError) as exc:
        raise ValueError("could not inspect tensor storage") from exc
    if nbytes <= 0:
        raise ValueError("could not determine tensor storage extent")
    return tensor.device, start, start + nbytes


@torch.no_grad()
def compare_qwen4_boundaries(
    probe: str,
    baseline: Mapping[str, torch.Tensor],
    candidate: Mapping[str, torch.Tensor],
) -> dict[str, Any]:
    """Compare aligned, active tensors in capture order against a phase-local A0."""
    metadata = qwen4_probe_metadata(probe)
    if metadata["expected"] == "rejected":
        raise Qwen4ComparabilityGateError(
            f"{metadata['name']} is a comparability gate, not a numerical comparison"
        )
    if not isinstance(baseline, Mapping) or not isinstance(candidate, Mapping):
        raise ValueError("baseline and candidate must be mappings from boundary names to tensors")
    if baseline is candidate:
        raise ValueError("baseline and candidate must be independent captures")
    left_names = _boundary_names(baseline, "baseline")
    right_names = _boundary_names(candidate, "candidate")
    if not left_names:
        raise ValueError("expected nonempty boundary coverage")
    if set(left_names) != set(right_names):
        raise ValueError("expected identical boundary coverage")
    if left_names != right_names:
        raise ValueError("boundary order must match capture order")
    missing = [name for name in metadata["required_boundaries"] if name not in left_names]
    if missing:
        raise ValueError("missing required boundaries: " + ", ".join(missing))

    meta_pairs = []
    device_types = []
    for name in left_names:
        left = baseline[name]
        right = candidate[name]
        if not isinstance(left, torch.Tensor) or not isinstance(right, torch.Tensor):
            raise ValueError(f"boundary {name!r} must be a torch.Tensor on both arms")
        left_shape = _validate_tensor(name, left)
        right_shape = _validate_tensor(name, right)
        if left_shape != right_shape or left.dtype != right.dtype or left.device != right.device:
            raise ValueError(f"incomparable tensor boundary {name!r}")
        meta_pairs.append((name, left, right))
        device_types.append(left.device.type)

    platform = _resolve_capture_platform(device_types, torch.version.hip)
    if platform not in metadata["capture_platforms"]:
        raise ValueError(
            f"{metadata['name']} requires capture platform(s) {metadata['capture_platforms']}, "
            f"got {platform!r}"
        )

    required_names = set(metadata["required_boundaries"])
    empty_required = [
        name
        for name, left, right in meta_pairs
        if name in required_names and (left.numel() == 0 or right.numel() == 0)
    ]
    if empty_required:
        raise ValueError(
            f"{metadata['name']} has empty required boundaries: " + ", ".join(empty_required)
        )

    validated = []
    for name, left, right in meta_pairs:
        if left.is_floating_point():
            try:
                finite = bool(torch.isfinite(left).all() and torch.isfinite(right).all())
            except (RuntimeError, TypeError, NotImplementedError) as exc:
                raise ValueError(f"could not check finiteness for boundary {name!r}") from exc
            if not finite:
                raise ValueError(f"non-finite tensor boundary {name!r}")
        left_bits = _element_bits(left)
        right_bits = _element_bits(right)
        validated.append((name, left, right, left_bits, right_bits))

    left_spans: list[tuple[torch.device, int, int, str]] = []
    right_spans: list[tuple[torch.device, int, int, str]] = []
    for name, left, right, _, _ in validated:
        if left.numel() > 0:
            left_spans.append((*_storage_interval(left), name))
        if right.numel() > 0:
            right_spans.append((*_storage_interval(right), name))
    for left_device, left_start, left_end, left_name in left_spans:
        for right_device, right_start, right_end, right_name in right_spans:
            if left_device == right_device and max(left_start, right_start) < min(
                left_end, right_end
            ):
                raise ValueError(
                    f"baseline boundary {left_name!r} and candidate boundary {right_name!r} "
                    "share underlying storage"
                )

    counts: dict[str, int] = {}
    compared: dict[str, int] = {}
    provenance: dict[str, dict[str, Any]] = {}
    for name, left, _, left_bits, right_bits in validated:
        counts[name] = int((left_bits != right_bits).sum().item())
        compared[name] = int(left.numel())
        provenance[name] = {
            "device": str(left.device),
            "dtype": str(left.dtype).removeprefix("torch."),
            "shape": list(left.shape),
        }
    total = sum(compared.values())
    first = next((name for name, count in counts.items() if count), None)
    return {
        "schema_version": QWEN4_RESULT_SCHEMA_VERSION,
        "scope": QWEN4_SCOPE,
        "probe": metadata,
        "platform": platform,
        "boundaries": list(left_names),
        "required_boundaries": list(metadata["required_boundaries"]),
        "compared_elements": compared,
        "total_compared_elements": total,
        "first_drift": first,
        "mismatches": counts,
        "control_passed": (first is None) if metadata["expected"] == "exact_zero" else None,
        "capture_provenance": provenance,
    }


def qwen4_probe_classification(probe: str) -> dict[str, Any]:
    """Classify an active probe for report aggregation through the live base row."""
    _validated_base_manifest()
    meta = _resolve_probe_metadata(probe)
    row = meta["row"]
    if row is None:
        categories = {
            "diagnostic": "overlay_diagnostic",
            "exact_zero": "overlay_invariant_control",
            "rejected": "overlay_comparability_gate",
        }
        category = categories[meta["expected"]]
        axis = None
        label = None
    else:
        parent = attention_debug_matrix_row(row)
        category = parent.category
        axis = parent.root_cause_axis
        label = None
        if parent.probe is not None:
            label = attention_debug_probe_metadata(parent.probe)["root_cause_label"]
    return {
        "name": meta["name"],
        "task_id": meta["task_id"],
        "category": category,
        "root_cause_axis": axis,
        "root_cause_label": label,
        "expected": meta["expected"],
    }


__all__ = [
    "QWEN4_OPEN_ROCM_SCOPE",
    "QWEN4_OVERLAY_SCHEMA_VERSION",
    "QWEN4_PLATFORMS",
    "QWEN4_PLATFORM_STATUS",
    "QWEN4_RESULT_SCHEMA_VERSION",
    "QWEN4_SCOPE",
    "QWEN4_WORK_ITEM",
    "Qwen4ComparabilityGateError",
    "Qwen4PendingProbeError",
    "compare_qwen4_boundaries",
    "qwen4_ablation_overlay",
    "qwen4_probe_classification",
    "qwen4_probe_metadata",
]
