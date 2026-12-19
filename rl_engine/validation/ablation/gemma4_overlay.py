# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Gemma 4 replay diagnostics for RFC #415 on top of the PR #230 matrix."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import torch

from rl_engine.contracts.diagnostics.attention_matrix import (
    attention_debug_matrix,
    attention_debug_matrix_row,
)


@dataclass(frozen=True)
class _Probe:
    task: str
    row: str
    name: str

    def metadata(self) -> dict[str, str]:
        parent = attention_debug_matrix_row(self.row)
        return {
            "task": self.task,
            "row": self.row,
            "name": self.name,
            "expected": parent.expected,
        }


# Each name denotes one intervention or control, never a combination of settings.
_PROBES = (
    _Probe("ablation_hybrid_layer_type", "A4", "wrong_layer_geometry"),
    _Probe("ablation_hybrid_layer_type", "A3", "sliding_vs_full_attention"),
    _Probe("ablation_rope_family", "A1", "sliding_vs_proportional_rope"),
    _Probe("ablation_global_k_eq_v", "A2", "independent_global_v_projection"),
    _Probe("ablation_global_k_eq_v", "A7", "retied_global_kv_gradient"),
    _Probe("ablation_attention_window_mask", "A3", "sliding_window_boundary"),
    _Probe("ablation_attention_window_mask", "A3", "vision_bidirectional_mask"),
    _Probe("ablation_gelu_tanh", "A6", "gelu_tanh_gating"),
    _Probe("ablation_tied_weight", "A6", "untied_lm_head"),
    _Probe("ablation_tied_weight", "A7", "shared_gradient_order"),
    _Probe("ablation_logit_softcap", "A6", "softcap_disabled"),
    _Probe("ablation_logit_softcap", "A6", "softcap_bf16_arithmetic"),
    _Probe("ablation_logit_softcap", "A6", "softcap_after_logprob"),
    _Probe("ablation_logit_softcap", "C1", "softcap_batch_composition"),
    _Probe("ablation_hybrid_kv_cache", "A5", "sliding_vs_full_cache_layout"),
    _Probe("ablation_hybrid_kv_cache", "A7", "cache_block_plan"),
    _Probe("ablation_hybrid_kv_cache", "A7", "cache_merge_order"),
    _Probe("ablation_hybrid_kv_cache", "C2", "cache_prefill_decode_tail"),
    _Probe("ablation_distributed_ownership", "A4", "tp_head_ownership_change"),
    _Probe("ablation_distributed_ownership", "A4", "cp_sequence_ownership_change"),
    _Probe("ablation_distributed_ownership", "A4", "sp_token_ownership_change"),
    _Probe("ablation_distributed_ownership", "C0", "preserved_logical_partition"),
)


def gemma4_ablation_overlay() -> dict[str, Any]:
    """Return a fresh JSON manifest. Subprobes describe cases, not execution results."""
    matrix = attention_debug_matrix()
    matrix["gemma4"] = {
        "schema_version": "rlkernel.gemma4.ablation.v1",
        "scope": "diagnostic-only",
        "platforms": ["cuda", "rocm"],
        "subprobes": [probe.metadata() for probe in _PROBES],
    }
    return matrix


def _element_bits(value: torch.Tensor) -> torch.Tensor:
    # Equal-width views keep logical strides, even for scalars and strided singletons.
    integer = {1: torch.uint8, 2: torch.int16, 4: torch.int32, 8: torch.int64}
    return value.detach().resolve_neg().view(integer[value.element_size()])


@torch.no_grad()
def compare_gemma4_boundaries(
    probe: str,
    baseline: Mapping[str, torch.Tensor],
    candidate: Mapping[str, torch.Tensor],
) -> dict[str, Any]:
    """Compare aligned, active tensors in capture order against the phase-local A0.

    The caller owns replay identity and ownership checks. A4 labels describe known
    incompatible captures and cannot be scored. Other probes may show zero drift.
    """
    spec = next((item for item in _PROBES if item.name == probe), None)
    if spec is None:
        raise ValueError(f"unknown Gemma 4 probe {probe!r}")
    metadata = spec.metadata()
    if metadata["expected"] == "rejected":
        raise ValueError(f"{probe} is an A4 comparability gate, not a numerical comparison")
    if not baseline or list(baseline) != list(candidate):
        raise ValueError("expected identical, nonempty boundary coverage and order")

    counts = {}
    for name, left in baseline.items():
        right = candidate[name]
        if not isinstance(name, str) or not name.strip():
            raise ValueError("boundary names must be nonempty strings")
        if (
            not isinstance(left, torch.Tensor)
            or not isinstance(right, torch.Tensor)
            or left.shape != right.shape
            or left.dtype != right.dtype
            or left.device != right.device
            or left.is_meta
            or left.layout != torch.strided
            or right.layout != torch.strided
            or left.is_quantized
            or left.is_complex()
            or left.numel() == 0
        ):
            raise ValueError(f"incomparable tensor boundary {name!r}")
        if left.is_floating_point() and not bool(
            torch.isfinite(left).all() & torch.isfinite(right).all()
        ):
            raise ValueError(f"non-finite tensor boundary {name!r}")
        counts[name] = int((_element_bits(left) != _element_bits(right)).sum().item())

    first = next((name for name, count in counts.items() if count), None)
    return {
        "probe": metadata,
        "first_drift": first,
        "mismatches": counts,
        "control_passed": first is None if metadata["expected"] == "exact_zero" else None,
    }
