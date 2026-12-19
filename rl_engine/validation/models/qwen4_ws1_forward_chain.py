# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""QW4-29 forward diagnostics for ordered QW4-02 text traces."""

from __future__ import annotations

from dataclasses import dataclass, fields
from itertools import zip_longest

import torch

from rl_engine.models.qwen4.spec import LAYER_TYPES, OFFICIAL_FINGERPRINT

# Compare state at the observation that produced it, even if the current
# activation still agrees. An absent optional observation is not a zero.
_STATE = (
    "gdn_state_hash",
    "qsa_selected_block_hash",
    "kv_fp4_scale_hash",
    "ple_conv_state_hash",
    "route_replay_hash",
)
_IMPLEMENTATION = ("kernel_id", "schedule_id", "split_policy")
_BOUNDARIES = {
    "token_embedding",
    "ple_conv",
    "hc_combine",
    "gdn_out_proj",
    "qsa_out_proj",
    "moe_combine",
    "lm_head",
}


@dataclass(frozen=True)
class ForwardDifference:
    """Index in visit order and QW4-02 key. Header differences have neither."""

    category: str
    field: str
    expected: object
    actual: object
    index: int | None = None
    key: tuple | None = None


def _trace_id(layer_index, layer_type):
    # QW4-02 a82b5b21 uses the config ID for PLE alone. The checkpoint's
    # layers.1.ple executes before the second layer's attention HC.
    if layer_type == "ple":
        if layer_index + 1 not in OFFICIAL_FINGERPRINT["ple_layer_ids"]:
            raise ValueError(f"unexpected PLE at backbone index {layer_index}")
        return layer_index + 1
    return layer_index


def record_activation(api, tensor: torch.Tensor, *, layer_index: int, layer_type: str, **metadata):
    """Snapshot a completed activation before the provider reuses its buffer.

    Pass the QW4-02 qwen4_trace module as api while #1002 is staged separately.
    Indices are zero-based. Metadata must come from the active provider, including
    any applicable state digests. The QW4-02 constructor checks the record schema.
    """
    if type(layer_index) is not int or not 0 <= layer_index < len(LAYER_TYPES):
        raise ValueError(f"invalid layer index {layer_index!r}")
    if not tensor.numel() or not torch.isfinite(tensor).all():
        raise ValueError(f"empty or non-finite activation at {layer_type} index {layer_index}")
    return api.OperatorTraceRecord(
        layer_id=_trace_id(layer_index, layer_type),
        layer_type=layer_type,
        tensor_hash=api.hash_tensor(tensor),
        **metadata,
    )


def forward_boundaries(depth: int) -> tuple[tuple[int, str, str], ...]:
    """Minimum combined outputs of one text pass, in QW4-02 coordinates."""
    if type(depth) is not int or depth not in (4, len(LAYER_TYPES)):
        raise ValueError("expected the 4-layer fixture or the 40-layer text backbone")
    sites = [(0, "embedding", "token_embedding")]
    for i, layer_type in enumerate(LAYER_TYPES[:depth]):
        if i + 1 in OFFICIAL_FINGERPRINT["ple_layer_ids"]:
            sites.append((_trace_id(i, "ple"), "ple", "ple_conv"))
        kind = {"linear_attention": "gdn", "full_attention": "qsa"}[layer_type]
        for stage in ("hc_combine", f"{kind}_out_proj", "hc_combine", "moe_combine"):
            sites.append((i, kind, stage))
    sites.append((depth - 1, "output", "lm_head"))
    return tuple(sites)


def _coverage(records, boundaries, side):
    # Additional fine-grained QW4-02 records are compared too. Per-stream
    # observations cannot stand in for the combined activation.
    group = boundaries[0][:2]
    position = 0
    for index, row in enumerate(records):
        site = row.key[:3]
        expected = boundaries[position] if position < len(boundaries) else None
        combined = row.hc_stream is None and row.tensor_role == "output"
        if combined and row.sublayer in _BOUNDARIES:
            if site != expected:
                return ForwardDifference(
                    "interface", f"{side}.boundary", expected, site, index, row.key
                )
            position += 1
        elif site[:2] != group and (expected is None or site[:2] != expected[:2]):
            return ForwardDifference("interface", f"{side}.layer", expected, site, index, row.key)
        group = site[:2]
    if position < len(boundaries):
        return ForwardDifference(
            "interface", f"{side}.boundary", boundaries[position], None, len(records)
        )


def _check_backend(record, fallback, location):
    if fallback or record.requested_backend != record.actual_backend:
        raise ValueError(f"{location}: fallback or substituted backend")


def compare_forward_chains(reference, candidate, *, depth: int) -> ForwardDifference | None:
    """Locate the first differing observation in two validated QW4-02 OperatorTraces.

    The caller supplies identical teacher-forced inputs and the requested depth.
    Check coverage independently so two truncated runs cannot pass together.
    Keep implementation changes visible without hiding a later numerical mismatch.
    This diagnoses a single text forward pass, not release or logprob acceptance.
    """
    boundaries = forward_boundaries(depth)
    gap = None
    for side, trace in (("reference", reference), ("candidate", candidate)):
        _check_backend(trace.header, trace.header.fallback_state, side)
        for index, row in enumerate(trace.records):
            _check_backend(row, row.fallback_used, f"{side}.records[{index}]")
        failure = _coverage(trace.records, boundaries, side)
        if failure is not None and (gap is None or failure.index < gap.index):
            gap = failure

    implementation = None
    for field in fields(reference.header):
        name = field.name
        a, b = getattr(reference.header, name), getattr(candidate.header, name)
        if a != b:
            difference = ForwardDifference("provenance", name, a, b)
            if name not in ("kernel_schedule_id", "split_policy"):
                return difference
            implementation = implementation or difference

    for i, (left, right) in enumerate(zip_longest(reference.records, candidate.records)):
        if gap is not None and i >= gap.index:
            return gap
        key = left.key if left is not None else None
        other = right.key if right is not None else None
        if key != other:
            return ForwardDifference("interface", "key", key, other, i, key or other)

        for name in ("weight_hash", "accumulation_dtype", "actual_backend"):
            a, b = getattr(left, name), getattr(right, name)
            if a != b:
                return ForwardDifference("provenance", name, a, b, i, key)
        for name in _STATE:
            a, b = getattr(left, name), getattr(right, name)
            if a != b:
                category = "interface" if a is None or b is None else "state"
                return ForwardDifference(category, name, a, b, i, key)
        if left.tensor_hash != right.tensor_hash:
            category = "input" if left.tensor_role == "input_ids" else "tensor"
            return ForwardDifference(
                category, "tensor_hash", left.tensor_hash, right.tensor_hash, i, key
            )
        if implementation is None:
            for name in _IMPLEMENTATION:
                a, b = getattr(left, name), getattr(right, name)
                if a != b:
                    implementation = ForwardDifference("provenance", name, a, b, i, key)
                    break
    return gap or implementation
