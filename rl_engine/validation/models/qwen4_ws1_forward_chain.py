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
# These fields describe how a run executed. The original traces retain them
# for diagnosis. New header fields (e.g. a policy version) must match by default.
_HEADER_ANNOTATIONS = {
    "topology",
    "ple_placement",
    "requested_backend",
    "actual_backend",
    "kernel_schedule_id",
    "split_policy",
}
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


def _trace_id(layer_index, layer_type, api):
    if layer_type != "ple":
        return layer_index
    config_id = layer_index + 1
    if config_id not in OFFICIAL_FINGERPRINT["ple_layer_ids"]:
        raise ValueError(f"unexpected PLE at backbone index {layer_index}")
    # The original trace API used config IDs. Ask the pinned schema which
    # coordinate it accepts, independently of either trace's observed rows.
    validate = getattr(api, "validate_layer_site", None)
    if validate is None:
        return config_id
    site = (api.LayerType.PLE, api.OpName.PLE_CONV, None)
    try:
        validate(layer_index, *site)
    except ValueError:
        validate(config_id, *site)
        return config_id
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
        layer_id=_trace_id(layer_index, layer_type, api),
        layer_type=layer_type,
        tensor_hash=api.hash_tensor(tensor),
        **metadata,
    )


def forward_boundaries(depth: int, *, api=None) -> tuple[tuple[int, str, str], ...]:
    """Minimum combined outputs of one text pass, in QW4-02 coordinates."""
    if type(depth) is not int or depth not in (4, len(LAYER_TYPES)):
        raise ValueError("expected the 4-layer fixture or the 40-layer text backbone")
    sites = [(0, "embedding", "token_embedding")]
    for i, layer_type in enumerate(LAYER_TYPES[:depth]):
        if i + 1 in OFFICIAL_FINGERPRINT["ple_layer_ids"]:
            sites.append((_trace_id(i, "ple", api), "ple", "ple_conv"))
        kind = {"linear_attention": "gdn", "full_attention": "qsa"}[layer_type]
        for stage in ("hc_combine", f"{kind}_out_proj", "hc_combine", "moe_combine"):
            sites.append((i, kind, stage))
    sites.append((depth - 1, "output", "lm_head"))
    return tuple(sites)


def _coordinates(row):
    # QW4-02's five-part key omits the request and logical position.
    return getattr(row, "request_id", None), getattr(row, "logical_position", None)


def check_forward_coverage(records, boundaries, side) -> ForwardDifference | None:
    """Find the first gap or change of coordinates within a single full pass."""
    # Additional fine-grained QW4-02 records are compared too. Per-stream
    # observations cannot stand in for the combined activation.
    group = boundaries[0][:2]
    origin = _coordinates(records[0]) if records else None
    position = 0
    for index, row in enumerate(records):
        # This locator consumes one whole pass. Per-token traces require
        # QW4-02's canonical aligner, even if both inputs mix the same rows.
        coordinates = _coordinates(row)
        if coordinates != origin:
            return ForwardDifference(
                "interface", f"{side}.coordinates", origin, coordinates, index, row.key
            )
        site = row.key[:3]
        expected = boundaries[position] if position < len(boundaries) else None
        hc = row.sublayer == "hc_combine"
        combined = row.hc_stream is None and (
            row.tensor_role == "output" or (hc and row.tensor_role == "hc_hidden")
        )
        if combined and row.sublayer in _BOUNDARIES:
            if site != expected:
                return ForwardDifference(
                    "interface", f"{side}.boundary", expected, site, index, row.key
                )
            if hc and hasattr(row, "request_id"):
                before_moe = boundaries[position - 1][2] in ("gdn_out_proj", "qsa_out_proj")
                role = "hc_hidden" if before_moe else "output"
                if row.tensor_role != role:
                    return ForwardDifference(
                        "interface", f"{side}.hc_role", role, row.tensor_role, index, row.key
                    )
            position += 1
        elif site[:2] != group and (expected is None or site[:2] != expected[:2]):
            return ForwardDifference("interface", f"{side}.layer", expected, site, index, row.key)
        group = site[:2]
    if position < len(boundaries):
        return ForwardDifference(
            "interface", f"{side}.boundary", boundaries[position], None, len(records)
        )


def check_trace_depth(header, depth: int) -> None:
    """Bind a declared QW4-02 depth to the requested chain, including at capture."""
    declared = getattr(header, "num_layers", depth)
    if type(declared) is not int or declared != depth:
        raise ValueError(f"trace num_layers={declared!r} does not match chain depth {depth}")


def compare_forward_chains(
    reference, candidate, *, depth: int, api=None
) -> ForwardDifference | None:
    """Compare single-pass observations already in the same logical layout.

    Pass the pinned QW4-02 module as api while #1002 is staged separately.
    Policy violations raise even for identical traces. Implementation annotations
    stay on the input traces and do not count as first differences.
    """
    if api is None:
        from rl_engine.runtime.provenance import qwen4_trace as api

    boundaries = forward_boundaries(depth, api=api)
    # A later fallback must never be hidden by an earlier mismatch.
    for trace in (reference, candidate):
        api.assert_strict_provenance(trace)
        check_trace_depth(trace.header, depth)

    names = [field.name for field in fields(reference.header)]
    if set(names) != {field.name for field in fields(candidate.header)}:
        raise ValueError("cannot compare different QW4-02 header schemas")
    annotations = getattr(api, "HEADER_ANNOTATION_FIELDS", _HEADER_ANNOTATIONS)
    for name in names:
        if name in annotations:
            continue
        a, b = getattr(reference.header, name), getattr(candidate.header, name)
        if a != b:
            return ForwardDifference("provenance", name, a, b)

    # Two identically truncated runs must not pass just because their keys match.
    gap = None
    for side, trace in (("reference", reference), ("candidate", candidate)):
        failure = check_forward_coverage(trace.records, boundaries, side)
        if failure is not None and (gap is None or failure.index < gap.index):
            gap = failure

    record_annotations = getattr(api, "RECORD_ANNOTATION_FIELDS", ())
    for i, (left, right) in enumerate(zip_longest(reference.records, candidate.records)):
        if gap is not None and i >= gap.index:
            return gap
        key = left.key if left is not None else None
        other = right.key if right is not None else None
        if key != other:
            return ForwardDifference("interface", "key", key, other, i, key or other)
        if i == 0 and _coordinates(left) != _coordinates(right):
            return ForwardDifference(
                "interface", "coordinates", _coordinates(left), _coordinates(right), i, key
            )

        for name in ("weight_hash", "accumulation_dtype"):
            if name in record_annotations:
                continue
            a, b = getattr(left, name), getattr(right, name)
            if a != b:
                return ForwardDifference("provenance", name, a, b, i, key)
        for name in _STATE:
            a, b = getattr(left, name), getattr(right, name)
            if a != b:
                category = "interface" if a is None or b is None else "state"
                return ForwardDifference(category, name, a, b, i, key)
        if left.tensor_hash != right.tensor_hash:
            prompt = left.sublayer == "token_embedding" and left.tensor_role in (
                "input",
                "input_ids",
            )
            category = "input" if prompt else "tensor"
            return ForwardDifference(
                category, "tensor_hash", left.tensor_hash, right.tensor_hash, i, key
            )
    return gap
