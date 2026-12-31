# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Source-to-fixture layer, expert, and slot remap for the GLM-5.4 fixture.

RFC #1388 work item 04 (``capacity_and_fixture``). Deterministic remap used
when generating sliced fixtures and for fixture name/mapping validation.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from rl_engine.models.glm_loop.spec import (
    _EXPERT_RE,
    _LAYER_RE,
    DEFAULT_SOURCE_EXPERTS,
    SOURCE_LAYOUT,
    FixtureError,
    num_slots,
    text_config,
    validate_fixture_config,
)
from rl_engine.models.glm_loop.topology import _slot_layout, reference_slot_records


def source_expert_map(fixture_experts: int, source_experts: int) -> tuple[int, ...]:
    """Deterministic full -> fixture expert map: floor(e * source / fixture)."""
    fixture_experts = int(fixture_experts)
    source_experts = int(source_experts)
    if fixture_experts <= 0 or source_experts <= 0:
        raise FixtureError("expert counts must be positive")
    if fixture_experts > source_experts:
        raise FixtureError(
            f"cannot map {fixture_experts} fixture experts onto {source_experts} source experts"
        )
    mapped = tuple((e * source_experts) // fixture_experts for e in range(fixture_experts))
    if len(set(mapped)) != len(mapped) or any(not (0 <= v < source_experts) for v in mapped):
        raise FixtureError(f"expert map is not unique/in-range: {mapped}")
    if list(mapped) != sorted(mapped):
        raise FixtureError(f"expert map is not strictly increasing: {mapped}")
    return mapped


@dataclass(frozen=True)
class RemapPlan:
    source_layout: tuple[int, int, int, int]
    source_experts: int
    layer_map: tuple[int, ...]
    expert_map: tuple[int, ...]
    source_slot_map: tuple[int, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_layout": list(self.source_layout),
            "source_experts": self.source_experts,
            "layer_map": list(self.layer_map),
            "expert_map": list(self.expert_map),
            "source_slot_map": list(self.source_slot_map),
        }


def _source_slot_index(
    fixture_layer: int,
    visit: int,
    layer_map: Sequence[int],
    fixture_layout: tuple[int, int, int, int],
    source_layout: tuple[int, int, int, int],
) -> int:
    prelude, loop_layers, _cycles, _coda = fixture_layout
    s_prelude, s_loop, _s_cycles, _s_coda = source_layout
    src_layer = layer_map[fixture_layer]
    if fixture_layer < prelude:
        return src_layer
    if fixture_layer < prelude + loop_layers:
        return s_prelude + s_loop * visit + (src_layer - s_prelude)
    return s_prelude + int(_s_cycles) * s_loop + (src_layer - (s_prelude + s_loop))


def remap_plan(
    config: Mapping[str, Any],
    *,
    source_layout: tuple[int, int, int, int] = SOURCE_LAYOUT,
    source_experts: int = DEFAULT_SOURCE_EXPERTS,
) -> RemapPlan:
    """Build the deterministic full -> fixture layer/expert/source-slot map."""
    validate_fixture_config(config)
    tc = text_config(config)
    fixture_layout = (
        int(tc["loop_prelude_layers"]),
        int(tc["loop_layers"]),
        int(tc["loop_cycles"]),
        int(tc["loop_coda_layers"]),
    )
    source_values = tuple(int(v) for v in source_layout)
    if len(source_values) != 4:
        raise FixtureError("source_layout must be (prelude, loop, cycles, coda)")
    source_tuple: tuple[int, int, int, int] = (
        source_values[0],
        source_values[1],
        source_values[2],
        source_values[3],
    )
    s_prelude, s_loop, s_cycles, s_coda = source_tuple
    source_layers = s_prelude + s_loop + s_coda
    source_slots = s_prelude + s_loop * s_cycles + s_coda
    if min(source_tuple) < 0 or s_loop <= 0 or s_cycles <= 0:
        raise FixtureError(f"invalid source_layout {source_tuple}")
    prelude, loop_layers, cycles, coda = fixture_layout
    if cycles != s_cycles:
        raise FixtureError(
            f"fixture loop_cycles {cycles} must match source cycles {s_cycles} for slot remap"
        )

    layer_map: list[int] = []
    # Prelude: identity onto the source prelude.
    if prelude > s_prelude:
        raise FixtureError("fixture prelude exceeds source prelude")
    layer_map.extend(range(prelude))
    # Loop: skip the first source loop layer (removed full layer 26 in the
    # 15-layer cut) so retained loop layers keep their full/shared roles.
    loop_source_start = s_prelude + 1
    if loop_source_start + loop_layers > s_prelude + s_loop:
        raise FixtureError("fixture loop layers exceed source loop region")
    layer_map.extend(range(loop_source_start, loop_source_start + loop_layers))
    # Coda: skip the first source coda layer (removed full layer 54).
    coda_source_start = s_prelude + s_loop + 1
    if coda_source_start + coda > s_prelude + s_loop + s_coda:
        raise FixtureError("fixture coda layers exceed source coda region")
    layer_map.extend(range(coda_source_start, coda_source_start + coda))
    if len(layer_map) != prelude + loop_layers + coda:
        raise FixtureError("internal layer map length mismatch")
    if len(set(layer_map)) != len(layer_map) or any(
        not (0 <= v < source_layers) for v in layer_map
    ):
        raise FixtureError(f"layer map is not unique/in-range: {layer_map}")
    if layer_map != sorted(layer_map):
        raise FixtureError(f"layer map is not strictly increasing: {layer_map}")

    expert_map = source_expert_map(int(tc["n_routed_experts"]), source_experts)

    source_slot_map: list[int] = []
    for record in reference_slot_records(config):
        src_slot = _source_slot_index(
            record.layer, record.visit, layer_map, fixture_layout, source_tuple
        )
        if not (0 <= src_slot < source_slots):
            raise FixtureError(f"source slot {src_slot} out of range for slot {record.slot}")
        source_slot_map.append(src_slot)
    if len(set(source_slot_map)) != len(source_slot_map):
        raise FixtureError(f"source slot map is not unique: {source_slot_map}")
    return RemapPlan(
        source_layout=source_tuple,
        source_experts=int(source_experts),
        layer_map=tuple(layer_map),
        expert_map=tuple(expert_map),
        source_slot_map=tuple(source_slot_map),
    )


def fixture_to_source_name(name: str, plan: RemapPlan, config: Mapping[str, Any]) -> str:
    validate_fixture_config(config)
    suffix = ""
    base = name
    if base.endswith("_scale_inv"):
        base = base[: -len("_scale_inv")]
        suffix = "_scale_inv"
    match = _LAYER_RE.match(base)
    if match:
        fixture_layer = int(match.group(2))
        if not (0 <= fixture_layer < len(plan.layer_map)):
            raise FixtureError(f"fixture layer {fixture_layer} out of map range: {name}")
        rest = match.group(3)
        ematch = _EXPERT_RE.match(rest)
        if ematch:
            fixture_expert = int(ematch.group(2))
            if not (0 <= fixture_expert < len(plan.expert_map)):
                raise FixtureError(f"fixture expert {fixture_expert} out of map range: {name}")
            rest = f"{ematch.group(1)}{plan.expert_map[fixture_expert]}{ematch.group(3)}"
        return f"{match.group(1)}{plan.layer_map[fixture_layer]}.{rest}{suffix}"
    return f"{base}{suffix}"


def source_to_fixture_name(name: str, plan: RemapPlan, config: Mapping[str, Any]) -> str:
    validate_fixture_config(config)
    suffix = ""
    base = name
    if base.endswith("_scale_inv"):
        base = base[: -len("_scale_inv")]
        suffix = "_scale_inv"
    match = _LAYER_RE.match(base)
    if match:
        source_layer = int(match.group(2))
        inverse_layer = {src: dst for dst, src in enumerate(plan.layer_map)}
        if source_layer not in inverse_layer:
            raise FixtureError(f"source layer {source_layer} is not in the fixture map: {name}")
        rest = match.group(3)
        ematch = _EXPERT_RE.match(rest)
        if ematch:
            source_expert = int(ematch.group(2))
            inverse_expert = {src: dst for dst, src in enumerate(plan.expert_map)}
            if source_expert not in inverse_expert:
                raise FixtureError(
                    f"source expert {source_expert} is not in the fixture map: {name}"
                )
            rest = f"{ematch.group(1)}{inverse_expert[source_expert]}{ematch.group(3)}"
        return f"{match.group(1)}{inverse_layer[source_layer]}.{rest}{suffix}"
    return f"{base}{suffix}"


def validate_remap_plan(
    plan: RemapPlan,
    config: Mapping[str, Any],
    *,
    source_layout: tuple[int, int, int, int] = SOURCE_LAYOUT,
    source_experts: int = DEFAULT_SOURCE_EXPERTS,
) -> None:
    tc = text_config(config)
    layers = int(tc["num_hidden_layers"])
    experts = int(tc["n_routed_experts"])
    source_values = tuple(int(v) for v in source_layout)
    if len(source_values) != 4:
        raise FixtureError("source_layout must be (prelude, loop, cycles, coda)")
    source_tuple: tuple[int, int, int, int] = (
        source_values[0],
        source_values[1],
        source_values[2],
        source_values[3],
    )
    s_prelude, s_loop, s_cycles, s_coda = source_tuple
    source_layers = s_prelude + s_loop + s_coda
    source_slots = s_prelude + s_loop * s_cycles + s_coda
    if min(source_tuple) < 0 or s_loop <= 0 or s_cycles <= 0:
        raise FixtureError(f"invalid source_layout {source_tuple}")
    if len(plan.layer_map) != layers:
        raise FixtureError(f"layer_map length {len(plan.layer_map)} != num_layers {layers}")
    if len(set(plan.layer_map)) != len(plan.layer_map):
        raise FixtureError(f"layer_map has duplicates: {plan.layer_map}")
    if list(plan.layer_map) != sorted(plan.layer_map):
        raise FixtureError(f"layer_map is not strictly increasing: {plan.layer_map}")
    if any(not (0 <= v < source_layers) for v in plan.layer_map):
        raise FixtureError(f"layer_map out of range [0,{source_layers}): {plan.layer_map}")
    if len(plan.expert_map) != experts:
        raise FixtureError(
            f"expert_map length {len(plan.expert_map)} != n_routed_experts {experts}"
        )
    if len(set(plan.expert_map)) != len(plan.expert_map):
        raise FixtureError(f"expert_map has duplicates: {plan.expert_map}")
    if list(plan.expert_map) != sorted(plan.expert_map):
        raise FixtureError(f"expert_map is not strictly increasing: {plan.expert_map}")
    if any(not (0 <= v < source_experts) for v in plan.expert_map):
        raise FixtureError(f"expert_map out of range [0,{source_experts}): {plan.expert_map}")
    if len(plan.source_slot_map) != num_slots(config):
        raise FixtureError(
            f"source_slot_map length {len(plan.source_slot_map)} != num_slots {num_slots(config)}"
        )
    if len(set(plan.source_slot_map)) != len(plan.source_slot_map):
        raise FixtureError(f"source_slot_map has duplicates: {plan.source_slot_map}")
    if any(not (0 <= v < source_slots) for v in plan.source_slot_map):
        raise FixtureError(
            f"source_slot_map out of range [0,{source_slots}): {plan.source_slot_map}"
        )
    # Round-trip both directions.
    inverse_layer = {src: dst for dst, src in enumerate(plan.layer_map)}
    for dst, src in enumerate(plan.layer_map):
        if inverse_layer[src] != dst:
            raise FixtureError("layer_map inverse round-trip failed")
    inverse_expert = {src: dst for dst, src in enumerate(plan.expert_map)}
    for dst, src in enumerate(plan.expert_map):
        if inverse_expert[src] != dst:
            raise FixtureError("expert_map inverse round-trip failed")
    inverse_slot = {src: dst for dst, src in enumerate(plan.source_slot_map)}
    for dst, src in enumerate(plan.source_slot_map):
        if inverse_slot[src] != dst:
            raise FixtureError("source_slot_map inverse round-trip failed")
    # Consistency with records and layer map.
    records = reference_slot_records(config)
    fixture_layout = _slot_layout(config)
    for record in records:
        if record.slot >= len(plan.source_slot_map):
            raise FixtureError(f"slot {record.slot} missing from source_slot_map")
        src_slot = plan.source_slot_map[record.slot]
        expected_slot = _source_slot_index(
            record.layer, record.visit, plan.layer_map, fixture_layout, source_tuple
        )
        if src_slot != expected_slot:
            raise FixtureError(
                f"source_slot_map[{record.slot}]={src_slot} != expected {expected_slot}"
            )
        if src_slot < s_prelude:
            src_layer, src_visit = src_slot, 0
        elif src_slot < s_prelude + s_loop * s_cycles:
            off = src_slot - s_prelude
            src_visit = off // s_loop
            src_layer = s_prelude + off % s_loop
        else:
            src_layer = s_prelude + s_loop + (src_slot - s_prelude - s_loop * s_cycles)
            src_visit = 0
        if src_layer != plan.layer_map[record.layer] or src_visit != record.visit:
            raise FixtureError(
                f"source_slot_map[{record.slot}] decodes to (layer={src_layer}, "
                f"visit={src_visit}) but remap expects "
                f"(layer={plan.layer_map[record.layer]}, visit={record.visit})"
            )
    expected_plan = remap_plan(config, source_layout=source_tuple, source_experts=source_experts)
    if (
        tuple(plan.layer_map) != expected_plan.layer_map
        or tuple(plan.expert_map) != expected_plan.expert_map
        or tuple(plan.source_slot_map) != expected_plan.source_slot_map
    ):
        raise FixtureError("remap plan does not match the deterministic remap rules")
