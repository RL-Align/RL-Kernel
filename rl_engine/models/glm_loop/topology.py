# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Frozen 19-slot GLM-5.4 loop topology contract and row 03 compatibility mirror.

RFC #1388 work item 04 (``capacity_and_fixture``). The slot table is model
architecture identity; fixture generation and validation live under
:mod:`rl_engine.validation.fixtures.glm_loop`.
"""

from __future__ import annotations

import importlib
import importlib.util
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from rl_engine.models.glm_loop.spec import (
    FixtureError,
    canonical_sha256,
    text_config,
    validate_fixture_config,
)


@dataclass(frozen=True)
class SlotRecord:
    """Compatibility SlotRecord mirroring row 03 ``architecture_fingerprint``."""

    slot: int
    layer: int
    visit: int
    caches: tuple[int, ...]
    index_source: int
    dense: bool
    gate: str | None = None


def _slot_layout(config: Mapping[str, Any]) -> tuple[int, int, int, int]:
    tc = text_config(config)
    return (
        int(tc["loop_prelude_layers"]),
        int(tc["loop_layers"]),
        int(tc["loop_cycles"]),
        int(tc["loop_coda_layers"]),
    )


def _first_visit_slot(layer: int, config: Mapping[str, Any]) -> int:
    prelude, loop_layers, cycles, _coda = _slot_layout(config)
    if layer < prelude:
        return layer
    if layer < prelude + loop_layers:
        return layer
    return prelude + loop_layers * cycles + (layer - prelude - loop_layers)


def reference_slot_records(config: Mapping[str, Any]) -> tuple[SlotRecord, ...]:
    """Independent reference computation of the 19-slot golden table."""
    validate_fixture_config(config)
    tc = text_config(config)
    prelude, loop_layers, cycles, coda = _slot_layout(config)
    indexer_types = list(tc["indexer_types"])
    mlp_types = list(tc["mlp_layer_types"])
    dense_cutoff = int(tc["first_k_dense_replace"])
    records: list[SlotRecord] = []
    last_first_visit_producer: int | None = None
    visit0_index_source_by_layer: dict[int, int] = {}

    def add_visit0_layer(layer: int) -> None:
        nonlocal last_first_visit_producer
        if layer < prelude:
            slot = layer
        elif layer < prelude + loop_layers:
            slot = layer
        else:
            slot = prelude + loop_layers * cycles + (layer - prelude - loop_layers)
        is_full = indexer_types[layer] == "full"
        dense = mlp_types[layer] == "dense"
        if dense != (layer < dense_cutoff):
            raise FixtureError(
                f"layer {layer} mlp_layer_types={mlp_types[layer]!r} disagrees with "
                f"first_k_dense_replace={dense_cutoff}"
            )
        gate = None
        if is_full:
            if layer == prelude + loop_layers - 1:
                gate = "loop_region_gate_1_0"
            index_source = slot
            last_first_visit_producer = slot
        else:
            if last_first_visit_producer is None:
                raise FixtureError(f"shared indexer layer {layer} has no preceding full producer")
            index_source = last_first_visit_producer
            gate = None
        visit0_index_source_by_layer[layer] = index_source
        records.append(
            SlotRecord(
                slot=slot,
                layer=layer,
                visit=0,
                caches=(slot,),
                index_source=index_source,
                dense=dense,
                gate=gate,
            )
        )

    # Prelude visit 0
    for layer in range(prelude):
        add_visit0_layer(layer)
    # Loop visit 0 .. cycles-1
    for visit in range(cycles):
        for layer in range(prelude, prelude + loop_layers):
            slot = prelude + visit * loop_layers + (layer - prelude)
            if visit == 0:
                add_visit0_layer(layer)
                continue
            dense = mlp_types[layer] == "dense"
            first_slot = _first_visit_slot(layer, config)
            gate = f"loop_region_gate_1_{visit}" if layer == prelude + loop_layers - 1 else None
            records.append(
                SlotRecord(
                    slot=slot,
                    layer=layer,
                    visit=visit,
                    caches=(first_slot, slot),
                    index_source=visit0_index_source_by_layer[layer],
                    dense=dense,
                    gate=gate,
                )
            )
    # Coda visit 0 (first-visit chain; visit-1 slots never update producers)
    for layer in range(prelude + loop_layers, prelude + loop_layers + coda):
        add_visit0_layer(layer)
    # Loop visit 0 gate was emitted during visit0 processing with _0 name.
    records.sort(key=lambda r: r.slot)
    return tuple(records)


def compat_build_slot_records(config: Mapping[str, Any]) -> tuple[SlotRecord, ...]:
    """Layer-centric compatibility implementation of row 03 ``build_slot_records``."""
    validate_fixture_config(config)
    tc = text_config(config)
    prelude, loop_layers, cycles, coda = _slot_layout(config)
    layers = int(tc["num_hidden_layers"])
    indexer_types = list(tc["indexer_types"])
    dense_cutoff = int(tc["first_k_dense_replace"])
    full_layers = [layer for layer in range(layers) if indexer_types[layer] == "full"]
    if not full_layers or full_layers[0] != 0:
        raise FixtureError("indexer_types must start with a full layer")

    def nearest_preceding_full(layer: int) -> int | None:
        preceding = [f for f in full_layers if f < layer]
        return preceding[-1] if preceding else None

    def slot_of(layer: int, visit: int) -> int:
        if layer < prelude:
            return layer
        if layer < prelude + loop_layers:
            return prelude + visit * loop_layers + (layer - prelude)
        return prelude + loop_layers * cycles + (layer - prelude - loop_layers)

    records: list[SlotRecord] = []
    for layer in range(layers):
        visits = range(cycles) if prelude <= layer < prelude + loop_layers else (0,)
        dense = layer < dense_cutoff
        is_full = indexer_types[layer] == "full"
        first_slot = slot_of(layer, 0)
        if is_full:
            first_index_source = first_slot
        else:
            preceding = nearest_preceding_full(layer)
            if preceding is None:
                raise FixtureError(f"shared layer {layer} has no preceding full layer")
            first_index_source = slot_of(preceding, 0)
        for visit in visits:
            slot = slot_of(layer, visit)
            caches: tuple[int, ...]
            if visit == 0:
                caches = (slot,)
                index_source = first_index_source
            else:
                caches = (first_slot, slot)
                index_source = first_index_source
            gate = None
            if layer == prelude + loop_layers - 1:
                gate = f"loop_region_gate_1_{visit}"
            records.append(
                SlotRecord(
                    slot=slot,
                    layer=layer,
                    visit=visit,
                    caches=caches,
                    index_source=index_source,
                    dense=dense,
                    gate=gate,
                )
            )
    records.sort(key=lambda r: r.slot)
    return tuple(records)


def slot_rows(records: Sequence[SlotRecord]) -> list[dict[str, Any]]:
    rows = []
    for record in records:
        rows.append(
            {
                "slot": int(record.slot),
                "layer": int(record.layer),
                "visit": int(record.visit),
                "caches": [int(c) for c in record.caches],
                "index_source": int(record.index_source),
                "dense": bool(record.dense),
                "gate": record.gate,
            }
        )
    return rows


def slots_sha256(records: Sequence[SlotRecord]) -> str:
    return canonical_sha256(slot_rows(records))


def _slot_int(value: Any, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise FixtureError(f"invalid {field} value in slot row: {value!r}")
    return int(value)


def rows_to_slot_records(rows: Sequence[Mapping[str, Any]]) -> tuple[SlotRecord, ...]:
    out: list[SlotRecord] = []
    for row in rows:
        if not isinstance(row, Mapping):
            raise FixtureError(f"slot row must be a mapping, got {type(row).__name__}")
        caches = row.get("caches")
        if isinstance(caches, int) and not isinstance(caches, bool):
            caches = (caches,)
        elif isinstance(caches, (list, tuple)) and all(
            isinstance(c, int) and not isinstance(c, bool) for c in caches
        ):
            caches = tuple(int(c) for c in caches)
        else:
            raise FixtureError(f"invalid caches value in slot row: {caches!r}")
        dense = row.get("dense")
        if not isinstance(dense, bool):
            raise FixtureError(f"invalid dense value in slot row: {dense!r}")
        gate = row.get("gate")
        if gate is not None and not isinstance(gate, str):
            raise FixtureError(f"invalid gate value in slot row: {gate!r}")
        for key in ("slot", "layer", "visit", "index_source"):
            if key not in row:
                raise FixtureError(f"slot row missing {key!r}")
        out.append(
            SlotRecord(
                slot=_slot_int(row["slot"], "slot"),
                layer=_slot_int(row["layer"], "layer"),
                visit=_slot_int(row["visit"], "visit"),
                caches=caches,
                index_source=_slot_int(row["index_source"], "index_source"),
                dense=dense,
                gate=gate,
            )
        )
    return tuple(out)


def validate_slot_records(records: Sequence[SlotRecord], config: Mapping[str, Any]) -> None:
    """Strictly validate slot records (including index_source/caches/gates)."""
    expected = reference_slot_records(config)
    if len(records) != len(expected):
        raise FixtureError(
            f"slot record count mismatch: expected {len(expected)}, got {len(records)}"
        )
    prelude, loop_layers, cycles, _coda = _slot_layout(config)
    coda_start_slot = prelude + loop_layers * cycles
    visit1_slots = {
        prelude + visit * loop_layers + i for visit in range(1, cycles) for i in range(loop_layers)
    }
    for slot, (actual, want) in enumerate(zip(records, expected, strict=True)):
        if (
            actual.slot != want.slot
            or actual.layer != want.layer
            or actual.visit != want.visit
            or tuple(actual.caches) != tuple(want.caches)
            or actual.index_source != want.index_source
            or bool(actual.dense) != bool(want.dense)
            or actual.gate != want.gate
        ):
            detail = (
                f"slot {slot}: expected (layer={want.layer}, visit={want.visit}, "
                f"caches={want.caches}, index_source={want.index_source}, "
                f"dense={want.dense}, gate={want.gate!r}) got "
                f"(layer={actual.layer}, visit={actual.visit}, caches={actual.caches}, "
                f"index_source={actual.index_source}, dense={actual.dense}, "
                f"gate={actual.gate!r})"
            )
            if actual.visit == 0 and slot in visit1_slots and actual.index_source == slot:
                detail += "; visit1 index_source must reuse paired first-visit slot"
            if actual.visit > 0 and actual.index_source in visit1_slots:
                detail += "; visit1 index_source must point to a first-visit slot"
            if slot == coda_start_slot and actual.index_source in visit1_slots:
                detail += "; coda entry must use the first-visit index source"
            if actual.visit > 0 and actual.index_source == slot:
                detail += "; visit1 must not reuse its own slot as index_source"
            if slot < prelude + loop_layers and actual.index_source == slot and not want.dense:
                detail += "; loop entry/shared slot cannot use itself as index_source"
            raise FixtureError(f"invalid slot record at slot {slot}: {detail}")
    # General invariants beyond the golden comparison.
    first_visit_slots = {r.slot for r in expected if r.visit == 0}
    for record in records:
        if not (0 <= record.index_source < len(expected)):
            raise FixtureError(
                f"slot {record.slot}: index_source {record.index_source} out of range"
            )
        if record.index_source not in first_visit_slots:
            raise FixtureError(
                f"slot {record.slot}: index_source {record.index_source} is not a first-visit slot"
            )
        if record.visit > 0 and record.index_source in visit1_slots:
            raise FixtureError(
                f"slot {record.slot}: visit1 must not use visit-1 slot "
                f"{record.index_source} as index_source"
            )
        used_caches = {c for r in records for c in r.caches}
        if used_caches != set(range(len(expected))):
            raise FixtureError(
                f"cache keys must cover slots 0..{len(expected) - 1}, got {sorted(used_caches)}"
            )


def _normalize_record_fields(record: Any) -> tuple[Any, ...]:
    def field(name: str) -> Any:
        if isinstance(record, Mapping):
            return record[name]
        return getattr(record, name)

    caches = field("caches")
    if isinstance(caches, int):
        caches = (caches,)
    else:
        caches = tuple(int(c) for c in caches)
    slot = field("slot") if (isinstance(record, Mapping) and "slot" in record) else None
    if slot is None and not isinstance(record, Mapping) and hasattr(record, "slot"):
        slot = record.slot
    return (
        slot,
        int(field("layer")),
        int(field("visit")),
        caches,
        int(field("index_source")),
        bool(field("dense")),
        field("gate"),
    )


def _normalize_records(records: Sequence[Any]) -> tuple[SlotRecord, ...]:
    out: list[SlotRecord] = []
    for idx, record in enumerate(records):
        slot, layer, visit, caches, index_source, dense, gate = _normalize_record_fields(record)
        if slot is None:
            slot = idx
        out.append(
            SlotRecord(
                slot=int(slot),
                layer=layer,
                visit=visit,
                caches=caches,
                index_source=index_source,
                dense=dense,
                gate=gate,
            )
        )
    return tuple(out)


def _slot_for_layer_visit(layer: int, visit: int, config: Mapping[str, Any]) -> int:
    prelude, loop_layers, cycles, coda = _slot_layout(config)
    if layer < prelude:
        if visit != 0:
            raise FixtureError(f"prelude layer {layer} has invalid visit {visit}")
        return layer
    if layer < prelude + loop_layers:
        if not 0 <= visit < cycles:
            raise FixtureError(f"loop layer {layer} has invalid visit {visit}")
        return prelude + visit * loop_layers + (layer - prelude)
    if layer < prelude + loop_layers + coda:
        if visit != 0:
            raise FixtureError(f"coda layer {layer} has invalid visit {visit}")
        return prelude + loop_layers * cycles + (layer - prelude - loop_layers)
    raise FixtureError(f"layer {layer} is out of range for the fixture layout")


def _check_row03_slot_order(record: Any, idx: int, config: Mapping[str, Any]) -> None:
    """Row 03 records have no ``slot`` field; their slot is the returned position."""
    slot, layer, visit, _caches, _index_source, _dense, _gate = _normalize_record_fields(record)
    declared = int(slot) if slot is not None else _slot_for_layer_visit(layer, visit, config)
    if declared != idx:
        raise FixtureError("row03 build_slot_records must return slot-ordered records")


# Optional row 03 dependency (PR #1407). Only import; never modify.
def _load_optional_module(name: str) -> Any | None:
    full_name = f"rl_engine.models.glm_loop.{name}"
    try:
        return importlib.import_module(full_name)
    except ModuleNotFoundError as exc:
        if exc.name == full_name:
            return None
        raise


_ARCH_FP_UNSET = object()
_arch_fp: Any = _ARCH_FP_UNSET


def _optional_module_available(name: str) -> bool:
    """Check optional module presence without importing it at module import time."""
    full_name = f"rl_engine.models.glm_loop.{name}"
    if full_name in sys.modules:
        return sys.modules[full_name] is not None
    try:
        return importlib.util.find_spec(full_name) is not None
    except (ImportError, ValueError):
        return False


def _get_arch_fp() -> Any | None:
    """Lazily resolve the optional row 03 module after topology is initialized."""
    global _arch_fp
    if _arch_fp is _ARCH_FP_UNSET:
        _arch_fp = _load_optional_module("architecture_fingerprint")
    return _arch_fp


HAS_ARCHITECTURE_FINGERPRINT = _optional_module_available("architecture_fingerprint")


def build_slot_records(config: Mapping[str, Any]) -> tuple[SlotRecord, ...]:
    """Use row 03 ``build_slot_records`` when importable, else the compat mirror."""
    arch_fp = _get_arch_fp()
    if arch_fp is not None and hasattr(arch_fp, "build_slot_records"):
        raw = list(arch_fp.build_slot_records(dict(config)))
        for idx, record in enumerate(raw):
            _check_row03_slot_order(record, idx, config)
        normalized = _normalize_records(raw)
        validate_slot_records(normalized, config)
        return normalized
    return compat_build_slot_records(config)


def active_slot_record_source() -> str:
    arch_fp = _get_arch_fp()
    if arch_fp is not None and hasattr(arch_fp, "build_slot_records"):
        return "row03_architecture_fingerprint"
    return "fixture_compat"


def _records_for_row03(records: Sequence[SlotRecord]) -> Sequence[Any]:
    arch_fp = _get_arch_fp()
    if arch_fp is None:
        return records
    slot_cls = getattr(arch_fp, "SlotRecord", None)
    if slot_cls is None:
        return records
    converted = []
    for r in records:
        if isinstance(r, slot_cls):
            converted.append(r)
            continue
        try:
            converted.append(
                slot_cls(
                    layer=r.layer,
                    visit=r.visit,
                    caches=r.caches,
                    index_source=r.index_source,
                    dense=r.dense,
                    gate=r.gate,
                )
            )
        except TypeError as exc:
            raise FixtureError(
                f"incompatible row03 SlotRecord signature for {slot_cls!r}: {exc}"
            ) from exc
    return converted
