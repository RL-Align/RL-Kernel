# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Optional row 03 module import semantics (CPU)."""

from __future__ import annotations

from types import SimpleNamespace
from typing import NamedTuple

import pytest

from rl_engine.models.glm_loop import topology
from rl_engine.models.glm_loop.spec import FixtureError, fixture_config


class _Row03SlotRecord(NamedTuple):
    layer: int
    visit: int
    caches: tuple[int, ...]
    index_source: int
    dense: bool
    gate: str | None


def _row03_records(config):
    return [
        _Row03SlotRecord(r.layer, r.visit, r.caches, r.index_source, r.dense, r.gate)
        for r in topology.compat_build_slot_records(config)
    ]


def test_build_slot_records_row03_normal_order_matches_golden(monkeypatch):
    config = fixture_config(format="bf16")
    golden = topology.compat_build_slot_records(config)
    raw = _row03_records(config)
    monkeypatch.setattr(
        topology,
        "_arch_fp",
        SimpleNamespace(build_slot_records=lambda _config: list(raw)),
    )
    assert topology.build_slot_records(config) == golden


@pytest.mark.parametrize(
    "reorder",
    [
        lambda records: list(reversed(records)),
        lambda records: sorted(records, key=lambda r: (r.layer, r.visit)),
    ],
    ids=["reversed", "layer-major"],
)
def test_build_slot_records_row03_rejects_non_slot_order(monkeypatch, reorder):
    config = fixture_config(format="bf16")
    golden_raw = _row03_records(config)
    raw = reorder(golden_raw)
    assert raw != golden_raw
    monkeypatch.setattr(
        topology,
        "_arch_fp",
        SimpleNamespace(build_slot_records=lambda _config: raw),
    )
    with pytest.raises(FixtureError, match="row03 build_slot_records must return slot-ordered"):
        topology.build_slot_records(config)


@pytest.mark.parametrize(
    ("index", "changes"),
    [
        (7, {"index_source": 7}),
        (11, {"caches": (7,)}),
        (10, {"gate": None}),
        (3, {"dense": True}),
    ],
    ids=["index_source", "caches", "gate", "dense"],
)
def test_build_slot_records_row03_rejects_invalid_topology_fields(monkeypatch, index, changes):
    config = fixture_config(format="bf16")
    raw = _row03_records(config)
    raw[index] = raw[index]._replace(**changes)
    monkeypatch.setattr(
        topology,
        "_arch_fp",
        SimpleNamespace(build_slot_records=lambda _config: raw),
    )
    with pytest.raises(FixtureError):
        topology.build_slot_records(config)


def test_load_optional_module_returns_none_for_absent_module():
    assert topology._load_optional_module("__definitely_absent_row03_module__") is None


def test_load_optional_module_returns_none_only_when_target_missing(monkeypatch):
    calls = []

    def fake_import(name: str):
        calls.append(name)
        raise ModuleNotFoundError(f"No module named {name!r}", name=name)

    monkeypatch.setattr(topology, "importlib", SimpleNamespace(import_module=fake_import))
    assert topology._load_optional_module("architecture_fingerprint") is None
    assert calls == ["rl_engine.models.glm_loop.architecture_fingerprint"]


def test_load_optional_module_reraises_missing_internal_dependency(monkeypatch):
    def fake_import(name: str):
        raise ModuleNotFoundError("No module named 'missing_dep'", name="missing_dep")

    monkeypatch.setattr(topology, "importlib", SimpleNamespace(import_module=fake_import))
    with pytest.raises(ModuleNotFoundError, match="missing_dep"):
        topology._load_optional_module("architecture_fingerprint")


def test_load_optional_module_reraises_plain_import_error(monkeypatch):
    def fake_import(name: str):
        raise ImportError("cannot import name 'broken_symbol'")

    monkeypatch.setattr(topology, "importlib", SimpleNamespace(import_module=fake_import))
    with pytest.raises(ImportError, match="broken_symbol"):
        topology._load_optional_module("architecture_fingerprint")
