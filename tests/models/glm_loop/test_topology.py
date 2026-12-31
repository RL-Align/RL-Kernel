# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Optional row 03 module import semantics (CPU)."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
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


class _SlotRequiringSlotRecord:
    def __init__(self, slot, layer, visit, caches, index_source, dense, gate=None):
        self.slot = slot


def test_records_for_row03_converts_compatible_slot_record(monkeypatch):
    config = fixture_config(format="bf16")
    golden = topology.compat_build_slot_records(config)
    monkeypatch.setattr(
        topology,
        "_arch_fp",
        SimpleNamespace(SlotRecord=_Row03SlotRecord),
    )
    converted = topology._records_for_row03(golden)
    assert len(converted) == len(golden)
    assert all(isinstance(r, _Row03SlotRecord) for r in converted)
    assert tuple(converted) == tuple(_row03_records(config))


def test_records_for_row03_rejects_incompatible_slot_record_signature(monkeypatch):
    config = fixture_config(format="bf16")
    golden = topology.compat_build_slot_records(config)
    monkeypatch.setattr(
        topology,
        "_arch_fp",
        SimpleNamespace(SlotRecord=_SlotRequiringSlotRecord),
    )
    with pytest.raises(
        FixtureError,
        match="incompatible row03 SlotRecord signature",
    ):
        topology._records_for_row03(golden)


def test_optional_architecture_fingerprint_import_is_deferred():
    root = Path(__file__).resolve().parents[3]
    code = """
import importlib.abc
import importlib.util
import sys

class FakeLoader(importlib.abc.Loader):
    def create_module(self, spec):
        return None
    def exec_module(self, module):
        from rl_engine.models.glm_loop.topology import (
            HAS_ARCHITECTURE_FINGERPRINT,
            _records_for_row03,
            active_slot_record_source,
            build_slot_records,
        )
        import rl_engine.models.glm_loop.fixture  # model-layer alias
        module.loaded = True

class FakeFinder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "rl_engine.models.glm_loop.architecture_fingerprint":
            return importlib.util.spec_from_loader(fullname, FakeLoader())
        return None

sys.meta_path.insert(0, FakeFinder())
import rl_engine.models.glm_loop.fixture as fixture
assert fixture.HAS_ARCHITECTURE_FINGERPRINT is True
config = fixture.fixture_config(format="bf16", tiny=True)
# Compat path since the fake row03 module has no build_slot_records.
assert fixture.build_slot_records(config)
from rl_engine.models.glm_loop import topology
arch_fp = topology._get_arch_fp()
assert arch_fp is not None and arch_fp.loaded is True
"""
    env = dict(os.environ)
    env["PYTHONPATH"] = str(root) + os.pathsep + env.get("PYTHONPATH", "")
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=root,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
