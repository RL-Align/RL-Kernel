# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Optional row 03 module import semantics (CPU)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from rl_engine.models.glm_loop import topology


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
