# SPDX-License-Identifier: Apache-2.0
"""Shared pytest fixtures for the Qwen4 runtime provenance test package."""

from __future__ import annotations

import pytest

from rl_engine.runtime.provenance import qwen4 as q4

from ._helpers import _complete_fixture, _fixture_catalog


@pytest.fixture
def fixture_catalog(monkeypatch):
    catalog = _fixture_catalog()
    monkeypatch.setattr(q4, "QWEN4_QUALIFIED_OPERATOR_IDS", catalog)
    return catalog


@pytest.fixture
def fixture_prov(fixture_catalog):
    return _complete_fixture(catalog=fixture_catalog)
