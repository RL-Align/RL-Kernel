# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""What a finished run records about the tree it reduced with.

The value is not decoration: a strict comparison is only meaningful when both
sides recorded the same one, so the record has to say exactly what the process
read rather than what the launcher meant to write.
"""

from __future__ import annotations

import pytest

from rl_engine.integrations import IntegrationPlan, MegatronIntegration
from rl_engine.integrations.common.layout import (
    CANONICAL_TP_ENV,
    CANONICAL_VOCAB_ENV,
    recorded_layout,
)


@pytest.fixture(autouse=True)
def clean_layout(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in (CANONICAL_TP_ENV, CANONICAL_VOCAB_ENV):
        monkeypatch.delenv(name, raising=False)


def test_nothing_recorded_is_not_a_default() -> None:
    assert recorded_layout() is None


@pytest.mark.parametrize("value", ["", "   "])
def test_a_blank_value_counts_as_unset(monkeypatch: pytest.MonkeyPatch, value: str) -> None:
    monkeypatch.setenv(CANONICAL_TP_ENV, value)

    assert recorded_layout() is None


def test_every_configured_value_is_recorded_verbatim(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(CANONICAL_TP_ENV, "4")
    monkeypatch.setenv(CANONICAL_VOCAB_ENV, "152064")

    assert recorded_layout() == {CANONICAL_TP_ENV: "4", CANONICAL_VOCAB_ENV: "152064"}


def test_the_readback_carries_the_layout(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(CANONICAL_TP_ENV, "4")
    integration = MegatronIntegration(
        IntegrationPlan.from_case_ids(attention="R/R"), rl_kernel_operators={}
    )

    assert integration.readback()["canonical_layout"] == {CANONICAL_TP_ENV: "4"}


def test_a_process_without_a_layout_says_so() -> None:
    integration = MegatronIntegration(
        IntegrationPlan.from_case_ids(attention="R/R"), rl_kernel_operators={}
    )

    assert integration.readback()["canonical_layout"] is None
