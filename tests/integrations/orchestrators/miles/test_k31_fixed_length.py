# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""CPU tests for the row-55 fixed-length generate function (fake Miles modules)."""

from __future__ import annotations

import asyncio
import enum
import sys
import types

import pytest

from rl_engine.integrations.orchestrators.miles.kimi_k31_megatron import fixed_length

pytestmark = pytest.mark.unit


class _Sample:
    class Status(enum.Enum):
        TRUNCATED = "truncated"
        ABORTED = "aborted"

    def __init__(self, length: int, status: str = "TRUNCATED") -> None:
        self.index, self.response_length = 3, length
        self.status = self.Status[status]


class _NonRetryableError(Exception):
    pass


@pytest.fixture
def run(monkeypatch):
    seen: dict = {}

    def install(result):
        async def native(input):
            seen.update(input.sampling_params)
            return types.SimpleNamespace(samples=result)

        for name in ("miles", "miles.rollout", "miles.rollout.generate_hub", "miles.utils"):
            monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
        turn = types.ModuleType("miles.rollout.generate_hub.single_turn")
        turn.generate = native
        monkeypatch.setitem(sys.modules, turn.__name__, turn)
        retry = types.ModuleType("miles.utils.retry_utils")
        retry.NonRetryableError = _NonRetryableError
        monkeypatch.setitem(sys.modules, retry.__name__, retry)

    def call(result, evaluation=False):
        install(result)
        params = {"max_new_tokens": 3072, "temperature": 1.0}
        request = types.SimpleNamespace(sampling_params=params, evaluation=evaluation)
        return asyncio.run(fixed_length.generate(request)), seen

    return call


def test_every_response_ignores_eos_and_has_the_cap_length(run):
    sample = _Sample(3072)
    output, params = run(sample)
    assert output.samples is sample
    assert params == {"max_new_tokens": 3072, "temperature": 1.0, "ignore_eos": True}


def test_another_length_stops_the_run(run):
    with pytest.raises(_NonRetryableError, match="3071 response tokens, expected 3072"):
        run([_Sample(3072), _Sample(3071)])


def test_aborted_samples_and_evaluation_are_left_alone(run):
    run(_Sample(5, "ABORTED"))
    _, params = run(_Sample(12), evaluation=True)
    assert params["max_new_tokens"] == 3072
