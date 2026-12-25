# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""CPU tests for the row-55 Miles arm launcher's recipe edits (no Miles import)."""

from __future__ import annotations

import importlib.util
import shlex
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit

_PATH = Path(__file__).resolve().parents[2] / "scripts" / "kimi_k31_miles_perf_arm.py"
_SPEC = importlib.util.spec_from_file_location("kimi_k31_miles_perf_arm", _PATH)
assert _SPEC is not None and _SPEC.loader is not None
arm = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(arm)


def test_drop_flags_removes_only_the_listed_switches():
    recipe = (
        "--loss-type score_centering --rollout-top-logprobs-num 128 --use-rollout-logprobs "
        "--ci-test --ci-disable-logprobs-checker --ci-disable-weight-update-checker "
        "--use-rollout-routing-replay --extra '{\"a\": 1}' --seed 1234"
    )
    out = shlex.split(arm.drop_flags(recipe))
    assert not set(out) & set(arm.DROPPED_FROM_RECIPE)
    assert out == [
        "--loss-type", "score_centering", "--rollout-top-logprobs-num", "128",
        "--use-rollout-routing-replay", "--extra", '{"a": 1}', "--seed", "1234",
    ]  # fmt: skip


def test_drop_flags_is_identity_without_the_switches():
    recipe = "--loss-type score_centering --seed 1"
    assert shlex.split(arm.drop_flags(recipe)) == shlex.split(recipe)


def test_swap_loss_replaces_score_centering_by_policy_loss():
    recipe = (
        "--sglang-chunked-prefill-size 4096 --loss-type score_centering "
        "--rollout-top-logprobs-num 128 --score-centering-is none "
        "--disable-grpo-std-normalization --seed 1234"
    )
    assert shlex.split(arm.swap_loss(recipe)) == [
        "--sglang-chunked-prefill-size", "4096", "--loss-type", "policy_loss",
        "--disable-grpo-std-normalization", "--seed", "1234",
    ]  # fmt: skip


def test_swap_loss_refuses_a_recipe_without_a_loss_type():
    with pytest.raises(ValueError, match="--loss-type"):
        arm.swap_loss("--seed 1")


def test_fixed_length_flag_names_the_generate_function():
    from rl_engine.integrations.orchestrators.miles.kimi_k31_megatron import fixed_length

    assert arm.fixed_length_args(False) == ""
    assert shlex.split(arm.fixed_length_args(True)) == [
        "--custom-generate-function-path", fixed_length.PATH,
    ]  # fmt: skip
