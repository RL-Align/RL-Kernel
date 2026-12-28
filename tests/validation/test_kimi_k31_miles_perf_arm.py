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


def _fake_recipe(monkeypatch):
    import dataclasses
    import sys
    import types

    @dataclasses.dataclass
    class ScriptArgs:
        hardware: str = "H200"
        num_nodes: int = 4
        pipeline_parallel_size: int = 4
        context_parallel_size: int = 2
        tp_size_override: int | None = 4
        ep_size_override: int | None = 8
        rollout_tp_size: int | None = 32
        rollout_ep_size: int | None = 32
        rollout_attn_dp_size: int = 4
        rollout_batch_size: int | None = 32
        n_samples_per_prompt: int | None = 16
        global_batch_size: int | None = 512
        rollout_max_response_len: int | None = 3072
        hf_checkpoint: str | None = None
        data_dir: str = ""
        model_dir: str = ""
        save_dir: str = ""
        output_dir: str = ""
        run_id: str = ""
        num_rollout: int = 1
        skip_saving: bool = False
        extra_args: str = ""

    module = types.ModuleType("scripts.run_kimi_k31_w4a16_lora_32xh200")
    module.ScriptArgs = ScriptArgs  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "scripts.run_kimi_k31_w4a16_lora_32xh200", module)


def _ns(**kw):
    import argparse

    base = dict(
        model=Path("/ckpt/K"), data_dir=Path("/d"), out=Path("/o"), run_id="r", num_nodes=4,
        gpus_per_node=8, hardware="B200", tp=None, ep=None, rollout_tp=None, num_rollout=2,
        rollout_batch_size=None, n_samples=None, max_response_len=None, seed=1234, extra_args="",
        fixed_response_len=False,
    )  # fmt: skip
    base.update(kw)
    return argparse.Namespace(**base)


def test_full_checkpoint_cell_keeps_the_recipe_layout_reward_and_workload(monkeypatch):
    _fake_recipe(monkeypatch)
    args = arm._full_checkpoint_args(_ns(), 896)
    assert (args.pipeline_parallel_size, args.context_parallel_size) == (4, 2)
    assert (args.tp_size_override, args.ep_size_override) == (4, 8)
    assert (args.rollout_tp_size, args.rollout_ep_size, args.rollout_attn_dp_size) == (32, 32, 4)
    assert (args.rollout_batch_size, args.n_samples_per_prompt) == (32, 16)
    assert args.global_batch_size == 512 and args.rollout_max_response_len == 3072
    assert args.hardware == "H200" and args.hf_checkpoint == "/ckpt/K" and args.skip_saving
    assert not hasattr(args, "reward_model")  # the recipe's own reward, not overridden
    extra = shlex.split(args.extra_args)
    assert "--sglang-disable-radix-cache" in extra and "--use-miles-router" in extra
    assert "--num-experts" not in extra


@pytest.mark.parametrize(
    "bad", [{"num_nodes": 2}, {"gpus_per_node": 4}, {"tp": 8}, {"ep": 4}, {"rollout_tp": 8}]
)
def test_full_checkpoint_cell_refuses_another_layout(monkeypatch, bad):
    _fake_recipe(monkeypatch)
    with pytest.raises(SystemExit):
        arm._full_checkpoint_args(_ns(**bad), 896)


def test_full_checkpoint_cell_takes_cp1_and_keeps_the_rest(monkeypatch):
    _fake_recipe(monkeypatch)
    args = arm._full_checkpoint_args(_ns(cp=1), 896)
    assert (args.pipeline_parallel_size, args.context_parallel_size) == (4, 1)
    assert (args.tp_size_override, args.ep_size_override) == (4, 8)
    assert (args.rollout_tp_size, args.rollout_ep_size, args.rollout_attn_dp_size) == (32, 32, 4)
    assert arm._layout_deviation(_ns(cp=1, layers=arm.FULL_LAYERS), args) == {
        "context_parallel_size": {"recipe": 2, "run": 1}
    }
    recipe = arm._full_checkpoint_args(_ns(), 896)
    assert arm._layout_deviation(_ns(cp=None, layers=arm.FULL_LAYERS), recipe) == {}


@pytest.mark.parametrize(
    ("cp", "strict", "refused"),
    [(2, "1", True), (1, "1", False), (2, "0", False), (1, "0", False)],
)
def test_strict_arm_with_cp_above_one_is_refused_before_ray(cp, strict, refused):
    import types

    args = types.SimpleNamespace(context_parallel_size=cp)
    env = {"RL_KERNEL_KIMI_K31_STRICT": strict}
    if refused:
        with pytest.raises(SystemExit, match="item 34"):
            arm.refuse_strict_cp(args, env)
    else:
        arm.refuse_strict_cp(args, env)


def test_fixture_defaults_are_unchanged(monkeypatch):
    monkeypatch.setenv("MODEL_ARGS_NUM_LAYERS", "unset")  # restored after the test
    a = _ns(layers=4, num_nodes=1)

    class K3:
        _DEFAULT_MODEL_ORG: dict = {}
        _MEGATRON_MODEL_TYPE: dict = {}
        _NUM_LAYERS: dict = {}
        _NUM_EXPERTS: dict = {}

    seen = {}
    arm._fixture_args(a, K3, lambda **kw: seen.update(kw), 896)
    assert (seen["rollout_batch_size"], seen["n_samples_per_prompt"]) == (8, 8)
    assert seen["rollout_max_response_len"] == 3072 and seen["rollout_max_concurrency"] == 64
    assert seen["reward_model"] == "deterministic_random"


def test_fixed_length_flag_names_the_generate_function():
    from rl_engine.integrations.orchestrators.miles.kimi_k31_megatron import fixed_length

    assert arm.fixed_length_args(False) == ""
    assert shlex.split(arm.fixed_length_args(True)) == [
        "--custom-generate-function-path", fixed_length.PATH,
    ]  # fmt: skip


def test_full_checkpoint_cell_takes_the_fixed_response_length(monkeypatch):
    _fake_recipe(monkeypatch)
    args = arm._full_checkpoint_args(_ns(fixed_response_len=True), 896)
    assert arm.FIXED_LENGTH_GENERATE in shlex.split(args.extra_args)
