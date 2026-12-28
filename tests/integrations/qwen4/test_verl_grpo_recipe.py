# SPDX-License-Identifier: Apache-2.0
"""CPU command and guard tests. No verl, CUDA, Ray or checkpoint required."""

import os
import runpy
import shlex
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
SCRIPTS = ROOT / "scripts/verl_e2e_qwen4"
ACTOR = "actor_rollout_ref.actor."
ROLLOUT = "actor_rollout_ref.rollout."
VLLM = "+" + ROLLOUT + "engine_kwargs.vllm."
RAY = "+ray_kwargs.ray_init.runtime_env.env_vars."
BASE = {
    "PATH": os.environ["PATH"],
    "CHECKPOINT": "/models/Qwen4 snapshot",
    "DATASET_TRAIN": "/data/train a,b.parquet",
    "DATASET_VAL": "/data/val test.parquet",
    "OUT_DIR": "run results",
    "DRY_RUN": "1",
}


def launch(engine, *extra, **env):
    script = SCRIPTS / f"run_qwen4_35b_a3b_{engine}.sh"
    return subprocess.run([str(script), *extra], env=BASE | env, text=True, capture_output=True)


def preview(engine, *extra, **env):
    result = launch(engine, *extra, **env)
    assert result.returncode == 0, result.stderr
    argv = shlex.split(result.stdout)
    i = argv.index("-m")
    assert argv[0] == "env" and argv[i + 1] == "verl.trainer.main_ppo"
    bindings = dict(item.split("=", 1) for item in argv[1 : i - 1])
    args = dict(item.split("=", 1) for item in argv[i + 2 :])
    assert len(args) == len(argv) - i - 2
    for key, value in bindings.items():
        assert args.pop(RAY + key) == f"'{value}'"
    assert args.pop("model_engine") == engine
    return bindings, args, result.stderr


@pytest.mark.parametrize("steps", ["1", "10", "200"])
@pytest.mark.parametrize("kv,cache,suffix", [("on", "nvfp4", ""), ("off", "auto", "_OFF")])
def test_matched_commands(steps, kv, cache, suffix):
    env = {"TRAIN_STEPS": steps, "KV_FP4": kv}
    native, a, _ = preview("veomni", **env)
    strict, b, warning = preview("rlkernel", **env)
    assert "QW4-50" in warning and "QW4-48" in warning
    assert native.pop("RL_KERNEL_QWEN4_ROLLOUT") == "0"
    assert strict.pop("RL_KERNEL_QWEN4_ROLLOUT") == "strict"
    assert native.pop("VLLM_PLUGINS") == ""
    assert strict.pop("VLLM_PLUGINS") == "rl_kernel"
    sync = "rl_engine.integrations.qwen4.verl_plugin"
    assert native.pop("VERL_USE_EXTERNAL_MODULES").split(",") == [
        "rl_engine.integrations.qwen4.verl_veomni.recipe",
        sync,
    ]
    assert strict.pop("VERL_USE_EXTERNAL_MODULES") == sync
    assert native == strict
    assert native["KV_FP4"] == kv
    for arm, args in [("veomni", a), ("rlkernel", b)]:
        output = f"run results/{arm}_BF16_KV_FP4{suffix}_{steps}"
        assert args.pop("trainer.default_local_dir") == f"'{output}'"

    assert b.pop("hydra.searchpath") == "[pkg://rl_engine.integrations.qwen4.verl_config]"
    assert (
        b.pop("actor_rollout_ref.model.external_lib") == "rl_engine.integrations.qwen4.verl_engine"
    )
    assert a.pop(ACTOR + "optim.optimizer") == "adamw"
    assert b.pop(ACTOR + "optim.optimizer") == "AdamW"
    va, rb = ACTOR + "veomni.", ACTOR + "rlkernel."
    for key in (
        "seed",
        "param_offload",
        "optimizer_offload",
        "expert_parallel_size",
        "ple_parallel_size",
    ):
        assert a.pop(va + key) == b.pop(rb + key)
    assert a.pop(va + "ulysses_parallel_size") == b.pop(rb + "ulysses_sp_size") == "2"
    assert a.pop(va + "freeze_ple_embeddings") == b.pop(rb + "ple_frozen") == "true"
    assert a.pop(va + "frozen_ple_dtype") == b.pop(rb + "ple_storage_dtype") == "bfloat16"
    assert a.pop(va + "enable_full_shard") == b.pop(rb + "fsdp_full_shard") == "true"
    assert a.pop(va + "router_replay.mode") == "R3"
    assert (
        a.pop(va + "enable_fsdp_offload")
        == a.pop(va + "enable_async_activation_offload")
        == "false"
    )
    assert a.pop(va + "mixed_precision") == a.pop(va + "ep_sharded_stream_load") == "true"
    for op in ("moe", "rms_norm_gated", "causal_conv1d", "chunk_gated_delta_rule", "qsa_attention"):
        a.pop(va + op + "_implementation")
    for key in (
        "enable_r3_replay",
        "enable_qsa_replay",
        "strict_mode",
        "full_param",
        "activation_recompute",
    ):
        assert b.pop(rb + key) == "true"
    assert b.pop(rb + "max_model_len") == a[ROLLOUT + "max_model_len"]
    assert b.pop(rb + "gdn_state_dtype") == "float32"
    assert b.pop(rb + "qsa_indexer_dtype") == "bfloat16"
    assert b.pop(rb + "checkpoint_format") == "bf16"
    assert b.pop(rb + "kv_fp4") == str(kv == "on").lower()
    assert b.pop(rb + "kv_recipe_id") == ("e4m3-per16/vllm-90d317c0" if kv == "on" else "null")
    assert a == b
    assert a[ROLLOUT + "full_determinism"] == a["actor_rollout_ref.model.mtp.enable"] == "false"
    assert a["trainer.v1.trainer_mode"] == "sync"
    assert a["trainer.total_training_steps"] == steps
    assert a["algorithm.adv_estimator"] == "grpo"
    assert a["algorithm.rollout_correction.rollout_is"] == "null"
    assert a["algorithm.rollout_correction.score_centering"] == "false"
    assert a["data.train_batch_size"] == a[ACTOR + "ppo_mini_batch_size"] == "64"
    assert a[ROLLOUT + "n"] == "8"
    assert a[ROLLOUT + "enable_rollout_routing_replay"] == "true"
    assert a[ROLLOUT + "logprobs_mode"] == "raw_logprobs"
    assert a[ROLLOUT + "calculate_log_probs"] == "true"
    assert a[ROLLOUT + "quantization.moe"] == "null"
    assert a[VLLM + "kv_cache_dtype"] == cache
    assert a[VLLM + "mamba_ssm_cache_dtype"] == "float32"
    assert a[VLLM + "attention_config.indexer_kv_dtype"] == "bf16"


def test_native_overrides_and_plugin_isolation():
    env, args, _ = preview(
        "veomni",
        "trainer.experiment_name=smoke",
        GPUS_PER_NODE="4",
        EP_SIZE="4",
        PLE_PARALLEL_SIZE="4",
        SP_SIZE="1",
        ROLLOUT_TP_SIZE="2",
        SEED="0",
        GPU_MEM_UTIL="0.6",
        MAX_MODEL_LEN="8192",
        RL_KERNEL_QWEN4_ROLLOUT="strict",
        VLLM_PLUGINS="rl_kernel",
        VERL_USE_EXTERNAL_MODULES="other",
        RLK_QWEN4_CAPTURE_QSA="1",
        RL_KERNEL_VLLM_INTEGRATION="1",
    )
    assert env["RL_KERNEL_QWEN4_ROLLOUT"] == env["RLK_QWEN4_CAPTURE_QSA"] == "0"
    assert env["RL_KERNEL_VLLM_INTEGRATION"] == "0"
    assert env["VLLM_PLUGINS"] == "" and "other" not in env["VERL_USE_EXTERNAL_MODULES"]
    assert args["trainer.experiment_name"] == "smoke"
    assert args["data.seed"] == args[ACTOR + "veomni.seed"] == args[ROLLOUT + "seed"] == "0"
    assert args["data.max_response_length"] == "6144"
    assert args[ROLLOUT + "gpu_memory_utilization"] == "0.6"
    assert args[ROLLOUT + "tensor_model_parallel_size"] == "2"
    assert args[ACTOR + "veomni.expert_parallel_size"] == "4"
    assert args[ACTOR + "veomni.ulysses_parallel_size"] == "1"
    assert args[ACTOR + "veomni.ple_parallel_size"] == "4"
    assert args["actor_rollout_ref.model.path"] == args["actor_rollout_ref.model.tokenizer_path"]
    assert args["data.train_files"] == "'/data/train a,b.parquet'"
    assert args["data.val_files"] == "'/data/val test.parquet'"


@pytest.mark.parametrize("engine", ["veomni", "rlkernel"])
@pytest.mark.parametrize(
    "invalid",
    [
        "CHECKPOINT=",
        "DATASET_TRAIN=",
        "DATASET_VAL=",
        "GPUS_PER_NODE=0",
        "NNODES=-1",
        "EP_SIZE=3",
        "SP_SIZE=5",
        "PLE_PARALLEL_SIZE=16",
        "ROLLOUT_TP_SIZE=0",
        "SEED=1+1",
        "TRAIN_STEPS=08",
        "ROLLOUT_N=1",
        "PPO_MINI_BATCH_SIZE=17",
        "VLLM_BATCH_INVARIANT=1",
        "GPU_MEM_UTIL=1.2",
        "MAX_MODEL_LEN=2048",
        "KV_FP4=fp8",
        "DRY_RUN=yes",
        "CHECKPOINT=${oc.env:HOME}",
    ],
)
def test_bad_input(engine, invalid):
    key, value = invalid.split("=")
    result = launch(engine, **{key: value})
    assert result.returncode != 0 and result.stderr and not result.stdout


def test_no_fallback_or_arbitrary_overrides():
    for arg in (
        "quantization.moe=MXFP8",
        "quantization.moe=MXFP4",
        "logprobs_mode=processed_logprobs",
    ):
        assert launch("veomni", ROLLOUT + arg).returncode != 0
    assert launch("rlkernel", RL_KERNEL_QWEN4_ROLLOUT="shared_logprob").returncode != 0
    result = launch("rlkernel", DRY_RUN="0", PYTHON_BIN="/usr/bin/true")
    assert result.returncode != 0 and "QW4-50" in result.stderr


def test_native_exec_matches_preview_and_preserves_status(tmp_path):
    probe = tmp_path / "argv probe"
    probe.write_text('#!/bin/sh\nprintf \'%s\\n\' "$KV_FP4" "$@"\nexit 17\n')
    probe.chmod(0o755)
    env = {"PYTHON_BIN": str(probe), "KV_FP4": "off"}
    argv = shlex.split(launch("veomni", **env).stdout)
    result = launch("veomni", DRY_RUN="0", **env)
    assert result.returncode == 17
    assert result.stdout.splitlines() == ["off", *argv[argv.index(str(probe)) + 1 :]]


@pytest.mark.parametrize("kv", ["on", "off"])
def test_training_profile(monkeypatch, kv):
    pytest.importorskip("torch")
    from rl_engine.integrations.qwen4 import verl_veomni

    registered = []
    monkeypatch.setattr(verl_veomni, "register_qwen4_verl_veomni", registered.append)
    checkpoint = str(ROOT / "tests/models/qwen4/fixtures")
    env, _, _ = preview("veomni", CHECKPOINT=checkpoint, KV_FP4=kv)
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    runpy.run_module(env["VERL_USE_EXTERNAL_MODULES"].split(",")[0])
    (config,) = registered
    _, args, _ = preview("rlkernel", CHECKPOINT=checkpoint, KV_FP4=kv)
    assert config.expected_profile.value in args["trainer.default_local_dir"]
    assert config.require_cuda_kv_backend == config.kv_fp4_enabled == (kv == "on")
    assert (config.kv_recipe_id or "null") == args[ACTOR + "rlkernel.kv_recipe_id"]
