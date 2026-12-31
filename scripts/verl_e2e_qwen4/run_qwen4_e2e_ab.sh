#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
#
# Paired A/B GRPO launcher for Qwen4-35B-A3B CUDA BF16 (QW4-61).
# Mirrors scripts/verl_e2e_lora/experiments.sh while keeping Path A (verl Native
# VeOmni + vLLM) and Path B (verl + RL-Kernel strict) identically configured.
#
# Pinned verl revision: 73b8661 (shared with #1120 / QW4-65).
# Note: RL_KERNEL_QWEN4_ROLLOUT=strict (#1121) is separate from vLLM's
# VLLM_BATCH_INVARIANT=1, which vLLM intentionally disables for dilated PLE.
#
# Usage:
#   STAGE=rollout_probe CHECKPOINT=/path/to/Qwen4-35B-A3B bash run_qwen4_e2e_ab.sh
#   DRY_RUN=1 STAGE=ab_10step ARM=both KV_FP4=on bash run_qwen4_e2e_ab.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

STAGE="${STAGE:-preflight}"
ARM="${ARM:-both}"
KV_FP4="${KV_FP4:-on}"
DRY_RUN="${DRY_RUN:-0}"
PYTHON_BIN="${PYTHON_BIN:-python3}"

CHECKPOINT="${CHECKPOINT:-/aic-efs/aic-infer/models/vlm/Qwen4-35B-A3B}"
DATASET_TRAIN="${DATASET_TRAIN:-/data3/cuigeng/data/dapo_math_17k.parquet}"
OUT_DIR="${OUT_DIR:-/data3/cuigeng/tmp/qw4_61_runs}"
# Path B modules land with QW4-50; override if testing an alternate integration package.
PATH_B_CONFIG_PKG="${PATH_B_CONFIG_PKG:-rl_engine.integrations.qwen4.verl_config}"
PATH_B_EXTERNAL_LIB="${PATH_B_EXTERNAL_LIB:-rl_engine.integrations.qwen4.verl_engine}"

# Pinned topology (override for 2x8 or H200/B200 reference runs).
NNODES="${NNODES:-1}"
GPUS_PER_NODE="${GPUS_PER_NODE:-8}"
FSDP_SIZE="${FSDP_SIZE:-$((NNODES * GPUS_PER_NODE))}"
EP_SIZE="${EP_SIZE:-8}"
SP_SIZE="${SP_SIZE:-2}"
PLE_PARALLEL_SIZE="${PLE_PARALLEL_SIZE:-8}"
ROLLOUT_TP_SIZE="${ROLLOUT_TP_SIZE:-4}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-4096}"
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.55}"
SEED="${SEED:-42}"
TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-64}"
PPO_MINI_BATCH_SIZE="${PPO_MINI_BATCH_SIZE:-64}"
ROLLOUT_N="${ROLLOUT_N:-8}"

HF_MODULES_DIR="${HF_HOME:-${HOME}/.cache/huggingface}/modules"
RUN_PYTHONPATH="${REPO_ROOT}:${HF_MODULES_DIR}${PYTHONPATH:+:${PYTHONPATH}}"

case "${KV_FP4}" in
  on)  KV_CACHE_DTYPE="nvfp4" ;;
  off) KV_CACHE_DTYPE="auto" ;;
  *)   echo "ERROR: KV_FP4 must be 'on' or 'off', got '${KV_FP4}'" >&2; exit 2 ;;
esac

case "${STAGE}" in
  preflight)
    CMD=(
      "${PYTHON_BIN}" "${SCRIPT_DIR}/harness.py"
      --mode preflight
      --checkpoint "${CHECKPOINT}"
      --fsdp-size "${FSDP_SIZE}"
      --ep-size "${EP_SIZE}"
      --sp-size "${SP_SIZE}"
      --ple-parallel-size "${PLE_PARALLEL_SIZE}"
      --tp-size "${ROLLOUT_TP_SIZE}"
    )
    echo "[QW4-61] ${CMD[*]}"
    [[ "${DRY_RUN}" == "1" ]] || PYTHONPATH="${RUN_PYTHONPATH}" "${CMD[@]}"
    exit 0
    ;;
  rollout_probe)
    CMD=(
      "${PYTHON_BIN}" "${SCRIPT_DIR}/harness.py"
      --mode vllm-rollout-probe
      --checkpoint "${CHECKPOINT}"
      --tp-size "${ROLLOUT_TP_SIZE}"
      --kv-cache-dtypes "nvfp4,auto"
      --max-model-len "${MAX_MODEL_LEN}"
      --gpu-memory-utilization "${GPU_MEM_UTIL}"
      --out-json "${OUT_DIR}/vllm_40l_probe.json"
    )
    echo "[QW4-61] ${CMD[*]}"
    [[ "${DRY_RUN}" == "1" ]] || PYTHONPATH="${RUN_PYTHONPATH}" "${CMD[@]}"
    exit 0
    ;;
  ab_1step)   STEPS=1 ;;
  ab_10step)  STEPS=10 ;;
  ab_200step) STEPS=200 ;;
  *) echo "ERROR: unknown STAGE='${STAGE}'" >&2; exit 2 ;;
esac

check_path_b_modules() {
  if [[ "${DRY_RUN}" != "1" ]]; then
    PYTHONPATH="${RUN_PYTHONPATH}" "${PYTHON_BIN}" -c \
      "import importlib.util, sys; mods = ('${PATH_B_CONFIG_PKG}', '${PATH_B_EXTERNAL_LIB}'); missing = [m for m in mods if importlib.util.find_spec(m) is None]; sys.exit(0 if not missing else f'ERROR: Path B modules not installed (requires QW4-50): {missing}')"
  fi
}

run_arm() {
  local arm="$1"
  local engine extra_flags=() extra_env=()
  if [[ "${arm}" == "path_a" ]]; then
    engine="veomni"
    extra_env+=("RL_KERNEL_QWEN4_ROLLOUT=0")
  elif [[ "${arm}" == "path_b" ]]; then
    engine="rlkernel"
    extra_env+=("RL_KERNEL_QWEN4_ROLLOUT=strict")
    extra_flags+=(
      "hydra.searchpath=[pkg://${PATH_B_CONFIG_PKG}]"
      "actor_rollout_ref.model.external_lib=${PATH_B_EXTERNAL_LIB}"
    )
  else
    echo "ERROR: unknown ARM='${arm}'" >&2
    exit 2
  fi

  local cmd=(
    "${PYTHON_BIN}" -m verl.trainer.main_ppo
    "model_engine=${engine}"
    "trainer.nnodes=${NNODES}"
    "trainer.n_gpus_per_node=${GPUS_PER_NODE}"
    "trainer.total_training_steps=${STEPS}"
    "data.train_files=${DATASET_TRAIN}"
    "data.train_batch_size=${TRAIN_BATCH_SIZE}"
    "actor_rollout_ref.model.path=${CHECKPOINT}"
    "actor_rollout_ref.model.trust_remote_code=True"
    "actor_rollout_ref.model.use_remove_padding=True"
    "actor_rollout_ref.actor.ppo_mini_batch_size=${PPO_MINI_BATCH_SIZE}"
    "actor_rollout_ref.actor.${engine}.seed=${SEED}"
    "actor_rollout_ref.actor.${engine}.fsdp_size=${FSDP_SIZE}"
    "actor_rollout_ref.actor.${engine}.param_offload=true"
    "actor_rollout_ref.actor.${engine}.optimizer_offload=true"
    "actor_rollout_ref.actor.${engine}.ulysses_parallel_size=${SP_SIZE}"
    "actor_rollout_ref.actor.${engine}.expert_parallel_size=${EP_SIZE}"
    "actor_rollout_ref.actor.${engine}.ple_parallel_size=${PLE_PARALLEL_SIZE}"
    "actor_rollout_ref.actor.${engine}.freeze_ple_embeddings=true"
    "actor_rollout_ref.actor.${engine}.router_replay.mode=R3"
    "actor_rollout_ref.rollout.name=vllm"
    "actor_rollout_ref.rollout.n=${ROLLOUT_N}"
    "actor_rollout_ref.rollout.tensor_model_parallel_size=${ROLLOUT_TP_SIZE}"
    "actor_rollout_ref.rollout.dtype=bfloat16"
    "actor_rollout_ref.rollout.gpu_memory_utilization=${GPU_MEM_UTIL}"
    "+actor_rollout_ref.rollout.engine_kwargs.vllm.kv_cache_dtype=${KV_CACHE_DTYPE}"
    "actor_rollout_ref.rollout.disable_log_stats=false"
    "actor_rollout_ref.rollout.enable_rollout_routing_replay=True"
    "actor_rollout_ref.rollout.calculate_log_probs=True"
    "actor_rollout_ref.rollout.max_model_len=${MAX_MODEL_LEN}"
    "algorithm.adv_estimator=grpo"
    "trainer.default_local_dir=${OUT_DIR}/${STAGE}/${arm}_kv_${KV_FP4}"
  )
  if (( ${#extra_flags[@]} > 0 )); then
    cmd+=("${extra_flags[@]}")
  fi

  local env_prefix=""
  if (( ${#extra_env[@]} > 0 )); then
    env_prefix="${extra_env[*]} "
  fi
  echo "[QW4-61][${STAGE}][${arm}][kv_fp4=${KV_FP4}] ${env_prefix}${cmd[*]}"
  if [[ "${DRY_RUN}" != "1" ]]; then
    env ${extra_env[@]+"${extra_env[@]}"} "PYTHONPATH=${RUN_PYTHONPATH}" "${cmd[@]}"
  fi
}

case "${ARM}" in
  path_a) run_arm path_a ;;
  path_b)
    check_path_b_modules
    run_arm path_b
    ;;
  both)
    check_path_b_modules
    run_arm path_a
    run_arm path_b
    ;;
  *) echo "ERROR: ARM must be path_a, path_b, or both; got '${ARM}'" >&2; exit 2 ;;
esac
