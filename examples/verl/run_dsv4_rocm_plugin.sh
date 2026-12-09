#!/usr/bin/env bash
# DeepSeek-V4 Flash ROCm GRPO with the RL-Kernel verl Plugin.
# Requires pinned official verl, vLLM and RL-Kernel revisions in one ROCm environment.
set -euo pipefail

MODEL_PATH=${MODEL_PATH:?Set MODEL_PATH to the original 43-layer DeepSeek-V4-Flash checkpoint}
DATA=${DATA:?Set DATA to the DAPO-Math-17k parquet directory}
NNODES=${NNODES:?Set NNODES to the validated node count}
NGPUS_PER_NODE=${NGPUS_PER_NODE:?Set NGPUS_PER_NODE to the validated GPUs per node}
ACTOR_PP=${ACTOR_PP:?Set ACTOR_PP to the validated Actor PP size}
ACTOR_EP=${ACTOR_EP:?Set ACTOR_EP to the validated Actor EP size}
ROLLOUT_TP=${ROLLOUT_TP:?Set ROLLOUT_TP to the validated Rollout TP size}
TOTAL_TRAINING_STEPS=${TOTAL_TRAINING_STEPS:-3}
PROJECT_NAME=${PROJECT_NAME:-rlkernel_dsv4_rocm}
EXPERIMENT_NAME=${EXPERIMENT_NAME:-dsv4_rocm_plugin_$(date +%Y%m%d_%H%M%S)}

export RL_KERNEL_VLLM_INTEGRATION=1

python3 -m verl.trainer.main_ppo \
  'hydra.searchpath=[pkg://rl_engine.integrations.orchestrators.verl.verl_config]' \
  model_engine=rlk_megatron \
  actor_rollout_ref.model.external_lib=rl_engine.integrations.orchestrators.verl.dsv4_plugin \
  algorithm.adv_estimator=grpo \
  algorithm.use_kl_in_reward=False \
  data.train_files="$DATA/train.parquet" \
  data.val_files="$DATA/test.parquet" \
  data.prompt_key=prompt \
  data.train_batch_size=8 \
  data.max_prompt_length=1024 \
  data.max_response_length=7168 \
  data.filter_overlong_prompts=False \
  data.truncation=left \
  data.trust_remote_code=True \
  +data.continuous_token.enable=True \
  +data.continuous_token.model_family=deepseek_v4 \
  reward.reward_manager.name=dapo \
  actor_rollout_ref.model.path="$MODEL_PATH" \
  actor_rollout_ref.model.use_remove_padding=True \
  actor_rollout_ref.model.trust_remote_code=True \
  actor_rollout_ref.actor.strategy=megatron \
  actor_rollout_ref.actor.megatron.pipeline_model_parallel_size="$ACTOR_PP" \
  actor_rollout_ref.actor.megatron.tensor_model_parallel_size=1 \
  actor_rollout_ref.actor.megatron.expert_model_parallel_size="$ACTOR_EP" \
  actor_rollout_ref.actor.megatron.expert_tensor_parallel_size=1 \
  actor_rollout_ref.actor.megatron.context_parallel_size=1 \
  actor_rollout_ref.actor.megatron.rlk_allow_right_padding=True \
  actor_rollout_ref.actor.use_kl_loss=False \
  actor_rollout_ref.actor.entropy_coeff=0 \
  actor_rollout_ref.actor.ppo_mini_batch_size=8 \
  actor_rollout_ref.actor.use_dynamic_bsz=True \
  actor_rollout_ref.actor.ppo_max_token_len_per_gpu=8192 \
  actor_rollout_ref.actor.optim.lr=1e-6 \
  actor_rollout_ref.actor.optim.weight_decay=0 \
  actor_rollout_ref.rollout.name=vllm \
  actor_rollout_ref.rollout.tensor_model_parallel_size="$ROLLOUT_TP" \
  actor_rollout_ref.rollout.pipeline_model_parallel_size=1 \
  actor_rollout_ref.rollout.data_parallel_size=1 \
  actor_rollout_ref.rollout.expert_parallel_size=1 \
  actor_rollout_ref.rollout.calculate_log_probs=True \
  actor_rollout_ref.rollout.logprobs_mode=raw_logprobs \
  actor_rollout_ref.rollout.load_format=safetensors \
  actor_rollout_ref.rollout.enable_prefix_caching=False \
  actor_rollout_ref.rollout.enable_sleep_mode=False \
  actor_rollout_ref.rollout.gpu_memory_utilization=0.80 \
  +actor_rollout_ref.rollout.engine_kwargs.vllm.worker_extension_cls=rl_engine.integrations.engines.rollout.vllm.dsv4_worker_extension.RLKDsv4WorkerExtension \
  trainer.project_name="$PROJECT_NAME" \
  trainer.experiment_name="$EXPERIMENT_NAME" \
  trainer.nnodes="$NNODES" \
  trainer.n_gpus_per_node="$NGPUS_PER_NODE" \
  trainer.total_training_steps="$TOTAL_TRAINING_STEPS" \
  trainer.total_epochs=1 \
  trainer.logger='["console","wandb"]' \
  trainer.val_before_train=False \
  trainer.test_freq=-1 \
  trainer.save_freq=-1 \
  "$@"
