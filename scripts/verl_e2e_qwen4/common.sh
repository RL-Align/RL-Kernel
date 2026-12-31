#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# verl 73b8661, VeOmni 3336c403 (QW4-07), vLLM ea639809b (QW4-61).
# Install this checkout on all workers. Use the QW4-01 BF16 snapshot (HF 849378c8).
# Export CHECKPOINT (shared local path), DATASET_TRAIN and DATASET_VAL
# (text parquet with verl reward metadata). Set DRY_RUN=1 to inspect argv.
# Example: TRAIN_STEPS=10 KV_FP4=off bash run_qwen4_35b_a3b_veomni.sh
set -euo pipefail

die() { echo "Qwen4 GRPO: $*" >&2; exit 2; }

engine=$1
shift
: "${CHECKPOINT:?set CHECKPOINT}" "${DATASET_TRAIN:?set DATASET_TRAIN}" "${DATASET_VAL:?set DATASET_VAL}"
OUT_DIR=${OUT_DIR:-artifacts/qwen4}
NNODES=${NNODES-1}
GPUS_PER_NODE=${GPUS_PER_NODE-8}
EP_SIZE=${EP_SIZE-8}
SP_SIZE=${SP_SIZE-2}
PLE_PARALLEL_SIZE=${PLE_PARALLEL_SIZE-8}
ROLLOUT_TP_SIZE=${ROLLOUT_TP_SIZE-4}
TRAIN_BATCH_SIZE=${TRAIN_BATCH_SIZE-64}
PPO_MINI_BATCH_SIZE=${PPO_MINI_BATCH_SIZE-64}
ROLLOUT_N=${ROLLOUT_N-8}
MAX_MODEL_LEN=${MAX_MODEL_LEN-4096}
MAX_PROMPT_LENGTH=${MAX_PROMPT_LENGTH-2048}
GPU_MEM_UTIL=${GPU_MEM_UTIL-0.55}
SEED=${SEED-42}
TRAIN_STEPS=${TRAIN_STEPS-1}
KV_FP4=${KV_FP4-on}
DRY_RUN=${DRY_RUN-0}

for name in NNODES GPUS_PER_NODE EP_SIZE SP_SIZE PLE_PARALLEL_SIZE ROLLOUT_TP_SIZE \
    TRAIN_BATCH_SIZE PPO_MINI_BATCH_SIZE ROLLOUT_N MAX_MODEL_LEN MAX_PROMPT_LENGTH TRAIN_STEPS; do
    [[ ${!name} =~ ^[1-9][0-9]{0,7}$ ]] || die "$name must be a positive integer"
done
[[ $SEED =~ ^(0|[1-9][0-9]{0,8})$ ]] || die "invalid SEED"
[[ $DRY_RUN =~ ^[01]$ ]] || die "DRY_RUN must be 0 or 1"
[[ $GPU_MEM_UTIL =~ ^0\.[0-9]*[1-9][0-9]*$ ]] || die "expected 0 < GPU_MEM_UTIL < 1"
(( MAX_PROMPT_LENGTH < MAX_MODEL_LEN && MAX_MODEL_LEN <= 1048576 )) || die "invalid context lengths"
world=$((NNODES * GPUS_PER_NODE))
(( world % EP_SIZE == 0 && 256 % EP_SIZE == 0 )) || die "invalid expert partition"
(( world % SP_SIZE == 0 && 16 % SP_SIZE == 0 )) || die "invalid Ulysses partition"
(( world % PLE_PARALLEL_SIZE == 0 && 128 % PLE_PARALLEL_SIZE == 0 )) || die "invalid PLE partition"
(( GPUS_PER_NODE % ROLLOUT_TP_SIZE == 0 && 16 % ROLLOUT_TP_SIZE == 0 )) || die "invalid rollout TP"
(( ROLLOUT_N > 1 && TRAIN_BATCH_SIZE % PPO_MINI_BATCH_SIZE == 0 &&
   PPO_MINI_BATCH_SIZE * ROLLOUT_N % (world / SP_SIZE) == 0 )) || die "invalid GRPO batch or group"

# Quote paths for Hydra as well as the shell. Reject OmegaConf interpolation.
for value in "$CHECKPOINT" "$DATASET_TRAIN" "$DATASET_VAL" "$OUT_DIR"; do
    case "$value" in *"'"*|*\\*|*"\${"*|*$'\n'*) die "unsupported character in path" ;; esac
done
# Only pass through reporting options. Arbitrary overrides can undo the precision gates.
for arg in "$@"; do
    [[ $arg =~ ^trainer\.(project_name|experiment_name)=[a-zA-Z0-9_.-]+$ ]] ||
        die "unsupported override: $arg"
done

case "$KV_FP4" in
    on)  profile=BF16_KV_FP4; cache=nvfp4; fp4=true; recipe=e4m3-per16/vllm-90d317c0 ;;
    off) profile=BF16_KV_FP4_OFF; cache=auto; fp4=false; recipe=null ;;
    *) die "KV_FP4 must be on or off" ;;
esac
[[ ${VLLM_BATCH_INVARIANT:-0} == 0 ]] || die "vLLM PLE_SHORT_CONV_ATTN rejects batch invariance"

actor=actor_rollout_ref.actor
train=$actor.$engine
rollout=actor_rollout_ref.rollout
vllm=+$rollout.engine_kwargs.vllm
args=(
    model_engine="$engine"
    trainer.use_v1=true trainer.v1.trainer_mode=sync
    trainer.nnodes="$NNODES" trainer.n_gpus_per_node="$GPUS_PER_NODE"
    trainer.total_training_steps="$TRAIN_STEPS" trainer.save_freq=50 trainer.test_freq=50
    trainer.resume_mode=disable trainer.val_before_train=false 'trainer.logger=[console]'
    "trainer.default_local_dir='$OUT_DIR/${engine}_${profile}_${TRAIN_STEPS}'"
    "actor_rollout_ref.model.path='$CHECKPOINT'" "actor_rollout_ref.model.tokenizer_path='$CHECKPOINT'"
    actor_rollout_ref.model.trust_remote_code=true actor_rollout_ref.model.use_remove_padding=true
    actor_rollout_ref.model.enable_gradient_checkpointing=true actor_rollout_ref.model.mtp.enable=false
    "data.train_files='$DATASET_TRAIN'" "data.val_files='$DATASET_VAL'"
    data.seed="$SEED" data.shuffle=true data.train_batch_size="$TRAIN_BATCH_SIZE"
    data.max_prompt_length="$MAX_PROMPT_LENGTH" data.max_response_length="$((MAX_MODEL_LEN - MAX_PROMPT_LENGTH))"
    data.truncation=error data.filter_overlong_prompts=true data.return_raw_chat=true
    +data.apply_chat_template_kwargs.enable_thinking=true +data.apply_chat_template_kwargs.reasoning_effort=high
    algorithm.adv_estimator=grpo algorithm.use_kl_in_reward=false reward.reward_manager.name=naive
    algorithm.rollout_correction.rollout_is=null algorithm.rollout_correction.bypass_mode=false
    algorithm.rollout_correction.score_centering=false
    "$actor.use_kl_loss=false" "$actor.entropy_coeff=0.0" "$actor.policy_loss.loss_mode=vanilla"
    "$actor.optim.lr_warmup_steps_ratio=0.0" "$actor.optim.lr=1e-6" "$actor.optim.betas=[0.9,0.999]"
    "$actor.optim.weight_decay=0.01" "$actor.optim.clip_grad=1.0" "$actor.optim.lr_scheduler_type=cosine"
    "$actor.ppo_mini_batch_size=$PPO_MINI_BATCH_SIZE" "$actor.use_dynamic_bsz=true"
    "$actor.ppo_max_token_len_per_gpu=$MAX_MODEL_LEN"
    "$train.seed=$SEED" "$train.param_offload=true" "$train.optimizer_offload=true"
    "$train.expert_parallel_size=$EP_SIZE" "$train.ple_parallel_size=$PLE_PARALLEL_SIZE"
    "$rollout.full_determinism=false" "$rollout.disaggregation.enabled=false" "$rollout.external_kv_cache_invalidation=reset"
    "$rollout.name=vllm" "$rollout.dtype=bfloat16" "$rollout.seed=$SEED"
    "$rollout.quantization.moe=null" "$rollout.quantization.linear=null"
    "$rollout.n=$ROLLOUT_N" "$rollout.temperature=1.0" "$rollout.top_p=1.0" "$rollout.top_k=-1"
    "$rollout.max_model_len=$MAX_MODEL_LEN" "$rollout.gpu_memory_utilization=$GPU_MEM_UTIL"
    "$rollout.tensor_model_parallel_size=$ROLLOUT_TP_SIZE" "$rollout.data_parallel_size=1"
    "$rollout.pipeline_model_parallel_size=1" "$rollout.expert_parallel_size=1"
    "$rollout.enable_rollout_routing_replay=true" "$rollout.disable_log_stats=false"
    "$rollout.logprobs_mode=raw_logprobs" "$rollout.calculate_log_probs=true"
    "$rollout.log_prob_use_dynamic_bsz=true" "$rollout.log_prob_max_token_len_per_gpu=$MAX_MODEL_LEN"
    "$vllm.kv_cache_dtype=$cache" "$vllm.mamba_ssm_cache_dtype=float32"
    "$vllm.attention_config.indexer_kv_dtype=bf16"
)

# QW4-54 synchronizes frozen PLE and weight versions on native vLLM too.
modules=rl_engine.integrations.qwen4.verl_plugin
case "$engine" in
    veomni)
        plugins='' mode=0
        modules="rl_engine.integrations.qwen4.verl_veomni.recipe,$modules"
        args+=(
            "$actor.optim.optimizer=adamw" "$train.enable_full_shard=true" "$train.mixed_precision=true"
            "$train.ulysses_parallel_size=$SP_SIZE" "$train.ep_sharded_stream_load=true"
            "$train.freeze_ple_embeddings=true" "$train.frozen_ple_dtype=bfloat16"
            "$train.enable_fsdp_offload=false" "$train.enable_async_activation_offload=false"
            "$train.router_replay.mode=R3" "$train.moe_implementation=fused_triton"
            "$train.rms_norm_gated_implementation=fla" "$train.causal_conv1d_implementation=fla"
            "$train.chunk_gated_delta_rule_implementation=fla" "$train.qsa_attention_implementation=tilelang"
        )
        ;;
    rlkernel)
        [[ ${RL_KERNEL_QWEN4_ROLLOUT-strict} == strict ]] || die "only strict rollout is supported"
        plugins=rl_kernel mode=strict
        # Preview against theBestCastle97/RL-Kernel@48b47597 (QW4-50 scaffold).
        # Neither the engine nor strict vLLM registration is available on the base branch.
        echo "Blocked: need QW4-50 full training and R3 plus QW4-48 strict rollout (#1121)." >&2
        args+=(
            "hydra.searchpath=[pkg://rl_engine.integrations.qwen4.verl_config]"
            actor_rollout_ref.model.external_lib=rl_engine.integrations.qwen4.verl_engine
            "$actor.optim.optimizer=AdamW" "$train.strict_mode=true" "$train.full_param=true"
            "$train.fsdp_full_shard=true" "$train.ulysses_sp_size=$SP_SIZE"
            "$train.ple_frozen=true" "$train.ple_storage_dtype=bfloat16"
            "$train.activation_recompute=true" "$train.max_model_len=$MAX_MODEL_LEN"
            "$train.enable_r3_replay=true" "$train.enable_qsa_replay=true"
            "$train.kv_fp4=$fp4" "$train.kv_recipe_id=$recipe" "$train.checkpoint_format=bf16"
            "$train.gdn_state_dtype=float32" "$train.qsa_indexer_dtype=bfloat16"
        )
        ;;
    *) die "unknown engine" ;;
esac

# Ray actors may start on another node with different inherited variables.
worker_env=(
    "VERL_USE_EXTERNAL_MODULES=$modules" "VLLM_PLUGINS=$plugins" "RL_KERNEL_QWEN4_ROLLOUT=$mode"
    VERL_USE_EXTERNAL_PLUGINS=none RL_KERNEL_VLLM_INTEGRATION=0
    RL_KERNEL_DSV4_ROLLOUT=0 RL_KERNEL_DSV41_ROLLOUT=0 RLK_QWEN4_CAPTURE_QSA=0
    "CHECKPOINT=$CHECKPOINT" "KV_FP4=$KV_FP4" "EP_SIZE=$EP_SIZE" "SP_SIZE=$SP_SIZE"
    "PLE_PARALLEL_SIZE=$PLE_PARALLEL_SIZE"
)
for binding in "${worker_env[@]}"; do
    args+=("+ray_kwargs.ray_init.runtime_env.env_vars.${binding%%=*}='${binding#*=}'")
done
cmd=(env "${worker_env[@]}" "${PYTHON_BIN:-python3}" -m verl.trainer.main_ppo "${args[@]}" "$@")
if (( DRY_RUN )); then
    printf '%q ' "${cmd[@]}"
    printf '\n'
elif [[ $engine == rlkernel ]]; then
    exit 1
else
    exec "${cmd[@]}"
fi
