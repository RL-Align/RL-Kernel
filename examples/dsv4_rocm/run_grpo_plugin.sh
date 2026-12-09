#!/usr/bin/env bash
set -euo pipefail

# Run the DSV4 ROCm Plugin with official verl + the RL-Kernel dsv4-rocm branch.
# Required environment: MODEL_PATH, TRAIN_FILES, VAL_FILES.
# Example: PROFILE=M2F-1 MODEL_PATH=/models/DSV4 TRAIN_FILES=/data/train.parquet \
#          VAL_FILES=/data/val.parquet bash examples/dsv4_rocm/run_grpo_plugin.sh

PROFILE="${PROFILE:-M2F-1}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.70}"
: "${MODEL_PATH:?Set MODEL_PATH to the original 43-layer DeepSeek-V4-Flash checkpoint}"
: "${TRAIN_FILES:?Set TRAIN_FILES to the original DAPO-Math-17k parquet path}"
: "${VAL_FILES:?Set VAL_FILES to the validation parquet path}"

case "$PROFILE" in
  M2F-1)
    NODES=2; ACTOR_PP=2; ACTOR_EP=8; ROLLOUT_TP=8; ROLLOUT_DP=2; ACTOR_SPLIT="22,21"
    ;;
  M2F-2)
    NODES=2; ACTOR_PP=2; ACTOR_EP=8; ROLLOUT_TP=4; ROLLOUT_DP=4; ACTOR_SPLIT="22,21"
    ;;
  M2F-3)
    NODES=2; ACTOR_PP=2; ACTOR_EP=4; ROLLOUT_TP=8; ROLLOUT_DP=2; ACTOR_SPLIT="22,21"
    ;;
  M4-1)
    NODES=4; ACTOR_PP=4; ACTOR_EP=8; ROLLOUT_TP=8; ROLLOUT_DP=4; ACTOR_SPLIT="11,11,11,10"
    ;;
  M4-2)
    NODES=4; ACTOR_PP=4; ACTOR_EP=8; ROLLOUT_TP=4; ROLLOUT_DP=8; ACTOR_SPLIT="11,11,11,10"
    ;;
  M4-3)
    NODES=4; ACTOR_PP=4; ACTOR_EP=4; ROLLOUT_TP=8; ROLLOUT_DP=4; ACTOR_SPLIT="11,11,11,10"
    ;;
  M2F-4|M2F-5|M4-4|M4-5)
    echo "$PROFILE requires the optional cross-node rank-placement extension; it is not enabled by this initial Plugin launcher." >&2
    exit 2
    ;;
  *)
    echo "Unsupported PROFILE=$PROFILE (supported: M2F-1..3, M4-1..3)" >&2
    exit 2
    ;;
esac

python -c "import verl, vllm, rl_engine; from verl.workers.rollout.vllm_rollout.bucketed_weight_transfer import BucketedWeightReceiver; from verl.workers.rollout.vllm_rollout.utils import vLLMColocateWorkerExtension"

CONFIG_DIR="$(python -c 'import pathlib, rl_engine; print(pathlib.Path(rl_engine.__file__).resolve().parent / "integrations/orchestrators/verl/verl_config")')"
if [[ ! -f "$CONFIG_DIR/dsv4_rocm_grpo.yaml" ]]; then
  echo "Plugin Hydra config not found: $CONFIG_DIR/dsv4_rocm_grpo.yaml" >&2
  exit 2
fi

export DSV4_MHC_BACKEND="${DSV4_MHC_BACKEND:-rocm_triton}"
export RLK_DSV4_PP_SPLIT="$ACTOR_SPLIT"
export VLLM_PP_LAYER_PARTITION=43
export VLLM_ROCM_USE_AITER="${VLLM_ROCM_USE_AITER:-1}"
export VLLM_ENABLE_V1_MULTIPROCESSING="${VLLM_ENABLE_V1_MULTIPROCESSING:-1}"
export HYDRA_FULL_ERROR=1

echo "DSV4 ROCm verl Plugin profile: $PROFILE"
echo "Nodes=$NODES Actor TP/PP/EP=1/$ACTOR_PP/$ACTOR_EP Rollout TP/PP/DP=$ROLLOUT_TP/1/$ROLLOUT_DP"
echo "This launcher uses the official verl synchronous hybrid engine and standard bucketed IPC."
echo "The profile is a candidate configuration; GPU qualification is still required."

python -m verl.trainer.main_ppo \
  --config-path "$CONFIG_DIR" \
  --config-name dsv4_rocm_grpo \
  trainer.nnodes="$NODES" \
  trainer.n_gpus_per_node=8 \
  rlk.nodes="$NODES" \
  rlk.actor_pp="$ACTOR_PP" \
  rlk.actor_ep="$ACTOR_EP" \
  rlk.rollout_tp="$ROLLOUT_TP" \
  rlk.rollout_dp="$ROLLOUT_DP" \
  actor_rollout_ref.model.path="$MODEL_PATH" \
  data.train_files="$TRAIN_FILES" \
  data.val_files="$VAL_FILES" \
  actor_rollout_ref.rollout.gpu_memory_utilization="$GPU_MEMORY_UTILIZATION" \
  "$@"
