#!/usr/bin/env bash
# Strict Muse-Glimmer LoRA GRPO on Miles (plan W9): one gated run on the box's GPU queue.
#   scripts/miles_e2e_lora/run.sh [--gpus 0,1] [--cap 900] [--no-queue] -- <launch run args>
# --no-queue: the caller already holds the GPUs (e.g. m2_controls.sh inside its own gpu_run.sh job); a nested
# gpu_run.sh would wait on the outer job's locks until its cap (rehearsal-L16 finding 2).
# e.g. scripts/miles_e2e_lora/run.sh -- --model ~/rlk-muse/probes/phaseB/bcuts/m10-L16 \
#        --data ~/rlk-muse/data/m2-mix/selected-full/m10 --reward-fn ~/rlk-muse/probes/m2/reward_fn.py:miles_reward \
#        --steps 10 --out ~/rlk-muse/out-miles/track-m/m2-m10-L16 [--control nc-a|nc-b|nc-c] [--passthrough] [--no-gen2]
# 8x H100 (plan item 23; 4 strict SGLang TP1 engines on GPUs 4-7 + TorchTitan FSDP2 DP4 on GPUs 0-3; the launcher
# checks that 8 GPUs are visible): CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 scripts/miles_e2e_lora/run.sh --no-queue --
#        --config configs/integrations/orchestrators/miles/muse_glimmer_8x_disagg.yaml --model ~/models/Muse-Glimmer-30B ...
#   (--no-queue: gpu_run.sh is the 2-GPU box's queue; --cap sets the launcher timeout to cap - 60 s)
# Never `python -I` with PYTHONPATH (plan item 15); the launcher exports the strict env before its private `ray start`.
set -euo pipefail
HERE=$(cd "$(dirname "$0")/../.." && pwd)
GPUS=0,1 CAP=900 PRIO=--priority QUEUE=1
while [ $# -gt 0 ]; do
  case $1 in
    --gpus) GPUS=$2; shift 2 ;;
    --cap) CAP=$2; shift 2 ;;
    --normal) PRIO=; shift ;;
    --no-queue) QUEUE=0; shift ;;
    --) shift; break ;;
    *) echo "unknown option $1 (fail closed)"; exit 2 ;;
  esac
done
# env.sh reads $1 as the venv dir: pass it explicitly (the script's own args would leak in)
source "$HOME/rlk-muse/envs/miles-env/env.sh" "$HOME/rlk-muse/miles-env"
# CPU preflight first (pinned checkout, staging, env, recipe): a broken launch never takes a GPU slot
env PYTHONPATH="$HERE" "$PY" -s -m rl_engine.integrations.orchestrators.miles.muse_glimmer.launch preflight "$@" > /dev/null
RUN=(env PYTHONPATH="$HERE" "$PY" -s -m rl_engine.integrations.orchestrators.miles.muse_glimmer.launch run
     --timeout $((CAP - 60)) "$@")
if [ "$QUEUE" = 0 ]; then
  exec "${RUN[@]}"
fi
exec "$HOME/rlk-muse/kernels/gpu_run.sh" $PRIO "$GPUS" "$CAP" "${RUN[@]}"
