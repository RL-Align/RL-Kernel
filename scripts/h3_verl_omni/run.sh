#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# One G6 run of the MiniMax-H3 x verl-omni recipe (README.md, sections 2-5).
#
#   bash run.sh gate    [hydra overrides]   # RL-Kernel R/R, 2 steps: the bitwise gate must be 0 on both
#   bash run.sh rr      [hydra overrides]   # RL-Kernel R/R, STEPS steps (default 8)
#   bash run.sh stock   [hydra overrides]   # stock verl-omni P/P on the same workload (FSDP2 + Ulysses SP2)
#   bash run.sh awake   [hydra overrides]   # rr with the rollout servers kept awake between steps (more memory)
#
# Layout (README "Parallel layouts"): ACTOR_TP x ACTOR_CP x ACTOR_DP over the 8 GPUs, default 4 x 1 x 2;
# ROLLOUT_TP defaults to ACTOR_TP. Other knobs: STEPS, LORA_GEMM (fast|ieee), ROLLOUT_GPU_MEM, RUN_TAG, and the batch
# shape TRAIN_PROMPTS, ROLLOUT_N, MINI_BATCH_PROMPTS (prompts per step, samples per prompt, prompts per optimizer step).
# Multi-node (NNODES > 1): start this script once per node with the same RUN_TAG, NODE_RANK 0..NNODES-1
# and MASTER_ADDR (the address of node 0); under Slurm all three come from the job (slurm/h3.sbatch).
# Output: $OUT_DIR/<variant>-<layout>-<RUN_TAG>/ with train.log, summary.json, run_info.txt.
set -uo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "$HERE/env.sh"
VARIANT=${1:-}
[[ $VARIANT =~ ^(gate|rr|stock|awake)$ ]] || { sed -n '3,15p' "$0"; exit 2; }
shift

# ---- topology and run directory (every node must agree on RUN) ----
RUN_STEPS=${STEPS:-8}
[[ $VARIANT == gate ]] && RUN_STEPS=2
export NODE_RANK=${NODE_RANK:-${SLURM_NODEID:-0}}
export RUN_TAG=${RUN_TAG:-${SLURM_JOB_ID:-$(date +%Y%m%d-%H%M%S)}}
export ACTOR_TP=${ACTOR_TP:-4} ACTOR_CP=${ACTOR_CP:-1} ACTOR_DP=${ACTOR_DP:-2}
# A TP1 rollout replica (whole DiT + text encoder) does not fit next to a TP1 actor: TP1 actors feed TP2 replicas.
export ROLLOUT_TP=${ROLLOUT_TP:-$((ACTOR_TP == 1 ? 2 : ACTOR_TP))}
LAYOUT=tp${ACTOR_TP}cp${ACTOR_CP}dp${ACTOR_DP}
((ROLLOUT_TP != ACTOR_TP)) && LAYOUT+=-rtp$ROLLOUT_TP
[[ $VARIANT == stock ]] && LAYOUT=fsdp2sp${ACTOR_SP:-2}
export RUN=$OUT_DIR/$VARIANT-$LAYOUT-$RUN_TAG
GPUS_PER_NODE=$((NUM_GPUS / NNODES))
if ((NNODES > 1)); then
  if [[ -z ${MASTER_ADDR:-} && -n ${SLURM_JOB_NODELIST:-} ]]; then
    head_host=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -1)
    MASTER_ADDR=$(getent ahostsv4 "$head_host" | awk 'NR==1{print $1}')
  fi
  export MASTER_ADDR=${MASTER_ADDR:?set MASTER_ADDR to node 0 address (NNODES > 1)}
  NODE_IP=${NODE_IP:-$(getent ahostsv4 "$(hostname)" | awk 'NR==1{print $1}')}
  export NODE_IP
  export RAY_PORT=${RAY_PORT:-$((20000 + $(cksum <<< "$RUN_TAG" | cut -d' ' -f1) % 20000))}
fi

# ---- optional container: re-run this script inside it (once per node) ----
source "$HERE/container.sh"
h3_reexec "$0" "$VARIANT" "$@"

# ---- process environment (inherited by Ray and every worker) ----
# A container user without a writable home (docker --user, enroot): caches go under the workspace.
if ! [[ -d ${HOME:-} && -w ${HOME:-} ]]; then export HOME=$H3_E2E_ROOT/home; mkdir -p "$HOME"; fi
export PATH=$H3_VENV/bin:${CUDA_HOME:-/usr/local/cuda}/bin:$PATH
export PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1 HF_HOME TOKENIZERS_PARALLELISM=false USE_TF=0 USE_FLAX=0
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 KERNEL_ALIGN_USE_FAST_MATH=0
export PYTHONPATH=$VERL_OMNI_DIR:$RLK_ROOT
export VLLM_WORKER_MULTIPROC_METHOD=spawn WANDB_MODE=offline
export VLLM_CACHE_ROOT=${VLLM_CACHE_ROOT:-$H3_E2E_ROOT/vllm-cache}
# Short, node-local temp paths: vLLM's IPC socket paths have a length limit. Compile caches node-local too
# (a Triton cache on a shared file system races between ranks).
export TMPDIR=/tmp/h3t$$ RAY_TMPDIR=/tmp/h3r$$
export TRITON_CACHE_DIR=/tmp/h3tc$$ TORCHINDUCTOR_CACHE_DIR=/tmp/h3ti$$
mkdir -p "$RUN" "$TMPDIR" "$RAY_TMPDIR"
# Slurm sets ROCR_VISIBLE_DEVICES with the allocation; verl's workers refuse it next to CUDA_VISIBLE_DEVICES.
unset ROCR_VISIBLE_DEVICES HIP_VISIBLE_DEVICES
cleanup() { [[ -n ${MON:-} ]] && kill $MON 2> /dev/null; rm -rf "${TMPDIR:?}" "${RAY_TMPDIR:?}" "${TRITON_CACHE_DIR:?}" "${TORCHINDUCTOR_CACHE_DIR:?}"; }
trap cleanup EXIT

# ---- this node: idle GPUs, memory sampler ----
# A node with more GPUs than the layout puts on it (e.g. 2 x 4 on 8-GPU nodes) uses its first GPUS_PER_NODE.
if [[ -z ${CUDA_VISIBLE_DEVICES:-} ]]; then
  CUDA_VISIBLE_DEVICES=$(nvidia-smi --query-gpu=index --format=csv,noheader | paste -sd,)
fi
IFS=, read -r -a vis <<< "$CUDA_VISIBLE_DEVICES"
if ((${#vis[@]} > GPUS_PER_NODE)); then CUDA_VISIBLE_DEVICES=$(IFS=,; echo "${vis[*]:0:GPUS_PER_NODE}"); fi
export CUDA_VISIBLE_DEVICES
SEL="-i $CUDA_VISIBLE_DEVICES"
ng=$(nvidia-smi $SEL --query-gpu=index --format=csv,noheader | wc -l)
busy=$(nvidia-smi $SEL --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1 > 1024' | wc -l)
nvidia-smi $SEL --query-gpu=index,name,driver_version,memory.total --format=csv,noheader > "$RUN/gpus_node$NODE_RANK.txt"
if ((ng != GPUS_PER_NODE || busy != 0)); then
  echo "node $NODE_RANK: need $GPUS_PER_NODE idle GPUs, see $ng with $busy in use (set CUDA_VISIBLE_DEVICES)" \
    | tee "$RUN/refused_node$NODE_RANK.txt"
  [[ $NODE_RANK == 0 ]] && touch "$RUN/.done"
  exit 96
fi
if ((NNODES > 1)) && [[ -d /dev/infiniband ]] && ! ldconfig -p | grep -q 'libibverbs\.so\.1'; then
  echo "node $NODE_RANK: WARNING: InfiniBand devices but no libibverbs here; NCCL will use TCP sockets across" \
    "nodes (install libibverbs1 ibverbs-providers, see setup.sh system)" | tee -a "$RUN/node$NODE_RANK.warn" >&2
fi
nvidia-smi $SEL --query-gpu=index,memory.used --format=csv,noheader,nounits -l 5 > "$RUN/smi_node$NODE_RANK.csv" &
MON=$!

# ---- node 0: one checkout per concurrent run, then build RL-Kernel on this GPU ----
build() {
  local lock=$RLK_ROOT/.h3-recipe-run.lock
  if ! mkdir "$lock" 2> /dev/null; then
    echo "another run uses this RL-Kernel checkout ($(cat "$lock/owner" 2> /dev/null)); its CUDA extension would be"
    echo "rebuilt under it. Give each concurrent run its own checkout (git worktree), or remove $lock if stale."
    return 3
  fi
  echo "$(hostname) $RUN" > "$lock/owner"
  LOCK_DIR=$lock
  local st
  st=$(git -C "$RLK_ROOT" status --porcelain --untracked-files=no) || { echo "git cannot read $RLK_ROOT"; return 3; }
  [[ -z $st ]] || { echo "$RLK_ROOT has local changes:"; echo "$st"; return 3; }
  echo "rl-kernel $(git -C "$RLK_ROOT" rev-parse HEAD) clean"
  (cd "$RLK_ROOT" && RL_KERNEL_H3_STRICT=1 RL_KERNEL_REQUIRE_EXT=1 MAX_JOBS=${MAX_JOBS:-32} \
    python setup.py build_ext --inplace > "$RUN/build.log" 2>&1) || { echo "build failed: $RUN/build.log"; return 3; }
  python - << PY > "$RUN/env.txt" 2>&1 || { echo "import check failed: $RUN/env.txt"; return 3; }
import os, torch, vllm, verl_omni
from rl_engine.backends.extension import _C
inside = lambda m, root: os.path.realpath(m.__file__).startswith(os.path.realpath(root) + "/")
print("torch", torch.__version__, "vllm", vllm.__version__, "cc", torch.cuda.get_device_capability(0))
assert inside(_C, "$RLK_ROOT") and inside(verl_omni, "$VERL_OMNI_DIR"), "imports do not come from the checkouts"
print("imports from the checkouts: True")
PY
}

launch() {
  cd "$VERL_OMNI_DIR" || return 2
  local A=actor_rollout_ref E=actor_rollout_ref.actor.rl_kernel_h3 args
  export TOTAL_TRAINING_STEPS=$RUN_STEPS OUTPUT_DIR=$RUN/out NUM_GPUS ACTOR_SP=${ACTOR_SP:-2}
  # Both arms run verl-omni's own T2VA script on the G6 workload, with validation off.
  args=(
    "data.train_batch_size=${TRAIN_PROMPTS:-4}" "$A.rollout.n=${ROLLOUT_N:-4}"
    "$A.actor.ppo_mini_batch_size=${MINI_BATCH_PROMPTS:-2}" "$A.rollout.step_execution=False"
    "++$A.rollout.engine_kwargs.vllm_omni.trust_remote_code=True" # the release's video VAE ships its code
    "trainer.nnodes=$NNODES" "trainer.n_gpus_per_node=$GPUS_PER_NODE" trainer.val_before_train=False
    trainer.test_freq=-1 trainer.save_freq=-1 trainer.rollout_data_save_freq=1 'trainer.logger=["console"]'
    "trainer.experiment_name=minimax_h3_g6_$VARIANT"
    # 16 train prompts at 4 per step = 4 steps per epoch
    "trainer.total_epochs=$((RUN_STEPS > 60 ? (RUN_STEPS + 3) / 4 : 15))"
  )
  [[ -n ${ROLLOUT_GPU_MEM:-} ]] && args+=("$A.rollout.gpu_memory_utilization=$ROLLOUT_GPU_MEM")
  # verl-omni's FA3 pair runs on Hopper only. The RL-Kernel arm never uses it.
  if [[ $VARIANT != stock ]] || ! nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | grep -q '^9\.'; then
    args+=("$A.model.attn_backend=native" "$A.rollout.rollout_attn_backend=TORCH_SDPA")
  fi
  # The RL-Kernel plug-in (README, section 6)
  [[ $VARIANT != stock ]] && args+=(
    "hydra.searchpath=[pkg://rl_engine.integrations.verl_omni.hydra_config]" +rl_kernel=h3_t2va_lora
    "$A.actor.strategy=rl_kernel_h3" "$E.tp=$ACTOR_TP" "$E.cp=$ACTOR_CP" "$E.dp=$ACTOR_DP" "$E.rollout_tp=$ROLLOUT_TP"
    "$E.lora_gemm=${LORA_GEMM:-fast}"
  )
  # awake: the rollout servers keep their weights between steps (no sleep / wake-up per step)
  [[ $VARIANT == awake ]] && args+=("$A.rollout.free_cache_engine=False")
  echo "${args[*]} $*" > "$RUN/argv.txt"
  timeout "${TRAIN_TIMEOUT:-20000}" bash examples/flowgrpo_trainer/minimax_h3/run_minimax_h3_t2va_lora_v1.sh \
    "${args[@]}" "$@" > "$RUN/train.log" 2>&1
}

run_info() {
  {
    echo "variant $VARIANT layout $LAYOUT nodes $NNODES gpus $NUM_GPUS rollout_tp $ROLLOUT_TP steps $RUN_STEPS"
    echo "rl-kernel $(git -C "$RLK_ROOT" rev-parse HEAD)"
    echo "verl-omni $(git -C "$VERL_OMNI_DIR" rev-parse HEAD)"
    nvidia-smi --query-gpu=name,driver_version --format=csv,noheader | sort | uniq -c
    python -c 'import importlib.metadata as m; print(" ".join(f"{p} {m.version(p)}" for p in
      ("torch", "vllm", "vllm-omni", "verl", "diffusers", "transformers", "ray")))'
    echo "exit $1"
  } > "$RUN/run_info.txt" 2>&1
}

# ---- Ray across nodes (NNODES > 1); one node: the trainer starts its own Ray ----
ray_ports=()
if ((NNODES > 1)); then
  ray_ports=(--node-manager-port=$((RAY_PORT + 1)) --object-manager-port=$((RAY_PORT + 2))
    --dashboard-agent-listen-port=$((RAY_PORT + 3)) --metrics-export-port=$((RAY_PORT + 4))
    --min-worker-port=$((RAY_PORT + 100)) --max-worker-port=$((RAY_PORT + 999)))
  # Ray >= 2.5x turns token authentication on for the head; give the head, the workers and the driver
  # one token on shared storage.
  export RAY_AUTH_MODE=token RAY_AUTH_TOKEN_PATH=$RUN/.ray_auth_token RA=$MASTER_ADDR:$RAY_PORT
fi

if [[ $NODE_RANK != 0 ]]; then
  ((NNODES > 1)) || { echo "NODE_RANK $NODE_RANK with NNODES=1"; exit 2; }
  for _ in $(seq 240); do [[ -s $RAY_AUTH_TOKEN_PATH || -e $RUN/.done ]] && break; sleep 5; done
  for _ in $(seq 60); do
    [[ -e $RUN/.done ]] && break
    ray start --address "$RA" --node-ip-address "$NODE_IP" --num-gpus "$GPUS_PER_NODE" --temp-dir "$RAY_TMPDIR" \
      "${ray_ports[@]}" --disable-usage-stats > "$RUN/ray_node$NODE_RANK.log" 2>&1 && break
    sleep 5
  done
  while [[ ! -e $RUN/.done ]]; do sleep 10; done
  ray stop --force > /dev/null 2>&1
  exit 0
fi

rm -f "$RUN/.done"
LOCK_DIR=
build > "$RUN/build_check.txt" 2>&1; rc=$?
if ((rc == 0 && NNODES > 1)); then
  (umask 077; python -c 'import secrets; print(secrets.token_hex(32))' > "$RAY_AUTH_TOKEN_PATH")
  ray start --head --node-ip-address "$MASTER_ADDR" --port "$RAY_PORT" --num-gpus "$GPUS_PER_NODE" \
    --include-dashboard=false --temp-dir "$RAY_TMPDIR" "${ray_ports[@]}" --disable-usage-stats > "$RUN/ray_node0.log" 2>&1
  for _ in $(seq 120); do
    g=$(RAY_ADDRESS=$RA timeout 60 python -c "import ray; ray.init(logging_level='ERROR');
print(int(ray.cluster_resources().get('GPU', 0)))" 2> /dev/null | tail -1)
    ((${g:-0} >= NUM_GPUS)) && break
    sleep 5
  done
  ((${g:-0} >= NUM_GPUS)) || { echo "only ${g:-0} of $NUM_GPUS GPUs joined Ray" | tee -a "$RUN/build_check.txt"; rc=97; }
  export RAY_ADDRESS=$RA
fi
((rc == 0)) && { launch "$@"; rc=$?; }
touch "$RUN/.done"
run_info $rc
python "$HERE/summarize.py" "$RUN" > "$RUN/summary.json" 2> "$RUN/summarize.err"
((NNODES > 1)) && { ray stop --force > /dev/null 2>&1; rm -f "$RAY_AUTH_TOKEN_PATH"; }
[[ -n $LOCK_DIR ]] && rm -rf "$LOCK_DIR"
python "$HERE/summarize.py" --brief "$RUN" 2> /dev/null
echo "run $RUN exit $rc"
exit $rc
