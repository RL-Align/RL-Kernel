#!/bin/bash
#SBATCH --job-name=exp
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=400G
# INK-56 joint regression, GPU tier: one 1 x 4 H100 node, three steps (the layers' own runbook scripts,
# then the node-wide WS2 preflight in the full profile, then one PASS / FAIL).
#   sbatch -p <partition> --time=02:30:00 --output=<WORK>/jobs/exp-%j.out \
#     --export=ALL,W=<W>,WORK=<WORK>,TAG=<new tag>,PROFILE=quick scripts/ink56_joint/gpu_tier.sbatch
# One card: add --gres=gpu:1 --cpus-per-task=8 --mem=200G on the sbatch line (quick only; about 2 h of gates,
# ask 4 h). Four cards: quick: about 0.5 h on B200 (ask 2.5 h); full: about 1.1 h on B200 (ask 4 h, adds SGLang S1-S3 and the WS2 preflight).
# The job exits 0 only if every gate of the profile passed.
set -u
: "${W:?}" "${WORK:?}" "${TAG:?}"
PROFILE=${PROFILE:-quick}
THIS=$W/scripts/ink56_joint
IMG=$WORK/images/miles-inkling2-mini.sqsh
GITDIR=$(git -C "$W" rev-parse --path-format=absolute --git-common-dir) || exit 2
MOUNTS="$WORK:$WORK,$W:$W,$GITDIR:$GITDIR"
CKPT_REAL=$(readlink -f "$WORK/models/Inkling-2-Mini-bf16") || exit 2
case $CKPT_REAL in "$WORK"/*) ;; *) MOUNTS="$MOUNTS,$CKPT_REAL:$CKPT_REAL" ;; esac
unset SLURM_CPUS_PER_TASK SLURM_TRES_PER_TASK SLURM_CPUS_PER_GPU SLURM_MEM_PER_CPU SLURM_MEM_PER_GPU SLURM_MEM_PER_NODE
step() {  # one step in the Miles image; $1 = gpu_tier.sh mode
  srun --container-image="$IMG" --container-remap-root --no-container-mount-home --container-writable \
       --container-mounts="$MOUNTS" --container-workdir=/root \
       bash -c "unset WANDB_API_KEY HF_TOKEN; export HOME=/root HF_HOME=$WORK/cache/hf HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_DISABLE_TELEMETRY=1 HF_HUB_OFFLINE=1 \
                W=$W WORK=$WORK TAG=$TAG PROFILE=$PROFILE RLK=$W; bash $THIS/gpu_tier.sh $1"
}
step run
echo "gate steps rc=$?"
if [ "$PROFILE" = full ]; then
  # WS2 W0 needs the whole node idle: after the slots, one step on this node (the ws2 runbook's own launcher)
  NODE=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -1)
  TAG=$TAG WORK=$WORK THIS=${H:-$W/h100-handoff}/ink56-ws2 RLK=$W \
    bash "${H:-$W/h100-handoff}/ink56-ws2/scripts/in_alloc_1node.sh" "$NODE" "${H:-$W/h100-handoff}/ink56-ws2/scripts/w0_preflight.sh" \
    > "$WORK/joint/$TAG/gates/ws2.W0.log" 2>&1
  echo "ws2 W0 rc=$?"
fi
step summarize
exit $?
