#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Slurm template for the H3 recipe: one run.sh task per node. Partition, account and time are site
# settings: pass them on the command line. VARIANT is gate, rr or stock; everything run.sh reads
# (ACTOR_TP/CP/DP, STEPS, CONTAINER, H3_E2E_ROOT, NCCL_SOCKET_IFNAME, ...) passes through the environment.
#
#   2 nodes x 4 GPUs (the published layout):
#     VARIANT=rr sbatch -N 2 --gpus-per-node=4 -p <partition> scripts/h3_verl_omni/slurm/h3.sbatch
#   1 node x 8 GPUs:
#     VARIANT=rr sbatch -N 1 --gpus-per-node=8 -p <partition> scripts/h3_verl_omni/slurm/h3.sbatch
#
# On nodes with 8 GPUs, a 2 x 4 job may also take whole nodes (--exclusive, still with --gpus-per-node): run.sh
# then uses the first four visible GPUs of each node. Extra arguments after the script name go to Hydra.
#SBATCH --job-name=h3-recipe
#SBATCH --ntasks-per-node=1
#SBATCH --exclusive
#SBATCH --time=04:00:00
#SBATCH --output=h3-recipe-%j.out
set -uo pipefail
# sbatch runs a copy of this file: find the recipe from the submit directory (the repository root).
HERE=${H3_RECIPE_DIR:-$SLURM_SUBMIT_DIR/scripts/h3_verl_omni}
[[ -f $HERE/run.sh ]] || { echo "submit from the RL-Kernel checkout root (or set H3_RECIPE_DIR)"; exit 2; }
export NNODES=$SLURM_JOB_NUM_NODES RUN_TAG=${RUN_TAG:-$SLURM_JOB_ID}
# srun inherits the batch step's CPU binding; give each node task the whole node.
unset SLURM_CPUS_PER_TASK SLURM_CPU_BIND SLURM_TRES_PER_TASK
srun --ntasks-per-node=1 --cpus-per-task="$SLURM_CPUS_ON_NODE" --kill-on-bad-exit=0 \
  bash "$HERE/run.sh" "${VARIANT:?set VARIANT to gate, rr or stock}" "$@"
