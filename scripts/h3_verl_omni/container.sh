# shellcheck shell=bash
# SPDX-License-Identifier: Apache-2.0
# h3_reexec <script> [args]: with CONTAINER set (and not already inside it), run <script> [args] inside the
# image and exit with its status; otherwise return. CONTAINER is a Docker image name, an enroot image
# (*.sqsh) or an Apptainer / Singularity image (*.sif). Sourced by run.sh and setup.sh after env.sh.
#
# The workspace and this checkout are bound at the same paths inside (env.sh resolves both to real paths).
# H3_EXTRA_BINDS (colon-separated) binds more host directories, e.g. where the weights' symlinks point.
h3_reexec() {
  [[ -n ${CONTAINER:-} && -z ${H3_IN_CONTAINER:-} ]] || return 0
  local self b v rc name
  self=$(realpath "$1")
  shift
  # The settings the scripts read; Docker and enroot start from a clean environment.
  local pass=(H3_E2E_ROOT RLK_ROOT SRC_DIR MODELS_DIR DATA_DIR OUT_DIR MODEL_PATH ACTOR_CONFIG_PATH
    CLAP_MODEL_PATH IMAGEBIND_MODEL_PATH HF_HOME NNODES NUM_GPUS NODE_RANK NODE_IP RUN_TAG MASTER_ADDR RAY_PORT
    ACTOR_TP ACTOR_CP ACTOR_DP ACTOR_SP ROLLOUT_TP STEPS LORA_GEMM ROLLOUT_GPU_MEM TRAIN_TIMEOUT
    TRAIN_PROMPTS ROLLOUT_N MINI_BATCH_PROMPTS CUDA_VISIBLE_DEVICES NCCL_SOCKET_IFNAME GLOO_SOCKET_IFNAME MAX_JOBS)
  local binds=("$H3_E2E_ROOT" "$RLK_ROOT") extra=()
  # A git worktree keeps its history in the main checkout: bind that too, so run.sh can record the commit.
  local common
  common=$(git -C "$RLK_ROOT" rev-parse --path-format=absolute --git-common-dir 2> /dev/null) || common=
  [[ -n $common && $common != "$RLK_ROOT/.git" ]] && binds+=("$(realpath "$common")")
  IFS=: read -r -a extra <<< "${H3_EXTRA_BINDS:-}"
  for b in "${extra[@]}"; do [[ -n $b ]] && binds+=("$(realpath "$b")"); done
  mkdir -p "$H3_E2E_ROOT"
  local sing=() enr=() dck=() envs=()
  for b in "${binds[@]}"; do sing+=(-B "$b"); enr+=(--mount "$b:$b"); dck+=(-v "$b:$b"); done
  case $CONTAINER in
    *.sif)
      exec singularity exec --nv "${sing[@]}" --env H3_IN_CONTAINER=1 "$CONTAINER" bash "$self" "$@" ;;
    *.sqsh)
      for v in "${pass[@]}"; do [[ -n ${!v:-} ]] && envs+=(--env "$v=${!v}"); done
      # One container per run and node, unpacked from the image into enroot's (node-local) data path.
      name=h3-${RUN_TAG:-setup}-n${NODE_RANK:-0}-$$
      enroot create -f -n "$name" "$CONTAINER" > /dev/null || exit 98
      enroot start --rw "${enr[@]}" "${envs[@]}" --env H3_IN_CONTAINER=1 "$name" bash "$self" "$@"
      rc=$?
      enroot remove -f "$name" > /dev/null
      exit $rc ;;
    *)
      for v in "${pass[@]}"; do [[ -n ${!v:-} ]] && envs+=(-e "$v=${!v}"); done
      exec docker run --rm --gpus all --network host --ipc host --shm-size 64g --ulimit memlock=-1 \
        --user "$(id -u):$(id -g)" "${dck[@]}" "${envs[@]}" -e H3_IN_CONTAINER=1 \
        "$CONTAINER" bash "$self" "$@" ;;
  esac
}
