# shellcheck shell=bash
# SPDX-License-Identifier: Apache-2.0
# Pins and paths for the MiniMax-H3 x verl-omni recipe (README.md). Source it; every script here
# reads it. Export a variable before sourcing to override it.

# --- Workspace (~300 GB free: checkpoint ~210 GB, reward models ~6 GB, the env ~25 GB, runs) ---
: "${H3_E2E_ROOT:=$HOME/h3-verl-omni-e2e}"
# The real path: run.sh binds it at that path inside a container, where host symlinks do not exist.
if [[ -d $H3_E2E_ROOT ]]; then H3_E2E_ROOT=$(cd "$H3_E2E_ROOT" && pwd -P); fi
export H3_E2E_ROOT
export SRC_DIR=${SRC_DIR:-$H3_E2E_ROOT/src}
export MODELS_DIR=${MODELS_DIR:-$H3_E2E_ROOT/models}
export DATA_DIR=${DATA_DIR:-$H3_E2E_ROOT/data/g6}
export OUT_DIR=${OUT_DIR:-$H3_E2E_ROOT/runs}
# The Python environment (setup.sh env) and verl-omni checkout. The image (docker/Dockerfile.h3) ships
# both under /opt; inside it they win over the host's values.
export H3_VENV=${H3_VENV:-$H3_E2E_ROOT/venv}

# --- RL-Kernel: this checkout (the recipe tests the commit it is in) ---
HERE_ENV=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)
export RLK_ROOT=${RLK_ROOT:-$(cd "$HERE_ENV/../.." && pwd)}

# --- verl-omni: the fork commit that carries the rl_kernel_h3 engine and the G6 launchers
#     (examples/flowgrpo_trainer/minimax_h3/run_minimax_h3_t2va_lora_v1_rl_kernel_{rr,pp}.sh).
#     Every published H3 number (H100 and B200, R/R and stock) ran on this commit. ---
export VERL_OMNI_REPO=${VERL_OMNI_REPO:-https://github.com/fusheng-ji/verl-omni.git}
export VERL_OMNI_COMMIT=${VERL_OMNI_COMMIT:-d87ba139312c5cb509fcdd05cc91086f2b92433f}
export VERL_OMNI_DIR=${VERL_OMNI_DIR:-$SRC_DIR/verl-omni}
if [[ -n ${H3_IN_CONTAINER:-} && -x /opt/h3-venv/bin/python ]]; then
  export H3_VENV=/opt/h3-venv VERL_OMNI_DIR=/opt/verl-omni
fi

# --- Python packages: h3-env.lock.txt (torch 2.14.0+cu130, vLLM 0.33.0, vLLM-Omni 6039984e,
#     verl 2b4ed682, diffusers 0.43.0, transformers 5.19.0); torch wheels from the PyTorch index ---
export TORCH_INDEX=${TORCH_INDEX:-https://download.pytorch.org/whl/cu130}
# Reward code (ImageBind and its video loader), installed without dependencies after the lock
export IMAGEBIND_PKG="imagebind @ git+https://github.com/facebookresearch/ImageBind.git@53680b02d7e37b19b124fa37bae4b6c98c38f5be"
export PYTORCHVIDEO_PKG="pytorchvideo @ git+https://github.com/facebookresearch/pytorchvideo.git@6cdc929315aab1b5674b6dcf73b16ec99147735f"

# --- Model and reward weights ---
# MiniMax-H3 at the revision every run used: FL2VA/ is the pipeline the rollout loads (MODEL_PATH),
# transformer/ is the actor's config (the launchers default ACTOR_CONFIG_PATH to MODEL_PATH/../transformer).
export H3_REPO=${H3_REPO:-MiniMaxAI/MiniMax-H3}
export H3_REVISION=${H3_REVISION:-42ed227ee7df40d41602854ae760620d6eb651fe}
export H3_DIR=${H3_DIR:-$MODELS_DIR/MiniMax-H3}
export MODEL_PATH=${MODEL_PATH:-$H3_DIR/FL2VA}
export ACTOR_CONFIG_PATH=${ACTOR_CONFIG_PATH:-$H3_DIR/transformer}
export CLAP_REPO=laion/larger_clap_general CLAP_REVISION=ada0c23a36c4e8582805bb38fec3905903f18b41
export CLAP_MODEL_PATH=${CLAP_MODEL_PATH:-$MODELS_DIR/larger_clap_general}
# Meta's own URL for imagebind_huge.pth returns 403; this Hub mirror has the same bytes (sha256 below).
export IMAGEBIND_REPO=seung275/imagebind_huge.pth IMAGEBIND_REVISION=b17ac77b71715c0dcefe5600b6a4b25f7cbc8012
export IMAGEBIND_SHA256=d6f6c22bedcc90708448d5d2fbb7b2db9c73f505dc89bd0b2e09b23af1b62157
export IMAGEBIND_MODEL_PATH=${IMAGEBIND_MODEL_PATH:-$MODELS_DIR/imagebind_huge.pth}
# The stock arm's FA3 kernel on Hopper (kernels-community/flash-attn3, fetched by the recipe itself).
# Runs are offline (HF_HUB_OFFLINE=1): `setup.sh data` stages it into this cache on a Hopper host.
export HF_HOME=${HF_HOME:-$H3_E2E_ROOT/hf-home}
export FA3_KERNEL_REPO=kernels-community/flash-attn3

# --- Topology: 8 GPUs, as 1 node x 8 or 2 nodes x 4 (README "Parallel layouts") ---
export NNODES=${NNODES:-1}
export NUM_GPUS=${NUM_GPUS:-8}
# Optional, cluster specific: the interface NCCL and Gloo bootstrap over, e.g. NCCL_SOCKET_IFNAME=<iface>
# GLOO_SOCKET_IFNAME=<iface> when the default route is not reachable between nodes.

# --- Optional container: run.sh re-runs itself inside it (docker image name, enroot .sqsh or
#     singularity .sif; README section 1) ---
export CONTAINER=${CONTAINER:-}
