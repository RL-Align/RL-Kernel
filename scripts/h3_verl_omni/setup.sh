#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Setup for the MiniMax-H3 x verl-omni recipe (README.md, section 1). Idempotent: a finished step is
# skipped on a rerun.
#
#   bash setup.sh env    # Python 3.12 env from h3-env.lock.txt + verl-omni at its pinned commit (~10 min)
#   bash setup.sh data   # MiniMax-H3 (~210 GB), CLAP + ImageBind reward weights, the G6 prompts;
#                        # on a Hopper GPU also the stock arm's FA3 kernel
#   bash setup.sh all    # both, in this order
#   bash setup.sh system # (root, image builds only) the OS packages and uv on a CUDA 13.0 devel base
#
# With the image (docker/Dockerfile.h3) the env already exists at /opt/h3-venv: run only `data`, with
# CONTAINER set to the image (it then runs inside it, as run.sh does).
# RL-Kernel itself is not installed: run.sh builds its CUDA extension in this checkout, on the GPU the
# run uses (the build targets the visible GPU's architecture).
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "$HERE/env.sh"
source "$HERE/container.sh"
mkdir -p "$SRC_DIR" "$MODELS_DIR" "$DATA_DIR" "$OUT_DIR"

say() { printf '\n=== %s\n' "$*"; }
need() { command -v "$1" > /dev/null || { echo "need $1 on PATH${2:+ ($2)}"; exit 1; }; }
py() { "$H3_VENV/bin/python" "$@"; }

clone() { # url commit dir
  local url=$1 commit=$2 dir=$3
  [[ -d $dir/.git ]] || git clone -q "$url" "$dir"
  git -C "$dir" fetch -q origin "$commit" 2> /dev/null || git -C "$dir" fetch -q origin
  git -C "$dir" checkout -q "$commit"
  echo "$(basename "$dir") at $(git -C "$dir" rev-parse --short HEAD)"
}

setup_system() {
  say "OS packages (Ubuntu 24.04)"
  export DEBIAN_FRONTEND=noninteractive
  apt-get update -y -q
  apt-get install -y -q --no-install-recommends ca-certificates curl git ffmpeg libsndfile1 iproute2 \
    procps build-essential libibverbs1 ibverbs-providers librdmacm1
  # libibverbs + providers: without them NCCL cannot use InfiniBand and falls back to TCP sockets,
  # which leaves TP4 x DP2 nearly unchanged but makes CP and stock FSDP2 + SP several times slower across nodes.
  rm -rf /var/lib/apt/lists/*
  # uv (pinned) for the venv
  curl -LsSf https://astral.sh/uv/0.11.9/install.sh | env UV_INSTALL_DIR=/usr/local/bin UV_NO_MODIFY_PATH=1 sh
  uv --version
}

setup_env() {
  say "Python env $H3_VENV"
  need uv "https://docs.astral.sh/uv/"
  need git
  if [[ ! -x $H3_VENV/bin/python ]]; then
    UV_PYTHON_INSTALL_DIR=${UV_PYTHON_INSTALL_DIR:-$(dirname "$H3_VENV")/.uv-python} \
      uv venv -q --python 3.12.13 --managed-python --seed "$H3_VENV"
  fi
  # --no-deps: the lock is the complete set; resolving again could pick other versions.
  # unsafe-best-match: the +cu130 torch wheels live on the PyTorch index, everything else on PyPI.
  uv pip install -q --python "$H3_VENV/bin/python" --no-deps --index-strategy unsafe-best-match \
    --extra-index-url "$TORCH_INDEX" -r "$HERE/h3-env.lock.txt"
  uv pip install -q --python "$H3_VENV/bin/python" --no-deps "$IMAGEBIND_PKG" "$PYTORCHVIDEO_PKG"
  clone "$VERL_OMNI_REPO" "$VERL_OMNI_COMMIT" "$VERL_OMNI_DIR"
  uv pip install -q --python "$H3_VENV/bin/python" --no-deps -e "$VERL_OMNI_DIR"
  check_env
}

check_env() {
  say "env check"
  [[ -f $VERL_OMNI_DIR/examples/flowgrpo_trainer/minimax_h3/run_minimax_h3_t2va_lora_v1_rl_kernel_rr.sh ]] \
    || { echo "verl-omni at $VERL_OMNI_DIR has no G6 launchers (wrong commit?)"; exit 1; }
  [[ $(git -C "$VERL_OMNI_DIR" rev-parse HEAD) == "$VERL_OMNI_COMMIT" ]] \
    || { echo "verl-omni is not at $VERL_OMNI_COMMIT"; exit 1; }
  PYTHONNOUSERSITE=1 py - << 'PY'
import importlib.metadata as md
want = {"torch": "2.14.0+cu130", "vllm": "0.33.0", "diffusers": "0.43.0", "transformers": "5.19.0",
        "ray": "2.60.0", "quack-kernels": "0.6.5", "flashinfer-python": "0.7.2.post1"}
got = {k: md.version(k) for k in want}
bad = {k: (got[k], v) for k, v in want.items() if got[k] != v}
import imagebind, pytorchvideo, verl, verl_omni, vllm_omni  # noqa: F401  (import check only)
print(" | ".join(f"{k} {v}" for k, v in got.items()))
if bad:
    raise SystemExit(f"version mismatch (got, want): {bad}")
print("h3 env ok")
PY
}

hf() { # repo revision local_dir [allow_patterns...]
  HF_HUB_ENABLE_HF_TRANSFER=0 py - "$@" << 'PY'
import sys
from huggingface_hub import snapshot_download
repo, rev, local, *allow = sys.argv[1:]
snapshot_download(repo, revision=rev, local_dir=local, allow_patterns=allow or None)
PY
}

h3_complete() { # every safetensors shard that an index of FL2VA/ or transformer/ names is on disk
  py - "$H3_DIR" << 'PY'
import json, pathlib, sys
root = pathlib.Path(sys.argv[1])
bad = 0
for sub in ("FL2VA/transformer", "FL2VA/text_encoder", "transformer"):
    idx = sorted((root / sub).glob("*.safetensors.index.json"))
    if not idx:
        print(f"{sub}: no index"); bad = 1; continue
    need = set(json.loads(idx[0].read_text())["weight_map"].values())
    missing = sorted(n for n in need if not (root / sub / n).is_file())
    print(f"{sub}: {len(need)} shards, missing {missing}")
    bad |= bool(missing)
for f in ("FL2VA/model_index.json", "FL2VA/video_vae/source/model.safetensors", "FL2VA/audio_vae/model.safetensors"):
    if not (root / f).is_file():
        print(f"missing {f}"); bad = 1
sys.exit(bad)
PY
}

setup_data() {
  [[ -x $H3_VENV/bin/python ]] || { echo "run 'setup.sh env' first (or use the image)"; exit 1; }
  say "MiniMax-H3 $H3_REVISION (FL2VA/ + transformer/) -> $H3_DIR"
  # Skipped when every shard is already there (a rerun, or a copy made earlier).
  h3_complete > /dev/null 2>&1 || hf "$H3_REPO" "$H3_REVISION" "$H3_DIR" "FL2VA/*" "transformer/*" "model_index.json"
  h3_complete

  say "reward weights -> $MODELS_DIR"
  [[ -f $CLAP_MODEL_PATH/config.json ]] || hf "$CLAP_REPO" "$CLAP_REVISION" "$CLAP_MODEL_PATH"
  if [[ ! -f $IMAGEBIND_MODEL_PATH ]]; then
    hf "$IMAGEBIND_REPO" "$IMAGEBIND_REVISION" "$MODELS_DIR/.imagebind" "imagebind_huge.pth"
    mv "$MODELS_DIR/.imagebind/imagebind_huge.pth" "$IMAGEBIND_MODEL_PATH"
    rm -rf "$MODELS_DIR/.imagebind"
  fi
  echo "$IMAGEBIND_SHA256  $IMAGEBIND_MODEL_PATH" | sha256sum -c -

  say "G6 prompts -> $DATA_DIR"
  py "$HERE/make_prompts.py" "$HERE/prompts" "$DATA_DIR"

  if nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2> /dev/null | head -1 | grep -q '^9\.'; then
    say "stock arm FA3 kernel ($FA3_KERNEL_REPO) -> $HF_HOME"
    HF_HOME=$HF_HOME PYTHONNOUSERSITE=1 py -c \
      "from kernels import get_kernel; get_kernel('$FA3_KERNEL_REPO', version=1); print('fa3 kernel staged')"
  else
    echo "no Hopper GPU visible: the FA3 kernel is not staged (the stock arm uses SDPA off Hopper)"
  fi
  echo "data ok"
}

case ${1:-} in
  env) setup_env ;;
  data) h3_reexec "$0" data; setup_data ;;
  all) setup_env; setup_data ;;
  system) setup_system ;;
  check) check_env ;;
  *) sed -n '3,14p' "$0"; exit 2 ;;
esac
