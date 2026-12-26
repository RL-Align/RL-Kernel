#!/usr/bin/env bash
# Native (no Docker) Miles + sglang-miles + torchtitan venv for the strict Muse-Glimmer run (plan section 3, W6).
# Port of the measured H100-box install sequence (~/rlk-muse/out-miles/v021/install/{00..24}-*.log, 2026-12-24) into one
# script, with the env fixes of plan 0.1 ("Environment fixes"). Pins: Miles 95d7d277, sglang-miles 0a126aaf,
# torchtitan 45e33cd4, torch 2.15.0+cu134, torch_memory_saver 118b09b3.
#
#   tools/env/muse_miles_sglang_venv.sh --venv DIR --src DIR --miles DIR --rlk DIR [--dry-run]
#
# --dry-run prints every step. Each step logs to $VENV/install/<nn>-<name>.log; the script stops at the first failure.
# After it: source envs/miles-env/env.sh DIR  (CUDA_HOME shim, PATH, SGLANG_RUST_BUILD_MODE=never, PIP_CONSTRAINT).
set -euo pipefail
MILES_REV=95d7d2776a342765ba2fa59a020f5cdb7417ad5b
SGLANG_REV=0a126aaf944d68baded99c1299d29327ca77eb9f
TITAN_REV=45e33cd413b64cb37a7840cfd3c9765d3c639ae1
TMS_REV=118b09b3
TORCH="torch==2.15.0 torchvision==0.29.2 torchaudio==2.11.1"
IDX=https://download.pytorch.org/whl/cu134
VENV= SRC= MILES= RLK= DRY=0
while [ $# -gt 0 ]; do
  case $1 in
    --venv) VENV=$2; shift 2 ;; --src) SRC=$2; shift 2 ;; --miles) MILES=$2; shift 2 ;; --rlk) RLK=$2; shift 2 ;;
    --dry-run) DRY=1; shift ;; *) echo "unknown option $1"; exit 2 ;;
  esac
done
[ -n "$VENV" ] && [ -n "$SRC" ] && [ -n "$MILES" ] && [ -n "$RLK" ] || { echo "need --venv --src --miles --rlk"; exit 2; }
LOG=$VENV/install; PIP="$VENV/bin/pip"; PY="$VENV/bin/python"; n=0
step() {  # step <name> <cmd...>
  n=$((n + 1)); local f; f=$(printf '%s/%02d-%s.log' "$LOG" "$n" "$1"); shift
  echo "[venv] $(date -u +%H:%M:%S) $n $*"
  [ $DRY = 1 ] && return 0
  mkdir -p "$LOG"; { echo "\$ $*"; "$@"; } > "$f" 2>&1 || { echo "[venv] FAILED: see $f"; tail -20 "$f"; exit 1; }
}
pin() { [ "$(git -C "$1" rev-parse HEAD)" = "$2" ] || { echo "[venv] $1 is not at $2"; exit 1; }; }
step venv python3.12 -m venv "$VENV"
step pip-upgrade "$PIP" install -U pip
step torch "$PIP" install $TORCH --index-url $IDX
# the constraints file freezes torch/triton/nvidia-* for every later pip call (env.sh exports PIP_CONSTRAINT)
step constraints bash -c "'$PIP' freeze | grep -E '^(torch|torchvision|torchaudio|triton|nvidia-)' > '$VENV/constraints.txt'"
export PIP_CONSTRAINT=$VENV/constraints.txt
# CUDA_HOME must be a CUDA >= 12.9 toolkit for SGLang's DeepGEMM JIT: a shim over the pip nvcc 13.4 (never system nvcc 12.8)
step cuda-shim bash -c "mkdir -p '$VENV/cuda-home-cu134' && ln -sfn \"\$('$PY' -c 'import nvidia.cu13, os; print(os.path.dirname(nvidia.cu13.__file__))' 2>/dev/null || '$PY' -c 'import nvidia, os; print(os.path.join(os.path.dirname(nvidia.__path__[0]), \"nvidia\", \"cu13\"))')\"/bin '$VENV/cuda-home-cu134/bin'"
step build-deps "$PIP" install "setuptools-rust>=1.11" "setuptools-scm>=8.0" wheel ninja
step sglang-pin pin "$SRC/sglang-miles" $SGLANG_REV
# Rust extensions: built with cargo (SGLANG_RUST_BUILD_MODE=never at runtime then uses the in-tree .so files)
step sglang-miles bash -c "cd '$SRC/sglang-miles' && PATH=\$HOME/.cargo/bin:\$PATH '$PIP' install -v --no-build-isolation -e 'python[all]' --extra-index-url $IDX"
step radix-plugins bash -c "cd '$SRC/sglang-miles' && '$PIP' install -e radix_transfer_plugins --no-deps"
step miles-pin pin "$MILES" $MILES_REV
step miles-req bash -c "cd '$MILES' && '$PIP' install -r requirements.txt --extra-index-url $IDX"
step miles bash -c "cd '$MILES' && '$PIP' install -e . --no-deps"
step titan-pin pin "$SRC/torchtitan" $TITAN_REV
step torchtitan bash -c "cd '$SRC/torchtitan' && '$PIP' install --no-deps -e ."
# torchtitan --no-deps also needs these (Miles docker/Dockerfile:217-218)
step titan-deps "$PIP" install spmd_types==0.3.1 torch_remat==0.2.2 torch_checkpointing==0.1.1 grain==0.2.18
step attn-gym "$PIP" install --no-deps attn-gym==0.0.17
step tms-pin bash -c "[ \"\$(git -C '$SRC/torch_memory_saver' rev-parse --short=8 HEAD)\" = $TMS_REV ]"
step torch-memory-saver bash -c "cd '$SRC' && TMS_CUDA_MAJOR=13 CUDA_HOME='$VENV/cuda-home-cu134' PATH='$VENV/cuda-home-cu134/bin':\$PATH '$PIP' install -v --no-deps --force-reinstall --no-cache-dir ./torch_memory_saver"
# RL-Kernel in place, sm_90a, C++20 (torch 2.15 needs it); import torch before rl_engine._C
step rlkernel bash -c "cd '$RLK' && CUDA_HOME='$VENV/cuda-home-cu134' PATH='$VENV/bin:$VENV/cuda-home-cu134/bin':\$PATH TORCH_CUDA_ARCH_LIST=9.0a MAX_JOBS=\${MAX_JOBS:-12} '$PY' setup.py build_ext --inplace"
step freeze bash -c "'$PIP' freeze > '$VENV/install/freeze-final.txt' && '$PIP' check > '$VENV/install/pipcheck-final.txt' || true"
step pins-verify bash -c "cd /tmp && PYTHONPATH='$RLK' '$PY' -s -c 'from rl_engine.integrations.orchestrators.miles import pins; print(len(pins.verify_all()), \"hooked Miles files at their pins\")'"
echo "[venv] done; record nvidia-smi / nvcc / triton in configs/hardware/muse_glimmer_miles_h100.json"
