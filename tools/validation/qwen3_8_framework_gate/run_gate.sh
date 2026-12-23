#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
#
# Framework support checks for RFC #954 row 03. Run inside the pinned image on one GPU.
#
#   run_gate.sh <meta-dir> <out-dir>
#
# <meta-dir> holds the non-weight files of the pinned checkpoint (config, tokenizer and
# processor files). Nothing is installed or written into the image.
set -u
META=$(realpath "$1")
mkdir -p "$2"
OUT=$(realpath "$2")
HERE=$(dirname "$(realpath "$0")")
WORK=$(mktemp -d)
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
export HOME="$WORK/home" # tilelang and flashinfer keep compile caches under HOME
mkdir -p "$HOME"
status=0

step() { # step <name> <command...>
  local name=$1
  shift
  "$@" >"$OUT/$name.log" 2>&1
  local rc=$?
  echo "== $name rc=$rc"
  [ "$rc" -eq 0 ] || status=1
}

nvidia-smi --query-gpu=name,driver_version --format=csv,noheader | head -1

step versions python - <<'PY'
import importlib.metadata as m
import subprocess

import torch

for name in (
    "vllm torch transformers flash-linear-attention flash-attn flash-attn-3 flashinfer-python "
    "tilelang triton transformer_engine megatron-core vime ray nvidia-nccl-cu13"
).split():
    print(f"{name}=={m.version(name)}")
print("torch.version.cuda", torch.version.cuda)
for repo in ("/root/vime", "/root/Megatron-LM"):
    git = ["git", "-c", f"safe.directory={repo}", "-C", repo]
    head = subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip()
    dirty = subprocess.check_output([*git, "status", "--porcelain", "-uno"], text=True)
    print(repo, head, "modified_files", len(dirty.splitlines()))
PY
cat "$OUT/versions.log"

step imports python "$HERE/check_imports.py"
grep -E '^(OK|FAIL|vllm registry)' "$OUT/imports.log"
grep -q '^FAIL' "$OUT/imports.log" && status=1

cd /root/vime || exit 1
step vime_converters python -m pytest -p no:cacheprovider -q \
  tests/test_qwen3_5_native_weights.py tests/test_qwen3_5_vl_native.py
tail -1 "$OUT/vime_converters.log"

cd /root/Megatron-LM || exit 1
megatron() { # megatron <name> <pytest args...>
  local name=$1
  shift
  step "$name" timeout 1200 torchrun --nproc_per_node=1 -m pytest -p no:cacheprovider -q "$@"
  tail -1 "$OUT/$name.log"
}
megatron output_gate tests/unit_tests/transformer/test_attention_output_gate.py
megatron gdn_decode tests/unit_tests/ssm/test_gated_delta_net_inference.py
# One rank: only the TP1 / CP1 parametrizations of the module tests apply.
megatron gdn_module tests/unit_tests/ssm/test_gated_delta_net.py \
  -k "1-False-1 or test_gdn_ or TestGDNCuSeqlensResolve"

cd "$WORK" || exit 1
step tiny_a python "$HERE/make_tiny_checkpoint.py" "$META" "$WORK/tiny-a" 0
step tiny_b python "$HERE/make_tiny_checkpoint.py" "$META" "$WORK/tiny-b" 1
step rollout python "$HERE/rollout_smoke.py" "$WORK/tiny-a" "$WORK/tiny-b"
grep '^SMOKE' "$OUT/rollout.log"
grep -E 'GDN prefill kernel|attention backend out of' "$OUT/rollout.log" | sed 's/^.*\] //'

rm -rf "$WORK"
echo "gate status=$status"
exit "$status"
