#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail

profile="${1:-h100}"
case "$profile" in
  h100|a100) ;;
  *) echo "Usage: bash $0 [h100|a100] [new-results-directory]" >&2; exit 2 ;;
esac
repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$repo_root"
python_bin="${PYTHON:-python}"
export KERNEL_ALIGN_USE_FAST_MATH=0
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export MAX_JOBS="${MAX_JOBS:-4}"

# Verify GPU capability and toolchain before building the extension.
"$python_bin" - "$profile" <<'PY'
import sys
import torch
import triton
from tools.validation.operators.check_lm_head_softcap_logprob import check_platform

check_platform(sys.argv[1], torch.cuda.is_available(), torch.version.hip,
               torch.cuda.get_device_capability() if torch.cuda.is_available() else ())
print(torch.cuda.get_device_name(), torch.__version__, torch.version.cuda, triton.__version__, flush=True)
PY

"$python_bin" -m pip install pytest ninja setuptools wheel
if [[ "$profile" == h100 ]]; then
  command -v nvcc >/dev/null || { echo "A CUDA development image with nvcc is required" >&2; exit 1; }
  export KERNEL_ALIGN_FORCE_SM90=1
  export RL_KERNEL_REQUIRE_EXT=1
  # Force recompilation so an earlier fast-math binary cannot be reused.
  "$python_bin" setup.py build_ext --inplace --force
fi

args=(--profile "$profile")
if [[ $# -ge 2 ]]; then
  args+=(--output "$2")
fi
"$python_bin" -m tools.validation.operators.check_lm_head_softcap_logprob "${args[@]}"
