#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# WS1 single-op gtest + C8 four-judgment GPU gate.
# Assumes an editable install and a CUDA device. Fails closed on red cells
# and on silent fallback (C3/C4 already reject those).

set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"

PY="${PY:-python3}"
# Keep the artifact outside the repo so `_git_identity()` is not dirtied by
# the file we are in the process of writing.
OUT="${WS1_C8_JSON:-${TMPDIR:-/tmp}/ws1-c8-ci.json}"
export RL_KERNEL_REQUIRE_EXT="${RL_KERNEL_REQUIRE_EXT:-1}"

echo "[ws1-gtest] interpreter=$PY out=$OUT"

# The row's Triton backend and, on Hopper, the CUDA-vs-Triton byte-parity class
# are selected by module-level skips. A missing prerequisite would therefore
# leave this gate green without validating either implementation; fail closed.
"$PY" - <<'PY'
import os

import torch

try:
    import triton  # noqa: F401
except Exception as exc:  # pragma: no cover - environment gate
    raise SystemExit(f"[ws1-gtest] Triton is required for this gate: {exc}")
if not torch.cuda.is_available():
    raise SystemExit("[ws1-gtest] a CUDA device is required for this gate")
if (
    os.environ.get("KERNEL_ALIGN_FORCE_SM90") == "1"
    and torch.cuda.get_device_capability(0)[0] == 9
):
    from rl_engine.backends.cuda.gemm.mlp_up_gemm_gelu import sm90_backend_compiled

    if not sm90_backend_compiled():
        raise SystemExit(
            "[ws1-gtest] KERNEL_ALIGN_FORCE_SM90=1 on a Hopper GPU, but the extension "
            "has no mlp_up_gemm_gelu wgmma entry points"
        )
PY

"$PY" -m pytest -q -rs \
  tests/validation/operators/test_ws1_gtest_gpu.py \
  tests/ops/attention/test_triton_batch_invariant_attention.py \
  tests/ops/gemm/test_mlp_up_gemm_gelu.py \
  tests/ops/gemm/test_mlp_up_gemm_gelu_triton.py \
  tests/ops/gemm/test_mlp_down_gemm.py \
  tests/ops/gemm/test_mlp_down_gemm_triton.py \
  tests/validation/operators/test_four_judgment_matrix.py \
  tests/validation/operators/test_ws1_candidate_evidence.py \
  tests/validation/operators/test_op_checks.py \
  tests/validation/operators/test_adaln_gtest.py \
  tests/backends/test_adaln_shared_bounds.py \
  tests/runtime/test_adaln_dispatch.py \
  tests/ops/norm/test_adaln_modulation.py \
  tests/validation/operators/test_elementwise_inventory.py

echo "[ws1-gtest] AdaLN shared outputs and gradients against independent CPU gold"
for backend in cuda triton; do
  for dtype in fp32 bf16; do
    "$PY" tools/validation/operators/check_operator.py --op adaln_modulation --candidate "$backend" \
      --device cuda --dtype "$dtype" --batch 2 --seq 5 --normalized-dim 3072 --check-grad
  done
done

echo "[ws1-gtest] C3/C4 CUDA + Triton smoke (silu)"
"$PY" tools/validation/operators/check_forward_invariance.py \
  --op silu --candidate cuda --backend-profile cuda_bf16
"$PY" tools/validation/operators/check_gradient_invariance.py \
  --op silu --candidate cuda --backend-profile cuda_bf16
"$PY" tools/validation/operators/check_forward_invariance.py \
  --op silu --candidate triton --backend-profile triton_cuda_bf16
"$PY" tools/validation/operators/check_gradient_invariance.py \
  --op silu --candidate triton --backend-profile triton_cuda_bf16

HOPPER=0
if "$PY" -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0]==9 else 1)"; then
  HOPPER=1
fi

echo "[ws1-gtest] C8 --execute hopper=$HOPPER"
if [ "$HOPPER" = 1 ]; then
  "$PY" tools/validation/operators/sweep_ws1_four_judgments.py --execute --json > "$OUT"
else
  "$PY" tools/validation/operators/sweep_ws1_four_judgments.py --execute --json --allow-pending-hopper > "$OUT"
fi

"$PY" - "$OUT" <<'PY'
import json
import sys

path = sys.argv[1]
payload = json.load(open(path, encoding="utf-8"))
counts = payload.get("counts") or {}
red = int(counts.get("red", 0))
print(f"[ws1-gtest] C8 counts={counts} source={payload.get('git')}")
if red:
    raise SystemExit(f"C8 has {red} red cells")
cells = payload.get("cells") or []
if not cells:
    raise SystemExit("C8 artifact contains no cells")
if int(counts.get("green", 0)) == 0:
    raise SystemExit("C8 artifact has no green cells")
required = [c for c in cells if c.get("op_name") != "pack" and c.get("status") == "green"]
if not required:
    raise SystemExit("C8 artifact has no green required cells")
for cell in required:
    if not cell.get("judgment", "").endswith("invariance"):
        continue
    if not cell.get("actual_backend_id") or not cell.get("actual_kernel_config_id"):
        raise SystemExit(
            f"invariance cell missing provenance: {cell.get('profile')} {cell.get('op_name')}"
        )
print("[ws1-gtest] C8 gate passed")
PY
