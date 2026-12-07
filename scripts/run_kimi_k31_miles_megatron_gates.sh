#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
#
# RFC #924 item 39: Miles Megatron Kimi-K3.1 adapter gates on one GPU (B200 or H100/H200).
# Run inside the Miles image (Megatron-LM, Transformer Engine, fla) from the RL-Kernel root:
#
#   MILES_SRC=<Miles checkout at e48b55133a> OUT=<results dir> bash scripts/run_kimi_k31_miles_megatron_gates.sh
#
# Builds rl_engine._C in place (in-image torch, visible GPU arch), runs the GPU op tests, the
# 4-layer fixture arms (native x2, passthrough, strict x2) and the
# 13-layer arms, then prints the comparisons. Arms differ only by RL_KERNEL_KIMI_K31_* variables.
set -u
RLK=$(pwd)
: "${MILES_SRC:?set MILES_SRC to the Miles checkout}"
: "${OUT:?set OUT to a results directory}"
MEGATRON=${MEGATRON:-/root/Megatron-LM}
mkdir -p "$OUT"
BOOT=$RLK/rl_engine/integrations/orchestrators/miles/kimi_k31_megatron/bootstrap
export PYTHONPATH=$BOOT:$MILES_SRC:$RLK:$MEGATRON
nvidia-smi --query-gpu=name,driver_version --format=csv > "$OUT/gpu.txt"
git -C "$MILES_SRC" rev-parse HEAD > "$OUT/miles_rev.txt" 2>/dev/null || true
git -C "$RLK" rev-parse HEAD > "$OUT/rlk_rev.txt" 2>/dev/null || true

if [ "${SKIP_BUILD:-0}" != 1 ]; then
  MAX_JOBS=${MAX_JOBS:-32} python3 setup.py build_ext --inplace > "$OUT/build.log" 2>&1 || {
    echo "build failed; see $OUT/build.log"; exit 1; }
fi
python3 -c "from rl_engine.backends.extension import _C; print(_C.__file__)" | tee "$OUT/rl_engine_C.txt"

python3 -m pytest -q -p no:cacheprovider \
  tests/integrations/orchestrators/miles/test_k31_megatron_strict_ops.py \
  tests/integrations/orchestrators/miles/test_k31_megatron_binding.py > "$OUT/pytest.log" 2>&1
echo "pytest rc=$?"; tail -1 "$OUT/pytest.log"

M=rl_engine.validation.kimi_k31.miles_megatron_fixture
run() { local name=$1; shift; env "$@" > "$OUT/$name.log" 2>&1; echo "$name rc=$?"; }
S=(RL_KERNEL_KIMI_K31_STRICT=1)
F4=(python3 -m $M --layers 4 --experts "${EXPERTS4:-64}")
run l4-native "${F4[@]}" --out "$OUT/l4-native"
run l4-pass RL_KERNEL_KIMI_K31_TRAIN_MODE=passthrough RL_KERNEL_KIMI_K31_READBACK_DIR="$OUT/l4-pass/rb" \
  "${F4[@]}" --out "$OUT/l4-pass"
for arm in strict-a strict-b; do
  run l4-$arm "${S[@]}" RL_KERNEL_KIMI_K31_READBACK_DIR="$OUT/l4-$arm/rb" "${F4[@]}" --out "$OUT/l4-$arm"
done
run l4-native-b "${F4[@]}" --out "$OUT/l4-native-b"
F13=(python3 -m $M --layers 13 --experts "${EXPERTS13:-32}")
run l13-native "${F13[@]}" --out "$OUT/l13-native"
for arm in strict-a strict-b; do
  run l13-$arm "${S[@]}" RL_KERNEL_KIMI_K31_READBACK_DIR="$OUT/l13-$arm/rb" "${F13[@]}" --out "$OUT/l13-$arm"
done

C=(python3 -m $M compare)
for pair in "l4-native l4-pass" "l4-strict-a l4-strict-b" "l4-native l4-native-b" \
            "l4-native l4-strict-a" "l13-strict-a l13-strict-b" "l13-native l13-strict-a"; do
  set -- $pair
  "${C[@]}" "$OUT/$1" "$OUT/$2" > "$OUT/cmp-$1--$2.json" 2>&1
done
python3 - "$OUT" <<'PY'
import json, sys
from pathlib import Path
from rl_engine.integrations.orchestrators.miles.kimi_k31_megatron import readback
out = Path(sys.argv[1])
for f in sorted(out.glob("cmp-*.json")):
    text = f.read_text()
    d = json.loads(text[text.index("{"):])
    print(f"{f.stem:48s} logp {d['logp_mismatched']}/{d['logp_tokens']} max {d['logp_max_abs']:.3e}"
          f"  dx_mismatched {d['dx_mismatched']}")
for rb in sorted(out.glob("*/rb")):
    s = readback.summarize(readback.load(rb, side="trainer"))
    visits = {op: v["visits"] for op, v in s["ops"].items()}
    print(f"{rb.parent.name:16s} complete={s['complete']} fallback_free={s['fallback_free']} {visits}")
PY
