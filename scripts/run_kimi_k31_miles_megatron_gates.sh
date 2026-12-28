#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
#
# RFC #924 item 39: Miles Megatron Kimi-K3.1 adapter gates on one GPU (B200 or H100/H200).
# Run inside the Miles image (Megatron-LM, Transformer Engine, fla) from the RL-Kernel root:
#
#   MILES_SRC=<Miles checkout at e48b55133a> OUT=<results dir> bash scripts/run_kimi_k31_miles_megatron_gates.sh
#
# Builds rl_engine._C in place (in-image torch, visible GPU arch), runs the GPU op tests and the
# logprob-path probe against the Miles source, then the fixture arms for both Miles loss paths
# (policy: native x2, passthrough, strict x2 on 4 layers, native + strict x2 on 13 layers;
# score_centering, the K3.1 recipe's loss: native, passthrough, strict x2 on 4 and 13 layers;
# one 4-layer strict arm under each previous contract, ARITH=v1 and ARITH=v2),
# then the gated-norm latency bench, then prints the comparisons. Arms differ only by RL_KERNEL_KIMI_K31_* variables.
# Sizes: EXPERTS4 (64), EXPERTS13 (32) and SEQLENS13 (3072,1024 packed tokens). A 13-layer arm peaks near
# 155 GiB at the defaults; on an 80 GB GPU set smaller 13-layer sizes (the H100 handoff does).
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

# every Miles trainer logprob path: present at this Miles revision, hooked, unbound ones raise
RL_KERNEL_KIMI_K31_STRICT=1 python3 -m rl_engine.validation.kimi_k31.miles_logp_paths_probe \
  > "$OUT/logp_paths_probe.json" 2> "$OUT/logp_paths_probe.log"
echo "logp_paths_probe rc=$?"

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
# the previous contract (KDA short conv + gated norm native): shows what ARITH v2 changes
run l4-strict-v1 "${S[@]}" RL_KERNEL_KIMI_K31_ARITH=v1 RL_KERNEL_KIMI_K31_READBACK_DIR="$OUT/l4-strict-v1/rb" \
  "${F4[@]}" --out "$OUT/l4-strict-v1"
# ARITH v2 (gated-norm dweight by the row fold): same forward as v3, different norm weight grad
run l4-strict-v2 "${S[@]}" RL_KERNEL_KIMI_K31_ARITH=v2 RL_KERNEL_KIMI_K31_READBACK_DIR="$OUT/l4-strict-v2/rb" \
  "${F4[@]}" --out "$OUT/l4-strict-v2"
F13=(python3 -m $M --layers 13 --experts "${EXPERTS13:-32}" --seqlens "${SEQLENS13:-3072,1024}")
run l13-native "${F13[@]}" --out "$OUT/l13-native"
for arm in strict-a strict-b; do
  run l13-$arm "${S[@]}" RL_KERNEL_KIMI_K31_READBACK_DIR="$OUT/l13-$arm/rb" "${F13[@]}" --out "$OUT/l13-$arm"
done

# --loss score_centering (the K3.1 W4A16 recipes' loss)
for L in 4 13; do
  E=$([ $L = 4 ] && echo "${EXPERTS4:-64}" || echo "${EXPERTS13:-32}")
  Q=$([ $L = 4 ] && echo "3072,1024" || echo "${SEQLENS13:-3072,1024}")
  FS=(python3 -m $M --layers $L --experts "$E" --seqlens "$Q" --loss score_centering)
  run sc-l$L-native "${FS[@]}" --out "$OUT/sc-l$L-native"
  [ $L = 4 ] && run sc-l4-pass RL_KERNEL_KIMI_K31_TRAIN_MODE=passthrough \
    RL_KERNEL_KIMI_K31_READBACK_DIR="$OUT/sc-l4-pass/rb" "${FS[@]}" --out "$OUT/sc-l4-pass"
  for arm in strict-a strict-b; do
    run sc-l$L-$arm "${S[@]}" RL_KERNEL_KIMI_K31_READBACK_DIR="$OUT/sc-l$L-$arm/rb" "${FS[@]}" \
      --out "$OUT/sc-l$L-$arm"
  done
done

python3 benchmarks/benchmark_kimi_k31_kda_norm.py --out "$OUT/kda_norm_latency.json" \
  > "$OUT/kda_norm_latency.log" 2>&1
echo "kda_norm_latency rc=$?"

C=(python3 -m $M compare)
for pair in "l4-native l4-pass" "l4-strict-a l4-strict-b" "l4-native l4-native-b" \
            "l4-native l4-strict-a" "l4-strict-v1 l4-strict-a" "l4-strict-v2 l4-strict-a" \
            "l13-strict-a l13-strict-b" "l13-native l13-strict-a" \
            "sc-l4-native sc-l4-pass" "sc-l4-strict-a sc-l4-strict-b" "sc-l4-native sc-l4-strict-a" \
            "sc-l13-strict-a sc-l13-strict-b" "sc-l13-native sc-l13-strict-a"; do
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
    sel = "" if d.get("selected_mismatched") is None else (
        f"  selected {d['selected_mismatched']}/{d['selected_values']}")
    print(f"{f.stem:48s} logp {d['logp_mismatched']}/{d['logp_tokens']} max {d['logp_max_abs']:.3e}"
          f"{sel}  dx_mismatched {d['dx_mismatched']}")
for rb in sorted(out.glob("*/rb")):
    s = readback.summarize(readback.load(rb, side="trainer"))
    visits = {op: v["visits"] for op, v in s["ops"].items()}
    print(f"{rb.parent.name:16s} arith={s['arith']} complete={s['complete']}"
          f" fallback_free={s['fallback_free']} {visits}"
          f" logp_entries={s['ops']['logp'].get('entries')}")
    for op in ("kda_conv", "kda_norm"):  # actual == ["cuda"]: no native (fla) call
        if op in s["ops"]:
            o = s["ops"][op]
            print(f"{'':16s} {op}: requested={o['requested']} actual={o['actual']}"
                  f" entries={o.get('entries')}")
    profiles = {}
    for f in rb.glob("*.jsonl"):
        last = [ln for ln in f.read_text().splitlines() if ln.strip()][-1]
        profiles.update({op: v.get("profile") for op, v in json.loads(last)["ops"].items()})
    print(f"{'':16s} kda_norm profile={profiles.get('kda_norm')}")
text = (out / "logp_paths_probe.json").read_text()
probe = json.loads(text[text.index("{"):]) if "{" in text else {}
print("logp_paths_probe ok =", probe.get("ok"))
lat = out / "kda_norm_latency.json"
if lat.exists():
    for row in json.loads(lat.read_text())["rows"]:
        print(f"  latency {row['impl']:24s} fwd {row['fwd_ms']:.3f} ms  fwd+bwd {row['fwd_bwd_ms']:.3f} ms")
for f in sorted(out.glob("cmp-l4-strict-v2--*.json")):
    text = f.read_text()
    d = json.loads(text[text.index("{"):])
    print(f"  {f.stem}: grad_sha_equal {d.get('grad_sha_equal')}")
for module, paths in sorted(probe.get("kda_paths", {}).items()):
    for attr, e in sorted(paths.items()):
        print(f"  {module.rsplit('.', 1)[-1]}.{attr}: exists={e['exists']} hooked={e['hooked']}")
for module, paths in sorted(probe.get("paths", {}).items()):
    for attr, e in sorted(paths.items()):
        print(f"  {module.rsplit('.', 1)[-1]}.{attr}: exists={e['exists']} hooked={e['hooked']}"
              f" raises={e.get('raises', '-')}")
PY
