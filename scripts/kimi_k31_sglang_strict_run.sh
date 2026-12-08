#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
#
# RFC #924 item 40: the whole strict Kimi-K3.1 SGLang check on one node, inside the
# Miles Kimi-K3.1 image (see docs/validation/kimi-k31-sglang-strict.md).
#
#   RUN=<output dir> TP=2 LAYERS=4 bash scripts/kimi_k31_sglang_strict_run.sh
#
# Steps: build rl_engine._C for this image's torch (in place, this checkout), write
# the config-only fixture, run SGLang servers on it (native twice for the noise
# floor, passthrough, strict with CUDA graphs, strict eager with seam capture,
# noop_control eager with seam capture, and strict / native eager for throughput),
# recompute every captured seam call in a separate process, and aggregate the gates
# into $RUN/gates.json.
#
# SKIP_BUILD=1 reuses an existing build; KEEP_CAPTURES=1 keeps every capture file (by
# default the recompute deletes them as it checks them, keeping a few per seam and group;
# a 4-layer TP2 run writes ~190 GB per capture server, 13 layers at TP8 ~1.6 TB);
# SGLANG_EXTRA appends SGLang flags to every server.
set -euo pipefail
REPO=$(cd "$(dirname "$0")/.." && pwd)
: "${RUN:?set RUN to an output directory}"
TP=${TP:-2}
LAYERS=${LAYERS:-4}
TPUT=${TPUT:-16}
PORT=${K31_PORT:-31400}
PY=${PYTHON:-python3}
mkdir -p "$RUN"
cd "$REPO"
export PYTHONPATH=$REPO${PYTHONPATH:+:$PYTHONPATH}

if [ "${SKIP_BUILD:-0}" != 1 ]; then
  command -v ninja >/dev/null || "$PY" -m pip install -q ninja
  MAX_JOBS=${MAX_JOBS:-48} "$PY" setup.py build_ext --inplace > "$RUN/build.log" 2>&1
fi
"$PY" - <<'EOF' | tee "$RUN/env.json"
import json, os, torch
from rl_engine import _C
import sglang
print(json.dumps({
    "C": os.path.realpath(_C.__file__),
    "symbols": {s: hasattr(_C, s) for s in
                ("kda_recurrent_fwd", "situ_glu_fwd", "k31_gate_gemm", "k31_router_topk",
                 "attn_res_fwd", "rmsnorm_forward", "stable_topk_per_row_out",
                 "deterministic_logp_tile_stats", "k31_kda_short_conv_fwd",
                 "k31_kda_short_conv_decode", "rmsnorm_gated_forward")},
    "torch": torch.__version__, "cuda": torch.version.cuda,
    "sglang": getattr(sglang, "__version__", None),
    "gpus": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
    "capability": [list(torch.cuda.get_device_capability(i))
                   for i in range(torch.cuda.device_count())],
}))
EOF

# unit tests incl. the CUDA seam == operator checks, against this image's torch
"$PY" -m pytest --version >/dev/null 2>&1 || "$PY" -m pip install -q pytest
"$PY" -m pytest -q -p no:cacheprovider tests/integrations/engines/rollout/sglang \
  > "$RUN/pytest.log" 2>&1 || echo "pytest failed (see $RUN/pytest.log)"
tail -1 "$RUN/pytest.log"

MODEL=$RUN/model-${LAYERS}l
"$PY" scripts/kimi_k31_sglang_strict_check.py fixture --layers "$LAYERS" --out "$MODEL"

probe() {  # name mode [probe flags...]
  local name=$1 mode=$2; shift 2
  echo "=== probe $name ($(date +%T))"
  # SGLANG_EXTRA: extra SGLang flags for every server (e.g. "--mem-fraction-static 0.62"
  # on 80 GB cards); they come last, so they override the probe's defaults
  # shellcheck disable=SC2086
  "$PY" scripts/kimi_k31_sglang_strict_check.py probe --model "$MODEL" --mode "$mode" \
    --tp "$TP" --layers "$LAYERS" --port "$PORT" --out "$RUN/probe-$name.json" --log "$RUN/server-$name.log" "$@" \
    ${SGLANG_EXTRA:+-- $SGLANG_EXTRA} \
    || echo "probe $name failed rc=$?"
  PORT=$((PORT + 1))
}
probe native native --tput "$TPUT" --update
probe native-repeat native --update   # run-to-run noise floor of native SGLang
probe passthrough passthrough --tput "$TPUT" --update
probe strict-graph strict --tput "$TPUT" --update --readback "$RUN/readback-strict-graph"
# capture servers record every seam call: no throughput run there (its I/O would
# dominate the timing and the 128-step batch alone is ~150 GB of KDA states)
probe strict-eager strict --eager --update \
  --readback "$RUN/readback-strict-eager" --capture "$RUN/captures-strict"
probe noop_control-eager noop_control --eager --update \
  --readback "$RUN/readback-noop_control-eager" --capture "$RUN/captures-noop_control"
probe strict-eager-tput strict --eager --tput "$TPUT"
probe native-eager native --eager --tput "$TPUT"

for m in strict noop_control; do
  if [ -d "$RUN/captures-$m" ]; then
    # each capture is deleted once checked (KEEP_CAPTURES=1 keeps them all); two matching
    # and two mismatching files per seam and group stay as evidence
    prune=(--prune 2)
    [ "${KEEP_CAPTURES:-0}" = 1 ] && prune=()
    "$PY" scripts/kimi_k31_sglang_strict_check.py recompute --captures "$RUN/captures-$m" \
      --out "$RUN/recompute-$m.json" ${prune[@]+"${prune[@]}"} > "$RUN/recompute-$m.log" 2>&1 \
      || echo "recompute $m failed"
    du -sh "$RUN/captures-$m"
  fi
done
"$PY" scripts/kimi_k31_sglang_strict_check.py gate --run-dir "$RUN" --out "$RUN/gates.json"
