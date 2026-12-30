#!/bin/bash
# INK-56 joint regression, GPU tier: runs INSIDE one step of the Miles image that holds 1 to 4 idle GPUs.
# Called by gpu_tier.sbatch; see README.md. Modes:
#   gpu_tier.sh run        every GPU gate of PROFILE; the 4 slots are dealt to the cards, each card runs its gates in turn
#   gpu_tier.sh summarize  one PASS / FAIL from the files the layers left behind
# Environment: W (clean worktree of the handoff branch), WORK (models/Inkling-2-Mini-bf16, runs/),
# TAG (new for every run: the layers refuse to overwrite), PROFILE (quick|full, default quick),
# H (folder of the layer runbooks, inside W, default $W/h100-handoff), JOINT_GPUS (nvidia-smi indices, default: up to 4 of the visible cards). EXPECTED_CAP defaults to the
# first card's compute capability; on anything but 9.0 (H100) the outputs say they are not an H100 result.
set -u
MODE=${1:?usage: gpu_tier.sh run|summarize}
: "${W:?}" "${WORK:?}" "${TAG:?}"
PROFILE=${PROFILE:-quick}
export W WORK TAG H=${H:-$W/h100-handoff} PY=python3 PYTHONPATH=$W
OUT=$WORK/joint/$TAG
RJ="python3 -m rl_engine.validation.models.inkling2.joint_regression"
cd "$W" || exit 2
case $MODE in
run)
  if [ -e "$OUT/gates" ]; then echo "refusing to overwrite $OUT: use a new TAG"; exit 2; fi
  mkdir -p "$OUT/gates"
  exec > >(tee "$OUT/run.log") 2>&1
  date -u
  echo "tag=$TAG profile=$PROFILE tree=$(git rev-parse HEAD) status=[$(git status --porcelain --untracked-files=no | tr '\n' ' ')]"
  { python3 -c "import sys,torch,triton;print(sys.version.split()[0],torch.__version__,torch.version.cuda,triton.__version__)"
    nvidia-smi --query-gpu=index,name,memory.used,compute_cap --format=csv,noheader; } | tee "$OUT/env.txt"
  # the layers' runbook folders are not part of the repository: the operator puts them under $H
  for d in ink56-strict-model ink56-sglang-binding ink56-miles-binding ink56-ablations-seq; do
    [ -d "$H/$d/scripts" ] || { echo "missing $H/$d: put the layer runbook folders under H (see README.md)"; exit 2; }
  done
  IFS=, read -r -a GPUS <<< "${JOINT_GPUS:-$(nvidia-smi --query-gpu=index --format=csv,noheader | head -4 | paste -sd,)}"
  [ "${#GPUS[@]}" -gt 0 ] || { echo "no GPU visible"; exit 2; }
  cap=$(nvidia-smi -i "${GPUS[0]}" --query-gpu=compute_cap --format=csv,noheader)
  export EXPECTED_CAP=${EXPECTED_CAP:-$cap}
  [ "$cap" = 9.0 ] || echo "compute capability $cap: this is not an H100 result" | tee "$OUT/not_h100.txt"
  $RJ plan --profile "$PROFILE" > "$OUT/plan.txt" || exit 2
  if [ -n "${ONLY:-}" ]; then  # rerun of named gates, e.g. ONLY=sglang.S4:sglang.S5; the others stay NOT_RUN
    for id in ${ONLY//:/ }; do
      grep -F "|$id|" "$OUT/plan.txt" || { echo "ONLY: no gate $id in profile $PROFILE" >&2; exit 2; }
    done > "$OUT/only.txt"
    mv "$OUT/only.txt" "$OUT/plan.txt"
    echo "ONLY=$ONLY: this run alone cannot be JOINT_PASS" | tee "$OUT/only_run.txt"
  fi
  pids=()
  n=${#GPUS[@]}
  for card in "${!GPUS[@]}"; do
    gpu=${GPUS[$card]}
    (
      while IFS='|' read -r slot id cmd; do
        [ $((slot % n)) = "$card" ] || continue
        echo "$(date -u +%T) slot $slot gpu $gpu start $id"
        GPU=$gpu bash -c "$cmd" > "$OUT/gates/$id.log" 2>&1
        echo "$(date -u +%T) slot $slot gpu $gpu done  $id rc=$?" | tee -a "$OUT/gates/rc.txt"
      done < "$OUT/plan.txt"
    ) &
    pids+=($!)
  done
  for p in "${pids[@]}"; do wait "$p"; done
  date -u
  ;;
summarize)
  mkdir -p "$OUT"
  $RJ summarize --work "$WORK" --tag "$TAG" --profile "$PROFILE" --out "$OUT" | tee "$OUT/summary.log"
  rc=${PIPESTATUS[0]}
  [ -f "$OUT/not_h100.txt" ] && cat "$OUT/not_h100.txt" | tee -a "$OUT/summary.log"
  exit "$rc"
  ;;
*) echo "unknown mode $MODE"; exit 2;;
esac
