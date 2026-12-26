#!/usr/bin/env bash
# RELEASE v1: the 8x H100 strict Muse-Glimmer LoRA GRPO run on Miles + strict SGLang (plan 0.1 item 23), one command:
#   preflight (refuses on any failure) -> smoke (L4 cut, same 8x layout, 3 steps) -> main run -> gate report -> verdict
#
#   scripts/miles_e2e_lora/run_8x.sh [--variant 1.0|1.5] [--steps N] [--out DIR] [--model DIR] [--data-set m10|m15|both]
#                                    [--control nc-a|nc-b|nc-c] [--no-smoke] [--smoke-only] [--cap S] [--smoke-cap S]
#                                    [--queue auto|gpu_run|none] [--no-hash-shards] [--bitcheck always|sku] [--dry-run]
#                                    [--rehearsal-2x]
#
# Layout (configs/integrations/orchestrators/miles/muse_glimmer_8x_tp1x4_fsdp4.yaml): TorchTitan FSDP2 DP4 trainer on
# GPUs 0-3, four strict SGLang TP1 engines on GPUs 4-7, LoRA r32/a64 (7 fully qualified targets) broadcast to the four
# engines, seq length 16384, 8 prompts x n=8 = one optimizer update per rollout step, gen 2 on both sides.
# Defaults per variant (plan items 19, 23; 8X_READINESS S13): 1.0 = 21 trained steps (20 judged: Miles exports no
# adapter after the last step), 1.5 = 6 trained steps (5 judged); data = the selected set of the variant
# (data/m2-mix/selected-full/m10 | m15, 0 < pass rate < 1 at n=8); reward = correctness (probes/m2/m2_rewards.py,
# M2_REWARD=correct: verl's GSM8K strict / MATH boxed scorers).
# The smoke runs the same layout and gate on the variant's 4-layer cut with the M2 recipe sizes (seq 2048, response
# 256, probe256-trainer, the m2_dense reward: a cut emits no correct answers) and must PASS before the main run starts.
# --dry-run: preflight in dry-run mode (hardware checks skipped), then the full Miles argv and env of every stage;
# nothing is launched. --rehearsal-2x: the same runbook on the 2x box (trainer GPU0 + one strict engine GPU1, the smoke
# stage only, referees at world size 1) to exercise run_8x.sh itself; it is never the release run. Exit codes: 0 PASS (or PASS-AS-CONTROL with --control), 1 FAIL, 2 refused (preflight/usage).
# Outputs: <out>/{preflight,smoke,main}/, <out>/RELEASE_VERDICT.json, <out>/run_8x.log.
set -euo pipefail
HERE=$(cd "$(dirname "$0")/../.." && pwd)
R=${RLK_ROOT:-$HOME/rlk-muse}
MILES_ENV=${MILES_ENV:-$R/miles-env}
CONFIG=$HERE/configs/integrations/orchestrators/miles/muse_glimmer_8x_tp1x4_fsdp4.yaml
VARIANT=1.0 STEPS= OUT= MODEL= DATASET= CONTROL= SMOKE=1 SMOKE_ONLY=0 CAP= SMOKE_CAP=900 QUEUE=auto DRY=0 REHEARSAL=0
PF_EXTRA=()
usage() { sed -n '2,25p' "$0"; exit 2; }
while [ $# -gt 0 ]; do
  case $1 in
    --variant) VARIANT=$2; shift 2 ;;
    --steps) STEPS=$2; shift 2 ;;
    --out) OUT=$2; shift 2 ;;
    --model) MODEL=$2; shift 2 ;;
    --data-set) DATASET=$2; shift 2 ;;
    --control) CONTROL=$2; shift 2 ;;
    --no-smoke) SMOKE=0; shift ;;
    --smoke-only) SMOKE_ONLY=1; shift ;;
    --cap) CAP=$2; shift 2 ;;
    --smoke-cap) SMOKE_CAP=$2; shift 2 ;;
    --queue) QUEUE=$2; shift 2 ;;
    --no-hash-shards) PF_EXTRA+=(--no-hash-shards); shift ;;
    --bitcheck) PF_EXTRA+=(--bitcheck "$2"); shift 2 ;;
    --dry-run) DRY=1; shift ;;
    --rehearsal-2x) REHEARSAL=1; shift ;;
    -h|--help) usage ;;
    *) echo "[run_8x] unknown option $1 (fail closed)"; exit 2 ;;
  esac
done
case $VARIANT in 1.0) TAG=m10 DEF_STEPS=21 ;; 1.5) TAG=m15 DEF_STEPS=6 ;; *) echo "[run_8x] --variant 1.0|1.5"; exit 2 ;; esac
case ${CONTROL:-none} in none|nc-a|nc-b|nc-c) ;; *) echo "[run_8x] --control nc-a|nc-b|nc-c"; exit 2 ;; esac
[ "$SMOKE" = 1 ] || [ "$SMOKE_ONLY" = 0 ] || { echo "[run_8x] --no-smoke and --smoke-only exclude each other"; exit 2; }
STEPS=${STEPS:-$DEF_STEPS}
WORLD=4 GPUS=0,1,2,3,4,5,6,7 LAYOUT_JSON=
if [ "$REHEARSAL" = 1 ]; then   # 2x rehearsal of the runbook: smoke only, 1 trainer + 1 engine (never the release run)
  [ "$SMOKE" = 1 ] || { echo "[run_8x] --rehearsal-2x runs the smoke stage; drop --no-smoke"; exit 2; }
  SMOKE_ONLY=1 WORLD=1 GPUS=0,1 LAYOUT_JSON='"trainer_gpus":1,"rollout_gpus":1,'
  PF_EXTRA+=(--layout 2x)
fi
[[ $STEPS =~ ^[0-9]+$ ]] && [ "$STEPS" -ge 2 ] || { echo "[run_8x] --steps must be an integer >= 2 (J+1 trained, J judged)"; exit 2; }
MODEL=${MODEL:-$([ "$VARIANT" = 1.0 ] && echo "$HOME/models/Muse-Glimmer-30B" || echo "$HOME/models/Muse-Glimmer-1.5-30B")}
DATASET=${DATASET:-$TAG}
CAP=${CAP:-$((900 + 180 * STEPS))}     # load ~250 s + measured 2x step 93-102 s; the 8x step is expected faster
OUT=${OUT:-$R/out-8x/$TAG-${CONTROL:-baseline}-$(date -u +%Y%m%dT%H%M%SZ)}
mkdir -p "$OUT"
OUT=$(cd "$OUT" && pwd)
exec > >(tee -a "$OUT/run_8x.log") 2>&1
log() { echo "[run_8x] $(date -u +%FT%TZ) $*"; }

if [ ! -f "$R/envs/miles-env/env.sh" ]; then log "REFUSED: $R/envs/miles-env/env.sh missing"; exit 2; fi
# env.sh reads $1 as the venv dir: pass it explicitly
source "$R/envs/miles-env/env.sh" "$MILES_ENV"
# Ray + 4 SGLang engines + 4 trainer ranks hold many fds; a fresh box often has a soft limit of 1024 (preflight P17)
ulimit -n "$(ulimit -Hn)" 2>/dev/null || true
export M2_REWARD=correct            # read by probes/m2/m2_rewards.py in the rollout workers (inherited through ray start)
GPU_RUN=$R/kernels/gpu_run.sh
case $QUEUE in
  auto) [ -x "$GPU_RUN" ] && QUEUE=gpu_run || QUEUE=none ;;
  gpu_run) [ -x "$GPU_RUN" ] || { log "REFUSED: --queue gpu_run but $GPU_RUN missing"; exit 2; } ;;
  none) ;;
  *) log "--queue auto|gpu_run|none"; exit 2 ;;
esac
[ "$QUEUE" = gpu_run ] && PF_EXTRA+=(--gpu-run "$GPU_RUN")
# Fresh box: the export can carry the old box's kernels/locks/DEADLINE (a rental hard stop). gpu_run.sh then refuses
# every stage (rc 75, judged as a FAIL) or silently clamps the stage timeout, which kills the main run mid-way. Refuse
# here, before anything starts, when the deadline leaves less than preflight P14 + the smoke cap + the main cap.
if [ "$QUEUE" = gpu_run ] && [ "${GPU_RUN_IGNORE_DEADLINE:-0}" != 1 ]; then
  DL_FILE=${GPU_RUN_LOCKDIR:-$HOME/rlk-muse/kernels/locks}/DEADLINE   # the lock dir gpu_run.sh itself reads
  if [ -s "$DL_FILE" ]; then
    DL=$(head -1 "$DL_FILE" | tr -dc 0-9); DL=${DL:-0}
    DL_NEED=$(( 900 + (SMOKE == 1 ? SMOKE_CAP : 0) + (SMOKE_ONLY == 1 ? 0 : CAP) ))
    DL_LEFT=$(( DL - $(date +%s) ))
    if [ "$DL_LEFT" -lt "$DL_NEED" ]; then
      DL_MSG="GPU deadline $DL_FILE = $(date -u -d "@$DL" +%FT%TZ) leaves ${DL_LEFT}s, the stages need ${DL_NEED}s (P14 + smoke cap + main cap): gpu_run.sh would refuse (rc 75) or cut the run. Remove or update it (copied from the old box?) or set GPU_RUN_IGNORE_DEADLINE=1"
      if [ "$DRY" = 1 ]; then log "WOULD REFUSE: $DL_MSG"; else log "REFUSED: $DL_MSG"; exit 2; fi
    fi
  fi
fi
[ "$REHEARSAL" = 1 ] && log "REHEARSAL on the 2x layout (not the release run)"
log "tree=$HERE head=$(git -C "$HERE" rev-parse --short=12 HEAD) variant=$VARIANT steps=$STEPS model=$MODEL data=selected-full/$DATASET control=${CONTROL:-none} smoke=$SMOKE cap=${CAP}s queue=$QUEUE out=$OUT"

# ------------------------------------------------------------------------------------------- 1. preflight
PF=(bash "$HERE/scripts/miles_e2e_lora/preflight.sh" --variant "$VARIANT" --model "$MODEL" --data-set "$DATASET"
    --steps "$STEPS" --out "$OUT/preflight" "${PF_EXTRA[@]+"${PF_EXTRA[@]}"}")
[ "$DRY" = 1 ] && PF+=(--dry-run)
if ! "${PF[@]}"; then
  log "REFUSED: preflight failed ($OUT/preflight/preflight.json); nothing was launched"
  exit 2
fi

LAUNCH=(env PYTHONPATH="$HERE" "$PY" -s -m rl_engine.integrations.orchestrators.miles.muse_glimmer.launch)
SMOKE_ARGS=(--config "$CONFIG" --override "{${LAYOUT_JSON}\"seq_length\":2048,\"sglang_context_length\":4096,\"sglang_mem_fraction_static\":0.6,\"rollout_max_response_len\":256,\"titan_model_flavor\":\"cut\"}"
            --model "$R/probes/phaseB/bcuts/$TAG-L4" --data "$R/data/m2-mix/probe256-trainer"
            --reward-fn "$R/probes/m2/reward_fn.py:miles_reward" --steps 3 --out "$OUT/smoke")
MAIN_ARGS=(--config "$CONFIG" --model "$MODEL" --data "$R/data/m2-mix/selected-full/$DATASET"
           --reward-fn "$R/probes/m2/m2_rewards.py:miles_reward" --steps "$STEPS" --out "$OUT/main"
           ${CONTROL:+--control "$CONTROL"})

show_plan() {  # $1 = stage name, rest = launch args: the exact Miles command the run stage executes
  local stage=$1; shift
  local pj="$OUT/plan-${stage%% *}.json"
  "${LAUNCH[@]}" plan "$@" > "$pj.raw" 2>&1 || { log "launch plan failed for $stage:"; tail -n 5 "$pj.raw"; return 1; }
  "$PY" -s - "$pj.raw" "$pj" "$stage" "$PY" <<'PY'
import json, shlex, sys
raw, dst, stage, py = sys.argv[1:5]
lines = open(raw).read().splitlines()
p = json.loads("\n".join(lines[next(i for i, l in enumerate(lines) if l.startswith("{")):]))
open(dst, "w").write(json.dumps(p, indent=2) + "\n")
print(f"===== {stage}: {p['gpus']} GPUs, cwd {p['cwd']}")
print("env (both sides: the trainer actors get it through --train-env-vars, the engines through the private ray head):")
for k in sorted(p["env"]):
    print(f"  {k}={shlex.quote(p['env'][k])}")
print("  (+ inherited from run_8x.sh: M2_REWARD=correct, the miles-env PATH/CUDA_HOME/SGLANG_RUST_BUILD_MODE=never)")
argv, out, i = p["argv"], [f"{shlex.quote(py)} -s train.py"], 0
while i < len(argv):
    a = argv[i]
    if a.startswith("--") and i + 1 < len(argv) and not argv[i + 1].startswith("--"):
        out.append(f"{a} {shlex.quote(argv[i + 1])}")
        i += 2
    else:
        out.append(shlex.quote(a))
        i += 1
print("argv (@staged = the model dir the launcher stages: the checkpoint itself, or <out>/model for a cut):")
print("  " + " \\\n    ".join(out))
PY
}

if [ "$DRY" = 1 ]; then
  [ "$SMOKE" = 1 ] && show_plan "smoke ($TAG-L4 cut, 3 steps)" "${SMOKE_ARGS[@]}"
  [ "$SMOKE_ONLY" = 1 ] || show_plan "main ($VARIANT 52 layers, $STEPS steps${CONTROL:+, control $CONTROL})" "${MAIN_ARGS[@]}"
  log "DRY RUN: nothing launched; preflight report $OUT/preflight/preflight.json"
  exit 0
fi

launch_stage() {  # $1 = stage dir name, $2 = cap seconds, rest = launch args
  local stage=$1 cap=$2; shift 2
  local run=("${LAUNCH[@]}" run --timeout $((cap - 60)) "$@")
  log "launch $stage (cap ${cap}s)"
  if [ "$QUEUE" = gpu_run ]; then
    "$GPU_RUN" --priority "$GPUS" "$cap" "${run[@]}" || return 1
  else
    env CUDA_VISIBLE_DEVICES="$GPUS" "${run[@]}" || return 1
  fi
}

# ------------------------------------------------------------------------------------------- referees
referee() {  # $1 = run dir, $2 = baseline|NC-A|NC-B|NC-C; writes <run>/referee.tsv, returns 1 on any non-pass
  local run=$1 kind=$2 m2=$R/probes/m2 rc=0 n minf brc
  : > "$run/referee.tsv"
  res() { printf '%s\t%s\t%s\n' "$1" "$2" "$3" | tee -a "$run/referee.tsv"; }
  if ! env PYTHONPATH="$HERE" "$PY" -s -m rl_engine.integrations.orchestrators.miles.muse_glimmer.m2_layout bridge "$run" \
       > "$run/m2_bridge.log" 2>&1; then
    res bridge ERROR "$(tail -n 1 "$run/m2_bridge.log")"; return 1
  fi
  n=$(cat "$run/m2/judged_steps"); minf=0.5; [ "$kind" = baseline ] || minf=0
  "$PY" -s "$m2/m2_step_report.py" --framework miles --metrics "$run/m2/events" --rollout-dumps "$run/m2/rollout/{rollout_id}.pt" \
    --adapter-dir "$run/adapters" --wid-log "$run/weight_identity" --world-size "$WORLD" --total-steps "$n" --first-step 1 \
    --min-frac "$minf" --json "$run/step_report.json" --md "$run/step_report.md" > "$run/step_report.log" 2>&1 || rc=1
  res step_report "$(grep -o 'verdict=[A-Z-]*' "$run/step_report.log" | tail -n 1 | cut -d= -f2)" \
      "$(grep '^nonzero_grad_steps=' "$run/step_report.log" | tail -n 1)"
  brc=$(tr -dc '0-9' < "$run/m2/bundle_gate.rc" 2>/dev/null || true)
  local common=(--metrics "$run/m2/events" --metrics "$run/m2/metrics.jsonl" --step-offset 1 --server-log "$run/rollout_engine.log"
                --weight-decay 0.0 --framework miles --wid-log "$run/weight_identity" --world-size "$WORLD"
                --initial-digest "$(cat "$run/m2/initial_digest")" --bundle-gate-log "$run/m2/bundle_gate.jsonl" ${brc:+--bundle-gate-rc $brc})
  if [ "$kind" = baseline ]; then
    "$PY" -s "$m2/nc_gate.py" gate "${common[@]}" --mode observe --record "$run/gate_observe.jsonl" > "$run/gate.log" 2>&1 || rc=1
    res nc_gate "$(tail -n 1 "$run/gate.log" | awk '$1 == "GATE" {print $NF}')" "$run/gate.log"
  else
    local kc=(); [ "$kind" = NC-C ] && kc=(--positions-fn none)
    "$PY" -s "$m2/nc_gate.py" control --control "$kind" "${common[@]}" --require-gate-rc "${kc[@]+"${kc[@]}"}" \
      --record "$run/gate_observe.jsonl" --json "$run/control.json" > "$run/control.log" 2>&1 || rc=1
    res nc_gate_control "$(tail -n 1 "$run/control.log" | awk '$1 == "CONTROL" {print $NF}')" "$run/control.log"
  fi
  if [ -d "$run/dump/train_data" ] && { [ "$kind" = baseline ] || [ "$kind" = NC-C ]; }; then
    env PYTHONPATH="$HERE" "$PY" -s -m rl_engine.integrations.orchestrators.miles.muse_glimmer.m2_layout offline-ncc "$run" --k 8 \
      --json "$run/m2/offline_ncc.json" > "$run/offline_ncc.log" 2>&1 || rc=1
    res offline_ncc "$(tail -n 1 "$run/offline_ncc.log" | awk '{print $NF}')" "$run/m2/offline_ncc.json"
  fi
  return $rc
}

judge() {  # $1 = run dir, $2 = expected launcher status; prints one summary line, returns 1 unless every referee passed
  local run=$1 want=$2 kind=$3
  "${LAUNCH[@]}" report --out "$run" > "$run/report.log" 2>&1 || true
  "$PY" -s - "$run" "$want" "$kind" <<'PY'
import json, sys
from pathlib import Path
run, want, kind = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
try:
    v = json.loads((run / "verdict.json").read_text())
except (OSError, ValueError) as e:
    print(f"[judge] {run.name}: no verdict.json ({e})"); sys.exit(1)
ref = dict(line.rstrip("\n").split("\t")[:2] for line in open(run / "referee.tsv") if "\t" in line) \
    if (run / "referee.tsv").exists() else {}
need = {"step_report": "PASS"}
if kind == "baseline":
    need.update(nc_gate="PASS", offline_ncc="PASS-AS-CONTROL")
else:
    need.update(nc_gate_control="PASS-AS-CONTROL")
    if kind == "NC-C":
        need["offline_ncc"] = "PASS-AS-CONTROL"
bad = [f"launcher {v.get('status')} (want {want})"] if v.get("status") != want else []
if kind == "baseline" and not v.get("gated_gen2"):
    bad.append("gated_gen2 false")
rc_status = (v.get("recount") or {}).get("status")
if kind in ("baseline", "NC-C") and rc_status != "AGREE":
    bad.append(f"recount {rc_status}")
bad += [f"{k} {ref.get(k)!r} (want {w})" for k, w in need.items() if ref.get(k) != w]
m = v.get("miles") or {}
summary = {"run": str(run), "status": "PASS" if not bad else "FAIL", "problems": bad, "launcher": v.get("status"),
           "gated_gen2": v.get("gated_gen2"), "mismatches": v.get("mismatches"), "referees": ref,
           "train_wall_s": v.get("train_wall_s"), "wall_per_step_s": v.get("wall_per_step_s"),
           "nonzero_grad_steps": m.get("nonzero_grad_steps"), "launcher_problems": v.get("problems")}
(run / "judge.json").write_text(json.dumps(summary, indent=2, default=str) + "\n")
print(f"[judge] {run.name}: {summary['status']} launcher={v.get('status')} gated_gen2={v.get('gated_gen2')} "
      f"mismatches={v.get('mismatches')} wall/step={v.get('wall_per_step_s')} referees={ref} problems={bad}")
sys.exit(0 if not bad else 1)
PY
}

STAGES=()
final() {  # $1 = PASS|FAIL
  "$PY" -s - "$OUT" "$1" "${STAGES[@]}" <<'PY'
import json, sys, time
from pathlib import Path
out, verdict, stages = Path(sys.argv[1]), sys.argv[2], sys.argv[3:]
rec = {"verdict": verdict, "utc": time.strftime("%FT%TZ", time.gmtime()),
       "preflight": json.loads((out / "preflight/preflight.json").read_text()).get("verdict"),
       "stages": {s: (json.loads((out / s / "judge.json").read_text()) if (out / s / "judge.json").exists() else None)
                  for s in stages}}
(out / "RELEASE_VERDICT.json").write_text(json.dumps(rec, indent=2, default=str) + "\n")
print(f"RELEASE RUN VERDICT: {verdict}  ({out / 'RELEASE_VERDICT.json'})")
PY
}

# ------------------------------------------------------------------------------------------- 2. smoke
if [ "$SMOKE" = 1 ]; then
  STAGES+=(smoke)
  launch_stage smoke "$SMOKE_CAP" "${SMOKE_ARGS[@]}" || log "smoke launcher exit non-zero (judged below)"
  referee "$OUT/smoke" baseline || true
  if ! judge "$OUT/smoke" PASS baseline; then
    log "smoke FAILED: the main run is not started"; final FAIL; exit 1
  fi
  if [ "$SMOKE_ONLY" = 1 ]; then final PASS; exit 0; fi
fi

# ------------------------------------------------------------------------------------------- 3. main run
STAGES+=(main)
KIND=baseline WANT=PASS
case ${CONTROL:-} in nc-a) KIND=NC-A WANT=PASS-AS-CONTROL ;; nc-b) KIND=NC-B WANT=PASS-AS-CONTROL ;; nc-c) KIND=NC-C WANT=PASS-AS-CONTROL ;; esac
launch_stage main "$CAP" "${MAIN_ARGS[@]}" || log "main launcher exit non-zero (judged below)"
# ------------------------------------------------------------------------------------------- 4. gate report + verdict
referee "$OUT/main" "$KIND" || true
if judge "$OUT/main" "$WANT" "$KIND"; then final PASS; exit 0; fi
final FAIL
exit 1
