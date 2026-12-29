#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# DeepSeek-V4-Flash 7L | ROCm | Megatron actor | vLLM rollout | RL-Kernel
# One physical node, serial GPU reuse. The upstream verl GRPO launcher is a
# functional reference; its resident Ray worker topology is not this experiment.
# See run_deepseek_v4_flash_rocm_n1_n5.md for asset and runtime preparation.
set -euo pipefail

RECIPES_REV=0ae7df3949eb490f94caf19afb4f534dc4428647
EXPECTED_RLK_SHA=${EXPECTED_RLK_SHA:-501241800bbd06280707f911ff9c15e58b66e98d}
PYTHON=${PYTHON:-python3}
NNODES=${NNODES:-1}
NGPUS_PER_NODE=${NGPUS_PER_NODE:-8}
GPUS=${GPUS:-"0 1 2 3 4 5 6 7"}
TARGET_DATASET=${TARGET_DATASET:-dapo}

usage() {
    cat <<'EOF'
Usage: bash run_deepseek_v4_flash_rocm_n1_n5.sh [--dry-run] [N1 N2 N3 N4 N5]
Default: all five groups. Select a subset with positional group names.
Default execution prepares the pinned runtime and assets on the ROCm host.
Set MODEL_PATH (prepared 7L checkpoint), DATA_PATH (original DAPO parquet),
WORK (persistent workspace). MODEL_CACHE / DOWNLOAD_DAPO=1 opt in to downloads.
GPUS is a space-separated physical GPU pool (default 0..7).
GROUPS_TO_RUN can select groups instead of positional arguments.
TARGET_DATASET=dapo (default); lcc is an explicit separate workload.
WANDB_MODE=offline (default) or online with WANDB_API_KEY.
RLK_PREPARED=1 uses an explicitly prepared runtime; see the documentation.
EOF
}
fail() { echo "ERROR: $*" >&2; exit 1; }

dry_run=0
case "${1:-}" in
    -h|--help) usage; exit 0 ;;
    --dry-run) dry_run=1; shift ;;
esac
[[ "$NNODES" == 1 && "$NGPUS_PER_NODE" == 8 ]] || fail "single-node eight-GPU machine only"
case "$TARGET_DATASET" in dapo|lcc) ;; *) fail "target must be dapo or lcc" ;; esac
if (( $# == 0 )); then
    if [[ -n "${GROUPS_TO_RUN:-}" ]]; then
        read -r -a requested_groups <<< "$GROUPS_TO_RUN"
        set -- "${requested_groups[@]}"
    else
        set -- N1 N2 N3 N4 N5
    fi
fi
(( $# > 0 )) || fail "select at least one group"
groups=("$@")
read -r -a gpu_pool <<< "$GPUS"
(( ${#gpu_pool[@]} >= 2 )) || fail "select at least two GPUs"
declare -A seen_gpu=() seen_group=()
for gpu in "${gpu_pool[@]}"; do
    [[ "$gpu" =~ ^[0-7]$ ]] || fail "GPU must be a physical ordinal 0..7"
    [[ ! ${seen_gpu[$gpu]+set} ]] || fail "duplicate GPU $gpu"
    seen_gpu[$gpu]=1
done

# The recipe executor owns these exact profiles; do not derive actor DP from
# total allocated GPUs. N5 intentionally uses Dense DP4 to form EP4.
printf 'Group Actor(TP/PP/EP/ETP/CP/DP) ActorGPUs Rollout(TP/PP/EP/DP) RolloutGPUs Peak\n'
for group in "${groups[@]}"; do
    case "$group" in
        N1) rollout_tp=1; actor_ep=1; actor_dp=1 ;;
        N2) rollout_tp=2; actor_ep=1; actor_dp=1 ;;
        N3) rollout_tp=4; actor_ep=1; actor_dp=1 ;;
        N4) rollout_tp=8; actor_ep=1; actor_dp=1 ;;
        N5) rollout_tp=8; actor_ep=4; actor_dp=4 ;;
        *) fail "unknown group $group" ;;
    esac
    [[ ! ${seen_group[$group]+set} ]] || fail "duplicate group $group"
    seen_group[$group]=1
    actor_gpus=$((2 * actor_dp))
    peak=$((actor_gpus > rollout_tp ? actor_gpus : rollout_tp))
    (( ${#gpu_pool[@]} >= peak )) || fail "$group needs $peak GPUs; no topology fallback"
    printf '%s 1/2/%s/1/1/%s %s %s/1/1/1 %s %s\n' \
        "$group" "$actor_ep" "$actor_dp" "$actor_gpus" "$rollout_tp" "$rollout_tp" "$peak"
done
printf 'Layers=0..6 ActorSplit=4,3 Instances=1 Target=%s Updates=3 TargetBatch=8x16 Prompt=1024 Response=7168\n' "$TARGET_DATASET"
if (( dry_run )); then
    echo "DRY_RUN: topology only; no GPU execution or acceptance."
    exit 0
fi

if [[ "${RLK_PREPARED:-0}" != 1 ]]; then
    script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
    exec "$PYTHON" "$script_dir/prepare_dsv4_rocm_n1_n5.py" "${groups[@]}"
fi

: "${RECIPES_DIR:?path to the prepared recipes checkout}"
: "${WORK:?path to prepared seven-layer workspace}"
: "${RUNTIME_LOCK:?runtime image/source lock}"
: "${HEALTH_RECEIPT:?GPU qualification receipt}"
: "${RESOURCE_POLICY:?resource policy JSON}"

RECIPES_DIR=$(cd "$RECIPES_DIR" && pwd -P)
WORK=$(cd "$WORK" && pwd -P)
lock_path=models/deepseek-v4/rocm/seven-layer/sources.lock.json
# Permit a committed source-lock-only update to rebuild against dsv4-rocm.
# No executor changes, dirty files, or floating branch dependency.
git -C "$RECIPES_DIR" cat-file -e "$RECIPES_REV^{commit}"
[[ -z $(git -C "$RECIPES_DIR" status --porcelain) ]] || fail "recipes checkout must be clean"
git -C "$RECIPES_DIR" diff --quiet "$RECIPES_REV" HEAD -- . ":(exclude)$lock_path" \
    || fail "recipes checkout differs from the pinned executor"
recipe_sha=$(git -C "$RECIPES_DIR" rev-parse HEAD)

# Validate prepared profiles and immutable runtime metadata before any GPU work.
image=$("$PYTHON" - "$WORK" "$RUNTIME_LOCK" "$HEALTH_RECEIPT" "$RESOURCE_POLICY" \
    "$RECIPES_DIR/$lock_path" "$recipe_sha" "$EXPECTED_RLK_SHA" "$TARGET_DATASET" "${groups[@]}" <<'PY'
import hashlib
import json
import re
import sys
from pathlib import Path

work, runtime, health, policy, source = map(Path, sys.argv[1:6])
recipe, rlk, dataset, *groups = sys.argv[6:]

def load(path):
    return json.loads(path.read_text())

def require(condition, message):
    if not condition:
        raise SystemExit(message)

lock = load(runtime)
pins = load(source)
require(lock["recipe_commit"] == recipe and lock["sources"] == pins, "Runtime/recipe source lock mismatch")
require(pins["kernel"]["commit"] == rlk, "Runtime RL-Kernel commit differs from EXPECTED_RLK_SHA")
image = lock["image_id"]
require(re.fullmatch(r"sha256:[0-9a-f]{64}", image), "Require an immutable Docker image ID")
receipt = load(health)
require(receipt["status"] == "PASS" and receipt["image_id"] == image, "GPU receipt/image mismatch")
require(not load(policy).get("shared_contexts"), "This launcher requires no shared GPU context exceptions")
model = work / "models/DeepSeek-V4-Flash-7L"
require(load(model / "config.json")["num_hidden_layers"] == 7, "Expected original seven-layer checkpoint")
require((model / "checkpoint.lock.json").is_file(), "Missing checkpoint lock")
require((work / "evidence/fixed-input-suite.json").is_file(), "Missing fixed audit suite")
requests = work / "data/requests-N"
request_lock = load(requests / "requests.lock.json")
require(request_lock["model_sha256"] == load(model / "checkpoint.lock.json")["safetensors_sha256"], "Request/checkpoint lock mismatch")
require(hashlib.sha256((model / "tokenizer.json").read_bytes()).hexdigest() == request_lock["tokenizer_sha256"], "Tokenizer hash mismatch")
for name in groups:
    profile = load(work / "profiles" / (name + ".json"))
    tp = {"N1": 1, "N2": 2, "N3": 4, "N4": 8, "N5": 8}[name]
    ep = 4 if name == "N5" else 1
    a, r = profile["actor"], profile["rollout"]
    require(profile["id"] == name and profile["original_layers"] == list(range(7)), "Wrong profile/layers")
    require(profile["actor_pp_layers"] == [[0, 1, 2, 3], [4, 5, 6]], "Wrong pipeline split")
    require(all(a[k] == v for k, v in dict(tp=1, pp=2, ep=ep, etp=1, cp=1, dp=ep, expert_dp=1, gpus=2*ep, sequence_parallel=False).items()), "Wrong actor profile")
    require(all(r[k] == v for k, v in dict(tp=tp, pp=1, ep=1, dp=1, cp=1, gpus=tp, instances=1).items()), "Wrong rollout profile")
    require(profile["phase_reuse"] is True and profile["peak_physical_gpus"] == max(2*ep, tp), "Wrong GPU reuse")
    require(profile["update_limit"] == 3 and profile["target_load"] == dict(prompts=8, responses_per_prompt=16, prompt_cap=1024, response_cap=7168), "Wrong target workload")
for task in ("copy", dataset):
    for step in range(1, 5):
        name = f"{task}-step{step}.json"
        raw = (requests / name).read_bytes()
        require(hashlib.sha256(raw).hexdigest() == request_lock["files"][name], f"Request hash mismatch: {name}")
        request = json.loads(raw)
        if task == dataset:
            require(len(request["prompts"]) == 8 and request["samples_per_prompt"] == 16
                    and request["prompt_cap"] == 1024 and request["max_tokens"] == 7168,
                    f"Target workload differs: {name}")
print(image)
PY
)
[[ $(docker image inspect --format '{{.Id}}' "$image") == "$image" ]] || fail "runtime image not available"

# Keep the native phase runner and independent verifier, rather than replacing
# them with main_ppo or reusing rollout_logprobs as actor scores.
cmd=("$PYTHON" "$RECIPES_DIR/scripts/seven_layer/execute.py"
    --work "$WORK" --image "$image"
    --gpus "${gpu_pool[@]}" --groups "${groups[@]}"
    --runtime-lock "$RUNTIME_LOCK" --resource-policy "$RESOURCE_POLICY"
    --health-receipt "$HEALTH_RECEIPT" --target-dataset "$TARGET_DATASET")
printf 'Launch:'; printf ' %q' "${cmd[@]}"; printf '\n'
log=$(mktemp)
trap 'rm -f -- "$log"' EXIT
"${cmd[@]}" | tee "$log"
run_root=$(tail -n 1 "$log")

# The existing runner records group failures in summary.json even when the
# process itself exits zero. A successful process exit is not acceptance.
"$PYTHON" - "$WORK" "$run_root" "$TARGET_DATASET" "${groups[@]}" <<'PY'
import json
import os
import sys
from pathlib import Path

work, run, dataset, *groups = sys.argv[1:]
root = Path(run).resolve()
if root.parent != (Path(work) / "runs-N").resolve():
    raise SystemExit("Executor did not return a valid run directory")
summary = json.loads((root / "summary.json").read_text())
if os.environ.get("RUN_RECEIPT"):
    Path(os.environ["RUN_RECEIPT"]).write_text(str(root) + "\n")
failed = False
for name in groups:
    row = summary[name]
    correctness = (
        row["fixed_weight"] == "PASS"
        and row["status"] == "CORRECTNESS_PASS"
        and row["updates"] == 3
    )
    target = (
        row.get("target_load") == "PASS"
        and row.get("target_updates") == 3
        and row.get("target_dataset") == dataset
    )
    print(f"{name}: fixed/copy={'PASS' if correctness else 'FAIL'} "
          f"{dataset}={'PASS' if target else 'FAIL'}")
    failed |= not (correctness and target)
print(f"Evidence: {root}")
if failed:
    raise SystemExit("Selected groups did not satisfy all requested acceptance gates")
PY
