#!/bin/bash
#SBATCH --job-name=exp
#SBATCH --nodes=4
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:8
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --time=10:00:00
# RFC #924 row 03: the native Miles Kimi-K3.1 W4A16 LoRA recipe (32xH200 layout) on 4 x 8 GPUs,
# inside the recipe image, against a Ray cluster this job starts (MILES_SCRIPT_EXTERNAL_RAY=1).
#
#   IMG=<image .sqsh> SNAP=<RL-Kernel checkout> RUN=<new run dir> CKPT=<Kimi-K3.1-Pro dir> \
#   DATA=<dir with dapo-math-17k/> SAVE=<adapter save dir> [CKPT_REPORT=<#953 full report>] \
#   [GPU_SKU=B200] [IFACE=<NIC>] [STEPS=2] [SEED=42] [PIN=image] sbatch --partition=<p> \
#   --output=<log> scripts/kimi_k31_native_baseline.sbatch
#
# Node 0 runs the Ray head, the identity probe, the launcher (tools.validation.kimi_k31_native_baseline),
# the post-update probe sidecar and the evidence gates; nodes 1-3 run Ray workers. Collect with
# tools.validation.kimi_k31_native_collect afterwards (outside the job).
set -euo pipefail
: "${IMG:?}" "${SNAP:?}" "${RUN:?}" "${CKPT:?}" "${DATA:?}" "${SAVE:?}"
export GPU_SKU=${GPU_SKU:-B200} STEPS=${STEPS:-2} SEED=${SEED:-42} PIN=${PIN:-image} IFACE=${IFACE:-}
export CKPT_REPORT=${CKPT_REPORT:-} RUN_ID=${RUN_ID:-native-$SLURM_JOB_ID}
HEAD=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -1)
export HEAD_IP=$(getent ahostsv4 "$HEAD" | awk 'NR==1{print $1}')
mkdir -p "$RUN/nodes" "$SAVE"
[ -e "$RUN/plan.json" ] && { echo "$RUN already holds a run"; exit 2; }
MOUNTS=$(printf '%s:%s,' "$SNAP" "$SNAP" "$RUN" "$RUN" "$CKPT" "$CKPT" "$DATA" "$DATA" "$SAVE" "$SAVE")
[ -n "$CKPT_REPORT" ] && MOUNTS+="$(dirname "$CKPT_REPORT"):$(dirname "$CKPT_REPORT"),"

srun --kill-on-bad-exit=0 --container-image="$IMG" --container-remap-root --no-container-mount-home \
  --container-writable --container-mounts="${MOUNTS%,}" --container-workdir=/root bash -c '
set -uo pipefail
NODE=$SLURM_NODEID
LOG=$RUN/nodes/node$NODE.log
exec > >(tee -a "$LOG") 2>&1
unset WANDB_API_KEY HF_TOKEN
# short node-local scratch: SGLang ZMQ socket paths are length-limited; per-node JIT caches
export TMPDIR=/tmp/k31n_$NODE; mkdir -p $TMPDIR
export TRITON_CACHE_DIR=$TMPDIR/triton TORCHINDUCTOR_CACHE_DIR=$TMPDIR/inductor
[ -n "$IFACE" ] && export NCCL_SOCKET_IFNAME=$IFACE GLOO_SOCKET_IFNAME=$IFACE
nvidia-smi --query-gpu=name --format=csv,noheader > $RUN/nodes/gpus-node$NODE.txt
MY_IP=$(hostname -I | awk "{print \$1}")
# Import the checkpoint remote code (config, tokenizer, processor) once per node before any rank
# starts: the 8 SGLang ranks of a node otherwise write the transformers_modules cache at the same
# time and some read a half-written module (no attribute KimiK3VisionProcessor).
python3 -c "import sys; from transformers import AutoConfig, AutoProcessor, AutoTokenizer as T; p = sys.argv[1]; AutoConfig.from_pretrained(p, trust_remote_code=True); T.from_pretrained(p, trust_remote_code=True); AutoProcessor.from_pretrained(p, trust_remote_code=True); print(\"remote code cached\")" "$CKPT" || exit 4
if [ "$NODE" != 0 ]; then
  until ray start --address=$HEAD_IP:6379 --node-ip-address=$MY_IP --num-gpus 8 --disable-usage-stats; do sleep 10; done
  # stay up until the head writes done
  until [ -e $RUN/nodes/done ]; do sleep 30; done
  ray stop --force; exit 0
fi

cd "$SNAP"
export PYTHONPATH=$SNAP MASTER_ADDR=$HEAD_IP
python3 - <<"EOF" > $RUN/identity.json
import importlib.metadata as md, json, subprocess, torch, triton
def git(p):
    r = lambda *a: subprocess.run(["git", "-C", p, *a], capture_output=True, text=True).stdout.strip()
    return {"commit": r("rev-parse", "HEAD"), "dirty": bool(r("status", "--porcelain", "--untracked-files=no"))}
print(json.dumps({"miles": git("/root/miles"), "sglang": git("/sgl-workspace/sglang"),
  "megatron": git("/root/Megatron-LM"), "torch": torch.__version__, "cuda": torch.version.cuda,
  "triton": triton.__version__, "sglang_version": md.version("sglang"),
  "gpu": torch.cuda.get_device_name(0)}, indent=2))
EOF
MEGATRON_REV=$(python3 -c "import json;print(json.load(open(\"$RUN/identity.json\"))[\"megatron\"][\"commit\"])")
ray start --head --node-ip-address=$HEAD_IP --num-gpus 8 --disable-usage-stats
for i in $(seq 1 90); do
  n=$(python3 -c "import ray;ray.init(address=\"auto\",logging_level=40);print(sum(1 for x in ray.nodes() if x[\"Alive\"]))" 2>/dev/null || echo 0)
  [ "$n" = 4 ] && break; sleep 10
done
cat $RUN/nodes/gpus-node*.txt > $RUN/gpu.txt
python3 -m tools.validation.kimi_k31_native_probe make-tokens --tokenizer $CKPT \
  --data $DATA/dapo-math-17k/dapo-math-17k.jsonl --out $RUN/probe_tokens.json
python3 -m tools.validation.kimi_k31_native_probe watch --tokens $RUN/probe_tokens.json \
  --log $RUN/native.log --out $RUN/probe.jsonl --until $RUN/exit.json > $RUN/nodes/probe.log 2>&1 &
PROBE_PID=$!
EXTRA_ENV=""; [ -n "$IFACE" ] && EXTRA_ENV="NCCL_SOCKET_IFNAME=$IFACE GLOO_SOCKET_IFNAME=$IFACE"
python3 -m tools.validation.kimi_k31_native_baseline --execute --confirm-cluster \
  --pin $PIN --gpu-sku $GPU_SKU --gpu-names $RUN/gpu.txt ${CKPT_REPORT:+--checkpoint-report $CKPT_REPORT} \
  --miles-dir /root/miles --megatron-dir /root/Megatron-LM --sglang-dir /sgl-workspace/sglang/python \
  --megatron-revision $MEGATRON_REV --checkpoint $CKPT --data-dir $DATA --save-dir $SAVE \
  --output $RUN --run-id $RUN_ID --steps $STEPS --seed $SEED --extra-env-vars "$EXTRA_ENV"
rc=$?
[ -e $RUN/exit.json ] || echo "{\"returncode\": $rc, \"acceptance\": \"launcher failed before the run\"}" > $RUN/exit.json
# only the probe: a bare wait would also wait for the tee of the node log, which never ends
wait $PROBE_PID
python3 -m tools.validation.kimi_k31_native_evidence --run $RUN --save $SAVE/$RUN_ID
echo "launcher rc=$rc evidence rc=$?"
ray stop --force; touch $RUN/nodes/done
'
