# DeepSeek-V4-Flash ROCm — single-node N1–N5 launcher

This is the seven-original-layer reference matrix (not the four-node full-model
roadmap). The shell entry point follows the parameterized style of the
[upstream verl ROCm GRPO script](https://github.com/verl-project/verl/blob/main/examples/grpo_trainer/run_deepseek_v4_flash_megatron_rocm.sh).
It delegates GPU execution to the existing strict
[seven-layer phased executor](https://github.com/RL-Align/recipes/tree/0ae7df3949eb490f94caf19afb4f534dc4428647/scripts/seven_layer)
rather than starting resident upstream Ray workers. The executor and native
verifier are not duplicated here.

| Group | Actor TP/PP/EP | Dense DP / Expert DP | Actor GPUs | Rollout TP/PP/EP | Rollout GPUs | Peak GPUs |
|---|---|---|---:|---|---:|---:|
| N1 | 1/2/1 | 1/1 | 2 | 1/1/1 | 1 | 2 |
| N2 | 1/2/1 | 1/1 | 2 | 2/1/1 | 2 | 2 |
| N3 | 1/2/1 | 1/1 | 2 | 4/1/1 | 4 | 4 |
| N4 | 1/2/1 | 1/1 | 2 | 8/1/1 | 8 | 8 |
| N5 | 1/2/4 | 4/1 | 8 | 8/1/1 | 8 | 8 |

All use ETP1, CP1, one rollout instance, PP2 actor split 4/3, original layers
0–6, and serial phase reuse. N5 Dense DP4 is required by its existing EP4
topology, not a no-DP example. A later multi-node TP×PP implementation must
have its own launcher and GPU acceptance.

## AMD quick start

Run on the **Linux host**, not inside a second container. Requirements: an allocated
8-GPU ROCm node (gfx942 MI300X/MI308X or gfx950 MI350X/MI355X), working Docker
access, ROCm device nodes and `rocm-smi`, Git, Bash >=4, Python >=3.11 with
`venv`, disk for model/runtime/three-update checkpoints and reports, and network
access to GitHub, the pinned Docker Hub image and Python package index. Reserve
the selected devices for this experiment; the launcher never stops other jobs.

Checkout the PR branch for review (use the merged dsv4-rocm branch afterwards):

```bash
git clone --branch vensen/dsv4-rocm-single-node-n1-n5-launcher \
    https://github.com/RL-Align/RL-Kernel.git
cd RL-Kernel

export MODEL_PATH=/models/DeepSeek-V4-Flash-7L
export DATA_PATH=/data/dapo-math-17k.parquet
export WORK=/mnt/data/dsv4-rocm-n1-n5
bash examples/operators/dsv4_4l/run_deepseek_v4_flash_rocm_n1_n5.sh
```

MODEL_PATH must point to the **original seven-layer extracted checkpoint** with
`model.safetensors`, `config.json`, `original-config.json`, both tokenizer JSON
files and `checkpoint.lock.json`. DATA_PATH can be the original DAPO parquet or
its containing directory. The source bytes are verified against the existing
seven-layer experiment's hashes. Inputs are staged with hard links (or copied
across filesystems) into WORK, never overwritten. A full model path without the
seven-layer extraction is not accepted.

If the assets are not yet available, use these explicit download options instead
of MODEL_PATH/DATA_PATH:

```bash
export MODEL_CACHE=/models/original-dsv4-shards
export DOWNLOAD_DAPO=1
export WORK=/mnt/data/dsv4-rocm-n1-n5
bash examples/operators/dsv4_4l/run_deepseek_v4_flash_rocm_n1_n5.sh
```

MODEL_CACHE is the directory of original cached HF shards (missing shards are
downloaded and checked). Allow the extraction script's disk headroom; original
shards can be much larger than the 27 GB reduced checkpoint. DOWNLOAD_DAPO=1
fetches the pinned original dataset. Neither flag changes the model or reward.
A partial failed extraction/download is retained; inspect it before retrying
with a clean asset directory, rather than deleting data blindly.

The default launcher automatically:

1. Fetches the immutable recipes executor at
   `0ae7df3949eb490f94caf19afb4f534dc4428647` and makes a local source-lock-only
   commit for RL-Kernel `501241800bbd06280707f911ff9c15e58b66e98d` and verl
   `31290b9af3b1225e928fb9385a1014557fc7484e`.
2. Resolves the actual selected GPU architecture through PCI/DRM/KFD, pulls
   the pinned dependency image, builds the source-locked runtime, and for gfx950
   invokes the existing architecture-specific vLLM/TE rebuild script. Records
   the immutable Docker image ID. This path is implemented but not yet tested
   on AMD hardware with these new source pins.
3. Verifies the original model, tokenizer and DAPO bytes, builds the functional
   copy parquet from the committed six-row manifest, prepares tokenized requests
   in the same runtime, and creates/validates all five topology profiles.
4. Runs single-card HIP/RCCL GPU qualification using the runtime and an exclusive
   resource policy. If another process is using the pool, it refuses or waits
   at the existing safe phase gate; it does not reset devices or stop other jobs.
5. Executes the strict native fixed/copy/target phases, checks independent
   verification and produces matrix CSV/JSON/MD, plots and offline W&B ZIP.
   Completed but failing groups are reported as failures, not converted to PASS.

An existing WORK is reusable only when its pins, assets, requests, image ID and
architecture remain compatible. Requalification runs every time. A new run
gets a new run directory and distinct W&B IDs. Do not run concurrent jobs over
the same physical pool. The launcher locks its workspace; it is not a cluster
scheduler or reservation service.

### W&B

Offline reports are produced by default without a W&B key. Install of report
dependencies is isolated in WORK/report-venv. The training runtime is not
modified. To upload the report directly to your authorized W&B project:

```bash
export WANDB_MODE=online
export WANDB_ENTITY=RL-Kernel
export WANDB_PROJECT=dsv4-rocm-single-node
export WANDB_BASE_URL=https://api.wandb.ai
# Supply WANDB_API_KEY securely in the environment (do not put it in scripts).
bash examples/operators/dsv4_4l/run_deepseek_v4_flash_rocm_n1_n5.sh
```

Use https://api.forge.coreweave.com as WANDB_BASE_URL for a CoreWeave W&B project.
The key is only passed to explicit online sync, not Docker builds, model workers
or the report package. Each run has unique IDs so rerunning a group cannot
overwrite the previous run's W&B records. Online sync returns actual run links
in `wandb-links.json` after successful sync. If the network/auth fails, retain
the already-generated offline ZIP and sync using its SYNC.md instructions.

Report artifacts live in WORK/results-N/<run-id>/, raw GPU evidence in
WORK/runs-N/<run-id>/, and driver/report status in WORK/launches/<launch-id>/.
The archive includes matrix, plots, step metrics and verifier receipts, not
all raw checkpoint tensors. Preserve the raw run directory for full replay.
If a fatal launch error prevents a valid run summary, the driver log and
partial raw artifacts are retained; no complete report or PASS is claimed.

### Existing prepared-runtime mode

Advanced users can bypass the automatic preparation with RLK_PREPARED=1 and
supply RECIPES_DIR, WORK, RUNTIME_LOCK, HEALTH_RECEIPT, RESOURCE_POLICY and
EXPECTED_RLK_SHA (default 501241800b). This runs the original strict executor
wrapper without automatic report packaging. For historical reproduction only,
explicitly use its recorded source lock and image, not the new pins.

## Launch from RL-Kernel

```bash
# From the RL-Kernel repository root (the PR branch):
SCRIPT=examples/operators/dsv4_4l/run_deepseek_v4_flash_rocm_n1_n5.sh
bash "$SCRIPT" --dry-run
bash "$SCRIPT"                      # all N1–N5, default DAPO target
GROUPS_TO_RUN="N5" bash "$SCRIPT"    # equivalent to a positional N5
GPUS="0 1 2 3" bash "$SCRIPT" N1 N2 N3
bash "$SCRIPT" N4 N5                # use the full qualified 8-GPU pool
```

The default DAPO target is 8 prompts × 16 samples, prompt/response limits
1024/7168, three effective updates plus a post-v3 audit. The copy workload is a
separate small correctness trajectory, not this target workload.
LCC is not run by default; only select TARGET_DATASET=lcc for a separately
authorized run with the matching locked requests.

The native executor writes its unique runs-N directory with raw comparison,
actual rank/PCI ownership, model/optimizer recovery, weight synchronization
and independent verifier outputs. The wrapper fails if any selected group
lacks fixed-weight PASS, three verified copy updates or three verified target
updates. A zero driver exit is insufficient. Inspect the separate target
failure even if copy passes.

Historical seven-layer DAPO math runs yielded zero advantages and zero
effective math updates despite bitwise parity. A new DAPO failure on the same
guard is not automatically a numerical consistency failure. Do not alter
rewards, duplicate rollout logprobs, lower target load, or relabel copy or LCC
as math GRPO to manufacture acceptance. See
[recipes #4](https://github.com/RL-Align/recipes/pull/4) and
[RL-Kernel #873](https://github.com/RL-Align/RL-Kernel/pull/873).
This launcher does not establish new GPU results.
