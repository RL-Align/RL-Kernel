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

## Prepare the environment

Use a Linux ROCm host, Docker, Python 3, Git and Bash >= 4. Reserve an exclusive
GPU pool and use the existing seven-layer workspace (checkpoint, tokenizer,
copy/DAPO requests, fixed suite and source/data checksums).
The launcher does not download models or build images implicitly.

From a separate checkout, pin the recipes executor:

```bash
git clone https://github.com/RL-Align/recipes.git /path/to/recipes
export RECIPES_DIR=/path/to/recipes
git -C "$RECIPES_DIR" checkout --detach 0ae7df3949eb490f94caf19afb4f534dc4428647
export WORK=/absolute/path/to/prepared-seven-layer-workspace
```

For a new workspace, follow the
[seven-layer preparation instructions](https://github.com/RL-Align/recipes/blob/0ae7df3949eb490f94caf19afb4f534dc4428647/models/deepseek-v4/rocm/seven-layer/README.md)
and the checkpoint/request preparation scripts in that checkout. Keep original
DAPO-Math-17k revision 65877096c24ffa7abc4e4fa5edb95cf3413a5674 and the
seven-layer source checkpoint revision 60d8d70770c6776ff598c94bb586a859a38244f1.

The pinned executor's historical source lock points to RL-Kernel 522962d7 and
verl c949a35c. For the current dsv4-rocm base, create a **local, committed
source-lock-only revision** before building a new runtime. For example, the
RL-Kernel and paired verl revisions resolved when this launcher was authored:

```bash
cd "$RECIPES_DIR"
git switch -c local/dsv4-n1-n5-runtime
python3 - <<'PY'
import json
from pathlib import Path

path = Path("models/deepseek-v4/rocm/seven-layer/sources.lock.json")
pins = json.loads(path.read_text())
pins["kernel"].update(
    commit="501241800bbd06280707f911ff9c15e58b66e98d",
    tree="b88274558cf72c4e1ba9ce6709e97eca0b02752f",
)
pins["verl"].update(
    commit="31290b9af3b1225e928fb9385a1014557fc7484e",
    tree="c7e20d68a3620bc0e56033c4df223fabd47bed3e",
)
path.write_text(json.dumps(pins, indent=2) + "\n")
PY
git add models/deepseek-v4/rocm/seven-layer/sources.lock.json
git commit -m "Pin DSV4 single-node runtime sources"
python3 scripts/seven_layer/build.py --work "$WORK"
```

The build must use a dependency image compatible with the actual GPU
architecture; the recorded historical dependency image is not automatically a
gfx950 runtime. Use the appropriate rebuilt extensions and verify their hashes
before qualification. The new source combination is not GPU validated by this
launcher PR. For historical reproduction only, use the original recipe lock
and explicitly set EXPECTED_RLK_SHA to its kernel commit (not a current-branch
result).

Set RUNTIME_LOCK to the exact path printed by build.py. For a prepared workspace,
retain the original asset locks and generate the revised N profiles only if
they are absent. Do not overwrite existing measured evidence.

```bash
python3 "$RECIPES_DIR/scripts/seven_layer/matrix.py" prepare --work "$WORK"
export RUNTIME_LOCK=/absolute/path/to/runtime-xxxxxxxxxxxx.lock.json
export RESOURCE_POLICY=/absolute/path/to/exclusive-policy.json
# Use a new file. No external GPU process is permitted:
# {"shared_contexts":[]}
python3 "$RECIPES_DIR/scripts/seven_layer/qualify.py" \
    --work "$WORK" --runtime-lock "$RUNTIME_LOCK" \
    --resource-policy "$RESOURCE_POLICY" --gpus 0 1 2 3 4 5 6 7
export HEALTH_RECEIPT=/absolute/path/to/qualification.json
```

Use the actual receipt path printed by qualify.py. Keep it with the runtime
lock. To run on a four-GPU pool, qualify those same four physical ordinals
instead; N4 and N5 cannot run on that pool.

## Launch from RL-Kernel

```bash
# From the RL-Kernel repository root (the PR branch):
SCRIPT=examples/operators/dsv4_4l/run_deepseek_v4_flash_rocm_n1_n5.sh
bash "$SCRIPT" --dry-run
bash "$SCRIPT"                      # all N1–N5, default DAPO target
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
