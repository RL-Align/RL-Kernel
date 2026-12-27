# AReaL orchestrator integration

Status: **in progress** — the adapter is being built in issue
[#872](https://github.com/RL-Align/RL-Kernel/issues/872) on the `areal-dev` branch.
Nothing here is a claim of supported AReaL numerics.

## What exists

| Piece | State |
| --- | --- |
| `rl_engine/integrations/orchestrators/areal/config.py` | Parses one mapping into a frozen `ArealConfig`; the mode and variant select the operator groups |
| `rl_engine/integrations/orchestrators/areal/install.py` | Installs the Megatron routes in one worker and publishes the three switches they depend on |
| `rl_engine/integrations/orchestrators/areal/backend.py` | Implements `AReaLNumericsBackend` for AReaL's `areal.megatron_numerics_backends` entry point (`rl_kernel`) |
| `rl_engine/integrations/orchestrators/areal/injection.py` | Pluggable attachment strategies (`cmd`, `env` / `sitecustomize`, `native`, `auto`) |
| `rl_engine/integrations/orchestrators/areal/worker_entry.py` | Drops into AReaL's `SchedulingSpec.cmd`: installs, then runs AReaL's RPC server |
| `rl_engine/integrations/orchestrators/areal/launch.py` | Rewrites a copy of the AReaL YAML via the chosen injection strategy, publishes rollout switches, and starts AReaL |
| `rl_engine/integrations/orchestrators/areal/mismatch.py` | Splits a training/rollout log-probability comparison into numerical drift and policy lag |

Pinned stock AReaL runs through `--injection cmd` or `--injection env` (the
`--injection auto` default resolves to `cmd` for `scheduler.type: local` and
`env` for SPMD launchers). AReaL builds that expose the upstream
`areal.megatron_numerics_backends` hook can use `--injection native`.

## Modes

| Mode | Operator groups | Arithmetic | Evidence |
| --- | --- | --- | --- |
| `off` | none installed | stock AReaL | none |
| `observe` | pass-through hooks only | stock AReaL | execution records, requires `--readback-dir` |
| `strict` | attention, FFN, and log-probability (`R/R`) | RL-Kernel operators, fail closed | execution records when `--readback-dir` is set |
| `relaxed` | the groups of `--preset` or `--groups` (G1–G5) | RL-Kernel operators in those groups, stock AReaL in the others | per-group execution records, requires `--readback-dir` |

`--mode strict --variant strict-no-attention` uses
`attention=P/P, ffn=R/R, logp=R/R`. The default strict variant selects all
three RL-Kernel routes. `--variant strict-groups` runs strict through the
operator groups G1–G5 instead of the three routes, which also aligns RoPE on CUDA.

### Relaxed

Relaxed switches the same operator groups on in training and rollout and leaves the
others native:

```bash
python -m rl_engine.integrations.orchestrators.areal.launch \
  --areal-config /abs/path/to/config.yaml \
  --script examples/math/gsm8k_rl.py \
  --mode relaxed --groups G1,G3 \
  --readback-dir /abs/path/to/run/readbacks
```

- Give exactly one of `--preset NAME` (a preset of `rl_engine/runtime/groups.py`) and
  `--groups`. A group list is recorded without a preset.
- It needs `--injection native`, which `auto` selects for relaxed, a Megatron actor and
  a rollout section.
- Each group brings its own engine requirements. G4 (LM head and selected
  log-probability) needs chunked logits, a BF16 LM head and the two vocabulary sizes.
  G2 to G5 turn Megatron's sequence parallelism off. G1 turns the fused RoPE off.
- With G1 native, `--native-rope-fusion` turns on Transformer Engine's fused RoPE, for
  comparisons with a fused native baseline.
- An unsupported call falls back to the native operator and records why. The launcher
  prints such deviations as warnings. The run fails when an enabled group was not
  installed or never ran, when a native group ran RL-Kernel, or when a worker enabled
  other groups than the launch.

## Run it

The wrapper never edits the AReaL checkout or your configuration file:

```bash
python -m rl_engine.integrations.orchestrators.areal.launch \
  --areal-config configs/integrations/orchestrators/areal/gsm8k-1gpu-native.yaml \
  --script examples/math/gsm8k_rl.py \
  --mode observe \
  --readback-dir /abs/path/to/run/readbacks \
  --work-dir /abs/path/to/run/generated
```

`--dry-run` writes the generated files and prints the planned command without
starting anything. With `--injection cmd`, the wrapper copies the YAML and
rewrites `actor.scheduling_spec[*].cmd` (and `ref` when it defines its own spec) to

```
<python> -m rl_engine.integrations.orchestrators.areal.worker_entry --rlk-config <json>
```

The wrapper writes that JSON beside the copy. Indirections such as
`ref.scheduling_spec: ${actor.scheduling_spec}` are left untouched because they
already resolve to the rewritten entries; rollout keeps its own command, which
AReaL builds from `vLLMConfig.build_cmd`.

Repeat `--areal-override KEY=VALUE` to pass Hydra overrides after the generated
`--config` argument. Quote a string containing spaces for Hydra as well as the
shell, for example `--areal-override 'actor.path="/stage/model path"'`. Strict
launch uses the overridden actor path when it reads the model vocabulary.

## Where this can be replaced

`--injection` selects how the wrapper attaches to AReaL.

| Strategy | What it does | When to use |
| --- | --- | --- |
| `auto` | picks `cmd` for `scheduler.type=local` and `env` for SPMD launchers | default on pinned stock AReaL |
| `cmd` | repoints training `SchedulingSpec.cmd` at `worker_entry` | single-controller (`scheduler.type: local`) runs on stock AReaL |
| `env` (alias `sitecustomize`) | writes `sitecustomize.py`, prepends it to training `PYTHONPATH`, sets `RLK_AREAL_CONFIG` and, in strict mode, `RL_KERNEL_AREAL_STRICT_AT_START=1`, and detaches any `rollout.scheduling_spec` alias to `actor.scheduling_spec` | SPMD runs (`areal.infra.launcher.local`, etc.) on stock AReaL |
| `native` | activates `AReaLNumericsBackend` via `actor.megatron.numerics_backend: rl_kernel` and `actor.megatron.numerics_options` (also materializes and configures an active Megatron reference), enforces `strict` chunked logits (`enable_chunked_logits: true`, positive `lm_head_loss_chunk_size`, default `1024`), merges rollout vars into `rollout.scheduling_spec[*].env_vars` (detaching `${actor.scheduling_spec}` / YAML anchors), and dispatches single-controller or SPMD without `worker_entry` or `sitecustomize.py` | AReaL builds carrying the `areal.megatron_numerics_backends` entry-point hook |

Strict native injection requires the actor to use a Megatron backend. When
`rollout.scheduling_spec` is omitted, native injection creates a spec with
AReaL's default command, `python -m areal.infra.rpc.rpc_server`, and the
rollout environment. Existing specs keep their commands and unrelated fields.

`injection.py` holds the `Injection` interface (`rewrite`,
`launch_command`). Every run records the chosen strategy in `--dry-run` output
and in the `rl_kernel_areal_injection` field of the JSON sidecar. An explicit
`--output` uses `<output-filename>.rlk-areal-config.json` beside the generated
YAML. The default work-directory sidecar is `rlk-areal-config.json`.

## Rollout side

The two halves of a run are configured differently, because AReaL configures them
differently:

| Side | Channel | Why |
| --- | --- | --- |
| Training workers (actor, ref) | `--rlk-config <json>` (`cmd`), `SchedulingSpec.env_vars` + `sitecustomize.py` (`env`), or `actor.megatron.numerics_*` (`native`) | AReaL builds worker environments from a whitelist, so launcher shell variables do not reach training workers |
| vLLM servers (rollout) | the launcher's environment and `rollout.scheduling_spec[*].env_vars` (`native`) | `launch.py` exports `RL_KERNEL_VLLM_INTEGRATION`, `RL_KERNEL_MODE`, `VIME_RL_KERNEL_STRICT`, case IDs, readback dir, and canonical layout vars; `native` also merges them into `rollout.scheduling_spec[*].env_vars` so SPMD/controller schedulers forward them cleanly |

With `--mode off`, the launcher prepares a baseline using stock numerics. It accepts
raw YAML, including `megatron.numerics_backend: rl_kernel`, and YAML generated by
`cmd`, `env`, or `native` injection. In the output copy it removes the RL-Kernel
numerics backend and `rl_kernel_*` numerics options, removes RL-Kernel environment
variables and the adapter's bootstrap path from worker specs and the child
environment, and restores the stock RPC server command from
`worker_entry --rlk-config` wrappers. Other scheduler and model settings are kept
for baseline comparisons.

## One reduction tree for both sides

A strict run compares the two engines' log-probabilities bit for bit, which means
something only if both reduce in the same order. Tensor parallelism decides that
order: TP4 sums four shards in a two-level tree, TP2 sums two in one. Every
strict site reads the same variable, `RL_KERNEL_STRICT_CANONICAL_TP`, and defaults
it to *its own* TP when it is unset -- so a run with training TP4 and rollout TP2
passes each side's local check and produces two different numbers with no error.

The launcher is the only place that sees both declared topologies, so it decides
once and publishes the result through both channels above:

```mermaid
flowchart TB
    Y["actor.backend: megatron:d1p1t4<br/>rollout.backend: vllm:d1p1t2"]
    Y --> G{"训练 TP = rollout TP ?"}
    G -->|"否，且没人显式声明"| X["启动前拒绝<br/>进程根本不起来"]
    G -->|"是"| C["canonical TP = 该值"]
    X -.->|"显式 --canonical-tp 4"| C
    C --> W["worker JSON<br/>export_runtime_environment()"]
    C --> R["launcher env<br/>export_rollout_environment()"]
    W --> K["RL_KERNEL_STRICT_CANONICAL_TP = 4"]
    R --> K
    K --> M["Megatron strict ffn / logp"]
    K --> V["vLLM strict ffn / o_proj / logp"]

    style G fill:#7C3AED,color:#FFFFFF,stroke:#5B21B6
    style X fill:#FEE2E2,stroke:#B91C1C
    style C fill:#EDE9FE,stroke:#7C3AED
    style K fill:#7C3AED,color:#FFFFFF,stroke:#B45309,stroke-width:3px
    style W fill:#D1FAE5,stroke:#047857
    style R fill:#D1FAE5,stroke:#047857
    style M fill:#FFFFFF,stroke:#B45309
    style V fill:#FFFFFF,stroke:#B45309
```

| Situation | What `launch.py` does |
| --- | --- |
| both sides declare the same TP | `canonical TP = that value`, on both channels |
| they differ and nothing was said explicitly | refuses, naming both TPs |
| they differ and `--canonical-tp N` is given | accepts, after checking N is a common multiple with power-of-two chunks |
| a side's `backend` cannot be read | refuses, naming the side and the reason |
| training CP differs from rollout CP | refuses: no strict site reads a canonical CP, and AReaL's inference grammar cannot declare one on the rollout side |

`--canonical-tp` is the only way to accept a heterogeneous layout today. The
kernels can express one; no run on this stack has qualified it, and issue #872
task 23 owns that qualification. A `RL_KERNEL_STRICT_CANONICAL_TP` already in the
shell counts as the same explicit statement, which is the hand-started-worker
path -- the wrapper republishes it on both channels so the two sides cannot end
up with different values, and clears it for runs that have no strict layout.

### Padded vocabulary layout

Strict mode requires both vocabulary sizes before the launcher writes its
configuration files, including for `--dry-run`. Use `--canonical-vocab-size`
or `RL_KERNEL_STRICT_CANONICAL_VOCAB_SIZE` to set the padded size. Any inherited
`RL_KERNEL_VLLM_PADDED_VOCAB_SIZE` must match that value. Use `--real-vocab-size`
or `RL_KERNEL_VLLM_REAL_VOCAB_SIZE` to set the real size. If neither is set and
`actor.path` is a local directory, the launcher reads `vocab_size` from its
`config.json`. CLI and environment values for the same setting must agree.
The canonical size must be even and divisible by canonical TP, with
`0 < real_vocab_size <= canonical_vocab_size`. Tied Qwen2 and Qwen3 rollout
also require `padded_vocab_size % 64 == 0` for vLLM's
`VocabParallelEmbedding`. The embedding's real and padded sizes must match
the configured sizes. The launcher exports both
`RL_KERNEL_VLLM_REAL_VOCAB_SIZE` and `RL_KERNEL_VLLM_PADDED_VOCAB_SIZE` on the
rollout channel (as well as `rl_kernel_real_vocab_size` /
`rl_kernel_canonical_vocab_size` in training config/options).

Expert parallelism is outside this gate and is not compared: a rollout side
cannot declare EP, so there is nothing to read on that side. Differing EP inside
a MoE model is issue #872 task 23's problem, not something this gate claims to
catch.

Both sides also record what they actually read: every readback carries a
`canonical_layout` field, so a finished run can be asked whether it kept the one
tree the launcher chose.

## Numerical versus policy lag

`mismatch.compare()` takes the training and rollout log-probabilities of the same
tokens and reports:

- the mismatch count and rate using FP32 bit patterns, so `+0.0` and `-0.0` differ;
- the same split for same-version tokens, and separately for tokens whose
  behaviour policy is older, so policy lag is never reported as numerical error;
- absolute log-probability error percentiles;
- the importance-ratio distribution and, with a clip value, how many tokens fall
  outside `[1/clip, clip]`.

Selected log-probabilities must be finite before and after FP32 conversion. For finite ratio
statistics, the FP64 log-ratio is bounded to `[-80, 80]` before exponentiation;
values outside that range therefore saturate in the reported distribution. Clip
counts use the unbounded FP64 log-ratio and are unaffected by this saturation.
Without version arrays, all selected tokens are assigned to the same-version
bucket by convention; this does not establish their actual policy versions.

`mismatch.write_comparison()` records the result as JSON under the run's readback
directory.

```python
from rl_engine.integrations.orchestrators.areal import mismatch

comparison, path = mismatch.compare_and_record(
    readback_dir,
    "pilot-a/strict/step-40",
    training_logprobs,
    rollout_logprobs,
    mask=selected_token_mask,
    policy_version=policy_versions,
    behaviour_version=behaviour_versions,
    clip=5.0,
)
print(mismatch.summarize(comparison))
```

## Two gates behind a "strict" claim

"Strict" needs two different checks, because they can be decided at different
times and by different people:

| Gate | When | Question | Where |
| --- | --- | --- | --- |
| Installation | worker start, right after install | is every selected route hooked in this process? | `install.assert_installation_ready` |
| Execution | after the run | did every required route execute on the intended backend, with the configured layout and zero fallbacks? | `verify.check_directory` |

The second gate cannot run at startup: at that moment no forward has happened, so
a "did it execute" check would fail on every honest run.

The execution gate also refuses a run whose two sides recorded different
reduction layouts. Every readback carries the `canonical_layout` its process
actually read, so a run that executed every route and still reduced over two
different trees (four shards on one side, two on the other) fails here instead of
being quoted as a strict result. The launcher refuses the *declared* version of
that pair before the run starts; this is the evidence half, and it is the only
half that can catch a worker started by hand.

`observe` and `strict` launches with `--readback-dir` require a fresh directory
with no existing JSON files. Use a separate directory for each run.
After a successful strict child exit, the launcher verifies every training and
rollout readback. Each must show execution of the variant's RL-Kernel routes
and record the canonical TP and padded vocabulary from the launch configuration.
A failed verdict returns a non-zero exit code. `--verify-output PATH` saves
the exact verdict JSON when the strict verification runs.

For a standalone check of the routes and layout declared by existing readbacks, run

```bash
python -m rl_engine.integrations.orchestrators.areal.verify \
  --readbacks /abs/path/to/run/readbacks
# strict-ready: 8 readback(s) in ...
# NOT strict-ready: ...
#   - megatron-training-4242.json (training): zero calls: ffn
```

`--expect-target` narrows which roles must be present (default: `training` and
`rollout`); `--allow-native` judges a native run, where a plan that selects no
RL-Kernel route is not a failure. A strict run without a readback directory is
reported as unverified rather than silently accepted.

## Why the configuration travels as a file

AReaL builds a training worker's environment from a fixed whitelist
(`areal.infra.utils.launcher.get_env_vars`), so a variable exported in the
launcher never reaches the worker. The `cmd` strategy forwards the configuration path on the worker command line.
The `env` strategy uses the scheduling spec and the `native` strategy uses
Megatron's `numerics_options`.

## Switches a strict worker needs

Three independent switches decide what "strict" means, and `install.py` sets all
three so they cannot disagree:

| Variable | Read by |
| --- | --- |
| `RL_KERNEL_{ATTENTION,FFN,LOGP}_CASE` | the plan, through `configure_integration_environment` |
| `RL_KERNEL_MODE` | `rl_engine.runtime.policy.strict_contract_enabled` |
| `VIME_RL_KERNEL_STRICT` | the selected-logprob provider, which never consults `RL_KERNEL_MODE` |

## Running the acceptance matrix

Task 4's acceptance line is comparative: strict must show zero same-version mismatches and the native arm must be unchanged, under both synchronous and asynchronous rollout. `acceptance` runs that as a matrix and records what each cell produced.

Pass the vocabulary sizes as flags for the strict arms. For omitted flags, the
launcher uses the same environment and local model configuration as a standalone
strict launch.

```bash
python -m rl_engine.integrations.orchestrators.areal.acceptance \
  --areal-config configs/integrations/orchestrators/areal/gsm8k-1gpu-native.yaml \
  --modes off,strict \
  --variant sync=cfg/sync.yaml \
  --variant async=cfg/async.yaml \
  --script examples/math/gsm8k_rl.py \
  --real-vocab-size 151643 \
  --canonical-vocab-size 151936 \
  --work-dir "$PWD/runs/acceptance"
```

Each cell gets its own directory. `acceptance.json` records each cell's exit
code, readback counts, routes, and the exact `verify` result when strict
verification runs. The command exits nonzero if any arm fails. Use
`--injection native`, `--canonical-tp`, and repeatable `--areal-override`
to forward launch settings. Built-in `--variant default` and
`--variant strict-no-attention` select route plans for strict arms.
Use `--variant NAME=CONFIG` for a separate schedule.

## Two-step GPU smoke

Use `gsm8k-2step-native-smoke.yaml` for the native single-controller smoke.
It runs Megatron and vLLM in separation mode on one visible GPU with disk
weight updates, eager vLLM, and evaluation and checkpoint schedules disabled.
The older `gsm8k-1gpu-native.yaml` is a launcher and injection example.

| Device | Two-step training arms | Forward probes |
| --- | --- | --- |
| Hopper SM 90 | `off`, `observe`, full `strict` | Optional standalone Qwen3 rollout |
| Blackwell SM 12.0, including RTX 5090 | `off`, `observe`, `strict-no-attention` | Full-strict standalone rollout and Megatron `compute_logp`. Optional standalone Qwen3 rollout |

On SM 12.0, upstream FlashAttention 4 asserts during deterministic attention
backward. The full-strict forward probe sets `RL_KERNEL_PRECOMPILE_FA4=0`
in its subprocess to skip the training backward warmup. Megatron
`compute_logp` scores the sampled rollout tokens with the matching policy
weights, and the probe exits before PPO update. Its `probe.json` records
the generated and unequal token counts, `logp_abs_diff_avg`,
`logp_abs_diff_max`, and `extreme_frac_tau2` (the fraction of generated tokens
with an absolute logprob difference greater than `ln(2)`). The standalone
rollout probe exercises prefill and decode and records four sampled token
logprobs.

Use the Python environment with the RL-Kernel extension and the native AReaL
numerics-hook build. Set `AREAL_DIR` to that AReaL checkout, `MODEL_PATH` to
the local Qwen2.5-0.5B-Instruct directory, and `DATASET_PATH` to the local
GSM8K source usable by AReaL for both train and test splits.

```bash
CUDA_VISIBLE_DEVICES=0 OUTPUT_DIR=/abs/path/to/new-smoke-run \
  python -m rl_engine.integrations.orchestrators.areal.gpu_smoke
```

`--dry-run --profile blackwell` prints the command plan on CPU. Add
`--include-qwen3-rollout-probe --qwen3-model-path /abs/path/to/Qwen3-8B` to
exercise that model too. The default canonical padded vocabulary is
`151936`; set `--padded-vocab` if the target model's Megatron layout differs.

The output contains each arm's `run.log`, a `gpu-smoke.json` with timing,
per-step logprob metrics, readback verdicts and probe results, plus raw readbacks.
Each training arm must complete every configured step and report the
`compute_logp/r3/rollout_train_logp_abs_diff/avg` metric and train-step timing
at each step. Absolute logprob difference averages must be at most 0.1. The
forward probe also requires same-policy prompt and response tokens, a maximum
absolute difference of at most 2.0, and an extreme fraction of at most 0.05.
Each instrumented arm requires the exact worker count from its topology and
positive real rollout calls for attention, FFN, and logprobs. Strict readbacks
must show zero fallbacks. A failed arm makes the runner exit nonzero.

### Zero-mismatch and stock-AReaL scope

`full-strict-forward` enforces exact FP32 bit equality on step 1 before any PPO
update or weight sync, including signed-zero differences (`-0.0` versus `+0.0`).
The 2-step strict training arms do not extend that gate to post-update steps:
AReaL's step logs expose aggregate scalar metrics such as
`compute_logp/r3/rollout_train_logp_abs_diff/avg` and
`ppo_actor/logp_abs_diff/avg`, not per-token raw logprobs or bitwise mismatch
counts. They therefore enforce only the aggregate average tolerance at each
step. `gpu-smoke.json` records this limitation in `scope_note` and does not
report a step-2 zero-mismatch result.

The `off` arm is also a self-run; its completion does not by itself prove
stock-AReaL parity. Pass `--stock-reference PATH` to compare the `off` arm with a
recorded stock AReaL run. `PATH` may be either a previous `gpu-smoke.json` (its
`arms.off.steps` are compared) or a baseline summary JSON with the same optional
`profile` and an explicit `steps` list:

```json
{
  "profile": "blackwell",
  "steps": [
    {
      "step": 1,
      "total_steps": 2,
      "metrics": {
        "compute_logp/r3/rollout_train_logp_abs_diff/avg": 0.0,
        "ppo_actor/logp_abs_diff/avg": 0.00125
      }
    }
  ]
}
```

Each reference step must carry
`compute_logp/r3/rollout_train_logp_abs_diff/avg`. Every logprob metric present
in the reference must match the `off` arm's parsed metric exactly, and the
reference step list, profile, and recorded `total_steps` must match. A mismatch
appends issues to the `off` arm and makes the runner exit nonzero; an unreadable
or malformed reference fails closed before any arm runs. Without
`--stock-reference`, `gpu-smoke.json` marks `stock_comparison` as
`"explicitly_out_of_scope_without_stock_ref"` (or `"not_run"` with `--dry-run`).
