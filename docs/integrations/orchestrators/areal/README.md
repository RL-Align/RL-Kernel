# AReaL orchestrator integration

Status: **in progress** — the adapter is being built in issue
[#872](https://github.com/RL-Align/RL-Kernel/issues/872) on the `areal-dev` branch.
Nothing here is a claim of supported AReaL numerics.

## What exists

| Piece | State |
| --- | --- |
| `rl_engine/integrations/orchestrators/areal/config.py` | Parses one mapping into a frozen `ArealConfig`; the mode alone decides the operator groups |
| `rl_engine/integrations/orchestrators/areal/install.py` | Installs the Megatron routes in one worker and publishes the three switches they depend on |
| `rl_engine/integrations/orchestrators/areal/backend.py` | Implements `AReaLNumericsBackend` for AReaL's `areal.megatron_numerics_backends` entry point (`rl_kernel`) |
| `rl_engine/integrations/orchestrators/areal/injection.py` | Pluggable attachment strategies (`cmd`, `env`, `native`, `auto`) |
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

`relaxed` is rejected: selecting a subset of groups needs the per-group switches
of issue #872 task 2.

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

## Where this can be replaced

`--injection` selects how the wrapper attaches to AReaL.

| Strategy | What it does | When to use |
| --- | --- | --- |
| `auto` | picks `cmd` for `scheduler.type=local` and `env` for SPMD launchers | default on pinned stock AReaL |
| `cmd` | repoints training `SchedulingSpec.cmd` at `worker_entry` | single-controller (`scheduler.type: local`) runs on stock AReaL |
| `env` | writes `sitecustomize.py`, prepends it to training `PYTHONPATH`, sets `RLK_AREAL_CONFIG` and, in strict mode, `RL_KERNEL_AREAL_STRICT_AT_START=1`, and detaches any `rollout.scheduling_spec` alias to `actor.scheduling_spec` | SPMD runs (`areal.infra.launcher.local`, etc.) on stock AReaL |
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
`0 < real_vocab_size < canonical_vocab_size`, and exports both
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
rollout readback. Each must show execution of attention, FFN, and log-probability
and record the canonical TP and padded vocabulary from the launch configuration.
A failed verdict returns a non-zero exit code.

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

Each cell gets its own directory (one readback tree per arm, so one arm cannot mask another) and the run writes `acceptance.json` next to them: per cell the exit code, the readback count per target, and for every route its call count and backend id.

The script does not judge. `verify` owns the verdict -- per run, from the readbacks -- and comparing arms over time is the run-manifest work of issue #872 task 9. What the matrix gives you is the evidence those two need, produced the same way every time.


## Validation scope

The pipeline configuration in this directory runs on **one** GPU with
Qwen2.5-0.5B and does not exercise `strict`: without the compiled `_C` extension
the strict routes fail closed by design. Numerical acceptance for the issue is
Qwen3-8B on TP4, and it is reported where it was measured, not here.
