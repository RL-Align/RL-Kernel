# AReaL orchestrator integration

Status: **in progress** — the adapter is being built in issue
[#872](https://github.com/RL-Align/RL-Kernel/issues/872) on the `areal-dev` branch.
Nothing here is a claim of supported AReaL numerics.

## What exists

| Piece | State |
| --- | --- |
| `rl_engine/integrations/orchestrators/areal/config.py` | Parses one mapping into a frozen `ArealConfig`; the mode alone decides the operator groups |
| `rl_engine/integrations/orchestrators/areal/install.py` | Installs the Megatron routes in one worker and publishes the three switches they depend on |
| `rl_engine/integrations/orchestrators/areal/worker_entry.py` | Drops into AReaL's `SchedulingSpec.cmd`: installs, then runs AReaL's RPC server |
| `rl_engine/integrations/orchestrators/areal/launch.py` | Copies an AReaL YAML with the training command repointed, then starts AReaL's launcher |

Not yet present: rollout-side propagation and mismatch statistics (next
increment), and the AReaL-side hooks of tasks 3/5/6/7 in the issue.

## Modes

| Mode | Operator groups | Arithmetic | Evidence |
| --- | --- | --- | --- |
| `off` | none installed | stock AReaL | none |
| `observe` | pass-through hooks only | stock AReaL | execution records, requires `--readback-dir` |
| `strict` | every group the model defines (`R/R`) | RL-Kernel operators, fail closed | execution records (optional directory) |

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
starting anything. The wrapper copies the YAML, rewrites
`actor.scheduling_spec[*].cmd` (and `ref` when it defines its own spec) to

```
<python> -m rl_engine.integrations.orchestrators.areal.worker_entry --rlk-config <json>
```

and writes that JSON beside the copy. Indirections such as
`ref.scheduling_spec: ${actor.scheduling_spec}` are left untouched because they
already resolve to the rewritten entries; rollout keeps its own command, which
AReaL builds from `vLLMConfig.build_cmd`.

## Where this can be replaced

The attachment to AReaL is a strategy, not a fixed behaviour, because the issue
asks for a launch wrapper first and for AReaL's own hooks later:

| Strategy | What it does | State |
| --- | --- | --- |
| `cmd` | repoints the training role's `SchedulingSpec.cmd` at `worker_entry` | implemented, default |
| `native` | writes AReaL's numerics-backend field and lets AReaL call the hook | reserved (issue #872 task 5) |
| `auto` | resolves to what the pinned AReaL can actually do | resolves to `cmd` today |

`injection.py` holds the interface: a strategy rewrites a configuration document and
says whether a worker entry is needed. Replacing the wrapper means adding one class
and changing the default, not editing the launcher. Every run records the strategy it
used in `--dry-run` output and in `rlk-areal-config.json`
(`rl_kernel_areal_injection`), so runs produced by different mechanisms never mix.

## Why the configuration travels as a file

AReaL builds a training worker's environment from a fixed whitelist
(`areal.infra.utils.launcher.get_env_vars`), so a variable exported in the
launcher never reaches the worker. The configuration therefore travels as a path
in the command line, which AReaL already forwards verbatim.

## Switches a strict worker needs

Three independent switches decide what "strict" means, and `install.py` sets all
three so they cannot disagree:

| Variable | Read by |
| --- | --- |
| `RL_KERNEL_{ATTENTION,FFN,LOGP}_CASE` | the plan, through `configure_integration_environment` |
| `RL_KERNEL_MODE` | `rl_engine.runtime.policy.strict_contract_enabled` |
| `VIME_RL_KERNEL_STRICT` | the selected-logprob provider, which never consults `RL_KERNEL_MODE` |

## Validation scope

The pipeline configuration in this directory runs on **one** GPU with
Qwen2.5-0.5B and does not exercise `strict`: without the compiled `_C` extension
the strict routes fail closed by design. Numerical acceptance for the issue is
Qwen3-8B on TP4, and it is reported where it was measured, not here.
