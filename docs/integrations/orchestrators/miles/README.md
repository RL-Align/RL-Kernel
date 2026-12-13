# Miles orchestration

RL-Kernel installs into Miles' Megatron workers through Miles' own plugin hook,
`custom_megatron_init_path`. Miles loads the dotted path in every worker after Megatron
initialization and before model construction, and merges the `config` mapping into the
callback arguments after validating it against the fields the callback declares.

## Launcher configuration

```yaml
custom_megatron_init_path:
  path: rl_engine.integrations.orchestrators.miles.install.custom_megatron_init
  config:
    rl_kernel_miles_enabled: "1"
    rl_kernel_attention_case: P/P
    rl_kernel_ffn_case: P/P
    rl_kernel_logp_case: R/P
    rl_kernel_readback_dir: /path/to/readback
```

All five fields must be present. Miles rejects a mapping that omits one. For
the enable flag and case IDs, `null` resolves the corresponding `RL_KERNEL_*`
variable at install time.

The readback setting controls writes throughout the worker's lifetime.

| `rl_kernel_readback_dir` | Worker behavior |
| --- | --- |
| `null` | Use the current `RL_KERNEL_READBACK_DIR` for each readback. An unset or empty variable leaves readback inactive. |
| `""` | Disable readback for this integration, even if a directory is exported later. |
| A path | Keep writing to that directory after installation, including if the environment changes. |

The configuration mapping travels in Miles' orchestration arguments to its
training workers. Standalone rollout workers start separately. Pass the exported
`RL_KERNEL_ATTENTION_CASE`, `RL_KERNEL_FFN_CASE`, and `RL_KERNEL_LOGP_CASE` into those
workers' environment. For vLLM, also pass `RL_KERNEL_VLLM_INTEGRATION=1` to enable
the plugin.

## Auditing a run

Each worker atomically writes `<framework>-<target>-<pid>--<node-key>--<process-id>.json`
into its active readback directory. Each process reuses its file in that
directory. Use a fresh directory per run so the audit sees the current workers.
The auditor also accepts legacy `<framework>-<target>-<pid>.json` files and
reports an ambiguity if a legacy file shares a PID with a structured readback
for the audited target.

After the run:

```bash
python -m rl_engine.integrations.orchestrators.miles.readback /path/to/readback \
    --expect-workers <number of training workers>
```

The command exits 0 when the audited target has the expected number of distinct
worker identities, the workers agree on one plan, no fallbacks were recorded,
and every selected RL-Kernel route has an installed hook. Audit Megatron with
the default training target, or SGLang and vLLM with `--target rollout`.
Add `--require-execution` after the run to require a positive call count and
strict RL-Kernel backend evidence for every selected RL-Kernel route. Reported
actual backends must identify RL-Kernel routes and fallback flags must be false.
CUDA and HIP graph modes require CUDA and ROCm execution respectively. The
audit compares plans from workers that pass all per-worker checks. Add `--json`
for a machine-readable report.

The readback file is a per-process snapshot: `call_count` is written when a route first
executes and when its route or readback directory changes, plus once at process exit. A worker that
was killed before exiting therefore reports fewer calls than it performed; use the file to
establish which route ran, not how many times it ran in total.
