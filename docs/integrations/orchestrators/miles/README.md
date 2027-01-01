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

## Linear logprob strictness

The common provider, the Vime provider, and Megatron's `MegatronLogpOperator` resolve
linear-logprob strictness through one shared committed-environment resolver
(`rl_engine.integrations.common.linear_logp_provider.linear_logp_strict_enabled`). The
resolver reads `RL_KERNEL_MODE`, `RL_KERNEL_LINEAR_LOGP_STRICT`, and the legacy
`VIME_RL_KERNEL_STRICT` alias together with the active route in one committed read, so
every entry point and every worker sees the same decision:

1. `RL_KERNEL_MODE`: `strict` and `audit` enforce strictness, `off` disables it, `auto`
   delegates to the strict flags below, and any other value raises. Strictness still
   requires the RL-Kernel logp route (`R/P` or `R/R`); the provider refuses a
   production Megatron logp route regardless.
2. With `RL_KERNEL_MODE` unset or `auto`, a non-empty `RL_KERNEL_LINEAR_LOGP_STRICT`
   decides: `1`, `true`, `yes`, `on` enable strictness and any other spelling disables
   it, matching the flag convention of `rl_engine.runtime.policy`.
3. Only when `RL_KERNEL_LINEAR_LOGP_STRICT` is unset or empty does the deprecated
   `VIME_RL_KERNEL_STRICT` alias apply, with the same truthy spellings.

Strict entropy never recomputes logits with an untracked eager LM-head GEMM: in strict
mode a request without reusable `local_logits` or supplied `request.logits` fails closed
with `RuntimeError`. Outside strict mode, `TP > 1` entropy-gradient requests without
materialized logits raise `LinearLogpProviderUnavailable` so the caller's native provider
takes over; TP-safe eager entropy fallbacks are labeled honestly in provenance with
`entropy_logits_source: eager_f.linear` and `strict_entropy_logits: false`. Vime runs
must also pass `--linear-logp-provider-mode strict` end-to-end so Vime's outer `auto`
wrapper cannot swallow strict provider exceptions. Metric-only tiled entropy
(`_metric_entropy_from_strict_lse`) partitions across TP ranks and vocab tiles
(`tile_width=None`), so its least-significant bits can vary across TP layouts with
zero effect on gradients.

## Selected-logprob provider routes

The WS2 selected-logprob provider lives in
`rl_engine.integrations.common.selected_logp_provider` (`provider`,
`ProviderResult`, `SelectedLogprobProviderUnavailable`). Routes differ only in
their caller-owned provenance role under `provenance["execution"]["role"]`:

| Route | Provenance role |
| --- | --- |
| `rl_engine.integrations.common.selected_logp_provider.provider` | `common_selected_logp` by default; callers may pass `execution_role=` |
| `rl_engine.integrations.orchestrators.vime.providers.logp.provider` (Vime shim) | `vime_training_selected_logprob` |
| `rl_engine.integrations.vime.logp.provider` (legacy alias) | `vime_training_selected_logprob` |

The Vime shim re-exports the common provider types without subclassing them and
delegates to the common provider with its Vime provenance role. Vime's
`providers/attention.py` remains ROCm-only and is not moved into the common
layer yet. `canonical_cp.install()` is now parameterized with Vime isolated in
`orchestrators/vime/canonical_cp.py`, and Miles fails closed on
`RL_KERNEL_CANONICAL_CP_GRAD=1` until Task 45 PR-C qualifies hybrid/Miles targets.
