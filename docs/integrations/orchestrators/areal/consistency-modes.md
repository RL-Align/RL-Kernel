# Consistency modes and operator groups

This page defines the user-facing consistency modes for the AReaL integration
(roadmap task 1, RL-Align/RL-Kernel#872). The implementation is
`rl_engine/runtime/consistency.py`. Mode names and the configuration interface
may change after upstream review.

## Modes

| Mode | Operators | Purpose |
| --- | --- | --- |
| `off` | Native on both sides | Default behavior; control group |
| `observe` | Native on both sides; consistency diagnostics collected | Measure mismatch without changing training |
| `strict` | Every consistency group uses RL-Kernel on both sides | Numerical reference: same-version selected-token logp must have zero bit mismatches |
| `relaxed` | A subset of groups uses RL-Kernel; the rest stay native | Quality–performance trade-off |

## Strict and relaxed

Strict and relaxed use the same RL-Kernel operators and numerical contract. They
differ only in how many groups are enabled.

| | Strict | Relaxed |
| --- | --- | --- |
| Groups enabled | All groups | A preset and/or explicit overrides; at least one group stays native. Enabling all groups is strict |
| Inside an enabled group | RL-Kernel operators under the numerical contract | Same operators and contract as strict; no approximate variants or looser tolerances |
| Disabled groups | None | Native operators |
| Preset and overrides | Not accepted | Preset, overrides, or both |
| Unsupported configuration or path | Fail closed | The affected group falls back to native; the fallback is recorded |
| Acceptance | Zero same-version selected-token logp bit mismatches | Measured logp / importance-ratio deviation within the preset's predeclared bounds |
| Reporting | Bitwise consistency once verified by same-version token comparison | Enabled groups, fallbacks and measured deviation; never reported as bitwise-consistent |

A selection states what a run requires, not what it achieved. Strict sets
`requires_bitwise_consistency`; the configuration record always carries
`bitwise_verification: unverified`. The verified result belongs in the run
manifest, after same-version tokens have been compared.

In every mode, computation outside the RL-Kernel operator set that is already
bitwise-identical on both sides stays native, for example embedding lookup and
residual addition.

Training and rollout always switch a group together. Modes therefore only
produce the symmetric `R/R` and `P/P` cases of the integration plan. The
one-sided `R/P` and `P/R` cases remain available for ablation through
`RL_KERNEL_*_CASE`.

## Groups in the current runtime

The roadmap describes seven operator groups (G1–G7). The current Megatron and
vLLM runtimes switch three units, each installing several roadmap groups
together. Task 2 splits these units further; until then, a relaxed selection
works at unit granularity.

| Group | Integration plan module | Roadmap groups | Installed together |
| --- | --- | --- | --- |
| `attention` | `attention` | G1, G2, G3, G5 | Core attention, QKV/output projections, RoPE, output-projection fixed-order TP reduction |
| `ffn` | `ffn` | G2, G5 | Dense FFN projections with fixed-tree TP all-reduce |
| `logp` | `logp` | G4, G5 | LM head, selected-token logp and vocabulary reduction, deterministic TP output projection |

Notes:

- The Megatron runtime patches the Transformer Engine RMSNorm (G1) only when
  both `attention` and `ffn` use RL-Kernel.
- G6 (router / top-k) and G7 (expert GEMM / EP combine) are not covered yet;
  they belong to the MoE extension.
- No groups are coupled today. `COUPLED_GROUPS` lists groups that must switch
  together once units are split.

## Presets and overrides

- **Official 3-unit presets (`OFFICIAL_PRESETS`)** remain empty on the 3-unit
  `consistency.py` API. Per-group G1–G5 presets (`dense-no-g5` and provisional
  `relaxed-dense-v0` from roadmap task 14) live in `rl_engine/runtime/groups.py`
  (`GROUP_PRESETS` and `PROVISIONAL_GROUP_PRESETS`) and resolve natively via
  `GroupSwitchPlan.resolve("relaxed", preset=...)` and
  `IntegrationPlan.from_mode("relaxed", preset=...)`. Calling
  `resolve_consistency("relaxed", preset="relaxed-dense-v0")` on the 3-unit API
  fails closed with a `ValueError` instead of silently approximating G1–G5 onto
  `attention`/`ffn`/`logp`. See `relaxed-dense-v0.md` and
  `docs/integrations/per-group-switches.md`.
- **Error bounds.** A preset declares `error_bounds`: deviation metric name to a
  finite, non-negative limit, for example
  `{"logp_abs_p99": 1e-3, "importance_ratio_abs_p99": 2e-3}`. A validated preset
  must declare them, because relaxed runs are accepted against these bounds.
  The final metric names and limits are fixed together with the formal ablation
  rerun in task 14; provisional presets leave `error_bounds` empty and
  `validated=False` rather than fabricating bounds. The selection carries the
  bounds of its preset; a selection without a preset has none.
- **Overrides** set individual groups to `rl_kernel` or `native`, on top of a
  preset or on their own. Any override marks the selection unvalidated.
- A relaxed selection must enable at least one group and keep at least one group
  native. Otherwise use `strict`, `off` or `observe`.
- A relaxed selection needs a preset or overrides. It can only be validated with
  a preset that declares error bounds and no overrides.

## Relation to `RL_KERNEL_MODE`

Each consistency mode exports the `RL_KERNEL_MODE` value of the same name.
`rl_engine/runtime/policy.py` adds `relaxed` and `observe` next to the existing
`off`, `audit`, `auto` and `strict`, whose behavior is unchanged.

| `RL_KERNEL_MODE` | Strict contract in enabled groups | `fail_on_fallback` | `report_only` |
| --- | --- | --- | --- |
| `off` | No | No | No |
| `observe` | No | No | Yes |
| `strict` | Yes | Yes | No |
| `relaxed` | Yes | No | No |

The strict contract column is what `strict_contract_enabled()` returns. Because
the values match, workers that read `rl_kernel_mode_policy()` get the same
fallback policy as the selection.

Each field of the selection is exported exactly once:

| Field | Exported in |
| --- | --- |
| Mode | `RL_KERNEL_MODE` |
| Groups | `RL_KERNEL_ATTENTION_CASE`, `RL_KERNEL_FFN_CASE`, `RL_KERNEL_LOGP_CASE` (`R/R` or `P/P`) |
| Preset, overrides, validated, error bounds | `RL_KERNEL_CONSISTENCY` (JSON) |

The runtimes keep reading the existing case variables; `RL_KERNEL_CONSISTENCY`
only adds what they cannot express. Workers rebuild the selection from all
three with `consistency_selection_from_environment()`.

`observe` differs from the existing `audit` value: `audit` runs RL-Kernel
operators and reports without failing, while `observe` keeps native numerics.

## Usage

```python
from rl_engine.runtime.consistency import (
    configure_consistency_environment,
    resolve_consistency,
)

# Launcher
selection = resolve_consistency("relaxed", overrides={"logp": "rl_kernel"})
configure_consistency_environment(selection, readback_dir="/path/to/readback")
selection.to_dict()  # configuration record for the run manifest

# Worker process
from rl_engine.runtime.consistency import consistency_selection_from_environment

worker = consistency_selection_from_environment()  # None if nothing was exported
worker.fail_on_fallback  # False for relaxed
worker.diagnostics       # True for observe, False for off
```

The worker call raises a `RuntimeError` if the exported state is incomplete or
inconsistent, for example:

- `RL_KERNEL_CONSISTENCY` is not a well-formed JSON object;
- one of the three case variables is missing. The plan would otherwise default
  it to `P/P` and silently disable a group;
- `RL_KERNEL_MODE` is not a consistency mode (`audit`, `auto`);
- a module uses a one-sided case (`R/P`, `P/R`);
- strict meets a `P/P` case, or an override disagrees with the case plan.

Without `RL_KERNEL_CONSISTENCY`, existing callers keep the plan's defaults.

## Scope

This defines the modes and exports the fallback policy (`fail_on_fallback`).
Actually falling back to native when a relaxed group hits an unsupported path is
left to the AReaL adapter (roadmap task 4). Until then, the shared execution path
still raises on unsupported operators in relaxed mode.

`ConsistencySelection` validates itself on construction, so a selection built
directly, without `resolve_consistency`, cannot describe an inconsistent state
(for example strict with a native group).

`resolve_consistency` raises `ValueError` for invalid choices: an unknown mode,
group, value or preset; a preset or override outside relaxed mode; a relaxed
selection that enables every group or none; or coupled groups switched apart.
