# Provisional preset `relaxed-dense-v0` (Task 14)

Status: **provisional / unvalidated** (`validated=False`, `error_bounds={}`,
`bitwise_claim=False`) — roadmap Task 14 of
[RL-Align/RL-Kernel#872](https://github.com/RL-Align/RL-Kernel/issues/872).

`relaxed-dense-v0` is registered in `rl_engine/runtime/groups.py`
(`GROUP_PRESETS` and `PROVISIONAL_GROUP_PRESETS`), reused as the single source
of truth by `rl_engine/validation/ablation/selection.py` (`GROUP_PRESETS`).
With per-group G1–G5 switches from PR #909 merged into `areal-dev`,
`IntegrationPlan.from_mode("relaxed", preset="relaxed-dense-v0")` and
`GroupSwitchPlan.resolve("relaxed", preset="relaxed-dense-v0")` resolve and
route `G1/G3/G4` through RL-Kernel. The preset remains **provisional**: it is **not**
marked `validated=True`, has **no** finalized `error_bounds`, is **never**
reported as bitwise-consistent, and is **not** placed in 3-unit
`OFFICIAL_PRESETS`.

## Candidate selection (`no-G5-no-G2`)

The [Task 12 Pareto table](https://github.com/RL-Align/RL-Kernel/issues/872#issuecomment-8070163297)
identifies `no-G5-no-G2` as the only Pareto-optimal row with zero observed mismatches.

| Field | Value |
| --- | --- |
| Preset name | `relaxed-dense-v0` |
| Provisional version | `0.1.0-provisional` |
| Model family | `dense` (candidate measured on Qwen3-8B Dense) |
| Consistency mode | `relaxed` |
| Enabled RL-Kernel groups | `G1`, `G3`, `G4` (RMSNorm/RoPE, core attention, LM head + selected-token logp) |
| Native groups | `G2`, `G5` (linear projections / dense FFN GEMMs, TP/CP collectives) |
| Coupling invariant (`G5 => G2`) | Satisfied (`G5` stays native) |
| Validated | `False` (`RL_KERNEL_GROUPS_VALIDATED=false`) |
| `error_bounds` | `{}` (TBD; not fabricated) |
| `requires_bitwise_consistency` | `False` |
| `bitwise_claim` / `bitwise_consistent_eligible` | `False` (relaxed mode is never reported as bitwise-consistent) |

### Task 12 fixed-input measurements

All ten Qwen3-8B cases ran fresh on one H100 (TP=1) at `areal-dev`
`a5a4062f` after #1396, including a fresh native baseline. Both engines
confirmed the selected paths with no fallback.

| Case | Mismatches | Absolute logp error p99 | Clip rate | Runner wall time (ms) |
| --- | ---: | ---: | ---: | ---: |
| Native | 319/324 | 0.1663 | 0.6173% | 952,500 |
| `no-G5-no-G2` | 0/324 | 0 | 0% | 731,700 |

The reported 0.7682× ratio includes startup and checkpoint loading. Native ran
first and may have paid extra warm-up costs. This measurement cannot establish
training throughput. TP=1 does not exercise G5, and the 324-token sample does
not establish a general error bound.

### Task 18 training baseline

[Three paired seeds](https://github.com/RL-Align/RL-Kernel/issues/872#issuecomment-8096793332)
covered asynchronous Qwen3-8B on 2×4 H100 for 300 updates. Native (B0) showed
66.1–68.9% same-version token mismatches. Strict (B1) had zero, but took
1.39–1.44× as long per generated token and 1.32× as long to reach the MATH-500
target (geometric mean). Both reached it at the same evaluation in each pair.
This motivates testing B2. The pilot measured only B0 and B1.

## Executable paths vs fail-closed boundaries

| Path | Behavior on current `areal-dev` | Notes |
| --- | --- | --- |
| `GroupSwitchPlan.resolve("relaxed", preset="relaxed-dense-v0")` & `IntegrationPlan.from_mode("relaxed", preset="relaxed-dense-v0")` | **Executable** (`uses_group_routing=True`, `G1/G3/G4` RL-Kernel, `G2/G5` native) | Exported via `RL_KERNEL_GROUPS=G1,G3,G4`, `RL_KERNEL_GROUP_MODE=relaxed`, `RL_KERNEL_PRESET=relaxed-dense-v0`, `RL_KERNEL_GROUPS_VALIDATED=false`; worker routing prioritizes the group env vars over coarse case summaries |
| `GroupSelection.from_groups(("G1", "G3", "G4"), preset="relaxed-dense-v0")` & ablation runner (`selection_runtime_env` -> `integration_plan_from_environment`) | **Executable** (`validated=False`, `RL_KERNEL_GROUPS_VALIDATED=false`) | Uses #909 per-group routing in Megatron and vLLM workers without lossy 3-unit approximation |
| `PROVISIONAL_GROUP_PRESETS["relaxed-dense-v0"].to_preset_selection_record()` & `GroupSwitchPlan.to_preset_selection_record()` | **Available** | Emits the Task 19 `preset_selection.json` contract (`validated=False`, `error_bounds={}`, `bitwise_claim=False`, canonical `sha256`) |
| `rl_engine/runtime/consistency.py` (`OFFICIAL_PRESETS`, `resolve_consistency("relaxed", preset="relaxed-dense-v0")`) | **Fail-closed** (`ValueError`) | `consistency.py` still operates on the 3 coarse units (`attention`, `ffn`, `logp`), where mapping `{G1, G3, G4}` is lossy; `OFFICIAL_PRESETS` stays empty and `resolve_consistency` directs callers to `IntegrationPlan.from_mode` / `GroupSwitchPlan.resolve` |
| `GroupSelection(..., granularity="unit", preset="relaxed-dense-v0")` | **Fail-closed** (`GroupSelectionError`) | Legacy 3-unit granularity rejects presets |
| `rl_engine/integrations/orchestrators/areal/config.py` (`ArealConfig`) & `outcome/arms.py` (`B2`) | **Fail-closed** until Task 19 B2 launcher wiring lands | AReaL orchestrator config currently exposes `off`, `observe`, and `strict` only |

## Validation after Task 14

Task 14 supplies the provisional preset for the B2 launcher (#1462, #1463).
Task 19 measures B2 errors and training step time against matched B0 on
2×4 H100 (TP4). Verify that G5 stays native and G1/G3/G4 execute on both
sides without fallback. Record any deviations in the pilot summary.
Task 15 uses Tasks 19 and 20 to finalize preset bounds and validation status.

## Task 19 (`B2`) handoff expectations

`configs/integrations/orchestrators/areal/protocol_v0.yaml` binds arm `B2`
(`pilot_b`) to `consistency_mode: relaxed` and `preset: relaxed-dense-v0`. When
the B2 relaxed launcher runs, `pilot_summary.py` (Task 19) expects two per-run
files in the `B2` run directory:

1. **`preset_selection.json`** — emitted from
   `PROVISIONAL_GROUP_PRESETS["relaxed-dense-v0"].to_preset_selection_record()`
   (or `plan.group_plan.to_preset_selection_record()`):
   - `preset.name == "relaxed-dense-v0"` (matched against `protocol_v0.yaml`)
   - `preset.version` and deterministic 64-hex `preset.sha256`
   - `preset.validated` (`False` while provisional) and `preset.error_bounds`
     (`{}` while provisional)
   - `rl_kernel_groups == ["G1", "G3", "G4"]`, `native_groups == ["G2", "G5"]`,
     and `groups` over `G1`–`G5`
   - `requires_bitwise_consistency == False` and `bitwise_claim == False`
2. **`preset_evidence.json`** — emitted after execution from training and
   rollout readbacks:
   - `preset.sha256` must match `preset_selection.json`'s `preset.sha256`
   - `status`: `"as_preset"` or `"deviated"`, with `deviates_from_preset`,
     `reasons`, and `evidence_missing`
   - Any fallback on an enabled group (`G1`, `G3`, `G4`) marks the run as
     deviating from the preset (never silently accepted and never reported as
     bitwise-consistent).
3. **Matched controls (`B2_SELECTION_ENV` and `B2_AMENDED_KEYS`)** —
   `pilot_summary.py` exempts `spec.phase`, the consistency selection env vars
   (including `RL_KERNEL_GROUPS`, `RL_KERNEL_PRESET`,
   `RL_KERNEL_GROUPS_VALIDATED`), and the RL-Kernel revision/launcher/kernel
   code keys as a stated protocol amendment, while keeping `capture`,
   `baseline`, `protocol`, `grader`, evaluation, data preparation, and clean git
   trees matched against Pilot A's `B0`.
