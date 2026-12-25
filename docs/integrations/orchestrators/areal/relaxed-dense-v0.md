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
route `G1/G3/G4` natively. The preset remains **provisional**: it is **not**
marked `validated=True`, has **no** finalized `error_bounds`, is **never**
reported as bitwise-consistent, and is **not** placed in 3-unit
`OFFICIAL_PRESETS`.

## Candidate selection (`no-G5-no-G2`)

The provisional candidate comes from the preliminary Task 12 H100 r7 fixed-input
ablation row `no-G5-no-G2` (issue #872 comment 8020761974):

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

### Preliminary r7 observation (provisional / non-final)

In the Task 12 H100 r7 preliminary fixed-input ablation (`1xH100`, `TP=1`,
`CP=1`), row `no-G5-no-G2` recorded:

- `total_ms`: `6.846e+05 ms` (provisional fixed-input observation, not a final
  end-to-end training step-time ratio)
- `mismatch_bits`: `0` (fixed-input sample observation only; relaxed mode is
  still **never** reported as bitwise-consistent)
- `pareto_optimal`: `yes`

### r7 disclosures (why `validated=False`)

`relaxed-dense-v0` remains provisional (`validated=False`, empty `error_bounds`)
because the preliminary r7 evidence has the following known caveats:

1. **Local Python-only fixes in r7.** The r7 run relied on 3 local Python-only
   fixes before PR #909 and PR #1396 (G4 fix). PR #909 has since merged; PR
   #1396 and a clean post-merge rerun remain pending.
2. **Reused native baseline.** r7 reused the r5 native baseline on `1xH100`
   rather than running a clean, same-revision end-to-end ablation matrix.
3. **Single-GPU `G5` boundary.** `1xH100` (`TP=1, CP=1`) makes `G5` a no-op;
   multi-GPU behavior on the Task 16/19 AReaL layout (`2x4 H100`, Megatron TP4
   + vLLM TP4) has not yet been measured.
4. **No finalized error bounds or training step-time ratios.** Predeclared
   `error_bounds` and end-to-end AReaL step-time overhead remain TBD until the
   formal Task 12 rerun and Pilot B (`B2`) measurements exist.

## Executable paths vs fail-closed boundaries

| Path | Behavior on current `areal-dev` | Notes |
| --- | --- | --- |
| `GroupSwitchPlan.resolve("relaxed", preset="relaxed-dense-v0")` & `IntegrationPlan.from_mode("relaxed", preset="relaxed-dense-v0")` | **Executable** (`uses_group_routing=True`, `G1/G3/G4` RL-Kernel, `G2/G5` native) | Exported via `RL_KERNEL_GROUPS=G1,G3,G4`, `RL_KERNEL_GROUP_MODE=relaxed`, `RL_KERNEL_PRESET=relaxed-dense-v0`, `RL_KERNEL_GROUPS_VALIDATED=false`; worker routing prioritizes the group env vars over coarse case summaries |
| `GroupSelection.from_groups(("G1", "G3", "G4"), preset="relaxed-dense-v0")` & ablation runner (`selection_runtime_env` -> `integration_plan_from_environment`) | **Executable** (`validated=False`, `RL_KERNEL_GROUPS_VALIDATED=false`) | Uses #909 per-group routing in Megatron and vLLM workers without lossy 3-unit approximation |
| `PROVISIONAL_GROUP_PRESETS["relaxed-dense-v0"].to_preset_selection_record()` & `GroupSwitchPlan.to_preset_selection_record()` | **Available** | Emits the Task 19 `preset_selection.json` contract (`validated=False`, `error_bounds={}`, `bitwise_claim=False`, canonical `sha256`) |
| `rl_engine/runtime/consistency.py` (`OFFICIAL_PRESETS`, `resolve_consistency("relaxed", preset="relaxed-dense-v0")`) | **Fail-closed** (`ValueError`) | `consistency.py` still operates on the 3 coarse units (`attention`, `ffn`, `logp`), where mapping `{G1, G3, G4}` is lossy; `OFFICIAL_PRESETS` stays empty and `resolve_consistency` directs callers to `IntegrationPlan.from_mode` / `GroupSwitchPlan.resolve` |
| `GroupSelection(..., granularity="unit", preset="relaxed-dense-v0")` | **Fail-closed** (`GroupSelectionError`) | Legacy 3-unit granularity rejects presets |
| `rl_engine/integrations/orchestrators/areal/config.py` (`ArealConfig`) & `outcome/arms.py` (`B2`) | **Fail-closed** until Task 19 B2 launcher wiring lands | AReaL orchestrator config currently exposes `off`, `observe`, and `strict` only |

## Remaining Ready-gate blockers & TBD fields

Before `relaxed-dense-v0` can be finalized (`validated=True` with predeclared
`error_bounds`):

1. Merge PR #1396 (G4 fix) and remove the 3 local Python-only r7 fixes.
2. Run a formal same-revision Task 12 ablation matrix (without reusing the r5
   native baseline) to confirm `no-G5-no-G2` on the Pareto frontier and fix
   final `error_bounds` metric names and limits.
3. Verify `G5` native vs enabled behavior and overhead on the multi-GPU TP4
   (`2x4 H100`) layout.
4. Wire Task 19 B2 relaxed launch (`preset_selection.json` /
   `preset_evidence.json` emission and `arms.py` B2 enablement).

| Field | Current value | Populated by |
| --- | --- | --- |
| `error_bounds` | `{}` (empty) | Formal same-revision Task 12 rerun after PR #1396 |
| `validated` | `False` | Finalization once `error_bounds` are fixed and verified |
| `version` | `0.1.0-provisional` | Promoted to `0.1.0` (or `1.0.0` per Task 15) when finalized |
| `step_time_vs_native` | TBD | Multi-GPU `2x4 H100` AReaL Pilot B (`B2`) vs Pilot A (`B0`) |
| `multi_gpu_g5_verification` | TBD | Multi-GPU TP4 ablation / Pilot B readback check confirming `G5` stays native and `G1/G3/G4` execute without fallback |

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
