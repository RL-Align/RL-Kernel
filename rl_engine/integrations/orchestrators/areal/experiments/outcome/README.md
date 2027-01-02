# AReaL training-outcome experiments (RFC #872, tasks 17–21)

Scripts that run and report the arms of the training-quality protocol
(`configs/integrations/orchestrators/areal/protocol_v0.yaml`, task 16): data preparation,
launch, held-out evaluation, run capture and reporting. Every number in a report is computed
from run artefacts; nothing is typed in by hand. Decision rules are the protocol module's own
functions (`experiments/protocol.py`: `arm_overrides`, `target_from_b0`,
`final_window_score`, `sustained_time_to_target`, `classify_pilot_outcome`).

| module | does |
|---|---|
| `prepare_data.py` | DAPO-Math-17k (VIME converter, deduplicated, decontaminated against AIME 2024 and MATH500 with the protocol's stock-phrasing threshold), MATH500, AIME 2024 (Maxwell-Jia), GSM8K; plain-text DAPO answer-line prompts plus `data.prompt_suffix`; sha256 manifest with the removed rows |
| `grader.py` | `dapo_answer_line_v1` (training reward +1/-1, strict) and `dapo_answer_line_math_verify_v1` (held-out score: strict OR math-verify 0.8.0 equivalence) |
| `train_dapo.py` | AReaL entry point: `RLVRWorkflow`, plain-text prompts (no chat template), the pinned grader as reward |
| `protocol_view.py` | typed read access to the protocol |
| `arms.py`, `spec.py`, `configs/.../baseline_v0.yaml` | arm → launcher mapping; run spec; layout and engine settings shared by all arms |
| `launcher.py`, `run_arm.py` | one run of (arm, phase, seed): AReaL config = launcher + the protocol's `arm_overrides`, validated by AReaL's parser; revisions pinned; deviations (smoke, calibration) recorded |
| `adapter_launcher.py`, `run_trainer.py`, `native_backend.py` | every arm through the AReaL adapter's numerics-backend hook (`--launcher adapter`); the trainer wrapper that writes `stats.jsonl`; the native arms' fused RoPE |
| `relaxed.py` | B2: `preset_selection.json` (preset identity, groups) before the run, `preset_evidence.json` (did every worker run them) after it |
| `revisions.py` | AReaL / RL-Kernel / engines / model-config hashes per run, and a pins check |
| `eval_heldout.py` | offline evaluation of the HF checkpoints with one native vLLM engine, outside the training clock |
| `capture.py` | `run_record.json`: per-update stats, clocks, generated tokens, realized staleness, evaluations, status (failed, short and cancelled runs too) |
| `report.py`, `figures.py` | targets, sustained time-to-target, margins, pilot decision, stability events, per-eval / per-step CSV, summary-table rows, curves |
| `cost_quality.py`, `cost_quality_stats.py`, `cost_quality_render.py`, `cost_quality_figures.py` | task 21: the full comparison over seeds, paired against B0 (t intervals, censored runs as bounds, failed/cancelled attempts listed), the protocol's success criterion as a verdict, a recommendation per mode, the #872 summary table ([method](../../../../../../docs/integrations/orchestrators/areal/cost_quality_report.md)) |
| `publication_manifest.py` | task 21: configs, seeds, revisions and logs per run with sha256, revision mismatches within a group, redaction scan |
| `matching.py` | two runs differ only in their arm: run spec, AReaL config, revisions, data manifest and code fingerprints compared key by key, grouped by the protocol's `controls.matched` |
| `consistency_gate.py` | same-version consistency of a run; the strict arm's zero-mismatch gate |
| `pilot_a.py` | one pilot-a arm (task 18): matched-controls preflight against B0, `run_arm`, then the gate and the matched check of the launched run |
| `pilot_a_report.py` | pilot-a report: B0 vs B1 curves, time-to-target, step-time breakdown, realized staleness, consistency, task 13's `same_version_ratio_abs_dev` / `stale_ratio_abs_dev` side by side (never subtracted), the partial pilot-decision row |
| `pilot_summary.py`, `summary_figures.py` | pilot summary (task 19): B0, B1 (pilot a) and B2 (pilot b) of one seed joined into one comparison; the #872 summary table, the protocol's pilot decision and what to confirm next; per-arm matched controls, same-version consistency, B2 preset identity and adherence, step-time breakdown; a draft summary comment and charts |
| `full_plan.py` | full comparison (task 20): arm selection from the pilot summary (or explicit, with a reason), B2's preset pin, the arms × seeds matrix with a native run per seed, per-arm time limits and the allocation split from measured runs, GPU-hours |
| `full_comparison.py` | full comparison queue: pinned plan, resumable state, one attempt = matched preflight against the seed's B0 + `run_arm` + gate + matched check, rerun policy, per-run `manifest.json`, `comparison.json` (pairs, attempts, matched checks across arms and seeds) |

Two launchers run the arms, with the same AReaL config keys:

- `--launcher prototype` (default) needs the AReaL prototype (`launch`, `run_trainer`, `worker`
  under `rl_engine/integrations/orchestrators/areal/`, hihaluemen/RL-Kernel#1), which ran
  pilot a. A tree with the adapter at that path stops with that message.
- `--launcher adapter` uses the adapter of this tree and runs B0, B0+, B1 and B2. It needs an
  AReaL with the numerics-backend hook, `areal.megatron_numerics_backends`. B1 runs the
  adapter's `strict-groups` variant, because the default strict variant leaves RoPE unaligned
  on CUDA. An arm sets only the process settings its groups need, so native groups keep the
  native ones.

## Run one arm

```bash
python -m rl_engine.integrations.orchestrators.areal.experiments.outcome.prepare_data --out "$DATA" --download
python -m rl_engine.integrations.orchestrators.areal.experiments.outcome.run_arm \
    --arm B0 --phase pilot_a --seed 1 --run-id pilot_a-B0-s1 --out "$RUNS" \
    --model "$QWEN3_8B_BASE" --data "$DATA" --areal-root "$AREAL" [--pins pins.json]
python -m rl_engine.integrations.orchestrators.areal.experiments.outcome.eval_heldout \
    --run-dir "$RUNS/pilot_a-B0-s1" --data "$DATA" --base-model "$QWEN3_8B_BASE" --shard 0/8
python -m rl_engine.integrations.orchestrators.areal.experiments.outcome.capture "$RUNS/pilot_a-B0-s1"
python -m rl_engine.integrations.orchestrators.areal.experiments.outcome.report --runs "$RUNS"/* --out "$REPORT"
```

Full comparison (task 20 runs under one root, optional `comparison.json`):

```bash
python -m rl_engine.integrations.orchestrators.areal.experiments.outcome.cost_quality \
    --runs "$ROOT" --out "$REPORT" [--pilot-runs "$RUNS/pilot_a-B0-s1"] [--redact-pattern REGEX]
```

## Definitions

- **Updates** = optimizer steps. AReaL saves checkpoint `globalstep{g}` right after the PPO
  update of step `g`, so it holds the weights after `g + 1` updates.
- **Clock** (protocol `launch_to_step_end_minus_eval_and_save`): per-update wall time (time
  between stats commits; the first update is the sum of its phases) without checkpoint save
  and evaluation time, plus start-up (model load, vLLM start, graph capture). Start-up is
  also reported on its own. **GPU-hours** = clock × all 8 GPUs.
- **Generated tokens** = AReaL's `version_stats/n_valid_generated_tokens`, summed.
- **Target** per benchmark = `targets.frozen_targets`, else `target_from_b0` on the B0 runs
  of the same phase and mode (s0 = B0's step-0 score); a B0 gain below
  `targets.min_b0_gain` makes it uninformative (no target).
- **Time-to-target** = the first evaluation that starts `consecutive_evals` evaluations at
  or above the target; a crossing not confirmed before the run ends is censored.
- **Step time vs native** = steady-state mean per-update time (first update skipped) over
  the B0 runs of the same group, 95 % bootstrap interval over updates.
- **Realized staleness** = token-weighted lag distribution from AReaL's `version_stats`
  (lag0, lag1, lag2+, mean, max); an arm whose lag0 fraction differs from B0's by more than
  0.10 is flagged.
- **Held-out score** = avg@n with `dapo_answer_line_math_verify_v1`: the last `Answer:` line,
  correct if it matches the reference after DAPO normalisation or math-verify 0.8.0 finds it
  equivalent; targets and margins use it. The strict `dapo_answer_line_v1` score (also the
  training reward rule) is reported alongside as `score_strict`.

## Pilot a (task 18)

B0 runs with `run_arm` as above. B1 (strict, G1-G5) runs through `pilot_a.py`, which
checks it against the B0 run before launching it and gates it after the run:

```bash
python -m rl_engine.integrations.orchestrators.areal.experiments.outcome.pilot_a \
    --arm B1 --run-id pilot_a-B1-s1 --out "$RUNS" --reference "$RUNS/pilot_a-B0-s1" \
    -- --model "$QWEN3_8B_BASE" --data "$DATA" --areal-root "$AREAL" --pins pins.json
python -m rl_engine.integrations.orchestrators.areal.experiments.outcome.pilot_a_report \
    --runs "$RUNS/pilot_a-B0-s1" "$RUNS/pilot_a-B1-s1" --out "$REPORT"
```

- **Matched controls**: every key of `run_spec.json`, `launch/config.yaml` and
  `revisions.json`, the data manifest checksums and the code fingerprints (protocol, graders,
  data preparation, launch, kernels and runtime) must be equal, except the arm-only keys (the
  arm, the protocol's differing `areal_overrides`, the per-arm worker environment and
  command) and run-local names and paths. The vLLM server arguments (CUDA graph mode) are
  compared although they sit in the worker environment. Revision keys may be allowed to
  differ only by name (`--allow-revision-key`); the built `_C` hash never is.
- **Zero-mismatch gate** (strict): every update has the consistency counts, the non-finite
  count, the mixed-version sequence population with its mismatch count, and the same-version
  maximum |delta logp| (a counter that is absent or not a finite number is not measured, never
  zero); at least one same-version token; zero same-version, mixed-sequence and non-finite
  mismatches and a zero maximum; and RL-Kernel readbacks from both sides (a training and a
  rollout framework readback and a RoPE marker each), none unreadable, none with a fallback.
  Readbacks are written at worker exit: the early check on the first N updates
  (`--first-rows`) fails only on a fallback, the check of a complete run requires them.
  Published results carry no `launch/readback/`; `--readback-summary consistency.json`
  re-checks with the summary recorded where the run ran.
  With the adapter launcher the RoPE evidence is in the framework readback
  (`groups.G1.subpaths.rope`) instead of a marker file.
- **Decision row**: B1's row only, marked provisional; the decision table needs pilot b's B2
  (task 19).
- **Ratio decomposition (task 13)**: `same_version_ratio_abs_dev` and `stale_ratio_abs_dev`
  are wired through capture and reported side by side, never subtracted: they cover disjoint
  token sets and the stale metric can be smaller than the same-version one. Under Strict
  (`B1`), `same_version_ratio_abs_dev` is 0 and the stale metric is pure policy lag only when
  B1 passes the strict consistency gate; when the gate fails or is not measured, the report
  marks B1's stale interpretation as unverified (mixing policy lag with residual mismatch)
  instead of claiming pure policy lag. Under Native (`B0`), it mixes policy lag with
  numerical mismatch. Non-finite metric values are kept as `<metric>_nonfinite` flags in
  `run_record.json` and preserved in the outcome report (`per_step.csv`, `report.json` runs,
  and the ratio decomposition's `nonfinite_steps`). The `native` launch strategy in
  consistency mode `off` does not install RL-Kernel worker entrypoints or `sitecustomize`
  (`NativeHookInjection` leaves workers native), so it relies on upstream AReaL#3
  (`log_rollout_train_consistency_stats`); runs launched through RL-Kernel worker entrypoints
  (`install_from_config`, across `off`, `observe` and `strict`) attach the compatibility
  fallback automatically.

## Pilot b (task 19)

```bash
python -m rl_engine.integrations.orchestrators.areal.experiments.outcome.pilot_a \
    --arm B2 --run-id pilot_b-B2-s1 --out "$RUNS" --reference "$RUNS/pilot_a-B0-s1" \
    -- --launcher adapter --model "$QWEN3_8B_BASE" --data "$DATA" --areal-root "$AREAL"
```

- **Preset**: the protocol's `arms.B2.preset`, looked up in `rl_engine/runtime/groups.py`. The
  launch stops when it is not registered or has no version and hash.
- **Matched controls** against pilot a's B0, with the exemptions of `pilot_summary.B2_EXPECTED`
  (phase, RL-Kernel revision and code, launcher) listed as `b2_expected_differences`.
- **AReaL**: `$AREAL` is a git checkout of `pilot_summary.B2_AREAL`, pilot a's AReaL 2.1.1 plus
  RL-Align/AReaL PRs 1-3 (hook, vLLM extra arguments, consistency statistics). The exemption is
  for that commit only; another commit, a dirty tree or no recorded commit is a mismatch.
- **Evidence**: `as_preset` needs every group of the preset, and every path of it, to have run on
  both sides in every worker without a fallback. Relaxed is not held to the zero-mismatch gate.
- **Smoke run**: `run_arm --arm B2 --phase pilot_b --launcher adapter --groups G1,G3,G4 --steps 2`.
  A group list is a recorded deviation, so `pilot_a.py` does not launch it as pilot b.

## Pilot summary (task 19)

```bash
python -m rl_engine.integrations.orchestrators.areal.experiments.outcome.pilot_summary \
    --runs "$RUNS/pilot_a-B0-s1" "$RUNS/pilot_a-B1-s1" ["$RUNS/pilot_b-B2-s1"] ["$RUNS/<B0+ run>"] \
    --seed 1 --out "$SUMMARY" [--protocol <yaml>] [--frozen-targets-from <pilot_summary.json>]
```

- Pilot a and pilot b are separate protocol phases, so the report above never pairs B2 with B0;
  the summary joins the runs of one seed and scores them with the same functions (targets from
  B0, sustained time-to-target, margins, `classify_pilot_outcome`). B2 has not run yet: until it
  does, the summary covers B0 and B1 and says so.
- **B0+** (native with the mismatch correction) is optional: give a run of the pilots' mode and
  seed (phase `full_async`) and it gets a row in the tables. It takes no part in the decision,
  which is about the RL-Kernel arms.
- **Several runs of one arm.** A rerun keeps the run id, so runs are named by AReaL's trial name
  (run id plus launch time). Give every run, also failed and stopped ones. The first completed
  run by launch time is used, whatever the order or the scores; the others are listed. Any
  choice makes the decision provisional, and more than one rerun or completed run is called out.
- **Uninformative task.** When B0's gain is below the protocol's minimum there is no target; the
  outcome is `uninformative` and the next step is to revise the protocol (Targets, rule 4).
- **Matched controls** are redone against the B0 run the summary uses. The run's own
  `matching.json` counts only if its trial names are those of the two runs; it adds the code
  fingerprints. A file without trial names is not counted: write it again with
  `outcome.matching`, giving each run's RL-Kernel tree and the same allowed revision keys, on a
  machine that has the runs' data manifest.
- **B2's exemptions** are exact keys (`B2_ARM_KEYS`, `B2_AMENDED_KEYS`): its phase and consistency
  selection, and the RL-Kernel revision, launcher, code and built `_C` that relaxed needs. The
  latter are a matched control in the protocol, so the decision text states them as a protocol
  amendment, and so is AReaL's revision, exempted for one pinned commit (`B2_AREAL`). `code.software.capture` (it defines the clocks), the protocol, graders, evaluation,
  data preparation and a clean tree stay matched.
- **`--frozen-targets-from`** scores a later seed on pilot a's targets. The file must be a summary
  of the pilot seed under the same targets rule, with targets from its own completed B0. The
  protocol accepts `frozen_targets` only once its status is `accepted`, so the decision stays
  provisional, and the file's sha256 is recorded.
- **Provisional.** The decision lists its reasons when an arm is missing or has several runs, B0
  does not reach the target, a run failed, deviates from the protocol or ran from a dirty tree,
  controls differ or are not verified, realized staleness is confounded, B1 has no passed strict
  gate, B2 has no preset selection or no verified adherence, targets are frozen outside the
  protocol, or the seed is not registered for the phase.
- **Resolution.** The time ratio is shown with its value had the arm reached the target one
  evaluation earlier or later. The step-time interval resamples blocks of 30 updates, because
  update durations are autocorrelated, and takes the same blocks from both arms, because the seed
  fixes the data order and the drift in output length is largely shared. It is left out when the
  two runs do not cover the same updates.
- **Revision names and the next runs.** Revision keys that a run's launch allowed to differ from
  B0's (B1 ran on a later fork commit) are listed in the decision text as an amendment, as B2's
  exemption is, with whether anything else differs. After `no_gain` the next runs are B0 and the
  most promising arm: the lowest time-to-target ratio, else the lowest steps ratio, else B1. The
  text names the one that decided.
- B1 is called bitwise only with a passed strict gate (`consistency.json`); B2 (relaxed) never is.
- Writes `pilot_summary.json`, `PILOT_SUMMARY.md`, `comment-872.md` (a draft of the #872
  summary comment, chart links as `{{ASSET:<file>}}`) and `figures/`, with the protocol file's
  sha256 and the RL-Kernel revision that made them; no absolute paths, hosts or users.

## Full comparison (task 20)

The arms come from the pilot summary (task 19, `pilot_summary.json`: `decision.next_runs`); the
protocol adds B0+ and B0, seeds 1-3 async (300 updates) and a sync control (B0 + selected, seed 1,
150 updates). `init` pins the selection, B2's preset (from pilot b's `preset_selection.json`), the
frozen targets and the per-run time limits computed from measured B0 runs and arm/B0 step-time
ratios. The targets are the protocol's `targets.frozen_targets`; while that is empty they are
computed once from the pilot a B0 record (`--target-record`, protocol `freeze_after: pilot_a_b0`)
by the report's rule, and full-comparison seeds never recompute them:

```bash
FC=rl_engine.integrations.orchestrators.areal.experiments.outcome.full_comparison
python -m $FC init --root "$CMP" --pilot-summary "$PILOT/pilot_summary.json" \
    [--preset-selection "$RUNS/pilot_b-B2-s1/preset_selection.json"] \
    --target-record "$RUNS/pilot_a-B0-s1/run_record.json" \
    --b0-async "$RUNS/pilot_a-B0-s1/run_record.json" \
    --b0-sync "$RUNS/full_sync_control-B0-s1/run_record.json" \
    --ratio-record B1="$RUNS/pilot_a-B1-s1/run_record.json"
python -m $FC gate --root "$CMP"          # exit 3 until arms, B2's preset, targets pinned
python -m $FC next --root "$CMP" --shell  # train | eval | blocked | running | done
python -m $FC start --root "$CMP" --cell full_async-B0-s1
python -m $FC launch --root "$CMP" --run-id full_async-B0-s1 -- --model ... --data ... --areal-root ...
python -m $FC finish --root "$CMP" --run-id full_async-B0-s1
python -m $FC finish-eval --root "$CMP" --run-id full_async-B0-s1  # after eval_heldout
```

- **Pairs**: every non-native cell has the B0 cell of its phase and seed; B0 runs first in each
  seed, the other arms follow in an order rotated by seed. Same seed = same data order (the
  matched check compares `spec.seed`, `config.seed` and the data manifest).
- **Matched controls**: each attempt is checked before launch against its seed's completed B0
  run (or B0's plan) and after the run; `check` compares every arm with its seed's B0 and every
  B0 with seed 1's B0, where only `*.seed` keys may differ. Differences an arm has by
  construction (B2's `RL_KERNEL_*` preset export) are named in the plan and listed apart.
- **Order**: `start` follows `next` also when it is called by hand. It refuses a cell while
  another one is running or waits for its owner, and an arm before its seed's B0 is done or
  retained. `--force --reason "..."` overrides this and is recorded with the attempt.
- **Rerun policy** (protocol `controls.rerun_policy`): a failed run gets one rerun with the same
  seed; a run stopped by hand or by scheduling is replaced without using the rerun; a timeout,
  a strict-gate failure, a mismatch or an untrusted run stops the queue until the owner
  requeues (optionally with a new limit) or retains it. A B0 that failed twice stops the queue
  too, because the arms of its seed would have no pair. Every attempt is kept and listed.
- **Primary run**: `comparison.json` names a cell's `done` attempt, or the last attempt of a cell
  that the owner retained; that attempt is evaluated whatever its outcome. Until then `primary`
  is null, and task 21 does not analyse the cell. `requeue` and `retain` rewrite
  `comparison.json`, and the manifests of the cell and of the arms paired with it.
- **Evaluation**: `run_record.json` is written when the training ends. `finish-eval` adds the
  scores to it and compares them with the expected (benchmark, update) pairs, so a finished
  evaluation is one the report can read. Missing and unexpected ones are named, and either keeps
  the evaluation open: the report would score an unexpected one too. Move it out of `eval/` and
  call `finish-eval` again.
- **Records**: `runs/<run id>/manifest.json` per attempt and `comparison.json` (task 21's input)
  with the selection, frozen targets, pairs, attempts and the matched checks. Run ids: `<phase>-<arm>-s<seed>`
  (`B0plus` for B0+), `-a<n>` for attempt n > 1.
