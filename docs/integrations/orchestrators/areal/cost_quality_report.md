# AReaL × RL-Kernel cost-to-quality report (task 21)

This page is task 21 of the [AReaL × RL-Kernel roadmap](https://github.com/RL-Align/RL-Kernel/issues/872):
aggregate the full comparison (task 20) over seeds, fill the roadmap's summary
table, and recommend when to use each mode. Neutral and negative results are
reported in the same tables as positive ones.

The report reads only run artefacts (`run_record.json` from the task 17
`capture` step, `run_spec.json`, `launch/config.yaml` and `consistency.json` for
the checks below, plus `revisions.json` for the publication manifest). The decision rules are the task 16 protocol's
(`configs/integrations/orchestrators/areal/protocol_v0.yaml` and
`experiments/protocol.py`): targets, final-window score, sustained
time-to-target, score margins and the success criterion.

```bash
python -m rl_engine.integrations.orchestrators.areal.experiments.outcome.cost_quality \
    --runs "$ROOT" [--pilot-runs "$PILOT_ROOT"/pilot_a-B0-s1] --out "$REPORT" \
    [--comparison "$ROOT"/comparison.json] [--protocol protocol_v0.yaml] \
    [--redact-pattern REGEX ...] [--no-figures]
```

## Inputs: run records and layout

Task 20 writes one directory per run under one comparison root. `--runs`
takes the root or run directories; every `run_record.json` below them is read.

```text
<ROOT>/
  comparison.json            # optional; see below
  runs/<phase>-<arm>-s<seed>[-a<attempt>]/   # task 20 queue layout
    run_spec.json            # arm, phase, mode, seed, attempt, rerun_of, deviations
    revisions.json           # RL-Kernel, AReaL, engines, model hashes
    launch/{run.json, stats.jsonl, config.yaml}
    eval/<benchmark>/step_NNNNN.json
    run_record.json          # capture.py
    consistency.json         # task 18 gate; a strict arm needs PASS
    STOP.txt                 # optional: stopped by hand
```

- **Phases.** `full_async` (B0, B0+, the selected arms; seeds 1, 2, 3) and
  `full_sync_control` (B0 and the selected arms; seed 1). Every phase present
  is reported in its own group, keyed by (phase, mode).
- **Attempts.** The protocol allows one rerun of a failed run with the same
  seed, and both are reported. The attempt comes from `run_spec.json`
  (`attempt`, `rerun_of`), else from an `-a<N>` (task 20) or `-r<N>` suffix of
  the run id. For each (phase, arm, seed) the **analysis run** is the one
  `comparison.json` names, else the latest attempt that completed its step
  budget; every other attempt is listed with its status. A run that failed the
  consistency gate, the matched check or the trust check, or that the queue
  stopped at its time limit, is not analysed unless the owner retained it: the
  queue's outcome decides, or without one the run's own `consistency.json`,
  `matching.json` and `check.json`. A directory renamed
  after the run is named by its directory (the record's id is kept as
  `declared_run_id`), and a record left `running` next to `STOP.txt` counts
  as cancelled.
- **`comparison.json`** (optional), in either of two schemas:
  - task 20's queue file (`rlkernel.areal.outcome.full_comparison.v1`:
    phases → seeds → arms → attempts, with the cell's `primary` attempt, and
    the matched-controls results);
  - this report's flat form (`rlkernel.areal.outcome.comparison.v1`):
    protocol id and version, frozen targets, selected arms and the pilot
    decision that selected them, seeds, step budgets, the evaluation engine,
    and a role per run (`first`, `rerun`, `analysis`, or `excluded` with a
    reason; `retained: true` for the owner's decision to keep a rejected run). Its optional `matched` block has task 20's form.

  A run named as the analysis run (task 20's `primary`) is used for its
  (phase, arm, seed) even when it did not complete its budget; the verdict
  then lists that seed as incomplete. A cell without a `primary` has no
  analysis run: it waits for its owner. Without the file, everything is
  inferred from the records and the report says so; no verdict can then be
  `worthwhile`, because nothing shows that the controls matched.
- **Excluded runs.** A run that deviates from the protocol
  (`deviations_from_protocol`: smoke, calibration) or that `comparison.json`
  marks `excluded` is listed but never enters a statistic.

## Targets

Full-comparison seeds do not recompute the target (protocol, Targets §5). The
report takes the first that exists:

1. the protocol's `targets.frozen_targets`;
2. `comparison.json` `frozen_targets`;
3. the target from the pilot-a B0 run(s) given with `--pilot-runs`
   (`target_from_b0` on their step-0 and final-window scores);
4. the B0 runs of the group itself, as the task 17 report does. This is a
   protocol deviation: the group is marked **not confirmatory**.

A B0 gain below `targets.min_b0_gain` makes the benchmark uninformative: no
target, no time-to-target, and no recommendation.

## Per run

For every analysis run, on every scored benchmark (MATH500 primary, AIME 2024
secondary):

| Quantity | Definition |
| --- | --- |
| Final score at the step budget | mean of the last 3 evaluations at or before the budget (`final_window_score`); only for runs that completed the budget |
| Final score at native wall-clock | mean of the last 3 evaluations whose clock is at or before the paired B0 run's final clock (protocol Reporting: "quality at a fixed budget, at both 300 steps and B0's 300-step wall-clock"); a run cannot go past its own step budget |
| Steps / tokens / hours / GPU-hours to target | at the evaluation that starts 3 consecutive evaluations at or above the target (`sustained_time_to_target`), clock `launch_to_step_end_minus_eval_and_save` |
| Censoring | a run that never confirms the target is **censored at its end**: its value is "more than" the run's last clock, step and tokens |
| Eval noise | standard error of the final-window score from the evaluator's spread over samples, `sqrt(Σ std_i² / k) / w` for w evaluations of avg@k |
| Step time | steady-state mean per-update wall time (first update skipped, checkpoint and evaluation time removed), as task 17 |
| Step-time breakdown | mean `timeperf` per update: rollout, recompute logp, train step, weight update, other |
| Realized staleness | token-weighted lag-0, lag-1, lag-2+ fractions, mean and maximum lag (task 17 capture) |
| Correction metrics | same-version mismatch rate, train/rollout logp gap, behaviour-weight clamp fraction (B0+), and task 13's importance-ratio deviation on same-version and on stale tokens (`same_version_ratio_abs_dev`, `stale_ratio_abs_dev`; disjoint token sets, never subtracted) when present |
| Stability | the protocol's five event kinds (task 17 `stability_events`), maximum drawdown of the primary score |

## Paired comparison against native

The unit of comparison is the **seed pair**: arm and B0 at the same seed,
which fixes the data order and the rollout sampling seed (protocol, Budgets).
For each candidate arm and each seed where both have an analysis run:

- **Quality**: the paired difference d = arm − B0 of the final score, per
  benchmark, at the step budget and at B0's wall-clock.
- **Cost to target**: the paired ratio arm / B0 of steps, tokens, hours and
  GPU-hours to target. Censoring follows the protocol's success rule:

  | Arm | B0 | Seed counts as | Ratio used |
  | --- | --- | --- | --- |
  | reached | reached | faster if ratio < 1 | exact |
  | censored | reached | slower | lower bound: arm's end ÷ B0's value |
  | reached | censored | faster | upper bound: arm's value ÷ B0's end |
  | censored | censored | excluded and reported | none |

  Bounds are marked `≥` and `≤` wherever they enter a mean.

### Intervals: Student-t over seeds, not a bootstrap

With 3 seeds a paired bootstrap has only 10 distinct resamples; its
percentile interval is too narrow, because it uses the plug-in standard
deviation (biased low by √(2/3) at n = 3) and the normal quantile instead of
t₂ = 4.30. The report therefore gives:

- **Differences** (scores, staleness): mean over seeds with a 95 %
  Student-t interval, mean ± t₀.₉₇₅,ₙ₋₁ · s / √n.
- **Ratios** (time, steps, tokens, GPU-hours, step time): the geometric mean
  over seeds (the protocol's statistic) with a Student-t interval on the log
  ratios, transformed back.
- **Per-seed values, always.** At n = 3 the normality the t interval assumes
  cannot be checked, so every table also shows each seed and the worst seed.
- **Exact sign-flip p-value** of the paired differences (all 2ⁿ sign
  assignments). At n = 3 its smallest two-sided value is 0.25: the table shows
  directly that three seeds cannot make a difference significant, only
  consistent.
- **Eval-noise share.** The paired difference's eval-noise standard error is
  shown next to its seed spread, so a reader can see whether training seeds or
  evaluation sampling dominate.
- **n = 1** (pilots, the sync control): per-seed values only; no interval, no
  p-value, no verdict.

The step time within one run keeps task 17's bootstrap over updates: there
the updates are many and the question is the run's own mean.

Time-to-target per arm (unpaired) is summarized by the **median over seeds
with censored seeds counted as +∞** (defined when more than half the seeds
reach the target), the range of reached values and "k/n reached". The figures
show the fraction of seeds that have reached the target against steps,
tokens, wall-clock and GPU-hours: a Kaplan–Meier curve without ties to
correct, with censored seeds marked at their end.

## Success criterion and verdict

For each RL-Kernel arm (B1, B2) the protocol's success criterion is checked
over the seeds of `full_async`:

1. **Non-inferior**, on MATH500 and on AIME 2024 with their margins (2.0 and
   3.3 points): mean paired final-score difference ≥ −margin, and no seed below
   −2 × margin.
2. **Faster**: geometric mean of the paired time-to-target ratio ≤ 0.95, and
   faster in at least 2 seeds (censoring as above).
3. **Reaches the target** in at least as many seeds as B0.

The mean in 1 needs a score from every protocol seed. With fewer seeds,
non-inferiority is undecided, unless a seed below −2 × margin already fails it.

A verdict also needs runs that can be compared (`cost_quality_evidence.py`):

| Check | Source | Failed | Not recorded |
| --- | --- | --- | --- |
| Strict arm consistent in every paired seed | `consistency.json` is `PASS` and the run record has a same-version mismatch rate of zero; for other arms and for B0 only a recorded `FAIL` counts | no verdict (`inconclusive`) | blocks `worthwhile` |
| Controls matched | `matched` in `comparison.json`: each arm against its seed's B0, and each B0 against the first seed's, for exactly the runs analysed; no run's own `matching.json` says otherwise | no verdict | blocks `worthwhile` |
| Generation and evaluation settings equal across arms and seeds | `run_spec.json` and `launch/config.yaml` (sampling, samples per prompt, batch); protocol, grader hash and sample count of every evaluation | no verdict | blocks `worthwhile` |
| Runs trusted | no run's `check.json` says otherwise | no verdict | – |
| Every evaluation up to the run's last update present | `run_record.json`; evaluation files that it does not list are named | – | that benchmark is undecided for the seed; on the primary benchmark also conditions 2 and 3 |

A failed check gives no verdict in either direction: a difference between runs
with other settings says nothing about the arm.

A verdict file (`consistency.json`, `matching.json`, `check.json`) or an evaluation
file that cannot be read, or an evaluation file without an update in its name, is
listed with the reasons and blocks `worthwhile`; what it should show counts as not
recorded. An evaluation setting that no run recorded counts as not recorded too.

| Verdict | When |
| --- | --- |
| `worthwhile` | 1, 2 and 3 hold, on every protocol seed, in a confirmatory group, and every check above holds |
| `not_worthwhile` | no check above failed, and any of 1–3 fails; the failed conditions are listed |
| `inconclusive` | a check above failed; or the conditions that could be checked hold, but a check was not recorded, a seed or its evaluation is missing or failed, the target was not frozen, or the primary target is uninformative |
| `descriptive` | n = 1 or a group other than `full_async` (pilots, sync control): no verdict |

B0+ is evaluated with the same statistics against B0, and each RL-Kernel arm
is also compared with B0+ (descriptive only), since B0+ is the alternative
users already have.

## Recommendation rule

Each mode gets one recommendation from its verdict and its paired statistics
on the primary benchmark. The rule can return neutral and negative
recommendations; it never omits a mode that ran.

| Recommendation | Condition | Text in the report |
| --- | --- | --- |
| `use_for_cost` | verdict `worthwhile` | Same quality as native within the margin, lower time and GPU-hours to target. |
| `neutral` | non-inferior; not faster; time ratio ≤ 1 / 0.95 or its interval contains 1 | Same quality and cost as native within noise. |
| `negative_cost` | non-inferior; time ratio > 1 / 0.95 and slower in most seeds | Same quality, but more time and GPU-hours to the target. |
| `negative_quality` | non-inferiority fails | Final score below native by more than the margin. |
| `no_recommendation` | verdict `inconclusive` or `descriptive`, or no informative target | The reason is printed. |

Mode-specific notes come from #872:

- **Strict** keeps zero same-version mismatches by construction, so with a
  `neutral` or `negative_cost` result it is recommended as a reproducibility
  and diagnosis tool rather than for training cost (#872 pilot table, last
  row). The note is left out when the consistency gate failed.
- **Fewer steps alone are not enough.** When the steps ratio is ≤ 0.90 but the
  time ratio is not ≤ 0.95, the report says so and points to task 22.
- A realized-staleness confound (lag-0 fraction differs from B0's by more
  than 0.10 in any seed) is listed with the verdict's reasons and next to the
  recommendation. It does not change the verdict: the protocol makes it a flag.

## Mapping onto #872's summary table

The headline group is `full_async` (else the group with the most seeds).

| #872 column | Cell |
| --- | --- |
| Quality at fixed budget | MATH500 mean final score; paired Δ vs native with 95 % interval; score at native wall-clock and its Δ |
| Steps-to-target | median over seeds (censored = +∞), k/n reached, geometric-mean ratio vs native |
| Time-to-target | same, hours |
| GPU-hours-to-target | same, GPU-hours |
| Stability | stability events, failed, cancelled or rejected attempts, seed SD of the final score |
| Step time vs native | geometric mean over seeds of the paired steady-state step-time ratio, with interval |

The detailed tables carry AIME 2024, tokens-to-target, the step-time
breakdown, realized staleness, correction metrics, the comparison with B0+
and every seed.

## Outputs

| File | Content |
| --- | --- |
| `REPORT.md` | summary table, verdicts and recommendations, detailed tables, runs and attempts |
| `issue872-summary-table.md` | the #872 summary table only, ready to paste |
| `cost_quality.json` | everything above, machine-readable |
| `per_seed.csv` | one row per analysis run and benchmark |
| `paired.csv` | one row per (arm, reference, seed, metric): both values, difference or ratio, censoring class |
| `summary_table.csv` | the summary table as numbers |
| `attempts.csv` | every run found, with status, attempt and why it is or is not used |
| `per_run/` | the task 17 report over the same records: `per_eval.csv`, `per_step.csv`, curves |
| `figures/` | held-out score per arm (mean over seeds, per-seed lines) on four axes; fraction of seeds at target on four axes; paired differences and ratios per seed; step-time breakdown; realized staleness |
| `manifest.json`, `MANIFEST.md` | publication manifest: protocol file hash, report code revision, per run the configs, seeds, revisions, file hashes and a redaction scan |

## Publication manifest

The roadmap requires "configs, seeds, revisions and logs published". The
manifest lists, per run: run id, arm, phase, mode, seed, attempt, status,
steps; RL-Kernel commit and `_C` hash, AReaL and engine versions, model
config hashes; sha256 and size of `run_spec.json`, `launch/config.yaml`,
`revisions.json`, `run_record.json`, `launch/stats.jsonl`, the trainer log
tail, every evaluation file, and the task 18–20 run files when present
(`manifest.json`, `arm.json`, `consistency.json`, `matching*.json`, B2's
preset files); the evaluation grader hashes. Across the runs
of a group it flags revision fields that differ (matched control "software
revisions").

The redaction scan reads each listed text file for absolute paths, e-mail
addresses, IPv4 addresses and any `--redact-pattern`. Hits are reported per
file and pattern (never the matched text); the report does not modify the run
files. Publishing stays a separate, manual step.
