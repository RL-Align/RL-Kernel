# AReaL × RL-Kernel training-quality protocol (v0.1.0, proposal)

This page is task 16 of the [AReaL × RL-Kernel roadmap](https://github.com/RL-Align/RL-Kernel/issues/872).
It fixes how the pilots (tasks 18–19) and the full comparison (task 20) measure
training quality, before any pilot starts:

- the training task and the held-out evaluation;
- the targets, the score margin and the evaluation cadence;
- the sustained time-to-target rule;
- the arms, seeds and budgets;
- the matched controls and staleness reporting;
- the success criterion and the pilot decision table.

**Status: proposal for maintainer review.** The values may change after review
or as results come in. Every change bumps `protocol_version` and adds a
`changelog` entry, and the summary of each run names the protocol version it
used. Targets are frozen before the full comparison (see [Targets](#targets)).

The machine-readable copy is
[`configs/integrations/orchestrators/areal/protocol_v0.yaml`](https://github.com/RL-Align/RL-Kernel/blob/areal-dev/configs/integrations/orchestrators/areal/protocol_v0.yaml).
Launchers and reports read that file. Check it with:

```bash
python -m rl_engine.integrations.orchestrators.areal.experiments.protocol \
  configs/integrations/orchestrators/areal/protocol_v0.yaml
```

The validator also enforces the matched controls. For example, it rejects
an arm that changes anything except the mismatch-correction settings. The
same module implements the target, time-to-target and decision rules below,
so all reports use one definition of them.

## At a glance

| Item | Value |
| --- | --- |
| Model | Qwen3-8B-Base, BF16 |
| Hardware | 2 × 4 H100; vLLM rollout TP4 (`vllm:d1p1t4`), Megatron training TP4 (`megatron:d1p1t4`) |
| Training data | DAPO-Math-17k (deduplicated, decontaminated) |
| Held-out evaluation | MATH500 avg@4 (primary), AIME 2024 avg@32 (secondary); GSM8K smoke only |
| Eval cadence | step 0, then every 10 steps |
| Eval sampling | temperature 1.0, top-p 0.7, up to 8,192 new tokens, one fixed native vLLM engine |
| Target | step-0 score + 80% of B0's gain (mean of B0's last 3 evals) |
| Score margin | 2.0 points on MATH500, 3.3 points on AIME 2024 |
| Time-to-target | first of 3 consecutive evals at or above target |
| Arms | B0 native, B0+ native + TIS, B1 strict, B2 relaxed (`relaxed-dense-v0`) |
| Pilots | async, ~300 steps, seed 1: pilot a = B0 vs B1, pilot b = B2 |
| Full comparison | B0, B0+ and selected arms; seeds 1, 2, 3 paired; 300 async steps; plus a 150-step sync control |
| Break-even | strict must save 16% of steps (sync) or 21% (async) to match native wall-clock |

## Task and data

**Training set.** [DAPO-Math-17k](https://huggingface.co/datasets/BytedTsinghua-SIA/DAPO-Math-17k),
prepared with the existing
[`prepare_dapo_data.py`](https://github.com/RL-Align/RL-Kernel/blob/areal-dev/rl_engine/integrations/orchestrators/vime/experiments/dense/prepare_dapo_data.py)
from the VIME dense experiment, which removes duplicate rows by
`extra_info.index` and records source and output hashes. The dataset is from
the DAPO paper [[DAPO](#references), Sec. 3.5]: 17K prompts with integer answers.

**Decontamination.** Before the first run, remove every training prompt
whose normalized problem text matches an AIME 2024 or MATH500 problem exactly,
or shares a 13-gram with one. Record the number removed in the run manifest.

- **Boilerplate 13-grams are ignored.** A 13-gram that occurs in 20 or more
  training prompts is stock competition phrasing, not leakage. Examples:
  "n where m and n are relatively prime positive integers find m n" (257
  prompts) and "frac m n where m and n are relatively prime positive integers
  find" (183).
- **Effect.** Without this exception the rule removes 473 of 17,917 prompts;
  349 of those share only 1–3 such grams. With the threshold at 20 it removes
  129.
- **Exact matches** are always removed.

**Held-out evaluation.**

| Benchmark | Source | Problems | Samples per problem | Metric | Role |
| --- | --- | ---: | ---: | --- | --- |
| MATH500 | `HuggingFaceH4/MATH-500` (test) | 500 | 4 | avg@4 | primary |
| AIME 2024 | `Maxwell-Jia/AIME_2024` | 30 | 32 | avg@32 | secondary |
| GSM8K | `openai/gsm8k` (test) | 1,319 | 1 | avg@1 | smoke only |

- MATH500 is primary because it is large enough to resolve 2-point
  differences between evaluations (see [Score margin](#score-margin)).
- AIME 2024 is the benchmark DAPO and AReaL report. It is kept as a
  secondary target and guard. DAPO and AReaL both use avg@32
  [[DAPO](#references), Sec. 4.1; [AReaL](#references), Table 1], and this
  protocol does the same.
- GSM8K checks that a run starts and learns. It never decides anything,
  because Qwen3-8B nears saturation on it quickly.
- Dataset revisions are pinned by hash in the run manifest (task 9).

**Prompt.** Use the DAPO answer-line prompt ("… The last line of your
response should be of the form Answer: $Answer"), followed by a blank line
(`prompt_suffix: "\n\n"`). There is no chat template and there are no
thinking tags.

**Graders.** Both graders share one answer extraction and have their
implementation hashes recorded in the manifest.

- **Training reward: `dapo_answer_line_v1`.**
  - The answer is the last `Answer:` line within the response's last 300
    characters.
  - It is normalized the Minerva way and compared as an exact string.
  - The reward is +1 for a correct answer and −1 otherwise
    [[DAPO](#references), Eq. 7]. This is DAPO's rule; it suits
    DAPO-Math-17k, whose answers are integers.
- **Held-out evaluation: `dapo_answer_line_math_verify_v1`.**
  - It extracts the answer the same way.
  - It counts the answer correct if it matches exactly **or** is equivalent
    under `math-verify==0.8.0`, the version AReaL pins.
  - Without this, MATH500 answers written in another valid LaTeX form would
    count as wrong. The primary score would then move with formatting rather
    than with correctness.
  - The strict-match score is reported alongside.

## Model and hardware

- **Model: Qwen3-8B-Base.** The roadmap names Qwen3-8B. The base checkpoint
  has the same architecture, so the strict kernels and TP4 layout are
  unchanged. It also leaves room to learn: the post-trained Qwen3-8B is
  already near the top of MATH500 and needs long thinking traces on AIME.
  DAPO also starts RL from a base model [[DAPO](#references), Sec. 1].
  This choice is open question Q1. The fallback is Qwen3-8B in non-thinking
  mode with the same settings.
- **Hardware: H100, 2 nodes × 4 GPUs.** One TP4 vLLM engine on one node and
  TP4 Megatron training on the other, the layout of the round-1 re-run. The
  strict GEMM and RoPE paths are SM90-only today, so the native baseline uses
  the same hardware (open question Q2).
- **vLLM CUDA graphs** use `FULL_DECODE_ONLY` in every arm.
- **Strict GEMMs** (arms with G2 or G4) use the
  [cached cuBLASLt path](../../../operators/det-gemm.md#cached-cublaslt-path-cuda).
  It gives the same bits with less host time per call.
- **Native fused kernels**, e.g. TE fused RoPE, are on wherever a native
  operator runs, including the native groups of B2 and the operators outside
  the RL-Kernel set in B1.

## Training configuration

The same AReaL settings apply to every arm. Only the mismatch-correction keys
differ (see [Arms](#arms)).

| Setting | Value | Source / reason |
| --- | --- | --- |
| Prompts per step | 32 | AReaL DAPO-Math example ([AReaL configs](#references)) |
| Responses per prompt | 8 (256 responses per step) | Half of DAPO's 16, to fit ~300 steps per arm into one allocation |
| Max new tokens | 8,192 | Scaled from DAPO's 20,480 for budget; Qwen3-8B-Base starts with short answers |
| Max prompt tokens | 1,024 | Covers DAPO-Math-17k prompts; data preparation drops and counts longer prompts |
| Rollout sampling | temperature 1.0, top-p 1.0 | AReaL examples; no truncation, so logp stays a full-vocabulary probability |
| Optimizer | Adam, lr 1e-6 constant, warm-up 10 steps, weight decay 0.1, betas (0.9, 0.98), eps 1e-8, grad clip 1.0 | DAPO Sec. 4.1 (lr 1e-6, warm-up); AReaL DAPO-Math example (decay, betas, 10-step warm-up) |
| PPO minibatches per step | 4 | AReaL `boba_grpo.yaml`; DAPO uses 16 updates per step on a 16× larger batch |
| Clipping | eps_low 0.2, eps_high 0.28 | DAPO clip-higher, Sec. 4.1 |
| KL penalty | none | DAPO Sec. 2.3 |
| Overlong shaping | soft penalty over the last 1,024 tokens, factor 1.0 | DAPO Eq. 13, buffer scaled with the max length (4,096 of 20,480 there) |
| Normalization | reward: group mean/std; advantage: batch mean/std | AReaL examples |
| Old logp | recomputed by the trainer (`recompute_logprob: true`) | AReaL examples; same loss input in every arm |
| Dynamic sampling | off | Keeps the effective batch fixed, a matched control. DAPO uses it, but it makes rollout cost depend on the arm |
| Staleness | `max_head_offpolicyness: 1` | Round-1 setting. AReaL bounds staleness by η and adds the decoupled objective to tolerate larger η [[AReaL](#references), Sec. 5.1–5.2]. η = 1 keeps B0, which has no decoupled loss, close to on-policy while still asynchronous |

## Arms

| Arm | Consistency mode | Mismatch correction | Purpose |
| --- | --- | --- | --- |
| B0 | off (native, fused kernels) | none: `use_decoupled_loss: false` | Reference curves |
| B0+ | off (native, fused kernels) | decoupled loss with the behavior weight truncated at 2.0 (`rejection_sampling: {level: token, action: clamp, metric: ratio, upper: 2.0}`) | The correction users already have: [truncated importance sampling](https://fengyao.notion.site/off-policy-rl) via AReaL's [decoupled PPO](#references) |
| B1 | strict, G1–G5 on both sides | none, as B0 | Effect of strict consistency |
| B2 | relaxed, preset `relaxed-dense-v0` (task 14) | none, as B0 | Quality–cost trade-off |

- **B0+ correction.** AReaL's decoupled loss weights each token by
  π_prox/π_behav, the recomputed training probability over the rollout
  probability [[AReaL](#references), Eq. 5]. It corrects both policy lag and
  numerical mismatch. AReaL's `rejection_sampling` with `action: clamp`
  truncates this weight. That is truncated importance sampling with
  cap C = 2.0.
- **Alternative B0+ setting.** AReaL's shipped math examples use the older
  behavior-weight cap instead: `action: mask` at `upper: 5.0`. It drops tokens
  rather than truncating their weight. Which one to use is open question Q3.
- **B1 and B2 keep B0's loss**, so the only difference from B0 is the
  operator implementation.
- **Strict still recomputes logp** so the loss inputs stay matched. Skipping
  the recompute in strict is a task-22 optimization and is not measured here.
- **B2 needs `relaxed-dense-v0`.** Pilot b waits for task 14 to publish that
  preset. A B2 run that falls back on any group is marked as deviating from
  the preset.

## Evaluation

- **Cadence.** Evaluate at step 0 and then every 10 training steps. A 300-step
  run therefore has 31 evaluations. Step 0 is the same checkpoint for every
  arm and seed, so it is evaluated once and shared.
- **Offline, one engine.** Every arm saves an HF checkpoint at each eval step.
  All checkpoints of a comparison are then evaluated by one native vLLM engine
  at a fixed revision, on fixed hardware. The evaluation then does not depend
  on the arm's kernels, and eval time does not count towards an arm's
  wall-clock.
  - The eval hardware may differ from the training hardware, e.g. B200, but it
    must be the same for every checkpoint in a comparison.
  - Checkpoints are deleted after evaluation, except every 50th step and the
    final one.
- **Sampling.** Temperature 1.0, top-p 0.7, up to 8,192 new tokens, eval
  seed 0. This follows DAPO's AIME evaluation [[DAPO](#references), Sec. 4.1]
  and matches the training length.
- **Per-eval reporting:** score, standard deviation over samples, mean
  response length and truncation rate.

## Targets

Targets are pre-registered as a rule, not as numbers guessed before any
Qwen3-8B-Base curve on this task exists:

1. **Starting score.** s₀ is the step-0 score.
2. **B0 final score.** S_B0 is the mean of B0's last 3 evaluations, at steps
   280, 290 and 300 in pilot a.
3. **Target.** T = s₀ + 0.8 × (S_B0 − s₀).
4. **Minimum gain.** If S_B0 − s₀ < 5 points on MATH500 (3.3 on AIME), the
   task is uninformative at this budget. The pilot summary says so, and the
   protocol is revised before any further run.
5. **Freezing.** After pilot a, the numeric targets for MATH500 and AIME 2024
   are written into `targets.frozen_targets` and `status` becomes `accepted`,
   both before the full comparison starts. Full-comparison seeds do not
   recompute the target, so a B0 seed may also miss it. Such seeds are
   reported.

**Why 80% of B0's gain.** The last part of an RL curve is flat and noisy, so
the first crossing of the plateau itself is mostly noise. At 80% the curve is
still rising. Arms can then be compared on when they get most of the way
there, which is the user-visible question.

## Score margin

The score margin is the largest drop in final score, against B0, that still
counts as "same quality". The final score is the mean of the last 3
evaluations.

| Benchmark | Margin | Eval sampling noise (worst case, p = 0.5 for every problem) |
| --- | --- | --- |
| MATH500 avg@4 | 2.0 points | SE ≤ 1.1 points per eval; ≤ 1.6 points for a difference of two arms |
| AIME 2024 avg@32 | 3.3 points (one problem) | SE ≤ 1.6 points per eval; ≤ 2.3 points for a difference |

The margins sit just above the noise of one evaluation and are smaller than
gains that matter in practice. Averaging three evaluations reduces the eval
noise further. Variation between training seeds is larger than eval noise,
which is why only the multi-seed comparison draws conclusions.

## Time-to-target

**Rule.** An arm reaches the target at the **first evaluation that starts a run
of 3 consecutive evaluations at or above the target**. With a 10-step cadence,
the score must hold for 20 further steps. A single lucky evaluation does not
count.

- **Steps-to-target** is that evaluation's step.
- **Time-to-target** is the wall-clock from launch to the end of that step,
  minus the time spent in in-run evaluation and checkpoint saving (AReaL's
  `timeperf/eval` and `timeperf/save`). The checkpoint saves exist only
  because of this protocol's evaluation, so they are not charged to the arm.
  Startup is included, and is also reported on its own. Offline evaluation
  never counts.
- **GPU-hours-to-target** = 8 GPUs × time-to-target. All arms use the same
  layout, so the two rank arms identically. Both are reported so later
  layouts can differ.
- **Tokens-to-target** is the number of generated tokens up to that step.
- **Censoring.** A run that never satisfies the rule, including a crossing too
  close to the end to be confirmed, is censored: it did not reach the target.
  Censored runs stay in every table.

## Budgets

| Phase | Arms | Mode | Steps | Seeds |
| --- | --- | --- | ---: | --- |
| Pilot a (task 18) | B0, B1 | async | 300 | 1 |
| Pilot b (task 19) | B2 | async | 300 | 1 |
| Full comparison (task 20) | B0, B0+, selected arms | async | 300 | 1, 2, 3, paired |
| Sync control (task 20) | B0, selected arms | sync (`max_head_offpolicyness: 0`) | 150 | 1 |

- **Pairing.** "Paired" means every arm runs every seed. The seed fixes the
  data order and the rollout sampling seed, so seed n of each arm sees the
  same prompts in the same order.
- **Pilot b** can run alongside pilot a once `relaxed-dense-v0` exists. It
  uses the same budget and seed.
- **Extending the full comparison.** If B0 in pilot a first reaches its target
  after step 240 (80% of the budget), the full comparison runs 500 steps
  instead. The target is still taken from pilot a.

**Cost estimate.** Each arm generates 300 × 256 = 76,800 responses, about
115–230 M tokens at a mean length of 1,500–3,000 tokens. Round 1 measured a
coarse median of about 7,300 generated tokens/s for one TP4 vLLM engine on
short GSM8K answers. At 7,000–10,000 tokens/s that is roughly 3–9 h of
generation per arm, before strict's rollout overhead.

Before pilot a, a 20-step B0 calibration run, which counts for nothing else,
projects the 300-step wall-clock. If the projection exceeds 16 h, the
protocol is revised to 6,144 max new tokens (next minor version) before any
pilot run.

## Matched controls and staleness

**Matched across arms:**

- checkpoint, data order and splits, reward and grader;
- algorithm and hyperparameters, rollout and eval sampling, optimizer,
  effective batch;
- staleness setting;
- hardware and layout, and software revisions (AReaL, RL-Kernel, vLLM,
  Megatron, Transformer Engine);
- CUDA graph mode.

The validator rejects arm overrides outside the mismatch-correction keys.

**Realized staleness.** Strict's slower rollout changes how rollout and
training overlap, so realized staleness can differ even at the same
`max_head_offpolicyness`. Every run reports, per step and in total:

- the fraction of tokens at version lag 0, at lag 1 and at lag 2 or more;
- the mean and maximum lag.

If the lag-0 fraction of an arm differs from B0's by more than 10 points, the
summary flags staleness as a possible confounder.

**Online decomposition (task 13).** Importance-ratio deviation is reported
side by side, never subtracted: `same_version_ratio_abs_dev` (same-version
training vs rollout tokens) and `stale_ratio_abs_dev` (stale tokens). The
stale metric can be smaller than the same-version one, so their difference
is not a decomposition. Under strict alignment the same-version deviation
is 0; the stale metric is pure policy lag only when B1 passes the strict
consistency gate. If the gate fails or is not measured, the report does not
attribute the stale deviation to policy lag alone and marks the interpretation
as unverified. Under the native regime it mixes policy lag with numerical
mismatch. Policy lag is never counted as numerical error. Non-finite metric
values are kept as flags, never read as numbers.

`configs/integrations/orchestrators/areal/protocol_v0.yaml` (`reporting.per_step`)
remains frozen at `v0.1.0` with the legacy placeholder names
(`ratio_deviation_numeric`, `ratio_deviation_policy_lag`), which `report.py` and
`pilot_a_report.py` expose as `same_version_ratio_abs_dev` and
`stale_ratio_abs_dev` so Native runs are not misread as pure policy lag, and
Strict runs are only interpreted that way when the strict consistency gate
passes.

**Failed runs.** A crashed run may be rerun once with the same seed. Both runs
are reported.

## Stability

Stability is reported per run as event counts:

- non-finite loss or gradient;
- gradient norm above 10× the median of the previous 20 steps;
- entropy below 10% of its step-1 value;
- training accuracy dropping by 0.2 or more within 10 steps;
- crash or restart.

## Reporting

- **Curves.** Plot every metric against steps, generated tokens, wall-clock
  and GPU-hours separately. Fewer steps do not imply less time.
- **Per step:**
  - training reward, entropy, gradient norm, clip fraction;
  - behavior-weight clamp fraction (B0+);
  - same-version mismatch rate, plus `same_version_ratio_abs_dev` and
    `stale_ratio_abs_dev` side by side (never subtracted; see task 13);
  - time per step and for rollout, training, recompute and weight update.
- **Summary table.** Task 21 fills the roadmap's summary table with
  per-mode values:
  - quality at a fixed budget, at both 300 steps and B0's 300-step
    wall-clock;
  - steps-, time- and GPU-hours-to-target;
  - stability;
  - step time vs native.
- **Negative results.** Runs that do not reach the target, and negative
  results, are reported.

## Success criterion

An RL-Kernel arm is **worthwhile** if, in the full comparison over seeds
1, 2 and 3, all three of these hold:

1. **Non-inferior.** The mean over seeds of the paired difference in final
   score (arm − B0, MATH500) is at least −2.0 points, and no single seed is
   below −4.0 points. The AIME 2024 margin, 3.3 points, applies the same way.
2. **Faster.**
   - The geometric mean over seeds of the paired time-to-target ratio
     (arm / B0) is at most 0.95.
   - The arm is faster in at least 2 of the 3 seeds.
   - A censored arm seed counts as slower. A seed where only B0 is censored
     counts as faster. A seed where both are censored is excluded from the
     ratio and reported.
3. **Reaches the target** in at least as many seeds as B0.

A higher final score is a bonus, not a requirement. **Fewer steps alone are
not enough.**

## Pilot decision table

A single-seed pilot only selects which arms to confirm. For each RL-Kernel arm,
against B0 at seed 1:

- **within margin:** final score ≥ B0's − 2.0 points (MATH500);
- **faster in time:** time-to-target ratio ≤ 0.95;
- **fewer steps:** steps-to-target ratio ≤ 0.90, i.e. at least one evaluation
  interval earlier when B0 reaches the target around step 100 or later.

| Pilot outcome (checked in this order) | Next step |
| --- | --- |
| Strict takes fewer steps but is not faster in time, and relaxed is within margin and faster | Confirm relaxed first; strict stays the reference |
| An arm is within margin and faster in time | Confirm it with multiple seeds (task 20); finalize presets |
| An arm within margin takes fewer steps, but no arm is faster in time | Prioritize task 22, then confirm |
| No arm is faster in time, or every arm is outside the margin | Run seeds 2 and 3 for B0 and the most promising arm before concluding. If confirmed on Dense, move to longer sequences or MoE. If still none, report it and position strict as a reproducibility and diagnosis tool |

`classify_pilot_outcome` in the protocol module implements this table. Pilot
results are published in #872 even if work stops after the pilots.

## Break-even from round 1

The H100 2 × 4 re-run of the round-1 prototype (hihaluemen/RL-Kernel#1)
measured strict against a native baseline with fused RoPE and CUDA graphs on
both sides. These were 10-step GSM8K runs, so they measure cost only, not
quality.

| Ratio, strict / fused native | Sync | Async |
| --- | ---: | ---: |
| Actor train time | 1.27× (6.85 s / 5.41 s) | 1.29× (6.91 s / 5.38 s) |
| End-to-end step time | 1.19× (26.16 s / 21.98 s) | 1.27× (20.90 s / 16.52 s) |
| Steps strict must save to match native wall-clock | 16% | 21% |

- **Break-even.** An arm with step-time ratio r needs 1 − 1/r fewer steps
  just to break even on wall-clock. This is why the pilot needs both the
  steps and the time ratio, and why relaxed enters early.
- **Async is rollout-bound,** so the async ratio applies to the pilots.
- **DAPO answers are longer than GSM8K answers.** That shifts more time into
  rollout. The pilots replace these numbers with their own measured step
  times.
- **Mismatch.** In the round-1 async runs, native had 64% of same-version
  tokens with different training and rollout logp (83,318 of 129,391).
  Strict had none.

## Open questions for maintainers

- **Q1.** Qwen3-8B-Base (proposed) or post-trained Qwen3-8B in non-thinking
  mode?
- **Q2.** Is H100 the pilot hardware? The strict GEMM and RoPE paths are
  SM90-only today. This question was already asked in #872.
- **Q3.** For B0+: TIS clamp at 2.0 (proposed), or AReaL's shipped mask at
  5.0?
- **Q4.** Is 80% of B0's gain the right target, with a 2.0-point MATH500
  margin and 3 consecutive evaluations?
- **Q5.** Should evaluation be offline with one native engine (proposed), or
  run in-process by AReaL's evaluator with each arm's own kernels?

## References

- **[DAPO]** Q. Yu et al., *DAPO: An Open-Source LLM Reinforcement Learning
  System at Scale*, [arXiv:2503.14476](https://arxiv.org/abs/2503.14476).
  - Sec. 2.3: no KL term.
  - Sec. 3.2–3.5: dynamic sampling, token-level loss, overlong shaping,
    dataset.
  - Sec. 4.1: lr 1e-6 with warm-up; 512 prompts × 16 responses; clip
    0.2 / 0.28; 16,384 + 4,096 tokens; AIME avg@32 at temperature 1.0,
    top-p 0.7.
  - Eq. 7: ±1 reward.
- **[AReaL]** W. Fu et al., *AReaL: A Large-Scale Asynchronous Reinforcement
  Learning System for Language Reasoning*,
  [arXiv:2505.24298](https://arxiv.org/abs/2505.24298).
  - Sec. 5.1: staleness η.
  - Sec. 5.2, Eq. 5: decoupled PPO objective.
  - Table 1: 32 samples per question, average pass@1.
- **[AReaL configs]** areal-project/AReaL at
  [`b7ae403`](https://github.com/areal-project/AReaL/tree/b7ae4034740756fbc6f97e7ac8896e8495de55d0):
  - `examples/cpu_staged_offload/dapo-math_grpo_cpu_staged.yaml`;
  - `examples/math/boba_grpo.yaml`;
  - `areal/api/cli_args.py`: `RejectionSamplingConfig`,
    `use_decoupled_loss`, `max_head_offpolicyness`.
- **[TIS]** F. Yao et al., *Your Efficient RL Framework Secretly Brings You
  Off-Policy RL Training*, <https://fengyao.notion.site/off-policy-rl>.
- **Roadmap.** [RL-Align/RL-Kernel#872](https://github.com/RL-Align/RL-Kernel/issues/872),
  sections 5 and 7.
