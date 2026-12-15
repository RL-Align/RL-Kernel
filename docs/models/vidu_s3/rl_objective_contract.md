# Vidu S3: RL objective contract (RFC #1015 row 42)

Scope: the CUDA rollout path of the released few-step Vidu S3 sampler. ROCm is not
covered. Platform of the check: CPU. Check: `rl_engine/validation/models/vidu_s3_rl_objective.py`,
tests: `tests/models/vidu_s3/test_vs3_rl_objective.py`. Depends on row 26 (strict Euler
step, `SealedNoise`, noise `Ledger`).

## 1. The sampler as released

Per decode chunk the released backbones draw one `randn([tokens, 48], fp32)` from a CPU
generator seeded once at prefill (Mini Avatar rounds it to bf16), then run the Euler
loop `for step in len(timesteps)-1 .. 1: x = x + v * (timesteps[step-1] - timesteps[step])`.
Schedules: Avatar `[0, 0.75, 0.953125, 1]` (3 steps), Editing `[0, 0.75, 1]` (2 steps).
Avatar may renoise the head once at prefill from a second generator seeded `seed + 1`.
Given the seed, the output is a deterministic function of the weights and the inputs:
there is no per-step noise in the released loop.

## 2. Admissible objectives

| Objective id | Noise law | Needs | Admissible |
| --- | --- | --- | --- |
| `reward_weighted_regression` | `none` (released sampler) | an external scalar reward per trajectory; a likelihood-free loss on recorded trajectories (reward-weighted or group-relative-weighted regression, filtered fine-tuning) | yes |
| `sde_policy_gradient` | `gaussian_step`, declared in section 4 | a per-step Gaussian transition, so a log-prob ratio / KL exists | yes, only with the law declared and recorded |
| any log-prob, KL or likelihood-ratio objective on the released sampler | `none` | a density | **no** (section 3) |

Choosing between the two is a training-design decision for the RFC owners; this contract
only fixes what each may claim.

## 3. Why no log-prob / KL on the deterministic sampler

The map from `(seed, inputs)` to the output latent is a deterministic function. The
sampled chunk latent is a point mass, so `p(x_next | x, v)` is a Dirac delta with no
density, and a log-prob, a policy ratio or a KL between two policies has no defined value.
The only randomness is the initial draw (and the head renoise); that is a fixed Gaussian
independent of the policy, so it carries no policy log-prob either. Any such metric
reported for the released sampler is a number without a definition. The check gate
`require_logprob_defined` raises unless a `gaussian_step` law is declared.

## 4. Noise law for the SDE-style variant

`NoiseLaw(kind="gaussian_step", sigma=(s_1 .. s_K), seed_offset=2)`, `K` = number of Euler steps
(3 Avatar, 2 Editing), `s_k` indexed in execution order (the first executed step is
`step = len(timesteps)-1`):

* Transition: `x_next = euler(x, v, t, s) + s_k * sqrt(t - s) * eps`, with `euler` the
  released expression of the variant (Pro: `x + (s - t) * v.float()`; Mini:
  `x + v_bf16 * (s - t)`, then the fp32 add). `eps ~ N(0, I)`, fp32, the latent's shape.
* Explicit table: `sigma` is a declared per-step table, not a formula. A time-dependent
  formula such as `sqrt(t / (1 - t))` is singular at `t = 1`, the first step of every
  released schedule.
* Generator: its own `torch.Generator('cpu')` seeded `(seed + 2) % 2**64`. Offsets 0
  (chunk noise) and 1 (head renoise) are taken by the released schedule; reusing either
  would shift every sealed draw, so the contract rejects them.
* Draw order: chunks ascend from 1; inside a chunk one draw per Euler step in execution
  order (step index descending). The draw is made at every step regardless of `s_k`,
  so the stream does not depend on the sigma values and `sigma = 0` consumes the same
  draws. Out-of-order or repeated draws raise.
* Ledger: the full per-request noise record is `renoise_avatar_head` (chunk 0, when
  used), then for each chunk `chunk_noise` followed by `sde_step_noise_s<step>` for each
  step. Every draw is recorded in the row 26 `Ledger` (dtype, shape, digest), and
  `declared_noise_schedule` + `first_ledger_mismatch` compare that record with the
  declaration.
* Deterministic limit: at `s_k = 0` the step is the released step bit for bit (the add is
  skipped; adding `0 * eps` would turn `-0.0` into `+0.0`). Checked for all four variants.
* Scoring: the transition density is `N(x_next; euler(x, v, t, s), (s_k sqrt(t-s))^2 I)`.
  It exists only for `s_k > 0`; the contract rejects `sde_policy_gradient` with a zero
  sigma.

Both strict goals still apply: the mean `euler(x, v, t, s)` and the draws must be bitwise
equal between streaming rollout and windowed replay, otherwise the density of a replayed
step differs from the rollout's.

## 5. What the trajectory evidence must record

Against `vidu_s3.trajectory_evidence/1` (row 07, in PR #1156 on the row 03/06/07 branch;
referenced here, not depended on):

* the objective id, the noise law (`kind`, `sigma` table, `seed_offset`) and the seed,
  in `meta`;
* the full noise ledger of section 4 (names, chunk, shape, dtype, digest);
* per chunk and Euler step the velocity and the latent (`video.velocity`, `video.latent`
  entries already in the schema) so the mean can be recomputed;
* the reward value is an external input referenced by id only (row 43); the evidence
  holds no reward model output.

Digests are over tensor bytes; no weights are recorded.

## 6. What the contract does not claim

* No reward model and no reward definition: rewards stay outside RL-Kernel (row 43).
* No DMD, perceptual or distillation loss.
* No claim that the SDE variant keeps the released sampler's output distribution, and no
  claim about training quality or sample quality at any `sigma`.
* No ROCm, no GPU numbers; the check is a CPU pure-function check.

## Open (not decidable from the released code)

1. The `sigma` values, and whether a score-correction drift term (as in Flow-GRPO's SDE
   form) is added to the mean. The released code has neither; they change the
   transition, not the draw order, so the ledger check does not depend on them.
2. Mini rounds the chunk's last latent to bf16 before it is read again, and the model
   reads `bf16(x)` at every step. The Gaussian density is for the fp32 step output, not
   the rounded value; whether the log-prob is scored before or after that rounding is
   undecided.
3. `vidu_s3.trajectory_evidence/1` accepts only the noise names `chunk_noise` and
   `renoise_avatar_head`; `sde_step_noise_s<step>` needs a schema extension (or a new
   schema version) before an SDE run can be published as evidence.
4. Whether Editing's per-call draw is one draw per call or per chunk in the RL setting
   follows row 26's `SealedNoise`; the check only exercises that class.
5. Which of the two objectives the campaign trains with.
