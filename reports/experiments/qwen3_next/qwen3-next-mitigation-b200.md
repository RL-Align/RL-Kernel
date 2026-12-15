# Qwen3-Next: the strict path against community mitigations of the train-rollout gap, multi-step GRPO (B200)

This is RFC #428's baseline C. It runs the same multi-step GRPO loop on Qwen3-Next-80B-A3B-Instruct six ways:
- the stock stack (stock vLLM rollout, stock VIME / Megatron trainer) on its own;
- the stock stack with one of four community mitigations of the train-rollout logprob gap;
- the strict path, whose train and rollout logprobs are equal bit for bit.

For each arm it records the gap, the training run (reward, gradient norm, corrected tokens, stability) and the time per step.

**Status: B200 training runs for the five stock arms with two seeds (0 and 1), 50 steps each; strict with one seed and 8 steps. A forward-only gap measurement on both B200 and H100.** The training runs are the reduced plan: strict ran 8 steps and seed 0 only. The forward-only measurement (see "Forward-only gap on H100 and B200") exists because a stock trainer GPU holds 118-130 GiB, which does not fit an H100's 80 GB, so the training loop cannot run there.

[Download raw results (ZIP)](https://github.com/fusheng-ji/RL-Kernel/releases/download/qwen3-next-rfc428-evidence/qwen3-next-mitigation-b200.zip). ZIP SHA-256: `8642bd2fa75f042310ad9d1d3e05554c9f4b830e5731c764613d3c501b0ffd4d`. It holds every arm's per-step records, per-token logprobs and logs for seed 0, for seed 1 (`arms-seed1/`) and for the B200 forward-only runs (`forward-only/`, without the recorded rollouts), the l2 chain results of the four harness commits, the question pool and the charts. The H100 forward-only results are on the fork's branch `handoff/h100-qwen3-next-mitigation-c-results-20261213` (commit `944f42db7`).

## Results at a glance

### Seed 0

| Arm | Steps | Mean \|Δ logprob\| per token | p99 \|Δ\| | Bit-identical tokens | Skipped updates | Reward, last 10 steps | Median step |
|---|---:|---:|---:|---:|---:|---:|---:|
| s0 stock BF16 | 50 | 0.0176 | 0.256 | 37.0% | 0 | 0.822 | 72.0 s |
| s1 + TIS (C = 2) | 50 | 0.0178 | 0.256 | 36.9% | 0 | 0.825 | 71.1 s |
| s2 + IcePop [0.5, 2] | 50 | 0.0175 | 0.255 | 37.2% | 0 | 0.853 | 75.3 s |
| s3 + R3 routing replay | 50 | 0.0083 | 0.134 | 41.8% | 0 | 0.891 | 71.7 s |
| s4 FP16 rollout and trainer | 50 | 0.0071 | 0.126 | 45.0% | 4 | 0.941 | 70.6 s |
| strict | 8 | **0** | **0** | **100%** | 0 | 0.648 (steps 0-7) | 3196 s |

### Seed 1

| Arm | Steps | Mean \|Δ logprob\| per token | p99 \|Δ\| | Bit-identical tokens | Skipped updates | Reward, last 10 steps | Median step |
|---|---:|---:|---:|---:|---:|---:|---:|
| s0 stock BF16 | 50 | 0.0175 | 0.258 | 37.6% | 0 | 0.844 | 71.6 s |
| s1 + TIS (C = 2) | 50 | 0.0175 | 0.250 | 36.8% | 0 | 0.809 | 72.5 s |
| s2 + IcePop [0.5, 2] | 50 | 0.0170 | 0.248 | 37.6% | 0 | 0.850 | 72.4 s |
| s3 + R3 routing replay | 50 | 0.0083 | 0.134 | 42.4% | 0 | 0.853 | 70.9 s |
| s4 FP16 rollout and trainer | 50 | 0.0082 | 0.131 | 39.0% | 4 | 0.887 | 71.5 s |

Seed 1 reruns the five stock arms with another sampling seed (so other samples for the same questions and a different question order), at harness commit `c96afb7c0`, on a `l2` chain run of that commit. Strict was not rerun: its 8 steps took about 7 hours, and 16 would exceed the 12 hour job limit.

\|Δ logprob\| is the trainer's logprob minus the rollout engine's, for the sampled token, at the weights that generated it. Means are over steps; each step's value is the mean over its tokens. The reward column is not a comparison of the arms (see "What the reward does and does not show" below).

- **TIS and IcePop do not change the gap, in both seeds.** They reweight or mask tokens in the loss; the logprobs they correct are as far apart as in s0 (0.0175-0.0178 in seed 0, 0.0170-0.0175 in seed 1). They acted on very few tokens: TIS clipped 0.016% of tokens (seed 1: 0.013%), IcePop masked 0.049% (seed 1: 0.042%).
- **R3 halves the gap, in both seeds.** At the steps where both were measured, the same tokens at the same weights give 0.0078-0.0098 with replay and 0.016-0.019 without (seed 1: 0.0084-0.0094 and 0.0176-0.0184, at steps 0, 10, 20, 30 and 40). Without replay the trainer picks the same top-10 expert set as the rollout for 75-76% of token-layer pairs.
- **FP16 has a smaller gap than s0 in both seeds, but the size differs**: 0.0071 in seed 0 and 0.0082 in seed 1 (R3's level, 0.0083). In both seeds it skipped 4 updates (seed 0: steps 1, 2, 8 and 18; seed 1: steps 4, 5, 7 and 10) while the loss scale settled from 2^16. Two bugs in the stock FP16 path had to be fixed first (see "Stock-stack problems found" below). Its bit-identical share is 45.0% in seed 0 and 39.0% in seed 1.
- **Strict has no gap**: 138,803 tokens over 8 steps, every one bit-identical, every step. It costs 45× the time of a stock step, almost all of it in the strict actor's training phase.
- **No arm became unstable** in 50 steps and two seeds: no non-finite gradient outside FP16's skipped steps, no gradient-norm spike. One step went over the clip threshold of 1.0: seed 1's s3 at step 10 (gradient norm 1.036). The run clipped it and finished (see "Limitations").

## Charts

The charts below show seed 0. The same three charts for seed 1:

![Seed 1: train-rollout gap per step](https://github.com/fusheng-ji/RL-Kernel/blob/ec55fb3d22a50533bda42a46468a2e0499858c78/pending/qwen3-next-mitigation/mitigation-gap-seed1.png?raw=1)

![Seed 1: reward, gradient norm, corrected tokens](https://github.com/fusheng-ji/RL-Kernel/blob/ec55fb3d22a50533bda42a46468a2e0499858c78/pending/qwen3-next-mitigation/mitigation-training-seed1.png?raw=1)

![Seed 1: R3 routing agreement and the gap with and without replay](https://github.com/fusheng-ji/RL-Kernel/blob/ec55fb3d22a50533bda42a46468a2e0499858c78/pending/qwen3-next-mitigation/mitigation-r3-seed1.png?raw=1)

![Train-rollout gap per step](https://github.com/fusheng-ji/RL-Kernel/blob/45b99d41740715ff742346889fa16d3e78e55247/pending/qwen3-next-mitigation/mitigation-gap.png?raw=1)

- **Left and right:** the three BF16 arms without routing replay sit together near 0.018 (mean) and 0.25 (p99); R3 and FP16 sit together about half as high.
- **Middle:** strict is bit-identical on every token. The stock arms are bit-identical on 30-58% of tokens; the share grows over training for every stock arm.

![Reward, gradient norm, corrected tokens](https://github.com/fusheng-ji/RL-Kernel/blob/45b99d41740715ff742346889fa16d3e78e55247/pending/qwen3-next-mitigation/mitigation-training.png?raw=1)

![R3: routing agreement and the gap with and without replay](https://github.com/fusheng-ji/RL-Kernel/blob/45b99d41740715ff742346889fa16d3e78e55247/pending/qwen3-next-mitigation/mitigation-r3.png?raw=1)

The R3 arm also scores every fifth step without replay (steps 0, 10, 20, 30, 40), on the same tokens and weights, so the right panel isolates what replay does.

![Median time per step by phase](https://github.com/fusheng-ji/RL-Kernel/blob/45b99d41740715ff742346889fa16d3e78e55247/pending/qwen3-next-mitigation/mitigation-cost.png?raw=1)

## Setup

- **Hardware:** one node with 8 × B200 (driver 580.126.20). Trainer on GPUs 0-3, rollout engine on GPUs 4-7. The H100 forward-only run used one node with 4 × H100, engine and trainer one after the other on the same four GPUs.
- **Software:** torch 2.13.0+cu130, vLLM 0.30.0, Megatron-core at `1dcf0daf`, VIME at `6c031690`.
- **Checkpoint:** `Qwen/Qwen3-Next-80B-A3B-Instruct` revision `9c7f2fbe84465e40164a94cc16cd30b6999b0cc7`.
- **Layouts:** the stock trainer runs VIME's own Qwen3-Next layout, TP2 with sequence parallel, EP4, DP2. The strict trainer runs the certified TP4 / EP1 profile. Both rollout engines run TP4.
- **Certification:** each harness commit first passed the TP4 chain to `l2` in the same environment, and every arm checked that weight sync leaves the engine's parameters bit-identical to the trainer's before step 0.

### Protocol (identical for every arm)

| | |
|---|---|
| Algorithm | GRPO, 4 samples per prompt, group-normalized advantages, one optimizer step per rollout (on-policy) |
| Optimizer | Adam, lr 1e-6 constant, weight decay 0.1, clip_grad 1.0, CPU-offloaded |
| Data | GSM8K test, filtered to questions the base model solves sometimes but not always: 114 questions |
| Per step | 8 questions × 4 samples, temperature 1.0, at most 768 response tokens |
| Reward | 1 if the last boxed number equals the answer, else 0; truncated responses score 0 |
| Schedule | deterministic per seed: the same questions, in the same order, with the same sampling seeds, in every arm |

The pool is smaller than planned (about 150): 50 steps × 8 questions draw 400 questions, so every question returns about 3.5 times.

### Arms

| Arm | What changes from s0 | Implementation used |
|---|---|---|
| s0 | — | stock vLLM BF16 rollout, stock VIME / Megatron BF16 trainer |
| s1 | token-level truncated importance sampling, w = min(π_train / π_rollout, 2) | VIME `vanilla_tis_function` (`--use-tis --tis-clip 2 --tis-clip-low 0`) |
| s2 | IcePop: tokens whose ratio falls outside [0.5, 2] get weight 0 | VIME `icepop_function` |
| s3 | R3: the trainer replays the experts the rollout engine chose | vLLM `routed_experts` + Megatron's own `RouterReplay` |
| s4 | FP16 rollout and FP16 trainer, dynamic loss scaling from 2^16 | vLLM `dtype=float16`, Megatron `--fp16` |
| strict | the strict engine and the strict actor | the certified RL-Kernel providers |

No arm adds a new algorithm: each switches on what VIME, Megatron or vLLM already ship. The harness wires R3 because stock VIME's replay needs a Megatron patch this Megatron does not have; Megatron's own `RouterReplay` does the same job.

## What the reward does and does not show

Every arm's reward rises, from about 0.3 at step 0 to 0.8-0.94 by the end. Each seed is one run on a pool that repeats each question about 3.5 times, so the rise mixes learning with memorizing the pool. The differences between the stock arms are within what two seeds can show:
- **FP16** ends highest in both seeds (0.941 and 0.887), but its lead shrinks from 0.05-0.12 in seed 0 to 0.03-0.08 in seed 1 (the others end at 0.809-0.853). Its responses are shorter in both seeds (seed 0: 384 tokens on average against 480-515; seed 1: 450 against 475-496) and less often truncated (9.6% against 19-24%; seed 1: 14.8% against 20-22%). That points to a different trajectory, not necessarily to precision. Two seeds do not settle it.
- **TIS** started lowest in seed 0 (0.52 over steps 0-7, against 0.59-0.65) and caught up by step 40. It did not in seed 1 (0.617 over steps 0-7, against 0.613-0.648), so the slow start was not a property of TIS.
- **Strict** ran only 8 steps, in seed 0. Over those steps its reward (0.648) is at the top of the stock arms' range (0.52-0.65).

## Forward-only gap on H100 and B200

A stock trainer GPU holds 118-130 GiB, so the training loop cannot run on an 80 GB H100. The harness therefore has a **forward-only** mode (`--forward-only`) that measures the gap without training. It samples 8 steps of 32 responses (8 questions × 4 samples) from the **base checkpoint**, scores the same tokens with the trainer (old logprob), and stops: no advantages, backward, optimizer step or weight sync. The weights never change. TIS and IcePop only change the loss, so in this mode they equal s0 and are not run.

An H100 node has four GPUs, so the engine and the trainer cannot sit side by side. Each arm runs in two phases on the same GPUs 0-3: the engine alone generates and a CPU process records every step's reply; then the engine is gone and the trainer (4 ranks, the same layouts as in the training runs: TP2 / SP / EP4 / DP2 for the stock arms, TP4 / EP1 for strict) reads the recorded replies back. A recorded reply is looked up by a hash of the request, so a different schedule fails instead of being replayed. Both runs below ran this way on the same commit (`0ab022199`; the B200 s0, s4 and strict runs at `4babb5c10`, which lacks only a routing-replay cleanup in the R3 branch). Seed 0, the same schedule on both. Means are over the 8 steps.

| Arm | B200 mean \|Δ\| | B200 p99 | B200 bit-identical | H100 mean \|Δ\| | H100 p99 | H100 bit-identical |
|---|---:|---:|---:|---:|---:|---:|
| s0 stock BF16 | 0.0184 | 0.252 | 34.4% | 0.0182 | 0.246 | 34.2% |
| s3 + R3 routing replay | 0.0092 | 0.136 | 38.2% | 0.0090 | 0.133 | 38.3% |
| s4 FP16 | 0.0086 | 0.129 | 34.8% | 0.0086 | 0.128 | 34.7% |
| strict | **0** | **0** | **100%** | **0** | **0** | **100%** |

About 143,000-146,000 tokens per stock arm and 139,316 for strict, on both.

- **The gap is the same on H100 and B200 to the second digit**, for the three stock arms and in the same order: R3 and FP16 at about half of s0.
- **Strict is bit-identical on H100 too**, on every token of every step (8 of 8 steps at bitwise fraction 1.0). The run would have stopped at the first step that was not (`--require-zero-gap`).
- **Strict's rollout is the same on both GPUs.** The sampled tokens, the rollout logprobs, the trainer logprobs and the rewards in all 8 steps are equal between the B200 and the H100 runs, compared as recorded values.
- **R3 routing:** without replay, the top-10 expert set is identical for 75.6% of tokens on H100 (B200: 75.5%) and 97.3% of the shared experts agree (97.3%). The gap without replay is 0.0181 (0.0183) against 0.0090 (0.0092) with replay. The R3 arm scores every step both ways here.
- **Memory:** a trainer GPU peaks at 42.8-43.0 GiB reserved for the stock arms and 39.5 GiB for strict, on both. The B200 runs capped a GPU at 74 GiB to show the fit; the cap does not cover the engine phase, which fits an 80 GB H100 because the H100 run completed.
- **Time:** the H100 run took 181 minutes for the whole script: build 1.5 min, chain to `l2` 85 min, then 10 min (s0), 11 min (s3), 10 min (s4) and 62 min (strict). The B200 total was about 2.7 hours.

Raw results of the H100 run are on the fork's branch `handoff/h100-qwen3-next-mitigation-c-results-20261213`.

## Cost

| Arm | Rollout | Old logprob | Train step | of which optimizer | Weight sync | Step |
|---|---:|---:|---:|---:|---:|---:|
| s0 | 4.1 s | 5.6 s | 44.1 s | 24.3 s | 15.6 s | 72.0 s |
| strict | 219 s | 30 s | 2926 s | 22.0 s | 14.9 s | 3196 s |

Median over the steps after the first (the first step includes compilation). The other stock arms are within 5% of s0.

- **Strict rollout** is 53× slower than stock rollout. The strict engine runs vLLM in batch-invariant mode with RL-Kernel's strict kernels.
- **Strict training** is 66× slower; its forward + backward alone (2904 s against 20 s) is about 150× slower. The speed report (`qwen3-next-e2e-speed-b200-h100.md`) measured strict forward + backward at 544 s for 4 × 1024 tokens, about 0.13 s per token. This loop trains 17.4k response tokens per step plus the prompts, so the time here is in line with it. The cause found there: the strict GDN backward still differentiates the per-token recurrence, and the strict MoE backward loops over experts.
- **The optimizer** (CPU-offloaded Adam) and weight sync cost the same in both paths.
- **Memory:** every arm peaks at about 170 GiB reserved on a trainer GPU (of 178 GiB).

## Stock-stack problems found

The stock arms could not run until the harness worked around these. Each fix leaves the numbers of the run unchanged, except where noted.

| Problem | Where | Workaround in the harness |
|---|---|---|
| FP16 dynamic loss scaling unscales every gradient twice per step: `train_one_step` calls `optimizer.prepare_grads()`, then `optimizer.step()`, which calls it again. The applied gradient was the true one divided by the loss scale (grad norm 2e-5 against 0.7), so Adam's epsilon swamped it, and the loss scaler updated twice per step. | VIME `train_one_step` | The second call in a step returns the first call's result. Changes the FP16 arm's numbers: it is what makes FP16 train at all. |
| Megatron turns on FP32 gradient accumulation only for BF16; FP16 gradients then reach the precision-aware optimizer, whose clipping accepts FP32 or BF16 only. | Megatron argument handling | The FP16 arm sets `accumulate_allreduce_grads_in_fp32`, so it differs from s0 in dtype only. |
| vLLM's unquantized MoE picks FlashInfer TRT-LLM on B200, which takes BF16 weights only. | vLLM MoE backend choice | The FP16 engine uses vLLM's Triton MoE. |
| "CUDA driver error: file not found" while compiling, in one engine or trainer rank at random. Inductor's static CUDA launcher loads each compiled kernel back from a file, and a rank found the file gone. | PyTorch Inductor | `TORCHINDUCTOR_USE_STATIC_CUDA_LAUNCHER=0` (kernels load from memory; the same kernels run), and stock engines without AOT compile. |
| The first step whose gradient norm passes `clip_grad` fails with "Maximum number of tensors reached: 20321": clipping scales every gradient in one `multi_tensor_scale` call, and at EP4 each rank holds more than 10k expert gradient tensors. | Megatron + Transformer Engine | Clipping runs in chunks of at most 8192 tensors (scaling is per tensor, so the bits are the same). No seed-0 step reached the threshold, so this path ran in unit tests only there; in seed 1 one step did (s3 at step 10, gradient norm 1.036) and completed. |

## Limitations

- **Two seeds for the stock arms, one for strict.** The reward differences between arms are not significant. The gap differences are: they hold on every step of 50, in both seeds. Strict has seed 0 only (and its forward-only measurement, below).
- **Short runs.** 50 stock steps and 8 strict steps. The strict arm costs about 53 minutes per step.
- **Two harness commits in the training runs.** In seed 0, s0, s3 and strict ran at `f1bf9699f`; s1, s2 and s4 at `c96afb7c0`. All of seed 1 ran at `c96afb7c0`. Each ran on an `l2` run of its own commit. The later commit adds three things:
  - the static launcher switched off in the trainers, which changes how kernels load, not which run;
  - chunked clipping, which one step reached (seed 1, s3, step 10; none in seed 0);
  - the FP16 fixes, which only the FP16 arm uses.
- **Seed 1's s0 and s1 were run twice.** The first attempts of both failed before any step (a Triton compile-cache race between the four trainer ranks that share one cache directory: a `KeyError: 'cubin'` in a backward compile, and a rank missing from the first expert-parallel allgather). They were resubmitted unchanged and passed. Nothing from the failed attempts is in the tables.
- **The H100 run is forward-only**: no optimizer step, backward or weight sync, so it says nothing about training, reward, gradient norm or step time on H100.
- **Not run:** a second strict seed, longer runs, sequence-level MIS / OPSM arms, a harder dataset (DAPO-Math-17k), a higher learning rate, the training loop on H100.

## Reproduce

```bash
# 1. Certify the commit (TP4 chain to l2, EP1).
python tools/validation/models/qwen3_next/qwen3_next_run.py --stage all --until l2 --ep 1 --checkpoint <ckpt> ...
# 2. Build the question pool once (stock engine on the base checkpoint).
python benchmarks/models/qwen3_next/qwen3_next_mitigation.py prefilter --run <l2 run> --out <dir> --qa <gsm8k qa.jsonl>
# 3. One arm per node.
python benchmarks/models/qwen3_next/qwen3_next_mitigation.py run --run <l2 run> --out <dir> --qa <qa> --pool <dir>/pool.json \
    --arm {s0,s1_tis,s2_icepop,s3_r3,s4_fp16,strict} --steps 50 --seed {0,1}   # strict: --steps 8 --seed 0 --require-zero-gap
# 3b. Forward-only (one 4-GPU node, 8 steps): the engine records, then the trainer scores.
python benchmarks/models/qwen3_next/qwen3_next_mitigation.py run --run <l2 run> --out <dir> --qa <qa> --pool <dir>/pool.json \
    --arm {s0,s3_r3,s4_fp16,strict} --steps 8 --seed 0 --forward-only   # strict: add --require-zero-gap
# 4. Charts.
python benchmarks/models/qwen3_next/plot_qwen3_next_mitigation.py --out <charts> <arm>/report.json ...
```
