# Qwen3-Next: the strict path against community mitigations of the train-rollout gap, multi-step GRPO (B200)

This is RFC #428's baseline C. It runs the same multi-step GRPO loop on Qwen3-Next-80B-A3B-Instruct six ways:
- the stock stack (stock vLLM rollout, stock VIME / Megatron trainer) on its own;
- the stock stack with one of four community mitigations of the train-rollout logprob gap;
- the strict path, whose train and rollout logprobs are equal bit for bit.

For each arm it records the gap, the training run (reward, gradient norm, corrected tokens, stability) and the time per step.

**Status: round 1, one seed (seed 0), B200 only.** Round 1 is the reduced plan: 50 steps per stock arm and 8 strict steps.

[Download raw results (ZIP)](https://github.com/fusheng-ji/RL-Kernel/releases/download/qwen3-next-rfc428-evidence/qwen3-next-mitigation-b200.zip). ZIP SHA-256: `4c3dc486fc2836b126ac9134fa45944a8890296f0754f3ffaf2a59a0d3818a3d`. It holds every arm's per-step records, per-token logprobs and logs, the l2 chain results of both harness commits, and the question pool.

## Results at a glance

| Arm | Steps | Mean \|Δ logprob\| per token | p99 \|Δ\| | Bit-identical tokens | Skipped updates | Reward, last 10 steps | Median step |
|---|---:|---:|---:|---:|---:|---:|---:|
| s0 stock BF16 | 50 | 0.0176 | 0.256 | 37.0% | 0 | 0.822 | 72.0 s |
| s1 + TIS (C = 2) | 50 | 0.0178 | 0.256 | 36.9% | 0 | 0.825 | 71.1 s |
| s2 + IcePop [0.5, 2] | 50 | 0.0175 | 0.255 | 37.2% | 0 | 0.853 | 75.3 s |
| s3 + R3 routing replay | 50 | 0.0083 | 0.134 | 41.8% | 0 | 0.891 | 71.7 s |
| s4 FP16 rollout and trainer | 50 | 0.0071 | 0.126 | 45.0% | 4 | 0.941 | 70.6 s |
| strict | 8 | **0** | **0** | **100%** | 0 | 0.648 (steps 0-7) | 3196 s |

\|Δ logprob\| is the trainer's logprob minus the rollout engine's, for the sampled token, at the weights that generated it. Means are over steps; each step's value is the mean over its tokens. The reward column is not a comparison of the arms (see "What the reward does and does not show" below).

- **TIS and IcePop do not change the gap.** They reweight or mask tokens in the loss; the logprobs they correct are as far apart as in s0 (0.0175-0.0178). They acted on very few tokens: TIS clipped 0.016% of tokens, IcePop masked 0.049%.
- **R3 halves the gap.** At the steps where both were measured, the same tokens at the same weights give 0.0078-0.0098 with replay and 0.016-0.019 without. Without replay the trainer picks the same top-10 expert set as the rollout for 75-76% of token-layer pairs.
- **FP16 has the smallest stock gap (0.0071)**, at the cost of 4 skipped updates (steps 1, 2, 8 and 18) while the loss scale settled from 2^16 to 2^13. Two bugs in the stock FP16 path had to be fixed first (see "Stock-stack problems found" below).
- **Strict has no gap**: 138,803 tokens over 8 steps, every one bit-identical, every step. It costs 45× the time of a stock step, almost all of it in the strict actor's training phase.
- **No arm became unstable** in 50 steps: no non-finite gradient outside FP16's skipped steps, no gradient-norm spike, no gradient norm above the clip threshold of 1.0.

## Charts

![Train-rollout gap per step](https://github.com/fusheng-ji/RL-Kernel/blob/dc2cac84bbd55ed0fd69c63cc0594848cb43d91c/pending/qwen3-next-mitigation/mitigation-gap.png?raw=1)

- **Left and right:** the three BF16 arms without routing replay sit together near 0.018 (mean) and 0.25 (p99); R3 and FP16 sit together about half as high.
- **Middle:** strict is bit-identical on every token. The stock arms are bit-identical on 30-58% of tokens; the share grows over training for every stock arm.

![Reward, gradient norm, corrected tokens](https://github.com/fusheng-ji/RL-Kernel/blob/dc2cac84bbd55ed0fd69c63cc0594848cb43d91c/pending/qwen3-next-mitigation/mitigation-training.png?raw=1)

![R3: routing agreement and the gap with and without replay](https://github.com/fusheng-ji/RL-Kernel/blob/dc2cac84bbd55ed0fd69c63cc0594848cb43d91c/pending/qwen3-next-mitigation/mitigation-r3.png?raw=1)

The R3 arm also scores every fifth step without replay (steps 0, 10, 20, 30, 40), on the same tokens and weights, so the right panel isolates what replay does.

![Median time per step by phase](https://github.com/fusheng-ji/RL-Kernel/blob/dc2cac84bbd55ed0fd69c63cc0594848cb43d91c/pending/qwen3-next-mitigation/mitigation-cost.png?raw=1)

## Setup

- **Hardware:** one node with 8 × B200 (driver 580.126.20). Trainer on GPUs 0-3, rollout engine on GPUs 4-7.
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

Every arm's reward rises, from about 0.3 at step 0 to 0.8-0.94 by the end. This is one seed on a pool that repeats each question about 3.5 times, so the rise mixes learning with memorizing the pool. The differences between the stock arms are within what one seed can show:
- **FP16** ends highest (0.941). Its responses are also shorter (384 tokens on average against 480-515) and less often truncated (9.6% against 19-24%). That points to a different trajectory, not necessarily to precision. A second seed is needed before reading anything into it.
- **TIS** starts lowest (0.52 over steps 0-7, against 0.59-0.65) on the same questions and seeds, and catches up by step 40.
- **Strict** ran only 8 steps. Over those steps its reward (0.648) is at the top of the stock arms' range (0.52-0.65).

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
| The first step whose gradient norm passes `clip_grad` fails with "Maximum number of tensors reached: 20321": clipping scales every gradient in one `multi_tensor_scale` call, and at EP4 each rank holds more than 10k expert gradient tensors. | Megatron + Transformer Engine | Clipping runs in chunks of at most 8192 tensors (scaling is per tensor, so the bits are the same). No round-1 step reached the threshold, so this path ran in unit tests only. |

## Limitations

- **One seed.** The reward differences between arms are not significant. The gap differences are: they hold on every step of 50.
- **Short runs.** 50 stock steps and 8 strict steps. The strict arm costs about 53 minutes per step.
- **Two harness commits.** s0, s3 and strict ran at `f1bf9699f`; s1, s2 and s4 at `c96afb7c0`, each on an `l2` run of its own commit. The later commit adds three things:
  - the static launcher switched off in the trainers, which changes how kernels load, not which run;
  - chunked clipping, which no step reached;
  - the FP16 fixes, which only the FP16 arm uses.
- **Not in round 1:** a second seed, longer runs, sequence-level MIS / OPSM arms, a harder dataset (DAPO-Math-17k), a higher learning rate, H100.

## Reproduce

```bash
# 1. Certify the commit (TP4 chain to l2, EP1).
python tools/validation/models/qwen3_next/qwen3_next_run.py --stage all --until l2 --ep 1 --checkpoint <ckpt> ...
# 2. Build the question pool once (stock engine on the base checkpoint).
python benchmarks/models/qwen3_next/qwen3_next_mitigation.py prefilter --run <l2 run> --out <dir> --qa <gsm8k qa.jsonl>
# 3. One arm per node.
python benchmarks/models/qwen3_next/qwen3_next_mitigation.py run --run <l2 run> --out <dir> --qa <qa> --pool <dir>/pool.json \
    --arm {s0,s1_tis,s2_icepop,s3_r3,s4_fp16,strict} --steps 50 --seed 0   # strict: --steps 8 --require-zero-gap
# 4. Charts.
python benchmarks/models/qwen3_next/plot_qwen3_next_mitigation.py --out <charts> <arm>/report.json ...
```
