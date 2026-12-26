# QW4-47 rollout correction and raw selected-token parity

On a synthetic CUDA fixture, both corrections preserved every raw FP32
selected-token logprob. The BF16 control matched on all 68 active tokens.
Round-tripping rollout expert weights through MXFP8 changed all 68 scores
relative to the trainer, even with both corrections enabled.

## Reproduce

From the repository root with CUDA-enabled PyTorch and one visible GPU, run

```sh
python -m pytest -q tests/validation/ablation/test_rollout_correction.py \
  tests/ops/moe/test_mx_format.py tests/contracts/test_qwen4_precision_profiles.py
python -m rl_engine.validation.ablation.rollout_correction --device cuda --seed 47
python -m rl_engine.validation.ablation.rollout_correction --device cuda --seed 47 --qwen4-expert-shape
```

Use `--device cpu` for a local reference. The larger fixture streams 228 of
256 routed SwiGLU experts (top-8, hidden 2048, intermediate 512). The toy
uses top-2 of four, with both widths 64. Within each fixture all arms reuse
inputs, router choices, gate weights, expert order, a synthetic 128-way head,
teacher-forced actions and masks (eight responses of lengths 5 through 12).
The trainer and control separately evaluate the same BF16 weights. Only the
comparison arm round-trips the gate, up and down weights through the repository
E4M3 codec with one E8M0 scale per 32 input channels. Matmuls use FP32
(`highest`), as do accumulation and scoring.

## Measured CUDA results

One RTX 4090, driver 595.112.13, PyTorch 2.8.0+cu129, CUDA build 12.9,
seed 47. Both fixtures yielded byte-identical JSON on repeat in a clean
checkout of `e181919af9e13c9b516107cd57aa100905380688` on staging `ae642c06`.
All 17 focused tests passed, including six CUDA cases. The expanded command
above passed all 67 tests, including the focused suite. Every numerical
metric reproduced the earlier run on staging `52bcb866` with the initial patch.

| Fixture | BF16 mismatches | MXFP8 mismatches | First MXFP8 (response, token) | Max absolute logprob difference |
| --- | ---: | ---: | --- | ---: |
| Toy | 0/68 | 68/68 | (0, 0) | 0.07129955 |
| Qwen4 expert shape | 0/68 | 68/68 | (0, 0) | 0.03937483 |

Positions are zero-based. Each row above holds before and after every
toggle. The probe also checks each tensor against its own original bits,
so equal mutations on both sides fail. The table below compares the
Qwen4-shaped MXFP8 arm against its uncorrected trainer-logit gradient
using the L2 norm of the difference divided by the baseline L2 norm.

| Token IS | Score centering | Token-mean surrogate | Relative gradient change |
| --- | --- | ---: | ---: |
| Off | Off | -0.06892440 | 0 |
| On | Off | -0.07102186 | 1.22022% |
| Off | On | -0.06910952 | 0.16665% |
| On | On | -0.07102192 | 1.22022% |

## Why the gradients differ

The [pinned verl recipe](https://github.com/verl-project/verl/blob/64aef647d08113b2dc3643624ec916dbf025926d/examples/grpo_trainer/run_qwen3_8_flash_next_veomni.sh)
uses token-mean bypass REINFORCE. This probe fixes RL-Kernel group-normalized
advantages (groups of four) in place of the recipe's RLOO estimates.
It assumes full vocabulary support. For trainer probabilities p, fixed
sampler probabilities q and fixed action a, the score is e(a) − p.
Token IS multiplies it by a detached p(a)/q(a) capped at 2, with sampled
log ratio clamped to [−20, 20] before exponentiation. Centering subtracts
the q expectation of the score with the same cap applied per action
inside the expectation. The loss gradient multiplies this result by the
negative advantage and averages over active tokens.

Without IS the centered score is e(a) − q. When IS is active and no cap
binds, q times p/q recovers p, so centering adds zero in exact arithmetic.
This explains the near agreement of the two IS rows. A separate analytic
test uses a ratio of 13 to exercise clipping. The scalar surrogate and its
gradient are separate diagnostics because weights and centering coefficients
are detached.

This comparison isolates weight rounding. It does not exercise native MXFP8
GEMMs, partial sampler records, a checkpoint, live verl/vLLM, or ROCm.
It establishes no end-to-end strict parity or throughput result.
