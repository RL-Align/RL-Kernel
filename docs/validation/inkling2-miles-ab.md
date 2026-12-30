# Inkling 2 Mini: Miles native vs Miles + RL-Kernel strict (CUDA)

Test procedure for RFC #736 rows INK-55 (native baseline), INK-66 (CUDA BF16 paired
gate) and INK-72 (paired performance). Both arms run the same Miles GRPO recipe on the
same hardware; only the arithmetic differs. The gates themselves are unchanged
(`e2e_acceptance.validate_pair`, `performance.compare_performance`). This page adds the
step that turns a recorded run into their inputs, and one summary over both arms.

## Arms

| | A: Miles native | B: Miles + RL-Kernel strict |
| --- | --- | --- |
| Trainer | TorchTitan FSDP2, EP8 | same, with the strict WS1/WS2 binding |
| Rollout | SGLang TP1, one engine per GPU | same, with the strict binding |
| Weights | Miles BF16 converter output | same files (same `checkpoint_sha256`) |
| Recipe | `scripts/run_inkling2_mini.py` | same file and arguments; strict only by environment |
| Hardware | 8×B200, one node | same |
| Status | recorded (below) | waiting for the strict worker (INK-56) |

Recipe settings for both arms: 32 prompts × 8 samples, response length 4096, Adam
lr 1e-6, eps-clip 0.2/0.28, KL and entropy coefficients 0, dapo-math-17k. Each run
adds `--dump-details` (consistency counts) and keeps the `nvidia-smi` and SGLang
metric samplers running (memory and latency).

## Runs per arm

1. Two clean 10-step runs: performance and the run-to-run noise line. Step 0 is warm-up.
2. One 100-step run with `--dump-details`: per-step selected-token counts for the gate.

## Collect and gate

```bash
python -m rl_engine.validation.models.inkling2.miles_run_report <run_dir> \
  --out <reports>/native_100 --mode native --platform cuda --hardware B200 \
  --gpu-count 8 --ep 8 --miles-revision <miles> --sglang-revision <sglang> \
  --checkpoint-sha256 <digest of the BF16 tensor hashes> \
  --dataset <dapo-math-17k.jsonl> --recipe <run_inkling2_mini.py> --dump <run_dir>/dump
```

Run it once per run (`--mode strict --readback <run_dir>/readback` for arm B; no `--dump`
for the 10-step runs). `train.log` and `nvidia-smi` stamp the node's local time, while the
SGLang scrapes and the readback carry epoch seconds: on nodes that do not run on UTC, add
`--log-utc-offset` with their offset (for example `+01:00`). A strict run whose readback lines
all fall outside the step windows is refused. Then:

```bash
python -m rl_engine.validation.models.inkling2.miles_ab_summary \
  --native-e2e native_100_e2e.json --native-perf native_10a_perf.json native_10b_perf.json \
  --strict-e2e strict_100_e2e.json --strict-perf strict_10a_perf.json strict_10b_perf.json
```

Without the strict files the summary reports arm A and marks arm B pending. With
them it also runs `validate_pair` (100-step stage) and `compare_performance` per
10-step pair.

`bit_mismatches` compares the FP32 bit patterns of the rollout and trainer
selected-token logprobs, so `+0.0` vs `-0.0` counts. `value_mismatches` counts tokens
whose values differ. The strict gate uses `bit_mismatches`.

## Arm A, 8×B200

Miles `1e1d3fe8` (image `radixark/miles:inkling-2-mini`), SGLang `99f0be56`, torch
2.14.1+cu130.

| Measure | Result |
| --- | --- |
| 100 steps | complete, no NaN, no retry |
| Selected tokens over 100 steps | 50,590,074 |
| Value mismatches | 43,579,860 (86.1 %) |
| Bit mismatches | 50,590,055 (all but 19; the value-equal tokens are `±0.0` pairs) |
| Mean train/rollout abs logprob difference | 0.01441 (steps 0–9) → 0.01488 (steps 90–99); per step 0.0125–0.0179 |
| Step time, steps 1–9, two runs | 219.8 s and 223.2 s, noise 1.5 % |
| Generated tokens per second | 3,426 |
| Peak GPU memory | 139.3 GiB |

Arm A alone fails the strict criterion, as expected for native kernels; it is the
baseline B is measured against.

## Turning arm B on

Arm B launches the same `scripts/run_inkling2_mini.py` with the same arguments, so both
arms share `recipe_sha256`. Only the environment differs
(`rl_engine/integrations/common/inkling2_strict_env.py`):

| Variable | Meaning |
| --- | --- |
| `RL_KERNEL_INKLING2_STRICT=1` | strict worker on (trainer and rollout) |
| `PYTHONPATH` | RL-Kernel root and `rl_engine/integrations/orchestrators/miles/titan_bootstrap` |
| `RL_KERNEL_INKLING2_READBACK_DIR` | per-forward visit/fallback readback for `--readback` |
| `RL_KERNEL_INKLING2_ATTENTION_BACKEND`, `..._MOE_BACKEND` | strict backend names |

The bootstrap `sitecustomize` makes Miles' `--titan-model-name inkling2` resolve to
`rl_engine.integrations.orchestrators.miles.titan_models.inkling2`, which keeps the Miles
module tree, parameter names and FSDP2/EP layout and routes the forwards through the
strict operators. `inkling2_recipe.py --mode strict` sets these variables and records
them, with the recipe's SHA-256, in `run.json`.

## Expert parallel 4 and 2, 8×B200

The recipe trains with one expert group over all GPUs (EP8). `inkling2_recipe.py --ep 4` or
`--ep 2` passes `--expert-model-parallel-size` to the same recipe; the routed rows of every
expert are then split over 2 or 4 GPUs. All runs here: strict trainer, `v3`, same Miles, SGLang
and torch as arm A.

The recipe itself, `inkling2_recipe.py --platform cuda --mode strict --ep 4|2 --steps 10 --arith v3
--execute` (plus `--dump-details` for the bit count). The recipe does not set
`RL_KERNEL_INKLING2_DETERMINISTIC`, so this is its default gradient path. The first two columns are
the recipe as it is now, with `--sglang-router-policy round_robin`; the other two were run before
that argument was added, with Miles' default router:

| Measure | EP4, `round_robin` | EP2, `round_robin` | EP4, default router | EP2, default router |
| --- | --- | --- | --- | --- |
| Selected tokens, 10 steps | 7,537,919 | 7,536,403 | 7,526,274 | 7,488,741 |
| Bit mismatches, trainer vs rollout, each step | 0 | 0 | 0 | 0 |
| EP degree in the trainer mesh, 8 processes | 4 | 2 | 4 | 2 |
| `ep` in `run.json` | 4 | 2 | 4 | 2 |
| Forwards, trainer / SGLang | 5,120 / 327,768 | 5,120 / 327,768 | 5,120 / 334,391 | 5,120 / 330,573 |
| Forwards with a missing visit or a fallback | 0 | 0 | 0 | 0 |
| Rollout tokens on the busiest engine (even: 12.5%) | 12.8% | 12.9% | 34.4% | 32.9% |
| Peak GPU memory, busiest GPU | 115.6 GiB | 114.8 GiB | 177.3 GiB | 177.6 GiB |
| Peak GPU memory, highest of the other seven | 114.9 GiB | 114.1 GiB | 115.9 GiB | 114.7 GiB |
| Rollout time, steps 1 to 9, median (range) | 379.3 s (378 to 380) | 376.7 s (376 to 379) | 449.0 s (374 to 552) | 396.9 s (377 to 529) |

The two runs of each degree have the same command except for the router. With the default router the
overloaded engine's GPU came within 2 GiB of the card's 179 GiB; with `round_robin` the load is even
and the peak is gone at both degrees. The recipe now passes `round_robin` in both arms and records it
as `router_policy` in `run.json`. The two runs of each degree used different nodes, so their times
are not a performance comparison. The recipe also leaves decode CUDA graphs off, so its rollout times
do not compare with the runs below.

With `RL_KERNEL_INKLING2_DETERMINISTIC=1`, `round_robin` and decode CUDA graphs, launched without
the recipe script, 3 steps per arm:

| Measure | EP4 | EP2 |
| --- | --- | --- |
| Selected tokens, 3 steps | 2,287,555 | 2,287,862 |
| Bit mismatches, trainer vs rollout | 0 | 0 |
| Forwards, trainer / SGLang | 1,536 / 99,168 | 1,536 / 99,168 |
| Forwards with a missing visit or a fallback | 0 | 0 |
| Step time, steps 1 and 2 | 212.1 s, 171.8 s | 186.0 s, 173.0 s |
| Peak GPU memory | 119.4 GiB | 125.9 GiB |

Same data at every EP degree (trainer only, two saved rollouts), compared with EP8:

| Measure | EP8 | EP4 | EP2 |
| --- | --- | --- | --- |
| Trainer logprobs before the first update, 713,439 tokens | reference | 0 differ | 0 differ |
| Dense gradient shards, first update (4,976) | reference | all equal | all equal |
| Dense parameter shards after it (4,976) | reference | all equal | all equal |
| Expert gradient shards, first update (384) | reference | all differ, relative L2 1.9e-3 | all differ, relative L2 2.0e-3 |
| Expert parameter shards after it (384) | reference | all differ, relative L2 1.1e-7 | all differ, relative L2 1.1e-7 |
| Trainer logprobs after the first update, 775,280 tokens | reference | 589,223 differ, mean 0.0158 | 589,198 differ, mean 0.0158 |
| Training time, second step | 53.7 s | 62.9 s | 56.1 s |
| Peak GPU memory, trainer alone | 88.2 GiB | 99.5 GiB | 124.3 GiB |

Shards are compared by digest over all their bytes; the relative L2 is over the first 4,096
elements of each shard. Times are single steps, not a performance comparison.

Trainer and rollout stay bitwise equal at each EP degree, but two EP degrees do not give the
same training run. Below EP8 each GPU rounds its part of an expert's weight gradient to BF16
before the FP32 reduce-scatter, where EP8 rounds the whole sum once. The size of the
difference matches BF16 rounding and there is no scale error (fitted slope 1.0000). This cause is
an inference from the code and the size; no run isolates it. After one update the logprobs of two EP
degrees differ by as much as those of two EP8 runs, one with and one without the deterministic
gradient reduction (mean 0.0160). Keep the EP degree fixed when comparing runs.

Not run: the gradient comparison between EP degrees on the recipe's default gradient path, a repeat
of the same arm, more than 10 steps, H100.

## Known gaps

- `inkling2_recipe.MILES_REVISION` (and `fingerprint.MILES_REVISION`) pin the Miles
  commit of the published image, `1e1d3fe8` (2026-12-04; previously `43ee2489`, six
  commits earlier, with no change to the Inkling 2 model files or
  `scripts/run_inkling2_mini.py`). Both arms run on this revision.
- Miles routing replay (R3) does not run for this model: rollout reports
  `routed_experts payload is all zeros` and retries. Arm A runs without it.
- Native Miles exposes no 48-visit routes, so arm A carries no per-visit route hashes.
