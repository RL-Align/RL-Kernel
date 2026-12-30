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
| Status | recorded (below) | recorded in #879 (called arm C there) |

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

## Known gaps

- `inkling2_recipe.MILES_REVISION` (and `fingerprint.MILES_REVISION`) pin the Miles
  commit of the published image, `1e1d3fe8` (2026-12-04; previously `43ee2489`, six
  commits earlier, with no change to the Inkling 2 model files or
  `scripts/run_inkling2_mini.py`). Both arms run on this revision.
- Without the RL-Kernel packages, Miles routing replay (R3) does not run for this model:
  the rollout reports `routed_experts payload is all zeros` and retries. Arm A runs without R3, also
  now that the packages make it possible, so its numbers stay comparable.
- Native Miles exposes no 48-visit routes, so arm A carries no per-visit route hashes.

## Routing replay (R3)

Miles' own flag `--use-rollout-routing-replay` works in both arms once the bootstrap directory
is on `PYTHONPATH`:

| Arm | Variables |
| --- | --- |
| Strict | `RL_KERNEL_INKLING2_STRICT=1`, as above |
| Native | `RL_KERNEL_INKLING2_TRAIN_MODE=passthrough` and `RL_KERNEL_INKLING2_SGLANG_MODE=passthrough`, no `STRICT` |

The core layers 6-17 run three times per forward, so routes are kept per logical visit (48), not
per physical layer (24). Miles' replay manager, queues and consumption guard are unchanged; it
sees 48 routers.

The strict arm does not need R3 for matching log-probs. There it is a check: the trainer compares
the rollout's routes with its own selection, slot order included.

A run fails when:

| Case | Where |
| --- | --- |
| no routes, or all zeros | Miles, when the rollout is read |
| not 48 visits, or a token or visit without eight distinct experts | `check_route_rows`, when a microbatch is loaded |
| a strict router did not take its replayed routes | end of the trainer forward |
| strict routes differ from the trainer's own | the old-log-prob pass (`RL_KERNEL_INKLING2_ROUTE_CHECK=record` only counts them) |

Keep the default `enforce` when rollouts come from the trainer's current weights. Rollouts from
older weights (asynchronous training) can differ for a good reason; set `record` there.

The count per forward is in the trainer readback line as `routing_replay`
(`visits`, `tokens`, `differing`).

Measured on 8 x B200, 256 samples per step, `v3` in the strict arm:

| Run | Steps | Selected tokens | Log-probs with different bits | Mean absolute difference | KL (k3) |
| --- | --- | --- | --- | --- | --- |
| Strict, R3 on | 2 | 1,479,342 | 0 | 0 | 0 |
| Native, R3 on, first step | 1 | 726,012 | 726,011 | 0.0035 | 3.8e-5 |
| Native, R3 off, same rollout | 1 | 726,012 | 726,012 | 0.0154 | 8.2e-4 |

- Strict: the rollout's routes equal the trainer's own for all 1,567,374 token rows at all 48
  visits, in the old-log-prob pass and in the train pass.
- Strict, R3 on, off, and off on the code before R3, on the same two rollouts: equal log-probs and
  equal gradient and parameter digests (21,440 per run).
- One wrong expert ID at one visit of one token stops the strict run in the old-log-prob pass.
- Native: R3 lowers the drift, it does not remove it. The other operators still differ.
