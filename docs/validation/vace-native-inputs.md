# Wan VACE recorded inputs

[RFC #1353, row 03(b)](https://github.com/RL-Align/RL-Kernel/issues/1353) records one trajectory for
each of three fixtures and calls the reference programs on it. Later rows call their own operators
with the same tensors and compare velocity, hints and gradients.
[Row 03(a)](vace-native-pipelines.md) compares whole pipelines instead, each with its own inputs.

**All programs run with PyTorch 2.14.0.** The recipe pins 2.6.0, which has no kernels for SM120.
Its result is the result of *the recipe's code on 2.14.0*.

| Case | Fixture | Latent frames, height, width | Stored steps | Hint tensors | Gradients |
| --- | --- | --- | ---: | --- | --- |
| `recipe-seed42` | `vace-recipe` | 11 x 30 x 52 | 25 | step 14 | steps 0, 5, 9, 14, 18, 23 |
| `noref-seed42` | `vace-noref` | 9 x 30 x 52 | 1 | step 0 | none |
| `long-seed135301` | `vace-long` | 22 x 60 x 104 | 10 | step 5 | none |

## What is recorded

- **Trajectory** — The recipe's sampler (Identity-GRPO `c46b2c09`, Diffusers 0.35.0) makes it, with
  FP32 weights under BF16 autocast and with the adapter. The condition is encoded once by the FP32
  VAE and stored in BF16.
- **Adapter** — Rank 32 and alpha 32 on `to_q`, `to_k`, `to_v` and `to_out.0` of both attentions, in
  all main and control blocks. The values are random with a fixed seed, and both factors are
  nonzero. It is no trained adapter.
- **Arms** — Every arm gets the stored latents and timesteps of each step, not its own latents.

| Arm | Program | Weights | Attention kernel | Use |
| --- | --- | --- | --- | --- |
| `diffusers_bf16` | Diffusers 0.43.0 | all parameters in BF16 | flash | limits |
| `diffusers_fp32` | Diffusers 0.43.0 | the same BF16 values, widened | memory-efficient | limits |
| `diffusers_autocast` | Diffusers 0.43.0 | FP32, BF16 autocast | flash | comparison with the recipe |
| `recipe` | the recipe's code | FP32, BF16 autocast | flash | comparison |
| `omni` | vLLM-Omni `6039984e` | all parameters in BF16 | flash | comparison |

Each arm except `omni` runs without and with the adapter (`_adapter`). PyTorch chooses the kernels; the tool
records them and stops if they are not those of the table. TF32 is off in the two arms for the
limits.

`omni` is the transformer of the engine's own eager worker with `TORCH_SDPA`, called directly with
the tensors of `diffusers_bf16`. The tool stops if its weights are not the released ones rounded to
BF16. Its differences to both arms for the limits are in `report` of `metrics.json`,
next to a control: the engine's velocity for the timestep of another step. They set no limit.

- **Hints** — Taken before the hint scale. The digests of all hints are stored at every step.
- **Gradients** — The loss is minus the recipe's log-probability through CFG, for the positive
  branch. One BF16 backward of the whole model gives the gradient that reaches the outputs of
  `vace_blocks.7` and `blocks.14`. The two blocks then run alone in BF16 and FP32 on the same inputs
  and output gradients. So a gradient here has the error of one block, not of the whole chain.
- **Output of `blocks.14`** — Stored before the hint is added.

## Record again

`RECIPE_PYTHON` and `ENGINE_PYTHON` are the environments of [row 03(a)](vace-native-pipelines.md),
with PEFT 0.17.0 and 0.22.0.

```bash
unset NVIDIA_TF32_OVERRIDE TORCH_CUDNN_SDPA_DEPRIORITIZED DIFFUSION_ATTENTION_BACKEND \
    DIFFUSERS_ATTN_BACKEND CUBLAS_WORKSPACE_CONFIG CUDA_LAUNCH_BLOCKING
tool="-m tools.validation.models.vace_native_inputs"
recipe="--model $MODEL --recipe $IDENTITY_GRPO"
$RECIPE_PYTHON $tool encode $recipe --out $OUT/encoded.json
$RECIPE_PYTHON $tool record $recipe --encoded $OUT/encoded.json --out $OUT/set
$ENGINE_PYTHON $tool capture $recipe --set $OUT/set
$ENGINE_PYTHON $tool diffusers --model $MODEL --set $OUT/set --out $OUT/runs/1 --store
$RECIPE_PYTHON $tool recipe $recipe --set $OUT/set --out $OUT/runs/recipe-1 --store
$ENGINE_PYTHON $tool omni --model $MODEL --set $OUT/set --out $OUT/runs/omni-1 --store
for i in 2 3 4; do
    $ENGINE_PYTHON $tool diffusers --model $MODEL --set $OUT/set --out $OUT/runs/$i
done
$ENGINE_PYTHON $tool finish --set $OUT/set --runs $OUT/runs
```

No command replaces an existing output. `record` encodes again and stops if the bits differ from
those of `encode`, which ran in another process.

## Limits and what they refuse

A limit is twice the largest difference between `diffusers_bf16` and `diffusers_fp32`, one for each
tensor name over all recorded steps, branches and fixtures, separate with and without the adapter.
The errors of the two swaps, of scale 0.9 and of the other step's gradients are in `report` of
`metrics.json`, at each position. The missing adapter can be computed from the stored tensors of
the arms with and without it.

| Wrong result | Refused by |
| --- | --- |
| Hints of two neighbouring control blocks swapped | the hint limits |
| Gradients of another recorded step | the gradient limits |
| Adapter left out | the hint limits and the limits of `vace_blocks.7` and `blocks.14` |
| Another hint scale than the recorded one, as declared input | the comparison of `hint_scales` |
| Hint scale 0.9 inside the operator | **not by these limits** |
| Two hints swapped where the main chain adds them | **not by these limits** |

The velocity limit is wide: it refuses neither the last two nor a missing adapter at most steps.
So a comparison must include hints and blocks, not velocity alone.

The last two also pass the other limits. The hints are recorded before the scale, and the block
replays do not contain the scaled addition. Row 05 of the RFC tests that addition.
