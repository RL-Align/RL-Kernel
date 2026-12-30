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
  FP32 weights under BF16 autocast and with the adapter. `record` encodes the
  condition with the FP32 VAE and stores it in BF16. `encode` encoded the same inputs before in
  another process and wrote their digests, and `record` stops if its bits differ. The hashes of the
  reference images are those of their pixels.
- **Adapter** — Rank 32 and alpha 32 on `to_q`, `to_k`, `to_v` and `to_out.0` of both attentions, in
  all main and control blocks. The values are random with a fixed seed, and both factors are
  nonzero. It is no trained adapter.
- **Arms** — Every arm gets the stored latents and timesteps of each step, not its own latents. Both
  arms for the limits, and `omni`, get the latents rounded to BF16, so that they differ in the
  arithmetic only. The stored latents and their digest are FP32.

| Arm | Program | Weights | Attention kernel | Use |
| --- | --- | --- | --- | --- |
| `diffusers_bf16` | Diffusers 0.43.0 | all parameters in BF16 | flash | limits |
| `diffusers_fp32` | Diffusers 0.43.0 | the same BF16 values, widened | memory-efficient | limits |
| `diffusers_autocast` | Diffusers 0.43.0 | FP32, BF16 autocast | flash | comparison with the recipe |
| `recipe` | the recipe's code | FP32, BF16 autocast | flash | comparison |
| `omni` | vLLM-Omni `6039984e` | all parameters in BF16 | flash | comparison |

Each arm except `omni` runs without and with the adapter (`_adapter`). The tool counts the calls that
reach the factors, and stops if they are used in an arm without the adapter or left out in one with
it. PyTorch chooses the kernels; the tool records them and stops if they are not those of the table.
TF32 is off for matmul and for cuDNN in the arms for the limits, in `capture` and in the block
replays. The other Diffusers and recipe arms allow both, and the engine keeps its own settings.
`flags` of each run has what PyTorch reported.

`omni` is the transformer of the engine's own eager worker with `TORCH_SDPA`, called directly with
the tensors of `diffusers_bf16`. The tool stops if its weights are not the released ones rounded to
BF16. Its differences to both arms for the limits are in `report` of `metrics.json`,
next to a control: the engine's velocity for the timestep of another step. They set no limit.

- **Hints** — Taken before the hint scale. The digests of all hints are stored at every step.
- **Gradients** — The loss is minus the recipe's log-probability through CFG, for the positive
  branch. One BF16 backward of the whole model gives the gradient that reaches the outputs of
  `vace_blocks.7` and `blocks.14`. The two blocks then run alone in BF16 and FP32 on the same inputs
  and output gradients. So a gradient here has the error of one block, not of the whole chain.
- **Replays with the adapter** — They use the same inputs and output gradients, which were captured
  without the adapter.
- **Repeats** — A BF16 backward does not always repeat its bits. Each replay runs twice, and
  `repeats` in `report` has the difference of the two passes for each tensor.
- **Output of `blocks.14`** — Stored before the hint is added.

## Use the recorded set

The set (20.5 GB) is in
[`barry0916/RL-Kernel-fixtures`](https://huggingface.co/datasets/barry0916/RL-Kernel-fixtures) on
Hugging Face. `rl_engine/validation/models/vace_native_inputs.json` pins its revision, its folder and
the SHA-256 of each manifest, and the manifest has the SHA-256 of the other files.

```bash
hf download barry0916/RL-Kernel-fixtures --repo-type dataset --local-dir fixtures \
  --revision f2a2ac57e9f30d6a07dbc42f7fdca5661bf0379e \
  --include "issue-1353/row03-vace_native_reference/*"
```

```python
from rl_engine.validation.models.vace_native_inputs import load_native_inputs

case = load_native_inputs("fixtures/issue-1353/row03-vace_native_reference", "vace-noref")
case.verify()  # reads every file of the case
```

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

kernels="-m tools.validation.models.vace_native_kernels"
for i in 1 2; do
    $ENGINE_PYTHON $kernels measure --model $MODEL --set $OUT/set --out $OUT/kernels/$i
done
$ENGINE_PYTHON $kernels merge --set $OUT/set --runs $OUT/kernels --out $OUT/kernels.json
$ENGINE_PYTHON $kernels join --set $OUT/set --errors $OUT/kernels.json --b200 $B200_ERRORS \
    --out rl_engine/validation/models/vace_native_kernels.json
```

`measure` runs `diffusers_bf16` with each attention kernel of PyTorch. `$B200_ERRORS` is a folder with
four files of the B200, which `join` checks by their SHA-256:
[`native-errors.json`](https://github.com/Andzy324/RL-Kernel/blob/f29f55d2df6e7583adb6175ca84c1633c90326f9/evidence/vace/native-errors.json)
for the blocks, and the three `*.kernels.json` of
[this revision](https://github.com/Andzy324/RL-Kernel/tree/b2d1b63a953c08a15989357d078846cd7beefc3e)
for velocity and hints.

The replay of the blocks needs `recipe-seed42.capture.json`, which `capture` writes and the published
set does not have, and flash must repeat the captured outputs exactly, which another card need not
do. On the published set or on another card, `measure --without-blocks` measures velocity and hints
of all three fixtures. `merge` does not take such a result, and `join` takes only the pinned files of
the B200.

Only `join` replaces an existing output. For the runs that stored their tensors, `finish` computes the
velocity differences between the arms again from those tensors, and stops if they differ. It also
stops if the recipe's sampler or trainer step does not repeat the recorded log-probabilities exactly.

## Results

One RTX PRO 6000 Blackwell Server Edition, driver 580.105.08, PyTorch 2.14.0, batch 1. Differences
are relative L2, the largest over all recorded steps and both CFG branches. Two values are without
and with the adapter.

| Largest difference | `noref` | `recipe` | `long` |
| --- | --- | --- | --- |
| Velocity, BF16 against FP32 (sets the limit) | 0.0127 / 0.0125 | 0.0292 / 0.0291 | 0.0477 / 0.0467 |
| Hints, BF16 against FP32 (sets the limits) | 0.0295 / 0.0313 | 0.0342 / 0.0363 | 0.0482 / 0.0492 |
| Velocity, BF16 weights against BF16 autocast | 0.0068 / 0.0066 | 0.0276 / 0.0276 | 0.0107 / 0.0115 |
| Hints, BF16 weights against BF16 autocast | 0.0250 / 0.0258 | 0.0293 / 0.0325 | 0.0223 / 0.0236 |
| Velocity, recipe against Diffusers in autocast | 0 / 0 | 0 / 0 | 0 / 0 |
| Velocity, `omni` against `diffusers_bf16` | 0.0089 | 0.0307 | 0.0183 |
| Velocity, `omni` against `diffusers_fp32` | 0.0138 | 0.0285 | 0.0572 |

- **Repeats** — Four processes of `diffusers` gave equal velocity and hint errors at every step. The
  errors of the two blocks differ between processes, in relative L2 by at most 1.9e-4 without and
  1.7e-3 with the adapter, and in the largest error over RMS by at most 0.057 and 0.27. With one
  process instead of four, the largest error over RMS of flash could be up to 21 % lower, and a limit
  for the relative L2 up to 0.5 % lower.
- **Log-probability** — The recipe's sampler step and its trainer step, both with the adapter, give
  exactly the recorded value at all 36 steps.
- **vLLM-Omni** — It does not repeat the bits of Diffusers: velocity and hints differ at every step.
  The cause is not found. The control, the timestep of another step, differs from `diffusers_bf16`
  at least 3.4 times as much as the engine does at the same step and branch.

## Limits and what they refuse

[`vace-native-limits.json`](vace-native-limits.json) has the limits. A limit is twice the largest
difference between BF16 and FP32 in native Diffusers, one for each tensor name over all recorded
steps, branches, fixtures and processes, separate with and without the adapter. Each tensor has two
limits, from different runs:

- **Relative L2** — from the recorded `diffusers_bf16`, which uses flash.
- **Largest error over the RMS of the reference** — from native BF16 with flash, memory-efficient and
  cuDNN attention on two cards. `maximum` of each tensor names the card and the kernel of the largest
  error, and the first in alphabetical order if several have the same error.

| Card | Source | Tensors | Processes |
| --- | --- | --- | --- |
| RTX PRO 6000 Blackwell Server Edition | the recorded set, and `measure` | all | flash 4 recorded and 2 or 4 new, others 2 or 4 |
| NVIDIA B200 | [Andzy324, blocks](https://github.com/Andzy324/RL-Kernel/tree/f29f55d2df6e7583adb6175ca84c1633c90326f9/evidence/vace) | the two blocks | 1 for each kernel |
| NVIDIA B200 | [Andzy324, velocity and hints](https://github.com/Andzy324/RL-Kernel/tree/b2d1b63a953c08a15989357d078846cd7beefc3e) | velocity and hints | 1 for each kernel |

`rl_engine/validation/models/vace_native_kernels.json` has the largest error of each tensor, card and
kernel, and the SHA-256 of each source. `rtx-pro-6000-native-errors.json`, the output of `merge`, is in
[`row03-vace_native_kernel_errors`](https://huggingface.co/datasets/barry0916/RL-Kernel-fixtures/tree/main/issue-1353/row03-vace_native_kernel_errors)
of the same dataset. The file with the block errors of the B200 does not name its card, and
its README says that it "cannot certify hardware-specific limits"; the name of the card, and the use
of the values for its limits, come from the RFC. The files with velocity and hints name the card.

| Limits, relative L2 | Without adapter | With adapter |
| --- | --- | --- |
| Velocity | 0.0954 | 0.0933 |
| Hints | 0.0245 to 0.0965 | 0.0248 to 0.0984 |
| Block outputs | 0.0062 to 0.0093 | 0.0063 to 0.0095 |
| Block input gradients | 0.0084 to 0.0172 | 0.0090 to 0.0161 |
| Block weight gradients | 0.0036 to 0.0550 | 0.0090 to 0.0413 |

**All three fixtures set the limits, and none is held out.** The comparison accepts references from
these two cards, with the recorded versions and any of the three kernels for BF16. All results must
come from one card. It refuses other cards. It does not check the driver, Accelerate, PEFT or
Transformers of a B200, because the source of its block errors does not state them.

The next table counts how often a wrong result is refused. Each refused result fails the relative
L2, but for 9 of the 21 hint tensors in the row of one step of each fixture: these fail only the
error over RMS.
The errors are in `controls` and `other_step` in `report` of `metrics.json`. Those of the missing
adapter come from the stored tensors of the arms with and without it. The 72 places are 36 steps in
two CFG branches.

| Wrong result | Compared | Refused, without adapter | With adapter |
| --- | --- | ---: | ---: |
| Hint tensors of two neighbouring control blocks swapped | hints | 1008 of 1008 | 1008 of 1008 |
| Another captured step, 30 ordered pairs | all block tensors | 1950 of 1950 | 1230 of 1230 |
| The other CFG branch | velocity | 10 of 72 | 10 of 72 |
| The other CFG branch | at least one hint | 55 of 72 | 60 of 72 |
| Adapter left out | velocity | | 1 of 72 |
| Adapter left out, one step of each fixture | hint tensors | | 21 of 45 |
| Adapter left out, six steps | block outputs and input gradients | | 54 of 54 |
| Hint scale 0.9 inside the operator | velocity | **1 of 72** | **1 of 72** |
| Two middle hints swapped where the main chain adds them | velocity | **2 of 72** | **2 of 72** |

**The velocity limit is wide.** Step 0 of `long` sets the limit for the relative L2. A comparison
must include hints and blocks, not velocity alone.

The hints and blocks do not show the last two rows either: the hints are recorded before the scale,
and the block replays do not contain the scaled addition. Row 05 of the RFC is to test that
addition. Another scale as *declared input* is refused by the comparison of `hint_scales`.

**A correct result can fail the error over RMS of a block tensor.** Moving only the largest element
of a stored BF16 tensor by one BF16 step puts 8 of the 636 block tensors, counted at each step with
and without the adapter, above this limit. Before the errors were joined it was 14. A row that meets
this case reports it: only the error over RMS fails, in one element, and the relative L2 is within
its limit. The comparison makes no exception.

**Held-out runs stay within the limits.** The limits over RMS were built again without one kernel of
one card, without one kernel on both cards, and without one card. None of the errors left out was
above them. The largest was 0.96 of its limit, a block tensor without the B200. For velocity and
hints it was 0.88, without cuDNN on both cards. The relative L2 limits stayed the same in this test,
and no run was above them.
