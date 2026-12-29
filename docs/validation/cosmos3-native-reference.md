# Cosmos3-Edge native reference

[RFC #1476, row 04](https://github.com/RL-Align/RL-Kernel/issues/1476). Unmodified vLLM-Omni
rollout against the Diffusers trainer of VeRL-Omni on `edge-t2i`, and the limits for one layer and
for the velocity. Every number is from one L40S, SM89, driver 580.196.07, CUDA 13.0, torch 2.14.0.

## Run

Install VeRL-Omni `6b9b6c274fb8c388b5cd9ac451eb68d563858dba` with the `override-dependencies` of its
`pyproject.toml`. It pins vLLM-Omni `6039984e397d3b4b28afd4538fa0207594e3ecba` and vLLM 0.33.0. The
runs used Diffusers 0.43.0, transformers 5.18.0 and PEFT 0.22.0. `ROOT` is the Edge snapshot of
row 01, `FOLDER` a new directory.

```bash
python -m tools.validation.models.cosmos3_native_runs ROOT FOLDER
python -m tools.validation.models.cosmos3_layer_calibration record ROOT FOLDER
python -m tools.validation.models.cosmos3_layer_calibration run ROOT FOLDER
python -m tools.validation.models.cosmos3_layer_calibration time ROOT FOLDER
```

On another GPU model, take `*-inputs.safetensors` and `adapter.safetensors` from
[the dataset](https://huggingface.co/datasets/abinzzz/cosmos3-edge-native-reference/tree/ac209492d1a6ffaeb372a6fc6f477649cbfc4182)
and repeat only `run`. It writes `limits.json` for that GPU. Do not record the inputs again: limits
of the gradients differed by up to a factor of 2.2 between four recordings, and by less than 0.1 %
between two runs on the same inputs.

## Native runs

Four prompts with 12 steps each. The rollout keeps the text K/V, the trainer recomputes the text
tower. Both use PyTorch SDPA with the flash kernel. The adapter has rank 64, scale 1 and FP32 factors
that are both nonzero. The largest value of the four prompts:

| Timestep | Velocity without LoRA | Velocity with LoRA | Log-probability without LoRA | Log-probability with LoRA |
| ---: | ---: | ---: | ---: | ---: |
| 1000 | 0 | 5.2 % | | |
| 970.6 | 0 | 5.2 % | | |
| 937.5 | 0 | 5.5 % | | |
| 900 | 5.4 % | 5.7 % | 9.1e-6 | 5.9e-5 |
| 857.1 | 0 | 5.7 % | 0 | 4.1e-5 |
| 807.7 | 0 | 6.0 % | 0 | 1.8e-4 |
| 750 | 0 | 6.2 % | 0 | 1.2e-4 |
| 681.8 | 0 | 6.4 % | 0 | 4.3e-4 |
| 600 | 6.5 % | 6.7 % | 7.0e-4 | 6.4e-4 |
| 500 | 0 | 6.9 % | | |
| 375 | 0 | 1.2 % | | |
| 214.3 | 0 | 1.4 % | | |

The velocity is compared after guidance in relative L2. The log-probability exists for the trained
steps, three for each prompt.

Each operator of the engine also ran on the inputs that it has in the trainer, for prompt 0 at
timestep 900, in both guidance branches and all layers. Both sides calculate the rotary tables in
FP32 and round them to BF16, the engine one for the text and one for the image, the trainer one for
both. The tables, all operators, the prediction of each branch and the guidance have equal bits, except
for the two groups below. The last sum and norm of the text are left out, since the velocity does not
use them.

| Operator | Rollout | Trainer | Largest relative L2 |
| --- | --- | --- | ---: |
| Features and both linears of the time embedder, FP32 | one row for each request | one row for each token | 2.0e-7 |
| `add_q_proj`, `add_k_proj`, `add_v_proj`, `to_add_out` with LoRA | factors in BF16 | factors in FP32, one rounding after the sum | 2.8e-4 |

**Aligned.** The engine embeds one row for each token and calculates LoRA as PEFT does, on native
kernels. All 48 steps with LoRA are then equal in every bit, and so are the 12 log-probabilities.
Splitting the operations of one side so that both round at the same points is the approach of
[Miles #109](https://github.com/radixark/miles_diffusion/pull/109).

**Repeat.** A second run gives equal bits for all velocities. The gradients do not repeat: the
backward of the flash kernel changes the gradient of Q between two equal calls. After one trained
step, 218 of 224 LoRA gradients differ, by up to 3.0 % in relative L2. The math kernel repeats.

## Timing protocol

One GPU, eager, text cache on, LoRA on. One step has both guidance branches. Each arm has 5 warm-up
and 20 timed steps in each of three alternating rounds. Report medians, and compare arms only by the
ratio of medians within one job. Both models are in memory at the start of every arm.

| Arm | Median | Peak memory above the start |
| --- | ---: | ---: |
| Rollout step | 46.36 ms | 0.014 GiB |
| Rollout step, aligned | 49.29 ms, 1.06 × | 0.014 GiB |
| Rollout step that fills the text cache | 82.63 ms | 0.022 GiB |
| Forward and backward of one trained step, with gradient checkpointing | 430.65 ms | 0.266 GiB |
| Optimizer step on the adapter | 3.63 ms | 0.287 GiB |

The layer alone, forward and backward, takes 4.0 to 7.2 ms. The value is stable within a process and
changes between processes, so time a strict layer in the same process as the native one.

## Limits

The [limits](cosmos3-edge-limits-l40s.json) are 2 × the largest difference between BF16 and FP32 over
six recorded inputs of layer 14, from all four prompts and four different steps. Each entry has the
relative L2 limit, then the limit for the largest error over the RMS of the reference. BF16 ran with
the flash kernel, and FP32, which that kernel does not support, with the memory-efficient one.
Limits of tensors that depend on the attention include the difference between the two kernels.

| Tensors | Relative L2 limits |
| --- | ---: |
| 32 boundaries and outputs of the layer | 0.0021 to 0.0135 |
| 21 gradients | 0.0041 to 0.0653 |
| Guided velocity, without and with LoRA | 0.1260, 0.1271 |

The FP32 layer runs with the BF16 weight values, inputs, rotary table and output gradient. The FP32
velocity has the same weight values, but starts from the unrounded latent and keeps its rotary table
in FP32. None of the limits is invalid.
