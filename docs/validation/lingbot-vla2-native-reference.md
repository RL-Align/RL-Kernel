# LingBot-VLA 2.0 native reference

[RFC #1539, row 04](https://github.com/RL-Align/RL-Kernel/issues/1539). RLinf's rollout against
its training forward on `lingbot-ppo`, with chunk sizes 1, 2, 4, 8 and 16.

## Run

`ROOT` is the snapshot of row 01, `QWEN` the tokenizer and configuration of Qwen3-VL-4B, `FOLDER` a
new directory. `LINGBOT` is
[RLinf/lingbot-vla-v2](https://github.com/RLinf/lingbot-vla-v2) at
`c1a56c5968d3`, installed with `pip install -e`, and `RLINF` is
[RLinf](https://github.com/RLinf/RLinf) at `926e01daf04e`, on `PYTHONPATH`. The tool needs a card of
its own.

```bash
python -m tools.validation.models.lingbot_native_runs ROOT QWEN LINGBOT RLINF FOLDER
```

## Native runs

Both sides are RLinf's unmodified policy with the settings of its [PPO
recipe](https://github.com/RLinf/RLinf/blob/926e01daf04e/examples/embodiment/config/robotwin_click_bell_ppo_lingbotvlav2.yaml):
the `differentiable` MoE backend, `eager` attention, TF32 on. The rollout has BF16 weights. The
trainer has FP32 weights that FSDP2 reads in BF16, on one GPU instead of four. The chunk size is
RLinf's `forward_micro_batch_size`, set on each side and recorded in the report. RLinf's check of
the gap is not called.

The 16 samples are the four of row 01, and their prompts again with images and noise from the next
seeds. A sample keeps its noise in every chunk size.

- **Gap.** Each rollout is scored with each chunk size. The report has both metrics of RLinf, the
  mean difference of a log-probability and the largest difference of the sum over one sample.
- **Expert choice.** The rollout of chunk size 1 is scored with each chunk size, and the four
  experts of each token in each of the 36 layers are compared.
- **First operator.** The same transitions run once more, and every operator starts from the inputs
  of chunk size 1. An operator that differs therefore depends on the chunk size itself. The rotation
  of the vision tower and the sums of the residual streams are not recorded.
- **Repeat.** Every rollout, every score and one gradient for each chunk size are computed twice.

RLinf stops at a joint gap above 0.001. Two different chunk sizes give 415 to 2,613 times as much:

| Largest joint gap | Scored with 1 | 2 | 4 | 8 | 16 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Rollout with 1 | 0 | 2.457 | 2.613 | 2.608 | 1.590 |
| 2 | 0.773 | 0 | 0.464 | 0.415 | 0.611 |
| 4 | 0.768 | 1.001 | 0 | 0.951 | 0.991 |
| 8 | 1.218 | 0.605 | 0.437 | 0 | 0.593 |
| 16 | 0.942 | 0.662 | 1.614 | 0.543 | 0 |

With one chunk size on both sides, log-probabilities, velocities and values have equal bits. With
two, all 16 velocities differ. The mean difference of a log-probability is 0.0040 to 0.0065, the
relative L2 difference of the velocities 1.2 % to 1.7 %, and the largest difference of a value 0.016
to 0.023. All repeats have equal bits, also the 845 gradients.

Against chunk size 1, for the same recorded transitions:

| Chunk size | First operator whose output changes | Tokens with other experts, of 29,376 | Same experts in another order |
| ---: | --- | ---: | ---: |
| 2 | `linear_fc2` of the first DeepStack merger | 1,032 | 1,222 |
| 4 | `linear_fc2` of vision block 0 | 1,432 | 1,663 |
| 8 | `linear_fc2` of vision block 0 | 1,404 | 1,668 |
| 16 | `linear_fc2` of vision block 0 | 1,381 | 1,661 |

The experts are not the first. With the inputs, the choice and the weights of chunk size 1, the
routed experts give equal bits in every chunk size on this GPU. Of the 67 recorded operators, 18
depend on the chunk size. The table has the calls whose output changes:

| Operator | 2 | 4 | 8 | 16 | Largest relative L2 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Vision `linear_fc2` | 0 of 192 | 96 of 96 | 48 of 48 | 24 of 24 | 0.24 % |
| DeepStack mergers `linear_fc2` | 24 of 24 | 12 of 12 | 6 of 6 | 3 of 3 | 0.30 % |
| Merger `linear_fc2` | 8 of 8 | 4 of 4 | 2 of 2 | 1 of 1 | 0.29 % |
| Prefix `q_proj` | 288 of 288 | 0 of 144 | 0 of 72 | 0 of 36 | 0.32 % |
| Prefix `k_proj`, `v_proj` | 0 of 576 | 288 of 288 | 144 of 144 | 72 of 72 | 0.30 % |
| Prefix `o_proj` | 288 of 288 | 144 of 144 | 72 of 72 | 36 of 36 | 0.36 % |
| Prefix `down_proj` | 288 of 288 | 144 of 144 | 72 of 72 | 36 of 36 | 0.54 % |
| `action_time_mlp_in` | 0 of 8 | 4 of 4 | 2 of 2 | 1 of 1 | 0.29 % |
| Expert `o_proj` | 288 of 288 | 0 of 144 | 0 of 72 | 36 of 36 | 0.33 % |
| Scale and shift of the expert norms | 305 of 1,152 | 250 of 576 | 172 of 288 | 99 of 144 | 0.05 % |
| Expert choice of the router | 12 of 288 | 10 of 144 | 9 of 72 | 9 of 36 | |
| Weights of the router | 7 of 288 | 4 of 144 | 4 of 72 | 8 of 36 | 0.04 % |
| `action_out_proj` | 0 of 8 | 0 of 4 | 0 of 2 | 1 of 1 | 0.34 % |
| Value head | 8 of 40 | 4 of 20 | 2 of 10 | 1 of 5 | 0.03 % |

## Timing protocol

One NVIDIA L40S, SM89, with no other process on it. TF32 is on and the MoE backend is
`differentiable`, on both sides. Kernels are the native ones and nothing is compiled.

- **Prediction.** The 16 samples in chunks: the prefix, all denoising steps and the value, from
  tensors on the GPU. Preprocessing is not included. BF16 weights.
- **Training step.** Forward and backward of one micro-batch of as many samples as the chunk size,
  with the prefix, gradient checkpointing of the action experts and the PPO loss of the recipe.
  FP32 weights under FSDP2, BF16 compute.
- **Optimizer step.** Timed apart: gradient clipping and AdamW, with a learning rate of zero so that
  the weights stay.

Each call starts and ends with a synchronized GPU. An arm has 5 warm-up and 20 timed calls in a
round, and three rounds run over all chunk sizes in turn. The optimizer step has one round. Report
medians, the median of each round and the GPU model, and compare arms only by the ratio of medians
within one job. Peak memory is what PyTorch allocated, with the weights, and with the state of the
optimizer only for the optimizer step.

The times of this protocol are not measured yet. In a trial with one timed call for each arm, a
training step of 16 samples fits on the L40S with a peak of 25.7 GiB, and the optimizer step with
35.3 GiB. No precision or chunk size was reduced.

## Limits

A strict layer may round at other points or add in another order than the native one. These limits
say by how much it may differ. They cover block 12 of the vision tower, layer 18 of the prefix and
layer 18 of the action experts, in the denoising step that the loss scores, and the velocity and the
value of the whole model.

```bash
python -m tools.validation.models.lingbot_layer_calibration record ROOT QWEN LINGBOT RLINF FOLDER
python -m tools.validation.models.lingbot_layer_calibration run ROOT QWEN LINGBOT RLINF FOLDER
python -m tools.validation.models.lingbot_layer_calibration time ROOT QWEN LINGBOT RLINF FOLDER
```

`record` reads `rollouts.safetensors` of the native runs from `FOLDER` and writes the inputs of the
first eight samples of the rollout with chunk size 1. They have eight different images and noises,
and each of the four instructions twice. The gradient at the output of the expert layer comes from
the PPO loss of the recipe. `run` needs only these inputs. It computes them in BF16 and in FP32 and
writes `limits.json` for the GPU it runs on. `time` times each layer alone with the counts of the
timing protocol: the forward of the vision block and of the prefix layer, and forward and backward
of the expert layer.

The FP32 run has the BF16 values of the weights, inputs and gradient, and takes the experts that the
BF16 run chose. TF32 is off. FlashAttention has no FP32, so the vision attention is PyTorch's there.

| File | Content |
| --- | --- |
| `N-inputs.safetensors` | the inputs of the three layers and of the whole model, and the gradient |
| `N-bfloat16.safetensors`, `N-float32.safetensors` | the tensors of the next table |
| `limits.json` | for each tensor the limit in relative L2, then the limit of the largest error over the RMS of the reference |
| `digests.json` | SHA-256 of each file above that holds tensors |

A name starts with `vision`, `prefix` or `expert`, then has the module and the number of the call.
`attention_sum` is the residual sum after the attention, `rope` and `mrope` are Q and K after the
rotation, `output` is the output of the layer and `expert.grad.NAME` a gradient.

The [limits on the L40S](lingbot-vla2-limits-l40s.json), SM89, are 2 × the largest difference over
the eight inputs. All are valid:

| Tensors | Relative L2 limits |
| --- | ---: |
| 12 boundaries of the vision block, with its output | 0.0033 to 0.0077 |
| 18 boundaries of the prefix layer, with its output | 0.0023 to 0.0113 |
| 22 boundaries of the expert layer, with its output | 0.0033 to 0.0161 |
| 25 gradients of the expert layer, of its input, its condition and all weights | 0.0063 to 0.0216 |
| Velocity | 0.0229 |
| Value | 0.0204 |

Four more limits are zero: the rotary tables of both language models, which are FP32 on both sides,
and the experts, which are fixed. In BF16, each layer alone gives the bits that it gives inside the
full model. A second run gives equal bits in every file.
