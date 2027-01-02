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

Both sides are RLinf's policy with the settings of its [PPO
recipe](https://github.com/RLinf/RLinf/blob/926e01daf04e/examples/embodiment/config/robotwin_click_bell_ppo_lingbotvlav2.yaml):
the `differentiable` MoE backend, `eager` attention in the text towers, FlashAttention 2 in the
vision tower, TF32 on. The rollout has BF16 weights. In the trainer the trained weights are in FP32
and FSDP2 reads them in BF16, on one GPU instead of four. The chunk size is RLinf's
`forward_micro_batch_size`, set on each side and recorded in the report. RLinf's check of the gap is
not called. The tool replaces only the random draws, by recorded noise, and the decoding of the
robot commands.

The 16 samples are the four of row 01, and their prompts again with images and noise from the next
seeds. Except in the timed predictions, a sample keeps its noise in every chunk size.

- **Gap.** Each rollout is scored with each chunk size. The report has both metrics of RLinf, the
  mean absolute difference of a log-probability and the largest difference of the sum over one
  sample.
- **Routes.** The four experts of each token in each of the 36 layers, their order and their
  weights are compared in every pair.
- **First operator.** The transitions of chunk size 1 run once more in each chunk size, and every
  recorded operator starts from the inputs of chunk size 1. An operator that differs therefore
  depends on the chunk size itself. The logits, the choice and the weights are three outputs of one
  router. The sums of the residual streams are not recorded.
- **Repeat.** Every rollout, every score and one gradient for each chunk size are computed twice and
  compared bit by bit. Of a rollout these are the recorded transitions with their velocities and
  routes, the log-probabilities and the values.

RLinf stops at a joint gap above 0.001. Two different chunk sizes give 415 to 2,613 times as much:

| Largest joint gap | Scored with 1 | 2 | 4 | 8 | 16 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Rollout with 1 | 0 | 2.457 | 2.613 | 2.608 | 1.590 |
| 2 | 0.773 | 0 | 0.464 | 0.415 | 0.611 |
| 4 | 0.768 | 1.001 | 0 | 0.951 | 0.991 |
| 8 | 1.218 | 0.605 | 0.437 | 0 | 0.593 |
| 16 | 0.942 | 0.662 | 1.614 | 0.543 | 0 |

With one chunk size on both sides, log-probabilities, velocities, values and routes have equal bits.
With two, all 16 velocities differ. The mean absolute difference of a log-probability is 0.0040 to
0.0065, the relative L2 difference of the velocities 1.2 % to 1.7 %, and the largest difference of a
value 0.016 to 0.023. All repeats have equal bits, also the 845 gradients.

The rollout of chunk size 1, scored with the others:

| Chunk size | First operator whose output changes | Tokens with other experts, of 29,376 | Same experts, other order | Same order, other weights |
| ---: | --- | ---: | ---: | ---: |
| 2 | `linear_fc2` of the first DeepStack merger | 1,032 | 1,222 | 13,329 |
| 4 | `linear_fc2` of vision block 0 | 1,432 | 1,663 | 14,934 |
| 8 | `linear_fc2` of vision block 0 | 1,404 | 1,668 | 14,943 |
| 16 | `linear_fc2` of vision block 0 | 1,381 | 1,661 | 14,876 |

The experts are not the first. With the inputs, the choice and the weights of chunk size 1, the
routed experts give equal bits in every chunk size on this GPU. The router does not. With equal
inputs its FP32 logits change in every call, and with them some choices and weights. Of the 74
recorded kinds of outputs, 19 depend on the chunk size. The table has the calls whose output
changes:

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
| Logits of the router | 288 of 288 | 144 of 144 | 72 of 72 | 36 of 36 | 0.00006 % |
| Expert choice of the router | 12 of 288 | 10 of 144 | 9 of 72 | 9 of 36 | |
| Weights of the router | 7 of 288 | 4 of 144 | 4 of 72 | 8 of 36 | 0.04 % |
| `action_out_proj` | 0 of 8 | 0 of 4 | 0 of 2 | 1 of 1 | 0.34 % |
| Value head | 8 of 40 | 4 of 20 | 2 of 10 | 1 of 5 | 0.03 % |

## Timing protocol

One NVIDIA L40S, SM89, with no other process on it. TF32 is on and the MoE backend is
`differentiable`, on both sides. Kernels are the native ones, without `torch.compile`.

- **Prediction.** The 16 samples in chunks: the prefix, all denoising steps, the log-probabilities
  and the value, from tensors on the GPU. Preprocessing and the decoding of the actions are not
  included. RLinf draws noise in every step, and that is timed too. BF16 weights.
- **Training step.** Forward and backward of one micro-batch of as many samples as the chunk size,
  from tensors on the GPU, with the prefix, gradient checkpointing of the action experts and the PPO
  loss of the recipe. Trained weights in FP32 under FSDP2, BF16 compute.
- **Optimizer step.** Timed apart: gradient clipping and AdamW. The learning rate is zero, so that
  the weights stay, and every call starts from the same gradients.

Each call starts and ends with a synchronized GPU. An arm has 5 warm-up and 20 timed calls in a
round, and three rounds run over all chunk sizes in turn. The optimizer step has one round. Report
medians, the median of each round and the GPU model, and compare arms only by the ratio of medians
within one job. Peak memory is what PyTorch allocated, with the weights, and with the state of the
optimizer only for the optimizer step.

## Native times

One L40S, SM89, driver 580.196.07, CUDA 12.8, torch 2.11.0, 60 timed calls for each arm:

| Chunk size | Prediction of 16 samples | Peak | Training step of one micro-batch | Peak |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 11,945 ms | 12.2 GiB | 542 ms | 22.5 GiB |
| 2 | 6,104 ms | 12.3 GiB | 550 ms | 22.5 GiB |
| 4 | 3,183 ms | 12.6 GiB | 582 ms | 22.5 GiB |
| 8 | 1,859 ms | 13.2 GiB | 719 ms | 22.6 GiB |
| 16 | 1,384 ms | 14.3 GiB | 1,032 ms | 25.7 GiB |

The medians of the three rounds are at most 0.2 % apart for a prediction and 1.9 % for a training
step. The optimizer step takes 194 ms, the median of 20 calls, with a peak of 35.5 GiB. No precision
or chunk size was reduced to fit the card.

## Limits

A strict layer may add in another order than the native one. These limits say by how much it may
differ. A result over the limit of a layer or of the velocity still passes if, in both measures, its
largest distance to the FP32 run is at most 1.1 times that of RLinf. The limits cover block 12 of the vision
tower, layer 18 of the prefix and layer 18 of the action experts, in the denoising step that the
loss scores, and the velocity, the value and the routing weights of the whole model.

```bash
python -m tools.validation.models.lingbot_layer_calibration record ROOT QWEN LINGBOT RLINF FOLDER
python -m tools.validation.models.lingbot_layer_calibration run ROOT QWEN LINGBOT RLINF FOLDER
python -m tools.validation.models.lingbot_layer_calibration time ROOT QWEN LINGBOT RLINF FOLDER
```

`record` reads `rollouts.safetensors` of the native runs from `FOLDER` and writes the inputs of the
first eight samples of the rollout with chunk size 1. Each has its own three images and its own
noise, and each of the four instructions comes twice. The gradient at the output of the expert layer
comes from the PPO loss of the recipe. `run` needs only these inputs. It computes them in BF16 and
in FP32 and writes `limits.json` for the GPU it runs on. `time` times each layer alone with the
counts of the timing protocol: the forward of the vision block and of the prefix layer, and forward
and backward of the expert layer.

The FP32 run has the values that the BF16 run reads: the same weights, inputs and gradient. It takes
the experts that the BF16 run chose, and TF32 is off. Two native paths cast to BF16 and are replaced
there: PyTorch's attention stands for FlashAttention in the vision tower, and the same products and
sums in the same order stand for the grouped kernel of the routed experts.

| File | Content |
| --- | --- |
| `N-inputs.safetensors` | the inputs of the three layers and of the whole model, and the gradient |
| `N-bfloat16.safetensors`, `N-float32.safetensors` | the tensors of the next table |
| `limits.json` | for each tensor the limit in relative L2, then the limit of the largest error over the RMS of the reference |
| `digests.json` | SHA-256 of each file above that holds tensors |

The name of a tensor of a layer starts with `vision`, `prefix` or `expert`, then has the module.
`attention_sum` is the residual sum after the attention, `prefix.attention` and `expert.attention`
are the FP32 attention, `rounded_attention` is its rounded value, `rope` and `mrope` are Q and K after the rotation, `expert_sum` is the sum of
the routed and the shared experts, `output` the output of the layer and `expert.grad.NAME` a
gradient.

The [limits on the L40S](lingbot-vla2-limits-l40s.json), SM89, are 2 × the largest difference over
the eight inputs. All are valid:

| Tensors | Relative L2 limits |
| --- | ---: |
| 12 boundaries of the vision block, with its output | 0.0033 to 0.0077 |
| 19 boundaries of the prefix layer, with its output | 0.0023 to 0.0113 |
| 25 boundaries of the expert layer, with its output | 0.0010 to 0.0128 |
| 25 gradients of the expert layer, of its input, its condition and all trained weights | 0.0063 to 0.0214 |
| Velocity | 0.0220 |
| Value | 0.0217 |
| Routing weights of all 36 expert layers | 0.0069 |

Six more limits are zero: the rotary tables of both text towers, which are FP32 on both sides, and
the experts, which are fixed. In BF16, each layer alone gives the bits that it gives inside the full
model. A second run gives equal bits in every file.
