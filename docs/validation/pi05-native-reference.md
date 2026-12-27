# pi0.5 native reference

[RFC #1538, row 04](https://github.com/RL-Align/RL-Kernel/issues/1538). Native RLinf and vLLM-Omni
rollouts against the training forward of RLinf on `pi05-spatial`. Every number is from one L40S,
SM89, kernel driver 570.133.20 with the user-space driver 580.196.11 of `cuda-compat`, CUDA 13.0,
torch 2.14.0.

## Run

`ROOT` is the snapshot of row 01, `RLINF` a checkout of [RLinf](https://github.com/RLinf/RLinf)
`926e01daf04e814e632f98371f7f79a9f84811e2` that is also on `PYTHONPATH`, `FOLDER` a new directory.
The runs used vLLM-Omni `99214dfcfe1a280762f4753ac4cfaa8d80b43e79`, vLLM 0.36.0 and transformers
5.25.1. The first command takes 52 minutes and a card of its own, the other three 4 minutes.

```bash
python -m tools.validation.models.pi05_native_runs ROOT RLINF FOLDER
python -m tools.validation.models.pi05_layer_calibration record ROOT RLINF FOLDER
python -m tools.validation.models.pi05_layer_calibration run ROOT RLINF FOLDER
python -m tools.validation.models.pi05_layer_calibration time ROOT RLINF FOLDER
```

On another GPU model, take `*-inputs.safetensors` from [the
dataset](https://huggingface.co/datasets/abinzzz/pi05-libero-native-reference/tree/c8c56413957655c4848f8883fd954b5b27aebdd5)
and repeat only `run`. It writes `limits.json` for that GPU.

The complete
[record](https://huggingface.co/datasets/abinzzz/pi05-libero-native-reference/blob/c8c56413957655c4848f8883fd954b5b27aebdd5/native_runs.json)
has every operator for each denoising step.

## Native runs

128 samples from the ten cases, three denoising steps, each of them once as the stochastic one. As
in the recipe, RLinf samples 64 rows at once and trains on 128. The engine samples one request at a
time here. It cannot open this checkpoint, takes no token IDs and has no stochastic step, so the
tool builds its model class directly and applies RLinf's step to its velocities. RLinf then scores
each chain with its training forward, the invariant arm with `batch_invariant_ops` on both sides.

| Rollout | Stochastic step | Samples with another velocity | Velocity, relative L2 | Mean log-probability gap | Largest joint gap | Largest value gap |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| RLinf | 0 | 128 | 0.27 % | 0.0015 | 0.08 | 0.0036 |
| RLinf | 1 | 128 | 0.31 % | 0.0023 | 0.11 | 0.0036 |
| RLinf | 2 | 128 | 0.32 % | 0.0046 | 0.26 | 0.0036 |
| RLinf, invariant | 0, 1, 2 | 0 | 0 | 0 | 0 | 0 |
| vLLM-Omni, FP32 | 0 | 128 | 0.62 % | 0.0042 | 0.17 |  |
| vLLM-Omni, FP32 | 1 | 128 | 0.75 % | 0.0065 | 0.27 |  |
| vLLM-Omni, FP32 | 2 | 128 | 0.74 % | 0.0109 | 1.03 |  |
| vLLM-Omni, BF16 | 0 | 128 | 0.71 % | 0.0037 | 0.22 |  |
| vLLM-Omni, BF16 | 1 | 128 | 0.89 % | 0.0059 | 0.41 |  |
| vLLM-Omni, BF16 | 2 | 128 | 0.96 % | 0.0106 | 1.31 |  |

The mean gap is the mean absolute difference over all action values, the joint gap the absolute sum
of the 35 differences of one chunk. A joint gap of 1.31 changes the importance ratio by a factor of
3.7. The rollouts also differ from each other: with the same noise, the velocities of the other arms
are 0.5 to 3.4 % away from those of RLinf, and still the log-probabilities that the rollouts store
agree within 4e-6. At a given step and noise scale only the noise determines them, up to the
rounding of the sampled state.

**Repeat.** Second runs of all rollouts and of all scoring forwards differ by 0. The 198 gradients
of a second training step have equal bits in both RLinf arms.

**Operators.** Each operator also ran on the inputs that it has in RLinf, for one sample and all
layers. The table has the largest relative L2 error over the three steps, computed in FP64. 0 means
equal bits in the wider dtype of both outputs, and `r` equal bits once rounded to the dtype of
RLinf's output. Rounding to BF16 alone gives about 1.7e-3. The input of the prefix and the SiLU of
the time network are equal everywhere, and so are the pooling before the value head and its ReLUs in
the RLinf arms, the only ones with that head.

| Operator | RLinf, invariant | vLLM-Omni, FP32 | vLLM-Omni, BF16 |
| --- | ---: | ---: | ---: |
| `patch_projection` | 1.5e-4 | 1.7e-3 | 1.7e-3 |
| `patch_embedding` | 0 | 1.9e-3 | 1.9e-3 |
| `vision_norm` | 0 | 1.7e-3 r | 1.7e-3 r |
| `vision_q_proj` | 0 | 1.8e-3 | 1.8e-3 |
| `vision_k_proj`, `vision_v_proj`, `vision_o_proj`, `vision_fc1` | 0 | 1.7e-3 | 1.7e-3 |
| `vision_attention` | 9.2e-4 | 1.8e-3 | 1.8e-3 |
| `vision_residual` | 0 | 2.1e-3 r | 2.1e-3 r |
| `vision_gelu` | 0 | 1.8e-3 r | 1.8e-3 r |
| `vision_fc2` | 2.8e-3 | 2.4e-3 | 2.4e-3 |
| `projector` | 0 | 1.5e-3 | 1.5e-3 |
| `text_embedding` | 0 | 1.7e-3 r | 5.9e-4 |
| `prefix_norm` | 1.4e-5 | 3.5e-3 | 3.6e-3 |
| `prefix_q_proj`, `prefix_gate_proj`, `prefix_up_proj` | 0 | 1.7e-3 | 0 |
| `prefix_k_proj` | 2.7e-3 | 2.3e-3 | 0 |
| `prefix_v_proj` | 2.9e-3 | 2.4e-3 | 0 |
| `prefix_query` | 1.1e-4 | 1.7e-3 | 1.8e-1 |
| `prefix_key` | 9.7e-5 | 1.8e-3 | 1.5e-1 |
| `prefix_attention` | 3.9e-3 | 3.3e-3 | 3.3e-3 |
| `prefix_o_proj` | 0 | 1.8e-3 | 0 |
| `prefix_residual` | 0 | 2.6e-3 r | 0 |
| `prefix_gated_gelu` | 0 | 1.7e-3 r | 2.7e-3 |
| `prefix_down_proj` | 3.7e-3 | 3.0e-3 | 5.3e-3 |
| `expert_input` | 0 | 1.7e-3 r | 0 |
| `expert_modulation` | 1.6e-7 | 4.4e-4 | 4.4e-4 |
| `expert_norm` | 5.0e-5 | 1.8e-3 r | 0 |
| `expert_gate` | 0 | 2.1e-3 r | 0 |
| `expert_q_proj`, `expert_gate_proj`, `expert_up_proj` | 0 | 1.7e-3 | 0 |
| `expert_k_proj` | 2.3e-3 | 2.1e-3 | 0 |
| `expert_v_proj` | 2.4e-3 | 2.1e-3 | 0 |
| `expert_query` | 2.0e-4 | 1.7e-3 | 1.9e-1 |
| `expert_key` | 2.8e-4 | 1.8e-3 | 2.6e-1 |
| `expert_attention` | 3.2e-3 | 2.7e-3 | 5.8e-3 |
| `expert_o_proj` | 0 | 1.8e-3 | 0 |
| `expert_residual` | 0 | 1.9e-3 r | 3.2e-3 |
| `expert_gated_gelu` | 0 | 1.7e-3 r | 3.1e-3 |
| `expert_down_proj` | 2.3e-3 | 2.1e-3 | 3.0e-3 |
| `action_in_proj` | 3.0e-4 | 3.0e-4 | 3.0e-4 |
| `time` | 0 | 8.9e-8 | 8.9e-8 |
| `time_features` | 0 | 2.4e-5 | 2.4e-5 |
| `time_mlp_in` | 1.8e-7 | 0 | 0 |
| `time_mlp_out` | 2.8e-7 | 0 | 0 |
| `action_out_proj` | 1.0e-4 | 1.0e-4 | 1.0e-4 |
| `value_head.mlp.0` | 3.3e-7 |  |  |
| `value_head.mlp.2` | 1.9e-7 |  |  |
| `value_head.mlp.4` | 1.6e-7 |  |  |
| `value_head.mlp.6` | 1.9e-7 |  |  |

The rotated query and key of the BF16 engine are 15 to 26 % off at the worst layer, because
`apply_pi_inference_dtype` rounds the rotary frequencies to BF16 too, as do LeRobot and the PyTorch
model of OpenPI. RLinf keeps them in FP32 unless `pytorch_numerics` is set, which the recipe does
not do.

## Timing protocol

One GPU, no other process on it. RLinf compiles its gated GELU and gated residuals, and without
`batch_invariant_ops` its rotation too. Everything else is eager. RLinf allows TF32 matrix products,
the engine does not. Each arm has 5 warm-up and 20 timed calls in each of three alternating rounds.
A prediction is one call for 1 or 64 samples, with the prefix and all three denoising steps, step 1
as the stochastic one. RLinf draws its noise inside the timer, the engine reuses noise from the
warm-up. A training step is forward and backward of one micro-batch of 128, prefix included, with
gradients cleared before the timer starts. Report medians, and compare arms only by the ratio of
medians within one job. Peak memory includes the weights.

| Arm | Prediction, 1 sample | Prediction, 64 samples | Training step | Optimizer step |
| --- | ---: | ---: | ---: | ---: |
| RLinf | 106 ms, 6.6 GiB | 2,450 ms, 15.5 GiB | 4,971 ms, 24.4 GiB | 13 ms, 9.9 GiB |
| RLinf, invariant | 170 ms, 1.60 ×, 6.6 GiB | 2,605 ms, 1.06 ×, 15.1 GiB | 5,267 ms, 1.06 ×, 30.1 GiB | 13 ms, 9.8 GiB |
| vLLM-Omni, FP32 | 214 ms, 2.02 ×, 13.8 GiB | 10,532 ms, 4.30 ×, 30.3 GiB |  |  |
| vLLM-Omni, BF16 | 105 ms, 0.99 ×, 7.9 GiB | 3,886 ms, 1.59 ×, 16.6 GiB |  |  |

The calibration times one layer of each tower alone, for one input of two samples: 0.22 ms for
vision and 3.1 ms for the prefix, forward only, and 5.2 to 8.3 ms for the expert, forward and
backward. The time of the expert changes between processes, so time a strict layer in the same
process as the native one.

## Limits

The [limits](pi05-limits-l40s.json) are 2 × the largest difference between RLinf in its own
precision and the same code in FP32, over six recorded inputs of vision layer 13 and of layer 9 of
the prefix and the expert. The inputs hold all ten cases, and each step twice as the stochastic one.
Each entry has the relative L2 limit, then the limit for the largest error over the RMS of the
reference.

| Tensors | Relative L2 limits |
| --- | ---: |
| 46 boundaries of the three layers | 5.7e-5 to 0.0114 |
| 14 gradients of the expert layer | 0.0050 to 0.0186 |
| Velocity | 0.0159 |
| Value | 0.0138 |

FP32 runs with the rounded weight values of RLinf's loader and without TF32. The layers start from
the same recorded inputs in both runs, and the gradients from that of RLinf's loss at the output of
the expert layer, the expert being the only tower that the recipe trains. None of the limits is
invalid. A layer or velocity above its limit still passes if, in both measures, its largest distance
to the FP32 run is at most 1.1 times that of RLinf.
