# Qwen3-TTS native reference

[RFC #1478, row 04](https://github.com/RL-Align/RL-Kernel/issues/1478). Rollouts of vLLM-Omni
against the training forward of VeRL-Omni on `tts-recipe` and `tts-short`.

## Run

`ROOT` is the snapshot of row 01, `FOLDER` a new directory. The package `qwen_tts` comes from
[Qwen3-TTS](https://github.com/QwenLM/Qwen3-TTS) `00969daa8064e23adc9e5f52cdf20cf247f94159` on
`PYTHONPATH`. The tool is written for vLLM-Omni `6039984e397d3b4b28afd4538fa0207594e3ecba`,
VeRL-Omni `6b9b6c274fb8c388b5cd9ac451eb68d563858dba`, verl
`f4fb2b63fd00af9bf4c9f584c336436e3cdbc72c`, vLLM 0.33.0 and transformers 5.18.0. It needs a card of
its own.

```bash
PYTHONHASHSEED=42 TOKENIZERS_PARALLELISM=false \
  python -m tools.validation.models.qwen3tts_native_runs ROOT FOLDER
```

## Native runs

Both frameworks run unmodified with the settings of the [public
script](https://github.com/verl-project/verl-omni/blob/6b9b6c274fb8c388b5cd9ac451eb68d563858dba/examples/grpo_trainer/qwen3_tts/run_qwen3_tts_grpo.sh),
on one NVIDIA L40S, SM89, instead of two GPUs.

- **Gap.** The engine samples each fixture three times with the seeds of row 01 and at most eight
  requests in flight. The trainer scores the recorded codes. For each run, the report has the number
  of tokens whose log-probability differs and the largest and mean difference, frames 0 and 1 apart.
  For `tts-short`, the engine also replays codes that end at the first frame where the end token is
  allowed, three times.
- **Repeat.** Each pair of engine runs is compared token by token, as long as the token and all 16
  codes of every earlier frame agree. The trainer scores every run twice and computes one gradient twice.
- **First operator.** For one sample of each fixture, the difference between the outputs of the text
  projection on the three header tokens, of the operators of all layers and of the final norm, each
  framework on its own inputs. The rotary embedding and the output head are not recorded.

The gap is the absolute difference of the two log-probabilities of a token:

| Fixture | Run | Frames | Tokens | Tokens that differ | Largest gap | Mean gap |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| `tts-recipe` | 0 | 0 and 1 | 64 | 64 | 0.128 | 0.0273 |
| `tts-recipe` | 0 | later | 1,656 | 1,655 | 0.533 | 0.0219 |
| `tts-recipe` | 1 | 0 and 1 | 64 | 64 | 0.128 | 0.0214 |
| `tts-recipe` | 1 | later | 1,617 | 1,615 | 0.328 | 0.0213 |
| `tts-recipe` | 2 | 0 and 1 | 64 | 64 | 0.216 | 0.0212 |
| `tts-recipe` | 2 | later | 2,014 | 2,011 | 0.571 | 0.0222 |
| `tts-short` | 0 | 0 and 1 | 48 | 48 | 0.152 | 0.0197 |
| `tts-short` | 0 | later | 364 | 362 | 0.232 | 0.0174 |
| `tts-short` | 1 | 0 and 1 | 48 | 48 | 0.152 | 0.0212 |
| `tts-short` | 1 | later | 658 | 656 | 0.603 | 0.0216 |
| `tts-short` | 2 | 0 and 1 | 48 | 48 | 0.152 | 0.0186 |
| `tts-short` | 2 | later | 303 | 300 | 0.358 | 0.0230 |
| `tts-short`, first allowed end | 0 to 2 | 0 and 1 | 6 | 6 | 0.070 | 0.0184 |
| `tts-short`, first allowed end | 0 to 2 | later | 3 | 3 | 0.167 | 0.1146 |

The engine does not repeat its own samples, although every request has a seed:

| Fixture | Runs | Equal samples | Tokens compared | Of these, with another log-probability |
| --- | --- | ---: | ---: | ---: |
| `tts-recipe` | 0 and 1 | 5 of 32 | 333 | 51 |
| `tts-recipe` | 0 and 2 | 0 of 32 | 88 | 50 |
| `tts-recipe` | 1 and 2 | 0 of 32 | 97 | 50 |
| `tts-short` | 0 and 1 | 6 of 24 | 110 | 33 |
| `tts-short` | 0 and 2 | 10 of 24 | 153 | 30 |
| `tts-short` | 1 and 2 | 6 of 24 | 111 | 37 |

The replays that end at the first allowed frame have equal codes and equal log-probabilities in all
three runs. The scores of the trainer and its 312 gradients repeat in every bit.

The text embeddings are equal. The first operator that differs is the second linear of the text
projection for `tts-recipe` and the first one for `tts-short`:

| Relative L2 | `tts-recipe` | `tts-short` |
| --- | ---: | ---: |
| `text_projection.linear_fc1` | 0 | 0.18 % |
| `text_projection.linear_fc2` | 0.15 % | 0.16 % |
| Input of layer 0 | 0.25 % | 0.16 % |
| Largest of all operators | 4.05 %, `down_proj` of layer 20 | 1.97 %, `act_fn` of layer 27 |
| Final norm | 1.94 % | 1.67 % |

## Timing protocol

One NVIDIA L40S, SM89, with no other process on it. The talker and the trainer run eagerly, the
engine compiles its code predictor. The engine uses vLLM's V1 runner without prefix caching.

- **Decode step.** Eight requests decode the same recorded codes, the longest sample of the first
  `tts-recipe` run. The recorded codes replace what the engine samples, so that every arm does the
  same work. As in the script, no request has a seed of its own. A step is the time on the host from
  the start of one talker call with all eight requests to the start of the next. It includes
  sampling, the code predictor and the scheduler. Each of three rounds has 20 warm-up and 200 timed
  steps.
- **Prompt pass.** One talker call that holds only prompts, from its start to the end of its work on
  the GPU, listed by the number of prompts.
- **Training step.** Forward and backward of the 32 samples of one update in micro-batches of one,
  with gradient checkpointing. The old and the reference log-probabilities are those of the starting
  weights, the reward is the length of the speech. Each of three rounds has 5 warm-up and 20 timed
  steps. Unlike the script, which trains on each batch once, all steps repeat the same batch, and
  the weights are not reset between rounds.
- **Optimizer step.** Timed apart, with gradient clipping.

Report medians with the 90th percentile and the GPU model, and compare arms only by the ratio of
medians within one job, with alternating rounds. Peak memory is what PyTorch allocated in the
process of the talker or of the trainer.

| Native, SM89 | Median | 90th percentile | Medians of the rounds | Peak memory |
| --- | ---: | ---: | ---: | ---: |
| Decode step, 8 requests, 147 tokens each | 33.2 ms | 61.9 ms | 33.2, 32.5, 40.5 ms | 8.9 GiB |
| Prompt pass, 1 prompt, 6 passes | 14.6 ms | 23.5 ms | 14.4, 14.6, 19.1 ms |  |
| Training step, 32 samples | 9,279 ms | 9,978 ms | 9,288, 9,464, 9,208 ms | 14.9 GiB |
| Optimizer step | 106.1 ms | 106.6 ms | 106.1, 106.1, 105.9 ms |  |

Decode steps spread widely, within a round and between rounds. The cause is not measured. The run
used kernel driver 570.133.20 with the user-space driver 580.196.11, CUDA 13.0 and torch 2.14.0.

## Limits

```bash
python -m tools.validation.models.qwen3tts_layer_calibration record ROOT FOLDER
python -m tools.validation.models.qwen3tts_layer_calibration run ROOT FOLDER
python -m tools.validation.models.qwen3tts_layer_calibration time ROOT FOLDER
```

`record` reads `rollouts.safetensors` of the native runs and writes the inputs of layer 14 for the
longest sample of each of the seven texts in the first run, with the gradient of the recipe's loss
at the output of the layer. From `FOLDER`, `run` needs only these inputs. It computes the layer and
the logits in BF16 and in FP32 and writes `limits.json` for the GPU it runs on. The FP32 layer has
the BF16 values of the weights, the input, the rotary tables and the gradient. For the logits, the
FP32 model has the BF16 values of the weights and of the speaker embedding. `time` times the layer
alone with the counts of the timing protocol: forward and backward of the longest input, and its
last decode step with eight requests.

| File | Content |
| --- | --- |
| `N-inputs.safetensors` | `hidden`, `cos`, `sin` and `grad` of the layer, `text_ids` and `audio_codes` for the logits |
| `N-bfloat16.safetensors`, `N-float32.safetensors` | the tensors of the next table |
| `limits.json` | for each tensor the limit in relative L2, then the limit of the largest error over the RMS of the reference |
| `digests.json` | SHA-256 of each file above that holds tensors |

The output of an operator has the name of its module, `self_attn.query` and `self_attn.key` are Q and
K after the rotation, and `.input` marks a value that no module returns: the attention, the gated
product and the residual sum. `output` is the output of the layer, `grad.NAME` a gradient.

The [limits on the L40S](qwen3tts-limits-l40s.json), SM89, are 2 × the largest difference over the
seven inputs. All are valid:

| Tensors | Relative L2 limits |
| --- | ---: |
| 18 boundaries of the layer, with its output | 0.0032 to 0.0172 |
| 12 gradients, of the input and of all weights | 0.0192 to 0.0552 |
| Logits that score the recorded tokens | 0.0193 |

The rollouts for these inputs come from an earlier run of vLLM-Omni on both fixtures. In BF16, the
layer alone gives the bits that it gives inside the full model, and a second run gives equal bits.
