# Qwen3-TTS native reference

[RFC #1478, row 04](https://github.com/RL-Align/RL-Kernel/issues/1478). Rollouts of vLLM-Omni
against the training forward of VeRL-Omni on `tts-recipe` and `tts-short`. Every number is from one
L40S, SM89, kernel driver 570.133.20 with the user-space driver 580.196.11 of `cuda-compat`, CUDA
13.0, torch 2.14.0.

## Run

`ROOT` is the snapshot of row 01, `FOLDER` a new directory. The package `qwen_tts` comes from
[Qwen3-TTS](https://github.com/QwenLM/Qwen3-TTS) `00969daa8064e23adc9e5f52cdf20cf247f94159` on
`PYTHONPATH`. The run used vLLM-Omni `6039984e397d3b4b28afd4538fa0207594e3ecba`, VeRL-Omni
`6b9b6c274fb8c388b5cd9ac451eb68d563858dba`, verl `f4fb2b63fd00af9bf4c9f584c336436e3cdbc72c`, vLLM
0.33.0 and transformers 5.18.0. It takes about 6 minutes and a card of its own.

```bash
python -m tools.validation.models.qwen3tts_native_runs ROOT FOLDER
```

## Native runs

Both frameworks run unmodified with the settings of the
[public script](https://github.com/verl-project/verl-omni/blob/6b9b6c274fb8c388b5cd9ac451eb68d563858dba/examples/grpo_trainer/qwen3_tts/run_qwen3_tts_grpo.sh),
on one GPU instead of two. The engine samples each fixture three times with the seeds of row 01 and
at most eight requests in flight. The trainer then scores the recorded codes. The gap is the
absolute difference of the two log-probabilities of a token.

| Fixture | Run | Frames | Tokens | Tokens that differ | Largest gap | Mean gap |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| `tts-recipe` | 0 | 0 and 1 | 64 | 64 | 0.128 | 0.0207 |
| `tts-recipe` | 0 | later | 1,624 | 1,615 | 0.348 | 0.0204 |
| `tts-recipe` | 1 | 0 and 1 | 64 | 64 | 0.157 | 0.0268 |
| `tts-recipe` | 1 | later | 1,667 | 1,665 | 0.450 | 0.0212 |
| `tts-recipe` | 2 | 0 and 1 | 64 | 64 | 0.157 | 0.0333 |
| `tts-recipe` | 2 | later | 1,670 | 1,663 | 0.367 | 0.0215 |
| `tts-short` | 0 | 0 and 1 | 48 | 48 | 0.152 | 0.0190 |
| `tts-short` | 0 | later | 623 | 621 | 0.217 | 0.0238 |
| `tts-short` | 1 | 0 and 1 | 48 | 48 | 0.152 | 0.0171 |
| `tts-short` | 1 | later | 297 | 296 | 0.240 | 0.0180 |
| `tts-short` | 2 | 0 and 1 | 48 | 48 | 0.152 | 0.0153 |
| `tts-short` | 2 | later | 292 | 292 | 0.171 | 0.0189 |

**Repeat.** The engine does not repeat its own samples, although every request has its own seed for
all 16 codebooks. The table compares two runs each, up to the first token that differs.

| Fixture | Runs | Equal samples | Tokens in common | Of these, with another log-probability |
| --- | --- | ---: | ---: | ---: |
| `tts-recipe` | 0 and 1 | 6 of 32 | 331 | 124 |
| `tts-recipe` | 0 and 2 | 7 of 32 | 248 | 131 |
| `tts-recipe` | 1 and 2 | 5 of 32 | 258 | 146 |
| `tts-short` | 0 and 1 | 9 of 24 | 194 | 98 |
| `tts-short` | 0 and 2 | 13 of 24 | 212 | 62 |
| `tts-short` | 1 and 2 | 7 of 24 | 157 | 87 |

The trainer repeats itself. A second scoring pass gives the same bits for every token, and so do the
312 gradients of a second training step.

**First operator.** The outputs of every operator for one sample of `tts-recipe`, each framework on
its own inputs. The first one that differs is the input of layer 0, the sum of the text and codec
embeddings. From there the error grows through the layers.

| Operator | Values that differ | Relative L2, layer 0 | Largest relative L2 of all layers |
| --- | ---: | ---: | ---: |
| Input embedding | 55.1 % | 0.25 % |  |
| `input_layernorm` | 64 to 94 % | 0.66 % | 2.75 % |
| `q_proj`, `k_proj`, `v_proj` | 64 to 94 % | 0.44 % | 1.90 % |
| `q_norm` | 64 to 94 % | 0.55 % | 2.31 % |
| `k_norm` | 64 to 94 % | 0.48 % | 2.13 % |
| `o_proj` | 64 to 94 % | 2.22 % | 2.77 % |
| `post_attention_layernorm` | 64 to 94 % | 0.87 % | 2.79 % |
| `gate_proj`, `up_proj` | 64 to 94 % | 0.69 % | 2.22 % |
| `down_proj` | 64 to 94 % | 0.52 % | 4.05 % |
| Final norm | 90.1 % | 1.95 % |  |

## Timing protocol

One GPU, no other process on it, everything eager. The engine uses vLLM's V1 runner without prefix
caching.

- **Decode step.** Eight requests decode the same recorded codes, the longest sample of the first
  `tts-recipe` run. The recorded codes replace what the engine samples, so that every arm does the
  same work, sampling included. A step lasts from one talker call with all eight requests to the
  next. Each of three rounds has 20 warm-up and 200 timed steps.
- **Prompt pass.** One talker call with the prompts, timed apart.
- **Training step.** Forward and backward of four samples, one of each text, in micro-batches of
  one with gradient checkpointing. Each of three rounds has 5 warm-up and 20 timed steps.
- **Optimizer step.** Timed apart, with gradient clipping.

Report medians, and compare arms only by the ratio of medians within one job, with alternating
rounds. Peak memory is what PyTorch allocated in the process of the talker or of the trainer.

| Native, SM89 | Median | 90th percentile | Medians of the rounds | Peak memory |
| --- | ---: | ---: | ---: | ---: |
| Decode step, 8 requests, 138 frames | 36.6 ms | 63.9 ms | 37.8, 39.1, 33.4 ms | 8.8 GiB |
| Training step, 11, 27, 47 and 130 tokens | 1,115 ms | 1,144 ms | 1,106, 1,116, 1,124 ms | 14.9 GiB |
| Optimizer step | 105.3 ms | 105.6 ms | 105.3, 105.3, 105.3 ms |  |

The 12 prompt passes took 14 to 36 ms. Decode steps spread widely, so give the 90th percentile with
every median. The cause is not measured.
