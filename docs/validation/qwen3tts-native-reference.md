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
- **Repeat.** Each pair of engine runs is compared token by token, as long as all 16 codes of every
  earlier frame agree. The trainer scores every run twice and computes one gradient twice.
- **First operator.** For one sample of each fixture, the difference between the outputs of the text
  projection on the three header tokens, of the operators of all layers and of the final norm, each
  framework on its own inputs. The rotary embedding and the output head are not recorded.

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
