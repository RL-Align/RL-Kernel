# Qwen3-Next: the train-rollout logprob gap of the stock path (B200)

RFC #428 baseline A: how far stock vLLM's rollout logprobs are from stock VIME's training logprobs for the same tokens, with the strict path as the reference.

[Download raw results (ZIP)](https://github.com/fusheng-ji/RL-Kernel/releases/download/qwen3-next-rfc428-evidence/qwen3-next-stock-gap-b200.zip).

ZIP SHA-256: `2ee51c0d2df016b3ce7f05d9cc6e0d48ec99c3383f8bb0c65ee3f2b7262cb4c6`.

Commit `f763746c`, `tracked_tree_dirty: false`. The same job first passed the TP4 chain (`preflight` → `l2`) at this commit, so the strict side is the certified one.

- **Hardware:** 4 × B200, driver 580.126.20.
- **Software:** torch 2.13.0, vLLM 0.30.0, FlashInfer 0.6.18.post1, Triton 3.7.1, Transformer Engine 2.18.0, Megatron-core 0.16.0rc0, VIME 0.3.1.
- **Checkpoint:** `Qwen/Qwen3-Next-80B-A3B-Instruct` revision `9c7f2fbe84465e40164a94cc16cd30b6999b0cc7`.

```bash
python tools/validation/models/qwen3_next/qwen3_next_run.py --stage all --until l2 --checkpoint <ckpt> ...
python benchmarks/models/qwen3_next/qwen3_next_stock_gap.py --run <l2 run> --out <dir> \
    --questions <gsm8k-test-questions.jsonl> --vllm-cache <node-local dir>
python benchmarks/models/qwen3_next/plot_qwen3_next_stock_gap.py <dir>/report.json
```

## What is compared

One stock rollout's sampled tokens are scored four ways, each in its own processes on the same four GPUs:

| Source | What scores the tokens |
|---|---|
| `vllm_decode` | stock vLLM 0.30.0, TP4, CUDA graphs: the logprob of each token as it was sampled (temperature 1, top-p 1, seed 1234, raw logprobs) |
| `vllm_prefill` | the same engine re-reading prompt + response as a prompt (`prompt_logprobs`) |
| `vime_stock` | stock VIME at its recipe layout, TP2 + sequence parallel / EP4 / ETP1 / DP2, with VIME's own logprob |
| `vime_strict` | the strict VIME path, TP4, certified profile and RL-Kernel's logprob provider. The `l2` stage of this commit shows the strict rollout and strict replay agree bit for bit, so this stands for both strict sides |

For each pair `(a, b)`, `Δ = logprob(b) − logprob(a)` per response token. A second stock rollout of the same requests gives the run-to-run floor of stock vLLM, measured over the tokens both runs sampled identically (their common prefix).

Two workloads:
- **synthetic:** the speed test's long workload, 512-token synthetic prompts, 512 sampled tokens (EOS ignored), batches 1, 16 and 64;
- **gsm8k:** the first 64 GSM8K test questions in the model's chat template, up to 1024 tokens, stopping at EOS (62 stopped, 2 reached 1024).

The stock rollout runs with `VLLM_USE_AOT_COMPILE=0` and `TORCHINDUCTOR_USE_STATIC_CUDA_LAUNCHER=0`, recorded in the report. With the static launcher on, one TP rank sometimes failed to load a compiled Triton kernel ("CUDA driver error: file not found") and the engine hung. Both settings change how kernels are compiled and loaded, not which kernels run.

![B200](https://github.com/fusheng-ji/RL-Kernel/blob/74f1d34cec069999a4d703a02d24d99bd3be5e61/pending/qwen3-next-stock-gap/qwen3-next-stock-gap-b200.png?raw=1)

## Results, pooled per workload

| Pair (a → b) | mean \|Δ\| | p50 \|Δ\| | p99 \|Δ\| | max \|Δ\| | bitwise equal | KL k3 | \|Δp\| > 0.01 | token ratio outside [0.5, 2] | sequence ratio outside [0.5, 2] |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **synthetic**, 41,472 tokens, 81 sequences | | | | | | | | | |
| stock rollout, run to run | 0.0036 | | | 0.61 | 91 % | | | | |
| vLLM decode vs its own prefill | 0.0383 | 0.022 | 0.251 | 3.30 | 1.9 % | 2.2e-3 | 11.0 % | 0.046 % | 70 % |
| stock rollout vs stock training | 0.0421 | 0.025 | 0.283 | 2.07 | 1.6 % | 2.6e-3 | 11.3 % | 0.055 % | 74 % |
| stock rollout vs strict | 0.0416 | 0.024 | 0.279 | 2.72 | 1.0 % | 2.6e-3 | 11.3 % | 0.060 % | 79 % |
| stock training vs strict | 0.0352 | 0.020 | 0.239 | 1.89 | 0.9 % | | 10.4 % | 0.043 % | 64 % |
| **gsm8k**, 21,576 tokens, 64 sequences | | | | | | | | | |
| stock rollout, run to run | 0.0038 | | | 0.49 | 80 % | | | | |
| vLLM decode vs its own prefill | 0.0128 | 1.2e-7 | 0.226 | 11.24 | 49 % | 1.7e-3 | 12.4 % | 0.032 % | 42 % |
| stock rollout vs stock training | 0.0136 | 1.2e-7 | 0.229 | 11.49 | 47 % | 1.8e-3 | 13.2 % | 0.042 % | 41 % |
| stock rollout vs strict | 0.0130 | 6.0e-7 | 0.223 | 9.99 | 39 % | 1.5e-3 | 13.0 % | 0.019 % | 33 % |
| stock training vs strict | 0.0107 | 5.0e-7 | 0.199 | 1.93 | 39 % | | 11.5 % | 0.028 % | 31 % |

- **KL k3** treats `a` as the sampling distribution, which holds only when `a` is `vllm_decode`; it is left out for stock training vs strict.
- **Sequence ratio** is `exp(ΣΔ)` over a response: the importance weight a whole sequence would get.
- **Run to run** pools the common prefixes of the two stock rollouts (synthetic 19,035 tokens, gsm8k 15,667). Of the synthetic sequences, 34 of 81 were identical in both runs (batch 1: 1 of 1, batch 16: 10 of 16, batch 64: 23 of 64); of the GSM8K ones, 43 of 64.

## Reading

- **Most of the train-rollout gap is already inside vLLM.** Stock rollout against stock training (0.0421 synthetic, 0.0136 GSM8K) is only 1.06-1.10× vLLM's decode against its own prefill (0.0383, 0.0128), on the same tokens with the same weights. The two track each other along the response (chart, bottom row) and in every synthetic batch, including batch 1, where nothing else shares the batch (0.0447 against 0.0376).
- **Both are far above stock vLLM's run-to-run floor** of 0.0036-0.0038: 11-12× on synthetic and 3.4-3.6× on GSM8K.
- **The largest single-token gaps come from the decode side.** On GSM8K, every pair with `vllm_decode` has a maximum \|Δ\| of 10-11.5, which is a probability ratio above 20,000. Stock training against strict, which leaves vLLM out, peaks at 1.93.
- **Stock training is not the reference either.** It differs from strict by 0.0352 (synthetic) and 0.0107 (GSM8K), close to the rollout's own gaps. Strict on both sides has no gap: the `l2` stage shows the strict rollout and strict replay bit-identical.
- **Per sequence the gap adds up.** Single tokens rarely leave a [0.5, 2] probability ratio (at most 0.06 %), but the product over a response does for 41 % of GSM8K responses and 74 % of synthetic ones. A sequence-level importance weight would be clipped or filtered for those.
- **Synthetic prompts are a hard case.** Their random tokens give high-entropy continuations, so almost no token is bitwise equal (1-2 %). On GSM8K about half are, and the median \|Δ\| is at float32 rounding level (1e-7).

An earlier run of the same code at a parent commit, with the static launcher still on, agreed with these numbers within sampling noise: mean \|Δ\| for stock rollout vs stock training 0.0425 (synthetic) and 0.0129 (GSM8K). The two runs sample their own responses, so their tokens differ.
