# Qwen3-Next: the train-rollout logprob gap of the stock path (B200, H100)

RFC #428 baseline A: how far stock vLLM's rollout logprobs are from stock VIME's training logprobs for the same tokens, with the strict path as the reference.

Raw results:
- B200: [ZIP](https://github.com/fusheng-ji/RL-Kernel/releases/download/qwen3-next-rfc428-evidence/qwen3-next-stock-gap-b200.zip), SHA-256 `2ee51c0d2df016b3ce7f05d9cc6e0d48ec99c3383f8bb0c65ee3f2b7262cb4c6`.
- H100: [ZIP](https://github.com/fusheng-ji/RL-Kernel/releases/download/qwen3-next-rfc428-evidence/qwen3-next-stock-gap-h100.zip), SHA-256 `edbd4c171bbca08a80f7c5578159d63fac15c32010144f322897819d525f4599`.

Commit `f763746c`, `tracked_tree_dirty: false`, on both GPUs. Each job first passed the TP4 chain (`preflight` → `l2`) at this commit, so the strict side is the certified one.

- **Hardware:** 4 × B200, driver 580.126.20; 4 × H100, driver 580.178.04.
- **Software:** torch 2.13.0, vLLM 0.30.0, FlashInfer 0.6.18.post1, Triton 3.7.1, Transformer Engine 2.18.0, Megatron-core 0.16.0rc0. VIME 0.3.1 on B200, 0.3.0 on H100.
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
- **gsm8k:** the first 64 GSM8K test questions in the model's chat template, up to 1024 tokens, stopping at EOS (62 stopped and 2 reached 1024 on B200; 61 and 3 on H100).

Each GPU samples its own responses, so the two GPUs score different tokens.

The stock rollout runs with `VLLM_USE_AOT_COMPILE=0` and `TORCHINDUCTOR_USE_STATIC_CUDA_LAUNCHER=0`, recorded in the report. With the static launcher on, one TP rank sometimes failed to load a compiled Triton kernel ("CUDA driver error: file not found") and the engine hung. Both settings change how kernels are compiled and loaded, not which kernels run.

## Results on B200, pooled per workload

![B200](https://github.com/fusheng-ji/RL-Kernel/blob/74f1d34cec069999a4d703a02d24d99bd3be5e61/pending/qwen3-next-stock-gap/qwen3-next-stock-gap-b200.png?raw=1)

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
- **Run to run** pools the common prefixes of the two stock rollouts, weighted by their token counts (synthetic 19,035 tokens, gsm8k 15,667). Of the synthetic sequences, 34 of 81 were identical in both runs (batch 1: 1 of 1, batch 16: 10 of 16, batch 64: 23 of 64); of the GSM8K ones, 43 of 64.

## Results on H100, pooled per workload

![H100](https://github.com/fusheng-ji/RL-Kernel/blob/6b714605e0232a68ddd0315fd59cb6517e0b21cb/pending/qwen3-next-stock-gap/qwen3-next-stock-gap-h100.png?raw=1)

| Pair (a → b) | mean \|Δ\| | p50 \|Δ\| | p99 \|Δ\| | max \|Δ\| | bitwise equal | KL k3 | \|Δp\| > 0.01 | token ratio outside [0.5, 2] | sequence ratio outside [0.5, 2] |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **synthetic**, 41,472 tokens, 81 sequences | | | | | | | | | |
| stock rollout, run to run | 0.0355 | | | 0.83 | 15 % | | | | |
| vLLM decode vs its own prefill | 0.0380 | 0.023 | 0.244 | 1.26 | 1.5 % | 2.0e-3 | 9.0 % | 0.019 % | 72 % |
| stock rollout vs stock training | 0.0402 | 0.025 | 0.258 | 0.84 | 1.3 % | 2.2e-3 | 9.4 % | 0.022 % | 68 % |
| stock rollout vs strict | 0.0400 | 0.025 | 0.249 | 1.48 | 0.7 % | 2.2e-3 | 9.3 % | 0.031 % | 74 % |
| stock training vs strict | 0.0337 | 0.020 | 0.219 | 1.79 | 0.6 % | | 8.6 % | 0.014 % | 69 % |
| **gsm8k**, 21,483 tokens, 64 sequences | | | | | | | | | |
| stock rollout, run to run | 0.0059 | | | 1.13 | 71 % | | | | |
| vLLM decode vs its own prefill | 0.0126 | 1.2e-7 | 0.217 | 2.29 | 49 % | 1.1e-3 | 13.1 % | 0.014 % | 36 % |
| stock rollout vs stock training | 0.0132 | 1.2e-7 | 0.220 | 1.35 | 46 % | 1.2e-3 | 13.4 % | 0.033 % | 36 % |
| stock rollout vs strict | 0.0131 | 6.0e-7 | 0.223 | 1.17 | 38 % | 1.2e-3 | 13.4 % | 0.023 % | 47 % |
| stock training vs strict | 0.0107 | 6.0e-7 | 0.199 | 1.55 | 38 % | | 11.6 % | 0.009 % | 25 % |

- **Run to run**, same pooling as on B200, over far fewer tokens (synthetic 3,583, gsm8k 9,514), because the two H100 rollouts part ways early:

| Group | identical in both runs | common-prefix tokens | first divergence: min / median position | mean \|Δ\| over the common prefix |
|---|---:|---:|---:|---:|
| synthetic, batch 1 | 1 of 1 (B200 1 of 1) | 512 (B200 512) | – | 0 |
| synthetic, batch 16 | 0 of 16 (B200 10 of 16) | 778 (B200 5,308) | 4 / 44.5 (B200 4 / 23) | 0.0420 |
| synthetic, batch 64 | 0 of 64 (B200 23 of 64) | 2,293 (B200 13,215) | 0 / 28.5 (B200 0 / 33) | 0.0413 |
| gsm8k | 25 of 64 (B200 43 of 64) | 9,514 (B200 15,667) | 2 / 54 (B200 4 / 216) | 0.0059 |

- **Gate note.** The H100 logs of both stock rollout steps carry vLLM's warning "Using default MoE config. Performance might be sub-optimal! Config file not found at …/fused_moe/configs/E=512,N=128,device_name=NVIDIA_H100.json": vLLM 0.30.0 ships no tuned fused-MoE config for this shape on H100 and uses its default tile config. The B200 logs have no such warning. It is not the kernel-load failure above, which did not occur.

## Reading

- **Most of the train-rollout gap is already inside vLLM, on both GPUs.** Stock rollout against stock training is only 1.06-1.10× vLLM's decode against its own prefill on B200 (0.0421 against 0.0383 synthetic, 0.0136 against 0.0128 GSM8K) and 1.05-1.06× on H100 (0.0402 against 0.0380, 0.0132 against 0.0126), on the same tokens with the same weights. The two track each other along the response (charts, bottom row) and in every synthetic batch, including batch 1, where nothing else shares the batch (B200 0.0447 against 0.0376, H100 0.0391 against 0.0380).
- **The two GPUs agree on each of the four pairs to within 5 %,** though each scores its own sampled tokens.
- **On B200 the gap is far above stock vLLM's run-to-run floor** of 0.0036-0.0038: 11-12× on synthetic and 3.4-3.6× on GSM8K.
- **On H100, stock vLLM does not repeat itself at batch 16 and above.** No synthetic sequence at batch 16 or 64 came out the same twice; the runs part at a median of 28-45 tokens. Over the tokens they still share, two runs of the same requests differ by 0.041-0.042, as much as rollout and training do (0.040). Batch 1 is identical in both runs on both GPUs. On GSM8K, 25 of 64 responses are identical and the floor is 0.0059, so the gap is 2.2× above it. This run does not show where the run-to-run difference comes from; the default fused-MoE config is one H100-only difference in the stock rollout (gate note above).
- **The largest single-token gaps differ by GPU.** On B200 GSM8K, every pair with `vllm_decode` has a maximum \|Δ\| of 10-11.5, a probability ratio above 20,000, while stock training against strict peaks at 1.93. On H100 no pair goes above 2.29. Each GPU samples its own responses, so these runs do not tell whether that is the GPU or the sample.
- **Stock training is not the reference either.** It differs from strict by 0.0352 / 0.0337 (synthetic, B200 / H100) and 0.0107 on both (GSM8K), close to the rollout's own gaps. Strict on both sides has no gap: the `l2` stage shows the strict rollout and strict replay bit-identical on both GPUs.
- **Per sequence the gap adds up.** Single tokens rarely leave a [0.5, 2] probability ratio (at most 0.06 %), but the product over a response does for 36-41 % of GSM8K responses and 68-74 % of synthetic ones (stock rollout against stock training). A sequence-level importance weight would be clipped or filtered for those.
- **Synthetic prompts are a hard case.** Their random tokens give high-entropy continuations, so almost no token is bitwise equal (at most 2 %). On GSM8K about half are, and the median \|Δ\| is at float32 rounding level (1e-7).

An earlier B200 run of the same code at a parent commit, with the static launcher still on, agreed with the B200 numbers within sampling noise: mean \|Δ\| for stock rollout vs stock training 0.0425 (synthetic) and 0.0129 (GSM8K). The two runs sample their own responses, so their tokens differ.
