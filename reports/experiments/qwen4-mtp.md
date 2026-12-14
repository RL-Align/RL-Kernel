# QW4-66 · Qwen4 MTP on a shared CUDA host

A short greedy rollout produced the same token IDs with and without three-token
MTP. **22 of 24 raw FP32 selected logprobs differed in their bits.** Keep this
optional experiment separate from the strict release profile. The comparison
does not isolate the source of the drift.

| Mode | Batch times (s) | Median (ms) | Output tokens/s | Accepted / drafted |
| --- | --- | ---: | ---: | ---: |
| Target only | 1.667692, 1.694857 | 1681.27 | 7.137 | — |
| MTP, 3 draft tokens | 1.147681, 1.143124 | 1145.40 | 10.477 | 10 / 42 |

The measured ratio was **1.468×** for this input. Each timed batch generated
12 tokens for one six-token prompt. Both repetitions in each arm produced
identical IDs and scores. Across arms the first difference was at generated
token 2 (one-based). The largest absolute logprob difference was 0.099135.
Acceptance counts exclude bonus tokens.

## Reproduction

- ModelScope `Qwen/Qwen4-35B-A3B` at `04cbdb17f3178938b2528c7056c7115056fa285c`.
  All 55 files matched the snapshot SHA-256 manifest. BF16 weights, NVFP4 QSA
  KV, TP1, eager execution, greedy decoding, seed 923, prefix caching disabled.
- One NVIDIA RTX PRO 6000 Blackwell Server Edition, driver 580.119.02,
  PyTorch 2.14.0+cu130, vLLM `0.35.0rc1.dev927+g5a7d93702`, Transformers
  5.25.1, FlashInfer 0.7.6.post1 and Triton 3.8.0.
- Use a local snapshot and the same GPU for both processes. Leave
  `RL_KERNEL_QWEN4_ROLLOUT` unset. The 62 GiB CPU budget offloaded 60 GiB
  of expert weights in both arms. PLE rows came from disk.
- Time synchronous generation after one warmup batch per process. Model
  loading and engine initialization are excluded. The run used pretokenized
  inputs and ignored EOS to keep the generated length fixed.

```bash
mkdir -p artifacts/benchmarks
out=artifacts/benchmarks
printf '%s\n' '[[785, 6864, 315, 419, 1495, 374]]' > "$out/prompts.json"
args=(--memory 0.16 --offload 62 --tokens 12 --warmup 1 --repeat 2)
python -m benchmarks.e2e.qwen4_mtp run "$MODEL" "$out/prompts.json" "$out/off.json" "${args[@]}"
python -m benchmarks.e2e.qwen4_mtp run "$MODEL" "$out/prompts.json" "$out/on.json" "${args[@]}" --mtp
python -m benchmarks.e2e.qwen4_mtp compare "$out/off.json" "$out/on.json"
```

This single-prompt diagnostic ran with other jobs resident on the server.
Offload, cache state and request length can all affect the ratio. It does
not estimate production throughput or compare training engines.
