# QW4-66 · Three-token MTP on Qwen4-35B-A3B

On two RTX PRO 6000 Blackwell GPUs, MTP increased output tokens/s in four
short greedy runs. **All 30 paired completions diverged before token 256.**
The numbers describe a repeated text prompt on a shared host. Batched RL
rollout uses a different workload, and strict logprob parity remains open.

## GPU-resident weights

Both arms used TP2 with BF16 experts and PLE on the GPUs, NVFP4 QSA KV,
no CPU or disk offload, and prefix caching disabled. Each batch repeats
the same six-token prompt. Each process warmed up once, then generated
256 tokens per request three times. The graph runs used vLLM's default
graph policy with capture confirmed on both arms.

| Execution | Batch | Target tok/s | MTP tok/s | MTP / target | Accepted / drafted | FP32 mismatches / matching IDs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 1 | 12.99 | 25.48 | 1.961× | 447 / 963 | 117 / 120 |
| Eager | 4 | 49.12 | 94.85 | 1.931× | 1773 / 3879 | 549 / 552 |
| CUDA Graphs | 1 | 171.56 | 303.68 | 1.770× | 477 / 891 | 57 / 57 |
| CUDA Graphs | 4 | 510.88 | 796.00 | 1.558× | 1815 / 3750 | 503 / 504 |

Throughput divides total generated tokens by total timed seconds. Each
row compares two fresh processes on the same devices, target first.
The host was shared and neither the prompt mix nor run order varied.
Batch times below are in seconds, excluding engine startup and warmup.

| Execution | Batch | Target | MTP |
| --- | ---: | --- | --- |
| Eager | 1 | 21.4192, 18.8173, 18.8932 | 10.7594, 10.2752, 9.1110 |
| Eager | 4 | 22.4108, 20.0932, 20.0307 | 12.2031, 10.5604, 9.6255 |
| CUDA Graphs | 1 | 1.4663, 1.5127, 1.4975 | 0.8438, 0.8429, 0.8422 |
| CUDA Graphs | 4 | 2.3497, 1.9402, 1.7231 | 1.3077, 1.2793, 1.2723 |

The comparator stops at the first different token in each pair. Later
scores have different conditioning histories. Each vLLM histogram bin
`j` counts verification steps accepting `j` drafts. Summing
`j × count[j]` excludes the target's bonus tokens.

## Earlier CPU-offload diagnostic

The earlier 1.468× ratio came from a shared GPU with TP1, eager mode,
batch one and 60 GiB of CPU-offloaded experts. Verifying several tokens
per target pass can amortize PCIe transfers. That run did not measure
transfer time separately and is unrepresentative of GPU-resident decode.

Both arms returned the same 24 token IDs. **22 of 24 raw FP32 selected
logprobs differed bitwise.** Verification can put four positions into
one target pass, changing GEMM shapes and reduction schedules. The run
did not isolate a single cause.

| Mode | Batch times (s) | Median (ms) | Output tokens/s | Accepted / drafted |
| --- | --- | ---: | ---: | ---: |
| Target only | 1.667692, 1.694857 | 1681.27 | 7.137 | — |
| MTP, 3 draft tokens | 1.147681, 1.143124 | 1145.40 | 10.477 | 10 / 42 |

Each batch produced 12 tokens after one warmup. Both repetitions within
each arm gave identical IDs and scores. Across arms the first FP32
difference was at generated token 2 and the largest absolute difference
was 0.099135.

## Reproduction

- ModelScope `Qwen/Qwen4-35B-A3B` at `04cbdb17f3178938b2528c7056c7115056fa285c`.
  All 55 files matched the snapshot SHA-256 manifest. BF16 weights, NVFP4 QSA
  KV, greedy decoding, seed 923, prefix caching disabled.
- NVIDIA RTX PRO 6000 Blackwell Server Edition, driver 580.119.02,
  PyTorch 2.14.0+cu130, vLLM `0.35.0rc1.dev927+g5a7d93702`, Transformers
  5.25.1, FlashInfer 0.7.6.post1 and Triton 3.8.0.
- Use a local snapshot and the same GPUs for each pair. Leave
  `RL_KERNEL_QWEN4_ROLLOUT` unset. Inputs are pretokenized and EOS is
  ignored to keep the generated length fixed.

Run the GPU-resident sweep from the repository root with Bash.

```bash
out=artifacts/benchmarks
mkdir -p "$out"
for mode in eager graph; do
  for b in 1 4; do
    python -c 'import json,sys; print(json.dumps([[785,6864,315,419,1495,374]]*int(sys.argv[1])))' "$b" > "$out/p$b.json"
    args=(--gpu-ple --tp 2 --memory 0.76 --tokens 256 --warmup 1 --repeat 3)
    if [[ $mode == graph ]]; then args+=(--cuda-graphs); fi
    pair="$out/$mode-$b"
    python -m benchmarks.e2e.qwen4_mtp run "$MODEL" "$out/p$b.json" "$pair-off.json" "${args[@]}"
    python -m benchmarks.e2e.qwen4_mtp run "$MODEL" "$out/p$b.json" "$pair-on.json" "${args[@]}" --mtp
    python -m benchmarks.e2e.qwen4_mtp compare "$pair-off.json" "$pair-on.json"
  done
done
```

For the earlier TP1 run, the 62 GiB budget placed 60 GiB of experts on CPU
and PLE was disk-backed.

```bash
mkdir -p artifacts/benchmarks
out=artifacts/benchmarks
printf '%s\n' '[[785, 6864, 315, 419, 1495, 374]]' > "$out/prompts.json"
args=(--memory 0.16 --offload 62 --tokens 12 --warmup 1 --repeat 2)
python -m benchmarks.e2e.qwen4_mtp run "$MODEL" "$out/prompts.json" "$out/off.json" "${args[@]}"
python -m benchmarks.e2e.qwen4_mtp run "$MODEL" "$out/prompts.json" "$out/on.json" "${args[@]}" --mtp
python -m benchmarks.e2e.qwen4_mtp compare "$out/off.json" "$out/on.json"
```
