# Qwen3.6 projection checks on Ascend 910B3

The [benchmark](../../../benchmarks/operators/moe/README.md) ran from a clean
checkout of `a50114bfbef4740a9edecc584fd85f9f015f79cc` on 2026-12-25 UTC.
Each rank used two CPU threads, seed 56364, synthetic BF16 weights, and
1, 8 and 33 token rows for each of the router, gate/up and down projections.
The JSON files contain the command arguments, version and per-case results.

| Record | Requested ranks | Observed result | Exit code |
| --- | ---: | --- | ---: |
| [Ascend 910B3](ascend.json) | 1 | All 9 cases passed on the native deterministic BF16 path | 0 |
| [Kunpeng-920 CPU](cpu.json) | 2 | Both replicas passed all 9 cases and their output digests agreed | 0 |
| [Missing device control](missing.json) | 2 | Rank 0 completed all 9 cases. Rank 1 reported no visible NPU | 1 |

The negative control deliberately requested two NPUs with only one visible.
To reproduce it after the single-device run, keep the same visibility and run

```bash
python -m benchmarks.operators.moe.benchmark_projections \
  --device npu --ranks 2 --output artifacts/moe/missing.json
```

All completed cases had zero elements outside the WS1 FP64 comparison
tolerance and zero BF16 replay mismatches. The replica check was exercised
on CPU only. Multiple physical NPUs, TP/CP/EP communication, checkpoint
inference, backward and end-to-end training or rollout remain untested.
