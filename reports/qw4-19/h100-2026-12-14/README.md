# QW4-19 H100 eager cache validation

Measured December 14, 2026 on NVIDIA H100 80GB HBM3, driver 595.112.07, PyTorch 2.8.0+cu129 / CUDA runtime 12.9.

Base: `d2ee3873cb29f2e81bc2f9858b3d3003367e96b2` plus local changes. Exact source hashes are in `gpu-v2/environment.json`.

- Correctness: 158 passed, zero skipped (2.83s).
- Compute Sanitizer memcheck: 158 passed, zero skipped; ERROR SUMMARY: 0 errors (3.11s pytest duration).
- One expected warning: the explicit capture-rejection test leaves an empty CUDA graph. This does not claim graph support.

## Prefix-copy overhead

Synchronized median wall latency in microseconds; 10 warmups and 50 recorded repetitions per case. Before/after are separate runs on the same pod; no statistical significance claim. Raw wall and CUDA-event samples are included in the two JSON files.

| State | Layout | Active slots | Direct PyTorch | Initial adapter | Optimized adapter | Latency reduction |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| float32 | SD | 1 | 45.32 | 185.06 | 99.15 | 46.4% |
| float32 | SD | 16 | 113.71 | 257.38 | 175.36 | 31.9% |
| float32 | SD | 128 | 458.34 | 908.10 | 611.94 | 32.6% |
| float32 | DS | 1 | 44.40 | 168.47 | 99.74 | 40.8% |
| float32 | DS | 16 | 113.63 | 250.30 | 173.43 | 30.7% |
| float32 | DS | 128 | 458.62 | 896.03 | 610.70 | 31.8% |
| bfloat16 | SD | 1 | 43.85 | 182.58 | 98.43 | 46.1% |
| bfloat16 | SD | 16 | 102.19 | 235.28 | 162.95 | 30.7% |
| bfloat16 | SD | 128 | 331.38 | 689.99 | 485.78 | 29.6% |
| bfloat16 | DS | 1 | 44.03 | 166.40 | 98.99 | 40.5% |
| bfloat16 | DS | 16 | 102.11 | 227.28 | 162.81 | 28.4% |
| bfloat16 | DS | 128 | 331.24 | 677.67 | 485.38 | 28.4% |

Observed prefix-copy latency fell 28.4%–46.4% after removing repeated slot uploads, logical-layout conversion and redundant cloning. The adapter remains slower than direct physical PyTorch copies, which use precomputed device indices and omit the adapter's host validation. This is an overhead comparison, not a claim of speedup over native vLLM.

## Scope and remaining work

This validates eager cache copies, caller-selected request leases, prefix identity checks, reset, and explicit stream handoff. GPU tests include Qwen4 TP1 state geometry. Continuation arithmetic is tested with CPU references, not the pending strict GPU prefill/decode stack. No live vLLM scheduler, full checkpoint, graph-safe execution, cross-GPU parity, racecheck, or whole-model weight-update barrier is qualified.

Production binding remains pending agreement on the cache interface with the QW4-14/17 owner. Neither the plugin nor scheduler is modified. The pod is not automatically stopped.
