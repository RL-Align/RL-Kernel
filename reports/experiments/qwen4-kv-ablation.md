# QW4-41 CUDA QSA KV ablation

RTX 5080 (SM120), WSL2, CUDA 12.8, PyTorch 2.9.1+cu128 and Triton 3.5.1.
Fixtures use 16 Q heads, 2 KV heads, head dimension 256 and 16-token cache pages.

Standalone execution on this branch (uses the built-in PyTorch NVFP4 reference when
the companion CUDA extension is not installed):

```sh
python -m pytest -q tests/validation/ablation/test_qwen4_kv_ablation.py
python -m benchmarks.operators.attention.benchmark_qwen4_kv_ablation
```

Companion CUDA extension and vLLM comparison (`--cuda-ext` requires the native
extension from [QW4-21 at `a0e76bf0`](https://github.com/RL-Align/RL-Kernel/pull/929);
`--vllm` requires the vLLM Qwen4 writer and reader operators from
[`4f086f58`](https://github.com/vllm-project/vllm/pull/72087)):

```sh
RL_KERNEL_REQUIRE_EXT=1 python -m pip install --no-build-isolation -e .
python -m benchmarks.operators.attention.benchmark_qwen4_kv_ablation --cuda-ext --vllm
```

The writer comparison includes packing and page placement in both
implementations. The RL-Kernel path uses QW4-21 quantization followed by
PyTorch scatter, and verifies bitwise parity against the built-in PyTorch NVFP4
reference on adversarial edge values.

## Numerical results

Paged rows produced from QW4-21 matched vLLM bytes for both K and V. The cases
include signed zero, E2M1 ties, scale clamps, non-monotonic slots, padding and
writes on both sides of a page boundary. Chunked writes matched a single write.
The reader check applies the same output gate to an FP32 GQA reference over
the corresponding dequantized cache. Its largest absolute difference across
the tested readers was 0.000977.

| KV profile | Output max abs vs BF16 | LSE max abs vs BF16 |
| --- | ---: | ---: |
| NVFP4 K | 0.22710 | 0.11075 |
| NVFP4 V | 0.20403 | 0 |
| NVFP4 K and V | 0.30323 | 0.11075 |
| FP8 E4M3 K and V | 0.07491 | 0.03396 |

These are fixed-selection synthetic attention cases with 0, 1 and 3 tokens in
the final partial QSA block. FP8 uses one frozen scale per K or V tensor.

## Latency

Times are µs per K/V pair for round-trip and write, or per vLLM attention
call for read. Measurements are medians from three interleaved CUDA Graph
timings per variant.

| Tokens | NVFP4 round-trip fused / split | Paged write QW4-21 + scatter / vLLM fused |
| ---: | ---: | ---: |
| 1 | 2.096 / 3.690 | 6.219 / 1.948 |
| 32 | 2.565 / 4.299 | 7.513 / 1.961 |
| 1024 | 5.175 / 6.681 | 10.493 / 5.002 |
| 8192 | 25.160 / 27.122 | 43.457 / 28.913 |

| Query rows | BF16 paged read | FP8 paged read | NVFP4 paged read |
| ---: | ---: | ---: | ---: |
| 1 | 5.648 | 5.134 | 6.821 |
| 16 | 50.897 | 32.132 | 29.864 |

The read workload selects 2051 tokens per row from a shared cache reused across
replays. Every reader receives the same representable Q values in its required
dtype. Its timing includes sparse attention and the output gate.
