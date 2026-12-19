# Kimi K3.1 MXFP4 dequantization validation

The CUDA decoder matched `mx_dequantize` followed by a BF16 cast bit for bit
in all 16 full-batch comparisons on H100 NVL and H200. The
[benchmark summary](perf.json) lists both implementations' median times
and incremental memory peaks in `experts` order (1, 16, 64 and 112).

## Performance at 112 experts

| GPU | Projection | CUDA ms | PyTorch ms | Effective TB/s | Copy TB/s |
| --- | --- | ---: | ---: | ---: | ---: |
| H100 NVL | w1/w3 | 1.0242 | 29.1958 | 3.048 | 3.464 |
| H100 NVL | w2 | 1.0338 | 29.1960 | 3.019 | 3.464 |
| H200 | w1/w3 | 0.8792 | 25.6146 | 3.550 | 4.133 |
| H200 | w2 | 0.8783 | 25.6288 | 3.554 | 4.133 |

For both projections on both GPUs the incremental peak was 2,352 MiB
for CUDA and 15,288 MiB for PyTorch. The measurement excludes resident
inputs, the prevalidated weight handle and the copy buffers. Effective
bandwidth counts packed weights, scales and BF16 output bytes.

Each case used five warmups and 20 CUDA-event samples on SM90 with
PyTorch 2.14.0+cu130 and CUDA 13.0. A 256 MiB device copy preceded each
sample to reduce L2 reuse. The earlier H200 run used the same device
kernels, before the subsequent host-side validation changes.

## Correctness

The H100 NVL suite passed 88 tests. The two optional tests that require
the complete second checkpoint shard were skipped. The CPU run passed
59 tests and skipped 31. Coverage includes all 4,080 valid E2M1/E8M0
pairs, 10,240 [first-row checkpoint weights](shard-02-first-rows.json)
in FP32 and BF16, and the K=32 epilogue example.

The suite also checks repeated handle use without scalar extraction,
unaligned loads, packed offsets beyond `INT32_MAX`, lazy negative views
and graph replay after input mutation. Fingerprinting reads the owned
snapshot in chunks of at most 64 MiB.

## Reproduction

Build the SM90 extension as described in the
[operator guide](../../../operators/mxfp4-weight-dequant.md). Set
`RLK_KIMI_K31_SHARD_PATH` to the pinned shard for the optional tests.
Run from the repository root on each GPU to record individual samples.

```bash
export PYTHONPATH="$PWD"
python -m pytest -q -ra tests/ops/moe/test_mxfp4_weight_dequant_k31.py
python benchmarks/benchmark_kimi_k31_mxfp4_dequant.py \
    --output artifacts/kimi-k31-mxfp4-dequant/benchmark.json
```
