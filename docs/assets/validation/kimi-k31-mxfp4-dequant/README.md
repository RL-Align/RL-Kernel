# Kimi K3.1 MXFP4 dequantization validation

## H100 NVL review run

The item 10 suite passed 88 tests on SM90 with PyTorch 2.14.0+cu130 and
CUDA 13.0. The two optional cases that require the entire second checkpoint
shard were skipped. CPU-only execution passed 59 tests and skipped 31.
The suite covers all 4,080 E2M1/E8M0 pairs, the pinned first rows, repeated
handle use without scalar extraction and the K=32 epilogue example.
Fingerprinting reads the owned snapshot in chunks of at most 64 MiB.

The [H100 results](h100-benchmark.json) contain all eight full-batch
comparisons, five warmups and 20 CUDA-event samples per case. All BF16
results matched the independent MX decoder bit for bit. For 112 experts,
W1/W3 took 1.0242 ms and W2 took 1.0338 ms. The measured D2D copy roof was
3.464 TB/s. The strict bandwidth includes packed bytes, scale bytes and BF16
output bytes. It excludes the one-time handle construction. Only the strict
path reports this bandwidth because the eager reference creates intermediates.

Run from the repository root with a compiled SM90 extension. Set
`RLK_KIMI_K31_SHARD_PATH` to the pinned shard for the optional checks.

```bash
export PYTHONPATH="$PWD"
python -m pytest -q -ra tests/ops/moe/test_mxfp4_weight_dequant_k31.py
python benchmarks/benchmark_kimi_k31_mxfp4_dequant.py \
    --output artifacts/kimi-k31-mxfp4-dequant/h100-benchmark.json
```

## Earlier H200 measurements

NVIDIA H200 SM90 on `cn271` (Slurm `19795454`, initial validation & exclusive GPU benchmark)
and `cn275` (Slurm `19837927`, final review-hardened suite), PyTorch `2.14.0+cu130`, CUDA `13.0`.
The extension was built for `sm_90a` with node-local build intermediates. Disassembly
showed 128-bit loads on both aligned variants and 64-bit addresses in the dequantization kernels.

### Correctness

- H200 pytest for the K31 and existing MX suites passed **88 tests** and skipped **2**
  on `cn275` (`19837927`). The two optional full Shard #2 cases skip unless
  `RLK_KIMI_K31_SHARD_PATH` is set.
- CPU-only pytest passed **62 tests** and skipped **28** (26 Hopper SM90 tests plus the two
  optional full Shard #2 cases). The layout suite passed **40 tests** and skipped the CUDA
  extension smoke test on CPU.
- All 4,080 distinct nibble/code pairs and 10,240 Shard #2 first-row weights matched the
  independent oracle in FP32 and BF16 with zero raw-bit differences. Full-shape tests
  crossed `INT32_MAX` packed bytes and exercised the unaligned scalar path through both
  the direct binding and raw eager public API. [Shard #2 regression vectors](shard-02-first-rows.json)
- The tests consumed Item 07’s published golden synthesizer and fixture entry at
  `6020a07`. Both CUDA Graph paths passed, including static input alias mutation, sticky
  faults across `inf → 1.0`, eager rejection of non-finite routing even when
  `allow_dynamic_routing_in_graph=True`, lazy negative-bit view (`is_neg()`) handling,
  wrong/mixed layer and duplicate expert rejection, `actorder`/`block_structure`/`weight_g_idx`
  rejection (while permitting omitted `actorder`/`block_structure`), and eager rejection of
  invalid scales and requant inputs. [Item 07](https://github.com/RL-Align/RL-Kernel/pull/970)

### Exclusive GPU measurements

Measured on `cn271` (Slurm `19795454`); subsequent review-hardening commits modified only
Python validation/dispatch and a host-side `!t.is_neg()` guard, leaving all device kernel code
unchanged. The measured D2D copy roof was **4.133 TB/s**.
Each case used five warmups and 20 CUDA-event samples. A copy between two 256 MiB
buffers preceded each sample to reduce L2 reuse. Effective bandwidth counts packed and
scale input bytes plus BF16 output bytes. Incremental peak memory measures live
PyTorch allocation above the resident inputs, owned weight handle, and copy buffers.
The strict timing uses the prevalidated handle. The reference runs `mx_dequantize` and
casts to BF16. Both outputs matched bit-for-bit for every full batch.

| Projection | Experts | CUDA median (ms) | Effective TB/s | Copy roof | CUDA peak (MiB) | PyTorch median (ms) | PyTorch peak (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| w1/w3 | 1 | 0.0151 | 1.843 | 44.6% | 22 | 0.3489 | 136.5 |
| w1/w3 | 16 | 0.1496 | 2.981 | 72.1% | 336 | 3.7467 | 2,184.0 |
| w1/w3 | 64 | 0.5105 | 3.494 | 84.5% | 1,344 | 14.6743 | 8,736.0 |
| w1/w3 | 112 | 0.8792 | 3.550 | 85.9% | 2,352 | 25.6146 | 15,288.0 |
| w2 | 1 | 0.0153 | 1.822 | 44.1% | 22 | 0.3614 | 136.5 |
| w2 | 16 | 0.1492 | 2.989 | 72.3% | 336 | 3.7434 | 2,184.0 |
| w2 | 64 | 0.5104 | 3.495 | 84.5% | 1,344 | 14.6732 | 8,736.0 |
| w2 | 112 | 0.8783 | 3.554 | 86.0% | 2,352 | 25.6288 | 15,288.0 |

[H200 per-sample benchmark results](h200-benchmark.json)
