# Kimi-K3.1 gated MLA validation on Hopper

Measured December 6, 2026 on NVIDIA H100 NVL (SM90), node `cn273`,
Slurm job `19711824`, step `10`. The environment used PyTorch 2.14.0+cu130
and Triton 3.8.0. The existing SM90 CUDA extension built from ancestor
`93384d0f` was reused. Its GEMM and RMSNorm sources match this branch.

## Correctness

| Check | Result |
| --- | --- |
| Hopper `pytest -q tests/ops/attention/test_gated_mla_k31.py` | 32 passed |
| CPU-only run of the same file | 13 passed, 19 Hopper skips |
| CPU canonical embedding regression suite | 5 passed |
| BF16 gate forward and VJP vs native ATen | 0 raw-bit differences for 513 logits at each of three cotangents |
| NoPE extra channels with distinct position IDs | 0 raw-bit differences in both 64-wide slices |
| Full-shape singleton vs packed rows at 17, 64, 512, and 2,048 tokens | 0 raw-bit differences in all forward outputs, `v_out`, `d_q_nope`, `d_latent_out`, and `dX` |
| All eight parameter gradients via canonical session | 0 raw-bit differences under permutation and chunking, with both key widths and padding |
| Session failures | Missing keys, within-chunk duplicates, cross-chunk duplicates, and late registration all rejected |
| WS1 FP32 and independent FP64 audits | Passed for all four forward outputs, both input gradients, and all eight parameter gradients |

The accuracy tests use 17 rows at reduced geometry and five rows at full
checkpoint geometry. They resolve the unmodified reduction tolerances from
`ws1-c1-v2` with TF32 disabled for the FP32 reference and VJP. The FP64 audit
also requires relative L2 error below 1.2% for every tensor. Reduced-shape
cotangents have approximately unit RMS. Full-shape cotangents use a
power-of-two loss multiplier of `1/8`. In a preliminary H200 stress run with
unscaled unit-RMS full-shape cotangents, `dW_qa` exceeded the WS1 tolerance
at 45,533 of 11,010,048 elements. The maximum absolute error was 0.454.

The existing background workload ran alongside functional tests. The
foreground helper stopped the managed background step for the benchmark
after verifying that the sibling step had no GPU allocation, then restarted
the workload for functional verification and restored its managed step.

## Forward benchmark

Each sample runs both projection operators with a supplied latent tensor.
There were five warmups and 20 CUDA-event samples per shape and route.
Incremental peak memory is the maximum live PyTorch allocation above the
route's resident baseline. [Raw samples and absolute allocator peaks](h100-nvl-benchmark.json)

| Tokens | Strict median (ms) | Native median (ms) | Strict incremental peak (MiB) | Native incremental peak (MiB) |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 2.026 | 0.341 | 4.94 | 0.24 |
| 8 | 2.038 | 0.351 | 6.30 | 1.92 |
| 64 | 2.069 | 0.354 | 20.63 | 15.39 |
| 512 | 4.768 | 0.744 | 165.06 | 123.25 |
| 2,048 | 16.729 | 2.842 | 656.38 | 492.62 |
| 4,096 | 36.351 | 5.578 | 1,312.50 | 985.00 |
